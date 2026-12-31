//! Audited zero-copy read-only `mmap` file ingestion and kernel-verified immutable `SealedMemfd`.
//!
//! This is the **only** module in `gpucc-ld` permitted to use `unsafe` (`#![allow(unsafe_code)]`),
//! encapsulating raw Linux `mmap(2)`, `munmap(2)`, `memfd_create(2)`, and `fcntl(2)` seal checks
//! behind safe RAII types (`MappedBytes` and `SealedMemfd`).

#![allow(unsafe_code)]

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::fmt;
use std::fs::File;
use std::io::{self, Read, Write};
use std::ops::Deref;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::path::Path;
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::Arc;

use crate::elf::LinkError;

/// Minimum regular-file size (4 KiB = 1 OS page) to map via `mmap(2)` rather than `read(2)`.
pub const MMAP_MIN_FILE_SIZE: u64 = 4096;

// Linux UAPI constants (`<sys/mman.h>`, `<linux/memfd.h>`, `<linux/fcntl.h>`)
const PROT_READ: c_int = 1;
const MAP_SHARED: c_int = 1;
const MAP_PRIVATE: c_int = 2;

const MFD_CLOEXEC: c_uint = 1;
const MFD_ALLOW_SEALING: c_uint = 2;

const F_ADD_SEALS: c_int = 1033;
const F_GET_SEALS: c_int = 1034;

pub const F_SEAL_SEAL: c_int = 1;
pub const F_SEAL_SHRINK: c_int = 2;
pub const F_SEAL_GROW: c_int = 4;
pub const F_SEAL_WRITE: c_int = 8;

/// All three content-immutability seals required before `SealedMemfd::from_sealed_fd` will
/// trust an external file descriptor for shared zero-copy `&[u8]` mapping:
/// - `F_SEAL_SHRINK`: prevents `ftruncate` shrinking (eliminating `SIGBUS` page faults)
/// - `F_SEAL_GROW`: prevents `ftruncate`/`write` growing
/// - `F_SEAL_WRITE`: kernel-guarantees zero active writable `MAP_SHARED` mappings and blocks all writes
pub const REQUIRED_IMMUTABLE_SEALS: c_int = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
    fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
}

// ============================================================
// `MappedBytes`: Zero-Copy `mmap` or Owned `Vec<u8>` Buffer
// ============================================================
pub enum MappedBytes {
    Owned(Vec<u8>),
    Mapped { ptr: NonNull<u8>, len: usize },
}

// SAFETY: `MappedBytes::Mapped` exclusively owns a read-only (`PROT_READ`) virtual memory region
// created by `mmap(2)` and unmapped once on `Drop` via `munmap(2)`. Kernel VMA unmapping and
// concurrent read-only memory accesses are thread-safe across all threads in the process.
unsafe impl Send for MappedBytes {}
// SAFETY: Shared references `&MappedBytes` only expose immutable `&[u8]` slices backed by
// `PROT_READ` pages; no interior mutability exists.
unsafe impl Sync for MappedBytes {}

impl MappedBytes {
    #[inline]
    pub fn from_vec(v: Vec<u8>) -> Self {
        MappedBytes::Owned(v)
    }

    #[inline]
    pub fn is_mmap_backed(&self) -> bool {
        matches!(self, MappedBytes::Mapped { .. })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            MappedBytes::Owned(v) => v.as_slice(),
            MappedBytes::Mapped { ptr, len } => {
                // SAFETY: `ptr` points to a valid `PROT_READ` mapping of `len` initialized bytes
                // that remains mapped for the lifetime of `self`.
                unsafe { slice::from_raw_parts(ptr.as_ptr(), *len) }
            }
        }
    }

    /// Open a file from disk, using zero-copy `mmap(PROT_READ, MAP_PRIVATE)` for regular files
    /// `>= 4096` bytes and falling back to `read_to_end` for tiny (`< 4 KiB`), empty (`0`-byte),
    /// or non-mappable special files.
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self, LinkError> {
        let path_ref = path.as_ref();
        let ctx = || path_ref.to_string_lossy().into_owned();
        let mut file = File::open(path_ref).map_err(|e| LinkError::Io(ctx(), e))?;
        let meta = file.metadata().map_err(|e| LinkError::Io(ctx(), e))?;

        if !meta.file_type().is_file() {
            let mut buf = Vec::new();
            file.read_to_end(&mut buf)
                .map_err(|e| LinkError::Io(ctx(), e))?;
            return Ok(MappedBytes::Owned(buf));
        }

        let file_len = meta.len();
        if file_len == 0 {
            // Never invoke `mmap` with `length == 0` (returns `EINVAL` on Linux).
            return Ok(MappedBytes::Owned(Vec::new()));
        }

        let len = usize::try_from(file_len).map_err(|_| {
            LinkError::Parse(format!("{}: file size {file_len} exceeds usize", ctx()))
        })?;

        #[cfg(target_os = "linux")]
        if file_len >= MMAP_MIN_FILE_SIZE {
            // SAFETY: Mapping a valid open file descriptor read-only (`PROT_READ`, `MAP_PRIVATE`)
            // with non-zero `len` at offset 0; return value is checked against `MAP_FAILED`.
            let raw = unsafe {
                mmap(
                    ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if raw != usize::MAX as *mut c_void
                && let Some(nn) = NonNull::new(raw.cast::<u8>())
            {
                return Ok(MappedBytes::Mapped { ptr: nn, len });
            }
        }

        let mut buf = Vec::with_capacity(len);
        file.read_to_end(&mut buf)
            .map_err(|e| LinkError::Io(ctx(), e))?;
        Ok(MappedBytes::Owned(buf))
    }
}

impl Deref for MappedBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for MappedBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl fmt::Debug for MappedBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MappedBytes::Owned(v) => write!(f, "MappedBytes::Owned(len={})", v.len()),
            MappedBytes::Mapped { len, .. } => write!(f, "MappedBytes::Mapped(len={len})"),
        }
    }
}

impl Drop for MappedBytes {
    fn drop(&mut self) {
        if let MappedBytes::Mapped { ptr, len } = *self
            && len > 0
        {
            #[cfg(target_os = "linux")]
            // SAFETY: `ptr` and `len` originate from a successful `mmap` call owned uniquely by `self`.
            unsafe {
                let _ = munmap(ptr.as_ptr().cast::<c_void>(), len);
            }
        }
    }
}

// ============================================================
// `SealedMemfd`: Kernel-Verified Immutable `memfd` Buffer
// ============================================================
/// An anonymous Linux `memfd` verified at the kernel boundary via `fcntl(F_GET_SEALS)` to carry
/// `F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE` and mapped zero-copy with `PROT_READ, MAP_SHARED`.
///
/// Because the Linux kernel forbids granting `F_SEAL_WRITE` while any writable shared mapping exists
/// and blocks all subsequent writes or truncations (`EPERM`), `&[u8]` references into a `SealedMemfd`
/// are immune to concurrent mutation UB and `ftruncate` `SIGBUS` faults across IPC boundaries.
#[derive(Debug)]
pub struct SealedMemfd {
    fd: OwnedFd,
    mapping: Arc<MappedBytes>,
}

impl SealedMemfd {
    /// Allocate a new sealable Linux `memfd`, write `bytes`, lock all four seals
    /// (`F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE`), and map `PROT_READ, MAP_SHARED`.
    #[cfg(target_os = "linux")]
    pub fn create_from_bytes(name: &str, bytes: &[u8]) -> Result<Self, LinkError> {
        let mut clean_name: Vec<u8> = name
            .bytes()
            .filter(|&b| b != 0 && b != b'/')
            .take(200)
            .collect();
        if clean_name.is_empty() {
            clean_name.extend_from_slice(b"gpucc_obj");
        }
        clean_name.push(0);

        // SAFETY: `clean_name` is a valid NUL-terminated C string; return fd is checked for `< 0`
        // and immediately wrapped in `OwnedFd`.
        let raw_fd = unsafe {
            memfd_create(
                clean_name.as_ptr().cast::<c_char>(),
                MFD_CLOEXEC | MFD_ALLOW_SEALING,
            )
        };
        if raw_fd < 0 {
            return Err(LinkError::Io(
                format!("memfd_create({name})"),
                io::Error::last_os_error(),
            ));
        }

        // SAFETY: `raw_fd >= 0` is a freshly created owned file descriptor from `memfd_create`.
        let owned_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let mut file = File::from(owned_fd);

        if !bytes.is_empty() {
            file.write_all(bytes)
                .map_err(|e| LinkError::Io(format!("write memfd({name})"), e))?;
        }

        let all_seals = F_SEAL_SEAL | REQUIRED_IMMUTABLE_SEALS;
        // SAFETY: `file` holds a valid open memfd; `F_ADD_SEALS` takes one `c_int` seal bitmask.
        let rc = unsafe { fcntl(file.as_raw_fd(), F_ADD_SEALS, all_seals) };
        if rc < 0 {
            return Err(LinkError::Io(
                format!("fcntl(F_ADD_SEALS, {name})"),
                io::Error::last_os_error(),
            ));
        }

        Self::from_sealed_fd(OwnedFd::from(file))
    }

    /// Adversarially verify that `fd` is a sealed Linux `memfd` carrying at least
    /// `F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE` before mapping it `PROT_READ, MAP_SHARED`.
    #[cfg(target_os = "linux")]
    pub fn from_sealed_fd(fd: OwnedFd) -> Result<Self, LinkError> {
        // SAFETY: `fd` is a valid open descriptor; `F_GET_SEALS` queries the kernel inode seal mask.
        let seals = unsafe { fcntl(fd.as_raw_fd(), F_GET_SEALS, 0 as c_int) };
        if seals < 0 {
            return Err(LinkError::Io(
                "fcntl(F_GET_SEALS)".to_string(),
                io::Error::last_os_error(),
            ));
        }

        if (seals & REQUIRED_IMMUTABLE_SEALS) != REQUIRED_IMMUTABLE_SEALS {
            return Err(LinkError::Parse(format!(
                "rejected unsealed or partially-sealed memfd: seals=0x{seals:x}, required F_SEAL_SHRINK|F_SEAL_GROW|F_SEAL_WRITE (0x{REQUIRED_IMMUTABLE_SEALS:x})"
            )));
        }

        let file = File::from(fd);
        let meta = file
            .metadata()
            .map_err(|e| LinkError::Io("fstat(sealed_memfd)".to_string(), e))?;
        let file_len = meta.len();
        let len = usize::try_from(file_len).map_err(|_| {
            LinkError::Parse(format!("sealed memfd size {file_len} exceeds usize"))
        })?;

        let mapped = if len == 0 {
            MappedBytes::Owned(Vec::new())
        } else {
            // SAFETY: `fd` is kernel-sealed against shrink, grow, and write, and `len > 0`.
            let raw = unsafe {
                mmap(
                    ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if raw == usize::MAX as *mut c_void {
                return Err(LinkError::Io(
                    "mmap(sealed_memfd)".to_string(),
                    io::Error::last_os_error(),
                ));
            }
            let nn = NonNull::new(raw.cast::<u8>()).ok_or_else(|| {
                LinkError::Parse("mmap(sealed_memfd) returned null pointer".to_string())
            })?;
            MappedBytes::Mapped { ptr: nn, len }
        };

        Ok(Self {
            fd: OwnedFd::from(file),
            mapping: Arc::new(mapped),
        })
    }

    /// Borrow the underlying sealed file descriptor (e.g. for `SCM_RIGHTS` IPC or seal checks).
    #[inline]
    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    /// Query the kernel seal bitmask currently active on this `SealedMemfd`.
    #[cfg(target_os = "linux")]
    pub fn seals(&self) -> Result<i32, LinkError> {
        // SAFETY: `self.fd` is a valid open file descriptor.
        let s = unsafe { fcntl(self.fd.as_raw_fd(), F_GET_SEALS, 0 as c_int) };
        if s < 0 {
            Err(LinkError::Io(
                "fcntl(F_GET_SEALS)".to_string(),
                io::Error::last_os_error(),
            ))
        } else {
            Ok(s)
        }
    }

    /// O(1) zero-copy shared reference to the underlying `MappedBytes` handle.
    #[inline]
    pub fn mapped_bytes(&self) -> Arc<MappedBytes> {
        Arc::clone(&self.mapping)
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.mapping.as_slice()
    }
}

impl Deref for SealedMemfd {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl AsRef<[u8]> for SealedMemfd {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl AsFd for SealedMemfd {
    #[inline]
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    fn make_raw_memfd_with_seals(payload: &[u8], seals: c_int) -> OwnedFd {
        let raw_fd = unsafe {
            memfd_create(
                c"unit_test_memfd".as_ptr(),
                MFD_CLOEXEC | MFD_ALLOW_SEALING,
            )
        };
        assert!(raw_fd >= 0);
        let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let mut f = File::from(owned);
        f.write_all(payload).unwrap();
        if seals != 0 {
            let rc = unsafe { fcntl(f.as_raw_fd(), F_ADD_SEALS, seals) };
            assert_eq!(rc, 0);
        }
        OwnedFd::from(f)
    }

    #[test]
    fn test_from_sealed_fd_rejects_unsealed_and_partially_sealed_memfds() {
        // 1. Completely unsealed memfd (`seals == 0`) -> MUST reject!
        let unsealed = make_raw_memfd_with_seals(b"hello", 0);
        assert!(SealedMemfd::from_sealed_fd(unsealed).is_err());

        // 2. Only `F_SEAL_WRITE` (missing `F_SEAL_SHRINK | F_SEAL_GROW`) -> MUST reject!
        let write_only = make_raw_memfd_with_seals(b"hello", F_SEAL_WRITE);
        assert!(SealedMemfd::from_sealed_fd(write_only).is_err());

        // 3. Only `F_SEAL_SHRINK | F_SEAL_GROW` (missing `F_SEAL_WRITE`) -> MUST reject!
        let size_only = make_raw_memfd_with_seals(b"hello", F_SEAL_SHRINK | F_SEAL_GROW);
        assert!(SealedMemfd::from_sealed_fd(size_only).is_err());

        // 4. Only `F_SEAL_SHRINK | F_SEAL_WRITE` (missing `F_SEAL_GROW`) -> MUST reject!
        let no_grow = make_raw_memfd_with_seals(b"hello", F_SEAL_SHRINK | F_SEAL_WRITE);
        assert!(SealedMemfd::from_sealed_fd(no_grow).is_err());

        // 5. All three required immutability seals (`F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE`) -> ACCEPTED!
        let valid = make_raw_memfd_with_seals(b"sealed_ok", REQUIRED_IMMUTABLE_SEALS);
        let accepted = SealedMemfd::from_sealed_fd(valid).expect("all 3 required seals present");
        assert_eq!(accepted.as_bytes(), b"sealed_ok");
        assert!(accepted.mapped_bytes().is_mmap_backed());
    }
}

//! Audited zero-copy read-only `mmap` file ingestion and kernel-verified immutable `SealedMemfd`.
//!
//! This is the **only** module in `gpucc-ld` permitted to use `unsafe` (`#![allow(unsafe_code)]`),
//! using safe `rustix::fs` wrappers for `memfd_create` and `fcntl` seal verification, and
//! confining `unsafe` solely to `memmap2::MmapOptions` file mapping.

#![allow(unsafe_code)]

use std::ffi::CString;
use std::fmt;
use std::fs::File;
use std::io::{self, Read, Write};
use std::ops::Deref;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::path::Path;
use std::sync::Arc;

use memmap2::{Mmap, MmapOptions};
#[cfg(target_os = "linux")]
use rustix::fs::{fcntl_add_seals, fcntl_get_seals, ftruncate, memfd_create, MemfdFlags, SealFlags};

use crate::elf::LinkError;

/// Minimum regular-file size (4 KiB = 1 OS page) to map via `mmap(2)` rather than `read(2)`.
pub const MMAP_MIN_FILE_SIZE: u64 = 4096;

pub const F_SEAL_SEAL: i32 = SealFlags::SEAL.bits() as i32;
pub const F_SEAL_SHRINK: i32 = SealFlags::SHRINK.bits() as i32;
pub const F_SEAL_GROW: i32 = SealFlags::GROW.bits() as i32;
pub const F_SEAL_WRITE: i32 = SealFlags::WRITE.bits() as i32;

/// All four immutability + seal-lock seals required before `SealedMemfd::from_sealed_fd` will
/// trust an external file descriptor for shared zero-copy `&[u8]` mapping.
pub const REQUIRED_IMMUTABLE_SEALS: i32 =
    F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE;

#[cfg(target_os = "linux")]
const REQUIRED_SEAL_FLAGS: SealFlags = SealFlags::SEAL
    .union(SealFlags::SHRINK)
    .union(SealFlags::GROW)
    .union(SealFlags::WRITE);

// ============================================================
// `MappedBytes`: Zero-Copy `mmap` or Owned `Vec<u8>` Buffer
// ============================================================
pub enum MappedBytes {
    Owned(Vec<u8>),
    Mapped(Mmap),
}

impl MappedBytes {
    #[inline]
    pub fn from_vec(v: Vec<u8>) -> Self {
        MappedBytes::Owned(v)
    }

    #[inline]
    pub fn is_mmap_backed(&self) -> bool {
        matches!(self, MappedBytes::Mapped(_))
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            MappedBytes::Owned(v) => v.as_slice(),
            MappedBytes::Mapped(m) => m.as_ref(),
        }
    }

    /// Open a file from disk, using shared read-only zero-copy `mmap(PROT_READ, MAP_SHARED)` for
    /// regular files `>= 4096` bytes and falling back to `read_to_end` for tiny (`< 4 KiB`),
    /// empty (`0`-byte), or non-mappable special files.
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
            return Ok(MappedBytes::Owned(Vec::new()));
        }

        let len = usize::try_from(file_len).map_err(|_| {
            LinkError::Parse(format!("{}: file size {file_len} exceeds usize", ctx()))
        })?;

        if file_len >= MMAP_MIN_FILE_SIZE {
            // SAFETY: Mapping an open, non-empty regular input file read-only (`PROT_READ, MAP_SHARED`).
            if let Ok(mmap) = unsafe { MmapOptions::new().len(len).map(&file) } {
                return Ok(MappedBytes::Mapped(mmap));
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
            MappedBytes::Mapped(m) => write!(f, "MappedBytes::Mapped(len={})", m.len()),
        }
    }
}

// ============================================================
// `SealedMemfd`: Kernel-Verified Immutable `memfd` Buffer
// ============================================================
/// An anonymous Linux `memfd` verified at the kernel boundary via `fcntl(F_GET_SEALS)` to carry
/// `F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE` and mapped zero-copy with `PROT_READ, MAP_SHARED`.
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
        let cname = CString::new(clean_name).expect("NUL bytes filtered");

        let owned_fd = memfd_create(
            cname.as_c_str(),
            MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
        )
        .map_err(|e| LinkError::Io(format!("memfd_create({name})"), io::Error::from(e)))?;

        if !bytes.is_empty() {
            ftruncate(&owned_fd, bytes.len() as u64)
                .map_err(|e| LinkError::Io(format!("ftruncate memfd({name})"), io::Error::from(e)))?;
            let mut file = File::from(owned_fd);
            file.write_all(bytes)
                .map_err(|e| LinkError::Io(format!("write memfd({name})"), e))?;
            fcntl_add_seals(&file, SealFlags::SEAL | REQUIRED_SEAL_FLAGS).map_err(|e| {
                LinkError::Io(format!("fcntl(F_ADD_SEALS, {name})"), io::Error::from(e))
            })?;
            Self::from_sealed_fd(OwnedFd::from(file))
        } else {
            fcntl_add_seals(&owned_fd, SealFlags::SEAL | REQUIRED_SEAL_FLAGS).map_err(|e| {
                LinkError::Io(format!("fcntl(F_ADD_SEALS, {name})"), io::Error::from(e))
            })?;
            Self::from_sealed_fd(owned_fd)
        }
    }

    /// Adversarially verify that `fd` is a sealed Linux `memfd` carrying at least
    /// `F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE` before mapping it `PROT_READ, MAP_SHARED`.
    #[cfg(target_os = "linux")]
    pub fn from_sealed_fd(fd: OwnedFd) -> Result<Self, LinkError> {
        let seals = fcntl_get_seals(&fd)
            .map_err(|e| LinkError::Io("fcntl(F_GET_SEALS)".to_string(), io::Error::from(e)))?;

        if !seals.contains(REQUIRED_SEAL_FLAGS) {
            return Err(LinkError::Parse(format!(
                "rejected unsealed or partially-sealed memfd: seals=0x{:x}, required F_SEAL_SEAL|F_SEAL_SHRINK|F_SEAL_GROW|F_SEAL_WRITE (0x{REQUIRED_IMMUTABLE_SEALS:x})",
                seals.bits()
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
            // SAFETY: `fd` is kernel-sealed against shrink, grow, and write (`F_SEAL_SHRINK |
            // F_SEAL_GROW | F_SEAL_WRITE`), guaranteeing zero active writable `MAP_SHARED`
            // mappings and immutable contents/length for the lifetime of the process.
            let mmap = unsafe { MmapOptions::new().len(len).map(&file) }
                .map_err(|e| LinkError::Io("mmap(sealed_memfd)".to_string(), e))?;
            MappedBytes::Mapped(mmap)
        };

        Ok(Self {
            fd: OwnedFd::from(file),
            mapping: Arc::new(mapped),
        })
    }

    #[inline]
    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    #[cfg(target_os = "linux")]
    pub fn seals(&self) -> Result<i32, LinkError> {
        fcntl_get_seals(&self.fd)
            .map(|s| s.bits() as i32)
            .map_err(|e| LinkError::Io("fcntl(F_GET_SEALS)".to_string(), io::Error::from(e)))
    }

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

    fn make_raw_memfd_with_seals(payload: &[u8], seals: SealFlags) -> OwnedFd {
        let fd = memfd_create(
            c"unit_test_memfd",
            MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
        )
        .unwrap();
        let mut f = File::from(fd);
        f.write_all(payload).unwrap();
        if !seals.is_empty() {
            fcntl_add_seals(&f, seals).unwrap();
        }
        OwnedFd::from(f)
    }

    #[test]
    fn test_from_sealed_fd_rejects_unsealed_and_partially_sealed_memfds() {
        let unsealed = make_raw_memfd_with_seals(b"hello", SealFlags::empty());
        assert!(SealedMemfd::from_sealed_fd(unsealed).is_err());

        let write_only = make_raw_memfd_with_seals(b"hello", SealFlags::WRITE);
        assert!(SealedMemfd::from_sealed_fd(write_only).is_err());

        let size_only = make_raw_memfd_with_seals(b"hello", SealFlags::SHRINK | SealFlags::GROW);
        assert!(SealedMemfd::from_sealed_fd(size_only).is_err());

        let no_grow = make_raw_memfd_with_seals(
            b"hello",
            SealFlags::SEAL | SealFlags::SHRINK | SealFlags::WRITE,
        );
        assert!(SealedMemfd::from_sealed_fd(no_grow).is_err());

        let no_seal_lock = make_raw_memfd_with_seals(
            b"hello",
            SealFlags::SHRINK | SealFlags::GROW | SealFlags::WRITE,
        );
        assert!(SealedMemfd::from_sealed_fd(no_seal_lock).is_err());

        let valid = make_raw_memfd_with_seals(b"sealed_ok", REQUIRED_SEAL_FLAGS);
        let accepted = SealedMemfd::from_sealed_fd(valid).expect("all 4 required seals present");
        assert_eq!(accepted.as_bytes(), b"sealed_ok");
        assert!(accepted.mapped_bytes().is_mmap_backed());

        let empty_valid = make_raw_memfd_with_seals(b"", REQUIRED_SEAL_FLAGS);
        let empty_accepted =
            SealedMemfd::from_sealed_fd(empty_valid).expect("0-byte sealed memfd avoids mmap EINVAL");
        assert!(empty_accepted.is_empty());
        assert!(!empty_accepted.mapped_bytes().is_mmap_backed());
    }
}

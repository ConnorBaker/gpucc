//! Audited zero-copy read-only `mmap` blob backing for [`crate::vfs_hash::VfsBlob`].
//!
//! This is the **only** module in `gpucc-driver` permitted to use `unsafe` (`#![allow(unsafe_code)]`),
//! confining `unsafe` strictly to shared read-only `memmap2::MmapOptions::map` on open regular
//! files `>= 16 KiB` (`16,384` bytes).

#![allow(unsafe_code)]

use std::borrow::Borrow;
use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::ops::Deref;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::Arc;

use memmap2::{Mmap, MmapOptions};

/// Minimum regular-file size (`16 KiB`) mapped zero-copy via `mmap(2)` instead of `read(2)`.
pub const VFS_MMAP_MIN_FILE_SIZE: u64 = 16_384;

/// Immutable byte backing for a [`crate::vfs_hash::VfsBlob`]: either an inline heap slice
/// (`< 16 KiB`, virtual overlays, pipes, or special files) or a shared zero-copy `Arc<Mmap>`.
#[derive(Clone)]
pub enum VfsBytes {
    Inline(Arc<[u8]>),
    Mapped(Arc<Mmap>),
}

impl VfsBytes {
    #[inline]
    pub fn from_slice(bytes: &[u8]) -> Self {
        Self::Inline(Arc::from(bytes))
    }

    #[inline]
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self::Inline(Arc::from(bytes))
    }

    #[inline]
    pub fn is_mmap_backed(&self) -> bool {
        matches!(self, Self::Mapped(_))
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline(b) => b,
            Self::Mapped(m) => m.as_ref(),
        }
    }
}

impl Deref for VfsBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for VfsBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Borrow<[u8]> for VfsBytes {
    #[inline]
    fn borrow(&self) -> &[u8] {
        self.as_slice()
    }
}

impl PartialEq for VfsBytes {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for VfsBytes {}

impl fmt::Debug for VfsBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Inline(b) => write!(f, "VfsBytes::Inline(len={})", b.len()),
            Self::Mapped(m) => write!(f, "VfsBytes::Mapped(len={})", m.len()),
        }
    }
}

/// Open `path` live from disk, returning zero-copy `VfsBytes::Mapped(Arc<Mmap>)` (plus its
/// `(dev, ino)` identity) for regular files `>= 16 KiB` and falling back to `VfsBytes::Inline`
/// for smaller files, `0`-byte files, pipes/FIFOs, or non-mappable filesystems.
pub(crate) fn open_vfs_bytes(path: &Path) -> io::Result<(VfsBytes, Option<(u64, u64)>)> {
    let mut file = File::open(path)?;
    let meta = file.metadata()?;

    if !meta.file_type().is_file() {
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;
        return Ok((VfsBytes::from_vec(buf), None));
    }

    let file_len = meta.len();
    if file_len == 0 {
        return Ok((VfsBytes::from_slice(&[]), None));
    }

    let is_immutable_file =
        meta.permissions().readonly() || path.starts_with(Path::new("/nix/store"));
    if is_immutable_file
        && file_len >= VFS_MMAP_MIN_FILE_SIZE
        && let Ok(len) = usize::try_from(file_len)
    {
        // SAFETY: Mapping an open, non-empty read-only/Nix-store regular file (`PROT_READ`).
        // Writable build-tree files fall back to `Inline(Arc<[u8]>)` below so concurrent
        // in-place `O_TRUNC` overwrites can never trigger `SIGBUS` on surviving `VfsBlob` handles.
        if let Ok(mmap) = unsafe { MmapOptions::new().len(len).map(&file) } {
            #[cfg(unix)]
            let file_id = Some((meta.dev(), meta.ino()));
            #[cfg(not(unix))]
            let file_id = None;
            return Ok((VfsBytes::Mapped(Arc::new(mmap)), file_id));
        }
    }

    let cap = usize::try_from(file_len).unwrap_or(0);
    let mut buf = Vec::with_capacity(cap);
    file.read_to_end(&mut buf)?;
    Ok((VfsBytes::from_vec(buf), None))
}

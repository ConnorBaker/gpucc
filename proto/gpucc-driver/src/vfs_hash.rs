//! Deterministic 128-bit Content-Hashed VFS & Transitive Include-Closure Cache.
//!
//! Uses a fixed domain-separated 128-bit key with SipHash-1-3 (128-bit output mode) over raw
//! file contents and transitive `#include` closures—never trusting `(path, mtime, size, ino)`
//! metadata alone. This makes the daemon VFS 100% immune to:
//! - Nix sandbox `/build/source` normalized `mtime == 1` collisions across identically-sized files;
//! - CMake `try_compile` / Autoconf `conftest.c` sub-millisecond in-place file overwrites on the
//!   exact same path and inode.

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

/// Fixed deterministic 128-bit key (`"gpucc_vfs_hash26"` in ASCII little-endian) for Nix
/// bit-reproducibility across builds and architectures.
const FIXED_SIP_K0: u64 = 0x6770_7563_635f_7666;
const FIXED_SIP_K1: u64 = 0x735f_6861_7368_3236;

/// 128-bit deterministic content digest.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ContentDigest128(pub [u8; 16]);

impl ContentDigest128 {
    pub const ZERO: Self = Self([0u8; 16]);

    #[inline]
    pub const fn from_u64_pair(lo: u64, hi: u64) -> Self {
        let lo_b = lo.to_le_bytes();
        let hi_b = hi.to_le_bytes();
        Self([
            lo_b[0], lo_b[1], lo_b[2], lo_b[3], lo_b[4], lo_b[5], lo_b[6], lo_b[7], hi_b[0],
            hi_b[1], hi_b[2], hi_b[3], hi_b[4], hi_b[5], hi_b[6], hi_b[7],
        ])
    }

    #[inline]
    pub const fn as_u64_pair(self) -> (u64, u64) {
        let b = self.0;
        let lo = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let hi = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
        (lo, hi)
    }

    #[inline]
    pub const fn to_u128(self) -> u128 {
        u128::from_le_bytes(self.0)
    }

    pub fn to_hex(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(32);
        for &byte in &self.0 {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
        out
    }

    /// Lower 64 bits formatted as 16 lowercase hex chars (e.g. for deterministic `__nv_module_id`).
    pub fn low64_hex(self) -> String {
        let (lo, _) = self.as_u64_pair();
        format!("{lo:016x}")
    }
}

impl fmt::Debug for ContentDigest128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ContentDigest128({})", self.to_hex())
    }
}

impl fmt::Display for ContentDigest128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Pure-Rust zero-`unsafe` streaming SipHash-1-3 with 128-bit output (`c = 1, d = 3`, Aumasson &
/// Bernstein 128-bit finalization mode `v1 ^= 0xee`).
#[derive(Clone)]
pub struct SipHasher13_128 {
    v0: u64,
    v1: u64,
    v2: u64,
    v3: u64,
    tail: [u8; 8],
    tail_len: usize,
    total_len: usize,
}

impl Default for SipHasher13_128 {
    fn default() -> Self {
        Self::new()
    }
}

impl SipHasher13_128 {
    #[inline]
    pub const fn new() -> Self {
        Self::with_keys(FIXED_SIP_K0, FIXED_SIP_K1)
    }

    #[inline]
    pub const fn with_keys(k0: u64, k1: u64) -> Self {
        Self {
            v0: k0 ^ 0x736f_6d65_7073_6575,
            v1: k1 ^ (0x646f_7261_6e64_6f6d ^ 0xee),
            v2: k0 ^ 0x6c79_6765_6e65_7261,
            v3: k1 ^ 0x7465_6462_7974_6573,
            tail: [0u8; 8],
            tail_len: 0,
            total_len: 0,
        }
    }

    #[inline]
    fn sip_round(v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64) {
        *v0 = v0.wrapping_add(*v1);
        *v1 = v1.rotate_left(13);
        *v1 ^= *v0;
        *v0 = v0.rotate_left(32);

        *v2 = v2.wrapping_add(*v3);
        *v3 = v3.rotate_left(16);
        *v3 ^= *v2;

        *v0 = v0.wrapping_add(*v3);
        *v3 = v3.rotate_left(21);
        *v3 ^= *v0;

        *v2 = v2.wrapping_add(*v1);
        *v1 = v1.rotate_left(17);
        *v1 ^= *v2;
        *v2 = v2.rotate_left(32);
    }

    #[inline]
    fn compress_word(&mut self, m: u64) {
        self.v3 ^= m;
        Self::sip_round(&mut self.v0, &mut self.v1, &mut self.v2, &mut self.v3);
        self.v0 ^= m;
    }

    pub fn update(&mut self, mut bytes: &[u8]) {
        self.total_len = self.total_len.wrapping_add(bytes.len());
        if self.tail_len > 0 {
            let needed = 8 - self.tail_len;
            if bytes.len() < needed {
                self.tail[self.tail_len..self.tail_len + bytes.len()].copy_from_slice(bytes);
                self.tail_len += bytes.len();
                return;
            }
            self.tail[self.tail_len..8].copy_from_slice(&bytes[..needed]);
            let word = u64::from_le_bytes(self.tail);
            self.compress_word(word);
            self.tail_len = 0;
            bytes = &bytes[needed..];
        }

        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            self.compress_word(word);
        }

        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.tail[..rem.len()].copy_from_slice(rem);
            self.tail_len = rem.len();
        }
    }

    #[inline]
    pub fn update_u64(&mut self, val: u64) {
        self.update(&val.to_le_bytes());
    }

    #[inline]
    pub fn update_u32(&mut self, val: u32) {
        self.update(&val.to_le_bytes());
    }

    #[inline]
    pub fn update_len_prefixed(&mut self, bytes: &[u8]) {
        self.update_u64(bytes.len() as u64);
        self.update(bytes);
    }

    pub fn finalize(mut self) -> ContentDigest128 {
        let mut last = ((self.total_len as u64) & 0xff) << 56;
        for i in 0..self.tail_len {
            last |= (self.tail[i] as u64) << (i * 8);
        }
        self.compress_word(last);

        self.v2 ^= 0xee;
        for _ in 0..3 {
            Self::sip_round(&mut self.v0, &mut self.v1, &mut self.v2, &mut self.v3);
        }
        let lo = self.v0 ^ self.v1 ^ self.v2 ^ self.v3;

        self.v1 ^= 0xdd;
        for _ in 0..3 {
            Self::sip_round(&mut self.v0, &mut self.v1, &mut self.v2, &mut self.v3);
        }
        let hi = self.v0 ^ self.v1 ^ self.v2 ^ self.v3;

        ContentDigest128::from_u64_pair(lo, hi)
    }
}

/// Compute deterministic 128-bit digest over raw bytes.
#[inline]
pub fn hash128_bytes(bytes: &[u8]) -> ContentDigest128 {
    let mut h = SipHasher13_128::new();
    h.update(bytes);
    h.finalize()
}

/// Compute domain-separated deterministic 128-bit digest (`H(domain || len || payload)`).
#[inline]
pub fn hash128_domain(domain: &[u8], payload: &[u8]) -> ContentDigest128 {
    let mut h = SipHasher13_128::new();
    h.update_len_prefixed(domain);
    h.update_len_prefixed(payload);
    h.finalize()
}

/// Deduplicated immutable file blob stored in the content-addressed VFS arena.
#[derive(Debug, Clone)]
pub struct VfsBlob {
    pub digest: ContentDigest128,
    pub bytes: Arc<[u8]>,
}

/// One resolved `#include` dependency participating in a TU's transitive include-closure digest.
#[derive(Debug, Clone)]
pub struct ClosureIncludeInput {
    /// Logical include spelling or canonicalized path (scrubbed of ephemeral build dirs if mapped).
    pub logical_name: String,
    /// Search tier ordinal (`0 = quote/local`, `1 = -iquote`, `2 = -I`, `3 = -isystem`, `4 = builtin`, `5 = -idirafter`).
    pub include_tier: u8,
    /// Filesystem path to read live bytes from (never cached by `mtime`!).
    pub path: PathBuf,
}

/// Telemetry counters for verifying content deduplication and zero stale `mtime` hits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VfsStats {
    pub files_read: u64,
    pub unique_blobs: usize,
    pub blob_dedup_hits: u64,
    pub closure_cache_hits: u64,
    pub closure_cache_misses: u64,
}

#[derive(Default)]
struct VfsInner {
    /// Content-addressed blob store keyed **exclusively** by 128-bit content digest.
    blobs_by_digest: HashMap<ContentDigest128, Arc<VfsBlob>>,
    /// Cached TU artifacts (e.g. preprocessed token stream or `.o` output) keyed strictly by
    /// 128-bit transitive closure digest `(abi_digest, root_bytes_digest, include_closure_digests)`.
    closure_artifacts: HashMap<ContentDigest128, Arc<[u8]>>,
    files_read: u64,
    blob_dedup_hits: u64,
    closure_cache_hits: u64,
    closure_cache_misses: u64,
}

/// Thread-safe content-hashed VFS cache shared across concurrent micro-batch compilation waves.
#[derive(Clone, Default)]
pub struct ContentHashedVfs {
    inner: Arc<RwLock<VfsInner>>,
}

impl ContentHashedVfs {
    pub fn new() -> Self {
        Self::default()
    }

    /// Read `path` directly from disk and intern its bytes by 128-bit content hash.
    ///
    /// Never short-circuits on `(path, mtime, size, ino)` metadata, guaranteeing 100% immunity to
    /// Nix `/build/source` `mtime == 1` collisions and CMake `try_compile` same-path overwrites.
    pub fn ingest_file(&self, path: &Path) -> io::Result<Arc<VfsBlob>> {
        let raw = fs::read(path)?;
        Ok(self.ingest_bytes(&raw))
    }

    /// Intern an in-memory byte slice into the content-addressed blob pool.
    pub fn ingest_bytes(&self, bytes: &[u8]) -> Arc<VfsBlob> {
        let digest = hash128_domain(b"gpucc.vfs.blob.v1", bytes);
        let mut guard = self.inner.write().expect("VFS lock poisoned");
        guard.files_read += 1;
        if let Some(existing) = guard.blobs_by_digest.get(&digest).cloned() {
            guard.blob_dedup_hits += 1;
            return existing;
        }
        let blob = Arc::new(VfsBlob {
            digest,
            bytes: Arc::from(bytes),
        });
        guard.blobs_by_digest.insert(digest, Arc::clone(&blob));
        blob
    }

    /// Compute the deterministic 128-bit Merkle digest over a TU's live root file bytes, all
    /// live transitive `#include` header bytes, and its preprocessor/ABI flags digest.
    pub fn compute_tu_closure_digest(
        &self,
        root_path: &Path,
        includes: &[ClosureIncludeInput],
        abi_and_pp_digest: ContentDigest128,
    ) -> io::Result<ContentDigest128> {
        let root_blob = self.ingest_file(root_path)?;
        let mut inc_entries = Vec::with_capacity(includes.len());
        for inc in includes {
            let blob = self.ingest_file(&inc.path)?;
            inc_entries.push((inc.include_tier, inc.logical_name.as_str(), blob.digest));
        }
        Ok(Self::fold_closure_digest(
            root_blob.digest,
            &inc_entries,
            abi_and_pp_digest,
        ))
    }

    /// Pure function folding `(root_digest, ordered_include_digests, abi_and_pp_digest)` into a
    /// 128-bit transitive closure digest.
    pub fn fold_closure_digest(
        root_digest: ContentDigest128,
        includes: &[(u8, &str, ContentDigest128)],
        abi_and_pp_digest: ContentDigest128,
    ) -> ContentDigest128 {
        let mut h = SipHasher13_128::new();
        h.update_len_prefixed(b"gpucc.vfs.tu_closure.v1");
        h.update(&abi_and_pp_digest.0);
        h.update(&root_digest.0);
        h.update_u64(includes.len() as u64);
        for &(tier, logical_name, digest) in includes {
            h.update(&[tier]);
            h.update_len_prefixed(logical_name.as_bytes());
            h.update(&digest.0);
        }
        h.finalize()
    }

    /// Look up a cached compiled/preprocessed artifact by its 128-bit closure digest.
    pub fn get_closure_artifact(&self, closure_digest: ContentDigest128) -> Option<Arc<[u8]>> {
        let mut guard = self.inner.write().expect("VFS lock poisoned");
        if let Some(hit) = guard.closure_artifacts.get(&closure_digest).cloned() {
            guard.closure_cache_hits += 1;
            Some(hit)
        } else {
            guard.closure_cache_misses += 1;
            None
        }
    }

    /// Insert an artifact under its exact 128-bit transitive closure digest.
    pub fn put_closure_artifact(&self, closure_digest: ContentDigest128, artifact: Vec<u8>) {
        let mut guard = self.inner.write().expect("VFS lock poisoned");
        guard
            .closure_artifacts
            .insert(closure_digest, Arc::from(artifact));
    }

    pub fn stats(&self) -> VfsStats {
        let guard = self.inner.read().expect("VFS lock poisoned");
        VfsStats {
            files_read: guard.files_read,
            unique_blobs: guard.blobs_by_digest.len(),
            blob_dedup_hits: guard.blob_dedup_hits,
            closure_cache_hits: guard.closure_cache_hits,
            closure_cache_misses: guard.closure_cache_misses,
        }
    }
}

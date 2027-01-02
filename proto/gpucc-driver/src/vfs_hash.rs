//! Deterministic 128-bit Content-Hashed VFS & Transitive Include-Closure Cache.
//!
//! Uses SIMD-accelerated `blake3` (truncating the 256-bit cryptographic digest to 128 bits) over
//! raw file contents and transitive `#include` closures—never trusting `(path, mtime, size, ino)`
//! metadata alone. This makes the daemon VFS 100% immune to:
//! - Nix sandbox `/build/source` normalized `mtime == 1` collisions across identically-sized files;
//! - CMake `try_compile` / Autoconf `conftest.c` sub-millisecond in-place file overwrites on the
//!   exact same path and inode.

use std::collections::hash_map::Entry;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use rustc_hash::FxHashMap;

use crate::mmap_blob::{VfsBytes, open_vfs_bytes};

/// Byte-length threshold (`128 KiB`) above which `blake3::Hasher::update_rayon` parallelizes the
/// canonical 1 KiB-chunk SIMD Merkle tree across Rayon workers.
pub const BLAKE3_RAYON_MIN_BYTES: usize = 131_072;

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

    #[inline]
    fn from_blake3(hash: blake3::Hash) -> Self {
        let bytes = hash.as_bytes();
        let mut out = [0u8; 16];
        out.copy_from_slice(&bytes[..16]);
        Self(out)
    }

    /// Compute the deterministic 128-bit `blake3` digest over a raw byte slice in one shot,
    /// dispatching to `blake3::Hasher::update_rayon` for inputs `>= 128 KiB`.
    #[inline]
    pub fn of_bytes(bytes: &[u8]) -> Self {
        if bytes.len() >= BLAKE3_RAYON_MIN_BYTES {
            let mut h = blake3::Hasher::new();
            h.update_rayon(bytes);
            Self::from_blake3(h.finalize())
        } else {
            Self::from_blake3(blake3::hash(bytes))
        }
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

/// Streaming SIMD-accelerated `blake3` hasher producing a 128-bit [`ContentDigest128`].
#[derive(Clone, Default)]
pub struct Blake3Hasher128(blake3::Hasher);

impl Blake3Hasher128 {
    #[inline]
    pub fn new() -> Self {
        Self(blake3::Hasher::new())
    }

    #[inline]
    pub fn update(&mut self, bytes: &[u8]) {
        if bytes.len() >= BLAKE3_RAYON_MIN_BYTES {
            self.0.update_rayon(bytes);
        } else {
            self.0.update(bytes);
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

    #[inline]
    pub fn finalize(self) -> ContentDigest128 {
        ContentDigest128::from_blake3(self.0.finalize())
    }
}

/// Compute deterministic 128-bit `blake3` digest over raw bytes.
#[inline]
pub fn hash128_bytes(bytes: &[u8]) -> ContentDigest128 {
    ContentDigest128::of_bytes(bytes)
}

/// Compute domain-separated deterministic 128-bit `blake3` digest (`H(len(domain) || domain || len(payload) || payload)`).
#[inline]
pub fn hash128_domain(domain: &[u8], payload: &[u8]) -> ContentDigest128 {
    let mut h = Blake3Hasher128::new();
    h.update_len_prefixed(domain);
    h.update_len_prefixed(payload);
    h.finalize()
}

/// Deduplicated immutable file blob stored in the content-addressed VFS arena.
#[derive(Debug, Clone)]
pub struct VfsBlob {
    pub digest: ContentDigest128,
    pub bytes: VfsBytes,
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
    /// Resident digests, not the number of paths or externally held blob handles.
    pub unique_blobs: usize,
    /// Digest hits, including the first sharing of a mapped blob across inodes.
    pub blob_dedup_hits: u64,
    pub closure_cache_hits: u64,
    pub closure_cache_misses: u64,
}

const SHARDS: usize = 32;
type Inode = (u64, u64);

#[derive(Default)]
struct InodeState {
    issued: AtomicU64,
    published: AtomicU64,
    digest: RwLock<Option<ContentDigest128>>,
}

struct InodeRead {
    slot: Arc<InodeState>,
    sequence: u64,
}

struct CachedBlob {
    blob: Arc<VfsBlob>,
    // Count inode slots, not callers' Arc handles or repeated reads of one inode.
    mapped_inodes: usize,
}

// Keep hot counters local to the shard and off neighboring shards' cache lines.
#[derive(Default)]
#[repr(align(64))]
struct VfsShard {
    blobs_by_digest: RwLock<FxHashMap<ContentDigest128, CachedBlob>>,
    blob_misses: AtomicU64,
    blob_dedup_hits: AtomicU64,
    closure_artifacts: RwLock<FxHashMap<ContentDigest128, Arc<[u8]>>>,
    closure_cache_hits: AtomicU64,
    closure_cache_misses: AtomicU64,
    /// Indexed by inode, independently of the two content-addressed maps above.
    mapped_inode_digests: RwLock<FxHashMap<Inode, Arc<InodeState>>>,
}

impl VfsShard {
    fn release_inode(&self, digest: ContentDigest128) {
        let mut blobs = self
            .blobs_by_digest
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let cached = blobs
            .get_mut(&digest)
            .expect("mapped inode owns its digest");
        if cached.mapped_inodes > 1 {
            cached.mapped_inodes -= 1;
        } else {
            blobs.remove(&digest);
        }
    }

    fn intern_blob(
        &self,
        digest: ContentDigest128,
        bytes: VfsBytes,
        add_inode: bool,
    ) -> Arc<VfsBlob> {
        if !add_inode {
            let blobs = self
                .blobs_by_digest
                .read()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(cached) = blobs.get(&digest)
                && (!cached.blob.bytes.is_mmap_backed() || bytes.is_mmap_backed())
            {
                self.blob_dedup_hits.fetch_add(1, Ordering::Relaxed);
                return Arc::clone(&cached.blob);
            }
        }

        // Recheck racing insertions and change the owner count under the same lock.
        let mut blobs = self
            .blobs_by_digest
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let cached = match blobs.entry(digest) {
            Entry::Occupied(entry) => {
                let cached = entry.into_mut();
                // A second inode or an inline caller must not depend on the first
                // inode's live mmap. Detach once, using the incoming verified bytes.
                if cached.blob.bytes.is_mmap_backed() {
                    let bytes = if bytes.is_mmap_backed() {
                        VfsBytes::from_slice(&bytes)
                    } else {
                        bytes
                    };
                    cached.blob = Arc::new(VfsBlob { digest, bytes });
                }
                self.blob_dedup_hits.fetch_add(1, Ordering::Relaxed);
                cached
            }
            Entry::Vacant(entry) => {
                self.blob_misses.fetch_add(1, Ordering::Relaxed);
                entry.insert(CachedBlob {
                    blob: Arc::new(VfsBlob { digest, bytes }),
                    mapped_inodes: 0,
                })
            }
        };
        cached.mapped_inodes += usize::from(add_inode);
        Arc::clone(&cached.blob)
    }
}

/// Thread-safe content-hashed VFS cache shared across concurrent micro-batch compilation waves.
#[derive(Clone, Default)]
pub struct ContentHashedVfs {
    shards: Arc<[VfsShard; SHARDS]>,
}

impl ContentHashedVfs {
    pub fn new() -> Self {
        Self::default()
    }

    fn shard(&self, digest: ContentDigest128) -> &VfsShard {
        &self.shards[digest.0[0] as usize & (SHARDS - 1)]
    }

    fn begin_inode_read(&self, key: Inode) -> InodeRead {
        let map = &self.shards[key.1 as usize & (SHARDS - 1)].mapped_inode_digests;
        let existing = map
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned();
        let slot = existing.unwrap_or_else(|| {
            let mut slots = map.write().unwrap_or_else(|e| e.into_inner());
            Arc::clone(slots.entry(key).or_default())
        });
        // Reserve the read order before inspecting mapped bytes. Hashing can run
        // other Rayon jobs; do not hold any VFS locks across it.
        let sequence = slot.issued.fetch_add(1, Ordering::Relaxed);
        InodeRead { slot, sequence }
    }

    /// Read `path` from disk and intern its bytes by 128-bit content hash, never
    /// short-circuiting on `(path, mtime, size, ino)` metadata.
    ///
    /// Read-only and Nix-store files `>= 16 KiB` may be mapped zero-copy and must
    /// remain immutable while mapped. A digest shared across inodes is detached
    /// from the original mapping; previously returned handles are not changed.
    pub fn ingest_file(&self, path: &Path) -> io::Result<Arc<VfsBlob>> {
        let (vfs_bytes, mapped_inode) = open_vfs_bytes(path)?;
        let read = mapped_inode.map(|key| self.begin_inode_read(key));
        Ok(self.intern_vfs_bytes(vfs_bytes, read))
    }

    /// Intern an in-memory byte slice into the content-addressed blob pool.
    pub fn ingest_bytes(&self, bytes: &[u8]) -> Arc<VfsBlob> {
        self.intern_vfs_bytes(VfsBytes::from_slice(bytes), None)
    }

    fn intern_vfs_bytes(&self, vfs_bytes: VfsBytes, read: Option<InodeRead>) -> Arc<VfsBlob> {
        let digest = hash128_domain(b"gpucc.vfs.blob.v1", &vfs_bytes);
        let shard = self.shard(digest);
        let Some(InodeRead { slot, sequence }) = read else {
            return shard.intern_blob(digest, vfs_bytes, false);
        };

        // Lock order: one inode slot, then at most one blob shard. The inode
        // map was released before hashing. No blob operation takes an inode lock.
        let current = slot.digest.read().unwrap_or_else(|e| e.into_inner());
        if *current == Some(digest) {
            slot.published.fetch_max(sequence, Ordering::Relaxed);
            return shard.intern_blob(digest, vfs_bytes, false);
        }
        drop(current);
        let mut current = slot.digest.write().unwrap_or_else(|e| e.into_inner());
        let superseded = slot.published.fetch_max(sequence, Ordering::Relaxed) > sequence;
        if *current == Some(digest) {
            return shard.intern_blob(digest, vfs_bytes, false);
        }
        if superseded {
            // A later read already published a different version. Honor this
            // caller's snapshot without evicting or re-publishing either version.
            shard.blob_misses.fetch_add(1, Ordering::Relaxed);
            return Arc::new(VfsBlob {
                digest,
                bytes: vfs_bytes,
            });
        }
        if let Some(previous) = current.replace(digest) {
            // release_inode returns with no blob lock held, even on a shard collision.
            self.shard(previous).release_inode(previous);
        }
        shard.intern_blob(digest, vfs_bytes, true)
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
        let mut h = Blake3Hasher128::new();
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
        let shard = self.shard(closure_digest);
        let hit = shard
            .closure_artifacts
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&closure_digest)
            .cloned();
        if hit.is_some() {
            shard.closure_cache_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            shard.closure_cache_misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    /// Insert an artifact under its exact 128-bit transitive closure digest.
    pub fn put_closure_artifact(&self, closure_digest: ContentDigest128, artifact: Vec<u8>) {
        let artifact = Arc::from(artifact);
        self.shard(closure_digest)
            .closure_artifacts
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(closure_digest, artifact);
    }

    /// Exact once writers and readers quiesce; concurrent operations may span this snapshot.
    pub fn stats(&self) -> VfsStats {
        let mut stats = VfsStats::default();
        for shard in self.shards.iter() {
            stats.unique_blobs += shard
                .blobs_by_digest
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .len();
            // Sample hits once so a racing hit cannot outnumber reads.
            let hits = shard.blob_dedup_hits.load(Ordering::Relaxed);
            stats.files_read += hits + shard.blob_misses.load(Ordering::Relaxed);
            stats.blob_dedup_hits += hits;
            stats.closure_cache_hits += shard.closure_cache_hits.load(Ordering::Relaxed);
            stats.closure_cache_misses += shard.closure_cache_misses.load(Ordering::Relaxed);
        }
        stats
    }
}

#[test]
fn concurrent_versions_of_one_inode_leave_no_evicted_blobs() {
    use std::sync::Barrier;
    use std::thread;

    const THREADS: usize = 16;
    const VERSIONS: usize = 256;
    let vfs = ContentHashedVfs::new();
    let gate = Barrier::new(THREADS);
    let inode = (1, 42);
    // Simulate distinct snapshots arriving together without modifying a live mmap.
    thread::scope(|scope| {
        for worker in 0..THREADS {
            let vfs = &vfs;
            let gate = &gate;
            scope.spawn(move || {
                gate.wait();
                for step in 0..VERSIONS {
                    let version = (step * THREADS + worker).to_le_bytes();
                    let read = vfs.begin_inode_read(inode);
                    let blob = vfs.intern_vfs_bytes(VfsBytes::from_slice(&version), Some(read));
                    assert_eq!(&*blob.bytes, &version);
                }
            });
        }
    });
    let last = vfs.intern_vfs_bytes(
        VfsBytes::from_slice(b"last"),
        Some(vfs.begin_inode_read(inode)),
    );
    assert!(Arc::ptr_eq(&last, &vfs.ingest_bytes(b"last")));
    assert_eq!(
        vfs.stats(),
        VfsStats {
            files_read: (THREADS * VERSIONS + 2) as u64,
            unique_blobs: 1,
            blob_dedup_hits: 1,
            ..VfsStats::default()
        }
    );
}

#[test]
fn delayed_snapshot_cannot_roll_back_a_newer_inode_read() {
    let vfs = ContentHashedVfs::new();
    let inode = (1, 100);
    let begin = || Some(vfs.begin_inode_read(inode));
    let publish = |bytes: &[u8], read| vfs.intern_vfs_bytes(VfsBytes::from_slice(bytes), read);

    let first = publish(b"A", begin());
    let delayed_a = begin();
    let current = publish(b"B", begin());
    // Model a paused reader resuming after B was published, without writing to
    // a live mmap. Its result is still its own snapshot, not the current B.
    let snapshot = publish(b"A", delayed_a);
    assert_eq!(snapshot.digest, first.digest);
    assert_eq!(&*snapshot.bytes, b"A");
    assert_eq!(vfs.stats().unique_blobs, 1);
    assert!(Arc::ptr_eq(&current, &publish(b"B", begin())));

    // A later *hit* on B also supersedes an intervening delayed A (B/A/B).
    let delayed_a = begin();
    assert!(Arc::ptr_eq(&current, &publish(b"B", begin())));
    assert_eq!(&*publish(b"A", delayed_a).bytes, b"A");
    assert!(Arc::ptr_eq(&current, &publish(b"B", begin())));
    assert_eq!(
        vfs.stats(),
        VfsStats {
            files_read: 7,
            unique_blobs: 1,
            blob_dedup_hits: 3,
            ..VfsStats::default()
        }
    );
}

#[test]
fn opposite_inode_swaps_with_same_and_different_blob_shards() {
    use std::sync::Barrier;
    use std::thread;

    const SWAPS: usize = 512;
    for same_shard in [true, false] {
        let vfs = ContentHashedVfs::new();
        let shard = |bytes: &[u8]| vfs.shard(hash128_domain(b"gpucc.vfs.blob.v1", bytes));
        let a = [0u8];
        let b = (1..=u8::MAX)
            .map(|n| [n])
            .find(|b| std::ptr::eq(shard(&a), shard(b)) == same_shard)
            .unwrap();
        let versions = [a, b];
        // Distinct inodes deliberately collide in the inode index as well.
        let ingest = |worker: usize, step: usize| {
            let read = vfs.begin_inode_read((1, (100 + worker * SHARDS) as u64));
            let bytes = &versions[(step + worker) % 2];
            let blob = vfs.intern_vfs_bytes(VfsBytes::from_slice(bytes), Some(read));
            assert_eq!(&*blob.bytes, bytes);
            blob
        };
        ingest(0, 0);
        ingest(1, 0);
        let gate = Barrier::new(3);
        thread::scope(|scope| {
            for worker in 0..2 {
                let gate = &gate;
                scope.spawn(move || {
                    gate.wait();
                    for step in 1..=SWAPS {
                        ingest(worker, step);
                    }
                });
            }
            gate.wait();
            for _ in 0..SWAPS {
                let stats = vfs.stats();
                assert!(stats.blob_dedup_hits + stats.unique_blobs as u64 <= stats.files_read);
            }
        });
        let stats = vfs.stats();
        assert_eq!(stats.files_read, (2 * (SWAPS + 1)) as u64);
        assert_eq!(stats.unique_blobs, 2);
        for (worker, bytes) in versions.iter().enumerate() {
            let active = ingest(worker, SWAPS);
            assert!(Arc::ptr_eq(&active, &vfs.ingest_bytes(bytes)));
        }
        assert_eq!(vfs.stats().blob_dedup_hits, stats.blob_dedup_hits + 4);
        ingest(0, SWAPS + 1);
        assert_eq!(vfs.stats().unique_blobs, 1);
    }
}

#![forbid(unsafe_code)]

use std::fs::{self, File};
use std::os::unix::fs::{FileExt, MetadataExt, PermissionsExt};
use std::path::PathBuf;
use std::sync::{Arc, Barrier, Weak};
use std::thread;
use std::time::{Duration, Instant, UNIX_EPOCH};

use gpucc_driver::{
    ContentDigest128, ContentHashedVfs, VFS_MMAP_MIN_FILE_SIZE, VfsBlob, VfsStats, hash128_domain,
};

fn closure(header: ContentDigest128) -> ContentDigest128 {
    ContentHashedVfs::fold_closure_digest(
        ContentDigest128::ZERO,
        &[(2, "config.h", header)],
        ContentDigest128::ZERO,
    )
}

struct OverwrittenHeader {
    path: PathBuf,
    old: Weak<VfsBlob>,
    new: Vec<u8>,
}

impl Drop for OverwrittenHeader {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn overwrite_header(vfs: &ContentHashedVfs, id: u8) -> OverwrittenHeader {
    let path = std::env::temp_dir().join(format!("gpucc-vfs-{}-{id}.h", std::process::id()));
    let file = File::create_new(&path).unwrap();
    let old = vec![id; VFS_MMAP_MIN_FILE_SIZE as usize];
    let new = vec![id + 128; old.len()];
    let mtime = UNIX_EPOCH + Duration::from_secs(1);
    file.write_all_at(&old, 0).unwrap();
    file.set_modified(mtime).unwrap();
    file.set_permissions(fs::Permissions::from_mode(0o444))
        .unwrap();
    let before = file.metadata().unwrap();

    // Record the mapped inode, but dedup onto an inline blob. This drops the temporary
    // mmap before the overwrite, so we never modify a file with a live mapping.
    let old = vfs.ingest_bytes(&old);
    assert!(Arc::ptr_eq(&old, &vfs.ingest_file(&path).unwrap()));
    vfs.put_closure_artifact(closure(old.digest), b"stale".to_vec());

    file.write_all_at(&new, 0).unwrap();
    file.set_modified(mtime).unwrap();
    let after = fs::metadata(&path).unwrap();
    assert_eq!((before.dev(), before.ino()), (after.dev(), after.ino()));
    assert_eq!(before.len(), after.len());
    assert_eq!(before.modified().unwrap(), mtime);
    assert_eq!(after.modified().unwrap(), mtime);
    OverwrittenHeader {
        path,
        old: Arc::downgrade(&old),
        new,
    }
}

#[test]
fn concurrent_cached_headers_closures_and_same_inode_evictions() {
    const THREADS: usize = 16;
    const PAIRS_PER_THREAD: usize = 4_000;
    const HEADERS: usize = 256;
    const OVERWRITES: usize = THREADS / 2;

    let vfs = ContentHashedVfs::new();
    let headers: Vec<_> = (0..HEADERS)
        .map(|id| {
            let bytes = format!("#define HEADER_{id} {id}\n").into_bytes();
            let blob = vfs.ingest_bytes(&bytes);
            let key = closure(blob.digest);
            vfs.put_closure_artifact(key, bytes);
            (blob, key)
        })
        .collect();
    let overwritten: Vec<_> = (0..OVERWRITES)
        .map(|id| overwrite_header(&vfs, id as u8))
        .collect();

    let gate = Barrier::new(THREADS + 1);
    let start = thread::scope(|scope| {
        for worker in 0..THREADS {
            let vfs = vfs.clone();
            let headers = &headers;
            let probe = &overwritten[worker % OVERWRITES];
            let gate = &gate;
            scope.spawn(move || {
                gate.wait();
                gate.wait();
                for step in 0..PAIRS_PER_THREAD {
                    let (expected, key) = &headers[(step + worker * 17) % HEADERS];
                    let hit = vfs.ingest_bytes(&expected.bytes);
                    assert!(Arc::ptr_eq(expected, &hit));
                    assert_eq!(&*vfs.get_closure_artifact(*key).unwrap(), &*expected.bytes);

                    // Two readers per overwritten inode race to publish the new mapping.
                    if step == PAIRS_PER_THREAD / 2 {
                        let fresh = vfs.ingest_file(&probe.path).unwrap();
                        assert!(fresh.bytes.is_mmap_backed());
                        assert_eq!(&*fresh.bytes, probe.new.as_slice());
                        assert_eq!(
                            fresh.digest,
                            hash128_domain(b"gpucc.vfs.blob.v1", &probe.new)
                        );
                        assert!(vfs.get_closure_artifact(closure(fresh.digest)).is_none());
                    }
                }
            });
        }
        gate.wait(); // Exclude thread creation from the timed region.
        let start = Instant::now();
        gate.wait();
        start
    });
    let elapsed = start.elapsed();
    let pairs = (THREADS * PAIRS_PER_THREAD) as u64;
    assert!(
        overwritten
            .iter()
            .all(|probe| probe.old.upgrade().is_none())
    );
    assert_eq!(
        vfs.stats(),
        VfsStats {
            files_read: pairs + (HEADERS + 2 * OVERWRITES + THREADS) as u64,
            unique_blobs: HEADERS + OVERWRITES,
            // One setup hit and one of the two racing reads per inode.
            blob_dedup_hits: pairs + (2 * OVERWRITES) as u64,
            closure_cache_hits: pairs,
            closure_cache_misses: THREADS as u64,
        }
    );
    eprintln!(
        "{THREADS} threads: {pairs} cached header + closure pairs, {OVERWRITES} inode evictions \
         in {elapsed:?}: {:.3} M ops/sec (two lookups per pair)",
        2.0 * pairs as f64 / elapsed.as_secs_f64() / 1e6,
    );
}

#[test]
fn concurrent_cold_headers_publish_once_per_digest() {
    const THREADS: usize = 16;
    const HEADERS: usize = 512;
    let vfs = ContentHashedVfs::new();
    let gate = Barrier::new(THREADS);
    thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                gate.wait();
                for id in 0..HEADERS {
                    let bytes = id.to_le_bytes();
                    let blob = vfs.ingest_bytes(&bytes);
                    assert_eq!(&*blob.bytes, &bytes);
                    let key = closure(blob.digest);
                    vfs.put_closure_artifact(key, bytes.into());
                    assert_eq!(&*vfs.get_closure_artifact(key).unwrap(), &bytes);
                }
            });
        }
    });
    assert_eq!(
        vfs.stats(),
        VfsStats {
            files_read: (HEADERS * THREADS) as u64,
            unique_blobs: HEADERS,
            blob_dedup_hits: (HEADERS * (THREADS - 1)) as u64,
            closure_cache_hits: (HEADERS * THREADS) as u64,
            closure_cache_misses: 0,
        }
    );
}

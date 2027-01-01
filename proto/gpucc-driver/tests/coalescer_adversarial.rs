#![forbid(unsafe_code)]

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, UNIX_EPOCH};

use gpucc_driver::cli::parse_cli;
use gpucc_driver::coalescer::{
    CoalescerClient, CoalescerConfig, CoalescerServer, CompileRequest, CompileResponse,
    TuCompileResult,
};
use gpucc_driver::vfs_hash::{ClosureIncludeInput, ContentDigest128, ContentHashedVfs};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::SeqCst);
        // Keep socket path short (< 108 bytes `sun_path` limit on Unix).
        let dir = PathBuf::from(format!("/tmp/gpcd-{tag}-{}-{seq}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn adversarial_32_concurrent_clients_coalesce_isolate_avx512_and_contain_errors() {
    let tmp = TempDirGuard::new("adv");
    let sock_path = tmp.path().join("daemon.sock");

    // Configure 3 ms adaptive micro-batch window (`max_batch = 64`).
    // Note: Under heavy parallel test load on many-core runners, thread wakeups from `Barrier`
    // easily complete well within 3 ms; we test with `window_ms = 3` directly!
    let mut cfg = CoalescerConfig::new(&sock_path);
    cfg.window_ms = 3;
    cfg.max_batch = 64;

    let server = CoalescerServer::start(cfg, move |abi_key, requests| {
        requests
            .iter()
            .map(|req| {
                if req.source_path.contains("broken_tu") {
                    TuCompileResult {
                        exit_code: 1,
                        diagnostics: format!(
                            "{}:4:12: error: use of undeclared identifier 'bad_sym'",
                            req.source_path
                        ),
                        output_bytes: Vec::new(),
                        depfile_bytes: None,
                    }
                } else {
                    let obj = format!(
                        "ELF_MOCK:{}:arch={}:abi={}",
                        req.source_path, abi_key.target_arch, abi_key.codegen_abi_flags_digest
                    )
                    .into_bytes();
                    let dep = format!("{}: {}\n", req.output_path, req.source_path).into_bytes();
                    TuCompileResult {
                        exit_code: 0,
                        diagnostics: String::new(),
                        output_bytes: obj,
                        depfile_bytes: Some(dep),
                    }
                }
            })
            .collect()
    })
    .expect("start CoalescerServer");

    // Compute real ABI digests through `cli::parse_cli` to verify end-to-end CLI -> Coalescer glue!
    let baseline_cmd = parse_cli(&[
        "--target=x86_64".to_string(),
        "-O2".to_string(),
        "-c".to_string(),
        "tu.c".to_string(),
    ])
    .expect("parse baseline CLI");
    let baseline_digest = baseline_cmd.abi_flags_digest();

    let avx512_cmd = parse_cli(&[
        "--target=x86_64".to_string(),
        "-O2".to_string(),
        "-mavx512f".to_string(),
        "-c".to_string(),
        "tu_avx512.c".to_string(),
    ])
    .expect("parse avx512 CLI");
    let avx512_digest = avx512_cmd.abi_flags_digest();
    assert_ne!(baseline_digest, avx512_digest);

    // Total threads hitting the Unix socket simultaneously:
    // - 31 valid baseline TUs (`tu_valid_00.c` .. `tu_valid_30.c`)
    // - 1 failing baseline TU (`broken_tu.c`, same baseline ABI digest!)
    // - 2 `-mavx512f` TUs (`tu_avx512_0.c`, `tu_avx512_1.c`)
    // = 34 concurrent threads synchronized on a Barrier!
    let total_threads = 34usize;
    let barrier = Arc::new(Barrier::new(total_threads));
    let mut handles = Vec::with_capacity(total_threads);

    for tid in 0..total_threads {
        let b = Arc::clone(&barrier);
        let sock = sock_path.clone();
        let (src, out, digest, argv) = if tid < 31 {
            (
                format!("tu_valid_{tid:02}.c"),
                format!("tu_valid_{tid:02}.o"),
                baseline_digest,
                vec![
                    "--target=x86_64".to_string(),
                    "-O2".to_string(),
                    "-c".to_string(),
                ],
            )
        } else if tid == 31 {
            (
                "broken_tu.c".to_string(),
                "broken_tu.o".to_string(),
                baseline_digest,
                vec![
                    "--target=x86_64".to_string(),
                    "-O2".to_string(),
                    "-c".to_string(),
                ],
            )
        } else {
            let k = tid - 32;
            (
                format!("tu_avx512_{k}.c"),
                format!("tu_avx512_{k}.o"),
                avx512_digest,
                vec![
                    "--target=x86_64".to_string(),
                    "-O2".to_string(),
                    "-mavx512f".to_string(),
                    "-c".to_string(),
                ],
            )
        };

        handles.push(thread::spawn(move || -> (usize, String, CompileResponse) {
            let req = CompileRequest {
                cwd: "/build/source".to_string(),
                source_path: src.clone(),
                output_path: out,
                target_arch: "x86_64".to_string(),
                codegen_abi_flags_digest: digest,
                tu_closure_digest: ContentDigest128::ZERO,
                argv,
            };
            b.wait();
            let resp = CoalescerClient::compile(&sock, &req).expect("client RPC compile");
            (tid, src, resp)
        }));
    }

    let mut responses: Vec<(usize, String, CompileResponse)> =
        handles.into_iter().map(|h| h.join().expect("join client")).collect();
    responses.sort_by_key(|(tid, _, _)| *tid);

    let metrics = server.metrics();
    server.shutdown();

    assert_eq!(metrics.total_requests, 34);

    // Partition recorded waves by ABI digest.
    let baseline_waves: Vec<_> = metrics
        .waves
        .iter()
        .filter(|w| w.abi_key.codegen_abi_flags_digest == baseline_digest)
        .collect();
    let avx512_waves: Vec<_> = metrics
        .waves
        .iter()
        .filter(|w| w.abi_key.codegen_abi_flags_digest == avx512_digest)
        .collect();

    // Assertion 1: All 31 valid baseline TUs (+ 1 failing baseline TU) coalesced into <= 3 waves!
    println!(
        "Coalescer telemetry: total_requests={}, total_waves={}, baseline_waves={}, avx512_waves={}",
        metrics.total_requests,
        metrics.total_waves,
        baseline_waves.len(),
        avx512_waves.len()
    );
    assert!(
        !baseline_waves.is_empty() && baseline_waves.len() <= 3,
        "expected baseline TUs to coalesce into 1..=3 waves, got {} waves: {:?}",
        baseline_waves.len(),
        baseline_waves
    );
    let baseline_tu_count: usize = baseline_waves.iter().map(|w| w.tu_sources.len()).sum();
    assert_eq!(baseline_tu_count, 32);

    // Assertion 2: `-mavx512f` TUs are cleanly isolated into their own ABI-compatible wave(s)!
    assert!(!avx512_waves.is_empty());
    let avx512_tu_count: usize = avx512_waves.iter().map(|w| w.tu_sources.len()).sum();
    assert_eq!(avx512_tu_count, 2);
    for w in &baseline_waves {
        assert!(
            w.tu_sources.iter().all(|s| !s.contains("avx512")),
            "AVX-512 TU leaked into baseline wave: {w:?}"
        );
    }
    for w in &avx512_waves {
        assert!(
            w.tu_sources.iter().all(|s| s.starts_with("tu_avx512_")),
            "Baseline TU leaked into AVX-512 wave: {w:?}"
        );
    }

    // Assertion 3: The 1 failing TU got `exit_code != 0` without poisoning any of the 31 valid
    // baseline sibling TUs (or the 2 `-mavx512f` TUs)!
    for (tid, src, resp) in &responses {
        if *tid == 31 {
            assert_ne!(resp.exit_code, 0);
            assert!(resp.diagnostics.contains("undeclared identifier 'bad_sym'"));
            assert!(resp.output_bytes.is_empty());
            assert!(resp.depfile_bytes.is_none());
            // Verify `broken_tu.c` actually executed inside a multi-TU coalesced wave!
            assert!(
                resp.wave_size > 1,
                "broken_tu.c should have been tested inside a multi-TU wave, got wave_size=1"
            );
        } else {
            assert_eq!(
                resp.exit_code, 0,
                "valid sibling {src} was poisoned: {resp:?}"
            );
            assert!(resp.diagnostics.is_empty());
            let out_str = String::from_utf8_lossy(&resp.output_bytes);
            assert!(
                out_str.contains(&format!("ELF_MOCK:{src}:")),
                "unexpected output payload for {src}: {out_str}"
            );
            let dep_bytes = resp.depfile_bytes.as_ref().expect("depfile present");
            assert!(String::from_utf8_lossy(dep_bytes).contains(src));
        }
    }
}

fn force_nix_mtime_one(path: &Path) {
    let f = File::options()
        .write(true)
        .open(path)
        .expect("open file for set_modified");
    f.set_modified(UNIX_EPOCH + Duration::from_secs(1))
        .expect("set mtime = 1");
}

#[test]
fn vfs_immune_to_nix_mtime_1_collisions_and_cmake_try_compile_same_path_overwrites() {
    let tmp = TempDirGuard::new("vfs");
    let vfs = ContentHashedVfs::new();
    let abi_digest = ContentDigest128::from_u64_pair(0x1234, 0x5678);

    // 1. Nix `/build/source` `mtime == 1` with identical byte lengths.
    let nix_a = tmp.path().join("a.c");
    let nix_b = tmp.path().join("b.c");
    let nix_dup = tmp.path().join("a_copy.c");
    fs::write(&nix_a, b"int probe(void) { return 11; }\n").unwrap();
    fs::write(&nix_b, b"int probe(void) { return 22; }\n").unwrap(); // exact same 31-byte length!
    fs::write(&nix_dup, b"int probe(void) { return 11; }\n").unwrap();
    force_nix_mtime_one(&nix_a);
    force_nix_mtime_one(&nix_b);
    force_nix_mtime_one(&nix_dup);

    let blob_a = vfs.ingest_file(&nix_a).unwrap();
    let blob_b = vfs.ingest_file(&nix_b).unwrap();
    let blob_dup = vfs.ingest_file(&nix_dup).unwrap();
    assert_ne!(blob_a.digest, blob_b.digest);
    assert_eq!(blob_a.digest, blob_dup.digest);
    assert_eq!(vfs.stats().unique_blobs, 2);
    assert_eq!(vfs.stats().blob_dedup_hits, 1);

    // 2. CMake `try_compile` sub-millisecond in-place overwrite on the EXACT SAME path & header
    //    with identical byte length AND normalized `mtime == 1`!
    let conftest = tmp.path().join("CMakeTmp_src.c");
    let hdr = tmp.path().join("probe_config.h");
    fs::write(&hdr, b"#define FEATURE_LEVEL 100\n").unwrap();
    fs::write(&conftest, b"#include \"probe_config.h\"\nint x = FEATURE_LEVEL;\n").unwrap();
    force_nix_mtime_one(&hdr);
    force_nix_mtime_one(&conftest);

    let inc = vec![ClosureIncludeInput {
        logical_name: "probe_config.h".to_string(),
        include_tier: 0,
        path: hdr.clone(),
    }];

    let closure_1 = vfs
        .compute_tu_closure_digest(&conftest, &inc, abi_digest)
        .unwrap();
    assert!(vfs.get_closure_artifact(closure_1).is_none());
    vfs.put_closure_artifact(closure_1, b"OBJ_V1".to_vec());
    assert_eq!(
        &*vfs.get_closure_artifact(closure_1).unwrap(),
        b"OBJ_V1".as_slice()
    );

    // Overwrite `probe_config.h` in-place within microseconds with identical 26-byte size & mtime=1!
    fs::write(&hdr, b"#define FEATURE_LEVEL 200\n").unwrap();
    force_nix_mtime_one(&hdr);

    let closure_2 = vfs
        .compute_tu_closure_digest(&conftest, &inc, abi_digest)
        .unwrap();
    assert_ne!(
        closure_1, closure_2,
        "transitively included header overwrite must invalidate TU closure digest!"
    );
    assert!(
        vfs.get_closure_artifact(closure_2).is_none(),
        "must never serve stale OBJ_V1 after sub-ms same-path header overwrite!"
    );

    // Overwrite `CMakeTmp_src.c` itself in-place with identical 49-byte size & mtime=1!
    fs::write(&conftest, b"#include \"probe_config.h\"\nint y = FEATURE_LEVEL;\n").unwrap();
    force_nix_mtime_one(&conftest);
    let closure_3 = vfs
        .compute_tu_closure_digest(&conftest, &inc, abi_digest)
        .unwrap();
    assert_ne!(closure_2, closure_3);
}

#[test]
fn zero_copy_mmap_vfs_large_headers_parallel_blake3_and_same_inode_overwrite() {
    use gpucc_driver::{BLAKE3_RAYON_MIN_BYTES, VFS_MMAP_MIN_FILE_SIZE};

    let tmp = TempDirGuard::new("vfs_mmap");
    let vfs = ContentHashedVfs::new();

    // 1. `< 16 KiB` regular file stays inline (`!is_mmap_backed()`).
    let small_path = tmp.path().join("small_16383.h");
    let small_bytes: Vec<u8> = (0..(VFS_MMAP_MIN_FILE_SIZE as usize - 1))
        .map(|i| b'a' + (i % 26) as u8)
        .collect();
    fs::write(&small_path, &small_bytes).unwrap();
    let small_blob = vfs.ingest_file(&small_path).unwrap();
    assert!(!small_blob.bytes.is_mmap_backed());
    assert_eq!(&*small_blob.bytes, small_bytes.as_slice());

    // 2. Read-only (`0444` / `/nix/store/*`) `>= 16 KiB` regular files use shared zero-copy
    //    `Arc<Mmap>`, while writable `>= 16 KiB` build-tree files stay `Inline(Arc<[u8]>)` so
    //    concurrent in-place `O_TRUNC` truncation can never raise `SIGBUS` on live `VfsBlob`s!
    let exact_16k_path = tmp.path().join("exact_16384.h");
    let exact_16k_bytes: Vec<u8> = (0..(VFS_MMAP_MIN_FILE_SIZE as usize))
        .map(|i| (i.wrapping_mul(17) & 0xff) as u8)
        .collect();
    fs::write(&exact_16k_path, &exact_16k_bytes).unwrap();
    let mut ro_perms = fs::metadata(&exact_16k_path).unwrap().permissions();
    ro_perms.set_readonly(true);
    fs::set_permissions(&exact_16k_path, ro_perms).unwrap();
    let blob_16k = vfs.ingest_file(&exact_16k_path).unwrap();
    assert!(blob_16k.bytes.is_mmap_backed());
    assert_eq!(&*blob_16k.bytes, exact_16k_bytes.as_slice());
    // Restore write permission on `exact_16k_path` so `TempDirGuard::drop` can remove it cleanly.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&exact_16k_path, fs::Permissions::from_mode(0o644));
    }

    let huge_len = BLAKE3_RAYON_MIN_BYTES * 2 + 17_777; // ~279 KiB
    let huge_path = tmp.path().join("cuda_runtime_like.h");
    let mut huge_v1: Vec<u8> = (0..huge_len)
        .map(|i| (i.wrapping_mul(31) ^ (i >> 5)) as u8)
        .collect();
    fs::write(&huge_path, &huge_v1).unwrap();
    force_nix_mtime_one(&huge_path);

    let huge_blob_v1 = vfs.ingest_file(&huge_path).unwrap();
    assert!(!huge_blob_v1.bytes.is_mmap_backed());
    assert_eq!(&*huge_blob_v1.bytes, huge_v1.as_slice());
    let expected_raw_digest = blake3::hash(&huge_v1);
    assert_eq!(
        &ContentDigest128::of_bytes(&huge_v1).0[..],
        &expected_raw_digest.as_bytes()[..16]
    );

    // 3. Overwrite AND truncate `cuda_runtime_like.h` in-place on the same inode (with `mtime == 1`!):
    //    must immediately produce a distinct digest, AND reading every byte of the surviving
    //    `huge_blob_v1` (`279 KiB`) after the file shrunk to `24 KiB` must remain 100% safe!
    let huge_v1_snapshot = huge_v1.clone();
    huge_v1[BLAKE3_RAYON_MIN_BYTES + 99] ^= 0xff;
    huge_v1.truncate(24 * 1024); // shrink from ~279 KiB to 24 KiB on same inode!
    fs::write(&huge_path, &huge_v1).unwrap();
    force_nix_mtime_one(&huge_path);

    // Surviving `huge_blob_v1` remains completely readable past 24 KiB without `SIGBUS`!
    assert_eq!(&*huge_blob_v1.bytes, huge_v1_snapshot.as_slice());

    let huge_blob_v2 = vfs.ingest_file(&huge_path).unwrap();
    assert!(!huge_blob_v2.bytes.is_mmap_backed());
    assert_ne!(huge_blob_v1.digest, huge_blob_v2.digest);
    assert_eq!(&*huge_blob_v2.bytes, huge_v1.as_slice());

    let copy_v1_path = tmp.path().join("cuda_runtime_v1_copy.h");
    fs::write(&copy_v1_path, &huge_v1_snapshot).unwrap();
    let copy_v1_blob = vfs.ingest_file(&copy_v1_path).unwrap();
    assert_eq!(copy_v1_blob.digest, huge_blob_v1.digest);
    assert_eq!(copy_v1_blob.bytes.len(), huge_v1_snapshot.len());
    assert_eq!(&*copy_v1_blob.bytes, huge_v1_snapshot.as_slice());
}

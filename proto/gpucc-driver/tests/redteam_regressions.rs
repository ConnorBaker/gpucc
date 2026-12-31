#![forbid(unsafe_code)]

use std::fs;
use std::io::Write;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use gpucc_driver::cli::{
    CliError, MAX_ARGS, parse_cli, tokenize_libiberty_buildargv,
};
use gpucc_driver::coalescer::{
    CoalescerClient, CoalescerConfig, CoalescerServer, CompileRequest, MAX_REQUEST_FRAME_BYTES,
    TuCompileResult,
};
use gpucc_driver::depfile::{
    DepInclude, DepfileOptions, derive_depfile_output_path, escape_makefile_target_mq,
    format_depfile,
};
use gpucc_driver::fatbin::{
    FATBIN_MAGIC, FatbinError, FatbinImage, FatbinPackOptions, NvFatbinHeader, SHF_ALLOC,
    SHF_GNU_RETAIN, SHF_WRITE, pack_fatbin_elf_object, parse_fatbin_container,
};
use gpucc_driver::vfs_hash::ContentDigest128;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = PathBuf::from(format!("/tmp/gpcd-rt-{tag}-{}-{seq}", std::process::id()));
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

// ============================================================
// 1. [CRITICAL-01] `parse_fatbin_container` Malicious `inner.header_size`
// ============================================================
#[test]
fn redteam_critical01_fatbin_rejects_zero_small_unaligned_and_oob_inner_header_size() {
    let make_single_entry_fatbin = |inner_hdr_size: u32, body_len: usize| -> Vec<u8> {
        let mut body = vec![0u8; body_len];
        body[0..2].copy_from_slice(&1u16.to_le_bytes()); // kind = PTX
        body[2..4].copy_from_slice(&0x0101u16.to_le_bytes()); // version = 0x0101
        body[4..8].copy_from_slice(&inner_hdr_size.to_le_bytes());
        let outer = NvFatbinHeader {
            magic: FATBIN_MAGIC,
            version: 1,
            header_size: 16,
            fat_size: body.len() as u64,
        };
        let mut full = outer.to_le_bytes().to_vec();
        full.extend_from_slice(&body);
        full
    };

    // header_size == 0, padded_payload_sz == 0 -> must NEVER infinite-loop!
    let zero_hdr = make_single_entry_fatbin(0, 72);
    assert_eq!(
        parse_fatbin_container(&zero_hdr),
        Err(FatbinError::InvalidInnerHeaderSize(0))
    );

    // header_size == 32 (< 64) -> must NEVER read header bytes as payload!
    let small_hdr = make_single_entry_fatbin(32, 72);
    assert_eq!(
        parse_fatbin_container(&small_hdr),
        Err(FatbinError::InvalidInnerHeaderSize(32))
    );

    // header_size == 68 (not 8-byte aligned) -> rejected!
    let unaligned_hdr = make_single_entry_fatbin(68, 80);
    assert_eq!(
        parse_fatbin_container(&unaligned_hdr),
        Err(FatbinError::InvalidInnerHeaderSize(68))
    );

    // header_size == 128 exceeding `fat_size` (72) -> rejected!
    let oob_hdr = make_single_entry_fatbin(128, 72);
    assert_eq!(
        parse_fatbin_container(&oob_hdr),
        Err(FatbinError::InvalidInnerHeaderSize(128))
    );
}

// ============================================================
// 2. [CRITICAL-02] & [MEDIUM-01] Frame Size Cap, Incremental Read & `MAX_ARGS`
// ============================================================
#[test]
fn redteam_critical02_and_medium01_oversized_frame_truncated_header_and_argc_cap() {
    let tmp = TempDirGuard::new("oom");
    let sock = tmp.path().join("d.sock");
    let mut cfg = CoalescerConfig::new(&sock);
    cfg.io_timeout_ms = 200;

    let server = CoalescerServer::start(cfg, |_abi, reqs| {
        reqs.iter()
            .map(|r| TuCompileResult {
                exit_code: 0,
                diagnostics: String::new(),
                output_bytes: r.source_path.as_bytes().to_vec(),
                depfile_bytes: None,
            })
            .collect()
    })
    .expect("start server");

    // Attack A: 12-byte header claiming `MAX_REQUEST_FRAME_BYTES + 1` (> 8 MiB) + immediate EOF.
    {
        let mut s = UnixStream::connect(&sock).unwrap();
        let bad_len = (MAX_REQUEST_FRAME_BYTES as u32) + 1;
        let mut hdr = [0u8; 12];
        hdr[0..4].copy_from_slice(b"GPCD");
        hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
        hdr[8..12].copy_from_slice(&bad_len.to_le_bytes());
        s.write_all(&hdr).unwrap();
    }

    // Attack B: 12-byte header claiming exact `8 MiB` (`MAX_REQUEST_FRAME_BYTES`) but sending 0 payload bytes!
    // Verifies incremental `read_to_end` from 64 KiB cap drops cleanly on EOF without allocating 8 MiB.
    {
        let mut s = UnixStream::connect(&sock).unwrap();
        let max_len = MAX_REQUEST_FRAME_BYTES as u32;
        let mut hdr = [0u8; 12];
        hdr[0..4].copy_from_slice(b"GPCD");
        hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
        hdr[8..12].copy_from_slice(&max_len.to_le_bytes());
        s.write_all(&hdr).unwrap();
    }

    // Attack C: Tiny valid envelope claiming `argc = MAX_ARGS + 1` (`262_145`) with 0 strings!
    {
        let mut payload = Vec::new();
        for _ in 0..4 {
            payload.extend_from_slice(&0u32.to_le_bytes()); // empty cwd, src, out, arch
        }
        payload.extend_from_slice(&[0u8; 32]); // 2x 16B digests
        payload.extend_from_slice(&((MAX_ARGS as u32) + 1).to_le_bytes()); // argc > MAX_ARGS!

        let mut s = UnixStream::connect(&sock).unwrap();
        let mut hdr = [0u8; 12];
        hdr[0..4].copy_from_slice(b"GPCD");
        hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
        hdr[8..12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        s.write_all(&hdr).unwrap();
        s.write_all(&payload).unwrap();
    }

    // Verify daemon remained healthy and immediately serves a legitimate request!
    let ok_req = CompileRequest {
        cwd: "/tmp".to_string(),
        source_path: "survivor.c".to_string(),
        output_path: "survivor.o".to_string(),
        target_arch: "aarch64".to_string(),
        codegen_abi_flags_digest: ContentDigest128::ZERO,
        tu_closure_digest: ContentDigest128::ZERO,
        argv: vec!["-c".to_string()],
    };
    let resp = CoalescerClient::compile(&sock, &ok_req).expect("healthy compile after attacks");
    assert_eq!(resp.exit_code, 0);
    assert_eq!(resp.output_bytes, b"survivor.c");
    server.shutdown();
}

// ============================================================
// 3. [HIGH-01 & HIGH-02] Slowloris Window Preservation & Non-Blocking Multi-MiB Replies
// ============================================================
#[test]
fn redteam_high01_slowloris_stalled_sockets_do_not_shatter_coalescing_window() {
    let tmp = TempDirGuard::new("slow");
    let sock = tmp.path().join("d.sock");
    let mut cfg = CoalescerConfig::new(&sock);
    cfg.window_ms = 25;
    cfg.io_timeout_ms = 180;
    cfg.max_concurrent_readers = 16;

    let server = CoalescerServer::start(cfg, |_abi, reqs| {
        reqs.iter()
            .map(|_| TuCompileResult {
                exit_code: 0,
                diagnostics: String::new(),
                output_bytes: b"OK".to_vec(),
                depfile_bytes: None,
            })
            .collect()
    })
    .expect("start server");

    // Open 3 slowloris connections that send ZERO bytes and hold sockets open longer than `window_ms`.
    let _slow1 = UnixStream::connect(&sock).unwrap();
    let _slow2 = UnixStream::connect(&sock).unwrap();
    let _slow3 = UnixStream::connect(&sock).unwrap();
    thread::sleep(Duration::from_millis(45));

    // Now launch 8 concurrent valid clients: because `window_opened_at` is ONLY set when the first
    // parsed request pushes into `q.items` (NOT on raw `accept()`), all 8 clients still get a fresh
    // 25 ms coalescing window and merge into 1 single wave!
    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for idx in 0..8 {
        let b = Arc::clone(&barrier);
        let sp = sock.clone();
        handles.push(thread::spawn(move || {
            let req = CompileRequest {
                cwd: "/build".to_string(),
                source_path: format!("tu_{idx}.c"),
                output_path: format!("tu_{idx}.o"),
                target_arch: "x86_64".to_string(),
                codegen_abi_flags_digest: ContentDigest128::ZERO,
                tu_closure_digest: ContentDigest128::ZERO,
                argv: vec!["-c".to_string()],
            };
            b.wait();
            CoalescerClient::compile(&sp, &req).expect("valid client compile")
        }));
    }

    for h in handles {
        let r = h.join().unwrap();
        assert_eq!(r.exit_code, 0);
        assert_eq!(r.wave_size, 8, "slowloris sockets shattered coalescing window!");
    }

    let metrics = server.metrics();
    assert_eq!(metrics.total_waves, 1);
    assert_eq!(metrics.total_requests, 8);
    server.shutdown();
}

#[test]
fn redteam_high02_paused_client_on_3mib_reply_never_blocks_siblings_or_next_wave() {
    let tmp = TempDirGuard::new("sndbuf");
    let sock = tmp.path().join("d.sock");
    let mut cfg = CoalescerConfig::new(&sock);
    cfg.window_ms = 20;
    cfg.io_timeout_ms = 600; // Paused client will block write() for 600 ms before EAGAIN timeout!

    // Return a 3 MiB `.o` buffer (far larger than Linux ~212 KiB `SO_SNDBUF`!) so `write_all`
    // to a non-reading client blocks inside the kernel socket buffer.
    let big_obj = Arc::new(vec![0xA5u8; 3 * 1024 * 1024]);
    let big_clone = Arc::clone(&big_obj);
    let server = CoalescerServer::start(cfg, move |_abi, reqs| {
        reqs.iter()
            .map(|_| TuCompileResult {
                exit_code: 0,
                diagnostics: String::new(),
                output_bytes: (*big_clone).clone(),
                depfile_bytes: None,
            })
            .collect()
    })
    .expect("start server");

    // Raw paused client: sends a valid request frame, then NEVER reads from `paused_stream`!
    let mut paused_stream = UnixStream::connect(&sock).unwrap();
    {
        let mut p = Vec::new();
        let put_s = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        put_s(&mut p, "/build");
        put_s(&mut p, "paused.c");
        put_s(&mut p, "paused.o");
        put_s(&mut p, "x86_64");
        p.extend_from_slice(&[0u8; 32]);
        p.extend_from_slice(&0u32.to_le_bytes());

        let mut hdr = [0u8; 12];
        hdr[0..4].copy_from_slice(b"GPCD");
        hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
        hdr[8..12].copy_from_slice(&(p.len() as u32).to_le_bytes());
        paused_stream.write_all(&hdr).unwrap();
        paused_stream.write_all(&p).unwrap();
        paused_stream.flush().unwrap();
    }

    let t0 = Instant::now();
    // Spawn 4 sibling clients in Wave 1 concurrently with `paused_stream`.
    let mut sibs = Vec::new();
    for idx in 0..4 {
        let sp = sock.clone();
        sibs.push(thread::spawn(move || {
            let req = CompileRequest {
                cwd: "/build".to_string(),
                source_path: format!("sib_{idx}.c"),
                output_path: format!("sib_{idx}.o"),
                target_arch: "x86_64".to_string(),
                codegen_abi_flags_digest: ContentDigest128::ZERO,
                tu_closure_digest: ContentDigest128::ZERO,
                argv: Vec::new(),
            };
            CoalescerClient::compile(&sp, &req).unwrap()
        }));
    }

    for h in sibs {
        let resp = h.join().unwrap();
        assert_eq!(resp.exit_code, 0);
        assert_eq!(resp.output_bytes.len(), 3 * 1024 * 1024);
    }
    let wave1_elapsed = t0.elapsed();
    assert!(
        wave1_elapsed < Duration::from_millis(250),
        "sibling clients were blocked by paused client (took {wave1_elapsed:?} vs 600ms write timeout)!"
    );

    // Immediately send Wave 2 while `paused_stream` is STILL blocked inside its 600 ms write timeout!
    let t_wave2 = Instant::now();
    let wave2_resp = CoalescerClient::compile(
        &sock,
        &CompileRequest {
            cwd: "/build".to_string(),
            source_path: "wave2.c".to_string(),
            output_path: "wave2.o".to_string(),
            target_arch: "x86_64".to_string(),
            codegen_abi_flags_digest: ContentDigest128::ZERO,
            tu_closure_digest: ContentDigest128::ZERO,
            argv: Vec::new(),
        },
    )
    .unwrap();
    assert_eq!(wave2_resp.exit_code, 0);
    assert_eq!(wave2_resp.output_bytes.len(), 3 * 1024 * 1024);
    assert!(
        t_wave2.elapsed() < Duration::from_millis(250),
        "Wave 2 was stalled by Wave 1 paused client!"
    );

    drop(paused_stream);
    server.shutdown();
}

// ============================================================
// 4. [HIGH-03 & HIGH-04] & [LOW-01.3] Fatbin ELF Flags & Default Nix Scrubbing
// ============================================================
#[test]
fn redteam_high03_04_fatbin_shf_write_gnu_retain_and_default_nix_scrubbing() {
    let default_opts = FatbinPackOptions::default();
    assert!(
        default_opts.scrub_nix_store_paths,
        "FatbinPackOptions::default().scrub_nix_store_paths must be true!"
    );

    let ptx_with_nix_hash =
        b"// toolkit: /nix/store/2gg9bplwmbxjpd7fzy1bsrw9p29di8g1-cuda13.5/bin/ptxas\n.version 8.0\n.target sm_90\n.address_size 64\n"
            .to_vec();
    let obj = pack_fatbin_elf_object(
        &[FatbinImage::ptx(90, 8, 0, ptx_with_nix_hash)],
        &default_opts,
    )
    .expect("pack fatbin .o with default options");

    // Verify Nix hash was scrubbed to `eeee...` by default!
    assert!(
        !obj.windows(32)
            .any(|w| w == b"2gg9bplwmbxjpd7fzy1bsrw9p29di8g1"),
        "unscrubbed Nix store hash leaked into default fatbin .o!"
    );
    assert!(
        obj.windows(32)
            .any(|w| w == b"eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee")
    );

    // Inspect ELF64 section flags on `.nv_fatbin` and `.nvFatBinSegment`.
    let e_shoff = u64::from_le_bytes(obj[40..48].try_into().unwrap()) as usize;
    let e_shnum = u16::from_le_bytes([obj[60], obj[61]]) as usize;
    let e_shstrndx = u16::from_le_bytes([obj[62], obj[63]]) as usize;
    let shstr_hdr = e_shoff + e_shstrndx * 64;
    let shstr_off =
        u64::from_le_bytes(obj[shstr_hdr + 24..shstr_hdr + 32].try_into().unwrap()) as usize;
    let shstr_sz =
        u64::from_le_bytes(obj[shstr_hdr + 32..shstr_hdr + 40].try_into().unwrap()) as usize;
    let shstr = &obj[shstr_off..shstr_off + shstr_sz];

    let mut fat_flags = None;
    let mut seg_flags = None;
    for idx in 0..e_shnum {
        let base = e_shoff + idx * 64;
        let name_off = u32::from_le_bytes(obj[base..base + 4].try_into().unwrap()) as usize;
        let end = shstr[name_off..]
            .iter()
            .position(|&b| b == 0)
            .map(|p| name_off + p)
            .unwrap();
        let name = std::str::from_utf8(&shstr[name_off..end]).unwrap();
        let flags = u64::from_le_bytes(obj[base + 8..base + 16].try_into().unwrap());
        match name {
            ".nv_fatbin" => fat_flags = Some(flags),
            ".nvFatBinSegment" => seg_flags = Some(flags),
            _ => {}
        }
    }
    assert_eq!(
        obj[7],
        gpucc_driver::fatbin::ELFOSABI_GNU,
        "EI_OSABI must be ELFOSABI_GNU (3) so GNU ld --gc-sections honors SHF_GNU_RETAIN"
    );
    assert_eq!(fat_flags, Some(SHF_ALLOC | SHF_GNU_RETAIN));
    assert_eq!(seg_flags, Some(SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN));
}

// ============================================================
// 5. [HIGH-05 & HIGH-06], [MEDIUM-02, 03, 05], [LOW-01.2] CLI & `@response` Regressions
// ============================================================
#[test]
fn redteam_cli_xcompiler_quotes_abi_flags_gencode_validation_and_response_edge_cases() {
    // 5a. Quote-aware `-Xcompiler`: splits unquoted spaces AND commas while preserving quoted commas/spaces!
    let base = parse_cli(&[
        "-O2".to_string(),
        "-c".to_string(),
        "a.cu".to_string(),
    ])
    .unwrap();
    let xcomp_avx = parse_cli(&[
        "-Xcompiler".to_string(),
        "-O2 -Wall,-mavx512f".to_string(),
        "-c".to_string(),
        "a.cu".to_string(),
    ])
    .unwrap();
    assert_eq!(
        xcomp_avx.host_compiler_args,
        vec!["-O2", "-Wall", "-mavx512f"]
    );
    assert_ne!(
        base.abi_flags_digest(),
        xcomp_avx.abi_flags_digest(),
        "-Xcompiler \"-O2 -Wall,-mavx512f\" must isolate AVX-512 ABI digest!"
    );

    let xcomp_quoted = parse_cli(&[
        "-Xcompiler".to_string(),
        "\"-Wl,-rpath,/nix/store/foo\",-DMSG=\"hello, world\" -fno-exceptions".to_string(),
    ])
    .unwrap();
    assert_eq!(
        xcomp_quoted.host_compiler_args,
        vec![
            "-Wl,-rpath,/nix/store/foo",
            "-DMSG=hello, world",
            "-fno-exceptions",
        ]
    );

    // 5b. Every ABI-affecting flag & macro directive changes `abi_flags_digest()`.
    for abi_arg in [
        "-fno-exceptions",
        "-fexceptions",
        "-fno-rtti",
        "-frtti",
        "-funsigned-char",
        "-fsigned-char",
        "-fshort-enums",
        "-fshort-wchar",
        "-fabi-version=18",
        "-ffast-math",
        "-fsanitize=address",
        "-pthread",
        "-DTORCH_ENABLE=1",
        "-DNDEBUG",
    ] {
        let cmd = parse_cli(&[
            "-O2".to_string(),
            abi_arg.to_string(),
            "-c".to_string(),
            "a.cc".to_string(),
        ])
        .unwrap();
        assert_ne!(
            cmd.abi_flags_digest(),
            base.abi_flags_digest(),
            "ABI flag {abi_arg} failed to perturb abi_flags_digest()!"
        );
    }

    // 5c. Space-separated `-arch`, `--gpu-architecture`, `--cuda-gpu-arch`.
    let arch_cmd = parse_cli(&[
        "-arch".to_string(),
        "sm_90".to_string(),
        "--gpu-architecture".to_string(),
        "sm_89".to_string(),
        "--cuda-gpu-arch".to_string(),
        "sm_120a".to_string(),
    ])
    .unwrap();
    assert_eq!(arch_cmd.gencode_specs.len(), 3);
    assert_eq!(arch_cmd.gencode_specs[0].sm_number, 90);
    assert_eq!(arch_cmd.gencode_specs[1].sm_number, 89);
    assert_eq!(arch_cmd.gencode_specs[2].sm_number, 120);
    assert!(arch_cmd.gencode_specs[2].arch_accelerated);

    // 5d. `tokenize_libiberty_buildargv`: unclosed quotes, `\<newline>` continuations, trailing `\`.
    assert_eq!(
        tokenize_libiberty_buildargv("'unclosed single", 64),
        Err(CliError::UnterminatedQuote { quote: '\'' })
    );
    assert_eq!(
        tokenize_libiberty_buildargv("\"unclosed double", 64),
        Err(CliError::UnterminatedQuote { quote: '"' })
    );
    assert_eq!(
        tokenize_libiberty_buildargv("-O2 \\\n-Wall -DFOO=bar\\\r\nbaz   \\", 64).unwrap(),
        vec!["-O2", "-Wall", "-DFOO=barbaz"]
    );

    // 5e. `parse_gencode_clause` rejections: `compute_0`, non-numeric `compute_xx`, `virtual_sm > real_sm`,
    //     duplicate `arch=`, and unmatched brackets.
    for bad_gencode in [
        "arch=compute_0,code=sm_90",
        "arch=compute_xyz,code=sm_90",
        "arch=compute_120,code=sm_50",
        "arch=compute_80,arch=compute_90,code=sm_90",
        "arch=compute_90,code=sm_90]",
        "arch=compute_90,code=[sm_90",
    ] {
        let res = parse_cli(&["-gencode".to_string(), bad_gencode.to_string()]);
        assert!(
            matches!(res, Err(CliError::InvalidGencodeSpec { .. })),
            "expected InvalidGencodeSpec for '{bad_gencode}', got {res:?}"
        );
    }

    // 5f. `-M` followed by `-MMD` syncs `cmd.preprocess_only` back to `false` (unless `-E` was passed).
    let m_then_mmd = parse_cli(&["-M".to_string(), "-MMD".to_string(), "-c".to_string()]).unwrap();
    assert!(!m_then_mmd.depfile.preprocess_only);
    assert!(!m_then_mmd.preprocess_only);

    let e_and_mmd = parse_cli(&["-E".to_string(), "-M".to_string(), "-MMD".to_string()]).unwrap();
    assert!(!e_and_mmd.depfile.preprocess_only);
    assert!(e_and_mmd.preprocess_only);
}

// ============================================================
// 6. [HIGH-07 & HIGH-08], [MEDIUM-04], [LOW-01.1] GCC `mkdeps.cc` Escaping & Multi-Dot Paths
// ============================================================
#[test]
fn redteam_depfile_backslash_hash_colon_trailing_backslash_and_multidot_stem() {
    // 2N + 1 backslashes before `#`!
    assert_eq!(escape_makefile_target_mq(r"dir\#1.o"), r"dir\\\#1.o");
    assert_eq!(escape_makefile_target_mq(r"dir\\#1.o"), r"dir\\\\\#1.o");

    // Colon `:` escaped as `\:` (and `2N + 1` backslashes when preceded by `\`).
    assert_eq!(escape_makefile_target_mq("dir:1/foo.o"), r"dir\:1/foo.o");
    assert_eq!(escape_makefile_target_mq(r"dir\:1/foo.o"), r"dir\\\:1/foo.o");

    // Trailing backslashes doubled so they never escape `:` or EOL!
    assert_eq!(escape_makefile_target_mq(r"trail\"), r"trail\\");
    assert_eq!(escape_makefile_target_mq(r"trail\\"), r"trail\\\\");

    // Multi-dot filename without `-o`: `src/model.pb.cc` -> `model.pb.d` (NOT `model.d`!).
    let opts = DepfileOptions {
        enabled: true,
        preprocess_only: false,
        exclude_system: true,
        phony_targets: true,
        output_file: None,
        targets: Vec::new(),
    };
    let d_path = derive_depfile_output_path(&opts, Path::new("src/model.pb.cc"), None);
    assert_eq!(d_path, Some(PathBuf::from("model.pb.d")));

    // Verify `format_depfile` with trailing backslash + colon in header produces valid Make syntax.
    let formatted = format_depfile(
        &opts,
        Path::new("src/model.pb.cc"),
        None,
        &[DepInclude {
            path: r"inc:v1\hdr\".to_string(),
            is_system: false,
        }],
    );
    assert!(formatted.starts_with("model.pb.o: src/model.pb.cc"), "{formatted}");
    assert!(formatted.contains(r"inc\:v1\hdr\\"), "{formatted}");
    assert!(formatted.contains("\ninc\\:v1\\hdr\\\\:\n"), "{formatted}");
}

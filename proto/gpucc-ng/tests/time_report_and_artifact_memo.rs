//! Exercise the public invocation, CLI, and real resident RPC boundaries.

#![forbid(unsafe_code)]

#[path = "../../gpucc-codegen/tests/common/mod.rs"]
mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use gpucc_driver::{
    CoalescerClient, CompileRequest, CompileResponse, ContentDigest128, DaemonCliOptions,
    DriverEnv, TargetArch, extract_rdc_info_from_elf_object, parse_fatbin_container,
};
use gpucc_ng::daemon::{GPUCC_SOCKET_ENV, ResidentDaemonHandle, start_resident_daemon};
use gpucc_ng::{PhaseTimings, run_driver_argv};

// Serialize daemon starts (including Vulkan warmup) and wall-time measurements.
static LOCK: Mutex<()> = Mutex::new(());

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("ng-timing-{}-{name}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn daemon(&self) -> ResidentDaemonHandle {
        start_resident_daemon(&DaemonCliOptions {
            socket_path: Some(self.0.join("ng.sock")),
            window_ms: Some(0),
            max_batch: Some(16),
        })
        .unwrap()
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_gpucc-ng"));
        cmd.current_dir(&self.0)
            .env_remove(GPUCC_SOCKET_ENV)
            .env_remove("GPUCC_TIME_REPORT")
            .env_remove("GPUCC_DRIVER_PERSONA")
            .env_remove("PTXAS")
            .env("NIX_CC_WRAPPER_FLAGS_SET", "1");
        cmd
    }

    fn request(&self, source: &str, args: &[&str]) -> CompileRequest {
        let mut argv = vec!["gpucc-ng".to_string()];
        argv.extend(
            DriverEnv {
                nix_cc_wrapper_active: true,
                args_preexpanded: true,
                ..Default::default()
            }
            .encode_to_synthetic_args(),
        );
        argv.push("--freestanding".to_string());
        argv.extend(args.iter().map(|arg| arg.to_string()));
        argv.push(source.to_string());
        // Deliberately identical outer digests: the daemon must derive its own key.
        CompileRequest {
            cwd: self.0.to_string_lossy().into_owned(),
            source_path: source.to_string(),
            output_path: "test.o".to_string(),
            target_arch: TargetArch::host_default().canonical_name().to_string(),
            codegen_abi_flags_digest: ContentDigest128::ZERO,
            tu_closure_digest: ContentDigest128::ZERO,
            argv,
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn rpc(sock: &Path, req: &CompileRequest) -> CompileResponse {
    let response = CoalescerClient::compile(sock, req).unwrap();
    assert_eq!(response.exit_code, 0, "{}", response.diagnostics);
    response
}

fn median(mut times: Vec<Duration>) -> Duration {
    times.sort_unstable();
    times[times.len() / 2]
}

#[test]
fn resident_memo_warm_rpc_latency() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Scratch::new("bench");
    // C++ template instantiations are a common source of repeated frontend
    // and codegen cost, even with fully warm headers.
    fs::write(
        dir.0.join("mix.cpp"),
        r#"
        template<typename T, int N> T hash_words(const T *p, T h) {
            if constexpr (N == 0) {
                return h;
            } else {
                T next = (h ^ *p) * 16777619u;
                return hash_words<T, N - 1>(p + 1, next);
            }
        }
        unsigned hash_block(const unsigned *p) { return hash_words<unsigned, 64>(p, BIAS); }
        unsigned long hash_block64(const unsigned long *p) { return hash_words<unsigned long, 64>(p, BIAS); }
    "#,
    )
    .unwrap();
    let mut small_c = String::new();
    for i in 0..12 {
        small_c.push_str(&format!(
            r#"
            int mix_{i}(int x, int n) {{
                int a = x + BIAS;
                int j = 0;
                while (j < n) {{
                    if (a & 1) a = (a ^ j) + {i};
                    else a = 3 * a - x;
                    j = j + 1;
                }}
                return a;
            }}
        "#
        ));
    }
    fs::write(dir.0.join("mix.c"), small_c).unwrap();
    let daemon = dir.daemon();
    let sock = daemon.socket_path();
    let measure = |src: &str| {
        // Warm the resident backend and header cache *before* measuring misses.
        // Include preprocessing and the full socket trip, not just cache access.
        rpc(sock, &dir.request(src, &["-c", "-DBIAS=0"]));
        let mut misses = Vec::new();
        let mut hits = Vec::new();
        for bias in 1..=5 {
            let req = dir.request(src, &["-c", &format!("-DBIAS={bias}")]);
            let t0 = Instant::now();
            let miss = rpc(sock, &req);
            misses.push(t0.elapsed());
            assert!(miss.output_bytes.starts_with(b"\x7fELF"));
            for _ in 0..3 {
                let t0 = Instant::now();
                let hit = rpc(sock, &req);
                hits.push(t0.elapsed());
                assert_eq!(hit.output_bytes, miss.output_bytes);
                assert_eq!(hit.diagnostics, miss.diagnostics);
            }
        }
        let miss = median(misses);
        let hit = median(hits);
        let speedup = miss.as_secs_f64() / hit.as_secs_f64();
        eprintln!(
            "resident -c {src} median RPC: miss={miss:?}, hit={hit:?}, speedup={speedup:.2}x"
        );
        speedup
    };
    // Small C is a control where transport and preprocessing dominate; the
    // throughput target applies to a compiler-bound single-TU rebuild.
    let small = measure("mix.c");
    let templates = measure("mix.cpp");
    assert_eq!(daemon.metrics().memo_hits, 30);
    assert_eq!(daemon.metrics().compiled_tus, 42);
    assert!(small > 1.0, "small C: {small:.2}x");
    assert!(templates > 10.0, "C++ template rebuild: {templates:.2}x");
}

fn check_table(out: &Output) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(!stderr.contains('\x1e'));
    for label in [
        "1. Preproc",
        "2. TokenNorm",
        "3. Frontend+MIR",
        "4. InlineAsm",
        "5. Codegen+ELF",
        "6. Link",
        "Total wall",
    ] {
        let mut lines = stderr.lines().filter(|line| line.starts_with(label));
        let line = lines
            .next()
            .unwrap_or_else(|| panic!("missing {label}: {stderr}"));
        assert!(line.contains("µs") && line.ends_with('%'), "{line}");
        assert!(lines.next().is_none(), "duplicate report: {stderr}");
    }
    for label in [
        "HeaderCache",
        "#pragma once",
        "MIOPT",
        "expanded tokens",
        "M tokens/sec",
    ] {
        assert!(stderr.contains(label), "missing {label}: {stderr}");
    }
}

#[test]
fn timings_cover_link_frontend_early_returns_and_clean_stdout() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Scratch::new("report");
    fs::write(dir.0.join("once.h"), "#pragma once\n#define A 19\n").unwrap();
    fs::write(
        dir.0.join("guard.h"),
        "#ifndef GUARD_H\n#define GUARD_H\n#define B 23\n#endif\n",
    )
    .unwrap();
    fs::write(
        dir.0.join("test.c"),
        r#"#include "once.h"
#include "once.h"
#include "guard.h"
#include "guard.h"
int main(void) { return A + B; }
"#,
    )
    .unwrap();
    let report = run_driver_argv(&[
        "gpucc-ng".into(),
        "--freestanding".into(),
        "-ftime-report".into(),
        dir.0.join("test.c").to_string_lossy().into_owned(),
        "-o".into(),
        dir.0.join("app").to_string_lossy().into_owned(),
    ])
    .unwrap()
    .unwrap();
    let phases = report.phase_timings;
    assert_eq!(phases.total_wall_us, report.total_wall_us);
    assert!(phases.preproc_us > 0 && phases.token_norm_us > 0);
    assert!(phases.frontend_mir_us > 0 && phases.codegen_elf_us > 0 && phases.link_us > 0);
    assert_eq!(phases.header_cache.pragma_once_skips, 1);
    assert_eq!(phases.header_cache.include_guard_skips, 1);
    assert!(phases.header_cache.unit_cache_hits > 0 && phases.header_cache.unit_cache_misses >= 3);
    assert_eq!(phases.expanded_tokens, 12);
    assert!(phases.million_tokens_per_second() > 0.0);
    assert!(report.output_path.is_file());

    // Raw assembly uses gpucc-as rather than TokenNorm and the frontend.
    fs::write(dir.0.join("data.s"), ".data\n.long 42\n").unwrap();
    let asm = run_driver_argv(&[
        "gpucc-ng".into(),
        "-c".into(),
        dir.0.join("data.s").to_string_lossy().into_owned(),
        "-o".into(),
        dir.0.join("data.o").to_string_lossy().into_owned(),
    ])
    .unwrap()
    .unwrap()
    .phase_timings;
    assert!(asm.inline_asm_us > 0 && asm.codegen_elf_us > 0);
    assert_eq!(asm.token_norm_us + asm.frontend_mir_us + asm.link_us, 0);

    for mode in ["-E", "-M", "-fsyntax-only", "-c"] {
        let plain = dir.command().args([mode, "test.c"]).output().unwrap();
        assert!(plain.status.success() && plain.stderr.is_empty());
        assert_eq!(plain.stdout.is_empty(), !matches!(mode, "-E" | "-M"));
        for env in [false, true] {
            let mut cmd = dir.command();
            if env {
                cmd.env("GPUCC_TIME_REPORT", "1");
            } else {
                cmd.arg("-ftime-report");
            }
            let timed = cmd.args([mode, "test.c"]).output().unwrap();
            check_table(&timed);
            assert_eq!(timed.stdout, plain.stdout);
        }
    }
    fs::write(dir.0.join("args.rsp"), "-ftime-report -E test.c").unwrap();
    check_table(&dir.command().arg("@args.rsp").output().unwrap());
    // Values and positional files with the same spelling are not flags.
    let out = dir
        .command()
        .args(["-M", "-MT", "-ftime-report", "test.c"])
        .output()
        .unwrap();
    assert!(out.status.success() && out.stderr.is_empty());
    assert!(out.stdout.starts_with(b"-ftime-report:"));
    for flag in [
        "--sysroot",
        "--ptxas-options",
        "--compiler-bindir",
        "-Xnvlink",
    ] {
        let out = dir
            .command()
            .args(["-M", flag, "-ftime-report", "test.c"])
            .output()
            .unwrap();
        assert!(
            out.status.success() && out.stderr.is_empty(),
            "{flag}: {out:?}"
        );
        assert!(out.stdout.starts_with(b"test.o:"));
    }
    fs::write(dir.0.join("-ftime-report"), "int n;\n").unwrap();
    let out = dir
        .command()
        .args(["-E", "-x", "c", "--", "-ftime-report"])
        .output()
        .unwrap();
    assert!(out.status.success() && out.stderr.is_empty());
    assert_eq!(out.stdout, b"int n;\n");
}

#[test]
fn client_environment_populates_structured_report() {
    // Use a child instead of mutating a process-wide variable on test threads.
    const CHILD: &str = "GPUCC_TEST_TIME_REPORT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let report = run_driver_argv(&[
            "gpucc-ng".into(),
            "--freestanding".into(),
            "-c".into(),
            "probe.c".into(),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(report.phase_timings.total_wall_us, report.total_wall_us);
        assert!(report.phase_timings.expanded_tokens > 0);
        assert!(report.phase_timings.preproc_us > 0);
        assert!(report.phase_timings.frontend_mir_us > 0);
        assert!(report.phase_timings.codegen_elf_us > 0);
        assert_eq!(report.phase_timings.link_us, 0);
        return;
    }
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Scratch::new("client");
    fs::write(dir.0.join("probe.c"), "int probe(void) { return 42; }\n").unwrap();
    let daemon = dir.daemon();
    for routed in [false, true] {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.current_dir(&dir.0)
            .env_remove(GPUCC_SOCKET_ENV)
            .env("GPUCC_TIME_REPORT", "1")
            .env(CHILD, "1")
            .args([
                "--exact",
                "client_environment_populates_structured_report",
                "--nocapture",
            ]);
        if routed {
            cmd.env(GPUCC_SOCKET_ENV, daemon.socket_path());
        }
        let out = cmd.output().unwrap();
        check_table(&out);
        assert!(!String::from_utf8_lossy(&out.stdout).contains("Total wall"));
    }
    assert_eq!(daemon.metrics().compiled_tus, 1);
}

#[test]
fn daemon_memo_invalidation_depfiles_and_report() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Scratch::new("memo");
    let src = "#include \"n.h\"\nextern int ext; int read_n(void) { return ext + FOO + N; }\n";
    fs::write(dir.0.join("test.c"), src).unwrap();
    fs::write(dir.0.join("n.h"), "#define N 3\n").unwrap();
    let daemon = dir.daemon();
    let sock = daemon.socket_path();
    let compile = |args: &[&str]| rpc(sock, &dir.request("test.c", args));
    let base = compile(&["-c", "-DFOO=1", "-o", "first.o"]);
    assert!(base.output_bytes.starts_with(b"\x7fELF"));
    assert!(base.depfile_bytes.is_none());
    assert_eq!(daemon.metrics().memo_hits, 0);
    let warm = compile(&[
        "-v",
        "-ftime-report",
        "-c",
        "-DFOO=1",
        "-MMD",
        "-o",
        "second.o",
    ]);
    assert_eq!(base.output_bytes, warm.output_bytes);
    assert!(
        warm.diagnostics.contains("Artifact memo: hit"),
        "{}",
        warm.diagnostics
    );
    assert!(warm.diagnostics.contains("version"));
    let deps = String::from_utf8(warm.depfile_bytes.unwrap()).unwrap();
    assert!(deps.contains("second.o:") && deps.contains("n.h"));
    assert_eq!(daemon.metrics().memo_hits, 1);

    // Real client with a preexpanded argv, no cross-client leakage of -v,
    // and an environment-only request for timing.
    let routed = dir
        .command()
        .env(GPUCC_SOCKET_ENV, sock)
        .env("GPUCC_TIME_REPORT", "1")
        .args([
            "--freestanding",
            "-c",
            "-DFOO=1",
            "test.c",
            "-o",
            "third.o",
            "-MD",
        ])
        .output()
        .unwrap();
    check_table(&routed);
    assert!(routed.stdout.is_empty());
    assert!(String::from_utf8_lossy(&routed.stderr).contains("Artifact memo: hit"));
    assert!(!String::from_utf8_lossy(&routed.stderr).contains("version"));
    assert_eq!(fs::read(dir.0.join("third.o")).unwrap(), base.output_bytes);
    assert!(
        fs::read_to_string(dir.0.join("third.d"))
            .unwrap()
            .contains("third.o:")
    );
    assert_eq!(daemon.metrics().memo_hits, 2);

    let changed_macro = compile(&["-c", "-DFOO=2"]);
    assert_ne!(base.output_bytes, changed_macro.output_bytes);
    fs::write(dir.0.join("n.h"), "#define N 4\n").unwrap();
    let changed_header = compile(&["-c", "-DFOO=2"]);
    assert_ne!(changed_header.output_bytes, changed_macro.output_bytes);
    let pic = compile(&["-c", "-DFOO=2", "-fPIC"]);
    assert!(pic.output_bytes.starts_with(b"\x7fELF"));
    assert_ne!(pic.output_bytes, changed_header.output_bytes);
    let standalone = dir
        .command()
        .args([
            "--freestanding",
            "-c",
            "-DFOO=2",
            "-fPIC",
            "test.c",
            "-o",
            "local.o",
        ])
        .output()
        .unwrap();
    assert!(standalone.status.success());
    assert_eq!(pic.output_bytes, fs::read(dir.0.join("local.o")).unwrap());
    for flag in ["-funsigned-char", "-std=c11", "-fgpu-rdc", "-arch=sm_89"] {
        compile(&["-c", "-DFOO=2", flag]);
    }
    assert_eq!(
        daemon.metrics().memo_hits,
        2,
        "unexpected hit on changed compile options"
    );
    for mode in ["-E", "-M", "-fsyntax-only"] {
        let plain = compile(&[mode, "-DFOO=2"]);
        let timed = compile(&[mode, "-DFOO=2", "-ftime-report"]);
        assert_eq!(timed.output_bytes, plain.output_bytes);
        assert_eq!(timed.depfile_bytes, plain.depfile_bytes);
        assert!(timed.diagnostics.contains("Total wall"));
        assert!(!timed.diagnostics.contains("Artifact memo"));
    }
    assert_eq!(daemon.metrics().memo_hits, 2);
    for args in [
        &["-DFOO=2"][..],
        &["-dlink", "-c", "-DFOO=2"],
        &["-c", "--target=spirv64", "-DFOO=2"],
    ] {
        let res = CoalescerClient::compile(sock, &dir.request("test.c", args)).unwrap();
        assert_ne!(res.exit_code, 0, "{args:?}");
        assert!(res.output_bytes.is_empty());
    }
    assert_eq!(daemon.metrics().memo_hits, 2);
    let repeated = compile(&["-c", "-DFOO=2", "-fPIC"]);
    assert_eq!(pic.output_bytes, repeated.output_bytes);
    assert_eq!(daemon.metrics().memo_hits, 3);

    // Provenance matters even if the token spellings and source path are unchanged.
    fs::write(
        dir.0.join("test.c"),
        format!("#line 100 \"virtual.c\"\n{src}"),
    )
    .unwrap();
    compile(&["-c", "-DFOO=2", "-fPIC"]);
    assert_eq!(daemon.metrics().memo_hits, 3);
    fs::write(
        dir.0.join("test.c"),
        "int broken(void) { return undeclared; }",
    )
    .unwrap();
    for _ in 0..2 {
        let res = CoalescerClient::compile(sock, &dir.request("test.c", &["-c"])).unwrap();
        assert_ne!(res.exit_code, 0);
        assert!(res.output_bytes.is_empty());
    }
    assert_eq!(daemon.metrics().memo_hits, 3);

    // Same source, argv codegen flags, and input digest, different *expanded*
    // tokens: a key that only hashes the include closure would be stale.
    fs::write(
        dir.0.join("time.c"),
        "const char *stamp(void) { return __TIME__; }",
    )
    .unwrap();
    let at_epoch = |seconds| {
        let mut req = dir.request("time.c", &["-c"]);
        req.argv
            .insert(1, format!("--__gpucc-env-source-date-epoch={seconds}"));
        rpc(sock, &req).output_bytes
    };
    let first = at_epoch(10);
    assert_ne!(first, at_epoch(11));
    assert_eq!(daemon.metrics().memo_hits, 3);
    assert_eq!(first, at_epoch(10));
    assert_eq!(daemon.metrics().memo_hits, 4);
}

#[test]
fn memo_distinguishes_host_codegen_flags_and_driver_personas() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Scratch::new("flags");
    fs::write(
        dir.0.join("flags.cpp"),
        "int data = 7; int value() { return data; }\n",
    )
    .unwrap();
    let daemon = dir.daemon();
    // Keep the source, expanded tokens and client-supplied wave digest fixed.
    // Some switches are parsed but don't yet affect ELF. A miss must still
    // occur, and the artifact must match the independent local pipeline.
    let variants: &[&[&str]] = &[
        &[],
        &["--target=x86_64-linux-gnu"],
        &["--target=x86_64-linux-musl"],
        &["-target", "x86_64-unknown-linux-gnu"],
        &["-O0"],
        &["-O3"],
        &["-march=armv8-a"],
        &["-mcpu=generic"],
        &["-mno-avx"],
        &["-fPIE"],
        &["-fPIC"],
        &["-fno-pic"],
        &["-fasm"],
        &["-fno-asm"],
        &["-fno-integrated-as"],
        &["-Wa,--noexecstack"],
        &["-Xassembler", "--noexecstack"],
        &["-Xassembler", "--execstack"],
        &["-Xcompiler=-fno-asm"],
        &["-fvisibility=default"],
        &["-fvisibility=hidden"],
        &["-ffunction-sections"],
        &["-fdata-sections"],
        &["-fno-exceptions"],
        &["-fno-rtti"],
        &["-funwind-tables"],
        &["-fno-unwind-tables"],
        &["-fasynchronous-unwind-tables"],
        &["-fno-asynchronous-unwind-tables"],
        &[
            "-Xcompiler",
            "-fno-unwind-tables,-fno-asynchronous-unwind-tables",
        ],
        &["--driver-mode=gcc"],
        &["--driver-mode=g++"],
        &["--driver-mode=nvcc"],
        &["-x", "c++"],
    ];
    let mut unexpected_hits = Vec::new();
    for flags in variants {
        let req = dir.request("flags.cpp", &[&["-c"][..], *flags].concat());
        let hits = daemon.metrics().memo_hits;
        let first = rpc(daemon.socket_path(), &req);
        if daemon.metrics().memo_hits != hits {
            unexpected_hits.push(flags);
        }
        let local = dir
            .command()
            .args(["--freestanding", "-c"])
            .args(*flags)
            .args(["flags.cpp", "-o", "local.o"])
            .output()
            .unwrap();
        assert!(local.status.success(), "{flags:?}: {local:?}");
        assert_eq!(
            first.output_bytes,
            fs::read(dir.0.join("local.o")).unwrap(),
            "{flags:?}"
        );
        let hits = daemon.metrics().memo_hits;
        let warm = rpc(daemon.socket_path(), &req);
        assert_eq!(warm.output_bytes, first.output_bytes, "{flags:?}");
        assert_eq!(daemon.metrics().memo_hits, hits + 1, "{flags:?}");
    }
    let mut env_req = dir.request("flags.cpp", &["-c"]);
    env_req
        .argv
        .retain(|arg| arg != "--__gpucc-env-nix-wrapped=1");
    env_req
        .argv
        .insert(1, "--__gpucc-env-nix-cflags=-fno-unwind-tables".into());
    let hits = daemon.metrics().memo_hits;
    rpc(daemon.socket_path(), &env_req);
    assert_eq!(daemon.metrics().memo_hits, hits);
    rpc(daemon.socket_path(), &env_req);
    assert_eq!(daemon.metrics().memo_hits, hits + 1);
    assert!(
        unexpected_hits.is_empty(),
        "aliased flags: {unexpected_hits:?}"
    );
}

#[test]
fn warm_client_rebuilds_explicit_depfile_and_writes_renamed_object() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Scratch::new("depfile");
    fs::write(dir.0.join("foo.c"), "#include \"n.h\"\nint x = N;\n").unwrap();
    fs::write(dir.0.join("n.h"), "#define N 7\n").unwrap();
    let daemon = dir.daemon();
    for (hits, dep, target_flag, target, object, expected) in [
        (0, "a.d", "-MT", "a.o", "a.o", "a.o"),
        (1, "b.d", "-MT", "b.o", "b.o", "b.o"),
        (2, "c.d", "-MQ", "some obj.o", "c.o", "some\\ obj.o"),
    ] {
        let out = dir
            .command()
            .env(GPUCC_SOCKET_ENV, daemon.socket_path())
            .args([
                "--freestanding",
                "-MD",
                "-MF",
                dep,
                target_flag,
                target,
                "-c",
                "foo.c",
                "-o",
                object,
            ])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        assert_eq!(daemon.metrics().memo_hits, hits);
        assert_eq!(
            fs::read_to_string(dir.0.join(dep)).unwrap(),
            format!("{expected}: foo.c n.h\n")
        );
        let bytes = fs::read(dir.0.join(object)).unwrap();
        assert!(bytes.starts_with(b"\x7fELF"));
        assert_eq!(bytes, fs::read(dir.0.join("a.o")).unwrap());
    }
    for (i, target) in [
        "-ftime-report",
        "-fno-asm",
        "--__gpucc-env-persona=nvcc",
        "--__gpucc-ng-timings-v1",
        "--__gpucc-internal-daemon-shutdown",
    ]
    .iter()
    .enumerate()
    {
        let out = dir
            .command()
            .env(GPUCC_SOCKET_ENV, daemon.socket_path())
            .args([
                "--freestanding",
                "-MD",
                "-MF",
                "odd.d",
                "-MT",
                target,
                "-c",
                "foo.c",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success() && out.stdout.is_empty() && out.stderr.is_empty(),
            "{out:?}"
        );
        assert_eq!(
            fs::read_to_string(dir.0.join("odd.d")).unwrap(),
            format!("{target}: foo.c n.h\n")
        );
        assert_eq!(daemon.metrics().memo_hits, 3 + i as u64);
    }
    // This looks like a timing switch, but is the operand of --include-path.
    // The daemon must see the original argv, including the following -c.
    let out = dir
        .command()
        .env(GPUCC_SOCKET_ENV, daemon.socket_path())
        .args([
            "--freestanding",
            "--include-path",
            "-ftime-report",
            "-c",
            "foo.c",
            "-o",
            "d.o",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success() && out.stdout.is_empty() && out.stderr.is_empty(),
        "{out:?}"
    );
    assert_eq!(daemon.metrics().memo_hits, 8);
    assert_eq!(
        fs::read(dir.0.join("d.o")).unwrap(),
        fs::read(dir.0.join("a.o")).unwrap()
    );
    assert_eq!(
        fs::read_to_string(dir.0.join("a.d")).unwrap(),
        "a.o: foo.c n.h\n"
    );
}

#[test]
fn parallel_link_and_empty_timing_reports_are_bounded() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let empty = PhaseTimings::default();
    assert_eq!(empty.million_tokens_per_second(), 0.0);
    let text = empty.to_string();
    assert!(!text.contains("NaN") && !text.contains("inf"));
    let dir = Scratch::new("parallel");
    let mut argv = vec![
        "gpucc-ng".into(),
        "--freestanding".into(),
        "-ftime-report".into(),
    ];
    for i in 0..8 {
        let src = dir.0.join(format!("p{i}.c"));
        let mut body = String::new();
        for j in 0..(i + 1) * 10 {
            body.push_str(&format!(
                "int calc_{i}_{j}(int n) {{ return n * n + {j}; }}\n"
            ));
        }
        if i == 0 {
            body.push_str("int main(void) { return calc_0_0(0); }\n");
        }
        fs::write(&src, body).unwrap();
        argv.push(src.to_string_lossy().into_owned());
    }
    argv.extend([
        "-o".into(),
        dir.0.join("linked").to_string_lossy().into_owned(),
    ]);
    let report = run_driver_argv(&argv).unwrap().unwrap();
    assert_eq!(report.compiled_source_tus, 8);
    let t = report.phase_timings;
    assert!(t.preproc_us > 0 && t.frontend_mir_us > 0 && t.codegen_elf_us > 0 && t.link_us > 0);
    let sum = t.preproc_us
        + t.token_norm_us
        + t.frontend_mir_us
        + t.inline_asm_us
        + t.codegen_elf_us
        + t.link_us;
    assert!(sum <= t.total_wall_us, "{t}");
}

#[test]
fn raw_text_and_device_modes_do_not_alias() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Scratch::new("modes");
    let daemon = dir.daemon();
    let compile =
        |src: &str, args: &[&str]| rpc(daemon.socket_path(), &dir.request(src, args)).output_bytes;
    let mut hits = 0;
    for (src, body) in [
        ("text.i", "int x = 1;"),
        ("text.ii", "int x = 1;"),
        ("asm.s", ".data\n.long 1\n"),
        ("asm.S", "#define N 1\n.data\n.long N\n"),
    ] {
        fs::write(dir.0.join(src), body).unwrap();
        let obj = compile(src, &["-c"]);
        assert_eq!(obj, compile(src, &["-c"]));
        hits += 1;
        let other_arch = if TargetArch::host_default() == TargetArch::AArch64 {
            "--target=x86_64"
        } else {
            "--target=aarch64"
        };
        assert_ne!(obj, compile(src, &["-c", other_arch]));
        assert!(compile(src, &["-c", "-fPIC"]).starts_with(b"\x7fELF"));
        assert_eq!(daemon.metrics().memo_hits, hits);
        fs::write(dir.0.join(src), body.replace('1', "2")).unwrap();
        assert_ne!(obj, compile(src, &["-c"]));
        assert_eq!(daemon.metrics().memo_hits, hits);
    }
    let src = "kernel.cu";
    fs::write(
        dir.0.join(src),
        "__global__ void kernel(int *p) { *p = 7; }\n",
    )
    .unwrap();
    for args in [
        &["-ptx"][..],
        &["-S", "--target=nvptx64"],
        &["-fatbin"],
        &["-ptx", "-gencode=arch=compute_89,code=sm_89"],
        &["-c"],
        &["-c", "--cuda-host-only"],
        &["-c", "-fgpu-rdc"],
        &["-c", "--cuda-device-only"],
    ] {
        let out = compile(src, args);
        assert_eq!(daemon.metrics().memo_hits, hits, "{args:?}");
        match args[0] {
            "-ptx" | "-S" => assert!(String::from_utf8_lossy(&out).contains(".entry")),
            "-fatbin" => assert!(!parse_fatbin_container(&out).unwrap().is_empty()),
            _ if args.contains(&"--cuda-device-only") => {
                assert!(!parse_fatbin_container(&out).unwrap().is_empty())
            }
            _ => assert!(out.starts_with(b"\x7fELF")),
        }
        assert_eq!(out, compile(src, args));
        hits += 1;
        assert_eq!(daemon.metrics().memo_hits, hits);
    }
    for (mode, filename) in [("-ptx", "a.ptx"), ("-fatbin", "a.fatbin")] {
        let out = dir
            .command()
            .env(GPUCC_SOCKET_ENV, daemon.socket_path())
            .args(["--freestanding", "-ftime-report", mode, src])
            .output()
            .unwrap();
        check_table(&out);
        assert!(out.stdout.is_empty());
        assert!(String::from_utf8_lossy(&out.stderr).contains("Artifact memo: hit"));
        assert!(dir.0.join(filename).is_file());
        hits += 1;
        assert_eq!(daemon.metrics().memo_hits, hits);
    }
    if let Some(ptxas) = common::try_ptxas() {
        let opts = ["-cubin", "--ptxas", ptxas.to_str().unwrap()];
        let cubin = compile(src, &opts);
        assert!(cubin.starts_with(b"\x7fELF"));
        assert_eq!(daemon.metrics().memo_hits, hits);
        assert_eq!(compile(src, &opts), cubin);
        assert_eq!(daemon.metrics().memo_hits, hits + 1);
    }
}

#[test]
fn mutable_assembler_replacement_and_failure_never_serve_stale_cubins() {
    use std::os::unix::fs::PermissionsExt;
    let Some(shell) = common::host_tool("sh") else {
        return;
    };
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Scratch::new("assembler");
    fs::write(dir.0.join("k.cu"), "__global__ void k() {}\n").unwrap();
    let daemon = dir.daemon();
    let req = dir.request("k.cu", &["-cubin", "--ptxas", "./ptxas"]);
    let tool = dir.0.join("ptxas");
    let install = |payload: &str| {
        // `ptxas -arch sm_90 input.ptx -o output.cubin`
        fs::write(&tool, format!("#!{}\n{payload}\n", shell.display())).unwrap();
        fs::set_permissions(&tool, fs::Permissions::from_mode(0o755)).unwrap();
    };
    install(r#"printf first > "$5""#);
    assert_eq!(rpc(daemon.socket_path(), &req).output_bytes, b"first");
    assert_eq!(rpc(daemon.socket_path(), &req).output_bytes, b"first");
    install(r#"printf other > "$5""#);
    assert_eq!(rpc(daemon.socket_path(), &req).output_bytes, b"other");
    fs::set_permissions(&tool, fs::Permissions::from_mode(0o644)).unwrap();
    assert_ne!(
        CoalescerClient::compile(daemon.socket_path(), &req)
            .unwrap()
            .exit_code,
        0
    );
    install("exit 1");
    for _ in 0..2 {
        let res = CoalescerClient::compile(daemon.socket_path(), &req).unwrap();
        assert_ne!(res.exit_code, 0);
        assert!(res.output_bytes.is_empty());
    }
    assert_eq!(daemon.metrics().memo_hits, 1);
    install(r#"printf first > "$5""#);
    assert_eq!(rpc(daemon.socket_path(), &req).output_bytes, b"first");
    assert_eq!(daemon.metrics().memo_hits, 2);

    // Successful assemblers can still issue warnings. Those diagnostics
    // must be independent of banners, timing records and artifact bytes.
    install(r#"printf 'ptxas warning: %s' "$3" >&2; printf cubin > "$5""#);
    let local = dir
        .command()
        .args([
            "--freestanding",
            "-cubin",
            "--ptxas",
            "./ptxas",
            "k.cu",
            "-o",
            "-",
        ])
        .output()
        .unwrap();
    assert!(local.status.success());
    assert_eq!(local.stdout, b"cubin");
    assert_eq!(local.stderr, b"ptxas warning: <input.ptx>\n");
    for _ in 0..2 {
        let response = rpc(daemon.socket_path(), &req);
        assert_eq!(response.output_bytes, local.stdout);
        assert_eq!(response.diagnostics.as_bytes(), local.stderr);
    }
    assert_eq!(daemon.metrics().memo_hits, 3);

    // Change the tool between computing the key and publishing the result.
    // Restoring the old script must actually execute it, not find stale output.
    if let Some(mv) = common::host_tool("mv") {
        let replacement = format!(r#"{} replacement "$0"; printf moving > "$5""#, mv.display());
        install(&replacement);
        fs::write(dir.0.join("replacement"), "replaced").unwrap();
        assert_eq!(rpc(daemon.socket_path(), &req).output_bytes, b"moving");
        assert_eq!(fs::read(&tool).unwrap(), b"replaced");
        install(&replacement);
        fs::write(dir.0.join("replacement"), "replaced").unwrap();
        assert_eq!(rpc(daemon.socket_path(), &req).output_bytes, b"moving");
        assert_eq!(fs::read(&tool).unwrap(), b"replaced");
        assert_eq!(daemon.metrics().memo_hits, 3);
    }
}

#[test]
fn binary_and_ptx_stdout_are_byte_exact_on_local_and_warm_timed_calls() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Scratch::new("stdout");
    fs::write(dir.0.join("src.c"), "int value(void) { return 42; }\n").unwrap();
    fs::write(dir.0.join("src.cu"), "__global__ void kernel() {}\n").unwrap();
    fs::write(dir.0.join("src.s"), ".data\n.long 42\n").unwrap();
    let daemon = dir.daemon();
    for (i, args) in [
        &["-c", "src.c"][..],
        &["-c", "src.s"],
        &["-S", "--target=nvptx64", "src.cu"],
        &["-ptx", "src.cu"],
    ]
    .iter()
    .enumerate()
    {
        let local = dir
            .command()
            .args(*args)
            .args(["-o", "out"])
            .output()
            .unwrap();
        assert!(
            local.status.success() && local.stderr.is_empty(),
            "{local:?}"
        );
        let golden = fs::read(dir.0.join("out")).unwrap();
        assert!(!golden.is_empty());
        for (routed, timed) in [(false, true), (true, false), (true, true)] {
            let mut cmd = dir.command();
            if routed {
                cmd.env(GPUCC_SOCKET_ENV, daemon.socket_path());
            }
            if timed {
                cmd.arg("-ftime-report");
            }
            let output = cmd.args(*args).args(["-o", "-"]).output().unwrap();
            assert!(output.status.success(), "{output:?}");
            assert_eq!(output.stdout, golden, "{args:?}, routed={routed}");
            assert!(!dir.0.join("-").exists());
            if timed {
                check_table(&output);
                assert_eq!(
                    String::from_utf8_lossy(&output.stderr).contains("Artifact memo: hit"),
                    routed
                );
            } else {
                assert!(output.stderr.is_empty());
            }
        }
        assert_eq!(daemon.metrics().memo_hits, i as u64 + 1);
    }
}

#[test]
fn rdc_callbacks_and_assembly_file_symbols_follow_the_logical_input() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Scratch::new("paths");
    let daemon = dir.daemon();
    // Hosted (not freestanding) CUDA emits registration code and a path-derived
    // __nv_module_id. Two spellings can even name the same physical file.
    fs::write(
        dir.0.join("kernel.cu"),
        "__global__ void k() {} int host() { return 1; }\n",
    )
    .unwrap();
    // A path-looking literal must not prevent __FILE__ remapping, and a
    // literal from a header must not itself be rewritten as __FILE__.
    fs::write(
        dir.0.join("symbol.S"),
        format!(
            ".file __FILE__\n.data\n.ascii \"{}/constant\"\n",
            dir.0.display()
        ),
    )
    .unwrap();
    fs::write(
        dir.0.join("literal.h"),
        format!(".ascii \"{}/keep\"\n", dir.0.display()),
    )
    .unwrap();
    fs::write(
        dir.0.join("included.S"),
        ".file __FILE__\n.data\n#include \"literal.h\"\n",
    )
    .unwrap();
    let mut ids = Vec::new();
    let mut hits = 0;
    for src in [
        "kernel.cu",
        "./kernel.cu",
        "symbol.S",
        "./symbol.S",
        "included.S",
    ] {
        let flags = if src.ends_with(".cu") {
            &["-c", "-fgpu-rdc"][..]
        } else {
            &["-c"][..]
        };
        let mut req = dir.request(src, flags);
        req.argv.retain(|a| a != "--freestanding");
        let cold = rpc(daemon.socket_path(), &req);
        assert_eq!(daemon.metrics().memo_hits, hits);
        let local = dir
            .command()
            .args(flags)
            .args([src, "-o", "local.o"])
            .output()
            .unwrap();
        assert!(local.status.success(), "{local:?}");
        assert_eq!(cold.output_bytes, fs::read(dir.0.join("local.o")).unwrap());
        let hit = rpc(daemon.socket_path(), &req);
        hits += 1;
        assert_eq!(daemon.metrics().memo_hits, hits);
        assert_eq!(cold.output_bytes, hit.output_bytes);
        if src.ends_with(".cu") {
            let rdc = extract_rdc_info_from_elf_object(&hit.output_bytes)
                .unwrap()
                .unwrap();
            let id = rdc.module_id.unwrap();
            assert_eq!(id, gpucc_ir::cuda_abi::deterministic_cuda_module_id(src));
            assert_eq!(
                rdc.register_callbacks,
                [format!("__gpucc_register_rdc{id}")]
            );
            ids.push(id);
        } else {
            let elf = common::parse_elf64(&hit.output_bytes);
            let files: Vec<_> = elf
                .symbols
                .iter()
                .filter(|s| s.sym_type == 4)
                .map(|s| s.name.as_str())
                .collect();
            assert_eq!(files, [src]);
        }
    }
    assert_ne!(ids[0], ids[1]);
}

#[test]
fn warm_warnings_depfile_modes_and_permissions_follow_the_client() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Scratch::new("warnings");
    for sub in ["src", "inc", "sys"] {
        fs::create_dir(dir.0.join(sub)).unwrap();
    }
    fs::write(
        dir.0.join("src/t.c"),
        "#include <user.h>\n#include <system.h>\n#warning current\nint n = N;\n",
    )
    .unwrap();
    fs::write(dir.0.join("inc/user.h"), "#warning from header\n").unwrap();
    fs::write(dir.0.join("sys/system.h"), "#define N 7\n").unwrap();
    let daemon = dir.daemon();
    let run = |routed, args: &[&str]| {
        let mut cmd = dir.command();
        if routed {
            cmd.env(GPUCC_SOCKET_ENV, daemon.socket_path());
        }
        let out = cmd
            .args(["-c", "-Iinc", "-isystem", "sys", "src/t.c"])
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        out
    };
    let local = run(false, &["-MD", "-MF", "local.d", "-o", "local.o"]);
    assert_eq!(
        String::from_utf8(local.stderr.clone()).unwrap(),
        "inc/user.h:1: warning: from header\nsrc/t.c:3: warning: current\n"
    );
    let cold = run(true, &["-MD", "-MF", "cold.d", "-o", "cold.o"]);
    assert_eq!(cold.stderr, local.stderr);
    assert_eq!(
        fs::read_to_string(dir.0.join("cold.d")).unwrap(),
        "cold.o: src/t.c inc/user.h sys/system.h\n"
    );
    for name in ["t.o", "t.d"] {
        let path = dir.0.join(name);
        fs::write(&path, "old").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        fs::hard_link(&path, dir.0.join(format!("old-{name}"))).unwrap();
    }
    let warm = run(true, &["-MMD"]);
    assert_eq!(daemon.metrics().memo_hits, 1);
    assert_eq!(warm.stderr, local.stderr);
    assert!(warm.stdout.is_empty() && cold.stdout.is_empty());
    assert_eq!(
        fs::read_to_string(dir.0.join("t.d")).unwrap(),
        "t.o: src/t.c inc/user.h\n"
    );
    assert_eq!(
        fs::read(dir.0.join("t.o")).unwrap(),
        fs::read(dir.0.join("local.o")).unwrap()
    );
    for suffix in ["o", "d"] {
        let mode = |stem| {
            fs::metadata(dir.0.join(format!("{stem}.{suffix}")))
                .unwrap()
                .mode()
        };
        assert_eq!(mode("t"), mode("cold"));
        assert_eq!(mode("t"), mode("local"));
        assert_eq!(mode("t") & 0o111, 0);
        assert_eq!(
            fs::read(dir.0.join(format!("old-t.{suffix}"))).unwrap(),
            b"old"
        );
    }
    let to_stdout = run(
        true,
        &[
            "-MD", "-MF", "-", "-MT", "literal", "-MQ", "a b.o", "-o", "out.o",
        ],
    );
    assert_eq!(daemon.metrics().memo_hits, 2);
    assert_eq!(
        to_stdout.stdout,
        b"literal a\\ b.o: src/t.c inc/user.h sys/system.h\n"
    );
    assert_eq!(to_stdout.stderr, local.stderr);
    assert!(!dir.0.join("-").exists());
    // Same expanded tokens and source locations, different non-fatal diagnostic.
    fs::write(
        dir.0.join("src/t.c"),
        "#include <user.h>\n#include <system.h>\n#warning changed\nint n = N;\n",
    )
    .unwrap();
    let changed = run(true, &[]);
    assert_eq!(changed.stderr, run(false, &[]).stderr);
    assert!(String::from_utf8_lossy(&changed.stderr).contains("warning: changed"));
    assert_eq!(daemon.metrics().memo_hits, 2);
    assert_eq!(run(true, &[]).stderr, changed.stderr);
    assert_eq!(daemon.metrics().memo_hits, 3);
    assert!(run(true, &["-w"]).stderr.is_empty());
}

#[test]
fn concurrent_clients_own_their_reports_even_if_the_server_env_opts_in() {
    use std::sync::Barrier;
    use std::thread;

    // Keep the server process environment separate from the parent test suite.
    const CHILD: &str = "GPUCC_TEST_TIMED_SERVER_CHILD";
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os(CHILD).is_none() {
        let out = Command::new(std::env::current_exe().unwrap())
            .env(CHILD, "1")
            .env("GPUCC_TIME_REPORT", "1")
            .args([
                "--exact",
                "concurrent_clients_own_their_reports_even_if_the_server_env_opts_in",
                "--nocapture",
            ])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        assert!(String::from_utf8_lossy(&out.stdout).contains("1 passed"));
        assert!(!String::from_utf8_lossy(&out.stderr).contains("phase timing report"));
        return;
    }
    let dir = Scratch::new("concurrent");
    fs::write(dir.0.join("input.c"), "int f(void) { return 7; }\n").unwrap();
    fs::write(dir.0.join("bad.c"), "#error broken\n").unwrap();
    let daemon = start_resident_daemon(&DaemonCliOptions {
        socket_path: Some(dir.0.join("ng.sock")),
        window_ms: Some(20),
        max_batch: Some(16),
    })
    .unwrap();
    let sock = daemon.socket_path();
    let plain = rpc(sock, &dir.request("input.c", &["-c"]));
    assert!(plain.diagnostics.is_empty());
    let barrier = Barrier::new(8);
    thread::scope(|scope| {
        for i in 0..8 {
            let (dir, barrier, artifact) = (&dir, &barrier, &plain.output_bytes);
            scope.spawn(move || {
                let mut cmd = dir.command();
                cmd.env(GPUCC_SOCKET_ENV, sock).args([
                    "--freestanding",
                    "-c",
                    "input.c",
                    "-o",
                    "-",
                ]);
                match i % 4 {
                    0 => {
                        cmd.arg("-ftime-report");
                    }
                    1 => {
                        cmd.env("GPUCC_TIME_REPORT", "1");
                    }
                    2 => {
                        cmd.env("GPUCC_TIME_REPORT", "0");
                    }
                    _ => {}
                }
                if i >= 4 {
                    cmd.arg("-v");
                }
                barrier.wait();
                let out = cmd.output().unwrap();
                assert!(out.status.success(), "{out:?}");
                assert_eq!(&out.stdout, artifact);
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert!(!stderr.contains('\x1e'));
                assert_eq!(stderr.contains("version"), i >= 4, "{stderr}");
                if i % 4 < 2 {
                    check_table(&out);
                    assert!(stderr.contains("Artifact memo: hit"));
                } else {
                    assert!(!stderr.contains("phase timing report"));
                    assert_eq!(stderr.is_empty(), i < 4);
                }
            });
        }
    });
    let metrics = daemon.metrics();
    assert_eq!(metrics.memo_hits, 8);
    assert!(
        metrics
            .coalescer
            .waves
            .iter()
            .any(|wave| wave.tu_sources.len() > 1)
    );
    for timed in [false, true] {
        let mut cmd = dir.command();
        if timed {
            cmd.env("GPUCC_TIME_REPORT", "1");
        }
        let out = cmd
            .env(GPUCC_SOCKET_ENV, sock)
            .args(["-c", "bad.c"])
            .output()
            .unwrap();
        assert!(!out.status.success() && out.stdout.is_empty());
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(err.contains("broken") && !err.contains('\x1e'));
        assert_eq!(
            err.matches("phase timing report").count(),
            usize::from(timed)
        );
    }
}

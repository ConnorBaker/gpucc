//! Exercise the public invocation, CLI, and real resident RPC boundaries.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use gpucc_driver::{
    CoalescerClient, CompileRequest, CompileResponse, ContentDigest128, DaemonCliOptions,
    DriverEnv, TargetArch, parse_fatbin_container,
};
use gpucc_ng::daemon::{GPUCC_SOCKET_ENV, ResidentDaemonHandle, start_resident_daemon};
use gpucc_ng::run_driver_argv;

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
fn raw_text_and_device_modes_do_not_alias() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Scratch::new("modes");
    let daemon = dir.daemon();
    let compile =
        |src: &str, args: &[&str]| rpc(daemon.socket_path(), &dir.request(src, args)).output_bytes;
    let mut hits = 0;
    for (src, body) in [("text.i", "int x = 1;"), ("asm.s", ".data\n.long 1\n")] {
        fs::write(dir.0.join(src), body).unwrap();
        let obj = compile(src, &["-c"]);
        assert_eq!(obj, compile(src, &["-c"]));
        hits += 1;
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
        &["-c"],
    ] {
        let out = compile(src, args);
        assert_eq!(daemon.metrics().memo_hits, hits, "{args:?}");
        match args[0] {
            "-ptx" | "-S" => assert!(String::from_utf8_lossy(&out).contains(".entry")),
            "-fatbin" => assert!(!parse_fatbin_container(&out).unwrap().is_empty()),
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
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_none()
        && let Some(ptxas) = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
            .map(|dir| dir.join("ptxas"))
            .find(|path| path.is_file())
    {
        let opts = ["-cubin", "--ptxas", ptxas.to_str().unwrap()];
        let cubin = compile(src, &opts);
        assert!(cubin.starts_with(b"\x7fELF"));
        assert_eq!(daemon.metrics().memo_hits, hits);
        assert_eq!(compile(src, &opts), cubin);
        assert_eq!(daemon.metrics().memo_hits, hits + 1);
    }
}

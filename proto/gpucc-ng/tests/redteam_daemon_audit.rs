#![forbid(unsafe_code)]
//! Independent Adversarial Red-Team Audit Suite (`redteam_daemon_audit.rs`) for Resident
//! `gpucc-ng --daemon`, Transparent `GPUCC_SOCKET` Wave Coalescing, & `gpucc-hal` `LEX_DYCK` Waves.
//!
//! Exercises 5 adversarial daemon, `cwd`, Nixpkgs wrapper, socket lifecycle, and HAL wave traps:
//! 1. **TRAP 1**: Daemon spawned with `.current_dir("/")` & poisoned daemon env while clients in
//!    distinct `cwd`s use relative `@rel_sub/flags.rsp` (including nested `@rel_sub/nested.rsp`,
//!    `-I rel_inc`, `-DVAL="\"hello world\""` / `-DWORDS="hello world"`, relative `src/foo.c`),
//!    `-include rel_pre.h` (both in client `cwd` with subdir source AND inside `-I rel_inc`),
//!    all 5 include tiers (`-iquote`, `-I`, `-isystem`, builtin, `-idirafter`, plus `./` prefix),
//!    default `.o` & `.d` output with NO `-o` (`gpucc-ng -MMD -c sub/bar.c` -> `./bar.o`, `./bar.d`),
//!    `.S` preprocessed assembly, `.s` raw assembly, `.cu` CUDA (including bare `PTXAS=ptxas`
//!    resolved from client `PATH`), and `-o /dev/null` / `-MF /dev/null` / symlink-to-`/dev/null`.
//! 2. **TRAP 2**: 8 concurrent clients arriving inside ONE `25 ms` coalescing window sharing ONE
//!    `AbiWaveKey` batch, each with distinct `NIX_CFLAGS_COMPILE` (quoted strings with spaces),
//!    distinct `C_INCLUDE_PATH` pointing to 8 different private `<config.h>` headers with the
//!    exact same filename `config.h`, distinct `-DFOO=<id>`, and distinct `SOURCE_DATE_EPOCH`
//!    (`__DATE__` / `__TIME__`), verifying zero cross-client macro, include, or `HeaderCache` leak.
//! 3. **TRAP 3**: Non-routable CLI modes (`-c a.c b.c`, compile-and-link, `-E`, `-fsyntax-only`,
//!    `-M`, `-MM`, `-dumpmachine`, `-dumpversion`, `--version`, `-v`, and stdin `-x c -c - -o stdin.o`
//!    / `-E -`) with `GPUCC_SOCKET` pointing to a live daemon behave identically to `GPUCC_SOCKET`
//!    unset with zero misrouted daemon requests (`total_requests == 0`).
//! 4. **TRAP 4**: Stale dead Unix socket (`ECONNREFUSED`) auto-recovery on `--daemon` startup vs
//!    live daemon protection (second `--daemon` on an active socket refuses with non-zero exit and
//!    NEVER unlinks or hijacks the live daemon's socket, nor unlinks non-socket regular files).
//! 5. **TRAP 5**: `HybridBackend::fused_lex_dyck_multi_tu_wave` with `&[]`, `&[b""]`, `&[b"", b""]`,
//!    and `GrainPolicy::all_zero()` across NVIDIA GB10, Mesa `lavapipe`, and `ForceCpu`, verifying
//!    exact `BackendStatsSnapshot` counters and zero-allocation `UnifiedBuffer` pool reuse.

use std::fs;
use std::io::Write;
use std::os::unix::fs::{FileTypeExt, symlink};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::{Arc, Barrier, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use gpucc_driver::{CoalescerClient, CompileRequest, ContentDigest128};
use gpucc_hal::{
    DeviceKind, GrainPolicy, HalConfig, HybridBackend, SelectionEnv, WaveBackend,
    WaveDevicePreference,
};
use gpucc_ir::algebra::ParallelCpuBackend;
use gpucc_ng::daemon::{GPUCC_SOCKET_ENV, start_resident_daemon};
use gpucc_ng::toolchain::DaemonCliOptions;
use gpucc_vk::monoid::{cpu_lex_cpp20_source_states, lex_state};
use gpucc_vk::wave_batch::cpu_code_only_dyck_summaries;

/// Process-local lock serializing tests that open a `VkInstance` or spawn a Vulkan-backed daemon.
static VK_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_vk_test() -> MutexGuard<'static, ()> {
    VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn ng_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_gpucc-ng"))
}

fn scratch_dir(tag: &str) -> PathBuf {
    // Keep Unix domain socket paths short (`< 108` bytes `sun_path` limit on Linux).
    let dir = PathBuf::from(format!("/tmp/gng_rt_{}_{}", std::process::id(), tag));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create red-team scratch dir");
    dir
}

fn exec_native_binary(bin: &Path) -> i32 {
    for attempt in 0..200 {
        match Command::new(bin).status() {
            Ok(st) => return st.code().unwrap_or(-1),
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                thread::sleep(Duration::from_millis(1));
            }
            Err(e) => panic!("failed executing linked binary `{}`: {e}", bin.display()),
        }
    }
    unreachable!()
}

fn run_with_stdin(mut cmd: Command, stdin_bytes: &[u8]) -> Output {
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn child with stdin");
    if let Some(mut sin) = child.stdin.take() {
        sin.write_all(stdin_bytes).expect("write stdin bytes");
    }
    child.wait_with_output().expect("wait child with stdin")
}

/// RAII subprocess guard ensuring every spawned `gpucc-ng --daemon` child is stopped, killed,
/// waited, and its socket unlinked even if a test panics midway.
struct DaemonChildGuard {
    child: Option<Child>,
    sock_path: PathBuf,
}

impl DaemonChildGuard {
    fn spawn_in_root_cwd(sock_path: PathBuf, window_ms: u64, max_batch: usize) -> Self {
        let mut cmd = Command::new(ng_bin());
        cmd.current_dir("/")
            .arg("--daemon")
            .arg("--daemon-sock")
            .arg(&sock_path)
            .arg(format!("--daemon-window-ms={window_ms}"))
            .arg(format!("--daemon-max-batch={max_batch}"))
            .env_remove(GPUCC_SOCKET_ENV)
            // Poison daemon environment so any accidental fallback to daemon process env is caught!
            .env("PATH", "")
            .env("NIX_CFLAGS_COMPILE", "-DDAEMON_ENV_POISON=999 -DFOO=999")
            .env("C_INCLUDE_PATH", "/nonexistent_daemon_c_inc_poison")
            .env("SOURCE_DATE_EPOCH", "0")
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let child = cmd.spawn().expect("spawn `gpucc-ng --daemon` in cwd `/`");
        let mut guard = Self {
            child: Some(child),
            sock_path,
        };
        guard.wait_until_listening();
        guard
    }

    fn wait_until_listening(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if let Some(child) = self.child.as_mut()
                && let Ok(Some(status)) = child.try_wait()
            {
                let mut stderr_s = String::new();
                if let Some(mut err_pipe) = child.stderr.take() {
                    let _ = std::io::Read::read_to_string(&mut err_pipe, &mut stderr_s);
                }
                panic!(
                    "`gpucc-ng --daemon` exited prematurely ({status}) before binding `{}`:\n{stderr_s}",
                    self.sock_path.display()
                );
            }
            if self.sock_path.exists() && UnixStream::connect(&self.sock_path).is_ok() {
                return;
            }
            thread::sleep(Duration::from_millis(2));
        }
        panic!(
            "timed out waiting for `gpucc-ng --daemon` socket `{}`",
            self.sock_path.display()
        );
    }

    fn graceful_stop(&mut self) {
        let out = Command::new(ng_bin())
            .current_dir("/")
            .arg("--daemon-stop")
            .arg("--daemon-sock")
            .arg(&self.sock_path)
            .env_remove(GPUCC_SOCKET_ENV)
            .output()
            .expect("run `gpucc-ng --daemon-stop`");
        assert!(
            out.status.success(),
            "`gpucc-ng --daemon-stop` failed ({}):\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        if let Some(mut child) = self.child.take() {
            let st = child.wait().expect("wait daemon subprocess");
            assert!(st.success(), "daemon exited non-zero on stop: {st}");
        }
        assert!(
            !self.sock_path.exists(),
            "daemon socket `{}` must be unlinked on graceful stop",
            self.sock_path.display()
        );
    }
}

impl Drop for DaemonChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = Command::new(ng_bin())
                .arg("--daemon-stop")
                .arg("--daemon-sock")
                .arg(&self.sock_path)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            let _ = child.kill();
            let _ = child.wait();
        }
        let _ = fs::remove_file(&self.sock_path);
    }
}

// ============================================================================
// TRAP 1 — Daemon in `cwd = "/"` While Clients Use Relative `@response.rsp`,
// `-include rel.h`, All 5 Include Tiers, No-`-o` Default Outputs, `.S`/`.s`,
// `.cu`, and `/dev/null`
// ============================================================================

#[test]
fn trap1_daemon_in_root_cwd_relative_rsp_includes_default_outputs_asm_cuda_and_dev_null() {
    let _vk_guard = lock_vk_test();
    let root = scratch_dir("trap1");
    let sock_path = root.join("root_cwd.sock");

    let mut daemon = DaemonChildGuard::spawn_in_root_cwd(sock_path.clone(), 8, 32);

    // ------------------------------------------------------------------------
    // 1A. Client #1 (`client_rsp`): `@rel_sub/flags.rsp` + nested `@rel_sub/nested.rsp`
    //     + `-I rel_inc` + `-DVAL="\"hello world\""` + `-DWORDS="hello world"` + `src/foo.c`
    // ------------------------------------------------------------------------
    let c_rsp = root.join("client_rsp");
    fs::create_dir_all(c_rsp.join("rel_sub")).unwrap();
    fs::create_dir_all(c_rsp.join("rel_inc")).unwrap();
    fs::create_dir_all(c_rsp.join("src")).unwrap();

    fs::write(c_rsp.join("rel_inc/rsp_hdr.h"), "#define RSP_BIAS 5\n").unwrap();
    fs::write(
        c_rsp.join("rel_sub/nested.rsp"),
        "-I rel_inc -DWORDS=\"hello world\"\n",
    )
    .unwrap();
    fs::write(
        c_rsp.join("rel_sub/flags.rsp"),
        "@rel_sub/nested.rsp -c -DVAL=\"\\\"hello world\\\"\" src/foo.c -o foo_out.o\n",
    )
    .unwrap();
    fs::write(
        c_rsp.join("src/foo.c"),
        "#include \"rsp_hdr.h\"\n\
         #ifdef DAEMON_ENV_POISON\n\
         #error \"daemon process NIX_CFLAGS_COMPILE leaked into client!\"\n\
         #endif\n\
         #define STR_INNER(x) #x\n\
         #define STR(x) STR_INNER(x)\n\
         static int streq(const char *a, const char *b) {\n\
             int i = 0;\n\
             while (a[i] && b[i]) { if (a[i] != b[i]) return 0; i = i + 1; }\n\
             return a[i] == b[i];\n\
         }\n\
         int check_rsp_tu(void) {\n\
             if (!streq(VAL, \"hello world\")) return -10;\n\
             if (!streq(STR(WORDS), \"hello world\")) return -11;\n\
             if (!streq(__FILE__, \"src/foo.c\")) return -12;\n\
             return RSP_BIAS + 6; /* 11 */\n\
         }\n",
    )
    .unwrap();

    let rsp_routed = Command::new(ng_bin())
        .current_dir(&c_rsp)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .arg("@rel_sub/flags.rsp")
        .output()
        .expect("run routed @rel_sub/flags.rsp");
    assert!(
        rsp_routed.status.success(),
        "routed @rel_sub/flags.rsp failed:\n{}",
        String::from_utf8_lossy(&rsp_routed.stderr)
    );
    let foo_daemon_bytes = fs::read(c_rsp.join("foo_out.o")).expect("read daemon foo_out.o");

    fs::remove_file(c_rsp.join("foo_out.o")).unwrap();
    let rsp_standalone = Command::new(ng_bin())
        .current_dir(&c_rsp)
        .env_remove(GPUCC_SOCKET_ENV)
        .env_remove("NIX_CFLAGS_COMPILE")
        .arg("@rel_sub/flags.rsp")
        .output()
        .expect("run standalone @rel_sub/flags.rsp");
    assert!(rsp_standalone.status.success());
    let foo_standalone_bytes =
        fs::read(c_rsp.join("foo_out.o")).expect("read standalone foo_out.o");
    assert_eq!(
        foo_daemon_bytes, foo_standalone_bytes,
        "`@rel_sub/flags.rsp` daemon `.o` must be byte-for-byte identical to standalone `.o`"
    );

    // Also send an UNEXPANDED `@rel_sub/flags.rsp` directly via `CoalescerClient::compile` RPC
    // while daemon runs in `cwd = "/"` to prove server-side recursive `@response` expansion!
    let direct_rpc = CoalescerClient::compile(
        &sock_path,
        &CompileRequest {
            cwd: c_rsp.to_string_lossy().into_owned(),
            source_path: "src/foo.c".to_string(),
            output_path: "foo_rpc.o".to_string(),
            target_arch: "host_rpc_test".to_string(),
            codegen_abi_flags_digest: ContentDigest128::ZERO,
            tu_closure_digest: ContentDigest128::ZERO,
            argv: vec![
                "gpucc-ng".to_string(),
                "--__gpucc-env-present=1".to_string(),
                "@rel_sub/flags.rsp".to_string(),
            ],
        },
    )
    .expect("direct RPC with unexpanded @rel_sub/flags.rsp");
    assert_eq!(
        direct_rpc.exit_code, 0,
        "server-side recursive @response expansion failed in cwd `/`: {}",
        direct_rpc.diagnostics
    );
    assert_eq!(direct_rpc.output_bytes, foo_standalone_bytes);

    // ------------------------------------------------------------------------
    // 1B. Client #2 (`client_tiers`): `-include rel_pre.h` (in client cwd while
    //     source is `sub/tiers.c`) + `-include inc_tier_pre.h` (found in `-I rel_inc`)
    //     + `-iquote rel_q` + `-I ./rel_dot_inc` + `-isystem rel_sys` + `-idirafter rel_after`
    // ------------------------------------------------------------------------
    let c_tiers = root.join("client_tiers");
    for d in [
        "sub",
        "rel_q",
        "rel_inc",
        "rel_dot_inc",
        "rel_sys",
        "rel_after",
    ] {
        fs::create_dir_all(c_tiers.join(d)).unwrap();
    }
    fs::write(c_tiers.join("rel_pre.h"), "#define PRE_CWD_VAL 3\n").unwrap();
    fs::write(
        c_tiers.join("rel_inc/inc_tier_pre.h"),
        "#define PRE_INC_VAL 4\n",
    )
    .unwrap();
    fs::write(c_tiers.join("rel_q/q_hdr.h"), "#define Q_VAL 2\n").unwrap();
    fs::write(
        c_tiers.join("rel_dot_inc/dot_hdr.h"),
        "static const char *dot_hdr_file(void) { return __FILE__; }\n",
    )
    .unwrap();
    fs::write(c_tiers.join("rel_sys/sys_hdr.h"), "#define SYS_VAL 5\n").unwrap();
    // Put a shadowed `sys_hdr.h` in `rel_after` to verify `-isystem` beats `-idirafter`, plus a
    // unique `after_hdr.h` in `rel_after`!
    fs::write(c_tiers.join("rel_after/sys_hdr.h"), "#define SYS_VAL 999\n").unwrap();
    fs::write(c_tiers.join("rel_after/after_hdr.h"), "#define AFTER_VAL 6\n").unwrap();
    fs::write(
        c_tiers.join("sub/tiers.c"),
        "#include \"q_hdr.h\"\n\
         #include \"dot_hdr.h\"\n\
         #include <sys_hdr.h>\n\
         #include <after_hdr.h>\n\
         static int streq2(const char *a, const char *b) {\n\
             int i = 0;\n\
             while (a[i] && b[i]) { if (a[i] != b[i]) return 0; i = i + 1; }\n\
             return a[i] == b[i];\n\
         }\n\
         int check_tiers_tu(void) {\n\
             if (!streq2(dot_hdr_file(), \"./rel_dot_inc/dot_hdr.h\")) return -20;\n\
             if (!streq2(__FILE__, \"./sub/tiers.c\")) return -21;\n\
             return PRE_CWD_VAL + PRE_INC_VAL + Q_VAL + SYS_VAL + AFTER_VAL; /* 20 */\n\
         }\n",
    )
    .unwrap();

    let tier_args = [
        "-MMD",
        "-include",
        "rel_pre.h",
        "-include",
        "inc_tier_pre.h",
        "-iquote",
        "rel_q",
        "-I",
        "rel_inc",
        "-I",
        "./rel_dot_inc",
        "-isystem",
        "rel_sys",
        "-idirafter",
        "rel_after",
        "-c",
        "./sub/tiers.c",
        "-o",
        "tiers.o",
    ];
    let tiers_routed = Command::new(ng_bin())
        .current_dir(&c_tiers)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(tier_args)
        .output()
        .expect("run routed tiers.c");
    assert!(
        tiers_routed.status.success(),
        "routed tiers.c failed:\n{}",
        String::from_utf8_lossy(&tiers_routed.stderr)
    );
    let tiers_daemon_o = fs::read(c_tiers.join("tiers.o")).unwrap();
    let tiers_daemon_d = fs::read_to_string(c_tiers.join("tiers.d")).unwrap();

    fs::remove_file(c_tiers.join("tiers.o")).unwrap();
    fs::remove_file(c_tiers.join("tiers.d")).unwrap();
    let tiers_standalone = Command::new(ng_bin())
        .current_dir(&c_tiers)
        .env_remove(GPUCC_SOCKET_ENV)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(tier_args)
        .output()
        .expect("run standalone tiers.c");
    assert!(
        tiers_standalone.status.success(),
        "standalone tiers.c failed:\n{}",
        String::from_utf8_lossy(&tiers_standalone.stderr)
    );
    let tiers_standalone_o = fs::read(c_tiers.join("tiers.o")).unwrap();
    let tiers_standalone_d = fs::read_to_string(c_tiers.join("tiers.d")).unwrap();
    assert_eq!(tiers_daemon_o, tiers_standalone_o);
    assert_eq!(tiers_daemon_d, tiers_standalone_d);
    assert!(
        tiers_daemon_d.contains("rel_pre.h")
            && tiers_daemon_d.contains("rel_inc/inc_tier_pre.h")
            && tiers_daemon_d.contains("rel_q/q_hdr.h")
            && tiers_daemon_d.contains("./rel_dot_inc/dot_hdr.h")
            && !tiers_daemon_d.contains("sys_hdr.h")
            && !tiers_daemon_d.contains("after_hdr.h"),
        "unexpected `-MMD` depfile contents:\n{tiers_daemon_d}"
    );

    // CMake/Ninja pattern: ABSOLUTE source path inside `c_tiers` + RELATIVE `-I rel_dot_inc` where
    // BOTH the absolute source AND the relative header expand `__FILE__`!
    let abs_src_c = c_tiers.join("sub/abs_cmake_tu.c");
    fs::write(
        &abs_src_c,
        "#include \"dot_hdr.h\"\n\
         const char *abs_src_file(void) { return __FILE__; }\n\
         const char *rel_hdr_file(void) { return dot_hdr_file(); }\n",
    )
    .unwrap();
    let abs_src_str = abs_src_c.to_string_lossy().into_owned();
    let abs_routed = Command::new(ng_bin())
        .current_dir(&c_tiers)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(["-MMD", "-I", "rel_dot_inc", "-c", &abs_src_str, "-o", "abs_d.o"])
        .output()
        .unwrap();
    let abs_standalone = Command::new(ng_bin())
        .current_dir(&c_tiers)
        .env_remove(GPUCC_SOCKET_ENV)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(["-MMD", "-I", "rel_dot_inc", "-c", &abs_src_str, "-o", "abs_s.o"])
        .output()
        .unwrap();
    assert!(abs_routed.status.success() && abs_standalone.status.success());
    assert_eq!(
        fs::read(c_tiers.join("abs_d.o")).unwrap(),
        fs::read(c_tiers.join("abs_s.o")).unwrap(),
        "CMake absolute-source + relative-`-I` `.o` (`__FILE__`) must match standalone byte-for-byte!"
    );
    assert_eq!(
        fs::read_to_string(c_tiers.join("abs_d.d")).unwrap(),
        fs::read_to_string(c_tiers.join("abs_s.d")).unwrap().replace("abs_s.o:", "abs_d.o:"),
        "CMake absolute-source + relative-`-I` `.d` must match standalone!"
    );

    // ------------------------------------------------------------------------
    // 1C. Client #3 (`client_no_o`): `gpucc-ng -MMD -c sub/bar.c` with NO `-o`!
    //     Must write `./bar.o` and `./bar.d` in `client_no_o`, NOT `sub/bar.o` and NOT `/bar.o`!
    // ------------------------------------------------------------------------
    let c_no_o = root.join("client_no_o");
    fs::create_dir_all(c_no_o.join("sub")).unwrap();
    fs::write(c_no_o.join("sub/bar_local.h"), "#define BAR_VAL 9\n").unwrap();
    fs::write(
        c_no_o.join("sub/bar.c"),
        "#include \"bar_local.h\"\nint check_bar_tu(void) { return BAR_VAL; }\n",
    )
    .unwrap();

    let bar_routed = Command::new(ng_bin())
        .current_dir(&c_no_o)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(["-MMD", "-c", "sub/bar.c"])
        .output()
        .expect("run routed -MMD -c sub/bar.c without -o");
    assert!(
        bar_routed.status.success(),
        "routed -c sub/bar.c failed:\n{}",
        String::from_utf8_lossy(&bar_routed.stderr)
    );
    assert!(
        c_no_o.join("bar.o").is_file(),
        "default .o must be written to `./bar.o` in client cwd"
    );
    assert!(
        c_no_o.join("bar.d").is_file(),
        "default .d must be written to `./bar.d` in client cwd"
    );
    assert!(
        !c_no_o.join("sub/bar.o").exists() && !c_no_o.join("sub/bar.d").exists(),
        "must NEVER write default `.o`/`.d` into `sub/`"
    );
    assert!(
        !Path::new("/bar.o").exists() && !Path::new("/bar.d").exists(),
        "must NEVER write default `.o`/`.d` into daemon cwd `/`"
    );
    let bar_daemon_o = fs::read(c_no_o.join("bar.o")).unwrap();
    let bar_daemon_d = fs::read_to_string(c_no_o.join("bar.d")).unwrap();

    fs::remove_file(c_no_o.join("bar.o")).unwrap();
    fs::remove_file(c_no_o.join("bar.d")).unwrap();
    let bar_standalone = Command::new(ng_bin())
        .current_dir(&c_no_o)
        .env_remove(GPUCC_SOCKET_ENV)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(["-MMD", "-c", "sub/bar.c"])
        .output()
        .expect("run standalone -MMD -c sub/bar.c");
    assert!(bar_standalone.status.success());
    assert_eq!(bar_daemon_o, fs::read(c_no_o.join("bar.o")).unwrap());
    assert_eq!(
        bar_daemon_d,
        fs::read_to_string(c_no_o.join("bar.d")).unwrap()
    );

    // ------------------------------------------------------------------------
    // 1D. Client #4 (`client_asm_cu`): `.S` preprocessed assembly, `.s` raw assembly,
    //     and `.cu` CUDA inputs routed through `GPUCC_SOCKET` while daemon is in `/`!
    // ------------------------------------------------------------------------
    let c_asm = root.join("client_asm_cu");
    fs::create_dir_all(c_asm.join("asm_inc")).unwrap();
    fs::create_dir_all(c_asm.join("cu_inc")).unwrap();
    fs::write(c_asm.join("asm_inc/asm_val.h"), "#define ASM_IMM 13\n").unwrap();

    let asm_with_cpp = if cfg!(target_arch = "aarch64") {
        "#include \"asm_val.h\"\n\
         .text\n\
         .globl asm_cpp_fn\n\
         .type asm_cpp_fn, %function\n\
         asm_cpp_fn:\n\
             mov w0, #(ASM_IMM + ASM_CLI_ADD)\n\
             ret\n"
    } else {
        "#include \"asm_val.h\"\n\
         .text\n\
         .globl asm_cpp_fn\n\
         .type asm_cpp_fn, @function\n\
         asm_cpp_fn:\n\
             movl $(ASM_IMM + ASM_CLI_ADD), %eax\n\
             ret\n"
    };
    let asm_raw = if cfg!(target_arch = "aarch64") {
        ".text\n\
         .globl asm_raw_fn\n\
         .type asm_raw_fn, %function\n\
         asm_raw_fn:\n\
             mov w0, #17\n\
             ret\n"
    } else {
        ".text\n\
         .globl asm_raw_fn\n\
         .type asm_raw_fn, @function\n\
         asm_raw_fn:\n\
             movl $17, %eax\n\
             ret\n"
    };
    fs::write(c_asm.join("asm_mod.S"), asm_with_cpp).unwrap();
    fs::write(c_asm.join("raw_mod.s"), asm_raw).unwrap();

    fs::write(c_asm.join("cu_inc/cu_cfg.cuh"), "#define CU_HOST_VAL 19\n").unwrap();
    fs::write(
        c_asm.join("kern.cu"),
        "#include \"cu_cfg.cuh\"\n\
         __global__ void sample_dev_kernel(int *out) { *out = 77; }\n\
         extern \"C\" int check_cuda_tu(void) { return CU_HOST_VAL; }\n",
    )
    .unwrap();

    let st_asm_s = Command::new(ng_bin())
        .current_dir(&c_asm)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args([
            "-I",
            "asm_inc",
            "-DASM_CLI_ADD=4",
            "-c",
            "asm_mod.S",
            "-o",
            "asm_mod.o",
        ])
        .output()
        .expect("compile asm_mod.S via daemon");
    assert!(
        st_asm_s.status.success(),
        "asm_mod.S failed:\n{}",
        String::from_utf8_lossy(&st_asm_s.stderr)
    );

    let st_raw_s = Command::new(ng_bin())
        .current_dir(&c_asm)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(["-c", "raw_mod.s", "-o", "raw_mod.o"])
        .output()
        .expect("compile raw_mod.s via daemon");
    assert!(
        st_raw_s.status.success(),
        "raw_mod.s failed:\n{}",
        String::from_utf8_lossy(&st_raw_s.stderr)
    );

    // Compile `kern.cu` `--freestanding -c` (pure-Rust PTX fatbin, works in Gate A & Gate B!).
    let st_cu = Command::new(ng_bin())
        .current_dir(&c_asm)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(["--freestanding", "-I", "cu_inc", "-c", "kern.cu", "-o", "kern.o"])
        .output()
        .expect("compile kern.cu via daemon");
    assert!(
        st_cu.status.success(),
        "kern.cu via daemon failed:\n{}",
        String::from_utf8_lossy(&st_cu.stderr)
    );

    // When outside `GPUCC_PURE_SANDBOX` and Nix `ptxas` is cached, also test bare `PTXAS=ptxas`
    // resolved strictly from the CLIENT'S `PATH` (remember the daemon was spawned with `PATH=""`!).
    let nix_ptxas_dir =
        Path::new("/nix/store/2gg9bplwmbxjpd7fzy1bsrw9p29di8g1-cuda13.5-cuda_nvcc-13.5.37/bin");
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_none() && nix_ptxas_dir.join("ptxas").is_file() {
        let st_cu_ptxas = Command::new(ng_bin())
            .current_dir(&c_asm)
            .env(GPUCC_SOCKET_ENV, &sock_path)
            .env_remove("NIX_CFLAGS_COMPILE")
            .env("PATH", nix_ptxas_dir)
            .env("PTXAS", "ptxas")
            .args([
                "--freestanding",
                "-I",
                "cu_inc",
                "-c",
                "kern.cu",
                "-o",
                "kern_ptxas.o",
            ])
            .output()
            .expect("compile kern.cu with bare PTXAS=ptxas on client PATH");
        assert!(
            st_cu_ptxas.status.success(),
            "bare `PTXAS=ptxas` on client PATH failed when daemon had `PATH=\"\"`:\n{}",
            String::from_utf8_lossy(&st_cu_ptxas.stderr)
        );
        assert!(c_asm.join("kern_ptxas.o").is_file());
    }

    // Link all Trap-1 daemon-compiled objects together with a `--freestanding` driver `main.c`!
    let main_c = root.join("trap1_main.c");
    fs::write(
        &main_c,
        "int check_rsp_tu(void);\n\
         int check_tiers_tu(void);\n\
         int check_bar_tu(void);\n\
         int asm_cpp_fn(void);\n\
         int asm_raw_fn(void);\n\
         int check_cuda_tu(void);\n\
         int main(void) {\n\
             int a = check_rsp_tu();   /* 11 */\n\
             int b = check_tiers_tu(); /* 20 */\n\
             int c = check_bar_tu();   /*  9 */\n\
             int d = asm_cpp_fn();     /* 17 */\n\
             int e = asm_raw_fn();     /* 17 */\n\
             int f = check_cuda_tu();  /* 19 */\n\
             if (a < 0) return 100 - a;\n\
             if (b < 0) return 100 - b;\n\
             return a + b + c + d + e + f; /* 93 */\n\
         }\n",
    )
    .unwrap();
    let main_o = root.join("trap1_main.o");
    let st_main = Command::new(ng_bin())
        .current_dir(&root)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(["--freestanding", "-c", "trap1_main.c", "-o", "trap1_main.o"])
        .status()
        .unwrap();
    assert!(st_main.success() && main_o.is_file());

    let trap1_exe = root.join("trap1_app");
    let st_link = Command::new(ng_bin())
        .current_dir(&root)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .arg("--freestanding")
        .arg(&main_o)
        .arg(c_rsp.join("foo_out.o"))
        .arg(c_tiers.join("tiers.o"))
        .arg(c_no_o.join("bar.o"))
        .arg(c_asm.join("asm_mod.o"))
        .arg(c_asm.join("raw_mod.o"))
        .arg(c_asm.join("kern.o"))
        .arg("-o")
        .arg(&trap1_exe)
        .output()
        .expect("link trap1 executable");
    assert!(
        st_link.status.success(),
        "trap1 link failed:\n{}",
        String::from_utf8_lossy(&st_link.stderr)
    );
    assert_eq!(exec_native_binary(&trap1_exe), 93);

    // ------------------------------------------------------------------------
    // 1E. Client #5 (`client_devnull`): `-o /dev/null`, `-MMD -o /dev/null`,
    //     `-MMD -MF /dev/null -c probe.c -o probe.o`, and symlink `sym_null.o -> /dev/null`
    // ------------------------------------------------------------------------
    let c_null = root.join("client_devnull");
    fs::create_dir_all(&c_null).unwrap();
    fs::write(c_null.join("probe.h"), "#define PROBE_OK 7\n").unwrap();
    fs::write(
        c_null.join("probe.c"),
        "#include \"probe.h\"\nint main(void) { return PROBE_OK; }\n",
    )
    .unwrap();

    // Case 1: `-c probe.c -o /dev/null`
    let dn1 = Command::new(ng_bin())
        .current_dir(&c_null)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(["-c", "probe.c", "-o", "/dev/null"])
        .output()
        .unwrap();
    assert!(
        dn1.status.success(),
        "`-c probe.c -o /dev/null` failed:\n{}",
        String::from_utf8_lossy(&dn1.stderr)
    );

    // Case 2: `-MMD -c probe.c -o /dev/null` (NO `-MF` — must NOT fail trying to write `/dev/null.d`!)
    let dn2 = Command::new(ng_bin())
        .current_dir(&c_null)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(["-MMD", "-c", "probe.c", "-o", "/dev/null"])
        .output()
        .unwrap();
    assert!(
        dn2.status.success(),
        "`-MMD -c probe.c -o /dev/null` failed:\n{}",
        String::from_utf8_lossy(&dn2.stderr)
    );

    // Case 3: `-MMD -MF /dev/null -c probe.c -o probe.o`
    let dn3 = Command::new(ng_bin())
        .current_dir(&c_null)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(["-MMD", "-MF", "/dev/null", "-c", "probe.c", "-o", "probe.o"])
        .output()
        .unwrap();
    assert!(
        dn3.status.success(),
        "`-MMD -MF /dev/null -c probe.c -o probe.o` failed:\n{}",
        String::from_utf8_lossy(&dn3.stderr)
    );
    assert!(c_null.join("probe.o").is_file());

    // Case 4: Symlink `sym_null.o -> /dev/null` in a writable directory MUST NOT be replaced by
    // `fs::rename` (which would turn the symlink into a regular file instead of discarding bytes!).
    let sym_null_o = c_null.join("sym_null.o");
    symlink("/dev/null", &sym_null_o).unwrap();
    let dn4 = Command::new(ng_bin())
        .current_dir(&c_null)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(["-c", "probe.c", "-o", "sym_null.o"])
        .output()
        .unwrap();
    assert!(dn4.status.success());
    assert!(
        fs::symlink_metadata(&sym_null_o)
            .unwrap()
            .file_type()
            .is_symlink(),
        "`write_artifact_atomic` must preserve symlink to `/dev/null` instead of replacing it via `rename`!"
    );

    // Case 5: Link output `--freestanding probe.c -o sym_null_exe` (`sym_null_exe -> /dev/null`)
    let sym_null_exe = c_null.join("sym_null_exe");
    symlink("/dev/null", &sym_null_exe).unwrap();
    let dn5 = Command::new(ng_bin())
        .current_dir(&c_null)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(["--freestanding", "probe.c", "-o", "sym_null_exe"])
        .output()
        .unwrap();
    assert!(dn5.status.success());
    assert!(
        fs::symlink_metadata(&sym_null_exe)
            .unwrap()
            .file_type()
            .is_symlink(),
        "linker atomic write must preserve symlink to `/dev/null`!"
    );
    assert!(
        fs::metadata("/dev/null")
            .unwrap()
            .file_type()
            .is_char_device(),
        "`/dev/null` must remain a character device"
    );

    daemon.graceful_stop();
    let _ = fs::remove_dir_all(&root);
}

// ============================================================================
// TRAP 2 — Intra-Batch 8-Client Isolation (`NIX_CFLAGS_COMPILE`, `-DFOO`,
// `C_INCLUDE_PATH` Same-Filename `<config.h>`, `SOURCE_DATE_EPOCH`)
// ============================================================================

#[test]
fn trap2_intra_batch_eight_client_isolation_nix_cflags_c_include_path_defines_and_source_date_epoch()
{
    let _vk_guard = lock_vk_test();
    const N_CLIENTS: usize = 8;

    let root = scratch_dir("trap2");
    let sock_path = root.join("wave8.sock");

    // 8 distinct `(SOURCE_DATE_EPOCH, expected __DATE__, expected __TIME__)` triples:
    let epochs: [(&str, &str, &str); N_CLIENTS] = [
        ("0", "Jan  1 1970", "00:00:00"),
        ("315532800", "Jan  1 1980", "00:00:00"),
        ("946684800", "Jan  1 2000", "00:00:00"),
        ("1234567890", "Feb 13 2009", "23:31:30"),
        ("1609459261", "Jan  1 2021", "00:01:01"),
        ("1700000000", "Nov 14 2023", "22:13:20"),
        ("1709208005", "Feb 29 2024", "12:00:05"), // Leap day 2024-02-29!
        ("1893456000", "Jan  1 2030", "00:00:00"),
    ];

    let mut client_dirs = Vec::with_capacity(N_CLIENTS);
    let mut priv_c_incs = Vec::with_capacity(N_CLIENTS);
    let mut nix_cflags_list = Vec::with_capacity(N_CLIENTS);

    for (i, &(_ep, exp_date, exp_time)) in epochs.iter().enumerate() {
        let cdir = root.join(format!("c_{i}"));
        let priv_inc = cdir.join("priv_c_inc");
        let nix_inc = cdir.join("priv_nix_inc");
        fs::create_dir_all(&priv_inc).unwrap();
        fs::create_dir_all(&nix_inc).unwrap();

        // Every client has a DIFFERENT `config.h` with the EXACT SAME FILENAME `config.h` in its
        // private `C_INCLUDE_PATH`, plus a byte-identical `#pragma once` `bridge.h` that includes
        // `"peer_secret.h"` from the same private directory!
        let cfg_secret = (i + 1) * 101;
        let peer_secret = (i + 1) * 37;
        fs::write(
            priv_inc.join("config.h"),
            format!(
                "#ifndef CLIENT_CONFIG_H\n#define CLIENT_CONFIG_H\n\
                 #include \"bridge.h\"\n\
                 #define CLIENT_CFG_VAL {cfg_secret}\n\
                 #endif\n"
            ),
        )
        .unwrap();
        // Identical bytes across all 8 clients (`ContentDigest128` collision in `HeaderCache`!)
        // to prove `#pragma once` + relative `#include "peer_secret.h"` never cross-pollutes!
        fs::write(
            priv_inc.join("bridge.h"),
            "#pragma once\n#include \"peer_secret.h\"\n",
        )
        .unwrap();
        fs::write(
            priv_inc.join("peer_secret.h"),
            format!("#define PEER_SECRET_VAL {peer_secret}\n"),
        )
        .unwrap();

        let nix_hdr_val = (i + 1) * 13;
        fs::write(
            nix_inc.join("nix_extra.h"),
            format!("#define NIX_EXTRA_VAL {nix_hdr_val}\n"),
        )
        .unwrap();

        let nix_flags = format!(
            "-DBANNER=\"\\\"hello from nix {i}\\\"\" -DSPACED_WORDS=\"nix words {i}\" -I {}",
            nix_inc.display()
        );
        let foo_val = 500 + (i * 7);

        let mut src = format!(
            "#include <config.h>\n\
             #include \"nix_extra.h\"\n\
             #define STR_I(x) #x\n\
             #define STR(x) STR_I(x)\n\
             static int eq_s(const char *a, const char *b) {{\n\
                 int k = 0;\n\
                 while (a[k] && b[k]) {{ if (a[k] != b[k]) return 0; k = k + 1; }}\n\
                 return a[k] == b[k];\n\
             }}\n\
             int verify_client_{i}(void) {{\n\
                 if (FOO != {foo_val}) return 10 + {i};\n\
                 if (CLIENT_CFG_VAL != {cfg_secret}) return 20 + {i};\n\
                 if (PEER_SECRET_VAL != {peer_secret}) return 30 + {i};\n\
                 if (NIX_EXTRA_VAL != {nix_hdr_val}) return 40 + {i};\n\
                 if (!eq_s(BANNER, \"hello from nix {i}\")) return 50 + {i};\n\
                 if (!eq_s(STR(SPACED_WORDS), \"nix words {i}\")) return 60 + {i};\n\
                 if (!eq_s(__DATE__, \"{exp_date}\")) return 70 + {i};\n\
                 if (!eq_s(__TIME__, \"{exp_time}\")) return 80 + {i};\n\
                 return 0;\n\
             }}\n"
        );
        // Add enough functions to exceed GPU wave grain and exercise parallel codegen.
        for f in 0..8usize {
            src.push_str(&format!(
                "int pad_fn_{i}_{f}(int x) {{ return (x ^ {foo_val}) + {f}; }}\n"
            ));
        }
        fs::write(cdir.join(format!("client_{i}.c")), src).unwrap();

        client_dirs.push(cdir);
        priv_c_incs.push(priv_inc);
        nix_cflags_list.push(nix_flags);
    }

    // Start in-process resident daemon with `--daemon-window-ms=35` so all 8 concurrent clients
    // enter the EXACT SAME `AbiWaveKey` micro-batch wave!
    let daemon = start_resident_daemon(&DaemonCliOptions {
        socket_path: Some(sock_path.clone()),
        window_ms: Some(35),
        max_batch: Some(64),
    })
    .expect("start in-process resident daemon for Trap 2");

    let barrier = Arc::new(Barrier::new(N_CLIENTS));
    let handles: Vec<_> = (0..N_CLIENTS)
        .map(|i| {
            let bar = Arc::clone(&barrier);
            let cdir = client_dirs[i].clone();
            let c_inc = priv_c_incs[i].clone();
            let nix_cf = nix_cflags_list[i].clone();
            let epoch = epochs[i].0.to_string();
            let sock = sock_path.clone();
            let foo_arg = format!("-DFOO={}", 500 + i * 7);
            thread::spawn(move || {
                let mut cmd = Command::new(ng_bin());
                cmd.current_dir(&cdir)
                    .env(GPUCC_SOCKET_ENV, &sock)
                    .env_remove("NIX_CC_WRAPPER_FLAGS_SET")
                    .env_remove("NIX_CC_WRAPPER_FLAGS_SET_aarch64_unknown_linux_gnu")
                    .env_remove("NIX_CC_WRAPPER_FLAGS_SET_x86_64_unknown_linux_gnu")
                    .env("NIX_CFLAGS_COMPILE", &nix_cf)
                    .env("C_INCLUDE_PATH", &c_inc)
                    .env("SOURCE_DATE_EPOCH", &epoch)
                    .args([
                        &foo_arg,
                        "-c",
                        &format!("client_{i}.c"),
                        "-o",
                        "daemon.o",
                    ]);
                bar.wait();
                cmd.output().expect("spawn Trap 2 client")
            })
        })
        .collect();

    for (i, h) in handles.into_iter().enumerate() {
        let out = h.join().unwrap();
        assert!(
            out.status.success(),
            "Trap 2 client #{i} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let metrics = daemon.metrics();
    assert_eq!(metrics.coalescer.total_requests, N_CLIENTS as u64);
    assert_eq!(metrics.compiled_tus, N_CLIENTS as u64);
    let unique_abi_keys: std::collections::HashSet<_> = metrics
        .coalescer
        .waves
        .iter()
        .map(|w| w.abi_key.clone())
        .collect();
    assert_eq!(
        unique_abi_keys.len(),
        1,
        "all 8 clients with distinct `-DFOO`, `NIX_CFLAGS_COMPILE`, `C_INCLUDE_PATH`, and `SOURCE_DATE_EPOCH` must share ONE `AbiWaveKey`, got waves: {:?}",
        metrics.coalescer.waves
    );
    let max_wave_len = metrics
        .coalescer
        .waves
        .iter()
        .map(|w| w.tu_sources.len())
        .max()
        .unwrap_or(0);
    assert!(
        max_wave_len >= 2,
        "expected concurrent clients to coalesce into a multi-TU wave within the 35ms window, got {:?}",
        metrics.coalescer.waves
    );
    assert!(
        metrics.fused_prescan_waves >= 1 && metrics.hal.fused_lex_dyck_waves >= 1,
        "expected coalesced `fused_lex_dyck_multi_tu_wave` prescan, got {metrics:?}"
    );

    // Compare every client's daemon `.o` byte-for-byte against standalone compilation (`GPUCC_SOCKET` unset)!
    let mut daemon_objs = Vec::with_capacity(N_CLIENTS);
    for i in 0..N_CLIENTS {
        let cdir = &client_dirs[i];
        let foo_arg = format!("-DFOO={}", 500 + i * 7);
        let st_out = Command::new(ng_bin())
            .current_dir(cdir)
            .env_remove(GPUCC_SOCKET_ENV)
            .env_remove("NIX_CC_WRAPPER_FLAGS_SET")
            .env_remove("NIX_CC_WRAPPER_FLAGS_SET_aarch64_unknown_linux_gnu")
            .env_remove("NIX_CC_WRAPPER_FLAGS_SET_x86_64_unknown_linux_gnu")
            .env("NIX_CFLAGS_COMPILE", &nix_cflags_list[i])
            .env("C_INCLUDE_PATH", &priv_c_incs[i])
            .env("SOURCE_DATE_EPOCH", epochs[i].0)
            .args([
                &foo_arg,
                "-c",
                &format!("client_{i}.c"),
                "-o",
                "standalone.o",
            ])
            .output()
            .unwrap();
        assert!(st_out.status.success());
        let daemon_bytes = fs::read(cdir.join("daemon.o")).unwrap();
        let standalone_bytes = fs::read(cdir.join("standalone.o")).unwrap();
        assert_eq!(
            daemon_bytes, standalone_bytes,
            "Client #{i} daemon `.o` differs from standalone `.o` (cross-client pollution!)"
        );
        daemon_objs.push(cdir.join("daemon.o"));
    }

    daemon.shutdown();

    // Link all 8 `.o` files with a `--freestanding` `main()` harness that invokes `verify_client_0..7`!
    let mut harness = String::new();
    for i in 0..N_CLIENTS {
        harness.push_str(&format!("int verify_client_{i}(void);\n"));
    }
    harness.push_str("int main(void) {\n    int rc;\n");
    for i in 0..N_CLIENTS {
        harness.push_str(&format!(
            "    rc = verify_client_{i}(); if (rc != 0) return rc;\n"
        ));
    }
    harness.push_str("    return 77;\n}\n");
    let harness_c = root.join("harness.c");
    let harness_exe = root.join("trap2_verify_exe");
    fs::write(&harness_c, harness).unwrap();

    let mut link_cmd = Command::new(ng_bin());
    link_cmd
        .current_dir(&root)
        .env_remove(GPUCC_SOCKET_ENV)
        .env_remove("NIX_CFLAGS_COMPILE")
        .arg("--freestanding")
        .arg(&harness_c);
    for obj in &daemon_objs {
        link_cmd.arg(obj);
    }
    link_cmd.arg("-o").arg(&harness_exe);
    let link_out = link_cmd.output().unwrap();
    assert!(
        link_out.status.success(),
        "Trap 2 link failed:\n{}",
        String::from_utf8_lossy(&link_out.stderr)
    );
    assert_eq!(
        exec_native_binary(&harness_exe),
        77,
        "Trap 2 runtime verification detected cross-client macro/include/SOURCE_DATE_EPOCH pollution!"
    );

    let _ = fs::remove_dir_all(&root);
}

// ============================================================================
// TRAP 3 — Non-Routable CLI Modes Must Never Misroute Through `GPUCC_SOCKET`
// ============================================================================

#[test]
fn trap3_non_routable_cli_modes_identical_with_live_daemon_and_zero_misrouted_requests() {
    let _vk_guard = lock_vk_test();
    let root = scratch_dir("trap3");
    let sock_path = root.join("live_unused.sock");

    let daemon = start_resident_daemon(&DaemonCliOptions {
        socket_path: Some(sock_path.clone()),
        window_ms: Some(10),
        max_batch: Some(32),
    })
    .expect("start live daemon for Trap 3");

    let dir_sock = root.join("with_sock");
    let dir_nosock = root.join("no_sock");
    for d in [&dir_sock, &dir_nosock] {
        fs::create_dir_all(d.join("sys_inc")).unwrap();
        fs::write(d.join("user_hdr.h"), "#define USER_K 14\n").unwrap();
        fs::write(d.join("sys_inc/sys_hdr.h"), "#define SYS_K 28\n").unwrap();
        fs::write(
            d.join("a.c"),
            "#include \"user_hdr.h\"\nint fn_a(void) { return USER_K; }\n",
        )
        .unwrap();
        fs::write(
            d.join("b.c"),
            "#include <sys_hdr.h>\nint fn_b(void) { return SYS_K; }\n",
        )
        .unwrap();
        fs::write(
            d.join("main.c"),
            "#include \"user_hdr.h\"\n#include <sys_hdr.h>\n\
             int main(void) { return USER_K + SYS_K; }\n",
        )
        .unwrap();
        fs::write(d.join("bad_syn.c"), "int bad(void) { return 1 + * ; }\n").unwrap();
    }

    let run_pair = |args: &[&str]| -> (Output, Output) {
        let out_with = Command::new(ng_bin())
            .current_dir(&dir_sock)
            .env(GPUCC_SOCKET_ENV, &sock_path)
            .env_remove("NIX_CFLAGS_COMPILE")
            .args(args)
            .output()
            .unwrap();
        let out_without = Command::new(ng_bin())
            .current_dir(&dir_nosock)
            .env_remove(GPUCC_SOCKET_ENV)
            .env_remove("NIX_CFLAGS_COMPILE")
            .args(args)
            .output()
            .unwrap();
        (out_with, out_without)
    };

    // 1. Multi-input `-c a.c b.c` -> writes both `a.o` and `b.o`!
    let (w1, u1) = run_pair(&["-isystem", "sys_inc", "-c", "a.c", "b.c"]);
    assert!(w1.status.success() && u1.status.success());
    assert_eq!(
        fs::read(dir_sock.join("a.o")).unwrap(),
        fs::read(dir_nosock.join("a.o")).unwrap()
    );
    assert_eq!(
        fs::read(dir_sock.join("b.o")).unwrap(),
        fs::read(dir_nosock.join("b.o")).unwrap()
    );

    // 2. Compile-and-link `gpucc-ng --freestanding main.c -o app`!
    let (w2, u2) = run_pair(&["--freestanding", "-isystem", "sys_inc", "main.c", "-o", "app"]);
    assert!(w2.status.success() && u2.status.success());
    assert_eq!(
        fs::read(dir_sock.join("app")).unwrap(),
        fs::read(dir_nosock.join("app")).unwrap()
    );
    assert_eq!(exec_native_binary(&dir_sock.join("app")), 42);

    // 3. `-E main.c` (stdout preprocessor output, including `-c -E` flag combo)!
    for e_args in [
        &["-isystem", "sys_inc", "-E", "main.c"][..],
        &["-isystem", "sys_inc", "-c", "-E", "main.c"][..],
    ] {
        let (we, ue) = run_pair(e_args);
        assert!(we.status.success() && ue.status.success());
        assert!(!we.stdout.is_empty());
        assert_eq!(we.stdout, ue.stdout);
    }

    // 4. `-fsyntax-only main.c` (valid) and `-fsyntax-only bad_syn.c` (invalid)!
    let (ws_ok, us_ok) = run_pair(&["-isystem", "sys_inc", "-fsyntax-only", "main.c"]);
    assert!(ws_ok.status.success() && us_ok.status.success());
    assert!(!dir_sock.join("main.o").exists());

    let (ws_bad, us_bad) = run_pair(&["-fsyntax-only", "bad_syn.c"]);
    assert!(!ws_bad.status.success() && !us_bad.status.success());
    assert_eq!(ws_bad.stderr, us_bad.stderr);

    // 5. `-M` and `-MM` dependency query to stdout!
    let (wm, um) = run_pair(&["-isystem", "sys_inc", "-M", "main.c"]);
    assert!(wm.status.success() && um.status.success());
    assert_eq!(wm.stdout, um.stdout);
    let m_text = String::from_utf8_lossy(&wm.stdout);
    assert!(m_text.contains("user_hdr.h") && m_text.contains("sys_hdr.h"));

    let (wmm, umm) = run_pair(&["-isystem", "sys_inc", "-MM", "main.c"]);
    assert!(wmm.status.success() && umm.status.success());
    assert_eq!(wmm.stdout, umm.stdout);
    let mm_text = String::from_utf8_lossy(&wmm.stdout);
    assert!(mm_text.contains("user_hdr.h") && !mm_text.contains("sys_hdr.h"));

    // 6. `-dumpmachine`, `-dumpversion`, `--version`, `-v`!
    for qflag in ["-dumpmachine", "-dumpversion", "--version", "-v"] {
        let (wq, uq) = run_pair(&[qflag]);
        assert!(wq.status.success() && uq.status.success(), "flag {qflag}");
        assert_eq!(wq.stdout, uq.stdout, "stdout mismatch for {qflag}");
        assert_eq!(wq.stderr, uq.stderr, "stderr mismatch for {qflag}");
    }

    // 7. Stdin `-` input: `-x c -c - -o stdin.o` AND `-E -` (without `-x`)!
    let stdin_src = b"#include \"user_hdr.h\"\nint main(void) { return USER_K + 5; }\n";
    let mut cmd_stdin_with = Command::new(ng_bin());
    cmd_stdin_with
        .current_dir(&dir_sock)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(["--freestanding", "-x", "c", "-c", "-", "-o", "stdin.o"]);
    let out_stdin_with = run_with_stdin(cmd_stdin_with, stdin_src);
    assert!(
        out_stdin_with.status.success(),
        "`-x c -c - -o stdin.o` with GPUCC_SOCKET failed:\n{}",
        String::from_utf8_lossy(&out_stdin_with.stderr)
    );

    let mut cmd_stdin_without = Command::new(ng_bin());
    cmd_stdin_without
        .current_dir(&dir_nosock)
        .env_remove(GPUCC_SOCKET_ENV)
        .env_remove("NIX_CFLAGS_COMPILE")
        .args(["--freestanding", "-x", "c", "-c", "-", "-o", "stdin.o"]);
    let out_stdin_without = run_with_stdin(cmd_stdin_without, stdin_src);
    assert!(out_stdin_without.status.success());
    assert_eq!(
        fs::read(dir_sock.join("stdin.o")).unwrap(),
        fs::read(dir_nosock.join("stdin.o")).unwrap(),
        "`-x c -c - -o stdin.o` must produce identical `.o` with or without `GPUCC_SOCKET`"
    );

    // Link `stdin.o` and run it (`14 + 5 == 19`)!
    let stdin_exe = dir_sock.join("stdin_app");
    let st_stdin_link = Command::new(ng_bin())
        .current_dir(&dir_sock)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .args(["--freestanding", "stdin.o", "-o", "stdin_app"])
        .status()
        .unwrap();
    assert!(st_stdin_link.success());
    assert_eq!(exec_native_binary(&stdin_exe), 19);

    // Also test `-E -` (stdin preprocessing without `-x`)!
    let mut cmd_e_with = Command::new(ng_bin());
    cmd_e_with
        .current_dir(&dir_sock)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .args(["-E", "-"]);
    let out_e_with = run_with_stdin(cmd_e_with, stdin_src);

    let mut cmd_e_without = Command::new(ng_bin());
    cmd_e_without
        .current_dir(&dir_nosock)
        .env_remove(GPUCC_SOCKET_ENV)
        .args(["-E", "-"]);
    let out_e_without = run_with_stdin(cmd_e_without, stdin_src);
    assert!(out_e_with.status.success() && out_e_without.status.success());
    assert_eq!(out_e_with.stdout, out_e_without.stdout);

    // Verify ZERO requests were ever routed to the live daemon across all Trap 3 commands!
    assert_eq!(
        daemon.metrics().coalescer.total_requests,
        0,
        "non-routable CLI modes must NEVER send requests to `GPUCC_SOCKET`"
    );

    daemon.shutdown();
    let _ = fs::remove_dir_all(&root);
}

// ============================================================================
// TRAP 4 — Stale Dead Socket Recovery vs Live Daemon Hijack Protection
// ============================================================================

#[test]
fn trap4_stale_dead_socket_recovery_vs_live_daemon_hijack_protection() {
    let _vk_guard = lock_vk_test();
    let root = scratch_dir("trap4");
    let sock_path = root.join("lifecycle.sock");

    // 1. Refuse clobbering a non-socket regular file!
    let regular_file = root.join("important_source.c");
    fs::write(&regular_file, "int precious = 1;\n").unwrap();
    let bad_file_daemon = Command::new(ng_bin())
        .arg("--daemon")
        .arg("--daemon-sock")
        .arg(&regular_file)
        .output()
        .expect("attempt --daemon on regular file");
    assert!(
        !bad_file_daemon.status.success(),
        "`--daemon` must refuse when `--daemon-sock` points to an existing regular file"
    );
    assert_eq!(
        fs::read_to_string(&regular_file).unwrap(),
        "int precious = 1;\n",
        "`--daemon` must never unlink an existing non-socket regular file"
    );

    // 2. Create a stale/dead Unix domain socket (`UnixListener::bind` + drop without unlink).
    {
        let _dead_listener = UnixListener::bind(&sock_path).expect("bind dead UnixListener");
    }
    assert!(
        fs::symlink_metadata(&sock_path)
            .unwrap()
            .file_type()
            .is_socket(),
        "stale Unix socket node must remain on disk"
    );
    assert_eq!(
        UnixStream::connect(&sock_path).unwrap_err().kind(),
        std::io::ErrorKind::ConnectionRefused,
        "stale socket must refuse connections before daemon recovery"
    );

    // 3. Spawn Daemon #1 over the stale socket — it MUST recover, remove the dead socket, and bind!
    let mut daemon1 = DaemonChildGuard::spawn_in_root_cwd(sock_path.clone(), 4, 32);

    fs::write(
        root.join("ping.c"),
        "int main(void) { return 55; }\n",
    )
    .unwrap();
    let ping1 = Command::new(ng_bin())
        .current_dir(&root)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .args(["--freestanding", "-c", "ping.c", "-o", "ping1.o"])
        .output()
        .unwrap();
    assert!(
        ping1.status.success() && root.join("ping1.o").is_file(),
        "Daemon #1 after stale-socket recovery failed compiling ping.c:\n{}",
        String::from_utf8_lossy(&ping1.stderr)
    );

    // 4. While Daemon #1 is LIVE and actively listening on `sock_path`, attempt to start a SECOND
    //    `gpucc-ng --daemon --daemon-sock <sock_path>` subprocess (AND in-process `start_resident_daemon`)!
    let daemon2_out = Command::new(ng_bin())
        .current_dir("/")
        .arg("--daemon")
        .arg("--daemon-sock")
        .arg(&sock_path)
        .env_remove(GPUCC_SOCKET_ENV)
        .output()
        .expect("spawn second `gpucc-ng --daemon` on live socket");
    assert!(
        !daemon2_out.status.success(),
        "second `gpucc-ng --daemon` on a live socket MUST fail instead of hijacking Daemon #1!"
    );
    let d2_err = String::from_utf8_lossy(&daemon2_out.stderr);
    assert!(
        d2_err.contains("already running and listening"),
        "expected clear live-daemon refusal diagnostic, got:\n{d2_err}"
    );

    // Also verify `start_resident_daemon` API refuses cleanly without unlinking `sock_path`!
    let inproc_dup = start_resident_daemon(&DaemonCliOptions {
        socket_path: Some(sock_path.clone()),
        window_ms: Some(4),
        max_batch: Some(16),
    });
    assert!(
        inproc_dup.is_err(),
        "in-process `start_resident_daemon` must also refuse on a live socket"
    );

    // 5. Verify Daemon #1's socket was NEVER unlinked or hijacked: `sock_path` still exists,
    //    compiles a second client request byte-identically, and `--daemon-stop` cleanly exits Daemon #1!
    assert!(
        sock_path.exists() && UnixStream::connect(&sock_path).is_ok(),
        "Daemon #1's live socket must remain intact after second daemon refusal!"
    );
    let ping2 = Command::new(ng_bin())
        .current_dir(&root)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .args(["--freestanding", "-c", "ping.c", "-o", "ping2.o"])
        .output()
        .unwrap();
    assert!(ping2.status.success());
    assert_eq!(
        fs::read(root.join("ping1.o")).unwrap(),
        fs::read(root.join("ping2.o")).unwrap()
    );

    // `graceful_stop` waits specifically on `daemon1.child` — if `sock_path` had been hijacked or
    // unlinked, `--daemon-stop` would NOT reach `daemon1` and `daemon1.wait()` would hang!
    daemon1.graceful_stop();
    let _ = fs::remove_dir_all(&root);
}

// ============================================================================
// TRAP 5 — `gpucc-hal` `fused_lex_dyck_multi_tu_wave` Edge Cases (`&[]`,
// `&[b""]`, `&[b"", b""]`) & Exact `BackendStatsSnapshot` Accounting
// ============================================================================

#[test]
fn trap5_hal_fused_lex_dyck_multi_tu_wave_empty_edge_cases_and_exact_stats() {
    let _vk_guard = lock_vk_test();

    let sel_env = SelectionEnv::from_process_env();
    let vk_allowed = sel_env.forbids_vulkan().is_none();
    let expect_dual_icds = vk_allowed
        && Path::new("/dev/nvidia0").exists()
        && std::env::var_os("VK_DRIVER_FILES").is_none()
        && std::env::var_os("VK_ICD_FILENAMES").is_none();

    // Build fresh `HybridBackend`s with `GrainPolicy::all_zero()` so `SlabPool` allocation/reuse
    // counts start from deterministic zero on every device!
    let mut backends: Vec<(String, HybridBackend)> = Vec::new();
    if vk_allowed {
        for (label, pref) in [
            (
                "NVIDIA GPU",
                WaveDevicePreference::NameContains("nvidia".to_string()),
            ),
            ("Mesa lavapipe", WaveDevicePreference::Kind(DeviceKind::Cpu)),
        ] {
            let hal = HybridBackend::new(HalConfig {
                device: pref,
                grain: GrainPolicy::all_zero(),
                cpu: ParallelCpuBackend::with_threads(4),
                ..HalConfig::default()
            });
            if let Some(probe) = hal.vulkan_device() {
                backends.push((
                    format!("{} (Vulkan {})", probe.device_name, probe.api_version_string()),
                    hal,
                ));
            } else {
                assert!(
                    !expect_dual_icds,
                    "expected live {label} Vulkan 1.4 device, got cpu_reason={:?}",
                    hal.cpu_reason()
                );
            }
        }
    }
    backends.push((
        "ForceCpu".to_string(),
        HybridBackend::new(HalConfig {
            device: WaveDevicePreference::ForceCpu,
            grain: GrainPolicy::all_zero(),
            cpu: ParallelCpuBackend::with_threads(4),
            ..HalConfig::default()
        }),
    ));

    for (name, hal) in &backends {
        let is_vk = hal.is_vulkan();
        assert_eq!(hal.fused_wave_gpu_min_grain(), 0, "{name}");
        hal.reset_stats();

        // --------------------------------------------------------------------
        // Edge Case 1: `&[]` (0 TUs -> `n_flat == 0`, CPU fast path on all devices)
        // --------------------------------------------------------------------
        let w0 = hal
            .fused_lex_dyck_multi_tu_wave(&[])
            .unwrap_or_else(|e| panic!("{name} `&[]` failed: {e}"));
        assert_eq!(w0.tu_count(), 0, "{name}");
        assert!(w0.all_tu_dyck().is_empty(), "{name}");
        assert!(w0.to_all_tu_states().is_empty(), "{name}");
        assert!(!w0.has_hash_index(), "{name}");
        assert_eq!(w0.hash_tu(0), None, "{name}");
        assert_eq!(w0.report.backend, WaveBackend::Cpu, "{name}");
        assert_eq!(w0.report.total_source_bytes, 0, "{name}");
        assert_eq!(w0.report.flat_elements, 0, "{name}");
        assert_eq!(w0.report.queue_submits, 0, "{name}");
        assert_eq!(w0.report.unified_buffer_allocations, 0, "{name}");
        assert_eq!(w0.report.unified_buffer_reuses, 0, "{name}");
        drop(w0);

        let s1 = hal.stats();
        assert_eq!(s1.fused_waves, 1, "{name}:\n{s1}");
        assert_eq!(s1.fused_gpu_waves, 0, "{name}:\n{s1}");
        assert_eq!(s1.fused_lex_dyck_waves, 1, "{name}:\n{s1}");
        assert_eq!(s1.fused_source_bytes, 0, "{name}:\n{s1}");
        assert_eq!(s1.unified_buffer_allocations, 0, "{name}:\n{s1}");
        assert_eq!(s1.unified_buffer_reuses, 0, "{name}:\n{s1}");
        assert_eq!(s1.total_calls(), 0, "{name}:\n{s1}");
        assert!(s1.last_gpu_error.is_none(), "{name}:\n{s1}");

        // --------------------------------------------------------------------
        // Edge Case 2: `&[b""]` (1 empty TU -> `n_flat == 0`, CPU fast path on all devices)
        // --------------------------------------------------------------------
        let w1 = hal
            .fused_lex_dyck_multi_tu_wave(&[b""])
            .unwrap_or_else(|e| panic!("{name} `&[b\"\"]` failed: {e}"));
        assert_eq!(w1.tu_count(), 1, "{name}");
        assert_eq!(w1.tu_len(0), Some(0), "{name}");
        assert_eq!(w1.tu_states(0), Some(&[][..]), "{name}");
        assert_eq!(w1.tu_end_state(0), Some(lex_state::CODE), "{name}");
        assert!(w1.tu_dyck(0).unwrap().is_all_balanced(), "{name}");
        assert!(!w1.has_hash_index(), "{name}");
        assert_eq!(w1.hash_tu(0), None, "{name}");
        assert_eq!(w1.report.backend, WaveBackend::Cpu, "{name}");
        assert_eq!(w1.report.total_source_bytes, 0, "{name}");
        assert_eq!(w1.report.flat_elements, 0, "{name}");
        assert_eq!(w1.report.queue_submits, 0, "{name}");
        drop(w1);

        let s2 = hal.stats();
        assert_eq!(s2.fused_waves, 2, "{name}:\n{s2}");
        assert_eq!(s2.fused_gpu_waves, 0, "{name}:\n{s2}");
        assert_eq!(s2.fused_lex_dyck_waves, 2, "{name}:\n{s2}");
        assert_eq!(s2.fused_source_bytes, 0, "{name}:\n{s2}");
        assert_eq!(s2.unified_buffer_allocations, 0, "{name}:\n{s2}");
        assert_eq!(s2.unified_buffer_reuses, 0, "{name}:\n{s2}");
        assert_eq!(s2.total_calls(), 0, "{name}:\n{s2}");
        assert!(s2.last_gpu_error.is_none(), "{name}:\n{s2}");

        // --------------------------------------------------------------------
        // Edge Case 3: `&[b"", b""]` (2 empty TUs -> `total_source_bytes == 0`,
        // `n_flat == 1` inter-TU boundary sentinel -> executes 1 real `vkQueueSubmit`
        // on Vulkan under `GrainPolicy::all_zero()`, allocating exact 4 slabs!)
        // --------------------------------------------------------------------
        let w2 = hal
            .fused_lex_dyck_multi_tu_wave(&[b"", b""])
            .unwrap_or_else(|e| panic!("{name} `&[b\"\", b\"\"]` failed: {e}"));
        assert_eq!(w2.tu_count(), 2, "{name}");
        for ti in 0..2 {
            assert_eq!(w2.tu_len(ti), Some(0), "{name}");
            assert_eq!(w2.tu_states(ti), Some(&[][..]), "{name}");
            assert_eq!(w2.tu_end_state(ti), Some(lex_state::CODE), "{name}");
            assert!(w2.tu_dyck(ti).unwrap().is_all_balanced(), "{name}");
        }
        assert!(!w2.has_hash_index(), "{name}");
        assert_eq!(w2.hash_tu(0), None, "{name}");
        assert_eq!(w2.report.total_source_bytes, 0, "{name}");
        assert_eq!(w2.report.flat_elements, 1, "{name}");
        if is_vk {
            assert_eq!(w2.report.backend, WaveBackend::Vulkan, "{name}");
            assert_eq!(w2.report.queue_submits, 1, "{name}");
            assert!(w2.is_unified_buffer_backed(), "{name}");
            assert!(w2.is_zero_copy_coherent_cached(), "{name}");
            // `LEX_DYCK` allocates `raw`, `states`, `meta`, `sum` (4 UnifiedBuffers; 0 hash slab!).
            assert_eq!(w2.report.unified_buffer_allocations, 4, "{name}");
            assert_eq!(w2.report.unified_buffer_reuses, 0, "{name}");
        } else {
            assert_eq!(w2.report.backend, WaveBackend::Cpu, "{name}");
            assert_eq!(w2.report.queue_submits, 0, "{name}");
            assert_eq!(w2.report.unified_buffer_allocations, 0, "{name}");
            assert_eq!(w2.report.unified_buffer_reuses, 0, "{name}");
        }
        // Drop `w2` BEFORE wave #4 so `states_slab` returns to `byte_pool` for 100% reuse!
        drop(w2);

        let s3 = hal.stats();
        assert_eq!(s3.fused_waves, 3, "{name}:\n{s3}");
        assert_eq!(s3.fused_gpu_waves, u64::from(is_vk), "{name}:\n{s3}");
        assert_eq!(s3.fused_lex_dyck_waves, 3, "{name}:\n{s3}");
        assert_eq!(s3.fused_source_bytes, 0, "{name}:\n{s3}");
        assert_eq!(
            s3.unified_buffer_allocations,
            if is_vk { 4 } else { 0 },
            "{name}:\n{s3}"
        );
        assert_eq!(s3.unified_buffer_reuses, 0, "{name}:\n{s3}");
        assert_eq!(s3.total_calls(), 0, "{name}:\n{s3}");
        assert!(s3.last_gpu_error.is_none(), "{name}:\n{s3}");

        // --------------------------------------------------------------------
        // Edge Case 4: Mixed empty + C++20 raw-string/comment TUs — must reuse
        // all 4 pooled `UnifiedBuffer` slabs (`0` allocations, `4` reuses)!
        // --------------------------------------------------------------------
        let mixed_tus: [&[u8]; 4] = [
            b"",
            b"/* unmatched { [ ( */ int f(int x) { int a[2] = {x, (x + 1)}; return a[0]; }\n",
            b"",
            b"auto raw = R\"delim({([ )delim\"; int g(void) { return ((42)); }\n",
        ];
        let mixed_bytes: usize = mixed_tus.iter().map(|t| t.len()).sum();
        let w3 = hal
            .fused_lex_dyck_multi_tu_wave(&mixed_tus)
            .unwrap_or_else(|e| panic!("{name} mixed wave failed: {e}"));
        assert_eq!(w3.tu_count(), 4, "{name}");
        assert!(!w3.has_hash_index(), "{name}");
        for (ti, &tu) in mixed_tus.iter().enumerate() {
            let ref_states = cpu_lex_cpp20_source_states(tu);
            let ref_dyck = cpu_code_only_dyck_summaries(tu, &ref_states);
            assert_eq!(w3.tu_states(ti), Some(ref_states.as_slice()), "{name} TU #{ti}");
            assert_eq!(w3.tu_dyck(ti), Some(&ref_dyck), "{name} TU #{ti}");
        }
        if is_vk {
            assert_eq!(w3.report.backend, WaveBackend::Vulkan, "{name}");
            assert_eq!(w3.report.queue_submits, 1, "{name}");
            assert_eq!(w3.report.unified_buffer_allocations, 0, "{name}");
            assert_eq!(w3.report.unified_buffer_reuses, 4, "{name}");
        }
        drop(w3);

        let s4 = hal.stats();
        assert_eq!(s4.fused_waves, 4, "{name}:\n{s4}");
        assert_eq!(s4.fused_gpu_waves, if is_vk { 2 } else { 0 }, "{name}:\n{s4}");
        assert_eq!(s4.fused_lex_dyck_waves, 4, "{name}:\n{s4}");
        assert_eq!(s4.fused_source_bytes, mixed_bytes as u64, "{name}:\n{s4}");
        assert_eq!(
            s4.unified_buffer_allocations,
            if is_vk { 4 } else { 0 },
            "{name}:\n{s4}"
        );
        assert_eq!(
            s4.unified_buffer_reuses,
            if is_vk { 4 } else { 0 },
            "{name}:\n{s4}"
        );
        assert_eq!(s4.total_calls(), 0, "{name}:\n{s4}");
        assert!(s4.last_gpu_error.is_none(), "{name}:\n{s4}");
    }
}

#[test]
fn trap5_hal_lex_dyck_edge_cases_clean_under_khronos_sync_validation() {
    const CHILD_GUARD_ENV: &str = "GPUCC_RT_DAEMON_TRAP5_VK_VALID_CHILD";
    let _vk_guard = lock_vk_test();
    if std::env::var_os(CHILD_GUARD_ENV).is_some() {
        return;
    }
    if SelectionEnv::from_process_env().forbids_vulkan().is_some() {
        return;
    }

    let probe_hal = HybridBackend::new(HalConfig::default());
    if !probe_hal.is_vulkan() {
        return;
    }
    drop(probe_hal);

    let exe = std::env::current_exe().expect("current test binary");
    let out = Command::new(exe)
        .args([
            "trap5_hal_fused_lex_dyck_multi_tu_wave_empty_edge_cases_and_exact_stats",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_GUARD_ENV, "1")
        .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        .env("VK_LAYER_VALIDATE_SYNC", "1")
        .env("VK_LAYER_REPORT_FLAGS", "info,warn,perf,error")
        .output()
        .expect("spawn Khronos sync-validation child for Trap 5");

    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if !combined.contains("Current Validation Enabled") {
        assert!(
            std::env::var_os("VK_LAYER_PATH").is_none(),
            "VK_LAYER_PATH is set but VK_LAYER_KHRONOS_validation did not load:\n{combined}"
        );
        return;
    }
    assert!(
        combined.contains("- Synchronization"),
        "Khronos synchronization validation was not enabled:\n{combined}"
    );
    let findings: Vec<&str> = combined
        .lines()
        .filter(|line| {
            line.contains("Validation Error")
                || line.contains("Validation Warning")
                || line.contains("Validation Performance Warning")
                || line.contains("VUID-")
                || line.contains("SYNC-HAZARD")
        })
        .collect();
    assert!(
        findings.is_empty(),
        "Khronos validation reported {} finding(s) on Trap 5 `&[b\"\", b\"\"]` LEX_DYCK waves:\n{}",
        findings.len(),
        findings.join("\n")
    );
    assert!(
        out.status.success() && combined.contains("test result: ok. 1 passed"),
        "Trap 5 Khronos validation child failed:\n{combined}"
    );
}

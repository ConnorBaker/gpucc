//! Integration & Adversarial Verification Suite for Resident `gpucc-ng --daemon`
//! & Transparent `GPUCC_SOCKET` Multi-TU Wave Coalescing.
//!
//! Verifies:
//! 1. Real `gpucc-ng --daemon --daemon-sock <sock>` subprocess lifecycle + graceful
//!    `gpucc-ng --daemon-stop --daemon-sock <sock>` shutdown and socket cleanup.
//! 2. 24 concurrent `gpucc-ng --freestanding -MMD -c tu_i.c -o tu_i.o` child processes (each in
//!    its own distinct `cwd`, sharing a multi-header `#pragma once` / MIOPT header tree) routed
//!    via `GPUCC_SOCKET=<sock>`:
//!    - Every `.o` is **byte-for-byte identical** to standalone `gpucc-ng -c` without `GPUCC_SOCKET`
//!      (even with `__FILE__` string literals in `.rodata`!).
//!    - Every `.d` Makefile depfile is generated accurately at each client's distinct `cwd` and
//!      matches standalone `.d` output character-for-character.
//!    - Linking all 24 `.o` files with `gpucc-ng` produces a native executable returning the exact
//!      expected exit status.
//!    - Measures and prints cold 24-process wall time vs warm resident daemon 24-process wall time.
//! 3. Sub-millisecond same-path, same-byte-length `conftest.h` in-place overwrites (`#define VAL 11`
//!    -> `#define VAL 42`) NEVER serve stale cached header bytes across consecutive daemon waves.
//! 4. Mixed C (`gcc` persona), C++17 (`g++` persona), `GPUCC_DRIVER_PERSONA=g++`, per-client
//!    `C_INCLUDE_PATH` / `CPLUS_INCLUDE_PATH`, and broken syntax / missing-header TUs arriving in
//!    the same coalescing batch strictly isolate errors to the broken TUs while valid siblings
//!    succeed (`exit 0`).
//! 5. Unreachable `GPUCC_SOCKET` (`NotFound` and stale `ConnectionRefused` socket) falls back
//!    seamlessly and silently to in-process compilation with zero regression.
//! 6. In-process `start_resident_daemon` telemetry confirms `Arc<HeaderCache>` cache hits and
//!    `HybridBackend::gpu_parse_frontend_wave` coalesced prescan execution.

use std::fs;
use std::os::unix::fs::symlink;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Barrier, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use gpucc_driver::DaemonCliOptions;
use gpucc_ng::daemon::{GPUCC_SOCKET_ENV, start_resident_daemon};

/// Process-local lock serializing tests that open a Vulkan instance or benchmark 24-way child waves.
static VK_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_vk_test() -> MutexGuard<'static, ()> {
    VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn ng_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_gpucc-ng"))
}

fn scratch_dir(tag: &str) -> PathBuf {
    // Keep Unix domain socket paths well below the 108-byte `sun_path` limit on Linux (`AF_UNIX`).
    let dir = PathBuf::from(format!("/tmp/gng_d_{}_{}", std::process::id(), tag));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn exec_native_binary(bin: &Path) -> i32 {
    for attempt in 0..200 {
        match Command::new(bin).status() {
            Ok(st) => return st.code().unwrap_or(-1),
            // Guard against transient Linux `ETXTBSY` (errno 26) across concurrent child forks.
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                thread::sleep(Duration::from_millis(1));
            }
            Err(e) => panic!("failed executing linked binary `{}`: {e}", bin.display()),
        }
    }
    unreachable!()
}

struct DaemonSubprocessGuard {
    child: Option<Child>,
    sock_path: PathBuf,
}

impl DaemonSubprocessGuard {
    fn spawn(sock_path: PathBuf, window_ms: u64, max_batch: usize) -> Self {
        let _ = fs::remove_file(&sock_path);
        let child = Command::new(ng_bin())
            .arg("--daemon")
            .arg("--daemon-sock")
            .arg(&sock_path)
            .arg(format!("--daemon-window-ms={window_ms}"))
            .arg(format!("--daemon-max-batch={max_batch}"))
            .env_remove(GPUCC_SOCKET_ENV)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn `gpucc-ng --daemon`");

        let guard = Self {
            child: Some(child),
            sock_path,
        };
        guard.wait_until_ready();
        guard
    }

    fn wait_until_ready(&self) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if self.sock_path.exists() && UnixStream::connect(&self.sock_path).is_ok() {
                return;
            }
            thread::sleep(Duration::from_millis(2));
        }
        panic!(
            "timed out waiting for `gpucc-ng --daemon` socket `{}` to become ready",
            self.sock_path.display()
        );
    }

    fn graceful_stop(&mut self) {
        let status = Command::new(ng_bin())
            .arg("--daemon-stop")
            .arg("--daemon-sock")
            .arg(&self.sock_path)
            .env_remove(GPUCC_SOCKET_ENV)
            .status()
            .expect("invoke `gpucc-ng --daemon-stop`");
        assert!(status.success(), "`gpucc-ng --daemon-stop` failed: {status}");

        if let Some(mut child) = self.child.take() {
            let exit = child.wait().expect("wait on daemon subprocess");
            assert!(
                exit.success(),
                "`gpucc-ng --daemon` exited non-zero after `--daemon-stop`: {exit}"
            );
        }
        assert!(
            !self.sock_path.exists(),
            "daemon socket `{}` should be unlinked on graceful shutdown",
            self.sock_path.display()
        );
    }
}

impl Drop for DaemonSubprocessGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = Command::new(ng_bin())
                .arg("--daemon-stop")
                .arg("--daemon-sock")
                .arg(&self.sock_path)
                .status();
            let _ = child.kill();
            let _ = child.wait();
        }
        let _ = fs::remove_file(&self.sock_path);
    }
}

/// Populate a realistic multi-file shared header tree exercising `#pragma once`, `#ifndef` MIOPT
/// include guards, diamond `#include` graphs, `O(1)` conditional jump-table `#if` blocks, and
/// large macro tables (~150 KiB across 6 headers, modeled on `<features.h>` / `<stdint.h>` /
/// `<vulkan/vulkan_core.h>`) so cold processes must tokenize & build jump tables 24 times while
/// the resident daemon's `Arc<HeaderCache>` caches pre-sliced `LogicalItem`s and MIOPT guards once!
fn write_shared_header_tree(inc_dir: &Path) {
    fs::create_dir_all(inc_dir).expect("mkdir shared_inc");

    let mut features_h = String::from(
        "#ifndef GPUCC_BENCH_FEATURES_H\n#define GPUCC_BENCH_FEATURES_H\n\n\
         #define GPUCC_API_MAJOR 1\n#define GPUCC_API_MINOR 4\n",
    );
    for b in 0..80usize {
        features_h.push_str(&format!(
            "#if GPUCC_API_MAJOR == 99\n\
             #  define UNUSED_BRANCH_A_{b} 111111\n\
             #  define UNUSED_BRANCH_B_{b} 222222\n\
             #elif GPUCC_API_MINOR == 4\n\
             #  define ACTIVE_FEATURE_{b} ({b} + 1)\n\
             #else\n\
             #  define FALLBACK_FEATURE_{b} 0\n\
             #endif\n"
        ));
    }
    features_h.push_str("\n#endif\n");
    fs::write(inc_dir.join("features_cfg.h"), features_h).unwrap();

    let mut consts_h = String::from(
        "#ifndef GPUCC_BENCH_LOOKUP_CONSTS_H\n#define GPUCC_BENCH_LOOKUP_CONSTS_H\n\
         #include \"features_cfg.h\"\n\n",
    );
    for k in 0..2400usize {
        consts_h.push_str(&format!(
            "#define GPUCC_SHARED_K_{k} ({} + {})\n",
            (k * 7) % 97,
            k % 13
        ));
    }
    consts_h.push_str("\n#endif\n");
    fs::write(inc_dir.join("lookup_consts.h"), consts_h).unwrap();

    let mut arch_defs_h = String::from(
        "#pragma once\n#include \"features_cfg.h\"\n#include \"lookup_consts.h\"\n\n",
    );
    for m in 0..1200usize {
        arch_defs_h.push_str(&format!(
            "#define GPUCC_REG_MASK_{m}(x) (((x) ^ {mask}) + {bias})\n",
            mask = (m * 13) & 255,
            bias = m % 17,
        ));
    }
    fs::write(inc_dir.join("arch_defs.h"), arch_defs_h).unwrap();

    let helpers_h = "\
#pragma once\n\
#include \"features_cfg.h\"\n\
#include \"lookup_consts.h\"\n\
#include \"arch_defs.h\"\n\n\
struct SharedVec4 { int x; int y; int z; int w; };\n\
#define shared_mix_0(a, b) (((a) + GPUCC_SHARED_K_0) ^ ((b) + GPUCC_SHARED_K_3))\n\
#define shared_mix_1(a, b) (((a) + GPUCC_SHARED_K_17) ^ ((b) + GPUCC_SHARED_K_20))\n\
#define shared_mix_2(a, b) (((a) + GPUCC_SHARED_K_34) ^ ((b) + GPUCC_SHARED_K_37))\n\
#define shared_mix_3(a, b) (((a) + GPUCC_SHARED_K_51) ^ ((b) + GPUCC_SHARED_K_54))\n";
    fs::write(inc_dir.join("inline_helpers.h"), helpers_h).unwrap();

    let umbrella_h = "\
#ifndef GPUCC_SHARED_UMBRELLA_H\n\
#define GPUCC_SHARED_UMBRELLA_H\n\
#include \"features_cfg.h\"\n\
#include \"lookup_consts.h\"\n\
#include \"arch_defs.h\"\n\
#include \"inline_helpers.h\"\n\
#define SHARED_FOLD(a, b) ((GPUCC_REG_MASK_7(a) * 3 + (b)) & 127)\n\
#endif\n";
    fs::write(inc_dir.join("umbrella.h"), umbrella_h).unwrap();
}

#[test]
fn daemon_24_concurrent_tus_bit_exact_objects_depfiles_link_and_speedup() {
    let _vk_guard = lock_vk_test();
    const NUM_TUS: usize = 24;

    let root = scratch_dir("wave24");
    let shared_inc = root.join("shared_inc");
    write_shared_header_tree(&shared_inc);

    // Create 24 distinct per-client working directories (`client_00` .. `client_23`), each with
    // its own local header `local_i.h` and `tu_i.c` referencing `__FILE__` and `../shared_inc`.
    let mut client_dirs = Vec::with_capacity(NUM_TUS);
    for i in 0..NUM_TUS {
        let cdir = root.join(format!("client_{i:02}"));
        fs::create_dir_all(cdir.join("out_standalone")).unwrap();
        fs::create_dir_all(cdir.join("out_daemon")).unwrap();

        fs::write(
            cdir.join(format!("local_{i}.h")),
            format!("#pragma once\n#define LOCAL_BIAS_{i} {}\n", (i + 1) * 3),
        )
        .unwrap();

        let mut src = format!(
            "#include \"umbrella.h\"\n\
             #include \"local_{i}.h\"\n\n\
             const char* tu_file_name_{i}(void) {{ return __FILE__; }}\n\n"
        );
        // Add enough per-TU functions so the 24-TU preprocessed wave exceeds 16 KiB (`gpu_min_grain`).
        for f in 0..6usize {
            src.push_str(&format!(
                "static int helper_{i}_{f}(int v) {{\n\
                     int acc = v + LOCAL_BIAS_{i} + shared_mix_{h}(v, {f});\n\
                     int k = 0;\n\
                     while (k < 4) {{ acc = SHARED_FOLD(acc, k + {i}); k = k + 1; }}\n\
                     return acc;\n\
                 }}\n",
                h = (i * 3 + f) % 4,
            ));
        }
        src.push_str(&format!(
            "int tu_entry_{i}(void) {{\n\
                 const char* fn_str = tu_file_name_{i}();\n\
                 int first_ch = (int)fn_str[0];\n\
                 int s = helper_{i}_0(1) + helper_{i}_1(2) - helper_{i}_0(1) - helper_{i}_1(2);\n\
                 return (first_ch == (int)'t') ? ({val} + s) : 0;\n\
             }}\n",
            val = (i % 5) + 1,
        ));

        if i == 0 {
            // `tu_0.c` also defines `main()` summing all 24 TUs!
            for j in 1..NUM_TUS {
                src.push_str(&format!("int tu_entry_{j}(void);\n"));
            }
            src.push_str("int main(void) {\n    int total = 0;\n");
            for j in 0..NUM_TUS {
                src.push_str(&format!("    total = total + tu_entry_{j}();\n"));
            }
            src.push_str("    return total;\n}\n");
        }

        fs::write(cdir.join(format!("tu_{i}.c")), src).unwrap();
        client_dirs.push(cdir);
    }

    let expected_exit_sum: i32 = (0..NUM_TUS).map(|i| ((i % 5) + 1) as i32).sum();

    // ------------------------------------------------------------------------
    // 1. Cold 24-process standalone compilation (NO `GPUCC_SOCKET`, NO daemon)
    // ------------------------------------------------------------------------
    let cold_barrier = Arc::new(Barrier::new(NUM_TUS + 1));
    let cold_handles: Vec<_> = (0..NUM_TUS)
        .map(|i| {
            let bar = Arc::clone(&cold_barrier);
            let cdir = client_dirs[i].clone();
            thread::spawn(move || {
                let mut cmd = Command::new(ng_bin());
                cmd.current_dir(&cdir)
                    .env_remove(GPUCC_SOCKET_ENV)
                    .args([
                        "--freestanding",
                        "-MMD",
                        "-MF",
                        &format!("out_standalone/tu_{i}.d"),
                        "-MT",
                        &format!("tu_{i}.o"),
                        "-I../shared_inc",
                        "-c",
                        &format!("tu_{i}.c"),
                        "-o",
                        &format!("out_standalone/tu_{i}.o"),
                    ]);
                bar.wait();
                let out = cmd.output().expect("spawn standalone gpucc-ng -c");
                assert!(
                    out.status.success(),
                    "standalone tu_{i}.c failed:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                );
            })
        })
        .collect();
    cold_barrier.wait();
    let cold_t0 = Instant::now();
    for h in cold_handles {
        h.join().expect("join standalone thread");
    }
    let cold_wall = cold_t0.elapsed();

    // ------------------------------------------------------------------------
    // 2. Spawn resident `gpucc-ng --daemon`, warm once, then fire 24 concurrent
    //    `gpucc-ng -MMD -c` child processes routed transparently via `GPUCC_SOCKET`!
    // ------------------------------------------------------------------------
    let sock_path = root.join("daemon.sock");
    let mut daemon = DaemonSubprocessGuard::spawn(sock_path.clone(), 4, 64);

    // One single-TU warmup probe so `Arc<HeaderCache>` and `Arc<HybridBackend>` (`UnifiedBuffer` pools)
    // are resident & warm, mirroring an ongoing `make -j24` / `ninja -j24` package build.
    let warmup_out = root.join("warmup_tu0.o");
    let warm_st = Command::new(ng_bin())
        .current_dir(&client_dirs[0])
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .args([
            "--freestanding",
            "-I../shared_inc",
            "-c",
            "tu_0.c",
            "-o",
            &warmup_out.to_string_lossy(),
        ])
        .status()
        .expect("warmup daemon invocation");
    assert!(warm_st.success(), "daemon warmup invocation failed");

    let warm_barrier = Arc::new(Barrier::new(NUM_TUS + 1));
    let warm_handles: Vec<_> = (0..NUM_TUS)
        .map(|i| {
            let bar = Arc::clone(&warm_barrier);
            let cdir = client_dirs[i].clone();
            let sp = sock_path.clone();
            thread::spawn(move || {
                let mut cmd = Command::new(ng_bin());
                cmd.current_dir(&cdir)
                    .env(GPUCC_SOCKET_ENV, &sp)
                    .args([
                        "--freestanding",
                        "-MMD",
                        "-MF",
                        &format!("out_daemon/tu_{i}.d"),
                        "-MT",
                        &format!("tu_{i}.o"),
                        "-I../shared_inc",
                        "-c",
                        &format!("tu_{i}.c"),
                        "-o",
                        &format!("out_daemon/tu_{i}.o"),
                    ]);
                bar.wait();
                let out = cmd.output().expect("spawn daemon-routed gpucc-ng -c");
                assert!(
                    out.status.success(),
                    "daemon-routed tu_{i}.c failed:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                );
            })
        })
        .collect();
    warm_barrier.wait();
    let warm_t0 = Instant::now();
    for h in warm_handles {
        h.join().expect("join daemon-routed thread");
    }
    let warm_wall = warm_t0.elapsed();

    let speedup = cold_wall.as_secs_f64() / warm_wall.as_secs_f64().max(1e-6);

    // Optional 24-way cold `--vk-accel` comparison (`GPUCC_BENCH_VK_COLD=1`) measuring 24 separate
    // cold `VkInstance`+`VkDevice` initializations vs the warm resident Vulkan 1.4 daemon.
    let vk_live = std::env::var_os("GPUCC_BENCH_VK_COLD").is_some()
        && std::env::var_os("GPUCC_PURE_SANDBOX").is_none()
        && std::env::var_os("GPUCC_FORCE_CPU").is_none()
        && gpucc_vk::device::VulkanInstance::new()
            .and_then(|i| i.probe_devices())
            .map(|devs| devs.iter().any(|d| d.supports_gpucc_bda_compute()))
            .unwrap_or(false);
    if vk_live {
        let vk_cold_bar = Arc::new(Barrier::new(NUM_TUS + 1));
        let vk_cold_handles: Vec<_> = (0..NUM_TUS)
            .map(|i| {
                let bar = Arc::clone(&vk_cold_bar);
                let cdir = client_dirs[i].clone();
                thread::spawn(move || {
                    let mut cmd = Command::new(ng_bin());
                    cmd.current_dir(&cdir)
                        .env_remove(GPUCC_SOCKET_ENV)
                        .args([
                            "--freestanding",
                            "--vk-accel",
                            "-I../shared_inc",
                            "-c",
                            &format!("tu_{i}.c"),
                            "-o",
                            &format!("out_standalone/tu_vk_{i}.o"),
                        ]);
                    bar.wait();
                    let out = cmd.output().expect("spawn standalone --vk-accel -c");
                    assert!(
                        out.status.success(),
                        "standalone --vk-accel tu_{i}.c failed:\n{}",
                        String::from_utf8_lossy(&out.stderr)
                    );
                })
            })
            .collect();
        vk_cold_bar.wait();
        let vk_t0 = Instant::now();
        for h in vk_cold_handles {
            h.join().expect("join vk cold thread");
        }
        let vk_cold_wall = vk_t0.elapsed();
        let vk_speedup = vk_cold_wall.as_secs_f64() / warm_wall.as_secs_f64().max(1e-6);
        println!(
            "[gpucc-ng 24-TU concurrent `-c` benchmark] cold 24-proc (CPU) = {:.2} ms | cold 24-proc (Vulkan --vk-accel) = {:.2} ms | warm resident Vulkan daemon 24-proc = {:.2} ms | speedup = {:.2}x vs CPU cold / {:.2}x vs Vulkan cold",
            cold_wall.as_secs_f64() * 1e3,
            vk_cold_wall.as_secs_f64() * 1e3,
            warm_wall.as_secs_f64() * 1e3,
            speedup,
            vk_speedup
        );
    } else {
        println!(
            "[gpucc-ng 24-TU concurrent `-c` benchmark] cold 24-proc = {:.2} ms | warm resident daemon 24-proc = {:.2} ms | speedup = {:.2}x",
            cold_wall.as_secs_f64() * 1e3,
            warm_wall.as_secs_f64() * 1e3,
            speedup
        );
    }

    // ------------------------------------------------------------------------
    // 3. Verify EVERY `.o` is BYTE-FOR-BYTE IDENTICAL & EVERY `.d` depfile at
    //    each client's distinct `cwd` matches standalone output!
    // ------------------------------------------------------------------------
    let mut daemon_obj_paths = Vec::with_capacity(NUM_TUS);
    for i in 0..NUM_TUS {
        let cdir = &client_dirs[i];
        let standalone_o = fs::read(cdir.join(format!("out_standalone/tu_{i}.o")))
            .expect("read standalone .o");
        let daemon_o_path = cdir.join(format!("out_daemon/tu_{i}.o"));
        let daemon_o = fs::read(&daemon_o_path).expect("read daemon .o");
        assert!(
            !daemon_o.is_empty(),
            "tu_{i}.o from daemon must be non-empty"
        );
        assert_eq!(
            daemon_o, standalone_o,
            "tu_{i}.o compiled via resident coalescing daemon must be BYTE-FOR-BYTE identical to standalone `gpucc-ng -c`"
        );

        let standalone_d = fs::read_to_string(cdir.join(format!("out_standalone/tu_{i}.d")))
            .expect("read standalone .d");
        let daemon_d = fs::read_to_string(cdir.join(format!("out_daemon/tu_{i}.d")))
            .expect("read daemon .d");
        assert_eq!(
            daemon_d, standalone_d,
            "tu_{i}.d depfile at client_{i:02} cwd must match standalone depfile character-for-character"
        );
        assert!(
            daemon_d.contains(&format!("tu_{i}.o:"))
                && daemon_d.contains(&format!("tu_{i}.c"))
                && daemon_d.contains(&format!("local_{i}.h"))
                && daemon_d.contains("../shared_inc/umbrella.h")
                && daemon_d.contains("../shared_inc/features_cfg.h")
                && daemon_d.contains("../shared_inc/arch_defs.h")
                && daemon_d.contains("../shared_inc/inline_helpers.h")
                && daemon_d.contains("../shared_inc/lookup_consts.h"),
            "unexpected depfile contents for tu_{i}.d:\n{daemon_d}"
        );
        daemon_obj_paths.push(daemon_o_path);
    }

    // ------------------------------------------------------------------------
    // 4. Link all 24 daemon-compiled `.o` files into a native executable with
    //    `gpucc-ng` and verify exact execution!
    // ------------------------------------------------------------------------
    let exe_out = root.join("linked_24_tu_app");
    let mut link_cmd = Command::new(ng_bin());
    link_cmd.env(GPUCC_SOCKET_ENV, &sock_path); // Link step must NOT misroute to single-TU `-c` daemon!
    link_cmd.arg("--freestanding");
    for obj in &daemon_obj_paths {
        link_cmd.arg(obj);
    }
    link_cmd.arg("-o").arg(&exe_out);
    let link_res = link_cmd.output().expect("link 24 .o files with gpucc-ng");
    assert!(
        link_res.status.success(),
        "linking 24 daemon .o files failed:\n{}",
        String::from_utf8_lossy(&link_res.stderr)
    );
    assert_eq!(
        exec_native_binary(&exe_out),
        expected_exit_sum,
        "24-TU linked executable returned wrong sum"
    );

    // Gracefully stop the resident daemon subprocess via `gpucc-ng --daemon-stop`.
    daemon.graceful_stop();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn same_millisecond_conftest_h_overwrite_never_serves_stale_cached_header() {
    let _vk_guard = lock_vk_test();
    let root = scratch_dir("conftest");
    let sock_path = root.join("daemon.sock");
    let mut daemon = DaemonSubprocessGuard::spawn(sock_path.clone(), 1, 32);

    let conftest_h = root.join("conftest.h");
    let conftest_once_h = root.join("conftest_once.h");
    let probe_c = root.join("conftest.c");
    let probe_o = root.join("conftest.o");
    let probe_exe = root.join("conftest_exe");

    fs::write(
        &probe_c,
        "#include \"conftest.h\"\n\
         #include \"conftest_once.h\"\n\
         int main(void) { return VAL + PVAL; }\n",
    )
    .unwrap();

    // First write: exact 15-byte & 29-byte headers (`VAL = 11`, `PVAL = 10` -> `21`).
    fs::write(&conftest_h, "#define VAL 11\n").unwrap();
    fs::write(&conftest_once_h, "#pragma once\n#define PVAL 10\n").unwrap();

    let st1 = Command::new(ng_bin())
        .current_dir(&root)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .args(["--freestanding", "-c", "conftest.c", "-o", "conftest.o"])
        .status()
        .expect("compile conftest #1");
    assert!(st1.success());

    let link1 = Command::new(ng_bin())
        .current_dir(&root)
        .args(["--freestanding", "conftest.o", "-o", "conftest_exe"])
        .status()
        .expect("link conftest #1");
    assert!(link1.success());
    assert_eq!(exec_native_binary(&probe_exe), 21);

    // Immediately overwrite BOTH headers in-place at the EXACT SAME PATHS with the EXACT SAME
    // BYTE LENGTHS (`15` and `29` bytes) without sleeping (`VAL = 42`, `PVAL = 30` -> `72`, plus
    // test pure `VAL = 42, PVAL = 0` -> `42`)!
    fs::write(&conftest_h, "#define VAL 42\n").unwrap();
    fs::write(&conftest_once_h, "#pragma once\n#define PVAL 00\n").unwrap();

    let st2 = Command::new(ng_bin())
        .current_dir(&root)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .args(["--freestanding", "-c", "conftest.c", "-o", "conftest.o"])
        .status()
        .expect("compile conftest #2");
    assert!(st2.success());
    assert!(probe_o.is_file());

    let link2 = Command::new(ng_bin())
        .current_dir(&root)
        .args(["--freestanding", "conftest.o", "-o", "conftest_exe"])
        .status()
        .expect("link conftest #2");
    assert!(link2.success());
    assert_eq!(
        exec_native_binary(&probe_exe),
        42,
        "overwriting conftest.h in-place within the same millisecond must NEVER serve stale cached header bytes (expected 42, not 11/21)!"
    );

    daemon.graceful_stop();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn mixed_c_cxx17_personas_env_includes_error_isolation_and_unreachable_fallback() {
    let _vk_guard = lock_vk_test();
    let root = scratch_dir("mixed_adv");

    // Create `gcc` and `g++` persona symlinks pointing to `gpucc-ng`.
    let bin_dir = root.join("bin");
    fs::create_dir_all(&bin_dir).unwrap();
    let gcc_link = bin_dir.join("gcc");
    let gxx_link = bin_dir.join("g++");
    symlink(ng_bin(), &gcc_link).expect("symlink gcc -> gpucc-ng");
    symlink(ng_bin(), &gxx_link).expect("symlink g++ -> gpucc-ng");

    // Per-invocation `C_INCLUDE_PATH` and `CPLUS_INCLUDE_PATH` directories verifying client env
    // forwarding to the resident daemon (never polluted by the daemon's own startup env!).
    let c_env_inc = root.join("c_env_inc");
    let cxx_env_inc = root.join("cxx_env_inc");
    fs::create_dir_all(&c_env_inc).unwrap();
    fs::create_dir_all(&cxx_env_inc).unwrap();
    fs::write(c_env_inc.join("from_c_env.h"), "#define C_ENV_SECRET 19\n").unwrap();
    fs::write(
        cxx_env_inc.join("from_cxx_env.hpp"),
        "template<typename T> T cxx_triple(T v) { return v * 3; }\n",
    )
    .unwrap();

    // 1. Valid C11 TU (`gcc` persona + `C_INCLUDE_PATH`, hosted `-c` so env include paths apply!).
    fs::write(
        root.join("valid_c.c"),
        "#include <from_c_env.h>\n\
         int cxx17_compute(int x);\n\
         int persona_env_compute(int x);\n\
         int c11_combine_all(void) {\n\
             return C_ENV_SECRET + cxx17_compute(5) + persona_env_compute(4);\n\
         }\n",
    )
    .unwrap();

    // 2. Valid C++17 TU (`g++` persona + `CPLUS_INCLUDE_PATH` + C++17 class/template + `extern "C"`).
    fs::write(
        root.join("valid_cxx.cpp"),
        "#include <from_cxx_env.hpp>\n\
         struct AccBox {\n\
             int base;\n\
             int eval(int x) const { return cxx_triple<int>(x) + base; }\n\
         };\n\
         extern \"C\" int cxx17_compute(int x) {\n\
             AccBox b; b.base = 2;\n\
             return b.eval(x);\n\
         }\n",
    )
    .unwrap();

    // 3. `.c` file compiled with `GPUCC_DRIVER_PERSONA=g++` containing C++ `template` + `main()`
    //    entry point (`--freestanding` emits `_start` calling `main()` -> `c11_combine_all()`).
    fs::write(
        root.join("persona_override.c"),
        "template<typename T> T add_seven(T x) { return x + 7; }\n\
         extern \"C\" int c11_combine_all(void);\n\
         extern \"C\" int persona_env_compute(int x) { return add_seven<int>(x); }\n\
         int main(void) { return c11_combine_all(); }\n",
    )
    .unwrap();

    // 4. Broken syntax TU (`gcc` persona).
    fs::write(
        root.join("broken_syntax.c"),
        "int broken_fn(int x) { return x + * / ; }\n",
    )
    .unwrap();

    // 5. Broken preprocessor TU (`g++` persona, missing header).
    fs::write(
        root.join("broken_pp.cpp"),
        "#include \"definitely_missing_header_404.hpp\"\nint never_reached(void) { return 0; }\n",
    )
    .unwrap();

    // Start in-process resident daemon with a 20 ms coalescing window so all 5 concurrent child
    // processes enter the EXACT SAME micro-batch wave!
    let sock_path = root.join("mixed.sock");
    let daemon_handle = start_resident_daemon(&DaemonCliOptions {
        socket_path: Some(sock_path.clone()),
        window_ms: Some(20),
        max_batch: Some(64),
    })
    .expect("start in-process resident daemon");

    let bar = Arc::new(Barrier::new(5));

    let h_c = {
        let bar = Arc::clone(&bar);
        let root = root.clone();
        let gcc = gcc_link.clone();
        let sock = sock_path.clone();
        let c_inc = c_env_inc.clone();
        thread::spawn(move || {
            let mut cmd = Command::new(gcc);
            cmd.current_dir(&root)
                .env(GPUCC_SOCKET_ENV, &sock)
                .env("C_INCLUDE_PATH", &c_inc)
                .args(["-std=c11", "-c", "valid_c.c", "-o", "valid_c.o"]);
            bar.wait();
            cmd.output().expect("run gcc valid_c.c")
        })
    };

    let h_cxx = {
        let bar = Arc::clone(&bar);
        let root = root.clone();
        let gxx = gxx_link.clone();
        let sock = sock_path.clone();
        let cxx_inc = cxx_env_inc.clone();
        thread::spawn(move || {
            let mut cmd = Command::new(gxx);
            cmd.current_dir(&root)
                .env(GPUCC_SOCKET_ENV, &sock)
                .env("CPLUS_INCLUDE_PATH", &cxx_inc)
                .args([
                    "-std=c++17",
                    "-c",
                    "valid_cxx.cpp",
                    "-o",
                    "valid_cxx.o",
                ]);
            bar.wait();
            cmd.output().expect("run g++ valid_cxx.cpp")
        })
    };

    let h_persona = {
        let bar = Arc::clone(&bar);
        let root = root.clone();
        let sock = sock_path.clone();
        thread::spawn(move || {
            let mut cmd = Command::new(ng_bin());
            cmd.current_dir(&root)
                .env(GPUCC_SOCKET_ENV, &sock)
                .env("GPUCC_DRIVER_PERSONA", "g++")
                .args([
                    "--freestanding",
                    "-c",
                    "persona_override.c",
                    "-o",
                    "persona_override.o",
                ]);
            bar.wait();
            cmd.output().expect("run persona_override.c")
        })
    };

    let h_bad_syn = {
        let bar = Arc::clone(&bar);
        let root = root.clone();
        let gcc = gcc_link.clone();
        let sock = sock_path.clone();
        thread::spawn(move || {
            let mut cmd = Command::new(gcc);
            cmd.current_dir(&root)
                .env(GPUCC_SOCKET_ENV, &sock)
                .args([
                    "-c",
                    "broken_syntax.c",
                    "-o",
                    "broken_syntax.o",
                ]);
            bar.wait();
            cmd.output().expect("run broken_syntax.c")
        })
    };

    let h_bad_pp = {
        let bar = Arc::clone(&bar);
        let root = root.clone();
        let gxx = gxx_link.clone();
        let sock = sock_path.clone();
        thread::spawn(move || {
            let mut cmd = Command::new(gxx);
            cmd.current_dir(&root)
                .env(GPUCC_SOCKET_ENV, &sock)
                .args([
                    "-c",
                    "broken_pp.cpp",
                    "-o",
                    "broken_pp.o",
                ]);
            bar.wait();
            cmd.output().expect("run broken_pp.cpp")
        })
    };

    let out_c = h_c.join().unwrap();
    let out_cxx = h_cxx.join().unwrap();
    let out_persona = h_persona.join().unwrap();
    let out_bad_syn = h_bad_syn.join().unwrap();
    let out_bad_pp = h_bad_pp.join().unwrap();

    assert!(
        out_c.status.success(),
        "valid_c.c should succeed despite broken sibling TUs:\n{}",
        String::from_utf8_lossy(&out_c.stderr)
    );
    assert!(
        out_cxx.status.success(),
        "valid_cxx.cpp should succeed despite broken sibling TUs:\n{}",
        String::from_utf8_lossy(&out_cxx.stderr)
    );
    assert!(
        out_persona.status.success(),
        "persona_override.c should succeed:\n{}",
        String::from_utf8_lossy(&out_persona.stderr)
    );

    assert!(
        !out_bad_syn.status.success(),
        "broken_syntax.c must exit non-zero"
    );
    let syn_err = String::from_utf8_lossy(&out_bad_syn.stderr);
    assert!(
        syn_err.contains("gcc: error:"),
        "expected gcc error diagnostic for broken_syntax.c, got:\n{syn_err}"
    );
    assert!(
        !root.join("broken_syntax.o").exists(),
        "failed TU must not write an output .o file"
    );

    assert!(
        !out_bad_pp.status.success(),
        "broken_pp.cpp must exit non-zero"
    );
    let pp_err = String::from_utf8_lossy(&out_bad_pp.stderr);
    assert!(
        pp_err.contains("definitely_missing_header_404.hpp"),
        "expected missing header diagnostic for broken_pp.cpp, got:\n{pp_err}"
    );
    assert!(
        !root.join("broken_pp.o").exists(),
        "failed preprocessor TU must not write an output .o file"
    );

    // Verify daemon telemetry: all 5 requests were processed, valid TUs ran the parse wave,
    // and valid `.o` files link & execute (`19 + (5*3 + 2) + (4 + 7) = 19 + 17 + 11 = 47`)!
    let metrics = daemon_handle.metrics();
    assert_eq!(metrics.coalescer.total_requests, 5);
    assert_eq!(metrics.compiled_tus, 3);
    assert!(
        metrics.fused_prescan_waves >= 1 && metrics.parse_tokens > 0 && metrics.cir_tus == 1,
        "expected coalesced gpu_parse_frontend_wave prescan on resident HybridBackend: {metrics:?}"
    );

    let mixed_exe = root.join("mixed_app");
    let link_st = Command::new(&gxx_link)
        .current_dir(&root)
        .env(GPUCC_SOCKET_ENV, &sock_path)
        .args([
            "--freestanding",
            "valid_c.o",
            "valid_cxx.o",
            "persona_override.o",
            "-o",
            "mixed_app",
        ])
        .status()
        .expect("link mixed C + C++17 objects");
    assert!(link_st.success());
    assert_eq!(exec_native_binary(&mixed_exe), 47);

    // Shut down daemon, then verify BOTH `NotFound` (`/tmp/nonexistent.sock`) AND stale
    // `ConnectionRefused` socket fall back seamlessly and silently to normal in-process compilation!
    daemon_handle.shutdown();

    // Case A: Non-existent socket path (`NotFound`).
    let fb_out_a = Command::new(&gcc_link)
        .current_dir(&root)
        .env(GPUCC_SOCKET_ENV, "/tmp/gpucc_nonexistent_dir_xyz/nonexistent.sock")
        .env("C_INCLUDE_PATH", &c_env_inc)
        .args([
            "-std=c11",
            "-c",
            "valid_c.c",
            "-o",
            "fallback_notfound.o",
        ])
        .output()
        .expect("run fallback with nonexistent GPUCC_SOCKET");
    assert!(
        fb_out_a.status.success(),
        "nonexistent GPUCC_SOCKET must fall back cleanly:\n{}",
        String::from_utf8_lossy(&fb_out_a.stderr)
    );
    assert!(
        fb_out_a.stderr.is_empty(),
        "silent fallback must not emit noisy socket warnings to stderr, got: {}",
        String::from_utf8_lossy(&fb_out_a.stderr)
    );
    assert_eq!(
        fs::read(root.join("fallback_notfound.o")).unwrap(),
        fs::read(root.join("valid_c.o")).unwrap(),
        "fallback .o must be byte-identical to daemon .o"
    );

    // Case B: Stale socket file on disk with no listening server (`ConnectionRefused`).
    let stale_sock = root.join("stale_refused.sock");
    {
        let _closed_listener =
            std::os::unix::net::UnixListener::bind(&stale_sock).expect("bind temp socket");
    }
    assert!(stale_sock.exists(), "stale socket node must remain on disk");
    let fb_out_b = Command::new(&gcc_link)
        .current_dir(&root)
        .env(GPUCC_SOCKET_ENV, &stale_sock)
        .env("C_INCLUDE_PATH", &c_env_inc)
        .args([
            "-std=c11",
            "-c",
            "valid_c.c",
            "-o",
            "fallback_refused.o",
        ])
        .output()
        .expect("run fallback with ConnectionRefused GPUCC_SOCKET");
    assert!(
        fb_out_b.status.success(),
        "ConnectionRefused GPUCC_SOCKET must fall back cleanly:\n{}",
        String::from_utf8_lossy(&fb_out_b.stderr)
    );
    assert!(
        fb_out_b.stderr.is_empty(),
        "ConnectionRefused fallback must be completely silent on stderr, got: {}",
        String::from_utf8_lossy(&fb_out_b.stderr)
    );
    assert_eq!(
        fs::read(root.join("fallback_refused.o")).unwrap(),
        fs::read(root.join("valid_c.o")).unwrap()
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resident_header_cache_and_vulkan_parse_wave_reuse_across_waves() {
    let _vk_guard = lock_vk_test();
    let root = scratch_dir("telemetry");
    let shared_inc = root.join("shared_inc");
    write_shared_header_tree(&shared_inc);

    for i in 0..8usize {
        let mut src = String::from("#include \"umbrella.h\"\n");
        for f in 0..36usize {
            src.push_str(&format!(
                "int wave_fn_{i}_{f}(int x) {{ return shared_mix_{h}(x + {f}, {i}); }}\n",
                h = (i * 5 + f) % 4,
            ));
        }
        fs::write(root.join(format!("w_{i}.c")), src).unwrap();
    }

    let sock_path = root.join("telem.sock");
    let daemon = start_resident_daemon(&DaemonCliOptions {
        socket_path: Some(sock_path.clone()),
        window_ms: Some(15),
        max_batch: Some(64),
    })
    .expect("start resident daemon");

    // Run two cold waves separated by a memo-only wave. HeaderCache hits grow across waves
    // and `HybridBackend` runs `gpu_parse_frontend_wave` (on Vulkan when a real GPU is active)!
    let mut cold_waves = 0;
    for round in 0..3usize {
        let bar = Arc::new(Barrier::new(8));
        let handles: Vec<_> = (0..8usize)
            .map(|i| {
                let bar = Arc::clone(&bar);
                let root = root.clone();
                let sock = sock_path.clone();
                thread::spawn(move || {
                    let mut cmd = Command::new(ng_bin());
                    cmd.current_dir(&root).env(GPUCC_SOCKET_ENV, &sock).args([
                        "--freestanding",
                        "-Ishared_inc",
                        "-ftime-report",
                        "-c",
                        &format!("w_{i}.c"),
                        "-o",
                        &format!("w_{i}_r{round}.o"),
                    ]);
                    if round == 2 {
                        cmd.arg("-fPIC");
                    }
                    bar.wait();
                    let out = cmd.output().expect("spawn wave client");
                    assert!(out.status.success() && out.stdout.is_empty());
                    let report = String::from_utf8(out.stderr).unwrap();
                    let shares: Vec<f64> = report
                        .lines()
                        .filter(|line| line.as_bytes().get(1) == Some(&b'.'))
                        .map(|line| {
                            let percent = line.split_whitespace().last().unwrap();
                            percent.strip_suffix('%').unwrap().parse().unwrap()
                        })
                        .collect();
                    assert_eq!(shares.len(), 6, "{report}");
                    assert!(shares.iter().sum::<f64>() <= 100.000_001, "{report}");
                    assert_eq!(
                        report.contains("Artifact memo: hit"),
                        round == 1,
                        "{report}"
                    );
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let waves = daemon.metrics().fused_prescan_waves;
        if round == 0 {
            cold_waves = waves;
        } else if round == 1 {
            assert_eq!(
                waves, cold_waves,
                "memo hits must bypass normalization and dispatch"
            );
        } else {
            assert!(waves > cold_waves);
        }
    }

    let m = daemon.metrics();
    assert_eq!(m.compiled_tus, 24);
    assert_eq!(
        m.memo_hits, 8,
        "second-wave output renaming must reuse all eight objects"
    );
    for i in 0..8 {
        assert_eq!(
            fs::read(root.join(format!("w_{i}_r0.o"))).unwrap(),
            fs::read(root.join(format!("w_{i}_r1.o"))).unwrap(),
        );
    }
    assert!(
        m.header_cache.unit_cache_hits >= 30,
        "expected resident Arc<HeaderCache> to serve shared headers from cache across all 24 TUs, got {:?}",
        m.header_cache
    );
    assert!(
        m.fused_prescan_waves >= 2
            && m.hal.fused_lex_dyck_waves >= 2
            && m.cir_tus == 16
            && m.parse_tokens >= 16 * 36,
        "expected coalesced gpu_parse_frontend_wave waves, got {m:?}"
    );
    if daemon
        .backend()
        .vulkan_device()
        .is_some_and(|p| p.device_kind.is_gpu())
    {
        assert!(
            m.hal.gpu_dispatches > 0 && m.hal.fused_gpu_waves >= 2,
            "expected real GPU device to execute gpu_parse_frontend_wave on Vulkan 1.4: {:?}",
            m.hal
        );
        assert!(
            m.parse_queue_submits == m.fused_prescan_waves,
            "expected a single parse submission per non-memoized wave: {m:?}"
        );
    }

    daemon.shutdown();
    let _ = fs::remove_dir_all(&root);
}

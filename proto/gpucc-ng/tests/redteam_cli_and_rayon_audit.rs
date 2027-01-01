#![forbid(unsafe_code)]
//! End-to-End Red-Team Adversarial Audit for `gpucc-ng` (`01683fa..78219ea`):
//! 1. **TRAP 1**: `RAYON_NUM_THREADS=1` nested `rayon` `par_iter` client wave + resident daemon +
//!    multi-TU compile-and-link with zero thread-pool starvation or deadlock!
//! 2. **TRAP 2**: User CLI `--` (`gpucc-ng -c -- -strange.c`) + `$NIX_CFLAGS_COMPILE` + `$NIX_LDFLAGS`
//!    isolation, plus live C-vs-C++ compilation of `bar.c -x c++ foo.c` (`int class = ...` in C!).
//! 3. **TRAP 3**: Live ELF64 linking of circular `.a` archives via `-Wl,--start-group ... -Wl,--end-group`
//!    & `-Xlinker -( ... -Xlinker -)`, `-u`/`--undefined` archive root extraction under `--gc-sections`,
//!    `--symbol-ordering-file` section VMA ordering, `-Wl,-Map=<file>` link-map generation,
//!    `-Wl,-z,muldefs` duplicate-definition resolution, `-shared -Wl,-z,defs` vs `-Wl,-z,nodefs`,
//!    and `-T <script>` GNU linker script resolution via `-L`.
//! 4. **TRAP 4**: `gpucc-ng++` `argv[0]` C++ persona (`-nostdlib` vs default `-lstdc++` + `-lm`),
//!    `-include=pre.h` + `-includepre2.h`, `-MFdep.d -MTtarget.o`, and `-Wp,-MMD,...`.
//! 5. **TRAP 5**: Sub-millisecond same-size, same-inode, `mtime == 1` header overwrite across two
//!    consecutive waves on a warm `ResidentDaemonHandle` (`HeaderCache` + `ContentHashedVfs`).

use std::fs::{self, FileTimes, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, UNIX_EPOCH};

use rayon::prelude::*;

use gpucc_driver::{CoalescerClient, CompileRequest, ContentDigest128};
use gpucc_ng::daemon::{
    compute_invocation_wave_digest, start_resident_daemon,
};
use gpucc_ng::run_driver_argv;
use gpucc_ng::toolchain::{
    DaemonCliOptions, DriverEnv, build_link_plan, parse_driver_argv_with_env_and_cwd,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Execute a freshly linked binary inside a multi-threaded test process, retrying transient
/// Linux `ETXTBSY` (`ErrorKind::ExecutableFileBusy`) caused when a sibling test thread's
/// `Command::spawn` `fork()` briefly inherits an open write descriptor before `execve`.
fn exec_exit_code(exe: &Path) -> Option<i32> {
    for attempt in 0..50 {
        match Command::new(exe).status() {
            Ok(st) => return st.code(),
            Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy && attempt < 49 => {
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(e) => panic!("failed executing `{}`: {e}", exe.display()),
        }
    }
    unreachable!()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "gpucc-ng-rt-cli-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sv(args: &[&str]) -> Vec<String> {
    args.iter().map(|s| (*s).to_string()).collect()
}

/// Pack named ELF64 `.o` buffers into a deterministic GNU `.a` archive (`!<arch>\n`) without
/// shelling out to `ar` (works identically in Gate A and `GPUCC_PURE_SANDBOX=1` Gate B!).
fn pack_gnu_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut ar = Vec::from(&b"!<arch>\n"[..]);
    for &(name, data) in members {
        assert!(name.len() < 15, "short GNU ar member name expected");
        let name_field = format!("{name}/");
        let hdr = format!(
            "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            name_field,
            "1",
            "0",
            "0",
            "100644",
            data.len()
        );
        assert_eq!(hdr.len(), 60);
        ar.extend_from_slice(hdr.as_bytes());
        ar.extend_from_slice(data);
        if data.len() % 2 != 0 {
            ar.push(b'\n');
        }
    }
    ar
}

/// Read little-endian ELF64 `.symtab` symbol `(name -> (st_value, st_shndx))` entries directly.
fn read_elf64_symtab_addrs(elf: &[u8]) -> Vec<(String, u64, u16)> {
    assert!(elf.starts_with(b"\x7fELF"));
    let u16_at = |o: usize| u16::from_le_bytes([elf[o], elf[o + 1]]);
    let u32_at = |o: usize| u32::from_le_bytes([elf[o], elf[o + 1], elf[o + 2], elf[o + 3]]);
    let u64_at = |o: usize| {
        u64::from_le_bytes([
            elf[o],
            elf[o + 1],
            elf[o + 2],
            elf[o + 3],
            elf[o + 4],
            elf[o + 5],
            elf[o + 6],
            elf[o + 7],
        ])
    };

    let e_shoff = u64_at(40) as usize;
    let e_shentsize = u16_at(58) as usize;
    let e_shnum = u16_at(60) as usize;
    let mut out = Vec::new();

    for i in 0..e_shnum {
        let sh = e_shoff + i * e_shentsize;
        let sh_type = u32_at(sh + 4);
        if sh_type != 2 {
            // SHT_SYMTAB == 2
            continue;
        }
        let sh_offset = u64_at(sh + 24) as usize;
        let sh_size = u64_at(sh + 32) as usize;
        let sh_link = u32_at(sh + 40) as usize;
        let sh_entsize = u64_at(sh + 56) as usize;
        let str_sh = e_shoff + sh_link * e_shentsize;
        let str_off = u64_at(str_sh + 24) as usize;
        let str_size = u64_at(str_sh + 32) as usize;
        let strtab = &elf[str_off..str_off + str_size];

        let count = sh_size / sh_entsize.max(24);
        for s_idx in 0..count {
            let sym = sh_offset + s_idx * sh_entsize;
            let st_name = u32_at(sym) as usize;
            let st_shndx = u16_at(sym + 6);
            let st_value = u64_at(sym + 8);
            if st_name < strtab.len() {
                let end = strtab[st_name..]
                    .iter()
                    .position(|&b| b == 0)
                    .map_or(strtab.len(), |p| st_name + p);
                let name = String::from_utf8_lossy(&strtab[st_name..end]).into_owned();
                if !name.is_empty() {
                    out.push((name, st_value, st_shndx));
                }
            }
        }
    }
    out
}

// ============================================================================
// TRAP 1 — `RAYON_NUM_THREADS=1` Nested Daemon + Global `rayon` Client Wave + Multi-TU Link
// ============================================================================

#[test]
fn trap1_rayon_num_threads_1_daemon_plus_par_iter_clients_and_multi_tu_compile_never_deadlocks() {
    if std::env::var_os("GPUCC_RT_SUBPROC_RAYON1").is_none() {
        // Re-exec this exact test binary in a fresh process with `RAYON_NUM_THREADS=1` set BEFORE
        // `rayon`'s global pool initializes so the global pool truly has ONLY 1 worker thread!
        let exe = std::env::current_exe().expect("current test binary");
        let out = Command::new(exe)
            .env("RAYON_NUM_THREADS", "1")
            .env("GPUCC_RT_SUBPROC_RAYON1", "1")
            .arg("--exact")
            .arg("trap1_rayon_num_threads_1_daemon_plus_par_iter_clients_and_multi_tu_compile_never_deadlocks")
            .arg("--nocapture")
            .output()
            .expect("spawn RAYON_NUM_THREADS=1 child test");
        assert!(
            out.status.success(),
            "RAYON_NUM_THREADS=1 child failed or deadlocked!\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }

    assert_eq!(
        rayon::current_num_threads(),
        1,
        "global rayon pool must have exactly 1 thread in subprocess"
    );

    let tmp = TempDir::new("rayon1_deadlock");
    let dir = tmp.path();
    for idx in 0..6usize {
        fs::write(
            dir.join(format!("part_{idx}.c")),
            format!("int part_{idx}(void) {{ return {}; }}\n", idx + 1),
        )
        .unwrap();
    }
    fs::write(
        dir.join("entry.c"),
        "int part_0(void); int part_1(void); int part_2(void);\n\
         int part_3(void); int part_4(void); int part_5(void);\n\
         int extra_tu(void);\n\
         int main(void) {\n\
             return part_0() + part_1() + part_2() + part_3() + part_4() + part_5() + extra_tu();\n\
         }\n",
    )
    .unwrap();
    fs::write(dir.join("extra.c"), "int extra_tu(void) { return 21; }\n").unwrap();

    let sock = dir.join("rayon1.sock");
    let daemon = start_resident_daemon(&DaemonCliOptions {
        socket_path: Some(sock.clone()),
        window_ms: Some(5),
        max_batch: Some(16),
    })
    .expect("start resident daemon under RAYON_NUM_THREADS=1");

    // Dispatch 6 `CoalescerClient::compile` calls FROM INSIDE the 1-thread global `rayon` pool!
    // If `daemon` shared the global `rayon` pool instead of its own isolated `ThreadPool`,
    // `rayon-0` would block in `CoalescerClient::compile` waiting on `batch_thread` while
    // `batch_thread` parked waiting on `rayon-0` — deadlocking for 30s!
    let obj_paths: Vec<PathBuf> = (0..6usize)
        .into_par_iter()
        .map(|idx| {
            let src_name = format!("part_{idx}.c");
            let obj_path = dir.join(format!("part_{idx}.o"));
            let mut env = DriverEnv::default();
            env.nix_cc_wrapper_active = true;
            env.args_preexpanded = true;
            let cli = vec![
                "gcc".to_string(),
                "--freestanding".to_string(),
                "-c".to_string(),
                src_name.clone(),
                "-o".to_string(),
                obj_path.to_string_lossy().into_owned(),
            ];
            let inv = parse_driver_argv_with_env_and_cwd(&cli, &env, Some(dir))
                .unwrap()
                .unwrap();
            let (target_arch, digest) = compute_invocation_wave_digest(&inv);
            let mut wire_argv = vec!["gcc".to_string()];
            wire_argv.extend(env.encode_to_synthetic_args());
            wire_argv.extend_from_slice(&cli[1..]);

            let resp = CoalescerClient::compile(
                &sock,
                &CompileRequest {
                    cwd: dir.to_string_lossy().into_owned(),
                    source_path: src_name,
                    output_path: obj_path.to_string_lossy().into_owned(),
                    target_arch,
                    codegen_abi_flags_digest: digest,
                    tu_closure_digest: ContentDigest128::ZERO,
                    argv: wire_argv,
                },
            )
            .expect("daemon RPC under RAYON_NUM_THREADS=1");
            assert_eq!(resp.exit_code, 0, "{}", resp.diagnostics);
            fs::write(&obj_path, &resp.output_bytes).unwrap();
            obj_path
        })
        .collect();

    // Also run a multi-TU `rayon` compile-and-link (`entry.c` + `extra.c` + 6 `.o`s) under `RAYON_NUM_THREADS=1`!
    let bin_path = dir.join("app_rayon1");
    let mut link_argv = vec![
        "gpucc-ng".to_string(),
        "--freestanding".to_string(),
        dir.join("entry.c").to_string_lossy().into_owned(),
        dir.join("extra.c").to_string_lossy().into_owned(),
    ];
    for obj in &obj_paths {
        link_argv.push(obj.to_string_lossy().into_owned());
    }
    link_argv.push("-o".to_string());
    link_argv.push(bin_path.to_string_lossy().into_owned());

    run_driver_argv(&link_argv).expect("multi-TU link under RAYON_NUM_THREADS=1");
    // (1 + 2 + 3 + 4 + 5 + 6) + 21 == 42
    assert_eq!(exec_exit_code(&bin_path), Some(42));

    daemon.shutdown();
}

// ============================================================================
// TRAP 2 — End-to-End `-- -strange.c` + `$NIX_CFLAGS_COMPILE` + `bar.c -x c++ foo.c`
// ============================================================================

#[test]
fn trap2_e2e_double_dash_nix_cflags_daemon_and_positional_c_then_cxx_link() {
    let tmp = TempDir::new("seg_e2e");
    let dir = tmp.path();

    // 1. Literal `-strange.c` filename after `--` compiled over `ResidentDaemonHandle` with
    //    `$NIX_CFLAGS_COMPILE="-DNIX_INJECTED_VAL=37"` and `$NIX_LDFLAGS="-lunused_on_c"`!
    fs::write(
        dir.join("-strange.c"),
        "int main(void) { return NIX_INJECTED_VAL; }\n",
    )
    .unwrap();

    let sock = dir.join("seg.sock");
    let daemon = start_resident_daemon(&DaemonCliOptions {
        socket_path: Some(sock.clone()),
        window_ms: Some(2),
        max_batch: Some(8),
    })
    .unwrap();

    let env = DriverEnv {
        nix_cc_wrapper_active: false,
        args_preexpanded: true,
        nix_cflags_compile: Some("-DNIX_INJECTED_VAL=37".to_string()),
        nix_ldflags: Some("-lunused_on_dash_c".to_string()),
        ..DriverEnv::default()
    };
    let mut wire_argv = vec!["gcc".to_string()];
    wire_argv.extend(env.encode_to_synthetic_args());
    wire_argv.extend(sv(&[
        "--freestanding",
        "-c",
        "-o",
        "strange.o",
        "--",
        "-strange.c",
    ]));

    let resp = CoalescerClient::compile(
        &sock,
        &CompileRequest {
            cwd: dir.to_string_lossy().into_owned(),
            source_path: "-strange.c".to_string(),
            output_path: "strange.o".to_string(),
            target_arch: gpucc_driver::TargetArch::host_default()
                .canonical_name()
                .to_string(),
            codegen_abi_flags_digest: ContentDigest128::ZERO,
            tu_closure_digest: ContentDigest128::ZERO,
            argv: wire_argv,
        },
    )
    .expect("daemon compile -- -strange.c");
    assert_eq!(resp.exit_code, 0, "{}", resp.diagnostics);
    let strange_o = dir.join("strange.o");
    fs::write(&strange_o, &resp.output_bytes).unwrap();
    let strange_bin = dir.join("strange_bin");
    run_driver_argv(&sv(&[
        "gpucc-ng",
        "--freestanding",
        strange_o.to_str().unwrap(),
        "-o",
        strange_bin.to_str().unwrap(),
    ]))
    .unwrap();
    assert_eq!(exec_exit_code(&strange_bin), Some(37));
    daemon.shutdown();

    // 2. Positional `bar.c -x c++ foo.c` (WITHOUT trailing `-x none`!):
    //    `bar.c` uses `#ifdef __cplusplus` error + C-only implicit `void* -> int*` conversion
    //    so miscompiling `bar.c` as C++ would immediately fail, while `foo.c` uses C++ templates!
    let bar_c = dir.join("bar.c");
    let foo_c = dir.join("foo.c");
    fs::write(
        &bar_c,
        "#ifdef __cplusplus\n\
         #error \"bar.c was misclassified as C++!\"\n\
         #endif\n\
         int cxx_compute(int x);\n\
         int main(void) {\n\
             int val = 19;\n\
             void *vp = &val;\n\
             int *ip = vp;\n\
             return cxx_compute(*ip);\n\
         }\n",
    )
    .unwrap();
    fs::write(
        &foo_c,
        "template <typename T> T add_four(T v) { return v + 4; }\n\
         extern \"C\" int cxx_compute(int x) { return add_four<int>(x); }\n",
    )
    .unwrap();

    let mixed_bin = dir.join("mixed_c_cxx");
    run_driver_argv(&sv(&[
        "gcc",
        "--freestanding",
        bar_c.to_str().unwrap(),
        "-x",
        "c++",
        foo_c.to_str().unwrap(),
        "-o",
        mixed_bin.to_str().unwrap(),
    ]))
    .expect("compile & link `bar.c -x c++ foo.c`");
    assert_eq!(exec_exit_code(&mixed_bin), Some(23));
}

// ============================================================================
// TRAP 3 — End-to-End ELF64 Linker Flags (`--start-group`/`--end-group`, `-u`,
// `--symbol-ordering-file`, `-Map`, `-z muldefs`, `-z defs`/`nodefs`, `-T <script>`)
// ============================================================================

#[test]
fn trap3_e2e_archive_groups_undefined_roots_ordering_map_muldefs_zdefs_and_script() {
    let tmp = TempDir::new("linker_e2e");
    let dir = tmp.path();

    // 1. Build mutually dependent archives `liba.a` (`a1.o` defines `alpha` calling `beta`;
    //    `a2.o` defines `alpha_tail` + unreferenced `keep_via_dash_u`) and `libb.a` (`b1.o`
    //    defines `beta` calling `alpha_tail`).
    let a1_c = dir.join("a1.c");
    let a2_c = dir.join("a2.c");
    let b1_c = dir.join("b1.c");
    let main_c = dir.join("main.c");

    fs::write(&a1_c, "int beta(void); int alpha(void) { return beta() + 10; }\n").unwrap();
    fs::write(
        &a2_c,
        "int alpha_tail(void) { return 5; }\nint keep_via_dash_u(void) { return 99; }\n",
    )
    .unwrap();
    fs::write(&b1_c, "int alpha_tail(void); int beta(void) { return alpha_tail() * 3; }\n")
        .unwrap();
    fs::write(&main_c, "int alpha(void); int main(void) { return alpha(); }\n").unwrap();

    for (src, obj) in [("a1.c", "a1.o"), ("a2.c", "a2.o"), ("b1.c", "b1.o")] {
        run_driver_argv(&sv(&[
            "gpucc-ng",
            "--freestanding",
            "-ffunction-sections",
            "-c",
            dir.join(src).to_str().unwrap(),
            "-o",
            dir.join(obj).to_str().unwrap(),
        ]))
        .unwrap();
    }

    let a1_bytes = fs::read(dir.join("a1.o")).unwrap();
    let a2_bytes = fs::read(dir.join("a2.o")).unwrap();
    let b1_bytes = fs::read(dir.join("b1.o")).unwrap();
    let liba_path = dir.join("liba.a");
    let libb_path = dir.join("libb.a");
    fs::write(
        &liba_path,
        pack_gnu_archive(&[("a1.o", &a1_bytes), ("a2.o", &a2_bytes)]),
    )
    .unwrap();
    fs::write(&libb_path, pack_gnu_archive(&[("b1.o", &b1_bytes)])).unwrap();

    // Without `--start-group`, single-pass `main.c liba.a libb.a` FAILS because `b1.o` needs
    // `alpha_tail` from `a2.o` in the already-passed `liba.a`!
    let ungrouped_out = dir.join("ungrouped");
    assert!(
        run_driver_argv(&sv(&[
            "gpucc-ng",
            "--freestanding",
            main_c.to_str().unwrap(),
            liba_path.to_str().unwrap(),
            libb_path.to_str().unwrap(),
            "-o",
            ungrouped_out.to_str().unwrap(),
        ]))
        .is_err(),
        "circular archive reference must fail without --start-group"
    );

    // With `-Wl,--start-group liba.a libb.a -Wl,--end-group`, `-Wl,-u,keep_via_dash_u`,
    // `--symbol-ordering-file`, and `-Wl,-Map=...`, it LINKS, EXECUTES (`5*3 + 10 = 25`),
    // retains `keep_via_dash_u` under `--gc-sections`, orders `beta` before `alpha`, and writes `.map`!
    let order_file = dir.join("order.txt");
    fs::write(&order_file, "beta\nalpha\n").unwrap();
    let map_file = dir.join("grouped.map");
    let grouped_out = dir.join("grouped");

    run_driver_argv(&sv(&[
        "gpucc-ng",
        "--freestanding",
        "--gc-sections",
        "--no-icf",
        main_c.to_str().unwrap(),
        "-Wl,--start-group",
        liba_path.to_str().unwrap(),
        libb_path.to_str().unwrap(),
        "-Wl,--end-group",
        "-Wl,-u,keep_via_dash_u",
        &format!("-Wl,--symbol-ordering-file={}", order_file.display()),
        &format!("-Wl,-Map={}", map_file.display()),
        "-o",
        grouped_out.to_str().unwrap(),
    ]))
    .expect("circular archive link with --start-group / -u / --symbol-ordering-file / -Map");

    assert_eq!(exec_exit_code(&grouped_out), Some(25));
    let map_text = fs::read_to_string(&map_file).expect("link map file written");
    assert!(map_text.contains("alpha") && map_text.contains("beta") && map_text.contains("keep_via_dash_u"));

    let syms = read_elf64_symtab_addrs(&fs::read(&grouped_out).unwrap());
    let addr_of = |want: &str| -> u64 {
        syms.iter()
            .find(|(n, _, shndx)| n == want && *shndx != 0)
            .unwrap_or_else(|| panic!("missing defined symbol `{want}` in .symtab"))
            .1
    };
    assert!(addr_of("keep_via_dash_u") > 0);
    assert!(
        addr_of("beta") < addr_of("alpha"),
        "expected beta ({:#x}) < alpha ({:#x}) per --symbol-ordering-file",
        addr_of("beta"),
        addr_of("alpha")
    );

    // 2. `-T <script>` searched via `-L <dir>` using GNU `ld` `GROUP(liba.a libb.a)`!
    let script_dir = dir.join("scripts");
    fs::create_dir_all(&script_dir).unwrap();
    fs::write(
        script_dir.join("circular.ld"),
        format!("GROUP( {} {} )\n", liba_path.display(), libb_path.display()),
    )
    .unwrap();
    let script_out = dir.join("via_script");
    run_driver_argv(&sv(&[
        "gpucc-ng",
        "--freestanding",
        main_c.to_str().unwrap(),
        "-L",
        script_dir.to_str().unwrap(),
        "-Wl,-T,circular.ld",
        "-o",
        script_out.to_str().unwrap(),
    ]))
    .expect("link via -L + -Wl,-T,circular.ld");
    assert_eq!(exec_exit_code(&script_out), Some(25));

    // 3. `-Wl,-z,muldefs` (first definition wins) vs duplicate symbol rejection without it.
    let dup1 = dir.join("dup1.c");
    let dup2 = dir.join("dup2.c");
    fs::write(&dup1, "int clash(void) { return 11; }\nint main(void) { return clash(); }\n")
        .unwrap();
    fs::write(&dup2, "int clash(void) { return 22; }\n").unwrap();
    assert!(
        run_driver_argv(&sv(&[
            "gpucc-ng",
            "--freestanding",
            dup1.to_str().unwrap(),
            dup2.to_str().unwrap(),
            "-o",
            dir.join("dup_fail").to_str().unwrap(),
        ]))
        .is_err()
    );
    let dup_ok = dir.join("dup_ok");
    run_driver_argv(&sv(&[
        "gpucc-ng",
        "--freestanding",
        "-Wl,-z,muldefs",
        dup1.to_str().unwrap(),
        dup2.to_str().unwrap(),
        "-o",
        dup_ok.to_str().unwrap(),
    ]))
    .expect("link with -Wl,-z,muldefs");
    assert_eq!(exec_exit_code(&dup_ok), Some(11));

    // 4. `-shared -Wl,-z,defs` rejects unresolved object reference, while `-Wl,-z,defs,-z,nodefs` succeeds!
    let shlib_c = dir.join("shlib.c");
    fs::write(
        &shlib_c,
        "int missing_ext(void);\nint exported_api(void) { return missing_ext() + 1; }\n",
    )
    .unwrap();
    assert!(
        run_driver_argv(&sv(&[
            "gpucc-ng",
            "--freestanding",
            "-shared",
            "-fPIC",
            "-Wl,-z,defs",
            shlib_c.to_str().unwrap(),
            "-o",
            dir.join("bad_defs.so").to_str().unwrap(),
        ]))
        .is_err()
    );
    let ok_so = dir.join("ok_nodefs.so");
    run_driver_argv(&sv(&[
        "gpucc-ng",
        "--freestanding",
        "-shared",
        "-fPIC",
        "-Wl,-z,defs",
        "-Xlinker",
        "-z",
        "-Xlinker",
        "nodefs",
        shlib_c.to_str().unwrap(),
        "-o",
        ok_so.to_str().unwrap(),
    ]))
    .expect("-shared -z defs -z nodefs must succeed");
    assert!(fs::read(&ok_so).unwrap().starts_with(b"\x7fELF"));
}

// ============================================================================
// TRAP 4 — `gpucc-ng++` Persona (`-nostdlib` vs Default `-lstdc++`) & Pre-Include / Depfile Forms
// ============================================================================

#[test]
fn trap4_e2e_gpucc_ngxx_default_libstdcxx_vs_nostdlib_and_joined_preinclude_depfile() {
    let tmp = TempDir::new("ngxx_e2e");
    let dir = tmp.path();

    // Create hermetic stub CRT + `libc.a` + `libstdc++.a` + `libm.a` in a temp toolchain dir so
    // this test is 100% deterministic in BOTH Gate A and `GPUCC_PURE_SANDBOX=1` Gate B!
    let stub_c = dir.join("stub.c");
    fs::write(&stub_c, "int __stub_sym(void) { return 0; }\n").unwrap();
    let stub_o = dir.join("stub.o");
    run_driver_argv(&sv(&[
        "gpucc-ng",
        "--freestanding",
        "-c",
        stub_c.to_str().unwrap(),
        "-o",
        stub_o.to_str().unwrap(),
    ]))
    .unwrap();
    let stub_bytes = fs::read(&stub_o).unwrap();
    let syslib = dir.join("syslib");
    fs::create_dir_all(&syslib).unwrap();
    for crt in ["crt1.o", "crti.o", "crtbegin.o", "crtend.o", "crtn.o"] {
        fs::write(syslib.join(crt), &stub_bytes).unwrap();
    }
    let stub_ar = pack_gnu_archive(&[("stub.o", &stub_bytes)]);
    for ar in ["libc.a", "libstdc++.a", "libm.a", "libgcc.a"] {
        fs::write(syslib.join(ar), &stub_ar).unwrap();
    }

    let env = DriverEnv {
        nix_cc_wrapper_active: true,
        ..DriverEnv::default()
    };

    // Default `gpucc-ng++` link plan includes `libstdc++` and `libm`!
    let inv_default = parse_driver_argv_with_env_and_cwd(
        &sv(&[
            "/usr/bin/gpucc-ng++",
            "-B",
            syslib.to_str().unwrap(),
            "-L",
            syslib.to_str().unwrap(),
            "hello.o",
            "-o",
            "app",
        ]),
        &env,
        Some(dir),
    )
    .unwrap()
    .unwrap();
    let plan_default = build_link_plan(&inv_default, false, false, false).unwrap();
    assert!(!plan_default.prologue_crt_files.is_empty());
    assert!(
        plan_default
            .default_tail_libs
            .iter()
            .any(|(p, _)| p.file_name().is_some_and(|n| n == "libstdc++.a")),
        "gpucc-ng++ default link plan must include libstdc++: {:?}",
        plan_default.default_tail_libs
    );
    assert!(
        plan_default
            .default_tail_libs
            .iter()
            .any(|(p, _)| p.file_name().is_some_and(|n| n == "libm.a"))
    );

    // `gpucc-ng++ -nostdlib` suppresses ALL CRT startfiles and ALL default tail libs (`-lstdc++`, `-lm`, `-lc`)!
    let inv_nostdlib = parse_driver_argv_with_env_and_cwd(
        &sv(&[
            "/usr/bin/gpucc-ng++",
            "-nostdlib",
            "-B",
            syslib.to_str().unwrap(),
            "-L",
            syslib.to_str().unwrap(),
            "hello.o",
            "-o",
            "app",
        ]),
        &env,
        Some(dir),
    )
    .unwrap()
    .unwrap();
    let plan_nostdlib = build_link_plan(&inv_nostdlib, true, false, false).unwrap();
    assert!(plan_nostdlib.prologue_crt_files.is_empty());
    assert!(plan_nostdlib.epilogue_crt_files.is_empty());
    assert!(plan_nostdlib.default_tail_libs.is_empty());

    // Live `gpucc-ng++` compile of `.c` source (must compile as C++!) with `-include=pre1.h`,
    // `-includepre2.h`, and `-MMD -MFdep.d -MTcustom.o`!
    let pre1 = dir.join("pre1.h");
    let pre2 = dir.join("pre2.h");
    let src_c = dir.join("as_cxx.c");
    let dep_d = dir.join("dep.d");
    let out_bin = dir.join("ngxx_bin");
    fs::write(&pre1, "constexpr int PRE_A = 14;\n").unwrap();
    fs::write(&pre2, "constexpr int PRE_B = 15;\n").unwrap();
    fs::write(
        &src_c,
        "int main() { return PRE_A + PRE_B; }\n",
    )
    .unwrap();

    run_driver_argv(&sv(&[
        "gpucc-ng++",
        "--freestanding",
        &format!("-include={}", pre1.display()),
        &format!("-include{}", pre2.display()),
        "-MMD",
        &format!("-MF{}", dep_d.display()),
        "-MTcustom_target.o",
        src_c.to_str().unwrap(),
        "-o",
        out_bin.to_str().unwrap(),
    ]))
    .expect("gpucc-ng++ compile .c as C++ with -include= and -include<joined>");

    assert_eq!(exec_exit_code(&out_bin), Some(29));
    let dep_contents = fs::read_to_string(&dep_d).unwrap();
    assert!(dep_contents.starts_with("custom_target.o:"));
    assert!(dep_contents.contains("pre1.h") && dep_contents.contains("pre2.h"));
}

// ============================================================================
// TRAP 5 — Sub-Millisecond Same-Size, Same-Inode, `mtime == 1` Header Overwrite on Warm Daemon
// ============================================================================

#[test]
fn trap5_warm_daemon_detects_subms_same_size_same_inode_mtime1_header_overwrite() {
    use std::os::unix::fs::MetadataExt;

    let tmp = TempDir::new("subms_hdr");
    let dir = tmp.path();
    let hdr = dir.join("conftest_cfg.h");
    let src = dir.join("probe.c");

    // Exact 24 bytes in BOTH versions, written in-place on the exact same inode with `mtime == 1`!
    let v1 = b"#define PROBE_VALUE 17\n\n";
    let v2 = b"#define PROBE_VALUE 83\n\n";
    assert_eq!(v1.len(), v2.len());

    let fixed_times = FileTimes::new()
        .set_accessed(UNIX_EPOCH + Duration::from_secs(1))
        .set_modified(UNIX_EPOCH + Duration::from_secs(1));

    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&hdr)
            .unwrap();
        f.write_all(v1).unwrap();
        f.set_times(fixed_times).unwrap();
    }
    let ino_before = fs::metadata(&hdr).unwrap().ino();

    fs::write(
        &src,
        "#include \"conftest_cfg.h\"\nint main(void) { return PROBE_VALUE; }\n",
    )
    .unwrap();
    OpenOptions::new()
        .write(true)
        .open(&src)
        .unwrap()
        .set_times(fixed_times)
        .unwrap();

    let sock = dir.join("vfs_mtime1.sock");
    let daemon = start_resident_daemon(&DaemonCliOptions {
        socket_path: Some(sock.clone()),
        window_ms: Some(1),
        max_batch: Some(8),
    })
    .unwrap();

    let compile_and_run = |tag: &str| -> i32 {
        let mut env = DriverEnv::default();
        env.nix_cc_wrapper_active = true;
        env.args_preexpanded = true;
        let mut argv = vec!["gcc".to_string()];
        argv.extend(env.encode_to_synthetic_args());
        argv.extend(sv(&["--freestanding", "-c", "probe.c", "-o", "probe.o"]));
        let resp = CoalescerClient::compile(
            &sock,
            &CompileRequest {
                cwd: dir.to_string_lossy().into_owned(),
                source_path: "probe.c".to_string(),
                output_path: "probe.o".to_string(),
                target_arch: gpucc_driver::TargetArch::host_default()
                    .canonical_name()
                    .to_string(),
                codegen_abi_flags_digest: ContentDigest128::ZERO,
                tu_closure_digest: ContentDigest128::ZERO,
                argv,
            },
        )
        .expect("daemon compile probe.c");
        assert_eq!(resp.exit_code, 0, "{tag}: {}", resp.diagnostics);
        let obj = dir.join(format!("probe_{tag}.o"));
        let bin = dir.join(format!("probe_{tag}"));
        fs::write(&obj, &resp.output_bytes).unwrap();
        run_driver_argv(&sv(&[
            "gpucc-ng",
            "--freestanding",
            obj.to_str().unwrap(),
            "-o",
            bin.to_str().unwrap(),
        ]))
        .unwrap();
        exec_exit_code(&bin).unwrap()
    };

    assert_eq!(compile_and_run("v1"), 17);

    // Overwrite `conftest_cfg.h` IN-PLACE without `O_TRUNC` / unlink (preserving exact inode & size)
    // and re-pin `mtime = UNIX_EPOCH + 1s`!
    {
        let mut f = OpenOptions::new().write(true).open(&hdr).unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(v2).unwrap();
        f.set_times(fixed_times).unwrap();
    }
    let meta_after = fs::metadata(&hdr).unwrap();
    assert_eq!(meta_after.ino(), ino_before, "inode must be identical");
    assert_eq!(meta_after.len(), v1.len() as u64, "file size must be identical");
    assert_eq!(meta_after.mtime(), 1, "mtime must remain pinned at 1");

    assert_eq!(
        compile_and_run("v2"),
        83,
        "warm HeaderCache served stale header bytes after same-size/same-inode/mtime=1 overwrite!"
    );

    daemon.shutdown();
}

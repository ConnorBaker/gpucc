// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent Red-Team Adversarial Audit Suite for `gpucc-ng`, `gpucc-driver`, and `gpucc-ld`:
//! - TRAP 4: Multi-TU `.init_array.<prio>` & `.fini_array.<prio>` `SORT_BY_INIT_PRIORITY` sorting
//!   inside `gpucc-ld` across SEPARATE object files linked in reverse priority order (`main.o`,
//!   `unprio.o`, `p200.o`, `p101.o`) WITH `--gc-sections` enabled!
//! - TRAP 5: `zstd` / `xz` / `ucx` / `ucc` CMake & Autoconf foreign-compiler probe flag rejection
//!   (`-Qunused-arguments`, `-fmax-type-align=16`, `--display_error_number`, `--no_exceptions`,
//!   `--diag_suppress`, Clang-only `-W*` flags) under `gcc`/`g++` personas so `accepts-invalid == 0`!
//! - TRAP 2: Full `gpucc-ng` (`gpucc-preproc` + `gnu_norm` + `gpucc-ir` + `gpucc-ld`) end-to-end
//!   by-value packed structs + packed bitfields + packed `enum Tag` typedefs!

#[path = "../../gpucc-codegen/tests/common/mod.rs"]
mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_ng::run_driver_argv;

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("gpucc_ng_rt_wave2_{}_{}", std::process::id(), name));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp rt_wave2 dir");
    dir
}

fn native_target_flag() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "--target=aarch64"
    } else {
        "--target=x86_64"
    }
}

fn exec_status(bin: &Path) -> std::process::ExitStatus {
    for attempt in 0..200 {
        match Command::new(bin).status() {
            Ok(st) => return st,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(e) => panic!("failed to execute `{}`: {e}", bin.display()),
        }
    }
    unreachable!()
}

#[test]
fn redteam_trap4_gpucc_ld_multi_tu_init_fini_priority_sorting_under_gc_sections() {
    let dir = scratch("multi_tu_init_fini_gc");

    // Deliberately compile 4 SEPARATE `.o` files and pass them to `gpucc-ld` in REVERSE priority
    // order (`main.o`, `unprio.o`, `p200.o`, `p101.o`) WITH `-Wl,--gc-sections`!
    // Using linker-synthesized `__init_array_start`..`__init_array_end` and
    // `__fini_array_start`..`__fini_array_end` works even in `--freestanding` (pure sandbox)!
    let main_c = dir.join("main.c");
    let unprio_c = dir.join("unprio.c");
    let p200_c = dir.join("p200.c");
    let p101_c = dir.join("p101.c");

    fs::write(
        &unprio_c,
        r#"
extern int g_log;
static void __attribute__((constructor)) c_unprio(void) {
    g_log = g_log * 10 + 3;
}
static void __attribute__((destructor)) d_unprio(void) {
    g_log = g_log * 10 + 4;
}
"#,
    )
    .unwrap();

    fs::write(
        &p200_c,
        r#"
extern int g_log;
static void __attribute__((constructor(200))) c_200(void) {
    g_log = g_log * 10 + 2;
}
static void __attribute__((destructor(200))) d_200(void) {
    g_log = g_log * 10 + 5;
}
"#,
    )
    .unwrap();

    fs::write(
        &p101_c,
        r#"
extern int g_log;
static void __attribute__((constructor(101))) c_101(void) {
    g_log = g_log * 10 + 1;
}
static void __attribute__((destructor(101))) d_101(void) {
    g_log = g_log * 10 + 6;
}
"#,
    )
    .unwrap();

    fs::write(
        &main_c,
        r#"
int g_log = 0;

typedef void (*hook_fn)(void);
extern hook_fn __init_array_start[];
extern hook_fn __init_array_end[];
extern hook_fn __fini_array_start[];
extern hook_fn __fini_array_end[];

int dead_function_pruned_by_gc(void) {
    return 999;
}

int main(void) {
    long n_init = __init_array_end - __init_array_start;
    long n_fini = __fini_array_end - __fini_array_start;
    if (n_init != 3 || n_fini != 3) return 91;

    /* glibc runs `.init_array` forward (`0 .. n_init - 1`): 101 -> 200 -> unprio => 123 */
    for (long i = 0; i < n_init; i++) {
        __init_array_start[i]();
    }
    if (g_log != 123) return 92;

    /* glibc runs `.fini_array` backward (`n_fini - 1` down to `0`): unprio -> 200 -> 101 => 123456 */
    for (long i = n_fini - 1; i >= 0; i--) {
        __fini_array_start[i]();
    }
    return (g_log == 123456) ? 0 : 93;
}
"#,
    )
    .unwrap();

    let mut objs = Vec::new();
    for (stem, src_p) in [
        ("main", &main_c),
        ("unprio", &unprio_c),
        ("p200", &p200_c),
        ("p101", &p101_c),
    ] {
        let obj_p = dir.join(format!("{stem}.o"));
        let mut argv = vec![
            "gcc".to_string(),
            native_target_flag().to_string(),
            "-c".to_string(),
            "-nostdinc".to_string(),
        ];
        if stem == "main" {
            argv.push("--freestanding".to_string());
        }
        argv.push(src_p.to_string_lossy().into_owned());
        argv.push("-o".to_string());
        argv.push(obj_p.to_string_lossy().into_owned());
        run_driver_argv(&argv)
            .unwrap_or_else(|e| panic!("compile {stem}.c failed: {e:?}"));
        objs.push(obj_p);
    }

    let exe_p = dir.join("sorted_ctors_gc");
    let mut link_argv = vec![
        "gcc".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        "-Wl,--gc-sections".to_string(),
    ];
    for o in &objs {
        link_argv.push(o.to_string_lossy().into_owned());
    }
    link_argv.push("-o".to_string());
    link_argv.push(exe_p.to_string_lossy().into_owned());

    run_driver_argv(&link_argv).expect("link multi-TU ctors/dtors with gpucc-ld --gc-sections");

    let linked_elf = common::parse_elf64(&fs::read(&exe_p).unwrap());
    assert!(
        !linked_elf.has_symbol("dead_function_pruned_by_gc"),
        "`--gc-sections` should prune unused `dead_function_pruned_by_gc` while keeping static ctors/dtors alive"
    );
    assert_eq!(exec_status(&exe_p).code(), Some(0));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn redteam_trap5_foreign_compiler_flags_rejected_in_gcc_gxx_personas() {
    let dir = scratch("foreign_flag_probes");
    let probe_c = dir.join("probe.c");
    let probe_cxx = dir.join("probe.cpp");
    fs::write(&probe_c, "int main(void) { return 0; }\n").unwrap();
    fs::write(&probe_cxx, "int main() { return 0; }\n").unwrap();

    for (driver, src, bad_flag) in [
        ("gcc", &probe_c, "-Qunused-arguments"),
        ("g++", &probe_cxx, "-Qunused-arguments"),
        ("gcc", &probe_c, "-fmax-type-align=16"),
        ("gcc", &probe_c, "--display_error_number"),
        ("g++", &probe_cxx, "--no_exceptions"),
        ("gcc", &probe_c, "--diag_suppress"),
        ("gcc", &probe_c, "-Wdocumentation"),
        ("gcc", &probe_c, "-Wextra-semi-stmt"),
    ] {
        let out_o = dir.join("probe.o");
        let res = run_driver_argv(&[
            driver.to_string(),
            native_target_flag().to_string(),
            bad_flag.to_string(),
            "-c".to_string(),
            "-nostdinc".to_string(),
            src.to_string_lossy().into_owned(),
            "-o".to_string(),
            out_o.to_string_lossy().into_owned(),
        ]);
        assert!(
            res.is_err(),
            "`{driver} {bad_flag}` MUST fail so CMake/Autoconf probes have accepts-invalid == 0!"
        );
    }

    // While `nvcc --diag-suppress 177 -c` MUST continue to succeed!
    let nvcc_o = dir.join("nvcc_probe.o");
    run_driver_argv(&[
        "nvcc".to_string(),
        native_target_flag().to_string(),
        "--diag-suppress".to_string(),
        "177".to_string(),
        "-c".to_string(),
        "-nostdinc".to_string(),
        probe_cxx.to_string_lossy().into_owned(),
        "-o".to_string(),
        nvcc_o.to_string_lossy().into_owned(),
    ])
    .expect("nvcc --diag-suppress 177 must remain accepted");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn redteam_trap2_gpucc_ng_end_to_end_packed_by_value_and_packed_bitfields() {
    let dir = scratch("ng_packed_by_value_bf");
    let src_p = dir.join("packed_e2e.c");
    let exe_p = dir.join("packed_e2e");
    fs::write(
        &src_p,
        r#"
typedef enum WireStatus {
    WS_ERR = -7,
    WS_OK  = 0
} __attribute__((packed)) wire_status_t;

typedef struct __attribute__((packed)) {
    wire_status_t st;
    unsigned a : 5;
    int b      : 14;
    unsigned c : 5;
    unsigned int seq32;
} wire_pkt_t;

static wire_pkt_t step_pkt(wire_pkt_t p) {
    p.a += 3u;
    p.b -= 200;
    p.seq32 += 0x11u;
    return p;
}

int main(void) {
    if (sizeof(enum WireStatus) != 1 || sizeof(wire_status_t) != 1) return 1;
    if (sizeof(wire_pkt_t) != 8 || _Alignof(wire_pkt_t) != 1) return 2;
    wire_pkt_t arr[3] = {
        [0] = { .st = WS_ERR, .a = 10u, .b = -1000, .c = 9u, .seq32 = 0x12345600u },
        [1] = { WS_OK, 4u, 500, 2u, 0x99u }
    };
    if (sizeof(arr) != 24) return 3;
    wire_pkt_t out = step_pkt(arr[0]);
    if ((int)out.st != -7 || out.a != 13u || out.b != -1200 || out.c != 9u || out.seq32 != 0x12345611u) {
        return 4;
    }
    if (arr[2].seq32 != 0u || arr[2].b != 0) return 5;
    return 0;
}
"#,
    )
    .unwrap();

    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        src_p.to_string_lossy().into_owned(),
        "-o".to_string(),
        exe_p.to_string_lossy().into_owned(),
    ])
    .expect("compile & link packed_e2e.c with gpucc-ng");
    assert_eq!(exec_status(&exe_p).code(), Some(0));

    let _ = fs::remove_dir_all(&dir);
}

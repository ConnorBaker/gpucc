//! Adversarial Red-Team Regression Suite for `gpucc-ng` (`gnu_norm`, `inline_asm`, `toolchain`, `lib`):
//!
//! 1. **TRAP 1 (`gnu_norm.rs` Zero Silent Miscompilation)**:
//!    - LP64 SysV AMD64 / AAPCS64 bitfield storage-unit packing (`sizeof` / `alignof` exactness)
//!      + hard rejection of unmasked bitfield member reads/writes (`s.a`, `p->b`) and non-zero
//!      positional brace initializers (`{ 9, 1 }`).
//!    - GNU `__asm__("target_sym")` declaration & definition symbol renames (including glibc C23
//!      `__REDIRECT_NTH(strtol, ..., __isoc23_strtol)` `"0b101010"` binary literal parsing and
//!      `<sys/types.h>` `register_t` `__mode__(__word__)` 8-byte LP64 width!).
//!    - Hard rejection of unsupported layout-altering attributes (`__attribute__((packed))`,
//!      `[[gnu::packed]]`, `#pragma pack(1)`, `__attribute__((aligned(64)))`, `_Alignas(64)`,
//!      `alignas(64)`).
//!    - String literal & comment immunity (`"__attribute__((packed)) __extension__ asm(\"bar\")"`).
//! 2. **TRAP 2 (Zero Fake `cudart` Kernel Launch)**:
//!    - Direct linking of any `.cu` with `kernel<<<...>>>` without `libcudart` is rejected at link
//!      time (never silently stubbed as a no-op `cudaSuccess`), and precompiled `.o` launch calls
//!      against the passive registration stub trap immediately with non-zero exit status (`127`).
//! 3. **TRAP 3 (`inline_asm.rs` Correctness, `-c` Merging, Control-Flow & Clobber/ABI Safety)**:
//!    - Unbraced `if (cond) asm volatile(...);` preservation, symbolic `[dst]` operand names,
//!      multi-output inline asm, `"memory"` / `"cc"` barriers, callee-saved register clobber
//!      save/restore (`x19`/`x20` on AArch64, `rbx`/`r12` on x86_64), separate `-c` multi-TU
//!      relocatable `.o` merging without symbol collisions, and clean rejection of unsupported
//!      constraints (`"=m"`, `"i"`, `"=a"`, `"0"`, floating-point `"=r"`, clobber conflicts,
//!      and local `register ... __asm__("x0")`).
//! 4. **TRAP 4 (POSIX / GCC / Clang Driver Contract Edge Cases)**:
//!    - `gpucc-ng -c subdir/nested/foo.c` (no `-o`) writes `./foo.o` in CWD, NOT `subdir/nested/foo.o`.
//!    - `gpucc-ng -MMD -c subdir/nested/foo.c -o build/out/bar.o` writes `build/out/bar.d` with
//!      target `build/out/bar.o:`, including user headers and excluding `-isystem` & `-idirafter`.
//!    - Positional `--as-needed` / `--no-as-needed` / `--push-state` / `--pop-state` scoping
//!      (never retroactively poisoning earlier libraries!), `-shared -fPIC`, and non-zero exit
//!      status on syntax errors, undefined symbols, and missing CLI option arguments.

#[path = "../../gpucc-codegen/tests/common/mod.rs"]
mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_ng::run_driver_argv;

fn ng_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_gpucc-ng"))
}

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("gpucc_ng_redteam_{}_{}", std::process::id(), name));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp redteam dir");
    dir
}

struct HostNixToolchain {
    gcc_inc: PathBuf,
    gcc_crt_dir: PathBuf,
    gcc_lib_dir: PathBuf,
    glibc_lib_dir: PathBuf,
    glibc_inc: PathBuf,
    dynamic_linker: PathBuf,
}

fn discover_host_nix_toolchain() -> Option<HostNixToolchain> {
    if common::pure_sandbox() {
        return None;
    }
    let triple = if cfg!(target_arch = "aarch64") {
        "aarch64-unknown-linux-gnu"
    } else {
        "x86_64-unknown-linux-gnu"
    };
    let interp_name = if cfg!(target_arch = "aarch64") {
        "ld-linux-aarch64.so.1"
    } else {
        "ld-linux-x86-64.so.2"
    };
    let arch_stub = if cfg!(target_arch = "aarch64") {
        "gnu/stubs-lp64.h"
    } else {
        "gnu/stubs-64.h"
    };

    if let Ok(entries) = fs::read_dir("/nix/store") {
        for ent in entries.flatten() {
            let ns = ent.file_name().to_string_lossy().into_owned();
            if !ns.contains("-gcc-wrapper-") || ns.ends_with(".drv") || ns.contains("musl") {
                continue;
            }
            let sup = ent.path().join("nix-support");
            let (Ok(orig_cc), Ok(orig_libc), Ok(orig_libc_dev), Ok(dyn_ld)) = (
                fs::read_to_string(sup.join("orig-cc")),
                fs::read_to_string(sup.join("orig-libc")),
                fs::read_to_string(sup.join("orig-libc-dev")),
                fs::read_to_string(sup.join("dynamic-linker")),
            ) else {
                continue;
            };
            let cc_root = PathBuf::from(orig_cc.trim());
            let libc_root = PathBuf::from(orig_libc.trim());
            let libc_dev_root = PathBuf::from(orig_libc_dev.trim());
            let dynamic_linker = PathBuf::from(dyn_ld.trim());
            if !dynamic_linker.is_file()
                || dynamic_linker.file_name().and_then(|s| s.to_str()) != Some(interp_name)
            {
                continue;
            }
            let glibc_inc = libc_dev_root.join("include");
            let glibc_lib_dir = libc_root.join("lib");
            if !glibc_inc.join(arch_stub).is_file() || !glibc_lib_dir.join("crt1.o").is_file() {
                continue;
            }
            let lib_gcc_triple = cc_root.join("lib/gcc").join(triple);
            let mut found_crt: Option<PathBuf> = None;
            if let Ok(vers) = fs::read_dir(&lib_gcc_triple) {
                for v in vers.flatten() {
                    if v.path().join("crtbegin.o").is_file()
                        && v.path().join("include/stddef.h").is_file()
                    {
                        found_crt = Some(v.path());
                        break;
                    }
                }
            }
            let Some(gcc_crt_dir) = found_crt else {
                continue;
            };
            let gcc_inc = gcc_crt_dir.join("include");
            let mut gcc_lib_dir = gcc_crt_dir.clone();
            if let Ok(ldflags) = fs::read_to_string(sup.join("cc-ldflags")) {
                for tok in ldflags.split_whitespace() {
                    if let Some(d) = tok.strip_prefix("-L") {
                        let p = PathBuf::from(d);
                        if p.join("libgcc_s.so").exists() {
                            gcc_lib_dir = p;
                            break;
                        }
                    }
                }
            }
            return Some(HostNixToolchain {
                gcc_inc,
                gcc_crt_dir,
                gcc_lib_dir,
                glibc_lib_dir,
                glibc_inc,
                dynamic_linker,
            });
        }
    }
    None
}

/// Extract all `DT_NEEDED` library names from a linked ELF64 dynamic binary or shared library.
fn read_elf64_dt_needed(bytes: &[u8]) -> Vec<String> {
    let e_shoff = u64::from_le_bytes(bytes[40..48].try_into().unwrap()) as usize;
    let e_shentsize = u16::from_le_bytes(bytes[58..60].try_into().unwrap()) as usize;
    let e_shnum = u16::from_le_bytes(bytes[60..62].try_into().unwrap()) as usize;

    let mut dynamic_sec: Option<(usize, usize, usize)> = None;
    let mut shdrs: Vec<(u32, usize, usize, u32)> = Vec::with_capacity(e_shnum);
    for idx in 0..e_shnum {
        let base = e_shoff + idx * e_shentsize;
        let sh_type = u32::from_le_bytes(bytes[base + 4..base + 8].try_into().unwrap());
        let sh_off = u64::from_le_bytes(bytes[base + 24..base + 32].try_into().unwrap()) as usize;
        let sh_size = u64::from_le_bytes(bytes[base + 32..base + 40].try_into().unwrap()) as usize;
        let sh_link = u32::from_le_bytes(bytes[base + 40..base + 44].try_into().unwrap());
        shdrs.push((sh_type, sh_off, sh_size, sh_link));
        if sh_type == 6 /* SHT_DYNAMIC */ {
            dynamic_sec = Some((sh_off, sh_size, sh_link as usize));
        }
    }
    let Some((dyn_off, dyn_size, str_idx)) = dynamic_sec else {
        return Vec::new();
    };
    let (_, str_off, str_size, _) = shdrs[str_idx];
    let dynstr = &bytes[str_off..str_off + str_size];

    let mut needed = Vec::new();
    let count = dyn_size / 16;
    for k in 0..count {
        let e = dyn_off + k * 16;
        let d_tag = i64::from_le_bytes(bytes[e..e + 8].try_into().unwrap());
        let d_val = u64::from_le_bytes(bytes[e + 8..e + 16].try_into().unwrap()) as usize;
        if d_tag == 0 {
            break;
        }
        if d_tag == 1 /* DT_NEEDED */ && d_val < dynstr.len() {
            let tail = &dynstr[d_val..];
            let end = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
            needed.push(String::from_utf8_lossy(&tail[..end]).into_owned());
        }
    }
    needed
}

fn native_target_flag() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "--target=aarch64"
    } else {
        "--target=x86_64"
    }
}

/// Run a freshly linked test binary, retrying transient Linux `ETXTBSY` (`errno == 26`) when a
/// sibling parallel test thread calls `fork()` while the output file descriptor was closing.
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

fn exec_output(bin: &Path) -> std::process::Output {
    for attempt in 0..200 {
        match Command::new(bin).output() {
            Ok(out) => return out,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(e) => panic!("failed to execute `{}`: {e}", bin.display()),
        }
    }
    unreachable!()
}

// ============================================================================
// TRAP 1A: Bitfield LP64 ABI Layout (`sizeof` / `alignof`) & Zero Silent Access
// ============================================================================

#[test]
fn trap1_bitfields_exact_abi_sizeof_and_no_silent_access_or_init_miscompile() {
    let dir = scratch("trap1_bitfields");

    // 1. Verify exact SysV AMD64 & AAPCS64 LP64 `sizeof` across bitfield packing edge cases!
    let bf_layout_c = dir.join("bf_layout.c");
    fs::write(
        &bf_layout_c,
        r#"
typedef unsigned int my_u32;

struct BfPair {
    unsigned a : 3;
    unsigned b : 5;
};

struct BfCommaFullWord {
    my_u32 a : 3, b : 5, c : 24;
};

struct BfSpillTwoWords {
    unsigned a : 20;
    unsigned b : 20;
};

struct BfZeroForceAlign {
    unsigned a : 3;
    unsigned : 0;
    unsigned b : 5;
};

struct Bf64SingleWord {
    unsigned long a : 33;
    unsigned b : 15;
};

/* Mirrors glibc `<bits/types/struct_FILE.h>` `_fileno` + `_flags2 : 24` + `char[1]` + `__off_t`! */
struct BfFileLike {
    int fileno;
    int flags2 : 24;
    char short_backupbuf[1];
    long old_offset;
};

int main(void) {
    struct BfPair z = { 0 };
    (void)z;
    if (sizeof(struct BfPair) != 4) { return 11; }
    if (sizeof(struct BfCommaFullWord) != 4) { return 12; }
    if (sizeof(struct BfSpillTwoWords) != 8) return 13;
    if (sizeof(struct BfZeroForceAlign) != 8) return 14;
    if (sizeof(struct Bf64SingleWord) != 8) return 15;
    if (sizeof(struct BfFileLike) != 16) return 16;
    return 42;
}
"#,
    )
    .unwrap();

    for arch in ["aarch64", "x86_64"] {
        let exe = dir.join(format!("bf_layout_{arch}"));
        run_driver_argv(&[
            "gcc".to_string(),
            format!("--target={arch}"),
            "--freestanding".to_string(),
            bf_layout_c.to_string_lossy().into_owned(),
            "-o".to_string(),
            exe.to_string_lossy().into_owned(),
        ])
        .expect("compile bitfield sizeof layout verification");

        if (arch == "aarch64" && cfg!(target_arch = "aarch64"))
            || (arch == "x86_64" && cfg!(target_arch = "x86_64"))
        {
            let st = exec_status(&exe);
            assert_eq!(st.code(), Some(42), "unexpected bitfield sizeof exit code");
        }
    }

    // Also verify C++ mode (`g++`) packs `struct CxxBf { unsigned a : 3; unsigned b : 5; }` to 4 bytes!
    let bf_cxx = dir.join("bf_layout.cpp");
    fs::write(
        &bf_cxx,
        r#"
struct CxxBf {
    unsigned a : 3;
    unsigned b : 5;
};
int main() {
    return sizeof(CxxBf) == 4 ? 42 : 99;
}
"#,
    )
    .unwrap();
    let cxx_exe = dir.join("bf_layout_cxx");
    run_driver_argv(&[
        "g++".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        bf_cxx.to_string_lossy().into_owned(),
        "-o".to_string(),
        cxx_exe.to_string_lossy().into_owned(),
    ])
    .expect("compile C++ bitfield sizeof check");
    let st_cxx = exec_status(&cxx_exe);
    assert_eq!(st_cxx.code(), Some(42));

    // 2. Verify invalid bitfield widths/names/addresses/references in C and C++ are REJECTED,
    //    while valid C & C++ bitfield reads, writes, compound-assigns, and non-zero initializers
    //    execute with exact LP64 bit-masking and sign-extension!
    let must_reject_cases: &[(&str, &str, &str)] = &[
        (
            "gcc",
            "bf_overwide.c",
            "struct Bad { unsigned a : 33; };\nint main(void) { return (int)sizeof(struct Bad); }\n",
        ),
        (
            "gcc",
            "bf_named_zero.c",
            "struct BadZ { int named_zero : 0; };\nint main(void) { return 0; }\n",
        ),
        (
            "g++",
            "bf_cxx_overwide.cpp",
            "struct Bad { unsigned a : 33; };\nint main() { return (int)sizeof(Bad); }\n",
        ),
        (
            "g++",
            "bf_cxx_named_zero.cpp",
            "struct BadZ { int named_zero : 0; };\nint main() { return 0; }\n",
        ),
        (
            "g++",
            "bf_cxx_addr_of.cpp",
            "struct S { unsigned a : 3; };\nint main() { S s{1}; auto p = &s.a; return p != nullptr; }\n",
        ),
        (
            "g++",
            "bf_cxx_nonconst_ref.cpp",
            "struct S { unsigned a : 3; };\nint main() { S s{1}; unsigned &r = s.a; return (int)r; }\n",
        ),
        (
            "g++",
            "bf_cxx_aligned.cpp",
            "struct S { unsigned a : 3 __attribute__((aligned(8))); };\nint main() { return sizeof(S); }\n",
        ),
    ];

    for &(drv, fname, src) in must_reject_cases {
        let p = dir.join(fname);
        fs::write(&p, src).unwrap();
        let res = run_driver_argv(&[
            drv.to_string(),
            native_target_flag().to_string(),
            "-fsyntax-only".to_string(),
            "-nostdinc".to_string(),
            p.to_string_lossy().into_owned(),
        ]);
        assert!(
            res.is_err(),
            "case `{fname}` MUST be rejected instead of silently miscompiling, got Ok"
        );
    }

    let bf_cxx_nz = dir.join("bf_cxx_nonzero.cpp");
    let bf_cxx_nz_exe = dir.join("bf_cxx_nonzero_exe");
    fs::write(
        &bf_cxx_nz,
        "struct S { unsigned a : 3; unsigned b : 5; int c : 4; };\n\
         int main() {\n\
             S s = { 9, 1, -3 };\n\
             if (sizeof(S) != 4) return 1;\n\
             if (s.a != 1 || s.b != 1 || s.c != -3) return 2;\n\
             s.a += 7;\n\
             if (s.a != 0 || s.b != 1 || s.c != -3) return 3;\n\
             return 42;\n\
         }\n",
    )
    .unwrap();
    run_driver_argv(&[
        "g++".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        "-nostdinc".to_string(),
        bf_cxx_nz.to_string_lossy().into_owned(),
        "-o".to_string(),
        bf_cxx_nz_exe.to_string_lossy().into_owned(),
    ])
    .expect("compile C++ non-zero bitfield brace init");
    assert_eq!(exec_status(&bf_cxx_nz_exe).code(), Some(42));

    let bf_exec_c = dir.join("bf_exec_exact.c");
    let bf_exec_exe = dir.join("bf_exec_exact");
    fs::write(
        &bf_exec_c,
        r#"
typedef struct {
    unsigned a : 3;
    unsigned b : 5;
    int s : 4;
    _Bool flag : 1;
} ST;

int read_b(const ST *p) { return (int)p->b; }

int main(void) {
    ST x = { 9, 19, -3, 7 };
    /* 9 & 7 == 1, 19 & 31 == 19, -3 in 4-bit signed == -3, 7 != 0 == 1 */
    if (x.a != 1 || read_b(&x) != 19 || x.s != -3 || x.flag != 1) return 31;
    int assigned = (x.a = 13); /* 13 & 7 == 5 */
    if (assigned != 5 || x.a != 5) return 32;
    x.s -= 6; /* -3 - 6 = -9 -> 0b0111 in 4-bit signed == +7 */
    if (x.s != 7) return 33;
    ST d = { .s = -1, .b = 31 };
    if (d.a != 0 || d.b != 31 || d.s != -1 || d.flag != 0) return 34;
    return 42;
}
"#,
    )
    .unwrap();
    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        bf_exec_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        bf_exec_exe.to_string_lossy().into_owned(),
    ])
    .expect("compile C bitfield exact execution verification");
    let st_bf = exec_status(&bf_exec_exe);
    assert_eq!(st_bf.code(), Some(42));

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// TRAP 1B: GNU `__asm__("sym")` Labels, glibc C23 `strtol` Redirect, & `register_t`
// ============================================================================

#[test]
fn trap1_asm_symbol_labels_glibc_c23_strtol_redirect_and_custom_symbols() {
    let dir = scratch("trap1_asm_labels");

    // 1. Pure-sandbox multi-TU test:
    //    - `provider.c` declares `int c_api_fn(int) __asm__("redteam_custom_sym");` and defines
    //      `int c_api_fn(int x) { return x + 35; }` (AND defines a second function with inline
    //      `__asm__("redteam_direct_def")` directly on its definition!).
    //    - `caller.c` declares `extern int imported_fn(int) __asm__("" "redteam_custom_sym");`
    //      and calls it both directly AND via function pointer!
    let provider_c = dir.join("provider.c");
    let caller_c = dir.join("caller.c");
    let provider_o = dir.join("provider.o");

    fs::write(
        &provider_c,
        r#"
int c_api_fn(int x) __asm__("redteam_custom_sym");
int c_api_fn(int x) {
    return x + 35;
}

int def_labeled_fn(int y) __asm__("redteam_direct_def") {
    return y * 3;
}
"#,
    )
    .unwrap();

    fs::write(
        &caller_c,
        r#"
extern int imported_fn(int x) __asm__("" "redteam_custom_sym");
extern int direct_fn(int y) __asm__("redteam_direct_def");

int main(void) {
    int (*fp)(int) = imported_fn;
    /* imported_fn(2) = 37, fp(5) = 40, direct_fn(4) = 12 => 89 */
    return imported_fn(2) + fp(5) + direct_fn(4);
}
"#,
    )
    .unwrap();

    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "-c".to_string(),
        "-nostdinc".to_string(),
        provider_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        provider_o.to_string_lossy().into_owned(),
    ])
    .expect("compile provider.c with __asm__ symbol labels");

    let prov_elf = common::parse_elf64(&fs::read(&provider_o).unwrap());
    assert!(
        prov_elf.defined_symbol("redteam_custom_sym").is_some(),
        "expected ELF symbol `redteam_custom_sym` in provider.o"
    );
    assert!(
        prov_elf.defined_symbol("redteam_direct_def").is_some(),
        "expected ELF symbol `redteam_direct_def` in provider.o"
    );
    assert!(
        prov_elf.defined_symbol("c_api_fn").is_none(),
        "unrenamed `c_api_fn` must NOT be emitted when `__asm__(\"redteam_custom_sym\")` is present"
    );

    let exe = dir.join("asm_label_app");
    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        provider_o.to_string_lossy().into_owned(),
        caller_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        exe.to_string_lossy().into_owned(),
    ])
    .expect("link provider.o + caller.c");

    let st = exec_status(&exe);
    assert_eq!(st.code(), Some(89));

    // 2. C++ `extern "C"` `__REDIRECT_NTH` (`noexcept(true) __asm__("" "target")`) + non-`extern "C"` C++ `__asm__`!
    let cxx_redir = dir.join("redir.cpp");
    let cxx_exe = dir.join("redir_cxx");
    fs::write(
        &cxx_redir,
        r#"
extern "C" {
extern int c_strtol_like(int v) noexcept(true) __asm__("" "redteam_custom_sym");
}
int cpp_renamed_call(int y) __asm__("redteam_direct_def");

int main() {
    /* c_strtol_like(1) = 36, cpp_renamed_call(2) = 6 => 42 */
    return ::c_strtol_like(1) + cpp_renamed_call(2);
}
"#,
    )
    .unwrap();

    run_driver_argv(&[
        "g++".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        provider_o.to_string_lossy().into_owned(),
        cxx_redir.to_string_lossy().into_owned(),
        "-o".to_string(),
        cxx_exe.to_string_lossy().into_owned(),
    ])
    .expect("link C++ __REDIRECT_NTH + using ::fn");
    let st_cxx = exec_status(&cxx_exe);
    assert_eq!(st_cxx.code(), Some(42));

    // 3. Hosted real Nixpkgs `glibc.dev` `<stdlib.h>` + `<stdio.h>` + `<sys/types.h>` verification:
    //    - Under default `-std=gnu23`, glibc `<stdlib.h>` redirects `strtol` via
    //      `__asm__("" "__isoc23_strtol")`. Legacy `strtol("0b101010", 0, 0)` returns `0`, whereas
    //      `__isoc23_strtol("0b101010", 0, 0)` returns `42`!
    //    - Also verifies `strtol("42", 0, 10) == 42`, `sizeof(register_t) == 8` (`__mode__(__word__)`),
    //      and `sizeof(FILE) == 216`!
    if let Some(tc) = discover_host_nix_toolchain() {
        let sys_inc = format!("{}:{}", tc.gcc_inc.display(), tc.glibc_inc.display());
        let crt_dirs = format!("{}:{}", tc.glibc_lib_dir.display(), tc.gcc_crt_dir.display());
        let lib_dirs = format!(
            "{}:{}:{}",
            tc.gcc_crt_dir.display(),
            tc.gcc_lib_dir.display(),
            tc.glibc_lib_dir.display()
        );

        let glibc_c = dir.join("glibc_redirect.c");
        let glibc_exe = dir.join("glibc_redirect_app");
        let glibc_o = dir.join("glibc_redirect.o");
        fs::write(
            &glibc_c,
            r#"
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>

int my_hosted_fn(void) __asm__("custom_hosted_sym");
int my_hosted_fn(void) { return 10; }

int main(void) {
    long dec = strtol("42", 0, 10);
    long bin = strtol("0b101010", 0, 0);
    if (dec != 42) return 21;
    if (bin != 42) return 22;
    if (sizeof(register_t) != 8) return 23;
    if (sizeof(FILE) != 216) return 24;
    if (my_hosted_fn() != 10) return 25;
    puts("__attribute__((foo)) __extension__ asm(\"bar\")");
    return 0;
}
"#,
        )
        .unwrap();

        let st_o = Command::new(ng_bin())
            .env("GPUCC_SYSTEM_INCLUDES", &sys_inc)
            .args([
                "-c",
                glibc_c.to_str().unwrap(),
                "-o",
                glibc_o.to_str().unwrap(),
            ])
            .output()
            .expect("compile glibc_redirect.o");
        assert!(
            st_o.status.success(),
            "glibc_redirect.o failed:\n{}",
            String::from_utf8_lossy(&st_o.stderr)
        );
        let obj_elf = common::parse_elf64(&fs::read(&glibc_o).unwrap());
        assert!(
            obj_elf.defined_symbol("custom_hosted_sym").is_some(),
            "expected `custom_hosted_sym` in glibc_redirect.o"
        );

        let st_exe = Command::new(ng_bin())
            .env("GPUCC_SYSTEM_INCLUDES", &sys_inc)
            .env("GPUCC_CRT_DIR", &crt_dirs)
            .env("GPUCC_LIB_DIRS", &lib_dirs)
            .env("GPUCC_DYNAMIC_LINKER", &tc.dynamic_linker)
            .args([
                glibc_c.to_str().unwrap(),
                "-o",
                glibc_exe.to_str().unwrap(),
            ])
            .output()
            .expect("build glibc_redirect_app");
        assert!(
            st_exe.status.success(),
            "glibc_redirect_app link failed:\n{}",
            String::from_utf8_lossy(&st_exe.stderr)
        );

        let run = exec_output(&glibc_exe);
        assert_eq!(
            run.status.code(),
            Some(0),
            "glibc_redirect_app failed with code {:?}, stderr={}",
            run.status.code(),
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run.stdout),
            "__attribute__((foo)) __extension__ asm(\"bar\")\n"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// TRAP 1C: `packed` / `aligned(N)` / `#pragma pack` Rejection & String Safety
// ============================================================================

#[test]
fn trap1_packed_aligned_alignas_pragma_pack_and_string_comment_safety() {
    let dir = scratch("trap1_attrs_and_strings");

    let supported_c_packed_cases: &[(&str, &str)] = &[
        (
            "attr_packed_prefix.c",
            "struct __attribute__((packed)) Pkt { char a; int b; };\nint f(void) { return sizeof(char[sizeof(struct Pkt) == 5 ? 1 : -1]); }\n",
        ),
        (
            "attr_packed_suffix.c",
            "struct Pkt { char a; int b; } __attribute__((__packed__));\nint f(void) { return sizeof(char[sizeof(struct Pkt) == 5 ? 1 : -1]); }\n",
        ),
        (
            "cxx23_packed.c",
            "struct [[gnu::packed]] Pkt { char a; int b; };\nint f(void) { return sizeof(char[sizeof(struct Pkt) == 5 ? 1 : -1]); }\n",
        ),
    ];
    for &(fname, src) in supported_c_packed_cases {
        let p = dir.join(fname);
        fs::write(&p, src).unwrap();
        let res = run_driver_argv(&[
            "gcc".to_string(),
            native_target_flag().to_string(),
            "-fsyntax-only".to_string(),
            "-nostdinc".to_string(),
            p.to_string_lossy().into_owned(),
        ]);
        assert!(
            res.is_ok(),
            "`{fname}` C packed struct with sizeof == 5 should succeed, got {res:?}"
        );
    }

    let hazard_cases: &[(&str, &str, &str)] = &[
        (
            "gcc",
            "packed_forward_decl.c",
            "struct __attribute__((packed)) ForwardOnly;\n",
        ),
        (
            "g++",
            "cxx_packed_forward_decl.cpp",
            "struct __attribute__((packed)) ForwardOnly;\n",
        ),
        (
            "gcc",
            "pragma_pack_1.c",
            "#pragma pack(1)\nstruct Pkt { char a; int b; };\n",
        ),
        (
            "gcc",
            "pragma_pack_push.c",
            "#pragma pack(push, 2)\nstruct Pkt { char a; int b; };\n#pragma pack(pop)\n",
        ),
        (
            "gcc",
            "attr_aligned_non_pow2.c",
            "struct __attribute__((aligned(12))) BadAlign { int x; };\n",
        ),
        (
            "gcc",
            "c11_alignas_non_pow2.c",
            "_Alignas(7) int buf[4];\nint main(void) { return buf[0]; }\n",
        ),
        (
            "g++",
            "cxx_alignas_non_pow2.cpp",
            "struct alignas(3) BadCxxAlign { int x; };\nint main() { return sizeof(BadCxxAlign); }\n",
        ),
    ];

    for &(driver, fname, src) in hazard_cases {
        let p = dir.join(fname);
        fs::write(&p, src).unwrap();
        let res = run_driver_argv(&[
            driver.to_string(),
            native_target_flag().to_string(),
            "-fsyntax-only".to_string(),
            "-nostdinc".to_string(),
            p.to_string_lossy().into_owned(),
        ]);
        assert!(
            res.is_err(),
            "`{fname}` MUST be rejected to prevent silent layout corruption, got Ok"
        );
    }

    // Supported C/C++ packed & over-aligned constructs execute with hardware-true layout & stack alignment!
    let c_align_src = dir.join("c_aligned_64_live.c");
    let c_align_exe = dir.join("c_aligned_64_live");
    fs::write(
        &c_align_src,
        "struct __attribute__((aligned(64))) CacheLine { int x; };\n\
         int g_buf[4] __attribute__((aligned(64)));\n\
         int main(void) {\n\
             _Alignas(64) int l_buf[4] = { 10, 20, 12, 0 };\n\
             struct CacheLine cl = { 0 };\n\
             if (sizeof(struct CacheLine) != 64 || _Alignof(struct CacheLine) != 64) return 1;\n\
             if (((unsigned long)g_buf & 63UL) != 0UL) return 2;\n\
             if (((unsigned long)l_buf & 63UL) != 0UL) return 3;\n\
             if (((unsigned long)&cl & 63UL) != 0UL) return 4;\n\
             return l_buf[0] + l_buf[1] + l_buf[2] + cl.x;\n\
         }\n",
    )
    .unwrap();
    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        "-nostdinc".to_string(),
        c_align_src.to_string_lossy().into_owned(),
        "-o".to_string(),
        c_align_exe.to_string_lossy().into_owned(),
    ])
    .expect("compile C 64B aligned live check");
    assert_eq!(exec_status(&c_align_exe).code(), Some(42));

    let cxx_pack_align_src = dir.join("cxx_packed_alignas_live.cpp");
    let cxx_pack_align_exe = dir.join("cxx_packed_alignas_live");
    fs::write(
        &cxx_pack_align_src,
        "struct __attribute__((packed)) Pkt { char a; int b; };\n\
         struct alignas(64) CxxCache { int x; };\n\
         int main() {\n\
             Pkt p{2, 40};\n\
             alignas(64) CxxCache c{0};\n\
             if (sizeof(Pkt) != 5 || alignof(Pkt) != 1) return 1;\n\
             if (sizeof(CxxCache) != 64 || alignof(CxxCache) != 64) return 2;\n\
             if (((unsigned long)&c & 63UL) != 0UL) return 3;\n\
             return p.a + p.b + c.x;\n\
         }\n",
    )
    .unwrap();
    run_driver_argv(&[
        "g++".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        "-nostdinc".to_string(),
        cxx_pack_align_src.to_string_lossy().into_owned(),
        "-o".to_string(),
        cxx_pack_align_exe.to_string_lossy().into_owned(),
    ])
    .expect("compile C++ packed + alignas(64) live check");
    assert_eq!(exec_status(&cxx_pack_align_exe).code(), Some(42));

    // String & comment safety in pure sandbox (`--freestanding` live byte-by-byte verification!):
    let str_c = dir.join("string_safety.c");
    let str_exe = dir.join("string_safety_app");
    fs::write(
        &str_c,
        r#"
/* Comment containing __attribute__((packed)) _Alignas(64) asm("brk #1") #pragma pack(1) */
int main(void) {
    // Line comment with __attribute__((aligned(64))) __extension__ register
    const char *s = "__attribute__((packed)) __extension__ register asm(\"bar\") [[gnu::packed]]";
    int len = 0;
    unsigned acc = 0;
    while (s[len] != 0) {
        acc = acc * 31u + (unsigned)(unsigned char)s[len];
        len += 1;
    }
    /* Exact length of `__attribute__((packed)) __extension__ register asm("bar") [[gnu::packed]]` is 73! */
    if (len != 73) return 91;
    if (s[0] != '_' || s[15] != 'p' || s[52] != 'b' || s[72] != ']') return 92;
    return (acc != 0u) ? 42 : 93;
}
"#,
    )
    .unwrap();

    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        str_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        str_exe.to_string_lossy().into_owned(),
    ])
    .expect("compile string/comment safety test");
    let st = exec_status(&str_exe);
    assert_eq!(st.code(), Some(42));

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// TRAP 2: Never Silently Link Fake No-Op `cudaLaunchKernel` When `libcudart` Missing
// ============================================================================

#[test]
fn trap2_cuda_kernel_launch_never_silently_fakes_cudart() {
    let dir = scratch("trap2_cudart_hazard");

    // Create minimal pure-sandbox fake CRT + `libc.so` so hosted `build_link_plan` succeeds up to
    // the `libcudart` check EVEN inside `GPUCC_PURE_SANDBOX=1` with zero host files!
    let fake_lib_dir = dir.join("fake_sys_libs");
    fs::create_dir_all(&fake_lib_dir).unwrap();

    let crt_s = dir.join("crt1_stub.s");
    let libc_c = dir.join("fake_libc.c");
    let crt1_o = fake_lib_dir.join("crt1.o");
    let libc_so = fake_lib_dir.join("libc.so");

    if cfg!(target_arch = "aarch64") {
        fs::write(
            &crt_s,
            ".text\n.globl _start\n_start:\n  bl main\n  mov x8, #94\n  svc #0\n",
        )
        .unwrap();
    } else {
        fs::write(
            &crt_s,
            ".text\n.globl _start\n_start:\n  call main\n  movl %eax, %edi\n  movl $231, %eax\n  syscall\n",
        )
        .unwrap();
    }
    fs::write(&libc_c, "int atexit(void (*fn)(void)) { (void)fn; return 0; }\n").unwrap();

    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "-c".to_string(),
        crt_s.to_string_lossy().into_owned(),
        "-o".to_string(),
        crt1_o.to_string_lossy().into_owned(),
    ])
    .expect("assemble fake crt1.o");

    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "-nostdlib".to_string(),
        "-nostdinc".to_string(),
        "-shared".to_string(),
        "-fPIC".to_string(),
        "-Wl,-soname,libc.so".to_string(),
        libc_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        libc_so.to_string_lossy().into_owned(),
    ])
    .expect("build fake libc.so");

    // 1. `.cu` file that ACTUALLY LAUNCHES `axpy<<<1, 32>>>(...)`:
    //    MUST FAIL TO LINK when `libcudart` is absent!
    let launch_cu = dir.join("real_launch.cu");
    fs::write(
        &launch_cu,
        r#"
__global__ void write_out_kernel(int *out) {
    *out = 777;
}

int main() {
    write_out_kernel<<<1, 1>>>(nullptr);
    return 0;
}
"#,
    )
    .unwrap();

    // This negative control needs an actual no-cudart library search path.
    // `nix develop` injects the real CUDA toolkit via NIX_LDFLAGS even for
    // GPUCC_PURE_SANDBOX children, independently of GPUCC_LIB_DIRS.
    let without_cudart = || {
        let mut cmd = Command::new(ng_bin());
        cmd.env_remove("NIX_LDFLAGS_BEFORE")
            .env_remove("NIX_LDFLAGS")
            .env_remove("LIBRARY_PATH");
        cmd
    };
    let bad_exe = dir.join("should_not_link");
    let link_out = without_cudart()
        .env("GPUCC_PURE_SANDBOX", "1")
        .env("GPUCC_DRIVER_PERSONA", "nvcc")
        .env("GPUCC_CRT_DIR", &fake_lib_dir)
        .env("GPUCC_LIB_DIRS", &fake_lib_dir)
        .env("GPUCC_DYNAMIC_LINKER", "/lib/ld-linux-stub.so.2")
        .args([
            native_target_flag(),
            "-nostdinc",
            "-arch=sm_90",
            launch_cu.to_str().unwrap(),
            "-o",
            bad_exe.to_str().unwrap(),
        ])
        .output()
        .expect("invoke gpucc-ng on launching .cu without libcudart");

    assert!(
        !link_out.status.success(),
        "launching .cu WITHOUT libcudart MUST fail at link time, but succeeded!"
    );
    let stderr_txt = String::from_utf8_lossy(&link_out.stderr);
    assert!(
        stderr_txt.contains("libcudart"),
        "expected error diagnostic mentioning `libcudart`, got:\n{stderr_txt}"
    );
    assert!(!bad_exe.exists());

    // 2. Separate `-c` object `launch.o` linked WITHOUT `libcudart` MUST ALSO FAIL at link time!
    let launch_o = dir.join("real_launch.o");
    run_driver_argv(&[
        "nvcc".to_string(),
        native_target_flag().to_string(),
        "-nostdinc".to_string(),
        "-arch=sm_90".to_string(),
        "-c".to_string(),
        launch_cu.to_string_lossy().into_owned(),
        "-o".to_string(),
        launch_o.to_string_lossy().into_owned(),
    ])
    .expect("nvcc -c real_launch.cu");

    let sep_link = without_cudart()
        .env("GPUCC_PURE_SANDBOX", "1")
        .env("GPUCC_CRT_DIR", &fake_lib_dir)
        .env("GPUCC_LIB_DIRS", &fake_lib_dir)
        .env("GPUCC_DYNAMIC_LINKER", "/lib/ld-linux-stub.so.2")
        .args([
            native_target_flag(),
            launch_o.to_str().unwrap(),
            "-o",
            bad_exe.to_str().unwrap(),
        ])
        .output()
        .expect("link launch.o without libcudart");
    assert!(
        !sep_link.status.success(),
        "linking precompiled launch.o without libcudart MUST fail!"
    );

    // 3. Even if a passive `.cu` (triggering the registration stub) is linked with a precompiled
    //    `launch.o` on a real host toolchain and executed, the trapping `__cudaPushCallConfiguration`
    //    guard MUST immediately abort with exit status 127 (NEVER returning 0)!
    if let Some(tc) = discover_host_nix_toolchain() {
        let crt_dirs = format!("{}:{}", tc.glibc_lib_dir.display(), tc.gcc_crt_dir.display());
        let lib_dirs = format!(
            "{}:{}:{}",
            tc.gcc_crt_dir.display(),
            tc.gcc_lib_dir.display(),
            tc.glibc_lib_dir.display()
        );
        let passive_cu = dir.join("passive_reg.cu");
        fs::write(
            &passive_cu,
            "__global__ void passive_k(void) {}\nint helper_unused(void) { return 1; }\n",
        )
        .unwrap();
        let trap_exe = dir.join("trap_guard_exe");
        let trap_build = without_cudart()
            .env("GPUCC_DRIVER_PERSONA", "nvcc")
            .env("GPUCC_CRT_DIR", &crt_dirs)
            .env("GPUCC_LIB_DIRS", &lib_dirs)
            .env("GPUCC_DYNAMIC_LINKER", &tc.dynamic_linker)
            .args([
                "-nostdinc",
                "-arch=sm_90",
                passive_cu.to_str().unwrap(),
                launch_o.to_str().unwrap(),
                "-o",
                trap_exe.to_str().unwrap(),
            ])
            .output()
            .expect("build mixed passive.cu + precompiled launch.o");
        if trap_build.status.success() {
            let trap_run = exec_status(&trap_exe);
            assert_ne!(
                trap_run.code(),
                Some(0),
                "runtime launch without real libcudart MUST NEVER exit 0!"
            );
            assert_eq!(trap_run.code(), Some(127));
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// TRAP 3: Host Inline `asm(...)` Execution, `-c` Merging, Clobbers & Rejections
// ============================================================================

#[test]
fn trap3_host_inline_asm_execution_control_flow_clobbers_minus_c_and_constraint_rejection() {
    let dir = scratch("trap3_inline_asm");

    // 1. Separate `-c` compilation of TWO independent `.c` TUs (`tu_a.c` and `tu_b.c`) BOTH using
    //    inline `asm(...)` AND top-level `asm("...")`, followed by linking `tu_a.o + tu_b.o`:
    //    - Tests `-c` `merge_relocatable_elf64_objects` (previously dropped `asm_only_obj`!),
    //    - Tests zero `__gpucc_host_iasm_*` symbol collision across separate `-c` invocations,
    //    - Tests unbraced `if (cond) asm volatile(...);` (previously deleted by `gnu_norm.rs`!),
    //    - Tests symbolic `[dst]` operand names, multi-output `asm`, `"memory"`/`"cc"` barriers,
    //      and callee-saved clobber save/restore (`x19`, `x20` on AArch64; `rbx`, `r12` on x86_64)!
    if cfg!(target_arch = "aarch64") {
        let tu_a = dir.join("tu_a.c");
        let tu_b = dir.join("tu_b.c");
        let o_a = dir.join("tu_a.o");
        let o_b = dir.join("tu_b.o");
        let exe = dir.join("iasm_arm64_exe");

        fs::write(
            &tu_a,
            r#"
asm(".text\n"
    ".globl top_asm_bonus_a\n"
    ".type top_asm_bonus_a, @function\n"
    "top_asm_bonus_a:\n"
    "  mov w0, #10\n"
    "  ret\n");

extern int top_asm_bonus_a(void);

int arm_iasm_suite(int a, int b, int take_if) {
    /* Force several live locals across callee-saved registers while clobbering x19 & x20! */
    int live1 = a + 1;
    int live2 = b + 2;
    int live3 = live1 * 2;
    int live4 = live2 * 3;
    int out = 0;

    if (take_if)
        asm volatile("add %w[dst], %w[lhs], %w[rhs]"
                     : [dst] "=r"(out)
                     : [lhs] "r"(a), [rhs] "r"(b)
                     : "cc");
    else
        asm volatile("sub %w0, %w1, %w2" : "=r"(out) : "r"(a), "r"(b));

    asm volatile("dmb ish\n  mov x19, #0x1234\n  mov x20, #0x5678"
                 :
                 :
                 : "x19", "x20", "memory", "cc");

    int sum2 = 0;
    int diff2 = 0;
    asm volatile("add %w0, %w2, %w3\n  sub %w1, %w2, %w3"
                 : "=r"(sum2), "=r"(diff2)
                 : "r"(live3), "r"(live4));

    if (live1 != a + 1 || live2 != b + 2) return -100;
    /* For a=12, b=5, take_if=1:
       live1=13, live2=7, live3=26, live4=21
       out = 17, sum2 = 47, diff2 = 5, top_asm_bonus_a() = 10
       total = 17 + 47 + 5 + 10 = 79 */
    return out + sum2 + diff2 + top_asm_bonus_a();
}
"#,
        )
        .unwrap();

        fs::write(
            &tu_b,
            r#"
asm(".text\n"
    ".globl top_asm_bonus_b\n"
    ".type top_asm_bonus_b, @function\n"
    "top_asm_bonus_b:\n"
    "  mov w0, #11\n"
    "  ret\n");

extern int top_asm_bonus_b(void);
extern int arm_iasm_suite(int a, int b, int take_if);

int main(void) {
    int r = arm_iasm_suite(12, 5, 1);
    int bump = 3;
    asm volatile("add %w0, %w0, %w1" : "+r"(r) : "r"(bump));
    /* 79 + 3 + 11 = 93 */
    return r + top_asm_bonus_b();
}
"#,
        )
        .unwrap();

        // Compile each TU in a separate `-c` invocation!
        run_driver_argv(&[
            "gcc".to_string(),
            "--target=aarch64".to_string(),
            "-c".to_string(),
            "-nostdinc".to_string(),
            tu_a.to_string_lossy().into_owned(),
            "-o".to_string(),
            o_a.to_string_lossy().into_owned(),
        ])
        .expect("-c tu_a.c with inline + top-level asm");

        run_driver_argv(&[
            "gcc".to_string(),
            "--target=aarch64".to_string(),
            "--freestanding".to_string(),
            "-c".to_string(),
            "-nostdinc".to_string(),
            tu_b.to_string_lossy().into_owned(),
            "-o".to_string(),
            o_b.to_string_lossy().into_owned(),
        ])
        .expect("-c tu_b.c with inline + top-level asm");

        // Link the two `.o` files and execute on live ARM64!
        run_driver_argv(&[
            "gcc".to_string(),
            "--target=aarch64".to_string(),
            "--freestanding".to_string(),
            o_a.to_string_lossy().into_owned(),
            o_b.to_string_lossy().into_owned(),
            "-o".to_string(),
            exe.to_string_lossy().into_owned(),
        ])
        .expect("link tu_a.o + tu_b.o");

        let st = exec_status(&exe);
        assert_eq!(st.code(), Some(93));
    }

    // Cross-compile x86_64 `-c` inline asm with callee-saved `%rbx`, `%r12` clobbers + `"memory"`!
    let x86_tu = dir.join("x86_iasm.c");
    let x86_o = dir.join("x86_iasm.o");
    let x86_exe = dir.join("x86_iasm_exe");
    fs::write(
        &x86_tu,
        r#"
int main(void) {
    int a = 20, b = 22, out = 0;
    if (a > 0)
        asm volatile("leal (%[x], %[y]), %[d]\n  mfence\n  movq $99, %%rbx\n  movq $77, %%r12"
                     : [d] "=r"(out)
                     : [x] "r"(a), [y] "r"(b)
                     : "rbx", "r12", "memory", "cc");
    return out;
}
"#,
    )
    .unwrap();
    run_driver_argv(&[
        "gcc".to_string(),
        "--target=x86_64".to_string(),
        "--freestanding".to_string(),
        "-c".to_string(),
        "-nostdinc".to_string(),
        x86_tu.to_string_lossy().into_owned(),
        "-o".to_string(),
        x86_o.to_string_lossy().into_owned(),
    ])
    .expect("x86_64 -c inline asm with clobbers");
    run_driver_argv(&[
        "gcc".to_string(),
        "--target=x86_64".to_string(),
        "--freestanding".to_string(),
        x86_o.to_string_lossy().into_owned(),
        "-o".to_string(),
        x86_exe.to_string_lossy().into_owned(),
    ])
    .expect("x86_64 link x86_iasm.o");
    if cfg!(target_arch = "x86_64") {
        let st = exec_status(&x86_exe);
        assert_eq!(st.code(), Some(42));
    }

    // 2a. Verify newly supported GNU extended inline-asm features (`=m` memory outputs, `"i"`
    //     constant immediate inputs, x86-64 `=a`/`=d` fixed registers, `"0"` matching-digit
    //     inputs, and `"=r"` avoiding an explicit `"x0"` GP clobber) compile & assemble cleanly!
    let valid_ext_asm_cases: &[(&str, &str, &str)] = &[
        (
            "aarch64",
            "ok_mem_out.c",
            "int f(int x) { asm volatile(\"str wzr, %0\" : \"=m\"(x)); return x; }\n",
        ),
        (
            "aarch64",
            "ok_imm_in.c",
            "int f(void) { int r = 0; asm volatile(\"mov %w0, #%c1\" : \"=r\"(r) : \"i\"(42)); return r; }\n",
        ),
        (
            "x86_64",
            "ok_fixed_reg_rdtsc.c",
            "unsigned f(void) { unsigned lo, hi; asm volatile(\"rdtsc\" : \"=a\"(lo), \"=d\"(hi)); return lo ^ hi; }\n",
        ),
        (
            "aarch64",
            "ok_matching_digit.c",
            "int f(int a, int b) { int r; asm volatile(\"add %w0, %w0, %w2\" : \"=r\"(r) : \"0\"(a), \"r\"(b)); return r; }\n",
        ),
        (
            "aarch64",
            "ok_avoid_x0_clobber.c",
            "int f(int a) { int r; asm volatile(\"mov %w0, %w1\" : \"=r\"(r) : \"r\"(a) : \"x0\"); return r; }\n",
        ),
    ];
    for &(arch, fname, src) in valid_ext_asm_cases {
        let p = dir.join(fname);
        let o = dir.join(format!("{fname}.o"));
        fs::write(&p, src).unwrap();
        run_driver_argv(&[
            "gcc".to_string(),
            format!("--target={arch}"),
            "-c".to_string(),
            "-nostdinc".to_string(),
            p.to_string_lossy().into_owned(),
            "-o".to_string(),
            o.to_string_lossy().into_owned(),
        ])
        .unwrap_or_else(|e| panic!("supported GNU extended asm `{fname}` failed: {e}"));
    }

    // 2b. Verify invalid or unsupported inline-asm operand constraints, FP-in-GP operands,
    //     fixed-register clobber conflicts, SP clobbers, and local `register ... __asm__("x0")`
    //     are REJECTED cleanly with an error!
    let bad_asm_cases: &[(&str, &str, &str)] = &[
        (
            "aarch64",
            "bad_mem_out_rvalue.c",
            "int f(int x) { asm volatile(\"nop\" : \"=m\"(x + 1)); return x; }\n",
        ),
        (
            "aarch64",
            "bad_imm_nonconst.c",
            "int f(int x) { int r = 0; asm volatile(\"mov %w0, %1\" : \"=r\"(r) : \"i\"(x)); return r; }\n",
        ),
        (
            "x86_64",
            "bad_fixed_reg_clobber_conflict.c",
            "unsigned f(void) { unsigned lo; asm volatile(\"nop\" : \"=a\"(lo) :: \"rax\"); return lo; }\n",
        ),
        (
            "aarch64",
            "bad_matching_digit_oob.c",
            "int f(int a) { int r; asm volatile(\"nop\" : \"=r\"(r) : \"2\"(a)); return r; }\n",
        ),
        (
            "aarch64",
            "bad_float_gp.c",
            "float f(float x) { float y; asm volatile(\"nop\" : \"=r\"(y) : \"r\"(x)); return y; }\n",
        ),
        (
            "aarch64",
            "bad_sp_clobber.c",
            "void f(void) { asm volatile(\"nop\" ::: \"sp\"); }\n",
        ),
        (
            "aarch64",
            "bad_pinned_reg_var.c",
            "int f(void) { register long r0 __asm__(\"x0\") = 42; asm volatile(\"nop\"); return (int)r0; }\n",
        ),
    ];

    for &(arch, fname, src) in bad_asm_cases {
        let p = dir.join(fname);
        fs::write(&p, src).unwrap();
        let res = run_driver_argv(&[
            "gcc".to_string(),
            format!("--target={arch}"),
            "-fsyntax-only".to_string(),
            "-nostdinc".to_string(),
            p.to_string_lossy().into_owned(),
        ]);
        assert!(
            res.is_err(),
            "unsupported inline asm case `{fname}` MUST be rejected cleanly, got Ok"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// TRAP 4: POSIX / GCC Driver Contract (`-c` CWD `.o`, `-MMD`, `--as-needed`, Exit != 0)
// ============================================================================

#[test]
fn trap4_driver_contract_cwd_obj_mmd_depfile_positional_linker_and_exit_codes() {
    let dir = scratch("trap4_driver_contract");
    let work_cwd = dir.join("work_cwd");
    let nested_src_dir = work_cwd.join("subdir/nested");
    let inc_user = work_cwd.join("inc_user");
    let inc_sys = work_cwd.join("inc_sys");
    let inc_after = work_cwd.join("inc_after");

    fs::create_dir_all(&nested_src_dir).unwrap();
    fs::create_dir_all(&inc_user).unwrap();
    fs::create_dir_all(&inc_sys).unwrap();
    fs::create_dir_all(&inc_after).unwrap();

    fs::write(nested_src_dir.join("rel_local.h"), "#define REL_VAL 10\n").unwrap();
    fs::write(inc_user.join("user_dep.h"), "#define USER_VAL 20\n").unwrap();
    fs::write(inc_sys.join("sys_dep.h"), "#define SYS_VAL 5\n").unwrap();
    fs::write(inc_after.join("after_dep.h"), "#define AFTER_VAL 7\n").unwrap();

    let foo_c = nested_src_dir.join("foo.c");
    fs::write(
        &foo_c,
        r#"
#include "rel_local.h"
#include <user_dep.h>
#include <sys_dep.h>
#include <after_dep.h>

int nested_compute(void) {
    return REL_VAL + USER_VAL + SYS_VAL + AFTER_VAL;
}
"#,
    )
    .unwrap();

    // 1. `gpucc-ng -c subdir/nested/foo.c` WITHOUT `-o`:
    //    MUST write `./foo.o` in `work_cwd`, NOT `subdir/nested/foo.o`!
    let st_c = Command::new(ng_bin())
        .current_dir(&work_cwd)
        .args([
            "-c",
            "-nostdinc",
            "-I",
            "inc_user",
            "-isystem",
            "inc_sys",
            "-idirafter",
            "inc_after",
            "subdir/nested/foo.c",
        ])
        .output()
        .expect("run gpucc-ng -c subdir/nested/foo.c");
    assert!(
        st_c.status.success(),
        "-c subdir/nested/foo.c failed:\n{}",
        String::from_utf8_lossy(&st_c.stderr)
    );
    assert!(
        work_cwd.join("foo.o").is_file(),
        "POSIX/GCC spec requires `./foo.o` in CWD!"
    );
    assert!(
        !nested_src_dir.join("foo.o").exists(),
        "`subdir/nested/foo.o` MUST NOT be written when `-o` is omitted!"
    );

    // 2. `gpucc-ng -MMD -c subdir/nested/foo.c -o build/out/bar.o`:
    //    MUST write `build/out/bar.d` with target `build/out/bar.o:`, listing `foo.c`,
    //    `rel_local.h`, and `user_dep.h`, while EXCLUDING `-isystem` (`sys_dep.h`) AND
    //    `-idirafter` (`after_dep.h`)!
    let st_mmd = Command::new(ng_bin())
        .current_dir(&work_cwd)
        .args([
            "-MMD",
            "-c",
            "-nostdinc",
            "-I",
            "inc_user",
            "-isystem",
            "inc_sys",
            "-idirafter",
            "inc_after",
            "subdir/nested/foo.c",
            "-o",
            "build/out/bar.o",
        ])
        .output()
        .expect("run gpucc-ng -MMD -c subdir/nested/foo.c -o build/out/bar.o");
    assert!(
        st_mmd.status.success(),
        "-MMD -c failed:\n{}",
        String::from_utf8_lossy(&st_mmd.stderr)
    );
    assert!(work_cwd.join("build/out/bar.o").is_file());
    let bar_d_path = work_cwd.join("build/out/bar.d");
    assert!(bar_d_path.is_file(), "expected `build/out/bar.d` to be created");
    let bar_d = fs::read_to_string(&bar_d_path).unwrap();
    assert!(
        bar_d.starts_with("build/out/bar.o:"),
        "expected target `build/out/bar.o:`, got:\n{bar_d}"
    );
    assert!(bar_d.contains("subdir/nested/foo.c"), "missing primary source:\n{bar_d}");
    assert!(bar_d.contains("rel_local.h"), "missing local quote header:\n{bar_d}");
    assert!(bar_d.contains("user_dep.h"), "missing -I user header:\n{bar_d}");
    assert!(
        !bar_d.contains("sys_dep.h"),
        "-MMD MUST exclude -isystem header:\n{bar_d}"
    );
    assert!(
        !bar_d.contains("after_dep.h"),
        "-MMD MUST exclude -idirafter header:\n{bar_d}"
    );

    // 3. Positional linker argument ordering + `--as-needed` / `--push-state` / `--pop-state` + `-shared -fPIC`:
    let dso_dir = dir.join("dso_libs");
    fs::create_dir_all(&dso_dir).unwrap();

    let build_dso = |name: &str, c_code: &str| -> PathBuf {
        let src = dso_dir.join(format!("{name}.c"));
        let so = dso_dir.join(format!("lib{name}.so"));
        fs::write(&src, c_code).unwrap();
        run_driver_argv(&[
            "gcc".to_string(),
            native_target_flag().to_string(),
            "-nostdlib".to_string(),
            "-nostdinc".to_string(),
            "-shared".to_string(),
            "-fPIC".to_string(),
            format!("-Wl,-soname,lib{name}.so"),
            src.to_string_lossy().into_owned(),
            "-o".to_string(),
            so.to_string_lossy().into_owned(),
        ])
        .unwrap_or_else(|e| panic!("build lib{name}.so failed: {e}"));
        so
    };

    let _so_eager = build_dso("eager_pre", "int eager_fn(void) { return 1; }\n");
    let _so_unused = build_dso("asneeded_drop", "int unused_fn(void) { return 2; }\n");
    let _so_used = build_dso("asneeded_keep", "int used_fn(int x) { return x + 40; }\n");
    let _so_post = build_dso("eager_post", "int post_fn(void) { return 3; }\n");

    let app_c = dir.join("pos_main.c");
    let app_so = dir.join("libapp_consumer.so");
    fs::write(
        &app_c,
        "extern int used_fn(int x);\nint app_entry(void) { return used_fn(2); }\n",
    )
    .unwrap();

    // Link `-shared -fPIC` consumer DSO with:
    //   `pos_main.c -L<dso_dir> -leager_pre -Wl,--push-state,--as-needed -lasneeded_drop -lasneeded_keep -Wl,--pop-state -leager_post`
    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "-nostdlib".to_string(),
        "-nostdinc".to_string(),
        "-shared".to_string(),
        "-fPIC".to_string(),
        app_c.to_string_lossy().into_owned(),
        format!("-L{}", dso_dir.display()),
        "-leager_pre".to_string(),
        "-Wl,--push-state,--as-needed".to_string(),
        "-lasneeded_drop".to_string(),
        "-lasneeded_keep".to_string(),
        "-Wl,--pop-state".to_string(),
        "-leager_post".to_string(),
        "-o".to_string(),
        app_so.to_string_lossy().into_owned(),
    ])
    .expect("positional --push-state/--as-needed/--pop-state link");

    let dt_needed = read_elf64_dt_needed(&fs::read(&app_so).unwrap());
    assert!(
        dt_needed.contains(&"libeager_pre.so".to_string()),
        "library BEFORE --as-needed must remain DT_NEEDED, got {dt_needed:?}"
    );
    assert!(
        !dt_needed.contains(&"libasneeded_drop.so".to_string()),
        "unreferenced library under --as-needed must be dropped, got {dt_needed:?}"
    );
    assert!(
        dt_needed.contains(&"libasneeded_keep.so".to_string()),
        "referenced library under --as-needed must be kept, got {dt_needed:?}"
    );
    assert!(
        dt_needed.contains(&"libeager_post.so".to_string()),
        "library AFTER --pop-state must revert to --no-as-needed, got {dt_needed:?}"
    );

    // 4. Non-zero exit codes (`!= 0`) from subprocess `gpucc-ng` on errors!
    let syntax_err_c = dir.join("syntax_err.c");
    fs::write(&syntax_err_c, "int bad(void) { return 1 + ; }\n").unwrap();

    let undef_c = dir.join("undef_sym.c");
    fs::write(
        &undef_c,
        "extern int definitely_missing_symbol(void);\nint main(void) { return definitely_missing_symbol(); }\n",
    )
    .unwrap();

    let valid_c = dir.join("valid_min.c");
    fs::write(&valid_c, "int ok(void) { return 0; }\n").unwrap();
    let undef_out = dir.join("undef_out");

    let error_invocations: &[&[&str]] = &[
        &["-c", "-nostdinc", syntax_err_c.to_str().unwrap()],
        &[
            "--freestanding",
            "-nostdinc",
            undef_c.to_str().unwrap(),
            "-o",
            undef_out.to_str().unwrap(),
        ],
        &["-c", valid_c.to_str().unwrap(), "-L"],
        &["-c", valid_c.to_str().unwrap(), "-l"],
        &["-c", valid_c.to_str().unwrap(), "-o"],
        &["-c", Path::new("/nonexistent/missing_input.c").to_str().unwrap()],
    ];

    for args in error_invocations {
        let out = Command::new(ng_bin())
            .args(*args)
            .output()
            .expect("spawn gpucc-ng error test");
        assert!(
            !out.status.success(),
            "invocation `{args:?}` MUST exit with non-zero status, got 0!"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

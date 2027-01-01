#[path = "../../gpucc-codegen/tests/common/mod.rs"]
mod common;

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use gpucc_ng::run_driver_argv;
use gpucc_ng::toolchain::{DriverEarlyOutcome, parse_driver_argv};

fn ng_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_gpucc-ng"))
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gpucc_ng_native_{}_{}", std::process::id(), name));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn exec_status(bin: &std::path::Path) -> std::process::ExitStatus {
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

/// Discover a native Nix store toolchain (`gcc` resource include + CRT dir, `gcc-lib/lib`,
/// `glibc/lib`, `glibc-dev/include`, and `ld-linux`) when running outside `GPUCC_PURE_SANDBOX`.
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

    // First try reading active Nixpkgs `gcc-wrapper` in `/nix/store/*-gcc-wrapper-*/nix-support`
    // so `orig-cc`, `orig-libc`, `orig-libc-dev`, and `cc-ldflags` come from a matched coherent set!
    if let Ok(entries) = fs::read_dir("/nix/store") {
        for ent in entries.flatten() {
            let ns = ent.file_name().to_string_lossy().into_owned();
            if !ns.contains("-gcc-wrapper-") || ns.ends_with(".drv") || ns.contains("musl") {
                continue;
            }
            let sup = ent.path().join("nix-support");
            let Ok(orig_cc) = fs::read_to_string(sup.join("orig-cc")) else {
                continue;
            };
            let Ok(orig_libc) = fs::read_to_string(sup.join("orig-libc")) else {
                continue;
            };
            let Ok(orig_libc_dev) = fs::read_to_string(sup.join("orig-libc-dev")) else {
                continue;
            };
            let Ok(dyn_ld) = fs::read_to_string(sup.join("dynamic-linker")) else {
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

            // Extract `-L/nix/store/...-gcc-...-lib/lib` from `cc-ldflags`.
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

// ============================================================================
// 1. Multi-Call Personas, Query Flags, & `expand-response-params`
// ============================================================================

#[test]
fn personas_query_flags_nvcc_cmake_identification_and_expand_response_params() {
    let dir = scratch("personas_queries");

    // 1. `nvcc` / `gpucc-nvcc` `--version`, `-V`, and `-v` (`__cmake_determine_cuda`) banners!
    for nvcc_name in ["nvcc", "gpucc-nvcc", "/usr/local/cuda/bin/nvcc"] {
        let res = parse_driver_argv(&[nvcc_name.to_string(), "--version".to_string()])
            .expect("parse nvcc --version");
        let Err(DriverEarlyOutcome::PrintStdout(banner)) = res else {
            panic!("expected PrintStdout for {nvcc_name} --version, got {res:?}");
        };
        assert!(
            banner.contains("nvcc: NVIDIA (R) Cuda compiler driver"),
            "missing CMake NVIDIA vendor ID in:\n{banner}"
        );
        assert!(banner.contains("V13.5.37"), "missing CUDA 13.5.37 version in:\n{banner}");
    }

    let res_v = parse_driver_argv(&[
        "nvcc".to_string(),
        "-v".to_string(),
        "__cmake_determine_cuda".to_string(),
    ])
    .expect("parse nvcc -v __cmake_determine_cuda");
    let Err(DriverEarlyOutcome::PrintStderr(preamble)) = res_v else {
        panic!("expected PrintStderr for nvcc -v __cmake_determine_cuda");
    };
    assert!(preamble.contains("#$ TOP="), "missing #$ TOP= in:\n{preamble}");
    assert!(
        preamble.contains("#$ NVVMIR_LIBRARY_DIR="),
        "missing #$ NVVMIR_LIBRARY_DIR= in:\n{preamble}"
    );
    assert!(preamble.contains("#$ LIBRARIES="));

    // 2. Host C/C++ personas (`gcc`, `g++`, `cc`, `c++`, `clang`, `clang++`):
    //    `-dumpmachine`, `-dumpversion`, `-dumpfullversion`, `-v`, `--version`, `-print-*`.
    let Err(DriverEarlyOutcome::PrintStdout(m_arm)) = parse_driver_argv(&[
        "gcc".to_string(),
        "--target=aarch64".to_string(),
        "-dumpmachine".to_string(),
    ])
    .unwrap()
    else {
        panic!("expected -dumpmachine stdout");
    };
    assert_eq!(m_arm.trim(), "aarch64-unknown-linux-gnu");

    let Err(DriverEarlyOutcome::PrintStdout(m_x86)) = parse_driver_argv(&[
        "g++".to_string(),
        "--target=x86_64".to_string(),
        "-dumpmachine".to_string(),
    ])
    .unwrap()
    else {
        panic!("expected x86_64 -dumpmachine stdout");
    };
    assert_eq!(m_x86.trim(), "x86_64-unknown-linux-gnu");

    for flag in ["-dumpversion", "-dumpfullversion"] {
        let Err(DriverEarlyOutcome::PrintStdout(ver)) =
            parse_driver_argv(&["cc".to_string(), flag.to_string()]).unwrap()
        else {
            panic!("expected {flag} stdout");
        };
        assert_eq!(ver.trim(), "13.3.0");
    }

    let Err(DriverEarlyOutcome::PrintStderr(gcc_v)) =
        parse_driver_argv(&["gcc".to_string(), "-v".to_string()]).unwrap()
    else {
        panic!("expected gcc -v stderr");
    };
    assert!(gcc_v.contains("Target:"));
    assert!(gcc_v.contains("Thread model: posix"));

    let Err(DriverEarlyOutcome::PrintStdout(clang_ver)) =
        parse_driver_argv(&["clang++".to_string(), "--version".to_string()]).unwrap()
    else {
        panic!("expected clang++ --version stdout");
    };
    assert!(clang_ver.contains("clang version"));

    // `-print-file-name=` with `-B` directory resolves exact path!
    let fake_crt = dir.join("crtbeginS.o");
    fs::write(&fake_crt, b"stub").unwrap();
    let Err(DriverEarlyOutcome::PrintStdout(pfn)) = parse_driver_argv(&[
        "gcc".to_string(),
        format!("-B{}", dir.display()),
        "-print-file-name=crtbeginS.o".to_string(),
    ])
    .unwrap()
    else {
        panic!("expected -print-file-name stdout");
    };
    assert_eq!(PathBuf::from(pfn.trim()), fake_crt);

    // 3. `expand-response-params` NUL-delimited `@response` mode!
    let rsp_path = dir.join("nested.rsp");
    fs::write(&rsp_path, "-DMSG=\"hello world\" -I'/dir/with space'\n").unwrap();
    let Err(DriverEarlyOutcome::ExpandResponseParams(toks)) = parse_driver_argv(&[
        "/nix/store/xxx/bin/expand-response-params".to_string(),
        "-O2".to_string(),
        format!("@{}", rsp_path.display()),
        "-c".to_string(),
    ])
    .unwrap()
    else {
        panic!("expected ExpandResponseParams");
    };
    assert_eq!(
        toks,
        vec![
            "-O2".to_string(),
            "-DMSG=hello world".to_string(),
            "-I/dir/with space".to_string(),
            "-c".to_string()
        ]
    );

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 2. Preprocessor (`-E`, `-fsyntax-only`, `-MD` vs `-MMD`, Shared `HeaderCache`,
//    Target `char` Signedness, & `gcc` vs `g++` Dialect Dispatch)
// ============================================================================

#[test]
fn in_process_preproc_depfiles_syntax_only_char_signedness_and_persona_dispatch() {
    let dir = scratch("preproc_and_dialects");
    let inc_user = dir.join("inc_user");
    let inc_sys = dir.join("inc_sys");
    let inc_quote = dir.join("inc_quote");
    fs::create_dir_all(&inc_user).unwrap();
    fs::create_dir_all(&inc_sys).unwrap();
    fs::create_dir_all(&inc_quote).unwrap();

    let pre_hdr = dir.join("forced_pre.h");
    let quote_hdr = inc_quote.join("local_cfg.h");
    let user_hdr = inc_user.join("user_math.h");
    let sys_hdr = inc_sys.join("sys_magic.h");

    fs::write(&pre_hdr, "#define FORCED_BIAS 10\n").unwrap();
    fs::write(&quote_hdr, "#pragma once\n#define QUOTE_SCALE 3\n").unwrap();
    fs::write(
        &sys_hdr,
        "#ifndef SYS_MAGIC_H\n#define SYS_MAGIC_H\n#define SYS_ADD 5\n#endif\n",
    )
    .unwrap();
    fs::write(
        &user_hdr,
        "#ifndef USER_MATH_H\n#define USER_MATH_H\n#include <sys_magic.h>\n#include \"local_cfg.h\"\nint compute_val(int x);\n#endif\n",
    )
    .unwrap();

    let tu1 = dir.join("tu1.c");
    let tu2 = dir.join("tu2.c");
    fs::write(
        &tu1,
        r#"
#include <user_math.h>
int compute_val(int x) {
    return x * QUOTE_SCALE + SYS_ADD + FORCED_BIAS + CLI_EXTRA;
}
"#,
    )
    .unwrap();
    fs::write(
        &tu2,
        r#"
#include <user_math.h>
int main(void) {
    char neg = (char)-1;
    int unsigned_probe = (neg > 0) ? 100 : 0;
    return compute_val(4) + unsigned_probe;
}
"#,
    )
    .unwrap();

    // 1. `-E -o pre.i`: preprocess-only writes expanded source!
    let pre_out = dir.join("pre.i");
    run_driver_argv(&[
        "gcc".to_string(),
        "-E".to_string(),
        "-nostdinc".to_string(),
        "-include".to_string(),
        pre_hdr.to_string_lossy().into_owned(),
        "-iquote".to_string(),
        inc_quote.to_string_lossy().into_owned(),
        "-I".to_string(),
        inc_user.to_string_lossy().into_owned(),
        "-isystem".to_string(),
        inc_sys.to_string_lossy().into_owned(),
        "-DCLI_EXTRA=7".to_string(),
        tu1.to_string_lossy().into_owned(),
        "-o".to_string(),
        pre_out.to_string_lossy().into_owned(),
    ])
    .expect("-E preprocess succeeded");
    let pre_txt = fs::read_to_string(&pre_out).unwrap();
    assert!(
        pre_txt.contains("x * 3 + 5 + 10 + 7"),
        "unexpected -E output:\n{pre_txt}"
    );

    // 2. `-MMD` vs `-MD`: `-MMD` includes `user_math.h`, `local_cfg.h`, `forced_pre.h` and OMITS
    //    `-isystem` `sys_magic.h`, while `-MD` INCLUDES `sys_magic.h`!
    let d_mmd = dir.join("tu1_mmd.d");
    let d_md = dir.join("tu1_md.d");
    let o_tu1 = dir.join("tu1.o");
    for (flag, dpath) in [("-MMD", &d_mmd), ("-MD", &d_md)] {
        run_driver_argv(&[
            "gcc".to_string(),
            "-c".to_string(),
            "-nostdinc".to_string(),
            flag.to_string(),
            "-MF".to_string(),
            dpath.to_string_lossy().into_owned(),
            "-include".to_string(),
            pre_hdr.to_string_lossy().into_owned(),
            "-iquote".to_string(),
            inc_quote.to_string_lossy().into_owned(),
            "-I".to_string(),
            inc_user.to_string_lossy().into_owned(),
            "-isystem".to_string(),
            inc_sys.to_string_lossy().into_owned(),
            "-DCLI_EXTRA=7".to_string(),
            tu1.to_string_lossy().into_owned(),
            "-o".to_string(),
            o_tu1.to_string_lossy().into_owned(),
        ])
        .expect("compile with depfile");
    }
    let mmd_str = fs::read_to_string(&d_mmd).unwrap();
    let md_str = fs::read_to_string(&d_md).unwrap();
    assert!(mmd_str.contains("user_math.h"), "MMD:\n{mmd_str}");
    assert!(mmd_str.contains("local_cfg.h"), "MMD:\n{mmd_str}");
    assert!(
        !mmd_str.contains("sys_magic.h"),
        "-MMD must exclude -isystem header:\n{mmd_str}"
    );
    assert!(
        md_str.contains("sys_magic.h"),
        "-MD must include -isystem header:\n{md_str}"
    );

    // 3. `-fsyntax-only`: succeeds without writing `.o`, and rejects invalid syntax!
    let bad_c = dir.join("bad.c");
    fs::write(&bad_c, "int broken(int a) { return a + ; }\n").unwrap();
    assert!(
        run_driver_argv(&[
            "gcc".to_string(),
            "-fsyntax-only".to_string(),
            "-nostdinc".to_string(),
            bad_c.to_string_lossy().into_owned(),
        ])
        .is_err(),
        "-fsyntax-only must reject malformed C"
    );

    let syntax_ok_c = dir.join("syntax_ok.c");
    let phantom_out = dir.join("should_not_exist.o");
    fs::write(&syntax_ok_c, "int ok_fn(int x) { return x + 1; }\n").unwrap();
    run_driver_argv(&[
        "gcc".to_string(),
        "-fsyntax-only".to_string(),
        "-nostdinc".to_string(),
        syntax_ok_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        phantom_out.to_string_lossy().into_owned(),
    ])
    .expect("-fsyntax-only on valid C");
    assert!(!phantom_out.exists(), "-fsyntax-only must not write output files");

    // 4. Target-accurate `char` signedness (`compile_pipeline_for_target`):
    //    On `--target=aarch64`, `(char)-1` is `255 > 0` (`unsigned_probe == 100`), so
    //    `compute_val(4) + 100 == (4*3 + 5 + 10 + 7) + 100 == 34 + 100 == 134`!
    let arm_bin = dir.join("char_arm64");
    run_driver_argv(&[
        "gpucc-ng".to_string(),
        "--target=aarch64".to_string(),
        "--freestanding".to_string(),
        "-include".to_string(),
        pre_hdr.to_string_lossy().into_owned(),
        "-iquote".to_string(),
        inc_quote.to_string_lossy().into_owned(),
        "-I".to_string(),
        inc_user.to_string_lossy().into_owned(),
        "-isystem".to_string(),
        inc_sys.to_string_lossy().into_owned(),
        "-DCLI_EXTRA=7".to_string(),
        tu1.to_string_lossy().into_owned(),
        tu2.to_string_lossy().into_owned(),
        "-o".to_string(),
        arm_bin.to_string_lossy().into_owned(),
    ])
    .expect("build aarch64 multi-TU with shared HeaderCache");

    if cfg!(target_arch = "aarch64") {
        let st = exec_status(&arm_bin);
        assert_eq!(
            st.code(),
            Some(134),
            "AAPCS64 plain `char` must be unsigned ((char)-1 == 255 > 0)!"
        );
    }

    // 5. `g++` persona on `.c` file treats `.c` as C++ (mangling `int cxx_probe(int)` as `_Z9cxx_probei`),
    //    whereas `g++ -x c` or `gcc` keeps C linkage (`cxx_probe`)!
    let c_or_cxx = dir.join("dual.c");
    fs::write(&c_or_cxx, "int cxx_probe(int v) { return v * 2; }\n").unwrap();
    let o_as_gxx = dir.join("dual_gxx.o");
    let o_as_gcc = dir.join("dual_gcc.o");
    let o_as_gxx_xc = dir.join("dual_gxx_xc.o");

    run_driver_argv(&[
        "g++".to_string(),
        "-c".to_string(),
        "-nostdinc".to_string(),
        c_or_cxx.to_string_lossy().into_owned(),
        "-o".to_string(),
        o_as_gxx.to_string_lossy().into_owned(),
    ])
    .expect("g++ dual.c");
    run_driver_argv(&[
        "gcc".to_string(),
        "-c".to_string(),
        "-nostdinc".to_string(),
        c_or_cxx.to_string_lossy().into_owned(),
        "-o".to_string(),
        o_as_gcc.to_string_lossy().into_owned(),
    ])
    .expect("gcc dual.c");
    run_driver_argv(&[
        "g++".to_string(),
        "-c".to_string(),
        "-nostdinc".to_string(),
        "-x".to_string(),
        "c".to_string(),
        c_or_cxx.to_string_lossy().into_owned(),
        "-o".to_string(),
        o_as_gxx_xc.to_string_lossy().into_owned(),
    ])
    .expect("g++ -x c dual.c");

    let elf_gxx = common::parse_elf64(&fs::read(&o_as_gxx).unwrap());
    let elf_gcc = common::parse_elf64(&fs::read(&o_as_gcc).unwrap());
    let elf_gxx_xc = common::parse_elf64(&fs::read(&o_as_gxx_xc).unwrap());
    assert!(
        elf_gxx.defined_symbol("_Z9cxx_probei").is_some(),
        "g++ foo.c must compile as C++ with Itanium mangling"
    );
    assert!(
        elf_gcc.defined_symbol("cxx_probe").is_some(),
        "gcc foo.c must compile as C with unmangled symbol"
    );
    assert!(
        elf_gxx_xc.defined_symbol("cxx_probe").is_some(),
        "g++ -x c foo.c must compile as C with unmangled symbol"
    );

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 3. Pure-Sandbox Assembler (`.s` / `.S`), Inline `asm(...)`, Top-Level `asm("...")`,
//    `-shared` `--version-script` DSO, and Mixed Zero-`.o` `SealedMemfd` Linking!
// ============================================================================

#[test]
fn pure_sandbox_mixed_c_cpp_asm_inline_asm_and_shared_dso_version_script() {
    let dir = scratch("pure_asm_dso");

    // A. Build a `-shared` DSO (`libplug.so`) with `--version-script` and `-soname` for BOTH
    //    `aarch64` and `x86_64` using `-nostdlib` (100% pure-sandbox compatible, zero host CRT!).
    let plug_c = dir.join("plug.c");
    let ver_map = dir.join("plug.map");
    fs::write(
        &plug_c,
        r#"
int internal_secret_helper(int x) {
    return x + 7;
}

int plug_exported_calc(int x) {
    return internal_secret_helper(x) * 2;
}
"#,
    )
    .unwrap();
    fs::write(
        &ver_map,
        "PLUG_1.0 {\n  global:\n    plug_exported_calc;\n  local:\n    *;\n};\n",
    )
    .unwrap();

    for (arch, expected_em) in [("aarch64", common::EM_AARCH64), ("x86_64", common::EM_X86_64)] {
        let so_out = dir.join(format!("libplug_{arch}.so"));
        run_driver_argv(&[
            "gcc".to_string(),
            format!("--target={arch}"),
            "-nostdlib".to_string(),
            "-nostdinc".to_string(),
            "-shared".to_string(),
            format!("-Wl,-soname,libplug_{arch}.so.1"),
            format!("-Wl,--version-script={}", ver_map.display()),
            "-Wl,-z,now".to_string(),
            plug_c.to_string_lossy().into_owned(),
            "-o".to_string(),
            so_out.to_string_lossy().into_owned(),
        ])
        .expect("build -shared DSO with --version-script via gpucc-ng");

        let so_bytes = fs::read(&so_out).unwrap();
        let elf = common::parse_elf64(&so_bytes);
        assert_eq!(elf.e_type, 3 /* ET_DYN */);
        assert_eq!(elf.e_machine, expected_em);
        assert!(elf.has_section(".gnu.hash"));
        assert!(elf.has_section(".gnu.version_d"));
    }

    // B. Mixed `.c` (with BOTH top-level `asm("...")` AND function-level inline `asm(...)`) +
    //    preprocessed `.S` (`#ifdef` + `#define`) + raw `.s` + C++17 `extern "C"` `.cpp` in ONE
    //    zero-`.o` `SealedMemfd` invocation on BOTH `aarch64` and `x86_64`!
    let arm_preproc_s = dir.join("fast_op_arm.S");
    let arm_s = dir.join("raw_op_arm.s");
    let arm_c = dir.join("driver_arm.c");
    let common_cpp = dir.join("bridge.cpp");

    fs::write(
        &common_cpp,
        r#"
template <int K>
constexpr int scale_const(int v) { return v * K; }

extern "C" int cpp_scale3(int v) {
    return scale_const<3>(v);
}
"#,
    )
    .unwrap();

    fs::write(
        &arm_preproc_s,
        r#"
#ifndef ASM_MAGIC_STEP
#define ASM_MAGIC_STEP 11
#endif
.text
.globl asm_preproc_step
.type asm_preproc_step, @function
asm_preproc_step:
  add w0, w0, #ASM_MAGIC_STEP
  ret
"#,
    )
    .unwrap();

    fs::write(
        &arm_s,
        r#"
.text
.globl asm_raw_double
.type asm_raw_double, @function
asm_raw_double:
  lsl w0, w0, #1
  ret
"#,
    )
    .unwrap();

    fs::write(
        &arm_c,
        r#"
asm(".text\n"
    ".globl top_level_asm_five\n"
    ".type top_level_asm_five, @function\n"
    "top_level_asm_five:\n"
    "  mov w0, #5\n"
    "  ret\n");

extern int asm_preproc_step(int x);
extern int asm_raw_double(int x);
extern int top_level_asm_five(void);
extern int cpp_scale3(int x);

int inline_add_pair(int a, int b) {
    int res = 0;
    asm volatile("add %w0, %w1, %w2" : "=r"(res) : "r"(a), "r"(b));
    return res;
}

int main(void) {
    int a = asm_preproc_step(4);     /* 4 + 15 (via -DASM_MAGIC_STEP=15) = 19 */
    int b = asm_raw_double(3);       /* 3 * 2 = 6 */
    int c = top_level_asm_five();    /* 5 */
    int d = cpp_scale3(2);           /* 6 */
    int e = inline_add_pair(a, b);   /* 19 + 6 = 25 */
    return e + c + d;                /* 25 + 5 + 6 = 36 */
}
"#,
    )
    .unwrap();

    let arm_mixed_exe = dir.join("mixed_arm64");
    let rep_arm = run_driver_argv(&[
        "gpucc-ng".to_string(),
        "--target=aarch64".to_string(),
        "--freestanding".to_string(),
        "-DASM_MAGIC_STEP=15".to_string(),
        arm_preproc_s.to_string_lossy().into_owned(),
        arm_s.to_string_lossy().into_owned(),
        common_cpp.to_string_lossy().into_owned(),
        arm_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        arm_mixed_exe.to_string_lossy().into_owned(),
    ])
    .expect("mixed .S + .s + .cpp + .c + inline asm aarch64 build")
    .expect("build report");

    // 4 source TUs (with inline + top-level asm fused directly into `arm_c.o`) = 4 SealedMemfds, ZERO disk .o files!
    assert_eq!(rep_arm.compiled_source_tus, 4);
    assert_eq!(rep_arm.sealed_memfd_objects, 4);
    let disk_objs: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("o"))
        .collect();
    assert!(disk_objs.is_empty(), "expected zero disk .o files, found {disk_objs:?}");

    if cfg!(target_arch = "aarch64") {
        let st = exec_status(&arm_mixed_exe);
        assert_eq!(st.code(), Some(36));
    }

    // Also verify x86_64 `.S` + inline `asm` + top-level `asm` cross-compilation!
    let x86_preproc_s = dir.join("fast_op_x86.S");
    let x86_c = dir.join("driver_x86.c");
    fs::write(
        &x86_preproc_s,
        r#"
#define X86_STEP 9
.text
.globl x86_preproc_step
.type x86_preproc_step, @function
x86_preproc_step:
  leal X86_STEP(%rdi), %eax
  ret
"#,
    )
    .unwrap();
    fs::write(
        &x86_c,
        r#"
asm(".text\n.globl x86_top_seven\n.type x86_top_seven, @function\nx86_top_seven:\n  movl $7, %eax\n  ret\n");
extern int x86_preproc_step(int x);
extern int x86_top_seven(void);

int main(void) {
    int r = 0;
    int x = x86_preproc_step(5);
    int y = x86_top_seven();
    asm volatile("addl %2, %0" : "+r"(x) : "r"(x), "r"(y));
    r = x;
    return r;
}
"#,
    )
    .unwrap();
    let x86_mixed_exe = dir.join("mixed_x86_64");
    run_driver_argv(&[
        "gpucc-ng".to_string(),
        "--target=x86_64".to_string(),
        "--freestanding".to_string(),
        x86_preproc_s.to_string_lossy().into_owned(),
        x86_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        x86_mixed_exe.to_string_lossy().into_owned(),
    ])
    .expect("mixed x86_64 .S + inline asm build");
    let x86_elf = common::parse_elf64(&fs::read(&x86_mixed_exe).unwrap());
    assert_eq!(x86_elf.e_machine, common::EM_X86_64);

    if cfg!(target_arch = "x86_64") {
        let st = exec_status(&x86_mixed_exe);
        assert_eq!(st.code(), Some(21));
    }

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 4. Hosted Dynamic Linking with Real Nixpkgs `glibc.dev` `<stdint.h>` & `<stdio.h>`,
//    `-shared` DSO (`--version-script`), `.S` Assembly, C++17, and Single-Source `.cu`!
// ============================================================================

#[test]
fn hosted_glibc_stdio_stdint_shared_dso_asm_cxx17_and_cuda_live_execution() {
    let Some(tc) = discover_host_nix_toolchain() else {
        common::skip_note(
            "hosted_glibc_stdio_stdint_shared_dso_asm_cxx17_and_cuda_live_execution",
            "pure sandbox or no host Nix glibc/gcc CRT discovered",
        );
        return;
    };

    let dir = scratch("hosted_glibc_e2e");
    let sys_inc = format!("{}:{}", tc.gcc_inc.display(), tc.glibc_inc.display());
    let crt_dirs = format!("{}:{}", tc.glibc_lib_dir.display(), tc.gcc_crt_dir.display());
    let lib_dirs = format!(
        "{}:{}:{}",
        tc.gcc_crt_dir.display(),
        tc.gcc_lib_dir.display(),
        tc.glibc_lib_dir.display()
    );

    // 1. Build `-shared` `libmath_plug.so` (using real `#include <stdint.h>`!) with `--version-script`!
    let plug_h = dir.join("math_plug.h");
    let plug_c = dir.join("math_plug.c");
    let plug_ver = dir.join("math_plug.map");
    let plug_so = dir.join("libmath_plug.so");

    fs::write(
        &plug_h,
        r#"
#ifndef MATH_PLUG_H
#define MATH_PLUG_H
#include <stdint.h>
int64_t plug_affine(int64_t x, int32_t scale);
#endif
"#,
    )
    .unwrap();
    fs::write(
        &plug_c,
        r#"
#include "math_plug.h"

int64_t hidden_plug_bias(void) {
    return INT64_C(12);
}

int64_t plug_affine(int64_t x, int32_t scale) {
    return x * (int64_t)scale + hidden_plug_bias();
}
"#,
    )
    .unwrap();
    fs::write(
        &plug_ver,
        "MATH_PLUG_1.0 {\n  global:\n    plug_affine;\n  local:\n    *;\n};\n",
    )
    .unwrap();

    let st_so = Command::new(ng_bin())
        .env("GPUCC_SYSTEM_INCLUDES", &sys_inc)
        .env("GPUCC_CRT_DIR", &crt_dirs)
        .env("GPUCC_LIB_DIRS", &lib_dirs)
        .env("GPUCC_DYNAMIC_LINKER", &tc.dynamic_linker)
        .args([
            "-std=c11",
            "-shared",
            "-fPIC",
            "-Wl,-soname,libmath_plug.so",
            &format!("-Wl,--version-script={}", plug_ver.display()),
            plug_c.to_str().unwrap(),
            "-o",
            plug_so.to_str().unwrap(),
        ])
        .output()
        .expect("spawn gpucc-ng -shared");
    assert!(
        st_so.status.success(),
        "gpucc-ng -shared failed:\n{}",
        String::from_utf8_lossy(&st_so.stderr)
    );

    // 2. Build hosted dynamic executable AND `-pie` executable using:
    //    - `#include <stdint.h>` AND `#include <stdio.h>` (real `glibc.dev` headers!)
    //    - Hand-written `.S` assembly module (`asm_bonus.S`) assembled in-process by `gpucc-as`
    //    - `-L` + `-lmath_plug` + `-Wl,-rpath,...` linked in-process by `gpucc-ld`!
    let asm_s = dir.join("asm_bonus.S");
    if cfg!(target_arch = "aarch64") {
        fs::write(
            &asm_s,
            "#define BONUS_VAL 10\n.text\n.globl asm_bonus_add\n.type asm_bonus_add, @function\nasm_bonus_add:\n  add x0, x0, #BONUS_VAL\n  ret\n",
        )
        .unwrap();
    } else {
        fs::write(
            &asm_s,
            "#define BONUS_VAL 10\n.text\n.globl asm_bonus_add\n.type asm_bonus_add, @function\nasm_bonus_add:\n  leaq BONUS_VAL(%rdi), %rax\n  ret\n",
        )
        .unwrap();
    }

    let app_c = dir.join("app_main.c");
    fs::write(
        &app_c,
        r#"
#include <stdint.h>
#include <stdio.h>
#include "math_plug.h"

extern int64_t asm_bonus_add(int64_t v);

int main(void) {
    /* plug_affine(5, 4) = 5*4 + 12 = 32; asm_bonus_add(32) = 42 */
    int64_t p = plug_affine(5, 4);
    int64_t total = asm_bonus_add(p);
    printf("NATIVE_GLIBC_PRINTF total=%ld\n", (long)total);
    return (total == 42) ? 0 : 1;
}
"#,
    )
    .unwrap();

    for (mode_label, extra_flag) in [("dyn_exec", "-no-pie"), ("pie_exec", "-pie")] {
        let exe = dir.join(format!("app_{mode_label}"));
        let dep = dir.join(format!("app_{mode_label}.d"));
        let out = Command::new(ng_bin())
            .env("GPUCC_SYSTEM_INCLUDES", &sys_inc)
            .env("GPUCC_CRT_DIR", &crt_dirs)
            .env("GPUCC_LIB_DIRS", &lib_dirs)
            .env("GPUCC_DYNAMIC_LINKER", &tc.dynamic_linker)
            .args([
                "-std=c11",
                extra_flag,
                "-MD",
                "-MF",
                dep.to_str().unwrap(),
                app_c.to_str().unwrap(),
                asm_s.to_str().unwrap(),
                &format!("-L{}", dir.display()),
                "-lmath_plug",
                &format!("-Wl,-rpath,{}", dir.display()),
                "-o",
                exe.to_str().unwrap(),
            ])
            .output()
            .expect("spawn gpucc-ng hosted link");
        assert!(
            out.status.success(),
            "gpucc-ng hosted {mode_label} link failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let dep_txt = fs::read_to_string(&dep).unwrap();
        assert!(dep_txt.contains("stdio.h"), "depfile missing glibc stdio.h:\n{dep_txt}");
        assert!(dep_txt.contains("stdint.h"), "depfile missing glibc stdint.h:\n{dep_txt}");
        assert!(dep_txt.contains("math_plug.h"), "depfile missing math_plug.h:\n{dep_txt}");

        let run = Command::new(&exe).output().expect("execute hosted binary");
        assert_eq!(
            run.status.code(),
            Some(0),
            "{mode_label} execution failed: stderr={}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run.stdout),
            "NATIVE_GLIBC_PRINTF total=42\n"
        );
    }

    // 3. Hosted Single-Source `.cu` WITH NO `-lcudart` (verifying weak cudart fallback stub +
    //    `.nv_fatbin` + `.nvFatBinSegment` + host `printf` execution!).
    let cu_src = dir.join("hosted_fatbin.cu");
    let cu_exe = dir.join("hosted_fatbin_app");
    fs::write(
        &cu_src,
        r#"
extern "C" int puts(const char* s);

template <int TILE>
__global__ void saxpy_tile_kernel(const float* x, float* y, float a, int n) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        y[i] = y[i] + a * x[i] + static_cast<float>(TILE);
    }
}

template __global__ void saxpy_tile_kernel<64>(const float*, float*, float, int);

int main() {
    int rc = puts("HOSTED_CUDA_FATBIN_OK");
    return rc >= 0 ? 0 : 1;
}
"#,
    )
    .unwrap();

    let cu_build = Command::new(ng_bin())
        .env("GPUCC_SYSTEM_INCLUDES", &sys_inc)
        .env("GPUCC_CRT_DIR", &crt_dirs)
        .env("GPUCC_LIB_DIRS", &lib_dirs)
        .env("GPUCC_DYNAMIC_LINKER", &tc.dynamic_linker)
        .env("GPUCC_DRIVER_PERSONA", "nvcc")
        .args([
            "-std=c++17",
            "-arch=sm_90",
            cu_src.to_str().unwrap(),
            "-o",
            cu_exe.to_str().unwrap(),
        ])
        .output()
        .expect("build hosted single-source .cu");
    assert!(
        cu_build.status.success(),
        "hosted .cu build failed:\n{}",
        String::from_utf8_lossy(&cu_build.stderr)
    );
    let cu_elf = common::parse_elf64(&fs::read(&cu_exe).unwrap());
    assert!(cu_elf.has_section(".nv_fatbin"));
    assert!(cu_elf.has_section(".nvFatBinSegment"));

    let cu_run = Command::new(&cu_exe).output().expect("run hosted_fatbin_app");
    assert_eq!(cu_run.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&cu_run.stdout),
        "HOSTED_CUDA_FATBIN_OK\n"
    );

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 5. End-to-End 128-bit SIMD (`vector_size(16)` + `<arm_neon.h>` / `<immintrin.h>`)
//    Through `gpucc-ng` (`gnu_norm` Passthrough + Builtin Headers + Native Codegen)
// ============================================================================

#[test]
fn e2e_gpucc_ng_vector_size_16_arm_neon_and_immintrin_simd() {
    let dir = scratch("ng_simd_e2e");

    // 1. AArch64 NEON (`<arm_neon.h>` + raw `__attribute__((vector_size(16)))`)
    let arm_c = dir.join("neon_e2e.c");
    let arm_exe = dir.join("neon_e2e");
    fs::write(
        &arm_c,
        r#"
#include <arm_neon.h>

typedef int v4si __attribute__((vector_size(16)));

int main(void) {
    int32x4_t a = vdupq_n_s32(9);
    int32x4_t b = vdupq_n_s32(5);
    int32x4_t c = vaddq_s32(a, b); /* [14, 14, 14, 14] */
    v4si raw = (v4si)c + (v4si)vdupq_n_s32(7); /* [21, 21, 21, 21] */
    return vgetq_lane_s32((int32x4_t)raw, 2) == 21 ? 42 : 1;
}
"#,
    )
    .unwrap();
    run_driver_argv(&[
        "gpucc-ng".to_string(),
        "--target=aarch64".to_string(),
        "--freestanding".to_string(),
        arm_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        arm_exe.to_string_lossy().into_owned(),
    ])
    .expect("gpucc-ng --target=aarch64 <arm_neon.h> build");
    let arm_elf = common::parse_elf64(&fs::read(&arm_exe).unwrap());
    assert_eq!(arm_elf.e_machine, common::EM_AARCH64);
    if cfg!(target_arch = "aarch64") {
        assert_eq!(exec_status(&arm_exe).code(), Some(42));
    }

    // 2. x86-64 SSE2/SSE4.1 (`<immintrin.h>` + raw `__attribute__((__vector_size__(16)))`)
    let x86_c = dir.join("sse_e2e.c");
    let x86_exe = dir.join("sse_e2e");
    fs::write(
        &x86_c,
        r#"
#include <immintrin.h>

typedef int v4si __attribute__((__vector_size__(16)));

int main(void) {
    __m128i a = _mm_set1_epi32(11);
    __m128i b = _mm_set1_epi32(4);
    __m128i c = _mm_add_epi32(a, b); /* [15, 15, 15, 15] */
    v4si raw = (v4si)c + (v4si)_mm_set1_epi32(6); /* [21, 21, 21, 21] */
    return _mm_extract_epi32((__m128i)raw, 3) == 21 ? 42 : 1;
}
"#,
    )
    .unwrap();
    run_driver_argv(&[
        "gpucc-ng".to_string(),
        "--target=x86_64".to_string(),
        "--freestanding".to_string(),
        x86_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        x86_exe.to_string_lossy().into_owned(),
    ])
    .expect("gpucc-ng --target=x86_64 <immintrin.h> build");
    let x86_elf = common::parse_elf64(&fs::read(&x86_exe).unwrap());
    assert_eq!(x86_elf.e_machine, common::EM_X86_64);
    if cfg!(target_arch = "x86_64") {
        assert_eq!(exec_status(&x86_exe).code(), Some(42));
    }

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 6. ELF `-init` / `-fini` (`DT_INIT` / `DT_FINI`) Override, `--gc-sections`
//    Root Protection, and Live Hosted ARM64 DSO Execution
// ============================================================================

fn parse_elf64_dynamic_tags(bytes: &[u8]) -> Vec<(u64, u64)> {
    let shoff = u64::from_le_bytes(bytes[40..48].try_into().unwrap()) as usize;
    let shentsize = u16::from_le_bytes(bytes[58..60].try_into().unwrap()) as usize;
    let shnum = u16::from_le_bytes(bytes[60..62].try_into().unwrap()) as usize;
    for idx in 0..shnum {
        let sh = shoff + idx * shentsize;
        let sh_type = u32::from_le_bytes(bytes[sh + 4..sh + 8].try_into().unwrap());
        // SHT_DYNAMIC == 6
        if sh_type == 6 {
            let off = u64::from_le_bytes(bytes[sh + 24..sh + 32].try_into().unwrap()) as usize;
            let sz = u64::from_le_bytes(bytes[sh + 32..sh + 40].try_into().unwrap()) as usize;
            let mut tags = Vec::new();
            let mut cur = off;
            while cur + 16 <= off + sz {
                let d_tag = u64::from_le_bytes(bytes[cur..cur + 8].try_into().unwrap());
                let d_val = u64::from_le_bytes(bytes[cur + 8..cur + 16].try_into().unwrap());
                if d_tag == 0 {
                    break;
                }
                tags.push((d_tag, d_val));
                cur += 16;
            }
            return tags;
        }
    }
    Vec::new()
}

#[test]
fn elf_init_and_fini_custom_dso_gc_sections_and_live_arm64_execution() {
    const DT_INIT_TAG: u64 = 12;
    const DT_FINI_TAG: u64 = 13;

    let dir = scratch("elf_custom_init_fini");

    // 1. Pure-sandbox verification across BOTH `aarch64` and `x86_64` (`-nostdlib -shared -fPIC`):
    //    `crti_stub.s` defines `.init` (`_init`) and `.fini` (`_fini`), `dso_init.c` defines
    //    non-exported `my_dso_init` and `my_dso_fini` in `.text`, and `dso_dead.c` defines
    //    `dead_unreferenced_fn` (all hidden by `--version-script` `local: *;`).
    let ver_map = dir.join("custom_init.map");
    fs::write(
        &ver_map,
        "CUSTOM_INIT_1.0 {\n  global:\n    custom_read_state;\n  local:\n    *;\n};\n",
    )
    .unwrap();

    let dso_api_c = dir.join("dso_api.c");
    let dso_init_c = dir.join("dso_init.c");
    let dso_dead_c = dir.join("dso_dead.c");
    fs::write(
        &dso_api_c,
        r#"
int g_custom_dso_state = 10;

int custom_read_state(void) {
    return g_custom_dso_state;
}
"#,
    )
    .unwrap();
    fs::write(
        &dso_init_c,
        r#"
extern int g_custom_dso_state;

void my_dso_init(void) {
    g_custom_dso_state = g_custom_dso_state * 4 + 2;
}

void my_dso_fini(void) {
    g_custom_dso_state = 0;
}
"#,
    )
    .unwrap();
    fs::write(
        &dso_dead_c,
        "int dead_unreferenced_fn(int x) { return x + 999; }\n",
    )
    .unwrap();

    for (arch, ret_insn) in [("aarch64", "ret"), ("x86_64", "retq")] {
        let crti_s = dir.join(format!("crti_stub_{arch}.s"));
        fs::write(
            &crti_s,
            format!(
                ".section .init,\"ax\",@progbits\n.globl _init\n.type _init, @function\n_init:\n  {ret_insn}\n\
                 .section .fini,\"ax\",@progbits\n.globl _fini\n.type _fini, @function\n_fini:\n  {ret_insn}\n"
            ),
        )
        .unwrap();
        let pure_so = dir.join(format!("libcustom_init_pure_{arch}.so"));
        run_driver_argv(&[
            "gcc".to_string(),
            format!("--target={arch}"),
            "-nostdlib".to_string(),
            "-shared".to_string(),
            "-fPIC".to_string(),
            "-Wl,--gc-sections".to_string(),
            format!("-Wl,--version-script={}", ver_map.display()),
            "-Wl,-init,my_dso_init".to_string(),
            "-Wl,-fini,my_dso_fini".to_string(),
            crti_s.to_string_lossy().into_owned(),
            dso_api_c.to_string_lossy().into_owned(),
            dso_init_c.to_string_lossy().into_owned(),
            dso_dead_c.to_string_lossy().into_owned(),
            "-o".to_string(),
            pure_so.to_string_lossy().into_owned(),
        ])
        .expect("pure-sandbox -shared -Wl,-init,my_dso_init -Wl,-fini,my_dso_fini");

        let so_bytes = fs::read(&pure_so).unwrap();
        let elf = common::parse_elf64(&so_bytes);
        let tags = parse_elf64_dynamic_tags(&so_bytes);
        let sym_init = elf
            .defined_symbol("my_dso_init")
            .expect("my_dso_init must survive --gc-sections");
        let sym_fini = elf
            .defined_symbol("my_dso_fini")
            .expect("my_dso_fini must survive --gc-sections");
        let sym_crti_init = elf
            .defined_symbol("_init")
            .expect("_init from .init section must exist");
        let sym_crti_fini = elf
            .defined_symbol("_fini")
            .expect("_fini from .fini section must exist");
        assert!(
            elf.defined_symbol("dead_unreferenced_fn").is_none(),
            "--gc-sections must still strip dead_unreferenced_fn"
        );
        assert_ne!(sym_init.value, sym_crti_init.value);
        assert_ne!(sym_fini.value, sym_crti_fini.value);
        assert_eq!(
            tags.iter().find(|&&(t, _)| t == DT_INIT_TAG).map(|&(_, v)| v),
            Some(sym_init.value),
            "DT_INIT must point to my_dso_init ({:#x}), not _init ({:#x})",
            sym_init.value,
            sym_crti_init.value
        );
        assert_eq!(
            tags.iter().find(|&&(t, _)| t == DT_FINI_TAG).map(|&(_, v)| v),
            Some(sym_fini.value),
            "DT_FINI must point to my_dso_fini ({:#x}), not _fini ({:#x})",
            sym_fini.value,
            sym_crti_fini.value
        );
    }

    // 2. Live hosted execution with real `crti.o` / `crtn.o` / `libc.so` on Linux ARM64 / x86-64!
    let Some(tc) = discover_host_nix_toolchain() else {
        common::skip_note(
            "elf_init_and_fini_custom_dso_gc_sections_and_live_arm64_execution",
            "pure sandbox or no host Nix glibc/gcc CRT discovered (skipping live hosted exec)",
        );
        let _ = fs::remove_dir_all(&dir);
        return;
    };

    let sys_inc = format!("{}:{}", tc.gcc_inc.display(), tc.glibc_inc.display());
    let crt_dirs = format!("{}:{}", tc.glibc_lib_dir.display(), tc.gcc_crt_dir.display());
    let lib_dirs = format!(
        "{}:{}:{}",
        tc.gcc_crt_dir.display(),
        tc.gcc_lib_dir.display(),
        tc.glibc_lib_dir.display()
    );

    let hosted_init_c = dir.join("hosted_dso_init.c");
    fs::write(
        &hosted_init_c,
        r#"
#include <stdio.h>

extern int g_custom_dso_state;

void my_dso_init(void) {
    /* 10 * 4 + 2 == 42, executed by ld.so via DT_INIT before main()! */
    g_custom_dso_state = g_custom_dso_state * 4 + 2;
}

void my_dso_fini(void) {
    puts("CUSTOM_DSO_FINI_OK");
    fflush(stdout);
}
"#,
    )
    .unwrap();

    let hosted_so = dir.join("libcustom_init.so");
    let build_so = Command::new(ng_bin())
        .env("GPUCC_SYSTEM_INCLUDES", &sys_inc)
        .env("GPUCC_CRT_DIR", &crt_dirs)
        .env("GPUCC_LIB_DIRS", &lib_dirs)
        .env("GPUCC_DYNAMIC_LINKER", &tc.dynamic_linker)
        .args([
            "-std=c11",
            "-shared",
            "-fPIC",
            "-Wl,-soname,libcustom_init.so",
            "-Wl,--gc-sections",
            &format!("-Wl,--version-script={}", ver_map.display()),
            "-Wl,-init,my_dso_init",
            "-Wl,-fini,my_dso_fini",
            dso_api_c.to_str().unwrap(),
            hosted_init_c.to_str().unwrap(),
            dso_dead_c.to_str().unwrap(),
            "-o",
            hosted_so.to_str().unwrap(),
        ])
        .output()
        .expect("build hosted libcustom_init.so");
    assert!(
        build_so.status.success(),
        "hosted libcustom_init.so failed:\n{}",
        String::from_utf8_lossy(&build_so.stderr)
    );

    let hosted_so_bytes = fs::read(&hosted_so).unwrap();
    let hosted_elf = common::parse_elf64(&hosted_so_bytes);
    let hosted_tags = parse_elf64_dynamic_tags(&hosted_so_bytes);
    let h_init = hosted_elf
        .defined_symbol("my_dso_init")
        .expect("hosted my_dso_init must survive --gc-sections");
    let h_fini = hosted_elf
        .defined_symbol("my_dso_fini")
        .expect("hosted my_dso_fini must survive --gc-sections");
    assert!(
        hosted_elf.has_section(".init"),
        "hosted DSO must link real crti.o .init alongside .text my_dso_init"
    );
    if let Some(crti_init) = hosted_elf.defined_symbol("_init") {
        assert_ne!(h_init.value, crti_init.value);
    }
    assert_eq!(
        hosted_tags
            .iter()
            .find(|&&(t, _)| t == DT_INIT_TAG)
            .map(|&(_, v)| v),
        Some(h_init.value),
        "hosted libcustom_init.so DT_INIT must point to my_dso_init"
    );
    assert_eq!(
        hosted_tags
            .iter()
            .find(|&&(t, _)| t == DT_FINI_TAG)
            .map(|&(_, v)| v),
        Some(h_fini.value),
        "hosted libcustom_init.so DT_FINI must point to my_dso_fini"
    );

    let app_c = dir.join("app_custom_init.c");
    let app_exe = dir.join("app_custom_init");
    fs::write(
        &app_c,
        r#"
#include <stdio.h>

extern int custom_read_state(void);

int main(void) {
    int st = custom_read_state();
    printf("MAIN_OBSERVED=%d\n", st);
    fflush(stdout);
    return (st == 42) ? 0 : 1;
}
"#,
    )
    .unwrap();

    let build_app = Command::new(ng_bin())
        .env("GPUCC_SYSTEM_INCLUDES", &sys_inc)
        .env("GPUCC_CRT_DIR", &crt_dirs)
        .env("GPUCC_LIB_DIRS", &lib_dirs)
        .env("GPUCC_DYNAMIC_LINKER", &tc.dynamic_linker)
        .args([
            "-std=c11",
            app_c.to_str().unwrap(),
            &format!("-L{}", dir.display()),
            "-lcustom_init",
            &format!("-Wl,-rpath,{}", dir.display()),
            "-o",
            app_exe.to_str().unwrap(),
        ])
        .output()
        .expect("build hosted app_custom_init");
    assert!(
        build_app.status.success(),
        "hosted app_custom_init link failed:\n{}",
        String::from_utf8_lossy(&build_app.stderr)
    );

    let run = Command::new(&app_exe).output().expect("run app_custom_init");
    assert_eq!(
        run.status.code(),
        Some(0),
        "my_dso_init must mutate g_custom_dso_state to 42 before main(): stdout={} stderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "MAIN_OBSERVED=42\nCUSTOM_DSO_FINI_OK\n"
    );

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 7. Automatic CUDA Toolkit Version Detection (`CUDART_VERSION` / `CUDA_VERSION`),
//    CCCL Pre-Include Invariant, Zero Redefinition Warnings, & `(13, 5, 37)` Fallback
// ============================================================================

#[test]
fn cuda_toolkit_version_autodetect_cccl_pre_and_post_include_and_fallback() {
    use std::sync::Arc;
    use gpucc_driver::{DriverEnv, SourceInputKind};
    use gpucc_ng::toolchain::{build_tu_preproc_config_in_cwd, parse_driver_argv_with_env_and_cwd};
    use gpucc_preproc::{HeaderCache, Preprocessor};

    let dir = scratch("ctk_version_autodetect");
    let ctk_134_inc = dir.join("cuda_13_4/include");
    let cccl_dir = ctk_134_inc.join("cuda/std/__cccl");
    fs::create_dir_all(&cccl_dir).unwrap();

    // Synthetic CUDA 13.4 `cuda_runtime_api.h` with multiple spaces (matching NVIDIA's header).
    fs::write(
        ctk_134_inc.join("cuda_runtime_api.h"),
        "/* synthetic CUDA 13.4 header */\n\
         #ifndef __CUDA_RUNTIME_API_H__\n\
         #define __CUDA_RUNTIME_API_H__\n\
         #define CUDART_VERSION  13040\n\
         #endif\n",
    )
    .unwrap();

    // Synthetic CCCL `<cuda/std/__cccl/cuda_toolkit.h>` mirroring real CCCL:
    // skips `#include <cuda_runtime_api.h>` when `defined(__CUDACC__)` and enforces
    // `(__CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__) == (CUDART_VERSION / 1000, (CUDART_VERSION % 1000) / 10)`.
    fs::write(
        cccl_dir.join("cuda_toolkit.h"),
        "#ifndef __CCCL_CUDA_TOOLKIT_H\n\
         #define __CCCL_CUDA_TOOLKIT_H\n\
         #if !defined(__CUDACC__)\n\
         #  include <cuda_runtime_api.h>\n\
         #endif\n\
         #if defined(__CUDACC__)\n\
         #  if (__CUDACC_VER_MAJOR__ != (CUDART_VERSION / 1000)) || (__CUDACC_VER_MINOR__ != ((CUDART_VERSION % 1000) / 10))\n\
         #    error \"CUDA compiler and CUDA toolkit headers are incompatible, please check your include paths\"\n\
         #  endif\n\
         #endif\n\
         #endif\n",
    )
    .unwrap();

    // Case A: CCCL `cuda_toolkit.h` included BEFORE `cuda_runtime_api.h` (CUTLASS CuTe order!).
    let cu_before = dir.join("cccl_before_cudart.cu");
    fs::write(
        &cu_before,
        r#"
#include <cuda/std/__cccl/cuda_toolkit.h>
#include <cuda_runtime_api.h>

#if __CUDACC_VER_MAJOR__ != 13 || __CUDACC_VER_MINOR__ != 4 || CUDART_VERSION != 13040
#  error "unexpected CUDA 13.4 macro values"
#endif

extern "C" int query_ctk_before(void) {
    return __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10 + (CUDART_VERSION == 13040 ? 1 : 0);
}
"#,
    )
    .unwrap();

    // Case B: `cuda_runtime_api.h` included BEFORE CCCL `cuda_toolkit.h`.
    let cu_after = dir.join("cccl_after_cudart.cu");
    fs::write(
        &cu_after,
        r#"
#include <cuda_runtime_api.h>
#include <cuda/std/__cccl/cuda_toolkit.h>

#if __CUDACC_VER_MAJOR__ != 13 || __CUDACC_VER_MINOR__ != 4 || CUDART_VERSION != 13040
#  error "unexpected CUDA 13.4 macro values"
#endif

int main() {
    return (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ == 4 && CUDART_VERSION == 13040) ? 42 : 1;
}
"#,
    )
    .unwrap();

    // 1. Verify BOTH `nvcc -c` object builds succeed AND produce 0 preprocessor macro-redefinition warnings!
    let empty_sys = dir.join("empty_sys_inc");
    fs::create_dir_all(&empty_sys).unwrap();
    let hermetic_env = DriverEnv {
        gpucc_system_includes: Some(empty_sys.to_string_lossy().into_owned()),
        ..DriverEnv::default()
    };

    for (label, src_cu) in [("before", &cu_before), ("after", &cu_after)] {
        let obj_out = dir.join(format!("ctk_134_{label}.o"));
        let argv = vec![
            "nvcc".to_string(),
            "-c".to_string(),
            format!("-I{}", ctk_134_inc.display()),
            src_cu.to_string_lossy().into_owned(),
            "-o".to_string(),
            obj_out.to_string_lossy().into_owned(),
        ];

        let inv = parse_driver_argv_with_env_and_cwd(&argv, &hermetic_env, None)
            .expect("parse nvcc argv")
            .expect("expected compile invocation");
        let (pp_cfg, _) = build_tu_preproc_config_in_cwd(
            &inv,
            &hermetic_env,
            None,
            src_cu,
            SourceInputKind::Cuda,
            None,
            90,
            false,
        );
        let pp_out = Preprocessor::new(pp_cfg, Arc::new(HeaderCache::new()))
            .preprocess_file(src_cu)
            .expect("preprocess CUDA 13.4 CCCL TU");
        assert!(
            pp_out.warnings.is_empty(),
            "ISO C11 benign identical CUDART_VERSION redefinition must emit 0 warnings ({label}): {:?}",
            pp_out.warnings
        );

        run_driver_argv(&argv).unwrap_or_else(|e| panic!("nvcc -c ({label}) failed: {e}"));
        assert!(obj_out.is_file());
    }

    // Also link & execute `cu_after` on ARM64 freestanding to verify runtime values!
    let arm_cu_exe = dir.join("ctk_134_arm64");
    run_driver_argv(&[
        "nvcc".to_string(),
        "--target=aarch64".to_string(),
        "--freestanding".to_string(),
        format!("-I{}", ctk_134_inc.display()),
        cu_after.to_string_lossy().into_owned(),
        "-o".to_string(),
        arm_cu_exe.to_string_lossy().into_owned(),
    ])
    .expect("nvcc freestanding CUDA 13.4 link");
    if cfg!(target_arch = "aarch64") {
        assert_eq!(exec_status(&arm_cu_exe).code(), Some(42));
    }

    // 2. Verify `cuda.h` (`#define CUDA_VERSION\t12080`) fallback when `cuda_runtime_api.h` is absent,
    //    and verify `nvcc` persona on a `.cpp` host TU also picks up detected `NvccVersion`.
    let ctk_128_inc = dir.join("cuda_12_8/include");
    fs::create_dir_all(&ctk_128_inc).unwrap();
    fs::write(
        ctk_128_inc.join("cuda.h"),
        "  #\tdefine\tCUDA_VERSION\t12080 /* driver-only toolkit */\n",
    )
    .unwrap();
    let probe_cu = dir.join("probe_128.cu");
    fs::write(
        &probe_cu,
        "#if __CUDACC_VER_MAJOR__ != 12 || __CUDACC_VER_MINOR__ != 8 || __CUDACC_VER_BUILD__ != 0 || defined(CUDART_VERSION)\n\
         #  error \"expected (12, 8, 0) without predefined CUDART_VERSION when only cuda.h exists\"\n\
         #endif\n\
         int ok_128(void) { return 1; }\n",
    )
    .unwrap();
    let inv_128 = parse_driver_argv_with_env_and_cwd(
        &[
            "nvcc".to_string(),
            "-c".to_string(),
            format!("-I{}", ctk_128_inc.display()),
            probe_cu.to_string_lossy().into_owned(),
        ],
        &hermetic_env,
        None,
    )
    .unwrap()
    .unwrap();
    let (cfg_128, _) = build_tu_preproc_config_in_cwd(
        &inv_128,
        &hermetic_env,
        None,
        &probe_cu,
        SourceInputKind::Cuda,
        None,
        90,
        false,
    );
    Preprocessor::new(cfg_128, Arc::new(HeaderCache::new()))
        .preprocess_file(&probe_cu)
        .expect("cuda.h 12.8 fallback must succeed");

    let host_cpp = dir.join("nvcc_host.cpp");
    fs::write(
        &host_cpp,
        "#if __CUDACC_VER_MAJOR__ != 13 || __CUDACC_VER_MINOR__ != 4\n\
         #  error \"nvcc persona on .cpp must report detected toolkit 13.4\"\n\
         #endif\n\
         int host_ok(void) { return 1; }\n",
    )
    .unwrap();
    let inv_host = parse_driver_argv_with_env_and_cwd(
        &[
            "nvcc".to_string(),
            "-c".to_string(),
            format!("-I{}", ctk_134_inc.display()),
            host_cpp.to_string_lossy().into_owned(),
        ],
        &hermetic_env,
        None,
    )
    .unwrap()
    .unwrap();
    let (cfg_host, _) = build_tu_preproc_config_in_cwd(
        &inv_host,
        &hermetic_env,
        None,
        &host_cpp,
        SourceInputKind::Cxx,
        None,
        90,
        false,
    );
    Preprocessor::new(cfg_host, Arc::new(HeaderCache::new()))
        .preprocess_file(&host_cpp)
        .expect("nvcc persona on .cpp with CUDA 13.4 include dir");

    // 3. Explicit user `-DCUDART_VERSION=99999` still wins over auto-predefined `CUDART_VERSION`!
    let user_override_cu = dir.join("user_override.cu");
    fs::write(
        &user_override_cu,
        "#if CUDART_VERSION != 99999\n#error \"user -DCUDART_VERSION must win\"\n#endif\nint u(void){return 0;}\n",
    )
    .unwrap();
    let inv_ovr = parse_driver_argv_with_env_and_cwd(
        &[
            "nvcc".to_string(),
            "-c".to_string(),
            format!("-I{}", ctk_134_inc.display()),
            "-DCUDART_VERSION=99999".to_string(),
            user_override_cu.to_string_lossy().into_owned(),
        ],
        &hermetic_env,
        None,
    )
    .unwrap()
    .unwrap();
    let (cfg_ovr, _) = build_tu_preproc_config_in_cwd(
        &inv_ovr,
        &hermetic_env,
        None,
        &user_override_cu,
        SourceInputKind::Cuda,
        None,
        90,
        false,
    );
    Preprocessor::new(cfg_ovr, Arc::new(HeaderCache::new()))
        .preprocess_file(&user_override_cu)
        .expect("explicit user -DCUDART_VERSION must override predefined CUDART_VERSION");

    // 4. Fallback to `NVCC_PERSONA_VERSION` (`13, 5, 37`) and `CUDART_VERSION` undefined when no
    //    `cuda_runtime_api.h` or `cuda.h` exists in any include search directory!
    let fallback_cu = dir.join("fallback_default.cu");
    fs::write(
        &fallback_cu,
        "#if __CUDACC_VER_MAJOR__ != 13 || __CUDACC_VER_MINOR__ != 5 || __CUDACC_VER_BUILD__ != 37\n\
         #  error \"expected fallback to NVCC_PERSONA_VERSION (13, 5, 37)\"\n\
         #endif\n\
         #ifdef CUDART_VERSION\n\
         #  error \"CUDART_VERSION must NOT be predefined when no toolkit header is found\"\n\
         #endif\n\
         int fb_ok(void) { return 0; }\n",
    )
    .unwrap();
    let inv_fb = parse_driver_argv_with_env_and_cwd(
        &[
            "nvcc".to_string(),
            "-c".to_string(),
            fallback_cu.to_string_lossy().into_owned(),
        ],
        &hermetic_env,
        None,
    )
    .unwrap()
    .unwrap();
    let (cfg_fb, _) = build_tu_preproc_config_in_cwd(
        &inv_fb,
        &hermetic_env,
        None,
        &fallback_cu,
        SourceInputKind::Cuda,
        None,
        90,
        false,
    );
    Preprocessor::new(cfg_fb, Arc::new(HeaderCache::new()))
        .preprocess_file(&fallback_cu)
        .expect("fallback to (13, 5, 37) without CUDART_VERSION must succeed");

    let _ = fs::remove_dir_all(&dir);
}

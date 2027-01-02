//! Independent Adversarial Red-Team C++17/20 ABI, RAII, Vtable, Type-Traits & CUDA Unification
//! Differential Regression Suite (`g++ -O2` on live ARM64, `x86_64-unknown-linux-gnu-g++ -O2` +
//! `qemu-x86_64` on x86-64, and live NVIDIA GB10 `sm_121` `ptxas` + `libcudart.so`).
//!
//! Covers all 6 classic C++ compiler bug traps:
//! 1. Mixed Int/Float & 3-Float HFA Small-Struct Return ABI (`AAPCS64` vs `SysV AMD64` bidirectional)
//! 2. NRVO Alias Clobber Prevention on Multi-Path Prvalue / Member-Shadowing / Ternary Returns
//! 3. Short-Circuit (`&&`, `||`, `?:`) Conditional Temporary Destruction (`[class.temporary]`)
//! 4. Vtable `vptr` Reset During Base Construction/Destruction & `-fPIC` (`-pie` + `-shared`) Relocation
//! 5. Multi-Instantiation Templated `__global__` Kernel Launches (`kern<int, 3>` + `kern<double, 5>`)
//! 6. `libstdc++` Type-Trait Edge Cases (`cv`-qualifiers, self-`__is_base_of`, inherited polymorphism)

mod common;

use std::fs;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::common::compile_to_target;
use gpucc_algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_codegen::codegen_ptx::{emit_ptx_module_with_arch, ptx_version_for_arch};
use gpucc_codegen::{EmitOptions, emit_cuda_host_elf, emit_target_artifact_with_options};
use gpucc_driver::{FatbinImage, build_fatbin_container};
use gpucc_fe::{compile_pipeline, compile_pipeline_for_target};
use gpucc_ir::TargetArch;
use gpucc_ir::cuda_abi::{
    CudaAbiConfig, DEFAULT_FATBIN_WRAPPER_SYMBOL, deterministic_cuda_module_id,
};
use gpucc_ir::mir::{AapcsSmallRet, MirInst};

const NIX_X86_64_GXX: &str =
    "/nix/store/cmkz5gp9m4980iml79w9r7ny0bkgz2yr-x86_64-unknown-linux-gnu-gcc-wrapper-16.2.0/bin/x86_64-unknown-linux-gnu-g++";
const NIX_QEMU_X86_64: &str =
    "/nix/store/hr97iapfja70q1pfyla353zbg9wli46l-qemu-user-11.1.2/bin/qemu-x86_64";

fn host_target_arch() -> TargetArch {
    if cfg!(target_arch = "x86_64") {
        TargetArch::X86_64
    } else {
        TargetArch::AArch64
    }
}

fn host_gxx_or_skip(test: &str) -> Option<PathBuf> {
    if !cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
        common::skip_note(test, "host architecture is neither aarch64 nor x86_64");
        return None;
    }
    let Some(gxx) = common::host_tool("g++") else {
        common::skip_note(test, "host `g++` unavailable (or GPUCC_PURE_SANDBOX=1)");
        return None;
    };
    Some(gxx)
}

struct X86CrossEnv {
    gxx: PathBuf,
    qemu: Option<PathBuf>,
    sysroot: PathBuf,
    libstd_dir: PathBuf,
}

fn try_x86_64_env() -> Option<X86CrossEnv> {
    if common::pure_sandbox() {
        return None;
    }
    if cfg!(target_arch = "x86_64") {
        let gxx = common::host_tool("g++")?;
        return Some(X86CrossEnv {
            gxx,
            qemu: None,
            sysroot: PathBuf::from("/"),
            libstd_dir: PathBuf::from("/lib64"),
        });
    }
    let gxx = common::try_resolve_tool("x86_64-unknown-linux-gnu-g++", NIX_X86_64_GXX)?;
    let qemu = common::try_resolve_tool("qemu-x86_64", NIX_QEMU_X86_64)?;
    let libc_out = Command::new(&gxx)
        .arg("-print-file-name=libc.so.6")
        .output()
        .ok()?;
    if !libc_out.status.success() {
        return None;
    }
    let libc_path = PathBuf::from(String::from_utf8_lossy(&libc_out.stdout).trim());
    let sysroot = libc_path.parent()?.parent()?.to_path_buf();
    let libstd_out = Command::new(&gxx)
        .arg("-print-file-name=libstdc++.so.6")
        .output()
        .ok()?;
    let libstd_path = PathBuf::from(String::from_utf8_lossy(&libstd_out.stdout).trim());
    let libstd_dir = libstd_path.parent()?.to_path_buf();
    Some(X86CrossEnv {
        gxx,
        qemu: Some(qemu),
        sysroot,
        libstd_dir,
    })
}

fn gxx_compile_obj(gxx: &Path, dir: &Path, stem: &str, src: &str, flags: &[&str]) -> PathBuf {
    let cpp = dir.join(format!("{stem}.cpp"));
    let obj = dir.join(format!("{stem}.o"));
    fs::write(&cpp, src).unwrap();
    let out = Command::new(gxx)
        .arg("-std=c++17")
        .args(flags)
        .arg("-c")
        .arg(&cpp)
        .arg("-o")
        .arg(&obj)
        .output()
        .expect("invoke g++ -c");
    assert!(
        out.status.success(),
        "g++ -c {stem}.cpp failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    obj
}

fn gxx_link_and_run_host(
    gxx: &Path,
    dir: &Path,
    exe_name: &str,
    objs: &[&Path],
    extra_link_flags: &[&str],
) -> String {
    let exe = dir.join(exe_name);
    let link = Command::new(gxx)
        .args(objs)
        .args(extra_link_flags)
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("invoke g++ link");
    assert!(
        link.status.success(),
        "g++ link {exe_name} failed:\n{}",
        String::from_utf8_lossy(&link.stderr)
    );
    let run = Command::new(&exe).output().expect("execute host binary");
    assert!(
        run.status.success(),
        "{exe_name} failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8_lossy(&run.stdout).into_owned()
}

fn x86_link_and_run(
    env: &X86CrossEnv,
    dir: &Path,
    exe_name: &str,
    objs: &[&Path],
    extra_link_flags: &[&str],
    extra_ld_dir: Option<&Path>,
) -> String {
    let exe = dir.join(exe_name);
    let link = Command::new(&env.gxx)
        .args(objs)
        .args(extra_link_flags)
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("invoke x86_64 g++ link");
    assert!(
        link.status.success(),
        "x86_64 g++ link {exe_name} failed:\n{}",
        String::from_utf8_lossy(&link.stderr)
    );
    let run = if let Some(ref qemu) = env.qemu {
        let mut ld_path = format!(
            "{}:{}/lib",
            env.libstd_dir.display(),
            env.sysroot.display()
        );
        if let Some(ed) = extra_ld_dir {
            ld_path = format!("{}:{ld_path}", ed.display());
        }
        Command::new(qemu)
            .arg("-L")
            .arg(&env.sysroot)
            .arg("-E")
            .arg(format!("LD_LIBRARY_PATH={ld_path}"))
            .arg(&exe)
            .output()
            .expect("invoke qemu-x86_64")
    } else {
        let mut cmd = Command::new(&exe);
        if let Some(ed) = extra_ld_dir {
            cmd.env("LD_LIBRARY_PATH", ed);
        }
        cmd.output().expect("execute x86_64 binary")
    };
    assert!(
        run.status.success(),
        "x86_64 {exe_name} failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8_lossy(&run.stdout).into_owned()
}

// =============================================================================================
// TRAP 1: Mixed Int/Float & 3-Float HFA Small-Struct Return + By-Value Parameter ABI
//         (`AAPCS64` vs `SysV AMD64` Both Directions, Live ARM64 + Live `qemu-x86_64`!)
// =============================================================================================

#[test]
fn trap1_mixed_int_float_and_float3_hfa_abi_arm64_and_x86_64_both_directions() {
    let test = "trap1_mixed_int_float_and_float3_hfa_abi_arm64_and_x86_64_both_directions";
    assert_eq!(size_of::<MirInst>(), 16);

    let shared_hdr = r#"
struct EmptyTag {};

// 8B: 1 GPR `x0` on AAPCS64 AND `%rax` on SysV AMD64 (`INTEGER` dominates `SSE` in eightbyte 0!)
struct Mixed8 {
    int a;
    float b;
};
struct Mixed8Rev {
    float a;
    int b;
};

// 16B: `x0`+`x1` on AAPCS64; `%rax`+`%xmm0` on SysV AMD64!
struct Mixed16 {
    long a;
    double b;
};

// 16B: `x0`+`x1` on AAPCS64; `%xmm0`+`%rax` on SysV AMD64!
struct Mixed16Rev {
    double a;
    long b;
};

// 12B: 3-element `float` HFA `s0, s1, s2` on AAPCS64; `%xmm0` (low 64b) + `%xmm1` (low 32b) on SysV AMD64!
struct Float3 {
    float x;
    float y;
    float z;
};

// 12B with EBO: still 3-element `float` HFA!
struct Float3Ebo : EmptyTag {
    float x;
    float y;
    float z;
};

// 12B with empty C++ data member (NOT base!):
// - AAPCS64: NOT an HFA -> 2 GPRs `x0` + `x1`!
// - SysV AMD64: `EmptyTag` has zero C++ fields (`NO_CLASS`), so `merge(NO_CLASS, SSE) = SSE` -> `%xmm0` + `%xmm1`!
struct EmptyMemFloat {
    EmptyTag e;
    float x;
    float y;
};

// 4B homogeneous float union:
// - AAPCS64: 1-element `float` HFA -> `s0`!
// - SysV AMD64: `SSE` -> `%xmm0`!
union PureFloatU {
    float a;
    float b;
};

// 8B mixed `float` + `double` union:
// - AAPCS64: NOT an HFA (distinct FP types) -> 1 GPR `x0`!
// - SysV AMD64: `merge(SSE, SSE) = SSE` -> `%xmm0`!
union MixedFloatU {
    float a;
    double b;
};
"#;

    let gpucc_cpp = format!(
        r#"{shared_hdr}
Mixed8 gxx_make_m8(int k);
Mixed8Rev gxx_make_m8r(int k);
Mixed16 gxx_make_m16(long k);
Mixed16Rev gxx_make_m16r(long k);
Float3 gxx_make_f3(int k);
Float3Ebo gxx_make_f3ebo(int k);
EmptyMemFloat gxx_make_emf(int k);
PureFloatU gxx_make_pfu(int k);
MixedFloatU gxx_make_mfu(int k);

// Direction A: gpucc-ir callees returning tricky structs to g++ -O2 callers:
Mixed8 gpucc_make_m8(int k) {{
    return Mixed8{{k * 7 - 3, (float)k * 1.25f + 0.5f}};
}}
Mixed8Rev gpucc_make_m8r(int k) {{
    return Mixed8Rev{{(float)k * 2.5f - 1.0f, k * 11 + 4}};
}}
Mixed16 gpucc_make_m16(long k) {{
    return Mixed16{{k * 1000003L - 17L, (double)k * 3.125 + 0.75}};
}}
Mixed16Rev gpucc_make_m16r(long k) {{
    return Mixed16Rev{{(double)k * -2.25 + 10.5, k * 900001L + 42L}};
}}
Float3 gpucc_make_f3(int k) {{
    float fk = (float)k;
    return Float3{{fk * 1.5f, fk * -2.25f + 1.0f, fk * 0.75f + 4.5f}};
}}
Float3Ebo gpucc_make_f3ebo(int k) {{
    Float3Ebo r;
    r.x = (float)k + 0.25f;
    r.y = (float)k + 1.5f;
    r.z = (float)k + 2.75f;
    return r;
}}
EmptyMemFloat gpucc_make_emf(int k) {{
    EmptyMemFloat r;
    r.x = (float)k * 1.5f + 0.25f;
    r.y = (float)k * 2.25f - 0.5f;
    return r;
}}
PureFloatU gpucc_make_pfu(int k) {{
    PureFloatU u;
    u.a = (float)k * 2.5f + 0.75f;
    return u;
}}
MixedFloatU gpucc_make_mfu(int k) {{
    MixedFloatU u;
    u.b = (double)k * 3.5 + 1.25;
    return u;
}}

// Direction B: gpucc-ir callers consuming g++ -O2 callees returning tricky structs:
double gpucc_consume_gxx_m8(int k) {{
    Mixed8 m = gxx_make_m8(k);
    return (double)m.a + (double)m.b * 100.0;
}}
double gpucc_consume_gxx_m8r(int k) {{
    Mixed8Rev m = gxx_make_m8r(k);
    return (double)m.a * 100.0 + (double)m.b;
}}
double gpucc_consume_gxx_m16(long k) {{
    Mixed16 m = gxx_make_m16(k);
    return (double)m.a + m.b * 1000.0;
}}
double gpucc_consume_gxx_m16r(long k) {{
    Mixed16Rev m = gxx_make_m16r(k);
    return m.a * 1000.0 + (double)m.b;
}}
float gpucc_consume_gxx_f3(int k) {{
    Float3 f = gxx_make_f3(k);
    return f.x * 2.0f + f.y * 4.0f + f.z * 8.0f;
}}
float gpucc_consume_gxx_f3ebo(int k) {{
    Float3Ebo f = gxx_make_f3ebo(k);
    return f.x + f.y * 2.0f + f.z * 4.0f;
}}
float gpucc_consume_gxx_emf(int k) {{
    EmptyMemFloat f = gxx_make_emf(k);
    return f.x * 2.0f + f.y * 4.0f;
}}
float gpucc_consume_gxx_pfu(int k) {{
    PureFloatU u = gxx_make_pfu(k);
    return u.b * 2.0f;
}}
double gpucc_consume_gxx_mfu(int k) {{
    MixedFloatU u = gxx_make_mfu(k);
    return u.b * 2.0;
}}

// Passthrough chain: g++ -> gpucc -> g++ -> gpucc!
Float3 gpucc_passthrough_f3(int k) {{
    Float3 f = gxx_make_f3(k);
    return Float3{{f.x + 1.0f, f.y + 2.0f, f.z + 3.0f}};
}}
Mixed16 gpucc_passthrough_m16(long k) {{
    Mixed16 m = gxx_make_m16(k);
    return Mixed16{{m.a + 100L, m.b + 0.5}};
}}
Mixed16Rev gpucc_passthrough_m16r(long k) {{
    Mixed16Rev m = gxx_make_m16r(k);
    return Mixed16Rev{{m.a + 1.5, m.b + 200L}};
}}
"#
    );

    // 1. Pure-Rust MIR ABI descriptor verification across all 9 tricky types:
    let pipeline = compile_pipeline(&[("trap1.cpp", gpucc_cpp.as_str())], &SequentialBackend)
        .expect("compile trap1.cpp").into_mir_pipeline();
    let check_desc = |sym: &str, sz: u8, aapcs: AapcsSmallRet, eb0_sse: bool, eb1_sse: bool| {
        let mf = pipeline
            .split
            .host
            .funcs
            .iter()
            .find(|f| f.name == sym)
            .unwrap_or_else(|| panic!("missing MIR function `{sym}`"));
        assert!(!mf.has_sret, "`{sym}` must NOT use sret");
        let desc = mf
            .ret_struct_desc
            .unwrap_or_else(|| panic!("`{sym}` missing ret_struct_desc"));
        assert_eq!(desc.byte_size, sz, "`{sym}` byte_size");
        assert_eq!(desc.aapcs, aapcs, "`{sym}` AAPCS64 classification");
        assert_eq!(desc.sysv_eb0_sse, eb0_sse, "`{sym}` SysV eightbyte 0 SSE");
        assert_eq!(desc.sysv_eb1_sse, eb1_sse, "`{sym}` SysV eightbyte 1 SSE");
    };

    check_desc("_Z13gpucc_make_m8i", 8, AapcsSmallRet::Gprs(1), false, false);
    check_desc("_Z14gpucc_make_m8ri", 8, AapcsSmallRet::Gprs(1), false, false);
    check_desc("_Z14gpucc_make_m16l", 16, AapcsSmallRet::Gprs(2), false, true);
    check_desc("_Z15gpucc_make_m16rl", 16, AapcsSmallRet::Gprs(2), true, false);
    check_desc("_Z13gpucc_make_f3i", 12, AapcsSmallRet::HfaF32(3), true, true);
    check_desc("_Z16gpucc_make_f3eboi", 12, AapcsSmallRet::HfaF32(3), true, true);
    check_desc("_Z14gpucc_make_emfi", 12, AapcsSmallRet::Gprs(2), true, true);
    check_desc("_Z14gpucc_make_pfui", 4, AapcsSmallRet::HfaF32(1), true, false);
    check_desc("_Z14gpucc_make_mfui", 8, AapcsSmallRet::Gprs(1), true, false);

    let arm_obj_bytes = compile_to_target(
        &[("trap1.cpp", gpucc_cpp.as_str())],
        TargetArch::AArch64,
        &SequentialBackend,
    )
    .expect("emit AArch64 ELF for trap1");
    let x86_obj_bytes = compile_to_target(
        &[("trap1.cpp", gpucc_cpp.as_str())],
        TargetArch::X86_64,
        &SequentialBackend,
    )
    .expect("emit x86-64 ELF for trap1");

    let driver_cpp = format!(
        r#"
#include <cmath>
#include <cstdio>
{shared_hdr}

Mixed8 gxx_make_m8(int k) {{ return Mixed8{{k * 5 + 9, (float)k * 0.5f + 2.25f}}; }}
Mixed8Rev gxx_make_m8r(int k) {{ return Mixed8Rev{{(float)k * 1.75f - 0.5f, k * 3 - 8}}; }}
Mixed16 gxx_make_m16(long k) {{ return Mixed16{{k * 500009L + 7L, (double)k * 1.875 - 0.25}}; }}
Mixed16Rev gxx_make_m16r(long k) {{ return Mixed16Rev{{(double)k * 4.125 + 0.5, k * -700003L + 13L}}; }}
Float3 gxx_make_f3(int k) {{
    float fk = (float)k;
    return Float3{{fk + 0.5f, fk * 2.0f - 1.25f, fk * -0.5f + 3.75f}};
}}
Float3Ebo gxx_make_f3ebo(int k) {{
    Float3Ebo r;
    r.x = (float)k * 1.25f;
    r.y = (float)k * 2.5f;
    r.z = (float)k * 3.75f;
    return r;
}}
EmptyMemFloat gxx_make_emf(int k) {{
    EmptyMemFloat r;
    r.x = (float)k * 0.75f + 1.0f;
    r.y = (float)k * 1.25f + 2.0f;
    return r;
}}
PureFloatU gxx_make_pfu(int k) {{
    PureFloatU u;
    u.a = (float)k * 1.5f + 0.25f;
    return u;
}}
MixedFloatU gxx_make_mfu(int k) {{
    MixedFloatU u;
    u.b = (double)k * 2.25 + 0.5;
    return u;
}}

Mixed8 gpucc_make_m8(int k);
Mixed8Rev gpucc_make_m8r(int k);
Mixed16 gpucc_make_m16(long k);
Mixed16Rev gpucc_make_m16r(long k);
Float3 gpucc_make_f3(int k);
Float3Ebo gpucc_make_f3ebo(int k);
EmptyMemFloat gpucc_make_emf(int k);
PureFloatU gpucc_make_pfu(int k);
MixedFloatU gpucc_make_mfu(int k);

double gpucc_consume_gxx_m8(int k);
double gpucc_consume_gxx_m8r(int k);
double gpucc_consume_gxx_m16(long k);
double gpucc_consume_gxx_m16r(long k);
float gpucc_consume_gxx_f3(int k);
float gpucc_consume_gxx_f3ebo(int k);
float gpucc_consume_gxx_emf(int k);
float gpucc_consume_gxx_pfu(int k);
double gpucc_consume_gxx_mfu(int k);

Float3 gpucc_passthrough_f3(int k);
Mixed16 gpucc_passthrough_m16(long k);
Mixed16Rev gpucc_passthrough_m16r(long k);

int main() {{
    // Direction A: g++ -O2 caller -> gpucc-ir callee
    Mixed8 m8 = gpucc_make_m8(6);
    if (m8.a != 39 || std::fabs(m8.b - 8.0f) > 1e-5f) return 1;

    Mixed8Rev m8r = gpucc_make_m8r(6);
    if (std::fabs(m8r.a - 14.0f) > 1e-5f || m8r.b != 70) return 2;

    Mixed16 m16 = gpucc_make_m16(8);
    if (m16.a != 8000007L || std::fabs(m16.b - 25.75) > 1e-9) return 3;

    Mixed16Rev m16r = gpucc_make_m16r(8);
    if (std::fabs(m16r.a - (-7.5)) > 1e-9 || m16r.b != 7200050L) return 4;

    Float3 f3 = gpucc_make_f3(4);
    if (std::fabs(f3.x - 6.0f) > 1e-5f || std::fabs(f3.y - (-8.0f)) > 1e-5f || std::fabs(f3.z - 7.5f) > 1e-5f) return 5;

    Float3Ebo f3e = gpucc_make_f3ebo(5);
    if (std::fabs(f3e.x - 5.25f) > 1e-5f || std::fabs(f3e.y - 6.5f) > 1e-5f || std::fabs(f3e.z - 7.75f) > 1e-5f) return 6;

    EmptyMemFloat emf = gpucc_make_emf(4);
    if (std::fabs(emf.x - 6.25f) > 1e-5f || std::fabs(emf.y - 8.5f) > 1e-5f) return 7;

    PureFloatU pfu = gpucc_make_pfu(4);
    if (std::fabs(pfu.a - 10.75f) > 1e-5f) return 8;

    MixedFloatU mfu = gpucc_make_mfu(4);
    if (std::fabs(mfu.b - 15.25) > 1e-9) return 9;

    // Direction B: gpucc-ir caller -> g++ -O2 callee
    if (std::fabs(gpucc_consume_gxx_m8(4) - (29.0 + 4.25 * 100.0)) > 1e-5) return 11;
    if (std::fabs(gpucc_consume_gxx_m8r(4) - (6.5 * 100.0 + 4.0)) > 1e-5) return 12;
    if (std::fabs(gpucc_consume_gxx_m16(4) - ((double)(2000043L) + 7.25 * 1000.0)) > 1e-6) return 13;
    if (std::fabs(gpucc_consume_gxx_m16r(4) - (17.0 * 1000.0 + (double)(-2799999L))) > 1e-6) return 14;
    // gxx_make_f3(4) = (4.5, 6.75, 1.75) -> 4.5*2 + 6.75*4 + 1.75*8 = 9 + 27 + 14 = 50
    if (std::fabs(gpucc_consume_gxx_f3(4) - 50.0f) > 1e-5f) return 15;
    // gxx_make_f3ebo(2) = (2.5, 5.0, 7.5) -> 2.5 + 10 + 30 = 42.5
    if (std::fabs(gpucc_consume_gxx_f3ebo(2) - 42.5f) > 1e-5f) return 16;
    // gxx_make_emf(4) = (4.0, 7.0) -> 8 + 28 = 36
    if (std::fabs(gpucc_consume_gxx_emf(4) - 36.0f) > 1e-5f) return 17;
    // gxx_make_pfu(4) = 6.25 -> 12.5
    if (std::fabs(gpucc_consume_gxx_pfu(4) - 12.5f) > 1e-5f) return 18;
    // gxx_make_mfu(4) = 9.5 -> 19.0
    if (std::fabs(gpucc_consume_gxx_mfu(4) - 19.0) > 1e-9) return 19;

    // Passthrough round-trip:
    Float3 pf3 = gpucc_passthrough_f3(4);
    if (std::fabs(pf3.x - 5.5f) > 1e-5f || std::fabs(pf3.y - 8.75f) > 1e-5f || std::fabs(pf3.z - 4.75f) > 1e-5f) return 21;
    Mixed16 pm16 = gpucc_passthrough_m16(4);
    if (pm16.a != 2000143L || std::fabs(pm16.b - 7.75) > 1e-9) return 22;
    Mixed16Rev pm16r = gpucc_passthrough_m16r(4);
    if (std::fabs(pm16r.a - 18.5) > 1e-9 || pm16r.b != -2799799L) return 23;

    std::printf("TRAP1_MIXED_AND_HFA_ABI_OK\n");
    return 0;
}}
"#
    );

    let dir = common::scratch_dir("redteam_trap1_abi");

    // 2. Live host (ARM64) bidirectional execution against `g++ -O2`:
    if let Some(gxx) = host_gxx_or_skip(test) {
        let gpucc_host_obj = dir.join("trap1_host_gpucc.o");
        fs::write(
            &gpucc_host_obj,
            if host_target_arch() == TargetArch::X86_64 {
                &x86_obj_bytes
            } else {
                &arm_obj_bytes
            },
        )
        .unwrap();
        let gxx_host_obj =
            gxx_compile_obj(&gxx, &dir, "trap1_host_gxx", &driver_cpp, &["-O2", "-Wall"]);
        let out = gxx_link_and_run_host(
            &gxx,
            &dir,
            "trap1_host_bin",
            &[&gxx_host_obj, &gpucc_host_obj],
            &[],
        );
        assert!(out.contains("TRAP1_MIXED_AND_HFA_ABI_OK"), "{out}");
    }

    // 3. Live SysV AMD64 (`x86_64-unknown-linux-gnu-g++ -O2` + `qemu-x86_64`) bidirectional execution!
    if let Some(x86_env) = try_x86_64_env() {
        let gpucc_x86_obj = dir.join("trap1_x86_gpucc.o");
        fs::write(&gpucc_x86_obj, &x86_obj_bytes).unwrap();
        let gxx_x86_obj = gxx_compile_obj(
            &x86_env.gxx,
            &dir,
            "trap1_x86_gxx",
            &driver_cpp,
            &["-O2", "-Wall"],
        );
        let out = x86_link_and_run(
            &x86_env,
            &dir,
            "trap1_x86_bin",
            &[&gxx_x86_obj, &gpucc_x86_obj],
            &[],
            None,
        );
        assert!(out.contains("TRAP1_MIXED_AND_HFA_ABI_OK"), "{out}");
    } else {
        common::skip_note(test, "x86_64 cross-g++ / qemu-x86_64 unavailable");
    }

    let _ = fs::remove_dir_all(&dir);
}

// =============================================================================================
// TRAP 2: NRVO Alias Clobber When Another Return Path Returns a Prvalue / Different Expression!
// =============================================================================================

#[test]
fn trap2_nrvo_alias_clobber_and_prvalue_return_paths_match_gxx_o2() {
    let test = "trap2_nrvo_alias_clobber_and_prvalue_return_paths_match_gxx_o2";

    let nrvo_trap_cpp = r#"
extern "C" void ev_nrvo_trap(int code);

struct Widget {
    int v;
    int magic;
    Widget(int x) : v(x), magic(0x5A5A) { ev_nrvo_trap(1000 + v); }
    Widget(const Widget& o) : v(o.v + 100), magic(o.magic) {
        ev_nrvo_trap(o.magic == 0x5A5A ? (2000 + v) : 9991);
    }
    Widget(Widget&& o) : v(o.v + 200), magic(o.magic) {
        ev_nrvo_trap(o.magic == 0x5A5A ? (3000 + v) : 9992);
        o.v += 50;
    }
    ~Widget() {
        ev_nrvo_trap(magic == 0x5A5A ? (4000 + v) : 8888);
        magic = 0xDEAD;
        v = -777;
    }
};

// Classic Trap 2: if `a` were wrongly NRVO-aliased to `*__sret`, `cond == 1` would construct
// `Widget(99)` over `*__sret` AND THEN run `a.~Widget()` on `*__sret`, destroying `Widget(99)`!
Widget choose(int cond) {
    Widget a(10);
    if (cond == 1) return Widget(99);
    return a;
}

// Prvalue reading `a.v` before `a` is destroyed:
Widget choose_from_a(int cond) {
    Widget a(10);
    if (cond == 1) return Widget(a.v + 89);
    return a;
}

// Member-shadowing trap: `if (cond == 1) return a;` returns `this->a`, while `Widget a(99); return a;`
// below declares a local `a` shadowing `this->a`!
struct Holder {
    Widget a;
    Holder(int x) : a(x) {}
    Widget shadow_choose(int cond) {
        if (cond == 1) return a;
        Widget a(77);
        return a;
    }
};

// C++17 ternary prvalue return `return cond ? Widget(10) : Widget(99);`!
Widget choose_ternary_prvalue(int cond) {
    return cond ? Widget(10) : Widget(99);
}

// Non-movable, non-copyable RAII class returned via C++17 ternary prvalue guaranteed copy elision!
struct NonMovable {
    int v;
    int magic;
    NonMovable(int x) : v(x), magic(0x5A5A) { ev_nrvo_trap(6000 + v); }
    NonMovable(const NonMovable&) = delete;
    NonMovable(NonMovable&&) = delete;
    ~NonMovable() {
        ev_nrvo_trap(magic == 0x5A5A ? (7000 + v) : 8888);
        magic = 0xDEAD;
    }
};

NonMovable make_nonmovable_ternary(int cond) {
    return cond ? NonMovable(31) : NonMovable(42);
}

int run_trap2_case(int which) {
    if (which == 0) {
        Widget r = choose(1);
        ev_nrvo_trap(r.magic == 0x5A5A ? (5000 + r.v) : 9999);
        return r.v;
    }
    if (which == 1) {
        Widget r = choose(0);
        ev_nrvo_trap(r.magic == 0x5A5A ? (5000 + r.v) : 9999);
        return r.v;
    }
    if (which == 2) {
        Widget r = choose_from_a(1);
        ev_nrvo_trap(r.magic == 0x5A5A ? (5000 + r.v) : 9999);
        return r.v;
    }
    if (which == 3) {
        Holder h(15);
        Widget r = h.shadow_choose(1);
        ev_nrvo_trap(r.magic == 0x5A5A ? (5000 + r.v) : 9999);
        return r.v;
    }
    if (which == 4) {
        Holder h(15);
        Widget r = h.shadow_choose(0);
        ev_nrvo_trap(r.magic == 0x5A5A ? (5000 + r.v) : 9999);
        return r.v;
    }
    if (which == 5) {
        Widget r = choose_ternary_prvalue(1);
        ev_nrvo_trap(r.magic == 0x5A5A ? (5000 + r.v) : 9999);
        return r.v;
    }
    if (which == 6) {
        Widget r = choose_ternary_prvalue(0);
        ev_nrvo_trap(r.magic == 0x5A5A ? (5000 + r.v) : 9999);
        return r.v;
    }
    if (which == 7) {
        NonMovable nm = make_nonmovable_ternary(1);
        const NonMovable& ref = false ? NonMovable(51) : NonMovable(62);
        ev_nrvo_trap(5500 + nm.v + ref.v);
        return nm.v + ref.v;
    }
    // Zero-copy lvalue ternary `(cond ? a : b).v += 5;` (`[expr.cond]/4`):
    Widget a(10);
    Widget b(20);
    (true ? a : b).v += 5;
    (false ? a : b).v += 7;
    return a.v * 100 + b.v;
}
"#;

    let gpucc_bytes = compile_to_target(
        &[("trap2.cpp", nrvo_trap_cpp)],
        host_target_arch(),
        &SequentialBackend,
    )
    .expect("compile trap2.cpp");
    assert!(!gpucc_bytes.is_empty());

    let Some(gxx) = host_gxx_or_skip(test) else {
        return;
    };
    let dir = common::scratch_dir("redteam_trap2_nrvo");
    let gpucc_obj = dir.join("trap2_gpucc.o");
    fs::write(&gpucc_obj, &gpucc_bytes).unwrap();
    let gxx_obj = gxx_compile_obj(&gxx, &dir, "trap2_gxx", nrvo_trap_cpp, &["-O2"]);

    let drv = r#"
#include <cstdio>
#include <vector>
static std::vector<int> g_ev;
extern "C" void ev_nrvo_trap(int code) { g_ev.push_back(code); }
int run_trap2_case(int which);
int main() {
    for (int i = 0; i <= 8; ++i) {
        g_ev.clear();
        int v = run_trap2_case(i);
        std::printf("case %d => %d:", i, v);
        for (int e : g_ev) std::printf(" %d", e);
        std::printf("\n");
    }
    return 0;
}
"#;
    let drv_obj = gxx_compile_obj(&gxx, &dir, "trap2_drv", drv, &["-O2"]);
    let gpucc_out =
        gxx_link_and_run_host(&gxx, &dir, "trap2_gpucc_bin", &[&drv_obj, &gpucc_obj], &[]);
    let gxx_out = gxx_link_and_run_host(&gxx, &dir, "trap2_gxx_bin", &[&drv_obj, &gxx_obj], &[]);
    assert_eq!(
        gpucc_out, gxx_out,
        "TRAP 2 mismatch vs g++ -O2!\ngpucc:\n{gpucc_out}\ng++:\n{gxx_out}"
    );
    assert!(!gpucc_out.contains("8888") && !gpucc_out.contains("999"));
    let _ = fs::remove_dir_all(&dir);
}

// =============================================================================================
// TRAP 3: Short-Circuit (`&&`, `||`, `?:`) Conditional Temporary Destruction (`[class.temporary]`)
// =============================================================================================

#[test]
fn trap3_short_circuit_conditional_temporary_destruction_matches_gxx_o2() {
    let test = "trap3_short_circuit_conditional_temporary_destruction_matches_gxx_o2";

    let sc_temp_cpp = r#"
extern "C" void ev_sc(int code);

struct Temp {
    int val;
    int alive;
    Temp(int v) : val(v), alive(0xBEEF) { ev_sc(1000 + val); }
    ~Temp() {
        ev_sc(alive == 0xBEEF ? (2000 + val) : 8888);
        alive = 0xDEAD;
        val = -999;
    }
    int get() const {
        ev_sc(alive == 0xBEEF ? (3000 + val) : 9999);
        return val;
    }
    bool ok() const {
        ev_sc(alive == 0xBEEF ? (4000 + val) : 9999);
        return val > 0;
    }
    const int* ptr() const {
        return &val;
    }
};

int observe_int(int x) {
    ev_sc(5000 + x);
    return x;
}

int deref_during_full_expr(const int* p) {
    // Must read LIVE `Temp::val`, BEFORE `~Temp()` poisons `val = -999` at the end of the full-expression!
    int v = *p;
    ev_sc(v >= 0 ? (6000 + v) : 7777);
    return v;
}

int observe_bool(bool b) {
    ev_sc(b ? 5501 : 5500);
    return b ? 1 : 0;
}

int run_trap3_case(int which) {
    if (which == 0) {
        int v1 = true ? Temp(1).get() : Temp(2).get();
        ev_sc(901);
        int v2 = false ? Temp(1).get() : Temp(2).get();
        ev_sc(902);
        return v1 * 10 + v2;
    }
    if (which == 1) {
        bool t = true;
        bool f = false;
        bool b1 = t || Temp(3).ok();
        ev_sc(911);
        bool b2 = f || Temp(3).ok();
        ev_sc(912);
        bool b3 = f && Temp(4).ok();
        ev_sc(913);
        bool b4 = t && Temp(4).ok();
        ev_sc(914);
        return (b1 ? 1 : 0) + (b2 ? 2 : 0) + (b3 ? 4 : 0) + (b4 ? 8 : 0);
    }
    if (which == 2) {
        // `[class.temporary]/4`: conditional temporary inside `?:` MUST stay alive until the
        // enclosing full-expression (`deref_during_full_expr(...)` + `Temp(9).get()`) finishes!
        int a = deref_during_full_expr(true ? Temp(11).ptr() : Temp(12).ptr()) + Temp(9).get();
        ev_sc(921);
        int b = deref_during_full_expr(false ? Temp(11).ptr() : Temp(12).ptr()) + Temp(9).get();
        ev_sc(922);
        return a * 100 + b;
    }
    // Nested short-circuit `||` + `&&` inside an outer call `observe_bool(...)`:
    int acc = 0;
    for (int mask = 0; mask < 4; ++mask) {
        bool f1 = (mask & 1) != 0;
        bool f2 = (mask & 2) != 0;
        acc += observe_bool((f1 || Temp(21).ok()) && (f2 ? Temp(22).ok() : Temp(0).ok()));
        ev_sc(930 + mask);
    }
    return acc;
}
"#;

    let gpucc_bytes = compile_to_target(
        &[("trap3.cpp", sc_temp_cpp)],
        host_target_arch(),
        &SequentialBackend,
    )
    .expect("compile trap3.cpp");
    assert!(!gpucc_bytes.is_empty());

    let Some(gxx) = host_gxx_or_skip(test) else {
        return;
    };
    let dir = common::scratch_dir("redteam_trap3_sctemp");
    let gpucc_obj = dir.join("trap3_gpucc.o");
    fs::write(&gpucc_obj, &gpucc_bytes).unwrap();
    let gxx_obj = gxx_compile_obj(&gxx, &dir, "trap3_gxx", sc_temp_cpp, &["-O2"]);

    let drv = r#"
#include <cstdio>
#include <vector>
static std::vector<int> g_ev;
extern "C" void ev_sc(int code) { g_ev.push_back(code); }
int run_trap3_case(int which);
int main() {
    for (int i = 0; i <= 3; ++i) {
        g_ev.clear();
        int v = run_trap3_case(i);
        std::printf("case %d => %d:", i, v);
        for (int e : g_ev) std::printf(" %d", e);
        std::printf("\n");
    }
    return 0;
}
"#;
    let drv_obj = gxx_compile_obj(&gxx, &dir, "trap3_drv", drv, &["-O2"]);
    let gpucc_out =
        gxx_link_and_run_host(&gxx, &dir, "trap3_gpucc_bin", &[&drv_obj, &gpucc_obj], &[]);
    let gxx_out = gxx_link_and_run_host(&gxx, &dir, "trap3_gxx_bin", &[&drv_obj, &gxx_obj], &[]);
    assert_eq!(
        gpucc_out, gxx_out,
        "TRAP 3 short-circuit temporary trace mismatch vs g++ -O2!\ngpucc:\n{gpucc_out}\ng++:\n{gxx_out}"
    );
    assert!(!gpucc_out.contains("8888") && !gpucc_out.contains("7777") && !gpucc_out.contains("9999"));
    let _ = fs::remove_dir_all(&dir);
}

// =============================================================================================
// TRAP 4: Vtable `vptr` Reset During Base Construction/Destruction & `-fPIC` (`-pie` + `-shared`)
// =============================================================================================

#[test]
fn trap4_vptr_reset_during_base_cdtor_and_fpic_pie_shared_relocation() {
    let test = "trap4_vptr_reset_during_base_cdtor_and_fpic_pie_shared_relocation";

    let vptr_cdtor_cpp = r#"
extern "C" void ev_cdtor(int code);

struct Base;
int call_tag_indirect(const Base* b);

struct MemberSpy {
    const Base* owner;
    int id;
    MemberSpy(const Base* o, int i) : owner(o), id(i) {
        ev_cdtor(7000 + id * 10 + call_tag_indirect(owner));
    }
    ~MemberSpy() {
        ev_cdtor(8000 + id * 10 + call_tag_indirect(owner));
    }
};

struct Base {
    int b_val;
    Base(int b) : b_val(b) {
        // During Base(), `this->__vptr` MUST point to `Base`'s vtable (`tag() == 1`), NOT Derived's!
        ev_cdtor(1000 + this->tag() * 10 + call_tag_indirect(this));
    }
    virtual ~Base() {
        // During ~Base() (after ~Derived() finished!), `this->__vptr` MUST be reset to `Base`'s vtable (`tag() == 1`)!
        ev_cdtor(4000 + this->tag() * 10 + call_tag_indirect(this));
    }
    virtual int tag() const { return 1; }
    virtual int eval(int x) const { return x + b_val; }
};

int call_tag_indirect(const Base* b) {
    return b->tag();
}

struct Derived : Base {
    MemberSpy spy;
    int d_val;
    Derived(int b, int d) : Base(b), spy(this, 1), d_val(d) {
        ev_cdtor(2000 + this->tag() * 10 + call_tag_indirect(this));
    }
    ~Derived() override {
        ev_cdtor(3000 + this->tag() * 10 + call_tag_indirect(this));
    }
    int tag() const override { return 2; }
    int eval(int x) const override { return x * d_val + b_val; }
};

struct Leaf final : Derived {
    MemberSpy leaf_spy;
    Leaf(int b, int d) : Derived(b, d), leaf_spy(this, 2) {
        ev_cdtor(2500 + this->tag() * 10 + call_tag_indirect(this));
    }
    ~Leaf() override {
        ev_cdtor(2600 + this->tag() * 10 + call_tag_indirect(this));
    }
    int tag() const override { return 3; }
    int eval(int x) const override { return (x + b_val) * d_val + 100; }
};

extern "C" int run_vptr_cdtor_and_pic_entry(int x) {
    int out = 0;
    {
        Leaf lf(4, 5);
        const Base* bp = &lf;
        out += bp->tag() * 1000 + bp->eval(x);
    }
    return out;
}
"#;

    let emit_pic_elf = |arch: TargetArch| -> Vec<u8> {
        let pipe = compile_pipeline_for_target(&[("trap4.cpp", vptr_cdtor_cpp)], arch, &SequentialBackend)
            .expect("compile trap4 pipeline").into_mir_pipeline();
        let opts = EmitOptions {
            freestanding: false,
            pic: true,
            gpu_arch: "sm_90".to_string(),
        };
        emit_target_artifact_with_options(&pipe, arch, &opts).expect("emit PIC ELF")
    };

    let arm_pic = emit_pic_elf(TargetArch::AArch64);
    let x86_pic = emit_pic_elf(TargetArch::X86_64);
    assert_eq!(common::parse_elf64(&arm_pic).e_machine, common::EM_AARCH64);
    assert_eq!(common::parse_elf64(&x86_pic).e_machine, common::EM_X86_64);

    let drv_cpp = r#"
#include <cstdio>
#include <vector>
static std::vector<int> g_ev;
extern "C" void ev_cdtor(int code) { g_ev.push_back(code); }
extern "C" int run_vptr_cdtor_and_pic_entry(int x);
int main() {
    g_ev.clear();
    int v = run_vptr_cdtor_and_pic_entry(6);
    std::printf("res=%d:", v);
    for (int e : g_ev) std::printf(" %d", e);
    std::printf("\n");
    return 0;
}
"#;

    let dir = common::scratch_dir("redteam_trap4_pic_vptr");

    if let Some(gxx) = host_gxx_or_skip(test) {
        let gpucc_pic_obj = dir.join("trap4_gpucc_pic.o");
        fs::write(
            &gpucc_pic_obj,
            if host_target_arch() == TargetArch::X86_64 {
                &x86_pic
            } else {
                &arm_pic
            },
        )
        .unwrap();
        let gxx_ref_obj =
            gxx_compile_obj(&gxx, &dir, "trap4_gxx_ref", vptr_cdtor_cpp, &["-O2", "-fPIC"]);
        let drv_obj = gxx_compile_obj(&gxx, &dir, "trap4_drv", drv_cpp, &["-O2", "-fPIE"]);

        // 1. Link as `-pie` executable and compare trace event-for-event against `g++ -O2`!
        let gpucc_pie_out = gxx_link_and_run_host(
            &gxx,
            &dir,
            "trap4_gpucc_pie",
            &[&drv_obj, &gpucc_pic_obj],
            &["-pie"],
        );
        let gxx_pie_out = gxx_link_and_run_host(
            &gxx,
            &dir,
            "trap4_gxx_pie",
            &[&drv_obj, &gxx_ref_obj],
            &["-pie"],
        );
        assert_eq!(
            gpucc_pie_out, gxx_pie_out,
            "TRAP 4 (-pie) vptr construction/destruction trace mismatch vs g++ -O2!\ngpucc:\n{gpucc_pie_out}\ng++:\n{gxx_pie_out}"
        );

        // 2. Link `gpucc_pic_obj` into a real `-shared` `.so` DSO and link a `-pie` driver against it!
        let so_path = dir.join("libtrap4_gpucc.so");
        let build_so = Command::new(&gxx)
            .arg("-shared")
            .arg(&gpucc_pic_obj)
            .arg("-o")
            .arg(&so_path)
            .output()
            .expect("link -shared .so");
        assert!(
            build_so.status.success(),
            "g++ -shared failed:\n{}",
            String::from_utf8_lossy(&build_so.stderr)
        );
        let rpath_flag = format!("-Wl,-rpath,{}", dir.display());
        let gpucc_so_out = gxx_link_and_run_host(
            &gxx,
            &dir,
            "trap4_gpucc_so_bin",
            &[&drv_obj, &so_path],
            &["-pie", &rpath_flag],
        );
        assert_eq!(gpucc_so_out, gxx_pie_out);
    }

    // 3. Also test x86-64 `-fPIC` linked as `-pie` AND `-shared` `.so` under `qemu-x86_64`!
    if let Some(x86_env) = try_x86_64_env() {
        let gpucc_x86_obj = dir.join("trap4_x86_gpucc_pic.o");
        fs::write(&gpucc_x86_obj, &x86_pic).unwrap();
        let gxx_x86_ref = gxx_compile_obj(
            &x86_env.gxx,
            &dir,
            "trap4_x86_gxx_ref",
            vptr_cdtor_cpp,
            &["-O2", "-fPIC"],
        );
        let drv_x86_obj =
            gxx_compile_obj(&x86_env.gxx, &dir, "trap4_x86_drv", drv_cpp, &["-O2", "-fPIE"]);

        let x86_pie_gpucc = x86_link_and_run(
            &x86_env,
            &dir,
            "trap4_x86_gpucc_pie",
            &[&drv_x86_obj, &gpucc_x86_obj],
            &["-pie"],
            None,
        );
        let x86_pie_gxx = x86_link_and_run(
            &x86_env,
            &dir,
            "trap4_x86_gxx_pie",
            &[&drv_x86_obj, &gxx_x86_ref],
            &["-pie"],
            None,
        );
        assert_eq!(x86_pie_gpucc, x86_pie_gxx);

        let x86_so = dir.join("libtrap4_x86_gpucc.so");
        let build_x86_so = Command::new(&x86_env.gxx)
            .arg("-shared")
            .arg(&gpucc_x86_obj)
            .arg("-o")
            .arg(&x86_so)
            .output()
            .expect("x86_64 g++ -shared");
        assert!(
            build_x86_so.status.success(),
            "x86_64 g++ -shared failed:\n{}",
            String::from_utf8_lossy(&build_x86_so.stderr)
        );
        let x86_so_out = x86_link_and_run(
            &x86_env,
            &dir,
            "trap4_x86_so_bin",
            &[&drv_x86_obj, &x86_so],
            &["-pie"],
            Some(&dir),
        );
        assert_eq!(x86_so_out, x86_pie_gxx);
    }

    let _ = fs::remove_dir_all(&dir);
}

// =============================================================================================
// TRAP 5: Multi-Instantiation Templated `__global__` Kernel Launches in One `.cu` TU
//         (`kern<int, 3><<<1, 16>>>` + `kern<double, 5><<<1, 16>>>`)
// =============================================================================================

#[test]
fn trap5_multi_instantiation_templated_global_kernels_in_one_cu_tu() {
    let test = "trap5_multi_instantiation_templated_global_kernels_in_one_cu_tu";

    let cu_src = r#"
extern "C" int printf(const char* fmt, int a, int b);

template<typename T, int SCALE>
__host__ __device__ constexpr T transform_val(T x, int idx) {
    return x * (T)SCALE + (T)(idx + 1);
}

template<typename T, int SCALE>
__global__ void kern(T* data) {
    __shared__ T s_buf[16];
    int tid = threadIdx.x;
    s_buf[tid] = transform_val<T, SCALE>(data[tid], tid);
    __syncthreads();
    // Reverse-neighbor combine across shared memory:
    data[tid] = s_buf[tid] + s_buf[15 - tid];
}

int main() {
    constexpr int N = 16;
    int h_i[N];
    double h_d[N];
    for (int i = 0; i < N; ++i) {
        h_i[i] = i + 2;
        h_d[i] = (double)(i + 1) * 0.5;
    }

    int* d_i = nullptr;
    double* d_d = nullptr;
    if (cudaMalloc(&d_i, N * sizeof(int)) != 0) return 10;
    if (cudaMalloc(&d_d, N * sizeof(double)) != 0) return 11;

    cudaMemcpy(d_i, h_i, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_d, h_d, N * sizeof(double), cudaMemcpyHostToDevice);

    kern<int, 3><<<1, 16>>>(d_i);
    kern<double, 5><<<1, 16>>>(d_d);
    if (cudaDeviceSynchronize() != 0) return 20;

    cudaMemcpy(h_i, d_i, N * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_d, d_d, N * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(d_i);
    cudaFree(d_d);

    for (int i = 0; i < N; ++i) {
        int s_i = (i + 2) * 3 + (i + 1);
        int s_rev = ((15 - i) + 2) * 3 + ((15 - i) + 1);
        if (h_i[i] != s_i + s_rev) return 30 + i;

        double d_a = ((double)(i + 1) * 0.5) * 5.0 + (double)(i + 1);
        double d_b = ((double)((15 - i) + 1) * 0.5) * 5.0 + (double)((15 - i) + 1);
        double diff = h_d[i] - (d_a + d_b);
        if (diff > 1e-9 || diff < -1e-9) return 60 + i;
    }

    printf("TRAP5_MULTI_TEMPLATE_KERNELS_OK i0=%d d0_x2=%d\n", h_i[0], (int)(h_d[0] * 2.0 + 0.5));
    return 0;
}
"#;

    let backend = ParallelCpuBackend::with_threads(4);
    let pipeline = compile_pipeline(&[("multi_kern.cu", cu_src)], &backend)
        .expect("compile multi_kern.cu");
    assert!(pipeline.hir.has_cuda_launches);
    let pipeline = pipeline.into_mir_pipeline();

    let ptx = emit_ptx_module_with_arch(&pipeline.split.device, "sm_121")
        .expect("emit PTX for multi_kern.cu");
    assert!(
        ptx.contains(".visible .entry _Z4kernIiLi3EEvPT_("),
        "missing `kern<int, 3>` entry in PTX:\n{ptx}"
    );
    assert!(
        ptx.contains(".visible .entry _Z4kernIdLi5EEvPT_("),
        "missing `kern<double, 5>` entry in PTX:\n{ptx}"
    );

    let dir = common::scratch_dir("redteam_trap5_multikern");
    let (_, ptx_maj, ptx_min) = ptx_version_for_arch("sm_121");
    let mut fatbin_images = Vec::new();
    if let Some(ptxas) = common::try_ptxas() {
        let cubin = common::assemble_ptx_with(&ptxas, &dir, "multi_kern", &ptx, "sm_121", false);
        fatbin_images.push(FatbinImage::cubin(121, cubin));
    } else {
        common::skip_note(test, "ptxas unavailable - skipping cubin assembly");
    }
    fatbin_images.push(FatbinImage::ptx(121, ptx_maj, ptx_min, ptx.as_bytes()));
    let fatbin_bytes = build_fatbin_container(&fatbin_images, true).expect("build fatbin");

    let cuda_cfg = CudaAbiConfig {
        fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string(),
        module_id: deterministic_cuda_module_id("multi_kern.cu"),
        rdc: false,
        embedded_fatbin_bytes: Some(fatbin_bytes),
        global_embedded_wrapper: false,
        export_constant_shadows: false,
    };

    let arm_obj = emit_cuda_host_elf(&pipeline, TargetArch::AArch64, &cuda_cfg, false, &backend)
        .expect("emit AArch64 CUDA host ELF");
    let x86_obj = emit_cuda_host_elf(&pipeline, TargetArch::X86_64, &cuda_cfg, false, &backend)
        .expect("emit x86-64 CUDA host ELF");
    for bytes in [&arm_obj, &x86_obj] {
        let elf = common::parse_elf64(bytes);
        assert!(elf.defined_symbol("_Z4kernIiLi3EEvPT_").is_some());
        assert!(elf.defined_symbol("_Z4kernIdLi5EEvPT_").is_some());
    }

    if let Some(live) = common::live_gb10() {
        let obj_p = dir.join("multi_kern.o");
        let exe_p = dir.join("multi_kern_bin");
        fs::write(&obj_p, &arm_obj).unwrap();
        let run = common::link_cudart_and_run(&live, &[&obj_p], &exe_p);
        assert_eq!(
            run.code,
            Some(0),
            "live GB10 multi-kernel launch failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
            run.code,
            run.stdout,
            run.stderr
        );
        // s_i(0) = 2*3 + 1 = 7; s_i(15) = 17*3 + 16 = 67 -> 74
        // d(0) = 0.5*5 + 1 = 3.5; d(15) = 8.0*5 + 16 = 56.0 -> 59.5 * 2 = 119
        assert!(
            run.stdout.contains("TRAP5_MULTI_TEMPLATE_KERNELS_OK i0=74 d0_x2=119"),
            "stdout:\n{}",
            run.stdout
        );
    } else {
        common::skip_note(test, "live GB10 unavailable - skipping hardware run");
    }
    let _ = fs::remove_dir_all(&dir);
}

// =============================================================================================
// TRAP 6: `libstdc++` Type-Trait Edge Cases (`cv`-Qualifiers, Self-`__is_base_of`,
//         Inherited Polymorphism / Non-Triviality, Array `cv`-Propagation)
// =============================================================================================

#[test]
fn trap6_libstdcxx_type_trait_cv_qualifiers_and_inherited_polymorphism_match_gxx_o2() {
    let test = "trap6_libstdcxx_type_trait_cv_qualifiers_and_inherited_polymorphism_match_gxx_o2";

    let traits_cpp = r#"
struct Pod {
    int a;
    double b;
};

struct EmptyBase {};
struct EmptyChild : EmptyBase {};
struct EmptyGrandChild : EmptyChild {};

struct PolymorphicEmpty {
    virtual void ping() {}
};

// ONLY `PolyOnlyInBase` declares `virtual`; `DerivedNoVirtualKeyword` has ZERO `virtual`/`override` keywords!
struct PolyOnlyInBase {
    int x;
    virtual int compute() const { return x; }
};
struct DerivedNoVirtualKeyword : PolyOnlyInBase {
    int y;
};
struct GrandDerivedNoVirtualKeyword : DerivedNoVirtualKeyword {
    int z;
};

struct NonTrivCopyBase {
    int x;
    NonTrivCopyBase(int v) : x(v) {}
    NonTrivCopyBase(const NonTrivCopyBase& o) : x(o.x + 1) {}
};
struct DerivedFromNonTrivCopy : NonTrivCopyBase {
    int y;
};

union U {
    int a;
    float b;
};

// 1. `__is_base_of` edge cases:
static_assert(__is_base_of(PolyOnlyInBase, PolyOnlyInBase), "self __is_base_of");
static_assert(__is_base_of(const PolyOnlyInBase, volatile PolyOnlyInBase), "cv self __is_base_of");
static_assert(__is_base_of(const PolyOnlyInBase, volatile DerivedNoVirtualKeyword), "cv __is_base_of");
static_assert(__is_base_of(const volatile PolyOnlyInBase, const GrandDerivedNoVirtualKeyword), "2-hop cv __is_base_of");
static_assert(!__is_base_of(int, int), "__is_base_of(int, int) == false");
static_assert(!__is_base_of(U, U), "__is_base_of(union, union) == false");
static_assert(!__is_base_of(DerivedNoVirtualKeyword, PolyOnlyInBase), "reversed __is_base_of == false");
static_assert(!__is_base_of(PolyOnlyInBase&, DerivedNoVirtualKeyword&), "ref __is_base_of == false");

// 2. Inherited polymorphism & non-triviality when Derived has zero `virtual` keywords of its own:
static_assert(__is_polymorphic(DerivedNoVirtualKeyword), "inherited __is_polymorphic");
static_assert(__is_polymorphic(const volatile GrandDerivedNoVirtualKeyword), "2-hop cv __is_polymorphic");
static_assert(!__is_trivially_copyable(DerivedNoVirtualKeyword), "inherited polymorphic !__is_trivially_copyable");
static_assert(!__is_trivially_copyable(GrandDerivedNoVirtualKeyword), "2-hop inherited !__is_trivially_copyable");
static_assert(!__is_trivial(DerivedNoVirtualKeyword), "inherited polymorphic !__is_trivial");
static_assert(!__is_trivially_copyable(DerivedFromNonTrivCopy), "inherited copy-ctor !__is_trivially_copyable");

// 3. `cv`-qualifiers on `__is_trivially_copyable`, `__is_same`, `__is_empty`, and array typedefs:
static_assert(__is_trivially_copyable(const Pod), "__is_trivially_copyable(const Pod)");
static_assert(__is_trivially_copyable(volatile Pod), "__is_trivially_copyable(volatile Pod)");
static_assert(__is_trivially_copyable(const volatile Pod), "__is_trivially_copyable(const volatile Pod)");
static_assert(!__is_trivially_assignable(const Pod&, const Pod&), "const Pod& not assignable");

static_assert(!__is_same(const int, int), "__is_same(const int, int) == false");
static_assert(__is_same(const volatile int, volatile const int), "cv order canonicalization");
using ConstInt = const int;
using VolInt = volatile int;
static_assert(__is_same(volatile ConstInt, const VolInt), "alias cv order canonicalization");
using IntArr4 = int[4];
static_assert(__is_same(const IntArr4, const int[4]), "cv propagates to array element type");

template<typename T> struct my_remove_const { using type = T; };
template<typename T> struct my_remove_const<const T> { using type = T; };
template<typename T> struct my_remove_volatile { using type = T; };
template<typename T> struct my_remove_volatile<volatile T> { using type = T; };
template<typename T> struct my_remove_cv {
    using type = typename my_remove_volatile<typename my_remove_const<T>::type>::type;
};
template<typename T> struct cv_rank { static constexpr int value = 0; };
template<typename T> struct cv_rank<const T> { static constexpr int value = 1; };
template<typename T> struct cv_rank<volatile T> { static constexpr int value = 2; };
template<typename T> struct cv_rank<const volatile T> { static constexpr int value = 3; };

static_assert(__is_same(typename my_remove_volatile<const volatile int>::type, const int), "remove_volatile on cv");
static_assert(__is_same(typename my_remove_const<volatile const int>::type, volatile int), "remove_const on vc");
static_assert(__is_same(typename my_remove_cv<volatile ConstInt>::type, int), "remove_cv on alias vc");
static_assert(__is_same(typename my_remove_const<const IntArr4>::type, int[4]), "remove_const on const T[N]");
static_assert(cv_rank<volatile ConstInt>::value == 3, "[temp.class.order] cv partial ordering");

static_assert(__is_empty(EmptyBase), "__is_empty(EmptyBase)");
static_assert(__is_empty(EmptyChild), "__is_empty(EmptyChild) under EBO");
static_assert(__is_empty(const volatile EmptyGrandChild), "__is_empty(cv EmptyGrandChild) under EBO");
static_assert(!__is_empty(PolymorphicEmpty), "__is_empty(PolymorphicEmpty) == false (has vptr!)");
static_assert(!__is_empty(DerivedNoVirtualKeyword), "!__is_empty(DerivedNoVirtualKeyword)");

extern "C" int runtime_traits_bitmask() {
    int m = 0;
    if (__is_base_of(PolyOnlyInBase, PolyOnlyInBase)) m |= 1 << 0;
    if (__is_base_of(const PolyOnlyInBase, volatile DerivedNoVirtualKeyword)) m |= 1 << 1;
    if (!__is_base_of(int, int)) m |= 1 << 2;
    if (!__is_base_of(DerivedNoVirtualKeyword, PolyOnlyInBase)) m |= 1 << 3;
    if (__is_polymorphic(DerivedNoVirtualKeyword)) m |= 1 << 4;
    if (!__is_trivially_copyable(DerivedNoVirtualKeyword)) m |= 1 << 5;
    if (__is_trivially_copyable(const Pod)) m |= 1 << 6;
    if (!__is_same(const int, int)) m |= 1 << 7;
    if (__is_same(const volatile int, volatile const int)) m |= 1 << 8;
    if (__is_empty(EmptyChild)) m |= 1 << 9;
    if (!__is_empty(PolymorphicEmpty)) m |= 1 << 10;
    return m;
}
"#;

    let gpucc_bytes = compile_to_target(
        &[("trap6.cpp", traits_cpp)],
        host_target_arch(),
        &SequentialBackend,
    )
    .expect("compile trap6.cpp");
    assert!(!gpucc_bytes.is_empty());

    let Some(gxx) = host_gxx_or_skip(test) else {
        return;
    };
    let dir = common::scratch_dir("redteam_trap6_traits");
    let gpucc_obj = dir.join("trap6_gpucc.o");
    fs::write(&gpucc_obj, &gpucc_bytes).unwrap();
    let gxx_obj = gxx_compile_obj(&gxx, &dir, "trap6_gxx", traits_cpp, &["-O2"]);

    let drv = r#"
#include <cstdio>
extern "C" int runtime_traits_bitmask();
int main() {
    int m = runtime_traits_bitmask();
    std::printf("mask=0x%x\n", m);
    return m == 0x7FF ? 0 : 1;
}
"#;
    let drv_obj = gxx_compile_obj(&gxx, &dir, "trap6_drv", drv, &["-O2"]);
    let gpucc_out =
        gxx_link_and_run_host(&gxx, &dir, "trap6_gpucc_bin", &[&drv_obj, &gpucc_obj], &[]);
    let gxx_out = gxx_link_and_run_host(&gxx, &dir, "trap6_gxx_bin", &[&drv_obj, &gxx_obj], &[]);
    assert_eq!(gpucc_out, gxx_out);
    assert!(gpucc_out.contains("mask=0x7ff"));
    let _ = fs::remove_dir_all(&dir);
}

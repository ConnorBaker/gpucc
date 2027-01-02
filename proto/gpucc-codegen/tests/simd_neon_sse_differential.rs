// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-End 128-Bit SIMD (`MirType::V128`) Differential Hardware & QEMU Verification:
//! 1. Strict `size_of::<MirInst>() == 16` & `CirType::Vector` / `MirType::V128` 16-byte layout invariants,
//!    plus PTX device-function rejection vs mixed host-SIMD + `__global__` `.cu` TUs.
//! 2. OpenCV-style 3x3 Box & 3x3 Sobel sliding-window row filters, AXPY/FMA, masked blend,
//!    all 10 vector lane types (`f32x4`, `f64x2`, `i8x16`, `u8x16`, `i16x8`, `u16x8`, `i32x4`,
//!    `u32x4`, `i64x2`, `u64x2`), vector subscripts, initializers, compound literals,
//!    `__builtin_shufflevector`, 10-vector stack-overflowing ABI calls, and cross-call 16-byte
//!    stack spilling — differentially executed against `gcc -O2` on ARM64 NEON and under
//!    `qemu-x86_64` on x86-64 SSE2/SSE4.1!
//! 3. Clean-room `<arm_neon.h>` preprocessed via `gpucc-preproc` (`.with_nostdlibinc()`) and
//!    compiled via `gpucc-ir`, differentially executed live against `gcc -O2`!
//! 4. Clean-room `<immintrin.h>` / `<smmintrin.h>` / `<emmintrin.h>` / `<xmmintrin.h>`
//!    preprocessed via `gpucc-preproc` (`.with_nostdlibinc()`) and compiled via `gpucc-ir`,
//!    executed live on BOTH ARM64 and x86-64 (`qemu-x86_64` vs `x86_64-unknown-linux-gnu-gcc -O2 -msse4.1`)!

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use crate::common::compile_to_target;
use gpucc_algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_fe::cir_fe::{FrontendLangOpts, Standard, parse_tu};
use gpucc_fe::compile_pipeline_for_target;
use gpucc_ir::TargetArch;
use gpucc_ir::mir::{MirInst, MirType};
use gpucc_preproc::{LangMode, PreprocConfig, PreprocTarget, Preprocessor};

const NIX_X86_64_GCC_FALLBACKS: &[&str] = &[
    "/nix/store/cmkz5gp9m4980iml79w9r7ny0bkgz2yr-x86_64-unknown-linux-gnu-gcc-wrapper-16.2.0/bin/x86_64-unknown-linux-gnu-gcc",
];
const NIX_QEMU_X86_64_FALLBACKS: &[&str] = &[
    "/nix/store/jw0rvjfhssxd0dwhzvvgfpd6arp5p1a0-qemu-for-vm-tests-11.1.2/bin/qemu-x86_64",
];

#[derive(Clone)]
struct X86SimdRunner {
    cc: PathBuf,
    qemu: Option<PathBuf>, // `None` when running natively on an `x86_64` Linux host
}

fn find_exec(env_key: &str, names: &[&str], fallbacks: &[&str]) -> Option<PathBuf> {
    if common::pure_sandbox() {
        return None;
    }
    if let Some(val) = std::env::var_os(env_key) {
        let p = PathBuf::from(val);
        if p.is_file() {
            return Some(p);
        }
    }
    for &n in names {
        if let Some(p) = common::tool_on_path(n) {
            return Some(p);
        }
    }
    for &fb in fallbacks {
        let p = PathBuf::from(fb);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn detect_x86_64_runner() -> Option<X86SimdRunner> {
    if common::pure_sandbox() {
        return None;
    }
    static RUNNER: OnceLock<Option<X86SimdRunner>> = OnceLock::new();
    RUNNER
        .get_or_init(|| {
            if cfg!(target_arch = "x86_64") {
                let cc = common::host_tool("gcc")?;
                return Some(X86SimdRunner { cc, qemu: None });
            }
            let cc = find_exec(
                "GPUCC_X86_64_CC",
                &["x86_64-unknown-linux-gnu-gcc", "x86_64-linux-gnu-gcc"],
                NIX_X86_64_GCC_FALLBACKS,
            )?;
            let qemu = find_exec(
                "GPUCC_QEMU_X86_64",
                &["qemu-x86_64", "qemu-x86_64-static"],
                NIX_QEMU_X86_64_FALLBACKS,
            )?;

            let dir = common::scratch_dir("simd_x86_probe_once");
            let probe_c = dir.join("probe.c");
            let probe_exe = dir.join("probe");
            fs::write(&probe_c, "int main(void) { return 0; }\n").ok()?;
            let ok_build = Command::new(&cc)
                .args(["-O2", "-msse4.1"])
                .arg(&probe_c)
                .arg("-o")
                .arg(&probe_exe)
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            let ok_run = ok_build
                && Command::new(&qemu)
                    .arg(&probe_exe)
                    .output()
                    .map(|o| o.status.success())
                    .unwrap_or(false);
            let _ = fs::remove_dir_all(&dir);
            ok_run.then_some(X86SimdRunner {
                cc,
                qemu: Some(qemu),
            })
        })
        .clone()
}

impl X86SimdRunner {
    fn link_and_run(&self, inputs: &[&Path], extra_flags: &[&str], exe: &Path) -> String {
        let mut link = Command::new(&self.cc);
        link.args(extra_flags);
        for inp in inputs {
            link.arg(inp);
        }
        link.arg("-o").arg(exe);
        let link_out = link.output().expect("invoke x86_64 gcc");
        assert!(
            link_out.status.success(),
            "x86_64 gcc link failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&link_out.stdout),
            String::from_utf8_lossy(&link_out.stderr)
        );
        let run_out = match &self.qemu {
            Some(q) => Command::new(q).arg(exe).output().expect("invoke qemu-x86_64"),
            None => Command::new(exe).output().expect("execute x86_64 binary"),
        };
        assert!(
            run_out.status.success(),
            "x86_64 execution failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
            run_out.status.code(),
            String::from_utf8_lossy(&run_out.stdout),
            String::from_utf8_lossy(&run_out.stderr)
        );
        String::from_utf8_lossy(&run_out.stdout).into_owned()
    }
}

fn preprocess_cleanroom(target: PreprocTarget, src: &str, filename: &str) -> String {
    let cfg = PreprocConfig::new(target, LangMode::C11).with_nostdlibinc();
    let pp = Preprocessor::with_new_cache(cfg);
    pp.preprocess_str(src, Path::new(filename))
        .unwrap_or_else(|e| panic!("clean-room preprocess of `{filename}` failed: {e:?}"))
        .text
}

#[test]
fn mir_inst_16_byte_invariant_vector_layouts_and_ptx_rejection() {
    assert_eq!(
        std::mem::size_of::<MirInst>(),
        16,
        "MirInst MUST remain strictly 16 bytes"
    );
    assert_eq!(MirType::V128.byte_size(), 16);

    for (elem, lanes) in [
        ("signed char", 16),
        ("unsigned char", 16),
        ("short", 8),
        ("unsigned short", 8),
        ("int", 4),
        ("unsigned int", 4),
        ("long", 2),
        ("unsigned long", 2),
        ("float", 4),
        ("double", 2),
    ] {
        let src = format!(
            "typedef {elem} V __attribute__((vector_size(16))); V pass(V v, {elem} x) {{return v;}}"
        );
        let parsed = gpucc_algebra::cpu_parse_tu(src.as_bytes());
        let mut cir = parse_tu(
            parsed.as_view(src.as_bytes()),
            FrontendLangOpts::c(TargetArch::AArch64, Standard::Gnu11),
        )
        .unwrap();
        let mut params = cir.arena.vars.iter().filter(|v| v.is_param);
        let ty = params.next().unwrap().ty;
        let scalar = params.next().unwrap().ty;
        assert!(cir.types.is_vector(ty));
        assert_eq!(ty, cir.types.intern_vector(scalar, lanes));
        assert_eq!(cir.types.size_of(ty), 16);
        assert_eq!(cir.types.align_of(ty), 16);
        let mir = cir.lower(&SequentialBackend).unwrap().mir;
        assert_eq!(mir.funcs[0].param_tys[0], MirType::V128);
        assert_eq!(mir.funcs[0].ret_ty, MirType::V128);
    }

    // Reject non-16-byte `vector_size(32)` with a clean diagnostic.
    let bad_vec = "typedef float v8sf __attribute__((vector_size(32)));\nint f(void) { return 0; }\n";
    let err = compile_to_target(&[("bad.c", bad_vec)], TargetArch::AArch64, &SequentialBackend)
        .expect_err("vector_size(32) should be rejected");
    assert!(err.contains("vector_size(32)"), "unexpected error: {err}");

    // Mixed `.cu` TU: host SIMD function + `__global__` scalar CUDA kernel splits cleanly so PTX succeeds!
    let mixed_cu = r#"
typedef float v4sf __attribute__((vector_size(16)));
v4sf host_simd_add(v4sf a, v4sf b) { return a + b; }
__global__ void dev_kern(float *out, float x) {
    int i = threadIdx.x;
    out[i] = x + 1.0f;
}
"#;
    let ptx = compile_to_target(&[("mixed.cu", mixed_cu)], TargetArch::Ptx, &SequentialBackend)
        .expect("mixed host-SIMD + device kernel PTX emission must succeed");
    assert!(String::from_utf8_lossy(&ptx).contains(".visible .entry dev_kern"));

    // Direct `V128` inside a `__device__` function is cleanly rejected by `codegen_ptx`.
    let dev_simd = r#"
typedef float v4sf __attribute__((vector_size(16)));
__device__ void bad_dev(float *p) {
    v4sf a = { 1.0f, 2.0f, 3.0f, 4.0f };
    p[0] = a[0];
}
"#;
    let ptx_err = compile_to_target(&[("dev_simd.cu", dev_simd)], TargetArch::Ptx, &SequentialBackend)
        .expect_err("V128 in __device__ function must be rejected on PTX");
    assert!(ptx_err.contains("V128"), "unexpected PTX error: {ptx_err}");
}

/// Portable GNU `vector_size(16)` kernel suite compiled by BOTH `gpucc-ir` and `gcc -O2`!
const GNU_VECTOR_KERNELS_C: &str = r#"
typedef float              v4sf   __attribute__((vector_size(16)));
typedef float              v4sf_u __attribute__((vector_size(16), aligned(1)));
typedef double             v2df   __attribute__((vector_size(16)));
typedef signed char        v16qi  __attribute__((vector_size(16)));
typedef unsigned char      v16qu  __attribute__((vector_size(16)));
typedef short              v8hi   __attribute__((vector_size(16)));
typedef unsigned short     v8hu   __attribute__((vector_size(16)));
typedef int                v4si   __attribute__((vector_size(16)));
typedef unsigned int       v4su   __attribute__((vector_size(16)));
typedef long long          v2di   __attribute__((vector_size(16)));
typedef unsigned long long v2du   __attribute__((vector_size(16)));

static const v4sf G_SOBEL_SCALE = { 0.25f, 0.25f, 0.25f, 0.25f };

extern int ext_clobber_callback(int tag);

/* 1. OpenCV-style 3x3 Box + Horizontal Sobel Row Filter (unaligned sliding loads `row + x + k`). */
void opencv_box_and_sobel_3x3(
    const float *r0,
    const float *r1,
    const float *r2,
    float *box_out,
    float *sobel_gx_out,
    int width
) {
    v4sf two = { 2.0f, 2.0f, 2.0f, 2.0f };
    v4sf ninth = { 1.0f / 9.0f, 1.0f / 9.0f, 1.0f / 9.0f, 1.0f / 9.0f };
    int x = 0;
    for (x = 0; x + 4 <= width - 2; x += 4) {
        v4sf a0 = *(const v4sf_u *)(r0 + x);
        v4sf a1 = *(const v4sf_u *)(r0 + x + 1);
        v4sf a2 = *(const v4sf_u *)(r0 + x + 2);

        v4sf b0 = *(const v4sf_u *)(r1 + x);
        v4sf b1 = *(const v4sf_u *)(r1 + x + 1);
        v4sf b2 = *(const v4sf_u *)(r1 + x + 2);

        v4sf c0 = *(const v4sf_u *)(r2 + x);
        v4sf c1 = *(const v4sf_u *)(r2 + x + 1);
        v4sf c2 = *(const v4sf_u *)(r2 + x + 2);

        v4sf sum = (a0 + a1 + a2) + (b0 + b1 + b2) + (c0 + c1 + c2);
        *(v4sf_u *)(box_out + x) = sum * ninth;

        /* Horizontal Sobel Gx = (a2 - a0) + 2*(b2 - b0) + (c2 - c0), scaled by 0.25 */
        v4sf gx = ((a2 - a0) + (b2 - b0) * two + (c2 - c0)) * G_SOBEL_SCALE;
        *(v4sf_u *)(sobel_gx_out + x) = gx;
    }
}

/* 2. Vector comparisons, bitwise masks, unary `-` / `~`, shifts, subscripts, compound literals. */
void vector_ops_and_masks(const float *a, const float *b, float *out_f, int *out_i) {
    v4sf va = *(const v4sf_u *)a;
    v4sf vb = *(const v4sf_u *)b;
    v4si gt_mask = (va > vb);
    v4si eq_mask = (va == vb);
    /* Bitwise blend using comparison masks: if va > vb pick va*2, else if va == vb pick -vb, else va + vb */
    v4sf hi = va * (v4sf){ 2.0f, 2.0f, 2.0f, 2.0f };
    v4sf neg_b = -vb;
    v4sf sum = va + vb;
    v4si hi_bits = (v4si)hi;
    v4si eq_bits = ((v4si)neg_b & eq_mask) | ((v4si)sum & ~eq_mask);
    v4si res_bits = (hi_bits & gt_mask) | (eq_bits & ~gt_mask);
    v4sf rf = (v4sf)res_bits;

    /* Dynamic & constant subscript read + write + `__builtin_shufflevector` + direct decl `vector_size(16)` */
    float direct_decl_v __attribute__((__vector_size__(16))) = { 0.5f, -0.5f, 1.0f, -1.0f };
    v4sf shuf_mix = __builtin_shufflevector(rf, direct_decl_v, 0, 5, 2, 7);
    rf[2] = rf[2] + shuf_mix[1] + shuf_mix[3];
    *(v4sf_u *)out_f = rf;

    v4si ia = { -16, 7, -3, 100 };
    v4si ib = { 2, 3, -3, 25 };
    v4si sh_v = { 1, 2, 3, 1 };
    v4si arith_shr = ia >> 2;
    v4su logic_shr = ((v4su)ia) >> 29;
    v4si per_lane_shl = ib << sh_v;
    v4si cmp_i = (ia < ib) & (ia != ib);
    v4si combined = (ia * ib) + arith_shr + (v4si)logic_shr + per_lane_shl + cmp_i;
    int k = 0;
    for (k = 0; k < 4; k++) {
        out_i[k] = combined[k];
    }

    /* 16-bit, 8-bit, and 64-bit vector checks */
    v8hi h1 = { 10, -20, 30, -40, 50, -60, 70, -80 };
    v8hi h2 = { 3, 4, -2, 5, -1, 2, 0, -10 };
    v8hi hm = (h1 * h2) + (h1 >> 1);
    out_i[4] = (int)hm[0] + (int)hm[1] + (int)hm[3] + (int)hm[7];

    v16qu q1 = { 1, 200, 50, 255, 10, 20, 30, 40, 5, 6, 7, 8, 9, 100, 150, 250 };
    v16qu q2 = { 2, 100, 60, 255, 5, 25, 30, 10, 1, 9, 7, 2, 3, 200, 50, 251 };
    v16qi qgt = (q1 > q2);
    out_i[5] = (int)qgt[0] + (int)qgt[1] + (int)qgt[3] + (int)qgt[15];

    v2df d1 = { 3.5, -8.0 };
    v2df d2 = { 2.0, 4.0 };
    v2df dr = (d1 * d2) - (d1 / d2);
    out_i[6] = (int)(dr[0] * 10.0) + (int)(dr[1] * 10.0);

    v2di l1 = { 10000000000LL, -5000000000LL };
    v2di l2 = { 3000000000LL, 2000000000LL };
    v2di lsum = l1 + l2;
    out_i[7] = (int)((lsum[0] + lsum[1]) / 1000000000LL);
}

/* 3. ABI Calling Convention: by-value V128 return + 10 V128 parameters (8 regs + 2 stack V128s)
      + 16-byte stack spilling across an external clobbering C call! */
v4sf abi_sum_10_vectors_across_call(
    v4sf v0, v4sf v1, v4sf v2, v4sf v3, v4sf v4,
    v4sf v5, v4sf v6, v4sf v7, v4sf v8, v4sf v9
) {
    v4sf p0 = v0 + v1;
    v4sf p1 = v2 + v3;
    v4sf p2 = v4 + v5;
    v4sf p3 = v6 + v7;
    v4sf p4 = v8 + v9;
    /* All 5 128-bit vectors p0..p4 are LIVE across `ext_clobber_callback`! */
    int tag = ext_clobber_callback(7);
    v4sf bias = { (float)tag, (float)tag, (float)tag, (float)tag };
    return ((p0 + p1) + (p2 + p3)) + p4 + bias;
}
"#;

const GNU_VECTOR_DRIVER_C: &str = r#"
#include <stdio.h>

typedef float v4sf __attribute__((vector_size(16)));

extern void opencv_box_and_sobel_3x3(
    const float *r0, const float *r1, const float *r2,
    float *box_out, float *sobel_gx_out, int width
);
extern void vector_ops_and_masks(const float *a, const float *b, float *out_f, int *out_i);
extern v4sf abi_sum_10_vectors_across_call(
    v4sf v0, v4sf v1, v4sf v2, v4sf v3, v4sf v4,
    v4sf v5, v4sf v6, v4sf v7, v4sf v8, v4sf v9
);

/* Deliberately exercise FP/SIMD registers inside external callback to catch any ABI save/spill bug! */
int ext_clobber_callback(int tag) {
    volatile v4sf c0 = { 99.0f, -88.0f, 77.0f, -66.0f };
    volatile v4sf c1 = { 11.0f, 22.0f, 33.0f, 44.0f };
    volatile v4sf c2 = c0 * c1 + c0;
    return tag + (int)(c2[0] > 0.0f);
}

int main(void) {
    float r0[12] = { 1, 2, 4, 8, 5, 3, 7, 9, 2, 6, 4, 1 };
    float r1[12] = { 3, 5, 2, 6, 9, 4, 1, 8, 7, 3, 5, 2 };
    float r2[12] = { 2, 1, 6, 3, 4, 8, 5, 2, 9, 1, 7, 6 };
    float box[12] = {0};
    float sobel[12] = {0};

    opencv_box_and_sobel_3x3(r0, r1, r2, box, sobel, 10);
    for (int i = 0; i < 8; i++) {
        printf("FILT[%d]: box=%.5f sobel=%.5f\n", i, (double)box[i], (double)sobel[i]);
    }

    float a[4] = { 5.0f, -2.0f, 3.5f, 1.0f };
    float b[4] = { 2.0f, -2.0f, 4.0f, -3.0f };
    float out_f[4] = {0};
    int out_i[8] = {0};
    vector_ops_and_masks(a, b, out_f, out_i);
    printf("MASK_F: %.4f %.4f %.4f %.4f\n",
           (double)out_f[0], (double)out_f[1], (double)out_f[2], (double)out_f[3]);
    printf("MASK_I: %d %d %d %d | %d %d %d %d\n",
           out_i[0], out_i[1], out_i[2], out_i[3],
           out_i[4], out_i[5], out_i[6], out_i[7]);

    v4sf v[10];
    for (int i = 0; i < 10; i++) {
        float base = (float)(i + 1);
        v[i] = (v4sf){ base, base * 2.0f, base * -1.0f, base + 0.5f };
    }
    v4sf total = abi_sum_10_vectors_across_call(
        v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]
    );
    printf("ABI10: %.3f %.3f %.3f %.3f\n",
           (double)total[0], (double)total[1], (double)total[2], (double)total[3]);
    return 0;
}
"#;

#[test]
fn differential_gnu_vector_opencv_sobel_masks_and_10arg_abi_on_aarch64_and_x86_64() {
    let par = ParallelCpuBackend::with_threads(4);
    let arm_obj = compile_to_target(&[("gnu_vec.c", GNU_VECTOR_KERNELS_C)], TargetArch::AArch64, &par)
        .expect("AArch64 SIMD codegen succeeded");
    let x86_obj = compile_to_target(&[("gnu_vec.c", GNU_VECTOR_KERNELS_C)], TargetArch::X86_64, &par)
        .expect("x86-64 SIMD codegen succeeded");

    let arm_elf = common::parse_elf64(&arm_obj);
    let x86_elf = common::parse_elf64(&x86_obj);
    assert_eq!(arm_elf.e_machine, common::EM_AARCH64);
    assert_eq!(x86_elf.e_machine, common::EM_X86_64);
    assert!(arm_elf.symbols.iter().any(|s| s.name == "opencv_box_and_sobel_3x3"));
    assert!(x86_elf.symbols.iter().any(|s| s.name == "abi_sum_10_vectors_across_call"));

    let dir = common::scratch_dir("simd_gnu_diff");
    let kernels_c_path = dir.join("kernels.c");
    let driver_c_path = dir.join("driver.c");
    let arm_o_path = dir.join("gpucc_arm.o");
    let x86_o_path = dir.join("gpucc_x86.o");
    fs::write(&kernels_c_path, GNU_VECTOR_KERNELS_C).unwrap();
    fs::write(&driver_c_path, GNU_VECTOR_DRIVER_C).unwrap();
    fs::write(&arm_o_path, &arm_obj).unwrap();
    fs::write(&x86_o_path, &x86_obj).unwrap();

    // 1. Live ARM64 NEON differential execution vs `gcc -O2`
    if let Some(gcc) = common::native_aarch64_gcc() {
        let ref_exe = dir.join("arm_ref");
        let gp_exe = dir.join("arm_gpucc");
        let o2 = vec!["-O2".to_string(), "-fno-fast-math".to_string()];
        let ref_run = common::gcc_link_and_run(&gcc, &[&kernels_c_path, &driver_c_path], &o2, &ref_exe);
        let gp_run = common::gcc_link_and_run(&gcc, &[&arm_o_path, &driver_c_path], &o2, &gp_exe);
        assert_eq!(ref_run.code, Some(0));
        assert_eq!(gp_run.code, Some(0));
        assert_eq!(
            gp_run.stdout, ref_run.stdout,
            "ARM64 NEON differential mismatch vs gcc -O2!\ngpucc:\n{}\ngcc:\n{}",
            gp_run.stdout, ref_run.stdout
        );
    } else {
        common::skip_note(
            "differential_gnu_vector_opencv_sobel_masks_and_10arg_abi_on_aarch64_and_x86_64",
            "native aarch64 gcc unavailable (or pure sandbox)",
        );
    }

    // 2. Live x86-64 SSE2/SSE4.1 differential execution under `qemu-x86_64` vs `x86_64-gcc -O2 -msse4.1`
    if let Some(x86) = detect_x86_64_runner() {
        let ref_exe = dir.join("x86_ref");
        let gp_exe = dir.join("x86_gpucc");
        let flags = ["-O2", "-msse4.1", "-fno-fast-math"];
        let ref_out = x86.link_and_run(&[&kernels_c_path, &driver_c_path], &flags, &ref_exe);
        let gp_out = x86.link_and_run(&[&x86_o_path, &driver_c_path], &flags, &gp_exe);
        assert_eq!(
            gp_out, ref_out,
            "x86-64 SSE2/SSE4.1 differential mismatch vs gcc -O2 -msse4.1!\ngpucc:\n{gp_out}\ngcc:\n{ref_out}"
        );
    } else {
        common::skip_note(
            "differential_gnu_vector_opencv_sobel_masks_and_10arg_abi_on_aarch64_and_x86_64",
            "x86_64 gcc + qemu-x86_64 unavailable (or pure sandbox)",
        );
    }
}

/// Clean-room `<arm_neon.h>` kernel compiled via `gpucc-preproc` + `gpucc-ir` and compared
/// directly against `gcc -O2` (which compiles the exact same C source with GCC's `<arm_neon.h>`)!
const NEON_INTRINSICS_KERNELS_C: &str = r#"
#include <arm_neon.h>

float neon_opencv_axpy_blend_and_reduce(
    const float *x,
    const float *y,
    float alpha,
    float thresh,
    float *out,
    int n
) {
    float32x4_t valpha = vdupq_n_f32(alpha);
    float32x4_t vthresh = vdupq_n_f32(thresh);
    float32x4_t vzero = vdupq_n_f32(0.0f);
    float32x4_t vacc = vdupq_n_f32(0.0f);
    int i = 0;
    for (i = 0; i + 4 <= n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t vy = vld1q_f32(y + i);
        /* FMA: vy + alpha * vx */
        float32x4_t fma_v = vfmaq_f32(vy, valpha, vx);
        /* Clamp & masked select: if fma_v > thresh pick fma_v, else max(fma_v, 0) */
        uint32x4_t m = vcgtq_f32(fma_v, vthresh);
        float32x4_t relu = vmaxq_f32(fma_v, vzero);
        float32x4_t half_relu = vmulq_f32(relu, vdupq_n_f32(0.5f));
        float32x4_t blended = vbslq_f32(m, fma_v, half_relu);
        vst1q_f32(out + i, blended);
        vacc = vaddq_f32(vacc, blended);
    }
    return vaddvq_f32(vacc);
}

int neon_integer_lanes_conversions_and_saturating(
    const int32_t *in_s32,
    const uint8_t *img_a,
    const uint8_t *img_b,
    uint8_t *img_sat_out,
    int32_t *cvt_out
) {
    int32x4_t vi = vld1q_s32(in_s32);
    vi = vsetq_lane_s32(42, vi, 2);
    float32x4_t vf = vcvtq_f32_s32(vi);
    vf = vmulq_f32(vf, vdupq_n_f32(1.5f));
    int32x4_t back = vcvtq_s32_f32(vf);
    int32x4_t clamped = vminq_s32(vmaxq_s32(back, vdupq_n_s32(-50)), vdupq_n_s32(200));
    vst1q_s32(cvt_out, clamped);

    uint8x16_t pa = vld1q_u8(img_a);
    uint8x16_t pb = vld1q_u8(img_b);
    uint8x16_t sat_add = vqaddq_u8(pa, pb);
    uint8x16_t sat_sub = vqsubq_u8(sat_add, vdupq_n_u8(30));
    uint8x16_t pmin = vminq_u8(sat_sub, vdupq_n_u8(220));
    vst1q_u8(img_sat_out, pmin);

    int16x8_t h = vdupq_n_s16(10);
    h = vsetq_lane_s16(-7, h, 5);
    int32x4_t ext_v = vextq_s32(clamped, vi, 1);
    int32x4_t pair_v = vpaddq_s32(clamped, ext_v);

    return vgetq_lane_s32(ext_v, 0)
         + vgetq_lane_s32(pair_v, 2)
         + (int)vgetq_lane_s16(h, 5)
         + (int)vaddvq_s32(clamped);
}
"#;

const NEON_INTRINSICS_DRIVER_C: &str = r#"
#include <stdio.h>
#include <stdint.h>

extern float neon_opencv_axpy_blend_and_reduce(
    const float *x, const float *y, float alpha, float thresh, float *out, int n
);
extern int neon_integer_lanes_conversions_and_saturating(
    const int32_t *in_s32, const uint8_t *img_a, const uint8_t *img_b,
    uint8_t *img_sat_out, int32_t *cvt_out
);

int main(void) {
    float x[8] = { -2.0f, 1.5f, 4.0f, 0.5f, 3.0f, -1.0f, 2.5f, 5.0f };
    float y[8] = { 1.0f, -0.5f, 2.0f, 1.0f, -2.0f, 0.5f, 1.0f, -3.0f };
    float out[8] = {0};
    float sum = neon_opencv_axpy_blend_and_reduce(x, y, 2.0f, 3.0f, out, 8);
    printf("NEON_F: sum=%.4f | %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
           (double)sum,
           (double)out[0], (double)out[1], (double)out[2], (double)out[3],
           (double)out[4], (double)out[5], (double)out[6], (double)out[7]);

    int32_t in_s32[4] = { -40, 15, 999, 150 };
    uint8_t img_a[16] = { 200, 10, 50, 250, 100, 5, 80, 190, 30, 60, 90, 120, 150, 180, 210, 240 };
    uint8_t img_b[16] = { 100, 15, 20, 50,  160, 20, 40, 80, 10, 20, 30,  40,  50,  60,  70,  80 };
    uint8_t img_out[16] = {0};
    int32_t cvt_out[4] = {0};
    int iret = neon_integer_lanes_conversions_and_saturating(in_s32, img_a, img_b, img_out, cvt_out);
    printf("NEON_I: ret=%d | cvt=%d %d %d %d | pix=%u %u %u %u %u %u\n",
           iret, cvt_out[0], cvt_out[1], cvt_out[2], cvt_out[3],
           img_out[0], img_out[1], img_out[3], img_out[4], img_out[14], img_out[15]);
    return 0;
}
"#;

#[test]
fn cleanroom_arm_neon_h_end_to_end_differential_vs_gcc() {
    let preprocessed =
        preprocess_cleanroom(PreprocTarget::AArch64Linux, NEON_INTRINSICS_KERNELS_C, "neon_k.c");
    let par = ParallelCpuBackend::with_threads(2);
    let arm_pipeline =
        compile_pipeline_for_target(&[("neon_k.i", &preprocessed)], TargetArch::AArch64, &par)
            .expect("clean-room <arm_neon.h> lowered to HIR+MIR").into_mir_pipeline();
    let arm_obj = gpucc_codegen::emit_target_artifact(&arm_pipeline, TargetArch::AArch64)
        .expect("clean-room <arm_neon.h> emitted AArch64 ELF64");
    // Portable V128 MIR also emits valid x86-64 ELF64!
    let x86_obj = gpucc_codegen::emit_target_artifact(&arm_pipeline, TargetArch::X86_64)
        .expect("clean-room <arm_neon.h> cross-emitted x86-64 ELF64");
    assert_eq!(common::parse_elf64(&arm_obj).e_machine, common::EM_AARCH64);
    assert_eq!(common::parse_elf64(&x86_obj).e_machine, common::EM_X86_64);

    if let Some(gcc) = common::native_aarch64_gcc() {
        let dir = common::scratch_dir("simd_arm_neon_h");
        let raw_c = dir.join("neon_kernels.c");
        let drv_c = dir.join("neon_driver.c");
        let arm_o = dir.join("neon_gpucc.o");
        fs::write(&raw_c, NEON_INTRINSICS_KERNELS_C).unwrap();
        fs::write(&drv_c, NEON_INTRINSICS_DRIVER_C).unwrap();
        fs::write(&arm_o, &arm_obj).unwrap();

        let o2 = vec!["-O2".to_string(), "-fno-fast-math".to_string()];
        let ref_run = common::gcc_link_and_run(&gcc, &[&raw_c, &drv_c], &o2, &dir.join("ref_neon"));
        let gp_run = common::gcc_link_and_run(&gcc, &[&arm_o, &drv_c], &o2, &dir.join("gp_neon"));
        assert_eq!(ref_run.code, Some(0));
        assert_eq!(gp_run.code, Some(0));
        assert_eq!(
            gp_run.stdout, ref_run.stdout,
            "<arm_neon.h> differential mismatch vs gcc -O2!\ngpucc:\n{}\ngcc:\n{}",
            gp_run.stdout, ref_run.stdout
        );
    } else {
        common::skip_note(
            "cleanroom_arm_neon_h_end_to_end_differential_vs_gcc",
            "native aarch64 gcc unavailable (or pure sandbox)",
        );
    }
}

/// Clean-room `<immintrin.h>` (including `<smmintrin.h>`, `<emmintrin.h>`, `<xmmintrin.h>`)
/// kernel suite compiled via `gpucc-preproc` + `gpucc-ir`!
const SSE_INTRINSICS_KERNELS_C: &str = r#"
#include <immintrin.h>
#include <stdint.h>

float sse_opencv_filter_blend_and_shuffle(
    const float *src,
    const float *bias,
    float *dst,
    int n
) {
    __m128 k_left  = _mm_set1_ps(0.25f);
    __m128 k_mid   = _mm_set1_ps(0.50f);
    __m128 k_right = _mm_set1_ps(0.25f);
    __m128 floor_v = _mm_set1_ps(-1.0f);
    __m128 acc     = _mm_setzero_ps();
    int i = 0;
    for (i = 0; i + 4 <= n - 2; i += 4) {
        __m128 v0 = _mm_loadu_ps(src + i);
        __m128 v1 = _mm_loadu_ps(src + i + 1);
        __m128 v2 = _mm_loadu_ps(src + i + 2);
        __m128 vb = _mm_loadu_ps(bias + i);

        __m128 conv = _mm_add_ps(_mm_mul_ps(v0, k_left), _mm_mul_ps(v2, k_right));
        conv = _mm_fmadd_ps(v1, k_mid, conv);
        conv = _mm_add_ps(conv, vb);

        __m128 mask = _mm_cmplt_ps(conv, floor_v);
        __m128 clamped = _mm_blendv_ps(conv, floor_v, mask);
        _mm_storeu_ps(dst + i, clamped);
        acc = _mm_add_ps(acc, clamped);
    }
    /* Horizontal sum via `_mm_fmsub_ps` + `_mm_shuffle_ps` + `_mm_hadd_ps` + `_mm_cvtss_f32` */
    acc = _mm_fmsub_ps(acc, _mm_set1_ps(1.0f), _mm_set1_ps(0.125f));
    acc = _mm_add_ps(acc, _mm_shuffle_ps(acc, acc, _MM_SHUFFLE(2, 3, 0, 1)));
    __m128 h1 = _mm_hadd_ps(acc, acc);
    return _mm_cvtss_f32(h1);
}

int sse_integer_sse41_ops(
    const int32_t *in_a,
    const int32_t *in_b,
    int32_t *out_i
) {
    __m128i a = _mm_loadu_si128((const __m128i *)in_a);
    __m128i b = _mm_loadu_si128((const __m128i *)in_b);
    __m128i prod = _mm_mullo_epi32(a, b);
    __m128i mn = _mm_min_epi32(a, b);
    __m128i mx = _mm_max_epi32(a, b);
    __m128i diff = _mm_sub_epi32(mx, mn);
    __m128i sh = _mm_add_epi32(_mm_slli_epi32(diff, 1), _mm_srai_epi32(prod, 2));

    /* Float <-> Int round-trip conversion (`cvtdq2ps` + `divps` + `cvttps2dq`) */
    __m128 f_sh = _mm_cvtepi32_ps(sh);
    __m128 f_scaled = _mm_div_ps(f_sh, _mm_set_ps(4.0f, 2.0f, 2.0f, 1.0f));
    __m128i i_back = _mm_cvttps_epi32(f_scaled);

    /* Masked byte blend & movemask */
    __m128i bytes_a = _mm_set1_epi8(10);
    __m128i bytes_b = _mm_set1_epi8(99);
    __m128i bmask = _mm_set_epi32(-1, 0, -1, 0);
    __m128i bsel = _mm_blendv_epi8(bytes_a, bytes_b, bmask);
    int mm8 = _mm_movemask_epi8(bmask);
    int mm_ps = _mm_movemask_ps(_mm_castsi128_ps(bmask));

    /* `andnot`, `alignr_epi8`, `shuffle_epi32`, `insert_epi32`, `extract_epi32` */
    __m128i aligned_b = _mm_alignr_epi8(bsel, bytes_a, 4);
    __m128i masked_i = _mm_andnot_si128(_mm_cmpeq_epi32(a, b), i_back);
    __m128i rev = _mm_shuffle_epi32(masked_i, _MM_SHUFFLE(0, 1, 2, 3));
    rev = _mm_insert_epi32(rev, _mm_extract_epi8(aligned_b, 0) + _mm_extract_epi8(bsel, 0), 1);
    _mm_storeu_si128((__m128i *)out_i, rev);

    return _mm_extract_epi32(rev, 0) + _mm_extract_epi32(rev, 1) + mm8 + mm_ps;
}
"#;

const SSE_INTRINSICS_DRIVER_C: &str = r#"
#include <stdio.h>
#include <stdint.h>

extern float sse_opencv_filter_blend_and_shuffle(
    const float *src, const float *bias, float *dst, int n
);
extern int sse_integer_sse41_ops(
    const int32_t *in_a, const int32_t *in_b, int32_t *out_i
);

int main(void) {
    float src[10] = { 4.0f, -8.0f, 2.0f, 6.0f, -4.0f, 10.0f, 2.0f, -6.0f, 8.0f, 4.0f };
    float bias[8] = { 0.5f, -0.5f, 0.25f, 0.0f, -1.0f, 0.5f, 0.0f, 0.25f };
    float dst[8] = {0};
    float total = sse_opencv_filter_blend_and_shuffle(src, bias, dst, 10);
    printf("SSE_F: total=%.4f | %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
           (double)total,
           (double)dst[0], (double)dst[1], (double)dst[2], (double)dst[3],
           (double)dst[4], (double)dst[5], (double)dst[6], (double)dst[7]);

    int32_t in_a[4] = { 12, -7, 20, -15 };
    int32_t in_b[4] = { -3,  8,  5, -4 };
    int32_t out_i[4] = {0};
    int iret = sse_integer_sse41_ops(in_a, in_b, out_i);
    printf("SSE_I: ret=%d | %d %d %d %d\n",
           iret, out_i[0], out_i[1], out_i[2], out_i[3]);
    return 0;
}
"#;

#[test]
fn cleanroom_x86_immintrin_h_end_to_end_differential_under_qemu_and_arm64() {
    let preprocessed_x86 =
        preprocess_cleanroom(PreprocTarget::X86_64Linux, SSE_INTRINSICS_KERNELS_C, "sse_k.c");
    let par = ParallelCpuBackend::with_threads(2);
    let x86_obj = compile_to_target(&[("sse_k.i", &preprocessed_x86)], TargetArch::X86_64, &par)
        .expect("clean-room <immintrin.h> emitted x86-64 ELF64");

    let preprocessed_arm =
        preprocess_cleanroom(PreprocTarget::AArch64Linux, SSE_INTRINSICS_KERNELS_C, "sse_k.c");
    let arm_obj = compile_to_target(&[("sse_k.i", &preprocessed_arm)], TargetArch::AArch64, &par)
        .expect("clean-room <immintrin.h> cross-emitted AArch64 NEON ELF64");

    assert_eq!(common::parse_elf64(&x86_obj).e_machine, common::EM_X86_64);
    assert_eq!(common::parse_elf64(&arm_obj).e_machine, common::EM_AARCH64);

    let dir = common::scratch_dir("simd_immintrin_h");
    let raw_c = dir.join("sse_kernels.c");
    let drv_c = dir.join("sse_driver.c");
    let x86_o = dir.join("sse_gpucc_x86.o");
    let arm_o = dir.join("sse_gpucc_arm.o");
    fs::write(&raw_c, SSE_INTRINSICS_KERNELS_C).unwrap();
    fs::write(&drv_c, SSE_INTRINSICS_DRIVER_C).unwrap();
    fs::write(&x86_o, &x86_obj).unwrap();
    fs::write(&arm_o, &arm_obj).unwrap();

    let mut arm_stdout: Option<String> = None;
    if let Some(gcc) = common::native_aarch64_gcc() {
        let o2 = vec!["-O2".to_string(), "-fno-fast-math".to_string()];
        let arm_run = common::gcc_link_and_run(&gcc, &[&arm_o, &drv_c], &o2, &dir.join("arm_sse_bin"));
        assert_eq!(arm_run.code, Some(0));
        assert!(arm_run.stdout.contains("SSE_F:"), "{}", arm_run.stdout);
        assert!(arm_run.stdout.contains("SSE_I:"), "{}", arm_run.stdout);
        arm_stdout = Some(arm_run.stdout);
    } else {
        common::skip_note(
            "cleanroom_x86_immintrin_h_end_to_end_differential_under_qemu_and_arm64",
            "native aarch64 gcc unavailable (or pure sandbox)",
        );
    }

    if let Some(x86) = detect_x86_64_runner() {
        let flags = ["-O2", "-msse4.1", "-mfma", "-fno-fast-math"];
        let ref_out = x86.link_and_run(&[&raw_c, &drv_c], &flags, &dir.join("x86_sse_ref"));
        let gp_out = x86.link_and_run(&[&x86_o, &drv_c], &flags, &dir.join("x86_sse_gp"));
        assert_eq!(
            gp_out, ref_out,
            "<immintrin.h> x86-64 differential mismatch vs gcc -O2 -msse4.1!\ngpucc:\n{gp_out}\ngcc:\n{ref_out}"
        );
        if let Some(arm_out) = arm_stdout {
            assert_eq!(
                arm_out, ref_out,
                "Cross-ISA ARM64 vs x86-64 <immintrin.h> output mismatch!\narm64:\n{arm_out}\nx86_64:\n{ref_out}"
            );
        }
    } else {
        common::skip_note(
            "cleanroom_x86_immintrin_h_end_to_end_differential_under_qemu_and_arm64",
            "x86_64 gcc + qemu-x86_64 unavailable (or pure sandbox)",
        );
    }
}

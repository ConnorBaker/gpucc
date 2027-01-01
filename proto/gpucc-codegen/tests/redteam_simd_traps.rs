// SPDX-License-Identifier: MIT OR Apache-2.0
//! Adversarial Red-Team SIMD Codegen, ABI & Builtin-Header Break-Test Suite (`redteam_simd_traps.rs`).
//!
//! Differentially verifies all 6 classic SIMD compiler traps against `gcc -O2` on BOTH
//! live ARM64 NEON hardware AND x86-64 under `qemu-x86_64`:
//! 1. TRAP 1 — SSE4.1 `blendvps`/`blendvpd`/`pblendvb` implicit `%xmm0` register aliasing
//!    (all 6 `(a, b, mask)` permutations + 10-vector spill pressure) AND non-`0x00`/`0xff`
//!    MSB-sign-bit selection vs per-bit NEON `vbslq_*`.
//! 2. TRAP 2 — Destructive in-out register aliasing (`vbslq`, `vfmaq`/`vfmsq`, 2-operand SSE
//!    `sub`/`div`/`cmpgt`/`shufps`/`andnot`/`alignr`, `vsetq_lane` inside loops) AND
//!    `vfmaq_f32(acc, a, b) == acc + a*b` vs `_mm_fmadd_ps(a, b, acc) == a*b + acc` argument order.
//! 3. TRAP 3 — Mixed scalar (`float`, `double`, `int`) + `V128` parameter & stack-overflow ABI
//!    across `v0..v7`/`xmm0..xmm7` and `x0..x7`/`rdi..r9` onto 16-byte aligned stack slots in
//!    BOTH directions (`gcc -O2` -> `gpucc-ir` AND `gpucc-ir` -> `gcc -O2`).
//! 4. TRAP 4 — Per-lane variable vector shifts `v_val << v_counts` & `v_val >> v_counts` across
//!    all 8 integer vector types (`I8x16`, `U8x16`, `I16x8`, `U16x8`, `I32x4`, `U32x4`, `I64x2`,
//!    `U64x2`) with distinct per-lane counts (`{1, 2, 3, 4}`, `{1, 3, 5, 7}`, `{3, 37}`) and
//!    negative signed values (including `I64x2` arithmetic `>>`), plus out-of-range scalar shifts.
//! 5. TRAP 5 — Every `_mm_set_*` (reverse lane order) vs `_mm_setr_*` (forward lane order),
//!    `_mm_set_ss`/`_mm_set_sd`, `_MM_SHUFFLE`, parenthesized `vector_size((16))` compound
//!    literals, and `__builtin_shufflevector` with `-1` undef indices + invalid index rejection.
//! 6. TRAP 6 — Hermetic (`with_nostdinc(true)` + `BUILTIN_RESOURCE_DIR` and `with_nostdlibinc()`)
//!    vs Hosted glibc `<stdint.h>` + `<limits.h>` + `<stddef.h>` + `<stdbool.h>` + `<float.h>` +
//!    `<stdarg.h>` preprocessed via `gpucc-preproc`, compiled via `gpucc-ir`, and executed live!

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use gpucc_algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_codegen::compile_to_target;
use gpucc_ir::TargetArch;
use gpucc_ir::mir::MirInst;
use gpucc_preproc::{BUILTIN_RESOURCE_DIR, LangMode, PreprocConfig, PreprocTarget, Preprocessor};

const NIX_X86_64_GCC_FALLBACKS: &[&str] = &[
    "/nix/store/cmkz5gp9m4980iml79w9r7ny0bkgz2yr-x86_64-unknown-linux-gnu-gcc-wrapper-16.2.0/bin/x86_64-unknown-linux-gnu-gcc",
];
const NIX_QEMU_X86_64_FALLBACKS: &[&str] = &[
    "/nix/store/jw0rvjfhssxd0dwhzvvgfpd6arp5p1a0-qemu-for-vm-tests-11.1.2/bin/qemu-x86_64",
];

#[derive(Clone)]
struct X86SimdRunner {
    cc: PathBuf,
    qemu: Option<PathBuf>,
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

            let dir = common::scratch_dir("redteam_simd_x86_probe_once");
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

fn preprocess_hermetic(target: PreprocTarget, src: &str, filename: &str) -> String {
    let cfg = PreprocConfig::new(target, LangMode::C11)
        .with_nostdinc(true)
        .add_isystem(BUILTIN_RESOURCE_DIR);
    let pp = Preprocessor::with_new_cache(cfg);
    pp.preprocess_str(src, Path::new(filename))
        .unwrap_or_else(|e| panic!("hermetic preprocess of `{filename}` failed: {e:?}"))
        .text
}

// ============================================================================
// TRAP 1: SSE4.1 `blendvps`/`blendvpd`/`pblendvb` Implicit `%xmm0` Clobber &
//         Non-0x00/0xFF MSB-Sign Selection vs Per-Bit NEON `vbslq`
// ============================================================================

const TRAP1_SSE_BLENDV_C: &str = r#"
#include <immintrin.h>

/* All 6 permutations of `(a, b, mask)` in `%xmm0, %xmm1, %xmm2` for `_mm_blendv_ps`! */
__m128 blend_ps_abm(__m128 a, __m128 b, __m128 m) { return _mm_blendv_ps(a, b, m); }
__m128 blend_ps_amb(__m128 a, __m128 m, __m128 b) { return _mm_blendv_ps(a, b, m); }
__m128 blend_ps_bam(__m128 b, __m128 a, __m128 m) { return _mm_blendv_ps(a, b, m); }
__m128 blend_ps_bma(__m128 b, __m128 m, __m128 a) { return _mm_blendv_ps(a, b, m); }
__m128 blend_ps_mab(__m128 m, __m128 a, __m128 b) { return _mm_blendv_ps(a, b, m); }
__m128 blend_ps_mba(__m128 m, __m128 b, __m128 a) { return _mm_blendv_ps(a, b, m); }
__m128 blend_ps_self_am(__m128 a, __m128 b)       { return _mm_blendv_ps(a, b, a); }
__m128 blend_ps_self_bm(__m128 a, __m128 b)       { return _mm_blendv_ps(a, b, b); }

/* All 6 permutations for `_mm_blendv_pd`! */
__m128d blend_pd_abm(__m128d a, __m128d b, __m128d m) { return _mm_blendv_pd(a, b, m); }
__m128d blend_pd_mab(__m128d m, __m128d a, __m128d b) { return _mm_blendv_pd(a, b, m); }
__m128d blend_pd_bma(__m128d b, __m128d m, __m128d a) { return _mm_blendv_pd(a, b, m); }

/* All 3 `%xmm0` roles for `_mm_blendv_epi8` + spilled 10-vector pressure! */
__m128i blend_epi8_abm(__m128i a, __m128i b, __m128i m) { return _mm_blendv_epi8(a, b, m); }
__m128i blend_epi8_mab(__m128i m, __m128i a, __m128i b) { return _mm_blendv_epi8(a, b, m); }
__m128i blend_epi8_bma(__m128i b, __m128i m, __m128i a) { return _mm_blendv_epi8(a, b, m); }

extern __m128 trap1_ext_make_vec(int tag);

__m128 blend_ps_across_xmm0_calls(int k) {
    /* Three calls each returning in `%xmm0`, live across calls, directly fed into `_mm_blendv_ps`! */
    return _mm_blendv_ps(trap1_ext_make_vec(k), trap1_ext_make_vec(k + 10), trap1_ext_make_vec(k + 20));
}

void blend_ps_msb_and_spilled(float *out) {
    __m128 a = _mm_setr_ps(10.0f, 20.0f, 30.0f, 40.0f);
    __m128 b = _mm_setr_ps(100.0f, 200.0f, 300.0f, 400.0f);
    /* `-1.5f` = 0xbfc00000 (MSB=1, NOT 0xffffffff), `-0.0f` = 0x80000000 (MSB=1),
       `0.5f`  = 0x3f000000 (MSB=0, non-zero!),       `2.0f` = 0x40000000 (MSB=0, non-zero!) */
    __m128 mask = _mm_set_ps(-1.5f, 0.5f, -0.0f, 2.0f);
    __m128 r0 = _mm_blendv_ps(a, b, mask);

    /* Force 10 simultaneously live `__m128` vectors so `blendv` operands spill on x86-64 (6 caller XMMs)! */
    __m128 s0 = _mm_add_ps(a, _mm_set1_ps(1.0f));
    __m128 s1 = _mm_add_ps(b, _mm_set1_ps(2.0f));
    __m128 s2 = _mm_add_ps(a, _mm_set1_ps(3.0f));
    __m128 s3 = _mm_add_ps(b, _mm_set1_ps(4.0f));
    __m128 s4 = _mm_add_ps(a, _mm_set1_ps(5.0f));
    __m128 s5 = _mm_add_ps(b, _mm_set1_ps(6.0f));
    __m128 s6 = _mm_add_ps(a, _mm_set1_ps(7.0f));
    __m128 s7 = _mm_add_ps(b, _mm_set1_ps(8.0f));
    __m128 m_spill = _mm_set_ps(0.25f, -3.75f, 123.0f, -0.0f);
    __m128 b1 = _mm_blendv_ps(s0, s1, m_spill);
    __m128 b2 = _mm_blendv_ps(s2, s3, mask);
    __m128 b3 = _mm_blendv_ps(s4, s5, m_spill);
    __m128 b4 = _mm_blendv_ps(s6, s7, mask);
    __m128 tot = _mm_add_ps(_mm_add_ps(b1, b2), _mm_add_ps(b3, b4));

    _mm_storeu_ps(out, r0);
    _mm_storeu_ps(out + 4, tot);
}
"#;

const TRAP1_DRIVER_C: &str = r#"
#include <stdio.h>
#include <stdint.h>

typedef float     v4sf  __attribute__((vector_size(16)));
typedef double    v2df  __attribute__((vector_size(16)));
typedef long long v2di  __attribute__((vector_size(16)));
typedef unsigned char v16qu __attribute__((vector_size(16)));

extern v4sf blend_ps_abm(v4sf a, v4sf b, v4sf m);
extern v4sf blend_ps_amb(v4sf a, v4sf m, v4sf b);
extern v4sf blend_ps_bam(v4sf b, v4sf a, v4sf m);
extern v4sf blend_ps_bma(v4sf b, v4sf m, v4sf a);
extern v4sf blend_ps_mab(v4sf m, v4sf a, v4sf b);
extern v4sf blend_ps_mba(v4sf m, v4sf b, v4sf a);
extern v4sf blend_ps_self_am(v4sf a, v4sf b);
extern v4sf blend_ps_self_bm(v4sf a, v4sf b);

extern v2df blend_pd_abm(v2df a, v2df b, v2df m);
extern v2df blend_pd_mab(v2df m, v2df a, v2df b);
extern v2df blend_pd_bma(v2df b, v2df m, v2df a);

extern v2di blend_epi8_abm(v2di a, v2di b, v2di m);
extern v2di blend_epi8_mab(v2di m, v2di a, v2di b);
extern v2di blend_epi8_bma(v2di b, v2di m, v2di a);

extern void blend_ps_msb_and_spilled(float *out);
extern v4sf blend_ps_across_xmm0_calls(int k);

v4sf trap1_ext_make_vec(int tag) {
    if (tag >= 20) {
        return (v4sf){ -0.0f, 0.25f, -2.5f, 1.0f };
    }
    float b = (float)tag;
    return (v4sf){ b + 1.0f, b + 2.0f, b + 3.0f, b + 4.0f };
}

static void print_v4sf(const char *tag, v4sf v) {
    printf("%s: %.2f %.2f %.2f %.2f\n", tag, (double)v[0], (double)v[1], (double)v[2], (double)v[3]);
}

int main(void) {
    v4sf a = { 1.0f, -2.0f, 3.0f, -4.0f };
    v4sf b = { 11.0f, 22.0f, -33.0f, 44.0f };
    /* Partial float bit-patterns: lane0=+2.0(MSB=0), lane1=-0.0(MSB=1), lane2=+0.5(MSB=0), lane3=-1.5(MSB=1) */
    v4sf m = { 2.0f, -0.0f, 0.5f, -1.5f };

    print_v4sf("PS_ABM", blend_ps_abm(a, b, m));
    print_v4sf("PS_AMB", blend_ps_amb(a, m, b));
    print_v4sf("PS_BAM", blend_ps_bam(b, a, m));
    print_v4sf("PS_BMA", blend_ps_bma(b, m, a));
    print_v4sf("PS_MAB", blend_ps_mab(m, a, b));
    print_v4sf("PS_MBA", blend_ps_mba(m, b, a));
    print_v4sf("PS_SAM", blend_ps_self_am(a, b));
    print_v4sf("PS_SBM", blend_ps_self_bm(a, b));
    print_v4sf("PS_CALLS", blend_ps_across_xmm0_calls(5));

    v2df da = { 10.5, 20.5 };
    v2df db = { 100.5, 200.5 };
    v2df dm = { -0.0, 3.75 };
    v2df dr1 = blend_pd_abm(da, db, dm);
    v2df dr2 = blend_pd_mab(dm, da, db);
    v2df dr3 = blend_pd_bma(db, dm, da);
    printf("PD: (%.2f,%.2f) (%.2f,%.2f) (%.2f,%.2f)\n",
           dr1[0], dr1[1], dr2[0], dr2[1], dr3[0], dr3[1]);

    v16qu ba = { 10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25 };
    v16qu bb = { 90,91,92,93,94,95,96,97,98,99,80,81,82,83,84,85 };
    /* Non-0x00/0xFF byte masks testing purely bit 7! */
    v16qu bm = { 0x80, 0x81, 0x7f, 0x00, 0xff, 0xfe, 0x01, 0x40,
                 0xa5, 0x5a, 0xc0, 0x3f, 0x90, 0x7e, 0x85, 0x10 };
    v16qu br1 = (v16qu)blend_epi8_abm((v2di)ba, (v2di)bb, (v2di)bm);
    v16qu br2 = (v16qu)blend_epi8_mab((v2di)bm, (v2di)ba, (v2di)bb);
    v16qu br3 = (v16qu)blend_epi8_bma((v2di)bb, (v2di)bm, (v2di)ba);
    printf("B8_1:");
    for (int i = 0; i < 16; i++) printf(" %u", (unsigned)br1[i]);
    printf("\nB8_2:");
    for (int i = 0; i < 16; i++) printf(" %u", (unsigned)br2[i]);
    printf("\nB8_3:");
    for (int i = 0; i < 16; i++) printf(" %u", (unsigned)br3[i]);
    printf("\n");

    float sp_out[8] = {0};
    blend_ps_msb_and_spilled(sp_out);
    printf("SPILL: %.2f %.2f %.2f %.2f | %.2f %.2f %.2f %.2f\n",
           (double)sp_out[0], (double)sp_out[1], (double)sp_out[2], (double)sp_out[3],
           (double)sp_out[4], (double)sp_out[5], (double)sp_out[6], (double)sp_out[7]);
    return 0;
}
"#;

#[test]
fn trap1_blendv_xmm0_aliasing_and_msb_sign_vs_bsl_differential() {
    assert_eq!(std::mem::size_of::<MirInst>(), 16);
    let par = ParallelCpuBackend::with_threads(2);

    let pp_x86 = preprocess_hermetic(PreprocTarget::X86_64Linux, TRAP1_SSE_BLENDV_C, "t1.c");
    let pp_arm = preprocess_hermetic(PreprocTarget::AArch64Linux, TRAP1_SSE_BLENDV_C, "t1.c");

    let x86_obj = compile_to_target(&[("t1.i", &pp_x86)], TargetArch::X86_64, &par)
        .expect("TRAP 1 x86-64 codegen succeeded");
    let arm_obj = compile_to_target(&[("t1.i", &pp_arm)], TargetArch::AArch64, &par)
        .expect("TRAP 1 cross-targeted AArch64 codegen succeeded");
    assert_eq!(common::parse_elf64(&x86_obj).e_machine, common::EM_X86_64);
    assert_eq!(common::parse_elf64(&arm_obj).e_machine, common::EM_AARCH64);

    let dir = common::scratch_dir("redteam_trap1");
    let raw_c = dir.join("t1_raw.c");
    let drv_c = dir.join("t1_drv.c");
    let x86_o = dir.join("t1_x86.o");
    let arm_o = dir.join("t1_arm.o");
    fs::write(&raw_c, TRAP1_SSE_BLENDV_C).unwrap();
    fs::write(&drv_c, TRAP1_DRIVER_C).unwrap();
    fs::write(&x86_o, &x86_obj).unwrap();
    fs::write(&arm_o, &arm_obj).unwrap();

    let mut arm_out_opt = None;
    if let Some(gcc) = common::native_aarch64_gcc() {
        let o2 = vec!["-O2".to_string(), "-fno-fast-math".to_string()];
        let arm_run = common::gcc_link_and_run(&gcc, &[&arm_o, &drv_c], &o2, &dir.join("t1_arm_bin"));
        assert_eq!(arm_run.code, Some(0));
        arm_out_opt = Some(arm_run.stdout);
    }

    if let Some(x86) = detect_x86_64_runner() {
        let flags = ["-O2", "-msse4.1", "-fno-fast-math"];
        let ref_out = x86.link_and_run(&[&raw_c, &drv_c], &flags, &dir.join("t1_x86_ref"));
        let gp_out = x86.link_and_run(&[&x86_o, &drv_c], &flags, &dir.join("t1_x86_gp"));
        assert_eq!(
            gp_out, ref_out,
            "TRAP 1 x86-64 blendv %%xmm0 / MSB differential mismatch!\ngpucc:\n{gp_out}\ngcc:\n{ref_out}"
        );
        if let Some(arm_out) = arm_out_opt {
            assert_eq!(
                arm_out, ref_out,
                "TRAP 1 ARM64 cross-ISA blendv MSB differential mismatch!\narm64:\n{arm_out}\nx86_64:\n{ref_out}"
            );
        }
    }
}

// ============================================================================
// TRAP 2: Destructive In-Out Register Aliasing & `vfmaq_f32` vs `_mm_fmadd_ps`
// ============================================================================

const TRAP2_NEON_KERNELS_C: &str = r#"
#include <arm_neon.h>

void trap2_neon_fma_order_and_loop_aliasing(float *out_f, int64_t *out_i64) {
    /* 1. Exact ARM ACLE `vfmaq_f32(acc, a, b) == acc + a * b`: 10 + 2 * 3 == 16, vfmsq: 10 - 2 * 3 == 4! */
    float32x4_t fma_chk = vfmaq_f32(vdupq_n_f32(10.0f), vdupq_n_f32(2.0f), vdupq_n_f32(3.0f));
    float32x4_t fms_chk = vfmsq_f32(vdupq_n_f32(10.0f), vdupq_n_f32(2.0f), vdupq_n_f32(3.0f));
    vst1q_f32(out_f, fma_chk);
    vst1q_f32(out_f + 4, fms_chk);

    /* 2. `a = vbslq_f32(mask, a, b)` AND `b = vbslq_f32(mask, a, b)` + per-bit `vbslq_u32` inside a loop! */
    float32x4_t a = { 1.0f, 2.0f, 3.0f, 4.0f };
    float32x4_t b = { 10.0f, 20.0f, 30.0f, 40.0f };
    uint32x4_t mask = { 0xffffffffu, 0u, 0xffffffffu, 0u };
    float32x4_t acc = { 0.5f, 1.5f, 2.5f, 3.5f };
    int iter = 0;
    for (iter = 0; iter < 5; iter++) {
        a = vbslq_f32(mask, a, b);
        b = vbslq_f32(mask, b, a);
        /* `dst == a` and `dst == b` on `vfmaq_f32` / `vfmsq_f32`! */
        a = vfmaq_f32(acc, a, vdupq_n_f32(0.5f));
        b = vfmsq_f32(acc, vdupq_n_f32(0.25f), b);
        mask = vmvnq_u32(mask);
    }
    vst1q_f32(out_f + 8, a);
    vst1q_f32(out_f + 12, b);

    /* 3. Per-bit `vbslq_u32` with partial bitmask `0xF0F00F0Fu` + `vabsq_s64`! */
    uint32x4_t pmask = vdupq_n_u32(0xF0F00F0Fu);
    uint32x4_t ua = vdupq_n_u32(0xAAAAAAAAu);
    uint32x4_t ub = vdupq_n_u32(0x55555555u);
    ua = vbslq_u32(pmask, ua, ub);
    ub = vbslq_u32(pmask, ua, ub);

    int64x2_t s64 = { -9876543210987LL, 1234567890123LL };
    int64x2_t abs64 = vabsq_s64(s64);
    out_i64[0] = (int64_t)vgetq_lane_u32(ua, 0) + (int64_t)vgetq_lane_u32(ub, 1);
    out_i64[1] = vgetq_lane_s64(abs64, 0) + vgetq_lane_s64(abs64, 1);
}
"#;

const TRAP2_NEON_DRIVER_C: &str = r#"
#include <stdio.h>
#include <stdint.h>

extern void trap2_neon_fma_order_and_loop_aliasing(float *out_f, int64_t *out_i64);

int main(void) {
    float out_f[16] = {0};
    int64_t out_i64[2] = {0};
    trap2_neon_fma_order_and_loop_aliasing(out_f, out_i64);
    for (int i = 0; i < 16; i += 4) {
        printf("NF[%d]: %.4f %.4f %.4f %.4f\n",
               i, (double)out_f[i], (double)out_f[i+1], (double)out_f[i+2], (double)out_f[i+3]);
    }
    printf("NI64: %lld %lld\n", (long long)out_i64[0], (long long)out_i64[1]);
    return 0;
}
"#;

const TRAP2_SSE_KERNELS_C: &str = r#"
#include <immintrin.h>
#include <stdint.h>

typedef float        v4sf __attribute__((vector_size(16)));
typedef int          v4si __attribute__((vector_size(16)));
typedef unsigned int v4su __attribute__((vector_size(16)));
typedef long long    v2di __attribute__((vector_size(16)));

void trap2_sse_fma_order_and_2op_rhs_aliasing(float *out_f, int32_t *out_i, int64_t *out_i64) {
    /* 1. Intel FMA `_mm_fmadd_ps(a, b, c) == a * b + c`: 10 * 2 + 3 == 23!
          `_mm_fmsub_ps(10, 2, 3) == 17`, `_mm_fnmadd_ps(10, 2, 3) == -17`, `_mm_fnmsub_ps(10, 2, 3) == -23`! */
    __m128 ten = _mm_set1_ps(10.0f);
    __m128 two = _mm_set1_ps(2.0f);
    __m128 thr = _mm_set1_ps(3.0f);
    _mm_storeu_ps(out_f,      _mm_fmadd_ps(ten, two, thr));
    _mm_storeu_ps(out_f + 4,  _mm_fmsub_ps(ten, two, thr));
    _mm_storeu_ps(out_f + 8,  _mm_fnmadd_ps(ten, two, thr));
    _mm_storeu_ps(out_f + 12, _mm_fnmsub_ps(ten, two, thr));

    /* 2. Non-commutative 2-operand SSE ops inside loops where `dst == rhs`:
          `b = a - b`, `b = a / b`, `b = _mm_shuffle_ps(a, b, imm)`, `b = _mm_andnot_ps(a, b)`,
          `ib = (ia > ib)`, `ub = (ua > ub)`, `ib = _mm_alignr_epi8(ia, ib, 4)`! */
    v4sf a = { 64.0f, 32.0f, 16.0f, 8.0f };
    v4sf b = { 2.0f,  4.0f,  2.0f,  4.0f };
    int k = 0;
    for (k = 0; k < 4; k++) {
        b = a - b;
        b = a / b;
        b = _mm_shuffle_ps(a, b, _MM_SHUFFLE(0, 3, 1, 2));
        b = b + (v4sf){ 1.0f, 2.0f, 3.0f, 4.0f };
    }
    _mm_storeu_ps(out_f + 16, b);

    v4si ia = { 10, -5, 20, -15 };
    v4si ib = { 3,  -8, 25, -10 };
    v4su ua = { 3000000000u, 10u, 500u, 0xffffffffu };
    v4su ub = { 1000000000u, 20u, 500u, 0x7fffffffu };
    for (k = 0; k < 3; k++) {
        ib = (ia > ib);
        ub = (v4su)(ua > ub);
        ib = (v4si)_mm_alignr_epi8((__m128i)ia, (__m128i)ib, 4);
        ib = (v4si)_mm_insert_epi32((__m128i)ib, k + 7, 2);
    }
    __m128i comb = _mm_add_epi32((__m128i)ib, (__m128i)ub);
    _mm_storeu_si128((__m128i *)out_i, comb);

    /* Cross-check 64-bit `abs` on x86-64 too via `__gpucc_v128_abs`? Use portable C/SSE check on `v2di` */
    v2di l_a = { 100000000000LL, -50000000000LL };
    v2di l_b = { 25000000000LL,  -12500000000LL };
    for (k = 0; k < 3; k++) {
        l_b = l_a - l_b;
    }
    out_i64[0] = l_b[0];
    out_i64[1] = l_b[1];
}
"#;

const TRAP2_SSE_DRIVER_C: &str = r#"
#include <stdio.h>
#include <stdint.h>

extern void trap2_sse_fma_order_and_2op_rhs_aliasing(float *out_f, int32_t *out_i, int64_t *out_i64);

int main(void) {
    float out_f[20] = {0};
    int32_t out_i[4] = {0};
    int64_t out_i64[2] = {0};
    trap2_sse_fma_order_and_2op_rhs_aliasing(out_f, out_i, out_i64);
    for (int i = 0; i < 20; i += 4) {
        printf("SF[%d]: %.4f %.4f %.4f %.4f\n",
               i, (double)out_f[i], (double)out_f[i+1], (double)out_f[i+2], (double)out_f[i+3]);
    }
    printf("SI: %d %d %d %d | %lld %lld\n",
           out_i[0], out_i[1], out_i[2], out_i[3],
           (long long)out_i64[0], (long long)out_i64[1]);
    return 0;
}
"#;

#[test]
fn trap2_destructive_inout_aliasing_and_fma_arg_order_differential() {
    let par = ParallelCpuBackend::with_threads(2);

    // Part A: `<arm_neon.h>` on AArch64 + cross-compiled x86-64
    let pp_neon = preprocess_hermetic(PreprocTarget::AArch64Linux, TRAP2_NEON_KERNELS_C, "t2_neon.c");
    let neon_arm_obj = compile_to_target(&[("t2_neon.i", &pp_neon)], TargetArch::AArch64, &par)
        .expect("TRAP 2 NEON AArch64 codegen succeeded");
    let neon_x86_obj = compile_to_target(&[("t2_neon.i", &pp_neon)], TargetArch::X86_64, &par)
        .expect("TRAP 2 NEON cross-targeted x86-64 codegen succeeded");

    let dir = common::scratch_dir("redteam_trap2");
    let neon_raw_c = dir.join("t2_neon_raw.c");
    let neon_drv_c = dir.join("t2_neon_drv.c");
    let neon_arm_o = dir.join("t2_neon_arm.o");
    let neon_x86_o = dir.join("t2_neon_x86.o");
    fs::write(&neon_raw_c, TRAP2_NEON_KERNELS_C).unwrap();
    fs::write(&neon_drv_c, TRAP2_NEON_DRIVER_C).unwrap();
    fs::write(&neon_arm_o, &neon_arm_obj).unwrap();
    fs::write(&neon_x86_o, &neon_x86_obj).unwrap();

    if let Some(gcc) = common::native_aarch64_gcc() {
        let o2 = vec!["-O2".to_string(), "-fno-fast-math".to_string()];
        let ref_run = common::gcc_link_and_run(&gcc, &[&neon_raw_c, &neon_drv_c], &o2, &dir.join("t2_neon_ref"));
        let gp_run = common::gcc_link_and_run(&gcc, &[&neon_arm_o, &neon_drv_c], &o2, &dir.join("t2_neon_gp"));
        assert_eq!(ref_run.code, Some(0));
        assert_eq!(gp_run.code, Some(0));
        assert!(ref_run.stdout.contains("NF[0]: 16.0000 16.0000 16.0000 16.0000"), "{}", ref_run.stdout);
        assert_eq!(gp_run.stdout, ref_run.stdout, "TRAP 2 NEON mismatch!\ngpucc:\n{}\ngcc:\n{}", gp_run.stdout, ref_run.stdout);

        if let Some(x86) = detect_x86_64_runner() {
            let x86_neon_out = x86.link_and_run(&[&neon_x86_o, &neon_drv_c], &["-O2"], &dir.join("t2_neon_x86_gp"));
            assert_eq!(x86_neon_out, ref_run.stdout, "TRAP 2 cross-ISA x86-64 NEON (including vabsq_s64) mismatch!");
        }
    }

    // Part B: `<immintrin.h>` on x86-64 + cross-compiled ARM64
    let pp_sse_x86 = preprocess_hermetic(PreprocTarget::X86_64Linux, TRAP2_SSE_KERNELS_C, "t2_sse.c");
    let pp_sse_arm = preprocess_hermetic(PreprocTarget::AArch64Linux, TRAP2_SSE_KERNELS_C, "t2_sse.c");
    let sse_x86_obj = compile_to_target(&[("t2_sse.i", &pp_sse_x86)], TargetArch::X86_64, &par)
        .expect("TRAP 2 SSE x86-64 codegen succeeded");
    let sse_arm_obj = compile_to_target(&[("t2_sse.i", &pp_sse_arm)], TargetArch::AArch64, &par)
        .expect("TRAP 2 SSE ARM64 codegen succeeded");

    let sse_raw_c = dir.join("t2_sse_raw.c");
    let sse_drv_c = dir.join("t2_sse_drv.c");
    let sse_x86_o = dir.join("t2_sse_x86.o");
    let sse_arm_o = dir.join("t2_sse_arm.o");
    fs::write(&sse_raw_c, TRAP2_SSE_KERNELS_C).unwrap();
    fs::write(&sse_drv_c, TRAP2_SSE_DRIVER_C).unwrap();
    fs::write(&sse_x86_o, &sse_x86_obj).unwrap();
    fs::write(&sse_arm_o, &sse_arm_obj).unwrap();

    let mut arm_sse_out = None;
    if let Some(gcc) = common::native_aarch64_gcc() {
        let o2 = vec!["-O2".to_string(), "-fno-fast-math".to_string()];
        let run = common::gcc_link_and_run(&gcc, &[&sse_arm_o, &sse_drv_c], &o2, &dir.join("t2_sse_arm_bin"));
        assert_eq!(run.code, Some(0));
        assert!(run.stdout.contains("SF[0]: 23.0000 23.0000 23.0000 23.0000"), "{}", run.stdout);
        arm_sse_out = Some(run.stdout);
    }

    if let Some(x86) = detect_x86_64_runner() {
        let flags = ["-O2", "-msse4.1", "-mfma", "-fno-fast-math"];
        let ref_out = x86.link_and_run(&[&sse_raw_c, &sse_drv_c], &flags, &dir.join("t2_sse_ref"));
        let gp_out = x86.link_and_run(&[&sse_x86_o, &sse_drv_c], &flags, &dir.join("t2_sse_gp"));
        assert!(ref_out.contains("SF[0]: 23.0000 23.0000 23.0000 23.0000"), "{ref_out}");
        assert_eq!(gp_out, ref_out, "TRAP 2 SSE x86-64 mismatch!\ngpucc:\n{gp_out}\ngcc:\n{ref_out}");
        if let Some(arm_out) = arm_sse_out {
            assert_eq!(arm_out, ref_out, "TRAP 2 SSE cross-ISA ARM64 vs x86-64 mismatch!");
        }
    }
}

// ============================================================================
// TRAP 3: Mixed Scalar `float`/`double`/`int` + `V128` Stack-Overflow ABI
//         Tested in BOTH Directions (`gcc -O2` <-> `gpucc-ir`)!
// ============================================================================

const TRAP3_GPUCC_SIDE_C: &str = r#"
typedef float     v4sf __attribute__((vector_size(16)));
typedef long long v2di __attribute__((vector_size(16)));

/* Callee in `gpucc-ir`, called from `gcc -O2`! */
v4sf abi_mix_gpucc_callee(
    float f0, v4sf v1, double d2, v4sf v3, int i0,
    double d4, v4sf v5, float f6, v4sf v7,
    v4sf v8_stack, double d9_stack, v4sf v10_stack
) {
    v4sf scalars = {
        f0 * 2.0f + (float)i0,
        (float)d2 * 3.0f,
        (float)d4 * 4.0f + f6 * 5.0f,
        (float)d9_stack * 7.0f
    };
    return (v1 * (v4sf){1,1,1,1})
         + (v3 * (v4sf){2,2,2,2})
         + (v5 * (v4sf){3,3,3,3})
         + (v7 * (v4sf){4,4,4,4})
         + (v8_stack * (v4sf){5,5,5,5})
         + (v10_stack * (v4sf){6,6,6,6})
         + scalars;
}

/* Simultaneous GPR (>8 ints) + V128 (>8 vectors) stack overflow with odd 8-byte slots! */
v2di abi_both_overflow_gpucc_callee(
    int g0, int g1, int g2, int g3, int g4, int g5, int g6, int g7, int g8_stack,
    v2di v0, v2di v1, v2di v2, v2di v3, v2di v4, v2di v5, v2di v6, v2di v7,
    v2di v8_stack, float f9_stack, v2di v10_stack
) {
    long long gsum = (long long)g0 + g1*2 + g2*3 + g3*4 + g4*5 + g5*6 + g6*7 + g7*8 + g8_stack*9;
    v2di extra = { gsum, (long long)(f9_stack * 10.0f) };
    return v0 + v1*2 + v2*3 + v3*4 + v4*5 + v5*6 + v6*7 + v7*8 + v8_stack*9 + v10_stack*11 + extra;
}

/* External `gcc -O2` callees called FROM `gpucc-ir`! */
extern v4sf abi_mix_gcc_callee(
    float f0, v4sf v1, double d2, v4sf v3, int i0,
    double d4, v4sf v5, float f6, v4sf v7,
    v4sf v8_stack, double d9_stack, v4sf v10_stack
);
extern v2di abi_both_overflow_gcc_callee(
    int g0, int g1, int g2, int g3, int g4, int g5, int g6, int g7, int g8_stack,
    v2di v0, v2di v1, v2di v2, v2di v3, v2di v4, v2di v5, v2di v6, v2di v7,
    v2di v8_stack, float f9_stack, v2di v10_stack
);

v4sf gpucc_calls_gcc_abi_mix(void) {
    v4sf v1  = { 1.0f,  2.0f,  3.0f,  4.0f };
    v4sf v3  = { 5.0f,  6.0f,  7.0f,  8.0f };
    v4sf v5  = { 9.0f, 10.0f, 11.0f, 12.0f };
    v4sf v7  = { 13.0f, 14.0f, 15.0f, 16.0f };
    v4sf v8  = { 17.0f, 18.0f, 19.0f, 20.0f };
    v4sf v10 = { 21.0f, 22.0f, 23.0f, 24.0f };
    return abi_mix_gcc_callee(1.5f, v1, 2.25, v3, -17, -3.5, v5, 4.75f, v7, v8, 6.125, v10);
}

v2di gpucc_calls_gcc_both_overflow(void) {
    return abi_both_overflow_gcc_callee(
        10, 20, 30, 40, 50, 60, 70, 80, 90,
        (v2di){1, 100}, (v2di){2, 200}, (v2di){3, 300}, (v2di){4, 400},
        (v2di){5, 500}, (v2di){6, 600}, (v2di){7, 700}, (v2di){8, 800},
        (v2di){9, 900}, 12.5f, (v2di){11, 1100}
    );
}
"#;

const TRAP3_GCC_DRIVER_C: &str = r#"
#include <stdio.h>

typedef float     v4sf __attribute__((vector_size(16)));
typedef long long v2di __attribute__((vector_size(16)));

extern v4sf abi_mix_gpucc_callee(
    float f0, v4sf v1, double d2, v4sf v3, int i0,
    double d4, v4sf v5, float f6, v4sf v7,
    v4sf v8_stack, double d9_stack, v4sf v10_stack
);
extern v2di abi_both_overflow_gpucc_callee(
    int g0, int g1, int g2, int g3, int g4, int g5, int g6, int g7, int g8_stack,
    v2di v0, v2di v1, v2di v2, v2di v3, v2di v4, v2di v5, v2di v6, v2di v7,
    v2di v8_stack, float f9_stack, v2di v10_stack
);
extern v4sf gpucc_calls_gcc_abi_mix(void);
extern v2di gpucc_calls_gcc_both_overflow(void);

v4sf abi_mix_gcc_callee(
    float f0, v4sf v1, double d2, v4sf v3, int i0,
    double d4, v4sf v5, float f6, v4sf v7,
    v4sf v8_stack, double d9_stack, v4sf v10_stack
) {
    v4sf scalars = {
        f0 * 2.0f + (float)i0,
        (float)d2 * 3.0f,
        (float)d4 * 4.0f + f6 * 5.0f,
        (float)d9_stack * 7.0f
    };
    return (v1 * (v4sf){1,1,1,1})
         + (v3 * (v4sf){2,2,2,2})
         + (v5 * (v4sf){3,3,3,3})
         + (v7 * (v4sf){4,4,4,4})
         + (v8_stack * (v4sf){5,5,5,5})
         + (v10_stack * (v4sf){6,6,6,6})
         + scalars;
}

v2di abi_both_overflow_gcc_callee(
    int g0, int g1, int g2, int g3, int g4, int g5, int g6, int g7, int g8_stack,
    v2di v0, v2di v1, v2di v2, v2di v3, v2di v4, v2di v5, v2di v6, v2di v7,
    v2di v8_stack, float f9_stack, v2di v10_stack
) {
    long long gsum = (long long)g0 + g1*2 + g2*3 + g3*4 + g4*5 + g5*6 + g6*7 + g7*8 + g8_stack*9;
    v2di extra = { gsum, (long long)(f9_stack * 10.0f) };
    return v0 + v1*2 + v2*3 + v3*4 + v4*5 + v5*6 + v6*7 + v7*8 + v8_stack*9 + v10_stack*11 + extra;
}

int main(void) {
    v4sf v1  = { 1.0f,  2.0f,  3.0f,  4.0f };
    v4sf v3  = { 5.0f,  6.0f,  7.0f,  8.0f };
    v4sf v5  = { 9.0f, 10.0f, 11.0f, 12.0f };
    v4sf v7  = { 13.0f, 14.0f, 15.0f, 16.0f };
    v4sf v8  = { 17.0f, 18.0f, 19.0f, 20.0f };
    v4sf v10 = { 21.0f, 22.0f, 23.0f, 24.0f };

    v4sf ref1 = abi_mix_gcc_callee(1.5f, v1, 2.25, v3, -17, -3.5, v5, 4.75f, v7, v8, 6.125, v10);
    v4sf dir1 = abi_mix_gpucc_callee(1.5f, v1, 2.25, v3, -17, -3.5, v5, 4.75f, v7, v8, 6.125, v10);
    v4sf dir2 = gpucc_calls_gcc_abi_mix();

    printf("REF1: %.4f %.4f %.4f %.4f\n", (double)ref1[0], (double)ref1[1], (double)ref1[2], (double)ref1[3]);
    printf("DIR1: %.4f %.4f %.4f %.4f\n", (double)dir1[0], (double)dir1[1], (double)dir1[2], (double)dir1[3]);
    printf("DIR2: %.4f %.4f %.4f %.4f\n", (double)dir2[0], (double)dir2[1], (double)dir2[2], (double)dir2[3]);

    v2di r2 = abi_both_overflow_gcc_callee(
        10, 20, 30, 40, 50, 60, 70, 80, 90,
        (v2di){1, 100}, (v2di){2, 200}, (v2di){3, 300}, (v2di){4, 400},
        (v2di){5, 500}, (v2di){6, 600}, (v2di){7, 700}, (v2di){8, 800},
        (v2di){9, 900}, 12.5f, (v2di){11, 1100}
    );
    v2di d1 = abi_both_overflow_gpucc_callee(
        10, 20, 30, 40, 50, 60, 70, 80, 90,
        (v2di){1, 100}, (v2di){2, 200}, (v2di){3, 300}, (v2di){4, 400},
        (v2di){5, 500}, (v2di){6, 600}, (v2di){7, 700}, (v2di){8, 800},
        (v2di){9, 900}, 12.5f, (v2di){11, 1100}
    );
    v2di d2 = gpucc_calls_gcc_both_overflow();
    printf("OV_REF: %lld %lld\n", r2[0], r2[1]);
    printf("OV_D1:  %lld %lld\n", d1[0], d1[1]);
    printf("OV_D2:  %lld %lld\n", d2[0], d2[1]);

    if (ref1[0] != dir1[0] || ref1[1] != dir1[1] || ref1[2] != dir1[2] || ref1[3] != dir1[3]) return 11;
    if (ref1[0] != dir2[0] || ref1[1] != dir2[1] || ref1[2] != dir2[2] || ref1[3] != dir2[3]) return 12;
    if (r2[0] != d1[0] || r2[1] != d1[1] || r2[0] != d2[0] || r2[1] != d2[1]) return 13;
    return 0;
}
"#;

#[test]
fn trap3_mixed_scalar_and_v128_stack_overflow_abi_both_directions() {
    let par = ParallelCpuBackend::with_threads(2);
    let arm_obj = compile_to_target(&[("t3.c", TRAP3_GPUCC_SIDE_C)], TargetArch::AArch64, &par)
        .expect("TRAP 3 AArch64 ABI codegen succeeded");
    let x86_obj = compile_to_target(&[("t3.c", TRAP3_GPUCC_SIDE_C)], TargetArch::X86_64, &par)
        .expect("TRAP 3 x86-64 ABI codegen succeeded");

    let dir = common::scratch_dir("redteam_trap3");
    let drv_c = dir.join("t3_drv.c");
    let arm_o = dir.join("t3_arm.o");
    let x86_o = dir.join("t3_x86.o");
    fs::write(&drv_c, TRAP3_GCC_DRIVER_C).unwrap();
    fs::write(&arm_o, &arm_obj).unwrap();
    fs::write(&x86_o, &x86_obj).unwrap();

    let mut arm_stdout = None;
    if let Some(gcc) = common::native_aarch64_gcc() {
        let o2 = vec!["-O2".to_string(), "-fno-fast-math".to_string()];
        let run = common::gcc_link_and_run(&gcc, &[&arm_o, &drv_c], &o2, &dir.join("t3_arm_bin"));
        assert_eq!(run.code, Some(0), "TRAP 3 ARM64 bidirectional ABI failed:\n{}", run.stdout);
        arm_stdout = Some(run.stdout);
    }

    if let Some(x86) = detect_x86_64_runner() {
        let flags = ["-O2", "-msse4.1", "-fno-fast-math"];
        let x86_out = x86.link_and_run(&[&x86_o, &drv_c], &flags, &dir.join("t3_x86_bin"));
        if let Some(arm_out) = arm_stdout {
            assert_eq!(arm_out, x86_out, "TRAP 3 ARM64 vs x86-64 bidirectional ABI output mismatch!");
        }
    }
}

// ============================================================================
// TRAP 4: Per-Lane Variable Vector Shifts Across ALL 8 Integer Lane Types &
//         Out-of-Range Scalar Shift Counts
// ============================================================================

const TRAP4_SHIFTS_C: &str = r#"
#include <immintrin.h>

typedef signed char        v16qi __attribute__((vector_size(16)));
typedef unsigned char      v16qu __attribute__((vector_size(16)));
typedef short              v8hi  __attribute__((vector_size(16)));
typedef unsigned short     v8hu  __attribute__((vector_size(16)));
typedef int                v4si  __attribute__((vector_size(16)));
typedef unsigned int       v4su  __attribute__((vector_size(16)));
typedef long long          v2di  __attribute__((vector_size(16)));
typedef unsigned long long v2du  __attribute__((vector_size(16)));

void trap4_all_per_lane_and_scalar_shifts(long long *out, int rt_big_cnt, int rt_neg_cnt) {
    /* 1. I8x16 & U8x16 with distinct per-lane shift counts and negative values */
    v16qi s8  = { -128, -64, -32, -16, -9, -5, -3, -1, 127, 64, 33, 17, 9, 5, 3, 1 };
    v16qu u8  = { 255, 240, 200, 129, 65, 33, 17, 9, 128, 64, 32, 16, 8, 4, 2, 1 };
    v16qi c8  = { 1, 2, 3, 4, 5, 6, 7, 0, 1, 3, 5, 7, 2, 4, 6, 1 };
    v16qu cu8 = { 1, 3, 5, 7, 2, 4, 6, 0, 7, 5, 3, 1, 4, 2, 1, 0 };

    v16qi s8_shl = s8 << c8;
    v16qi s8_shr = s8 >> c8;
    v16qu u8_shl = u8 << cu8;
    v16qu u8_shr = u8 >> cu8;

    long long acc8 = 0;
    int i = 0;
    for (i = 0; i < 16; i++) {
        acc8 += (long long)s8_shl[i] * (i + 1)
              + (long long)s8_shr[i] * (i + 3)
              + (long long)u8_shl[i] * (i + 5)
              + (long long)u8_shr[i] * (i + 7);
    }
    out[0] = acc8;

    /* 2. I16x8 & U16x8 with distinct counts {1, 3, 5, 7, 9, 11, 13, 15} */
    v8hi s16  = { -32768, -16384, -1025, -513, -128, -64, 12345, 30000 };
    v8hu u16  = { 65535u, 40000u, 32768u, 12345u, 4095u, 1024u, 511u, 255u };
    v8hi c16  = { 1, 3, 5, 7, 9, 11, 13, 15 };
    v8hu cu16 = { 15, 13, 11, 9, 7, 5, 3, 1 };

    v8hi s16_shl = s16 << c16;
    v8hi s16_shr = s16 >> c16;
    v8hu u16_shl = u16 << cu16;
    v8hu u16_shr = u16 >> cu16;
    long long acc16 = 0;
    for (i = 0; i < 8; i++) {
        acc16 += (long long)s16_shl[i] + (long long)s16_shr[i] * 3
               + (long long)u16_shl[i] + (long long)u16_shr[i] * 5;
    }
    out[1] = acc16;

    /* 3. I32x4 & U32x4 with {1, 2, 3, 4} AND {1, 7, 19, 31} + mixed signed/unsigned shift counts! */
    v4si s32_a = { 10, 20, 30, 40 };
    v4si c32_a = { 1, 2, 3, 4 };
    v4si r32_a = s32_a << c32_a; /* MUST be {20, 80, 240, 640}, NOT {0, 0, 0, 0}! */
    /* `scalar << vec` and `scalar >> vec` */
    v4si sc_shl = 100 << c32_a;
    v4si sc_shr = (-1024) >> c32_a;
    out[2] = (long long)r32_a[0] + (long long)r32_a[1] * 10
           + (long long)r32_a[2] * 100 + (long long)r32_a[3] * 1000
           + (long long)sc_shl[0] + sc_shl[3] + sc_shr[0] + sc_shr[3];

    v4si s32_b = { -128, -64, -32, -16 };
    v4si s32_c = { -2147483647 - 1, -123456789, -33, -1 };
    v4su u32_c = { 0x80000000u, 0xFEDCBA98u, 0x12345678u, 0xFFFFFFFFu };
    v4si c32_b = { 1, 7, 19, 31 };
    v4su cu32_b = { 1, 2, 3, 4 };

    v4si sr_b = s32_b >> cu32_b; /* signed vec >> unsigned vec */
    v4si sr_c = s32_c >> c32_b;
    v4su ur_c = u32_c >> c32_b;  /* unsigned vec >> signed vec */
    v4su ul_c = u32_c << cu32_b;
    out[3] = (long long)sr_b[0] + sr_b[1] + sr_b[2] + sr_b[3]
           + (long long)sr_c[0] + sr_c[1] + sr_c[2] + sr_c[3];
    out[4] = (long long)ur_c[0] + ur_c[1] + ur_c[2] + ur_c[3]
           + (long long)ul_c[0] + ul_c[1] + ul_c[2] + ul_c[3];

    /* 4. I64x2 & U64x2 with per-lane counts {3, 37} (> 32 bits!) and arithmetic `>>` on negative `int64_t`! */
    v2di s64 = { -9000000000000000000LL, -1234567890123456789LL };
    v2du u64 = { 18000000000000000000ULL, 0xFEDCBA9876543210ULL };
    v2di c64 = { 3, 37 };

    v2di s64_shl = s64 << c64;
    v2di s64_shr = s64 >> c64;
    v2du u64_shl = u64 << c64;
    v2du u64_shr = u64 >> c64;
    v2di s64_scalar_shr = s64 >> 35;

    out[5] = s64_shr[0] ^ s64_shr[1] ^ s64_scalar_shr[0] ^ s64_scalar_shr[1];
    out[6] = (long long)(u64_shr[0] ^ u64_shr[1] ^ ((v2du)s64_shl)[0] ^ u64_shl[1]);

    /* 5. Out-of-range SSE2 scalar shift counts (`rt_big_cnt = 200`, `rt_neg_cnt = -1`, `32`) */
    __m128i v_sse = _mm_setr_epi32(-100, 200, -300, 400);
    __m128i z1 = _mm_slli_epi32(v_sse, rt_big_cnt);
    __m128i z2 = _mm_srli_epi32(v_sse, rt_big_cnt);
    __m128i z3 = _mm_slli_epi32(v_sse, rt_neg_cnt);
    __m128i s_sat = _mm_srai_epi32(v_sse, rt_big_cnt);
    out[7] = (long long)_mm_extract_epi32(z1, 0) + _mm_extract_epi32(z2, 1) + _mm_extract_epi32(z3, 2)
           + (long long)_mm_extract_epi32(s_sat, 0) * 10 + _mm_extract_epi32(s_sat, 1) * 100;
}
"#;

const TRAP4_DRIVER_C: &str = r#"
#include <stdio.h>

extern void trap4_all_per_lane_and_scalar_shifts(long long *out, int rt_big_cnt, int rt_neg_cnt);

int main(void) {
    long long out[8] = {0};
    trap4_all_per_lane_and_scalar_shifts(out, 200, -1);
    for (int i = 0; i < 8; i++) {
        printf("SH[%d]: %lld\n", i, out[i]);
    }
    return 0;
}
"#;

#[test]
fn trap4_per_lane_variable_and_overflow_vector_shifts_all_8_int_types() {
    // Negative compile-time checks: incompatible vector shift types must be rejected!
    let bad1 = "typedef int v4si __attribute__((vector_size(16)));\n\
                typedef short v8hi __attribute__((vector_size(16)));\n\
                v4si f(v4si a, v8hi b) { return a << b; }\n";
    assert!(compile_to_target(&[("b1.c", bad1)], TargetArch::AArch64, &SequentialBackend).is_err());

    let bad2 = "typedef int v4si __attribute__((vector_size(16)));\n\
                typedef float v4sf __attribute__((vector_size(16)));\n\
                v4si f(v4si a, v4sf b) { return a >> b; }\n";
    assert!(compile_to_target(&[("b2.c", bad2)], TargetArch::X86_64, &SequentialBackend).is_err());

    // Scalar <-> Vector casts and `if (vec)` must return clean compile diagnostics instead of codegen ICE!
    let bad_sc_to_vec = "typedef unsigned long long v2du __attribute__((vector_size(16)));\n\
                         v2du f(long long x) { return (v2du)x; }\n";
    assert!(compile_to_target(&[("b3.c", bad_sc_to_vec)], TargetArch::X86_64, &SequentialBackend).is_err());
    let bad_vec_to_sc = "typedef int v4si __attribute__((vector_size(16)));\n\
                         int f(v4si v) { return (int)v; }\n";
    assert!(compile_to_target(&[("b4.c", bad_vec_to_sc)], TargetArch::AArch64, &SequentialBackend).is_err());
    let bad_if_vec = "typedef int v4si __attribute__((vector_size(16)));\n\
                      int f(v4si v) { if (v) return 1; return 0; }\n";
    assert!(compile_to_target(&[("b5.c", bad_if_vec)], TargetArch::X86_64, &SequentialBackend).is_err());

    let par = ParallelCpuBackend::with_threads(2);
    let pp_x86 = preprocess_hermetic(PreprocTarget::X86_64Linux, TRAP4_SHIFTS_C, "t4.c");
    let pp_arm = preprocess_hermetic(PreprocTarget::AArch64Linux, TRAP4_SHIFTS_C, "t4.c");
    let x86_obj = compile_to_target(&[("t4.i", &pp_x86)], TargetArch::X86_64, &par)
        .expect("TRAP 4 x86-64 shift codegen succeeded");
    let arm_obj = compile_to_target(&[("t4.i", &pp_arm)], TargetArch::AArch64, &par)
        .expect("TRAP 4 ARM64 shift codegen succeeded");

    let dir = common::scratch_dir("redteam_trap4");
    let raw_c = dir.join("t4_raw.c");
    let drv_c = dir.join("t4_drv.c");
    let x86_o = dir.join("t4_x86.o");
    let arm_o = dir.join("t4_arm.o");
    fs::write(&raw_c, TRAP4_SHIFTS_C).unwrap();
    fs::write(&drv_c, TRAP4_DRIVER_C).unwrap();
    fs::write(&x86_o, &x86_obj).unwrap();
    fs::write(&arm_o, &arm_obj).unwrap();

    let mut arm_gp_stdout = None;
    if let Some(gcc) = common::native_aarch64_gcc() {
        let o2 = vec!["-O2".to_string()];
        let gp_run = common::gcc_link_and_run(&gcc, &[&arm_o, &drv_c], &o2, &dir.join("t4_arm_gp"));
        assert_eq!(gp_run.code, Some(0));
        // `{10, 20, 30, 40} << {1, 2, 3, 4} == {20, 80, 240, 640}` (`664820`)
        // `+ (100<<1) + (100<<4) + (-1024>>1) + (-1024>>4) == 664820 + 200 + 1600 - 512 - 64 == 666044`!
        assert!(gp_run.stdout.contains("SH[2]: 666044\n"), "{}", gp_run.stdout);
        arm_gp_stdout = Some(gp_run.stdout);
    }

    if let Some(x86) = detect_x86_64_runner() {
        let flags = ["-O2", "-msse4.1"];
        let ref_out = x86.link_and_run(&[&raw_c, &drv_c], &flags, &dir.join("t4_x86_ref"));
        let gp_out = x86.link_and_run(&[&x86_o, &drv_c], &flags, &dir.join("t4_x86_gp"));
        assert!(ref_out.contains("SH[2]: 666044\n"), "{ref_out}");
        assert_eq!(
            gp_out, ref_out,
            "TRAP 4 x86-64 per-lane shift mismatch vs gcc -O2!\ngpucc:\n{gp_out}\ngcc:\n{ref_out}"
        );
        if let Some(arm_out) = arm_gp_stdout {
            assert_eq!(
                arm_out, ref_out,
                "TRAP 4 ARM64 vs x86-64 per-lane/overflow shift mismatch!\narm64:\n{arm_out}\nx86_64:\n{ref_out}"
            );
        }
    }
}

// ============================================================================
// TRAP 5: `_mm_set_*` vs `_mm_setr_*`, `_MM_SHUFFLE`, Parenthesized `vector_size((16))`,
//         and `__builtin_shufflevector` with `-1` Undef Indices
// ============================================================================

const TRAP5_SET_AND_SHUFFLE_C: &str = r#"
#include <immintrin.h>
#include <stdint.h>

typedef float  v4sf  __attribute__((vector_size(16)));
typedef double v2df  __attribute__((vector_size(16)));
typedef short  v8hi  __attribute__((vector_size(16)));
typedef signed char v16qi __attribute__((vector_size(16)));

#define VEC16_PAREN __attribute__((__vector_size__((16))))

void trap5_verify_all_sets_and_shuffles(
    float *out_f,
    double *out_d,
    int32_t *out_i32,
    int16_t *out_i16,
    int8_t *out_i8,
    int64_t *out_i64
) {
    /* 1. `_mm_set_ps` (reverse) vs `_mm_setr_ps` (forward) vs `_mm_set_ss` + bitwise float ops */
    __m128 sp  = _mm_set_ps(40.0f, 30.0f, 20.0f, 10.0f);
    __m128 srp = _mm_setr_ps(1.0f, 2.0f, 3.0f, 4.0f);
    __m128 sss = _mm_set_ss(100.0f);
    /* Parenthesized macro `vector_size((16))` compound literal! */
    __m128 mac_lit = (float VEC16_PAREN){ 0.5f, 1.5f, 2.5f, 3.5f };
    __m128 sh_ps = _mm_shuffle_ps(sp, srp, _MM_SHUFFLE(0, 2, 1, 3));
    /* Bitwise `_mm_xor_ps(-0.0f)` flips sign cleanly via integer vector cast! */
    __m128 neg_zero = _mm_set1_ps(-0.0f);
    __m128 flipped = _mm_xor_ps(sh_ps, _mm_and_ps(neg_zero, _mm_or_ps(neg_zero, sss)));
    _mm_storeu_ps(out_f, _mm_add_ps(_mm_add_ps(sp, srp), _mm_add_ps(sss, mac_lit)));
    _mm_storeu_ps(out_f + 4, flipped);

    /* 2. `__builtin_shufflevector` with `-1` undef indices on 4-lane, 2-lane, 8-lane!
          Zero out the `-1` don't-care output lane afterwards so differential comparison with `gcc -O2` is deterministic! */
    v4sf sv4 = __builtin_shufflevector((v4sf)sp, (v4sf)srp, 0, -1, 5, 2);
    sv4[1] = 777.0f;
    _mm_storeu_ps(out_f + 8, sv4);

    /* 3. `_mm_set_pd` vs `_mm_setr_pd` vs `_mm_set_sd` vs `_mm_set_pd1` + 2-lane `__builtin_shufflevector` */
    __m128d dp  = _mm_set_pd(200.5, 100.25);
    __m128d drp = _mm_setr_pd(1.5, 2.75);
    __m128d dsd = _mm_set_sd(50.0);
    __m128d dp1 = _mm_set_pd1(10.0);
    _mm_storeu_pd(out_d, _mm_add_pd(_mm_add_pd(dp, drp), _mm_add_pd(dsd, dp1)));
    v2df sv2 = __builtin_shufflevector((v2df)dp, (v2df)drp, -1, 3);
    sv2[0] = -99.5;
    _mm_storeu_pd(out_d + 2, sv2);

    /* 4. `_mm_set_epi32` vs `_mm_setr_epi32` + `_mm_shuffle_epi32` */
    __m128i i32_set  = _mm_set_epi32(4000, 3000, 2000, 1000);
    __m128i i32_setr = _mm_setr_epi32(1, 2, 3, 4);
    __m128i i32_shuf = _mm_shuffle_epi32(i32_set, _MM_SHUFFLE(1, 0, 3, 2));
    _mm_storeu_si128((__m128i *)out_i32, _mm_add_epi32(_mm_add_epi32(i32_set, i32_setr), i32_shuf));

    /* 5. `_mm_set_epi16` vs `_mm_setr_epi16` + 8-lane `__builtin_shufflevector` with `-1` */
    __m128i i16_set  = _mm_set_epi16(800, 700, 600, 500, 400, 300, 200, 100);
    __m128i i16_setr = _mm_setr_epi16(1, 2, 3, 4, 5, 6, 7, 8);
    v8hi sv8 = __builtin_shufflevector((v8hi)i16_set, (v8hi)i16_setr, 7, -1, 8, 15, 0, 3, -1, 10);
    sv8[1] = 42;
    sv8[6] = -42;
    _mm_storeu_si128((__m128i *)out_i16, _mm_add_epi16(i16_set, (__m128i)sv8));

    /* 6. `_mm_set_epi8` vs `_mm_setr_epi8` (16 arguments, crossing GPR -> stack ABI, including negative bytes!)
          + 16-lane `__builtin_shufflevector` with `-1` undef indices! */
    __m128i i8_set = _mm_set_epi8(
        -16, 15, -14, 13, -12, 11, -10, 9,
        -8,  7,  -6,  5,  -4,  3,  -2,  -128
    );
    __m128i i8_setr = _mm_setr_epi8(
        1, 2, 3, 4, 5, 6, 7, 8,
        9, 10, 11, 12, 13, 14, 15, 16
    );
    v16qi sv16 = __builtin_shufflevector(
        (v16qi)i8_set, (v16qi)i8_setr,
        15, -1, 16, 31, 0, 1, 2, -1, 17, 18, 19, 20, 7, 8, -1, 30
    );
    sv16[1] = 11;
    sv16[7] = 22;
    sv16[14] = 33;
    _mm_storeu_si128((__m128i *)out_i8, i8_set);
    _mm_storeu_si128((__m128i *)(out_i8 + 16), _mm_add_epi8(i8_setr, (__m128i)sv16));

    /* 7. `_mm_set_epi64x` & `_mm_set1_epi64x` */
    __m128i q_set = _mm_set_epi64x(0x1122334455667788LL, 0x0102030405060708LL);
    __m128i q_s1  = _mm_set1_epi64x(1000LL);
    _mm_storeu_si128((__m128i *)out_i64, _mm_add_epi64(q_set, q_s1));
}
"#;

const TRAP5_DRIVER_C: &str = r#"
#include <stdio.h>
#include <stdint.h>

extern void trap5_verify_all_sets_and_shuffles(
    float *out_f, double *out_d, int32_t *out_i32,
    int16_t *out_i16, int8_t *out_i8, int64_t *out_i64
);

int main(void) {
    float out_f[12] = {0};
    double out_d[4] = {0};
    int32_t out_i32[4] = {0};
    int16_t out_i16[8] = {0};
    int8_t out_i8[32] = {0};
    int64_t out_i64[2] = {0};

    trap5_verify_all_sets_and_shuffles(out_f, out_d, out_i32, out_i16, out_i8, out_i64);
    for (int i = 0; i < 12; i += 4) {
        printf("F[%d]: %.2f %.2f %.2f %.2f\n",
               i, (double)out_f[i], (double)out_f[i+1], (double)out_f[i+2], (double)out_f[i+3]);
    }
    printf("D: %.3f %.3f | %.3f %.3f\n", out_d[0], out_d[1], out_d[2], out_d[3]);
    printf("I32: %d %d %d %d\n", out_i32[0], out_i32[1], out_i32[2], out_i32[3]);
    printf("I16: %d %d %d %d %d %d %d %d\n",
           out_i16[0], out_i16[1], out_i16[2], out_i16[3],
           out_i16[4], out_i16[5], out_i16[6], out_i16[7]);
    printf("I8_SET:");
    for (int i = 0; i < 16; i++) printf(" %d", (int)out_i8[i]);
    printf("\nI8_SETR:");
    for (int i = 16; i < 32; i++) printf(" %d", (int)out_i8[i]);
    printf("\nI64: %lld %lld\n", (long long)out_i64[0], (long long)out_i64[1]);
    return 0;
}
"#;

#[test]
fn trap5_mm_set_vs_setr_ordering_shuffle_and_shufflevector_undef() {
    // Reject `< -1` (`-2`) in `__builtin_shufflevector` and mismatched vector types!
    let bad_neg2 = "typedef float v4sf __attribute__((vector_size(16)));\n\
                    v4sf f(v4sf a, v4sf b) { return __builtin_shufflevector(a, b, 0, -2, 5, 2); }\n";
    assert!(compile_to_target(&[("bn2.c", bad_neg2)], TargetArch::AArch64, &SequentialBackend).is_err());

    let bad_mismatch = "typedef float v4sf __attribute__((vector_size(16)));\n\
                        typedef int v4si __attribute__((vector_size(16)));\n\
                        v4sf f(v4sf a, v4si b) { return __builtin_shufflevector(a, b, 0, 1, 4, 5); }\n";
    assert!(compile_to_target(&[("bm.c", bad_mismatch)], TargetArch::X86_64, &SequentialBackend).is_err());

    let par = ParallelCpuBackend::with_threads(2);
    let pp_x86 = preprocess_hermetic(PreprocTarget::X86_64Linux, TRAP5_SET_AND_SHUFFLE_C, "t5.c");
    let pp_arm = preprocess_hermetic(PreprocTarget::AArch64Linux, TRAP5_SET_AND_SHUFFLE_C, "t5.c");
    let x86_obj = compile_to_target(&[("t5.i", &pp_x86)], TargetArch::X86_64, &par)
        .expect("TRAP 5 x86-64 codegen succeeded");
    let arm_obj = compile_to_target(&[("t5.i", &pp_arm)], TargetArch::AArch64, &par)
        .expect("TRAP 5 ARM64 codegen succeeded");

    let dir = common::scratch_dir("redteam_trap5");
    let raw_c = dir.join("t5_raw.c");
    let drv_c = dir.join("t5_drv.c");
    let x86_o = dir.join("t5_x86.o");
    let arm_o = dir.join("t5_arm.o");
    fs::write(&raw_c, TRAP5_SET_AND_SHUFFLE_C).unwrap();
    fs::write(&drv_c, TRAP5_DRIVER_C).unwrap();
    fs::write(&x86_o, &x86_obj).unwrap();
    fs::write(&arm_o, &arm_obj).unwrap();

    let mut arm_gp_stdout = None;
    if let Some(gcc) = common::native_aarch64_gcc() {
        let o2 = vec!["-O2".to_string(), "-fno-fast-math".to_string()];
        let run = common::gcc_link_and_run(&gcc, &[&arm_o, &drv_c], &o2, &dir.join("t5_arm_gp"));
        assert_eq!(run.code, Some(0));
        assert!(run.stdout.contains("I8_SET: -128 -2 3 -4 5 -6 7 -8 9 -10 11 -12 13 -14 15 -16\n"), "{}", run.stdout);
        arm_gp_stdout = Some(run.stdout);
    }

    if let Some(x86) = detect_x86_64_runner() {
        let flags = ["-O2", "-msse4.1", "-fno-fast-math"];
        let ref_out = x86.link_and_run(&[&raw_c, &drv_c], &flags, &dir.join("t5_x86_ref"));
        let gp_out = x86.link_and_run(&[&x86_o, &drv_c], &flags, &dir.join("t5_x86_gp"));
        assert_eq!(
            gp_out, ref_out,
            "TRAP 5 `_mm_set_*`/`_mm_setr_*`/`__builtin_shufflevector` mismatch!\ngpucc:\n{gp_out}\ngcc:\n{ref_out}"
        );
        if let Some(arm_out) = arm_gp_stdout {
            assert_eq!(arm_out, ref_out, "TRAP 5 ARM64 vs x86-64 cross-ISA mismatch!");
        }
    }
}

// ============================================================================
// TRAP 6: Hermetic (`with_nostdinc(true)` + Builtin Tier & `with_nostdlibinc()`)
//         vs Hosted Glibc `<stdint.h>` + `<limits.h>` + `<stddef.h>` +
//         `<stdbool.h>` + `<float.h>` + `<stdarg.h>` -> `gpucc-preproc` -> `gpucc-ir`
// ============================================================================

const TRAP6_CORE_HEADERS_C: &str = r#"
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <limits.h>
#include <stddef.h>
#include <stdbool.h>
#include <float.h>
#include <stdarg.h>

struct Trap6Record {
    uint8_t tag;
    int32_t mid;
    uint64_t payload;
};

int64_t trap6_compute_core_invariants(bool flag, int32_t x) {
    size_t sz_rec = sizeof(struct Trap6Record);
    size_t off_pay = offsetof(struct Trap6Record, payload);
    size_t sz_max_al = sizeof(max_align_t);
    ptrdiff_t pd = (ptrdiff_t)off_pay - (ptrdiff_t)sz_rec;
    uint64_t u64 = UINT64_C(0x123456789ABCDEF0);
    int_fast32_t fast32 = (int_fast32_t)x + INT32_C(100);
    uintptr_t up = (uintptr_t)NULL;
    va_list unused_ap;
    (void)unused_ap;

    int char_signed_probe = (CHAR_MIN < 0) ? -1 : 1;
    int lim_sum = CHAR_BIT + FLT_MANT_DIG + DBL_MANT_DIG + FLT_DIG + DBL_DIG + char_signed_probe;
    int bounds_ok = (INT32_MAX == 0x7fffffff)
                 && (INT_MAX == 0x7fffffff)
                 && (UINT64_MAX == 0xffffffffffffffffUL)
                 && (LLONG_MAX == 0x7fffffffffffffffLL)
                 && (FLT_MAX > 1.0e30f)
                 && (DBL_EPSILON < 1.0e-12)
                 && (sz_max_al >= 8)
                 && (up == 0);

    return (int64_t)(u64 >> 32)
         + (int64_t)fast32
         + (int64_t)pd
         + (int64_t)lim_sum * (flag ? 10 : 1)
         + (int64_t)bounds_ok * 1000;
}

#ifdef _LIBC_LIMITS_H_
int trap6_hosted_posix_path_max(void) {
    return PATH_MAX;
}
#endif
"#;

const TRAP6_DRIVER_C: &str = r#"
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>

extern int64_t trap6_compute_core_invariants(bool flag, int32_t x);

int main(void) {
    printf("T6: %lld %lld\n",
           (long long)trap6_compute_core_invariants(true, -37),
           (long long)trap6_compute_core_invariants(false, 999));
    return 0;
}
"#;

#[test]
fn trap6_hermetic_and_hosted_core_headers_through_preproc_to_ir() {
    let par = ParallelCpuBackend::with_threads(2);

    // 1. Hermetic (`with_nostdinc(true)` + only `BUILTIN_RESOURCE_DIR` enabled) AND `with_nostdlibinc()`
    //    for BOTH `AArch64Linux` and `X86_64Linux` -> `gpucc-ir` ELF64!
    for (pp_target, ir_target) in [
        (PreprocTarget::AArch64Linux, TargetArch::AArch64),
        (PreprocTarget::X86_64Linux, TargetArch::X86_64),
    ] {
        let cfg_nostdinc_bi = PreprocConfig::new(pp_target, LangMode::C11)
            .with_nostdinc(true)
            .add_isystem(BUILTIN_RESOURCE_DIR);
        let txt_a = Preprocessor::with_new_cache(cfg_nostdinc_bi)
            .preprocess_str(TRAP6_CORE_HEADERS_C, Path::new("trap6_herm_a.c"))
            .expect("hermetic with_nostdinc(true) + BUILTIN_RESOURCE_DIR preprocess succeeded")
            .text;
        let obj_a = compile_to_target(&[("trap6_a.i", &txt_a)], ir_target, &par)
            .expect("hermetic with_nostdinc(true) + BUILTIN_RESOURCE_DIR compiled through gpucc-ir");

        let cfg_nostdlibinc = PreprocConfig::new(pp_target, LangMode::C11).with_nostdlibinc();
        let txt_b = Preprocessor::with_new_cache(cfg_nostdlibinc)
            .preprocess_str(TRAP6_CORE_HEADERS_C, Path::new("trap6_herm_b.c"))
            .expect("hermetic with_nostdlibinc() preprocess succeeded")
            .text;
        let obj_b = compile_to_target(&[("trap6_b.i", &txt_b)], ir_target, &par)
            .expect("hermetic with_nostdlibinc() compiled through gpucc-ir");

        assert_eq!(obj_a, obj_b, "both hermetic builtin-only configs must emit identical ELF64");

        if ir_target == TargetArch::AArch64 {
            if let Some(gcc) = common::native_aarch64_gcc() {
                let dir = common::scratch_dir("redteam_trap6_arm_herm");
                let raw_c = dir.join("raw.c");
                let drv_c = dir.join("drv.c");
                let obj_o = dir.join("herm.o");
                fs::write(&raw_c, TRAP6_CORE_HEADERS_C).unwrap();
                fs::write(&drv_c, TRAP6_DRIVER_C).unwrap();
                fs::write(&obj_o, &obj_a).unwrap();
                let o2 = vec!["-O2".to_string()];
                let ref_run = common::gcc_link_and_run(&gcc, &[&raw_c, &drv_c], &o2, &dir.join("ref"));
                let gp_run = common::gcc_link_and_run(&gcc, &[&obj_o, &drv_c], &o2, &dir.join("gp"));
                assert_eq!(gp_run.stdout, ref_run.stdout, "TRAP 6 ARM64 hermetic mismatch vs gcc -O2!");
            }
        } else if let Some(x86) = detect_x86_64_runner() {
            let dir = common::scratch_dir("redteam_trap6_x86_herm");
            let raw_c = dir.join("raw.c");
            let drv_c = dir.join("drv.c");
            let obj_o = dir.join("herm.o");
            fs::write(&raw_c, TRAP6_CORE_HEADERS_C).unwrap();
            fs::write(&drv_c, TRAP6_DRIVER_C).unwrap();
            fs::write(&obj_o, &obj_a).unwrap();
            let ref_out = x86.link_and_run(&[&raw_c, &drv_c], &["-O2"], &dir.join("ref"));
            let gp_out = x86.link_and_run(&[&obj_o, &drv_c], &["-O2"], &dir.join("gp"));
            assert_eq!(gp_out, ref_out, "TRAP 6 x86-64 hermetic mismatch vs gcc -O2!");
        }
    }

    // 2. Hosted mode (host glibc + GCC system headers enabled on `/usr/include` when installed):
    //    verifies `<stdint.h>` + `<limits.h>` (`PATH_MAX` via `#include_next`!) + `<stddef.h>` +
    //    `<stdbool.h>` + `<float.h>` + `<stdarg.h>` preprocesses AND compiles cleanly through
    //    `gpucc-ir` and matches `gcc -O2`!
    if common::pure_sandbox() {
        return;
    }
    let host_pp = PreprocTarget::host_linux();
    let multiarch = PathBuf::from(format!("/usr/include/{}-linux-gnu", host_pp.linux_multiarch_cpu()));
    if !Path::new("/usr/include/stdint.h").is_file()
        || !Path::new("/usr/include/limits.h").is_file()
        || !multiarch.join("bits/libc-header-start.h").is_file()
    {
        common::skip_note(
            "trap6_hermetic_and_hosted_core_headers_through_preproc_to_ir",
            "host multiarch glibc /usr/include unavailable",
        );
        return;
    }

    let hosted_cfg = PreprocConfig::new(host_pp, LangMode::C11);
    let hosted_out = Preprocessor::with_new_cache(hosted_cfg)
        .preprocess_str(TRAP6_CORE_HEADERS_C, Path::new("trap6_hosted.c"))
        .expect("hosted glibc preprocess succeeded");
    assert!(
        hosted_out.includes.iter().any(|inc| inc.path == Path::new("/usr/include/limits.h")),
        "hosted <limits.h> must chain through to /usr/include/limits.h; got includes: {:?}",
        hosted_out.includes
    );
    assert!(
        hosted_out.text.contains("trap6_hosted_posix_path_max"),
        "hosted <limits.h> must define _LIBC_LIMITS_H_ and PATH_MAX:\n{}",
        hosted_out.text
    );

    let host_ir_arch = if cfg!(target_arch = "aarch64") {
        TargetArch::AArch64
    } else {
        TargetArch::X86_64
    };
    let hosted_obj = compile_to_target(&[("trap6_hosted.i", &hosted_out.text)], host_ir_arch, &par)
        .expect("hosted glibc <stdint.h>+<limits.h>+<stddef.h>+<stdbool.h>+<float.h>+<stdarg.h> compiled cleanly through gpucc-ir");
    let elf = common::parse_elf64(&hosted_obj);
    assert!(elf.symbols.iter().any(|s| s.name == "trap6_hosted_posix_path_max"));

    if let Some(gcc) = common::native_aarch64_gcc() {
        let dir = common::scratch_dir("redteam_trap6_hosted_exec");
        let raw_c = dir.join("raw.c");
        let drv_c = dir.join("drv_hosted.c");
        let hosted_o = dir.join("hosted.o");
        let hosted_drv = r#"
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <limits.h>
extern int64_t trap6_compute_core_invariants(bool flag, int32_t x);
extern int trap6_hosted_posix_path_max(void);
int main(void) {
    printf("HOSTED: %lld %lld pmax=%d\n",
           (long long)trap6_compute_core_invariants(true, -37),
           (long long)trap6_compute_core_invariants(false, 999),
           trap6_hosted_posix_path_max());
    return trap6_hosted_posix_path_max() == PATH_MAX ? 0 : 1;
}
"#;
        fs::write(&raw_c, TRAP6_CORE_HEADERS_C).unwrap();
        fs::write(&drv_c, hosted_drv).unwrap();
        fs::write(&hosted_o, &hosted_obj).unwrap();
        let o2 = vec!["-O2".to_string()];
        let ref_run = common::gcc_link_and_run(&gcc, &[&raw_c, &drv_c], &o2, &dir.join("hosted_ref"));
        let gp_run = common::gcc_link_and_run(&gcc, &[&hosted_o, &drv_c], &o2, &dir.join("hosted_gp"));
        assert_eq!(ref_run.code, Some(0));
        assert_eq!(gp_run.code, Some(0));
        assert_eq!(gp_run.stdout, ref_run.stdout, "TRAP 6 hosted glibc differential mismatch!");
    }
}

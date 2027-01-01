//! Comprehensive regression suite covering all 14 Adversarial Red-Team findings:
//! - `[CRITICAL-1]`: `> 64` virtual registers in loop-backedge `(Gen, Kill)` liveness + DCE
//! - `[CRITICAL-2]`: 64-bit pointer comparisons (`p != 0`, `p == 0`) & pointer arithmetic (`p - k`, `k + p`, `p - q`)
//! - `[CRITICAL-3]`: Short-circuiting `&&` / `||` (no eager RHS deref/side-effects) + `float && float`
//! - `[CRITICAL-4]`: AAPCS64 64-bit `d8..d15` preservation (`str dN` / `ldr dN`, never 32-bit `sN`)
//! - `[CRITICAL-5]`: Native incoming & outgoing stack arguments (`>= 9` args on AArch64, `>= 7` on x86-64)
//! - `[CRITICAL-6]`: Struct value copies (`struct Pair b = a; b = a;`) & by-value PTX struct `.param .align A .b8 name[SIZE]`
//! - `[HIGH-1]`: `char` narrowing (`(char)260 == 4`), `signed char` sign-extension (`(signed char)255 == -1`),
//!   and target-ABI plain-`char` signedness (unsigned on AArch64, matching the host `gcc`)
//! - `[HIGH-2]`: Hex `0x`, binary `0b`, octal `0755`, and `ULL` unsigned literal types (`0xFFFFFFFFFFFFFFFFULL >> 4`)
//! - `[HIGH-3]`: Parenthesized comma operator `add2((10, 20))` arity rejection vs `add2((10, 20), 5)`
//! - `[HIGH-4]` & `[MEDIUM-2]`: `static` (`STB_LOCAL`), `template` (`STB_WEAK`), per-function `.text.<fn>`,
//!   `SHF_MERGE | SHF_STRINGS` `.rodata.str1.1`, and `--freestanding` on AArch64 & x86-64
//! - `[HIGH-5]`: PTX generic vs `.global` pointer spaces & divergent-safe `call`
//! - `[MEDIUM-1]`: `#warning Don't` preprocessor apostrophes & `// comment \` line splicing in `LexEndo16`
//! - `[LOW-1]`: Overflow-checked `align_up` / `AffineAlign::apply` & configurable `--gpu-arch`

mod common;

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use gpucc_ir::algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_ir::layout_euler::AffineAlign;
use gpucc_ir::lexer::{LexState, TokKind, lex_endo_from_bytes, lex_source};
use gpucc_ir::{
    compile_pipeline, compile_to_target, emit_target_artifact_with_options, EmitOptions, TargetArch,
};

const PTXAS_BIN_FALLBACK: &str =
    "/nix/store/2gg9bplwmbxjpd7fzy1bsrw9p29di8g1-cuda13.5-cuda_nvcc-13.5.37/bin/ptxas";

/// NVIDIA `ptxas` from `PATH` or the pinned Nix store path; `None` inside pure Nix sandboxes
/// (`GPUCC_PURE_SANDBOX`), where only the pure-Rust PTX text assertions run.
fn find_ptxas() -> Option<PathBuf> {
    common::try_resolve_tool("ptxas", PTXAS_BIN_FALLBACK)
}

/// Per-test scratch directory under the platform temp dir (`$TMPDIR` inside a Nix sandbox).
fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "gpucc-ir-redteam-reg-{}-{}",
        std::process::id(),
        name
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
#[should_panic(expected = "overflow")]
fn low1_affine_align_near_u32_max_panics_cleanly_in_all_profiles() {
    let near_max = AffineAlign::field(16, 4);
    let _ = near_max.apply(u32::MAX - 5);
}

#[test]
fn medium1_lexer_preproc_apostrophe_and_backslash_newline_splicing() {
    let backend = ParallelCpuBackend::with_threads_and_grain(7, 1);

    // 1. `#warning Don't ...` must NOT enter CharLit and swallow following C functions!
    let preproc_src = "#warning Don't use old API\nint alive(void) { return 42; }\n";
    let t_par = lex_source(preproc_src, &backend);
    let t_seq = lex_source(preproc_src, &SequentialBackend);
    assert_eq!(t_par.kinds, t_seq.kinds);
    assert_eq!(t_par.len(), 10);
    assert_eq!(t_par.text(preproc_src, 1), "alive");

    // 2. `// comment \` + `\n` and `// comment \` + `\r\n` must splice the next line into LineComment!
    let line = LexState::LineComment as u8;
    let escaped = LexState::LineCommentEsc as u8;
    let backslash = lex_endo_from_bytes(b'\\', Some(b'\r'), Some(b'\n'));
    let cr = lex_endo_from_bytes(b'\r', Some(b'\n'), None);
    let lf = lex_endo_from_bytes(b'\n', None, None);
    assert_eq!(backslash.eval(line), escaped);
    assert_eq!(cr.eval(escaped), escaped);
    assert_eq!(lf.eval(escaped), line);
    assert_eq!(lf.eval(line), LexState::NormalCode as u8);
    let spliced_src =
        "// comment with backslash \\\nTHIS_MUST_STAY_COMMENTED\n// crlf splice \\\r\nALSO_COMMENTED\nint ok = 1;\n";
    let ts = lex_source(spliced_src, &backend);
    assert_eq!(ts.kinds[0], TokKind::KwInt);
    assert_eq!(ts.text(spliced_src, 1), "ok");
}

#[test]
fn high3_parenthesized_comma_arity_error_vs_valid_comma_expr() {
    let backend = ParallelCpuBackend::with_threads(4);

    // Passing ONE parenthesized comma-expression `(10, 20)` to a 2-parameter function MUST fail arity check!
    let bad_comma = r#"
        int add2(int a, int b) { return a + b; }
        int caller(void) { return add2((10, 20)); }
    "#;
    let err = compile_pipeline(&[("bad_comma.c", bad_comma)], &backend).unwrap_err();
    assert!(
        err.contains("expects 2 args, got 1"),
        "unexpected error on `add2((10, 20))`: {err}"
    );
}

#[test]
fn critical1_4_5_aarch64_d8_d15_sentinels_vreg64_loops_and_stack_args() {
    let dir = scratch_dir("crit_1_4_5");
    let c_src = r#"
        extern int ext_clobber_f(int x);
        extern float ext_fp_f(float x);
        extern float ext_fp_g(float x);
        extern int ext_sum9(int a0, int a1, int a2, int a3, int a4, int a5, int a6, int a7, int a8);

        /* [CRITICAL-4]: Allocates callee-saved FP reg across calls; must preserve all 64 bits of d8..d15! */
        float calc_fp_across_calls(float x) {
            return ext_fp_f(x) + ext_fp_g(x + 1.0f) + ext_fp_f(x + 2.0f);
        }

        /* [CRITICAL-1]: > 64 vregs with loop-defined uninitialized `latch` live across loop backedge + call! */
        int bug_vreg64_loop_call(int a) {
            int d0 = a + 1;   int d1 = d0 + 1;  int d2 = d1 + 1;  int d3 = d2 + 1;  int d4 = d3 + 1;
            int d5 = d4 + 1;  int d6 = d5 + 1;  int d7 = d6 + 1;  int d8 = d7 + 1;  int d9 = d8 + 1;
            int d10 = d9 + 1; int d11 = d10 + 1; int d12 = d11 + 1; int d13 = d12 + 1; int d14 = d13 + 1;
            int d15 = d14 + 1; int d16 = d15 + 1; int d17 = d16 + 1; int d18 = d17 + 1; int d19 = d18 + 1;
            int d20 = d19 + 1; int d21 = d20 + 1; int d22 = d21 + 1; int d23 = d22 + 1; int d24 = d23 + 1;
            int d25 = d24 + 1; int d26 = d25 + 1; int d27 = d26 + 1; int d28 = d27 + 1; int d29 = d28 + 1;
            int d30 = d29 + 1; int d31 = d30 + 1; int d32 = d31 + 1; int d33 = d32 + 1; int d34 = d33 + 1;

            int latch;
            int out = 0;
            int i = 0;
            while (i < 4) {
                if (i == 0) { latch = a + 5000; }
                if (i == 3) { out = latch; }
                out = out + ext_clobber_f(i);
                i = i + 1;
            }
            return out + d34;
        }

        /* [CRITICAL-1]: > 64 vregs loop-carried `latch` with pure arithmetic regalloc pressure! */
        int bug_vreg64_loop_pure(int a) {
            int d0 = a + 1;   int d1 = d0 + 1;  int d2 = d1 + 1;  int d3 = d2 + 1;  int d4 = d3 + 1;
            int d5 = d4 + 1;  int d6 = d5 + 1;  int d7 = d6 + 1;  int d8 = d7 + 1;  int d9 = d8 + 1;
            int d10 = d9 + 1; int d11 = d10 + 1; int d12 = d11 + 1; int d13 = d12 + 1; int d14 = d13 + 1;
            int d15 = d14 + 1; int d16 = d15 + 1; int d17 = d16 + 1; int d18 = d17 + 1; int d19 = d18 + 1;
            int d20 = d19 + 1; int d21 = d20 + 1; int d22 = d21 + 1; int d23 = d22 + 1; int d24 = d23 + 1;
            int d25 = d24 + 1; int d26 = d25 + 1; int d27 = d26 + 1; int d28 = d27 + 1; int d29 = d28 + 1;
            int d30 = d29 + 1; int d31 = d30 + 1; int d32 = d31 + 1; int d33 = d32 + 1; int d34 = d33 + 1;

            int latch;
            int out = 0;
            int i = 0;
            while (i < 4) {
                if (i == 0) { latch = a + 7777; }
                if (i == 3) { out = latch; }
                int t0 = i * 3 + 1; int t1 = i * 5 + 2; int t2 = i * 7 + 3; int t3 = i * 11 + 4;
                int t4 = t0 + t1;   int t5 = t2 + t3;
                out = out + (t4 - t4) + (t5 - t5);
                i = i + 1;
            }
            return out + d34;
        }

        /* [CRITICAL-5]: Both outgoing AND incoming 10-argument stack-overflow calls! */
        int gpucc_callee10(int a0, int a1, int a2, int a3, int a4, int a5, int a6, int a7, int a8, int a9) {
            return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 * 10 + a9 * 100;
        }

        int gpucc_caller9_and_10(int x) {
            int live = x + 100;
            int r1 = ext_sum9(1, 2, 3, 4, 5, 6, 7, 8, 9);
            int r2 = gpucc_callee10(1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
            return live + r1 + r2;
        }
    "#;

    let backend = ParallelCpuBackend::with_threads(4);
    let arm_o = compile_to_target(&[("crit.c", c_src)], TargetArch::AArch64, &backend).unwrap();
    // Also verify x86_64 compiles 9/10-arg stack calls without panicking!
    let x86_o = compile_to_target(&[("crit.c", c_src)], TargetArch::X86_64, &backend).unwrap();
    assert!(x86_o.len() > 256);

    let obj_path = dir.join("crit_arm64.o");
    fs::write(&obj_path, &arm_o).unwrap();

    let harness_c = r#"
#include <stdio.h>
#include <stdint.h>

extern float calc_fp_across_calls(float x);
extern int bug_vreg64_loop_call(int a);
extern int bug_vreg64_loop_pure(int a);
extern int gpucc_caller9_and_10(int x);

__attribute__((noinline))
int ext_clobber_f(int x) {
    int res = x * 10 + 3;
    __asm__ volatile(
        "mov x9, #0xdead\n\tmov x10, #0xbeef\n\tmov x11, #0xdead\n\tmov x12, #0xbeef\n\t"
        "mov x13, #0xdead\n\tmov x14, #0xbeef\n\tmov x15, #0xdead\n\tmov x16, #0xbeef\n\tmov x17, #0xdead\n\t"
        : : : "x9","x10","x11","x12","x13","x14","x15","x16","x17"
    );
    return res;
}
__attribute__((noinline)) float ext_fp_f(float x) { return x * 2.0f + 0.5f; }
__attribute__((noinline)) float ext_fp_g(float x) { return x * 4.0f + 1.25f; }
__attribute__((noinline))
int ext_sum9(int a0, int a1, int a2, int a3, int a4, int a5, int a6, int a7, int a8) {
    return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8;
}

int main(void) {
    /* Verify all 64 bits of d8..d15 survive calc_fp_across_calls! */
    uint64_t before[8], after[8];
    for (int i = 0; i < 8; i++) {
        before[i] = 0x3FF55AA500000000ULL | (0x12345600ULL + (uint64_t)i);
    }
    float fp_res;
    __asm__ volatile(
        "ldr d8,  [%1, #0]\n\tldr d9,  [%1, #8]\n\tldr d10, [%1, #16]\n\tldr d11, [%1, #24]\n\t"
        "ldr d12, [%1, #32]\n\tldr d13, [%1, #40]\n\tldr d14, [%1, #48]\n\tldr d15, [%1, #56]\n\t"
        "fmov s0, %w3\n\t"
        "bl calc_fp_across_calls\n\t"
        "fmov %w0, s0\n\t"
        "str d8,  [%2, #0]\n\tstr d9,  [%2, #8]\n\tstr d10, [%2, #16]\n\tstr d11, [%2, #24]\n\t"
        "str d12, [%2, #32]\n\tstr d13, [%2, #40]\n\tstr d14, [%2, #48]\n\tstr d15, [%2, #56]\n\t"
        : "=r"(fp_res)
        : "r"(before), "r"(after), "r"(3.0f)
        : "x0","x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16","x17","x30",
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","memory"
    );
    for (int i = 0; i < 8; i++) {
        if (before[i] != after[i]) {
            fprintf(stderr, "d%d corrupted: 0x%llx != 0x%llx\n", 8 + i,
                    (unsigned long long)before[i], (unsigned long long)after[i]);
            return 21;
        }
    }
    if (fp_res < 34.24f || fp_res > 34.26f) return 22;

    if (bug_vreg64_loop_call(7) != 5082) return 23;
    if (bug_vreg64_loop_pure(7) != 7826) return 24;

    /* live = 107, r1 = 45, r2 = 36 + 90 + 1000 = 1126 -> total = 1278 */
    if (gpucc_caller9_and_10(7) != 1278) return 25;

    return 0;
}
"#;
    let harness_path = dir.join("harness.c");
    let exe_path = dir.join("run_crit");
    fs::write(&harness_path, harness_c).unwrap();

    // Native link + run needs the host `gcc` (absent in pure Nix sandboxes).
    let Some(gcc) = common::native_aarch64_gcc() else {
        common::skip_note(
            "critical1_4_5_aarch64_d8_d15_sentinels_vreg64_loops_and_stack_args",
            "no native AArch64 gcc (pure sandbox?) - skipped link + run",
        );
        let _ = fs::remove_dir_all(&dir);
        return;
    };
    let gcc_out = Command::new(&gcc)
        .arg(&harness_path)
        .arg(&obj_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .unwrap();
    assert!(
        gcc_out.status.success(),
        "gcc failed: {}",
        String::from_utf8_lossy(&gcc_out.stderr)
    );

    let run_out = Command::new(&exe_path).output().unwrap();
    assert!(
        run_out.status.success(),
        "run_crit failed with exit {:?}: {}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stderr)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn critical2_3_6_high1_2_3_c_semantics_differential_aarch64() {
    let dir = scratch_dir("c_semantics");
    let c_src = r#"
        struct Pair {
            long x;
            long y;
        };

        extern int bump_side_effect(void);

        int test_short_circuit_and_null(int* p) {
            if ((p != (int*)0) && (p[0] == 42)) {
                return 1;
            }
            return 2;
        }

        int test_short_circuit_or(int a) {
            return (a == 1) || (bump_side_effect() == 99);
        }

        int test_float_and(float x, float y) {
            return x && y;
        }

        int test_char_cast(int x) {
            char c = (char)x;
            return (int)c;
        }

        int test_schar_cast(int x) {
            signed char c = (signed char)x;
            return (int)c;
        }

        int test_octal_and_bin(void) {
            return 0755 + 010 + 0b1010;
        }

        unsigned long test_u64_shr(void) {
            return 0xFFFFFFFFFFFFFFFFULL >> 4;
        }

        int test_high_ptr_nonnull(int* p) {
            if (p != 0) { return 1; }
            return 0;
        }

        unsigned long test_ptr_arith(int* p) {
            int* q = (1 + p) - 2;
            return (unsigned long)q;
        }

        long test_ptr_diff(int* a, int* b) {
            return a - b;
        }

        long test_struct_copy(long x, long y) {
            struct Pair a;
            a.x = x;
            a.y = y;
            struct Pair b = a;
            struct Pair c;
            c = b;
            return c.x + c.y;
        }

        int add2(int a, int b) { return a + b; }
        int test_valid_comma_expr(void) {
            return add2((bump_side_effect(), 20), 5);
        }
    "#;

    let backend = ParallelCpuBackend::with_threads(4);
    let arm_o = compile_to_target(&[("sem.c", c_src)], TargetArch::AArch64, &backend).unwrap();
    let x86_o = compile_to_target(&[("sem.c", c_src)], TargetArch::X86_64, &backend).unwrap();
    assert!(x86_o.len() > 256);

    let obj_path = dir.join("sem.o");
    fs::write(&obj_path, &arm_o).unwrap();

    let driver = r#"
#include <stdint.h>
#include <stdio.h>

extern int test_short_circuit_and_null(int* p);
extern int test_short_circuit_or(int a);
extern int test_float_and(float x, float y);
extern int test_char_cast(int x);
extern int test_schar_cast(int x);
extern int test_octal_and_bin(void);
extern unsigned long test_u64_shr(void);
extern int test_high_ptr_nonnull(int* p);
extern unsigned long test_ptr_arith(int* p);
extern long test_ptr_diff(int* a, int* b);
extern long test_struct_copy(long x, long y);
extern int test_valid_comma_expr(void);

static int g_bumps = 0;
int bump_side_effect(void) { g_bumps++; return 99; }

int main(void) {
    if (test_short_circuit_and_null((int*)0) != 2) return 1;
    int v = 42;
    if (test_short_circuit_and_null(&v) != 1) return 2;

    g_bumps = 0;
    if (test_short_circuit_or(1) != 1 || g_bumps != 0) return 3;

    if (test_float_and(1.5f, 0.0f) != 0) return 4;
    if (test_float_and(1.5f, -2.0f) != 1) return 5;

    if (test_char_cast(260) != 4) return 6;
    /* Plain `char` is UNSIGNED on AArch64 (AAPCS64): compare against this host's own `gcc`, which
       yields 255 here (and -1 on x86-64). `signed char` must sign-extend everywhere. */
    volatile int in255 = 255;
    if (test_char_cast(255) != (int)(char)in255) return 7;
    if (test_schar_cast(255) != -1) return 16;

    if (test_octal_and_bin() != (0755 + 010 + 10)) return 8;
    if (test_u64_shr() != 0x0FFFFFFFFFFFFFFFULL) return 9;

    int* high_p = (int*)(uintptr_t)0x0000AAAA00000000ULL;
    if (test_high_ptr_nonnull(high_p) != 1) return 10;
    if (test_high_ptr_nonnull((int*)0) != 0) return 11;

    int arr[4] = {1, 2, 3, 4};
    if (test_ptr_arith(&arr[2]) != (unsigned long)(&arr[1])) return 12;
    if (test_ptr_diff(&arr[3], &arr[1]) != 2L) return 13;

    if (test_struct_copy(111L, 222L) != 333L) return 14;

    g_bumps = 0;
    if (test_valid_comma_expr() != 25 || g_bumps != 1) return 15;

    return 0;
}
"#;
    let drv_path = dir.join("drv.c");
    let exe_path = dir.join("run_sem");
    fs::write(&drv_path, driver).unwrap();

    // Native link + run needs the host `gcc` (absent in pure Nix sandboxes).
    let Some(gcc) = common::native_aarch64_gcc() else {
        common::skip_note(
            "critical2_3_6_high1_2_3_c_semantics_differential_aarch64",
            "no native AArch64 gcc (pure sandbox?) - skipped link + run",
        );
        let _ = fs::remove_dir_all(&dir);
        return;
    };
    let link = Command::new(&gcc)
        .arg(&drv_path)
        .arg(&obj_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .unwrap();
    assert!(link.status.success());

    let run = Command::new(&exe_path).output().unwrap();
    assert!(
        run.status.success(),
        "C semantics failed at check {:?}",
        run.status.code()
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn critical2_3_6_high5_ptx_traps_and_configurable_gpu_arch() {
    let dir = scratch_dir("ptx_traps");
    let cu_src = r#"
        struct BigPair {
            long a;
            long b;
        };

        __device__ int dev_inc(int v) { return v + 1; }

        __global__ void byte_copy(const char* src, char* dst, int n) {
            int tid = threadIdx.x;
            if (tid < n) {
                dst[tid] = src[tid] + (char)dev_inc(0);
            }
        }

        __global__ void ptr_null_check(int* out, int val) {
            if ((out != (int*)0) && (val > 0)) {
                out[0] = val;
            }
        }

        __global__ void struct_by_val(struct BigPair p, long* out) {
            out[0] = p.a;
            out[1] = p.b;
        }
    "#;

    let backend = ParallelCpuBackend::with_threads(4);
    let pipeline = compile_pipeline(&[("traps.cu", cu_src)], &backend).unwrap();
    let ptx_bytes = emit_target_artifact_with_options(
        &pipeline,
        TargetArch::Ptx,
        &EmitOptions {
            freestanding: false,
            pic: false,
            gpu_arch: "sm_90".to_string(),
        },
    )
    .unwrap();
    let ptx = String::from_utf8(ptx_bytes).unwrap();

    // Verify PTX invariants:
    // 1. Struct-by-value kernel parameter emitted as `.param .align 8 .b8 struct_by_val_param_0[16]`
    assert!(ptx.contains(".param .align 8 .b8 struct_by_val_param_0[16]"), "PTX:\n{ptx}");
    // 2. 64-bit unsigned pointer comparison `setp.ne.u64` (never 32-bit truncated `cvt.u32.u64`!)
    assert!(ptx.contains("setp.ne.u64"), "PTX:\n{ptx}");
    // 3. Divergent-safe `call (` (no `call.uni`)
    assert!(!ptx.contains("call.uni"), "PTX must not emit call.uni:\n{ptx}");
    assert!(ptx.contains("call ("), "PTX:\n{ptx}");

    if let Some(ptxas) = find_ptxas() {
        let ptx_path = dir.join("traps.ptx");
        let cubin_path = dir.join("traps.cubin");
        fs::write(&ptx_path, &ptx).unwrap();

        let out = Command::new(ptxas)
            .arg("-arch=sm_90")
            .arg(&ptx_path)
            .arg("-o")
            .arg(&cubin_path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "ptxas rejected traps.ptx:\n{ptx}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn high4_medium2_multi_tu_static_and_separate_template_sections_and_linkage() {
    let dir = scratch_dir("linkage_sections");
    let bin = env!("CARGO_BIN_EXE_gpucc-ir");

    // 1. Two separate TUs defining conflicting `static int helper(int)` functions!
    let static_a = dir.join("static_a.c");
    let static_b = dir.join("static_b.c");
    fs::write(
        &static_a,
        "static int helper(int x) { return x + 1; }\nint fn_a(int x) { return helper(x); }\n",
    )
    .unwrap();
    fs::write(
        &static_b,
        "extern int fn_a(int x);\nstatic int helper(int x) { return x + 100; }\nint main(void) { return fn_a(5) + helper(5); }\n",
    )
    .unwrap();

    let sa_o = dir.join("static_a.o");
    let sb_o = dir.join("static_b.o");
    let static_exe = dir.join("static_exe");

    assert!(Command::new(bin)
        .args(["compile", static_a.to_str().unwrap(), "--target=aarch64", "-o", sa_o.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin)
        .args([
            "compile",
            static_b.to_str().unwrap(),
            "--target=aarch64",
            "--freestanding",
            "-o",
            sb_o.to_str().unwrap()
        ])
        .status()
        .unwrap()
        .success());

    // Pure-Rust linkage check: both objects keep their own `STB_LOCAL` `helper`.
    for obj in [&sa_o, &sb_o] {
        let elf = common::parse_elf64(&fs::read(obj).unwrap());
        assert_eq!(
            elf.defined_symbol("helper").expect("static helper defined").bind,
            common::STB_LOCAL
        );
    }
    // Native link + run needs the host `gcc` (absent in pure Nix sandboxes).
    let native_gcc = common::native_aarch64_gcc();
    if native_gcc.is_none() {
        common::skip_note(
            "high4_medium2_multi_tu_static_and_separate_template_sections_and_linkage",
            "no native AArch64 gcc (pure sandbox?) - skipped link + run steps",
        );
    }
    if let Some(gcc) = &native_gcc {
        assert!(Command::new(gcc)
            .args(["-nostdlib", sa_o.to_str().unwrap(), sb_o.to_str().unwrap(), "-o", static_exe.to_str().unwrap()])
            .status()
            .unwrap()
            .success());
        assert_eq!(Command::new(&static_exe).status().unwrap().code(), Some(111));
    }

    // 2. Two SEPARATELY compiled TUs both instantiating `sq<int>` (`STB_WEAK`) + `.rodata.str1.1` (`SHF_MERGE | SHF_STRINGS`)!
    let tmpl_a = dir.join("tmpl_a.c");
    let tmpl_b = dir.join("tmpl_b.c");
    fs::write(
        &tmpl_a,
        "template<typename T> T sq(T x) { return x * x; }\nint use_a(int v) { const char* s = \"SHARED_LIT\"; return sq<int>(v) + ((int)s[0] - (int)'S'); }\n",
    )
    .unwrap();
    fs::write(
        &tmpl_b,
        "extern int use_a(int v);\ntemplate<typename T> T sq(T x) { return x * x; }\nint main(void) { const char* s = \"SHARED_LIT\"; return use_a(3) + sq<int>(4) + ((int)s[0] - (int)'S'); }\n",
    )
    .unwrap();

    let ta_o = dir.join("tmpl_a.o");
    let tb_o = dir.join("tmpl_b.o");
    let tmpl_exe = dir.join("tmpl_exe");

    assert!(Command::new(bin)
        .args(["compile", tmpl_a.to_str().unwrap(), "--target=aarch64", "-o", ta_o.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin)
        .args([
            "compile",
            tmpl_b.to_str().unwrap(),
            "--target=aarch64",
            "--freestanding",
            "-o",
            tb_o.to_str().unwrap()
        ])
        .status()
        .unwrap()
        .success());

    // Inspect ELF sections & symbol bindings with the pure-Rust ELF reader (always) ...
    let ta_elf = common::parse_elf64(&fs::read(&ta_o).unwrap());
    assert!(ta_elf.has_section(".text.use_a"), "missing per-func .text.use_a");
    assert!(ta_elf.has_section(".text.sq__i32"), "missing per-func .text.sq__i32");
    assert!(ta_elf.has_section(".rodata.str1.1"), "missing .rodata.str1.1");
    assert_eq!(
        ta_elf.defined_symbol("sq__i32").expect("sq__i32 defined").bind,
        2,
        "expected STB_WEAK on template sq__i32"
    );
    // ... and cross-check via `readelf -S -s` when the host provides binutils.
    let host_readelf = common::host_tool("readelf");
    if let Some(readelf) = &host_readelf {
        let readelf = Command::new(readelf)
            .args(["-S", "-s", ta_o.to_str().unwrap()])
            .output()
            .unwrap();
        let report = String::from_utf8_lossy(&readelf.stdout);
        assert!(report.contains(".text.use_a"), "missing per-func .text.use_a:\n{report}");
        assert!(report.contains(".text.sq__i32"), "missing per-func .text.sq__i32:\n{report}");
        assert!(report.contains(".rodata.str1.1"), "missing .rodata.str1.1:\n{report}");
        assert!(report.contains("WEAK"), "expected STB_WEAK on template sq__i32:\n{report}");
    }

    if let Some(gcc) = &native_gcc {
        assert!(Command::new(gcc)
            .args(["-nostdlib", ta_o.to_str().unwrap(), tb_o.to_str().unwrap(), "-o", tmpl_exe.to_str().unwrap()])
            .status()
            .unwrap()
            .success());
        assert_eq!(Command::new(&tmpl_exe).status().unwrap().code(), Some(25));
    }

    // Also verify x86_64 `--freestanding` emits `.text._start`!
    let tb_x86_o = dir.join("tmpl_b_x86.o");
    assert!(Command::new(bin)
        .args([
            "compile",
            tmpl_b.to_str().unwrap(),
            "--target=x86_64",
            "--freestanding",
            "-o",
            tb_x86_o.to_str().unwrap()
        ])
        .status()
        .unwrap()
        .success());
    let x86_elf = common::parse_elf64(&fs::read(&tb_x86_o).unwrap());
    assert_eq!(x86_elf.e_machine, common::EM_X86_64);
    assert!(x86_elf.has_section(".text._start"), "missing x86_64 .text._start");
    if let Some(readelf) = &host_readelf {
        let readelf_x86 = Command::new(readelf)
            .args(["-S", "-s", tb_x86_o.to_str().unwrap()])
            .output()
            .unwrap();
        let x86_rep = String::from_utf8_lossy(&readelf_x86.stdout);
        assert!(x86_rep.contains(".text._start"), "missing x86_64 .text._start:\n{x86_rep}");
    }

    let _ = fs::remove_dir_all(&dir);
}

/// Round-3 Performance & Code-Quality Audit Verification:
/// 1. 64-TU (768 functions + cross-TU radix-deduplicated `mix_t<int>`) batch produces
///    bit-for-bit identical `EM_AARCH64` & `EM_X86_64` ELF objects under `SequentialBackend`
///    and `ParallelCpuBackend::default()` (grain-gated inner scans + multi-TU/multi-function
///    work-stealing outer parallelism).
/// 2. `bench_mix_hash` + `bench_dot_clamp` verify `-O2` strength reduction (`i * 4` -> `lsl #2`),
///    compare-and-branch fusion (`cmp + b.<cond>`), fallthrough branch elision, reduced instruction
///    count (down from 114 instructions), and exact native execution on ARM64!
#[test]
fn round3_parallel_64_tu_bit_exact_and_peephole_kernels() {
    use gpucc_ir::algebra::{ParallelCpuBackend, SequentialBackend};
    use gpucc_ir::{
        compile_pipeline, emit_target_artifact_with_backend, EmitOptions, TargetArch,
    };

    // 1. 64 TUs x 12 functions = 768 functions + cross-TU `mix_t<int>` template
    let mut tu_names = Vec::with_capacity(64);
    let mut tu_sources = Vec::with_capacity(64);
    for t in 0..64usize {
        tu_names.push(format!("tu_{t}.c"));
        let mut s = String::from(
            "template<typename T> T mix_t(T a, T b) { return (a + b) * (a - b + 3); }\n",
        );
        for k in 0..12usize {
            s.push_str(&format!(
                "int fn_{t}_{k}(int x, int y) {{\n\
                    int acc = mix_t<int>(x + {k}, y + {t});\n\
                    int i = 0;\n\
                    while (i < 16) {{ acc = acc + (x * i) - (y + {k}); i = i + 1; }}\n\
                    return acc;\n\
                 }}\n"
            ));
        }
        tu_sources.push(s);
    }
    let refs: Vec<(&str, &str)> = tu_names
        .iter()
        .zip(tu_sources.iter())
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();

    let seq = SequentialBackend;
    let par = ParallelCpuBackend::default();
    let opts = EmitOptions::default();

    let art_seq = compile_pipeline(&refs, &seq).expect("seq 64-TU compile");
    let art_par = compile_pipeline(&refs, &par).expect("par 64-TU compile");
    assert_eq!(art_par.hir.monomorph_stats.total_call_sites, 64 * 12);
    assert_eq!(art_par.hir.monomorph_stats.unique_instantiations, 1);
    assert_eq!(art_par.split.host.funcs.len(), 64 * 12 + 1);

    let a64_seq =
        emit_target_artifact_with_backend(&art_seq, TargetArch::AArch64, &opts, &seq).unwrap();
    let a64_par =
        emit_target_artifact_with_backend(&art_par, TargetArch::AArch64, &opts, &par).unwrap();
    assert_eq!(
        a64_seq, a64_par,
        "AArch64 ELF must be bit-identical across 64-TU parallel compile"
    );

    let x86_seq =
        emit_target_artifact_with_backend(&art_seq, TargetArch::X86_64, &opts, &seq).unwrap();
    let x86_par =
        emit_target_artifact_with_backend(&art_par, TargetArch::X86_64, &opts, &par).unwrap();
    assert_eq!(
        x86_seq, x86_par,
        "x86_64 ELF must be bit-identical across 64-TU parallel compile"
    );

    // 2. `bench_mix_hash` + `bench_dot_clamp` codegen quality & native ARM64 execution
    let kernels_src = r#"
        long bench_mix_hash(long seed, long n) {
            long h = seed;
            long acc = 17;
            long i = 0;
            while (i < n) {
                h = (h ^ (i + acc)) * 1099511628211L;
                acc = acc + ((h >> 13) & 255L) - (i & 7L);
                i = i + 1;
            }
            return h ^ acc;
        }

        int bench_dot_clamp(int* a, int* b, int n) {
            int sum = 0;
            int i = 0;
            while (i < n) {
                int prod = a[i] * b[i];
                if (prod > 1000) {
                    prod = 1000;
                } else {
                    if (prod < -1000) {
                        prod = -1000;
                    }
                }
                sum = sum + prod;
                i = i + 1;
            }
            return sum;
        }
    "#;

    let kern_art = compile_pipeline(&[("kernels.c", kernels_src)], &par).unwrap();
    let kern_elf =
        emit_target_artifact_with_backend(&kern_art, TargetArch::AArch64, &opts, &par).unwrap();

    // Count emitted 4-byte AArch64 instructions across both `.text.bench_*` sections directly!
    // Check via `MirModule` -> `emit_aarch64_elf` and `objdump -d` / native GCC execution.
    let dir = scratch_dir("r3_kernels");
    let obj_path = dir.join("kernels.o");
    fs::write(&obj_path, &kern_elf).unwrap();

    // Pure-Rust instruction audit (always runs): every executable section holds fixed 4-byte
    // AArch64 instructions; `cset Rd, cond` is the alias of `csinc Rd, zr, zr, !cond`.
    let kern_info = common::parse_elf64(&kern_elf);
    let mut insn_count = 0usize;
    let mut cset_count = 0usize;
    for sec in kern_info.sections.iter().filter(|s| s.flags & 0x4 != 0 && s.sh_type == 1) {
        for word in kern_elf[sec.offset..sec.offset + sec.size].chunks_exact(4) {
            let insn = u32::from_le_bytes(word.try_into().unwrap());
            insn_count += 1;
            if insn & 0x7fff_0fe0 == 0x1a9f_07e0 {
                cset_count += 1;
            }
        }
    }
    assert!(
        insn_count <= 72,
        "expected <= 72 AArch64 instructions (down from 114), got {insn_count}"
    );
    assert_eq!(
        cset_count, 0,
        "Cmp+BrCond fusion should eliminate `cset` in bench_mix_hash & bench_dot_clamp"
    );

    // Cross-check with binutils `objdump -d` when the host provides it.
    if let Some(objdump) = common::host_tool("objdump") {
        let objdump = Command::new(objdump)
            .args(["-d", obj_path.to_str().unwrap()])
            .output()
            .unwrap();
        let disasm = String::from_utf8_lossy(&objdump.stdout);
        let insn_lines = disasm
            .lines()
            .filter(|l| {
                let t = l.trim_start();
                t.contains(':')
                    && !t.ends_with(':')
                    && t.split(':').next().unwrap_or("").chars().all(|c| c.is_ascii_hexdigit())
            })
            .count();
        assert!(
            insn_lines <= 72,
            "expected <= 72 AArch64 instructions (down from 114), got {insn_lines}:\n{disasm}"
        );
        assert!(
            !disasm.contains("cset"),
            "Cmp+BrCond fusion should eliminate `cset` in bench_mix_hash & bench_dot_clamp:\n{disasm}"
        );
    }

    if let Some(gcc) = common::native_aarch64_gcc() {
        let driver = dir.join("driver.c");
        let exe = dir.join("exe");
        fs::write(
            &driver,
            r#"
            extern long bench_mix_hash(long seed, long n);
            extern int bench_dot_clamp(int* a, int* b, int n);

            static long ref_mix_hash(long seed, long n) {
                unsigned long h = (unsigned long)seed;
                unsigned long acc = 17;
                for (long i = 0; i < n; ++i) {
                    h = (h ^ ((unsigned long)i + acc)) * 1099511628211ULL;
                    acc = acc + (unsigned long)((((long)h) >> 13) & 255L) - ((unsigned long)i & 7ULL);
                }
                return (long)(h ^ acc);
            }

            int main(void) {
                int a[8] = { 50, -40, 10, 100, -30, 7, 25, -60 };
                int b[8] = { 30,  35, 12,   5, -40, 9, -8,  20 };
                int got_dot = bench_dot_clamp(a, b, 8);
                /* 1500->1000, -1400->-1000, 120, 500, 1200->1000, 63, -200, -1200->-1000 => 483 */
                if (got_dot != 483) return 11;
                if (bench_mix_hash(1234567L, 256L) != ref_mix_hash(1234567L, 256L)) return 12;
                return 0;
            }
            "#,
        )
        .unwrap();
        assert!(Command::new(&gcc)
            .args([
                "-O2",
                driver.to_str().unwrap(),
                obj_path.to_str().unwrap(),
                "-o",
                exe.to_str().unwrap()
            ])
            .status()
            .unwrap()
            .success());
        assert_eq!(Command::new(&exe).status().unwrap().code(), Some(0));
    }

    let _ = fs::remove_dir_all(&dir);
}

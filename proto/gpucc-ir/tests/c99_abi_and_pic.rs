//! Comprehensive C99 / C11 Language, ABI, and `-fPIC` Position-Independent Codegen Verification:
//! 1. `MirInst` 16-byte `#[repr(C)]` invariant & multi-thread deterministic parallel compilation.
//! 2. Native ARM64 execution of `F64` (`double`) IEEE-754 arithmetic/casts/NaN/spills & narrow/unsigned
//!    integers (`uint8_t`, `int16_t`, `uint16_t`, `uint32_t`, `size_t`, `uintptr_t`, `_Bool`/`bool`).
//! 3. Native ARM64 execution of `typedef` cast disambiguation, `enum`, `union` IEEE-754 type-punning,
//!    local stack arrays, and global `.data` / `.bss` / `.rodata` / `extern` symbols.
//! 4. Native ARM64 execution of `switch`/`case`/`default` fallthrough, `do-while`, `for` + `break`/`continue`,
//!    all compound assignments, prefix/postfix `++`/`--` (scalars & scaled pointers), ternary `?:`, and `sizeof`.
//! 5. Native ARM64 execution of function pointers (`MirOp::CallIndirect` -> `blr`), variadic calls to real
//!    `libc` `snprintf` formatting ints + `%f` doubles, and GCC builtins (`__builtin_*`, `__atomic_*`).
//! 6. Real `-fPIC` shared library (`gcc -shared -Wl,-z,text`) with zero `DT_TEXTREL`, `R_AARCH64_ADR_GOT_PAGE` +
//!    `R_AARCH64_LD64_GOT_LO12_NC`, loaded and executed natively via `dlopen` / `dlsym` on ARM64!
//! 7. `EM_X86_64` C99 + `-fPIC` (`R_X86_64_GOTPCREL`, `.data`/`.bss`/`.rodata`) verification via `readelf`.
//! 8. `PTX 8.0` `.f64` `double` kernel validation via real NVIDIA `ptxas -arch=sm_90`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use gpucc_ir::algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_ir::mir::MirInst;
use gpucc_ir::{
    compile_pipeline, compile_to_target, emit_target_artifact_with_backend,
    emit_target_artifact_with_options, EmitOptions, TargetArch,
};

const PTXAS_BIN_FALLBACK: &str =
    "/nix/store/2gg9bplwmbxjpd7fzy1bsrw9p29di8g1-cuda13.5-cuda_nvcc-13.5.37/bin/ptxas";

fn find_ptxas() -> Option<PathBuf> {
    if Command::new("ptxas")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        return Some(PathBuf::from("ptxas"));
    }
    let fb = PathBuf::from(PTXAS_BIN_FALLBACK);
    fb.exists().then_some(fb)
}

fn scratch_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(format!(
        "/tmp/gpucc-ir-c99-pic-{}-{}",
        std::process::id(),
        name
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn mir_inst_size_16_invariant_and_parallel_determinism() {
    assert_eq!(
        std::mem::size_of::<MirInst>(),
        16,
        "MirInst 16-byte #[repr(C)] invariant violated!"
    );

    let src = r#"
        typedef unsigned long size_t;
        typedef union { double d; unsigned long u; } DoubleBits;
        enum { SCALE = 4, BIAS = 7 };

        static int s_bias = BIAS;
        int g_vals[4] = { 1, 2, 3, 4 };
        int g_scratch[8];

        int add_i(int a, int b) { return a + b; }

        double compute_c99(double x, uint32_t n) {
            DoubleBits db;
            db.d = x * 3.141592653589793;
            int (*fn)(int, int) = &add_i;
            int acc = fn((int)n, s_bias);
            for (uint32_t i = 0; i < 4U; ++i) {
                if (i == 2U) continue;
                acc += g_vals[i] * SCALE;
            }
            return db.d + (double)(size_t)acc + (double)__builtin_popcount(n);
        }
    "#;

    let seq = SequentialBackend;
    let par = ParallelCpuBackend::with_threads_and_grain(8, 1);
    let p_seq = compile_pipeline(&[("det.c", src)], &seq).unwrap();
    let p_par = compile_pipeline(&[("det.c", src)], &par).unwrap();

    let pic_opts = EmitOptions {
        freestanding: false,
        pic: true,
        gpu_arch: "sm_90".to_string(),
    };
    for target in [TargetArch::AArch64, TargetArch::X86_64] {
        let b_seq = emit_target_artifact_with_backend(&p_seq, target, &pic_opts, &seq).unwrap();
        let b_par = emit_target_artifact_with_backend(&p_par, target, &pic_opts, &par).unwrap();
        assert_eq!(b_seq, b_par, "parallel vs sequential mismatch on {target:?}");
    }
}

#[test]
fn aarch64_live_f64_double_and_narrow_unsigned_scalars() {
    let dir = scratch_dir("f64_unsigned");
    let c_src = r#"
        extern double ext_dbl_step(double v);

        double eval_f64_arith(double a, double b) {
            double pi = 3.141592653589793;
            double num = (a * pi) - (b / 2.5) + (-a * 0.25);
            return num;
        }

        int eval_f64_ieee_cmp(double a, double b, double zero) {
            double nan_v = 0.0 / zero;
            int mask = 0;
            if (a < b)   mask |= 1;
            if (a <= a)  mask |= 2;
            if (b > a)   mask |= 4;
            if (b >= b)  mask |= 8;
            if (a == a)  mask |= 16;
            if (nan_v != nan_v) mask |= 32;
            if (nan_v == nan_v) mask |= 64;
            if (nan_v < 1.0)    mask |= 128;
            if (nan_v > 1.0)    mask |= 256;
            return mask;
        }

        double eval_f64_casts(int si, long sl, uint32_t ui, uint64_t ul, float f) {
            double d1 = (double)si;
            double d2 = (double)sl;
            double d3 = (double)ui;
            double d4 = (double)ul;
            double d5 = (double)f;
            float back_f = (float)(d1 + 0.5);
            long back_l = (long)(d2 - 0.75);
            uint64_t back_u = (uint64_t)d3;
            return d4 + d5 + (double)back_f + (double)back_l + (double)back_u;
        }

        /* 10 double arguments (overflowing d0..d7 onto stack) + live doubles across an external call! */
        double sum10_doubles(
            double d0, double d1, double d2, double d3, double d4,
            double d5, double d6, double d7, double d8, double d9
        ) {
            double live_pre = d0 + d8 * 10.0 + d9 * 100.0;
            double mid = ext_dbl_step(d1 + d2 + d3 + d4 + d5 + d6 + d7);
            return live_pre + mid;
        }

        double call_sum10_and_spill_f64(double base) {
            double v0 = base + 1.0;  double v1 = base + 2.0;  double v2 = base + 3.0;
            double v3 = base + 4.0;  double v4 = base + 5.0;  double v5 = base + 6.0;
            double v6 = base + 7.0;  double v7 = base + 8.0;  double v8 = base + 9.0;
            double v9 = base + 10.0; double v10 = base + 11.0; double v11 = base + 12.0;
            double r = sum10_doubles(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9);
            return r + v10 + v11;
        }

        unsigned long eval_unsigned_and_narrow(
            uint8_t u8,
            signed char s8,
            int16_t s16,
            uint16_t u16,
            uint32_t u32,
            int s32
        ) {
            /* Verify ZExt8 (250 -> +250) vs SExt8 (-6 -> -6), SExt16 (-30000) vs ZExt16 (60000) */
            long wide_sum = (long)u8 + (long)s8 + (long)s16 + (long)u16;
            /* Unsigned 32-bit UDiv, URem, LShr, and usual-arithmetic unsigned comparison `u32 > s32`! */
            uint32_t q = u32 / 10U;
            uint32_t rem = u32 % 10U;
            uint32_t shr = u32 >> 4;
            /* In C99, `uint32_t` (10U) vs `int` (-1): `-1` converts to `0xFFFFFFFFU`, so `10U < s32` is TRUE! */
            int cmp_u = ((uint32_t)10U < s32) ? 1 : 0;
            bool b_nonzero = (bool)256;
            _Bool b_dbl = (_Bool)0.125;
            _Bool b_zero = (_Bool)0.0;
            return (unsigned long)wide_sum
                 + (unsigned long)q
                 + (unsigned long)rem
                 + (unsigned long)shr
                 + (unsigned long)(cmp_u * 1000)
                 + (unsigned long)((int)b_nonzero * 100 + (int)b_dbl * 10 + (int)b_zero);
        }
    "#;

    let backend = ParallelCpuBackend::with_threads(4);
    let arm_o = compile_to_target(&[("f64.c", c_src)], TargetArch::AArch64, &backend).unwrap();
    let x86_o = compile_to_target(&[("f64.c", c_src)], TargetArch::X86_64, &backend).unwrap();
    assert!(x86_o.len() > 256);

    let obj_path = dir.join("f64.o");
    fs::write(&obj_path, &arm_o).unwrap();

    let driver = r#"
#include <math.h>
#include <stdint.h>
#include <stdio.h>

extern double eval_f64_arith(double a, double b);
extern int eval_f64_ieee_cmp(double a, double b, double zero);
extern double eval_f64_casts(int si, long sl, uint32_t ui, uint64_t ul, float f);
extern double call_sum10_and_spill_f64(double base);
extern unsigned long eval_unsigned_and_narrow(
    uint8_t u8, signed char s8, int16_t s16, uint16_t u16, uint32_t u32, int s32);

double ext_dbl_step(double v) {
    return v * 1.5 + 0.25;
}

int main(void) {
    double got1 = eval_f64_arith(4.0, 5.0);
    double exp1 = (4.0 * 3.141592653589793) - (5.0 / 2.5) + (-4.0 * 0.25);
    if (fabs(got1 - exp1) > 1e-12) {
        fprintf(stderr, "f64 arith mismatch: %.15f vs %.15f\n", got1, exp1);
        return 1;
    }

    int cmp_mask = eval_f64_ieee_cmp(1.25, 2.5, 0.0);
    if (cmp_mask != (1 | 2 | 4 | 8 | 16 | 32)) {
        fprintf(stderr, "f64 IEEE cmp/NaN mismatch: got 0x%x\n", cmp_mask);
        return 2;
    }

    /* Test UIToF64 above 2^63 (0x8000000000000000ULL = 9223372036854775808.0) and U32 (3000000000U)! */
    uint64_t big_u64 = 0x8000000000000000ULL;
    double got_cast = eval_f64_casts(-12, -1000L, 3000000000U, big_u64, 2.25f);
    double exp_cast = (double)big_u64 + 2.25 + (double)(-11.5f) + (-1000.0) + 3000000000.0;
    if (fabs(got_cast - exp_cast) > 1.0) {
        fprintf(stderr, "f64 casts mismatch: %.4f vs %.4f\n", got_cast, exp_cast);
        return 3;
    }

    /* v0..v11 = 2..13; live_pre = 2 + 10*10 + 11*100 = 1202; sum(3..9) = 42 -> mid = 63.25; + 12 + 13 = 1290.25 */
    double got_s10 = call_sum10_and_spill_f64(1.0);
    if (fabs(got_s10 - 1290.25) > 1e-9) {
        fprintf(stderr, "sum10/spill f64 mismatch: %.6f\n", got_s10);
        return 4;
    }

    /* wide_sum = 250 - 6 - 30000 + 60000 = 30244
       u32 = 3000000007U -> q = 300000000, rem = 7, shr = 187500000
       cmp_u = 1 (-> 1000), bools = 110 */
    unsigned long got_u = eval_unsigned_and_narrow(250, -6, -30000, 60000, 3000000007U, -1);
    unsigned long exp_u = 30244UL + 300000000UL + 7UL + (3000000007U >> 4) + 1000UL + 110UL;
    if (got_u != exp_u) {
        fprintf(stderr, "unsigned/narrow mismatch: got %lu, expected %lu\n", got_u, exp_u);
        return 5;
    }

    return 0;
}
"#;
    let drv_path = dir.join("drv.c");
    let exe_path = dir.join("run_f64");
    fs::write(&drv_path, driver).unwrap();

    let gcc = Command::new("gcc")
        .args([
            drv_path.to_str().unwrap(),
            obj_path.to_str().unwrap(),
            "-o",
            exe_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        gcc.status.success(),
        "gcc failed: {}",
        String::from_utf8_lossy(&gcc.stderr)
    );

    let run = Command::new(&exe_path).output().unwrap();
    assert!(
        run.status.success(),
        "run_f64 failed ({:?}): {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_live_typedef_enum_union_punning_and_arrays_globals() {
    let dir = scratch_dir("types_agg_globals");
    let c_src = r#"
        typedef unsigned long size_t;
        typedef long ptrdiff_t;

        enum OpCode {
            OP_NOP = 0,
            OP_INC,
            OP_JUMP = 10,
            OP_NEXT,
            OP_NEG = -5
        };

        enum {
            ARR_LEN = 8
        };

        union PaddedUnion {
            char bytes[9];
            double aligned_d;
        };

        static int s_counter = 5;
        int g_data_arr[4] = { 10, 20, 30, 40 };
        int g_bss_arr[6];
        const int g_ro_lut[4] = { 100, 200, 300, 400 };
        extern int g_driver_val;

        size_t test_typedef_cast_disambig(int x, size_t y) {
            /* `(size_t)-x` must parse as prefix cast of `-x`, while `(y) - 3UL` is binary sub! */
            typedef size_t my_word_t;
            my_word_t a = (my_word_t)x;
            size_t b = (y) - 3UL;
            return a + b;
        }

        int test_enums_and_union_sizes(void) {
            enum OpCode op = OP_NEXT;
            return (int)OP_INC + (int)op + (int)OP_NEG + (int)sizeof(union PaddedUnion);
        }

        unsigned long pun_double_to_u64(double x) {
            union {
                double d;
                unsigned long u;
            } box;
            box.d = x;
            return box.u;
        }

        double pun_u64_to_double(unsigned long bits) {
            typedef union {
                double d;
                unsigned long u;
            } Bits64;
            Bits64 box;
            box.u = bits;
            return box.d;
        }

        static int sum_decayed_array(const int* ptr, size_t count) {
            int total = 0;
            for (size_t i = 0; i < count; ++i) {
                total += ptr[i];
            }
            return total;
        }

        int test_stack_and_global_arrays(int delta) {
            /* Partial brace init: arr[0..3] = {1, 2, 3}, arr[3..8] MUST be zero-initialized! */
            int arr[ARR_LEN] = { 1, 2, 3 };
            int* p4 = &arr[4];
            *p4 = 50;
            int local_sum = sum_decayed_array(arr, sizeof(arr) / sizeof(arr[0]));

            s_counter += delta;
            g_bss_arr[2] += delta * 3;
            g_data_arr[1] += 5;

            int g_sum = sum_decayed_array(g_data_arr, 4)
                      + g_bss_arr[0] + g_bss_arr[2] + g_bss_arr[5]
                      + g_ro_lut[3]
                      + s_counter
                      + g_driver_val;
            return local_sum + g_sum + (int)sizeof(arr);
        }
    "#;

    let backend = ParallelCpuBackend::with_threads(4);
    let arm_o = compile_to_target(&[("agg.c", c_src)], TargetArch::AArch64, &backend).unwrap();
    let obj_path = dir.join("agg.o");
    fs::write(&obj_path, &arm_o).unwrap();

    // Verify `.data`, `.bss` (`NOBITS`), and `.rodata` sections exist in the ELF64 object!
    let readelf = Command::new("readelf")
        .args(["-S", "-s", obj_path.to_str().unwrap()])
        .output()
        .unwrap();
    let rep = String::from_utf8_lossy(&readelf.stdout);
    assert!(rep.contains(".data"), "missing .data section:\n{rep}");
    assert!(rep.contains(".bss") && rep.contains("NOBITS"), "missing .bss NOBITS:\n{rep}");
    assert!(rep.contains(".rodata"), "missing .rodata section:\n{rep}");

    let driver = r#"
#include <math.h>
#include <stdint.h>
#include <stdio.h>

int g_driver_val = 77;
extern int g_data_arr[4];
extern int g_bss_arr[6];

extern unsigned long test_typedef_cast_disambig(int x, unsigned long y);
extern int test_enums_and_union_sizes(void);
extern unsigned long pun_double_to_u64(double x);
extern double pun_u64_to_double(unsigned long bits);
extern int test_stack_and_global_arrays(int delta);

int main(void) {
    if (test_typedef_cast_disambig(12, 33UL) != 42UL) return 1;

    /* OP_INC(1) + OP_NEXT(11) + OP_NEG(-5) + sizeof(union PaddedUnion)(16) = 23 */
    if (test_enums_and_union_sizes() != 23) return 2;

    if (pun_double_to_u64(3.141592653589793) != 0x400921FB54442D18ULL) return 3;
    if (fabs(pun_u64_to_double(0x3FF8000000000000ULL) - 1.5) > 1e-15) return 4;

    /* local_sum = 1+2+3+0+50+0+0+0 = 56
       g_data_arr = {10, 25, 30, 40} -> 105
       g_bss_arr[2] = 12
       g_ro_lut[3] = 400
       s_counter = 9
       g_driver_val = 77
       sizeof(arr) = 32
       total = 56 + (105 + 12 + 400 + 9 + 77) + 32 = 691 */
    int r1 = test_stack_and_global_arrays(4);
    if (r1 != 691) {
        fprintf(stderr, "arrays/globals r1 mismatch: got %d, expected 691\n", r1);
        return 5;
    }
    if (g_data_arr[1] != 25 || g_bss_arr[2] != 12) return 6;

    return 0;
}
"#;
    let drv_path = dir.join("drv.c");
    let exe_path = dir.join("run_agg");
    fs::write(&drv_path, driver).unwrap();

    assert!(Command::new("gcc")
        .args([
            drv_path.to_str().unwrap(),
            obj_path.to_str().unwrap(),
            "-o",
            exe_path.to_str().unwrap()
        ])
        .status()
        .unwrap()
        .success());
    let run = Command::new(&exe_path).output().unwrap();
    assert!(
        run.status.success(),
        "run_agg failed ({:?}): {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_live_switch_dowhile_break_continue_ops_sizeof() {
    let dir = scratch_dir("cf_ops");
    let c_src = r#"
        enum Tag { TAG_SKIP = 2, TAG_STOP = 6 };

        int eval_switch_and_loops(int mode_limit) {
            int acc = 0;
            /* `for` loop containing `switch`, `continue` (must run `++i`!), and `break`! */
            for (int i = 0; i < mode_limit; ++i) {
                if (i == TAG_SKIP) {
                    continue;
                }
                if (i == TAG_STOP) {
                    break;
                }
                switch (i) {
                    case 0:
                        acc += 10;
                        break;
                    case 1:
                    case 3:
                        /* Stacked cases + non-empty fallthrough into case 4! */
                        acc += 20;
                    case 4:
                        acc += 5;
                        break;
                    default:
                        acc += 100;
                        break;
                }
            }

            /* `do { ... } while (cond);` executing once on false + loop with `continue` */
            int d = 0;
            do {
                d += 7;
            } while (d < 0);

            int k = 0;
            do {
                k++;
                if (k == 2) continue;
                d += k;
                if (k == 4) break;
            } while (k < 10);

            return acc + d;
        }

        long eval_compound_incdec_ternary_sizeof(double* vals, int* null_or_valid) {
            /* Compound assignments: += -= *= /= %= &= |= ^= <<= >>= */
            unsigned int m = 25U;
            m += 7U;      /* 32 */
            m -= 2U;      /* 30 */
            m *= 3U;      /* 90 */
            m /= 4U;      /* 22 */
            m %= 7U;      /* 1 */
            m <<= 5U;     /* 32 */
            m |= 15U;     /* 47 */
            m &= 31U;     /* 15 */
            m ^= 6U;      /* 9 */
            m >>= 1U;     /* 4 */

            /* Pointer `++`, `--`, `+=`, `-=` scaled by `sizeof(double) == 8`! */
            double* p = vals;
            double a0 = *p++;   /* vals[0], p -> &vals[1] */
            double a2 = *++p;   /* p -> &vals[2], vals[2] */
            p += 2;             /* p -> &vals[4] */
            double a4 = *p--;   /* vals[4], p -> &vals[3] */
            p -= 1;             /* p -> &vals[2] */
            double a2_again = *p;

            /* Short-circuit ternary on NULL vs valid pointer + right-associative chained ternary */
            int safe_deref = (null_or_valid != (int*)0) ? *null_or_valid : 99;
            int sel = (m == 3U) ? 11 : (m == 4U) ? 22 : 33;

            /* Unevaluated `sizeof(expr)` MUST NOT increment `side_cnt`! */
            int side_cnt = 10;
            int local_mat[3][4];
            unsigned long sz_sum = sizeof(double) + sizeof(local_mat) + sizeof(side_cnt++) + sizeof("UCX");

            return (long)m
                 + (long)(a0 + a2 + a4 + a2_again)
                 + (long)safe_deref
                 + (long)sel
                 + (long)side_cnt
                 + (long)sz_sum;
        }
    "#;

    let backend = ParallelCpuBackend::with_threads(4);
    let arm_o = compile_to_target(&[("cf.c", c_src)], TargetArch::AArch64, &backend).unwrap();
    let obj_path = dir.join("cf.o");
    fs::write(&obj_path, &arm_o).unwrap();

    let driver = r#"
#include <stdio.h>

extern int eval_switch_and_loops(int mode_limit);
extern long eval_compound_incdec_ternary_sizeof(double* vals, int* null_or_valid);

int main(void) {
    /* i=0 -> +10 (10)
       i=1 -> +20 +5 (35)
       i=2 -> continue (35)
       i=3 -> +20 +5 (60)
       i=4 -> +5 (65)
       i=5 -> default +100 (165)
       i=6 -> break
       d = 7 + 1 + 3 + 4 = 15 -> total = 180 */
    int got_sw = eval_switch_and_loops(9);
    if (got_sw != 180) {
        fprintf(stderr, "switch/loops mismatch: got %d, expected 180\n", got_sw);
        return 1;
    }

    double vals[5] = { 10.0, 20.0, 30.0, 40.0, 50.0 };
    /* m = 4
       a0(10) + a2(30) + a4(50) + a2_again(30) = 120
       safe_deref(NULL) = 99
       sel = 22
       side_cnt = 10 (unmodified by sizeof!)
       sz_sum = 8 + 48 + 4 + 4 = 64
       total = 4 + 120 + 99 + 22 + 10 + 64 = 319 */
    long got_ops = eval_compound_incdec_ternary_sizeof(vals, (int*)0);
    if (got_ops != 319L) {
        fprintf(stderr, "ops/sizeof mismatch: got %ld, expected 319\n", got_ops);
        return 2;
    }

    int valid = 7;
    if (eval_compound_incdec_ternary_sizeof(vals, &valid) != (319L - 99L + 7L)) {
        return 3;
    }
    return 0;
}
"#;
    let drv_path = dir.join("drv.c");
    let exe_path = dir.join("run_cf");
    fs::write(&drv_path, driver).unwrap();

    assert!(Command::new("gcc")
        .args([
            drv_path.to_str().unwrap(),
            obj_path.to_str().unwrap(),
            "-o",
            exe_path.to_str().unwrap()
        ])
        .status()
        .unwrap()
        .success());
    let run = Command::new(&exe_path).output().unwrap();
    assert!(
        run.status.success(),
        "run_cf failed ({:?}): {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_live_fn_ptrs_variadic_libc_snprintf_and_gcc_builtins() {
    let dir = scratch_dir("fnptr_snprintf_builtins");
    let c_src = r#"
        typedef unsigned long size_t;
        typedef int (*int_binop_t)(int, int);

        struct CallbackEntry {
            int (*op)(int, int);
            int weight;
        };

        extern int snprintf(char* buf, unsigned long sz, const char* fmt, ...);

        static int op_add(int a, int b) { return a + b; }
        static int op_mul(int a, int b) { return a * b; }

        static double apply_dbl_fn(double (*fn)(double, double), double x, double y) {
            return (*fn)(x, y);
        }

        static double dbl_hypot_sq(double x, double y) {
            return x * x + y * y;
        }

        int test_function_pointers(int x, int y) {
            int (*fn)(int, int) = &op_add;
            int r1 = fn(x, y);
            fn = op_mul;
            int r2 = (*fn)(x, y);

            struct CallbackEntry entry;
            entry.op = op_add;
            entry.weight = 3;
            int r3 = entry.op(r1, r2) * entry.weight;

            double d = apply_dbl_fn(&dbl_hypot_sq, 3.0, 4.0);
            return r3 + (int)d;
        }

        int format_with_real_snprintf(
            char* out_buf,
            size_t cap,
            const char* tag,
            int count,
            uint32_t uval,
            double dval,
            float fval
        ) {
            /* Note: `fval` is `float`, which C99 variadic default promotion MUST promote to `double`! */
            return snprintf(
                out_buf,
                cap,
                "tag=%s n=%d u=%u d=%.4f f=%.2f",
                tag,
                count,
                uval,
                dval,
                fval
            );
        }

        unsigned long test_gcc_builtins_and_atomics(
            uint32_t u32,
            uint64_t u64,
            uint32_t swap32,
            uint64_t swap64,
            int* atomic_cell
        ) {
            long likely_ok = __builtin_expect(u32 != 0U, 1);
            int clz32 = __builtin_clz(u32);
            int clz64 = __builtin_clzl(u64);
            int ctz32 = __builtin_ctz(u32);
            int ctz64 = __builtin_ctzl(u64);
            int pop32 = __builtin_popcount(u32);
            int pop64 = __builtin_popcountl(u64);
            uint16_t bs16 = __builtin_bswap16((uint16_t)0x1234U);
            uint32_t bs32 = __builtin_bswap32(swap32);
            uint64_t bs64 = __builtin_bswap64(swap64);

            __sync_synchronize();
            __atomic_store_n(atomic_cell, 100, 5);
            int prev1 = __atomic_fetch_add(atomic_cell, 25, 5);
            int prev2 = __atomic_fetch_add(atomic_cell, 7, 5);
            int cur = __atomic_load_n(atomic_cell, 5);

            return (unsigned long)likely_ok
                 + (unsigned long)(clz32 + clz64 + ctz32 + ctz64 + pop32 + pop64)
                 + (unsigned long)bs16
                 + (unsigned long)bs32
                 + (bs64 >> 32)
                 + (unsigned long)(prev1 + prev2 + cur);
        }
    "#;

    let backend = ParallelCpuBackend::with_threads(4);
    let arm_o = compile_to_target(&[("builtins.c", c_src)], TargetArch::AArch64, &backend).unwrap();
    let x86_o = compile_to_target(&[("builtins.c", c_src)], TargetArch::X86_64, &backend).unwrap();
    assert!(x86_o.len() > 256);

    let obj_path = dir.join("builtins.o");
    fs::write(&obj_path, &arm_o).unwrap();

    let driver = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern int test_function_pointers(int x, int y);
extern int format_with_real_snprintf(
    char* out_buf, unsigned long cap, const char* tag, int count, uint32_t uval, double dval, float fval);
extern unsigned long test_gcc_builtins_and_atomics(
    uint32_t u32, uint64_t u64, uint32_t swap32, uint64_t swap64, int* atomic_cell);

int main(void) {
    /* r1 = 4+5 = 9, r2 = 4*5 = 20, r3 = (9+20)*3 = 87, d = 25.0 -> 112 */
    if (test_function_pointers(4, 5) != 112) {
        fprintf(stderr, "fnptr mismatch\n");
        return 1;
    }

    char buf[128];
    memset(buf, 0, sizeof(buf));
    int n = format_with_real_snprintf(buf, sizeof(buf), "UCX", -42, 3000000000U, 3.141592653589793, 2.25f);
    const char* expected_s = "tag=UCX n=-42 u=3000000000 d=3.1416 f=2.25";
    if (n != (int)strlen(expected_s) || strcmp(buf, expected_s) != 0) {
        fprintf(stderr, "variadic snprintf mismatch: n=%d got=`%s` expected=`%s`\n", n, buf, expected_s);
        return 2;
    }

    int cell = 0;
    uint32_t u32 = 0x00F01080U;
    uint64_t u64 = 0x0010000000004000ULL;
    uint32_t sw32 = 0x11223344U;
    uint64_t sw64 = 0x0102030405060708ULL;
    unsigned long got_b = test_gcc_builtins_and_atomics(u32, u64, sw32, sw64, &cell);

    unsigned long exp_b = 1UL
        + (unsigned long)(__builtin_clz(u32) + __builtin_clzl(u64)
                        + __builtin_ctz(u32) + __builtin_ctzl(u64)
                        + __builtin_popcount(u32) + __builtin_popcountl(u64))
        + (unsigned long)0x3412U
        + (unsigned long)__builtin_bswap32(sw32)
        + (__builtin_bswap64(sw64) >> 32)
        + (unsigned long)(100 + 125 + 132);
    if (got_b != exp_b || cell != 132) {
        fprintf(stderr, "builtins/atomics mismatch: got %lu vs %lu (cell=%d)\n", got_b, exp_b, cell);
        return 3;
    }

    return 0;
}
"#;
    let drv_path = dir.join("drv.c");
    let exe_path = dir.join("run_builtins");
    fs::write(&drv_path, driver).unwrap();

    assert!(Command::new("gcc")
        .args([
            drv_path.to_str().unwrap(),
            obj_path.to_str().unwrap(),
            "-o",
            exe_path.to_str().unwrap()
        ])
        .status()
        .unwrap()
        .success());
    let run = Command::new(&exe_path).output().unwrap();
    assert!(
        run.status.success(),
        "run_builtins failed ({:?}): {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_live_fpic_shared_library_dlopen_zero_textrel() {
    let dir = scratch_dir("aarch64_fpic_so");
    let bin = env!("CARGO_BIN_EXE_gpucc-ir");

    let plugin_src = r#"
        typedef unsigned long size_t;

        extern int g_host_exported;
        extern int snprintf(char* buf, size_t sz, const char* fmt, ...);

        int g_plugin_counter = 100;
        int g_plugin_hist[4];
        static int s_internal_bias = 7;

        int plugin_scale(int x, int factor) {
            return x * factor;
        }

        int (*g_plugin_hook)(int, int) = &plugin_scale;

        int plugin_step_and_format(int delta, double metric, char* out_buf, size_t cap) {
            int (*fn)(int, int) = g_plugin_hook;
            int scaled = fn(delta, 3);
            g_plugin_counter += scaled + g_host_exported + s_internal_bias;
            g_plugin_hist[1] += 1;
            return snprintf(
                out_buf,
                cap,
                "pic_cnt=%d hist1=%d m=%.3f",
                g_plugin_counter,
                g_plugin_hist[1],
                metric
            );
        }
    "#;

    let plugin_c_path = dir.join("plugin.c");
    let plugin_o_path = dir.join("plugin_pic.o");
    let plugin_so_path = dir.join("libgpucc_plugin.so");
    fs::write(&plugin_c_path, plugin_src).unwrap();

    // Compile `.o` with `-fPIC` via the `gpucc-ir` CLI!
    let cli_out = Command::new(bin)
        .args([
            "compile",
            plugin_c_path.to_str().unwrap(),
            "--target=aarch64",
            "-fPIC",
            "-o",
            plugin_o_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cli_out.status.success(),
        "gpucc-ir -fPIC CLI failed: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );

    // 1. Verify GOT relocations (`R_AARCH64_ADR_GOT_PAGE` + `R_AARCH64_LD64_GOT_LO12_NC`) in `.o`!
    let reloc_rep = String::from_utf8_lossy(
        &Command::new("readelf")
            .args(["-W", "-r", plugin_o_path.to_str().unwrap()])
            .output()
            .unwrap()
            .stdout,
    )
    .into_owned();
    assert!(
        reloc_rep.contains("R_AARCH64_ADR_GOT_PAGE"),
        "expected R_AARCH64_ADR_GOT_PAGE in -fPIC object:\n{reloc_rep}"
    );
    assert!(
        reloc_rep.contains("R_AARCH64_LD64_GOT_LO12_NC"),
        "expected R_AARCH64_LD64_GOT_LO12_NC in -fPIC object:\n{reloc_rep}"
    );

    // 2. Link into a real shared library `.so` with `gcc -shared -Wl,-z,text` (rejects any DT_TEXTREL!).
    let so_link = Command::new("gcc")
        .args([
            "-shared",
            "-Wl,-z,text",
            plugin_o_path.to_str().unwrap(),
            "-o",
            plugin_so_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        so_link.status.success(),
        "gcc -shared -Wl,-z,text failed!\nstderr:\n{}",
        String::from_utf8_lossy(&so_link.stderr)
    );

    // 3. Double-check `readelf -d` on `.so` has ZERO `TEXTREL`!
    let dyn_rep = String::from_utf8_lossy(
        &Command::new("readelf")
            .args(["-d", plugin_so_path.to_str().unwrap()])
            .output()
            .unwrap()
            .stdout,
    )
    .into_owned();
    assert!(
        !dyn_rep.contains("TEXTREL"),
        "shared library must have zero DT_TEXTREL:\n{dyn_rep}"
    );

    // 4. Load and execute the `.so` natively via `dlopen` / `dlsym` on ARM64!
    let host_loader = format!(
        r#"
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

int g_host_exported = 20;

typedef int (*step_fn_t)(int, double, char*, unsigned long);

int main(void) {{
    void* h = dlopen("{so_path}", RTLD_NOW);
    if (!h) {{
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 10;
    }}
    step_fn_t fn = (step_fn_t)dlsym(h, "plugin_step_and_format");
    int* p_cnt = (int*)dlsym(h, "g_plugin_counter");
    if (!fn || !p_cnt) {{
        fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return 11;
    }}
    if (*p_cnt != 100) return 12;

    char msg[128];
    /* scaled = 5*3 = 15; g_plugin_counter = 100 + 15 + 20 + 7 = 142 */
    int len1 = fn(5, 2.75, msg, sizeof(msg));
    if (len1 <= 0 || strcmp(msg, "pic_cnt=142 hist1=1 m=2.750") != 0) {{
        fprintf(stderr, "dlopen run 1 mismatch: `%s`\n", msg);
        return 13;
    }}

    /* Mutate g_host_exported in host binary and verify GOT indirection sees updated value! */
    g_host_exported = 50;
    /* scaled = 2*3 = 6; g_plugin_counter = 142 + 6 + 50 + 7 = 205 */
    int len2 = fn(2, 9.125, msg, sizeof(msg));
    if (len2 <= 0 || strcmp(msg, "pic_cnt=205 hist1=2 m=9.125") != 0 || *p_cnt != 205) {{
        fprintf(stderr, "dlopen run 2 mismatch: `%s` (*p_cnt=%d)\n", msg, *p_cnt);
        return 14;
    }}

    dlclose(h);
    return 0;
}}
"#,
        so_path = plugin_so_path.display()
    );
    let loader_c = dir.join("loader.c");
    let loader_exe = dir.join("loader_exe");
    fs::write(&loader_c, host_loader).unwrap();

    let build_loader = Command::new("gcc")
        .args([
            "-Wl,--export-dynamic",
            loader_c.to_str().unwrap(),
            "-ldl",
            "-o",
            loader_exe.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build_loader.status.success(),
        "building dlopen host failed: {}",
        String::from_utf8_lossy(&build_loader.stderr)
    );

    let run_loader = Command::new(&loader_exe).output().unwrap();
    assert!(
        run_loader.status.success(),
        "dlopen execution failed ({:?}): {}",
        run_loader.status.code(),
        String::from_utf8_lossy(&run_loader.stderr)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn x86_64_fpic_relocations_sections_and_c99_verification() {
    let dir = scratch_dir("x86_64_fpic");
    let bin = env!("CARGO_BIN_EXE_gpucc-ir");

    let x86_src = r#"
        typedef unsigned long size_t;
        extern int g_ext_x86;
        extern int snprintf(char* buf, size_t sz, const char* fmt, ...);

        int g_x86_data = 42;
        int g_x86_bss[16];
        const int g_x86_ro[2] = { 7, 9 };
        static int s_x86_local = 3;

        int x86_helper(int a, int b) { return a + b; }

        int x86_pic_entry(char* buf, size_t cap, double d, uint32_t u) {
            int (*fn)(int, int) = &x86_helper;
            int sum = fn(g_x86_data, g_ext_x86) + s_x86_local + g_x86_ro[1];
            g_x86_bss[0] = __builtin_popcount(u) + __builtin_clz(u | 1U);
            __atomic_fetch_add(&g_x86_data, 1, 5);
            return snprintf(buf, cap, "x86=%d d=%.2f", sum + g_x86_bss[0], d * 2.5);
        }
    "#;

    let src_path = dir.join("x86_pic.c");
    let obj_path = dir.join("x86_pic.o");
    fs::write(&src_path, x86_src).unwrap();

    let cli = Command::new(bin)
        .args([
            "compile",
            src_path.to_str().unwrap(),
            "--target=x86_64",
            "--fpic",
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cli.status.success(),
        "x86_64 --fpic CLI failed: {}",
        String::from_utf8_lossy(&cli.stderr)
    );

    let readelf = Command::new("readelf")
        .args(["-W", "-h", "-S", "-s", "-r", obj_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(readelf.status.success());
    let rep = String::from_utf8_lossy(&readelf.stdout);

    assert!(rep.contains("Advanced Micro Devices X86-64"), "report:\n{rep}");
    assert!(rep.contains("R_X86_64_GOTPCREL"), "missing R_X86_64_GOTPCREL:\n{rep}");
    assert!(rep.contains("R_X86_64_PLT32"), "missing R_X86_64_PLT32:\n{rep}");
    assert!(rep.contains("R_X86_64_PC32"), "missing R_X86_64_PC32 for local/rodata:\n{rep}");
    assert!(rep.contains(".data") && rep.contains(".bss") && rep.contains(".rodata"), "report:\n{rep}");
    for sym in ["x86_pic_entry", "g_x86_data", "g_x86_bss", "g_x86_ro", "g_ext_x86", "snprintf"] {
        assert!(rep.contains(sym), "missing symbol `{sym}`:\n{rep}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ptx_f64_double_kernel_verification() {
    let dir = scratch_dir("ptx_f64");
    let cu_src = r#"
        __global__ void daxpy_c99_kernel(
            uint32_t n,
            double alpha,
            const double* x,
            const double* y,
            double* out
        ) {
            uint32_t tid = (uint32_t)(blockIdx.x * blockDim.x + threadIdx.x);
            if (tid < n) {
                double v = alpha * x[tid] + y[tid];
                out[tid] = (v > 0.0) ? v : -v;
            }
        }
    "#;

    let backend = ParallelCpuBackend::with_threads(4);
    let pipeline = compile_pipeline(&[("daxpy.cu", cu_src)], &backend).unwrap();
    let ptx_bytes = emit_target_artifact_with_options(
        &pipeline,
        TargetArch::Ptx,
        &EmitOptions::default(),
    )
    .unwrap();
    let ptx = String::from_utf8(ptx_bytes).unwrap();
    assert!(ptx.contains(".param .f64"), "expected .param .f64 in PTX:\n{ptx}");
    assert!(ptx.contains("mul.f64") && ptx.contains("add.f64"), "expected .f64 ALU in PTX:\n{ptx}");

    if let Some(ptxas) = find_ptxas() {
        let ptx_path = dir.join("daxpy.ptx");
        let cubin_path = dir.join("daxpy.cubin");
        fs::write(&ptx_path, &ptx).unwrap();
        let out = Command::new(ptxas)
            .args([
                "-arch=sm_90",
                ptx_path.to_str().unwrap(),
                "-o",
                cubin_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "ptxas rejected .f64 PTX:\n{ptx}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

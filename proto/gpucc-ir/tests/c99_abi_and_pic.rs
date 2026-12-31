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

    if !require_host_tools("aarch64_live_f64_double_and_narrow_unsigned_scalars", &["gcc"]) {
        return;
    }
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

    if !require_host_tools("aarch64_live_typedef_enum_union_punning_and_arrays_globals", &["readelf", "gcc"]) {
        return;
    }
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
    if !require_host_tools("aarch64_live_switch_dowhile_break_continue_ops_sizeof", &["gcc"]) {
        return;
    }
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
    if !require_host_tools("aarch64_live_fn_ptrs_variadic_libc_snprintf_and_gcc_builtins", &["gcc"]) {
        return;
    }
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

    if !require_host_tools("aarch64_live_fpic_shared_library_dlopen_zero_textrel", &["readelf", "gcc"]) {
        return;
    }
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

    if !require_host_tools("x86_64_fpic_relocations_sections_and_c99_verification", &["readelf"]) {
        return;
    }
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

// ============================================================================
// ADVERSARIAL RED-TEAM REGRESSION SUITE
//
// Every unit below is compiled twice: by `gpucc-ir` and by the system `gcc -O0`, linked against the
// SAME `gcc`-compiled driver, executed natively on ARM64, and the two stdout streams must be
// byte-identical (a true differential oracle), on top of hard-coded expectations for the classic
// traps. When an x86-64 cross `gcc` + `qemu-x86_64` are on `$PATH` (as in the flake dev shell), the
// `EM_X86_64` objects are executed live as well; otherwise x86-64 is checked structurally.
//
//   Trap 1: IEEE-754 NaN compares (standalone + fused `Cmp`/`BrCond`), >= 10 double + >= 10 int args.
//   Trap 2: `switch` (negative / 64-bit / leading `default` / fallthrough / `continue`), `do-while`
//           `continue`, `goto` + labels, null statements.
//   Trap 3: unevaluated `sizeof`, usual arithmetic conversions, integer-constant typing, hex floats,
//           escape sequences, constant-expression globals, scaled pointer `++`/`--`.
//   Trap 4: variadic default argument promotions, function-pointer arrays (local + global), `-fPIC`
//           shared library with data relocations and zero `DT_TEXTREL`, `$PATH`-portable tools.
// ============================================================================

use std::path::Path;
use std::process::Output;
use std::sync::OnceLock;

fn run_checked(cmd: &mut Command, what: &str) -> Output {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn {what}: {e}"));
    assert!(
        out.status.success(),
        "{what} failed ({:?})\n--- stdout ---\n{}\n--- stderr ---\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn tool_runs(tool: &str) -> bool {
    Command::new(tool)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// `true` when every host tool in `tools` runs from `$PATH`. Otherwise prints a `[SKIP]` note
/// naming the first missing tool so the caller returns instead of panicking (e.g. a pure-sandbox
/// simulation whose `$PATH` holds only `cargo` and `rustc`).
fn require_host_tools(test: &str, tools: &[&str]) -> bool {
    match tools.iter().find(|t| !tool_runs(t)) {
        Some(missing) => {
            eprintln!("[SKIP] {test}: host tool `{missing}` is not runnable from $PATH (pure sandbox?)");
            false
        }
        None => true,
    }
}

/// An x86-64 cross C compiler plus a user-mode emulator able to run what it links.
struct X86LiveToolchain {
    cc: String,
    qemu: String,
}

/// Locate (once) an x86-64 cross `gcc` and `qemu-x86_64` on `$PATH` (or via `GPUCC_X86_64_CC` /
/// `GPUCC_QEMU_X86_64`) and prove the pair really executes a hello-world before trusting it.
fn x86_live_toolchain() -> Option<&'static X86LiveToolchain> {
    static TOOLCHAIN: OnceLock<Option<X86LiveToolchain>> = OnceLock::new();
    TOOLCHAIN
        .get_or_init(|| {
            let mut cc_candidates: Vec<String> = std::env::var("GPUCC_X86_64_CC").into_iter().collect();
            cc_candidates.extend(
                ["x86_64-unknown-linux-gnu-gcc", "x86_64-linux-gnu-gcc"].map(String::from),
            );
            let mut qemu_candidates: Vec<String> =
                std::env::var("GPUCC_QEMU_X86_64").into_iter().collect();
            qemu_candidates.extend(["qemu-x86_64", "qemu-x86_64-static"].map(String::from));

            let cc = cc_candidates.into_iter().find(|c| tool_runs(c))?;
            let qemu = qemu_candidates.into_iter().find(|q| tool_runs(q))?;

            let dir = scratch_dir("x86_live_probe");
            let probe_c = dir.join("probe.c");
            let probe_exe = dir.join("probe");
            fs::write(
                &probe_c,
                "#include <stdio.h>\nint main(void) { puts(\"gpucc-x86-probe-ok\"); return 0; }\n",
            )
            .ok()?;
            let built = Command::new(&cc)
                .arg(&probe_c)
                .arg("-o")
                .arg(&probe_exe)
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            let ran = built
                && Command::new(&qemu)
                    .arg(&probe_exe)
                    .output()
                    .map(|o| o.status.success() && o.stdout.starts_with(b"gpucc-x86-probe-ok"))
                    .unwrap_or(false);
            let _ = fs::remove_dir_all(&dir);
            ran.then_some(X86LiveToolchain { cc, qemu })
        })
        .as_ref()
}

/// Link `driver_c` (compiled by `cc`) against `obj` and return the executable path.
fn link_driver(cc: &str, opt: &str, dir: &Path, driver_c: &Path, obj: &Path, exe_name: &str) -> PathBuf {
    let exe = dir.join(exe_name);
    run_checked(
        Command::new(cc)
            .args([opt, "-w"])
            .arg(driver_c)
            .arg(obj)
            .arg("-o")
            .arg(&exe)
            .arg("-lm"),
        &format!("{cc} link of {exe_name}"),
    );
    exe
}

fn stdout_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn assert_same_output(what: &str, reference: &str, ours: &str) {
    if reference == ours {
        return;
    }
    let first_diff = reference
        .lines()
        .zip(ours.lines())
        .enumerate()
        .find(|(_, (r, o))| r != o)
        .map(|(n, (r, o))| format!("line {}:\n  gcc     : {r}\n  gpucc-ir: {o}", n + 1))
        .unwrap_or_else(|| {
            format!(
                "line counts differ: gcc {} vs gpucc-ir {}",
                reference.lines().count(),
                ours.lines().count()
            )
        });
    panic!("{what}: gpucc-ir output differs from the gcc reference at {first_diff}");
}

/// Differential execution of `unit_c` (gpucc-ir vs `gcc`) under the shared `gcc`-built `driver_c`.
/// Returns the native ARM64 stdout after asserting it is identical to the `gcc -O0` reference and
/// contains every line of `expect` (hard-coded expectations that do not depend on `gcc` being right).
fn differential_vs_gcc(name: &str, unit_c: &str, driver_c: &str, expect: &[&str]) -> String {
    let dir = scratch_dir(name);
    let unit_path = dir.join("unit.c");
    let drv_path = dir.join("drv.c");
    fs::write(&unit_path, unit_c).unwrap();
    fs::write(&drv_path, driver_c).unwrap();
    let backend = ParallelCpuBackend::with_threads(4);

    // --- Native ARM64: gpucc-ir vs `gcc -O0` ---
    // `-O0` reference unit, as for the x86-64 cross compiler below: `gcc -O2` if-converts some NaN
    // branch chains incorrectly (nixpkgs gcc 16.2.0 on AArch64 returns `f82` from
    // `br_mask(NaN, NaN)` at `-O2` and `f02` at `-O1`; the IEEE-754 answer, which `-O0`, gcc 13
    // and the hard-coded expectation in `redteam_trap1_*` all agree on, is `f42`).
    let arm_o = compile_to_target(&[("unit.c", unit_c)], TargetArch::AArch64, &backend)
        .unwrap_or_else(|e| panic!("{name}: gpucc-ir AArch64 compile failed: {e}"));
    let gp_obj = dir.join("unit.gp.o");
    fs::write(&gp_obj, &arm_o).unwrap();
    let ref_obj = dir.join("unit.ref.o");
    run_checked(
        Command::new("gcc")
            .args(["-O0", "-w", "-c"])
            .arg(&unit_path)
            .arg("-o")
            .arg(&ref_obj),
        "gcc -O0 reference compile",
    );
    let ref_exe = link_driver("gcc", "-O2", &dir, &drv_path, &ref_obj, "run_ref");
    let gp_exe = link_driver("gcc", "-O2", &dir, &drv_path, &gp_obj, "run_gp");
    let ref_out = stdout_of(&run_checked(&mut Command::new(&ref_exe), "gcc reference binary"));
    let gp_out = stdout_of(&run_checked(&mut Command::new(&gp_exe), "gpucc-ir binary"));
    assert_same_output(&format!("{name} [aarch64]"), &ref_out, &gp_out);
    for line in expect {
        assert!(
            gp_out.lines().any(|l| l == *line),
            "{name} [aarch64]: expected output line `{line}` missing from:\n{gp_out}"
        );
    }

    // --- x86-64: always compile; execute live under qemu when a cross toolchain exists ---
    let x86_o = compile_to_target(&[("unit.c", unit_c)], TargetArch::X86_64, &backend)
        .unwrap_or_else(|e| panic!("{name}: gpucc-ir x86-64 compile failed: {e}"));
    assert_eq!(&x86_o[..4], b"\x7fELF");
    assert_eq!(u16::from_le_bytes([x86_o[18], x86_o[19]]), 62, "e_machine != EM_X86_64");
    if let Some(tc) = x86_live_toolchain() {
        let xgp_obj = dir.join("unit.xgp.o");
        fs::write(&xgp_obj, &x86_o).unwrap();
        let xref_obj = dir.join("unit.xref.o");
        // `-O0` reference: the cross `gcc -O2` if-converts some NaN branch chains incorrectly.
        run_checked(
            Command::new(&tc.cc)
                .args(["-O0", "-w", "-c"])
                .arg(&unit_path)
                .arg("-o")
                .arg(&xref_obj),
            "x86-64 cross gcc reference compile",
        );
        let xref_exe = link_driver(&tc.cc, "-O0", &dir, &drv_path, &xref_obj, "run_xref");
        let xgp_exe = link_driver(&tc.cc, "-O0", &dir, &drv_path, &xgp_obj, "run_xgp");
        let xref_out = stdout_of(&run_checked(
            Command::new(&tc.qemu).arg(&xref_exe),
            "x86-64 gcc reference binary (qemu)",
        ));
        let xgp_out = stdout_of(&run_checked(
            Command::new(&tc.qemu).arg(&xgp_exe),
            "x86-64 gpucc-ir binary (qemu)",
        ));
        assert_same_output(&format!("{name} [x86_64/qemu]"), &xref_out, &xgp_out);
        for line in expect {
            assert!(
                xgp_out.lines().any(|l| l == *line),
                "{name} [x86_64/qemu]: expected output line `{line}` missing from:\n{xgp_out}"
            );
        }
    } else {
        eprintln!("[{name}] no x86-64 cross gcc + qemu-x86_64 on $PATH: skipping live x86-64 execution");
    }

    let _ = fs::remove_dir_all(&dir);
    gp_out
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// Condition codes of every AArch64 `b.cond` that directly follows an `fcmp` in `obj` (a tiny
/// pattern disassembler: `fcmp {s,d}N, {s,d}M` = `0x1E202000 | type<<22 | Rm<<16 | Rn<<5`,
/// `b.cond` = `0x54000000 | imm19<<5 | cond`).
fn aarch64_branch_conds_after_fcmp(obj: &[u8]) -> Vec<u32> {
    let words: Vec<u32> = obj
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut conds = Vec::new();
    for pair in words.windows(2) {
        let is_fcmp = pair[0] & 0xFFA0_FC1F == 0x1E20_2000;
        let is_bcond = pair[1] & 0xFF00_0010 == 0x5400_0000;
        if is_fcmp && is_bcond {
            conds.push(pair[1] & 0xF);
        }
    }
    conds
}

const REDTEAM_TRAP1_UNIT: &str = r##"
#include <stdint.h>
extern double get_nan(void);
extern void fail(int code);
extern double host_mix(int i0, double d0, long l1, double d1, int i2, double d2, long l3, double d3, int i4, double d4,
                       long l5, double d5, int i6, double d6, long l7, double d7, int i8, double d8, long l9, double d9);

int nan_eq(void) { double n = get_nan(); return n == n; }
int nan_ne(void) { double n = get_nan(); return n != n; }
int nan_lt(void) { double n = get_nan(); return n < 1.0; }
int nan_le(void) { double n = get_nan(); return n <= 1.0; }
int nan_gt(void) { double n = get_nan(); return n > 1.0; }
int nan_ge(void) { double n = get_nan(); return n >= 1.0; }
int nan_rlt(void) { double n = get_nan(); return 1.0 < n; }
int nan_rle(void) { double n = get_nan(); return 1.0 <= n; }
int nan_rgt(void) { double n = get_nan(); return 1.0 > n; }
int nan_rge(void) { double n = get_nan(); return 1.0 >= n; }

int cmp_mask(double a, double b) {
    int m = 0;
    m |= (a == b) << 0;
    m |= (a != b) << 1;
    m |= (a < b) << 2;
    m |= (a <= b) << 3;
    m |= (a > b) << 4;
    m |= (a >= b) << 5;
    return m;
}

int br_mask(double a, double b) {
    int m = 0;
    if (a == b) m |= 1;
    if (a != b) m |= 2;
    if (a < b) m |= 4;
    if (a <= b) m |= 8;
    if (a > b) m |= 16;
    if (a >= b) m |= 32;
    if (!(a == b)) m |= 64;
    if (!(a != b)) m |= 128;
    if (!(a < b)) m |= 256;
    if (!(a <= b)) m |= 512;
    if (!(a > b)) m |= 1024;
    if (!(a >= b)) m |= 2048;
    return m;
}

int loop_mask(double a, double b) {
    int m = 0;
    int k = 0;
    while (a < b) { m |= 1; if (++k > 0) break; }
    k = 0;
    while (a <= b) { m |= 2; if (++k > 0) break; }
    k = 0;
    while (a > b) { m |= 4; if (++k > 0) break; }
    k = 0;
    while (a >= b) { m |= 8; if (++k > 0) break; }
    for (k = 0; a == b; ) { m |= 16; break; }
    for (k = 0; a != b; ) { m |= 32; break; }
    m |= (a < b ? 64 : 0);
    m |= (a <= b ? 128 : 0);
    m |= (a > b ? 256 : 0);
    m |= (a >= b ? 512 : 0);
    m |= ((a < b && a <= b) ? 1024 : 0);
    m |= ((a > b || a >= b) ? 2048 : 0);
    m |= ((!(a < b) && !(a >= b)) ? 4096 : 0);
    return m;
}

int nan_truth(double n) {
    int m = 0;
    if (n) m |= 1;
    if (!n) m |= 2;
    m |= (n ? 4 : 0);
    m |= (!n) << 3;
    m |= (n && 1) << 4;
    m |= (n || 0) << 5;
    return m;
}

int fcmp_mask(float a, float b) {
    int m = 0;
    if (a == b) m |= 1;
    if (a != b) m |= 2;
    if (a < b) m |= 4;
    if (a <= b) m |= 8;
    if (a > b) m |= 16;
    if (a >= b) m |= 32;
    m |= (a == b) << 6;
    m |= (a != b) << 7;
    m |= (a < b) << 8;
    m |= (a <= b) << 9;
    m |= (a > b) << 10;
    m |= (a >= b) << 11;
    return m;
}

void nan_branches(void) {
    double nan = get_nan();
    if (nan == nan) fail(1);
    if (!(nan != nan)) fail(2);
    if (nan < 1.0) fail(3);
    if (nan > 1.0) fail(4);
    if (nan <= 1.0) fail(5);
    if (nan >= 1.0) fail(6);
    if (1.0 < nan) fail(7);
    if (1.0 > nan) fail(8);
    if (1.0 <= nan) fail(9);
    if (1.0 >= nan) fail(10);
}

double callee_mix(int i0, double d0, long l1, double d1, int i2, double d2, long l3, double d3, int i4, double d4,
                  long l5, double d5, int i6, double d6, long l7, double d7, int i8, double d8, long l9, double d9) {
    double acc = 0.0;
    acc = acc * 2.0 + d0 + (double)i0;
    acc = acc * 2.0 + d1 + (double)l1;
    acc = acc * 2.0 + d2 + (double)i2;
    acc = acc * 2.0 + d3 + (double)l3;
    acc = acc * 2.0 + d4 + (double)i4;
    acc = acc * 2.0 + d5 + (double)l5;
    acc = acc * 2.0 + d6 + (double)i6;
    acc = acc * 2.0 + d7 + (double)l7;
    acc = acc * 2.0 + d8 + (double)i8;
    acc = acc * 2.0 + d9 + (double)l9;
    return acc;
}

double caller_mix(double base, long lb) {
    return host_mix(1, base + 0.5, lb + 2, base + 1.5, 3, base + 2.5, lb + 4, base + 3.5, 5, base + 4.5,
                    lb + 6, base + 5.5, 7, base + 6.5, lb + 8, base + 7.5, 9, base + 8.5, lb + 10, base + 9.5);
}

double many_dbl(double a0, double a1, double a2, double a3, double a4, double a5, double a6, double a7,
                double a8, double a9, double a10, double a11,
                long b0, long b1, long b2, long b3, long b4, long b5, long b6, long b7, long b8, long b9, int b10, int b11) {
    return a0 - a1 * 2.0 + a2 * 3.0 - a3 * 4.0 + a4 * 5.0 - a5 * 6.0 + a6 * 7.0 - a7 * 8.0 + a8 * 9.0 - a9 * 10.0 + a10 * 11.0 - a11 * 12.0
         + (double)(b0 - b1 * 2 + b2 * 3 - b3 * 4 + b4 * 5 - b5 * 6 + b6 * 7 - b7 * 8 + b8 * 9 - b9 * 10 + b10 * 11 - b11 * 12);
}
"##;

const REDTEAM_TRAP1_DRIVER: &str = r##"
#include <stdio.h>
#include <stdint.h>
#include <math.h>
double get_nan(void) { volatile double z = 0.0; return z / z; }
static int fails = 0;
void fail(int code) { printf("FAIL branch %d\n", code); fails++; }
double host_mix(int i0, double d0, long l1, double d1, int i2, double d2, long l3, double d3, int i4, double d4,
                       long l5, double d5, int i6, double d6, long l7, double d7, int i8, double d8, long l9, double d9) {
    printf("host_mix %d %g %ld %g %d %g %ld %g %d %g %ld %g %d %g %ld %g %d %g %ld %g\n", i0,d0,l1,d1,i2,d2,l3,d3,i4,d4,l5,d5,i6,d6,l7,d7,i8,d8,l9,d9);
    return d0+d1*2+d2*3+d3*4+d4*5+d5*6+d6*7+d7*8+d8*9+d9*10 + i0+l1+i2+l3+i4+l5+i6+l7+i8+l9;
}
int nan_eq(void); int nan_ne(void); int nan_lt(void); int nan_le(void); int nan_gt(void); int nan_ge(void);
int nan_rlt(void); int nan_rle(void); int nan_rgt(void); int nan_rge(void);
int cmp_mask(double, double); int br_mask(double, double); int loop_mask(double, double); int nan_truth(double);
int fcmp_mask(float, float);
void nan_branches(void);
double callee_mix(int i0, double d0, long l1, double d1, int i2, double d2, long l3, double d3, int i4, double d4,
                  long l5, double d5, int i6, double d6, long l7, double d7, int i8, double d8, long l9, double d9);
double caller_mix(double base, long lb);
double many_dbl(double a0, double a1, double a2, double a3, double a4, double a5, double a6, double a7,
                double a8, double a9, double a10, double a11,
                long b0, long b1, long b2, long b3, long b4, long b5, long b6, long b7, long b8, long b9, int b10, int b11);
int main(void) {
    printf("nan: %d %d %d %d %d %d | %d %d %d %d\n", nan_eq(), nan_ne(), nan_lt(), nan_le(), nan_gt(), nan_ge(), nan_rlt(), nan_rle(), nan_rgt(), nan_rge());
    double vals[] = { get_nan(), -get_nan(), 0.0, -0.0, 1.0, -1.0, INFINITY, -INFINITY, 1e300, 5e-324 };
    for (int i = 0; i < 10; i++) for (int j = 0; j < 10; j++) {
        printf("%d,%d: %x %x %x f%x\n", i, j, cmp_mask(vals[i], vals[j]), br_mask(vals[i], vals[j]), loop_mask(vals[i], vals[j]), fcmp_mask((float)vals[i], (float)vals[j]));
    }
    for (int i = 0; i < 10; i++) printf("truth %d: %x\n", i, nan_truth(vals[i]));
    nan_branches();
    printf("callee_mix %.17g\n", callee_mix(1, 0.5, 2, 1.5, -3, 2.5, 4000000000L, 3.5, 5, 4.5, -6, 5.5, 7, 6.5, 8, 7.5, -9, 8.5, 10, 9.5));
    printf("caller_mix %.17g\n", caller_mix(100.0, 1000));
    printf("many_dbl %.17g\n", many_dbl(1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5,9.5,10.5,11.5,12.5, 1,2,3,4,5,6,7,8,9,10,11,12));
    printf("fails=%d\n", fails);
    return 0;
}
"##;

#[test]
fn redteam_trap1_ieee754_nan_compare_branch_fusion_and_mixed_stack_args() {
    if !require_host_tools("redteam_trap1_ieee754_nan_compare_branch_fusion_and_mixed_stack_args", &["gcc"]) {
        return;
    }
    let out = differential_vs_gcc(
        "rt_trap1",
        REDTEAM_TRAP1_UNIT,
        REDTEAM_TRAP1_DRIVER,
        &[
            // (nan == nan), (nan != nan), (nan < 1), (nan <= 1), (nan > 1), (nan >= 1) | reversed operands
            "nan: 0 1 0 0 0 0 | 0 0 0 0",
            // No `if (nan <op> x) fail()` branch may be taken (fused Cmp + BrCond on unordered flags).
            "fails=0",
            // cmp_mask / br_mask / loop_mask for (NaN, NaN) and (NaN, 0.0): only `!=` and the negated
            // forms are true.
            "0,0: 2 f42 1020 f82",
            "0,2: 2 f42 1020 f82",
            // 10 `double` (d0..d7 + 2 stack) interleaved with 10 `int`/`long` (x0..x7 + 2 stack).
            "callee_mix 256000002308.5",
            "host_mix 1 100.5 1002 101.5 3 102.5 1004 103.5 5 104.5 1006 105.5 7 106.5 1008 107.5 9 108.5 1010 109.5",
            "caller_mix 10912.5",
            "many_dbl -159",
        ],
    );
    assert_eq!(out.lines().count(), 116);

    // Disassembly-level guard on the fused AArch64 `fcmp` + `b.cond` peephole. The branch emitted is
    // either the TRUE condition or its exact inverse, and after `fcmp` an unordered result sets
    // NZCV = 0011, so the only NaN-correct encodings are:
    //   a <  b : MI (4) / PL (5)      -- never LT (11) / GE (10), which read V
    //   a <= b : LS (9) / HI (8)      -- never LE (13) / GT (12)
    //   a >  b : GT (12) / LE (13)
    //   a >= b : GE (10) / LT (11)
    let backend = SequentialBackend;
    for (op, allowed) in [("<", [4u32, 5]), ("<=", [9, 8]), (">", [12, 13]), (">=", [10, 11])] {
        let src = format!(
            "extern void hit(void);\nvoid probe(double a, double b) {{ if (a {op} b) hit(); }}\n"
        );
        let obj = compile_to_target(&[("probe.c", &src)], TargetArch::AArch64, &backend).unwrap();
        let conds = aarch64_branch_conds_after_fcmp(&obj);
        assert!(!conds.is_empty(), "`if (a {op} b)` did not fuse into fcmp + b.cond");
        assert!(
            conds.iter().all(|c| allowed.contains(c)),
            "`if (a {op} b)` uses NaN-unsafe AArch64 condition codes {conds:?} (allowed {allowed:?})"
        );
    }

    // x86-64: `==` / `!=` must consult the parity flag (`ucomisd` sets ZF=PF=CF=1 on NaN).
    let eq_src = "int feq(double a, double b) { return a == b; }\n";
    let ne_src = "int fne(double a, double b) { return a != b; }\n";
    let eq_o = compile_to_target(&[("eq.c", eq_src)], TargetArch::X86_64, &backend).unwrap();
    let ne_o = compile_to_target(&[("ne.c", ne_src)], TargetArch::X86_64, &backend).unwrap();
    for obj in [&eq_o, &ne_o] {
        assert!(contains_bytes(obj, &[0x0F, 0x2E]), "missing ucomisd");
    }
    assert!(contains_bytes(&eq_o, &[0x0F, 0x9B]), "`==` on x86-64 must use setnp (PF == 0)");
    assert!(contains_bytes(&ne_o, &[0x0F, 0x9A]), "`!=` on x86-64 must use setp (PF == 1)");
}

const REDTEAM_TRAP2_UNIT: &str = r##"
#include <stdint.h>
extern int side(int tag);
int sw_neg(int x) {
    switch (x) {
        case -5: return 50;
        case -1: return 10;
        case 0: return 1;
        case 2147483647: return 7;
        case -2147483647 - 1: return 8;
        default: return -99;
    }
}
int sw_long(long x) {
    switch (x) {
        case 0x100000005L: return 1;
        case 5: return 2;
        case -0x100000005L: return 3;
        case 0x7FFFFFFFFFFFFFFFL: return 4;
        default: return 0;
    }
}
int sw_default_first(int x) {
    int r = 0;
    switch (x) {
        default: r += 1000;
        case 1: r += 1;
        case 2: r += 20; break;
        case 3: r += 300;
    }
    return r;
}
int sw_default_mid(int x) {
    int r = 0;
    switch (x) {
        case 1: r += 1;
        default: r += 1000;
        case 2: r += 20; break;
        case 3: r += 300;
    }
    return r;
}
int sw_continue_in_while(int n) {
    int i = 0, acc = 0;
    while (i < n) {
        i++;
        switch (i & 3) {
            case 0: continue;
            case 1: acc += 1; break;
            case 2: acc += 10;
            case 3: acc += 100; break;
        }
        acc += 1000;
    }
    return acc;
}
int sw_continue_in_for(int n) {
    int acc = 0;
    for (int i = 0; i < n; i++) {
        switch (i) {
            case 1: continue;
            case 3: break;
            default: acc += i; continue;
        }
        acc += 100;
    }
    return acc;
}
int do_continue(void) {
    int i = 0, acc = 0;
    do { i++; if (i == 2) continue; if (i == 4) continue; acc += i; } while (i < 4);
    return acc * 100 + i;
}
int do_nested(int n) {
    int acc = 0, i = 0;
    do {
        int j = 0;
        do {
            j++;
            if (j == 2) continue;
            if (j > 4) break;
            switch (j) { case 1: acc += 1; break; case 3: acc += 3; continue; default: acc += 50; }
            acc += 7;
        } while (j < 10);
        i++;
        if (i == 2) continue;
        acc += 1000;
    } while (i < n);
    return acc;
}
int sw_nested(int a, int b) {
    int r = 0;
    switch (a) {
        case 1:
            switch (b) { case 1: r = 11; break; case 2: r = 12; break; default: r = 19; }
            r += 100;
            break;
        case 2:
            switch (b) { default: r = 29; break; case 1: r = 21; }
        case 3: r += 3; break;
        default: r = -1;
    }
    return r;
}
int sw_char(char c) {
    switch (c) { case 'a': return 1; case 'z': return 26; case '\n': return 10; case -1: return 255; }
    return 0;
}
int sw_u8(uint8_t c) {
    switch (c) { case 255: return 1; case 0: return 2; }
    return 0;
}
int sw_unsigned(unsigned x) {
    switch (x) { case 0xFFFFFFFFU: return 1; case 0x80000000U: return 2; case 0: return 3; }
    return 0;
}
int sw_no_default(int x) {
    int r = 5;
    switch (x) { case 1: r = 1; break; case 2: r = 2; break; }
    return r;
}
int sw_empty_and_loop(int x) {
    int r = 0;
    switch (x) { }
    switch (x) { default: ; }
    for (int i = 0; i < 5; i++) {
        switch (x) { case 0: break; case 1: r++; continue; default: r += 2; }
        r += 10;
        if (i == 3) break;
    }
    return r;
}
int while_break_continue(int n) {
    int acc = 0;
    for (int i = 0; i < n; i++) {
        int j = 0;
        while (1) {
            j++;
            if (j == 3) continue;
            if (j > 5) break;
            acc += j;
        }
        if (i & 1) continue;
        acc += 100;
    }
    return acc;
}
int sw_enum_expr(int x) {
    enum { A = 3, B = A * 2, C = B + 1 };
    switch ((int)((unsigned)x * 2U)) { case A + 1: return 4; case B: return 6; case C << 1: return 14; case sizeof(long): return 8; }
    return 0;
}
int goto_loop(int n) {
    int acc = 0, i = 0;
again:
    if (i >= n) goto done;
    acc += i;
    i++;
    goto again;
done:
    return acc;
}
int goto_cleanup(int a, int b) {
    int r = -1;
    if (a < 0) goto fail;
    r = a * 2;
    if (b < 0) goto fail_b;
    r += b;
    return r;
fail_b:
    r = -100 - a;
fail:
    side(r);
    return r;
}
int goto_nested_break(int n, int m) {
    int found = -1;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            if (i * j == 12) { found = i * 100 + j; goto out; }
        }
    }
out:
    return found;
}
int goto_into_block(int x) {
    int r = 0;
    if (x > 10) goto inside;
    r = 1;
    if (x > 5) {
        r += 10;
inside:
        r += 100;
    }
    return r;
}
int goto_after_return(int x) {
    if (x == 0) goto late;
    return 1;
    while (x) {
late:
        x += 7;
        break;
    }
    return x;
}
int goto_switch(int x) {
    int r = 0;
    switch (x) {
        case 0: r = 1; goto common;
        case 1: r = 2; break;
        case 2:
        common:
            r += 50;
            break;
        default: goto end;
    }
    r += 1000;
end:
    return r;
}
int goto_retry(int n) {
    int tries = 0, v = n;
retry:
    tries++;
    do {
        v = v * 3 + 1;
        if (v % 5 == 0 && tries < 4) goto retry;
    } while (v < 100);
    return v * 10 + tries;
}
int goto_end_label(int x) {
    if (x) goto end;
    side(42);
end: ;
    return x;
}
int null_bodies(const char *s) {
    int n = 0;
    while (s[n]) n++;
    const char *p = s;
    while (*p++) ;
    int k;
    for (k = 0; k < 10; k++) ;
    if (n > 3) ; else n = -n;
    for (;;) { if (--k < 5) break; }
    ;;
    return n * 1000 + (int)(p - s) * 10 + k;
}
"##;

const REDTEAM_TRAP2_DRIVER: &str = r##"
#include <stdio.h>
#include <stdint.h>
int sw_neg(int); int sw_long(long); int sw_default_first(int); int sw_default_mid(int); int sw_continue_in_while(int);
int sw_continue_in_for(int); int do_continue(void); int do_nested(int); int sw_nested(int,int); int sw_char(char); int sw_u8(uint8_t);
int sw_unsigned(unsigned); int sw_no_default(int); int sw_empty_and_loop(int); int while_break_continue(int); int sw_enum_expr(int); int goto_loop(int);
int side(int tag) { printf("side(%d)\n", tag); return tag; }
int goto_cleanup(int,int); int goto_nested_break(int,int); int goto_into_block(int); int goto_after_return(int); int goto_switch(int); int goto_retry(int); int goto_end_label(int); int null_bodies(const char*);
int main(void) {
    int xs[] = { -5, -1, 0, 1, 2, 3, 4, 5, 2147483647, -2147483647-1, 251, 97, 122, 10, 255 };
    for (int i = 0; i < 15; i++) {
        int x = xs[i];
        printf("%d: neg=%d dfirst=%d dmid=%d cw=%d cf=%d dn=%d ch=%d u8=%d nd=%d el=%d wbc=%d en=%d\n", x, sw_neg(x), sw_default_first(x), sw_default_mid(x),
            sw_continue_in_while(x & 31), sw_continue_in_for(x & 15), do_nested(x & 7), sw_char((char)x), sw_u8((uint8_t)x), sw_no_default(x), sw_empty_and_loop(x), while_break_continue(x & 7), sw_enum_expr(x));
    }
    long ls[] = { 0x100000005L, 5, -0x100000005L, 0x7FFFFFFFFFFFFFFFL, 0x200000005L, 0, 0x100000000L + 0x7FFFFFFFFFFFFFFFL * 0 };
    for (int i = 0; i < 7; i++) printf("long %ld -> %d\n", ls[i], sw_long(ls[i]));
    unsigned us[] = { 0xFFFFFFFFU, 0x80000000U, 0, 7 };
    for (int i = 0; i < 4; i++) printf("uns %u -> %d\n", us[i], sw_unsigned(us[i]));
    printf("do_continue=%d\n", do_continue());
    for (int a = 0; a < 5; a++) for (int b = 0; b < 4; b++) printf("nest %d,%d=%d\n", a, b, sw_nested(a, b));
    printf("goto %d\n", goto_loop(10));
    int a = goto_loop(10), b = goto_loop(0); printf("goto_loop %d %d\n", a, b);
    a = goto_cleanup(3, 4); printf("cleanup %d\n", a); a = goto_cleanup(-1, 4); printf("cleanup %d\n", a); a = goto_cleanup(3, -4); printf("cleanup %d\n", a);
    printf("nested_break %d\n", goto_nested_break(10, 10)); printf("nested_break %d\n", goto_nested_break(2, 2));
    for (int i = 0; i < 3; i++) { int xs3[3] = { 20, 7, 1 }; printf("into_block %d\n", goto_into_block(xs3[i])); }
    printf("after_return %d\n", goto_after_return(0)); printf("after_return %d\n", goto_after_return(5));
    for (int i = 0; i < 5; i++) printf("goto_switch %d\n", goto_switch(i));
    for (int i = 0; i < 6; i++) printf("goto_retry %d\n", goto_retry(i));
    a = goto_end_label(0); printf("end_label %d\n", a); a = goto_end_label(3); printf("end_label %d\n", a);
    printf("null_bodies %d\n", null_bodies("hello")); printf("null_bodies %d\n", null_bodies("ab"));
    return 0;
}
"##;

#[test]
fn redteam_trap2_switch_dowhile_goto_and_null_statement_control_flow() {
    if !require_host_tools("redteam_trap2_switch_dowhile_goto_and_null_statement_control_flow", &["gcc"]) {
        return;
    }
    differential_vs_gcc(
        "rt_trap2",
        REDTEAM_TRAP2_UNIT,
        REDTEAM_TRAP2_DRIVER,
        &[
            // `switch (long)` with `case 0x100000005L:` must not truncate to 32 bits.
            "long 4294967301 -> 1",
            "long 5 -> 2",
            "long -4294967301 -> 3",
            "long 9223372036854775807 -> 4",
            "long 8589934597 -> 0",
            // do { i++; if (i == 2) continue; if (i == 4) continue; acc += i; } while (i < 4);
            // -> acc = 1 + 3, and `continue` at i == 4 re-tests the condition and exits with i == 4.
            "do_continue=404",
            // `goto` forward / backward / into a block / out of nested loops.
            "goto_loop 45 0",
            "nested_break 206",
            "nested_break -1",
            "into_block 100",
            "into_block 111",
            "into_block 1",
            "after_return 7",
            "after_return 1",
        ],
    );

    // `sw_default_first`: a leading `default:` must NOT capture `switch (1)`; x = 1 enters at
    // `case 1:` and falls through into `case 2:` (1 + 20), and only unmatched values run `default`.
    let unit = "int sw(int x) { int r = 0; switch (x) { default: r += 1000; case 1: r += 1; case 2: r += 20; break; case 3: r += 300; } return r; }\n\
                int nested(int n) { int i = 0, acc = 0; while (i < n) { i++; switch (i & 3) { case 0: continue; case 1: acc += 1; break; case 2: acc += 10; case 3: acc += 100; break; } acc += 1000; } return acc; }\n\
                int neg(int x) { switch (x) { case -5: return 50; default: return -99; } }\n";
    let driver = "#include <stdio.h>\nint sw(int); int nested(int); int neg(int);\n\
                  int main(void) { printf(\"%d %d %d %d %d\\n\", sw(1), sw(2), sw(3), sw(7), sw(-1)); printf(\"%d %d %d\\n\", nested(8), neg(-5), neg(5)); return 0; }\n";
    differential_vs_gcc(
        "rt_trap2_default_first",
        unit,
        driver,
        // nested(8): i=1 -> 1+1000, i=2 -> 110+1000, i=3 -> 100+1000, i=4 -> continue (no +1000), x2.
        &["21 20 300 1021 1021", "6422 50 -99"],
    );

    // Diagnostics: a `goto` to a missing label and a duplicate label are hard errors.
    let seq = SequentialBackend;
    let err = compile_to_target(
        &[("bad.c", "int f(int x) { goto nowhere; return x; }")],
        TargetArch::AArch64,
        &seq,
    )
    .unwrap_err();
    assert!(err.contains("undeclared label `nowhere`"), "unexpected error: {err}");
    let err = compile_to_target(
        &[("dup.c", "int f(int x) { a: x++; a: return x; }")],
        TargetArch::AArch64,
        &seq,
    )
    .unwrap_err();
    assert!(err.contains("redefinition of label `a`"), "unexpected error: {err}");
}

const REDTEAM_TRAP3_UNIT: &str = r##"
#include <stdint.h>
#include <stddef.h>
struct Pair { long a; long b; };
struct Odd { char c; short s; int i; double d; char tail; };

long sizeof_noeval(int *out_i, long *out_pdelta) {
    int i = 7;
    int arr[4] = { 1, 2, 3, 4 };
    int *p = arr;
    size_t s1 = sizeof(i++);
    size_t s2 = sizeof(*p++);
    size_t s3 = sizeof(i = 100);
    size_t s4 = sizeof i++;
    size_t s5 = sizeof(++*p);
    size_t s6 = sizeof(arr[i++]);
    size_t s7 = sizeof((i++, p++));
    size_t s8 = sizeof(i++ + i++);
    *out_i = i;
    *out_pdelta = p - arr;
    return (long)(s1 + s2 * 10 + s3 * 100 + s4 * 1000 + s5 * 10000 + s6 * 100000 + s7 * 1000000 + s8 * 10000000) + arr[0];
}

long sizeof_types(void) {
    char c = 1; short s = 2; double d = 3.0; float f = 1.0f; long l = 1; unsigned char uc = 1;
    struct Pair pr; struct Odd od; double da[5]; struct Pair pa[3]; char *cp = 0; short *sp = 0;
    unsigned long r = 0;
    r = r * 17 + sizeof(c);
    r = r * 17 + sizeof(c + c);
    r = r * 17 + sizeof(s + s);
    r = r * 17 + sizeof(s);
    r = r * 17 + sizeof(d);
    r = r * 17 + sizeof(f);
    r = r * 17 + sizeof(f + d);
    r = r * 17 + sizeof(f + 1);
    r = r * 17 + sizeof(l + 1);
    r = r * 17 + sizeof(1 + 1U);
    r = r * 17 + sizeof(uc);
    r = r * 17 + sizeof(-uc);
    r = r * 17 + sizeof(pr);
    r = r * 17 + sizeof(od);
    r = r * 17 + sizeof(da);
    r = r * 17 + sizeof(pa);
    r = r * 17 + sizeof(pa[0]);
    r = r * 17 + sizeof(*cp);
    r = r * 17 + sizeof(*sp);
    r = r * 17 + sizeof(cp);
    r = r * 17 + sizeof(struct Odd);
    r = r * 17 + sizeof(struct Pair *);
    r = r * 17 + sizeof('a');
    r = r * 17 + sizeof(1L);
    r = r * 17 + sizeof(1.0f);
    r = r * 17 + sizeof(1.0);
    r = r * 17 + sizeof(1 ? c : s);
    r = r * 17 + sizeof(c == c);
    r = r * 17 + sizeof(!d);
    r = r * 17 + sizeof(da[0]);
    r = r * 17 + sizeof(&da[0]);
    r = r * 17 + sizeof(sizeof(c));
    r = r * 17 + sizeof(od.s);
    r = r * 17 + sizeof(od.d);
    r = r * 17 + sizeof(uc << 1);
    r = r * 17 + sizeof(1 << 1L);
    r = r * 17 + sizeof(1LL);
    r = r * 17 + sizeof(1U);
    r = r * 17 + sizeof(0x7FFFFFFF);
    r = r * 17 + sizeof(0x80000000);
    r = r * 17 + sizeof(0x100000000);
    r = r * 17 + sizeof(2147483648);
    r = r * 17 + sizeof("hello");
    return (long)r;
}

int promo_mask(void) {
    int m = 0;
    m |= (-1 < 0U) << 0;
    m |= (-1L < 0UL) << 1;
    m |= ((uint8_t)250 + (uint8_t)10 == 260) << 2;
    m |= ((uint32_t)0xFFFFFFFFU + 1U == 0U) << 3;
    m |= ((uint64_t)(0xFFFFFFFFU + 1U) == 0ULL) << 4;
    m |= ((uint64_t)0xFFFFFFFFU + 1ULL == 0x100000000ULL) << 5;
    m |= (-1 < 0L) << 6;
    m |= (-1 < (long)0U) << 7;
    m |= (-1L < 0U) << 8;         /* long vs unsigned int: unsigned converts to long -> true */
    m |= ((unsigned char)255 < 0) << 9;
    m |= ((short)-1 < (unsigned short)1) << 10;  /* both promote to int -> true */
    m |= (-1 > 0U) << 11;
    m |= ((int)-1 == (unsigned)0xFFFFFFFFU) << 12;
    m |= (0x80000000 > 0) << 13;  /* unsigned int constant */
    m |= (-0x80000000 > 0) << 14; /* still unsigned */
    m |= (2147483648 > 0) << 15;  /* long */
    m |= (-2147483648 < 0) << 16; /* long, negative */
    m |= ((1 ? -1 : 0U) > 0) << 17; /* ternary usual arith conv -> unsigned */
    m |= ((uint16_t)65535 + (uint16_t)1 == 65536) << 18;
    m |= ((int8_t)-128 - 1 == -129) << 19;
    m |= (-1 / 2U > 1000) << 20;
    m |= (-7 % 3 == -1) << 21;
    m |= (-7 / 2 == -3) << 22;
    m |= ((-1 >> 1) == -1) << 23;
    m |= ((-1U >> 31) == 1) << 24;
    m |= ((uint8_t)~(uint8_t)0 == 255) << 25;
    m |= (~(uint8_t)0 == -1) << 26;
    m |= ((uint8_t)1 << 8 == 256) << 27;
    m |= (sizeof(int) > -1) << 28;   /* size_t vs int: false */
    m |= ((unsigned char)200 + (unsigned char)100 > 255) << 29;
    m |= ((char)-1 < 0) << 30;  /* target char signedness */
    return m;
}

long promo_runtime(int si, unsigned ui, long sl, unsigned long ul, uint8_t a8, uint8_t b8, int8_t s8, uint16_t a16, int16_t s16) {
    long m = 0;
    m |= (long)(si < ui) << 0;
    m |= (long)(sl < ul) << 1;
    m |= (long)(a8 + b8 == 260) << 2;
    m |= (long)(ui + 1U == 0U) << 3;
    m |= (long)((uint64_t)(ui + 1U) == 0ULL) << 4;
    m |= (long)((uint64_t)ui + 1ULL == 0x100000000ULL) << 5;
    m |= (long)(si < sl) << 6;
    m |= (long)(sl < ui) << 7;
    m |= (long)(si > ui) << 8;
    m |= (long)(s8 < a8) << 9;
    m |= (long)(s16 < a16) << 10;
    m |= (long)((a8 << 4) > 255) << 11;
    m |= (long)((uint8_t)(a8 + b8) == 4) << 12;
    m |= (long)(si / 2U > 1000) << 13;
    m |= (long)((si >> 1) == -1) << 14;
    m |= (long)((ui >> 31) == 1) << 15;
    m |= (long)(~a8 < 0) << 16;
    m |= (long)(-a8 < 0) << 17;
    m |= (long)(s8 * s8 == 16384) << 19;
    m |= (long)((si ? si : ui) > 0) << 20;
    m |= (long)(ul + si == ul - 1) << 21;
    m |= (long)(si % 3U == 0) << 22;
    m |= (long)((long)ui == 4294967295L) << 23;
    m |= (long)((long)si == -1L) << 24;
    m |= (long)((unsigned long)si == 0xFFFFFFFFFFFFFFFFUL) << 25;
    m |= (long)((unsigned long)ui == 0xFFFFFFFFUL) << 26;
    m |= (long)((uint8_t)si == 255) << 27;
    m |= (long)((int8_t)a8 == -6) << 28;
    m |= (long)((int16_t)a16 == -1) << 29;
    m |= (long)((uint16_t)s8 == 65408) << 30;
    m |= (long)((unsigned)s8 == 4294967168U) << 31;
    m |= (long)((long)(si * 2) == -2) << 32;
    m |= (long)((long)(ui * 2U) == 4294967294L) << 33;
    m |= (long)((long)a8 - (long)b8 == 240) << 34;
    m |= (long)(a8 - b8 > 0) << 35;
    m |= (long)(a8 - 251 < 0) << 36;
    m |= (long)(ui - 1 - ui == -1) << 37;
    m |= (long)((ui - 1 - ui) < 0) << 38;
    uint8_t w = a8; w += b8; m |= (long)(w == 4) << 39;
    uint8_t x = a8; x++; x++; x++; x++; x++; x++; m |= (long)(x == 0) << 40;
    int8_t y = 127; y++; m |= (long)(y == -128) << 41;
    uint16_t z = 0; z--; m |= (long)(z == 65535) << 42;
    unsigned q = 0; q--; m |= (long)(q == 4294967295U) << 43;
    uint8_t sh = 1; sh <<= 7; sh <<= 1; m |= (long)(sh == 0) << 44;
    int16_t t16 = (int16_t)40000; m |= (long)(t16 == -25536) << 45;
    uint8_t d8 = a8; d8 /= 3; m |= (long)(d8 == 83) << 46;
    int8_t n8 = -128; n8 = -n8; m |= (long)(n8 == -128) << 47;
    uint32_t mul = 0x10000U; mul *= mul; m |= (long)(mul == 0) << 48;
    uint64_t wide = (uint64_t)0x10000U * 0x10000U; m |= (long)(wide == 0x100000000ULL) << 49;
    uint64_t narrow = 0x10000U * 0x10000U; m |= (long)(narrow == 0) << 50;
    long sx = si; m |= (long)(sx == -1) << 51;
    unsigned long zx = ui; m |= (long)(zx == 0xFFFFFFFFUL) << 52;
    long sxu = (int)ui; m |= (long)(sxu == -1) << 53;
    unsigned long zxs = (unsigned)si; m |= (long)(zxs == 0xFFFFFFFFUL) << 54;
    return m;
}

long ptr_stride(short *sp, double *dp, struct Pair *pp, char *cp, int *out) {
    unsigned long r = 0;
    short *s0 = sp; double *d0 = dp; struct Pair *p0 = pp; char *c0 = cp;
    short a = *sp++;           /* sp[0] */
    short b = *++sp;           /* sp[2] */
    short c = *sp--;           /* sp[2], -> sp[1] */
    short d = *--sp;           /* sp[0] */
    sp += 3;                   /* sp[3] */
    r = r * 31 + a; r = r * 31 + b; r = r * 31 + c; r = r * 31 + d; r = r * 31 + *sp; r = r * 31 + (sp - s0);
    r = r * 31 + ((char *)sp - (char *)s0);
    double e = *dp++; double f = *++dp; double g = *dp--; double h = *--dp;
    r = r * 31 + (long)e; r = r * 31 + (long)f; r = r * 31 + (long)g; r = r * 31 + (long)h; r = r * 31 + (dp - d0);
    dp++; dp++; r = r * 31 + ((char *)dp - (char *)d0);
    long pa = (*pp++).a; long pb = (*++pp).b; long pc = pp--->a; long pd = (--pp)->b;
    r = r * 31 + pa; r = r * 31 + pb; r = r * 31 + pc; r = r * 31 + pd; r = r * 31 + (pp - p0);
    pp++; r = r * 31 + ((char *)pp - (char *)p0);
    pp++; r = r * 31 + pp->a + pp[-1].b + (pp + 1)->a + (*(pp - 2)).b;
    char ca = *cp++; char cb = *++cp;
    r = r * 31 + ca; r = r * 31 + cb; r = r * 31 + (cp - c0);
    (*out)++; ++*out; *out += 5; int *o2 = out; *o2++ = *out + 1; r = r * 31 + (o2 - out);
    short *q = s0 + 1; (*q)++; ++(*q); r = r * 31 + *q; q[1]--; --q[1]; r = r * 31 + q[1];
    struct Pair *e2 = p0 + 3; r = r * 31 + (e2 - p0) + (&e2->b - &p0->a);
    double **ppd = &d0; (*ppd)++; r = r * 31 + (long)**ppd; r = r * 31 + (d0 - dp);
    return (long)r;
}

long arr_stride(void) {
    short s[5] = { 10, 20, 30, 40, 50 };
    double d[5] = { 1.5, 2.5, 3.5, 4.5, 5.5 };
    struct Pair p[4]; p[0].a = 1; p[0].b = 2; p[1].a = 3; p[1].b = 4; p[2].a = 5; p[2].b = 6; p[3].a = 7; p[3].b = 8;
    int i = 0;
    long r = s[i++] + s[i++] * 2;
    r += (long)(d[i++] * 2.0);
    r += p[i].a + p[i--].b;
    short *sp = s; short *se = &s[5];
    while (sp != se) r += *sp++;
    struct Pair *pp = &p[3];
    while (pp >= p) { r += pp->a * pp->b; pp--; if (pp == p) break; }
    double *dp = d + 4;
    do { r += (long)*dp; } while (dp-- != d);
    r = r * 100 + i;
    return r;
}
extern int side(int tag);
long int_ops(int a, int b, unsigned ua, unsigned ub, long la, long lb, unsigned long ula, unsigned long ulb) {
    unsigned long r = 0;
    r = r * 31 + (a / b); r = r * 31 + (a % b); r = r * 31 + (ua / ub); r = r * 31 + (ua % ub);
    r = r * 31 + (la / lb); r = r * 31 + (la % lb); r = r * 31 + (long)(ula / ulb); r = r * 31 + (long)(ula % ulb);
    r = r * 31 + (a >> 3); r = r * 31 + (ua >> 3); r = r * 31 + (la >> 5); r = r * 31 + (long)(ula >> 5);
    r = r * 31 + (int)((unsigned)a << 3); r = r * 31 + (ua << 30); r = r * 31 + (long)(ula << 40);
    r = r * 31 + (a < b); r = r * 31 + (ua < ub); r = r * 31 + (la < lb); r = r * 31 + (ula < ulb);
    r = r * 31 + (a >= b); r = r * 31 + (ua >= ub); r = r * 31 + (la >= lb); r = r * 31 + (ula >= ulb);
    r = r * 31 + (a < ub); r = r * 31 + (la < ub); r = r * 31 + (a < ulb); r = r * 31 + (ua < lb);
    r = r * 31 + (int)((unsigned)a * (unsigned)b); r = r * 31 + (long)(ua * ub); r = r * 31 + (long)a * b; r = r * 31 + (long)((unsigned long)ua * ub);
    r = r * 31 + (~a); r = r * 31 + (long)(~ua); r = r * 31 + (long)(-(long)a); r = r * 31 + (long)(-ua); r = r * 31 + (!a);
    r = r * 31 + (a & b) + (a | b) + (a ^ b); r = r * 31 + (long)(ua & (unsigned)b);
    r = r * 31 + (a + ua); r = r * 31 + (long)(a + ula); r = r * 31 + (a - ub > 0);
    r = r * 31 + (a / 4) + (a % 4) + (a / -4) + (int)((unsigned)a * 8U) + (a / 3) + (a % 7);
    r = r * 31 + (long)(ua / 4U) + (long)(ua % 4U) + (long)(ua / 3U) + (long)(ua % 10U);
    r = r * 31 + (la / 16) + (la % 16) + (la / 10) + (la % 10) + (la / -1);
    r = r * 31 + (int)((unsigned)a << (b & 31)) + (a >> (b & 31)) + (long)(ua >> (ub & 31)) + (long)((unsigned long)la << (b & 63)) + (la >> (b & 63));
    return (long)r;
}
long narrow_ops(int8_t s8, uint8_t u8, int16_t s16, uint16_t u16, char c) {
    unsigned long r = 0;
    r = r * 31 + (s8 >> 1); r = r * 31 + (u8 >> 1); r = r * 31 + (s8 / 2); r = r * 31 + (s8 % 3); r = r * 31 + (u8 / 7);
    r = r * 31 + (s8 < u8); r = r * 31 + (s16 < u16); r = r * 31 + (s8 * s16); r = r * 31 + (u8 * u16);
    r = r * 31 + (int8_t)(s8 + s8); r = r * 31 + (uint8_t)(u8 + u8); r = r * 31 + (int16_t)(s16 * 3); r = r * 31 + (uint16_t)(u16 * 3);
    r = r * 31 + (int)((unsigned)s8 << 4); r = r * 31 + (u8 << 4); r = r * 31 + (int8_t)(u8 << 1); r = r * 31 + ~u8; r = r * 31 + -u16; r = r * 31 + !u8;
    int8_t a = s8; a += u8; r = r * 31 + a; a -= 1; r = r * 31 + a; a *= 3; r = r * 31 + a; a >>= 1; r = r * 31 + a; a = (int8_t)((unsigned)a << 2); r = r * 31 + a; a /= 3; r = r * 31 + a; a %= 5; r = r * 31 + a; a ^= 0x55; r = r * 31 + a; a |= 0x80; r = r * 31 + a; a &= 0xF0; r = r * 31 + a;
    uint16_t b = u16; b += 10; r = r * 31 + b; b <<= 4; r = r * 31 + b; b = (uint16_t)((unsigned)b * b); r = r * 31 + b; b >>= 3; r = r * 31 + b; b = ~b; r = r * 31 + b; b = -b; r = r * 31 + b;
    uint8_t p = u8; r = r * 31 + p++; r = r * 31 + ++p; r = r * 31 + p--; r = r * 31 + --p; p += 6; r = r * 31 + p; r = r * 31 + (p++ == 0); r = r * 31 + p;
    int16_t q = 32767; q++; r = r * 31 + q; q--; r = r * 31 + q;
    uint8_t cs = 1; cs <<= 3; cs <<= 4; r = r * 31 + cs; int sc = 3; sc <<= 4; sc >>= 2; r = r * 31 + sc;
    return (long)r;
}
int eval_order(void) {
    int arr[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    int i = 0; unsigned r = 0;
    arr[i++] += 5; arr[i++] -= 3; arr[i++] *= 2; arr[i] = i; i++;
    r = r * 31 + i + arr[0] * 1000 + arr[1] * 100 + arr[3];
    r = r * 31 + (side(1) && side(0) && side(2));
    r = r * 31 + (side(0) || side(3) || side(4));
    r = r * 31 + (side(1) ? side(5) : side(6));
    r = r * 31 + (side(0) ? side(7) : side(8));
    r = r * 31 + (side(9), side(10));
    int j = 3;
    j = j++ * 0 + 4;
    r = r * 31 + j;
    int k = (i = 2, i + 3);
    r = r * 31 + k + i;
    int *p = arr;
    *p++ = 11; *p++ = 22; *++p = 44; p[-1] = 33;
    r = r * 31 + arr[0] + arr[1] * 2 + arr[2] * 3 + arr[3] * 4 + (int)(p - arr);
    int x = 5; x += x++ * 0; r = r * 31 + (x >= 5);
    int t = 0;
    for (int a = 0, b = 10; a < b; a++, b--) t += a * b;
    r = r * 31 + t;
    int cnt = 0; while (cnt++ < 5) ; r = r * 31 + cnt;
    cnt = 10; while (--cnt) ; r = r * 31 + cnt;
    cnt = 0; do cnt += 3; while (cnt < 10); r = r * 31 + cnt;
    cnt = 0; for (;;) { if (++cnt == 7) break; } r = r * 31 + cnt;
    int sh = 0; { int sh = 5; sh++; r += sh; } r = r * 31 + sh;
    for (int sh = 0; sh < 3; sh++) { int sh2 = sh; r += sh2; }
    return (int)(r & 0x7FFFFFFF);
}
long ptr_cmp(int *a, int *b, char *c) {
    long r = 0;
    r = r * 3 + (a < b); r = r * 3 + (a == b); r = r * 3 + (b - a); r = r * 3 + (a + 2 == b); r = r * 3 + (a != 0); r = r * 3 + (!a); r = r * 3 + (a && b);
    r = r * 3 + ((char *)b - (char *)a); r = r * 3 + (c[0] == 'x'); r = r * 3 + (&a[1] < &a[2]); r = r * 3 + ((unsigned long)b - (unsigned long)a);
    int *n = 0; r = r * 3 + (n == 0) + (n ? 1 : 0) + (a ? 4 : 0);
    return r;
}
long big_consts(void) {
    unsigned long r = 0;
    r ^= 0x7FFFFFFFFFFFFFFFL; r += 0xFFFFFFFF; r ^= 0x123456789ABCDEF0L; r -= 4294967296; r ^= -1; r += 0xFFFF0000FFFF0000UL; r ^= 1UL << 63; r += 1U << 31; r += 1 << 30;
    r += 2147483647 + 1L; r ^= (long)-2147483648; r += 0xFFFFFFFFU + 1L; r ^= 0x8000000000000000UL; r += 077 + 0x7f + 'A' + '\x41' + '\101' + '\0' + '\\' + '\'';
    r += 10L * 1000000000 + 3000000000U + 3000000000; r ^= 18446744073709551615UL; r += 1000000L * 1000000L;
    r += 0xFFFFFFFF + 1; r += 4294967295 + 1; r += 0x7FFFFFFF + 1U;
    r += -1 < 0x80000000; r += (-1 < 2147483648) * 2; r += (-1 < 0xFFFFFFFF) * 4; r += (-1 < 4294967295) * 8; r += (-1 < 0x7FFFFFFF) * 16; r += (-1 < 0x7FFFFFFFFFFFFFFF) * 32; r += (-1 < 0xFFFFFFFFFFFFFFFF) * 64; r += (-1 < 1u) * 128; r += (-1 < 1l) * 256; r += (-1 < 1ul) * 512; r += (-1 < 1LL) * 1024; r += (-1 < 1uLL) * 2048; r += (-1 < 1LU) * 4096;
    return (long)r;
}
long lit_sizes(void) {
    long r = 0;
    r = r * 10 + sizeof(2147483647); r = r * 10 + sizeof(2147483648); r = r * 10 + sizeof(0x7FFFFFFF); r = r * 10 + sizeof(0xFFFFFFFF); r = r * 10 + sizeof(4294967295); r = r * 10 + sizeof(0x1FFFFFFFF);
    r = r * 10 + sizeof(1u); r = r * 10 + sizeof(1l); r = r * 10 + sizeof(1ul); r = r * 10 + sizeof(1ll); r = r * 10 + sizeof(1.0f); r = r * 10 + sizeof(1.0); r = r * 10 + sizeof('a'); r = r * 10 + sizeof(1.f); r = r * 10 + sizeof(1e3); r = r * 10 + sizeof(0x1p3); r = r * 10 + sizeof(0x1p3f); r = r * 10 + sizeof(017777777777); r = r * 10 + sizeof(037777777777);
    return r;
}
int bool_ops(int a, long b, double d, int *p) {
    _Bool b1 = a; _Bool b2 = b; _Bool b3 = d; _Bool b4 = p; _Bool b5 = 256; _Bool b6 = 0.5; _Bool b7 = (a & 0x100);
    b1 += 1; _Bool b8 = b; b8++; 
    return b1 | b2 << 1 | b3 << 2 | b4 << 3 | b5 << 4 | b6 << 5 | b7 << 6 | b8 << 7 | (int)sizeof(_Bool) << 8 | ((_Bool)0x100000000L) << 12 | ((_Bool)(a & 2)) << 13;
}
int g1 = ((uint32_t)0xFFFFFFFFU + 1U == 0U);
unsigned long g2 = (uint64_t)(0xFFFFFFFFU + 1U);
unsigned long g3 = (uint64_t)0xFFFFFFFFU + 1ULL;
int g4 = -1 < 0U;
int g5 = -1L < 0UL;
int g6 = (uint8_t)250 + (uint8_t)10;
int g7 = (1 ? -1 : 0U) > 0;
long g8 = 2147483647 + 1L;
long g9 = -2147483648;
unsigned g10 = -1;
long g11 = 0x80000000;
long g12 = -0x80000000;
long g13 = (int)(1U << 31) >> 31;
unsigned long g14 = 1U << 31 >> 31;
long g15 = -1 >> 1;
unsigned long g16 = -1U >> 1;
long g17 = -7 / 2 * 10 + -7 % 3;
unsigned long g18 = -7 / 2U;
int g19 = sizeof(int) > -1;
double g20 = 1 / 2 + 1.0 / 2 + 7 / 2;
double g21 = -1 / 2U;
float g22 = 16777217;
int g23 = 3.99;
int g24 = -3.99;
unsigned long g25 = (unsigned long)1.8e19;
int g26 = 'A' + '\x41' + '\101';
int g27 = (char)0xff;
int g28 = '\xff';
int g29 = (signed char)0x80;
int g30 = (unsigned char)-1;
int g31 = !5 + !0 * 2 + !0.0 * 4 + (1.5 > 1) * 8 + (0.0 && 1) * 16 + (0.5 || 0) * 32;
short g32 = 70000;
unsigned char g33 = 300;
long g34 = ~0U;
long g35 = ~0;
unsigned long g36 = ~0UL >> 60;
int g37 = (int)(unsigned char)(250 + 10);
long g38 = 0xFFFFFFFF + 1;
long g39 = 4294967295 + 1;
int g_arr[(sizeof(long) == 8) * 4 + 1] = { 1, 2, 3, 4, 5 };
enum { E_NEG = -1, E_BIG = 0x7FFFFFFF, E_NEXT = E_NEG + 3, E_CMP = (E_NEG < 0U) + 10 };
int g40 = E_NEG + E_BIG + E_NEXT * 100 + E_CMP * 1000;
int ga = 1, gb = 2, *gp = &ga, gc[3] = { 7, 8, 9 };
static double sd1 = 1.5, sd2 = -2.5;
char plain_cmp(char c) { return c < 0; }
int plain_ext(char c) { return c; }
int plain_idx(const char *s, int i) { return s[i]; }
int plain_arith(void) { char c = 200; c += 100; return c; }
int plain_shift(char c) { return c >> 1; }
int plain_lit(void) { return '\xff' + '\x80' * 2; }
int plain_str(void) { return "\xff\x80"[0] + "\xff\x80"[1] * 2; }
int plain_cmp_lit(char c) { return (c == '\xff') + (c == 255) * 2 + (c == -1) * 4; }
int schar_ext(signed char c) { return c; }
int uchar_ext(unsigned char c) { return c; }
int plain_sw(char c) { switch (c) { case '\xff': return 1; case 'a': return 2; } return 0; }
unsigned long plain_hash(const char *s) { unsigned long h = 5381; while (*s) h = h * 33 + *s++; return h; }
int plain_loop(void) { char c; int n = 0; for (c = 120; c >= 0 && n < 300; c++) n++; return n; }
int uplus(int x, double d) { return +x + (int)+d + +5 - +(-3); }
long gsum(void) { return g1 + g2 * 2 + g3 * 3 + g4 * 5 + g5 * 7 + g6 * 11 + g7 * 13 + g8 + g9 + g10 + g11 + g12 + g13 + g14 + g15 + g16 + g17 + g18 + g19 + g23 + g24 + g26 + g27 + g28 + g29 + g30 + g31 + g32 + g33 + g34 + g35 + g36 + g37 + g38 + g39 + g40 + g_arr[4] + ga + gb + *gp + gc[2] + (long)(sd1 + sd2); }
double hexf(int w) {
    switch (w) {
        case 0: return 0x1p-1022;
        case 1: return 0x1.8p3;
        case 2: return 0x.8p1;
        case 3: return 0x1p-1074;
        case 4: return 0x1.fffffffffffffp1023;
        case 5: return 0x1.0000000000000800001p0;
        case 6: return 0x1.00000000000008p0;
        case 7: return 0x1.00000000000018p0;
        case 8: return 0X1P+4;
        case 9: return 0x1p3f;
        case 10: return 0x1.000001p0f;
        case 11: return 0x1.000003p0f;
        case 12: return 0x0p0;
        case 13: return 0x1p-1075;
        case 14: return 0x1.8p-1075;
        case 15: return 0x3p-1076;
        case 16: return 0x123456789abcdef01p-40;
        case 17: return 0x1p1024;
        case 18: return 0x0.0000000000001p-1022;
        case 19: return 0xAp0 + 0xfp0 + 0xFp-1;
        case 20: return 0x1.fffffffffffff8p-1023;
        case 21: return 0x1.ffffffffffffep-1023;
        case 22: return 0x1.1p0L;
        case 23: return 1.5L;
    }
    return -1.0;
}
int esc(int w) {
    switch (w) {
        case 0: return '\x41';
        case 1: return '\101';
        case 2: return '\0';
        case 3: return '\\';
        case 4: return '\'';
        case 5: return '\a' + '\b' * 2 + '\f' * 3 + '\v' * 4 + '\r' * 5 + '\t' * 6 + '\n' * 7;
        case 6: return '\033';
        case 7: return '\7';
        case 8: return '\"';
        case 9: return '"';
        case 10: return '\?';
        case 11: return '\x7f';
        case 12: return '\177';
        case 13: return ' ';
    }
    return -1;
}
const char *strs(int w) {
    switch (w) {
        case 0: return "\033[0m";
        case 1: return "\x41\x42" "C";
        case 2: return "a\tb\nc\\d\"e'f";
        case 3: return "\101\102\0hidden";
        case 4: return "caf\xc3\xa9";
        case 5: return "café ünï";
        case 6: return "\1\2\3\a\b\f\v";
        case 7: return "";
        case 8: return "%d\n";
        case 9: return "\x1b\x7f\xff\x80";
    }
    return "?";
}
int str_sizes(void) {
    char a[] = "\x41\101\n";
    char b[] = "café";
    char c[8] = "\033[1m";
    return (int)sizeof(a) * 1000 + (int)sizeof(b) * 100 + (int)sizeof("\xff\0z") * 10 + (c[0] == 27) + (c[4] == 0) * 2 + ((unsigned char)b[3] == 0xc3) * 4;
}
char g_str[] = "g\x01\377é";
int g_str_size(void) { return (int)sizeof(g_str) * 256 + (unsigned char)g_str[2]; }
"##;

const REDTEAM_TRAP3_DRIVER: &str = r##"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
struct Pair { long a; long b; };
long sizeof_noeval(int *out_i, long *out_pdelta); long sizeof_types(void); int promo_mask(void);
long promo_runtime(int si, unsigned ui, long sl, unsigned long ul, uint8_t a8, uint8_t b8, int8_t s8, uint16_t a16, int16_t s16);
long ptr_stride(short *sp, double *dp, struct Pair *pp, char *cp, int *out); long arr_stride(void);
int side(int tag) { printf("side(%d)\n", tag); return tag; }
long int_ops(int a, int b, unsigned ua, unsigned ub, long la, long lb, unsigned long ula, unsigned long ulb);
long narrow_ops(int8_t s8, uint8_t u8, int16_t s16, uint16_t u16, char c);
int eval_order(void); long ptr_cmp(int *a, int *b, char *c); long big_consts(void); long lit_sizes(void); int bool_ops(int a, long b, double d, int *p);
extern int g1,g4,g5,g6,g7,g19,g23,g24,g26,g27,g28,g29,g30,g31,g37,g40; extern unsigned long g2,g3,g14,g16,g18,g25,g36; extern long g8,g9,g11,g12,g13,g15,g17,g34,g35,g38,g39; extern unsigned g10; extern double g20,g21; extern float g22; extern short g32; extern unsigned char g33;
char plain_cmp(char); int plain_ext(char); int plain_idx(const char*, int); int plain_arith(void); int plain_shift(char); int plain_lit(void); int plain_str(void); int plain_cmp_lit(char); int schar_ext(signed char); int uchar_ext(unsigned char); int plain_sw(char); unsigned long plain_hash(const char*); int plain_loop(void); int uplus(int, double); long gsum(void);
double hexf(int); int esc(int); const char *strs(int); int str_sizes(void); int g_str_size(void);

int main(void) {
  {
    int i = -1; long pd = -1;
    long r = sizeof_noeval(&i, &pd);
    printf("sizeof_noeval r=%ld i=%d pdelta=%ld\n", r, i, pd);
    printf("sizeof_types %ld\n", sizeof_types());
    printf("promo_mask %x\n", promo_mask());
    printf("promo_runtime %lx\n", promo_runtime(-1, 0xFFFFFFFFU, -1L, 0UL, 250, 10, -128, 65535, -1));
    printf("promo_runtime2 %lx\n", promo_runtime(-1, 0U, -1L, 0UL, 250, 10, -128, 65535, -1));
    short s[6] = { 100, 200, 300, 400, 500, 600 };
    double d[6] = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    struct Pair p[6] = { {1,2},{3,4},{5,6},{7,8},{9,10},{11,12} };
    char c[6] = "abcdef";
    int out[2] = { 10, 20 };
    long ps = ptr_stride(s, d, p, c, out);
    printf("ptr_stride %ld out=%d,%d s1=%d s2=%d\n", ps, out[0], out[1], s[1], s[2]);
    printf("arr_stride %ld\n", arr_stride());
  }
  {
    int as[] = { -17, 100, -2147483647, 2147483647, 7, -1 };
    int bs[] = { 5, -3, 13, 2, -7, 1 };
    long ls[] = { -9000000000L, 123456789012345L, -1, 0x7FFFFFFFFFFFFFFFL, 77, -0x7FFFFFFFFFFFFFFFL };
    for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++)
        printf("int_ops %d,%d: %lx\n", i, j, int_ops(as[i], bs[j], (unsigned)as[i], (unsigned)bs[j], ls[i], ls[j] ? ls[j] : 1, (unsigned long)ls[i], (unsigned long)ls[j]));
    int8_t s8s[] = { -128, -1, 0, 127, -77, 5 }; uint8_t u8s[] = { 255, 250, 0, 128, 3, 200 };
    for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++)
        printf("narrow %d,%d: %lx\n", i, j, narrow_ops(s8s[i], u8s[j] | 1, (int16_t)(s8s[i] * 250), (uint16_t)(u8s[j] * 257), 'c'));
    printf("eval_order %d\n", eval_order());
    int arr[4] = { 1, 2, 3, 4 };
    printf("ptr_cmp %ld %ld\n", ptr_cmp(arr, arr + 2, "x"), ptr_cmp(arr + 2, arr + 2, "y"));
    printf("big_consts %lx\n", big_consts());
    printf("lit_sizes %ld\n", lit_sizes());
    printf("bool %x %x %x\n", bool_ops(0x100, 0x100000000L, 0.25, arr), bool_ops(0, 0, 0.0, 0), bool_ops(2, 1, -0.0, 0));
  }
  {
    printf("%d %lu %lu %d %d %d %d %ld %ld %u\n", g1, g2, g3, g4, g5, g6, g7, g8, g9, g10);
    printf("%ld %ld %ld %lu %ld %lu %ld %lu %d\n", g11, g12, g13, g14, g15, g16, g17, g18, g19);
    printf("%g %g %g %d %d %lu %d %d %d %d %d %d\n", g20, g21, g22, g23, g24, g25, g26, g27, g28, g29, g30, g31);
    printf("%d %d %ld %ld %lu %d %ld %ld %d\n", g32, g33, g34, g35, g36, g37, g38, g39, g40);
    printf("plain: %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n", plain_cmp((char)200), plain_ext((char)200), plain_idx("\xff\x7f", 0), plain_arith(), plain_shift((char)0x80), plain_lit(), plain_str(), plain_cmp_lit((char)255), schar_ext((signed char)200), uchar_ext(200), plain_sw((char)255), plain_sw('a'), plain_loop(), uplus(4, 2.9));
    printf("hash %lu gsum %ld\n", plain_hash("h\xc3\xa9llo w\xf6rld"), gsum());
  }
  {
    for (int i = 0; i <= 23; i++) { double d = hexf(i); unsigned long u; memcpy(&u, &d, 8); printf("hexf %d: %lx\n", i, u); }
    for (int i = 0; i <= 13; i++) printf("esc %d: %d\n", i, esc(i));
    for (int i = 0; i <= 9; i++) { const char *s = strs(i); printf("str %d: len=%zu", i, strlen(s)); for (size_t k = 0; k <= strlen(s) + (i == 3 ? 6 : 0); k++) printf(" %02x", (unsigned char)s[k]); printf("\n"); }
    printf("sizes %d %d\n", str_sizes(), g_str_size());
  }
    return 0;
}
"##;

#[test]
fn redteam_trap3_sizeof_promotions_literal_typing_and_pointer_strides() {
    if !require_host_tools("redteam_trap3_sizeof_promotions_literal_typing_and_pointer_strides", &["gcc"]) {
        return;
    }
    let out = differential_vs_gcc(
        "rt_trap3",
        REDTEAM_TRAP3_UNIT,
        REDTEAM_TRAP3_DRIVER,
        &[
            // `sizeof(i++)`, `sizeof(*p++)`, ... evaluate NOTHING: i stays 7, p stays at arr[0]
            // (and `sizeof(++*p)` leaves arr[0] == 1, the trailing `+ arr[0]` in r).
            "sizeof_noeval r=48444445 i=7 pdelta=0",
            // short* (2-byte), double* (8-byte), struct Pair* (16-byte) `*p++` / `*++p` / `*p--` / `*--p`.
            "ptr_stride -2741401147710156951 out=18,20 s1=202 s2=298",
            // C99 6.4.4.1: 2147483648 and 4294967295 are `long`, 0xFFFFFFFF is `unsigned int`,
            // hex floats are `double` (`f` suffix -> `float`).
            "lit_sizes 4844884888484488444",
            // 0x1p-1022 == DBL_MIN; escapes '\\x41' / '\\101' == 65.
            "hexf 0: 10000000000000",
            "esc 0: 65",
            "esc 1: 65",
            "esc 6: 27",
        ],
    );

    // promo_mask bits (identical on both targets): -1 < 0U == 0 (bit 0), -1L < 0UL == 0 (bit 1),
    // (uint8_t)250 + (uint8_t)10 == 260 (bit 2), 0xFFFFFFFFU + 1U == 0U (bit 3),
    // (uint64_t)(0xFFFFFFFFU + 1U) == 0 (bit 4), (uint64_t)0xFFFFFFFFU + 1ULL == 0x100000000 (bit 5).
    let mask_line = out
        .lines()
        .find_map(|l| l.strip_prefix("promo_mask "))
        .expect("promo_mask line");
    let mask = u32::from_str_radix(mask_line, 16).unwrap();
    assert_eq!(mask & 0b11, 0, "-1 < 0U / -1L < 0UL must be false");
    assert_eq!(mask & 0b11_1100, 0b11_1100, "integer promotion / wraparound identities");
    // 0x80000000 > 0, -0x80000000 > 0 (unsigned int), 2147483648 > 0 and -2147483648 < 0 (long).
    assert_eq!(mask & (0xF << 13), 0xF << 13, "integer constant typing (C99 6.4.4.1)");
    // Plain `char` is unsigned on AArch64 (AAPCS64): `(char)-1 < 0` is false natively.
    assert_eq!(mask & (1 << 30), 0, "plain char must be unsigned on AArch64");
}

const REDTEAM_TRAP4_UNIT: &str = r##"
#include <stdint.h>
extern int snprintf(char *buf, unsigned long sz, const char *fmt, ...);
extern int host_sum_va(int n, ...);
extern double host_sum_dva(int n, ...);

static int fn_add(int a, int b) { return a + b; }
static int fn_sub(int a, int b) { return a - b; }
static int fn_mul(int a, int b) { return a * b; }
static double fd_add(double a, double b) { return a + b; }
static double fd_mul(double a, double b) { return a * b; }

int fmt_promote(char *buf, unsigned long cap) {
    float f = 2.5f;
    uint8_t b = 250;
    double d = -12.75;
    int8_t sb = -7;
    uint16_t us = 65535;
    int16_t ss = -32768;
    char c = 'Q';
    long l = -5000000000L;
    unsigned long ul = 18446744073709551615UL;
    _Bool flag = 1;
    return snprintf(buf, cap, "%.2f %d %.3f %d %d %d %c %ld %lu %d %s %.1f %u",
                    f, b, d, sb, us, ss, c, l, ul, flag, "str", f * 2.0f, 4000000000U);
}

int fmt_many_fp(char *buf, unsigned long cap, float f) {
    /* > 8 FP varargs: on AArch64 v0..v7 then stack; x86-64 needs AL = number of xmm regs used */
    return snprintf(buf, cap, "%.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %d %d %d %d %d %d %d %d %.1f",
                    f, f + 1.0f, 3.0, 4.0, (double)f + 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 1, 2, 3, 4, 5, 6, 7, 8, 11.5);
}

int call_host_va(void) {
    uint8_t b = 250; int8_t s = -3; short sh = -300; uint16_t us = 60000; char c = 'A';
    return host_sum_va(10, b, s, sh, us, c, 1, 2, 3, 4, 5);
}
double call_host_dva(float f) {
    return host_sum_dva(10, f, 1.5, f * 2.0f, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, (float)8.25);
}

int dispatch_tbl(int k, int x, int y) {
    int (*dispatch[2])(int, int) = { fn_add, fn_sub };
    return dispatch[k](x, y);
}
int dispatch_207(int k) {
    int (*dispatch[2])(int, int) = { fn_add, fn_sub };
    return dispatch[k](20, 7);
}
int (*g_tbl[3])(int, int) = { fn_add, fn_sub, fn_mul };
static int (*s_tbl[3])(int, int) = { fn_mul, fn_add, fn_sub };
int dispatch_global(int k, int x, int y) { return g_tbl[k](x, y) * 1000 + s_tbl[k](x, y); }
int dispatch_deref(int k, int x, int y) {
    int (*dispatch[3])(int, int);
    dispatch[0] = fn_add; dispatch[1] = &fn_sub; dispatch[2] = *fn_mul;
    int (**pp)(int, int) = dispatch;
    return (*dispatch[k])(x, y) + (*pp[k])(x, y) + (**(pp + k))(x, y) + pp[k](x, y);
}
double dispatch_dbl(int k, double x, double y) {
    double (*t[2])(double, double) = { fd_add, fd_mul };
    return t[k](x, y) + t[1 - k](y, x);
}
typedef int (*binop_t)(int, int);
binop_t pick(int k) { return k ? fn_sub : fn_add; }
int call_picked(int k, int x, int y) { return pick(k)(x, y); }
int call_cond(int k, int x, int y) { return (k ? fn_sub : fn_add)(x, y); }
struct Ops { binop_t ops[2]; int bias; };
int call_struct_tbl(int k, int x, int y) {
    struct Ops o; o.ops[0] = fn_mul; o.ops[1] = fn_sub; o.bias = 3;
    struct Ops *po = &o;
    return o.ops[k](x, y) + po->ops[1 - k](x, y) + po->bias;
}
int apply_cb(binop_t cb, int x, int y) { return cb(x, y); }
"##;

const REDTEAM_TRAP4_DRIVER: &str = r##"
#include <stdio.h>
#include <stdint.h>
#include <stdarg.h>
int host_sum_va(int n, ...) { va_list ap; va_start(ap, n); int s = 0; for (int i = 0; i < n; i++) { int v = va_arg(ap, int); printf("va[%d]=%d\n", i, v); s += v; } va_end(ap); return s; }
double host_sum_dva(int n, ...) { va_list ap; va_start(ap, n); double s = 0; for (int i = 0; i < n; i++) { double v = va_arg(ap, double); printf("dva[%d]=%g\n", i, v); s = s * 1.5 + v; } va_end(ap); return s; }
int fmt_promote(char *buf, unsigned long cap); int fmt_many_fp(char *buf, unsigned long cap, float f);
int call_host_va(void); double call_host_dva(float f);
int dispatch_tbl(int k, int x, int y); int dispatch_207(int k); int dispatch_global(int k, int x, int y); int dispatch_deref(int k, int x, int y);
double dispatch_dbl(int k, double x, double y); int call_picked(int,int,int); int call_cond(int,int,int); int call_struct_tbl(int,int,int);
typedef int (*binop_t)(int, int);
int apply_cb(binop_t cb, int x, int y);
extern int (*g_tbl[3])(int, int);
static int host_op(int a, int b) { return a * 100 + b; }
int main(void) {
    char buf[256];
    int n = fmt_promote(buf, sizeof buf); printf("%d [%s]\n", n, buf);
    n = fmt_many_fp(buf, sizeof buf, 1.5f); printf("%d [%s]\n", n, buf);
    printf("host_va %d\n", call_host_va());
    printf("host_dva %.10g\n", call_host_dva(0.75f));
    for (int k = 0; k < 2; k++) printf("k=%d tbl=%d 207=%d dbl=%g picked=%d cond=%d st=%d\n", k, dispatch_tbl(k, 20, 7), dispatch_207(k), dispatch_dbl(k, 3.5, 2.0), call_picked(k, 9, 4), call_cond(k, 9, 4), call_struct_tbl(k, 9, 4));
    for (int k = 0; k < 3; k++) printf("k=%d glob=%d deref=%d viaptr=%d\n", k, dispatch_global(k, 20, 7), dispatch_deref(k, 20, 7), g_tbl[k](6, 3));
    printf("cb %d\n", apply_cb(host_op, 4, 2));
    return 0;
}
"##;

#[test]
fn redteam_trap4_variadic_promotions_and_function_pointer_arrays() {
    if !require_host_tools("redteam_trap4_variadic_promotions_and_function_pointer_arrays", &["gcc"]) {
        return;
    }
    differential_vs_gcc(
        "rt_trap4",
        REDTEAM_TRAP4_UNIT,
        REDTEAM_TRAP4_DRIVER,
        &[
            // float 2.5f -> double, uint8_t 250 -> int, double -12.75, int8_t/uint16_t/int16_t/char/_Bool
            // -> int, plus long / unsigned long / const char* / float expression / unsigned.
            "88 [2.50 250 -12.750 -7 65535 -32768 Q -5000000000 18446744073709551615 1 str 5.0 4000000000]",
            // 11 floating variadic args (v0..v7 + stack on AArch64; %al = 8 + stack on x86-64).
            "61 [1.5 2.5 3.0 4.0 6.5 6.0 7.0 8.0 9.0 10.0 1 2 3 4 5 6 7 8 11.5]",
            "host_va 60027",
            // int (*dispatch[2])(int, int) = { fn_add, fn_sub }; dispatch[k](20, 7)
            "k=0 tbl=27 207=27 dbl=12.5 picked=13 cond=13 st=44",
            "k=1 tbl=13 207=13 dbl=12.5 picked=5 cond=5 st=44",
            // Global + static function-pointer tables (data relocations), called from both sides.
            "k=0 glob=27140 deref=108 viaptr=9",
            "k=1 glob=13027 deref=52 viaptr=3",
            "k=2 glob=140013 deref=560 viaptr=18",
            "cb 402",
        ],
    );
}

const REDTEAM_F64_UNIT: &str = r##"
#include <stdint.h>
int self_cmp(double x) {
    int m = 0;
    m |= (x == x) << 0;
    m |= (x != x) << 1;
    m |= (x <= x) << 2;
    m |= (x >= x) << 3;
    m |= (x < x) << 4;
    m |= (x > x) << 5;
    if (x == x) m |= 64;
    if (x != x) m |= 128;
    if (x <= x) m |= 256;
    if (x >= x) m |= 512;
    m |= (x - x == 0.0) << 10;
    m |= (x * 0.0 == 0.0) << 11;
    m |= (x / x == 1.0) << 12;
    m |= (x + 0.0 == x) << 13;
    m |= (!(x < 0.0) == (x >= 0.0)) << 14;
    return m;
}
double alg_id(double x, int which) {
    switch (which) {
        case 0: return x + 0.0;
        case 1: return x - 0.0;
        case 2: return 0.0 - x;
        case 3: return -x;
        case 4: return x * 1.0;
        case 5: return x * 0.0;
        case 6: return x - x;
        case 7: return x / x;
        case 8: return x / 1.0;
        case 9: return 0.0 * x;
        case 10: return 0.0 + x;
        case 11: return x * -1.0;
        case 12: return -(-x);
        case 13: return x + x - x;
        case 14: return 0.0 / x;
        case 15: return x * 2.0 / 2.0;
        case 16: return -0.0 + x;
        case 17: return x + -0.0;
        case 18: return -0.0;
        case 19: return -(0.0);
        case 20: return 1.0 / x;
    }
    return 99.0;
}
double const_fold(int which) {
    switch (which) {
        case 0: return 0.0 / 0.0;
        case 1: return 1.0 / 0.0;
        case 2: return -1.0 / 0.0;
        case 3: return 1e308 * 10.0;
        case 4: return 0.1 + 0.2;
        case 5: return 1.0 / 3.0;
        case 6: return (double)(1.0f / 3.0f);
        case 7: return (double)0.1f;
        case 8: return 16777216.0f + 1.0f;
        case 9: return (double)(int)3.99;
        case 10: return (double)(int)-3.99;
        case 11: return (double)(unsigned)3000000000.5;
        case 12: return (double)(long)-9e18;
        case 13: return (double)(unsigned long)1.8e19;
        case 14: return 4.9406564584124654e-324;
        case 15: return 1.7976931348623157e308;
        case 16: return 0x1p-1022;
        case 17: return 1e-320 / 3.0;
        case 18: return (double)0xFFFFFFFFFFFFFFFFUL;
        case 19: return (double)0x7FFFFFFFFFFFFFFFL;
        case 20: return (float)1e30;
        case 21: return (double)(float)16777217;
        case 22: return 5 / 2;
        case 23: return 5 / 2.0;
        case 24: return 5.0f / 2;
        case 25: return 1e0 + 1E+2 + 1.e1 + .5 + 5.;
        case 26: return 0x10 + 010 + 10;
        case 27: return (double)(0.0 == -0.0) + (double)(0.0 / 0.0 != 0.0 / 0.0) * 2.0;
        case 28: return 3.0f;
        case 29: return 1.0e10f;
        case 30: return 100000000000000000000.0;
        case 31: return 9007199254740993.0;
        case 32: return 0.30000000000000004;
        case 33: return 123456789012345678;
    }
    return 99.0;
}
double conv_u64_to_d(uint64_t u) { return (double)u; }
double conv_i64_to_d(int64_t i) { return (double)i; }
double conv_u32_to_d(uint32_t u) { return (double)u; }
double conv_i32_to_d(int32_t i) { return (double)i; }
float conv_u64_to_f(uint64_t u) { return (float)u; }
float conv_i64_to_f(int64_t i) { return (float)i; }
float conv_u32_to_f(uint32_t u) { return (float)u; }
uint64_t conv_d_to_u64(double d) { return (uint64_t)d; }
int64_t conv_d_to_i64(double d) { return (int64_t)d; }
uint32_t conv_d_to_u32(double d) { return (uint32_t)d; }
int32_t conv_d_to_i32(double d) { return (int32_t)d; }
uint64_t conv_f_to_u64(float f) { return (uint64_t)f; }
int conv_f_to_i32(float f) { return (int)f; }
uint8_t conv_d_to_u8(double d) { return (uint8_t)d; }
int16_t conv_d_to_i16(double d) { return (int16_t)d; }
double conv_u8_to_d(uint8_t b) { return b; }
double conv_i8_to_d(int8_t b) { return b; }
double conv_i16_to_d(int16_t b) { return b * 1.5; }
float f32_arith(float a, float b) { return a * b + a / b - b; }
float f32_round(float a) { return a + 1.0f; }
double f32_mixed(float a, double b) { return a * b + a; }
float f32_from_d(double d) { return (float)d; }
double f32_chain(float a, float b, float c) { float t = a * b; float u = t + c; return u; }
int f32_cmp_i(float a, int i) { return (a < i) | (a == i) << 1 | (i > a) << 2; }
int d_cmp_l(double a, long l) { return (a < l) | (a == l) << 1 | (l >= a) << 2; }
int f32_d_cmp(float a, double d) { return (a < d) | (a == d) << 1 | (a > d) << 2; }
double mix_arith(int i, long l, unsigned u, float f, double d) { return i / 2 + l / 2 + u / 2 + f / 2 + d / 2 + i * f + l * d + u * d; }
double incdec_d(double d) { double x = d; x++; ++x; double y = x--; --x; x += 0.5; x *= 3; x /= 2; x -= 1; return x * 1000.0 + y; }
float incdec_f(float f) { float x = f; x++; x += 1; x *= 2; x /= 4; x -= 0.25f; return x; }
int d_logic(double a, double b) { return (a && b) | (a || b) << 1 | (!a) << 2 | (a ? 1 : 0) << 3 | ((a > 0.0 ? a : b) > 1.0) << 4; }
double d_ternary(int c, double a, int b) { return c ? a : b; }
double d_ternary2(int c, float a, long b) { return (c ? a : b) / 2; }
double neg_zero_ops(double x) { double z = -x; return 1.0 / z; }
double dabs(double x) { return x < 0.0 ? -x : x; }
double dmin(double a, double b) { return a < b ? a : b; }
double dmax(double a, double b) { return a > b ? a : b; }
int d_int_trunc_cmp(double d) { int i = d; return i == d; }
long d_compound_int(long l, double d) { l += d; l *= 1.5; int i = 7; i /= 2.0; i -= 0.5; return l * 10 + i; }
uint8_t d_compound_u8(uint8_t u, double d) { u *= d; return u; }
"##;

const REDTEAM_F64_DRIVER: &str = r##"
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
int self_cmp(double); double alg_id(double, int); double const_fold(int);
double conv_u64_to_d(uint64_t u); double conv_i64_to_d(int64_t i); double conv_u32_to_d(uint32_t u); double conv_i32_to_d(int32_t i);
float conv_u64_to_f(uint64_t u); float conv_i64_to_f(int64_t i); float conv_u32_to_f(uint32_t u);
uint64_t conv_d_to_u64(double d); int64_t conv_d_to_i64(double d); uint32_t conv_d_to_u32(double d); int32_t conv_d_to_i32(double d);
uint64_t conv_f_to_u64(float f); int conv_f_to_i32(float f); uint8_t conv_d_to_u8(double d); int16_t conv_d_to_i16(double d);
double conv_u8_to_d(uint8_t b); double conv_i8_to_d(int8_t b); double conv_i16_to_d(int16_t b);
float f32_arith(float a, float b); float f32_round(float a); double f32_mixed(float a, double b); float f32_from_d(double d); double f32_chain(float a, float b, float c);
int f32_cmp_i(float a, int i); int d_cmp_l(double a, long l); int f32_d_cmp(float a, double d);
double mix_arith(int i, long l, unsigned u, float f, double d); double incdec_d(double d); float incdec_f(float f); int d_logic(double a, double b);
double d_ternary(int c, double a, int b); double d_ternary2(int c, float a, long b); double neg_zero_ops(double x); double dabs(double); double dmin(double,double); double dmax(double,double);
int d_int_trunc_cmp(double d); long d_compound_int(long l, double d); uint8_t d_compound_u8(uint8_t u, double d);
static unsigned long bits(double d) { unsigned long u; memcpy(&u, &d, 8); if (d != d) return 0x7ff8000000000000UL; return u; }
static unsigned fbits(float d) { unsigned u; memcpy(&u, &d, 4); if (d != d) return 0x7fc00000U; return u; }
int main(void) {
    volatile double z = 0.0;
    double vals[] = { z / z, 0.0, -0.0, 1.0, -1.0, INFINITY, -INFINITY, 1e300, 5e-324, 2.5 };
    for (int i = 0; i < 10; i++) {
        printf("self %d: %x |", i, self_cmp(vals[i]));
        for (int w = 0; w <= 20; w++) printf(" %lx", bits(alg_id(vals[i], w)));
        printf("\n  abs=%lx negz=%lx logic=%x,%x itc=%d", bits(dabs(vals[i])), bits(neg_zero_ops(vals[i])), d_logic(vals[i], 0.0), d_logic(0.0, vals[i]), i >= 5 && i < 8 ? 0 : (i == 0 ? 0 : d_int_trunc_cmp(vals[i])));
        for (int j = 0; j < 10; j++) printf(" %lx/%lx", bits(dmin(vals[i], vals[j])), bits(dmax(vals[i], vals[j])));
        printf("\n");
    }
    for (int w = 0; w <= 33; w++) printf("fold %d: %lx\n", w, bits(const_fold(w)));
    uint64_t us[] = { 0, 1, 0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL, 0x8000000000000001ULL, 0xFFFFFFFFFFFFF800ULL, 0xFFFFFFFFFFFFFBFFULL, 0x20000000000001ULL, 0x8000000000000401ULL, 0x8000000000000400ULL, 0x8000000000000C00ULL, 4294967295ULL, 0x80000000ULL, 0x1000001ULL, 0xFFFFFF8000000001ULL, 0x8000008000000000ULL, 0x8000018000000000ULL };
    for (int i = 0; i < 18; i++) {
        uint64_t u = us[i];
        printf("conv %lx: %lx %lx %lx %lx %x %x %x\n", u, bits(conv_u64_to_d(u)), bits(conv_i64_to_d((int64_t)u)), bits(conv_u32_to_d((uint32_t)u)), bits(conv_i32_to_d((int32_t)u)), fbits(conv_u64_to_f(u)), fbits(conv_i64_to_f((int64_t)u)), fbits(conv_u32_to_f((uint32_t)u)));
    }
    double ds[] = { 0.0, 0.99, -0.99, 1.5, -1.5, 2147483647.0, 2147483648.0, 4294967295.0, 4294967295.9, 9223372036854775807.0, 9223372036854774784.0, 1.8446744073709550e19, 1e19, 9.3e18, 255.9, 200.5, -32768.9, 123456789.987 };
    for (int i = 0; i < 18; i++) {
        double d = ds[i];
        int in_i64 = d < 9.2e18 && d > -9.2e18, in_i32 = d < 2147483648.0 && d > -2147483649.0, in_u32 = d < 4294967296.0 && d > -1.0, in_u64 = d > -1.0 && d < 1.8446744073709552e19;
        printf("dconv %g: %lu %ld %u %d %lu %d %u %d\n", d, in_u64 ? conv_d_to_u64(d) : 0, in_i64 ? conv_d_to_i64(d) : 0, in_u32 ? conv_d_to_u32(d) : 0, in_i32 ? conv_d_to_i32(d) : 0,
            (in_u64 && (float)d < 1.8446742e19f) ? conv_f_to_u64((float)d) : 0, (d < 2e9 && d > -2e9) ? conv_f_to_i32((float)d) : 0, (d > -1.0 && d < 256.0) ? conv_d_to_u8(d) : 0, (d > -32769.0 && d < 32768.0) ? conv_d_to_i16(d) : 0);
    }
    printf("narrow %g %g %g\n", conv_u8_to_d(250), conv_i8_to_d(-6), conv_i16_to_d(-3));
    float fs[] = { 0.1f, 16777216.0f, 1e-30f, 3.0f, -7.25f, 1e20f };
    for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++)
        printf("f32 %d,%d: %x %x %lx %lx %x %x %x %x\n", i, j, fbits(f32_arith(fs[i], fs[j])), fbits(f32_round(fs[i])), bits(f32_mixed(fs[i], fs[j])), bits(f32_chain(fs[i], fs[j], fs[(i + j) % 6])), fbits(f32_from_d((double)fs[i] * fs[j])), f32_cmp_i(fs[i], j * 3), d_cmp_l(fs[i], 16777216L * j), f32_d_cmp(fs[i], (double)fs[j] + (j == 0 ? 1e-12 : 0.0)));
    printf("mix %.17g\n", mix_arith(-7, -9000000000L, 4000000001U, 2.5f, 1e-3));
    printf("incdec %.17g %.9g\n", incdec_d(1.25), incdec_f(1.25f));
    printf("tern %g %g %g %g\n", d_ternary(1, 2.5, 7), d_ternary(0, 2.5, 7), d_ternary2(1, 3.0f, 7), d_ternary2(0, 3.0f, 7));
    printf("compound %ld %u %u\n", d_compound_int(10, 2.75), d_compound_u8(100, 1.5), d_compound_u8(7, 0.5));
    return 0;
}
"##;

#[test]
fn redteam_f64_ieee_identities_constant_folding_and_int_conversions() {
    if !require_host_tools("redteam_f64_ieee_identities_constant_folding_and_int_conversions", &["gcc"]) {
        return;
    }
    differential_vs_gcc(
        "rt_f64",
        REDTEAM_F64_UNIT,
        REDTEAM_F64_DRIVER,
        &[
            // (double)UINT64_MAX == 2^64, (double)(int64_t)-1 == -1.0, (float) variants.
            "conv ffffffffffffffff: 43f0000000000000 bff0000000000000 41efffffffe00000 bff0000000000000 5f800000 bf800000 4f800000",
            // (uint64_t)1e19 must NOT saturate at 2^63 (x86-64 `cvttsd2si` is signed-only).
            "dconv 1e+19: 10000000000000000000 0 0 0 9999999980506447872 0 0 0",
            "dconv 1.84467e+19: 18446744073709549568 0 0 0 0 0 0 0",
        ],
    );

    // x86-64 structural guard for `(uint64_t)double`: the >= 2^63 range needs a second conversion of
    // `x - 2^63` whose sign bit is flipped back (`btc $63`), keyed by the constant -2^63.
    let src = "unsigned long conv(double d) { return (unsigned long)d; }\n";
    let obj = compile_to_target(&[("conv.c", src)], TargetArch::X86_64, &SequentialBackend).unwrap();
    assert!(
        contains_bytes(&obj, &0xC3E0_0000_0000_0000_u64.to_le_bytes()),
        "x86-64 (uint64_t)double is missing the -2^63 bias constant"
    );
    assert!(
        contains_bytes(&obj, &[0x0F, 0xBA, 0xFA, 0x3F]),
        "x86-64 (uint64_t)double is missing `btc $63`"
    );
}

const REDTEAM_PIC_UNIT: &str = r##"
#include <stdint.h>
int g_pic_counter = 10;
extern int g_host_val;
extern int host_cb(int v);
long g_pic_arr[4] = { 100, 200, 300, 400 };
double g_pic_dbl = 1.5;
static int s_hidden = 3;
int g_bss_zero;
const char *g_msg = "pic-msg";
static int helper(int x) { return x * 2 + s_hidden; }
int exported_helper(int x) { return helper(x) + 1; }

int pic_bump(int delta) {
    g_pic_counter += delta;
    g_host_val += g_pic_counter;
    s_hidden++;
    g_bss_zero += 2;
    return g_pic_counter + g_host_val;
}
int pic_read(void) { return g_pic_counter * 1000 + s_hidden * 10 + g_bss_zero; }
long pic_arr(int i) { g_pic_arr[i] += 1; return g_pic_arr[i] + g_pic_arr[(i + 1) & 3]; }
double pic_dbl(double x) { g_pic_dbl *= x; return g_pic_dbl + 0.25; }
int *pic_addr(void) { return &g_pic_counter; }
int *pic_host_addr(void) { return &g_host_val; }
int pic_call(int v) { return host_cb(exported_helper(v)) + helper(v); }
char pic_msg(int i) { return g_msg[i]; }
const char *pic_str(void) { return "literal"; }
typedef int (*unop_t)(int);
unop_t pic_fnptr(void) { return exported_helper; }
static int op_neg(int x) { return -x; }
int (*g_ops[3])(int) = { exported_helper, op_neg, exported_helper };
static const char *s_names[] = { "zero", "one", "two" "-joined" };
int *g_ptr_to_counter = &g_pic_counter;
int *g_ptr_to_host = &g_host_val;
long *g_arr_tail = &g_pic_arr[0] + 3;
const char *const g_cc = "const-const";
const int *g_null_const_ptr;
const char *g_reassign = 0;
int pic_tbl(int k, int v) { return g_ops[k](v) + s_names[k][0] + s_names[2][5]; }
int pic_indirect(void) { *g_ptr_to_counter += 7; *g_ptr_to_host += 3; g_null_const_ptr = g_ptr_to_host; g_reassign = g_cc + 6; return *g_ptr_to_counter + *g_null_const_ptr + g_reassign[0] + (int)*g_arr_tail; }
"##;

const REDTEAM_PIC_DRIVER: &str = r##"
#include <stdio.h>
#include <string.h>
int g_host_val = 5;
int host_cb(int v) { return v + 1000; }
extern int g_pic_counter;
int pic_bump(int); int pic_read(void); long pic_arr(int); double pic_dbl(double); int *pic_addr(void); int *pic_host_addr(void); int pic_call(int); char pic_msg(int); const char *pic_str(void);
int exported_helper(int);
typedef int (*unop_t)(int);
unop_t pic_fnptr(void);
int main(void) {
    printf("bump %d\n", pic_bump(5));
    printf("ctr %d host %d read %d\n", g_pic_counter, g_host_val, pic_read());
    g_pic_counter = 100; g_host_val = 1;
    { int b1 = pic_bump(-1); printf("bump %d read %d\n", b1, pic_read()); }
    { long a1 = pic_arr(1); long a3 = pic_arr(3); printf("arr %ld %ld\n", a1, a3); }
    { double d1 = pic_dbl(2.0); double d2 = pic_dbl(3.0); printf("dbl %g %g\n", d1, d2); }
    printf("addr %d %d\n", pic_addr() == &g_pic_counter, pic_host_addr() == &g_host_val);
    { int c7 = pic_call(7); printf("call %d msg %c%c str %s fp %d\n", c7, pic_msg(0), pic_msg(4), pic_str(), pic_fnptr() == exported_helper); }
    return 0;
}
int pic_tbl(int, int); int pic_indirect(void);
extern int (*g_ops[3])(int);
__attribute__((constructor)) static void more(void) {
    for (int k = 0; k < 3; k++) { int t = pic_tbl(k, 5); printf("tbl %d: %d %d\n", k, t, g_ops[k](9)); }
    printf("indirect %d\n", pic_indirect());
}
"##;

/// Build `lib<stem>.so` from `obj` with `-Wl,-z,text` (any text relocation is a link ERROR), link the
/// driver against it and run it, returning stdout.
fn link_and_run_shared(cc: &str, runner: Option<&str>, dir: &Path, obj_or_src: &Path, stem: &str, drv: &Path) -> String {
    let so = dir.join(format!("lib{stem}.so"));
    run_checked(
        Command::new(cc)
            .args(["-shared", "-fPIC", "-O2", "-w", "-Wl,-z,text"])
            .arg(obj_or_src)
            .arg("-o")
            .arg(&so),
        &format!("{cc} -shared -Wl,-z,text ({stem})"),
    );
    let dynamic = run_checked(Command::new("readelf").arg("-d").arg(&so), "readelf -d");
    let dynamic = stdout_of(&dynamic);
    assert!(
        !dynamic.contains("TEXTREL"),
        "lib{stem}.so has DT_TEXTREL / DF_TEXTREL:\n{dynamic}"
    );
    let exe = dir.join(format!("run_{stem}"));
    run_checked(
        Command::new(cc)
            .args(["-O2", "-w"])
            .arg(drv)
            .arg(format!("-L{}", dir.display()))
            .arg(format!("-l{stem}"))
            .arg("-Wl,-rpath,$ORIGIN")
            .arg("-o")
            .arg(&exe),
        &format!("{cc} link against lib{stem}.so"),
    );
    let mut cmd = match runner {
        Some(r) => {
            let mut c = Command::new(r);
            c.arg(&exe);
            c
        }
        None => Command::new(&exe),
    };
    stdout_of(&run_checked(&mut cmd, &format!("run_{stem}")))
}

#[test]
fn redteam_trap4_fpic_shared_library_globals_data_relocs_zero_textrel() {
    let dir = scratch_dir("rt_pic");
    let unit_path = dir.join("unit.c");
    let drv_path = dir.join("drv.c");
    fs::write(&unit_path, REDTEAM_PIC_UNIT).unwrap();
    fs::write(&drv_path, REDTEAM_PIC_DRIVER).unwrap();
    let backend = ParallelCpuBackend::with_threads(4);
    let pic = EmitOptions {
        freestanding: false,
        pic: true,
        gpu_arch: "sm_90".to_string(),
    };
    let expect = [
        // int g_pic_counter = 10; extern int g_host_val (= 5): pic_bump(5) -> 15 + 20.
        // (the constructor ran `*g_ptr_to_counter += 7; *g_ptr_to_host += 3` first: 17 / 8.)
        "tbl 0: 247 22",
        "tbl 1: 217 -9",
        "tbl 2: 241 22",
        "indirect 524",
        "bump 52",
        "ctr 22 host 30 read 22042",
        "bump 199 read 99054",
        "addr 1 1",
        "call 1039 msg pm str literal fp 1",
    ];

    // --- Native ARM64 ---
    let pipeline = gpucc_ir::compile_pipeline_for_target(
        &[("unit.c", REDTEAM_PIC_UNIT)],
        TargetArch::AArch64,
        &backend,
    )
    .unwrap();
    let arm_o = emit_target_artifact_with_backend(&pipeline, TargetArch::AArch64, &pic, &backend).unwrap();
    let arm_obj = dir.join("unit.pic.o");
    fs::write(&arm_obj, &arm_o).unwrap();
    if !require_host_tools("redteam_trap4_fpic_shared_library_globals_data_relocs_zero_textrel", &["readelf", "gcc"]) {
        return;
    }
    let relocs = stdout_of(&run_checked(Command::new("readelf").arg("-rW").arg(&arm_obj), "readelf -r"));
    for needle in ["R_AARCH64_ADR_GOT_PAGE", "R_AARCH64_LD64_GOT_LO12_NC", "R_AARCH64_ABS64"] {
        assert!(relocs.contains(needle), "missing {needle} in -fPIC object:\n{relocs}");
    }
    assert!(relocs.contains(".rela.data"), "pointer-initialized globals need `.rela.data`");
    let gp_out = link_and_run_shared("gcc", None, &dir, &arm_obj, "rtpic_gp", &drv_path);
    let ref_out = link_and_run_shared("gcc", None, &dir, &unit_path, "rtpic_ref", &drv_path);
    assert_same_output("rt_pic [aarch64]", &ref_out, &gp_out);
    for line in expect {
        assert!(gp_out.lines().any(|l| l == line), "rt_pic: missing `{line}` in:\n{gp_out}");
    }

    // --- x86-64 ---
    let x86_pipeline = gpucc_ir::compile_pipeline_for_target(
        &[("unit.c", REDTEAM_PIC_UNIT)],
        TargetArch::X86_64,
        &backend,
    )
    .unwrap();
    let x86_o =
        emit_target_artifact_with_backend(&x86_pipeline, TargetArch::X86_64, &pic, &backend).unwrap();
    let x86_obj = dir.join("unit.xpic.o");
    fs::write(&x86_obj, &x86_o).unwrap();
    let xrelocs = stdout_of(&run_checked(Command::new("readelf").arg("-rW").arg(&x86_obj), "readelf -r"));
    for needle in ["R_X86_64_GOTPCREL", "R_X86_64_PLT32", "R_X86_64_64"] {
        assert!(xrelocs.contains(needle), "missing {needle} in x86-64 -fPIC object:\n{xrelocs}");
    }
    // No absolute 32-bit relocation may reference data from `.text` in PIC mode.
    assert!(!xrelocs.contains("R_X86_64_32 "), "absolute R_X86_64_32 in -fPIC object:\n{xrelocs}");
    assert!(!xrelocs.contains("R_X86_64_32S"), "absolute R_X86_64_32S in -fPIC object:\n{xrelocs}");
    if let Some(tc) = x86_live_toolchain() {
        let xgp = link_and_run_shared(&tc.cc, Some(&tc.qemu), &dir, &x86_obj, "rtpic_xgp", &drv_path);
        let xref = link_and_run_shared(&tc.cc, Some(&tc.qemu), &dir, &unit_path, "rtpic_xref", &drv_path);
        assert_same_output("rt_pic [x86_64/qemu]", &xref, &xgp);
        for line in expect {
            assert!(xgp.lines().any(|l| l == line), "rt_pic x86: missing `{line}` in:\n{xgp}");
        }
    } else {
        eprintln!("[rt_pic] no x86-64 cross gcc + qemu-x86_64 on $PATH: skipping live x86-64 execution");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn redteam_frontend_literal_typing_hex_floats_and_plain_char_abi() {
    use gpucc_ir::expr_ansv::{parse_hex_float, parse_int_literal, string_literal_bytes};

    // C99 6.4.4.1 (LP64): (text, is_unsigned, is_long)
    for (text, want_unsigned, want_long) in [
        ("2147483647", false, false),
        ("2147483648", false, true),
        ("4294967295", false, true),
        ("0x7FFFFFFF", false, false),
        ("0x80000000", true, false),
        ("0xFFFFFFFF", true, false),
        ("0x100000000", false, true),
        ("0x7FFFFFFFFFFFFFFF", false, true),
        ("0xFFFFFFFFFFFFFFFF", true, true),
        ("037777777777", true, false),
        ("1u", true, false),
        ("4294967296u", true, true),
        ("1l", false, true),
        ("1ul", true, true),
        ("1LLU", true, true),
        ("0x8000000000000000L", true, true),
    ] {
        let lit = parse_int_literal(text).unwrap();
        assert_eq!(
            (lit.is_unsigned, lit.is_long),
            (want_unsigned, want_long),
            "wrong C type for integer constant `{text}`"
        );
    }

    // C99 6.4.4.2 hexadecimal floating constants, including correct rounding at 53 bits and in the
    // subnormal range.
    for (text, want) in [
        ("0x1p-1022", f64::MIN_POSITIVE),
        ("0x1.8p3", 12.0),
        ("0x.8p1", 1.0),
        ("0x1p-1074", f64::from_bits(1)),
        ("0x1.fffffffffffffp1023", f64::MAX),
        ("0x1.00000000000008p0", 1.0),                        // tie -> even (down)
        ("0x1.00000000000018p0", 1.0 + 2.0 * f64::EPSILON),   // tie -> even (up)
        ("0x1.0000000000000800001p0", 1.0 + f64::EPSILON),    // sticky bit breaks the tie
        ("0x1p-1075", 0.0),                                   // tie below the smallest subnormal
        ("0x1.8p-1075", f64::from_bits(1)),
        ("0x1p1024", f64::INFINITY),
        ("0x0p0", 0.0),
    ] {
        let got = parse_hex_float(text).unwrap();
        assert_eq!(got.to_bits(), want.to_bits(), "hex float `{text}` parsed as {got:e}");
    }

    // String literals keep arbitrary bytes (no UTF-8 re-encoding of `\xff`).
    assert_eq!(string_literal_bytes("A\u{ff}\u{0}z"), vec![0x41, 0xFF, 0x00, 0x7A]);

    // Plain `char` signedness is a target ABI property: unsigned on AArch64, signed on x86-64.
    assert!(TargetArch::AArch64.plain_char_is_unsigned());
    assert!(!TargetArch::X86_64.plain_char_is_unsigned());
    let src = "int ext(char c) { return c; }";
    let seq = SequentialBackend;
    let arm = gpucc_ir::compile_pipeline_for_target(&[("c.c", src)], TargetArch::AArch64, &seq).unwrap();
    let x86 = gpucc_ir::compile_pipeline_for_target(&[("c.c", src)], TargetArch::X86_64, &seq).unwrap();
    assert!(arm.hir.types.char_is_unsigned);
    assert!(!x86.hir.types.char_is_unsigned);
    let param_ty = |p: &gpucc_ir::CompiledPipeline| {
        let f = &p.hir.funcs[0];
        f.symbols[f.params[0].0 as usize].ty
    };
    assert_eq!(param_ty(&arm), gpucc_ir::hir::HirTypeTable::U8);
    assert_eq!(param_ty(&x86), gpucc_ir::hir::HirTypeTable::I8);

    // Global initializers: the VALUE of another object is not a constant expression (it used to be
    // silently emitted as that object's ADDRESS).
    let err = compile_to_target(
        &[("g.c", "long g1 = 5; long g2 = g1;")],
        TargetArch::AArch64,
        &seq,
    )
    .unwrap_err();
    assert!(err.contains("not a constant expression"), "unexpected error: {err}");
}

#[test]
fn redteam_trap4_tests_never_hardcode_absolute_tool_paths() {
    // A pure Nix `checkPhase` has no `/usr/bin`: every external tool (`gcc`, `readelf`, `objdump`)
    // must be resolved through `$PATH`. Build the needle at runtime so this file stays clean.
    let needle = ["/usr", "/bin/"].concat();
    let local_needle = ["/usr", "/local/"].concat();
    let tests_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut checked = 0;
    for entry in fs::read_dir(&tests_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap();
        for (n, line) in text.lines().enumerate() {
            assert!(
                !line.contains(&needle) && !line.contains(&local_needle),
                "{}:{}: hardcoded absolute tool path (use `$PATH` lookup): {line}",
                path.display(),
                n + 1
            );
        }
        checked += 1;
    }
    assert!(checked >= 4, "expected to scan the gpucc-ir integration tests, found {checked}");
}

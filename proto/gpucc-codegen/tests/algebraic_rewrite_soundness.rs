#![forbid(unsafe_code)]

use gpucc_codegen::isa::{AARCH64_ISA, NVPTX_ISA, RISCV64_ISA, X86_64_ISA};
use gpucc_codegen::rewrite::{
    AddrMode, IntWidth, RewriteInst, RewriteOp, combine_addr_mode, eval_addr_mode, eval_program,
    rewrite_function,
};
use rustc_hash::FxHashMap;

const BOUNDARY_VALUES: &[u64] = &[
    0,
    1,
    2,
    3,
    7,
    8,
    15,
    16,
    31,
    32,
    63,
    64,
    255,
    256,
    4095,
    4096,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFE,
    0xFFFF_FFFF,
    (-1i64) as u64,
    (-2i64) as u64,
    i64::MIN as u64,
    (i64::MIN + 1) as u64,
    (i64::MAX - 1) as u64,
    i64::MAX as u64,
    u64::MAX - 1,
    u64::MAX,
    0x0123_4567_89AB_CDEF,
    0xFEDC_BA98_7654_3210,
    0x5555_5555_5555_5555,
    0xAAAA_AAAA_AAAA_AAAA,
];

fn assert_rewrite_sound(
    insts: &[RewriteInst],
    num_vregs: usize,
    output_vreg: u32,
    inputs: &[(u32, &[u64])],
) {
    let rewritten = rewrite_function(insts, num_vregs, None);

    match inputs {
        [(v0, vals0)] => {
            for &x in *vals0 {
                let mut mem_before = FxHashMap::default();
                let mut mem_after = FxHashMap::default();
                let reg_before = eval_program(insts, &[(*v0, x)], &mut mem_before);
                let reg_after = eval_program(&rewritten.insts, &[(*v0, x)], &mut mem_after);
                assert_eq!(
                    reg_before[output_vreg as usize],
                    reg_after[output_vreg as usize],
                    "soundness mismatch at x={x:#x}\nbefore={insts:?}\nafter={:?}",
                    rewritten.insts
                );
                assert_eq!(mem_before, mem_after);
                verify_known_bits(&rewritten.insts, &rewritten.known_bits, &reg_after);
            }
        }
        [(v0, vals0), (v1, vals1)] => {
            for &x in *vals0 {
                for &y in *vals1 {
                    let mut mem_before = FxHashMap::default();
                    let mut mem_after = FxHashMap::default();
                    let reg_before = eval_program(insts, &[(*v0, x), (*v1, y)], &mut mem_before);
                    let reg_after =
                        eval_program(&rewritten.insts, &[(*v0, x), (*v1, y)], &mut mem_after);
                    assert_eq!(
                        reg_before[output_vreg as usize],
                        reg_after[output_vreg as usize],
                        "soundness mismatch at x={x:#x}, y={y:#x}\nbefore={insts:?}\nafter={:?}",
                        rewritten.insts
                    );
                    assert_eq!(mem_before, mem_after);
                    verify_known_bits(&rewritten.insts, &rewritten.known_bits, &reg_after);
                }
            }
        }
        _ => panic!("unsupported arity"),
    }
}

fn verify_known_bits(insts: &[RewriteInst], kbs: &[gpucc_codegen::rewrite::KnownBits], regs: &[u64]) {
    for inst in insts {
        let Some(dst) = inst.dst else { continue };
        let idx = dst as usize;
        if idx < kbs.len() && idx < regs.len() {
            let kb = kbs[idx];
            assert_eq!(
                kb.known_zeros & kb.known_ones,
                0,
                "contradictory KnownBits on v{dst}: {kb:?}"
            );
            let actual = regs[idx] & inst.width.mask();
            assert_eq!(
                actual & (kb.known_zeros & inst.width.mask()),
                0,
                "KnownBits known_zeros violated on v{dst}: actual={actual:#x}, kb={kb:?}"
            );
            assert_eq!(
                actual & kb.known_ones,
                kb.known_ones,
                "KnownBits known_ones violated on v{dst}: actual={actual:#x}, kb={kb:?}"
            );
        }
    }
}

#[test]
fn ring_and_boolean_identities_exhaustive_64bit_and_32bit() {
    for width in [IntWidth::I64, IntWidth::I32] {
        let all_ones = width.trunc_const(-1);

        let identity_cases: &[(fn(u32, u32) -> RewriteOp, i64, bool)] = &[
            (|x, c| RewriteOp::Add(x, c), 0i64, false),
            (|x, c| RewriteOp::Add(c, x), 0i64, false),
            (|x, c| RewriteOp::Sub(x, c), 0i64, false),
            (|x, _c| RewriteOp::Sub(x, x), 0i64, true),
            (|x, c| RewriteOp::Mul(x, c), 0i64, true),
            (|x, c| RewriteOp::Mul(c, x), 0i64, true),
            (|x, c| RewriteOp::Mul(x, c), 1i64, false),
            (|x, c| RewriteOp::Mul(c, x), 1i64, false),
            (|x, c| RewriteOp::And(x, c), 0i64, true),
            (|x, c| RewriteOp::And(c, x), 0i64, true),
            (|x, c| RewriteOp::And(x, c), all_ones, false),
            (|x, c| RewriteOp::And(c, x), all_ones, false),
            (|x, _c| RewriteOp::And(x, x), 0i64, false),
            (|x, c| RewriteOp::Or(x, c), 0i64, false),
            (|x, c| RewriteOp::Or(c, x), 0i64, false),
            (|x, _c| RewriteOp::Or(x, x), 0i64, false),
            (|x, c| RewriteOp::Xor(x, c), 0i64, false),
            (|x, c| RewriteOp::Xor(c, x), 0i64, false),
            (|x, _c| RewriteOp::Xor(x, x), 0i64, true),
            (|x, c| RewriteOp::Shl(x, c), 0i64, false),
            (|x, c| RewriteOp::LShr(x, c), 0i64, false),
            (|x, c| RewriteOp::AShr(x, c), 0i64, false),
        ];

        for &(op_fn, c_val, expect_zero) in identity_cases {
            let prog = vec![
                RewriteInst::def(1, width, RewriteOp::ConstInt(c_val)),
                RewriteInst::def(2, width, op_fn(0, 1)),
            ];
            assert_rewrite_sound(&prog, 3, 2, &[(0, BOUNDARY_VALUES)]);
            let res = rewrite_function(&prog, 3, None);
            let last = res.insts.last().unwrap().op;
            if expect_zero {
                assert_eq!(last, RewriteOp::ConstInt(0));
            } else {
                assert_eq!(last, RewriteOp::Copy(0));
            }
        }

        // Two-variable group cancellations: `(x + y) - y -> x`, `(y + x) - y -> x`,
        // `(x - y) + y -> x`, `(x ^ y) ^ y -> x`.
        let cancel_progs = [
            vec![
                RewriteInst::def(2, width, RewriteOp::Add(0, 1)),
                RewriteInst::def(3, width, RewriteOp::Sub(2, 1)),
            ],
            vec![
                RewriteInst::def(2, width, RewriteOp::Add(1, 0)),
                RewriteInst::def(3, width, RewriteOp::Sub(2, 1)),
            ],
            vec![
                RewriteInst::def(2, width, RewriteOp::Sub(0, 1)),
                RewriteInst::def(3, width, RewriteOp::Add(2, 1)),
            ],
            vec![
                RewriteInst::def(2, width, RewriteOp::Xor(0, 1)),
                RewriteInst::def(3, width, RewriteOp::Xor(2, 1)),
            ],
        ];
        for prog in &cancel_progs {
            assert_rewrite_sound(prog, 4, 3, &[(0, BOUNDARY_VALUES), (1, BOUNDARY_VALUES)]);
            let res = rewrite_function(prog, 4, None);
            assert_eq!(res.insts.last().unwrap().op, RewriteOp::Copy(0));
        }
    }
}

#[test]
fn strength_reductions_exhaustive_across_all_64_powers_of_two() {
    for k in 0..64u32 {
        let pow2 = (1u64 << k) as i64;

        // 1. `x * 2^k` and `2^k * x` -> `x << k` (or `Copy(x)` when k == 0)
        for swap in [false, true] {
            let mul_op = if swap {
                RewriteOp::Mul(1, 0)
            } else {
                RewriteOp::Mul(0, 1)
            };
            let prog = vec![
                RewriteInst::def(1, IntWidth::I64, RewriteOp::ConstInt(pow2)),
                RewriteInst::def(2, IntWidth::I64, mul_op),
            ];
            assert_rewrite_sound(&prog, 3, 2, &[(0, BOUNDARY_VALUES)]);
            let res = rewrite_function(&prog, 3, None);
            if k == 0 {
                assert_eq!(res.insts.last().unwrap().op, RewriteOp::Copy(0));
            } else {
                assert!(matches!(res.insts.last().unwrap().op, RewriteOp::Shl(0, _)));
                assert_eq!(res.stats.strength_reductions, 1);
            }
        }

        // 2. Unsigned `x / 2^k -> x >>_u k`
        let div_prog = vec![
            RewriteInst::def(1, IntWidth::I64, RewriteOp::ConstInt(pow2)),
            RewriteInst::def(2, IntWidth::I64, RewriteOp::UDiv(0, 1)),
        ];
        assert_rewrite_sound(&div_prog, 3, 2, &[(0, BOUNDARY_VALUES)]);
        let div_res = rewrite_function(&div_prog, 3, None);
        if k == 0 {
            assert_eq!(div_res.insts.last().unwrap().op, RewriteOp::Copy(0));
        } else {
            assert!(matches!(
                div_res.insts.last().unwrap().op,
                RewriteOp::LShr(0, _)
            ));
        }

        // 3. Unsigned `x % 2^k -> x & (2^k - 1)`
        let rem_prog = vec![
            RewriteInst::def(1, IntWidth::I64, RewriteOp::ConstInt(pow2)),
            RewriteInst::def(2, IntWidth::I64, RewriteOp::URem(0, 1)),
        ];
        assert_rewrite_sound(&rem_prog, 3, 2, &[(0, BOUNDARY_VALUES)]);
        let rem_res = rewrite_function(&rem_prog, 3, None);
        if k == 0 {
            assert_eq!(rem_res.insts.last().unwrap().op, RewriteOp::ConstInt(0));
        } else {
            assert!(matches!(
                rem_res.insts.last().unwrap().op,
                RewriteOp::And(0, _)
            ));
        }
    }
}

#[test]
fn reassociation_copy_compression_and_known_bits_exhaustive() {
    let const_boundaries: &[i64] = &[
        0,
        1,
        -1,
        8,
        -8,
        4095,
        -4096,
        i32::MIN as i64,
        i32::MAX as i64,
        i64::MIN,
        i64::MAX,
    ];

    for &c1 in const_boundaries {
        for &c2 in const_boundaries {
            // `(x + c1) + c2 -> x + c1.wrapping_add(c2)` + deep copy chains!
            let add_chain = vec![
                RewriteInst::def(1, IntWidth::I64, RewriteOp::Copy(0)),
                RewriteInst::def(2, IntWidth::I64, RewriteOp::Copy(1)),
                RewriteInst::def(3, IntWidth::I64, RewriteOp::ConstInt(c1)),
                RewriteInst::def(4, IntWidth::I64, RewriteOp::Add(2, 3)),
                RewriteInst::def(5, IntWidth::I64, RewriteOp::Copy(4)),
                RewriteInst::def(6, IntWidth::I64, RewriteOp::ConstInt(c2)),
                RewriteInst::def(7, IntWidth::I64, RewriteOp::Add(5, 6)),
            ];
            assert_rewrite_sound(&add_chain, 8, 7, &[(0, BOUNDARY_VALUES)]);
            let res = rewrite_function(&add_chain, 8, None);
            let sum = c1.wrapping_add(c2);
            if sum == 0 {
                assert_eq!(res.insts.last().unwrap().op, RewriteOp::Copy(0));
            } else if c1 != 0 && c2 == 0 {
                // `(x + c1) + 0` reuses `v4 = x + c1` via `Copy(4)` without a second `Add`!
                assert_eq!(res.insts.last().unwrap().op, RewriteOp::Copy(4));
            } else {
                assert!(matches!(res.insts.last().unwrap().op, RewriteOp::Add(0, _)));
            }

            // `(x - c1) - c2`
            let sub_chain = vec![
                RewriteInst::def(1, IntWidth::I64, RewriteOp::ConstInt(c1)),
                RewriteInst::def(2, IntWidth::I64, RewriteOp::Sub(0, 1)),
                RewriteInst::def(3, IntWidth::I64, RewriteOp::ConstInt(c2)),
                RewriteInst::def(4, IntWidth::I64, RewriteOp::Sub(2, 3)),
            ];
            assert_rewrite_sound(&sub_chain, 5, 4, &[(0, BOUNDARY_VALUES)]);
        }
    }

    // Shift re-accumulation across `< 64` and `>= 64` overflow boundary!
    for &(s1, s2) in &[(1u32, 2u32), (16, 16), (31, 32), (32, 32), (40, 30), (63, 63)] {
        for op_ctor in [RewriteOp::Shl, RewriteOp::LShr, RewriteOp::AShr] {
            let shift_chain = vec![
                RewriteInst::def(1, IntWidth::I64, RewriteOp::ConstInt(i64::from(s1))),
                RewriteInst::def(2, IntWidth::I64, op_ctor(0, 1)),
                RewriteInst::def(3, IntWidth::I64, RewriteOp::ConstInt(i64::from(s2))),
                RewriteInst::def(4, IntWidth::I64, op_ctor(2, 3)),
            ];
            assert_rewrite_sound(&shift_chain, 5, 4, &[(0, BOUNDARY_VALUES)]);
        }
    }

    // KnownBits simplification: `((x >>_u 48) & 0xFFFF)` -> redundant mask eliminated (`Copy`)!
    let kb_prog = vec![
        RewriteInst::def(1, IntWidth::I64, RewriteOp::ConstInt(48)),
        RewriteInst::def(2, IntWidth::I64, RewriteOp::LShr(0, 1)),
        RewriteInst::def(3, IntWidth::I64, RewriteOp::ConstInt(0xFFFF)),
        RewriteInst::def(4, IntWidth::I64, RewriteOp::And(2, 3)),
    ];
    assert_rewrite_sound(&kb_prog, 5, 4, &[(0, BOUNDARY_VALUES)]);
    let kb_res = rewrite_function(&kb_prog, 5, None);
    assert_eq!(kb_res.insts.last().unwrap().op, RewriteOp::Copy(2));
    assert!(kb_res.stats.known_bits_simplifications >= 1);

    // KnownBits disjoint bitmasks: `(x << 32) & (y >>_u 32)` -> `ConstInt(0)`!
    let disjoint_prog = vec![
        RewriteInst::def(2, IntWidth::I64, RewriteOp::ConstInt(32)),
        RewriteInst::def(3, IntWidth::I64, RewriteOp::Shl(0, 2)),
        RewriteInst::def(4, IntWidth::I64, RewriteOp::LShr(1, 2)),
        RewriteInst::def(5, IntWidth::I64, RewriteOp::And(3, 4)),
    ];
    assert_rewrite_sound(
        &disjoint_prog,
        6,
        5,
        &[(0, BOUNDARY_VALUES), (1, BOUNDARY_VALUES)],
    );
    let disjoint_res = rewrite_function(&disjoint_prog, 6, None);
    assert_eq!(disjoint_res.insts.last().unwrap().op, RewriteOp::ConstInt(0));
}

#[test]
fn target_aware_addressing_mode_combiner_aarch64_x86_64_nvptx_riscv() {
    // Pointer expression 1: `((p + 24) + 40)` -> `BaseOffset { base: p, offset: 64 }` on all 4 ISAs!
    let ptr_chain = vec![
        RewriteInst::def(1, IntWidth::I64, RewriteOp::Copy(0)),
        RewriteInst::def(2, IntWidth::I64, RewriteOp::ConstInt(24)),
        RewriteInst::def(3, IntWidth::I64, RewriteOp::Add(1, 2)),
        RewriteInst::def(4, IntWidth::I64, RewriteOp::ConstInt(40)),
        RewriteInst::def(5, IntWidth::I64, RewriteOp::Add(3, 4)),
    ];
    for isa in [
        &AARCH64_ISA as &dyn gpucc_codegen::isa::TargetIsa,
        &X86_64_ISA,
        &NVPTX_ISA,
        &RISCV64_ISA,
    ] {
        let mode = combine_addr_mode(&ptr_chain, 6, 5, 8, Some(isa));
        assert_eq!(
            mode,
            AddrMode::BaseOffset {
                base: 0,
                offset: 64
            },
            "failed BaseOffset fold on {}",
            isa.name()
        );
    }

    // Pointer expression 2: `(base + idx * 8) + 64` for 8-byte access:
    // - On x86-64: SIB `64(%base, %idx, 8)` (`ScaledIndex { base: Some(0), index: 1, scale_shift: 3, offset: 64 }`)!
    // - On AArch64: `[Xn, Xm, lsl #3]` does NOT allow a non-zero immediate `#64`, so AArch64 folds
    //   `BaseOffset { base: sum_vreg, offset: 64 }`, while `(base + idx * 8)` (offset 0!) DOES
    //   fold to `ScaledIndex { base: Some(0), index: 1, scale_shift: 3, offset: 0 }`!
    let scaled_no_disp = vec![
        RewriteInst::def(2, IntWidth::I64, RewriteOp::ConstInt(8)),
        RewriteInst::def(3, IntWidth::I64, RewriteOp::Mul(1, 2)), // strength-reduced to `1 << 3`!
        RewriteInst::def(4, IntWidth::I64, RewriteOp::Add(0, 3)),
    ];
    assert_eq!(
        combine_addr_mode(&scaled_no_disp, 5, 4, 8, Some(&AARCH64_ISA)),
        AddrMode::ScaledIndex {
            base: Some(0),
            index: 1,
            scale_shift: 3,
            offset: 0,
        }
    );
    assert_eq!(
        combine_addr_mode(&scaled_no_disp, 5, 4, 8, Some(&X86_64_ISA)),
        AddrMode::ScaledIndex {
            base: Some(0),
            index: 1,
            scale_shift: 3,
            offset: 0,
        }
    );

    let mut scaled_with_disp = scaled_no_disp.clone();
    scaled_with_disp.push(RewriteInst::def(5, IntWidth::I64, RewriteOp::ConstInt(64)));
    scaled_with_disp.push(RewriteInst::def(6, IntWidth::I64, RewriteOp::Add(4, 5)));
    scaled_with_disp.push(RewriteInst::store(1, 6, 8));
    scaled_with_disp.push(RewriteInst::def(
        7,
        IntWidth::I64,
        RewriteOp::load_ptr(6, 8),
    ));

    let x86_res = rewrite_function(&scaled_with_disp, 8, Some(&X86_64_ISA));
    assert_eq!(
        x86_res.insts.last().unwrap().op,
        RewriteOp::Load {
            addr: AddrMode::ScaledIndex {
                base: Some(0),
                index: 1,
                scale_shift: 3,
                offset: 64,
            },
            access_bytes: 8,
        }
    );

    let arm_res = rewrite_function(&scaled_with_disp, 8, Some(&AARCH64_ISA));
    assert_eq!(
        arm_res.insts.last().unwrap().op,
        RewriteOp::Load {
            addr: AddrMode::BaseOffset {
                base: 4,
                offset: 64,
            },
            access_bytes: 8,
        }
    );

    // Verify bit-for-bit Load/Store memory evaluation equivalence across all boundary addresses & indices!
    for &base_val in &[0u64, 0x1000, 0xFFFF_8000_0000_0000, u64::MAX - 63] {
        for &idx_val in BOUNDARY_VALUES {
            let mut m0 = FxHashMap::default();
            let mut m_x86 = FxHashMap::default();
            let mut m_arm = FxHashMap::default();
            let r0 = eval_program(&scaled_with_disp, &[(0, base_val), (1, idx_val)], &mut m0);
            let rx = eval_program(&x86_res.insts, &[(0, base_val), (1, idx_val)], &mut m_x86);
            let ra = eval_program(&arm_res.insts, &[(0, base_val), (1, idx_val)], &mut m_arm);
            assert_eq!(r0[7], rx[7]);
            assert_eq!(r0[7], ra[7]);
            assert_eq!(m0, m_x86);
            assert_eq!(m0, m_arm);
            assert_eq!(
                eval_addr_mode(
                    AddrMode::ScaledIndex {
                        base: Some(0),
                        index: 1,
                        scale_shift: 3,
                        offset: 64,
                    },
                    &|v| if v == 0 { base_val } else { idx_val }
                ),
                base_val
                    .wrapping_add(idx_val.wrapping_mul(8))
                    .wrapping_add(64)
            );
        }
    }
}

#[test]
fn deterministic_prng_fuzz_500_random_ssa_dags_64bit_soundness() {
    // Xorshift64* deterministic fuzzing of random 20-instruction SSA expression DAGs.
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || -> u64 {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        seed.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };

    let sample_inputs = &[
        0u64,
        1,
        (-1i64) as u64,
        i64::MIN as u64,
        i64::MAX as u64,
        u64::MAX,
        0x1234_5678_9ABC_DEF0,
    ];

    for _trial in 0..500 {
        let width = if (next_u64() & 1) == 0 {
            IntWidth::I64
        } else {
            IntWidth::I32
        };
        let mut prog = Vec::with_capacity(20);
        // v0, v1 are live-in parameters; v2..v21 are SSA instructions.
        for dst in 2..22u32 {
            let a = (next_u64() as u32) % dst;
            let b = (next_u64() as u32) % dst;
            let op = match next_u64() % 13 {
                0 => {
                    let c = BOUNDARY_VALUES[(next_u64() as usize) % BOUNDARY_VALUES.len()] as i64;
                    RewriteOp::ConstInt(c)
                }
                1 => RewriteOp::Copy(a),
                2 => RewriteOp::Add(a, b),
                3 => RewriteOp::Sub(a, b),
                4 => RewriteOp::Mul(a, b),
                5 => RewriteOp::UDiv(a, b),
                6 => RewriteOp::URem(a, b),
                7 => RewriteOp::And(a, b),
                8 => RewriteOp::Or(a, b),
                9 => RewriteOp::Xor(a, b),
                10 => RewriteOp::Shl(a, b),
                11 => RewriteOp::LShr(a, b),
                _ => RewriteOp::AShr(a, b),
            };
            prog.push(RewriteInst::def(dst, width, op));
        }

        let rewritten = rewrite_function(&prog, 22, None);
        for &x in sample_inputs {
            for &y in sample_inputs {
                let mut m1 = FxHashMap::default();
                let mut m2 = FxHashMap::default();
                let r1 = eval_program(&prog, &[(0, x), (1, y)], &mut m1);
                let r2 = eval_program(&rewritten.insts, &[(0, x), (1, y)], &mut m2);
                for v in 2..22usize {
                    assert_eq!(r1[v], r2[v], "fuzz DAG mismatch on v{v} (x={x:#x}, y={y:#x})");
                }
                verify_known_bits(&rewritten.insts, &rewritten.known_bits, &r2);
            }
        }
    }
}

#[test]
fn non_ssa_mutable_vreg_redefinition_never_propagates_stale_copy() {
    // Adversarial non-SSA sequence:
    //   v1 = Copy(v0)       <-- snapshot of initial v0
    //   v0 = ConstInt(99)   <-- overwrite v0!
    //   v2 = Add(v1, v0)    <-- MUST compute (initial_v0 + 99), NEVER (99 + 99)!
    let prog = vec![
        RewriteInst::def(1, IntWidth::I64, RewriteOp::Copy(0)),
        RewriteInst::def(0, IntWidth::I64, RewriteOp::ConstInt(99)),
        RewriteInst::def(2, IntWidth::I64, RewriteOp::Add(1, 0)),
    ];
    assert_rewrite_sound(&prog, 3, 2, &[(0, BOUNDARY_VALUES)]);
}


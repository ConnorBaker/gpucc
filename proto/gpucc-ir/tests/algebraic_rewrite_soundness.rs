#![forbid(unsafe_code)]
pub mod mir_test;
use gpucc_algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_ir::mir::{
    MirInst,
    MirOp::*,
    MirType::{F64, I32, I64, U32},
    NO_VREG, optimize_and_analyze_mir_func,
};
use gpucc_ir::mir_rewrite::rewrite_mir;
use mir_test::*;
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

#[test]
fn ring_and_boolean_identities_exhaustive_64bit_and_32bit() {
    for ty in [I32, I64] {
        for (code, c, zero) in [
            (Add, 0, false),
            (Sub, 0, false),
            (Mul, 0, true),
            (Mul, 1, false),
            (And, 0, true),
            (And, -1, false),
            (Or, 0, false),
            (Xor, 0, false),
            (Shl, 0, false),
            (LShr, 0, false),
            (AShr, 0, false),
        ] {
            for (x, y) in [(0, 1), (1, 0)] {
                if x == 1 && !matches!(code, Add | Mul | And | Or | Xor) {
                    continue;
                }
                let prog = [MirInst::const_int(1, ty, c), inst(ty, 2, code, x, y)];
                let r = check_words(&prog, 3, BOUNDARY_VALUES, &[0]);
                assert_eq!(
                    r.insts[1],
                    if zero {
                        MirInst::const_int(2, ty, 0)
                    } else {
                        inst(ty, 2, Copy, 0, 0)
                    }
                );
            }
        }
        for code in [Sub, Xor, And, Or] {
            let r = check_words(&[inst(ty, 1, code, 0, 0)], 2, BOUNDARY_VALUES, &[0]);
            assert_eq!(
                r.insts[0],
                if matches!(code, Sub | Xor) {
                    MirInst::const_int(1, ty, 0)
                } else {
                    inst(ty, 1, Copy, 0, 0)
                }
            );
        }
        for (a, b, x, y) in [
            (Add, Sub, 0, 1),
            (Add, Sub, 1, 0),
            (Sub, Add, 0, 1),
            (Xor, Xor, 0, 1),
        ] {
            let r = check_words(
                &[inst(ty, 2, a, x, y), inst(ty, 3, b, 2, 1)],
                4,
                BOUNDARY_VALUES,
                BOUNDARY_VALUES,
            );
            assert_eq!(r.insts[1], inst(ty, 3, Copy, 0, 0));
        }
    }
}
#[test]
fn strength_reductions_exhaustive_across_all_64_powers_of_two() {
    for ty in [I32, U32, I64] {
        for k in 0..ty.byte_size() * 8 {
            let p = 1i64 << k;
            for (code, reduced, x, y) in [
                (Mul, Shl, 0, 1),
                (Mul, Shl, 1, 0),
                (UDiv, LShr, 0, 1),
                (URem, And, 0, 1),
            ] {
                let r = check_words(
                    &[MirInst::const_int(1, ty, p), inst(ty, 2, code, x, y)],
                    3,
                    BOUNDARY_VALUES,
                    &[0],
                );
                assert_eq!(
                    r.insts.last().unwrap().op,
                    if k > 0 {
                        reduced
                    } else if code == URem {
                        ConstInt
                    } else {
                        Copy
                    }
                );
            }
        }
    }
}
#[test]
fn reassociation_copy_compression_and_known_bits_exhaustive() {
    let constants = [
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
    for a in constants {
        for b in constants {
            let prog = [
                op(1, Copy, 0, 0),
                op(2, Copy, 1, 0),
                int(3, a),
                op(4, Add, 2, 3),
                op(5, Copy, 4, 0),
                int(6, b),
                op(7, Add, 5, 6),
            ];
            let r = check_words(&prog, 8, BOUNDARY_VALUES, &[0]);
            let last = *r.insts.last().unwrap();
            if a.wrapping_add(b) == 0 {
                assert_eq!(last, op(7, Copy, 0, 0));
            } else if b == 0 {
                assert_eq!(last, op(7, Copy, 4, 0));
            } else {
                assert_eq!(last, op(7, Add, 0, last.src1));
            }
            check_words(
                &[int(1, a), op(2, Sub, 0, 1), int(3, b), op(4, Sub, 2, 3)],
                5,
                BOUNDARY_VALUES,
                &[0],
            );
        }
    }
    for (a, b) in [(1, 2), (16, 16), (31, 32), (32, 32), (40, 30), (63, 63)] {
        for code in [Shl, LShr, AShr] {
            check_words(
                &[int(1, a), op(2, code, 0, 1), int(3, b), op(4, code, 2, 3)],
                5,
                BOUNDARY_VALUES,
                &[0],
            );
        }
    }
    for (shift, ext) in [(48, ZExt16), (56, ZExt8)] {
        let r = check_words(
            &[
                int(1, shift),
                op(2, LShr, 0, 1),
                int(3, 65535),
                op(4, And, 2, 3),
                op(5, ext, 4, 0),
            ],
            6,
            BOUNDARY_VALUES,
            &[0],
        );
        assert_eq!(r.insts[3], op(4, Copy, 2, 0));
        assert_eq!(r.insts[4], op(5, Copy, 2, 0));
    }
    let r = check_words(
        &[
            int(2, 32),
            op(3, Shl, 0, 2),
            op(4, LShr, 1, 2),
            op(5, And, 3, 4),
        ],
        6,
        BOUNDARY_VALUES,
        BOUNDARY_VALUES,
    );
    assert_eq!(r.insts[3], int(5, 0));
}
#[test]
fn scaled_address_load_store_preserves_wrapping_addresses() {
    let r = check_words(
        &[
            int(2, 8),
            op(3, Mul, 1, 2),
            op(4, Add, 0, 3),
            int(5, 64),
            op(6, Add, 4, 5),
            store(1, 6),
            op(7, Load, 6, 0),
        ],
        8,
        &[0, 0x1000, 0xFFFF_8000_0000_0000, u64::MAX - 63],
        BOUNDARY_VALUES,
    );
    assert!(r.insts.iter().any(|i| i.op == Shl));
}
#[test]
fn deterministic_prng_fuzz_500_random_ssa_dags_64bit_soundness() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        seed.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    let sample = &[
        0,
        1,
        u64::MAX,
        i64::MIN as u64,
        i64::MAX as u64,
        0x1234_5678_9ABC_DEF0,
    ];
    for _ in 0..500 {
        let ty = if next() & 1 == 0 { I64 } else { I32 };
        let prog: Vec<_> = (2..22)
            .map(|d| {
                let x = next() as u32 % d;
                let y = next() as u32 % d;
                let code = [
                    ConstInt, Copy, Add, Sub, Mul, UDiv, URem, And, Or, Xor, Shl, LShr, AShr,
                ][next() as usize % 13];
                if code == ConstInt {
                    MirInst::const_int(
                        d,
                        ty,
                        BOUNDARY_VALUES[next() as usize % BOUNDARY_VALUES.len()] as i64,
                    )
                } else {
                    inst(ty, d, code, x, y)
                }
            })
            .collect();
        check_words(&prog, 22, sample, sample);
    }
}
#[test]
fn non_ssa_mutable_vreg_redefinition_never_propagates_stale_copy() {
    check_words(
        &[op(1, Copy, 0, 0), int(0, 99), op(2, Add, 1, 0)],
        3,
        BOUNDARY_VALUES,
        &[0],
    );
    check_words(
        &[op(2, Add, 0, 1), int(0, 99), op(3, Sub, 2, 1)],
        4,
        BOUNDARY_VALUES,
        BOUNDARY_VALUES,
    );
}
#[test]
fn optimizer_uses_real_cfg_and_preserves_side_effects() {
    let mut f = function(
        [
            block(
                vec![
                    op(0, Param, 0, 0),
                    int(1, 8),
                    op(2, Add, 0, 1),
                    op(3, Sub, 2, 1),
                    op(4, Xor, 3, 0),
                ],
                branch(4, 1, 2),
            ),
            vec![ret()],
            vec![op(NO_VREG, Ret, 3, 0)],
        ],
        5,
    );
    let mut g = f.clone();
    optimize_and_analyze_mir_func(&mut f, &SequentialBackend);
    optimize_and_analyze_mir_func(&mut g, &ParallelCpuBackend::with_threads_and_grain(3, 1));
    assert_eq!(f.insts, g.insts);
    assert_eq!(body(&f, 0).last(), Some(&jump(2)));
    assert_eq!(f.blocks[0].succs, [2]);
    assert!(f.insts.iter().all(|i| !matches!(i.op, Add | Sub | Xor)));
    let mut v = function(
        [vec![
            op(0, Param, 0, 0),
            MirInst {
                aux: 1,
                ..op(1, Load, 0, 0)
            },
            op(2, Xor, 1, 1),
            store(2, 0),
            op(3, Call, 0, 0),
            op(4, AtomicLoad, 0, 0),
            ret(),
        ]],
        5,
    );
    optimize_and_analyze_mir_func(&mut v, &SequentialBackend);
    assert_eq!(
        v.insts.iter().map(|i| i.op).collect::<Vec<_>>(),
        [Param, Load, ConstInt, Store, Call, AtomicLoad, Ret]
    );
    let mut fp = function(
        [vec![
            inst(F64, 0, Param, 0, 0),
            MirInst::const_f64(1, 0.0),
            inst(F64, 2, Add, 0, 1),
        ]],
        3,
    );
    rewrite_mir(&mut fp, &SequentialBackend).unwrap();
    assert_eq!(fp.insts[2].op, Add);
}

#[test]
fn cancelling_reassociated_sum_can_feed_a_new_literal_to_the_next_use() {
    // ((x + 2) + 3) - x: reassociation introduces a fresh vreg holding 5.
    // Cancellation copies that vreg, then copy propagation feeds it to Add.
    let r = check_words(
        &[
            int(1, 2),
            op(2, Add, 0, 1),
            int(3, 3),
            op(4, Add, 2, 3),
            op(5, Sub, 4, 0),
            op(6, Add, 5, 1),
        ],
        7,
        BOUNDARY_VALUES,
        &[0],
    );
    assert_eq!(r.insts.last(), Some(&int(6, 7)));
}

#[test]
fn dce_keeps_an_in_place_word_operation_that_cleans_a_dirty_upper_half() {
    use gpucc_ir::mir::MirType::{I8, I16};
    for ty in [I8, I16, I32, U32] {
        let mut f = function(
            [vec![
                MirInst::const_int(1, ty, 0),
                inst(ty, 0, Add, 0, 1),
                int(2, 17),
                op(3, Add, 0, 2),
                op(NO_VREG, Ret, 3, 0),
            ]],
            4,
        );
        optimize_and_analyze_mir_func(&mut f, &SequentialBackend);
        let mut regs = vec![0; f.vreg_types.len()];
        regs[0] = 0xdead_beef_8000_0003;
        let mut mem = Default::default();
        let (ret, body) = f.insts.split_last().unwrap();
        for &i in body {
            step(i, &mut regs, &mut mem);
        }
        assert_eq!(
            regs[ret.src0 as usize], 0x8000_0014,
            "{ty:?}: {:?}",
            f.insts
        );
    }
}

#[test]
fn signed_float_conversions_outside_the_destination_range_are_target_dependent() {
    for ty in [I32, I64] {
        let limit = if ty == I32 {
            2147483648.0
        } else {
            9223372036854775808.0
        };
        for x in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            limit,
            -2.0 * limit,
        ] {
            let mut f = function(
                [vec![MirInst::const_f64(0, x), inst(ty, 1, F64ToSI, 0, 0)]],
                2,
            );
            let flow = rewrite_mir(&mut f, &SequentialBackend).unwrap();
            assert_eq!(f.insts[1].op, F64ToSI, "{ty:?} {x}");
            assert!(
                flow.definition(1)
                    .known_bits()
                    .unwrap()
                    .as_constant()
                    .is_none()
            );
        }
        for x in [-limit, -1.75, -0.0, 42.99] {
            let mut f = function(
                [vec![MirInst::const_f64(0, x), inst(ty, 1, F64ToSI, 0, 0)]],
                2,
            );
            rewrite_mir(&mut f, &SequentialBackend).unwrap();
            assert_eq!(f.insts[1], MirInst::const_int(1, ty, x as i64));
        }
    }
}

#[test]
fn coalescing_must_not_remove_the_word_boundary_after_an_opaque_call() {
    let mut f = function(
        [vec![
            inst(I32, 0, Call, 0, 0),
            inst(I32, 1, Copy, 0, 0),
            int(2, 17),
            op(3, Add, 1, 2),
            op(NO_VREG, Ret, 3, 0),
        ]],
        4,
    );
    optimize_and_analyze_mir_func(&mut f, &SequentialBackend);
    let mut regs = vec![0; f.vreg_types.len()];
    let mut mem = Default::default();
    for &i in &f.insts {
        match i.op {
            Call => regs[i.dst as usize] = 0xfeed_beef_abcd_1234,
            Ret => assert_eq!(regs[i.src0 as usize], 0xabcd_1245),
            _ => step(i, &mut regs, &mut mem),
        }
    }
}

#[test]
fn narrow_negative_immediates_consumed_at_full_width_use_zero_extended_bits() {
    let mut f = function(
        [vec![
            op(0, Param, 0, 0),
            MirInst::const_int(1, I32, -1),
            op(2, Add, 0, 1),
            op(NO_VREG, Ret, 2, 0),
        ]],
        3,
    );
    optimize_and_analyze_mir_func(&mut f, &SequentialBackend);
    // AArch64 may encode an immediate directly from const_int_val(),
    // bypassing the zero-extending W-register write entirely.
    let rhs = f.insts.iter().find(|i| i.op == Add).unwrap().src1;
    let imm = f.insts.iter().find(|i| i.dst == rhs).unwrap();
    assert_eq!(imm.const_int_val(), i64::from(u32::MAX));
}

#[test]
fn full_width_redefinition_later_does_not_hide_a_narrow_use_boundary() {
    let mut f = function(
        [vec![
            MirInst::const_int(1, I32, 0),
            inst(I32, 0, Add, 0, 1),
            int(2, 17),
            op(3, Add, 0, 2),
            op(0, Copy, 3, 0),
            op(NO_VREG, Ret, 0, 0),
        ]],
        4,
    );
    optimize_and_analyze_mir_func(&mut f, &SequentialBackend);
    let mut regs = vec![0; f.vreg_types.len()];
    regs[0] = 0xdead_beef_8000_0003;
    let mut mem = Default::default();
    for &i in &f.insts {
        if i.op == Ret {
            assert_eq!(regs[i.src0 as usize], 0x8000_0014, "{:?}", f.insts);
        } else {
            step(i, &mut regs, &mut mem);
        }
    }
}

#[test]
fn word_extensions_counts_float_sign_and_memory_effects() {
    use gpucc_ir::mir::{
        ATOMIC_RMW_CAS, ExecSpace,
        MirType::{F32, I8, I16, Ptr, Void},
    };
    assert_eq!(std::mem::size_of::<MirInst>(), 16);
    for (ty, ext, n) in [(I8, SExt8, 8), (I16, SExt16, 16), (I32, SExt32To64, 32)] {
        let sign = 1i64 << (n - 1);
        let mut f = function(
            [vec![
                MirInst::const_int(0, ty, sign | (1i64 << 43)),
                op(1, ext, 0, 0),
            ]],
            2,
        );
        rewrite_mir(&mut f, &SequentialBackend).unwrap();
        assert_eq!(f.insts[1], int(1, -sign));
    }
    for (ty, count) in [(I32, 33), (I64, 65)] {
        let mut f = function(
            [vec![
                MirInst::const_int(0, ty, 3),
                MirInst::const_int(1, ty, count),
                inst(ty, 2, Shl, 0, 1),
            ]],
            3,
        );
        for space in [
            ExecSpace::Device,
            ExecSpace::HostDevice,
            ExecSpace::GlobalKernel,
        ] {
            f.exec_space = space;
            rewrite_mir(&mut f, &SequentialBackend).unwrap();
            assert_eq!(f.insts[2].op, Shl);
        }
        f.exec_space = ExecSpace::Host;
        rewrite_mir(&mut f, &SequentialBackend).unwrap();
        assert_eq!(f.insts[2], MirInst::const_int(2, ty, 6));
    }
    for (ty, zero, sign) in [
        (F32, inst(F32, 0, ConstF32, 0, 0), 1u64 << 31),
        (F64, MirInst::const_f64(0, 0.0), 1u64 << 63),
    ] {
        let mut f = function(
            [vec![zero, inst(ty, 1, Neg, 0, 0), inst(ty, 2, Add, 1, 1)]],
            3,
        );
        rewrite_mir(&mut f, &SequentialBackend).unwrap();
        for i in &f.insts[1..] {
            assert_eq!(i.op, zero.op);
            assert_eq!(i.const_int_val() as u64, sign);
        }
    }
    let effects = vec![
        inst(Ptr, 0, Param, 0, 0),
        MirInst {
            aux: 1,
            ..op(1, Load, 0, 0)
        },
        op(2, AtomicLoad, 0, 0),
        inst(Void, NO_VREG, Fence, 0, 0),
        op(NO_VREG, AtomicStore, 0, 1),
        MirInst {
            aux: ATOMIC_RMW_CAS,
            ..op(1, AtomicFetchAdd, 0, 2)
        },
        MirInst {
            aux: 1,
            ..op(3, Load, 0, 0)
        },
        ret(),
    ];
    let mut f = function([effects.clone()], 4);
    optimize_and_analyze_mir_func(&mut f, &SequentialBackend);
    assert_eq!(f.insts, effects);
}

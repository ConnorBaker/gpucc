#![forbid(unsafe_code)]

use gpucc_algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_codegen::isa::{
    AARCH64_ISA, NVPTX_ISA, PhysReg, RISCV64_ISA, TargetIsa, VRegKind, X86_64_ISA, aarch64_reg,
    riscv64_reg, x86_64_reg,
};
use gpucc_codegen::parallel::{CompiledFunction, assemble_module_artifacts};
use gpucc_codegen::regalloc::{
    CfgBlock, EhPadPolicy, FrameRequest, InstLivenessSpec, PhysLoc, RegAllocPlan, StackSlotSpec,
    allocate_registers, analyze_cfg_liveness, analyze_cfg_liveness_with_backend, plan_stack_frame,
};
use gpucc_codegen::rewrite::{
    AddrMode, IntWidth, KnownBits, RewriteInst, RewriteOp, combine_addr_mode, eval_program,
    rewrite_function,
};
use gpucc_ehframe::{CfaInstruction, EhFrameBuilder, PrologueOffsets, parse_eh_frame};
use rustc_hash::FxHashMap;

const ADVERSARIAL_WORDS: &[u64] = &[
    0,
    1,
    2,
    5,
    (-5i64) as u64,
    (-1i64) as u64,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFF,
    0x0000_0001_0000_0000,
    0x0000_0001_0000_0005,
    0x0000_0001_8000_0000,
    0xFFFF_FFFF_0000_0000,
    0xFFFF_FFFF_0000_0005,
    0xFFFF_FFFF_7FFF_FFFF,
    0xFFFF_FFFF_8000_0000,
    i64::MIN as u64,
    (i64::MIN + 1) as u64,
    i64::MAX as u64,
    u64::MAX - 4,
    u64::MAX,
];

fn verify_known_bits_strict(insts: &[RewriteInst], kbs: &[KnownBits], regs: &[u64]) {
    for inst in insts {
        let Some(dst) = inst.dst else { continue };
        let idx = dst as usize;
        let kb = kbs[idx];
        assert_eq!(
            kb.known_zeros & kb.known_ones,
            0,
            "contradictory KnownBits on v{dst}: {kb:?}"
        );
        // `eval_program` always stores zero-extended 32-bit values in `regs[dst]` for `I32`, so
        // full 64-bit `regs[idx]` MUST agree with `kb` across all 64 bits (including bits 32..63)!
        let actual_full = regs[idx];
        assert_eq!(
            actual_full & kb.known_zeros,
            0,
            "KnownBits known_zeros violated on v{dst} (width={:?}): actual={actual_full:#018x}, kb={kb:?}",
            inst.width
        );
        assert_eq!(
            actual_full & kb.known_ones,
            kb.known_ones,
            "KnownBits known_ones violated on v{dst} (width={:?}): actual={actual_full:#018x}, kb={kb:?}",
            inst.width
        );
    }
}

// =============================================================================================
// TRAP 1: Arithmetic Right-Shift Saturation, Single vs Composed Shift Semantics, Division-by-0
//         Non-Folding, 32-Bit High-Word Masking, Mixed I32/I64 Copy/KnownBits & Non-SSA Cycles
// =============================================================================================

#[test]
fn trap1_ashr_saturation_single_vs_composed_shifts_div_zero_and_i32_sign_masking() {
    // 1. Composed `AShr`: `(x >>_s 40) >>_s 40` on I64 MUST saturate shift count to 63 (producing
    //    `-1` for `x < 0` and `0` for `x >= 0`), NEVER `ConstInt(0)`!
    let ashr64 = vec![
        RewriteInst::def(1, IntWidth::I64, RewriteOp::ConstInt(40)),
        RewriteInst::def(2, IntWidth::I64, RewriteOp::AShr(0, 1)),
        RewriteInst::def(3, IntWidth::I64, RewriteOp::AShr(2, 1)),
    ];
    let ashr64_rw = rewrite_function(&ashr64, 4, None);
    assert!(
        !matches!(ashr64_rw.insts.last().unwrap().op, RewriteOp::ConstInt(0)),
        "AShr composition must NEVER saturate to ConstInt(0)!"
    );
    for &x in ADVERSARIAL_WORDS {
        let mut m1 = FxHashMap::default();
        let mut m2 = FxHashMap::default();
        let r_before = eval_program(&ashr64, &[(0, x)], &mut m1);
        let r_after = eval_program(&ashr64_rw.insts, &[(0, x)], &mut m2);
        let expected = if (x as i64) < 0 { u64::MAX } else { 0 };
        assert_eq!(r_before[3], expected, "I64 AShr(40)+AShr(40) at x={x:#x}");
        assert_eq!(r_after[3], expected, "rewritten I64 AShr(40)+AShr(40) at x={x:#x}");
        verify_known_bits_strict(&ashr64_rw.insts, &ashr64_rw.known_bits, &r_after);
    }

    // 2. Composed `AShr` on I32: `(x >>_s 20) >>_s 20` -> `x >>_s 31` (`0xFFFF_FFFF` when
    //    `(x as u32 as i32) < 0`, `0` otherwise, regardless of garbage in bits 32..63 of `x`!).
    let ashr32 = vec![
        RewriteInst::def(1, IntWidth::I32, RewriteOp::ConstInt(20)),
        RewriteInst::def(2, IntWidth::I32, RewriteOp::AShr(0, 1)),
        RewriteInst::def(3, IntWidth::I32, RewriteOp::AShr(2, 1)),
    ];
    let ashr32_rw = rewrite_function(&ashr32, 4, None);
    for &x in ADVERSARIAL_WORDS {
        let mut m1 = FxHashMap::default();
        let mut m2 = FxHashMap::default();
        let r_before = eval_program(&ashr32, &[(0, x)], &mut m1);
        let r_after = eval_program(&ashr32_rw.insts, &[(0, x)], &mut m2);
        let expected = if (x as u32 as i32) < 0 {
            0xFFFF_FFFF
        } else {
            0
        };
        assert_eq!(r_before[3], expected, "I32 AShr(20)+AShr(20) at x={x:#x}");
        assert_eq!(r_after[3], expected, "rewritten I32 AShr(20)+AShr(20) at x={x:#x}");
        verify_known_bits_strict(&ashr32_rw.insts, &ashr32_rw.known_bits, &r_after);
    }

    // 3. Single out-of-range shift `Shl(x, 65)` masks shift count by `& 63` (`== x << 1`), and
    //    `Shl(x, 64)` masks to `0` (`Copy(x)`), whereas composed `Shl(Shl(x, 40), 40)` and
    //    `LShr(LShr(x, 40), 40)` fold to `ConstInt(0)`!
    let single_shl65 = vec![
        RewriteInst::def(1, IntWidth::I64, RewriteOp::ConstInt(65)),
        RewriteInst::def(2, IntWidth::I64, RewriteOp::Shl(0, 1)),
    ];
    let single_shl64 = vec![
        RewriteInst::def(1, IntWidth::I64, RewriteOp::ConstInt(64)),
        RewriteInst::def(2, IntWidth::I64, RewriteOp::Shl(0, 1)),
    ];
    let composed_shl80 = vec![
        RewriteInst::def(1, IntWidth::I64, RewriteOp::ConstInt(40)),
        RewriteInst::def(2, IntWidth::I64, RewriteOp::Shl(0, 1)),
        RewriteInst::def(3, IntWidth::I64, RewriteOp::Shl(2, 1)),
    ];
    let composed_lshr80 = vec![
        RewriteInst::def(1, IntWidth::I64, RewriteOp::ConstInt(40)),
        RewriteInst::def(2, IntWidth::I64, RewriteOp::LShr(0, 1)),
        RewriteInst::def(3, IntWidth::I64, RewriteOp::LShr(2, 1)),
    ];

    let rw_shl65 = rewrite_function(&single_shl65, 3, None);
    let rw_shl64 = rewrite_function(&single_shl64, 3, None);
    let rw_shl80 = rewrite_function(&composed_shl80, 4, None);
    let rw_lshr80 = rewrite_function(&composed_lshr80, 4, None);
    assert_eq!(rw_shl64.insts.last().unwrap().op, RewriteOp::Copy(0));
    assert_eq!(rw_shl80.insts.last().unwrap().op, RewriteOp::ConstInt(0));
    assert_eq!(rw_lshr80.insts.last().unwrap().op, RewriteOp::ConstInt(0));

    for &x in ADVERSARIAL_WORDS {
        let mut m = FxHashMap::default();
        assert_eq!(
            eval_program(&rw_shl65.insts, &[(0, x)], &mut m)[2],
            x.wrapping_shl(1)
        );
        assert_eq!(eval_program(&rw_shl64.insts, &[(0, x)], &mut m)[2], x);
        assert_eq!(eval_program(&rw_shl80.insts, &[(0, x)], &mut m)[3], 0);
        assert_eq!(eval_program(&rw_lshr80.insts, &[(0, x)], &mut m)[3], 0);
    }

    // 4. `IntWidth::I32` high-32-bit sign-bit masking: `0x8000_0000u32 >>_s 1 == 0xC000_0000u32`
    //    (NEVER `0x4000_0000`!), both when constant-folded and when evaluated on dirty 64-bit regs.
    let i32_msb_const = vec![
        RewriteInst::def(0, IntWidth::I32, RewriteOp::ConstInt(0x8000_0000)),
        RewriteInst::def(1, IntWidth::I32, RewriteOp::ConstInt(1)),
        RewriteInst::def(2, IntWidth::I32, RewriteOp::AShr(0, 1)),
    ];
    let rw_msb_const = rewrite_function(&i32_msb_const, 3, None);
    assert_eq!(
        rw_msb_const.insts.last().unwrap().op,
        RewriteOp::ConstInt((0xC000_0000u32 as i32) as i64)
    );
    let mut mem = FxHashMap::default();
    assert_eq!(
        eval_program(&rw_msb_const.insts, &[], &mut mem)[2],
        0xC000_0000
    );

    let i32_msb_dyn = vec![
        RewriteInst::def(1, IntWidth::I32, RewriteOp::ConstInt(1)),
        RewriteInst::def(2, IntWidth::I32, RewriteOp::AShr(0, 1)),
    ];
    let rw_msb_dyn = rewrite_function(&i32_msb_dyn, 3, None);
    for &dirty_hi in &[0u64, 0x0000_0001_0000_0000, 0xFFFF_FFFF_0000_0000] {
        let input = dirty_hi | 0x8000_0000;
        assert_eq!(
            eval_program(&i32_msb_dyn, &[(0, input)], &mut mem)[2],
            0xC000_0000
        );
        assert_eq!(
            eval_program(&rw_msb_dyn.insts, &[(0, input)], &mut mem)[2],
            0xC000_0000
        );
    }

    // 5. Division/remainder by zero MUST NOT fold (`UDiv(x, 0)`, `URem(x, 0)`, `UDiv(0, 0)`,
    //    `URem(0, 0)`, and `UDiv(0, unknown_y)` must preserve the `UDiv`/`URem` instruction so
    //    trapping x86-64 `div` semantics are never silently erased!).
    for width in [IntWidth::I64, IntWidth::I32] {
        let div_by_zero = vec![
            RewriteInst::def(1, width, RewriteOp::ConstInt(0)),
            RewriteInst::def(2, width, RewriteOp::UDiv(0, 1)),
            RewriteInst::def(3, width, RewriteOp::URem(0, 1)),
            RewriteInst::def(4, width, RewriteOp::UDiv(1, 1)),
            RewriteInst::def(5, width, RewriteOp::URem(1, 1)),
            RewriteInst::def(6, width, RewriteOp::UDiv(1, 0)),
            RewriteInst::def(7, width, RewriteOp::URem(1, 0)),
        ];
        let rw = rewrite_function(&div_by_zero, 8, None);
        assert_eq!(rw.insts[1].op, RewriteOp::UDiv(0, 1));
        assert_eq!(rw.insts[2].op, RewriteOp::URem(0, 1));
        assert_eq!(rw.insts[3].op, RewriteOp::UDiv(1, 1));
        assert_eq!(rw.insts[4].op, RewriteOp::URem(1, 1));
        assert_eq!(rw.insts[5].op, RewriteOp::UDiv(1, 0));
        assert_eq!(rw.insts[6].op, RewriteOp::URem(1, 0));
    }
}

#[test]
fn trap1_non_ssa_self_referential_in_place_updates_and_mixed_i32_i64_truncation() {
    // Regression for Bug #1: Non-SSA in-place update `v0 = Add(v0, 5)` followed by `v2 = Add(v0, 5)`
    // and `Load [v0 + 0]` MUST NOT create a self-referential `ExprDef::AddConst { base: v0, imm: 5 }`!
    let non_ssa_inplace = vec![
        RewriteInst::def(0, IntWidth::I64, RewriteOp::ConstInt(100)),
        RewriteInst::def(1, IntWidth::I64, RewriteOp::ConstInt(8)),
        RewriteInst::def(0, IntWidth::I64, RewriteOp::Add(0, 1)), // v0 = 108 (last def of v0!)
        RewriteInst::def(2, IntWidth::I64, RewriteOp::Add(0, 1)), // v2 = 108 + 8 = 116 (NOT 124!)
        RewriteInst::store(2, 0, 8),                              // store 116 at [108] (NOT [108 + 8*N]!)
        RewriteInst::def(3, IntWidth::I64, RewriteOp::load_ptr(0, 8)),
    ];
    let rw_inplace = rewrite_function(&non_ssa_inplace, 4, Some(&AARCH64_ISA));
    let mut mem_before = FxHashMap::default();
    let mut mem_after = FxHashMap::default();
    let rb = eval_program(&non_ssa_inplace, &[], &mut mem_before);
    let ra = eval_program(&rw_inplace.insts, &[], &mut mem_after);
    assert_eq!(rb[0], 108);
    assert_eq!(rb[2], 116);
    assert_eq!(rb[3], 116);
    assert_eq!(ra[0], 108);
    assert_eq!(ra[2], 116);
    assert_eq!(ra[3], 116);
    assert_eq!(mem_before, mem_after);

    // Also check non-SSA in-place `v0 ^= v1; v2 = v0 ^ v1` (must recover initial `v0`, NOT `v0 ^ v1`!)
    // and `v0 <<= 2; v2 = v0 << 2` (must shift by 4 total, NOT 6!).
    let non_ssa_xor_shl = vec![
        RewriteInst::def(0, IntWidth::I64, RewriteOp::Xor(0, 1)),
        RewriteInst::def(2, IntWidth::I64, RewriteOp::Xor(0, 1)),
        RewriteInst::def(3, IntWidth::I64, RewriteOp::ConstInt(2)),
        RewriteInst::def(4, IntWidth::I64, RewriteOp::Copy(1)),
        RewriteInst::def(4, IntWidth::I64, RewriteOp::Shl(4, 3)),
        RewriteInst::def(5, IntWidth::I64, RewriteOp::Shl(4, 3)),
    ];
    let rw_xs = rewrite_function(&non_ssa_xor_shl, 6, None);
    for &x in ADVERSARIAL_WORDS {
        for &y in &[0u64, 1, 0x1234_5678_9ABC_DEF0, u64::MAX] {
            let mut m1 = FxHashMap::default();
            let mut m2 = FxHashMap::default();
            let r1 = eval_program(&non_ssa_xor_shl, &[(0, x), (1, y)], &mut m1);
            let r2 = eval_program(&rw_xs.insts, &[(0, x), (1, y)], &mut m2);
            assert_eq!(r1[2], x);
            assert_eq!(r2[2], x);
            assert_eq!(r1[5], y.wrapping_shl(4));
            assert_eq!(r2[5], y.wrapping_shl(4));
            verify_known_bits_strict(&rw_xs.insts, &rw_xs.known_bits, &r2);
        }
    }

    // Regression for Bug #2: Mixed `I64` -> `I32` -> `I64` truncating `Copy` & `KnownBits` high-32 leakage!
    let mixed_width_prog = vec![
        // v1 = Copy_i32(v0): zero-extends low 32 bits of 64-bit `v0`!
        RewriteInst::def(1, IntWidth::I32, RewriteOp::Copy(0)),
        RewriteInst::def(2, IntWidth::I64, RewriteOp::ConstInt(1)),
        // v3 = Add_i64(v1, 1): MUST use 32-bit zero-extended `v1`, NEVER unmasked 64-bit `v0`!
        RewriteInst::def(3, IntWidth::I64, RewriteOp::Add(1, 2)),
        // v4 = 0x1_0000_0003 (64-bit constant with bit 32 = 1!)
        RewriteInst::def(4, IntWidth::I64, RewriteOp::ConstInt(0x1_0000_0003)),
        // v5 = Or_i32(v0, v4): 32-bit result MUST have bit 32 = 0 in KnownBits!
        RewriteInst::def(5, IntWidth::I32, RewriteOp::Or(0, 4)),
        RewriteInst::def(6, IntWidth::I64, RewriteOp::ConstInt(32)),
        // v7 = LShr_i64(v5, 32): MUST evaluate to 0, NEVER miscompile to 1!
        RewriteInst::def(7, IntWidth::I64, RewriteOp::LShr(5, 6)),
        // v8 = Add_i32(v0_masked, v4) testing KnownBits::add disjoint-bit fast path on I32!
        RewriteInst::def(8, IntWidth::I64, RewriteOp::ConstInt(0x2_0000_0004)),
        RewriteInst::def(9, IntWidth::I32, RewriteOp::Add(4, 8)),
        RewriteInst::def(10, IntWidth::I64, RewriteOp::LShr(9, 6)),
    ];
    let rw_mixed = rewrite_function(&mixed_width_prog, 11, None);
    for &x in ADVERSARIAL_WORDS {
        let mut m1 = FxHashMap::default();
        let mut m2 = FxHashMap::default();
        let r1 = eval_program(&mixed_width_prog, &[(0, x)], &mut m1);
        let r2 = eval_program(&rw_mixed.insts, &[(0, x)], &mut m2);
        assert_eq!(r1[3], (x & 0xFFFF_FFFF) + 1);
        assert_eq!(r2[3], (x & 0xFFFF_FFFF) + 1);
        assert_eq!(r1[7], 0);
        assert_eq!(r2[7], 0);
        assert_eq!(r1[10], 0);
        assert_eq!(r2[10], 0);
        verify_known_bits_strict(&rw_mixed.insts, &rw_mixed.known_bits, &r2);
    }
}

#[test]
fn trap1_mixed_width_and_non_ssa_fuzz_500_programs() {
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    let mut next_u64 = || -> u64 {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        seed.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };

    let sample_inputs = &[
        0u64,
        1,
        0x8000_0000,
        0x0000_0001_0000_0005,
        0xFFFF_FFFF_8000_0000,
        i64::MIN as u64,
        u64::MAX,
    ];

    for _trial in 0..500 {
        let mut prog = Vec::with_capacity(24);
        // Interleave `IntWidth::I32` and `IntWidth::I64` AND occasional non-SSA redefinitions!
        for step in 0..24u32 {
            let width = if (next_u64() & 1) == 0 {
                IntWidth::I64
            } else {
                IntWidth::I32
            };
            let max_defined = (step + 2).min(12);
            let dst = if step >= 4 && (next_u64() % 5 == 0) {
                // Non-SSA overwrite of an existing register `0..max_defined`!
                (next_u64() as u32) % max_defined
            } else {
                2 + step
            };
            let pool = (2 + step).max(2);
            let a = (next_u64() as u32) % pool;
            let b = (next_u64() as u32) % pool;
            let op = match next_u64() % 15 {
                0 => {
                    let c =
                        ADVERSARIAL_WORDS[(next_u64() as usize) % ADVERSARIAL_WORDS.len()] as i64;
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
                12 => RewriteOp::AShr(a, b),
                13 => RewriteOp::load_ptr(a, 8),
                _ => {
                    prog.push(RewriteInst {
                        dst: None,
                        width,
                        op: RewriteOp::store_ptr(a, b, 8),
                    });
                    continue;
                }
            };
            prog.push(RewriteInst::def(dst, width, op));
        }

        let isas: [Option<&dyn TargetIsa>; 5] = [
            None,
            Some(&AARCH64_ISA),
            Some(&X86_64_ISA),
            Some(&NVPTX_ISA),
            Some(&RISCV64_ISA),
        ];
        let isa = isas[(_trial as usize) % isas.len()];
        let rewritten = rewrite_function(&prog, 26, isa);
        for &x in sample_inputs {
            for &y in sample_inputs {
                let mut m1 = FxHashMap::default();
                let mut m2 = FxHashMap::default();
                let r1 = eval_program(&prog, &[(0, x), (1, y)], &mut m1);
                let r2 = eval_program(&rewritten.insts, &[(0, x), (1, y)], &mut m2);
                for v in 0..26usize {
                    let v1 = r1.get(v).copied().unwrap_or(0);
                    let v2 = r2.get(v).copied().unwrap_or(0);
                    assert_eq!(
                        v1, v2,
                        "mixed-width/non-SSA fuzz mismatch on v{v} (x={x:#x}, y={y:#x})\nprog={prog:?}\nrw={:?}",
                        rewritten.insts
                    );
                }
                assert_eq!(m1, m2, "memory mismatch in mixed-width/non-SSA fuzz");
                verify_known_bits_strict(&rewritten.insts, &rewritten.known_bits, &r2);
            }
        }
    }
}

// =============================================================================================
// TRAP 2: ISA Addressing-Mode Encoding Boundaries (AArch64, x86-64, RISC-V, NVPTX)
// =============================================================================================

#[test]
fn trap2_isa_addr_mode_encoding_boundaries_and_sib_rsp_index_prohibition() {
    // 1. AArch64 unscaled LDUR/STUR (-256..=255) vs unsigned 12-bit scaled LDR/STR (0..=4095*scale):
    //    - `offset = 260, access_bytes = 8`: > 255 AND 260 % 8 != 0 -> MUST BE FALSE!
    assert!(!AARCH64_ISA.valid_base_offset(260, 8));
    assert!(AARCH64_ISA.valid_base_offset(255, 8)); // LDUR max positive
    assert!(AARCH64_ISA.valid_base_offset(256, 8)); // LDR scaled (32 * 8)
    assert!(AARCH64_ISA.valid_base_offset(-8, 8)); // LDUR negative
    assert!(AARCH64_ISA.valid_base_offset(-256, 8)); // LDUR min negative
    assert!(!AARCH64_ISA.valid_base_offset(-257, 8));
    assert!(!AARCH64_ISA.valid_base_offset(-264, 8)); // negative scaled LDR does NOT exist without writeback!
    assert!(AARCH64_ISA.valid_base_offset(4095 * 8, 8)); // 32,760 max 8B scaled LDR
    assert!(!AARCH64_ISA.valid_base_offset(4096 * 8, 8)); // 32,768 out of 12-bit range

    //    - AArch64 128-bit `V128` (`access_bytes = 16`, `ldr q0, [x0, #imm]`):
    assert!(AARCH64_ISA.valid_base_offset(-256, 16)); // LDUR Qt, [Xn, #-256]
    assert!(AARCH64_ISA.valid_base_offset(255, 16)); // LDUR Qt, [Xn, #255]
    assert!(!AARCH64_ISA.valid_base_offset(-272, 16));
    assert!(!AARCH64_ISA.valid_base_offset(264, 16)); // 264 % 8 == 0, but 264 % 16 != 0 and > 255!
    assert!(AARCH64_ISA.valid_base_offset(272, 16)); // 17 * 16
    assert!(AARCH64_ISA.valid_base_offset(65_520, 16)); // 4095 * 16 max V128 LDR
    assert!(!AARCH64_ISA.valid_base_offset(65_536, 16)); // 4096 * 16 out of range

    //    - Invalid `access_bytes` (`0`, `3`, `7`, `24`, `32`) MUST return false for ALL offsets!
    for bad_size in [0u32, 3, 7, 24, 32, u32::MAX] {
        for off in [0i64, -8, 16, 64, 255] {
            assert!(
                !AARCH64_ISA.valid_base_offset(off, bad_size),
                "AArch64 must reject invalid access_bytes={bad_size} at offset={off}"
            );
            assert!(
                !X86_64_ISA.valid_base_offset(off, bad_size),
                "x86-64 must reject invalid access_bytes={bad_size}"
            );
            assert!(
                !RISCV64_ISA.valid_base_offset(off, bad_size),
                "RISC-V must reject invalid access_bytes={bad_size}"
            );
            assert!(
                !NVPTX_ISA.valid_base_offset(off, bad_size),
                "NVPTX must reject invalid access_bytes={bad_size}"
            );
        }
        assert!(!AARCH64_ISA.supports_scaled_index(0, 0, true, bad_size));
        assert!(!X86_64_ISA.supports_scaled_index(0, 0, true, bad_size));
    }

    //    - Verify `combine_addr_mode` on AArch64 refuses `[p + 260]` and `[p - 264]` for 8B load,
    //      and refuses `[p + 264]` for 16B V128 load while folding `[p + 65520]` for 16B V128 load!
    for &(off, access, should_fold) in &[
        (260i64, 8u32, false),
        (-264, 8, false),
        (-256, 8, true),
        (256, 8, true),
        (264, 16, false),
        (65_520, 16, true),
        (65_536, 16, false),
    ] {
        let prog = vec![
            RewriteInst::def(1, IntWidth::I64, RewriteOp::ConstInt(off)),
            RewriteInst::def(2, IntWidth::I64, RewriteOp::Add(0, 1)),
        ];
        let mode = combine_addr_mode(&prog, 3, 2, access, Some(&AARCH64_ISA));
        if should_fold {
            assert_eq!(
                mode,
                AddrMode::BaseOffset {
                    base: 0,
                    offset: off
                },
                "expected AArch64 fold for offset={off}, access={access}"
            );
        } else {
            assert_eq!(
                mode,
                AddrMode::BaseOffset {
                    base: 2,
                    offset: 0
                },
                "AArch64 MUST NOT fold unencodable offset={off}, access={access}"
            );
        }
    }

    //    - AArch64 `SP` (`PhysReg(31)`) is valid as a base register, NEVER as an index register
    //      (`Rm == 31` encodes `XZR` in `[Xn, Xm, lsl #shift]`).
    assert!(AARCH64_ISA.is_valid_base_reg(aarch64_reg::SP));
    assert!(!AARCH64_ISA.is_valid_index_reg(aarch64_reg::SP));
    assert!(
        !AARCH64_ISA.valid_phys_scaled_index(Some(aarch64_reg::X0), aarch64_reg::SP, 0, 0, 8)
    );
    assert!(
        AARCH64_ISA.valid_phys_scaled_index(Some(aarch64_reg::SP), aarch64_reg::X0, 3, 0, 8)
    );

    // 2. x86-64 `disp32` signed 32-bit bounds, SIB scale `1|2|4|8` (`shift 0..=3`), and `%rsp`
    //    (`PhysReg(4)`) index-register prohibition:
    assert!(X86_64_ISA.valid_base_offset(i64::from(i32::MIN), 8));
    assert!(X86_64_ISA.valid_base_offset(i64::from(i32::MAX), 8));
    assert!(!X86_64_ISA.valid_base_offset(i64::from(i32::MIN) - 1, 8));
    assert!(!X86_64_ISA.valid_base_offset(i64::from(i32::MAX) + 1, 8));

    for shift in 0..=3u8 {
        assert!(X86_64_ISA.supports_scaled_index(shift, i64::from(i32::MIN), true, 8));
        assert!(X86_64_ISA.supports_scaled_index(shift, i64::from(i32::MAX), false, 8));
        assert!(!X86_64_ISA.supports_scaled_index(shift, i64::from(i32::MAX) + 1, true, 8));
    }
    assert!(!X86_64_ISA.supports_scaled_index(4, 0, true, 16)); // scale 16 does not exist in SIB!

    // `%rsp` (`PhysReg(4)`) is valid as SIB base, FORBIDDEN as SIB index; `%r12` (`PhysReg(12)`) is valid for both!
    assert_eq!(x86_64_reg::RSP, PhysReg(4));
    assert!(X86_64_ISA.is_valid_base_reg(x86_64_reg::RSP));
    assert!(!X86_64_ISA.is_valid_index_reg(x86_64_reg::RSP));
    assert!(X86_64_ISA.is_valid_base_reg(x86_64_reg::R12));
    assert!(X86_64_ISA.is_valid_index_reg(x86_64_reg::R12));
    assert!(!X86_64_ISA.valid_phys_scaled_index(
        Some(x86_64_reg::RAX),
        x86_64_reg::RSP,
        0,
        0,
        8
    ));
    assert!(!X86_64_ISA.valid_phys_scaled_index(None, x86_64_reg::RSP, 3, 0, 8));
    assert!(X86_64_ISA.valid_phys_scaled_index(
        Some(x86_64_reg::RSP),
        x86_64_reg::R12,
        3,
        -64,
        8
    ));

    // Verify `combine_addr_mode` falls back to unscaled `[base + shifted_reg]` when `idx << 4`
    // (`scale = 16`) is combined on x86-64 (where `scale_shift = 4` is rejected by SIB).
    let scale16_prog = vec![
        RewriteInst::def(2, IntWidth::I64, RewriteOp::ConstInt(4)),
        RewriteInst::def(3, IntWidth::I64, RewriteOp::Shl(1, 2)),
        RewriteInst::def(4, IntWidth::I64, RewriteOp::Add(0, 3)),
    ];
    assert_eq!(
        combine_addr_mode(&scale16_prog, 5, 4, 16, Some(&X86_64_ISA)),
        AddrMode::ScaledIndex {
            base: Some(0),
            index: 3,
            scale_shift: 0,
            offset: 0,
        }
    );
    assert_eq!(
        combine_addr_mode(&scale16_prog, 5, 4, 16, Some(&AARCH64_ISA)),
        AddrMode::ScaledIndex {
            base: Some(0),
            index: 1,
            scale_shift: 4,
            offset: 0,
        }
    );

    // 3. RISC-V (`Riscv64Isa`): signed 12-bit `-2048..=2047` immediate, ZERO scaled-index modes!
    assert!(RISCV64_ISA.valid_base_offset(-2048, 8));
    assert!(RISCV64_ISA.valid_base_offset(2047, 8));
    assert!(!RISCV64_ISA.valid_base_offset(-2049, 8));
    assert!(!RISCV64_ISA.valid_base_offset(2048, 8));
    for shift in 0..=4u8 {
        assert!(!RISCV64_ISA.supports_scaled_index(shift, 0, true, 8));
        assert!(!RISCV64_ISA.supports_scaled_index(shift, 0, false, 8));
    }
    assert!(!RISCV64_ISA.is_valid_index_reg(riscv64_reg::A0));
}

// =============================================================================================
// TRAP 3: Loop Back-Edge Liveness, Call-Crossing Interference, & Throwing-Call Loop Back-Edges
// =============================================================================================

#[test]
fn trap3_diamond_inside_nested_loop_back_edge_call_clobber_and_interference() {
    // CFG layout:
    //   BB0 (entry, inst 0):
    //     defines `v_outer` (`v0`) and `v_outer_fp` (`v1`, Fp64) and `v_outer_vec` (`v2`, Simd128).
    //     succs -> [BB1]
    //   BB1 (outer loop header, inst 1):
    //     reads ONLY `v_outer`, `v_outer_fp`, `v_outer_vec` at the top of the loop, defines `v3`!
    //     succs -> [BB2 (inner header), BB6 (exit)]
    //   BB2 (inner loop header, inst 2):
    //     reads `v3`, branches into diamond `[BB3, BB4]`. (`v0..v2` NOT mentioned!)
    //   BB3 (diamond then-branch, insts 3..25):
    //     defines 20 temporary GPR vregs `v4..v23`, makes a `Call` at mid-block, consumes `v4..v23`.
    //     (`v0..v2` NEVER textually mentioned in BB3!)
    //     succs -> [BB5]
    //   BB4 (diamond else-branch, inst 25):
    //     defines & uses `v24`. (`v0..v2` NEVER textually mentioned in BB4!)
    //     succs -> [BB5]
    //   BB5 (inner/outer latch, inst 26):
    //     back-edges `succs -> [BB2, BB1]`! (`v0..v2` NEVER textually mentioned in BB5!)
    //   BB6 (exit, inst 27):
    //     consumes `v3` and returns.
    let mut kinds = vec![VRegKind::Gpr64; 25];
    kinds[1] = VRegKind::Fp64;
    kinds[2] = VRegKind::Simd128;

    let mut insts = Vec::new();
    // BB0 (inst 0)
    insts.push(InstLivenessSpec::new(vec![], vec![0, 1, 2], false, false));
    // BB1 (inst 1) — ONLY place `v0, v1, v2` are read!
    insts.push(InstLivenessSpec::new(vec![0, 1, 2], vec![3], false, false));
    // BB2 (inst 2)
    insts.push(InstLivenessSpec::new(vec![3], vec![], false, false));

    // BB3 (insts 3..25): 20 temporary GPRs `v4..=v23` + `Call` while `v0..v2` are live around back-edge!
    let bb3_start = insts.len();
    for t in 4..14u32 {
        insts.push(InstLivenessSpec::new(vec![], vec![t], false, false));
    }
    let call_inst_idx = insts.len();
    insts.push(InstLivenessSpec::new((4..14).collect(), vec![], true, false));
    for t in 14..24u32 {
        insts.push(InstLivenessSpec::new(vec![], vec![t], false, false));
    }
    insts.push(InstLivenessSpec::new((14..24).collect(), vec![], false, false));
    let bb3_len = insts.len() - bb3_start;

    // BB4 (else branch)
    let bb4_start = insts.len();
    insts.push(InstLivenessSpec::new(vec![3], vec![24], false, false));
    insts.push(InstLivenessSpec::new(vec![24], vec![], false, false));
    let bb4_len = insts.len() - bb4_start;

    // BB5 (latch with back-edges to BB2 and BB1!)
    let bb5_start = insts.len();
    insts.push(InstLivenessSpec::new(vec![], vec![], false, false));
    let latch_inst_idx = bb5_start as u32;

    // BB6 (exit)
    let bb6_start = insts.len();
    insts.push(InstLivenessSpec::new(vec![3], vec![], false, false));

    let blocks = vec![
        CfgBlock {
            start_inst: 0,
            inst_len: 1,
            succs: vec![1],
            is_eh_pad: false,
        },
        CfgBlock {
            start_inst: 1,
            inst_len: 1,
            succs: vec![2, 6],
            is_eh_pad: false,
        },
        CfgBlock {
            start_inst: 2,
            inst_len: 1,
            succs: vec![3, 4],
            is_eh_pad: false,
        },
        CfgBlock {
            start_inst: bb3_start,
            inst_len: bb3_len,
            succs: vec![5],
            is_eh_pad: false,
        },
        CfgBlock {
            start_inst: bb4_start,
            inst_len: bb4_len,
            succs: vec![5],
            is_eh_pad: false,
        },
        CfgBlock {
            start_inst: bb5_start,
            inst_len: 1,
            succs: vec![2, 1],
            is_eh_pad: false,
        },
        CfgBlock {
            start_inst: bb6_start,
            inst_len: 1,
            succs: vec![],
            is_eh_pad: false,
        },
    ];

    let seq = analyze_cfg_liveness_with_backend(&blocks, &insts, &kinds, &SequentialBackend);
    let par = analyze_cfg_liveness_with_backend(
        &blocks,
        &insts,
        &kinds,
        &ParallelCpuBackend::with_threads_and_grain(4, 2),
    );
    assert_eq!(seq.intervals, par.intervals);

    // Every loop-carried outer variable `v0, v1, v2` MUST be live across BB2, BB3, BB4, BB5
    // AND marked `crosses_call == true` because of the `Call` inside BB3!
    for v in 0..=2u32 {
        for b_idx in [2usize, 3, 4, 5] {
            assert!(
                seq.block_live_in[b_idx].contains(v as usize),
                "v{v} must be live-in at loop body block BB{b_idx}"
            );
            assert!(
                seq.block_live_out[b_idx].contains(v as usize),
                "v{v} must be live-out at loop body block BB{b_idx}"
            );
        }
        assert!(seq.inst_live_out[call_inst_idx].contains(v as usize));
        let iv = seq.intervals[v as usize].expect("loop-carried vreg interval");
        assert_eq!(iv.start, 0);
        assert_eq!(
            iv.end, latch_inst_idx,
            "v{v} interval must span through loop latch BB5"
        );
        assert!(
            iv.crosses_call,
            "loop-carried v{v} MUST be marked crosses_call due to Call in BB3!"
        );
    }

    for isa in [
        &AARCH64_ISA as &dyn TargetIsa,
        &X86_64_ISA,
        &NVPTX_ISA,
        &RISCV64_ISA,
    ] {
        let plan = allocate_registers(isa, &seq);
        plan.verify(isa, &seq, EhPadPolicy::CalleeSavedOrSpill)
            .unwrap_or_else(|e| panic!("loop back-edge regalloc verify failed on {}: {e}", isa.name()));

        // `v0` (loop-carried GPR across Call in BB3) MUST get a callee-saved GPR (or spill),
        // NEVER a caller-saved GPR and NEVER colliding with any of BB3's 20 temporaries `v4..v23`!
        let loc0 = plan.loc_of(0).unwrap();
        if let PhysLoc::Gpr(r0) = loc0 {
            assert!(
                isa.callee_saved_gprs().contains(&r0),
                "{}: loop-carried v0 placed in caller-saved {r0:?} — would be destroyed on iteration 2!",
                isa.name()
            );
        }
        for t in 4..24u32 {
            assert_ne!(
                plan.loc_of(t),
                Some(loc0),
                "{}: BB3 temp v{t} collided with loop-carried v0 ({loc0:?})",
                isa.name()
            );
        }
    }
}

#[test]
fn trap3_throwing_call_redefining_ehpad_live_vreg_in_loop_and_verify_pool_guard() {
    // Regression for Bug #4:
    //   int v0 = 0;
    //   try {
    //       while (true) {
    //           // BB1:
    //           v0 = may_throw(); // if iteration 2 throws, BB3 (EhPad) reads iteration 1's `v0`!
    //           // BB2:
    //           int t1..t10 = ...; // MUST NOT clobber `v0` across BB2 -> BB1 back-edge!
    //       }
    //   } catch (...) { return v0; }
    let kinds = vec![VRegKind::Gpr64; 12];
    let insts = vec![
        // BB0 (inst 0): v0 = 0
        InstLivenessSpec::new(vec![], vec![0], false, false),
        // BB1 (inst 1): v0 = may_throw() (is_call = true, defs = [0]!)
        InstLivenessSpec::new(vec![], vec![0], true, false),
        // BB2 (insts 2..4): define & consume 10 callee-saved-pressuring temps `v1..=v10`, then loop back to BB1!
        InstLivenessSpec::new(vec![], (1..=10).collect(), false, false),
        InstLivenessSpec::new((1..=10).collect(), vec![11], false, false),
        // BB3 (insts 4..6): EhPad reading `v0`!
        InstLivenessSpec::new(vec![], vec![], false, true),
        InstLivenessSpec::new(vec![0], vec![], false, false),
    ];
    let blocks = vec![
        CfgBlock {
            start_inst: 0,
            inst_len: 1,
            succs: vec![1],
            is_eh_pad: false,
        },
        CfgBlock {
            start_inst: 1,
            inst_len: 1,
            succs: vec![2, 3],
            is_eh_pad: false,
        },
        CfgBlock {
            start_inst: 2,
            inst_len: 2,
            succs: vec![1], // back-edge to BB1!
            is_eh_pad: false,
        },
        CfgBlock {
            start_inst: 4,
            inst_len: 2,
            succs: vec![],
            is_eh_pad: true,
        },
    ];

    let live = analyze_cfg_liveness(&blocks, &insts, &kinds);
    assert!(
        live.block_live_in[1].contains(0),
        "v0 MUST be live-in at BB1 because v0 = may_throw() can throw before writing v0!"
    );
    assert!(
        live.block_live_out[2].contains(0) && live.block_live_in[2].contains(0),
        "v0 MUST remain live across BB2 -> BB1 back-edge!"
    );
    let iv0 = live.intervals[0].unwrap();
    assert!(iv0.crosses_call);
    assert!(iv0.live_into_eh_pad);
    assert_eq!(iv0.end, 5);

    for isa in [&AARCH64_ISA as &dyn TargetIsa, &X86_64_ISA] {
        let plan = allocate_registers(isa, &live);
        plan.verify(isa, &live, EhPadPolicy::CalleeSavedOrSpill)
            .expect("throwing-call loop EhPad regalloc verify");
        let loc0 = plan.loc_of(0).unwrap();
        for t in 1..=10u32 {
            assert_ne!(
                plan.loc_of(t),
                Some(loc0),
                "{}: BB2 temp v{t} overwrote EhPad-live loop variable v0!",
                isa.name()
            );
        }
    }

    // Regression for Bug #5a: `RegAllocPlan::verify` MUST reject reserved architectural registers
    // (`RSP`, `RBP`, `SP`, `FP`, `LR`) and `d8..d15` on `Simd128` even in leaf functions!
    let leaf_insts = vec![
        InstLivenessSpec::new(vec![], vec![0, 1], false, false),
        InstLivenessSpec::new(vec![0, 1], vec![], false, false),
    ];
    let leaf_blocks = vec![CfgBlock {
        start_inst: 0,
        inst_len: 2,
        succs: vec![],
        is_eh_pad: false,
    }];
    let leaf_live = analyze_cfg_liveness(
        &leaf_blocks,
        &leaf_insts,
        &[VRegKind::Gpr64, VRegKind::Simd128],
    );
    let bad_x86 = RegAllocPlan {
        locs: vec![
            Some(PhysLoc::Gpr(x86_64_reg::RSP)),
            Some(PhysLoc::FpSimd(x86_64_reg::XMM8)),
        ],
        used_callee_gprs: vec![],
        used_callee_fprs: vec![],
        spill_words: 0,
        has_v128_spills: false,
    };
    assert!(
        bad_x86
            .verify(&X86_64_ISA, &leaf_live, EhPadPolicy::CalleeSavedOrSpill)
            .is_err(),
        "verify() must reject reserved %rsp!"
    );

    let bad_arm_q8 = RegAllocPlan {
        locs: vec![
            Some(PhysLoc::Gpr(aarch64_reg::X9)),
            Some(PhysLoc::FpSimd(aarch64_reg::V8)),
        ],
        used_callee_gprs: vec![],
        used_callee_fprs: vec![aarch64_reg::V8],
        spill_words: 0,
        has_v128_spills: false,
    };
    assert!(
        bad_arm_q8
            .verify(&AARCH64_ISA, &leaf_live, EhPadPolicy::CalleeSavedOrSpill)
            .is_err(),
        "verify() must reject Simd128 in partially-saved v8/d8!"
    );
}

// =============================================================================================
// TRAP 4: x86-64 `%rsp` 16-Byte Call Alignment Parity, `K = 0..=5` Odd/Even Callee-Saved Pushes,
//         16B `Simd128` & `align = 16` `%rbp` Offsets, & DWARF `.eh_frame` CFA / Push Verification
// =============================================================================================

#[test]
fn trap4_x86_64_rsp_alignment_parity_k0_to_k5_pushes_simd128_slots_and_dwarf_cfa() {
    let all_callee_gprs = X86_64_ISA.callee_saved_gprs();
    assert_eq!(all_callee_gprs.len(), 5);

    for k_callee in 0..=5usize {
        for n_simd_spills in 0..=3u32 {
            for n_gpr_spills in 0..=3u32 {
                for outgoing_arg_words in [0u32, 1, 2, 3] {
                    for is_variadic in [false, true] {
                        // Interleave 8B GPR spills BEFORE and AFTER 16B `Simd128` spills to
                        // stress odd-word padding before 2-word aligned vector spills!
                        let mut locs = Vec::new();
                        let mut spill_words = 0u32;
                        let mut has_v128_spills = false;
                        let mut recorded_spills: Vec<(u32, u32, bool)> = Vec::new();

                        let mut g_rem = n_gpr_spills;
                        let mut s_rem = n_simd_spills;
                        while g_rem > 0 || s_rem > 0 {
                            if g_rem > 0 {
                                let slot = spill_words;
                                spill_words += 1;
                                locs.push(Some(PhysLoc::Spill { slot, words: 1 }));
                                recorded_spills.push((slot, 1, false));
                                g_rem -= 1;
                            }
                            if s_rem > 0 {
                                if spill_words % 2 != 0 {
                                    spill_words += 1;
                                }
                                let slot = spill_words;
                                spill_words += 2;
                                has_v128_spills = true;
                                locs.push(Some(PhysLoc::Spill { slot, words: 2 }));
                                recorded_spills.push((slot, 2, true));
                                s_rem -= 1;
                            }
                        }

                        let used_callee_gprs = all_callee_gprs[..k_callee].to_vec();
                        let reg_plan = RegAllocPlan {
                            locs,
                            used_callee_gprs: used_callee_gprs.clone(),
                            used_callee_fprs: vec![],
                            spill_words,
                            has_v128_spills,
                        };

                        let stack_slots = vec![
                            StackSlotSpec::new(4, 4),
                            StackSlotSpec::new(16, 16),
                            StackSlotSpec::new(12, 8),
                            StackSlotSpec::new(32, 16),
                        ];

                        let frame = plan_stack_frame(
                            &X86_64_ISA,
                            &reg_plan,
                            &FrameRequest {
                                stack_slots,
                                outgoing_arg_words,
                                has_calls: true,
                                is_variadic,
                                ..FrameRequest::default()
                            },
                        );

                        // 1. Hardware `%rsp` parity trace from `CFA % 16 == 0`:
                        //    - `callq` pushes 8B RIP -> `entry_rsp = CFA - 8` (`≡ 8 mod 16`)
                        //    - `push %rbp` -> `rbp = CFA - 16` (`≡ 0 mod 16`)
                        //    - `K` pushes -> `rsp_after_pushes = CFA - 16 - 8*K`
                        //    - `sub $sub_sp_bytes, %rsp` -> `final_rsp = CFA - 16 - 8*K - sub_sp_bytes`
                        let pushed_bytes = 16 + (k_callee as u32) * 8;
                        assert_eq!(
                            pushed_bytes + frame.sub_sp_bytes,
                            frame.total_frame_size,
                            "K={k_callee}: 16 + 8*K + sub_sp_bytes must equal total_frame_size"
                        );
                        assert_eq!(
                            frame.total_frame_size % 16,
                            0,
                            "K={k_callee}: post-prologue %rsp must be 16-byte aligned before callq!"
                        );
                        // Odd K -> `8*K ≡ 8 (mod 16)` -> `sub_sp_bytes` MUST be `≡ 8 (mod 16)`!
                        // Even K -> `8*K ≡ 0 (mod 16)` -> `sub_sp_bytes` MUST be `≡ 0 (mod 16)`!
                        assert_eq!(
                            frame.sub_sp_bytes % 16,
                            if k_callee % 2 == 1 { 8 } else { 0 },
                            "K={k_callee}: sub_sp_bytes ({}) parity mismatch!",
                            frame.sub_sp_bytes
                        );

                        // Collect all CFA-relative byte intervals `[lo, hi)` in `[-total_frame_size .. 0)`
                        // to prove zero overlap across every region in the frame!
                        let total_i32 = frame.total_frame_size as i32;
                        let cfa_of_rsp = -total_i32;
                        let mut regions: Vec<(&'static str, i32, i32)> = Vec::new();
                        regions.push(("return_rip", -8, 0));
                        regions.push(("saved_rbp", -16, -8));

                        // 2. Saved callee-saved GPRs match exact `push` order `RBP - 8*(i+1) = CFA - 24 - 8*i`!
                        assert_eq!(frame.saved_callee_gprs.len(), k_callee);
                        for (i, slot) in frame.saved_callee_gprs.iter().enumerate() {
                            let expected_fp = -8 * ((i as i32) + 1);
                            let expected_cfa = -24 - 8 * (i as i32);
                            assert_eq!(slot.reg, used_callee_gprs[i]);
                            assert_eq!(slot.fp_offset, expected_fp);
                            assert_eq!(slot.cfa_offset, expected_cfa);
                            assert_eq!(cfa_of_rsp + (slot.sp_offset as i32), expected_cfa);
                            regions.push(("callee_gpr", expected_cfa, expected_cfa + 8));
                        }

                        // 3. Every 16B `Simd128` spill slot lands at `%rbp`, `%rsp`, and `CFA` offsets divisible by 16!
                        for &(slot, words, is_simd) in &recorded_spills {
                            let off = frame.spill_offset(slot, words);
                            assert_eq!(off.cfa_offset, off.fp_offset - 16);
                            assert_eq!(cfa_of_rsp + (off.sp_offset as i32), off.cfa_offset);
                            if is_simd {
                                assert_eq!(off.size, 16);
                                assert_eq!(
                                    off.fp_offset % 16,
                                    0,
                                    "K={k_callee}: Simd128 fp_offset {} not 16B aligned!",
                                    off.fp_offset
                                );
                                assert_eq!(off.sp_offset % 16, 0);
                                assert_eq!(off.cfa_offset % 16, 0);
                            } else {
                                assert_eq!(off.size, 8);
                                assert_eq!(off.fp_offset % 8, 0);
                            }
                            regions.push((
                                "spill",
                                off.cfa_offset,
                                off.cfa_offset + (off.size as i32),
                            ));
                        }

                        // 4. Every `align = 16` named `StackSlot` lands at `%rbp`, `%rsp`, and `CFA` offsets divisible by 16!
                        for named in &frame.named_slot_offsets {
                            assert_eq!(named.cfa_offset, named.fp_offset - 16);
                            assert_eq!(cfa_of_rsp + (named.sp_offset as i32), named.cfa_offset);
                            assert_eq!(
                                named.fp_offset.rem_euclid(named.align as i32),
                                0,
                                "K={k_callee}: named slot align={} has unaligned fp_offset={}",
                                named.align,
                                named.fp_offset
                            );
                            if named.align == 16 {
                                assert_eq!(named.sp_offset % 16, 0);
                                assert_eq!(named.cfa_offset % 16, 0);
                            }
                            regions.push((
                                "named_slot",
                                named.cfa_offset,
                                named.cfa_offset + (named.size as i32),
                            ));
                        }

                        // 5. Variadic save area XMM block is 16B aligned and disjoint.
                        if let Some(va) = frame.variadic_save_area {
                            assert_eq!(va.fp_simd_fp_offset % 16, 0);
                            assert_eq!(va.fp_simd_sp_offset % 16, 0);
                            let va_cfa = va.gpr_fp_offset - 16;
                            assert_eq!(cfa_of_rsp + (va.gpr_sp_offset as i32), va_cfa);
                            regions.push(("variadic", va_cfa, va_cfa + (va.total_bytes as i32)));
                        }

                        // 6. Outgoing call argument region `[RSP .. RSP + outgoing_args_size)`.
                        if frame.outgoing_args_size > 0 {
                            regions.push((
                                "outgoing_args",
                                cfa_of_rsp,
                                cfa_of_rsp + (frame.outgoing_args_size as i32),
                            ));
                        }

                        // Verify every region stays within `[-total_frame_size .. 0]` and zero pairs overlap!
                        for i in 0..regions.len() {
                            let (na, la, ha) = regions[i];
                            assert!(
                                la >= cfa_of_rsp && ha <= 0 && la < ha,
                                "K={k_callee}: region {na} [{la}..{ha}) out of frame [{cfa_of_rsp}..0)"
                            );
                            for &(nb, lb, hb) in &regions[(i + 1)..] {
                                assert!(
                                    ha <= lb || hb <= la,
                                    "K={k_callee}: frame regions {na} [{la}..{ha}) and {nb} [{lb}..{hb}) overlap!"
                                );
                            }
                        }

                        // 7. Synthesize DWARF `.eh_frame` FDE (including `frame_alloc: 0` when `sub_sp_bytes == 0`!)
                        //    and decode the emitted CFA instructions to verify exact match with push layout!
                        let saves_end = 4 + (k_callee as u32) * 2;
                        let alloc_end = if frame.sub_sp_bytes == 0 {
                            0 // Emitters omit `sub $0, %rsp`!
                        } else {
                            saves_end + 7
                        };
                        let prologue = PrologueOffsets {
                            fp_save: 1,
                            fp_setup: 4,
                            callee_saves: if k_callee > 0 { saves_end } else { 0 },
                            frame_alloc: alloc_end,
                        };
                        let eh_plan = frame
                            .to_eh_unwind_plan(&X86_64_ISA, "_Z15trap4_x86_framev", 64, prologue)
                            .unwrap_or_else(|e| {
                                panic!(
                                    "K={k_callee}, sub_sp={}: to_eh_unwind_plan failed: {e}",
                                    frame.sub_sp_bytes
                                )
                            })
                            .expect("x86-64 produces FrameUnwindPlan");

                        let mut builder = EhFrameBuilder::new(eh_plan.arch);
                        builder.add_function(&eh_plan).expect("emit x86-64 FDE");
                        let sec = builder.finish(false);
                        let parsed = parse_eh_frame(&sec.bytes, 0, 1).expect("parse .eh_frame");
                        assert_eq!(parsed.fdes.len(), 1);
                        let cie = &parsed.cies[0];
                        let fde_ops = CfaInstruction::decode_all(
                            &sec.bytes[parsed.fdes[0].instructions.clone()],
                            cie.code_align,
                            cie.data_align,
                        )
                        .expect("decode FDE CFA stream");

                        // Verify `%rbp` (DWARF reg 6) is anchored at `CFA - 16`, `DefCfaRegister(6)` is active,
                        // and every pushed callee-saved GPR `i` has `CfaInstruction::Offset { reg, cfa_offset: -24 - 8*i }`!
                        assert!(fde_ops.contains(&CfaInstruction::Offset {
                            reg: 6,
                            cfa_offset: -16
                        }));
                        assert!(fde_ops.contains(&CfaInstruction::DefCfaRegister(6)));
                        for (i, &reg) in used_callee_gprs.iter().enumerate() {
                            let dw = X86_64_ISA.dwarf_gpr_regnum(reg).unwrap();
                            let expected_cfa_off = -24 - 8 * (i as i64);
                            assert!(
                                fde_ops.contains(&CfaInstruction::Offset {
                                    reg: dw,
                                    cfa_offset: expected_cfa_off,
                                }),
                                "K={k_callee}: missing DWARF .cfi_offset for {reg:?} (dw={dw}) at {expected_cfa_off} in {fde_ops:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn misaligned_code_padding_aligns_risc_4byte_nops_on_4byte_boundaries() {
    // Regression for Bug #6: if function 0 has non-4B raw byte length (e.g. 2B inline data) and
    // function 1 has `align = 16`, 4-byte AArch64/RISC-V NOP words must sit on 4B section offsets.
    let funcs = vec![
        CompiledFunction {
            name: "f0".to_string(),
            align: 4,
            code: vec![0xAA, 0xBB],
            relocs: vec![],
            unwind: None,
        },
        CompiledFunction {
            name: "f1".to_string(),
            align: 16,
            code: 0xD65F_03C0u32.to_le_bytes().to_vec(),
            relocs: vec![],
            unwind: None,
        },
    ];
    let assembled = assemble_module_artifacts(&AARCH64_ISA, None, funcs).expect("assemble");
    assert_eq!(assembled.func_text_offsets, vec![0, 16]);
    assert_eq!(&assembled.combined_text[0..4], &[0xAA, 0xBB, 0x00, 0x00]);
    for off in [4usize, 8, 12] {
        assert_eq!(
            &assembled.combined_text[off..off + 4],
            &0xD503_201Fu32.to_le_bytes()
        );
    }
}

#![forbid(unsafe_code)]

use gpucc_algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_codegen::isa::{
    AARCH64_ISA, FrameModel, NVPTX_ISA, PhysReg, RISCV64_ISA, TargetIsa, VRegKind, X86_64_ISA,
    X86_64Isa, aarch64_reg, x86_64_reg,
};
use gpucc_codegen::regalloc::{
    CfgBlock, EhPadPolicy, FrameRequest, InstLivenessSpec, PhysLoc, StackSlotSpec,
    allocate_registers, allocate_registers_with_policy, analyze_cfg_liveness,
    analyze_cfg_liveness_with_backend, plan_stack_frame,
};
use gpucc_ehframe::{EhFrameBuilder, PrologueOffsets, parse_eh_frame};

#[test]
fn isa_descriptors_validate_and_match_abi_specs() {
    let isas: [&dyn TargetIsa; 5] = [
        &AARCH64_ISA,
        &X86_64_ISA,
        &X86_64Isa::callee_only_gprs(),
        &NVPTX_ISA,
        &RISCV64_ISA,
    ];
    for isa in isas {
        isa.validate()
            .unwrap_or_else(|e| panic!("ISA {} failed validation: {e}", isa.name()));
        assert_eq!(isa.stack_alignment(), 16);
    }

    // AAPCS64 checks: `x9..x15` caller GPRs, `x19..x28` callee GPRs, `x16/x17` scratch,
    // `d8..d15` 64-bit callee FP, ZERO 128-bit callee-saved SIMD registers!
    assert_eq!(AARCH64_ISA.caller_saved_gprs().len(), 7);
    assert_eq!(AARCH64_ISA.callee_saved_gprs().len(), 10);
    assert_eq!(
        AARCH64_ISA.scratch_gprs(),
        &[aarch64_reg::IP0, aarch64_reg::IP1]
    );
    assert_eq!(AARCH64_ISA.callee_saved_f64().len(), 8);
    assert!(
        AARCH64_ISA.callee_saved_v128().is_empty(),
        "AAPCS64 only preserves low 64 bits d8..d15, NEVER upper 64 bits of q8..q15!"
    );
    assert_eq!(AARCH64_ISA.dwarf_fp_reg(), Some(29));
    assert_eq!(AARCH64_ISA.dwarf_ra_reg(), Some(30));
    assert_eq!(AARCH64_ISA.dwarf_sp_reg(), Some(31));
    assert_eq!(AARCH64_ISA.dwarf_fp_simd_regnum(aarch64_reg::V8), Some(72));
    assert_eq!(AARCH64_ISA.dwarf_fp_simd_regnum(aarch64_reg::V15), Some(79));

    // SysV AMD64 checks: `%rbx, %r12..%r15` callee-saved, `%r10/%r11` scratch,
    // ALL `%xmm0..%xmm15` caller-saved, DWARF `%rbp = 6`, `RA = 16`, `%rbx = 3`.
    assert_eq!(
        X86_64_ISA.callee_saved_gprs(),
        &[
            x86_64_reg::RBX,
            x86_64_reg::R12,
            x86_64_reg::R13,
            x86_64_reg::R14,
            x86_64_reg::R15,
        ]
    );
    assert_eq!(
        X86_64_ISA.scratch_gprs(),
        &[x86_64_reg::R10, x86_64_reg::R11]
    );
    assert!(X86_64_ISA.callee_saved_f64().is_empty());
    assert!(X86_64_ISA.callee_saved_v128().is_empty());
    assert_eq!(X86_64_ISA.dwarf_fp_reg(), Some(6));
    assert_eq!(X86_64_ISA.dwarf_sp_reg(), Some(7));
    assert_eq!(X86_64_ISA.dwarf_ra_reg(), Some(16));
    assert_eq!(X86_64_ISA.dwarf_gpr_regnum(x86_64_reg::RBX), Some(3));
    assert_eq!(X86_64_ISA.dwarf_gpr_regnum(x86_64_reg::RBP), Some(6));
}

#[test]
fn aapcs64_v128_live_across_call_never_uses_q8_q15_and_spills_16b_aligned() {
    // v0..v3: Simd128 live across a call -> MUST spill to 16-byte aligned 2-word slots, NEVER q8..q15!
    // v4..v7: Fp64 scalar floats live across the same call -> SHOULD use d8..d15!
    // v8..v11: Simd128 NOT crossing any call -> SHOULD use caller-saved v18..v31 with zero spills!
    // v12: Gpr64 live across the call -> SHOULD use x19!
    let vreg_kinds = vec![
        VRegKind::Simd128, // v0 (crosses call)
        VRegKind::Simd128, // v1 (crosses call)
        VRegKind::Simd128, // v2 (crosses call)
        VRegKind::Simd128, // v3 (crosses call)
        VRegKind::Fp64,    // v4 (crosses call -> d8..d15)
        VRegKind::Fp64,    // v5 (crosses call -> d8..d15)
        VRegKind::Fp64,    // v6 (crosses call -> d8..d15)
        VRegKind::Fp64,    // v7 (crosses call -> d8..d15)
        VRegKind::Simd128, // v8 (post-call local -> v18..v31)
        VRegKind::Simd128, // v9 (post-call local -> v18..v31)
        VRegKind::Simd128, // v10 (post-call local -> v18..v31)
        VRegKind::Simd128, // v11 (post-call local -> v18..v31)
        VRegKind::Gpr64,   // v12 (crosses call -> x19)
    ];

    let insts = vec![
        // inst 0: define call-crossing v0..v7 and v12
        InstLivenessSpec::new(vec![], vec![0, 1, 2, 3, 4, 5, 6, 7, 12], false, false),
        // inst 1: subroutine call clobbering caller-saved regs and upper 64 bits of q8..q15!
        InstLivenessSpec::new(vec![], vec![], true, false),
        // inst 2: define non-call-crossing Simd128 v8..v11
        InstLivenessSpec::new(vec![], vec![8, 9, 10, 11], false, false),
        // inst 3: consume all v0..v12
        InstLivenessSpec::new((0..=12).collect(), vec![], false, false),
    ];
    let blocks = vec![CfgBlock {
        start_inst: 0,
        inst_len: insts.len(),
        succs: vec![],
        is_eh_pad: false,
    }];

    let liveness = analyze_cfg_liveness(&blocks, &insts, &vreg_kinds);
    let plan = allocate_registers(&AARCH64_ISA, &liveness);
    plan.verify(&AARCH64_ISA, &liveness, EhPadPolicy::CalleeSavedOrSpill)
        .expect("RegAllocPlan formal verification failed");

    // 1. Every call-crossing Simd128 (v0..v3) MUST be spilled to an even 2-word slot (NEVER v8..v15!).
    for v in 0..=3u32 {
        match plan.loc_of(v) {
            Some(PhysLoc::Spill { slot, words }) => {
                assert_eq!(words, 2, "Simd128 must occupy 2 8-byte spill words");
                assert_eq!(slot % 2, 0, "Simd128 spill slot {slot} must be even (16B aligned)");
            }
            other => panic!(
                "AAPCS64 Simd128 v{v} live across call MUST spill (q8..q15 upper 64 bits are clobbered!), got {other:?}"
            ),
        }
    }

    // 2. Every call-crossing scalar Fp64 (v4..v7) gets a callee-saved d8..d15 register!
    for v in 4..=7u32 {
        match plan.loc_of(v) {
            Some(PhysLoc::FpSimd(reg)) => {
                assert!(
                    (8..=15).contains(&reg.0),
                    "Fp64 v{v} live across call expected d8..d15, got {reg:?}"
                );
            }
            other => panic!("Fp64 v{v} live across call expected d8..d15, got {other:?}"),
        }
    }

    // 3. Non-call-crossing Simd128 (v8..v11) get caller-saved v18..v31 registers without spilling!
    for v in 8..=11u32 {
        match plan.loc_of(v) {
            Some(PhysLoc::FpSimd(reg)) => {
                assert!(
                    (18..=31).contains(&reg.0),
                    "local Simd128 v{v} expected caller-saved v18..v31, got {reg:?}"
                );
            }
            other => panic!("local Simd128 v{v} expected caller-saved v18..v31, got {other:?}"),
        }
    }

    // 4. Verify FramePlan guarantees 16-byte SP alignment for every Simd128 spill slot and valid DWARF FDE!
    let frame = plan_stack_frame(
        &AARCH64_ISA,
        &plan,
        &FrameRequest {
            has_calls: true,
            outgoing_arg_words: 1,
            ..FrameRequest::default()
        },
    );
    assert_eq!(frame.total_frame_size % 16, 0);
    for v in 0..=3u32 {
        if let Some(PhysLoc::Spill { slot, words }) = plan.loc_of(v) {
            let off = frame.spill_offset(slot, words);
            assert_eq!(
                off.sp_offset % 16,
                0,
                "AArch64 Simd128 spill sp_offset {} must be 16-byte aligned",
                off.sp_offset
            );
            assert_eq!(off.cfa_offset % 16, 0);
        }
    }

    let eh_plan = frame
        .to_eh_unwind_plan(
            &AARCH64_ISA,
            "_Z16test_aapcs64_v128v",
            64,
            PrologueOffsets {
                frame_alloc: 4,
                fp_save: 8,
                fp_setup: 12,
                callee_saves: 32,
            },
        )
        .expect("valid AArch64 FrameUnwindPlan")
        .expect("AArch64 has DWARF EhArch");
    assert_eq!(eh_plan.saved_gprs.len(), 1);
    assert_eq!(eh_plan.saved_fprs.len(), 4);
    assert!(eh_plan.saved_fprs.iter().all(|&(dw, _)| (72..=79).contains(&dw)));
}

#[test]
fn ehpad_unwind_live_vregs_preserved_on_aarch64_and_x86_64() {
    // Adversarial C++ RAII + try/catch CFG:
    // BB0 (entry):
    //   inst 0: defines v0..v11 (12 Gpr64 values, exceeding both x86-64's 5 and AArch64's 10 callee GPRs!),
    //           v12 (Fp64), v13 (Simd128), and v14 (Gpr64 alignas(64) RAII base ptr).
    //   succs -> [BB1 (try block)]
    // BB1 (try block with TWO throwing calls and a mid-block overwrite of v14!):
    //   inst 1: call may_throw_1()   <-- if this throws, BB3 (EhPad) reads the ORIGINAL v14 from BB0!
    //   inst 2: v14_redef? No, SSA v15 = op(v0); v16 = local non-EhPad temp used before call 2
    //   inst 3: v17 = local temp defined & consumed strictly after call, never entering EhPad -> CAN use caller GPR!
    //   succs -> [BB2 (normal return), BB3 (EhPad)]
    // BB2 (normal exit):
    //   inst 4: ret using v17
    // BB3 (EhPad landing pad):
    //   inst 5: is_eh_pad = true (clobbers x0/x1 on AArch64, %rax/%rdx on x86-64!)
    //   inst 6: cleanup/catch reads ALL of v0..=v14!
    let mut vreg_kinds = vec![VRegKind::Gpr64; 18];
    vreg_kinds[12] = VRegKind::Fp64;
    vreg_kinds[13] = VRegKind::Simd128;

    // Also test mid-block overwrite of v15 after a throwing call in BB1 while BB3 (EhPad) reads v15!
    let insts = vec![
        // BB0 inst 0: define v0..=15
        InstLivenessSpec::new(vec![], (0..=15).collect(), false, false),
        // BB1 inst 1: throwing call #1 (if it throws, jumps to BB3 where v0..=15 are all read!)
        InstLivenessSpec::new(vec![], vec![], true, false),
        // BB1 inst 2: overwrite v15 on the normal path AFTER call #1, and define short-lived v16, v17!
        InstLivenessSpec::new(vec![0], vec![15, 16, 17], false, false),
        // BB1 inst 3: consume v15, v16 before normal exit
        InstLivenessSpec::new(vec![15, 16], vec![], false, false),
        // BB2 inst 4: normal return consuming v17
        InstLivenessSpec::new(vec![17], vec![], false, false),
        // BB3 inst 5: EhPad entry
        InstLivenessSpec::new(vec![], vec![], false, true),
        // BB3 inst 6: catch/RAII destructor reading v0..=15!
        InstLivenessSpec::new((0..=15).collect(), vec![], false, false),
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
            inst_len: 3,
            succs: vec![2, 3],
            is_eh_pad: false,
        },
        CfgBlock {
            start_inst: 4,
            inst_len: 1,
            succs: vec![],
            is_eh_pad: false,
        },
        CfgBlock {
            start_inst: 5,
            inst_len: 2,
            succs: vec![],
            is_eh_pad: true,
        },
    ];

    let liveness = analyze_cfg_liveness(&blocks, &insts, &vreg_kinds);

    // Crucially: v15 was overwritten at inst 2 AFTER throwing call inst 1, yet BB3 reads v15!
    // Mid-block call->EhPad liveness MUST keep v15 live across inst 0..1 and mark v0..=15 `live_into_eh_pad`!
    for v in 0..=15u32 {
        let iv = liveness.intervals[v as usize].expect("v0..=15 must have live intervals");
        assert!(
            iv.live_into_eh_pad,
            "v{v} is read inside EhPad BB3 and must have live_into_eh_pad == true"
        );
        assert!(
            iv.crosses_call,
            "v{v} crosses throwing call inst 1 into EhPad BB3"
        );
    }
    let iv17 = liveness.intervals[17].unwrap();
    assert!(!iv17.live_into_eh_pad);
    assert!(!iv17.crosses_call);

    for isa in [&AARCH64_ISA as &dyn TargetIsa, &X86_64_ISA as &dyn TargetIsa] {
        // Mode 1: CalleeSavedOrSpill
        let plan =
            allocate_registers_with_policy(isa, &liveness, EhPadPolicy::CalleeSavedOrSpill);
        plan.verify(isa, &liveness, EhPadPolicy::CalleeSavedOrSpill)
            .unwrap_or_else(|e| panic!("{} EhPad verify failed: {e}", isa.name()));

        for v in 0..=15u32 {
            let loc = plan.loc_of(v).unwrap();
            match loc {
                PhysLoc::Gpr(r) => {
                    assert!(
                        isa.callee_saved_gprs().contains(&r),
                        "{}: EhPad-live GPR v{v} placed in caller-clobbered {r:?}!",
                        isa.name()
                    );
                }
                PhysLoc::FpSimd(r) => {
                    assert_eq!(v, 12, "only scalar Fp64 v12 can ever sit in callee FpSimd");
                    assert!(
                        isa.callee_saved_f64().contains(&r),
                        "{}: EhPad-live Fp64 v12 placed in unwind-clobbered {r:?}!",
                        isa.name()
                    );
                }
                PhysLoc::Spill { slot, words } => {
                    if v == 13 {
                        assert_eq!(words, 2);
                        assert_eq!(slot % 2, 0);
                    } else {
                        assert_eq!(words, 1);
                    }
                }
            }
        }

        // On x86-64, `%xmm0..%xmm15` have ZERO callee-saved registers, so BOTH Fp64 (v12) and
        // Simd128 (v13) live into EhPad MUST spill to the stack!
        if isa.frame_model() == FrameModel::FpAnchoredX86_64 {
            assert!(matches!(plan.loc_of(12), Some(PhysLoc::Spill { words: 1, .. })));
            assert!(matches!(plan.loc_of(13), Some(PhysLoc::Spill { words: 2, .. })));
        }

        // Short-lived post-call v17 (neither call-crossing nor EhPad-live) SHOULD get a fast caller-saved GPR!
        match plan.loc_of(17) {
            Some(PhysLoc::Gpr(r)) => assert!(
                isa.caller_saved_gprs().contains(&r),
                "{}: short-lived non-EhPad v17 should use caller-saved GPR, got {r:?}",
                isa.name()
            ),
            other => panic!("{}: expected caller-saved GPR for v17, got {other:?}", isa.name()),
        }

        // Build unified FramePlan + round-trip `.eh_frame` CIE/FDE bytes!
        let frame = plan_stack_frame(
            isa,
            &plan,
            &FrameRequest {
                stack_slots: vec![
                    StackSlotSpec::new(8, 8),   // EhPad exc_ptr slot
                    StackSlotSpec::new(8, 8),   // EhPad selector slot
                    StackSlotSpec::new(64, 64), // alignas(64) RAII object buffer
                ],
                outgoing_arg_words: 2,
                has_calls: true,
                has_eh_pads: true,
                ..FrameRequest::default()
            },
        );
        assert_eq!(frame.total_frame_size % 16, 0);

        // Verify Simd128 spill alignment on BOTH AArch64 and x86-64 (even with 5 odd callee-saved GPR pushes on x86-64!).
        if let Some(PhysLoc::Spill { slot, words }) = plan.loc_of(13) {
            let sp_coord = frame.spill_offset(slot, words);
            assert_eq!(
                sp_coord.sp_offset % 16,
                0,
                "{}: Simd128 sp_offset {} not 16B aligned",
                isa.name(),
                sp_coord.sp_offset
            );
            assert_eq!(
                sp_coord.cfa_offset % 16,
                0,
                "{}: Simd128 cfa_offset {} not 16B aligned",
                isa.name(),
                sp_coord.cfa_offset
            );
            if isa.frame_model() == FrameModel::FpAnchoredX86_64 {
                assert_eq!(
                    sp_coord.fp_offset % 16,
                    0,
                    "x86-64 Simd128 RBP displacement {} must be 16B aligned for movaps/movdqa!",
                    sp_coord.fp_offset
                );
            }
        }

        let prologue = match isa.frame_model() {
            FrameModel::SpRelative => PrologueOffsets {
                frame_alloc: 4,
                fp_save: 8,
                fp_setup: 12,
                callee_saves: 56,
            },
            FrameModel::FpAnchoredX86_64 => PrologueOffsets {
                fp_save: 1,
                fp_setup: 4,
                callee_saves: 9,
                frame_alloc: 16,
            },
        };
        let eh_plan = frame
            .to_eh_unwind_plan(isa, "_Z14raii_eh_unwindv", 128, prologue)
            .expect("valid FrameUnwindPlan")
            .expect("host ISA has EhArch");
        let mut eh_builder = EhFrameBuilder::new(isa.eh_arch().unwrap());
        eh_builder.add_function(&eh_plan).expect("FDE emission");
        let eh_sec = eh_builder.finish(false);
        let parsed = parse_eh_frame(&eh_sec.bytes, 0, 1).expect("parse .eh_frame");
        assert_eq!(parsed.cies.len(), 1);
        assert_eq!(parsed.fdes.len(), 1);

        // Mode 2: ForceStackSpill policy forces EVERY EhPad-live vreg onto the stack!
        let forced =
            allocate_registers_with_policy(isa, &liveness, EhPadPolicy::ForceStackSpill);
        forced
            .verify(isa, &liveness, EhPadPolicy::ForceStackSpill)
            .expect("ForceStackSpill verification");
        for v in 0..=15u32 {
            assert!(
                matches!(forced.loc_of(v), Some(PhysLoc::Spill { .. })),
                "{}: v{v} must be spilled under ForceStackSpill",
                isa.name()
            );
        }
    }
}

#[test]
fn large_vreg_overflow_parallel_liveness_and_frameless_leaf_across_all_isas() {
    // Exercise > 512 virtual registers (`VRegBitSet` dynamic overflow beyond 8 inline u64 words!)
    // and compare `ParallelCpuBackend` vs `SequentialBackend`.
    let num_vregs = 640usize;
    let vreg_kinds: Vec<VRegKind> = (0..num_vregs)
        .map(|i| match i % 3 {
            0 => VRegKind::Gpr64,
            1 => VRegKind::Fp64,
            _ => VRegKind::Simd128,
        })
        .collect();

    let mut insts = Vec::with_capacity(num_vregs + 4);
    for v in 0..num_vregs {
        let uses = if v >= 3 { vec![(v - 3) as u32] } else { vec![] };
        insts.push(InstLivenessSpec::new(uses, vec![v as u32], v == 320, false));
    }
    // Loop back-edge block consuming high overflow vregs > 512!
    insts.push(InstLivenessSpec::new(vec![0, 513, 600, 639], vec![], false, false));

    let blocks = vec![
        CfgBlock {
            start_inst: 0,
            inst_len: 320,
            succs: vec![1],
            is_eh_pad: false,
        },
        CfgBlock {
            start_inst: 320,
            inst_len: num_vregs - 320 + 1,
            succs: vec![1], // self-loop testing fixed-point overflow bitsets!
            is_eh_pad: false,
        },
    ];

    let seq = analyze_cfg_liveness_with_backend(&blocks, &insts, &vreg_kinds, &SequentialBackend);
    let par = analyze_cfg_liveness_with_backend(
        &blocks,
        &insts,
        &vreg_kinds,
        &ParallelCpuBackend::with_threads_and_grain(4, 16),
    );
    assert_eq!(seq.block_live_in, par.block_live_in);
    assert_eq!(seq.block_live_out, par.block_live_out);
    assert_eq!(seq.inst_live_in, par.inst_live_in);
    assert_eq!(seq.inst_live_out, par.inst_live_out);
    assert_eq!(seq.intervals, par.intervals);

    for isa in [
        &AARCH64_ISA as &dyn TargetIsa,
        &X86_64_ISA,
        &NVPTX_ISA,
        &RISCV64_ISA,
    ] {
        let reg_plan = allocate_registers(isa, &par);
        reg_plan
            .verify(isa, &par, EhPadPolicy::CalleeSavedOrSpill)
            .unwrap_or_else(|e| panic!("640-vreg verify failed on {}: {e}", isa.name()));
        let frame = plan_stack_frame(
            isa,
            &reg_plan,
            &FrameRequest {
                has_calls: true,
                is_variadic: true,
                ..FrameRequest::default()
            },
        );
        assert_eq!(frame.total_frame_size % isa.stack_alignment(), 0);
        assert!(frame.variadic_save_area.is_some());
    }

    // Also verify frameless leaf elision on AArch64 and RISC-V for a tiny pure-ALU function.
    let leaf_insts = vec![
        InstLivenessSpec::new(vec![], vec![0, 1], false, false),
        InstLivenessSpec::new(vec![0, 1], vec![2], false, false),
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
        &[VRegKind::Gpr64, VRegKind::Gpr64, VRegKind::Gpr64],
    );
    for isa in [&AARCH64_ISA as &dyn TargetIsa, &RISCV64_ISA] {
        let rp = allocate_registers(isa, &leaf_live);
        let fp = plan_stack_frame(
            isa,
            &rp,
            &FrameRequest {
                allow_frameless_leaf: true,
                ..FrameRequest::default()
            },
        );
        assert!(fp.is_frameless_leaf);
        assert_eq!(fp.total_frame_size, 0);
        let _ = PhysReg::new(0).index();
    }
}

#![forbid(unsafe_code)]

use gpucc_codegen::isa::{AARCH64_ISA, FrameModel, TargetIsa, VRegKind, X86_64_ISA};
use gpucc_codegen::parallel::{
    CompiledFunction, CompiledReloc, FunctionUnwindArtifact, ParallelCodegenError, RelocSymbol,
    compile_and_assemble_module, compile_and_assemble_module_with_threads,
    compile_functions_with_threads,
};
use gpucc_codegen::regalloc::{
    CfgBlock, EhPadPolicy, FrameRequest, InstLivenessSpec, PhysLoc, StackSlotSpec,
    allocate_registers, analyze_cfg_liveness, plan_stack_frame,
};
use gpucc_codegen::rewrite::{IntWidth, RewriteInst, RewriteOp, rewrite_function};
use gpucc_ehframe::{CallSite, Handler, PrologueOffsets, parse_eh_frame};

#[derive(Clone, Debug)]
struct SyntheticTemplateFunc {
    name: String,
    template_arg: usize,
    has_eh_landing_pad: bool,
    has_simd128_across_call: bool,
}

fn build_256_template_workload() -> Vec<SyntheticTemplateFunc> {
    (0..256)
        .map(|i| SyntheticTemplateFunc {
            name: format!("_ZN5gpucc6kernel15instantiate_op_ILi{i}EEElPlS1_"),
            template_arg: i,
            has_eh_landing_pad: i % 3 == 0,
            has_simd128_across_call: i % 2 == 0,
        })
        .collect()
}

/// Full per-function backend pipeline running algebraic peephole rewriting, `(Gen, Kill)` liveness,
/// linear-scan register allocation, `EhPad`-safe unified stack-frame planning, `.eh_frame` FDE +
/// `.gcc_except_table` LSDA synthesis, and deterministic machine-code + relocation emission.
fn compile_synthetic_function(
    isa: &dyn TargetIsa,
    idx: usize,
    func: &SyntheticTemplateFunc,
) -> Result<CompiledFunction, String> {
    // Reverse-weighted algebraic work (`256 - idx` extra rewrite steps) so under 8 rayon threads,
    // higher-indexed functions finish BEFORE lower-indexed functions, thoroughly stress-testing
    // declaration-order reassembly!
    let extra_chain = ((256 - idx) % 17) + 3;
    let scale_pow2 = 1i64 << ((func.template_arg % 4) as u32);
    let mut ssa = Vec::with_capacity(extra_chain + 8);
    ssa.push(RewriteInst::def(
        2,
        IntWidth::I64,
        RewriteOp::ConstInt(scale_pow2),
    ));
    ssa.push(RewriteInst::def(3, IntWidth::I64, RewriteOp::Mul(1, 2)));
    let mut cur_ptr = 0u32;
    let mut next_v = 4u32;
    for step in 0..extra_chain {
        let c_v = next_v;
        next_v += 1;
        let add_v = next_v;
        next_v += 1;
        ssa.push(RewriteInst::def(
            c_v,
            IntWidth::I64,
            RewriteOp::ConstInt(((step * 8) as i64) + (func.template_arg as i64 % 32)),
        ));
        ssa.push(RewriteInst::def(
            add_v,
            IntWidth::I64,
            RewriteOp::Add(cur_ptr, c_v),
        ));
        cur_ptr = add_v;
    }
    let ptr_sum = next_v;
    next_v += 1;
    let load_dst = next_v;
    next_v += 1;
    ssa.push(RewriteInst::def(
        ptr_sum,
        IntWidth::I64,
        RewriteOp::Add(cur_ptr, 3),
    ));
    ssa.push(RewriteInst::def(
        load_dst,
        IntWidth::I64,
        RewriteOp::load_ptr(ptr_sum, 8),
    ));

    let rewritten = rewrite_function(&ssa, next_v as usize, Some(isa));

    // Build CFG + liveness + register allocation + unified stack frame.
    let num_gprs = 6 + (func.template_arg % 8);
    let mut kinds = vec![VRegKind::Gpr64; num_gprs];
    kinds.push(VRegKind::Fp64);
    let fp_v = (kinds.len() - 1) as u32;
    let simd_v = if func.has_simd128_across_call {
        kinds.push(VRegKind::Simd128);
        Some((kinds.len() - 1) as u32)
    } else {
        None
    };

    let all_defs: Vec<u32> = (0..kinds.len() as u32).collect();
    let mut cfg_insts = vec![
        InstLivenessSpec::new(vec![], all_defs.clone(), false, false),
        InstLivenessSpec::new(vec![0, 1], vec![], true, false),
        InstLivenessSpec::new(all_defs.clone(), vec![], false, false),
    ];
    let mut blocks = vec![
        CfgBlock {
            start_inst: 0,
            inst_len: 2,
            succs: if func.has_eh_landing_pad {
                vec![1, 2]
            } else {
                vec![1]
            },
            is_eh_pad: false,
        },
        CfgBlock {
            start_inst: 2,
            inst_len: 1,
            succs: vec![],
            is_eh_pad: false,
        },
    ];
    if func.has_eh_landing_pad {
        let pad_start = cfg_insts.len();
        cfg_insts.push(InstLivenessSpec::new(vec![], vec![], false, true));
        let mut eh_uses = vec![0, fp_v];
        if let Some(sv) = simd_v {
            eh_uses.push(sv);
        }
        cfg_insts.push(InstLivenessSpec::new(eh_uses, vec![], false, false));
        blocks.push(CfgBlock {
            start_inst: pad_start,
            inst_len: 2,
            succs: vec![],
            is_eh_pad: true,
        });
    }

    let liveness = analyze_cfg_liveness(&blocks, &cfg_insts, &kinds);
    let reg_plan = allocate_registers(isa, &liveness);
    reg_plan.verify(isa, &liveness, EhPadPolicy::CalleeSavedOrSpill)?;

    if let Some(sv) = simd_v {
        assert!(
            matches!(reg_plan.loc_of(sv), Some(PhysLoc::Spill { words: 2, .. })),
            "Simd128 across call must always spill"
        );
    }

    let frame = plan_stack_frame(
        isa,
        &reg_plan,
        &FrameRequest {
            stack_slots: vec![StackSlotSpec::new(16, 16), StackSlotSpec::new(8, 8)],
            outgoing_arg_words: (func.template_arg % 4) as u32,
            has_calls: true,
            has_eh_pads: func.has_eh_landing_pad,
            ..FrameRequest::default()
        },
    );

    // Deterministic synthetic machine-code encoding reflecting rewritten ops + frame + reg_plan.
    let mut code = Vec::with_capacity(64);
    let prologue = match isa.frame_model() {
        FrameModel::SpRelative => {
            // 16B prologue + 4B per saved reg + 16B body + 8B landing pad (4B-aligned AArch64 words).
            for w in 0..(4 + frame.saved_callee_gprs.len() + frame.saved_callee_fprs.len()) {
                let word = 0xD503_201Fu32 ^ ((w as u32) << 5) ^ frame.total_frame_size;
                code.extend_from_slice(&word.to_le_bytes());
            }
            let callee_end = code.len() as u32;
            PrologueOffsets {
                frame_alloc: 4,
                fp_save: 8,
                fp_setup: 12,
                callee_saves: callee_end,
            }
        }
        FrameModel::FpAnchoredX86_64 => {
            code.push(0x55); // push rbp
            code.extend_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp
            for s in &frame.saved_callee_gprs {
                code.push(0x50 | (s.reg.0 & 7));
            }
            let saves_end = code.len() as u32;
            code.extend_from_slice(&[0x48, 0x81, 0xEC]);
            code.extend_from_slice(&frame.sub_sp_bytes.to_le_bytes());
            let alloc_end = code.len() as u32;
            PrologueOffsets {
                fp_save: 1,
                fp_setup: 4,
                callee_saves: saves_end,
                frame_alloc: alloc_end,
            }
        }
    };

    let call_off = code.len() as u32;
    let fingerprint = (rewritten.insts.len() as u32)
        .wrapping_mul(2654435761)
        .wrapping_add(rewritten.stats.reassociations)
        .wrapping_add(reg_plan.spill_words * 17);
    code.extend_from_slice(&fingerprint.to_le_bytes());
    let call_len = 4u32;
    code.extend_from_slice(&0xC0DE_0000u32.wrapping_add(idx as u32).to_le_bytes());

    let landing_pad_off = if func.has_eh_landing_pad {
        let lp = code.len() as u32;
        code.extend_from_slice(&0xE400_0000u32.wrapping_add(idx as u32).to_le_bytes());
        code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());
        lp
    } else {
        0
    };

    let reloc_type = isa.call_reloc_type().unwrap_or(0);
    let callee_sym = format!("_ZN5gpucc7runtime6helper_{}Ev", func.template_arg % 16);
    let relocs = vec![CompiledReloc {
        offset: u64::from(call_off),
        r_type: reloc_type,
        target: RelocSymbol::Symbol(callee_sym),
        addend: if isa.frame_model() == FrameModel::FpAnchoredX86_64 {
            -4
        } else {
            0
        },
    }];

    let eh_plan = frame
        .to_eh_unwind_plan(isa, func.name.clone(), code.len() as u32, prologue)
        .map_err(|e| e.to_string())?
        .expect("host ISA produces FrameUnwindPlan");

    let (call_sites, catch_types) = if func.has_eh_landing_pad {
        let ty_sym = if func.template_arg % 6 == 0 {
            Some("_ZTISt13runtime_error".to_string())
        } else {
            Some("_ZTISt9bad_alloc".to_string())
        };
        let handlers = match &ty_sym {
            Some(s) => vec![Handler::Catch(s.clone()), Handler::Cleanup],
            None => vec![Handler::CatchAll],
        };
        (
            vec![CallSite {
                start: call_off,
                len: call_len,
                landing_pad: landing_pad_off,
                handlers,
            }],
            vec![(1, ty_sym)],
        )
    } else {
        (vec![CallSite::no_landing_pad(call_off, call_len)], vec![])
    };

    Ok(CompiledFunction {
        name: func.name.clone(),
        align: if isa.frame_model() == FrameModel::FpAnchoredX86_64 {
            16
        } else {
            4
        },
        code,
        relocs,
        unwind: Some(FunctionUnwindArtifact {
            plan: eh_plan,
            call_sites,
            catch_types,
        }),
    })
}

#[test]
fn rayon_1_vs_8_threads_bit_for_bit_deterministic_on_256_template_functions() {
    let workload = build_256_template_workload();

    for isa in [&AARCH64_ISA as &dyn TargetIsa, &X86_64_ISA as &dyn TargetIsa] {
        let baseline_1 = compile_and_assemble_module_with_threads(
            1,
            isa,
            None,
            &workload,
            |idx, f| compile_synthetic_function(isa, idx, f),
        )
        .expect("1-thread 256-function codegen");

        assert_eq!(baseline_1.functions.len(), 256);
        assert_eq!(baseline_1.func_text_offsets.len(), 256);
        assert_eq!(baseline_1.combined_text_relocs.len(), 256);
        assert!(baseline_1.eh_frame.is_some());
        assert!(baseline_1.gcc_except_table.is_some());

        // Parse assembled `.eh_frame` to confirm all 256 FDEs are well-formed!
        let eh_sec = baseline_1.eh_frame.as_ref().unwrap();
        let parsed =
            parse_eh_frame(&eh_sec.bytes, 0, 1).expect("valid assembled .eh_frame");
        assert_eq!(parsed.fdes.len(), 256);

        // Global rayon pool (`RAYON_NUM_THREADS` env-configured) must also match bit-for-bit!
        let global_out = compile_and_assemble_module(isa, None, &workload, |idx, f| {
            compile_synthetic_function(isa, idx, f)
        })
        .expect("global rayon pool 256-function codegen");
        assert_eq!(baseline_1, global_out);

        for threads in [2usize, 4, 8] {
            let parallel_out = compile_and_assemble_module_with_threads(
                threads,
                isa,
                None,
                &workload,
                |idx, f| compile_synthetic_function(isa, idx, f),
            )
            .expect("multi-thread 256-function codegen");

            assert_eq!(
                baseline_1.functions,
                parallel_out.functions,
                "{}: per-function artifacts diverged between 1 vs {threads} threads",
                isa.name()
            );
            assert_eq!(
                baseline_1.func_text_offsets,
                parallel_out.func_text_offsets,
                "{}: func_text_offsets diverged between 1 vs {threads} threads",
                isa.name()
            );
            assert_eq!(
                baseline_1.combined_text,
                parallel_out.combined_text,
                "{}: combined_text bytes diverged between 1 vs {threads} threads",
                isa.name()
            );
            assert_eq!(
                baseline_1.combined_text_relocs,
                parallel_out.combined_text_relocs,
                "{}: combined_text_relocs diverged between 1 vs {threads} threads",
                isa.name()
            );
            assert_eq!(
                baseline_1.eh_frame,
                parallel_out.eh_frame,
                "{}: .eh_frame bytes/relocs diverged between 1 vs {threads} threads",
                isa.name()
            );
            assert_eq!(
                baseline_1.gcc_except_table,
                parallel_out.gcc_except_table,
                "{}: .gcc_except_table LSDAs diverged between 1 vs {threads} threads",
                isa.name()
            );
            assert_eq!(
                baseline_1.indirect_slots,
                parallel_out.indirect_slots,
                "{}: DW.ref.* indirect slots diverged between 1 vs {threads} threads",
                isa.name()
            );
        }
    }
}

#[test]
fn lowest_function_index_error_isolation_deterministic_across_1_and_8_threads() {
    let workload = build_256_template_workload();

    // Functions #19, #73, #144, and #250 all fail, and #19 performs heavy CPU work BEFORE failing
    // whereas #73/#144/#250 fail immediately — trying to trick 8-thread workers into reporting a
    // higher-index error first!
    let failing_compile = |idx: usize, f: &SyntheticTemplateFunc| -> Result<CompiledFunction, String> {
        if idx == 19 {
            // Do full real compilation work before returning Err so threads working on 73/144/250
            // hit their fast-fail path first!
            let _ = compile_synthetic_function(&AARCH64_ISA, idx, f)?;
            return Err("invalid inline assembly constraint in function #19".to_string());
        }
        if matches!(idx, 73 | 144 | 250) {
            return Err(format!("fast-path failure in function #{idx}"));
        }
        compile_synthetic_function(&AARCH64_ISA, idx, f)
    };

    let err_1 = compile_functions_with_threads(1, &workload, failing_compile)
        .expect_err("must fail on index 19");
    assert_eq!(
        err_1,
        ParallelCodegenError {
            func_index: 19,
            error: "invalid inline assembly constraint in function #19".to_string(),
        }
    );

    for _round in 0..8 {
        let err_8 = compile_functions_with_threads(8, &workload, failing_compile)
            .expect_err("must fail deterministically on lowest index 19");
        assert_eq!(err_1, err_8);
    }
}

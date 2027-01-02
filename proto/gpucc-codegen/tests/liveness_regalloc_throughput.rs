//! Differential checks and single-worker MIR liveness / ELF64 timings. Run with
//! `cargo test --release -p gpucc-codegen --test liveness_regalloc_throughput -- --nocapture --test-threads=1`.
#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use gpucc_algebra::SequentialBackend;
use gpucc_codegen::codegen_aarch64::{emit_aarch64_elf, emit_aarch64_elf_with_analysis};
use gpucc_codegen::codegen_x86_64::{emit_x86_64_elf, emit_x86_64_elf_with_analysis};
use gpucc_codegen::isa::{AARCH64_ISA, IsaId, TargetIsa, X86_64Isa};
use gpucc_codegen::regalloc::{
    EhPadPolicy, LivenessAnalysis, MirAnalyzer, allocate_registers, analyze_mir_for_codegen,
    analyze_mir_liveness,
};
use gpucc_fe::compile_pipeline;
use gpucc_ir::mir::{
    ATOMIC_RMW_CAS, ExecSpace, MirBlock, MirCond, MirFunc, MirInst, MirModule, MirOp, MirStackSlot,
    MirType, NO_VREG, SymLinkage, compute_mir_liveness, optimize_and_analyze_mir_func,
};
use rayon::ThreadPoolBuilder;

const TARGETS: [&dyn TargetIsa; 2] = [&AARCH64_ISA, &X86_64Isa::callee_only_gprs()];

fn reference(f: &MirFunc, isa: IsaId, skip: Option<&[bool]>) -> (LivenessAnalysis, Vec<bool>) {
    let mut live = analyze_mir_liveness(f, &SequentialBackend);
    for (v, &folded) in skip.unwrap_or_default().iter().enumerate() {
        if folded {
            live.prune_vreg(v as u32);
        }
    }
    let fused = live.fuse_cmp_branches(f, isa);
    (live, fused)
}

fn checked_reference(
    f: &MirFunc,
    isa: IsaId,
    skip: Option<&[bool]>,
) -> (LivenessAnalysis, Vec<bool>) {
    let (old, fused) = reference(f, isa, skip);
    let (new, fast_fused) = analyze_mir_for_codegen(f, isa, skip, &SequentialBackend);
    assert!(new.inst_live_in.is_empty() && new.inst_live_out.is_empty());
    assert_eq!(new.block_summaries, old.block_summaries);
    assert_eq!(new.block_is_eh_pad, old.block_is_eh_pad);
    assert_eq!(new.block_live_in, old.block_live_in);
    assert_eq!(new.block_live_out, old.block_live_out);
    assert_eq!(new.eh_pad_live_vregs, old.eh_pad_live_vregs);
    assert_eq!(new.intervals, old.intervals, "{} {isa:?}", f.name);
    assert_eq!(fast_fused, fused, "{} {isa:?}", f.name);
    let target = TARGETS.into_iter().find(|t| t.isa_id() == isa).unwrap();
    let plan = allocate_registers(target, &new);
    assert_eq!(plan, allocate_registers(target, &old));
    plan.verify(target, &old, EhPadPolicy::CalleeSavedOrSpill)
        .unwrap();
    (old, fused)
}

// Supply the *old* plan inputs to the real encoder, including its actual immediate-fold mask.
fn emit(module: &MirModule, isa: IsaId, analyzer: Option<&MirAnalyzer<'_>>) -> Vec<u8> {
    match (isa, analyzer) {
        (IsaId::AArch64, None) => emit_aarch64_elf(module),
        (IsaId::AArch64, Some(a)) => emit_aarch64_elf_with_analysis(module, false, false, None, a),
        (IsaId::X86_64, None) => emit_x86_64_elf(module),
        (IsaId::X86_64, Some(a)) => emit_x86_64_elf_with_analysis(module, false, false, None, a),
        _ => unreachable!(),
    }
    .unwrap()
}

fn check_objects(module: &MirModule) {
    for target in TARGETS {
        let isa = target.isa_id();
        let old = emit(module, isa, Some(&checked_reference));
        let new = emit(module, isa, None);
        assert_eq!(&new[..5], b"\x7fELF\x02");
        assert_eq!(
            u16::from_le_bytes([new[18], new[19]]),
            target.elf_machine().unwrap()
        );
        assert!(new == old, "{isa:?}: ELF64 bytes changed");
    }
}

fn function(name: &str, vregs: usize) -> MirFunc {
    MirFunc {
        name: name.into(),
        exec_space: ExecSpace::Host,
        linkage: SymLinkage::Global,
        ret_ty: MirType::I32,
        param_tys: vec![MirType::I32],
        param_struct_layouts: vec![None],
        vreg_types: vec![MirType::I32; vregs],
        stack_slots: vec![],
        shared_vars: vec![],
        inline_asms: vec![],
        insts: vec![],
        blocks: vec![],
        call_symbols: vec!["may_throw".into()],
        has_sret: false,
        ret_struct_desc: None,
        launch_bounds: None,
    }
}

fn inst(op: MirOp, dst: u32, src0: u32, src1: u32) -> MirInst {
    MirInst {
        op,
        ty: MirType::I32,
        aux: 0,
        dst,
        src0,
        src1,
    }
}

fn branch(cond: u32, yes: u32, no: u32) -> MirInst {
    MirInst {
        aux: no as u16,
        ty: MirType::Void,
        ..inst(MirOp::BrCond, NO_VREG, cond, yes)
    }
}

fn block(f: &mut MirFunc, insts: &[MirInst], succs: &[u32]) {
    f.blocks.push(MirBlock {
        start_inst: f.insts.len() as u32,
        inst_len: insts.len() as u32,
        succs: succs.to_vec(),
    });
    f.insts.extend_from_slice(insts);
}

#[test]
fn fusion_and_immediates_preserve_intervals_plans_and_elf() {
    let mut module = MirModule::default();
    for (name, live, float, dst) in [
        ("dead", false, false, 2),
        ("live", true, false, 2),
        ("alias_lhs", false, false, 0),
        ("alias_rhs", false, false, 1),
        ("prior_def", false, false, 3),
        ("fp_eq", false, true, 2),
        ("fp_ne", false, true, 2),
    ] {
        let mut f = function(name, 4);
        let mut param = inst(MirOp::Param, 0, 0, 0);
        let rhs = if float {
            param.ty = MirType::F64;
            f.param_tys[0] = param.ty;
            f.vreg_types[..2].fill(param.ty);
            MirInst::const_f64(1, 1.5)
        } else {
            MirInst::const_int(1, MirType::I32, 7)
        };
        let mut cmp = inst(MirOp::Cmp, dst, 0, 1);
        cmp.aux = if name == "fp_ne" {
            MirCond::Ne
        } else {
            MirCond::Eq
        } as u16;
        block(
            &mut f,
            &[
                param,
                rhs,
                MirInst::const_int(3, MirType::I32, 1),
                cmp,
                branch(dst, 1, 2),
            ],
            &[1, 2],
        );
        // Reusing v3 as the result must preserve the earlier (now dead) definition.
        let fallback = if dst == 3 { 0 } else { 3 };
        block(
            &mut f,
            &[inst(
                MirOp::Ret,
                NO_VREG,
                if live { dst } else { fallback },
                0,
            )],
            &[],
        );
        block(&mut f, &[inst(MirOp::Ret, NO_VREG, fallback, 0)], &[]);
        for target in TARGETS {
            let isa = target.isa_id();
            let fold = isa == IsaId::AArch64 && !float && dst != 1;
            let (result, fused) = checked_reference(&f, isa, Some(&[false, fold, false, false]));
            assert_eq!(fused[3], !(live || (float && isa == IsaId::X86_64)));
            assert_eq!(
                result.intervals[dst as usize].is_none(),
                fused[3] && dst == 2
            );
            assert_eq!(result.intervals[1].is_none(), fold);
        }
        module.funcs.push(f);
    }
    check_objects(&module);
}

#[test]
fn throwing_calls_preserve_previous_values_even_on_redefinition() {
    let mut f = function("guarded", 520);
    f.param_tys.push(MirType::Ptr);
    f.param_struct_layouts.push(None);
    f.vreg_types[1] = MirType::Ptr;
    f.stack_slots = vec![MirStackSlot { size: 8, align: 8 }; 2];
    block(
        &mut f,
        &[
            inst(MirOp::Param, 0, 0, 0),
            MirInst {
                ty: MirType::Ptr,
                ..inst(MirOp::Param, 1, 1, 0)
            },
            inst(MirOp::Neg, 513, 0, 0),
            inst(MirOp::Br, NO_VREG, 1, 0),
        ],
        &[1],
    );
    block(
        &mut f,
        &[
            inst(MirOp::Neg, 517, 0, 0),
            inst(MirOp::Call, 513, 0, 0), // exceptional result is the old v513
            inst(MirOp::Add, 517, 513, 0),
            inst(MirOp::Neg, 513, 0, 0), // only the second throw needs these writes
            inst(MirOp::CallIndirect, 2, 1, 0),
            MirInst::const_int(513, MirType::I32, 0),
            MirInst::const_int(517, MirType::I32, 0),
            inst(MirOp::Ret, NO_VREG, 2, 0),
        ],
        &[2],
    );
    block(
        &mut f,
        &[
            MirInst {
                ty: MirType::Void,
                aux: 1,
                ..inst(MirOp::EhPad, NO_VREG, 0, 1)
            },
            inst(MirOp::Add, 3, 513, 517),
            inst(MirOp::Ret, NO_VREG, 3, 0),
        ],
        &[],
    );
    let (live, _) = checked_reference(&f, IsaId::X86_64, None);
    let ir = compute_mir_liveness(&f, &SequentialBackend);
    assert_eq!(live.block_live_in, ir.block_live_in);
    assert!(live.block_live_in[1].contains(513));
    assert!(!live.block_live_in[1].contains(517));
    assert!(!live.intervals[2].unwrap().crosses_call);
    for v in [513, 517] {
        let iv = live.intervals[v].unwrap();
        assert!(iv.crosses_call && iv.live_into_eh_pad);
        assert!(ir.inst_live_out[4].contains(v) && ir.inst_live_out[7].contains(v));
    }
    let original = f.insts.clone();
    optimize_and_analyze_mir_func(&mut f, &SequentialBackend);
    assert_eq!(f.insts, original);
    check_objects(&MirModule {
        funcs: vec![f],
        unwind_tables: true,
        ..Default::default()
    });
}

#[test]
fn dead_writes_have_locations_and_cas_reads_its_old_destination() {
    let mut f = function("cas", 7);
    f.param_tys.push(MirType::Ptr);
    f.param_struct_layouts.push(None);
    f.vreg_types[1] = MirType::Ptr;
    let mut body = vec![
        inst(MirOp::Param, 0, 0, 0), // unused ABI parameter
        MirInst {
            ty: MirType::Ptr,
            ..inst(MirOp::Param, 1, 1, 0)
        },
        inst(MirOp::Load, 2, 1, 0), // only this nonvolatile load can disappear
        MirInst {
            aux: 1,
            ..inst(MirOp::Load, 3, 1, 0)
        },
        MirInst::const_int(4, MirType::I32, 42),
        MirInst::const_int(5, MirType::I32, 7),
        inst(MirOp::Call, 6, 0, 0),
        MirInst {
            aux: ATOMIC_RMW_CAS,
            ..inst(MirOp::AtomicFetchAdd, 4, 1, 5)
        },
        inst(MirOp::Ret, NO_VREG, 5, 0),
    ];
    block(&mut f, &body, &[]);
    optimize_and_analyze_mir_func(&mut f, &SequentialBackend);
    body.remove(2);
    assert_eq!(f.insts, body);
    let (live, _) = checked_reference(&f, IsaId::AArch64, None);
    for (v, idx) in [(0, 0), (3, 2), (6, 5)] {
        let iv = live.intervals[v].unwrap();
        assert_eq!((iv.start, iv.end), (idx, idx));
        assert!(!iv.crosses_call && !iv.live_into_eh_pad);
    }
    // The CAS result is dead, but its expected value must survive the call.
    assert!(!live.inst_live_out[6].contains(4));
    assert!(live.inst_live_in[6].contains(4));
    assert!(live.intervals[4].unwrap().crosses_call);
    check_objects(&MirModule {
        funcs: vec![f],
        ..Default::default()
    });
}

#[test]
fn dce_keeps_in_place_updates_used_only_on_the_backedge() {
    let mut f = function("increment", 3);
    block(
        &mut f,
        &[
            inst(MirOp::Param, 0, 0, 0),
            MirInst::const_int(1, MirType::I32, 1),
            inst(MirOp::Br, NO_VREG, 1, 0),
        ],
        &[1],
    );
    let add = inst(MirOp::Add, 0, 0, 1);
    block(
        &mut f,
        &[
            inst(MirOp::CallArg, NO_VREG, 0, 0),
            MirInst {
                aux: 1,
                ..inst(MirOp::Call, 2, 0, 0)
            },
            add,
            add,
            branch(2, 1, 2),
        ],
        &[1, 2],
    );
    block(&mut f, &[inst(MirOp::Ret, NO_VREG, 2, 0)], &[]);
    let original = f.insts.clone();
    optimize_and_analyze_mir_func(&mut f, &SequentialBackend);
    assert_eq!(f.insts, original);
    let (live, _) = checked_reference(&f, IsaId::X86_64, None);
    assert!(live.block_live_in[1].contains(0) && live.block_live_out[1].contains(0));
    assert!(live.intervals[0].unwrap().crosses_call);
    assert!(!live.intervals[2].unwrap().crosses_call);
    check_objects(&MirModule {
        funcs: vec![f],
        ..Default::default()
    });
}

#[test]
fn dce_collapses_local_chains_and_revisits_backedges() {
    let mut f = function("chain", 16);
    let param = inst(MirOp::Param, 0, 0, 0);
    let jump = |target| inst(MirOp::Br, NO_VREG, target, 0);
    let cond = branch(0, 2, 3);
    let ret = inst(MirOp::Ret, NO_VREG, 0, 0);
    // Round 1: the chain in block 1 dies. Round 2: v2 in block 2 dies.
    // Round 3: v1 in block 0 dies. The earlier forward pass left a long prefix.
    block(&mut f, &[param, inst(MirOp::Neg, 1, 0, 0), jump(2)], &[2]);
    let mut chain: Vec<_> = (3..16).map(|v| inst(MirOp::Neg, v, v - 1, 0)).collect();
    chain.push(inst(MirOp::Nop, NO_VREG, 0, 0));
    chain.push(cond);
    block(&mut f, &chain, &[2, 3]);
    block(&mut f, &[inst(MirOp::Neg, 2, 1, 0), jump(1)], &[1]);
    block(&mut f, &[ret], &[]);
    optimize_and_analyze_mir_func(&mut f, &SequentialBackend);
    assert_eq!(f.insts, [param, jump(2), cond, jump(1), ret]);
    let layout: Vec<_> = f
        .blocks
        .iter()
        .map(|b| (b.start_inst, b.inst_len))
        .collect();
    assert_eq!(layout, [(0, 2), (2, 1), (3, 1), (4, 1)]);
    check_objects(&MirModule {
        funcs: vec![f],
        ..Default::default()
    });
}

// 32 blocks of 25 instructions. Blocks 1 and 2 form a two-entry (irreducible)
// cycle. Additional backedges, calls, operands and opcodes vary by specialization.
fn workload(seed: u32, vregs: u32) -> MirFunc {
    let mut f = function(&format!("reduce_{seed}"), vregs as usize);
    let mut random = seed;
    let mut next = || {
        random = random.wrapping_mul(1664525).wrapping_add(1013904223);
        random >> 8
    };
    let mut temp = 3;
    for b in 0..32 {
        let mut body = Vec::with_capacity(25);
        if b == 0 {
            body.push(inst(MirOp::Param, 0, 0, 0));
            body.push(MirInst::const_int(1, MirType::I32, i64::from(seed + 1)));
        }
        let mut src = 0;
        while body.len() < 22 {
            let op = [MirOp::Add, MirOp::Sub, MirOp::Xor, MirOp::Mul][next() as usize % 4];
            body.push(inst(op, temp, src, if next() % 2 == 0 { 0 } else { 1 }));
            src = temp;
            temp = if temp + 1 == vregs { 3 } else { temp + 1 };
        }
        body.push(inst(MirOp::Add, 0, src, 0));
        let succs = if b == 31 {
            body.push(inst(MirOp::Xor, 0, 0, 1));
            body.push(inst(MirOp::Ret, NO_VREG, 0, 0));
            vec![]
        } else if b >= 3 && next() % 4 == 0 {
            body.push(inst(MirOp::Call, 2, 0, 0));
            body.push(inst(MirOp::Br, NO_VREG, b + 1, 0));
            vec![b + 1]
        } else {
            let alt = match b {
                0 => 2,
                1 => 3,
                2 => 1,
                _ => 1 + next() % b,
            };
            body.push(inst(MirOp::Cmp, 2, 0, 1));
            body.push(branch(2, alt, b + 1));
            vec![alt, b + 1]
        };
        block(&mut f, &body, &succs);
    }
    assert_eq!(f.insts.len(), 800);
    f
}

#[test]
fn differential_loops_irreducible_cfgs_and_overflow_bitsets() {
    let mut module = MirModule::default();
    for (seed, vregs) in [7, 63, 64, 65, 127, 500, 512, 513, 514, 700]
        .into_iter()
        .enumerate()
    {
        let mut f = workload(seed as u32, vregs);
        block(&mut f, &[], &[]);
        module.funcs.push(f);
    }
    check_objects(&module);
}

#[test]
fn sparse_temporary_and_indirect_callee_are_not_live_across_the_call() {
    // Repeatedly set and clear a distant overflow word in an otherwise
    // small live set. Reaching the call backwards must not see stale bits.
    let mut f = function("sparse", 8193);
    f.param_tys.push(MirType::Ptr);
    f.param_struct_layouts.push(None);
    f.vreg_types[1] = MirType::Ptr;
    let mut body = vec![
        inst(MirOp::Param, 0, 0, 0),
        MirInst {
            ty: MirType::Ptr,
            ..inst(MirOp::Param, 1, 1, 0)
        },
        inst(MirOp::Neg, 3, 0, 0),
        inst(MirOp::CallArg, NO_VREG, 3, 0),
        MirInst {
            aux: 1,
            ..inst(MirOp::CallIndirect, 2, 1, 0)
        },
    ];
    for _ in 0..64 {
        body.push(inst(MirOp::Add, 8192, 0, 2));
        body.push(inst(MirOp::Xor, 0, 8192, 2));
    }
    body.push(inst(MirOp::Ret, NO_VREG, 0, 0));
    block(&mut f, &body, &[]);
    optimize_and_analyze_mir_func(&mut f, &SequentialBackend);
    assert_eq!(f.insts, body);
    let (live, _) = checked_reference(&f, IsaId::AArch64, None);
    assert!(live.intervals[0].unwrap().crosses_call);
    assert_eq!(live.intervals[3].unwrap().end, 3); // CallArg, not CallIndirect
    assert_eq!(live.intervals[1].unwrap().end, 4); // indirect callee
    for v in [1, 2, 3, 8192] {
        assert!(!live.intervals[v].unwrap().crosses_call);
    }
    check_objects(&MirModule {
        funcs: vec![f],
        ..Default::default()
    });
}

#[test]
fn real_exception_and_vector_functions_preserve_elf() {
    for source in [
        (
            "eh.cpp",
            include_str!("cxx_fixtures/exceptions_and_rtti.cpp"),
        ),
        (
            "simd.c",
            "typedef float V __attribute__((vector_size(16)));
                     V indirect(V v, void (*f)(void)) { f(); return v; }",
        ),
    ] {
        let p = compile_pipeline(&[source], &SequentialBackend)
            .unwrap()
            .into_mir_pipeline();
        assert!(!p.split.host.funcs.is_empty());
        check_objects(&p.split.host);
    }
}

const FUNCTIONS: u32 = 100;

fn benchmark(phase: &str, run: impl Fn(bool)) {
    // Untimed warm-up, then alternate which implementation runs first.
    run(false);
    run(true);
    let samples = if cfg!(debug_assertions) { 1 } else { 5 };
    let mut times = [vec![], vec![]];
    for i in 0..samples {
        for fast in [i % 2 == 1, i % 2 == 0] {
            let begin = Instant::now();
            run(fast);
            times[usize::from(fast)].push(begin.elapsed().as_secs_f64());
        }
    }
    let [old, new] = times.map(|mut t| {
        t.sort_by(f64::total_cmp);
        t[samples / 2]
    });
    for (label, sec) in [("reference", old), ("fast", new)] {
        let rate = f64::from(FUNCTIONS) / sec;
        eprintln!(
            "{phase} {label}: {:.3} ms, {rate:.0} funcs/sec, {:.0} insts/sec",
            sec * 1e3,
            rate * 800.0
        );
    }
    eprintln!("{phase}: {:.2}x speedup", old / new);
}

#[test]
fn liveness_and_codegen_throughput() {
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    // 500 vregs fit the inline bitset. 700 also exercises heap overflow words.
    for vregs in [500, 700] {
        let module = MirModule {
            funcs: (0..FUNCTIONS).map(|seed| workload(seed, vregs)).collect(),
            ..Default::default()
        };
        eprintln!("{FUNCTIONS} functions x 800 insts, 32 blocks, {vregs} vregs, one worker");
        pool.install(|| {
            benchmark("liveness+fusion", |fast| {
                for f in &module.funcs {
                    black_box(if fast {
                        analyze_mir_for_codegen(f, IsaId::X86_64, None, &SequentialBackend)
                    } else {
                        reference(f, IsaId::X86_64, None)
                    });
                }
            });
            for target in TARGETS {
                let expected = emit(&module, target.isa_id(), Some(&reference));
                assert!(emit(&module, target.isa_id(), None) == expected);
                benchmark(target.name(), |fast| {
                    black_box(emit(
                        &module,
                        target.isa_id(),
                        if fast { None } else { Some(&reference) },
                    ));
                });
            }
        });
    }
}

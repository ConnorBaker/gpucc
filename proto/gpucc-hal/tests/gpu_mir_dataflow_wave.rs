//! Check the device wire format against real 16-byte MIR, not a private IR.
//! Run with --release -- --nocapture for warmed transport-inclusive timings.
use gpucc_algebra::{
    LivenessGenKill, ParallelCpuBackend, SequentialBackend, VRegBitSet, cpu_parse_tu,
};
use gpucc_fe::cir_fe::{FrontendLangOpts, Standard, parse_tu};
use gpucc_hal::{
    HybridBackend, MIR_NONE, MemoryTransport, MirDataflowWave, MirLive64, MirWaveBlock,
    MirWaveInput, MirWaveInst, SelectionEnv, WaveBackend, cpu_mir_dataflow_wave, select_backend,
};
use gpucc_ir::{
    TargetArch,
    mir::{MirBlock, MirInst, MirOp, MirType, NO_VREG, compute_mir_liveness},
    mir_rewrite::rewrite_mir,
};
use std::mem::offset_of;

fn wire(inst: MirInst) -> MirWaveInst {
    MirWaveInst {
        op: inst.op as u8,
        ty: inst.ty as u8,
        aux: inst.aux,
        dst: inst.dst,
        src0: inst.src0,
        src1: inst.src1,
    }
}

fn compare(
    hal: &HybridBackend,
    input: &MirWaveInput<'_>,
    want: &MirDataflowWave,
) -> MirDataflowWave {
    let start = hal.stats().gpu_dispatches;
    let got = hal.gpu_mir_dataflow_wave(input).unwrap();
    let report = got.report;
    assert!(report.converged);
    assert_eq!(report.rounds, want.report.rounds);
    assert_eq!(&*got.folded, &*want.folded);
    assert_eq!(&*got.known_bits, &*want.known_bits);
    assert_eq!(&*got.dead, &*want.dead);
    assert_eq!(&*got.liveness, &*want.liveness);
    assert_eq!(hal.stats().gpu_dispatches - start, report.gpu_dispatches);
    assert_eq!(report.queue_submits, u32::from(hal.is_vulkan()));
    assert_eq!(report.gpu_dispatches > 0, hal.is_vulkan());
    assert_eq!(got.folded.unified().is_some(), hal.is_vulkan());
    assert_eq!(
        report.backend,
        if hal.is_vulkan() {
            WaveBackend::Vulkan
        } else {
            WaveBackend::Cpu
        }
    );
    got
}

// select_backend shares the process engine and counters among tests.
static EXCLUSIVE: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn lowered_cir_mir_abi_liveness_and_routes() {
    let _serial = EXCLUSIVE.lock().unwrap();
    assert_eq!(NO_VREG, MIR_NONE);
    assert_eq!(size_of::<MirInst>(), size_of::<MirWaveInst>());
    macro_rules! check_offsets {
        ($($field:ident),+) => {$(assert_eq!(offset_of!(MirInst,$field),offset_of!(MirWaveInst,$field));)+};
    }
    check_offsets!(op, ty, aux, dst, src0, src1);
    let source = br#"
        unsigned long choose(unsigned long x, unsigned long y) {
            unsigned long a = x & 0xffc0UL;
            if (y) a |= 4UL; else a |= 8UL;
            return (a + 7UL) ^ y;
        }
        unsigned loop(unsigned x, unsigned n) {
            while (n) { x = (x << 1) + 3; n -= 1; }
            return x;
        }
        extern long opaque(long);
        long store(volatile long *out, long x) { *out = opaque(x); return *out; }
    "#;
    let view = cpu_parse_tu(source);
    let cir = parse_tu(
        view.as_view(source),
        FrontendLangOpts::c(TargetArch::AArch64, Standard::Gnu11),
    )
    .unwrap();
    let mut mir = cir.lower(&SequentialBackend).unwrap().mir;
    assert_eq!(mir.funcs.len(), 3);
    let mut eh = gpucc_fe::compile_pipeline(
        &[(
            "unwind.cpp",
            r#"
            extern void may_throw();
            int guarded(int x) {
                try { may_throw(); return x; } catch (int) { return x + 1; }
            }
        "#,
        )],
        &SequentialBackend,
    )
    .unwrap()
    .mir;
    for op in [MirOp::EhPad, MirOp::EhFilter] {
        assert!(eh.funcs.iter().flat_map(|f| &f.insts).any(|i| i.op == op));
    }
    mir.funcs.append(&mut eh.funcs);
    let mut insts = vec![];
    let mut blocks = vec![];
    let mut live = vec![];
    let mut dead = vec![];
    for (id, f) in mir.funcs.iter().enumerate() {
        assert!(f.vreg_types.len() <= 64);
        let base = insts.len() as u32;
        let first = blocks.len() as u32;
        let expected = compute_mir_liveness(f, &SequentialBackend);
        let mask = |v: &VRegBitSet| v.inline[0];
        for (b, bb) in f.blocks.iter().enumerate() {
            assert!(bb.succs.len() <= 2);
            let succ = |s| bb.succs.get(s).map_or(MIR_NONE, |v| first + *v);
            blocks.push(MirWaveBlock {
                func_id: id as u32,
                start_inst: base + bb.start_inst,
                inst_len: bb.inst_len,
                succ0: succ(0),
                succ1: succ(1),
                flags: 0,
            });
            let mut summary = LivenessGenKill::IDENTITY;
            for j in bb.start_inst as usize..(bb.start_inst + bb.inst_len) as usize {
                let i = f.insts[j];
                let (regs, n) = i.inline_uses();
                let gen_use = regs[..n].iter().fold(0, |m, r| m | 1u64 << r);
                summary = summary.combine_const(LivenessGenKill::new(
                    gen_use,
                    1u64.checked_shl(i.dst).unwrap_or(0),
                ));
                dead.push(u32::from(
                    i.dst != NO_VREG
                        && i.op != MirOp::Param
                        && !i.has_side_effects()
                        && !expected.inst_live_out[j].contains(i.dst as usize),
                ));
            }
            live.push(MirLive64 {
                gen_use: summary.gen_use,
                kill_def: summary.kill_def,
                live_in: mask(&expected.block_live_in[b]),
                live_out: mask(&expected.block_live_out[b]),
            });
        }
        insts.extend(f.insts.iter().copied().map(wire));
    }
    let input = MirWaveInput {
        insts: &insts,
        blocks: &blocks,
        max_rounds: 0,
    };
    let expected = cpu_mir_dataflow_wave(&input).unwrap();
    assert_eq!(&*expected.liveness, &live);
    assert_eq!(&*expected.dead, &dead);
    let hal = select_backend();
    if SelectionEnv::from_process_env().forbids_vulkan().is_some() {
        assert!(!hal.is_vulkan());
    } else if std::path::Path::new("/dev/nvidia0").exists()
        && ["VULKAN_LIB", "VK_DRIVER_FILES", "VK_ICD_FILENAMES"]
            .iter()
            .all(|key| std::env::var_os(key).is_none())
    {
        assert!(hal.is_vulkan(), "{:?}", hal.cpu_reason());
        assert!(hal.vulkan_device().unwrap().device_name.contains("NVIDIA"));
    }
    if hal.is_vulkan() && std::env::var("GPUCC_VK_TRANSPORT").as_deref() == Ok("staged") {
        assert_eq!(
            hal.memory_transport(),
            Some(MemoryTransport::StagedDeviceLocal)
        );
    }
    let cpu = HybridBackend::cpu_only(ParallelCpuBackend::default());
    for backend in [&hal, &cpu] {
        let result = compare(backend, &input, &expected);
        println!(
            "MIR HAL {:?} {:?}",
            backend.memory_transport(),
            result.report
        );
        let initial = backend.vulkan_engine().map(|e| e.transport_stats());
        let malformed = MirWaveInput {
            insts: &insts,
            blocks: &[],
            max_rounds: 0,
        };
        assert!(backend.gpu_mir_dataflow_wave(&malformed).is_err());
        assert_eq!(
            initial,
            backend.vulkan_engine().map(|e| e.transport_stats())
        );
    }
}

#[test]
fn mir_operand_decoding_matches_ir() {
    use MirOp::*;
    let _serial = EXCLUSIVE.lock().unwrap();
    // Use single-instruction functions for normal control flow so every
    // operand and effect is observable independently in the public columns.
    let ops = [
        Nop,
        ConstInt,
        ConstF32,
        GlobalAddr,
        Param,
        StackAddr,
        Copy,
        ConstF64,
        SymbolAddr,
        Add,
        Sub,
        Mul,
        SDiv,
        UDiv,
        SRem,
        URem,
        And,
        Or,
        Xor,
        Shl,
        AShr,
        LShr,
        ZExt8,
        SExt16,
        ZExt16,
        SIToF64,
        UIToF32,
        UIToF64,
        F64ToSI,
        Neg,
        BitNot,
        SExt32To64,
        ZExt32To64,
        Trunc64To32,
        SIToF32,
        F32ToSI,
        SExt8,
        ParamStructCopy,
        Cmp,
        F32ToUI,
        F64ToUI,
        F32ToF64,
        F64ToF32,
        BitIntrinsic,
        Load,
        Store,
        PtrAdd,
        AtomicLoad,
        AtomicStore,
        AtomicFetchAdd,
        Fence,
        GpuReadReg,
        SharedAddr,
        ConstVarAddr,
        CallArg,
        Call,
        CallIndirect,
        CallArgStruct,
        Br,
        BrCond,
        Ret,
        SimdZero,
        SimdSplat,
        SimdExtractLane,
        SimdUnary,
        SimdInsertLane,
        SimdBinary,
        SimdShuffle32,
        SimdTernaryAcc,
        SimdExtBytes,
    ];
    let mut insts = vec![];
    let mut blocks = vec![];
    let mut live = vec![];
    let mut dead = vec![];
    // Cross all wire types with normal, volatile and CAS operand forms.
    use MirType::*;
    let types = [
        Void, I8, I32, I64, U64, F32, Ptr, U8, I16, U16, U32, F64, V128,
    ];
    for op in ops {
        for (ty, aux) in types
            .into_iter()
            .flat_map(|ty| [0, 1, 7].map(|aux| (ty, aux)))
        {
            let dst = if matches!(
                op,
                Nop | ParamStructCopy
                    | Store
                    | AtomicStore
                    | Fence
                    | CallArg
                    | CallArgStruct
                    | Br
                    | BrCond
                    | Ret
            ) {
                NONE
            } else {
                63
            };
            let i = MirInst {
                op,
                ty,
                aux: if op == BrCond { 0 } else { aux },
                dst,
                src0: if op == Br {
                    0
                } else if op == Ret && aux == 1 {
                    NONE
                } else {
                    31
                },
                src1: if op == BrCond { 0 } else { 32 },
            };
            let (regs, n) = i.inline_uses();
            let mask = regs[..n].iter().fold(0, |m, r| m | 1u64 << r);
            live.push(MirLive64 {
                gen_use: mask,
                kill_def: 1u64.checked_shl(dst).unwrap_or(0),
                live_in: mask,
                live_out: if op == BrCond { mask } else { 0 },
            });
            dead.push(u32::from(
                dst != NONE && op != Param && !i.has_side_effects(),
            ));
            let index = insts.len() as u32;
            blocks.push(MirWaveBlock {
                func_id: index,
                start_inst: index,
                inst_len: 1,
                succ0: if matches!(op, Br | BrCond) {
                    index
                } else {
                    NONE
                },
                ..Default::default()
            });
            insts.push(wire(i));
        }
    }
    // EhPad/EhFilter only occur on the far side of an unwind edge. Their
    // stack-slot and symbol numbers, including catch-all, are not registers.
    for ty in types {
        let base = blocks.len() as u32;
        for (j, op) in [Call, EhPad, EhFilter, EhFilter].into_iter().enumerate() {
            let i = MirInst {
                op,
                ty,
                aux: j as u16,
                dst: NONE,
                src0: if j == 3 { NONE } else { 123 },
                src1: 456,
            };
            assert_eq!(i.inline_uses().1, 0);
            assert!(i.has_side_effects());
            insts.push(wire(i));
            dead.push(0);
        }
        let start = insts.len() as u32 - 4;
        blocks.extend([
            MirWaveBlock {
                func_id: base,
                start_inst: start,
                inst_len: 1,
                succ0: base + 1,
                ..Default::default()
            },
            MirWaveBlock {
                func_id: base,
                start_inst: start + 1,
                inst_len: 3,
                ..Default::default()
            },
        ]);
        live.extend([MirLive64::default(); 2]);
    }
    let input = MirWaveInput {
        insts: &insts,
        blocks: &blocks,
        max_rounds: 2,
    };
    let w = cpu_mir_dataflow_wave(&input).unwrap();
    assert_eq!(&*w.liveness, &live);
    assert_eq!(&*w.dead, &dead);
    compare(&select_backend(), &input, &w);
}
const NONE: u32 = NO_VREG;

#[test]
fn folded_literals_match_ir_rewrite() {
    use MirType::*;
    let _serial = EXCLUSIVE.lock().unwrap();
    let source = b"int add(int x) { return x; }";
    let parsed = cpu_parse_tu(source);
    let cir = parse_tu(
        parsed.as_view(source),
        FrontendLangOpts::c(TargetArch::AArch64, Standard::Gnu11),
    )
    .unwrap();
    let mut f = cir.lower(&SequentialBackend).unwrap().mir.funcs.remove(0);
    let mut insts = vec![];
    let mut blocks = vec![];
    let mut expected = vec![];
    for ty in [I8, I16, I32, U32, I64, U64, Ptr] {
        for value in [-1i64, -4095, i64::from(i32::MIN), 4095] {
            let rhs = if ty == U32 {
                i64::from(value as u32)
            } else {
                value
            };
            f.vreg_types = vec![ty; 3];
            f.insts = vec![
                MirInst::const_int(0, ty, rhs - 1),
                MirInst::const_int(1, ty, 1),
                MirInst {
                    op: MirOp::Add,
                    ty,
                    aux: 0,
                    dst: 2,
                    src0: 0,
                    src1: 1,
                },
            ];
            f.blocks = vec![MirBlock {
                start_inst: 0,
                inst_len: 3,
                succs: vec![],
            }];
            blocks.push(MirWaveBlock {
                func_id: blocks.len() as u32,
                start_inst: insts.len() as u32,
                inst_len: 3,
                ..Default::default()
            });
            insts.extend(f.insts.iter().copied().map(wire));
            rewrite_mir(&mut f, &SequentialBackend).unwrap();
            assert_eq!(f.insts[2].op, MirOp::ConstInt);
            assert_eq!(f.insts[2].const_int_val(), rhs);
            expected.push(wire(f.insts[2]));
        }
    }
    let input = MirWaveInput {
        insts: &insts,
        blocks: &blocks,
        max_rounds: 0,
    };
    let cpu = cpu_mir_dataflow_wave(&input).unwrap();
    for (chunk, want) in cpu.folded.chunks_exact(3).zip(expected) {
        assert_eq!(chunk[2], want);
    }
    compare(&select_backend(), &input, &cpu);
}

#[test]
fn hal_mir_wave_throughput() {
    let _serial = EXCLUSIVE.lock().unwrap();
    let hal = select_backend();
    let functions = if hal.is_vulkan() { 8192 } else { 512 };
    let mut insts = vec![];
    let mut blocks = vec![];
    let ty = MirType::U64;
    for id in 0..functions {
        let base = blocks.len() as u32;
        for b in 0..4 {
            let start_inst = insts.len() as u32;
            let a = u64::from(id) << 32 | 0xa8;
            let next = match b {
                0 => base + 1,
                1 | 2 => base + 3,
                _ => NONE,
            };
            let op = |op, dst, src0, src1| {
                wire(MirInst {
                    op,
                    ty,
                    aux: if op == MirOp::BrCond { 2 } else { 0 },
                    dst,
                    src0,
                    src1,
                })
            };
            let c = |dst, n| MirWaveInst::const_int(dst, ty as u8, n);
            use MirOp::*;
            insts.extend(match b {
                0 => [
                    op(Param, 0, 0, 0),
                    c(1, 7),
                    c(2, !4),
                    op(BrCond, NONE, 0, 1),
                ],
                1 | 2 => [
                    c(3, if b == 1 { a } else { a | 4 }),
                    op(Add, 4, 3, 1),
                    op(And, 5, 3, 2),
                    op(Br, NONE, 3, 0),
                ],
                _ => [
                    op(And, 6, 3, 2),
                    op(Xor, 7, 6, 1),
                    op(Or, 7, 7, 5),
                    op(Ret, NONE, 7, 0),
                ],
            });
            blocks.push(MirWaveBlock {
                func_id: id,
                start_inst,
                inst_len: 4,
                succ0: next,
                succ1: if b == 0 { base + 2 } else { NONE },
                flags: 0,
            });
        }
    }
    let input = MirWaveInput {
        insts: &insts,
        blocks: &blocks,
        max_rounds: 0,
    };
    let reference = cpu_mir_dataflow_wave(&input).unwrap();
    assert_eq!(reference.report.rounds, 3);
    for id in 0..functions as usize {
        assert_eq!(
            reference.known_bits[id * 16 + 14].as_constant(),
            Some((id as u64) << 32 | 0xaf)
        );
    }
    compare(&hal, &input, &reference);
    let mut samples = vec![];
    for _ in 0..7 {
        let got = compare(&hal, &input, &reference);
        samples.push((got.report.compute_time, got.report.wall_time));
    }
    samples.sort_unstable();
    let (compute, wall) = samples[3];
    println!(
        "HAL MIR {:?} {:?}: {} functions {} insts, median-of-7 submit-to-fence {:.3} ms ({:.2} M inst/s, {:.2} GB/s MIR), same-run wall {:.3} ms",
        hal.vulkan_device().map(|p| &p.device_name),
        hal.memory_transport(),
        functions,
        insts.len(),
        compute.as_secs_f64() * 1e3,
        insts.len() as f64 / compute.as_secs_f64() / 1e6,
        size_of_val(&*insts) as f64 / compute.as_secs_f64() / 1e9,
        wall.as_secs_f64() * 1e3
    );
}

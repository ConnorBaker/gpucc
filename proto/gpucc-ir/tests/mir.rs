//! The MIR contract is usable without linking a parser or a code generator.

use gpucc_algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_ir::mir::simd::{SimdLaneKind, pack_simd_op, unpack_simd_op};
use gpucc_ir::mir::{
    BitIntrinsicKind, ExecSpace, MirBlock, MirFunc, MirInst, MirOp, MirType, NO_VREG, SymLinkage,
    compute_mir_liveness, optimize_and_analyze_mir_func,
};

#[test]
fn compact_instruction_and_aux_encoding() {
    assert_eq!(size_of::<MirInst>(), 16);
    assert_eq!(std::mem::offset_of!(MirInst, aux), 2);
    for opcode in 0..=u8::MAX {
        for lane in 0..=SimdLaneKind::F64x2 as u16 {
            let kind = SimdLaneKind::from_u16(lane);
            assert_eq!(unpack_simd_op(pack_simd_op(opcode, kind)), (opcode, kind));
        }
    }
    for aux in 0..=BitIntrinsicKind::Bswap64 as u16 {
        assert_eq!(BitIntrinsicKind::from_u16(aux) as u16, aux);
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

fn function(insts: Vec<MirInst>, blocks: Vec<MirBlock>) -> MirFunc {
    MirFunc {
        name: "test".into(),
        exec_space: ExecSpace::Host,
        linkage: SymLinkage::Local,
        ret_ty: MirType::I32,
        param_tys: vec![MirType::I32],
        param_struct_layouts: vec![None],
        vreg_types: vec![MirType::I32; 4],
        stack_slots: vec![],
        shared_vars: vec![],
        inline_asms: vec![],
        insts,
        blocks,
        call_symbols: vec![],
        has_sret: false,
        ret_struct_desc: None,
        launch_bounds: None,
    }
}

#[test]
fn folding_and_dead_code_pruning_preserve_return() {
    let param = inst(MirOp::Param, 0, 0, 0);
    let ret = inst(MirOp::Ret, NO_VREG, 3, 0);
    let mut f = function(
        vec![
            param,
            MirInst::const_int(1, MirType::I32, 19),
            MirInst::const_int(2, MirType::I32, 23),
            inst(MirOp::Add, 3, 1, 2),
            ret,
        ],
        vec![MirBlock {
            start_inst: 0,
            inst_len: 5,
            succs: vec![],
        }],
    );
    optimize_and_analyze_mir_func(&mut f, &SequentialBackend);
    assert_eq!(
        f.insts,
        [param, MirInst::const_int(3, MirType::I32, 42), ret]
    );
    assert_eq!(f.blocks[0].inst_len, 3);
}

#[test]
fn liveness_propagates_loop_condition_across_backedge() {
    // Only the header reads v0; the body must keep it live for the next iteration.
    let f = function(
        vec![
            inst(MirOp::Param, 0, 0, 0),
            MirInst::const_int(1, MirType::I32, 42),
            inst(MirOp::Br, NO_VREG, 1, 0),
            MirInst {
                aux: 3,
                ..inst(MirOp::BrCond, NO_VREG, 0, 2)
            },
            MirInst::const_int(2, MirType::I32, 7),
            inst(MirOp::Br, NO_VREG, 1, 0),
            inst(MirOp::Ret, NO_VREG, 1, 0),
        ],
        vec![
            MirBlock {
                start_inst: 0,
                inst_len: 3,
                succs: vec![1],
            },
            MirBlock {
                start_inst: 3,
                inst_len: 1,
                succs: vec![2, 3],
            },
            MirBlock {
                start_inst: 4,
                inst_len: 2,
                succs: vec![1],
            },
            MirBlock {
                start_inst: 6,
                inst_len: 1,
                succs: vec![],
            },
        ],
    );
    let live = compute_mir_liveness(&f, &SequentialBackend);
    assert_eq!(
        live,
        compute_mir_liveness(&f, &ParallelCpuBackend::with_threads_and_grain(3, 1))
    );
    for reg in [0, 1] {
        assert!(live.block_live_in[2].contains(reg));
        assert!(live.block_live_out[2].contains(reg));
    }
    assert!(!live.block_live_in[3].contains(0));
    assert!(!live.inst_live_out[4].contains(2));
}

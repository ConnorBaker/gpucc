//! Real MIR fixtures and a small *independent* concrete word interpreter.
use gpucc_ir::mir::{ExecSpace, MirBlock, MirFunc, MirInst, MirOp, MirType, NO_VREG, SymLinkage};
use rustc_hash::FxHashMap;

pub fn inst(ty: MirType, dst: u32, op: MirOp, src0: u32, src1: u32) -> MirInst {
    MirInst {
        ty,
        dst,
        op,
        src0,
        src1,
        aux: 0,
    }
}
pub fn op(dst: u32, op: MirOp, src0: u32, src1: u32) -> MirInst {
    inst(MirType::I64, dst, op, src0, src1)
}
pub fn int(dst: u32, x: i64) -> MirInst {
    MirInst::const_int(dst, MirType::I64, x)
}
pub fn store(value: u32, ptr: u32) -> MirInst {
    op(NO_VREG, MirOp::Store, ptr, value)
}
pub fn jump(target: u32) -> MirInst {
    inst(MirType::Void, NO_VREG, MirOp::Br, target, 0)
}
pub fn branch(cond: u32, yes: u32, no: u16) -> MirInst {
    MirInst {
        aux: no,
        ..inst(MirType::Void, NO_VREG, MirOp::BrCond, cond, yes)
    }
}
pub fn ret() -> MirInst {
    inst(MirType::Void, NO_VREG, MirOp::Ret, NO_VREG, 0)
}
pub fn block(mut is: Vec<MirInst>, term: MirInst) -> Vec<MirInst> {
    is.push(term);
    is
}
pub fn body(f: &MirFunc, b: usize) -> &[MirInst] {
    let bb = &f.blocks[b];
    &f.insts[bb.start_inst as usize..(bb.start_inst + bb.inst_len) as usize]
}

pub fn function(blocks: impl IntoIterator<Item = Vec<MirInst>>, n: usize) -> MirFunc {
    let mut f = MirFunc {
        name: "test".into(),
        exec_space: ExecSpace::Host,
        linkage: SymLinkage::Local,
        ret_ty: MirType::Void,
        param_tys: vec![],
        param_struct_layouts: vec![],
        vreg_types: vec![MirType::I64; n],
        stack_slots: vec![],
        shared_vars: vec![],
        inline_asms: vec![],
        insts: vec![],
        blocks: vec![],
        call_symbols: vec![],
        has_sret: false,
        ret_struct_desc: None,
        launch_bounds: None,
    };
    for bb in blocks {
        let mut succs = Vec::new();
        for i in &bb {
            if i.dst != NO_VREG {
                f.vreg_types[i.dst as usize] = i.ty;
            }
            if i.op == MirOp::Br {
                succs.push(i.src0);
            }
            if i.op == MirOp::BrCond {
                succs.extend([i.src1, u32::from(i.aux)]);
            }
        }
        f.blocks.push(MirBlock {
            start_inst: f.insts.len() as u32,
            inst_len: bb.len() as u32,
            succs,
        });
        f.insts.extend(bb);
    }
    f
}

/// Deliberately totalize division in the differential tests. Separately
/// require that trapping instructions are still present after full DCE.
pub fn step(i: MirInst, r: &mut [u64], mem: &mut FxHashMap<u64, u64>) {
    use MirOp::*;
    let mask = if i.ty.is_64bit() {
        u64::MAX
    } else {
        u32::MAX.into()
    };
    let s = if i.ty.is_64bit() { 63 } else { 31 };
    let a = r.get(i.src0 as usize).copied().unwrap_or(0);
    let b = r.get(i.src1 as usize).copied().unwrap_or(0);
    let word = match i.op {
        ConstInt => i.const_int_val() as u64,
        Copy => a,
        Add | PtrAdd => a.wrapping_add(b),
        Sub => a.wrapping_sub(b),
        Mul => a.wrapping_mul(b),
        UDiv => (a & mask).checked_div(b & mask).unwrap_or(0),
        URem => (a & mask).checked_rem(b & mask).unwrap_or(0),
        Shl => a << (b & s),
        LShr => (a & mask) >> (b & s),
        AShr if s == 31 => ((a as i32) >> (b & s)) as u64,
        AShr => ((a as i64) >> (b & s)) as u64,
        And => a & b,
        Or => a | b,
        Xor => a ^ b,
        ZExt8 => a as u8 as u64,
        ZExt16 => a as u16 as u64,
        ZExt32To64 => a as u32 as u64,
        SExt32To64 => a as i32 as u64,
        Load => mem
            .get(&a.wrapping_add(i.src1 as u64))
            .copied()
            .unwrap_or(0),
        Store => {
            mem.insert(a.wrapping_add(i.aux as u64), b & mask);
            return;
        }
        _ => panic!("unsupported {i:?}"),
    };
    r[i.dst as usize] = word & mask;
}

pub fn check_words(prog: &[MirInst], n: usize, inputs: &[u64], second: &[u64]) -> MirFunc {
    let mut f = function([prog.to_vec()], n);
    let flow =
        gpucc_ir::mir_rewrite::rewrite_mir(&mut f, &gpucc_algebra::SequentialBackend).unwrap();
    let mut r = vec![0; n];
    let mut after = vec![0; f.vreg_types.len()];
    let mut m1 = FxHashMap::default();
    let mut m2 = FxHashMap::default();
    for &x in inputs {
        for &y in second {
            r.fill(0);
            r[0] = x;
            r[1] = y;
            after[..n].copy_from_slice(&r);
            m1.clear();
            m2.clear();
            for (idx, &i) in prog.iter().enumerate() {
                step(i, &mut r, &mut m1);
                if i.dst != NO_VREG {
                    let v = r[i.dst as usize];
                    let kb = flow.definition(idx).known_bits().unwrap();
                    assert_eq!(v & kb.known_ones, kb.known_ones, "{i:?} {prog:?}");
                    assert_eq!(v & kb.known_zeros, 0, "{i:?} {prog:?}");
                }
            }
            for &i in &f.insts {
                step(i, &mut after, &mut m2);
            }
            assert_eq!(m1, m2, "{prog:?} {:?}", f.insts);
            assert_eq!(r, after[..n], "{prog:?} {:?} {x} {y}", f.insts);
        }
    }
    f
}

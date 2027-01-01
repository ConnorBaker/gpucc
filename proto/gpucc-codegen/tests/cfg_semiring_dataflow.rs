#![forbid(unsafe_code)]

use gpucc_algebra::semiring::CfgError;
use gpucc_codegen::{
    CfgDataflow,
    IntWidth::{I32, I64},
    RewriteBlock, RewriteInst,
    RewriteOp::{self, *},
    RewriteTerminator::{self, *},
    ValueSummary, X86_64_ISA, analyze_cfg, eval_program, rewrite_cfg,
};
use rustc_hash::FxHashMap;

fn def(v: u32, op: RewriteOp) -> RewriteInst {
    RewriteInst::def(v, I64, op)
}
fn narrow(v: u32, op: RewriteOp) -> RewriteInst {
    RewriteInst::def(v, I32, op)
}
fn block(insts: Vec<RewriteInst>, terminator: RewriteTerminator) -> RewriteBlock {
    RewriteBlock { insts, terminator }
}
fn branch(cond: u32, if_true: u32, if_false: u32) -> RewriteTerminator {
    Branch {
        cond,
        if_true,
        if_false,
    }
}

#[test]
fn strided_inductions_and_shift_or_close_through_separate_latch() {
    let f = [
        block(
            vec![
                def(0, ConstInt(0)),
                def(1, ConstInt(-16)),
                def(2, ConstInt(1)),
                def(3, ConstInt(4)),
                def(4, ConstInt(16)),
                def(5, ConstInt(2)),
                def(6, ConstInt(1)),
                def(7, ConstInt(!3)),
                def(8, ConstInt(!15)),
            ],
            Jump(1),
        ),
        block(
            vec![def(9, And(0, 7)), def(10, And(1, 8)), def(11, Or(2, 6))],
            branch(12, 2, 4),
        ),
        block(
            vec![def(13, Add(0, 3)), def(1, Add(4, 1)), def(2, Shl(2, 5))],
            Jump(3),
        ),
        block(
            vec![def(0, Copy(13)), def(2, Or(2, 6)), def(12, Sub(12, 6))],
            Jump(1),
        ),
        block(vec![def(14, And(0, 7)), def(15, Or(2, 6))], Return),
    ];
    let result = rewrite_cfg(&f, 0, None).unwrap();
    assert_eq!(result.num_vregs, 16);
    let header = &result.dataflow.blocks[1];
    for (v, low, residue) in [(0, 2, 0), (1, 4, 0), (2, 2, 1)] {
        assert_eq!(header.entry[v].affine.image_coset(0), Some((low, residue)));
        let bits = header.entry[v].known_bits().unwrap();
        assert_eq!(bits.known_ones, residue);
        assert_ne!(bits.known_zeros & (1 << 1), 0);
        assert_eq!(result.blocks[1].insts[v].op, Copy(v as u32));
    }
    let step = result.dataflow.blocks[2].definitions[2].unwrap();
    assert_eq!(step.affine.image_coset(0), Some((4, 4)));
    assert_eq!(result.blocks[4].insts[0].op, Copy(0));
    assert_eq!(result.blocks[4].insts[1].op, Copy(2));
    for n in [0, 1, 2, 34] {
        let mut regs = vec![0; 16];
        regs[12] = n;
        equivalent(&f, &result, &regs);
    }
}

#[test]
fn opposing_paths_are_not_or_of_must_ones_and_dead_edges_do_not_poison_join() {
    let f = [
        block(
            vec![def(1, ConstInt(3)), def(2, ConstInt(5))],
            branch(0, 1, 2),
        ),
        block(vec![def(3, ConstInt(0)), def(4, Add(1, 2))], Jump(3)),
        block(vec![def(3, ConstInt(1)), def(4, ConstInt(8))], Jump(3)),
        block(vec![def(5, Mul(4, 2)), def(6, Sub(5, 5))], branch(6, 4, 5)),
        block(vec![def(5, ConstInt(-1))], Jump(5)),
        block(vec![def(7, Add(5, 1))], branch(3, 6, 7)),
        block(vec![], Return),
        block(vec![], Return),
    ];
    let result = rewrite_cfg(&f, 0, None).unwrap();
    assert_eq!(result.branches_folded, 1);
    assert_eq!(result.blocks[3].insts[0].op, ConstInt(40));
    assert_eq!(result.blocks[3].terminator, Jump(5));
    assert!(!result.dataflow.blocks[4].reachable);
    assert_eq!(result.dataflow.blocks[4].entry[0].known_bits(), None);
    assert_eq!(result.blocks[5].insts[0].op, ConstInt(43));
    assert_eq!(result.blocks[5].terminator, branch(3, 6, 7));
    let three = result.dataflow.blocks[3].entry[3].known_bits().unwrap();
    assert_eq!((three.known_zeros, three.known_ones), (!1, 0));
    for x in [0, 1 << 32, u64::MAX] {
        equivalent(&f, &result, &[x, 0, 0, 0, 0, 0, 0, 0]);
    }
}

#[test]
fn both_extensions_require_proofs_and_redefinitions_kill_stale_copies() {
    let f = [
        block(
            vec![def(2, ConstInt(0x7fff_ffff)), def(3, ConstInt(1))],
            branch(0, 1, 2),
        ),
        block(vec![def(4, And(1, 2)), narrow(5, Copy(1))], Jump(3)),
        block(
            vec![narrow(4, ConstInt(123)), narrow(5, ConstInt(-1))],
            Jump(3),
        ),
        block(
            vec![
                def(6, ZExt32(4)),
                def(7, SExt32(4)),
                def(8, ZExt32(5)),
                def(9, SExt32(5)),
                narrow(10, Copy(1)),
                def(11, Copy(1)),
                def(1, Add(1, 3)),
                def(12, Sub(11, 3)),
                def(13, Add(10, 1)),
                def(14, ZExt32(1)),
            ],
            Jump(4),
        ),
        block(vec![def(1, Copy(11)), def(15, Sub(12, 1))], Return),
    ];
    let result = rewrite_cfg(&f, 16, None).unwrap();
    let insts = &result.blocks[3].insts;
    assert_eq!(insts[0].op, Copy(4));
    assert_eq!(insts[1].op, Copy(4));
    assert_eq!(insts[2].op, Copy(5));
    assert_eq!(insts[3].op, SExt32(5)); // bit 31 is NOT proven zero
    assert_eq!(insts[9].op, ZExt32(1));
    for choice in 0..=1 {
        for input in [0, 0x8000_0000, 0xffff_ffff, 1u64 << 32, u64::MAX] {
            let mut regs = vec![0; 16];
            regs[0] = choice;
            regs[1] = input;
            equivalent(&f, &result, &regs);
        }
    }
}

#[test]
fn width_wrap_loop_self_edge_and_nonzero_branch() {
    let f = [
        block(
            vec![
                def(0, ConstInt(0xffff_fffc)),
                def(1, ConstInt(4)),
                def(2, ConstInt(-4)),
                def(3, ConstInt(1)),
            ],
            Jump(1),
        ),
        block(
            vec![
                narrow(0, Add(0, 1)),
                def(4, ZExt32(0)),
                def(5, And(4, 2)),
                def(6, Sub(6, 3)),
            ],
            branch(6, 1, 2),
        ),
        block(vec![def(7, Or(5, 3))], branch(7, 3, 1)),
        block(vec![], Return),
    ];
    let r = rewrite_cfg(&f, 0, None).unwrap();
    let bits = r.dataflow.blocks[1].entry[0].known_bits().unwrap();
    assert_eq!(bits.known_zeros, 0xffff_ffff_0000_0003);
    assert_eq!(r.blocks[1].insts[1].op, Copy(0));
    assert_eq!(r.blocks[1].insts[2].op, Copy(0));
    assert_eq!(r.blocks[2].terminator, Jump(3));
    equivalent(&f, &r, &[0, 0, 0, 0, 0, 0, 5, 0]);
}

#[test]
fn one_misaligned_latch_path_prevents_mask_elimination() {
    // Zero trips and the even-stride arm cannot justify clearing low bits
    // on a *different* arm. Include an arbitrary unaligned live-in as well.
    let f = [
        block(
            vec![
                def(1, ConstInt(-4)),
                def(2, ConstInt(4)),
                def(3, ConstInt(1)),
                def(4, And(0, 1)),
            ],
            Jump(1),
        ),
        block(vec![def(5, And(4, 1))], branch(6, 2, 5)),
        block(vec![def(6, Sub(6, 3))], branch(7, 3, 4)),
        block(vec![def(4, Add(4, 2))], Jump(1)),
        block(vec![def(4, Add(4, 3))], Jump(1)),
        block(vec![], Return),
    ];
    let r = rewrite_cfg(&f, 0, None).unwrap();
    assert_eq!(
        r.dataflow.blocks[1].entry[4].affine.image_coset(0),
        Some((0, 0))
    );
    assert_eq!(r.blocks[1].insts[0].op, And(4, 1));
    for choice in [0, 1] {
        equivalent(&f, &r, &[u64::MAX, 0, 0, 0, 0, 0, 3, choice]);
    }
}

#[test]
fn cfg_validation_and_function_wide_fresh_registers() {
    assert!(analyze_cfg(&[], 0).unwrap().blocks.is_empty());
    let empty = analyze_cfg(&[block(vec![], Return), block(vec![], Jump(1))], 0).unwrap();
    assert!(empty.blocks[0].reachable);
    assert!(!empty.blocks[1].reachable);
    assert!(matches!(
        analyze_cfg(&[block(vec![], Jump(1))], 0),
        Err(CfgError::NodeOutOfBounds { .. })
    ));
    let f = [
        block(
            vec![def(1, ConstInt(8)), def(2, Mul(0, 1))],
            branch(17, 1, 2),
        ),
        block(vec![def(3, UDiv(0, 1))], Jump(2)),
        block(vec![], Return),
    ];
    let r = rewrite_cfg(&f, 0, None).unwrap();
    assert_eq!(r.dataflow.num_vregs, 18);
    assert_eq!(r.blocks[0].insts[1].dst, Some(18));
    assert_eq!(r.blocks[1].insts[0].dst, Some(19));
    assert_eq!(r.num_vregs, 20);
    for choice in 0..=1 {
        let mut regs = vec![u64::MAX; 18];
        regs[17] = choice;
        equivalent(&f, &r, &regs);
    }
}

fn verify(summary: ValueSummary, value: u64) {
    let bits = summary.known_bits().unwrap();
    assert_eq!(value & bits.known_zeros, 0);
    assert_eq!(value & bits.known_ones, bits.known_ones);
    let (k, r) = summary.affine.image_coset(0).unwrap();
    assert!((value ^ r).trailing_zeros() >= u32::from(k));
}

/// Check every executed definition, including those overwritten before exit.
/// Use the existing concrete instruction interpreter, not the abstract transfer.
fn run(
    f: &[RewriteBlock],
    initial: &[u64],
    facts: Option<&CfgDataflow>,
) -> (Vec<u64>, FxHashMap<u64, u64>, Vec<usize>) {
    let mut regs = initial.to_vec();
    let mut mem: FxHashMap<_, _> = initial
        .iter()
        .copied()
        .zip(initial.iter().copied().rev())
        .collect();
    let mut trace = vec![];
    let mut pc = 0;
    loop {
        assert!(trace.len() < 256, "nonterminating CFG");
        trace.push(pc);
        let block = &f[pc];
        if let Some(df) = facts {
            assert!(df.blocks[pc].reachable);
            for (&s, &x) in df.blocks[pc].entry.iter().zip(&regs) {
                verify(s, x);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let input: Vec<_> = regs
                .iter()
                .enumerate()
                .map(|(v, &x)| (v as u32, x))
                .collect();
            regs = eval_program(std::slice::from_ref(inst), &input, &mut mem);
            if let (Some(df), Some(dst)) = (facts, inst.dst) {
                verify(df.blocks[pc].definitions[i].unwrap(), regs[dst as usize]);
            }
        }
        pc = match block.terminator {
            Return => break,
            Jump(to) => to,
            Branch {
                cond,
                if_true,
                if_false,
            } => {
                if regs[cond as usize] == 0 {
                    if_false
                } else {
                    if_true
                }
            }
        } as usize;
    }
    regs.truncate(initial.len());
    (regs, mem, trace)
}

fn equivalent(f: &[RewriteBlock], result: &gpucc_codegen::CfgRewriteResult, initial: &[u64]) {
    assert_eq!(
        run(f, initial, Some(&result.dataflow)),
        run(&result.blocks, initial, None),
        "original = {f:?}, rewritten = {:?}",
        result.blocks
    );
}

struct Prng(u64);
impl Prng {
    fn word(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn value(&mut self) -> u64 {
        match self.word() % 12 {
            0 => 0,
            1 => 1,
            2 => u64::MAX,
            3 => 1 << 31,
            4 => 1 << 63,
            5 => 0xffff_ffff,
            6 => 0x1_8000_0000,
            7 => 1 << (self.word() & 63),
            _ => self.word(),
        }
    }
    fn insts(&mut self) -> Vec<RewriteInst> {
        (0..(self.word() % 6 + 3))
            .map(|_| {
                let dst = (self.word() % 10) as u32;
                let a = if self.word() % 3 == 0 {
                    dst
                } else {
                    (self.word() % 16) as u32
                };
                let b = (self.word() % 16) as u32;
                let width = if self.word() & 1 == 0 { I32 } else { I64 };
                let op = match self.word() % 21 {
                    0..=2 => ConstInt(self.value() as i64),
                    3 => Copy(a),
                    4 => Add(a, b),
                    5 => Sub(a, b),
                    6 => Mul(a, b),
                    7 => UDiv(a, b),
                    8 => URem(a, b),
                    9 => And(a, b),
                    10 => Or(a, b),
                    11 => Xor(a, b),
                    12 => Shl(a, b),
                    13 => LShr(a, b),
                    14 => AShr(a, b),
                    15 => ZExt32(a),
                    16 => SExt32(a),
                    17 => RewriteOp::load_ptr(a, 8),
                    18 => return RewriteInst::store(a, b, 8),
                    19 => Add(a, 11),
                    _ => And(a, 14),
                };
                RewriteInst::def(dst, width, op)
            })
            .collect()
    }
}

#[test]
fn differential_500_mutable_mixed_width_cfgs_loop_over_diamond() {
    let mut gen_ = Prng(0x690b_805d_1284_7123);
    for _ in 0..500 {
        let mut preheader = gen_.insts();
        preheader.extend([
            def(11, ConstInt(1)),
            def(12, ConstInt(4)),
            def(13, ConstInt((gen_.word() & !3) as i64)),
            def(14, ConstInt(-4)),
        ]);
        let mut latch = gen_.insts();
        latch.extend([
            def(13, Add(13, 12)),
            def(10, Sub(10, 11)),
            RewriteInst::store(5, 13, 8),
        ]);
        let mut exit = gen_.insts();
        exit.push(def(0, And(13, 14)));
        let f = [
            block(preheader, Jump(1)),
            block(gen_.insts(), branch(10, 2, 6)),
            block(gen_.insts(), branch((gen_.word() % 10) as u32, 3, 4)),
            block(gen_.insts(), Jump(5)),
            block(gen_.insts(), Jump(5)),
            block(latch, Jump(1)),
            block(exit, Return),
        ];
        let result = rewrite_cfg(&f, 16, Some(&X86_64_ISA)).unwrap();
        assert_eq!(result.blocks[6].insts.last().unwrap().op, Copy(13));
        for trips in [0, 1, 2, 3 + gen_.word() % 5] {
            let mut regs: Vec<_> = (0..16).map(|_| gen_.value()).collect();
            regs[10] = trips;
            equivalent(&f, &result, &regs);
        }
    }
}

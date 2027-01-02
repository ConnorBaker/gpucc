#![forbid(unsafe_code)]

pub mod mir_test;
use gpucc_algebra::semiring::{CfgError, ConstAffineEndo, KnownBitsEndo64, Semiring};
use gpucc_algebra::{KnownBits64 as KnownBits, SequentialBackend};
use gpucc_ir::mir::{
    MirFunc, MirInst,
    MirOp::*,
    MirType::{I32, I64},
    NO_VREG,
};
use gpucc_ir::mir_rewrite::{MirDataflow, ValueSummary, analyze_mir, rewrite_mir};
use mir_test::*;
use rustc_hash::FxHashMap;

#[test]
fn strided_inductions_and_shift_or_close_through_separate_latch() {
    let f = [
        block(
            vec![
                int(0, 0),
                int(1, -16),
                int(2, 1),
                int(3, 4),
                int(4, 16),
                int(5, 2),
                int(6, 1),
                int(7, !3),
                int(8, !15),
            ],
            jump(1),
        ),
        block(
            vec![op(9, And, 0, 7), op(10, And, 1, 8), op(11, Or, 2, 6)],
            branch(12, 2, 4),
        ),
        block(
            vec![op(13, Add, 0, 3), op(1, Add, 4, 1), op(2, Shl, 2, 5)],
            jump(3),
        ),
        block(
            vec![op(0, Copy, 13, 0), op(2, Or, 2, 6), op(12, Sub, 12, 6)],
            jump(1),
        ),
        block(vec![op(14, And, 0, 7), op(15, Or, 2, 6)], ret()),
    ];
    let f = function(f, 16);
    let mut r = f.clone();
    let flow = rewrite_mir(&mut r, &SequentialBackend).unwrap();
    assert_eq!(r.vreg_types.len(), 16);

    for (v, low, residue) in [(0, 2, 0), (1, 4, 0), (2, 2, 1)] {
        assert_eq!(flow.entry(1, v).affine.image_coset(0), Some((low, residue)));
        let bits = flow.entry(1, v).known_bits().unwrap();
        assert_eq!(bits.known_ones, residue);
        assert_ne!(bits.known_zeros & (1 << 1), 0);
        assert_eq!(body(&r, 1)[v as usize], op(9 + v, Copy, v, 0));
    }
    let step = flow.definition(f.blocks[2].start_inst as usize + 2);
    assert_eq!(step.affine.image_coset(0), Some((4, 4)));
    assert_eq!(body(&r, 4)[0], op(14, Copy, 0, 0));
    assert_eq!(body(&r, 4)[1], op(15, Copy, 2, 0));
    for n in [0, 1, 2, 34] {
        let mut regs = vec![0; 16];
        regs[12] = n;
        equivalent(&f, &r, &flow, &regs);
    }
}

#[test]
fn opposing_paths_are_not_or_of_must_ones_and_dead_edges_do_not_poison_join() {
    let f = [
        block(vec![int(1, 3), int(2, 5)], branch(0, 1, 2)),
        block(vec![int(3, 0), op(4, Add, 1, 2)], jump(3)),
        block(vec![int(3, 1), int(4, 8)], jump(3)),
        block(vec![op(5, Mul, 4, 2), op(6, Sub, 5, 5)], branch(6, 4, 5)),
        block(vec![int(5, -1)], jump(5)),
        block(vec![op(7, Add, 5, 1)], branch(3, 6, 7)),
        block(vec![], ret()),
        block(vec![], ret()),
    ];
    let f = function(f, 8);
    let mut r = f.clone();
    let flow = rewrite_mir(&mut r, &SequentialBackend).unwrap();
    assert_eq!(
        f.insts.iter().filter(|i| i.op == BrCond).count()
            - r.insts.iter().filter(|i| i.op == BrCond).count(),
        1
    );
    assert_eq!(body(&r, 3)[0], int(5, 40));
    assert_eq!(*body(&r, 3).last().unwrap(), jump(5));
    assert!(!flow.reachable(4));
    assert_eq!(flow.entry(4, 0).known_bits(), None);
    assert_eq!(body(&r, 5)[0], int(7, 43));
    assert_eq!(*body(&r, 5).last().unwrap(), branch(3, 6, 7));
    let three = flow.entry(3, 3).known_bits().unwrap();
    assert_eq!((three.known_zeros, three.known_ones), (!1, 0));
    for x in [0, 1 << 32, u64::MAX] {
        equivalent(&f, &r, &flow, &[x, 0, 0, 0, 0, 0, 0, 0]);
    }
}

#[test]
fn both_extensions_require_proofs_and_redefinitions_kill_stale_copies() {
    let f = [
        block(vec![int(2, 0x7fff_ffff), int(3, 1)], branch(0, 1, 2)),
        block(vec![op(4, And, 1, 2), inst(I32, 5, Copy, 1, 0)], jump(3)),
        block(
            vec![
                MirInst::const_int(4, I32, 123),
                MirInst::const_int(5, I32, -1),
            ],
            jump(3),
        ),
        block(
            vec![
                op(6, ZExt32To64, 4, 0),
                op(7, SExt32To64, 4, 0),
                op(8, ZExt32To64, 5, 0),
                op(9, SExt32To64, 5, 0),
                inst(I32, 10, Copy, 1, 0),
                op(11, Copy, 1, 0),
                op(1, Add, 1, 3),
                op(12, Sub, 11, 3),
                op(13, Add, 10, 1),
                op(14, ZExt32To64, 1, 0),
            ],
            jump(4),
        ),
        block(vec![op(1, Copy, 11, 0), op(15, Sub, 12, 1)], ret()),
    ];
    let f = function(f, 16);
    let mut r = f.clone();
    let flow = rewrite_mir(&mut r, &SequentialBackend).unwrap();
    let insts = body(&r, 3);
    // Actual MIR has distinct 32/64 register classes. Even with a
    // proof, replacing a cross-class conversion with mov.b64 is illegal.
    assert_eq!(insts[0], op(6, ZExt32To64, 4, 0));
    assert_eq!(insts[1], op(7, SExt32To64, 4, 0));
    assert_eq!(insts[2], op(8, ZExt32To64, 5, 0));
    assert_eq!(insts[3], op(9, SExt32To64, 5, 0)); // bit 31 is NOT proven zero
    assert_eq!(insts[9], op(14, ZExt32To64, 1, 0));
    for choice in 0..=1 {
        for input in [0, 0x8000_0000, 0xffff_ffff, 1u64 << 32, u64::MAX] {
            let mut regs = vec![0; 16];
            regs[0] = choice;
            regs[1] = input;
            equivalent(&f, &r, &flow, &regs);
        }
    }
}

#[test]
fn width_wrap_loop_self_edge_and_nonzero_branch() {
    let f = [
        block(
            vec![int(0, 0xffff_fffc), int(1, 4), int(2, -4), int(3, 1)],
            jump(1),
        ),
        block(
            vec![
                inst(I32, 0, Add, 0, 1),
                op(4, ZExt32To64, 0, 0),
                op(5, And, 4, 2),
                op(6, Sub, 6, 3),
            ],
            branch(6, 1, 2),
        ),
        block(vec![op(7, Or, 5, 3)], branch(7, 3, 1)),
        block(vec![], ret()),
    ];
    let f = function(f, 8);
    let mut r = f.clone();
    let flow = rewrite_mir(&mut r, &SequentialBackend).unwrap();
    let bits = flow.entry(1, 0).known_bits().unwrap();
    assert_eq!(bits.known_zeros, 0xffff_ffff_0000_0003);
    assert_eq!(body(&r, 1)[1], op(4, ZExt32To64, 0, 0));
    assert_eq!(body(&r, 1)[2], op(5, Copy, 4, 0));
    assert_eq!(*body(&r, 2).last().unwrap(), jump(3));
    equivalent(&f, &r, &flow, &[0, 0, 0, 0, 0, 0, 5, 0]);
}

#[test]
fn one_misaligned_latch_path_prevents_mask_elimination() {
    // Zero trips and the even-stride arm cannot justify clearing low bits
    // on a *different* arm. Include an arbitrary unaligned live-in as well.
    let f = [
        block(
            vec![int(1, -4), int(2, 4), int(3, 1), op(4, And, 0, 1)],
            jump(1),
        ),
        block(vec![op(5, And, 4, 1)], branch(6, 2, 5)),
        block(vec![op(6, Sub, 6, 3)], branch(7, 3, 4)),
        block(vec![op(4, Add, 4, 2)], jump(1)),
        block(vec![op(4, Add, 4, 3)], jump(1)),
        block(vec![], ret()),
    ];
    let f = function(f, 8);
    let mut r = f.clone();
    let flow = rewrite_mir(&mut r, &SequentialBackend).unwrap();
    assert_eq!(flow.entry(1, 4).affine.image_coset(0), Some((0, 0)));
    assert_eq!(body(&r, 1)[0], op(5, And, 4, 1));
    for choice in [0, 1] {
        equivalent(&f, &r, &flow, &[u64::MAX, 0, 0, 0, 0, 0, 3, choice]);
    }
}

#[test]
fn live_ins_at_a_loop_entry_are_top_but_a_dead_cycle_contributes_zero() {
    // The latch supplies zero for v0, but the first visit to block 0 has
    // arbitrary v0. v1 is first used in an arm, and v8 is never mentioned.
    let f = [
        block(vec![int(2, 4), op(3, Add, 0, 2)], branch(0, 1, 2)),
        block(vec![op(4, Add, 0, 1), int(5, 7)], jump(3)),
        block(vec![op(4, Sub, 3, 1), int(5, 7)], jump(3)),
        block(
            vec![op(6, Add, 4, 5), op(7, Add, 2, 5), store(6, 0)],
            branch(0, 4, 5),
        ),
        block(vec![int(0, 0)], jump(0)),
        block(vec![], ret()),
        block(vec![int(5, -1)], branch(1, 6, 3)),
    ];
    let f = function(f, 9);
    let mut r = f.clone();
    let flow = rewrite_mir(&mut r, &SequentialBackend).unwrap();
    let top = ValueSummary {
        may_zero: KnownBitsEndo64::constant(u64::MAX),
        may_one: KnownBitsEndo64::constant(u64::MAX),
        affine: ConstAffineEndo::TOP,
    };
    assert_eq!(top.known_bits(), Some(KnownBits::UNKNOWN));
    for b in 0..=3 {
        assert!(flow.reachable(b));
        for v in [0, 1, 8] {
            assert_eq!(flow.entry(b, v), top);
        }
    }
    assert!(!flow.reachable(6));
    assert!((0..9).all(|v| flow.entry(6, v).is_zero()));
    assert_eq!(
        flow.definition(f.blocks[6].start_inst as usize),
        ValueSummary::zero()
    );
    assert_eq!(body(&r, 3)[1], int(7, 11));
    assert_eq!(
        f.insts.iter().filter(|i| i.op == BrCond).count()
            - r.insts.iter().filter(|i| i.op == BrCond).count(),
        0
    );
    for x in [0, 1, 1 << 32, 1 << 63, u64::MAX] {
        for y in [0, 7, u64::MAX] {
            equivalent(&f, &r, &flow, &[x, y, 0, 0, 0, 0, 0, 0, 42]);
        }
    }
}

#[test]
fn narrow_latches_zero_extend_but_do_not_narrow_the_live_in() {
    let f = [
        block(
            vec![int(2, 1), int(3, -4), int(4, 4), inst(I32, 5, And, 0, 3)],
            jump(1),
        ),
        block(
            vec![
                op(6, ZExt32To64, 5, 0),
                op(7, SExt32To64, 5, 0),
                op(8, Add, 5, 4),
                op(9, ZExt32To64, 0, 0),
                store(7, 1),
            ],
            branch(1, 2, 5),
        ),
        block(vec![op(1, Sub, 1, 2)], branch(10, 3, 4)),
        block(
            vec![inst(I32, 5, Add, 5, 4), inst(I32, 0, Copy, 5, 0)],
            jump(1),
        ),
        block(
            vec![inst(I32, 5, Sub, 5, 4), inst(I32, 0, Copy, 5, 0)],
            jump(1),
        ),
        block(vec![], ret()),
    ];
    let f = function(f, 11);
    let mut r = f.clone();
    let flow = rewrite_mir(&mut r, &SequentialBackend).unwrap();

    assert_eq!(
        flow.entry(1, 5).known_bits().unwrap().known_zeros,
        0xffff_ffff_0000_0003
    );
    assert_eq!(flow.entry(1, 0).known_bits(), Some(KnownBits::UNKNOWN));
    let insts = body(&r, 1);
    assert_eq!(insts[0], op(6, ZExt32To64, 5, 0));
    assert_eq!(insts[1], op(7, SExt32To64, 5, 0)); // bit 31 can change across the latch
    assert_eq!(insts[3], op(9, ZExt32To64, 0, 0)); // full-width first trip
    for x in [0, 0x7fff_fffc, 0x8000_0000, 0xffff_fffc, 1 << 32, u64::MAX] {
        for n in [0, 1, 2, 5] {
            for add in [0, 1] {
                let regs = equivalent(&f, &r, &flow, &[x, n, 0, 0, 0, 0, 0, 0, 0, 0, add]);
                let start = (x as u32) & !3;
                let delta = 4 * n as u32;
                let low = if add == 1 {
                    start.wrapping_add(delta)
                } else {
                    start.wrapping_sub(delta)
                };
                assert_eq!(regs[6], u64::from(low));
                assert_eq!(regs[7], i64::from(low as i32) as u64);
                assert_eq!(regs[8], u64::from(low) + 4);
                assert_eq!(regs[9], u64::from(if n == 0 { x as u32 } else { low }));
            }
        }
    }
}

#[test]
fn irreducible_two_entry_cycle_preserves_alignment_through_add_and_xor() {
    // Neither block in the SCC {1, 2} dominates the other. Record each
    // in-place update, not just the value left after the final iteration.
    let f = [
        block(
            vec![
                int(2, 4),
                int(3, 1),
                int(4, -4),
                op(5, And, 0, 4),
                int(6, i64::MIN | 8),
            ],
            branch(0, 1, 2),
        ),
        block(
            vec![op(5, Add, 5, 2), op(1, Sub, 1, 3), store(5, 1)],
            branch(1, 2, 3),
        ),
        block(
            vec![op(5, Xor, 5, 6), op(1, Sub, 1, 3), store(5, 1)],
            branch(1, 1, 3),
        ),
        block(vec![op(7, And, 5, 4)], ret()),
    ];
    let f = function(f, 8);
    let mut r = f.clone();
    let flow = rewrite_mir(&mut r, &SequentialBackend).unwrap();
    for b in 1..f.blocks.len() {
        assert_eq!(flow.entry(b, 5).affine.image_coset(0), Some((2, 0)));
    }
    assert_eq!(body(&r, 3)[0], op(7, Copy, 5, 0));
    for x in [0, 1, 1 << 63, u64::MAX] {
        for n in 1..=9 {
            equivalent(&f, &r, &flow, &[x, n, 0, 0, 0, 0, 0, 0]);
        }
    }
}

#[test]
fn nested_loop_conditional_unit_stride_invalidates_outer_alignment() {
    let f = [
        block(
            vec![int(3, 1), int(4, 4), int(5, -4), op(6, And, 0, 5)],
            jump(1),
        ),
        block(vec![op(7, And, 6, 5)], branch(1, 2, 9)),
        block(vec![op(8, Copy, 2, 0)], jump(3)),
        block(vec![op(9, And, 8, 3)], branch(8, 4, 8)),
        block(vec![op(10, And, 9, 3)], branch(10, 5, 6)),
        block(vec![op(6, Add, 6, 3)], jump(7)),
        block(vec![op(6, Add, 6, 4)], jump(7)),
        block(vec![op(8, Sub, 8, 3), store(6, 8)], jump(3)),
        block(vec![op(1, Sub, 1, 3)], jump(1)),
        block(vec![], ret()),
    ];
    let f = function(f, 11);
    let mut r = f.clone();
    let flow = rewrite_mir(&mut r, &SequentialBackend).unwrap();
    for header in [1, 3] {
        assert_eq!(flow.entry(header, 6).affine, ConstAffineEndo::TOP);
    }
    assert_eq!(body(&r, 1)[0], op(7, And, 6, 5));
    assert_eq!(body(&r, 4)[0], op(10, Copy, 9, 0));
    for x in [0, 17, u64::MAX] {
        for outer in 0..=3 {
            for inner in 0..=5 {
                equivalent(&f, &r, &flow, &[x, outer, inner, 0, 0, 0, 0, 0, 0, 0, 0]);
            }
        }
    }
}

#[test]
fn cfg_validation_and_function_wide_fresh_registers() {
    analyze_mir(&function([], 0), &SequentialBackend).unwrap();
    let empty = analyze_mir(
        &function([vec![ret()], vec![jump(1)]], 0),
        &SequentialBackend,
    )
    .unwrap();
    assert!(empty.reachable(0));
    assert!(!empty.reachable(1));
    assert!(matches!(
        analyze_mir(&function([vec![jump(1)]], 0), &SequentialBackend),
        Err(CfgError::NodeOutOfBounds { .. })
    ));
    let f = [
        block(vec![int(1, 8), op(2, Mul, 0, 1)], branch(17, 1, 2)),
        block(vec![op(3, UDiv, 0, 1)], jump(2)),
        block(vec![], ret()),
    ];
    let f = function(f, 18);
    let mut r = f.clone();
    let flow = rewrite_mir(&mut r, &SequentialBackend).unwrap();
    assert_eq!(f.vreg_types.len(), 18);
    assert_eq!(body(&r, 0)[1].dst, 18);
    assert_eq!(body(&r, 1)[0].dst, 19);
    assert_eq!(r.vreg_types.len(), 20);
    for choice in 0..=1 {
        let mut regs = vec![u64::MAX; 18];
        regs[17] = choice;
        equivalent(&f, &r, &flow, &regs);
    }
}

fn verify(summary: ValueSummary, value: u64) {
    let bits = summary.known_bits().unwrap();
    assert_eq!(value & bits.known_zeros, 0);
    assert_eq!(value & bits.known_ones, bits.known_ones);
    let (k, r) = summary.affine.image_coset(0).unwrap();
    assert!((value ^ r).trailing_zeros() >= u32::from(k));
}

#[derive(Debug, PartialEq, Eq)]
enum Event {
    Enter(usize),
    Write(u32, u64),
    Store(u64, u64),
}

/// Check every executed definition, including those overwritten before exit.
/// Use the existing concrete instruction interpreter, not the abstract transfer.
fn run(
    f: &MirFunc,
    initial: &[u64],
    facts: Option<&MirDataflow>,
) -> (Vec<u64>, FxHashMap<u64, u64>, Vec<Event>) {
    let mut regs = initial.to_vec();
    regs.resize(f.vreg_types.len(), 0);
    let mut mem: FxHashMap<_, _> = initial
        .iter()
        .copied()
        .zip(initial.iter().copied().rev())
        .collect();
    let mut trace = vec![];
    let mut pc = 0;
    for _ in 0..256 {
        trace.push(Event::Enter(pc));
        if let Some(df) = facts {
            assert!(df.reachable(pc));
            for (v, &x) in regs.iter().enumerate() {
                verify(df.entry(pc, v as u32), x);
            }
        }
        for (j, &i) in body(f, pc).iter().enumerate() {
            match i.op {
                Ret => {
                    regs.truncate(initial.len());
                    return (regs, mem, trace);
                }
                Br => {
                    pc = i.src0 as usize;
                    break;
                }
                BrCond => {
                    pc = if regs[i.src0 as usize] as u32 == 0 {
                        i.aux as usize
                    } else {
                        i.src1 as usize
                    };
                    break;
                }
                _ => step(i, &mut regs, &mut mem),
            }
            if i.dst != NO_VREG {
                let value = regs[i.dst as usize];
                if let Some(df) = facts {
                    verify(df.definition(f.blocks[pc].start_inst as usize + j), value);
                }
                if (i.dst as usize) < initial.len() {
                    trace.push(Event::Write(i.dst, value));
                }
            } else if i.op == Store {
                let ea = regs[i.src0 as usize];
                trace.push(Event::Store(ea, mem[&ea]));
            }
        }
    }
    panic!("nonterminating CFG");
}
fn equivalent(f: &MirFunc, r: &MirFunc, flow: &MirDataflow, initial: &[u64]) -> Vec<u64> {
    assert_eq!(initial.len(), f.vreg_types.len());
    let original = run(f, initial, Some(flow));
    assert_eq!(
        original,
        run(r, initial, None),
        "original={f:?} rewritten={r:?}"
    );
    original.0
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
    fn insts(&mut self) -> Vec<MirInst> {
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
                    0..=2 => return MirInst::const_int(dst, width, self.value() as i64),
                    3 => Copy,
                    4 => Add,
                    5 => Sub,
                    6 => Mul,
                    7 => UDiv,
                    8 => URem,
                    9 => And,
                    10 => Or,
                    11 => Xor,
                    12 => Shl,
                    13 => LShr,
                    14 => AShr,
                    15 => ZExt32To64,
                    16 => SExt32To64,
                    17 => return inst(width, dst, Load, a, 0),
                    18 => return store(a, b),
                    19 => return inst(width, dst, Add, a, 11),
                    _ => return inst(width, dst, And, a, 14),
                };
                inst(width, dst, op, a, b)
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
            int(11, 1),
            int(12, 4),
            int(13, (gen_.word() & !3) as i64),
            int(14, -4),
        ]);
        let mut latch = gen_.insts();
        latch.extend([op(13, Add, 13, 12), op(10, Sub, 10, 11), store(5, 13)]);
        let mut exit = gen_.insts();
        exit.push(op(0, And, 13, 14));
        let f = [
            block(preheader, jump(1)),
            block(gen_.insts(), branch(10, 2, 6)),
            block(gen_.insts(), branch((gen_.word() % 10) as u32, 3, 4)),
            block(gen_.insts(), jump(5)),
            block(gen_.insts(), jump(5)),
            block(latch, jump(1)),
            block(exit, ret()),
        ];
        let f = function(f, 16);
        let mut r = f.clone();
        let flow = rewrite_mir(&mut r, &SequentialBackend).unwrap();
        assert_eq!(
            *body(&r, 6).iter().rev().nth(1).unwrap(),
            op(0, Copy, 13, 0)
        );
        for trips in [0, 1, 2, 3 + gen_.word() % 5] {
            let mut regs: Vec<_> = (0..16).map(|_| gen_.value()).collect();
            regs[10] = trips;
            equivalent(&f, &r, &flow, &regs);
        }
    }
}

#[test]
fn folded_normal_edge_retains_unwind_and_does_not_invent_call_result_on_throw() {
    let mut f = function(
        [
            block(
                vec![op(0, Param, 0, 0), op(0, Call, 0, 0), int(0, 41), int(1, 1)],
                branch(1, 1, 2),
            ),
            vec![ret()],
            vec![ret()],
            vec![
                op(NO_VREG, EhPad, 0, 1),
                int(2, 1),
                op(3, Add, 0, 2),
                op(NO_VREG, Ret, 3, 0),
            ],
        ],
        4,
    );
    f.blocks[0].succs.push(3);
    let facts = rewrite_mir(&mut f, &SequentialBackend).unwrap();
    assert_eq!(f.blocks[0].succs, [1, 3]);
    assert_eq!(*body(&f, 0).last().unwrap(), jump(1));
    assert!(!facts.reachable(2));
    assert!(facts.reachable(3));
    assert_eq!(facts.entry(3, 0).known_bits(), Some(KnownBits::UNKNOWN));
    assert_eq!(body(&f, 3)[2].op, Add);
}

#[test]
fn coincident_conditional_targets_around_an_unwind_edge_become_one_successor() {
    let mut f = function(
        [
            block(vec![op(0, Call, 0, 0)], branch(0, 1, 1)),
            vec![ret()],
            vec![op(NO_VREG, EhPad, 0, 1), ret()],
        ],
        1,
    );
    f.blocks[0].succs.insert(1, 2);
    let facts = rewrite_mir(&mut f, &SequentialBackend).unwrap();
    assert!(facts.reachable(1) && facts.reachable(2));
    assert_eq!(body(&f, 0).last(), Some(&jump(1)));
    assert_eq!(f.blocks[0].succs, [1, 2]);
}

#[test]
fn loop_carried_call_result_and_unwind_path_both_reach_the_next_iteration() {
    use gpucc_ir::mir::{compute_mir_block_liveness, optimize_and_analyze_mir_func};
    // Normal and unwind paths reconverge at the loop header. On throw,
    // the landing pad observes the pre-call value, not the result or 42.
    for call in [Call, CallIndirect] {
        let callee = if call == Call { 0 } else { 4 };
        let mut f = function(
            [
                block(vec![op(4, Param, 0, 0), int(0, 2), int(1, 1)], jump(1)),
                block(vec![op(3, And, 0, 1)], branch(3, 2, 3)),
                vec![op(NO_VREG, Ret, 0, 0)],
                block(
                    vec![op(0, call, callee, 0), op(5, And, 0, 1)],
                    branch(5, 1, 4),
                ),
                block(vec![int(0, 42)], jump(1)),
                block(vec![op(NO_VREG, EhPad, 0, 1), op(0, Add, 0, 1)], jump(1)),
            ],
            6,
        );
        f.call_symbols.push("may_throw".into());
        f.blocks[3].succs.push(5);
        let facts = analyze_mir(&f, &SequentialBackend).unwrap();
        for b in [1, 5] {
            assert!(facts.reachable(b));
            let value = facts.entry(b, 0);
            assert_eq!(value.known_bits(), Some(KnownBits::UNKNOWN));
            assert_eq!(value.affine, ConstAffineEndo::TOP);
        }
        optimize_and_analyze_mir_func(&mut f, &SequentialBackend);
        assert_eq!(body(&f, 1).last(), Some(&branch(3, 2, 3)));
        assert_eq!(body(&f, 3).last(), Some(&branch(5, 1, 4)));
        let live = compute_mir_block_liveness(&f, &SequentialBackend);
        assert!(live.block_live_in[3].contains(0));
        assert!(live.exceptional_live_in(3).unwrap().contains(0));
    }
}

#[test]
fn invalid_folded_target_is_not_inserted_into_the_cfg() {
    let mut f = function([block(vec![int(0, 1)], branch(0, 7, 1)), vec![ret()]], 1);
    // Even if a stale successor list omitted this edge, do not introduce
    // an unchecked out-of-bounds block number into liveness or codegen.
    f.blocks[0].succs = vec![1];
    assert!(matches!(
        rewrite_mir(&mut f, &SequentialBackend),
        Err(CfgError::NodeOutOfBounds { node: 7, .. })
    ));
    assert_eq!(body(&f, 0).last(), Some(&branch(0, 7, 1)));
    assert_eq!(f.blocks[0].succs, [1]);
}

#[test]
fn missing_latch_successor_must_not_leave_a_stale_entry_constant() {
    let mut f = function(
        [
            block(vec![int(0, 1)], jump(1)),
            vec![branch(0, 2, 3)],
            block(vec![int(0, 0)], jump(1)),
            vec![ret()],
        ],
        1,
    );
    f.blocks[2].succs.clear();
    let before = analyze_mir(&f, &SequentialBackend).unwrap();
    assert!(before.reachable(3));
    let facts = rewrite_mir(&mut f, &SequentialBackend).unwrap();
    assert_eq!(facts.entry(1, 0).known_bits().unwrap().as_constant(), None);
    assert!(facts.reachable(3));
    assert_eq!(body(&f, 1), [branch(0, 2, 3)]);
    assert_eq!(f.blocks[2].succs, [1]);
}

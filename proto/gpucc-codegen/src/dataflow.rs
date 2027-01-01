//! Loop-aware rewriting over mutable virtual registers.
//!
//! A node in the value-flow graph is a `(block, live-in register)` or a
//! definition, not a register name. Edges read the *old* reaching definition
//! before installing a new one. In particular, `t = i + 4; i = t` gives a
//! genuine affine back-edge even if the two instructions are in different
//! blocks. No cross-block copy link is ever passed to the peephole engine.
//!
//! `KnownBitsEndo64::add` is Boolean OR, **not** a join of must-be-one facts.
//! We solve for both possibilities (may be zero, may be one) and complement
//! them at the consumer. A third, 2-adic channel retains affine recurrences
//! which cannot be represented by independent bit lanes. All three channels
//! use the same Tarjan / Kleene-star solver in `gpucc_algebra`.

use gpucc_algebra::semiring::{
    CfgError, ConstAffineEndo, FlatCfg, KnownBitsEndo64, SelfAction, Semiring, StarSemiring,
    solve_forward_dataflow,
};

use crate::isa::TargetIsa;
use crate::rewrite::{
    IntWidth, KnownBits, RewriteInst, RewriteOp, RewriteStats, count_vregs, infer_known_bits,
    rewrite_with_facts,
};

/// Block numbers index the input slice; block zero is the function entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewriteBlock {
    pub insts: Vec<RewriteInst>,
    pub terminator: RewriteTerminator,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RewriteTerminator {
    Return,
    Jump(u32),
    /// Test the full register for nonzero. I32 writes already clear bits 32..63.
    Branch {
        cond: u32,
        if_true: u32,
        if_false: u32,
    },
}

impl RewriteTerminator {
    fn successors(self) -> impl Iterator<Item = u32> {
        match self {
            Self::Return => [None, None],
            Self::Jump(to) => [Some(to), None],
            Self::Branch {
                if_true, if_false, ..
            } => [Some(if_true), Some(if_false)],
        }
        .into_iter()
        .flatten()
    }

    fn fold(self, bits: &[KnownBits]) -> Self {
        if let Self::Branch {
            cond,
            if_true,
            if_false,
        } = self
        {
            let test = bits[cond as usize];
            if if_true == if_false || test.known_ones != 0 {
                return Self::Jump(if_true);
            }
            if test.known_zeros == u64::MAX {
                return Self::Jump(if_false);
            }
        }
        self
    }
}

/// Product semiring in execution order. Solved values include the unknown
/// input seed, so `affine.image_coset(0)` is the unconditional low-bit fact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueSummary {
    pub may_zero: KnownBitsEndo64,
    pub may_one: KnownBitsEndo64,
    pub affine: ConstAffineEndo,
}

impl Semiring for ValueSummary {
    fn zero() -> Self {
        Self {
            may_zero: KnownBitsEndo64::ZERO,
            may_one: KnownBitsEndo64::ZERO,
            affine: ConstAffineEndo::ZERO,
        }
    }
    fn one() -> Self {
        Self {
            may_zero: KnownBitsEndo64::ONE,
            may_one: KnownBitsEndo64::ONE,
            affine: ConstAffineEndo::ONE,
        }
    }
    fn add(&self, rhs: &Self) -> Self {
        Self {
            may_zero: self.may_zero.add(&rhs.may_zero),
            may_one: self.may_one.add(&rhs.may_one),
            affine: self.affine.add(&rhs.affine),
        }
    }
    fn mul(&self, rhs: &Self) -> Self {
        Self {
            may_zero: self.may_zero.mul(&rhs.may_zero),
            may_one: self.may_one.mul(&rhs.may_one),
            affine: self.affine.mul(&rhs.affine),
        }
    }
}

impl StarSemiring for ValueSummary {
    fn star(&self) -> Self {
        Self {
            may_zero: self.may_zero.star(),
            may_one: self.may_one.star(),
            affine: self.affine.star(),
        }
    }
}

fn low_mask(k: u32) -> u64 {
    1u64.checked_shl(k).unwrap_or(0).wrapping_sub(1)
}

/// Preserve just the low `k` bits, losing any assertion about the upper bits.
/// The hull of x and x+2^k is precisely that coset.
fn modulo(k: u32) -> ConstAffineEndo {
    ConstAffineEndo::ONE.add(&ConstAffineEndo::offset(1i64.checked_shl(k).unwrap_or(0)))
}

impl ValueSummary {
    const UNKNOWN: Self = Self {
        may_zero: KnownBitsEndo64::constant(u64::MAX),
        may_one: KnownBitsEndo64::constant(u64::MAX),
        affine: ConstAffineEndo::TOP,
    };

    /// `None` denotes an unreachable program point, never a usable constant.
    pub fn known_bits(self) -> Option<KnownBits> {
        let (k, residue) = ConstAffineEndo::TOP.mul(&self.affine).image_coset(0)?;
        let bits = KnownBits {
            known_zeros: !self.may_one.apply(u64::MAX)?,
            known_ones: !self.may_zero.apply(u64::MAX)?,
        };
        Some(bits.refine(KnownBits {
            known_zeros: low_mask(k.into()) & !residue,
            known_ones: residue,
        }))
    }

    /// Embed an independent proof about this definition. Keep a nontrivial
    /// affine edge symbolic so that the solver can close it around a loop.
    fn constrain(mut self, proof: KnownBits) -> Self {
        self.may_zero = self
            .may_zero
            .mul(&KnownBitsEndo64::bit_clear(proof.known_ones));
        self.may_one = self
            .may_one
            .mul(&KnownBitsEndo64::bit_clear(proof.known_zeros));
        let k = (proof.known_zeros | proof.known_ones).trailing_ones();
        if k == 64 {
            self.affine = ConstAffineEndo::constant(proof.known_ones as i64);
        } else if k != 0 && self.affine == ConstAffineEndo::TOP {
            self.affine = ConstAffineEndo::constant(proof.known_ones as i64).mul(&modulo(k));
        }
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockFacts {
    pub reachable: bool,
    /// One path summary per register on entry to this block.
    pub entry: Vec<ValueSummary>,
    /// Sparse updates, indexed by original instruction. `None` for a store.
    /// Replay these over `entry` to recover the full state at any point.
    pub definitions: Vec<Option<ValueSummary>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CfgDataflow {
    pub num_vregs: usize,
    pub blocks: Vec<BlockFacts>,
}

#[derive(Clone, Debug)]
pub struct CfgRewriteResult {
    pub blocks: Vec<RewriteBlock>,
    /// Includes fresh temporaries synthesized anywhere in the function.
    pub num_vregs: usize,
    pub stats: Vec<RewriteStats>,
    pub branches_folded: usize,
    /// Facts in *original* instruction coordinates.
    pub dataflow: CfgDataflow,
}

fn destination(inst: &RewriteInst) -> Option<u32> {
    inst.dst
        .filter(|_| !matches!(inst.op, RewriteOp::Store { .. }))
}

/// Select a unary dependency using only facts already proved for *all*
/// incoming paths. An unsupported binary operation is a clobber, not an
/// identity. Its local KnownBits transfer can still prove individual bits.
fn transfer(
    inst: RewriteInst,
    dst: u32,
    bits: &[KnownBits],
    proof: KnownBits,
) -> (u32, ValueSummary) {
    use RewriteOp::*;
    let w = inst.width;
    let constant = |v: u32| bits[v as usize].as_const(w);
    let affine = |mul, add| ValueSummary {
        affine: ConstAffineEndo::affine(mul, add),
        ..ValueSummary::UNKNOWN
    };
    let (src, mut weight) = match inst.op {
        Copy(v) => (v, ValueSummary::one()),
        ZExt32(v) | SExt32(v) => {
            let pass_low = KnownBitsEndo64::bit_or(!IntWidth::I32.mask());
            (
                v,
                ValueSummary {
                    may_zero: pass_low,
                    may_one: pass_low,
                    affine: modulo(32),
                },
            )
        }
        Add(a, b) | Sub(a, b) | Mul(a, b) | And(a, b) | Or(a, b) | Xor(a, b) => {
            let (v, c, reversed) = if let Some(c) = constant(b) {
                (a, c, false)
            } else if let Some(c) = constant(a) {
                (b, c, true)
            } else {
                return (dst, ValueSummary::UNKNOWN.constrain(proof));
            };
            let mask = w.to_unsigned(c);
            let weight = match inst.op {
                Add(..) => affine(1, c),
                Sub(..) if reversed => affine(-1, c),
                Sub(..) => affine(1, c.wrapping_neg()),
                Mul(..) => affine(c, 0),
                And(..) => ValueSummary {
                    may_zero: KnownBitsEndo64::bit_or(!mask),
                    may_one: KnownBitsEndo64::bit_and(mask),
                    affine: modulo(mask.trailing_ones()),
                },
                Or(..) => ValueSummary {
                    may_zero: KnownBitsEndo64::bit_clear(mask),
                    may_one: KnownBitsEndo64::bit_or(mask),
                    // For example (x << 2) | 1 is exactly 4*x + 1.
                    affine: if mask & !bits[v as usize].known_zeros == 0 {
                        ConstAffineEndo::offset(c)
                    } else {
                        modulo(mask.trailing_zeros())
                    },
                },
                Xor(..) => ValueSummary {
                    may_zero: KnownBitsEndo64::bit_or(mask),
                    may_one: KnownBitsEndo64::bit_or(mask),
                    affine: modulo(mask.trailing_zeros()),
                },
                _ => unreachable!(),
            };
            (v, weight)
        }
        Shl(a, b) if constant(b).is_some() => {
            let shift = constant(b).unwrap() as u64 & w.shift_mask();
            (a, affine(1i64 << shift, 0))
        }
        _ => (dst, ValueSummary::UNKNOWN),
    };
    // An I32 write zeroes the upper word, *not* the upper word of the
    // mathematical 64-bit affine result. Keep only the congruence mod 2^32.
    if w == IntWidth::I32 {
        weight.affine = weight.affine.mul(&modulo(32));
        weight.may_zero = weight.may_zero.mul(&KnownBitsEndo64::bit_or(!w.mask()));
    }
    (src, weight.constrain(proof))
}

/// Analyze all paths starting at block zero with arbitrary initial register
/// contents. `num_vregs` is a lower bound (including live-ins not mentioned in
/// any instruction). Invalid branch targets are errors even in dead blocks.
///
/// The solver computes closed paths for the current unary transfers. Each
/// subsequent round can specialize more operands or eliminate impossible
/// edges using those proofs. Refinement only adds known bits, so termination
/// does not depend on a trip-count heuristic. Storage is O(blocks * registers
/// + instructions), not a full register snapshot at every instruction.
pub fn analyze_cfg(blocks: &[RewriteBlock], mut num_vregs: usize) -> Result<CfgDataflow, CfgError> {
    let mut edges = Vec::new();
    for (b, block) in blocks.iter().enumerate() {
        num_vregs = count_vregs(&block.insts, num_vregs);
        if let RewriteTerminator::Branch { cond, .. } = block.terminator {
            num_vregs = num_vregs.max(cond as usize + 1);
        }
        edges.extend(block.terminator.successors().map(|to| (b as u32, to)));
    }
    FlatCfg::from_edges(blocks.len(), &edges)?;
    if blocks.is_empty() {
        return Ok(CfgDataflow {
            blocks: vec![],
            num_vregs,
        });
    }

    let stride = num_vregs.max(1); // also carry reachability in register-free CFGs
    let mut nodes = 0;
    let mut start = Vec::with_capacity(blocks.len());
    for block in blocks {
        start.push(nodes);
        nodes += stride + block.insts.len();
    }
    let mut init = vec![SelfAction(ValueSummary::zero()); nodes];
    init[..stride].fill(SelfAction(ValueSummary::UNKNOWN));
    let mut hints = vec![KnownBits::UNKNOWN; nodes];
    let mut weights = Vec::new();
    let solved = loop {
        edges.clear();
        weights.clear();
        for (b, block) in blocks.iter().enumerate() {
            let first = start[b] + stride;
            let mut reaching: Vec<_> = (start[b]..first).collect();
            let mut bits = hints[start[b]..first].to_vec();
            for (i, &inst) in block.insts.iter().enumerate() {
                let Some(dst) = destination(&inst) else {
                    continue;
                };
                let node = first + i;
                let proof = infer_known_bits(inst, &bits).refine(hints[node]);
                let (src, weight) = transfer(inst, dst, &bits, proof);
                edges.push((reaching[src as usize] as u32, node as u32));
                weights.push(weight);
                reaching[dst as usize] = node;
                bits[dst as usize] = proof;
            }
            for succ in block.terminator.fold(&bits).successors() {
                for (v, &src) in reaching.iter().enumerate() {
                    edges.push((src as u32, (start[succ as usize] + v) as u32));
                    weights.push(ValueSummary::one());
                }
            }
        }
        let graph = FlatCfg::from_edges(nodes, &edges)?;
        let values = solve_forward_dataflow(&graph, &weights, &init);
        let mut changed = false;
        for (hint, value) in hints.iter_mut().zip(&values) {
            if let Some(bits) = value.0.known_bits() {
                let next = hint.refine(bits);
                changed |= *hint != next;
                *hint = next;
            }
        }
        if !changed {
            break values;
        }
    };

    let facts = blocks
        .iter()
        .enumerate()
        .map(|(b, block)| {
            let base = start[b];
            BlockFacts {
                reachable: !solved[base].0.is_zero(),
                entry: solved[base..base + num_vregs].iter().map(|s| s.0).collect(),
                definitions: block
                    .insts
                    .iter()
                    .enumerate()
                    .map(|(i, inst)| destination(inst).map(|_| solved[base + stride + i].0))
                    .collect(),
            }
        })
        .collect();
    Ok(CfgDataflow {
        num_vregs,
        blocks: facts,
    })
}

/// Apply the ordinary target-aware rewrite sweep in each block, seeding it
/// with the solved entry and definition facts. Block numbering is preserved.
pub fn rewrite_cfg(
    blocks: &[RewriteBlock],
    num_vregs: usize,
    isa: Option<&dyn TargetIsa>,
) -> Result<CfgRewriteResult, CfgError> {
    let dataflow = analyze_cfg(blocks, num_vregs)?;
    let mut next = dataflow.num_vregs;
    let mut rewritten = Vec::with_capacity(blocks.len());
    let mut stats = Vec::with_capacity(blocks.len());
    let mut branches_folded = 0;
    for (block, facts) in blocks.iter().zip(&dataflow.blocks) {
        let entry: Vec<_> = facts
            .entry
            .iter()
            .map(|s| s.known_bits().unwrap_or_default())
            .collect();
        let outputs: Vec<_> = facts
            .definitions
            .iter()
            .map(|s| s.and_then(ValueSummary::known_bits))
            .collect();
        let result = rewrite_with_facts(&block.insts, next, isa, &entry, &outputs);
        let terminator = block.terminator.fold(&result.known_bits);
        branches_folded += usize::from(terminator != block.terminator);
        next = result.known_bits.len();
        stats.push(result.stats);
        rewritten.push(RewriteBlock {
            insts: result.insts,
            terminator,
        });
    }
    Ok(CfgRewriteResult {
        blocks: rewritten,
        num_vregs: next,
        stats,
        branches_folded,
        dataflow,
    })
}

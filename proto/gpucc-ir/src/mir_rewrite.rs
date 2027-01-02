//! Modular arithmetic and closed-semiring dataflow directly on the MIR stream.
//!
//! A vreg need not be SSA. Each definition reads the *previous* reaching
//! definitions, including on a backedge. The value graph has one node per
//! instruction and block, plus only the live-ins, not blocks × registers.
//! `KnownBitsEndo64` joins with OR: track *possibilities* for zero and one
//! separately, then complement. The affine channel closes strided inductions.

use crate::mir::{
    BitIntrinsicKind, ExecSpace, MirBlock, MirCond, MirFunc, MirInst, MirOp, MirType, NO_VREG,
    compute_mir_block_liveness,
};
use gpucc_algebra::semiring::{
    CfgError, ConstAffineEndo, FlatCfg, KnownBitsEndo64, SelfAction, Semiring, StarSemiring,
    solve_forward_dataflow,
};
use gpucc_algebra::{ComputeBackend, KnownBits64 as KnownBits};
use std::borrow::Cow;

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
        Some(bits.meet_const(KnownBits {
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

fn eval_int_cmp(cond: MirCond, is64: bool, a: i64, b: i64) -> bool {
    if is64 {
        match cond {
            MirCond::Eq => a == b,
            MirCond::Ne => a != b,
            MirCond::SLt => a < b,
            MirCond::SLe => a <= b,
            MirCond::SGt => a > b,
            MirCond::SGe => a >= b,
            MirCond::ULt => (a as u64) < (b as u64),
            MirCond::ULe => (a as u64) <= (b as u64),
            MirCond::UGt => (a as u64) > (b as u64),
            MirCond::UGe => (a as u64) >= (b as u64),
        }
    } else {
        match cond {
            MirCond::Eq => (a as u32) == (b as u32),
            MirCond::Ne => (a as u32) != (b as u32),
            MirCond::SLt => (a as i32) < (b as i32),
            MirCond::SLe => (a as i32) <= (b as i32),
            MirCond::SGt => (a as i32) > (b as i32),
            MirCond::SGe => (a as i32) >= (b as i32),
            MirCond::ULt => (a as u32) < (b as u32),
            MirCond::ULe => (a as u32) <= (b as u32),
            MirCond::UGt => (a as u32) > (b as u32),
            MirCond::UGe => (a as u32) >= (b as u32),
        }
    }
}

// Arithmetic uses machine words. I8/I16 describe narrow memory accesses;
// truncation / extension in registers is explicit. Do not infer zeroes from
// the ABI of a live-in, an opaque call, or a signed load.
fn width(ty: MirType) -> u32 {
    if ty.is_64bit() || ty == MirType::F64 {
        64
    } else {
        32
    }
}

fn truncate(x: KnownBits, mask: u64) -> KnownBits {
    KnownBitsEndo64::bit_and(mask).transfer_known_bits(x)
}

fn extend(x: KnownBits, n: u32) -> KnownBits {
    let ext = |v: u64| (((v << (64 - n)) as i64) >> (64 - n)) as u64;
    KnownBits {
        known_zeros: ext(x.known_zeros),
        known_ones: ext(x.known_ones),
    }
}

fn invert(x: KnownBits) -> KnownBits {
    KnownBits {
        known_zeros: x.known_ones,
        known_ones: x.known_zeros,
    }
}

// Carry into each bit is monotone in all the less significant input bits.
// Compare the carries at the smallest and largest possible operands.
fn add(x: KnownBits, y: KnownBits, carry: u64) -> KnownBits {
    let sum = |a: u64, b: u64| a.wrapping_add(b).wrapping_add(carry);
    let lo = sum(x.known_ones, y.known_ones);
    let hi = sum(!x.known_zeros, !y.known_zeros);
    let known = !(lo ^ hi) & (x.known_ones | x.known_zeros) & (y.known_ones | y.known_zeros);
    KnownBits {
        known_zeros: !lo & known,
        known_ones: lo & known,
    }
}

fn shift_amount(space: ExecSpace, i: MirInst, count: u64) -> Option<u32> {
    let w = width(i.ty);
    // PTX saturates where the host ISAs mask. Only specialize portable
    // counts in functions which may also be emitted for the device.
    (space == ExecSpace::Host || count < w as u64).then_some(count as u32 & (w - 1))
}

fn constant_float(i: MirInst, lhs_ty: MirType, x: u64, y: Option<u64>) -> Option<u64> {
    use MirOp::*;
    let a = f32::from_bits(x as u32);
    let d = f64::from_bits(x);
    match i.op {
        Copy => Some(x),
        F32ToF64 => Some((a as f64).to_bits()),
        F64ToF32 => Some((d as f32).to_bits().into()),
        SIToF64 => Some(
            (if lhs_ty.is_64bit() {
                x as i64 as f64
            } else {
                x as i32 as f64
            })
            .to_bits(),
        ),
        F64ToSI => {
            // Rust saturates, while e.g. x86 CVTTSD2SI returns integer
            // indefinite on NaN or overflow. Fold only a representable result.
            let limit = (1u64 << (width(i.ty) - 1)) as f64;
            (-limit..limit)
                .contains(&d.trunc())
                .then_some(d as i64 as u64)
        }
        Neg if i.ty == MirType::F32 => Some((-a).to_bits().into()),
        Neg => Some((-d).to_bits()),
        Cmp => {
            let (a, b) = if lhs_ty == MirType::F32 {
                (a as f64, f32::from_bits(y? as u32) as f64)
            } else {
                (d, f64::from_bits(y?))
            };
            Some(u64::from(match MirCond::from_u16(i.aux) {
                MirCond::Eq => a == b,
                MirCond::Ne => a != b,
                MirCond::SLt | MirCond::ULt => a < b,
                MirCond::SLe | MirCond::ULe => a <= b,
                MirCond::SGt | MirCond::UGt => a > b,
                MirCond::SGe | MirCond::UGe => a >= b,
            }))
        }
        _ if i.ty == MirType::F32 => {
            let b = f32::from_bits(y? as u32);
            Some(
                match i.op {
                    Add => a + b,
                    Sub => a - b,
                    Mul => a * b,
                    SDiv | UDiv => a / b,
                    _ => return None,
                }
                .to_bits()
                .into(),
            )
        }
        _ if i.ty == MirType::F64 => {
            let b = f64::from_bits(y?);
            Some(
                match i.op {
                    Add => d + b,
                    Sub => d - b,
                    Mul => d * b,
                    SDiv | UDiv => d / b,
                    _ => return None,
                }
                .to_bits(),
            )
        }
        _ => None,
    }
}

fn infer(space: ExecSpace, types: &[MirType], i: MirInst, bits: &[KnownBits]) -> KnownBits {
    use MirOp::*;
    let w = width(i.ty);
    let mask = low_mask(w);
    let const_bits = |v: u64| KnownBits::from_constant(v & mask);
    let unknown = KnownBits::UNKNOWN;
    match i.op {
        ConstInt | ConstF64 => return const_bits(i.const_int_val() as u64),
        ConstF32 => return const_bits(i.src0.into()),
        Load if i.ty == MirType::U8 => return truncate(unknown, 255),
        Load if i.ty == MirType::U16 => return truncate(unknown, 65535),
        _ => {}
    }
    let (_, n) = i.inline_uses();
    if n == 0 || i.ty.is_v128() {
        return unknown;
    }
    let lhs_ty = types[i.src0 as usize];
    let x = bits[i.src0 as usize];
    let y = if n >= 2 {
        bits[i.src1 as usize]
    } else {
        unknown
    };
    if i.ty.is_float() || lhs_ty.is_float() {
        return x
            .as_constant()
            .and_then(|v| constant_float(i, lhs_ty, v, y.as_constant()))
            .map_or(unknown, const_bits);
    }
    let a = truncate(x, mask).as_constant();
    let b = truncate(y, mask).as_constant();
    let same_reg = i.src0 == i.src1;
    let out = match i.op {
        Copy => x,
        ZExt8 => truncate(x, 255),
        ZExt16 => truncate(x, 65535),
        ZExt32To64 | Trunc64To32 => truncate(x, u32::MAX.into()),
        SExt8 => extend(x, 8),
        SExt16 => extend(x, 16),
        SExt32To64 => extend(x, 32),
        BitNot => invert(x),
        Neg => add(KnownBits::from_constant(0), invert(x), 1),
        BitIntrinsic => {
            return x.as_constant().map_or(unknown, |v| {
                const_bits(BitIntrinsicKind::from_u16(i.aux).eval_const(v as i64) as u64)
            });
        }
        Sub | Xor if same_reg => return const_bits(0),
        Add | PtrAdd => add(x, y, 0),
        Sub => add(x, invert(y), 1),
        And => KnownBits {
            known_ones: x.known_ones & y.known_ones,
            known_zeros: x.known_zeros | y.known_zeros,
        },
        Or => KnownBits {
            known_ones: x.known_ones | y.known_ones,
            known_zeros: x.known_zeros & y.known_zeros,
        },
        Xor => KnownBits {
            known_ones: (x.known_ones & y.known_zeros) | (x.known_zeros & y.known_ones),
            known_zeros: (x.known_zeros & y.known_zeros) | (x.known_ones & y.known_ones),
        },
        Mul => {
            if let (Some(a), Some(b)) = (a, b) {
                return const_bits(a.wrapping_mul(b));
            }
            KnownBits {
                known_zeros: low_mask(x.min_alignment_log2() + y.min_alignment_log2()),
                known_ones: 0,
            }
        }
        UDiv | URem | SDiv | SRem => {
            let signed = |v: u64| ((v << (64 - w)) as i64) >> (64 - w);
            if let (Some(a), Some(b)) = (a, b) {
                if b == 0 || (matches!(i.op, SDiv | SRem) && a == 1 << (w - 1) && b == mask) {
                    return unknown;
                }
                return const_bits(match i.op {
                    UDiv => a / b,
                    URem => a % b,
                    SDiv => (signed(a) / signed(b)) as u64,
                    _ => (signed(a) % signed(b)) as u64,
                });
            }
            if matches!(i.op, URem | SRem) && b == Some(1) {
                return const_bits(0);
            }
            if i.op == URem && b.is_some_and(u64::is_power_of_two) {
                truncate(x, b.unwrap() - 1)
            } else {
                unknown
            }
        }
        Shl | LShr | AShr => {
            let Some(s) = b.and_then(|v| shift_amount(space, i, v)) else {
                return truncate(unknown, mask);
            };
            match i.op {
                Shl => KnownBits {
                    known_zeros: (x.known_zeros << s) | low_mask(s),
                    known_ones: x.known_ones << s,
                },
                LShr => KnownBits {
                    known_zeros: (x.known_zeros >> s) | !low_mask(w - s),
                    known_ones: (x.known_ones & mask) >> s,
                },
                _ => extend(
                    KnownBits {
                        known_zeros: x.known_zeros >> s,
                        known_ones: x.known_ones >> s,
                    },
                    w - s,
                ),
            }
        }
        Cmp => {
            let cond = MirCond::from_u16(i.aux);
            if let (Some(a), Some(b)) = (x.as_constant(), y.as_constant()) {
                return const_bits(eval_int_cmp(cond, lhs_ty.is_64bit(), a as i64, b as i64) as u64);
            }
            if same_reg {
                return const_bits(eval_int_cmp(cond, lhs_ty.is_64bit(), 0, 0) as u64);
            }
            truncate(unknown, 1)
        }
        _ => return unknown,
    };
    truncate(out, mask)
}

// Select a unary dependency for each definition. None means a clobber:
// depend only on the block's reachability, not a spurious previous value.
fn transfer(
    f: &MirFunc,
    i: MirInst,
    bits: &[KnownBits],
    proof: KnownBits,
) -> (Option<u32>, ValueSummary) {
    use MirOp::*;
    let w = width(i.ty);
    let clobber = || (None, ValueSummary::UNKNOWN.constrain(proof));
    if proof.as_constant().is_some() || i.ty.is_fp_or_simd() {
        return clobber();
    }
    let c = |v: u32| truncate(bits[v as usize], low_mask(w)).as_constant();
    let affine = |mul, add| ValueSummary {
        affine: ConstAffineEndo::affine(mul, add),
        ..ValueSummary::UNKNOWN
    };
    let (v, mut edge) = match i.op {
        Copy => (i.src0, ValueSummary::one()),
        ZExt8 | ZExt16 | ZExt32To64 | Trunc64To32 | SExt8 | SExt16 | SExt32To64 => {
            let n = match i.op {
                ZExt8 | SExt8 => 8,
                ZExt16 | SExt16 => 16,
                _ => 32,
            };
            let pass = KnownBitsEndo64::bit_or(!low_mask(n));
            (
                i.src0,
                ValueSummary {
                    may_zero: pass,
                    may_one: pass,
                    affine: modulo(n),
                },
            )
        }
        Add | PtrAdd | Sub | Mul | And | Or | Xor => {
            let (v, m, rev) = if let Some(m) = c(i.src1) {
                (i.src0, m, false)
            } else if let Some(m) = c(i.src0) {
                (i.src1, m, true)
            } else {
                return clobber();
            };
            let k = m as i64;
            (
                v,
                match i.op {
                    Add | PtrAdd => affine(1, k),
                    Sub if rev => affine(-1, k),
                    Sub => affine(1, k.wrapping_neg()),
                    Mul => affine(k, 0),
                    And => ValueSummary {
                        may_zero: KnownBitsEndo64::bit_or(!m),
                        may_one: KnownBitsEndo64::bit_and(m),
                        affine: modulo(m.trailing_ones()),
                    },
                    Or => ValueSummary {
                        may_zero: KnownBitsEndo64::bit_clear(m),
                        may_one: KnownBitsEndo64::bit_or(m),
                        affine: if m & !bits[v as usize].known_zeros == 0 {
                            ConstAffineEndo::offset(k)
                        } else {
                            modulo(m.trailing_zeros())
                        },
                    },
                    Xor => ValueSummary {
                        may_zero: KnownBitsEndo64::bit_or(m),
                        may_one: KnownBitsEndo64::bit_or(m),
                        affine: modulo(m.trailing_zeros()),
                    },
                    _ => unreachable!(),
                },
            )
        }
        Shl if let Some(s) = c(i.src1).and_then(|v| shift_amount(f.exec_space, i, v)) => {
            (i.src0, affine(1i64 << s, 0))
        }
        _ => return clobber(),
    };
    if w == 32 {
        edge.affine = edge.affine.mul(&modulo(32));
        edge.may_zero = edge.may_zero.mul(&KnownBitsEndo64::bit_or(!low_mask(32)));
    }
    (Some(v), edge.constrain(proof))
}

fn range(b: &MirBlock) -> std::ops::Range<usize> {
    b.start_inst as usize..(b.start_inst + b.inst_len) as usize
}

fn branch(i: MirInst, x: KnownBits) -> Option<u32> {
    // Both host emitters and PTX test a 32-bit predicate.
    let no = u32::from(i.aux);
    if i.src1 == no || x.known_ones as u32 != 0 {
        Some(i.src1)
    } else if x.known_zeros as u32 == u32::MAX {
        Some(no)
    } else {
        None
    }
}

/// Path facts in the coordinates of the original MIR, before inserting any
/// fresh temporaries. A missing live-in is unconstrained, not unreachable.
#[derive(Debug, PartialEq, Eq)]
pub struct MirDataflow {
    entries: Vec<Vec<(u32, usize)>>,
    values: Vec<SelfAction<ValueSummary>>,
}

impl MirDataflow {
    pub fn reachable(&self, block: usize) -> bool {
        !self.values[block].0.is_zero()
    }
    pub fn entry(&self, block: usize, reg: u32) -> ValueSummary {
        let live = &self.entries[block];
        match live.binary_search_by_key(&reg, |&(v, _)| v) {
            Ok(i) => self.values[live[i].1].0,
            Err(_) => self.values[block].0,
        }
    }
    /// Only meaningful for instructions with a destination.
    pub fn definition(&self, index: usize) -> ValueSummary {
        self.values[self.entries.len() + index].0
    }
}

// The emitters branch to the terminator operands; liveness follows succs.
// Never solve on a graph missing a real edge (especially a loop latch).
// Well-formed MIR takes the borrowed path, with no copy of the function.
fn checked_cfg(f: &MirFunc) -> Result<Cow<'_, MirFunc>, CfgError> {
    let n = f.blocks.len();
    // Validate even dead edges before indexing successor liveness.
    for (edge_index, &node) in f.blocks.iter().flat_map(|bb| &bb.succs).enumerate() {
        if node as usize >= n {
            return Err(CfgError::NodeOutOfBounds {
                edge_index,
                node,
                num_nodes: n,
            });
        }
    }
    let mut cfg = Cow::Borrowed(f);
    for (b, bb) in f.blocks.iter().enumerate() {
        let Some(term) = f.insts[range(bb)].last() else {
            continue;
        };
        let targets = match term.op {
            MirOp::Br => [Some(term.src0), None],
            MirOp::BrCond => [Some(term.src1), Some(term.aux.into())],
            _ => continue,
        };
        for (arm, node) in targets.into_iter().flatten().enumerate() {
            if node as usize >= n {
                return Err(CfgError::NodeOutOfBounds {
                    edge_index: b * 2 + arm,
                    node,
                    num_nodes: n,
                });
            }
            if !cfg.blocks[b].succs.contains(&node) {
                let succs = &mut cfg.to_mut().blocks[b].succs;
                succs.insert(arm.min(succs.len()), node);
            }
        }
    }
    Ok(cfg)
}

/// Solve reaching-value equations on the actual MIR CFG. Keep the edge to
/// each landing pad, with *unknown* inputs: it may be entered from any call
/// in the block, before its result (or subsequent writes) is available.
pub fn analyze_mir<B: ComputeBackend>(f: &MirFunc, backend: &B) -> Result<MirDataflow, CfgError> {
    analyze_checked(checked_cfg(f)?.as_ref(), backend)
}

fn analyze_checked<B: ComputeBackend>(f: &MirFunc, backend: &B) -> Result<MirDataflow, CfgError> {
    let n = f.blocks.len();
    // A straight line needs no Tarjan graph, liveness sets or iteration.
    // Use precisely the same transfer and refinement, in definition order.
    if let [block] = f.blocks.as_slice()
        && block.succs.is_empty()
    {
        let mut bits = vec![KnownBits::UNKNOWN; f.vreg_types.len()];
        let mut reaching = vec![0; f.vreg_types.len()];
        let mut values = vec![SelfAction(ValueSummary::zero()); f.insts.len() + 1];
        values[0] = SelfAction(ValueSummary::UNKNOWN);
        for idx in range(block) {
            let i = f.insts[idx];
            if i.dst == NO_VREG {
                continue;
            }
            let proof = infer(f.exec_space, &f.vreg_types, i, &bits);
            let (src, weight) = transfer(f, i, &bits, proof);
            let source = src.map_or(0, |v| reaching[v as usize]);
            let summary = values[source].0.mul(&weight);
            values[idx + 1] = SelfAction(summary);
            reaching[i.dst as usize] = idx + 1;
            bits[i.dst as usize] = summary.known_bits().unwrap_or(proof);
        }
        return Ok(MirDataflow {
            entries: vec![vec![]],
            values,
        });
    }
    let mut nodes = n + f.insts.len();
    let live = compute_mir_block_liveness(f, backend);
    let mut entries = Vec::with_capacity(n);
    for set in &live.block_live_in {
        let mut row = Vec::new();
        set.for_each_set_bit(|v| {
            row.push((v as u32, nodes));
            nodes += 1;
        });
        entries.push(row);
    }
    if n == 0 {
        return Ok(MirDataflow {
            entries,
            values: Vec::new(),
        });
    }
    let mut seed = vec![SelfAction(ValueSummary::zero()); nodes];
    seed[0] = SelfAction(ValueSummary::UNKNOWN);
    for &(_, j) in &entries[0] {
        seed[j] = seed[0];
    }
    let mut hint = vec![KnownBits::UNKNOWN; nodes];
    let mut reaching = vec![0; f.vreg_types.len()];
    let mut bits = vec![KnownBits::UNKNOWN; f.vreg_types.len()];
    let mut edges = Vec::with_capacity(nodes);
    let mut weights = Vec::with_capacity(nodes);
    // Each specialization uses facts established on *all* paths in the
    // previous graph. Only add proofs; termination is independent of trips.
    let values = loop {
        edges.clear();
        weights.clear();
        let mut edge = |src: usize, dst: usize, w: ValueSummary| {
            edges.push((src as u32, dst as u32));
            weights.push(w);
        };
        for (b, bb) in f.blocks.iter().enumerate() {
            for &(v, j) in &entries[b] {
                reaching[v as usize] = j;
                bits[v as usize] = hint[j];
            }
            let mut taken = None;
            for idx in range(bb) {
                let i = f.insts[idx];
                if i.op == MirOp::BrCond {
                    taken = branch(i, bits[i.src0 as usize]);
                }
                if i.dst == NO_VREG {
                    continue;
                }
                let node = n + idx;
                let proof = infer(f.exec_space, &f.vreg_types, i, &bits).meet_const(hint[node]);
                let (src, weight) = transfer(f, i, &bits, proof);
                edge(src.map_or(b, |v| reaching[v as usize]), node, weight);
                reaching[i.dst as usize] = node;
                bits[i.dst as usize] = proof;
            }
            for &succ in &bb.succs {
                let s = succ as usize;
                let pad = live.block_is_eh_pad[s];
                if !pad && taken.is_some_and(|to| to != succ) {
                    continue;
                }
                edge(b, s, ValueSummary::one());
                for &(v, dst) in &entries[s] {
                    if pad {
                        edge(b, dst, ValueSummary::UNKNOWN);
                    } else {
                        edge(reaching[v as usize], dst, ValueSummary::one());
                    }
                }
            }
        }
        let graph = FlatCfg::from_edges(nodes, &edges)?;
        let solved = solve_forward_dataflow(&graph, &weights, &seed);
        let mut changed = false;
        for (h, s) in hint.iter_mut().zip(&solved) {
            if let Some(proven) = s.0.known_bits() {
                let next = h.meet_const(proven);
                debug_assert!(!next.is_bottom());
                changed |= *h != next;
                *h = next;
            }
        }
        if !changed {
            break solved;
        }
    };
    Ok(MirDataflow { entries, values })
}

fn literal(dst: u32, ty: MirType, v: u64) -> MirInst {
    match ty {
        MirType::F32 => MirInst {
            op: MirOp::ConstF32,
            ty,
            aux: 0,
            dst,
            src0: v as u32,
            src1: 0,
        },
        MirType::F64 => MirInst::const_f64(dst, f64::from_bits(v)),
        _ => MirInst::const_int(
            dst,
            ty,
            if ty.is_64bit() || ty == MirType::U32 {
                v as i64
            } else {
                v as i32 as i64
            },
        ),
    }
}

// Last local definitions refer directly to the output instruction stream.
// Chasing an expression is only legal while both its operands are current.
struct Sweep {
    out: Vec<MirInst>,
    types: Vec<MirType>,
    bits: Vec<KnownBits>,
    last: Vec<Option<usize>>,
    start: usize,
}

impl Sweep {
    fn def(&self, v: u32) -> Option<MirInst> {
        let idx = self.last[v as usize]?;
        if idx < self.start {
            return None;
        }
        let i = self.out[idx];
        let (uses, n) = i.inline_uses();
        uses[..n]
            .iter()
            .all(|&u| self.last[u as usize].is_none_or(|pos| pos < idx))
            .then_some(i)
    }
    fn resolve(&self, v: u32) -> u32 {
        if let Some(i) = self.def(v)
            && i.op == MirOp::Copy
            && i.ty == self.types[v as usize]
            && i.ty == self.types[i.src0 as usize]
            // Even a nominally narrow live-in may have a dirty upper word.
            // A truncating Copy cannot alias it for a later full-width use.
            && (width(i.ty) == 64 || self.bits[i.src0 as usize].known_zeros >> 32 == u32::MAX as u64)
        {
            i.src0
        } else {
            v
        }
    }
    fn fresh(&mut self, ty: MirType, val: u64) -> u32 {
        let v = self.types.len() as u32;
        self.types.push(ty);
        self.bits
            .push(KnownBits::from_constant(val & low_mask(width(ty))));
        self.last.push(Some(self.out.len()));
        self.out.push(literal(v, ty, val));
        v
    }
    fn simplify(&mut self, f: &MirFunc, mut i: MirInst, result: KnownBits) -> MirInst {
        use MirOp::*;
        // All value-producing effects remain in place. Only defined, known
        // non-trapping div/rem instructions acquire a constant proof.
        if i.dst == NO_VREG
            || (i.has_side_effects() && !matches!(i.op, SDiv | SRem | UDiv | URem))
            || matches!(i.op, ConstInt | ConstF32 | ConstF64 | Param | Load)
        {
            return i;
        }
        if let Some(v) = result.as_constant() {
            return literal(i.dst, i.ty, v);
        }
        if i.ty.is_fp_or_simd() {
            return i;
        }
        let w = width(i.ty);
        let mask = low_mask(w);
        let copy = |x| MirInst {
            op: Copy,
            src0: x,
            src1: 0,
            aux: 0,
            ..i
        };
        if matches!(i.op, ZExt8 | ZExt16 | ZExt32To64 | SExt32To64) {
            let n = match i.op {
                ZExt8 => 8,
                ZExt16 => 16,
                SExt32To64 => 31,
                _ => 32,
            };
            if self.bits[i.src0 as usize].known_zeros & mask | low_mask(n) == mask
                && width(self.types[i.src0 as usize]) == w
            {
                return copy(i.src0);
            }
            return i;
        }
        if !matches!(
            i.op,
            Add | PtrAdd
                | Sub
                | Mul
                | UDiv
                | SDiv
                | URem
                | SRem
                | And
                | Or
                | Xor
                | Shl
                | LShr
                | AShr
        ) {
            return i;
        }
        let c = |v: u32| truncate(self.bits[v as usize], mask).as_constant();
        let (mut x, mut y) = (i.src0, i.src1);
        if matches!(i.op, Add | Mul | And | Or | Xor) && c(x).is_some() {
            std::mem::swap(&mut x, &mut y);
        }
        let k = c(y);
        let xb = self.bits[x as usize];
        let yb = self.bits[y as usize];
        match i.op {
            Add | PtrAdd | Sub | Xor if k == Some(0) => return copy(x),
            Mul | UDiv | SDiv if k == Some(1) => return copy(x),
            And if x == y || (xb.known_zeros | yb.known_ones) & mask == mask => return copy(x),
            Or if x == y || (xb.known_ones | yb.known_zeros) & mask == mask => return copy(x),
            Mul | UDiv | URem if k.is_some_and(u64::is_power_of_two) => {
                let p = k.unwrap();
                let (op, imm) = match i.op {
                    URem => (And, p - 1),
                    UDiv => (LShr, p.trailing_zeros() as u64),
                    _ => (Shl, p.trailing_zeros() as u64),
                };
                return MirInst {
                    op,
                    src0: x,
                    src1: self.fresh(i.ty, imm),
                    ..i
                };
            }
            Shl | AShr | LShr if k.and_then(|v| shift_amount(f.exec_space, i, v)) == Some(0) => {
                return copy(x);
            }
            _ => {}
        }
        if let Some(d) = self.def(x)
            && d.ty == i.ty
        {
            match (d.op, i.op) {
                (Add, Sub) | (Sub, Add) | (Xor, Xor) if d.src1 == y => return copy(d.src0),
                (Add, Sub) | (Xor, Xor) if d.src0 == y => return copy(d.src1),
                (Add | Sub, Add | Sub) if let (Some(a), Some(b)) = (c(d.src1), k) => {
                    let offset = |op, v: u64| if op == Sub { v.wrapping_neg() } else { v };
                    let combined = offset(d.op, a).wrapping_add(offset(i.op, b)) & mask;
                    if combined == 0 {
                        return copy(d.src0);
                    }
                    return MirInst {
                        op: Add,
                        src0: d.src0,
                        src1: self.fresh(i.ty, combined),
                        ..i
                    };
                }
                (Shl | AShr | LShr, op)
                    if d.op == op
                        && let (Some(a), Some(b)) = (
                            c(d.src1).and_then(|v| shift_amount(f.exec_space, d, v)),
                            k.and_then(|v| shift_amount(f.exec_space, i, v)),
                        ) =>
                {
                    if a + b >= w && op != AShr {
                        return literal(i.dst, i.ty, 0);
                    }
                    return MirInst {
                        src0: d.src0,
                        src1: self.fresh(i.ty, (a + b).min(w - 1) as u64),
                        ..i
                    };
                }
                _ => {}
            }
        }
        i.src0 = x;
        i.src1 = y;
        i
    }
}

/// Rewrite a function in place, preserving block IDs and exceptional edges.
/// Constants for strength reductions are *new* vregs: never change an old
/// ConstInt in place, even if a use count was one before copy propagation.
pub fn rewrite_mir<B: ComputeBackend>(
    f: &mut MirFunc,
    backend: &B,
) -> Result<MirDataflow, CfgError> {
    if let Cow::Owned(repaired) = checked_cfg(f)? {
        *f = repaired;
    }
    let facts = analyze_checked(f, backend)?;
    if f.blocks.is_empty() {
        return Ok(facts);
    }
    let mut defs = vec![0usize; f.vreg_types.len()];
    for i in &f.insts {
        if i.dst != NO_VREG {
            defs[i.dst as usize] += 1;
        }
    }
    let mut sweep = Sweep {
        out: Vec::with_capacity(f.insts.len()),
        types: f.vreg_types.clone(),
        bits: vec![KnownBits::UNKNOWN; defs.len()],
        last: vec![None; defs.len()],
        start: 0,
    };
    let mut blocks = Vec::with_capacity(f.blocks.len());
    for (b, bb) in f.blocks.iter().enumerate() {
        sweep.start = sweep.out.len();
        let mut succs = bb.succs.clone();
        for &(v, node) in &facts.entries[b] {
            sweep.bits[v as usize] = facts.values[node].0.known_bits().unwrap_or_default();
        }
        for idx in range(bb) {
            let mut i = f.insts[idx];
            let (_, n) = i.inline_uses();
            // Keep compare-result copies adjacent for destination coalescing;
            // the same predicate may also be live into a successor.
            if n >= 1 && i.op != MirOp::BrCond && defs[i.src0 as usize] <= 1 {
                i.src0 = sweep.resolve(i.src0);
            }
            if n >= 2 && defs[i.src1 as usize] <= 1 {
                i.src1 = sweep.resolve(i.src1);
            }
            if i.op == MirOp::BrCond
                && let Some(target) = branch(i, sweep.bits[i.src0 as usize])
            {
                // The two arms can coincide, with unwind successors in
                // between. Rebuild the normal edge exactly once, keeping
                // landing pads even when a normal arm is eliminated.
                succs.retain(|&s| {
                    s != target
                        && f.insts[range(&f.blocks[s as usize])]
                            .first()
                            .is_some_and(|i| i.op == MirOp::EhPad)
                });
                succs.insert(0, target);
                i = MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: target,
                    src1: 0,
                };
            } else if i.dst != NO_VREG {
                let d = i.dst as usize;
                let proof = facts.definition(idx).known_bits().unwrap_or_default();
                // Copy resolution can expose a fresh reassociation literal.
                let bits = infer(f.exec_space, &sweep.types, i, &sweep.bits).meet_const(proof);
                i = sweep.simplify(f, i, bits);
                sweep.bits[d] = if i.op == MirOp::Copy {
                    truncate(sweep.bits[i.src0 as usize], low_mask(width(i.ty)))
                } else {
                    bits
                };
                sweep.last[d] = Some(sweep.out.len());
            }
            sweep.out.push(i);
        }
        blocks.push(MirBlock {
            start_inst: sweep.start as u32,
            inst_len: (sweep.out.len() - sweep.start) as u32,
            succs,
        });
    }
    f.insts = sweep.out;
    f.vreg_types = sweep.types;
    f.blocks = blocks;
    Ok(facts)
}

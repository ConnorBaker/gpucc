//! Pass 5: `(Gen, Kill)` Bitvector Semiring Backward Dataflow Liveness Scan & RegAlloc.
//!
//! Represents each MIR instruction's backward dataflow transfer function
//! `f(live_out) = gen_use | (live_out & !kill_def)` as an associative `Monoid`:
//! `first.combine(second)` (`first` executes before `second`) has:
//! - `gen_use = first.gen_use | (second.gen_use & !first.kill_def)`
//! - `kill_def = first.kill_def | second.kill_def`
//!
//! Uses a canonical multi-word `VRegBitSet` (`[u64; 8]` inline = 512 virtual registers
//! with zero heap allocation, plus dynamic overflow for arbitrary `> 512` vreg functions)
//! so EVERY virtual register participates in exact loop-backedge `(Gen, Kill)` dataflow!

use crate::algebra::{ComputeBackend, Opposite};

pub use gpucc_algebra::{INLINE_WORDS, LivenessGenKill, LivenessTransfer, VRegBitSet};

/// Basic block descriptor for CFG liveness analysis.
#[derive(Clone, Debug)]
pub struct LivenessBlock {
    pub start_inst: usize,
    pub inst_len: usize,
    pub succs: Vec<usize>,
}

/// Live interval of a virtual register across flattened instruction indices `[start, end]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveInterval {
    pub vreg: u32,
    pub start: u32,
    pub end: u32,
    pub crosses_call: bool,
    pub is_float: bool,
    pub is_v128: bool,
}

/// Full per-block and per-instruction liveness result produced by Pass 5.
#[derive(Clone, Debug)]
pub struct LivenessResult {
    pub block_summaries: Vec<LivenessTransfer>,
    pub block_live_in: Vec<VRegBitSet>,
    pub block_live_out: Vec<VRegBitSet>,
    pub inst_live_in: Vec<VRegBitSet>,
    pub inst_live_out: Vec<VRegBitSet>,
    pub intervals: Vec<Option<LiveInterval>>,
}

/// Run Pass 5 parallel `(Gen, Kill)` liveness scan over a function's instructions and blocks.
pub fn analyze_liveness<B: ComputeBackend>(
    inst_transfers: &[LivenessTransfer],
    blocks: &[LivenessBlock],
    num_vregs: usize,
    vreg_is_float: &[bool],
    inst_uses_defs: &[(Vec<u32>, Vec<u32>, bool)], // (uses, defs, is_call)
    backend: &B,
) -> LivenessResult {
    analyze_liveness_with_v128(
        inst_transfers,
        blocks,
        num_vregs,
        vreg_is_float,
        &[],
        inst_uses_defs,
        backend,
    )
}

/// Run Pass 5 parallel `(Gen, Kill)` liveness scan distinguishing 128-bit `V128` SIMD vectors
/// (which require 16-byte aligned 2-slot spills and have zero 128-bit callee-saved registers in
/// AAPCS64 and SysV AMD64).
pub fn analyze_liveness_with_v128<B: ComputeBackend>(
    inst_transfers: &[LivenessTransfer],
    blocks: &[LivenessBlock],
    num_vregs: usize,
    vreg_is_float: &[bool],
    vreg_is_v128: &[bool],
    inst_uses_defs: &[(Vec<u32>, Vec<u32>, bool)], // (uses, defs, is_call)
    backend: &B,
) -> LivenessResult {
    let num_insts = inst_transfers.len();
    let num_blocks = blocks.len();

    // Step 1: Parallel reduction of each basic block into a single `LivenessTransfer`.
    let block_summaries: Vec<LivenessTransfer> = blocks
        .iter()
        .map(|b| backend.reduce(&inst_transfers[b.start_inst..b.start_inst + b.inst_len]))
        .collect();

    // Step 2: Fixed-point propagation across block summaries (handles arbitrary loop back-edges!).
    let mut block_live_in = vec![VRegBitSet::empty(); num_blocks];
    let mut block_live_out = vec![VRegBitSet::empty(); num_blocks];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..num_blocks).rev() {
            let mut out = VRegBitSet::empty();
            for &s in &blocks[b].succs {
                out.bit_or_assign(&block_live_in[s]);
            }
            let inp = block_summaries[b].apply(&out);
            if out != block_live_out[b] || inp != block_live_in[b] {
                block_live_out[b] = out;
                block_live_in[b] = inp;
                changed = true;
            }
        }
    }

    // Step 3: Parallel backward suffix scan inside every basic block via `Opposite<LivenessTransfer>`.
    let mut inst_live_in = vec![VRegBitSet::empty(); num_insts];
    let mut inst_live_out = vec![VRegBitSet::empty(); num_insts];

    for (b_idx, b) in blocks.iter().enumerate() {
        if b.inst_len == 0 {
            continue;
        }
        let slice = &inst_transfers[b.start_inst..b.start_inst + b.inst_len];
        let rev: Vec<Opposite<LivenessTransfer>> = backend
            .parallel_map(b.inst_len, |j| Opposite(slice[b.inst_len - 1 - j].clone()));
        let suffix_after = backend.exclusive_scan(&rev);
        let b_out = &block_live_out[b_idx];

        let per_inst: Vec<(VRegBitSet, VRegBitSet)> = backend.parallel_map(b.inst_len, |k| {
            let rev_idx = b.inst_len - 1 - k;
            let live_out = suffix_after[rev_idx].0.apply(b_out);
            let live_in = slice[k].apply(&live_out);
            (live_in, live_out)
        });

        for (k, (lin, lout)) in per_inst.into_iter().enumerate() {
            inst_live_in[b.start_inst + k] = lin;
            inst_live_out[b.start_inst + k] = lout;
        }
    }

    // Step 4: Construct exact `LiveInterval`s for ALL virtual registers (`0..num_vregs`).
    let mut intervals: Vec<Option<LiveInterval>> = vec![None; num_vregs];
    let mut extend = |v: usize, idx: u32, crosses_call: bool| {
        if v >= num_vregs {
            return;
        }
        let is_float = vreg_is_float.get(v).copied().unwrap_or(false);
        let is_v128 = vreg_is_v128.get(v).copied().unwrap_or(false);
        match &mut intervals[v] {
            Some(iv) => {
                iv.start = iv.start.min(idx);
                iv.end = iv.end.max(idx);
                iv.crosses_call |= crosses_call;
            }
            None => {
                intervals[v] = Some(LiveInterval {
                    vreg: v as u32,
                    start: idx,
                    end: idx,
                    crosses_call,
                    is_float: is_float || is_v128,
                    is_v128,
                });
            }
        }
    };

    for idx in 0..num_insts {
        let i32_idx = idx as u32;
        let (ref uses, ref defs, is_call) = inst_uses_defs[idx];
        for &u in uses {
            extend(u as usize, i32_idx, false);
        }
        for &d in defs {
            extend(d as usize, i32_idx, false);
        }

        let union_live = inst_live_in[idx].bit_or(&inst_live_out[idx]);
        let lout = &inst_live_out[idx];
        union_live.for_each_set_bit(|v| {
            let live_across_this_call =
                is_call && lout.contains(v) && !defs.contains(&(v as u32));
            extend(v, i32_idx, live_across_this_call);
        });
    }

    LivenessResult {
        block_summaries,
        block_live_in,
        block_live_out,
        inst_live_in,
        inst_live_out,
        intervals,
    }
}

/// Physical location assigned to a virtual register by linear-scan allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhysLoc {
    Reg(u8),
    FloatReg(u8),
    Spill(u32),
}

#[derive(Clone, Debug)]
pub struct RegAllocPlan {
    pub locs: Vec<PhysLoc>,
    pub used_callee_saved: Vec<u8>,
    pub spill_slots: u32,
}

/// Linear-scan register allocator driven by Pass 5 `LiveInterval`s.
pub fn linear_scan_alloc(
    liveness: &LivenessResult,
    caller_gprs: &[u8],
    callee_gprs: &[u8],
    caller_fprs: &[u8],
    callee_fprs: &[u8],
) -> RegAllocPlan {
    let n = liveness.intervals.len();
    let mut locs = vec![PhysLoc::Spill(0); n];
    let mut spill_slots = 0u32;
    let mut used_callee_saved = Vec::new();

    let mut sorted: Vec<LiveInterval> = liveness.intervals.iter().flatten().copied().collect();
    sorted.sort_by_key(|iv| (iv.start, iv.vreg));

    let mut active_gpr: Vec<(u32, u8)> = Vec::new();
    let mut active_fpr: Vec<(u32, u8)> = Vec::new();

    for iv in sorted {
        active_gpr.retain(|&(end, _)| end >= iv.start);
        active_fpr.retain(|&(end, _)| end >= iv.start);

        if iv.is_float {
            let candidates: Vec<u8> = if iv.crosses_call {
                // AAPCS64 only preserves the low 64 bits (`d8..d15`) of `v8..v15` across calls, and
                // SysV AMD64 makes all `xmm0..xmm15` caller-saved, so 128-bit `V128` vectors live
                // across a call always spill to a 16-byte stack slot.
                if iv.is_v128 {
                    Vec::new()
                } else {
                    callee_fprs.to_vec()
                }
            } else {
                caller_fprs
                    .iter()
                    .chain(callee_fprs.iter())
                    .copied()
                    .collect()
            };
            if let Some(reg) = candidates
                .into_iter()
                .find(|&r| !active_fpr.iter().any(|&(_, ar)| ar == r))
            {
                locs[iv.vreg as usize] = PhysLoc::FloatReg(reg);
                active_fpr.push((iv.end, reg));
            } else if iv.is_v128 {
                if spill_slots % 2 != 0 {
                    spill_slots += 1;
                }
                locs[iv.vreg as usize] = PhysLoc::Spill(spill_slots);
                spill_slots += 2;
            } else {
                locs[iv.vreg as usize] = PhysLoc::Spill(spill_slots);
                spill_slots += 1;
            }
        } else {
            let candidates: Vec<u8> = if iv.crosses_call {
                callee_gprs.to_vec()
            } else {
                caller_gprs
                    .iter()
                    .chain(callee_gprs.iter())
                    .copied()
                    .collect()
            };
            if let Some(reg) = candidates
                .into_iter()
                .find(|&r| !active_gpr.iter().any(|&(_, ar)| ar == r))
            {
                locs[iv.vreg as usize] = PhysLoc::Reg(reg);
                active_gpr.push((iv.end, reg));
                if callee_gprs.contains(&reg) && !used_callee_saved.contains(&reg) {
                    used_callee_saved.push(reg);
                }
            } else {
                locs[iv.vreg as usize] = PhysLoc::Spill(spill_slots);
                spill_slots += 1;
            }
        }
    }

    used_callee_saved.sort_unstable();
    RegAllocPlan {
        locs,
        used_callee_saved,
        spill_slots,
    }
}

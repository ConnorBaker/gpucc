//! Shared target-parameterized `(Gen, Kill)` dataflow liveness analyzer, linear-scan register
//! allocator, `EhPad`-unwind-safe placement engine, and unified stack-frame & DWARF `.eh_frame`
//! lowerer.
//!
//! ### Core Invariants Guaranteed Across All [`TargetIsa`] Implementations
//! 1. **Dedicated Scratch Isolation**: Physical registers in [`TargetIsa::scratch_gprs`] and
//!    [`TargetIsa::scratch_fp_simd`] (plus `SP`, `FP`, `LR`, `XR`) are never assigned to any live
//!    interval, preventing spill reload / address materialization clobbers.
//! 2. **Call-Clobber & AAPCS64 `q8..q15` Safety**: Any virtual register with
//!    `crosses_call == true` is barred from caller-saved pools. Moreover, 128-bit
//!    [`VRegKind::Simd128`] values live across a call consult [`TargetIsa::callee_saved_v128`]
//!    (empty on AAPCS64 and SysV AMD64!) rather than [`TargetIsa::callee_saved_f64`], ensuring
//!    AAPCS64 `q8..q15` (whose upper 64 bits are caller-clobbered) is never misused for `V128`.
//! 3. **`EhPad` Unwind Safety**: Any virtual register live on entry to an exception landing pad
//!    (`live_into_eh_pad == true`) — including across mid-block throwing calls in blocks with an
//!    `EhPad` successor — is placed exclusively in a stack spill slot or a DWARF `.eh_frame`
//!    CFI-restored callee-saved register, never in a caller-saved register clobbered by
//!    `_Unwind_RaiseException`.

use gpucc_algebra::{
    ComputeBackend, LivenessTransfer, Opposite, SequentialBackend, VRegBitSet, align_up,
};
use gpucc_ehframe::{EhError, FrameUnwindPlan, PrologueOffsets};
use gpucc_ir::mir::{
    MirCond, MirFunc, MirLiveSet, MirOp, MirType, NO_VREG, compute_mir_block_liveness,
};

use crate::isa::{FrameModel, IsaId, PhysReg, TargetIsa, VRegKind};

/// CFG basic block descriptor over a flattened instruction array.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CfgBlock {
    /// Start index into the function's flat instruction slice.
    pub start_inst: usize,
    /// Number of instructions in this block.
    pub inst_len: usize,
    /// Control-flow successors (including normal branch targets and exceptional `EhPad` edges).
    pub succs: Vec<usize>,
    /// True if this block is an exception landing pad (`MirOp::EhPad`).
    pub is_eh_pad: bool,
}

/// Target-independent instruction operand and hazard summary consumed by liveness & regalloc.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstLivenessSpec {
    /// Virtual registers read by this instruction.
    pub uses: Vec<u32>,
    /// Virtual registers written (defined) by this instruction.
    pub defs: Vec<u32>,
    /// True if this instruction invokes a subroutine (`bl` / `blr` / `call`).
    pub is_call: bool,
    /// True if this instruction is a landing-pad entry (`MirOp::EhPad`).
    pub is_eh_pad: bool,
}

impl InstLivenessSpec {
    #[inline]
    pub fn new(uses: Vec<u32>, defs: Vec<u32>, is_call: bool, is_eh_pad: bool) -> Self {
        Self {
            uses,
            defs,
            is_call,
            is_eh_pad,
        }
    }

    /// Build the backward `(Gen, Kill)` dataflow transfer `L -> gen_use | (L & !kill_def)`.
    #[inline]
    pub fn to_transfer(&self) -> LivenessTransfer {
        LivenessTransfer::from_uses_defs(&self.uses, &self.defs)
    }
}

/// Live interval `[start, end]` of one virtual register in flattened instruction coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveInterval {
    pub vreg: u32,
    pub start: u32,
    pub end: u32,
    pub kind: VRegKind,
    /// True if live across at least one `is_call` instruction.
    pub crosses_call: bool,
    /// True if live on entry to at least one `EhPad` landing-pad block.
    pub live_into_eh_pad: bool,
}

impl LiveInterval {
    /// True when this interval must survive subroutine call clobbers or `_Unwind_RaiseException`.
    #[inline]
    pub const fn requires_call_or_unwind_preservation(self) -> bool {
        self.crosses_call || self.live_into_eh_pad
    }
}

/// Per-block liveness and intervals. [`analyze_mir_for_codegen`] omits the two
/// per-instruction tables; [`analyze_mir_liveness`] produces the full result.
#[derive(Clone, Debug)]
pub struct LivenessAnalysis {
    pub block_summaries: Vec<LivenessTransfer>,
    pub block_is_eh_pad: Vec<bool>,
    pub block_live_in: Vec<VRegBitSet>,
    pub block_live_out: Vec<VRegBitSet>,
    pub inst_live_in: Vec<VRegBitSet>,
    pub inst_live_out: Vec<VRegBitSet>,
    pub eh_pad_live_vregs: VRegBitSet,
    pub intervals: Vec<Option<LiveInterval>>,
}

impl LivenessAnalysis {
    /// Decide compare/branch fusion once, before allocation. A fused `Cmp` needs no
    /// register for the flags result, but a mutable destination may also have other
    /// definitions (e.g. a `Param`) which still need their original allocation.
    /// Requires the per-instruction tables from [`analyze_mir_liveness`].
    pub fn fuse_cmp_branches(&mut self, func: &MirFunc, isa: IsaId) -> Vec<bool> {
        let mut fused = vec![false; func.insts.len()];
        for bb in &func.blocks {
            let start = bb.start_inst as usize;
            for i in start..start + bb.inst_len.saturating_sub(1) as usize {
                if !can_fuse_cmp_branch(func, isa, i, &self.inst_live_out[i + 1]) {
                    continue;
                }
                fused[i] = true;
                let cmp = func.insts[i];
                if let Some(iv) = self.intervals[cmp.dst as usize]
                    && iv.start as usize == i
                    && iv.end as usize == i + 1
                    && cmp.dst != cmp.src0
                    && cmp.dst != cmp.src1
                {
                    self.prune_vreg(cmp.dst);
                }
            }
        }
        fused
    }

    /// Prune a virtual register's interval (e.g., when 100% of its uses were folded into hardware
    /// immediates or fused flag-only `Cmp + BrCond` pairs) so it consumes zero physical registers.
    #[inline]
    pub fn prune_vreg(&mut self, vreg: u32) {
        if let Some(slot) = self.intervals.get_mut(vreg as usize) {
            *slot = None;
        }
    }
}

fn can_fuse_cmp_branch(func: &MirFunc, isa: IsaId, i: usize, live_after: &VRegBitSet) -> bool {
    let cmp = func.insts[i];
    let br = func.insts[i + 1];
    cmp.op == MirOp::Cmp
        && br.op == MirOp::BrCond
        && cmp.dst != NO_VREG
        && br.src0 == cmp.dst
        && !live_after.contains(cmp.dst as usize)
        // x86 floating-point equality also needs the parity flag to handle NaNs.
        && !(isa == IsaId::X86_64
            && func.vreg_types[cmp.src0 as usize].is_float()
            && matches!(MirCond::from_u16(cmp.aux), MirCond::Eq | MirCond::Ne))
}

fn mir_vreg_kind(ty: MirType) -> VRegKind {
    match ty {
        MirType::V128 => VRegKind::Simd128,
        MirType::F32 | MirType::F64 => VRegKind::Fp64,
        _ => VRegKind::Gpr64,
    }
}

/// Analysis callback used to compare the same host emitter with different
/// liveness implementations, including AArch64 immediate pruning.
#[doc(hidden)]
pub type MirAnalyzer<'a> =
    dyn Fn(&MirFunc, IsaId, Option<&[bool]>) -> (LivenessAnalysis, Vec<bool>) + Sync + 'a;

/// Compute allocation intervals and compare/branch fusions without materializing
/// `inst_live_in` or `inst_live_out`. Use [`analyze_mir_liveness`] for those tables.
/// `skip_const_def` marks registers whose uses were all folded into immediates.
pub fn analyze_mir_for_codegen<B: ComputeBackend>(
    func: &MirFunc,
    isa: IsaId,
    skip_const_def: Option<&[bool]>,
    backend: &B,
) -> (LivenessAnalysis, Vec<bool>) {
    let blocks = compute_mir_block_liveness(func, backend);
    let mut intervals = vec![None; func.vreg_types.len()];
    let mut fused = vec![false; func.insts.len()];
    let mut eh_pad_live_vregs = VRegBitSet::empty();
    let mut extend = |v: usize, idx: u32, crosses_call: bool, pad: bool| {
        let Some(slot) = intervals.get_mut(v) else {
            return;
        };
        let iv = slot.get_or_insert_with(|| LiveInterval {
            vreg: v as u32,
            start: idx,
            end: idx,
            kind: mir_vreg_kind(func.vreg_types[v]),
            crosses_call: false,
            live_into_eh_pad: false,
        });
        iv.start = iv.start.min(idx);
        iv.end = iv.end.max(idx);
        iv.crosses_call |= crosses_call;
        iv.live_into_eh_pad |= pad;
    };

    // Between two consecutive uses/defs (or an exceptional edge), membership
    // in the live set is constant. A live range's extrema must therefore be
    // operands, hazards or block boundaries. Extending only at those points
    // gives the exact same hull as enumerating live-in | live-out everywhere.
    let mut live = MirLiveSet::default();
    for (b, bb) in func.blocks.iter().enumerate() {
        if bb.inst_len == 0 {
            continue;
        }
        let start = bb.start_inst as usize;
        let end = start + bb.inst_len as usize;
        live.reset(&blocks.block_live_out[b]);
        let exceptional = blocks.exceptional_live_in(b);
        live.bits()
            .for_each_set_bit(|v| extend(v, (end - 1) as u32, false, false));
        for i in (start..end).rev() {
            let inst = &func.insts[i];
            let idx = i as u32;
            if inst.op == MirOp::BrCond && i > start {
                // Inspect live-out BEFORE adding the branch's own use.
                fused[i - 1] = can_fuse_cmp_branch(func, isa, i - 1, live.bits());
            }
            if inst.dst != NO_VREG {
                extend(inst.dst as usize, idx, false, false);
            }
            live.kill_def(inst, exceptional);
            if inst.is_call() {
                // Across a call: (normal-out - defs) | exceptional. In
                // particular the indirect callee isn't itself a crossing use,
                // and the old result register survives on the unwind edge.
                live.bits()
                    .for_each_set_bit(|v| extend(v, idx, true, false));
            }
            let (uses, n) = inst.inline_uses();
            for &u in &uses[..n] {
                extend(u as usize, idx, false, false);
                live.generate(u);
            }
            if inst.op == MirOp::EhPad {
                // live-in already includes every non-defined live-out value.
                eh_pad_live_vregs.bit_or_assign(live.bits());
                live.bits().for_each_set_bit(|v| extend(v, idx, true, true));
            }
        }
        debug_assert_eq!(live.bits(), &blocks.block_live_in[b]);
        live.bits()
            .for_each_set_bit(|v| extend(v, bb.start_inst, false, false));
    }

    // Wait until all definitions (including earlier Params) have contributed
    // to the hull. Only prune the result of a flags-only pair, not its inputs.
    for (v, slot) in intervals.iter_mut().enumerate() {
        let Some(iv) = *slot else { continue };
        if skip_const_def.and_then(|skip| skip.get(v)) == Some(&true) {
            *slot = None;
        } else if iv.end == iv.start + 1 && fused[iv.start as usize] {
            let cmp = func.insts[iv.start as usize];
            if cmp.dst == iv.vreg && cmp.dst != cmp.src0 && cmp.dst != cmp.src1 {
                *slot = None;
            }
        }
    }
    let analysis = LivenessAnalysis {
        block_summaries: blocks.block_summaries,
        block_is_eh_pad: blocks.block_is_eh_pad,
        block_live_in: blocks.block_live_in,
        block_live_out: blocks.block_live_out,
        inst_live_in: Vec::new(),
        inst_live_out: Vec::new(),
        eh_pad_live_vregs,
        intervals,
    };
    (analysis, fused)
}

/// Analyze the final instruction stream, including synthesized CUDA functions and
/// exceptional successors. `EhPad` is an unwind entry, not a normal call.
pub fn analyze_mir_liveness<B: ComputeBackend>(func: &MirFunc, backend: &B) -> LivenessAnalysis {
    let insts: Vec<_> = func
        .insts
        .iter()
        .map(|inst| {
            let (uses, defs, is_call) = inst.uses_and_defs();
            InstLivenessSpec::new(uses, defs, is_call, inst.op == MirOp::EhPad)
        })
        .collect();
    let blocks: Vec<_> = func
        .blocks
        .iter()
        .map(|bb| CfgBlock {
            start_inst: bb.start_inst as usize,
            inst_len: bb.inst_len as usize,
            succs: bb.succs.iter().map(|&s| s as usize).collect(),
            is_eh_pad: bb.inst_len != 0 && insts[bb.start_inst as usize].is_eh_pad,
        })
        .collect();
    let kinds: Vec<_> = func
        .vreg_types
        .iter()
        .map(|&ty| mir_vreg_kind(ty))
        .collect();
    analyze_cfg_liveness_with_backend(&blocks, &insts, &kinds, backend)
}

/// Analyze backward `(Gen, Kill)` dataflow liveness using [`SequentialBackend`].
pub fn analyze_cfg_liveness(
    blocks: &[CfgBlock],
    insts: &[InstLivenessSpec],
    vreg_kinds: &[VRegKind],
) -> LivenessAnalysis {
    analyze_cfg_liveness_with_backend(blocks, insts, vreg_kinds, &SequentialBackend)
}

/// Analyze backward `(Gen, Kill)` dataflow liveness using any [`ComputeBackend`] from `gpucc-algebra`,
/// accurately propagating mid-block throwing-call edges into `EhPad` landing pads.
pub fn analyze_cfg_liveness_with_backend<B: ComputeBackend>(
    blocks: &[CfgBlock],
    insts: &[InstLivenessSpec],
    vreg_kinds: &[VRegKind],
    backend: &B,
) -> LivenessAnalysis {
    let num_insts = insts.len();
    let num_blocks = blocks.len();
    let num_vregs = vreg_kinds.len();

    let inst_transfers: Vec<LivenessTransfer> =
        backend.parallel_map(num_insts, |i| insts[i].to_transfer());

    let block_is_eh_pad: Vec<bool> = blocks
        .iter()
        .map(|b| b.is_eh_pad || (b.inst_len > 0 && insts[b.start_inst].is_eh_pad))
        .collect();

    // Per-block exclusive prefix scans so mid-block throwing calls (`x = may_throw()`) project
    // `EhPad` live-in backward from right BEFORE the call (without killing `x` via the call's own
    // normal-return `defs`!) even if `x` or a later instruction in the same block redefines a vreg!
    let mut block_summaries = Vec::with_capacity(num_blocks);
    let mut block_call_prefixes: Vec<Vec<LivenessTransfer>> = Vec::with_capacity(num_blocks);

    for b in blocks {
        let slice = &inst_transfers[b.start_inst..b.start_inst + b.inst_len];
        let has_eh_succ = b
            .succs
            .iter()
            .any(|&s| s < num_blocks && block_is_eh_pad[s]);
        if has_eh_succ && b.inst_len > 0 {
            let (excl, summary) = backend.exclusive_scan_with_total(slice);
            let mut call_pfxs = Vec::new();
            for k in 0..b.inst_len {
                if insts[b.start_inst + k].is_call {
                    call_pfxs.push(excl[k].clone());
                }
            }
            block_summaries.push(summary);
            block_call_prefixes.push(call_pfxs);
        } else {
            block_summaries.push(backend.reduce(slice));
            block_call_prefixes.push(Vec::new());
        }
    }

    // Fixed-point backward propagation over CFG basic blocks (handles arbitrary irreducible loops).
    let mut block_live_in = vec![VRegBitSet::empty(); num_blocks];
    let mut block_live_out = vec![VRegBitSet::empty(); num_blocks];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..num_blocks).rev() {
            let mut out = VRegBitSet::empty();
            let mut eh_succ_in = VRegBitSet::empty();
            for &s in &blocks[b].succs {
                if s < num_blocks {
                    out.bit_or_assign(&block_live_in[s]);
                    if block_is_eh_pad[s] {
                        eh_succ_in.bit_or_assign(&block_live_in[s]);
                    }
                }
            }
            let mut inp = block_summaries[b].apply(&out);
            for call_pfx in &block_call_prefixes[b] {
                inp.bit_or_assign(&call_pfx.apply(&eh_succ_in));
            }
            if out != block_live_out[b] || inp != block_live_in[b] {
                block_live_out[b] = out;
                block_live_in[b] = inp;
                changed = true;
            }
        }
    }

    // Intra-block backward liveness via `Opposite<LivenessTransfer>` scan + mid-block call->EhPad edges.
    let mut inst_live_in = vec![VRegBitSet::empty(); num_insts];
    let mut inst_live_out = vec![VRegBitSet::empty(); num_insts];
    let mut inst_eh_call_live = vec![VRegBitSet::empty(); num_insts];

    for (b_idx, b) in blocks.iter().enumerate() {
        if b.inst_len == 0 {
            continue;
        }
        let slice = &inst_transfers[b.start_inst..b.start_inst + b.inst_len];
        let mut eh_succ_in = VRegBitSet::empty();
        let mut has_eh_succ = false;
        for &s in &b.succs {
            if s < num_blocks && block_is_eh_pad[s] {
                eh_succ_in.bit_or_assign(&block_live_in[s]);
                has_eh_succ = true;
            }
        }

        if !has_eh_succ {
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
        } else {
            // Exact backward sweep injecting `eh_succ_in` across every throwing call in `b`.
            // Crucially, if a throwing call `x = may_throw()` throws, `x` is NOT written by the
            // call, so `eh_succ_in` is unioned into `lin` AFTER `slice[k].apply(&cur_out)`!
            let mut cur_out = block_live_out[b_idx].clone();
            for k in (0..b.inst_len).rev() {
                let g_idx = b.start_inst + k;
                let mut lin = slice[k].apply(&cur_out);
                if insts[g_idx].is_call {
                    cur_out.bit_or_assign(&eh_succ_in);
                    lin.bit_or_assign(&eh_succ_in);
                    inst_eh_call_live[g_idx] = eh_succ_in.clone();
                }
                inst_live_out[g_idx] = cur_out;
                inst_live_in[g_idx] = lin.clone();
                cur_out = lin;
            }
        }
    }

    // Collect every virtual register live into any `EhPad` block or `is_eh_pad` instruction.
    let mut eh_pad_live_vregs = VRegBitSet::empty();
    for (b_idx, &is_pad) in block_is_eh_pad.iter().enumerate() {
        if is_pad {
            eh_pad_live_vregs.bit_or_assign(&block_live_in[b_idx]);
        }
    }
    for (idx, spec) in insts.iter().enumerate() {
        if spec.is_eh_pad {
            eh_pad_live_vregs.bit_or_assign(&inst_live_in[idx]);
        }
    }

    // Construct exact `[start, end]` intervals for `0..num_vregs`.
    let mut intervals: Vec<Option<LiveInterval>> = vec![None; num_vregs];
    let mut extend = |v: usize, idx: u32, crosses_call: bool| {
        if v >= num_vregs {
            return;
        }
        let kind = vreg_kinds[v];
        let live_into_eh = eh_pad_live_vregs.contains(v);
        match &mut intervals[v] {
            Some(iv) => {
                iv.start = iv.start.min(idx);
                iv.end = iv.end.max(idx);
                iv.crosses_call |= crosses_call;
                iv.live_into_eh_pad |= live_into_eh;
            }
            None => {
                intervals[v] = Some(LiveInterval {
                    vreg: v as u32,
                    start: idx,
                    end: idx,
                    kind,
                    crosses_call,
                    live_into_eh_pad: live_into_eh,
                });
            }
        }
    };

    for (idx, spec) in insts.iter().enumerate() {
        let i32_idx = idx as u32;
        for &u in &spec.uses {
            extend(u as usize, i32_idx, false);
        }
        for &d in &spec.defs {
            extend(d as usize, i32_idx, false);
        }

        let union_live = inst_live_in[idx].bit_or(&inst_live_out[idx]);
        let lout = &inst_live_out[idx];
        let lin = &inst_live_in[idx];
        let eh_call = &inst_eh_call_live[idx];
        union_live.for_each_set_bit(|v| {
            let across_call = spec.is_call
                && ((lout.contains(v) && !spec.defs.contains(&(v as u32))) || eh_call.contains(v));
            let across_eh_entry = spec.is_eh_pad
                && (lin.contains(v) || (lout.contains(v) && !spec.defs.contains(&(v as u32))));
            extend(v, i32_idx, across_call || across_eh_entry);
        });
    }

    LivenessAnalysis {
        block_summaries,
        block_is_eh_pad,
        block_live_in,
        block_live_out,
        inst_live_in,
        inst_live_out,
        eh_pad_live_vregs,
        intervals,
    }
}

/// Policy governing how virtual registers with `live_into_eh_pad == true` are placed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EhPadPolicy {
    /// Place `live_into_eh_pad` values in either a DWARF `.eh_frame` CFI-restored callee-saved
    /// register (on targets with `isa.eh_arch().is_some()`, never caller-saved and never
    /// AAPCS64 `q8..q15` for `Simd128`) or a dedicated stack spill slot.
    #[default]
    CalleeSavedOrSpill,
    /// Unconditionally allocate a dedicated stack spill slot for every `live_into_eh_pad` value.
    ForceStackSpill,
}

/// Physical location assigned to a virtual register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PhysLoc {
    /// Assigned to a physical GPR (`RegClass::Gpr`).
    Gpr(PhysReg),
    /// Assigned to a physical FP/SIMD register (`RegClass::FpSimd128`).
    FpSimd(PhysReg),
    /// Assigned to `words` consecutive 8-byte stack spill words starting at `slot`.
    /// For [`VRegKind::Simd128`], `slot` is always even and `words == 2` (16-byte aligned).
    Spill { slot: u32, words: u32 },
}

/// Complete virtual-to-physical register and spill allocation plan for a function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegAllocPlan {
    /// Assigned physical location per virtual register (`None` if dead or pruned).
    pub locs: Vec<Option<PhysLoc>>,
    /// Sorted, deduplicated callee-saved GPRs used by this function.
    pub used_callee_gprs: Vec<PhysReg>,
    /// Sorted, deduplicated callee-saved FP registers used by this function (e.g. `d8..d15`).
    pub used_callee_fprs: Vec<PhysReg>,
    /// Total 8-byte spill words required on the stack frame.
    pub spill_words: u32,
    /// True if at least one 16-byte [`VRegKind::Simd128`] value spilled to the stack.
    pub has_v128_spills: bool,
}

impl RegAllocPlan {
    #[inline]
    pub fn loc_of(&self, vreg: u32) -> Option<PhysLoc> {
        self.locs.get(vreg as usize).copied().flatten()
    }

    /// Formally verify all register-interference, scratch-isolation, AAPCS64 `V128` call-clobber,
    /// and `EhPad` unwind-safety invariants against `isa` and `liveness`.
    pub fn verify(
        &self,
        isa: &dyn TargetIsa,
        liveness: &LivenessAnalysis,
        policy: EhPadPolicy,
    ) -> Result<(), String> {
        isa.validate()?;
        if self.locs.len() != liveness.intervals.len() {
            return Err(format!(
                "locs length ({}) != intervals length ({})",
                self.locs.len(),
                liveness.intervals.len()
            ));
        }

        let live_ivs: Vec<LiveInterval> = liveness.intervals.iter().flatten().copied().collect();
        let eh_cfi_available = isa.eh_arch().is_some();

        for &iv in &live_ivs {
            let loc = self.loc_of(iv.vreg).ok_or_else(|| {
                format!(
                    "live vreg {} ([{}..={}]) missing physical location",
                    iv.vreg, iv.start, iv.end
                )
            })?;

            match loc {
                PhysLoc::Gpr(reg) => {
                    if iv.kind != VRegKind::Gpr64 {
                        return Err(format!(
                            "non-GPR vreg {} ({:?}) placed in GPR {:?}",
                            iv.vreg, iv.kind, reg
                        ));
                    }
                    if isa.scratch_gprs().contains(&reg) {
                        return Err(format!(
                            "vreg {} assigned reserved scratch GPR {:?}",
                            iv.vreg, reg
                        ));
                    }
                    if !isa.caller_saved_gprs().contains(&reg)
                        && !isa.callee_saved_gprs().contains(&reg)
                    {
                        return Err(format!(
                            "vreg {} assigned non-allocatable GPR {:?} on {}",
                            iv.vreg,
                            reg,
                            isa.name()
                        ));
                    }
                    if iv.crosses_call && !isa.callee_saved_gprs().contains(&reg) {
                        return Err(format!(
                            "call-crossing GPR vreg {} assigned non-callee-saved {:?}",
                            iv.vreg, reg
                        ));
                    }
                    if iv.live_into_eh_pad {
                        if policy == EhPadPolicy::ForceStackSpill || !eh_cfi_available {
                            return Err(format!(
                                "EhPad-live vreg {} must spill under {:?} on {}",
                                iv.vreg,
                                policy,
                                isa.name()
                            ));
                        }
                        if !isa.callee_saved_gprs().contains(&reg) {
                            return Err(format!(
                                "EhPad-live GPR vreg {} assigned caller-clobbered {:?}",
                                iv.vreg, reg
                            ));
                        }
                    }
                    if isa.callee_saved_gprs().contains(&reg)
                        && !self.used_callee_gprs.contains(&reg)
                    {
                        return Err(format!(
                            "callee-saved GPR {:?} missing from used_callee_gprs",
                            reg
                        ));
                    }
                }
                PhysLoc::FpSimd(reg) => {
                    if iv.kind == VRegKind::Gpr64 {
                        return Err(format!(
                            "GPR vreg {} placed in FP/SIMD {:?}",
                            iv.vreg, reg
                        ));
                    }
                    if isa.scratch_fp_simd().contains(&reg) {
                        return Err(format!(
                            "vreg {} assigned reserved scratch FP/SIMD {:?}",
                            iv.vreg, reg
                        ));
                    }
                    let valid_callee_pool = match iv.kind {
                        VRegKind::Fp64 => isa.callee_saved_f64(),
                        VRegKind::Simd128 => isa.callee_saved_v128(),
                        VRegKind::Gpr64 => &[],
                    };
                    if !isa.caller_saved_fp_simd().contains(&reg)
                        && !valid_callee_pool.contains(&reg)
                    {
                        return Err(format!(
                            "vreg {} ({:?}) assigned non-allocatable FP/SIMD {:?} on {}",
                            iv.vreg,
                            iv.kind,
                            reg,
                            isa.name()
                        ));
                    }
                    if iv.crosses_call && !valid_callee_pool.contains(&reg) {
                        return Err(format!(
                            "call-crossing {:?} vreg {} assigned clobbered FP/SIMD {:?} on {}",
                            iv.kind,
                            iv.vreg,
                            reg,
                            isa.name()
                        ));
                    }
                    if iv.live_into_eh_pad {
                        if policy == EhPadPolicy::ForceStackSpill || !eh_cfi_available {
                            return Err(format!(
                                "EhPad-live {:?} vreg {} must spill under {:?} on {}",
                                iv.kind,
                                iv.vreg,
                                policy,
                                isa.name()
                            ));
                        }
                        if !valid_callee_pool.contains(&reg) {
                            return Err(format!(
                                "EhPad-live {:?} vreg {} assigned unwind-clobbered {:?} on {}",
                                iv.kind,
                                iv.vreg,
                                reg,
                                isa.name()
                            ));
                        }
                    }
                    if isa.callee_saved_f64().contains(&reg)
                        && !self.used_callee_fprs.contains(&reg)
                    {
                        return Err(format!(
                            "callee-saved FPR {:?} missing from used_callee_fprs",
                            reg
                        ));
                    }
                }
                PhysLoc::Spill { slot, words } => {
                    let expected_words = iv.kind.spill_words();
                    if words != expected_words {
                        return Err(format!(
                            "vreg {} ({:?}) has spill words {words}, expected {expected_words}",
                            iv.vreg, iv.kind
                        ));
                    }
                    if iv.kind == VRegKind::Simd128 && (slot % 2 != 0 || !self.has_v128_spills) {
                        return Err(format!(
                            "Simd128 vreg {} spilled to unaligned slot {slot} (has_v128_spills={})",
                            iv.vreg, self.has_v128_spills
                        ));
                    }
                    if slot + words > self.spill_words {
                        return Err(format!(
                            "vreg {} spill [{slot}..{}) exceeds spill_words {}",
                            iv.vreg,
                            slot + words,
                            self.spill_words
                        ));
                    }
                }
            }
        }

        // Pairwise non-interference check across all overlapping intervals.
        for i in 0..live_ivs.len() {
            for j in (i + 1)..live_ivs.len() {
                let a = live_ivs[i];
                let b = live_ivs[j];
                let overlaps = a.start <= b.end && b.start <= a.end;
                let loc_a = self.loc_of(a.vreg).unwrap();
                let loc_b = self.loc_of(b.vreg).unwrap();

                match (loc_a, loc_b) {
                    (PhysLoc::Gpr(ra), PhysLoc::Gpr(rb)) if overlaps && ra == rb => {
                        return Err(format!(
                            "overlapping GPR intervals v{} ([{}..={}]) and v{} ([{}..={}]) share {:?}",
                            a.vreg, a.start, a.end, b.vreg, b.start, b.end, ra
                        ));
                    }
                    (PhysLoc::FpSimd(ra), PhysLoc::FpSimd(rb)) if overlaps && ra == rb => {
                        return Err(format!(
                            "overlapping FP/SIMD intervals v{} ([{}..={}]) and v{} ([{}..={}]) share {:?}",
                            a.vreg, a.start, a.end, b.vreg, b.start, b.end, ra
                        ));
                    }
                    (
                        PhysLoc::Spill {
                            slot: sa,
                            words: wa,
                        },
                        PhysLoc::Spill {
                            slot: sb,
                            words: wb,
                        },
                    ) => {
                        // Dedicated spill slots per spilled vreg must never overlap when live together.
                        if overlaps && sa < sb + wb && sb < sa + wa {
                            return Err(format!(
                                "overlapping spilled intervals v{} and v{} collide in slots [{sa}..{}) vs [{sb}..{})",
                                a.vreg,
                                b.vreg,
                                sa + wa,
                                sb + wb
                            ));
                        }
                    }
                    _ => {}
                }
            }
        }

        Ok(())
    }
}

/// Target-parameterized linear-scan register allocator using [`EhPadPolicy::CalleeSavedOrSpill`].
pub fn allocate_registers(isa: &dyn TargetIsa, liveness: &LivenessAnalysis) -> RegAllocPlan {
    allocate_registers_with_policy(isa, liveness, EhPadPolicy::CalleeSavedOrSpill)
}

/// Target-parameterized linear-scan register allocator with configurable [`EhPadPolicy`].
pub fn allocate_registers_with_policy(
    isa: &dyn TargetIsa,
    liveness: &LivenessAnalysis,
    eh_policy: EhPadPolicy,
) -> RegAllocPlan {
    let n = liveness.intervals.len();
    let mut locs: Vec<Option<PhysLoc>> = vec![None; n];
    let mut spill_words = 0u32;
    let mut has_v128_spills = false;
    let mut used_callee_gprs: Vec<PhysReg> = Vec::new();
    let mut used_callee_fprs: Vec<PhysReg> = Vec::new();

    let mut sorted: Vec<LiveInterval> = liveness.intervals.iter().flatten().copied().collect();
    sorted.sort_by_key(|iv| (iv.start, iv.vreg));

    let mut active_gpr: Vec<(u32, PhysReg)> = Vec::new();
    let mut active_fpr: Vec<(u32, PhysReg)> = Vec::new();
    let eh_cfi_available = isa.eh_arch().is_some();

    let mut alloc_spill = |kind: VRegKind| -> PhysLoc {
        match kind {
            VRegKind::Simd128 => {
                if spill_words % 2 != 0 {
                    spill_words += 1;
                }
                let slot = spill_words;
                spill_words += 2;
                has_v128_spills = true;
                PhysLoc::Spill { slot, words: 2 }
            }
            VRegKind::Gpr64 | VRegKind::Fp64 => {
                let slot = spill_words;
                spill_words += 1;
                PhysLoc::Spill { slot, words: 1 }
            }
        }
    };

    for iv in sorted {
        active_gpr.retain(|&(end, _)| end >= iv.start);
        active_fpr.retain(|&(end, _)| end >= iv.start);

        let force_eh_spill = iv.live_into_eh_pad
            && (eh_policy == EhPadPolicy::ForceStackSpill || !eh_cfi_available);
        if force_eh_spill {
            locs[iv.vreg as usize] = Some(alloc_spill(iv.kind));
            continue;
        }

        let needs_preserved = iv.requires_call_or_unwind_preservation();

        match iv.kind {
            VRegKind::Gpr64 => {
                let caller = if needs_preserved {
                    &[][..]
                } else {
                    isa.caller_saved_gprs()
                };
                let callee = isa.callee_saved_gprs();
                let picked = caller
                    .iter()
                    .chain(callee.iter())
                    .copied()
                    .find(|&r| !active_gpr.iter().any(|&(_, ar)| ar == r));

                if let Some(reg) = picked {
                    locs[iv.vreg as usize] = Some(PhysLoc::Gpr(reg));
                    active_gpr.push((iv.end, reg));
                    if callee.contains(&reg) && !used_callee_gprs.contains(&reg) {
                        used_callee_gprs.push(reg);
                    }
                } else {
                    locs[iv.vreg as usize] = Some(alloc_spill(VRegKind::Gpr64));
                }
            }
            VRegKind::Fp64 => {
                let caller = if needs_preserved {
                    &[][..]
                } else {
                    isa.caller_saved_fp_simd()
                };
                let callee = isa.callee_saved_f64();
                let picked = caller
                    .iter()
                    .chain(callee.iter())
                    .copied()
                    .find(|&r| !active_fpr.iter().any(|&(_, ar)| ar == r));

                if let Some(reg) = picked {
                    locs[iv.vreg as usize] = Some(PhysLoc::FpSimd(reg));
                    active_fpr.push((iv.end, reg));
                    if callee.contains(&reg) && !used_callee_fprs.contains(&reg) {
                        used_callee_fprs.push(reg);
                    }
                } else {
                    locs[iv.vreg as usize] = Some(alloc_spill(VRegKind::Fp64));
                }
            }
            VRegKind::Simd128 => {
                // AAPCS64 trap guard: `Simd128` NEVER consults `callee_saved_f64` (`d8..d15`),
                // only `callee_saved_v128` (`&[]` on AAPCS64 and SysV AMD64)!
                let caller = if needs_preserved {
                    &[][..]
                } else {
                    isa.caller_saved_fp_simd()
                };
                let callee = isa.callee_saved_v128();
                let picked = caller
                    .iter()
                    .chain(callee.iter())
                    .copied()
                    .find(|&r| !active_fpr.iter().any(|&(_, ar)| ar == r));

                if let Some(reg) = picked {
                    locs[iv.vreg as usize] = Some(PhysLoc::FpSimd(reg));
                    active_fpr.push((iv.end, reg));
                    if callee.contains(&reg) && !used_callee_fprs.contains(&reg) {
                        used_callee_fprs.push(reg);
                    }
                } else {
                    locs[iv.vreg as usize] = Some(alloc_spill(VRegKind::Simd128));
                }
            }
        }
    }

    used_callee_gprs.sort_unstable();
    used_callee_fprs.sort_unstable();

    RegAllocPlan {
        locs,
        used_callee_gprs,
        used_callee_fprs,
        spill_words,
        has_v128_spills,
    }
}

// ---------------------------------------------------------------------------------------------
// Unified Stack-Frame & `.eh_frame` FDE Planner
// ---------------------------------------------------------------------------------------------

/// Named `alloca` / struct-staging stack slot specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackSlotSpec {
    pub size: u32,
    pub align: u32,
}

impl StackSlotSpec {
    #[inline]
    pub const fn new(size: u32, align: u32) -> Self {
        Self { size, align }
    }
}

/// Function-level inputs to [`plan_stack_frame`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameRequest {
    /// Named local stack slots (`alloca`, by-value struct staging, `EhPad` exception/selector slots).
    pub stack_slots: Vec<StackSlotSpec>,
    /// Maximum number of 8-byte outgoing call stack argument words required across all call sites.
    pub outgoing_arg_words: u32,
    /// True if the function reads incoming stack parameters above `CFA`.
    pub has_incoming_stack_params: bool,
    /// True if the function contains any `Call` / `CallIndirect` instructions.
    pub has_calls: bool,
    /// True if the function contains any `EhPad` exception landing pads.
    pub has_eh_pads: bool,
    /// True if the function calls `va_start` and requires an ABI variadic register save area.
    pub is_variadic: bool,
    /// Allow eliding the frame prologue/epilogue when `isa.supports_frameless_leaf()` permits it.
    pub allow_frameless_leaf: bool,
}

impl FrameRequest {
    /// MIR-independent ABI decisions (e.g. incoming stack arguments or an implicit
    /// target-specific call) are supplied by the emitter before planning the frame.
    pub(crate) fn for_mir(func: &MirFunc) -> Self {
        Self {
            stack_slots: func
                .stack_slots
                .iter()
                .map(|slot| StackSlotSpec::new(slot.size, slot.align))
                .collect(),
            has_calls: func
                .insts
                .iter()
                .any(|i| matches!(i.op, MirOp::Call | MirOp::CallIndirect)),
            has_eh_pads: func.insts.iter().any(|i| i.op == MirOp::EhPad),
            is_variadic: func.call_symbols.iter().any(|s| s == "__gpucc_va_start"),
            ..Self::default()
        }
    }
}

/// Location of a saved callee-saved register inside the function's stack frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedRegSlot {
    pub reg: PhysReg,
    pub dwarf_reg: Option<u16>,
    /// Unsigned byte offset from post-prologue `SP` (`[sp, #sp_offset]`).
    pub sp_offset: u32,
    /// Signed byte displacement from frame pointer (`[rbp + fp_offset]` / `[x29 + fp_offset]`).
    pub fp_offset: i32,
    /// Signed byte offset from DWARF `CFA` (negative multiple of 8, used directly in `.cfi_offset`).
    pub cfa_offset: i32,
}

/// Computed coordinates of a spill word or named [`StackSlotSpec`] in the unified frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameSlotOffset {
    pub sp_offset: u32,
    pub fp_offset: i32,
    pub cfa_offset: i32,
    pub size: u32,
    pub align: u32,
}

/// Variadic register save area coordinates (`va_start` ABI staging).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VariadicSaveArea {
    pub gpr_sp_offset: u32,
    pub gpr_fp_offset: i32,
    pub fp_simd_sp_offset: u32,
    pub fp_simd_fp_offset: i32,
    pub total_bytes: u32,
}

/// Deterministic unified stack-frame layout and DWARF `.eh_frame` unwind metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FramePlan {
    pub isa_id: IsaId,
    pub frame_model: FrameModel,
    pub stack_alignment: u32,
    pub is_frameless_leaf: bool,
    /// Total bytes between caller's entry `CFA` and post-prologue `SP`
    /// (`0` for frameless RISC leaf; `16 + callee_pushes + sub_sp_bytes` on x86-64).
    pub total_frame_size: u32,
    /// Explicit `sub sp, sp, #N` / `sub rsp, #N` byte count in the prologue.
    pub sub_sp_bytes: u32,
    /// Bytes reserved at the bottom of the frame (`[sp, #0..outgoing_args_size)`) for outgoing call arguments.
    pub outgoing_args_size: u32,
    /// On `FrameModel::SpRelative`, `SP`-relative offset of the `(fp, lr)` 16-byte frame record.
    pub fp_lr_sp_offset: Option<u32>,
    /// On `FrameModel::SpRelative`, `CFA`-relative offset of the `(fp, lr)` frame record.
    pub fp_lr_cfa_offset: Option<i32>,
    pub saved_callee_gprs: Vec<SavedRegSlot>,
    pub saved_callee_fprs: Vec<SavedRegSlot>,
    /// Coordinates for each 8-byte spill word `0..reg_plan.spill_words`.
    pub spill_word_offsets: Vec<FrameSlotOffset>,
    /// Coordinates for each named [`StackSlotSpec`] in `req.stack_slots`.
    pub named_slot_offsets: Vec<FrameSlotOffset>,
    pub variadic_save_area: Option<VariadicSaveArea>,
}

impl FramePlan {
    /// Look up the stack coordinates of an allocated `PhysLoc::Spill { slot, words }`.
    #[inline]
    pub fn spill_offset(&self, slot: u32, words: u32) -> FrameSlotOffset {
        let first = self.spill_word_offsets[slot as usize];
        if words <= 1 {
            first
        } else {
            // Spill words grow upward from `first.sp_offset` (`[sp + base + slot*8]`), so for
            // both SP-relative and FP-anchored frames `first` is the lowest-addressed byte of the
            // multi-word (16-byte) vector slot!
            FrameSlotOffset {
                sp_offset: first.sp_offset,
                fp_offset: first.fp_offset,
                cfa_offset: first.cfa_offset,
                size: words * 8,
                align: 16,
            }
        }
    }

    /// Synthesize and validate a [`gpucc_ehframe::FrameUnwindPlan`] for `.eh_frame` FDE emission.
    /// Returns `Ok(None)` for targets without DWARF `.eh_frame` tables (e.g., `NvptxIsa`).
    pub fn to_eh_unwind_plan(
        &self,
        isa: &dyn TargetIsa,
        func_symbol: impl Into<String>,
        code_size: u32,
        prologue: PrologueOffsets,
    ) -> Result<Option<FrameUnwindPlan>, EhError> {
        let Some(arch) = isa.eh_arch() else {
            return Ok(None);
        };
        let mut plan = FrameUnwindPlan::new(arch, func_symbol, code_size);
        if self.is_frameless_leaf {
            plan.validate()?;
            return Ok(Some(plan));
        }

        plan.frame_size = self.total_frame_size;
        match self.frame_model {
            FrameModel::SpRelative => {
                plan.fp_lr_offset = self.fp_lr_cfa_offset;
                plan.rbp_saved = false;
                plan.cfa_on_fp = false;
            }
            FrameModel::FpAnchoredX86_64 => {
                plan.fp_lr_offset = None;
                plan.rbp_saved = true;
                plan.cfa_on_fp = true;
            }
        }
        plan.saved_gprs = self
            .saved_callee_gprs
            .iter()
            .filter_map(|s| s.dwarf_reg.map(|dw| (dw, s.cfa_offset)))
            .collect();
        plan.saved_fprs = self
            .saved_callee_fprs
            .iter()
            .filter_map(|s| s.dwarf_reg.map(|dw| (dw, s.cfa_offset)))
            .collect();
        plan.prologue = prologue;
        if self.frame_model == FrameModel::FpAnchoredX86_64
            && self.sub_sp_bytes == 0
            && plan.prologue.frame_alloc == 0
        {
            // When `sub_sp_bytes == 0` (e.g. `K = 0, 2, 4` callee-saved GPR pushes with zero
            // additional stack allocation), emitters omit `sub $0, %rsp`; final SP is reached at
            // the end of `callee_saves` (or `fp_setup` when `K = 0`).
            plan.prologue.frame_alloc = plan.prologue.callee_saves.max(plan.prologue.fp_setup);
        }
        plan.validate()?;
        Ok(Some(plan))
    }
}

/// Compute a deterministic, target-aligned [`FramePlan`] from `isa`, `reg_plan`, and `req`.
pub fn plan_stack_frame(
    isa: &dyn TargetIsa,
    reg_plan: &RegAllocPlan,
    req: &FrameRequest,
) -> FramePlan {
    let stack_align = isa.stack_alignment().max(16);
    assert!(
        stack_align.is_power_of_two(),
        "TargetIsa::stack_alignment must be a power of two"
    );

    let can_elide_frame = req.allow_frameless_leaf
        && isa.supports_frameless_leaf()
        && !req.has_calls
        && !req.has_eh_pads
        && !req.is_variadic
        && !req.has_incoming_stack_params
        && req.outgoing_arg_words == 0
        && req.stack_slots.is_empty()
        && reg_plan.spill_words == 0
        && reg_plan.used_callee_gprs.is_empty()
        && reg_plan.used_callee_fprs.is_empty();

    if can_elide_frame {
        return FramePlan {
            isa_id: isa.isa_id(),
            frame_model: isa.frame_model(),
            stack_alignment: stack_align,
            is_frameless_leaf: true,
            total_frame_size: 0,
            sub_sp_bytes: 0,
            outgoing_args_size: 0,
            fp_lr_sp_offset: None,
            fp_lr_cfa_offset: None,
            saved_callee_gprs: Vec::new(),
            saved_callee_fprs: Vec::new(),
            spill_word_offsets: Vec::new(),
            named_slot_offsets: Vec::new(),
            variadic_save_area: None,
        };
    }

    let outgoing_args_size = align_up(req.outgoing_arg_words * 8, stack_align);

    match isa.frame_model() {
        FrameModel::SpRelative => {
            let has_frame_record = isa.frame_pointer().is_some() && isa.link_register().is_some();
            let fp_lr_off = has_frame_record.then_some(outgoing_args_size);
            let mut cursor = outgoing_args_size + if has_frame_record { 16 } else { 0 };

            let callee_gpr_base = cursor;
            cursor += (reg_plan.used_callee_gprs.len() as u32) * 8;
            cursor = align_up(cursor, 8);

            let callee_fpr_base = cursor;
            cursor += (reg_plan.used_callee_fprs.len() as u32) * 8;

            let spill_align = if reg_plan.has_v128_spills { 16 } else { 8 };
            cursor = align_up(cursor, spill_align);
            let spill_base = cursor;
            cursor += reg_plan.spill_words * 8;

            let mut raw_named: Vec<(u32, u32, u32)> = Vec::with_capacity(req.stack_slots.len());
            for slot in &req.stack_slots {
                let al = slot.align.max(4);
                assert!(al.is_power_of_two(), "StackSlotSpec::align must be power of two");
                let sz = slot.size.max(4);
                cursor = align_up(cursor, al);
                raw_named.push((cursor, sz, al));
                cursor += sz;
            }

            let va_raw = if req.is_variadic {
                cursor = align_up(cursor, 16);
                let vr_off = cursor;
                cursor += 128; // 8 * 16B FP/SIMD arg registers
                let gr_off = cursor;
                cursor += 64; // 8 * 8B GPR arg registers
                Some((gr_off, vr_off, 192u32))
            } else {
                None
            };

            let max_slot_align = req
                .stack_slots
                .iter()
                .map(|s| s.align)
                .max()
                .unwrap_or(stack_align)
                .max(stack_align);
            let effective_frame_align = stack_align.max(max_slot_align.min(stack_align));
            let total_frame_size = align_up(cursor.max(stack_align), effective_frame_align);
            let total_i32 = total_frame_size as i32;
            let fp_anchor = fp_lr_off.unwrap_or(0) as i32;

            let saved_callee_gprs = reg_plan
                .used_callee_gprs
                .iter()
                .enumerate()
                .map(|(i, &reg)| {
                    let sp_off = callee_gpr_base + (i as u32) * 8;
                    SavedRegSlot {
                        reg,
                        dwarf_reg: isa.dwarf_gpr_regnum(reg),
                        sp_offset: sp_off,
                        fp_offset: (sp_off as i32) - fp_anchor,
                        cfa_offset: (sp_off as i32) - total_i32,
                    }
                })
                .collect();

            let saved_callee_fprs = reg_plan
                .used_callee_fprs
                .iter()
                .enumerate()
                .map(|(i, &reg)| {
                    let sp_off = callee_fpr_base + (i as u32) * 8;
                    SavedRegSlot {
                        reg,
                        dwarf_reg: isa.dwarf_fp_simd_regnum(reg),
                        sp_offset: sp_off,
                        fp_offset: (sp_off as i32) - fp_anchor,
                        cfa_offset: (sp_off as i32) - total_i32,
                    }
                })
                .collect();

            let spill_word_offsets = (0..reg_plan.spill_words)
                .map(|w| {
                    let sp_off = spill_base + w * 8;
                    let al = if w % 2 == 0 && reg_plan.has_v128_spills {
                        16
                    } else {
                        8
                    };
                    FrameSlotOffset {
                        sp_offset: sp_off,
                        fp_offset: (sp_off as i32) - fp_anchor,
                        cfa_offset: (sp_off as i32) - total_i32,
                        size: 8,
                        align: al,
                    }
                })
                .collect();

            let named_slot_offsets = raw_named
                .into_iter()
                .map(|(sp_off, sz, al)| FrameSlotOffset {
                    sp_offset: sp_off,
                    fp_offset: (sp_off as i32) - fp_anchor,
                    cfa_offset: (sp_off as i32) - total_i32,
                    size: sz,
                    align: al,
                })
                .collect();

            let variadic_save_area = va_raw.map(|(gr_off, vr_off, total_bytes)| VariadicSaveArea {
                gpr_sp_offset: gr_off,
                gpr_fp_offset: (gr_off as i32) - fp_anchor,
                fp_simd_sp_offset: vr_off,
                fp_simd_fp_offset: (vr_off as i32) - fp_anchor,
                total_bytes,
            });

            FramePlan {
                isa_id: isa.isa_id(),
                frame_model: FrameModel::SpRelative,
                stack_alignment: stack_align,
                is_frameless_leaf: false,
                total_frame_size,
                sub_sp_bytes: total_frame_size,
                outgoing_args_size,
                fp_lr_sp_offset: fp_lr_off,
                fp_lr_cfa_offset: fp_lr_off.map(|off| (off as i32) - total_i32),
                saved_callee_gprs,
                saved_callee_fprs,
                spill_word_offsets,
                named_slot_offsets,
                variadic_save_area,
            }
        }
        FrameModel::FpAnchoredX86_64 => {
            // Entry: `CFA = caller_RSP` (`CFA % 16 == 0`).
            // `call` pushed 8B RIP (`CFA - 8`), `push rbp` pushed 8B RBP (`CFA - 16`),
            // `mov rbp, rsp` established `RBP = CFA - 16` (`RBP % 16 == 0`).
            // Each `push callee_gpr[i]` occupies `RBP - 8*(i + 1) = CFA - 24 - 8*i`.
            let callee_gpr_bytes = (reg_plan.used_callee_gprs.len() as u32) * 8;
            let mut cursor_below_rbp = callee_gpr_bytes;

            // Optional callee-saved FPR area if a future x86 ABI (e.g. Win64 XMM6..15) uses this model.
            let callee_fpr_bytes = (reg_plan.used_callee_fprs.len() as u32) * 8;
            let callee_fpr_end_below_rbp = cursor_below_rbp + callee_fpr_bytes;
            cursor_below_rbp = callee_fpr_end_below_rbp;

            // Place the spill block `[RBP - spill_end_below_rbp .. RBP - spill_start_below_rbp)`
            // so `RBP - spill_end_below_rbp` (word 0!) is 16-byte aligned whenever `has_v128_spills`.
            let spill_align = if reg_plan.has_v128_spills { 16 } else { 8 };
            let spill_bytes = reg_plan.spill_words * 8;
            let spill_end_below_rbp = align_up(cursor_below_rbp + spill_bytes, spill_align);
            cursor_below_rbp = spill_end_below_rbp;

            // Named local stack slots below the spill region.
            let mut raw_named_below_rbp: Vec<(u32, u32, u32)> =
                Vec::with_capacity(req.stack_slots.len());
            for slot in &req.stack_slots {
                let al = slot.align.max(4);
                assert!(al.is_power_of_two(), "StackSlotSpec::align must be power of two");
                let sz = slot.size.max(4);
                let end_below = align_up(cursor_below_rbp + sz, al);
                raw_named_below_rbp.push((end_below, sz, al));
                cursor_below_rbp = end_below;
            }

            let va_end_below_rbp = if req.is_variadic {
                // SysV AMD64 variadic save area: 6 * 8B GPRs (48B) + 8 * 16B XMMs (128B) = 176B,
                // with `va_base + 48` 16-byte aligned for `movaps`/`movdqa`!
                // Note `176 % 16 == 0` and `48 % 16 == 0`, so aligning `va_base` to 16 aligns both!
                let end_below = align_up(cursor_below_rbp + 176, 16);
                cursor_below_rbp = end_below;
                Some(end_below)
            } else {
                None
            };

            let total_below_rbp = align_up(cursor_below_rbp + outgoing_args_size, stack_align);
            let sub_sp_bytes = total_below_rbp - callee_gpr_bytes;
            let total_frame_size = 16 + total_below_rbp; // `CFA - RSP` after prologue

            // Post-prologue `RSP = RBP - total_below_rbp`, so `sp_offset = total_below_rbp + fp_offset`!
            let fp_to_sp = |fp_off: i32| -> u32 {
                let sp = (total_below_rbp as i32) + fp_off;
                debug_assert!(sp >= 0);
                sp as u32
            };

            let saved_callee_gprs = reg_plan
                .used_callee_gprs
                .iter()
                .enumerate()
                .map(|(i, &reg)| {
                    let fp_off = -8 * ((i as i32) + 1);
                    SavedRegSlot {
                        reg,
                        dwarf_reg: isa.dwarf_gpr_regnum(reg),
                        sp_offset: fp_to_sp(fp_off),
                        fp_offset: fp_off,
                        cfa_offset: fp_off - 16, // `-24 - 8*i`
                    }
                })
                .collect();

            let saved_callee_fprs = reg_plan
                .used_callee_fprs
                .iter()
                .enumerate()
                .map(|(i, &reg)| {
                    let fp_off = -((callee_gpr_bytes as i32) + 8 * ((i as i32) + 1));
                    SavedRegSlot {
                        reg,
                        dwarf_reg: isa.dwarf_fp_simd_regnum(reg),
                        sp_offset: fp_to_sp(fp_off),
                        fp_offset: fp_off,
                        cfa_offset: fp_off - 16,
                    }
                })
                .collect();

            // Spill word `w` (`0..spill_words`) grows upward from `RBP - spill_end_below_rbp`:
            // word `0` is at `RBP - spill_end_below_rbp` (16-byte aligned!), word `1` at `+8`, etc.,
            // so a 2-word `Simd128` spill `(2*m, 2*m + 1)` starts at `RBP - spill_end_below_rbp + 16*m`!
            let base_fp_off = -(spill_end_below_rbp as i32);
            let spill_word_offsets = (0..reg_plan.spill_words)
                .map(|w| {
                    let fp_off = base_fp_off + (w as i32) * 8;
                    let al = if w % 2 == 0 && reg_plan.has_v128_spills {
                        16
                    } else {
                        8
                    };
                    FrameSlotOffset {
                        sp_offset: fp_to_sp(fp_off),
                        fp_offset: fp_off,
                        cfa_offset: fp_off - 16,
                        size: 8,
                        align: al,
                    }
                })
                .collect();

            let named_slot_offsets = raw_named_below_rbp
                .into_iter()
                .map(|(end_below, sz, al)| {
                    let fp_off = -(end_below as i32);
                    FrameSlotOffset {
                        sp_offset: fp_to_sp(fp_off),
                        fp_offset: fp_off,
                        cfa_offset: fp_off - 16,
                        size: sz,
                        align: al,
                    }
                })
                .collect();

            let variadic_save_area = va_end_below_rbp.map(|end_below| {
                let gr_fp = -(end_below as i32);
                let vr_fp = gr_fp + 48;
                VariadicSaveArea {
                    gpr_sp_offset: fp_to_sp(gr_fp),
                    gpr_fp_offset: gr_fp,
                    fp_simd_sp_offset: fp_to_sp(vr_fp),
                    fp_simd_fp_offset: vr_fp,
                    total_bytes: 176,
                }
            });

            FramePlan {
                isa_id: isa.isa_id(),
                frame_model: FrameModel::FpAnchoredX86_64,
                stack_alignment: stack_align,
                is_frameless_leaf: false,
                total_frame_size,
                sub_sp_bytes,
                outgoing_args_size,
                fp_lr_sp_offset: None,
                fp_lr_cfa_offset: None,
                saved_callee_gprs,
                saved_callee_fprs,
                spill_word_offsets,
                named_slot_offsets,
                variadic_save_area,
            }
        }
    }
}

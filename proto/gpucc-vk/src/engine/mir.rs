//! Flat MIR ABI and single-submit dataflow waves. The opcode/type bytes match
//! `gpucc_ir::mir::{MirOp, MirType}`. No Rust enum is constructed from GPU data.
use super::*;
use crate::WaveBackend;
use crate::spirv_mir::*;
use crate::spirv_shader::Push;

/// Missing edge or vreg (`gpucc_ir::mir::NO_VREG`).
pub const MIR_NONE: u32 = u32::MAX;
/// Additional entry with unknown incoming values (e.g. an externally reachable label).
pub const MIR_ENTRY: u32 = 1;

/// 16-byte instruction. `ConstInt` carries bits 0..31 in src0 and 32..63 in src1.
/// The wave canonicalizes integer literals and rewrites integer Copy (6),
/// Add (10), And/Or/Xor (17..19), Shl (20) and LShr (22). Other definitions
/// conservatively clobber facts.
/// Register arithmetic uses 64-bit I64/U64/Ptr or 32-bit words (including
/// I8/I16, per MIR's explicit extension rules). W-register facts have zero
/// upper halves. Folded I8/I16/I32 literals instead sign-extend bit 31 into
/// src1, as in `gpucc_ir::mir_rewrite`. Keep narrowing writes intact: a host
/// emitter may omit a same-register Copy.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MirWaveInst {
    pub op: u8,
    pub ty: u8,
    pub aux: u16,
    pub dst: u32,
    pub src0: u32,
    pub src1: u32,
}

impl MirWaveInst {
    /// Pack a raw 64-bit MIR payload without changing its high word.
    pub const fn const_int(dst: u32, ty: u8, value: u64) -> Self {
        Self {
            op: 1,
            ty,
            aux: 0,
            dst,
            src0: value as u32,
            src1: (value >> 32) as u32,
        }
    }

    /// Number of inline uses, excluding the CAS/ternary accumulator.
    pub(crate) fn arity(self) -> Result<usize, String> {
        Ok(match self.op {
            0..=5 | 7 | 8 | 56 | 60..=62 | 71 | 80 | 90 | 100 | 101 => 0,
            6 | 23..=38 | 41..=45 | 50 | 53 | 70 | 72 | 73 | 81 | 91..=93 => 1,
            82 => usize::from(self.src0 != MIR_NONE),
            10..=22 | 40 | 51 | 52 | 54 | 55 | 94..=98 => 2,
            _ => return Err(format!("unsupported MIR opcode {}", self.op)),
        })
    }
}

/// Blocks partition the instruction column in order. Functions form contiguous
/// runs of equal IDs; the first block of each run is an entry, even on a loop.
/// Successors are *wave-global* block indices or MIR_NONE. These describe the
/// complete CFG, including any unwind edge to a block starting with EhPad.
/// Branch operands remain function-local and unmodified. A function must
/// start in a normal block. As for ordinary edges, never omit a third edge:
/// split the block at the call if it also has two distinct normal successors.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MirWaveBlock {
    pub func_id: u32,
    pub start_inst: u32,
    pub inst_len: u32,
    pub succ0: u32,
    pub succ1: u32,
    pub flags: u32,
}
impl Default for MirWaveBlock {
    fn default() -> Self {
        Self {
            func_id: 0,
            start_inst: 0,
            inst_len: 0,
            succ0: MIR_NONE,
            succ1: MIR_NONE,
            flags: 0,
        }
    }
}
impl MirWaveBlock {
    pub(crate) fn range(self) -> std::ops::Range<usize> {
        self.start_inst as usize..(self.start_inst + self.inst_len) as usize
    }
    pub(crate) fn successors(self) -> impl Iterator<Item = usize> {
        [self.succ0, self.succ1]
            .into_iter()
            .filter(|&v| v != MIR_NONE)
            .map(|v| v as usize)
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MirKnownBits {
    pub known_zero: u64,
    pub known_one: u64,
}
impl MirKnownBits {
    pub fn as_constant(self) -> Option<u64> {
        (self.known_zero == !self.known_one).then_some(self.known_one)
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MirLive64 {
    /// Local gen/kill is based only on the instructions' inline uses and defs.
    pub gen_use: u64,
    pub kill_def: u64,
    /// Also includes any pad-live value reaching a call before being defined.
    pub live_in: u64,
    pub live_out: u64,
}

const _: () = {
    assert!(size_of::<MirWaveInst>() == 16);
    assert!(size_of::<MirWaveBlock>() == 32);
    assert!(size_of::<MirKnownBits>() == 16);
    assert!(size_of::<MirLive64>() == 32);
};
// SAFETY: the three output records are padding-free, all-integer repr(C).
// MirWaveBlock has tail padding; it is NOT BdaPod and is encoded fieldwise.
unsafe impl BdaPod for MirWaveInst {
    const SAFE_INIT: Self = Self {
        op: 0,
        ty: 0,
        aux: 0,
        dst: MIR_NONE,
        src0: 0,
        src1: 0,
    };
}
unsafe impl BdaPod for MirKnownBits {
    const SAFE_INIT: Self = Self {
        known_zero: 0,
        known_one: 0,
    };
}
unsafe impl BdaPod for MirLive64 {
    const SAFE_INIT: Self = Self {
        gen_use: 0,
        kill_def: 0,
        live_in: 0,
        live_out: 0,
    };
}

/// Each function uses its own 0..64 vreg namespace. No seeding of exit
/// liveness: model returned values with Ret, and other escapes with real uses.
#[derive(Clone, Copy, Debug, Default)]
pub struct MirWaveInput<'a> {
    pub insts: &'a [MirWaveInst],
    pub blocks: &'a [MirWaveBlock],
    /// 0 uses the longest function + 1 for forward-only CFGs and a bounded
    /// cyclic budget otherwise (257 rounds for small loops). 1..=4096
    /// overrides it, e.g. for slow induction cycles. Rounds after
    /// convergence are guarded on the device; there is no host polling.
    pub max_rounds: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MirWaveReport {
    pub backend: WaveBackend,
    pub queue_submits: u32,
    pub gpu_dispatches: u64,
    /// Actual iterations, including the first unchanged round if reached.
    pub rounds: u32,
    /// False on budget exhaustion. In that case instructions are unchanged,
    /// no definitions are known/dead, and all block exits are conservatively live.
    pub converged: bool,
    pub compute_time: Duration,
    pub wall_time: Duration,
}

pub struct MirDataflowWave {
    pub folded: WaveBuffer<MirWaveInst>,
    /// Per instruction, immediately after this definition (unknown for no dst).
    pub known_bits: WaveBuffer<MirKnownBits>,
    /// Per block, before any rewriting or dead instruction elimination.
    pub liveness: WaveBuffer<MirLive64>,
    /// Per instruction: 1 iff safely removable based on original after-def liveness.
    pub dead: WaveBuffer<u32>,
    pub report: MirWaveReport,
}

impl MirWaveInput<'_> {
    pub(crate) fn entry(&self, i: usize) -> bool {
        i == 0
            || self.blocks[i - 1].func_id != self.blocks[i].func_id
            || self.blocks[i].flags & MIR_ENTRY != 0
    }

    pub(crate) fn is_pad(&self, i: usize) -> bool {
        self.insts[self.blocks[i].range()]
            .first()
            .is_some_and(|i| i.op == 100)
    }

    /// Bound the signed OpAccessChain word indices and all host allocation
    /// products before submission. No liveness, facts or reverse edges here.
    pub(crate) fn validate(&self) -> Result<(usize, u32), String> {
        const CAP: u32 = 4096;
        if self.insts.len() > 1 << 29 || self.blocks.len() > (1 << 29) / 65 || self.max_rounds > CAP
        {
            return Err("MIR wave exceeds address or round domain".into());
        }
        let mut width = 1;
        let mut ids = rustc_hash::FxHashSet::default();
        let (mut end, mut longest, mut first, mut backwards) = (0, 0, 0, false);
        for (i, &b) in self.blocks.iter().enumerate() {
            if i == 0 || self.blocks[i - 1].func_id != b.func_id {
                if !ids.insert(b.func_id) {
                    return Err("non-contiguous MIR function".into());
                }
                first = i;
            }
            longest = longest.max(i - first + 1);
            if b.flags & !MIR_ENTRY != 0
                || b.start_inst as usize != end
                || b.inst_len as usize > self.insts.len() - end
            {
                return Err("invalid MIR block span or flags".into());
            }
            end += b.inst_len as usize;
            for j in b.range() {
                let inst = self.insts[j];
                let uses = inst.arity()?;
                if inst.ty > 12
                    || (inst.dst >= 64 && inst.dst != MIR_NONE)
                    || (uses > 0 && inst.src0 >= 64)
                    || (uses > 1 && inst.src1 >= 64)
                    || (inst.dst == MIR_NONE && (inst.op == 97 || (inst.op == 55 && inst.aux == 7)))
                {
                    return Err(format!("invalid MIR type or vreg at instruction {j}"));
                }
                if matches!(inst.op, 100 | 101) {
                    let start = b.start_inst as usize;
                    let misplaced = if inst.op == 100 {
                        i == first || j != start
                    } else {
                        j == start || !matches!(self.insts[j - 1].op, 100 | 101)
                    };
                    if misplaced || inst.dst != MIR_NONE {
                        return Err(format!("invalid MIR landing pad at instruction {j}"));
                    }
                }
                if matches!(inst.op, 80..=82) && j + 1 != end {
                    return Err("MIR terminator inside block".into());
                }
                if inst.dst != MIR_NONE {
                    width = width.max(inst.dst as usize + 1);
                }
                if uses > 0 {
                    width = width.max(inst.src0 as usize + 1);
                }
                if uses > 1 {
                    width = width.max(inst.src1 as usize + 1);
                }
            }
            // Never trust a CFG that omits an actual branch edge. Branch
            // operands are local to a function, unlike the wave's edges.
            if let Some(term) = self.insts[b.range()].last() {
                let edge = |local: u32| {
                    b.successors()
                        .any(|s| s.checked_sub(first) == Some(local as usize))
                };
                if (term.op == 80 && !edge(term.src0))
                    || (term.op == 81 && !(edge(term.src1) && edge(term.aux.into())))
                {
                    return Err("MIR branch missing from block successors".into());
                }
            }
            for succ in b.successors() {
                if self.blocks.get(succ).is_none_or(|s| s.func_id != b.func_id) {
                    return Err("invalid MIR successor".into());
                }
                backwards |= succ <= i;
            }
        }
        if end != self.insts.len() {
            return Err("uncovered MIR instructions".into());
        }
        // In topological order both directions need at most one round per
        // block plus a stability check. The full cyclic product-lattice
        // height is prohibitive even for tiny functions. Budget one bit per
        // trip through at least four blocks (including rotating induction
        // variables); the convergence check is authoritative in either case.
        let rounds = if self.blocks.is_empty() {
            0
        } else if self.max_rounds != 0 {
            self.max_rounds
        } else if backwards {
            ((longest as u32).max(4) * 64 + 1).min(CAP)
        } else {
            (longest as u32 + 1).min(CAP)
        };
        Ok((width, rounds))
    }
}

impl VulkanComputeEngine {
    /// All passes, including all relaxation rounds, in one command buffer.
    pub fn gpu_mir_dataflow_wave(
        &self,
        input: &MirWaveInput<'_>,
    ) -> Result<MirDataflowWave, String> {
        let start = Instant::now();
        let (width, rounds) = input.validate()?;
        if !cfg!(all(target_endian = "little", target_pointer_width = "64")) {
            return Err("MIR BDA wave requires a little-endian 64-bit host".into());
        }
        let pipes = self
            .mir_pipes
            .get_or_init(|| {
                MirStage::ALL
                    .into_iter()
                    .map(|stage| {
                        let words = emit_mir_spirv(stage);
                        // SAFETY: the shaders use the engine's shared 120-byte push ABI.
                        unsafe {
                            Self::compile_spirv_words_pipeline(
                                &self.core,
                                self.fused_pipeline_layout.handle,
                                &words,
                                &format!("Mir::{stage:?}"),
                            )
                        }
                    })
                    .collect()
            })
            .as_ref()
            .map_err(Clone::clone)?;
        let mut exec = self.exec.lock().map_err(|_| "execution lock poisoned")?;
        let (ni, nb) = (input.insts.len(), input.blocks.len());
        let inst_bytes = size_of_val(input.insts);
        let bytes = inst_bytes + size_of_val(input.blocks);
        let upload = Self::ensure_arena_capacity(
            &self.core,
            &mut exec.upload_arena,
            bytes,
            BufferMemoryRole::HostUpload,
        )?;
        // SAFETY: host upload spans cover the flat instruction prefix followed
        // by nb 32-byte rows, including the derived pad flag and a zero word.
        unsafe {
            ptr::copy_nonoverlapping(input.insts.as_ptr().cast::<u8>(), upload.mapped, inst_bytes);
            for (i, b) in input.blocks.iter().enumerate() {
                let words = [
                    b.func_id,
                    b.start_inst,
                    b.inst_len,
                    b.succ0,
                    b.succ1,
                    u32::from(input.entry(i)),
                    u32::from(input.is_pad(i)),
                    0,
                ];
                ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    upload.mapped.add(inst_bytes + 32 * i),
                    32,
                );
            }
        }
        let mut inputs = [DispatchBuffer::input(upload, bytes)];
        // Per-inst transfers; nb heads + two links per block; two ping-pong
        // banks of (width x KnownBits, live_in) columns. Never host mapped.
        let links = ni * 16;
        let banks = links + (nb * 12).next_multiple_of(16);
        let bank_bytes = nb * (width + 1) * 16;
        let scratch = Self::ensure_arena_capacity(
            &self.core,
            &mut exec.fused_arena,
            banks + bank_bytes * 2,
            BufferMemoryRole::DeviceScratch,
        )?
        .dev_addr;
        let mut folded = self.wave_output::<MirWaveInst>(ni)?;
        let mut known_bits = self.wave_output::<MirKnownBits>(ni)?;
        let mut liveness = self.wave_output::<MirLive64>(nb)?;
        let mut dead = self.wave_output::<u32>(ni)?;
        let mut status = self.wave_output::<u32>(2)?;
        let mut outputs = [
            &folded.inner,
            &known_bits.inner,
            &liveness.inner,
            &dead.inner,
            &status.inner,
        ]
        .map(|b| DispatchBuffer::output(b, b.byte_len));
        let mut dispatches = 0;
        // SAFETY: validated disjoint block partitions and edges, private
        // locked arenas and output leases held through the completion fence.
        let compute_time = unsafe {
            self.submit_one_time_compute(
                &mut exec,
                &mut inputs,
                &mut outputs,
                |cb, inputs, outputs| {
                    let mut pc = Push::default();
                    pc.addr[INST] = inputs[0].addr;
                    pc.addr[BLOCK] = pc.addr[INST] + inst_bytes as u64;
                    for (a, b) in pc.addr[FOLDED..=STATUS].iter_mut().zip(outputs) {
                        *a = b.addr;
                    }
                    pc.addr[TRANSFER] = scratch;
                    pc.addr[LINKS] = scratch + links as u64;
                    pc.addr[OLD] = scratch + banks as u64;
                    pc.addr[NEW] = pc.addr[OLD] + bank_bytes as u64;
                    if pc.addr.iter().any(|a| a % 16 != 0) {
                        return Err("unaligned MIR wave column".into());
                    }
                    let mut dispatch = |stage: MirStage, push: Push| {
                        dispatches += 1;
                        self.record_wave_dispatch(cb, &pipes[stage as usize], push, push.n)
                    };
                    use MirStage::*;
                    dispatch(
                        InitTransfers,
                        Push {
                            n: ni.max(nb).max(1) as u32,
                            base: ni as u32,
                            mode: nb as u32,
                            ..pc
                        },
                    )?;
                    if nb > 0 {
                        pc.n = nb as u32;
                        pc.base = width as u32;
                        dispatch(BlockSummarize, pc)?;
                        for r in 1..=rounds {
                            pc.addr.swap(OLD, NEW);
                            pc.row = r;
                            dispatch(CfgRelax, pc)?;
                        }
                        dispatch(RewriteAndMarkDead, pc)?;
                    }
                    Ok(())
                },
            )?
        };
        // Init writes both status words even for an empty wave. The rewrite
        // pass covers every row, including the non-converged bailout case.
        status.len = 2;
        let last = status[0].max(status[1]);
        if last > rounds {
            return Err("invalid MIR convergence status".into());
        }
        folded.len = ni;
        known_bits.len = ni;
        liveness.len = nb;
        dead.len = ni;
        Ok(MirDataflowWave {
            folded: WaveBuffer::Unified(folded),
            known_bits: WaveBuffer::Unified(known_bits),
            liveness: WaveBuffer::Unified(liveness),
            dead: WaveBuffer::Unified(dead),
            report: MirWaveReport {
                backend: WaveBackend::Vulkan,
                queue_submits: 1,
                gpu_dispatches: dispatches,
                rounds: (last + 1).min(rounds),
                converged: nb == 0 || last < rounds,
                compute_time,
                wall_time: start.elapsed(),
            },
        })
    }
}

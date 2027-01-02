//! Deterministic CPU oracle. Use the shared algebra lattice and transfer
//! monoid directly. Unlike the GPU, construct an ordinary reverse adjacency
//! list and replay final states to produce per-instruction facts.
use crate::{
    MIR_NONE, MirDataflowWave, MirKnownBits, MirLive64, MirWaveInput, MirWaveInst, MirWaveReport,
    WaveBackend, WaveBuffer,
};
use gpucc_algebra::{KnownBits64 as Bits, LivenessGenKill as Transfer};
use rayon::prelude::*;
use std::time::Instant;

type Registers = [Bits; 64];
const UNKNOWN: Registers = [Bits::UNKNOWN; 64];
const BOTTOM: Registers = [Bits::BOTTOM; 64];

fn transfer(i: MirWaveInst) -> Transfer {
    let kill = 1u64.checked_shl(i.dst).unwrap_or(0);
    let mut uses = 0;
    for &reg in &[i.src0, i.src1][..i.arity().unwrap()] {
        uses |= 1 << reg;
    }
    if i.op == 97 || (i.op == 55 && i.aux == 7) {
        uses |= kill;
    }
    Transfer::new(uses, kill)
}

fn removable(i: MirWaveInst) -> bool {
    match i.op {
        4 | 38 | 51 | 53..=56 | 70..=73 | 80..=82 | 100 | 101 => false,
        13..=16 => matches!(i.ty, 5 | 11), // integer division/remainder may trap
        50 => i.aux == 0,                  // volatile load
        _ => true,
    }
}

// A throw observes the value *before* the call, not its destination or any
// later writes. The oracle replays the transfers on exceptional edges rather
// than precomputing the first-call prefix mask used by the shader.
fn live_before(i: MirWaveInst, after: u64, unwind: u64) -> u64 {
    let normal = transfer(i).apply(after);
    if matches!(i.op, 71 | 72) {
        normal | unwind
    } else {
        normal
    }
}

/// Return both the destination facts and a possible identity replacement.
/// The two endpoints give the minimum/maximum possible carry into each
/// known bit of an Add. Only bits with identical carries are determined.
fn evaluate(i: MirWaveInst, regs: &Registers) -> (Bits, Option<u32>) {
    let mask = match i.ty {
        3 | 4 | 6 => u64::MAX,
        1 | 2 | 7..=10 => u64::from(u32::MAX),
        _ => return (Bits::UNKNOWN, None),
    };
    if i.op == 1 {
        let value = (i.src1 as u64) << 32 | i.src0 as u64;
        return (Bits::from_constant(value & mask), None);
    }
    if !matches!(i.op, 6 | 10 | 17..=20 | 22) {
        return (Bits::UNKNOWN, None);
    }
    let a = regs[i.src0 as usize];
    let b = if i.op == 6 {
        Bits::UNKNOWN
    } else {
        regs[i.src1 as usize]
    };
    let (az, ao, bz, bo) = (a.known_zeros, a.known_ones, b.known_zeros, b.known_ones);
    let (z, o) = match i.op {
        6 => (az, ao),
        10 => {
            let lo = ao.wrapping_add(bo);
            let hi = (!az).wrapping_add(!bz);
            let fixed = !(lo ^ hi) & (az | ao) & (bz | bo);
            (fixed & !lo, fixed & lo)
        }
        17 => (az | bz, ao & bo),
        18 => (az & bz, ao | bo),
        19 if i.src0 == i.src1 => (!0, 0),
        19 => ((az & bz) | (ao & bo), (ao & bz) | (az & bo)),
        // Out-of-range counts have different semantics on host and device.
        20 | 22 if bz == !bo && bo < mask.count_ones() as u64 => {
            if i.op == 20 {
                ((az << bo) | ((1u64 << bo) - 1), ao << bo)
            } else {
                ((az >> bo) | !(mask >> bo), (ao & mask) >> bo)
            }
        }
        _ => (0, 0),
    };
    // Do not turn a narrowing W-register write into an elidable self-move.
    let identity = match i.op {
        _ if mask != u64::MAX => None,
        17 if bo & mask == mask => Some(i.src0),
        17 if ao & mask == mask => Some(i.src1),
        10 | 18 | 19 if bz & mask == mask => Some(i.src0),
        10 | 18 | 19 if az & mask == mask => Some(i.src1),
        20 | 22 if bz == !0 => Some(i.src0),
        17 | 18 if i.src0 == i.src1 => Some(i.src0),
        _ => None,
    };
    (
        Bits {
            known_zeros: z | !mask,
            known_ones: o & mask,
        },
        identity,
    )
}

fn forward(
    insts: &[MirWaveInst],
    mut regs: Registers,
    mut visit: impl FnMut(usize, Bits, Option<u32>),
) -> Registers {
    if !regs[0].is_bottom() {
        for (j, &inst) in insts.iter().enumerate() {
            if inst.dst != MIR_NONE {
                let (bits, identity) = evaluate(inst, &regs);
                regs[inst.dst as usize] = bits;
                visit(j, bits, identity);
            }
        }
    }
    regs
}

/// Same public columns, convergence contract and iteration budget as Vulkan.
pub fn cpu_mir_dataflow_wave(input: &MirWaveInput<'_>) -> Result<MirDataflowWave, String> {
    let start = Instant::now();
    let (width, limit) = input.validate()?;
    let n = input.blocks.len();
    let mut preds = vec![Vec::new(); n];
    let mut live = Vec::with_capacity(n);
    for (idx, &b) in input.blocks.iter().enumerate() {
        for succ in b.successors() {
            preds[succ].push(idx);
        }
        let summary = input.insts[b.range()]
            .iter()
            .copied()
            .map(transfer)
            .fold(Transfer::IDENTITY, Transfer::combine_const);
        live.push(MirLive64 {
            gen_use: summary.gen_use,
            kill_def: summary.kill_def,
            live_in: summary.gen_use,
            live_out: 0,
        });
    }
    let mut bank = input
        .blocks
        .par_iter()
        .enumerate()
        .map(|(b, block)| {
            if input.entry(b) {
                forward(&input.insts[block.range()], UNKNOWN, |_, _, _| {})
            } else {
                BOTTOM
            }
        })
        .collect::<Vec<_>>();
    let incoming = |b: usize, bank: &[Registers]| {
        if input.entry(b) {
            return UNKNOWN;
        }
        let mut regs = BOTTOM;
        for &p in &preds[b] {
            for (dst, &val) in regs[..width].iter_mut().zip(&bank[p]) {
                *dst = dst.join_const(val);
            }
        }
        if input.is_pad(b) && !regs[0].is_bottom() {
            UNKNOWN
        } else {
            regs
        }
    };
    let mut unwind = vec![0; n];
    let mut next = vec![BOTTOM; n];
    let mut rounds = 0;
    let mut converged = n == 0;
    while rounds < limit && !converged {
        rounds += 1;
        next.par_iter_mut()
            .enumerate()
            .with_min_len(64)
            .for_each(|(b, out)| {
                *out = forward(
                    &input.insts[input.blocks[b].range()],
                    incoming(b, &bank),
                    |_, _, _| {},
                );
            });
        let mut changed = next != bank;
        std::mem::swap(&mut bank, &mut next);
        for (b, block) in input.blocks.iter().enumerate() {
            live[b].live_out = block.successors().fold(0, |out, s| out | live[s].live_in);
            unwind[b] = block
                .successors()
                .filter(|&s| input.is_pad(s))
                .fold(0, |out, s| out | live[s].live_in);
        }
        for (b, l) in live.iter_mut().enumerate() {
            let before = if unwind[b] == 0 {
                Transfer::new(l.gen_use, l.kill_def).apply(l.live_out)
            } else {
                input.blocks[b].range().rev().fold(l.live_out, |after, j| {
                    live_before(input.insts[j], after, unwind[b])
                })
            };
            changed |= l.live_in != before;
            l.live_in = before;
        }
        converged = !changed;
    }
    let mut folded = input.insts.to_vec();
    let mut known = vec![MirKnownBits::default(); folded.len()];
    let mut dead = vec![0; folded.len()];
    for (b, &block) in input.blocks.iter().enumerate() {
        if !converged {
            let l = &mut live[b];
            l.live_out = !0;
            let exceptional = if block.successors().any(|s| input.is_pad(s)) {
                !0
            } else {
                0
            };
            l.live_in = block.range().rev().fold(!0, |after, j| {
                live_before(input.insts[j], after, exceptional)
            });
            continue;
        }
        forward(
            &input.insts[block.range()],
            incoming(b, &bank),
            |j, bits, identity| {
                let k = block.start_inst as usize + j;
                known[k] = MirKnownBits {
                    known_zero: bits.known_zeros,
                    known_one: bits.known_ones,
                };
                let i = &mut folded[k];
                if let Some(value) = bits.as_constant() {
                    // Match mir_rewrite::literal, not the register fact: the
                    // AArch64 immediate matcher reads both words as an i64.
                    let literal = match i.ty {
                        1 | 2 | 8 => value as i32 as i64 as u64,
                        _ => value,
                    };
                    *i = MirWaveInst::const_int(i.dst, i.ty, literal);
                } else if let Some(src0) = identity {
                    *i = MirWaveInst {
                        op: 6,
                        aux: 0,
                        src0,
                        src1: 0,
                        ..*i
                    };
                }
            },
        );
        let mut after = live[b].live_out;
        for k in block.range().rev() {
            let i = input.insts[k];
            dead[k] = u32::from(i.dst != MIR_NONE && after & (1 << i.dst) == 0 && removable(i));
            after = live_before(i, after, unwind[b]);
        }
    }
    let wall_time = start.elapsed();
    Ok(MirDataflowWave {
        folded: WaveBuffer::Host(folded),
        known_bits: WaveBuffer::Host(known),
        liveness: WaveBuffer::Host(live),
        dead: WaveBuffer::Host(dead),
        report: MirWaveReport {
            backend: WaveBackend::Cpu,
            queue_submits: 0,
            gpu_dispatches: 0,
            rounds,
            converged,
            compute_time: wall_time,
            wall_time,
        },
    })
}

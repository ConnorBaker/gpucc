//! Binary SPIR-V 1.6, one lane per instruction for Init and one per block
//! thereafter. OLD is immutable for an entire Jacobi step. NEW is transposed
//! (register × block) so neighbouring block lanes access adjacent facts.
//! The last row holds live-in and the unwind pass mask. Unreachable blocks
//! have (MAX, MAX) facts: the identity for the predecessor intersection.
use crate::MIR_NONE;
use crate::spirv_emit::*;
use crate::spirv_shader::{Id, Shader};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum MirStage {
    InitTransfers,
    BlockSummarize,
    CfgRelax,
    RewriteAndMarkDead,
}
impl MirStage {
    pub const ALL: [Self; 4] = [
        Self::InitTransfers,
        Self::BlockSummarize,
        Self::CfgRelax,
        Self::RewriteAndMarkDead,
    ];
}

pub(crate) const INST: usize = 0;
pub(crate) const BLOCK: usize = 1;
pub(crate) const FOLDED: usize = 2;
pub(crate) const KNOWN: usize = 3;
pub(crate) const LIVE: usize = 4;
pub(crate) const DEAD: usize = 5;
pub(crate) const STATUS: usize = 6;
pub(crate) const TRANSFER: usize = 7;
pub(crate) const LINKS: usize = 8;
pub(crate) const OLD: usize = 9;
pub(crate) const NEW: usize = 10;

pub fn emit_mir_spirv(stage: MirStage) -> Vec<u32> {
    let (s, main) = Shader::begin(SpirvBuilder::new(), "MirPush", "mir");
    use MirStage::*;
    s.when(s.valid, || match stage {
        InitTransfers => s.init_mir(),
        BlockSummarize => s.summarize_mir(),
        CfgRelax => {
            // Distinct read/write words: no cross-workgroup control race.
            // If an iteration was stable, the banks are now identical and
            // every remaining iteration is a no-op, regardless of parity.
            let prev = s.minus(s.row, 1);
            let active = s.eq(s.load(STATUS, s.mask(prev, 1)), prev);
            s.when(active, || s.relax_mir());
        }
        RewriteAndMarkDead => s.rewrite_mir(),
    });
    s.finish(main)
}

/// Two SSA u64s for either KnownBits (zeros, ones) or (gen, kill).
#[derive(Clone, Copy)]
struct Pair(Id, Id);

impl Shader {
    fn both(&self, x: Id, y: Id) -> Id {
        self.q(OP_BITWISE_AND, x, y)
    }
    fn either(&self, x: Id, y: Id) -> Id {
        self.q(OP_BITWISE_OR, x, y)
    }
    fn flip(&self, x: Id) -> Id {
        self.q(OP_XOR, x, self.k64(!0))
    }
    fn halves(&self, p: Pair) -> [Id; 4] {
        [self.low(p.0), self.high(p.0), self.low(p.1), self.high(p.1)]
    }
    fn read_pair(&self, slot: usize, index: Id) -> Pair {
        let [a, b, c, d] = self.read4(slot, index);
        Pair(self.pair(a, b), self.pair(c, d))
    }
    fn write_pair(&self, slot: usize, index: Id, p: Pair) {
        self.write4(slot, index, self.halves(p));
    }
    fn select_pair(&self, cond: Id, a: Pair, b: Pair) -> Pair {
        Pair(self.sel64(cond, a.0, b.0), self.sel64(cond, a.1, b.1))
    }
    fn mir_bit(&self, r: Id) -> Id {
        // Mask before shifting even for a sentinel or immediate operand.
        self.q(OP_SHIFT_LEFT_LOGICAL, self.k64(1), self.mask(r, 63))
    }
    fn is_integer(&self, ty: Id) -> Id {
        self.or(self.range(ty, 1, 4), self.range(ty, 6, 10))
    }
    fn mir_mask(&self, ty: Id) -> Id {
        self.sel64(
            self.one_of(ty, &[3, 4, 6]),
            self.k64(!0),
            self.k64(u32::MAX as u64),
        )
    }
    fn init_mir(&self) {
        let i = self.i;
        let z = self.k64(0);
        self.when(self.is(i, 0), || {
            self.store(STATUS, self.c(0), i);
            self.store(STATUS, self.c(1), i);
        });
        self.when(self.lt(i, self.mode), || {
            self.store(LINKS, i, self.c(MIR_NONE))
        });
        self.when(self.lt(i, self.base), || {
            let [tag, dst, x, y] = self.read4(INST, i);
            let op = self.mask(tag, 255);
            let ty = self.mask(self.shr(tag, 8), 255);
            let constant = self.and(self.is(op, 1), self.is_integer(ty));
            let value = self.both(self.pair(x, y), self.mir_mask(ty));
            self.write_pair(
                KNOWN,
                i,
                self.select_pair(constant, Pair(self.flip(value), value), Pair(z, z)),
            );
            // Match MirInst::inline_uses: e.g. Call/Br/Param operands are
            // indices, load offsets and argument layout descriptors immediate.
            let binary = self.any(&[
                self.range(op, 10, 22),
                self.one_of(op, &[40, 51, 52, 54, 55]),
                self.range(op, 94, 98),
            ]);
            let use0 = self.any(&[
                binary,
                self.range(op, 23, 38),
                self.range(op, 41, 45),
                self.one_of(op, &[6, 50, 53, 70, 72, 73, 81, 91, 92, 93]),
                self.and(self.is(op, 82), self.not(self.is(x, MIR_NONE))),
            ]);
            let acc = self.or(
                self.is(op, 97),
                self.and(self.is(op, 55), self.is(self.shr(tag, 16), 7)),
            );
            let kill = self.sel64(self.is(dst, MIR_NONE), z, self.mir_bit(dst));
            let uses = self.either(
                self.sel64(use0, self.mir_bit(x), z),
                self.sel64(binary, self.mir_bit(y), z),
            );
            self.write_pair(
                TRANSFER,
                i,
                Pair(self.either(uses, self.sel64(acc, kill, z)), kill),
            );
        });
    }

    fn is_pad(&self, block: Id) -> Id {
        self.is(self.load(BLOCK, self.plus(self.shl(block, 3), 6)), 1)
    }
    fn block_row(&self) -> [Id; 5] {
        let off = self.shl(self.i, 3);
        let field = |j| self.load(BLOCK, self.plus(off, j));
        let start = field(1);
        [
            start,
            self.add(start, field(2)),
            field(3),
            field(4),
            self.is(field(5), 1),
        ]
    }
    fn mir_state(&self, b: Id, r: Id) -> Id {
        self.add(self.mul(r, self.n), b)
    }
    fn live_row(&self, b: Id) -> Id {
        self.mir_state(b, self.base)
    }
    fn each_register(&self, f: impl FnOnce(Id)) {
        self.repeat(
            [self.c(0)],
            |[r]| self.lt(r, self.base),
            |[r]| {
                f(r);
                [self.plus(r, 1)]
            },
        );
    }
    fn summarize_mir(&self) {
        let [start, end, s0, s1, entry] = self.block_row();
        // Build a reverse adjacency list on device. Each edge owns one next
        // pointer. No traversal until the dispatch barrier. Order is arbitrary
        // but the join is associative, commutative and idempotent.
        for (j, succ) in [s0, s1].into_iter().enumerate() {
            self.when(self.not(self.is(succ, MIR_NONE)), || {
                let edge = self.plus(self.shl(self.i, 1), j as u32);
                let old = {
                    const OP_ATOMIC_EXCHANGE: u16 = 229;
                    let mut b = self.b.borrow_mut();
                    let p = b.emit_u32_psb_ptr(&self.psb, self.ptr[LINKS], succ);
                    let args = [p, b.k(SCOPE_DEVICE), b.k(SEM_RELAXED), edge];
                    let ty = b.ty_u32;
                    b.emit_res(OP_ATOMIC_EXCHANGE, ty, &args)
                };
                self.store(LINKS, self.add(self.n, edge), old);
            });
        }
        // Backward composition T_i(T_{i+1}(...)) in program order.
        let z = self.c(0);
        let [_, g, h, k, l, u, v] = self.repeat(
            [end, z, z, z, z, z, z],
            |[j, ..]| self.lt(start, j),
            |[j, g, h, k, l, u, v]| {
                let pos = self.minus(j, 1);
                let Pair(gen_use, kill) = self.read_pair(TRANSFER, pos);
                let uses = self.either(gen_use, self.both(self.pair(g, h), self.flip(kill)));
                let defs = self.either(kill, self.pair(k, l));
                // A pad observes the pre-call value, even when the call
                // redefines it. Only kills before the first call mask it.
                let op = self.mask(self.load(INST, self.shl(pos, 2)), 255);
                let pass = self.sel64(
                    self.range(op, 71, 72),
                    self.k64(!0),
                    self.both(self.pair(u, v), self.flip(kill)),
                );
                [
                    pos,
                    self.low(uses),
                    self.high(uses),
                    self.low(defs),
                    self.high(defs),
                    self.low(pass),
                    self.high(pass),
                ]
            },
        );
        self.write4(LIVE, self.shl(self.i, 1), [g, h, k, l]);
        self.write4(NEW, self.live_row(self.i), [g, h, u, v]);
        // Reachable seeds get the ordinary straight-line forward transfer.
        // Non-entry outputs stay bottom until a predecessor reaches them.
        let fill = self.sel(entry, z, self.c(!0));
        self.each_register(|r| self.write4(NEW, self.mir_state(self.i, r), [fill; 4]));
        self.when(entry, || self.forward_mir(start, end, false));
    }

    fn join_mir(&self, entry: Id) -> Id {
        // Entry blocks also have an implicit all-unknown predecessor,
        // including when an actual backedge targets the first block.
        let head = self.load(LINKS, self.i);
        let init = self.sel(entry, self.c(0), self.c(!0));
        self.each_register(|r| {
            let [_, a, b, c, d] = self.repeat(
                [head, init, init, init, init],
                |[edge, ..]| self.not(self.is(edge, MIR_NONE)),
                |[edge, a, b, c, d]| {
                    let pred = self.shr(edge, 1);
                    let Pair(z, o) = self.read_pair(OLD, self.mir_state(pred, r));
                    let next = self.load(LINKS, self.add(self.n, edge));
                    let [a, b, c, d] = self.halves(Pair(
                        self.both(z, self.pair(a, b)),
                        self.both(o, self.pair(c, d)),
                    ));
                    [next, a, b, c, d]
                },
            );
            self.write4(NEW, self.mir_state(self.i, r), [a, b, c, d]);
        });
        let Pair(z, o) = self.read_pair(NEW, self.i);
        let reached = self.eq(self.both(z, o), self.k64(0));
        // An unwind can occur at any call, before its result exists. Keep
        // unreachable pads at bottom but never import normal-return facts.
        self.when(self.and(reached, self.is_pad(self.i)), || {
            self.each_register(|r| self.write4(NEW, self.mir_state(self.i, r), [self.c(0); 4]));
        });
        reached
    }
    // (all successor live-ins, exceptional successor live-ins). Only read
    // the immutable OLD bank, even during the final per-instruction replay.
    fn successor_live(&self, s0: Id, s1: Id, bailout: Option<Id>) -> Pair {
        let succ_in = |s| {
            let valid = self.not(self.is(s, MIR_NONE));
            let block = self.sel(valid, s, self.c(0));
            let offset = self.shl(self.live_row(block), 2);
            let bits = self.load64(OLD, offset);
            let bits = bailout.map_or(bits, |bad| self.sel64(bad, self.k64(!0), bits));
            let live = self.sel64(valid, bits, self.k64(0));
            Pair(live, self.sel64(self.is_pad(block), live, self.k64(0)))
        };
        let Pair(a, x) = succ_in(s0);
        let Pair(b, y) = succ_in(s1);
        Pair(self.either(a, b), self.either(x, y))
    }
    fn relax_mir(&self) {
        let [start, end, s0, s1, entry] = self.block_row();
        let Pair(out, unwind) = self.successor_live(s0, s1, None);
        let Pair(uses, kill) = self.read_pair(LIVE, self.shl(self.i, 1));
        let pass = self.read_pair(OLD, self.live_row(self.i)).1;
        let normal = self.either(uses, self.both(out, self.flip(kill)));
        let live_in = self.either(normal, self.both(unwind, pass));
        self.write_pair(LIVE, self.plus(self.shl(self.i, 1), 1), Pair(live_in, out));
        self.write_pair(NEW, self.live_row(self.i), Pair(live_in, pass));
        let reached = self.join_mir(entry);
        self.when(reached, || self.forward_mir(start, end, false));
        // Include the live-in row. live-out alone need not iterate: no
        // neighbour consumes it, and the final stable step recomputes it.
        let [_, diff] = self.repeat(
            [self.c(0), self.c(0)],
            |[r, _]| self.not(self.lt(self.base, r)),
            |[r, diff]| {
                let idx = self.mir_state(self.i, r);
                let Pair(a, b) = self.read_pair(OLD, idx);
                let Pair(c, d) = self.read_pair(NEW, idx);
                let different = self.not(self.and(self.eq(a, c), self.eq(b, d)));
                [self.plus(r, 1), self.bits(diff, self.flag(different))]
            },
        );
        self.when(self.is(diff, 1), || {
            let parity = self.mask(self.row, 1);
            let mut b = self.b.borrow_mut();
            let ptr = b.emit_u32_psb_ptr(&self.psb, self.ptr[STATUS], parity);
            b.atomic_umax(ptr, self.row);
        });
    }

    /// Compute the post-definition value and (if applicable) identity source.
    fn infer_mir(&self, j: Id, tag: Id, x: Id, y: Id) -> (Pair, Id) {
        let op = self.mask(tag, 255);
        let ty = self.mask(self.shr(tag, 8), 255);
        let get = |r| {
            self.read_pair(
                NEW,
                self.mir_state(self.i, self.min(r, self.minus(self.base, 1))),
            )
        };
        let Pair(az, ao) = get(x);
        let Pair(bz, bo) = get(y);
        let mask = self.mir_mask(ty);
        let z = self.k64(0);
        let unknown = Pair(z, z);
        let same = self.eq(x, y);
        let mut bits = self.select_pair(self.is(op, 6), Pair(az, ao), unknown);
        bits = self.select_pair(
            self.is(op, 17),
            Pair(self.either(az, bz), self.both(ao, bo)),
            bits,
        );
        bits = self.select_pair(
            self.is(op, 18),
            Pair(self.both(az, bz), self.either(ao, bo)),
            bits,
        );
        let fixed = self.both(self.either(az, ao), self.either(bz, bo));
        let xor = self.q(OP_XOR, ao, bo);
        let partial = |v, m| Pair(self.both(self.flip(v), m), self.both(v, m));
        bits = self.select_pair(
            self.is(op, 19),
            self.select_pair(same, Pair(self.k64(!0), z), partial(xor, fixed)),
            bits,
        );
        // Carries are monotone in every lower bit. A bit whose inputs
        // are fixed and whose extremal sums agree is fixed as well.
        let minsum = self.add64(ao, bo);
        let maxsum = self.add64(self.flip(az), self.flip(bz));
        let stable = self.both(fixed, self.flip(self.q(OP_XOR, minsum, maxsum)));
        bits = self.select_pair(self.is(op, 10), partial(minsum, stable), bits);
        let limit = self.sel64(self.eq(mask, self.k64(!0)), self.k64(64), self.k64(32));
        let count_ok = self.and(self.eq(bz, self.flip(bo)), self.lt(bo, limit));
        let count = self.mask(self.low(bo), 63);
        let left = |v| self.q(OP_SHIFT_LEFT_LOGICAL, v, count);
        let right = |v| self.q(OP_SHIFT_RIGHT_LOGICAL, v, count);
        let shl = Pair(self.flip(left(self.flip(az))), left(ao));
        let shr = Pair(
            self.flip(right(self.both(mask, self.flip(az)))),
            right(self.both(mask, ao)),
        );
        bits = self.select_pair(self.and(self.is(op, 20), count_ok), shl, bits);
        bits = self.select_pair(self.and(self.is(op, 22), count_ok), shr, bits);
        let arithmetic = self.one_of(op, &[6, 10, 17, 18, 19, 20, 22]);
        let trunc = Pair(
            self.either(bits.0, self.flip(mask)),
            self.both(bits.1, mask),
        );
        let integer = self.is_integer(ty);
        let result = self.select_pair(self.and(arithmetic, integer), trunc, unknown);
        let value = self.select_pair(self.is(op, 1), self.read_pair(KNOWN, j), result);
        let all = |val| self.eq(self.both(val, mask), mask);
        let identity = |zeros, ones| {
            self.or(
                self.and(self.is(op, 17), all(ones)),
                self.and(self.one_of(op, &[10, 18, 19]), all(zeros)),
            )
        };
        let lhs = self.any(&[
            identity(bz, bo),
            self.and(same, self.one_of(op, &[17, 18])),
            self.and(self.one_of(op, &[20, 22]), self.eq(bz, self.k64(!0))),
        ]);
        // Both host emitters can omit same-register moves. Preserve actual
        // 32-bit ALU writes (in particular the host normalization OR w,w).
        let wide = self.and(integer, self.eq(mask, self.k64(!0)));
        let rhs = self.sel(self.and(wide, identity(az, ao)), y, self.c(MIR_NONE));
        (value, self.sel(self.and(wide, lhs), x, rhs))
    }
    fn forward_mir(&self, start: Id, end: Id, rewrite: bool) {
        self.repeat(
            [start],
            |[j]| self.lt(j, end),
            |[j]| {
                let [tag, dst, x, y] = self.read4(INST, j);
                let has_dst = self.not(self.is(dst, MIR_NONE));
                let (value, identity) = self.infer_mir(j, tag, x, y);
                self.when(has_dst, || {
                    self.write_pair(NEW, self.mir_state(self.i, dst), value)
                });
                if rewrite {
                    let val = self.select_pair(has_dst, value, Pair(self.k64(0), self.k64(0)));
                    self.write_pair(KNOWN, j, val);
                    let constant = self.eq(val.0, self.flip(val.1));
                    let copy = self.and(has_dst, self.not(self.is(identity, MIR_NONE)));
                    let base = self.mask(tag, 0xff00);
                    // Only the literal payload sign-extends. The register
                    // state and KNOWN column retain the zeroed upper word.
                    let lo = self.low(val.1);
                    let signed_word = self.one_of(self.shr(base, 8), &[1, 2, 8]);
                    let sign = self.sub(self.c(0), self.shr(lo, 31));
                    let hi = self.sel(signed_word, sign, self.high(val.1));
                    let out =
                        |original, mov, imm| self.sel(constant, imm, self.sel(copy, mov, original));
                    self.write4(
                        FOLDED,
                        j,
                        [
                            out(tag, self.plus(base, 6), self.plus(base, 1)),
                            dst,
                            out(x, identity, lo),
                            out(y, self.c(0), hi),
                        ],
                    );
                }
                [self.plus(j, 1)]
            },
        );
    }
    fn rewrite_mir(&self) {
        let [start, end, s0, s1, entry] = self.block_row();
        let stable = self.not(self.eq(self.load(STATUS, self.mask(self.row, 1)), self.row));
        let reached = self.join_mir(entry);
        let apply = self.and(stable, reached);
        self.when(apply, || self.forward_mir(start, end, true));
        self.when(self.not(apply), || {
            self.repeat(
                [start],
                |[j]| self.lt(j, end),
                |[j]| {
                    self.write4(FOLDED, j, self.read4(INST, j));
                    self.write4(KNOWN, j, [self.c(0); 4]);
                    [self.plus(j, 1)]
                },
            );
        });
        let row = self.shl(self.i, 1);
        let Pair(uses, kill) = self.read_pair(LIVE, row);
        let p = self.plus(row, 1);
        let Pair(out, unwind) = self.successor_live(s0, s1, Some(self.not(stable)));
        // Never publish speculative folds or deletions on budget exhaustion.
        self.when(self.not(stable), || {
            let pass = self.read_pair(OLD, self.live_row(self.i)).1;
            let normal = self.either(uses, self.flip(kill));
            self.write_pair(
                LIVE,
                p,
                Pair(self.either(normal, self.both(unwind, pass)), self.k64(!0)),
            )
        });
        self.repeat(
            [end, self.low(out), self.high(out)],
            |[j, ..]| self.lt(start, j),
            |[j, lo, hi]| {
                let j = self.minus(j, 1);
                let after = self.pair(lo, hi);
                let Pair(uses, kill) = self.read_pair(TRANSFER, j);
                let tag = self.load(INST, self.shl(j, 2));
                let op = self.mask(tag, 255);
                let ty = self.mask(self.shr(tag, 8), 255);
                let keep = self.any(&[
                    self.one_of(op, &[4, 38, 51, 100, 101]),
                    self.range(op, 53, 56),
                    self.range(op, 70, 73),
                    self.range(op, 80, 82),
                    self.and(self.is(op, 50), self.not(self.is(self.shr(tag, 16), 0))),
                    self.and(self.range(op, 13, 16), self.not(self.one_of(ty, &[5, 11]))),
                ]);
                let unused = self.and(
                    self.not(self.eq(kill, self.k64(0))),
                    self.eq(self.both(kill, after), self.k64(0)),
                );
                self.store(
                    DEAD,
                    j,
                    self.flag(self.and(stable, self.and(unused, self.not(keep)))),
                );
                let pad_uses = self.sel64(self.range(op, 71, 72), unwind, self.k64(0));
                let before = self.either(
                    self.either(uses, pad_uses),
                    self.both(after, self.flip(kill)),
                );
                [j, self.low(before), self.high(before)]
            },
        );
    }
}

//! Binary SPIR-V 1.6 ELF64 wave. All link shaders use the Vulkan memory model.
//! Atomics are QueueFamily-scoped and relaxed: the only cross-lane data read
//! during insertion are immutable descriptors, name bytes and hashes from a
//! previous dispatch. Dispatch boundaries supply availability and visibility.
use crate::engine::link::{
    AARCH64_RELOCS, EM_AARCH64, LINK_NONE, LinkError, LinkRank, LinkRow, WIDE_RELOCS, X86_64_RELOCS,
};
use crate::spirv_emit::*;
use crate::spirv_shader::{Id, Shader};
use std::cell::RefCell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum LinkStage {
    Prepare,
    HashSymbols,
    InternNames,
    ResolveSemilattice,
    LayoutInputs,
    LayoutSections,
    FinalizeSymbols,
    ScatterSections,
    ApplyRelocs,
}
impl LinkStage {
    pub const ALL: [Self; 9] = [
        Self::Prepare,
        Self::HashSymbols,
        Self::InternNames,
        Self::ResolveSemilattice,
        Self::LayoutInputs,
        Self::LayoutSections,
        Self::FinalizeSymbols,
        Self::ScatterSections,
        Self::ApplyRelocs,
    ];
}

// Push.addr: five immutable inputs, four outputs, two VRAM workspaces, base VMA.
// n: current thread count, base: slot mask, mode: machine, row: image extent
// (scatter rebinds row to log2(threads per section)).
pub(crate) const SYM: usize = 0;
pub(crate) const STR: usize = 1;
pub(crate) const SEC: usize = 2;
pub(crate) const DATA: usize = 3;
pub(crate) const REL: usize = 4;
pub(crate) const RES: usize = 5;
pub(crate) const LAYOUT: usize = 6;
pub(crate) const IMAGE: usize = 7;
pub(crate) const STATUS: usize = 8;
pub(crate) const SLOTS: usize = 9;
pub(crate) const JOINS: usize = 10;
pub(crate) const VMA: usize = 11;

const SCOPE_QUEUE_FAMILY: u32 = 5;
const OP_XOR: u16 = 198;
const OP_ATOMIC_LOAD: u16 = 227;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_UMIN: u16 = 237;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;

pub fn emit_link_spirv(stage: LinkStage) -> Vec<u32> {
    let mut b = SpirvBuilder::vulkan_atomics();
    let iface = b.declare_compute_interface("LinkPush", "link", 12, 6);
    let psb = b.setup_psb_u32_layout();
    let p = b.begin_compute_main(&iface);
    let (valid, i) = b.emit_2d_bounds_check(p.flat_wgid, p.lid, p.pc_u32[0]);
    let s = Shader {
        b: RefCell::new(b),
        psb,
        vars: RefCell::new(p.interface_vars),
        ptr: p.pc_u64.try_into().unwrap(),
        word_bias: [None; 12],
        n: p.pc_u32[0],
        base: p.pc_u32[1],
        mode: p.pc_u32[2],
        row: p.pc_u32[3],
        group: p.flat_wgid,
        lane: p.lid,
        i,
        valid,
    };
    use LinkStage::*;
    s.when(valid, || match stage {
        Prepare => s.prepare_link(),
        HashSymbols => s.hash_symbol(),
        InternNames => s.intern_name(),
        ResolveSemilattice => s.resolve_symbol(),
        LayoutInputs => s.layout_input(),
        LayoutSections => s.layout_section(),
        FinalizeSymbols => s.finalize_symbol(),
        ScatterSections => s.when(s.is(s.load(STATUS, s.c(3)), 0), || s.scatter_section()),
        ApplyRelocs => {
            // Overlap detection can also set this word during this dispatch.
            let bad = s.atomic32(STATUS, s.c(3), OP_ATOMIC_LOAD, &[]);
            s.when(s.is(bad, 0), || s.apply_reloc());
        }
    });
    s.op(OP_RETURN, &[]);
    s.op(OP_FUNCTION_END, &[]);
    s.b.into_inner().finish(p.fn_main, &s.vars.into_inner())
}

impl Shader {
    fn wide(&self, x: Id) -> Id {
        self.b.borrow_mut().to64(x)
    }
    fn low(&self, x: Id) -> Id {
        self.b.borrow_mut().to32(x)
    }
    fn high(&self, x: Id) -> Id {
        self.low(self.q(OP_SHIFT_RIGHT_LOGICAL, x, self.c(32)))
    }
    fn q(&self, op: u16, x: Id, y: Id) -> Id {
        self.b.borrow_mut().q(op, x, y)
    }
    fn k64(&self, x: u64) -> Id {
        self.b.borrow_mut().k64(x)
    }
    fn add64(&self, x: Id, y: Id) -> Id {
        self.q(OP_IADD, x, y)
    }
    fn sub64(&self, x: Id, y: Id) -> Id {
        self.q(OP_ISUB, x, y)
    }
    fn sel64(&self, c: Id, x: Id, y: Id) -> Id {
        self.b.borrow_mut().sel64(c, x, y)
    }
    fn pair(&self, lo: Id, hi: Id) -> Id {
        self.q(
            OP_BITWISE_OR,
            self.wide(lo),
            self.q(OP_SHIFT_LEFT_LOGICAL, self.wide(hi), self.c(32)),
        )
    }
    fn load64(&self, slot: usize, word: Id) -> Id {
        self.pair(self.load(slot, word), self.load(slot, self.plus(word, 1)))
    }
    fn band(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().u(OP_BITWISE_AND, x, y)
    }
    fn xor(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().u(OP_XOR, x, y)
    }
    fn inv(&self, x: Id) -> Id {
        self.xor(x, self.c(!0))
    }
    fn shl_by(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().u(OP_SHIFT_LEFT_LOGICAL, x, y)
    }
    fn atomic32(&self, slot: usize, word: Id, op: u16, tail: &[Id]) -> Id {
        let mut b = self.b.borrow_mut();
        let ptr = b.emit_u32_psb_ptr(&self.psb, self.ptr[slot], word);
        let ty = b.ty_u32;
        let mut args = vec![ptr, b.k(SCOPE_QUEUE_FAMILY), b.k(SEM_RELAXED)];
        args.extend_from_slice(tail);
        b.emit_res(op, ty, &args)
    }
    fn atomic64(&self, slot: usize, word: Id, op: u16, value: Id) -> Id {
        // Every target is an even word within a 16-byte aligned column.
        let addr = self.add64(
            self.ptr[slot],
            self.q(OP_SHIFT_LEFT_LOGICAL, self.wide(word), self.c(2)),
        );
        let mut b = self.b.borrow_mut();
        let ty = b.ty_u64;
        let pty = b.type_pointer(SC_PHYSICAL_STORAGE_BUFFER, ty);
        let ptr = b.emit_res(OP_CONVERT_U_TO_PTR, pty, &[addr]);
        let args = [ptr, b.k(SCOPE_QUEUE_FAMILY), b.k(SEM_RELAXED), value];
        b.emit_res(op, ty, &args)
    }
    fn diagnostic(&self, row: LinkRow, error: LinkError) {
        self.atomic64(
            STATUS,
            self.c(0),
            OP_ATOMIC_UMIN,
            self.pair(self.c(((error as u32) << 1) | row as u32), self.i),
        );
    }
    fn prepare_link(&self) {
        let i = self.i;
        self.when(self.is(i, 0), || {
            self.write4(STATUS, i, [self.c(!0), self.c(!0), i, i])
        });
        self.when(self.not(self.lt(self.base, i)), || {
            self.store(SLOTS, i, self.c(LINK_NONE))
        });
        self.when(self.lt(self.shl(i, 2), self.row), || {
            self.store(IMAGE, i, self.c(0))
        });
        // One occupancy bit per byte, after the open-addressed slot array.
        self.when(
            self.lt(
                i,
                self.add(
                    self.shr(self.row, 5),
                    self.flag(self.not(self.is(self.mask(self.row, 31), 0))),
                ),
            ),
            || {
                self.store(SLOTS, self.add(self.plus(self.base, 1), i), self.c(0));
            },
        );
    }
    fn name_byte(&self, pos: Id) -> Id {
        self.b
            .borrow_mut()
            .emit_raw_byte_load(&self.psb, self.ptr[STR], pos)
    }
    fn sym_ptr(&self, i: Id) -> Id {
        self.mul(i, self.c(10))
    }
    fn res_ptr(&self, i: Id) -> Id {
        self.mul(i, self.c(12))
    }
    fn hash_symbol(&self) {
        let sym = self.sym_ptr(self.i);
        let start = self.load(SYM, sym);
        let len = self.load(SYM, self.plus(sym, 1));
        let [_, gnu, secondary] = self.repeat(
            [self.c(0), self.c(5381), self.c(5381)],
            |[j, ..]| self.lt(j, len),
            |[j, h, g]| {
                let b = self.name_byte(self.add(start, j));
                [
                    self.plus(j, 1),
                    self.add(self.mul(h, self.c(33)), b),
                    self.xor(self.mul(g, self.c(33)), b),
                ]
            },
        );
        let out = self.res_ptr(self.i);
        self.store(RES, out, gnu);
        self.store(RES, self.plus(out, 1), secondary);
        // One reduction cell per possible claiming symbol, not per slot.
        let j = self.shl(self.i, 1);
        self.write4(JOINS, j, [self.c(!0); 4]);
        self.write4(JOINS, self.plus(j, 1), [self.c(0); 4]);
    }
    fn intern_name(&self) {
        let res = self.res_ptr(self.i);
        let h = self.load(RES, res);
        let g = self.load(RES, self.plus(res, 1));
        let start = self.load(SYM, self.sym_ptr(self.i));
        let len = self.load(SYM, self.plus(self.sym_ptr(self.i), 1));
        let seed = self.xor(self.mul(h, self.c(0x9e37_79b9)), self.shr(g, 16));
        let empty = self.c(LINK_NONE);
        // Occupancy <= 1/2; claims never move or spin-wait for publication.
        // Equal names walk the same sequence. Even *both* hashes and the
        // length matching only permits comparison; it never implies equality.
        let [_, owner] = self.repeat(
            [seed, empty],
            |[_, o]| self.eq(o, empty),
            |[probe, _]| {
                let slot = self.band(probe, self.base);
                let old = self.atomic32(
                    SLOTS,
                    slot,
                    OP_ATOMIC_COMPARE_EXCHANGE,
                    &[self.c(SEM_RELAXED), self.i, empty],
                );
                let claimed = self.eq(old, empty);
                let other = self.sel(claimed, self.i, old);
                let r = self.res_ptr(other);
                let s = self.sym_ptr(other);
                let hit = self.and(
                    self.eq(len, self.load(SYM, self.plus(s, 1))),
                    self.and(
                        self.eq(h, self.load(RES, r)),
                        self.eq(g, self.load(RES, self.plus(r, 1))),
                    ),
                );
                let [result] = self.choose(
                    self.and(self.not(claimed), hit),
                    [self.sel(claimed, self.i, empty)],
                    || {
                        let begin = self.load(SYM, s);
                        let [_, same] = self.repeat(
                            [self.c(0), self.c(1)],
                            |[j, ok]| self.and(self.lt(j, len), self.is(ok, 1)),
                            |[j, _]| {
                                [
                                    self.plus(j, 1),
                                    self.flag(self.eq(
                                        self.name_byte(self.add(start, j)),
                                        self.name_byte(self.add(begin, j)),
                                    )),
                                ]
                            },
                        );
                        [self.sel(self.is(same, 1), other, empty)]
                    },
                );
                [self.plus(probe, 1), result]
            },
        );
        self.store(RES, self.plus(res, 3), owner);
    }
    fn join_ptr(&self) -> Id {
        self.shl(self.load(RES, self.plus(self.res_ptr(self.i), 3)), 3)
    }
    fn resolve_symbol(&self) {
        let join = self.join_ptr();
        let sym = self.sym_ptr(self.i);
        let obj = self.load(SYM, self.plus(sym, 2));
        let rank = self.load(SYM, self.plus(sym, 3));
        // Unsigned lexicographic min: inverted rank:4 | object:32 | index:28.
        let hi = self.bits(
            self.shl(self.sub(self.c(LinkRank::StrongDef as u32), rank), 28),
            self.shr(obj, 4),
        );
        let key = self.pair(self.bits(self.shl(obj, 28), self.i), hi);
        let prev = self.atomic64(JOINS, join, OP_ATOMIC_UMIN, key);
        // In atomic modification order every strong key except the final
        // minimum loses once (either immediately or by displacement). Their
        // minimum is exactly the second distinct (obj_id, symbol index).
        self.when(
            self.and(
                self.is(rank, LinkRank::StrongDef as u32),
                self.is(self.shr(self.high(prev), 28), 0),
            ),
            || {
                let loser = self.sel64(self.lt(prev, key), key, prev);
                self.atomic64(JOINS, self.plus(join, 2), OP_ATOMIC_UMIN, loser);
            },
        );
        self.when(self.is(rank, LinkRank::CommonDef as u32), || {
            self.atomic64(
                JOINS,
                self.plus(join, 4),
                OP_ATOMIC_UMAX,
                self.load64(SYM, self.plus(sym, 8)),
            );
            self.atomic32(
                JOINS,
                self.plus(join, 6),
                OP_ATOMIC_UMAX,
                &[self.load(SYM, self.plus(sym, 5))],
            );
        });
    }
    fn finalize_symbol(&self) {
        use LinkRank::*;
        let j = self.join_ptr();
        let first = self.mask(self.load(JOINS, j), 0x0fff_ffff);
        let second = self.load(JOINS, self.plus(j, 2));
        let dup = self.not(self.is(self.load(JOINS, self.plus(j, 3)), !0));
        let min2 = self.mask(second, 0x0fff_ffff);
        let [min2_obj] = self.choose(dup, [self.c(LINK_NONE)], || {
            [self.load(SYM, self.plus(self.sym_ptr(min2), 2))]
        });
        let w = self.sym_ptr(first);
        let field = |k| self.load(SYM, self.plus(w, k));
        let rank = self.sel(dup, self.c(DuplicateError as u32), field(3));
        let common = self.is(rank, CommonDef as u32);
        let align = self.sel(common, self.load(JOINS, self.plus(j, 6)), field(5));
        let size = self.sel64(
            common,
            self.load64(JOINS, self.plus(j, 4)),
            self.load64(SYM, self.plus(w, 8)),
        );
        let section = field(4);
        let [lo, hi] = self.choose(
            self.not(self.is(section, LINK_NONE)),
            [self.c(0); 2],
            || {
                let [_, _, lo, hi] = self.read4(LAYOUT, section);
                [lo, hi]
            },
        );
        let value = self.sel64(
            self.lt(rank, self.c(SharedDef as u32)),
            self.k64(0),
            self.add64(self.pair(lo, hi), self.load64(SYM, self.plus(w, 6))),
        );
        let own = self.load(SYM, self.plus(self.sym_ptr(self.i), 3));
        self.when(self.and(dup, self.is(own, StrongDef as u32)), || {
            self.diagnostic(LinkRow::Symbol, LinkError::DuplicateStrong)
        });
        self.when(
            self.and(self.is(rank, Undefined as u32), self.eq(rank, own)),
            || self.diagnostic(LinkRow::Symbol, LinkError::UnresolvedSymbol),
        );
        let r = self.res_ptr(self.i);
        self.store(RES, self.plus(r, 2), rank);
        self.store(RES, self.plus(r, 3), first);
        let out = self.mul(self.i, self.c(3));
        self.write4(
            RES,
            self.plus(out, 1),
            [
                field(2),
                self.sel(dup, min2, self.c(LINK_NONE)),
                min2_obj,
                align,
            ],
        );
        self.write4(
            RES,
            self.plus(out, 2),
            [
                self.low(size),
                self.high(size),
                self.low(value),
                self.high(value),
            ],
        );
    }
    fn layout_input(&self) {
        let [_, size, align, live] = self.read4(SEC, self.i);
        let dead = self.is(live, 0);
        self.write4(
            LAYOUT,
            self.i,
            [
                self.c(0),
                self.sel(dead, self.c(1), align),
                self.sel(dead, self.c(0), size),
                self.c(0),
            ],
        );
    }
    fn round_up(&self, x: Id, align: Id) -> Id {
        let mask = self.wide(self.minus(align, 1));
        self.q(
            OP_BITWISE_AND,
            self.add64(x, mask),
            self.q(OP_XOR, mask, self.k64(!0)),
        )
    }
    fn layout_section(&self) {
        // Exclusive prefix f(x)=align_up(x+pre,align)+post. Discarding
        // multiples of 2^31 from x preserves every supported alignment and
        // keeps even out-of-capacity intermediate sums within 64 bits.
        let [pre, a, lo, hi] = self.read4(LAYOUT, self.i);
        let [_, size, align, live] = self.read4(SEC, self.i);
        let dead = self.is(live, 0);
        let base = self.ptr[VMA];
        let x = self.q(OP_BITWISE_AND, base, self.k64(0x7fff_ffff));
        let cursor = self.add64(
            self.round_up(self.add64(x, self.wide(pre)), a),
            self.pair(lo, hi),
        );
        let off = self.sub64(self.round_up(cursor, self.sel(dead, self.c(1), align)), x);
        let end = self.add64(off, self.wide(self.sel(dead, self.c(0), size)));
        self.when(self.lt(self.wide(self.row), end), || {
            self.atomic32(STATUS, self.c(3), OP_ATOMIC_UMAX, &[self.c(1)]);
        });
        self.when(self.eq(self.plus(self.i, 1), self.n), || {
            self.store(STATUS, self.c(2), self.low(end))
        });
        let vma = self.add64(base, off);
        self.write4(
            LAYOUT,
            self.i,
            [self.low(off), self.high(off), self.low(vma), self.high(vma)],
        );
    }
    /// Split a *32-bit* fragment across at most two aligned words. No shift
    /// by the bit width, no read past the last word and no load/modify/store.
    /// Scatter ORs into zero; RELA clears just the field's zero bits and sets
    /// its one bits. Thus even relaxed AND / OR need no relative ordering.
    /// The masks of disjoint patches commute even for back-to-back rel32s.
    fn fragment(&self, off: Id, value: Id, mask: Id, replace: bool) {
        let word = self.shr(off, 2);
        let shift = self.shl(self.mask(off, 3), 3);
        let expand = |x| self.q(OP_SHIFT_LEFT_LOGICAL, self.wide(x), shift);
        let bits = expand(self.band(value, mask));
        let lanes = expand(mask);
        let emit = |idx, b, m| {
            if replace {
                self.atomic32(IMAGE, idx, OP_ATOMIC_AND, &[self.bits(self.inv(m), b)]);
            }
            self.atomic32(IMAGE, idx, OP_ATOMIC_OR, &[b]);
        };
        emit(word, self.low(bits), self.low(lanes));
        let high = self.high(lanes);
        self.when(self.not(self.is(high, 0)), || {
            emit(self.plus(word, 1), self.high(bits), high)
        });
    }
    fn scatter_section(&self) {
        // Adaptive 2^row lanes per section, striding over 4-byte fragments.
        // An aligned, full word is exclusively owned and needs no atomics.
        let section = self.shr_by(self.i, self.row);
        let stride = self.shl_by(self.c(1), self.row);
        let lane = self.band(self.i, self.minus(stride, 1));
        let [src, size, _, live] = self.read4(SEC, section);
        self.when(
            self.not(self.or(self.is(live, 0), self.is(src, LINK_NONE))),
            || {
                let dst = self.load(LAYOUT, self.shl(section, 2));
                let src_lane = self.mask(src, 3);
                let shift = self.shl(src_lane, 3);
                let count = self.add(
                    self.shr(size, 2),
                    self.flag(self.not(self.is(self.mask(size, 3), 0))),
                );
                self.repeat(
                    [lane],
                    |[j]| self.lt(j, count),
                    |[j]| {
                        let pos = self.shl(j, 2);
                        let n = self.min(self.c(4), self.sub(size, pos));
                        let idx = self.add(self.shr(src, 2), j);
                        let lo = self.load(DATA, idx);
                        let [hi] = self.choose(
                            self.lt(self.c(4), self.add(src_lane, n)),
                            [self.c(0)],
                            || [self.load(DATA, self.plus(idx, 1))],
                        );
                        let word =
                            self.low(self.q(OP_SHIFT_RIGHT_LOGICAL, self.pair(lo, hi), shift));
                        let out = self.add(dst, pos);
                        let full = self.and(self.is(self.mask(dst, 3), 0), self.is(n, 4));
                        self.when(full, || self.store(IMAGE, self.shr(out, 2), word));
                        self.when(self.not(full), || {
                            let mask = self.low(self.sub64(
                                self.q(OP_SHIFT_LEFT_LOGICAL, self.k64(1), self.shl(n, 3)),
                                self.k64(1),
                            ));
                            self.fragment(out, word, mask, false);
                        });
                        [self.add(j, stride)]
                    },
                );
            },
        );
    }
    /// Claim one bit per byte, rejecting overlapping RELAs without a host sort.
    /// This bitmap is independent of the actual bit fields (some are sparse).
    fn claim_reloc(&self, off: Id, wide: Id) {
        let idx = self.add(self.plus(self.base, 1), self.shr(off, 5));
        let mask = self.q(
            OP_SHIFT_LEFT_LOGICAL,
            self.wide(self.sel(wide, self.c(255), self.c(15))),
            self.mask(off, 31),
        );
        let claim = |word, lanes| {
            let prev = self.atomic32(SLOTS, word, OP_ATOMIC_OR, &[lanes]);
            self.when(self.not(self.is(self.band(prev, lanes), 0)), || {
                self.atomic32(STATUS, self.c(3), OP_ATOMIC_UMAX, &[self.c(2)]);
            });
        };
        claim(idx, self.low(mask));
        self.when(self.not(self.is(self.high(mask), 0)), || {
            claim(self.plus(idx, 1), self.high(mask))
        });
    }
    fn apply_reloc(&self) {
        let r = self.shl(self.i, 1);
        let [section, delta, sym, kind] = self.read4(REL, r);
        let arm = self.is(self.mode, EM_AARCH64 as u32);
        let none = self.or(self.is(kind, 0), self.and(arm, self.is(kind, 256)));
        self.when(self.not(none), || {
            let live = self.load(SEC, self.plus(self.shl(section, 2), 3));
            self.when(self.not(self.is(live, 0)), || {
                let supported = self.or(
                    self.and(arm, self.one_of(kind, AARCH64_RELOCS)),
                    self.and(self.not(arm), self.one_of(kind, X86_64_RELOCS)),
                );
                self.when(self.not(supported), || {
                    self.diagnostic(LinkRow::Relocation, LinkError::UnsupportedReloc)
                });
                self.when(supported, || {
                    let wide = self.one_of(kind, WIDE_RELOCS);
                    let off = self.add(self.load(LAYOUT, self.shl(section, 2)), delta);
                    self.claim_reloc(off, wide);
                    let resolved = self.res_ptr(sym);
                    let rank = self.load(RES, self.plus(resolved, 2));
                    let missing = self.one_of(
                        rank,
                        &[
                            LinkRank::Bottom as u16,
                            LinkRank::Undefined as u16,
                            LinkRank::LazyArchiveMember as u16,
                        ],
                    );
                    self.when(missing, || {
                        self.diagnostic(LinkRow::Relocation, LinkError::UnresolvedSymbol)
                    });
                    self.when(
                        self.not(self.or(missing, self.is(rank, LinkRank::DuplicateError as u32))),
                        || {
                            let [a, b, c, d] = self.read4(REL, self.plus(r, 1));
                            let s = self.load64(RES, self.plus(resolved, 10));
                            let got = self.pair(c, d);
                            let target = self.sel64(self.one_of(kind, &[9, 41, 42]), got, s);
                            // AArch64 ADR_GOT_PAGE / LD64_GOT_LO12_NC use
                            // the address of the slot selected for S + A.
                            let value = self.sel64(
                                self.one_of(kind, &[311, 312]),
                                got,
                                self.add64(target, self.pair(a, b)),
                            );
                            self.reloc_bits(
                                kind,
                                off,
                                value,
                                wide,
                                self.is(rank, LinkRank::WeakUndefined as u32),
                            );
                        },
                    );
                });
            });
        });
    }
    fn reloc_bits(&self, k: Id, off: Id, target: Id, wide: Id, weak: Id) {
        let p = self.add64(self.ptr[VMA], self.wide(off));
        // AArch64 static undefined weak: PREL is relative to the place
        // itself, and a direct branch falls through (GNU ld NOP).
        let branch = self.one_of(k, &[282, 283]);
        let nop = self.and(branch, weak);
        let pc = self.sel64(
            nop,
            self.k64(0),
            self.sel64(
                self.and(weak, self.one_of(k, &[260, 261])),
                target,
                self.sub64(target, p),
            ),
        );
        let signed = |v, bits| {
            self.lt(
                self.add64(v, self.k64(1u64 << (bits - 1))),
                self.k64(1u64 << bits),
            )
        };
        let adrp = self.one_of(k, &[275, 311]);
        let lo12 = self.one_of(k, &[277, 278, 284, 285, 286, 299, 312]);
        let insn = self.any(&[branch, adrp, lo12]);
        let relative = self.one_of(k, &[2, 4, 9, 24, 41, 42, 260, 261]);
        let abs = self.low(target);
        let data = self.sel64(relative, pc, target);
        // Subtract byte addresses *before* shifting: the ELF64 difference
        // wraps at 64 bits, not at 52. Static weak ADRP uses Page(P) as S.
        let page = |v| self.q(OP_BITWISE_AND, v, self.k64(!4095));
        let page_delta = self.sub64(
            page(target),
            self.sel64(self.and(weak, self.is(k, 275)), self.k64(0), page(p)),
        );
        let imm = self.low(self.q(OP_SHIFT_RIGHT_LOGICAL, page_delta, self.c(12)));
        let page_bits = self.bits(
            self.shl(self.mask(imm, 3), 29),
            self.shl(self.mask(self.shr(imm, 2), 0x7ffff), 5),
        );
        let scale = self.sel(
            self.is(k, 299),
            self.c(4),
            self.sel(
                self.one_of(k, &[286, 312]),
                self.c(3),
                self.sel(self.is(k, 285), self.c(2), self.flag(self.is(k, 284))),
            ),
        );
        let lo_bits = self.shl(self.shr_by(self.mask(abs, 4095), scale), 10);
        let unaligned = self.any(&[
            self.and(insn, self.not(self.is(self.mask(self.low(p), 3), 0))),
            self.and(branch, self.not(self.is(self.mask(self.low(pc), 3), 0))),
            self.and(
                lo12,
                self.not(self.is(
                    self.band(abs, self.minus(self.shl_by(self.c(1), scale), 1)),
                    0,
                )),
            ),
        ]);
        let uint32 = self.is(self.high(target), 0);
        let overflow = self.any(&[
            self.and(branch, self.not(signed(pc, 28))),
            self.and(adrp, self.not(signed(page_delta, 21 + 12))),
            self.and(
                self.one_of(k, &[2, 4, 9, 11, 41, 42, 261]),
                self.not(signed(data, 32)),
            ),
            self.and(self.is(k, 10), self.not(uint32)),
            // AArch64 ABS32 accepts either a signed or unsigned 32-bit value.
            self.and(
                self.is(k, 258),
                self.not(self.or(uint32, signed(target, 32))),
            ),
        ]);
        self.when(unaligned, || {
            self.diagnostic(LinkRow::Relocation, LinkError::AlignmentFault)
        });
        self.when(self.and(self.not(unaligned), overflow), || {
            self.diagnostic(LinkRow::Relocation, LinkError::RelocOverflow)
        });
        self.when(self.not(self.or(unaligned, overflow)), || {
            let select = |b, a, l, d| self.sel(branch, b, self.sel(adrp, a, self.sel(lo12, l, d)));
            let mask = select(
                self.sel(nop, self.c(!0), self.c(0x03ff_ffff)),
                self.c(0x60ff_ffe0),
                self.c(0x003f_fc00),
                self.c(!0),
            );
            let value = select(
                self.sel(nop, self.c(0xd503_201f), self.shr(self.low(pc), 2)),
                page_bits,
                lo_bits,
                self.low(data),
            );
            self.fragment(off, value, mask, true);
            self.when(wide, || {
                self.fragment(self.plus(off, 4), self.high(data), self.c(!0), true)
            });
        });
    }
}

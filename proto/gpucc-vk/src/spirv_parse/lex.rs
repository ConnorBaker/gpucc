//! Lexical map + inclusive LexEndo16 scan -> byte marks -> tile ranks -> tokens.
//! State and punctuation lookaround are bounded to this TU, never the wave.
use super::*;
use crate::spirv_fused_tile::{lex_lut_load, setup_lex_lut};
use gpucc_algebra::{
    GpuToken, PolyHashEndo64,
    frontend::{KEYWORDS, PUNCTUATORS, keyword_kind},
    lex_state as q,
};

impl Shader {
    fn raw(&self, i: Id) -> Id {
        let j = self.sel(self.lt(i, self.n), i, self.c(0));
        let w = self.load(RAW, self.shr(j, 2));
        let v = self.mask(self.shr_by(w, self.shl(self.mask(j, 3), 3)), 255);
        self.sel(self.lt(i, self.n), v, self.c(0))
    }
    fn raw_is(&self, i: Id, b: u8) -> Id {
        self.is(self.raw(i), b as u32)
    }
    fn lut(&self) -> crate::spirv_fused_tile::LexLut {
        setup_lex_lut(&mut self.b.borrow_mut(), &mut self.vars.borrow_mut())
    }
    fn transition(&self, lut: &crate::spirv_fused_tile::LexLut, byte: Id) -> Id {
        lex_lut_load(&mut self.b.borrow_mut(), lut, byte)
    }
    pub(super) fn map(&self) {
        let lut = self.lut();
        let i = self.i;
        self.when(self.valid, || {
            let byte = self.raw(i);
            let endo = self.transition(&lut, byte);
            // After a closing quote the next identifier is a ud-suffix,
            // not the encoding prefix of a second literal.
            let prev = self.raw(self.minus(i, 1));
            let ud = self.and(
                self.one_of(prev, &[34, 39]),
                self.one_of(byte, &[76, 82, 85, 117]),
            );
            let mut builder = self.b.borrow_mut();
            let mask = builder.k64(!15);
            let one = builder.k64(1);
            let cleared = builder.q(OP_BITWISE_AND, endo, mask);
            let overridden = builder.q(OP_BITWISE_OR, cleared, one);
            let endo = builder.sel64(ud, overridden, endo);
            drop(builder);
            let mut b = self.b.borrow_mut();
            let ml = b.setup_monoid_layout(MonoidKind::LexEndo16, false);
            b.emit_psb_store(&ml, self.ptr[ENDO], i, &SpvVal(vec![endo]));
            drop(b);
            // Only a splice or a raw-string candidate needs the causal jump pass.
            let next = self.raw(self.plus(i, 1));
            let raw = self.and(self.is(byte, 82), self.is(next, 34));
            let splice = self.and(
                self.is(byte, 92),
                self.or(self.is(next, 10), self.is(next, 13)),
            );
            self.when(self.or(raw, splice), || {
                let j = self.c(2);
                let one = self.c(1);
                let mut b = self.b.borrow_mut();
                let ptr = b.emit_u32_psb_ptr(&self.psb, self.ptr[COUNTS], j);
                b.atomic_umax(ptr, one);
            });
        });
    }
    pub(super) fn states(&self) {
        let i = self.i;
        self.when(self.and(self.valid, self.is(self.count(2), 0)), || {
            let state = self.mask(self.load(ENDO, self.shl(i, 1)), 15);
            self.store(UNIT, i, self.bits(self.raw(i), self.shl(state, 8)));
            self.store(OFFSET, i, i);
            self.when(self.is(i, 0), || self.store(COUNTS, self.c(3), self.n));
        });
    }
    // Raw delimiters are compared on *physical* bytes, before line-splicing.
    fn raw_close(&self, quote: Id) -> Id {
        let start = self.plus(quote, 1);
        let [l] = self.repeat(
            [start],
            |[p]| {
                let b = self.raw(p);
                let invalid = self.or(self.one_of(b, &[0, 32, 40, 41, 92]), self.range(b, 9, 13));
                self.and(self.lt(p, self.plus(start, 16)), self.not(invalid))
            },
            |[p]| [self.plus(p, 1)],
        );
        let len = self.sub(l, start);
        let [close] = self.choose(self.raw_is(l, b'('), [self.c(NONE)], || {
            let [_, hit] = self.repeat(
                [self.plus(l, 1), self.c(NONE)],
                |[p, hit]| {
                    self.and(
                        self.is(hit, NONE),
                        self.lt(self.plus(self.add(p, len), 1), self.n),
                    )
                },
                |[p, hit]| {
                    let end = self.plus(self.add(p, len), 1);
                    let [hit] = self.choose(
                        self.and(self.raw_is(p, b')'), self.raw_is(end, b'"')),
                        [hit],
                        || {
                            let [j] = self.repeat(
                                [self.c(0)],
                                |[j]| {
                                    self.and(
                                        self.lt(j, len),
                                        self.eq(
                                            self.raw(self.add(start, j)),
                                            self.raw(self.plus(self.add(p, j), 1)),
                                        ),
                                    )
                                },
                                |[j]| [self.plus(j, 1)],
                            );
                            [self.sel(self.eq(j, len), end, hit)]
                        },
                    );
                    [self.plus(p, 1), hit]
                },
            );
            [hit]
        });
        close
    }
    /// Rare path, one GPU invocation per affected TU. No CPU candidate search
    /// or per-byte host work. Splice runs can be arbitrarily long.
    pub(super) fn repair(&self) {
        let lut = self.lut();
        self.when(
            self.and(self.is(self.i, 0), self.is(self.count(2), 1)),
            || {
                let z = self.c(0);
                let [_, len, _, _, _] = self.repeat(
                    [z, z, z, z, z],
                    |[p, ..]| self.lt(p, self.n),
                    |[p, out, state, close, prev]| {
                        let b = self.raw(p);
                        let candidate =
                            self.and(self.is(state, q::RAW_PREFIX_R.into()), self.is(b, 34));
                        let [new_close] =
                            self.choose(candidate, [self.c(NONE)], || [self.raw_close(p)]);
                        let close = self.sel(self.is(new_close, NONE), close, new_close);
                        let inside =
                            self.and(self.not(self.is(close, 0)), self.not(self.lt(close, p)));
                        let cr = self.raw_is(self.plus(p, 1), b'\r');
                        let lf = self.add(self.plus(p, 1), self.flag(cr));
                        let skip = self.and(
                            self.not(inside),
                            self.and(self.is(b, 92), self.raw_is(lf, b'\n')),
                        );
                        let e = self.transition(&lut, b);
                        let bits = self.shl(state, 2);
                        let shifted = self.b.borrow_mut().q(OP_SHIFT_RIGHT_LOGICAL, e, bits);
                        let next = self.b.borrow_mut().to32(shifted);
                        let next = self.mask(next, 15);
                        let ud = self.and(
                            self.is(state, 0),
                            self.and(self.one_of(prev, &[34, 39]), self.range(next, 1, 4)),
                        );
                        let normal = self.sel(ud, self.c(q::IDENT.into()), next);
                        let raw = self.sel(self.eq(p, close), z, self.c(q::STR.into()));
                        let next = self.sel(inside, raw, normal);
                        self.when(self.not(skip), || {
                            self.store(UNIT, out, self.bits(b, self.shl(next, 8)));
                            self.store(OFFSET, out, p);
                        });
                        [
                            self.plus(self.sel(skip, lf, p), 1),
                            self.add(out, self.flag(self.not(skip))),
                            self.sel(skip, state, next),
                            close,
                            self.sel(skip, prev, b),
                        ]
                    },
                );
                self.store(COUNTS, self.c(3), len);
            },
        );
    }
    fn unit(&self, i: Id, n: Id) -> Id {
        let ok = self.lt(i, n);
        self.sel(ok, self.load(UNIT, self.sel(ok, i, self.c(0))), self.c(0))
    }
    fn byte(&self, i: Id, n: Id) -> Id {
        self.mask(self.unit(i, n), 255)
    }
    fn state(&self, i: Id, n: Id) -> Id {
        self.shr(self.unit(i, n), 8)
    }
    fn packed(&self, i: Id, n: Id) -> Id {
        (0..4)
            .map(|j| self.shl(self.byte(self.plus(i, j), n), j * 8))
            .reduce(|x, y| self.bits(x, y))
            .unwrap()
    }
    fn punct(&self, i: Id, n: Id) -> Id {
        let word = self.packed(i, n);
        let byte = self.mask(word, 255);
        let mut result = self.plus(
            self.sel(self.is(byte, 0), self.c(k::UNKNOWN.into()), byte),
            1 << 16,
        );
        for &(op, kind) in PUNCTUATORS.iter().rev() {
            let mut bytes = [0; 4];
            bytes[..op.len()].copy_from_slice(op);
            let mask = u32::MAX >> ((4 - op.len()) * 8);
            let mut yes = self.is(self.mask(word, mask), u32::from_le_bytes(bytes));
            if op == b"<:" {
                // C++ [lex.pptoken] special case <::name
                let exception = self.and(
                    self.is(self.mask(self.shr(word, 16), 255), 58),
                    self.not(self.one_of(self.shr(word, 24), &[58, 62])),
                );
                yes = self.and(yes, self.not(exception));
            }
            result = self.sel(yes, self.c((op.len() as u32) << 16 | kind as u32), result);
        }
        result
    }
    /// Resolution of a byte into trivia (0), continuation (NONE), word kind,
    /// or punctuator candidate (width in high half). No preceding-tile carry.
    pub(super) fn mark(&self) {
        let i = self.i;
        let n = self.count(3);
        self.when(self.and(self.valid, self.lt(i, n)), || {
            let prev = self.minus(i, 1);
            let next = self.plus(i, 1);
            let a = self.state(prev, n);
            let b = self.state(i, n);
            let c = self.state(next, n);
            let x = self.byte(i, n);
            let y = self.byte(next, n);
            let digit_dot = self.and(self.is(x, 46), self.range(y, 48, 57));
            let after_dot = self.and(self.is(self.byte(prev, n), 46), self.range(x, 48, 57));
            // A dot already consumed by an ellipsis cannot also begin a
            // pp-number. Resolve only the rare ...digit overlap on demand.
            let [free_dot] = self.choose(self.or(digit_dot, after_dot), [self.c(0)], || {
                let dot = self.sel(digit_dot, i, prev);
                let [first] = self.repeat(
                    [dot],
                    |[p]| self.is(self.unit(self.minus(p, 1), n), 46),
                    |[p]| [self.minus(p, 1)],
                );
                let run = self.sub(dot, first);
                let three = self.c(3);
                let rem = self.b.borrow_mut().u(137, run, three); // OpUMod
                [self.flag(self.not(self.is(rem, 2)))]
            });
            let digit_dot = self.and(digit_dot, self.is(free_dot, 1));
            let after_dot = self.and(after_dot, self.is(free_dot, 1));
            let id = self.range(b, 1, 4);
            let num = self.range(b, 5, 7);
            let prefix = self.and(self.range(a, 2, 4), self.or(self.is(b, 12), self.is(b, 14)));
            let suffix = self.and(
                self.is(a, 0),
                self.and(self.one_of(self.byte(prev, n), &[34, 39]), id),
            );
            let high = self.lt(self.c(127), x);
            let high_prev = self.lt(self.c(127), self.byte(prev, n));
            let cont = self.any(&[
                self.range(a, 12, 15),
                prefix,
                suffix,
                self.and(self.or(id, high), self.or(self.range(a, 1, 4), high_prev)),
                self.and(
                    num,
                    self.or(self.range(a, 5, 7), self.or(after_dot, high_prev)),
                ),
            ]);
            let comment = self.any(&[
                self.range(a, 9, 11),
                self.range(b, 9, 11),
                self.and(self.is(b, 8), self.range(c, 9, 10)),
            ]);
            let space = self.or(self.is(x, 32), self.range(x, 9, 13));
            let trivia = self.or(comment, self.and(space, self.not(self.range(a, 12, 15))));
            let mut m = self.punct(i, n);
            m = self.sel(self.or(id, high), self.c(k::IDENT.into()), m);
            m = self.sel(self.or(num, digit_dot), self.c(k::NUMBER.into()), m);
            m = self.sel(self.is(b, 12), self.c(k::STRING.into()), m);
            m = self.sel(self.is(b, 14), self.c(k::CHARACTER.into()), m);
            m = self.sel(cont, self.c(NONE), m);
            self.store(MARK, i, self.sel(trivia, self.c(0), m));
        });
    }
    fn width(&self, i: Id, n: Id) -> Id {
        let ok = self.lt(i, n);
        let m = self.load(MARK, self.sel(ok, i, self.c(0)));
        self.sel(
            self.and(ok, self.not(self.is(m, NONE))),
            self.shr(m, 16),
            self.c(0),
        )
    }
    // Anchor on the previous non-overlapping candidate. This also handles runs
    // such as +++++ and ->* across any number of workgroups.
    fn live(&self, i: Id, n: Id) -> Id {
        let m = self.load(MARK, i);
        let visible = self.and(self.not(self.is(m, 0)), self.not(self.is(m, NONE)));
        let [ok] = self.choose(
            self.and(visible, self.lt(self.c(0), self.shr(m, 16))),
            [self.flag(visible)],
            || {
                let [start] = self.repeat(
                    [i],
                    |[p]| {
                        let mut prior = self.c(0);
                        for j in 1..=3 {
                            prior = self.bits(
                                prior,
                                self.flag(self.lt(self.c(j), self.width(self.minus(p, j), n))),
                            );
                        }
                        self.not(self.is(prior, 0))
                    },
                    |[p]| [self.minus(p, 1)],
                );
                let [p] = self.repeat(
                    [start],
                    |[p]| self.lt(p, i),
                    |[p]| {
                        let w = self.width(p, n);
                        [self.add(p, self.sel(self.is(w, 0), self.c(1), w))]
                    },
                );
                [self.flag(self.eq(p, i))]
            },
        );
        ok
    }
    /// A: shared-memory inclusive rank and one u32 total per tile. B scans
    /// those totals exclusively using the recursive WordAdd pipeline.
    pub(super) fn tile_count(&self) {
        let m = self.shared(256);
        let i = self.i;
        let first = self.is(self.mode, 0);
        let n = self.sel(first, self.count(3), self.count(0));
        let valid = self.and(self.valid, self.lt(i, n));
        let [live] = self.choose(valid, [self.c(0)], || {
            let [v] = self.choose(
                first,
                [self.flag(self.not(self.is(self.load(MARK, i), NONE)))],
                || [self.live(i, n)],
            );
            [v]
        });
        let mut rank = live;
        self.put(&m, self.lane, rank);
        self.sync();
        for j in 0..8 {
            let step = 1 << j;
            let skip = self.lt(self.lane, self.c(step));
            let left = self.get(&m, self.mask(self.minus(self.lane, step), 255));
            rank = self.sel(skip, rank, self.add(left, rank));
            self.sync();
            self.put(&m, self.lane, rank);
            self.sync();
        }
        self.when(valid, || {
            self.store(
                RANK,
                i,
                self.sel(self.is(live, 0), self.c(NONE), self.minus(rank, 1)),
            )
        });
        self.when(
            self.and(
                self.is(self.lane, 255),
                self.lt(self.group, self.shr(self.plus(self.n, 255), 8)),
            ),
            || {
                self.store(SPINE, self.group, rank);
                self.when(self.is(self.group, 0), || {
                    self.store(SPINE, self.shr(self.plus(self.n, 255), 8), self.c(0))
                });
            },
        );
    }
    pub(super) fn scatter_live(&self, second: bool, f: impl FnOnce(Id, Id, Id)) {
        let n = self.count(if second { 0 } else { 3 });
        let i = self.i;
        self.when(self.is(i, 0), || {
            let total = self.load(SPINE, self.shr(self.plus(self.n, 255), 8));
            self.store(COUNTS, self.c(second as u32), total);
            if second {
                self.store(
                    COUNTS,
                    self.c(COUNT_STRIDE as u32 + 4),
                    self.add(self.count(4), total),
                );
            }
        });
        self.when(self.and(self.valid, self.lt(i, n)), || {
            let rank = self.load(RANK, i);
            let pos = self.add(self.load(SPINE, self.group), rank);
            self.when(self.not(self.is(rank, NONE)), || {
                f(i, pos, n);
            });
        });
    }
    fn keyword(&self, i: Id, len: Id, n: Id) -> Id {
        let chunks: [Id; 5] = std::array::from_fn(|j| self.packed(self.plus(i, 4 * j as u32), n));
        let mut result = self.c(k::IDENT.into());
        for kw in KEYWORDS.split_ascii_whitespace() {
            let mut yes = self.is(len, kw.len() as u32);
            for (j, part) in kw.as_bytes().chunks(4).enumerate() {
                let mut bytes = [0u8; 4];
                bytes[..part.len()].copy_from_slice(part);
                yes = self.and(
                    yes,
                    self.is(
                        self.mask(chunks[j], u32::MAX >> ((4 - part.len()) * 8)),
                        u32::from_le_bytes(bytes),
                    ),
                );
            }
            result = self.sel(
                yes,
                self.c(keyword_kind(kw) as u32 | ((GpuToken::KEYWORD as u32) << 16)),
                result,
            );
        }
        result
    }
    pub(super) fn scatter(&self) {
        self.scatter_live(false, |i, pos, n| {
            let m = self.load(MARK, i);
            let width = self.shr(m, 16);
            let [end] = self.choose(self.is(width, 0), [self.add(i, width)], || {
                self.repeat(
                    [self.plus(i, 1)],
                    |[p]| {
                        self.and(
                            self.lt(p, n),
                            self.is(self.load(MARK, self.min(p, self.minus(n, 1))), NONE),
                        )
                    },
                    |[p]| [self.plus(p, 1)],
                )
            });
            let end = self.min(end, n);
            let kind = self.mask(m, 65535);
            let len = self.sub(end, i);
            let [kind] = self.choose(self.is(kind, k::IDENT.into()), [kind], || {
                let [kw] = self.choose(self.lt(len, self.c(21)), [kind], || {
                    [self.keyword(i, len, n)]
                });
                let mut literal = kw;
                for j in 1..=3 {
                    let st = self.state(self.plus(i, j), n);
                    let in_span = self.lt(self.c(j), len);
                    literal = self.sel(
                        self.and(in_span, self.is(st, 12)),
                        self.c(k::STRING.into()),
                        literal,
                    );
                    literal = self.sel(
                        self.and(in_span, self.is(st, 14)),
                        self.c(k::CHARACTER.into()),
                        literal,
                    );
                }
                [literal]
            });
            let [_, hash] = self.repeat(
                [i, self.c(0)],
                |[p, _]| self.lt(p, end),
                |[p, h]| {
                    let h = self.mul(h, self.c(PolyHashEndo64::DEFAULT_BASE as u32));
                    [self.plus(p, 1), self.add(h, self.plus(self.byte(p, n), 1))]
                },
            );
            let offset = self.load(OFFSET, i);
            let last = self.load(OFFSET, self.minus(end, 1));
            // MARK is zero exactly on logical trivia. In particular, a gap
            // made entirely of splices never contributes a logical unit.
            let prev = self.load(MARK, self.min(self.minus(i, 1), i));
            let tight = self.and(self.not(self.is(i, 0)), self.not(self.is(prev, 0)));
            let upper = self.range(self.byte(i, n), 65, 90);
            let info = self.bits(
                self.sel(tight, self.c(ADJACENT), self.c(0)),
                self.sel(upper, self.c(UPPER), self.c(0)),
            );
            self.store(BACK, pos, self.bits(i, info));
            self.write4(
                TEMP,
                pos,
                [offset, self.plus(self.sub(last, offset), 1), kind, hash],
            );
        });
    }
}

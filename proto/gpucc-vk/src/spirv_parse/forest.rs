//! Two uses of the same stackless tournament. For delimiters, the nearest
//! previous open at a *strictly* smaller depth is the enclosing open. For
//! Cartesian trees, the larger of the two nearest smaller keys is the parent.
use super::*;
use gpucc_algebra::{GpuToken, PolyHashEndo64, frontend::precedence};

impl Shader {
    fn num(&self) -> Id {
        self.sel(self.is(self.mode, 0), self.count(0), self.count(1))
    }
    fn tok(&self, i: Id, n: Id) -> [Id; 4] {
        let ok = self.lt(i, n);
        let j = self.sel(ok, i, self.c(0));
        let preliminary = self.is(self.mode, 0);
        let ptr = self
            .b
            .borrow_mut()
            .sel64(preliminary, self.ptr[TEMP], self.ptr[TOK]);
        let base = self.shl(j, 2);
        std::array::from_fn(|j| {
            let off = self.plus(base, j as u32);
            let v = self.b.borrow_mut().emit_u32_psb_load(&self.psb, ptr, off);
            self.sel(ok, v, self.c(0))
        })
    }
    fn kind(&self, i: Id, n: Id) -> Id {
        self.mask(self.tok(i, n)[2], 65535)
    }
    fn is_kind(&self, k: Id, x: u16) -> Id {
        self.is(k, x.into())
    }
    fn angle(&self, packed: Id) -> Id {
        self.is(self.mask(self.shr(packed, 16), 1), 1)
    }
    fn delimiters(&self, packed: Id) -> (Id, Id) {
        let kind = self.mask(packed, 65535);
        let main = self.not(self.is(self.mode, 0));
        let open = self.or(
            self.one_of(kind, &[k::LPAREN, k::LBRACKET, k::LBRACE]),
            self.and(
                main,
                self.or(
                    self.is_kind(kind, k::LAUNCH),
                    self.and(self.angle(packed), self.is_kind(kind, k::LT)),
                ),
            ),
        );
        let close = self.or(
            self.one_of(kind, &[k::RPAREN, k::RBRACKET, k::RBRACE]),
            self.and(
                main,
                self.or(
                    self.is_kind(kind, k::END_LAUNCH),
                    self.and(self.angle(packed), self.is_kind(kind, k::GT)),
                ),
            ),
        );
        (open, close)
    }
    pub(super) fn delta(&self) {
        let i = self.i;
        let n = self.num();
        self.when(self.valid, || {
            // DEPTH is scanned over the source length. Pad without even
            // loading token zero when a nonempty TU contains only trivia.
            let [delta] = self.choose(self.lt(i, n), [self.c(0)], || {
                let (open, close) = self.delimiters(self.tok(i, n)[2]);
                self.store(MATCH, i, self.c(NONE));
                [self.sub(self.flag(open), self.flag(close))]
            });
            self.store(DEPTH, i, delta);
        });
    }
    fn less(&self, a: [Id; 4], b: [Id; 4]) -> Id {
        let mut v = self.lt(a[3], b[3]);
        for j in (0..3).rev() {
            v = self.or(self.lt(a[j], b[j]), self.and(self.eq(a[j], b[j]), v));
        }
        v
    }
    fn pick(&self, t: Id, a: [Id; 4], b: [Id; 4]) -> [Id; 4] {
        std::array::from_fn(|j| self.sel(t, a[j], b[j]))
    }
    fn minimum(&self, a: [Id; 4], b: [Id; 4]) -> [Id; 4] {
        self.pick(self.less(a, b), a, b)
    }
    fn expr(&self, i: Id, n: Id, depth: Id, packed: Id) -> [Id; 4] {
        let kind = self.mask(packed, 65535);
        let prev = self.tok(self.minus(i, 1), n)[2];
        let pk = self.mask(prev, 65535);
        let operand = self.or(
            self.one_of(
                pk,
                &[
                    k::IDENT,
                    k::NUMBER,
                    k::STRING,
                    k::CHARACTER,
                    k::VALUE,
                    k::RPAREN,
                    k::RBRACKET,
                    k::END_LAUNCH,
                    k::INC,
                    k::DEC,
                ],
            ),
            self.and(self.angle(prev), self.is_kind(pk, k::GT)),
        );
        let prefix = self.and(
            self.not(operand),
            self.one_of(kind, &[43, 45, 42, 38, k::INC, k::DEC]),
        );
        let call = self.one_of(kind, &[k::LPAREN, k::LBRACKET]);
        let ignored = self.or(
            self.and(call, self.not(operand)),
            self.or(
                self.one_of(kind, &[k::RPAREN, k::RBRACKET, k::END_LAUNCH]),
                self.and(self.angle(packed), self.is_kind(kind, k::GT)),
            ),
        );
        let mut prec = self.c(19);
        for k in 0..=k::UNKNOWN {
            let v = precedence(k);
            if v != 19 {
                prec = self.sel(self.is_kind(kind, k), self.c(v), prec);
            }
        }
        let prec = self.sel(
            prefix,
            self.c(16),
            self.sel(self.angle(packed), self.c(17), prec),
        );
        // Do not attach an expression to a malformed group. The exact pair
        // from the final delimiter pass is authoritative, not just its kind.
        let (open, close) = self.delimiters(packed);
        let bad = self.and(self.or(open, close), self.is(self.load(MATCH, i), NONE));
        let prec = self.sel(bad, self.c(0), prec);
        let ignored = self.and(ignored, self.not(bad));
        let right = self.one_of(prec, &[2, 3, 16]);
        let tie = self.sel(right, i, self.sub(self.c(NONE), i));
        // Separators outrank every expression, even across nesting levels.
        let d = self.sel(
            self.is(prec, 0),
            self.c(0),
            self.add(depth, self.plus(self.n, 1)),
        );
        let active = self.not(self.or(ignored, self.is(prec, 0)));
        self.store(FINAL_DEPTH, i, depth);
        self.write4(
            NODE,
            i,
            [
                self.c(NONE),
                self.c(NONE),
                self.c(NONE),
                self.sel(active, prec, self.c(NONE)),
            ],
        );
        self.pick(ignored, [self.c(NONE); 4], [d, prec, tie, i])
    }
    /// Build each 256-leaf tile in shared memory, retaining all dyadic prefix
    /// and suffix minima for descent. Pad to a complete tree with the identity.
    pub(super) fn keys(&self) {
        let i = self.i;
        let n = self.num();
        let inf = self.c(NONE);
        let tiles = self.shr(self.base, 8);
        let group_valid = self.lt(self.group, tiles);
        let active = self.and(group_valid, self.lt(i, n));
        let key = self.choose(active, [inf; 4], || {
            let depth = self.load(DEPTH, i);
            let packed = self.tok(i, n)[2];
            let (open, _) = self.delimiters(packed);
            let base = self.pick(
                open,
                [self.add(depth, self.n), self.c(0), self.c(0), i],
                [inf; 4],
            );
            self.choose(self.is(self.mode, 2), base, || {
                self.expr(i, n, depth, packed)
            })
        });
        let mem: [Smem; 4] = std::array::from_fn(|_| self.shared(512));
        let leaf = self.plus(self.lane, 256);
        for j in 0..4 {
            self.put(&mem[j], leaf, key[j]);
        }
        self.when(group_valid, || {
            self.write4(HEAP, self.add(self.base, i), key)
        });
        let start = self.add(self.base, self.shl(self.group, 8));
        for step in 1..=8 {
            self.sync();
            let row = 256 >> step;
            self.when(self.lt(self.lane, self.c(row)), || {
                let dst = self.plus(self.lane, row);
                let left = self.shl(dst, 1);
                let right = self.plus(left, 1);
                let a = std::array::from_fn(|j| self.get(&mem[j], left));
                let b = std::array::from_fn(|j| self.get(&mem[j], right));
                let m = self.minimum(a, b);
                for j in 0..4 {
                    self.put(&mem[j], dst, m[j]);
                }
                self.when(group_valid, || {
                    self.write4(HEAP, self.add(self.shr(start, step), self.lane), m)
                });
            });
        }
    }
    /// Successive dispatches reduce the tile spine (one per tree level).
    pub(super) fn reduce(&self) {
        self.when(self.lt(self.i, self.row), || {
            let j = self.add(self.row, self.i);
            let left = self.shl(j, 1);
            let m = self.minimum(self.read4(HEAP, left), self.read4(HEAP, self.plus(left, 1)));
            self.write4(HEAP, j, m);
        });
    }
    /// Ascend until an eligible sibling exists, then descend near edge first.
    /// Strict total order (including index) guarantees a unique writer per edge.
    fn nearest(&self, target: [Id; 4], left: bool) -> [Id; 4] {
        let z = self.c(0);
        let leaf = self.add(self.base, self.i);
        let [_, found] = self.repeat(
            [leaf, z],
            |[p, hit]| self.and(self.is(hit, 0), self.lt(self.c(1), p)),
            |[p, _]| {
                let side = self.is(self.mask(p, 1), left as u32);
                let sib = if left {
                    self.minus(p, 1)
                } else {
                    self.plus(p, 1)
                };
                let [hit] = self.choose(side, [z], || {
                    [self.sel(self.less(self.read4(HEAP, sib), target), sib, z)]
                });
                [self.shr(p, 1), hit]
            },
        );
        self.choose(self.not(self.is(found, 0)), [self.c(NONE); 4], || {
            let [p] = self.repeat(
                [found],
                |[p]| self.lt(p, self.base),
                |[p]| {
                    let lc = self.shl(p, 1);
                    let rc = self.plus(lc, 1);
                    let (a, b) = if left { (rc, lc) } else { (lc, rc) };
                    [self.sel(self.less(self.read4(HEAP, a), target), a, b)]
                },
            );
            self.read4(HEAP, p)
        })
    }
    fn previous_open(&self, d: Id) -> Id {
        let z = self.c(0);
        let k = self.nearest([d, z, z, z], true);
        self.sel(self.eq(self.plus(k[0], 1), d), k[3], self.c(NONE))
    }
    pub(super) fn matches(&self) {
        let n = self.num();
        let i = self.i;
        self.when(self.and(self.valid, self.lt(i, n)), || {
            let packed = self.tok(i, n)[2];
            let kind = self.mask(packed, 65535);
            let (_, close) = self.delimiters(packed);
            // Bias before searching so even malformed input with leading closes
            // never wraps the priority of a real open to the infinity sentinel.
            let d = self.add(self.load(DEPTH, i), self.n);
            let top = self.previous_open(d);
            self.when(self.and(close, self.lt(top, n)), || {
                let opener = self.kind(top, n);
                let expected = self.add(
                    opener,
                    self.sel(
                        self.one_of(opener, &[k::LPAREN, k::LAUNCH]),
                        self.c(1),
                        self.c(2),
                    ),
                );
                self.when(self.eq(expected, kind), || {
                    self.store(MATCH, top, i);
                    self.store(MATCH, i, top);
                });
            });
            self.when(self.is(self.mode, 1), || {
                let [parent] = self.choose(close, [top], || [self.previous_open(self.minus(d, 1))]);
                self.store(PARENT, i, parent);
            });
        });
    }
    // This is syntactic disambiguation, not C++ name lookup. Give explicit
    // introductions, qualified names, type-like names and built-in arguments
    // priority over whitespace; otherwise require a tight identifier and
    // reject an adjacent trailing operand (e.g. x<y && y>z).
    fn candidate(&self, i: Id, n: Id) -> (Id, Id) {
        let prev = self.kind(self.minus(i, 1), n);
        let explicit = self.one_of(prev, &[k::TEMPLATE, k::CAST, k::OPERATOR]);
        let name = self.is_kind(prev, k::IDENT);
        let adjacent = self.is(self.mask(self.load(BACK, i), ADJACENT), ADJACENT);
        let follows_template =
            self.one_of(self.kind(self.minus(i, 2), n), &[k::TEMPLATE, k::SCOPE]);
        let upper = |j| {
            let info = self.load(BACK, self.min(j, self.minus(n, 1)));
            self.is(self.mask(info, UPPER), UPPER)
        };
        let next = self.kind(self.plus(i, 1), n);
        let builtin = self.one_of(next, &[k::KEYWORD, k::CAST, k::TEMPLATE]);
        let next_type = self.and(self.is_kind(next, k::IDENT), upper(self.plus(i, 1)));
        let strong = self.or(
            explicit,
            self.and(
                name,
                self.any(&[follows_template, upper(self.minus(i, 1)), builtin, next_type]),
            ),
        );
        (self.or(strong, self.and(name, adjacent)), strong)
    }
    /// Each candidate walks a *single depth segment*, jumping complete nested
    /// groups by their precomputed match. A `>` inside `(B > C)` cannot pay
    /// down the angle debt of the enclosing segment. Each `>` is still an atom.
    pub(super) fn angles(&self) {
        let i = self.i;
        let n = self.count(0);
        self.when(self.and(self.valid, self.lt(i, n)), || {
            let (candidate, strong) = self.candidate(i, n);
            let start = self.and(self.is_kind(self.kind(i, n), k::LT), candidate);
            self.when(start, || {
                let [p, debt] = self.repeat(
                    [self.plus(i, 1), self.c(1)],
                    |[p, d]| self.and(self.lt(p, n), self.not(self.is(d, 0))),
                    |[p, d]| {
                        let kind = self.kind(p, n);
                        let stop =
                            self.one_of(kind, &[59, k::LBRACE, k::RBRACE, k::RPAREN, k::RBRACKET]);
                        let group = self.one_of(kind, &[k::LPAREN, k::LBRACKET]);
                        let [jump] = self.choose(group, [self.plus(p, 1)], || {
                            let end = self.load(MATCH, p);
                            [self.sel(
                                self.lt(p, end),
                                self.sel(self.is(end, NONE), n, self.plus(end, 1)),
                                n,
                            )]
                        });
                        let plus = self.and(self.is_kind(kind, k::LT), self.candidate(p, n).0);
                        let minus = self.is_kind(kind, k::GT);
                        [
                            self.sel(stop, n, jump),
                            self.sub(self.add(d, self.flag(plus)), self.flag(minus)),
                        ]
                    },
                );
                let trailing = self.one_of(
                    self.kind(p, n),
                    &[k::IDENT, k::NUMBER, k::VALUE, k::STRING, k::CHARACTER],
                );
                self.when(
                    self.and(self.is(debt, 0), self.or(strong, self.not(trailing))),
                    || {
                        let close = self.minus(p, 1);
                        self.store(MATCH, i, close);
                        self.store(MATCH, close, i);
                    },
                );
            });
        });
    }
    fn free_gt(&self, i: Id, n: Id, offset: Id) -> Id {
        let j = self.min(i, self.minus(n, 1));
        let logical = self.mask(self.load(BACK, j), LOGICAL_INDEX);
        let gt = self.and(self.eq(logical, offset), self.is_kind(self.kind(i, n), k::GT));
        self.and(gt, self.is(self.load(MATCH, j), NONE))
    }
    /// Reassemble unconsumed `>` atoms by maximal munch. Surviving template
    /// closers each retain a distinct byte offset and bidirectional match.
    pub(super) fn fold(&self) {
        let i = self.i;
        let n = self.count(0);
        self.when(self.and(self.valid, self.lt(i, n)), || {
            let off = self.mask(self.load(BACK, i), LOGICAL_INDEX);
            let free = self.and(
                self.is_kind(self.kind(i, n), k::GT),
                self.is(self.load(MATCH, i), NONE),
            );
            let [size] = self.choose(free, [self.c(1)], || {
                let [dist] = self.repeat(
                    [self.c(1)],
                    |[d]| self.free_gt(self.sub(i, d), n, self.sub(off, d)),
                    |[d]| [self.plus(d, 1)],
                );
                let two = self.free_gt(self.plus(i, 1), n, self.plus(off, 1));
                let three = self.free_gt(self.plus(i, 2), n, self.plus(off, 2));
                let three_size = self.sel(three, self.c(3), self.c(2));
                let width = self.sel(two, three_size, self.c(1));
                let a = self.minus(dist, 1);
                let b = self.c(3);
                let rem = self.b.borrow_mut().u(137, a, b); // OpUMod
                [self.sel(self.is(rem, 0), width, self.c(NONE))]
            });
            self.store(MARK, i, size);
        });
    }
    pub(super) fn repack(&self) {
        self.scatter_live(true, |i, pos, _| {
            let [off, len, packed, h] = self.read4(TEMP, i);
            let angle = self.and(
                self.one_of(packed, &[k::LT, k::GT]),
                self.not(self.is(self.load(MATCH, i), NONE)),
            );
            let size = self.load(MARK, i);
            let normal = self.sel(
                angle,
                self.bits(packed, self.c((GpuToken::ANGLE as u32) << 16)),
                packed,
            );
            let kind = self.sel(
                self.is(size, 3),
                self.c(k::END_LAUNCH.into()),
                self.sel(self.is(size, 2), self.c(k::SHR.into()), normal),
            );
            let base = PolyHashEndo64::DEFAULT_BASE as u32;
            let h2 = 63u32.wrapping_mul(base).wrapping_add(63);
            let h3 = h2.wrapping_mul(base).wrapping_add(63);
            let hash = self.sel(
                self.is(size, 3),
                self.c(h3),
                self.sel(self.is(size, 2), self.c(h2), h),
            );
            // Size counts logical '>' atoms, not physical bytes. Fold proved
            // all of [i, i + size) exists, including the last atom's offset.
            let [len] = self.choose(self.lt(self.c(1), size), [len], || {
                let last = self.minus(self.add(i, size), 1);
                let last_off = self.load(TEMP, self.shl(last, 2));
                [self.plus(self.sub(last_off, off), 1)]
            });
            self.write4(TOK, pos, [off, len, kind, hash]);
        });
    }
    pub(super) fn link(&self) {
        let i = self.i;
        let n = self.count(1);
        self.when(self.and(self.valid, self.lt(i, n)), || {
            let mine = self.read4(HEAP, self.add(self.base, i));
            self.when(
                self.and(
                    self.not(self.is(mine[0], NONE)),
                    self.not(self.is(mine[1], 0)),
                ),
                || {
                    let left = self.nearest(mine, true);
                    let right = self.nearest(mine, false);
                    let take_left = self.or(
                        self.is(right[3], NONE),
                        self.and(self.not(self.is(left[3], NONE)), self.less(right, left)),
                    );
                    let p = self.pick(take_left, left, right);
                    self.when(
                        self.and(self.not(self.is(p[1], 0)), self.lt(p[3], n)),
                        || {
                            self.store(NODE, self.plus(self.shl(i, 2), 2), p[3]);
                            self.store(NODE, self.add(self.shl(p[3], 2), self.flag(take_left)), i);
                        },
                    );
                },
            );
        });
    }
}

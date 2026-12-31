//! Pass 2: Tagged Product Bicyclic / Polycyclic Dyck Monoid & Stackless Delimiter Tree.
//!
//! Matches `{}`, `()`, and `[]` in parallel without a sequential stack:
//! 1. Maps tokens to elements of the Tagged Dyck (Polycyclic) Monoid `P_3`
//!    (plus its untagged/per-kind Bicyclic projection) and runs `exclusive_scan`.
//! 2. Detects mismatched (`{ )`) or unbalanced (`(()`, `())`) delimiters algebraically.
//! 3. Stably buckets/radix-sorts delimiters by matched nesting depth so every
//!    `[Open, Close]` pair appears at consecutive indices `(2*k, 2*k + 1)`, yielding
//!    `match_idx` and `parent_open` in `O(N)` work with zero sequential stack.

use crate::algebra::{ComputeBackend, Monoid};
use crate::lexer::{TokKind, TokTable};

/// The 3 delimiter families in C/CUDA.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DelimKind {
    Brace = 0,   // { }
    Paren = 1,   // ( )
    Bracket = 2, // [ ]
}

impl DelimKind {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Brace,
            1 => Self::Paren,
            _ => Self::Bracket,
        }
    }
}

/// Classical Bicyclic Monoid `<p, q | p q = 1>` normal form `(closes, opens)` (`q^closes p^opens`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bicyclic {
    pub closes: u32,
    pub opens: u32,
}

impl Monoid for Bicyclic {
    #[inline]
    fn identity() -> Self {
        Self {
            closes: 0,
            opens: 0,
        }
    }

    #[inline]
    fn combine(&self, other: &Self) -> Self {
        let cancel = self.opens.min(other.closes);
        Self {
            closes: self.closes + (other.closes - cancel),
            opens: (self.opens - cancel) + other.opens,
        }
    }
}

/// Product of 3 Bicyclic monoids tracking `{}` / `()` / `[]` balance independently.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProductBicyclic(pub [Bicyclic; 3]);

impl Monoid for ProductBicyclic {
    #[inline]
    fn identity() -> Self {
        Self([Bicyclic::identity(); 3])
    }

    #[inline]
    fn combine(&self, other: &Self) -> Self {
        Self([
            self.0[0].combine(&other.0[0]),
            self.0[1].combine(&other.0[1]),
            self.0[2].combine(&other.0[2]),
        ])
    }
}

/// Compact sequence of 2-bit `DelimKind` tags: stores up to 64 levels inline in `u128`
/// with zero heap allocation, spilling into `overflow` only if nesting depth exceeds 64.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TagSeq {
    len: u32,
    inline: u128,
    overflow: Vec<DelimKind>,
}

impl TagSeq {
    pub const INLINE_CAP: usize = 64;

    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn singleton(k: DelimKind) -> Self {
        let mut s = Self::new();
        s.push(k);
        s
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn get(&self, idx: usize) -> DelimKind {
        debug_assert!(idx < self.len());
        if idx < Self::INLINE_CAP {
            let bits = ((self.inline >> (idx * 2)) & 0b11) as u8;
            DelimKind::from_u8(bits)
        } else {
            self.overflow[idx - Self::INLINE_CAP]
        }
    }

    #[inline]
    pub fn push(&mut self, k: DelimKind) {
        let idx = self.len as usize;
        if idx < Self::INLINE_CAP {
            self.inline |= (k as u128) << (idx * 2);
        } else {
            self.overflow.push(k);
        }
        self.len += 1;
    }

    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.len() {
            return;
        }
        if new_len < Self::INLINE_CAP {
            self.overflow.clear();
            let mask = if new_len == 0 {
                0u128
            } else {
                (1u128 << (new_len * 2)) - 1
            };
            self.inline &= mask;
        } else {
            self.overflow.truncate(new_len - Self::INLINE_CAP);
        }
        self.len = new_len as u32;
    }

    pub fn extend_slice_from(&mut self, other: &Self, start: usize) {
        for idx in start..other.len() {
            self.push(other.get(idx));
        }
    }
}

/// Exact Polycyclic / Tagged Dyck Monoid `P_3` over `{ {}, (), [] }`:
/// - `Valid { closes, opens }` represents the reduced word `)^c_1 ... )^c_r (^o_1 ... (^o_s`
/// - `Mismatch` is the canonical absorbing error zero `_|_` when `(_j )_k` meet with `j != k`.
///
/// Strictly associative (`(a * b) * c == a * (b * c)`) for all inputs and depths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DyckMonoid {
    Valid { closes: TagSeq, opens: TagSeq },
    Mismatch,
}

impl Monoid for DyckMonoid {
    #[inline]
    fn identity() -> Self {
        Self::Valid {
            closes: TagSeq::new(),
            opens: TagSeq::new(),
        }
    }

    fn combine(&self, other: &Self) -> Self {
        let (
            Self::Valid {
                closes: c1,
                opens: o1,
            },
            Self::Valid {
                closes: c2,
                opens: o2,
            },
        ) = (self, other)
        else {
            return Self::Mismatch;
        };

        let cancel = o1.len().min(c2.len());
        for j in 0..cancel {
            if o1.get(o1.len() - 1 - j) != c2.get(j) {
                return Self::Mismatch;
            }
        }

        let mut closes = c1.clone();
        if c2.len() > cancel {
            closes.extend_slice_from(c2, cancel);
        }

        let mut opens = o1.clone();
        opens.truncate(o1.len() - cancel);
        opens.extend_slice_from(o2, 0);

        Self::Valid { closes, opens }
    }
}

impl DyckMonoid {
    pub fn open(k: DelimKind) -> Self {
        Self::Valid {
            closes: TagSeq::new(),
            opens: TagSeq::singleton(k),
        }
    }

    pub fn close(k: DelimKind) -> Self {
        Self::Valid {
            closes: TagSeq::singleton(k),
            opens: TagSeq::new(),
        }
    }

    pub fn from_tok_kind(kind: TokKind) -> Self {
        match kind {
            TokKind::LBrace => Self::open(DelimKind::Brace),
            TokKind::RBrace => Self::close(DelimKind::Brace),
            TokKind::LParen => Self::open(DelimKind::Paren),
            TokKind::RParen => Self::close(DelimKind::Paren),
            TokKind::LBracket => Self::open(DelimKind::Bracket),
            TokKind::RBracket => Self::close(DelimKind::Bracket),
            _ => Self::identity(),
        }
    }

    pub fn bicyclic_projection(&self) -> Option<Bicyclic> {
        match self {
            Self::Valid { closes, opens } => Some(Bicyclic {
                closes: closes.len() as u32,
                opens: opens.len() as u32,
            }),
            Self::Mismatch => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DyckError {
    /// Closing delimiter at `tok_idx` mismatched an open delimiter or had no open delimiter.
    UnmatchedOrMismatchedClose { tok_idx: usize },
    /// Reached EOF with `unclosed_count` open delimiters remaining (outermost at `first_open_tok`).
    UnclosedOpen {
        first_open_tok: usize,
        unclosed_count: usize,
    },
}

/// Flat stackless delimiter index & forest computed over a `TokTable`.
#[derive(Clone, Debug)]
pub struct DyckTree {
    /// Nesting depth entering each token `i`.
    pub depth: Vec<u32>,
    /// Per-family (`{}`, `()`, `[]`) nesting depth entering each token `i`.
    pub kind_depths: Vec<[u32; 3]>,
    /// For open/close delimiter tokens, `match_idx[i]` is its matching partner; `u32::MAX` otherwise.
    pub match_idx: Vec<u32>,
    /// For every token `i`, `parent_open[i]` is the innermost enclosing open delimiter
    /// (for a matched pair `( ... )`, both `(` and `)` point to the open delimiter enclosing `(`),
    /// or `u32::MAX` at top level (`depth == 0`).
    pub parent_open: Vec<u32>,
}

pub const NO_DELIM: u32 = u32::MAX;

/// Run Pass 2 parallel Dyck validation + stackless radix-bucketed delimiter matching.
pub fn analyze_delimiters<B: ComputeBackend>(
    tokens: &TokTable,
    backend: &B,
) -> Result<DyckTree, DyckError> {
    let n = tokens.len();
    if n == 0 {
        return Ok(DyckTree {
            depth: Vec::new(),
            kind_depths: Vec::new(),
            match_idx: Vec::new(),
            parent_open: Vec::new(),
        });
    }

    let elems = backend.parallel_map(n, |i| DyckMonoid::from_tok_kind(tokens.kinds[i]));
    let (prefixes, total) = backend.exclusive_scan_with_total(&elems);

    // Also compute per-kind ProductBicyclic depths in parallel.
    let prod_elems = backend.parallel_map(n, |i| {
        let mut p = [Bicyclic::identity(); 3];
        match tokens.kinds[i] {
            TokKind::LBrace => p[DelimKind::Brace as usize].opens = 1,
            TokKind::RBrace => p[DelimKind::Brace as usize].closes = 1,
            TokKind::LParen => p[DelimKind::Paren as usize].opens = 1,
            TokKind::RParen => p[DelimKind::Paren as usize].closes = 1,
            TokKind::LBracket => p[DelimKind::Bracket as usize].opens = 1,
            TokKind::RBracket => p[DelimKind::Bracket as usize].closes = 1,
            _ => {}
        }
        ProductBicyclic(p)
    });
    let prod_prefixes = backend.exclusive_scan(&prod_elems);

    // Validate balanced Dyck structure algebraically from `total` & `prefixes`.
    match &total {
        DyckMonoid::Mismatch => {
            // Pinpoint the exact first token `i` where prefix transitions from clean open-only Valid to invalid.
            let bad_idx = (0..n)
                .find(|&i| {
                    let after = prefixes[i].combine(&elems[i]);
                    !matches!(after, DyckMonoid::Valid { ref closes, .. } if closes.is_empty())
                })
                .unwrap_or(0);
            return Err(DyckError::UnmatchedOrMismatchedClose { tok_idx: bad_idx });
        }
        DyckMonoid::Valid { closes, opens } => {
            if !closes.is_empty() {
                let bad_idx = (0..n)
                    .find(|&i| {
                        let after = prefixes[i].combine(&elems[i]);
                        !matches!(after, DyckMonoid::Valid { ref closes, .. } if closes.is_empty())
                    })
                    .unwrap_or(0);
                return Err(DyckError::UnmatchedOrMismatchedClose { tok_idx: bad_idx });
            }
            if !opens.is_empty() {
                // Find the first unclosed open delimiter at depth 0 (where remaining suffix never returns to 0).
                let first_open_tok = (0..n)
                    .rev()
                    .find(|&i| {
                        matches!(
                            tokens.kinds[i],
                            TokKind::LBrace | TokKind::LParen | TokKind::LBracket
                        ) && matches!(&prefixes[i], DyckMonoid::Valid { opens: o, .. } if o.is_empty())
                    })
                    .unwrap_or(0);
                return Err(DyckError::UnclosedOpen {
                    first_open_tok,
                    unclosed_count: opens.len(),
                });
            }
        }
    }

    // Also verify no intermediate prefix ever dipped below 0 (`!closes.is_empty()`).
    if let Some(bad_idx) = (0..n).find(|&i| {
        !matches!(&prefixes[i], DyckMonoid::Valid { closes, .. } if closes.is_empty())
    }) {
        return Err(DyckError::UnmatchedOrMismatchedClose {
            tok_idx: bad_idx.saturating_sub(1),
        });
    }

    let depth: Vec<u32> = backend.parallel_map(n, |i| match &prefixes[i] {
        DyckMonoid::Valid { opens, .. } => opens.len() as u32,
        DyckMonoid::Mismatch => 0,
    });

    let kind_depths: Vec<[u32; 3]> = backend.parallel_map(n, |i| {
        [
            prod_prefixes[i].0[0].opens,
            prod_prefixes[i].0[1].opens,
            prod_prefixes[i].0[2].opens,
        ]
    });

    // Stackless delimiter matching via counting/radix bucket sort by matched level `d`:
    // For Open at `i`: matched level = `depth[i]`.
    // For Close at `j`: matched level = `depth[j] - 1`.
    let mut max_level = 0usize;
    let mut delim_count = 0usize;
    for i in 0..n {
        match tokens.kinds[i] {
            TokKind::LBrace | TokKind::LParen | TokKind::LBracket => {
                max_level = max_level.max(depth[i] as usize + 1);
                delim_count += 1;
            }
            TokKind::RBrace | TokKind::RParen | TokKind::RBracket => {
                delim_count += 1;
            }
            _ => {}
        }
    }

    let mut match_idx = vec![NO_DELIM; n];
    if delim_count == 0 {
        return Ok(DyckTree {
            depth,
            kind_depths,
            match_idx,
            parent_open: vec![NO_DELIM; n],
        });
    }

    let mut level_counts = vec![0usize; max_level];
    for i in 0..n {
        match tokens.kinds[i] {
            TokKind::LBrace | TokKind::LParen | TokKind::LBracket => {
                level_counts[depth[i] as usize] += 1;
            }
            TokKind::RBrace | TokKind::RParen | TokKind::RBracket => {
                level_counts[(depth[i] - 1) as usize] += 1;
            }
            _ => {}
        }
    }

    // Exclusive prefix offsets for CSR flat level buckets.
    let mut level_offsets = Vec::with_capacity(max_level + 1);
    let mut running = 0usize;
    for &c in &level_counts {
        level_offsets.push(running);
        running += c;
    }
    level_offsets.push(running);

    let mut write_cursors = level_offsets[..max_level].to_vec();
    let mut sorted_delims = vec![0u32; delim_count];
    for i in 0..n {
        let lvl = match tokens.kinds[i] {
            TokKind::LBrace | TokKind::LParen | TokKind::LBracket => Some(depth[i] as usize),
            TokKind::RBrace | TokKind::RParen | TokKind::RBracket => Some((depth[i] - 1) as usize),
            _ => None,
        };
        if let Some(d) = lvl {
            let pos = write_cursors[d];
            sorted_delims[pos] = i as u32;
            write_cursors[d] = pos + 1;
        }
    }

    // Within each level `d`, adjacent pairs `(2*k, 2*k + 1)` are guaranteed to be `(Open_k, Close_k)`!
    // Also build `level_opens[d]` sorted by token index for `O(log N)` parallel `parent_open` lookup.
    let mut level_opens: Vec<Vec<u32>> = Vec::with_capacity(max_level);
    for d in 0..max_level {
        let bucket = &sorted_delims[level_offsets[d]..level_offsets[d + 1]];
        debug_assert_eq!(bucket.len() % 2, 0);
        let mut opens_at_d = Vec::with_capacity(bucket.len() / 2);
        let mut k = 0;
        while k < bucket.len() {
            let open_tok = bucket[k];
            let close_tok = bucket[k + 1];
            let expected_close = match tokens.kinds[open_tok as usize] {
                TokKind::LBrace => TokKind::RBrace,
                TokKind::LParen => TokKind::RParen,
                TokKind::LBracket => TokKind::RBracket,
                _ => return Err(DyckError::UnmatchedOrMismatchedClose { tok_idx: open_tok as usize }),
            };
            if tokens.kinds[close_tok as usize] != expected_close {
                return Err(DyckError::UnmatchedOrMismatchedClose {
                    tok_idx: close_tok as usize,
                });
            }
            match_idx[open_tok as usize] = close_tok;
            match_idx[close_tok as usize] = open_tok;
            opens_at_d.push(open_tok);
            k += 2;
        }
        level_opens.push(opens_at_d);
    }

    // Parallel parent_open resolution without a sequential stack:
    // By the Discrete Intermediate Value Theorem on Dyck depth, for any token `i` whose
    // effective level is `eff_d > 0`, its enclosing open delimiter is the largest `open_idx < i`
    // in `level_opens[eff_d - 1]`.
    let parent_open = backend.parallel_map(n, |i| {
        let eff_d = match tokens.kinds[i] {
            TokKind::RBrace | TokKind::RParen | TokKind::RBracket => depth[i] - 1,
            _ => depth[i],
        } as usize;
        if eff_d == 0 {
            NO_DELIM
        } else {
            let candidates = &level_opens[eff_d - 1];
            let pos = candidates.partition_point(|&open_tok| (open_tok as usize) < i);
            debug_assert!(pos > 0);
            candidates[pos - 1]
        }
    });

    Ok(DyckTree {
        depth,
        kind_depths,
        match_idx,
        parent_open,
    })
}

//! Pass 2: Tagged Product Bicyclic / Polycyclic Dyck Monoid & Stackless Delimiter Tree.
//!
//! Matches `{}`, `()`, and `[]` in parallel without a sequential stack:
//! 1. Maps tokens to elements of the Tagged Dyck (Polycyclic) Monoid `P_3`
//!    (plus its untagged/per-kind Bicyclic projection) and runs `exclusive_scan`.
//! 2. Detects mismatched (`{ )`) or unbalanced (`(()`, `())`) delimiters algebraically.
//! 3. Stably buckets/radix-sorts delimiters by matched nesting depth so every
//!    `[Open, Close]` pair appears at consecutive indices `(2*k, 2*k + 1)`, yielding
//!    `match_idx` and `parent_open` in `O(N)` work with zero sequential stack.

use crate::lexer::{TokKind, TokTable};
use gpucc_algebra::{
    Bicyclic, ComputeBackend, DelimKind, DyckMonoid, Monoid, ProductBicyclic, TagSeq,
};

/// Project a frontend token into the shared tagged delimiter monoid.
pub fn dyck_from_tok_kind(kind: TokKind) -> DyckMonoid {
    match kind {
        TokKind::LBrace => DyckMonoid::open(DelimKind::Brace),
        TokKind::RBrace => DyckMonoid::close(DelimKind::Brace),
        TokKind::LParen => DyckMonoid::open(DelimKind::Paren),
        TokKind::RParen => DyckMonoid::close(DelimKind::Paren),
        TokKind::LBracket => DyckMonoid::open(DelimKind::Bracket),
        TokKind::RBracket => DyckMonoid::close(DelimKind::Bracket),
        _ => DyckMonoid::identity(),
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

/// A valid prefix has no unmatched closing delimiter; its open tags are the active stack.
fn open_tags(prefix: &DyckMonoid) -> Option<&TagSeq> {
    match prefix {
        DyckMonoid::Valid { closes, opens } if closes.is_empty() => Some(opens),
        _ => None,
    }
}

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

    let elems = backend.parallel_map(n, |i| dyck_from_tok_kind(tokens.kinds[i]));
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

    // The first invalid exclusive prefix follows the offending token. The last
    // token has no following prefix, so include the scan total as well.
    if let Some(tok_idx) = prefixes
        .iter()
        .skip(1)
        .chain([&total])
        .position(|p| open_tags(p).is_none())
    {
        return Err(DyckError::UnmatchedOrMismatchedClose { tok_idx });
    }
    let opens = open_tags(&total).expect("validated scan total");
    if !opens.is_empty() {
        // The last open at depth 0 starts the unclosed suffix.
        let first_open_tok = (0..n)
            .rev()
            .find(|&i| {
                matches!(
                    tokens.kinds[i],
                    TokKind::LBrace | TokKind::LParen | TokKind::LBracket
                ) && open_tags(&prefixes[i]).is_some_and(TagSeq::is_empty)
            })
            .unwrap_or(0);
        return Err(DyckError::UnclosedOpen {
            first_open_tok,
            unclosed_count: opens.len(),
        });
    }

    let depth = backend.parallel_map(n, |i| {
        open_tags(&prefixes[i]).expect("validated prefix").len() as u32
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
                _ => {
                    return Err(DyckError::UnmatchedOrMismatchedClose {
                        tok_idx: open_tok as usize,
                    });
                }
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

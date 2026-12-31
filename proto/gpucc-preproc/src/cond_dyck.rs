//! Algebraic Conditional Directive Monoid (`CondMaskMonoid`) & Parallel Prefix Scan.
//!
//! Models C11/C++23 conditional compilation directives (`#if`, `#ifdef`, `#ifndef`, `#elif`,
//! `#elifdef`, `#elifndef`, `#else`, `#endif`) as elements of a strictly associative syntactic
//! stack-transducer monoid `(CondMaskMonoid, *, identity)`.
//!
//! ### Algebraic Associativity Guarantee
//! Every element `M` uniquely represents a partial stack transducer `S -> Result<S', CondError>`
//! over frames `PushFrame { if_line, directive_line, else_line }`:
//! - `Valid { pops, pushes }` pops `pops` (index `0` first, from the incoming stack top),
//!   validating that `#elif` / `#else` never follow an `#else` frame, and pushes `pushes`
//!   (bottom-to-top).
//! - `#elif*` / `#else` are *transitions* of the conditional group they continue: they consume
//!   the group's frame and push it back with the branch state updated. The pushed-back frame
//!   keeps the group's opening `#if` line. When the opening `#if` lies to the left of the slice
//!   being summarized, the continuation frame has `if_line == None` ("inherited"); `combine`
//!   fills it in from the left frame its pop matched, so `UnclosedConditional` always names the
//!   opening `#if*` line and never the line of a later `#elif` / `#else`.
//! - `Halted { prefix_pops, error }` performs `prefix_pops` (all occurring strictly to the left
//!   of `error` in source order) and then halts with `error`.
//!
//! Because `combine` implements exact Kleisli composition in `Result<Stack, CondError>` and the
//! representation is canonical (injective into stack semantics), `(a * b) * c == a * (b * c)` and
//! `identity * a == a == a * identity` hold with structural equality for **all** directive streams,
//! including malformed streams with stray `#endif`, duplicate `#else`, `#elif`-after-`#else`, and
//! unclosed `#if` blocks.

use std::fmt;
use std::ops::Mul;
use std::thread;

/// Conditional preprocessing directive kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CondDirectiveKind {
    If,
    Ifdef,
    Ifndef,
    Elif,
    Elifdef,
    Elifndef,
    Else,
    Endif,
}

impl CondDirectiveKind {
    #[inline]
    pub const fn is_opener(self) -> bool {
        matches!(self, Self::If | Self::Ifdef | Self::Ifndef)
    }

    #[inline]
    pub const fn is_elif_family(self) -> bool {
        matches!(self, Self::Elif | Self::Elifdef | Self::Elifndef)
    }
}

/// A single located conditional directive in a source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CondDirective {
    pub kind: CondDirectiveKind,
    pub line: u32,
}

/// Distinguishes `#elif`/`#elifdef`/`#elifndef` from `#else` in pop requirements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BranchKind {
    Elif,
    Else,
}

/// Stack pop constraint required by a closing or continuing conditional directive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PopReq {
    /// `#endif` pops any open conditional frame (whether or not `#else` was seen).
    Any { line: u32 },
    /// `#elif*` / `#else` requires an open frame that has NOT yet seen `#else`.
    NeedPreElse { kind: BranchKind, line: u32 },
}

/// Active conditional frame pushed onto the syntactic conditional stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PushFrame {
    /// 1-based line of the `#if` / `#ifdef` / `#ifndef` that opened this conditional group.
    ///
    /// `None` only on the bottom-most pushed frame of an element whose slice continues (via
    /// `#elif*` / `#else`) a group opened to the left of the slice: the opening line is then
    /// inherited from the frame matched by the element's last pop when it is combined.
    pub if_line: Option<u32>,
    /// 1-based line number of the directive (`#if*`, `#elif*`, or `#else`) owning this frame state.
    pub directive_line: u32,
    /// `Some(line)` once `#else` has been seen for this conditional group; `None` before `#else`.
    pub else_line: Option<u32>,
}

/// Structural diagnostic produced when validating conditional directive nesting.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CondError {
    StrayElif {
        line: u32,
    },
    StrayElse {
        line: u32,
    },
    StrayEndif {
        line: u32,
    },
    ElifAfterElse {
        else_line: u32,
        elif_line: u32,
    },
    ElseAfterElse {
        first_else_line: u32,
        second_else_line: u32,
    },
    UnclosedConditional {
        line: u32,
    },
}

impl fmt::Display for CondError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StrayElif { line } => {
                write!(f, "line {line}: `#elif` without matching `#if`")
            }
            Self::StrayElse { line } => {
                write!(f, "line {line}: `#else` without matching `#if`")
            }
            Self::StrayEndif { line } => {
                write!(f, "line {line}: `#endif` without matching `#if`")
            }
            Self::ElifAfterElse {
                else_line,
                elif_line,
            } => {
                write!(
                    f,
                    "line {elif_line}: `#elif` after `#else` (previous `#else` at line {else_line})"
                )
            }
            Self::ElseAfterElse {
                first_else_line,
                second_else_line,
            } => {
                write!(
                    f,
                    "line {second_else_line}: duplicate `#else` after `#else` at line {first_else_line}"
                )
            }
            Self::UnclosedConditional { line } => {
                write!(
                    f,
                    "line {line}: unterminated conditional directive (missing `#endif`)"
                )
            }
        }
    }
}

impl std::error::Error for CondError {}

/// Strictly associative monoid element summarizing the conditional nesting effect of any
/// contiguous slice of lines or directives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CondMaskMonoid {
    /// Error-free partial transducer: consumes `pops` in order from top of incoming stack,
    /// then appends `pushes` (bottom-to-top, last element is new top of stack).
    Valid {
        pops: Vec<PopReq>,
        pushes: Vec<PushFrame>,
    },
    /// Halting transducer: consumes `prefix_pops` in order from top of incoming stack;
    /// if all `prefix_pops` succeed, fails at `error`.
    Halted {
        prefix_pops: Vec<PopReq>,
        error: CondError,
    },
}

impl Default for CondMaskMonoid {
    fn default() -> Self {
        Self::identity()
    }
}

impl CondMaskMonoid {
    /// Neutral identity element (`e * x == x == x * e`), corresponding to non-conditional lines.
    #[inline]
    pub const fn identity() -> Self {
        Self::Valid {
            pops: Vec::new(),
            pushes: Vec::new(),
        }
    }

    /// Construct the generator element for a single conditional directive.
    pub fn from_directive(dir: CondDirective) -> Self {
        match dir.kind {
            CondDirectiveKind::If | CondDirectiveKind::Ifdef | CondDirectiveKind::Ifndef => {
                Self::Valid {
                    pops: Vec::new(),
                    pushes: vec![PushFrame {
                        if_line: Some(dir.line),
                        directive_line: dir.line,
                        else_line: None,
                    }],
                }
            }
            CondDirectiveKind::Elif
            | CondDirectiveKind::Elifdef
            | CondDirectiveKind::Elifndef => Self::Valid {
                pops: vec![PopReq::NeedPreElse {
                    kind: BranchKind::Elif,
                    line: dir.line,
                }],
                pushes: vec![PushFrame {
                    if_line: None,
                    directive_line: dir.line,
                    else_line: None,
                }],
            },
            CondDirectiveKind::Else => Self::Valid {
                pops: vec![PopReq::NeedPreElse {
                    kind: BranchKind::Else,
                    line: dir.line,
                }],
                pushes: vec![PushFrame {
                    if_line: None,
                    directive_line: dir.line,
                    else_line: Some(dir.line),
                }],
            },
            CondDirectiveKind::Endif => Self::Valid {
                pops: vec![PopReq::Any { line: dir.line }],
                pushes: Vec::new(),
            },
        }
    }

    #[inline]
    fn check_match(frame: PushFrame, req: PopReq) -> Result<(), CondError> {
        match req {
            PopReq::Any { .. } => Ok(()),
            PopReq::NeedPreElse { kind, line } => {
                if let Some(prev_else) = frame.else_line {
                    match kind {
                        BranchKind::Elif => Err(CondError::ElifAfterElse {
                            else_line: prev_else,
                            elif_line: line,
                        }),
                        BranchKind::Else => Err(CondError::ElseAfterElse {
                            first_else_line: prev_else,
                            second_else_line: line,
                        }),
                    }
                } else {
                    Ok(())
                }
            }
        }
    }

    #[inline]
    fn underflow_error(req: PopReq) -> CondError {
        match req {
            PopReq::Any { line } => CondError::StrayEndif { line },
            PopReq::NeedPreElse {
                kind: BranchKind::Elif,
                line,
            } => CondError::StrayElif { line },
            PopReq::NeedPreElse {
                kind: BranchKind::Else,
                line,
            } => CondError::StrayElse { line },
        }
    }

    /// Associative monoid multiplication (`self * rhs`).
    pub fn combine(&self, rhs: &Self) -> Self {
        match self {
            Self::Halted {
                prefix_pops,
                error,
            } => Self::Halted {
                prefix_pops: prefix_pops.clone(),
                error: error.clone(),
            },
            Self::Valid {
                pops: pops_l,
                pushes: pushes_l,
            } => {
                let mut rem_pushes = pushes_l.clone();
                let mut out_pops = pops_l.clone();

                match rhs {
                    Self::Valid {
                        pops: pops_r,
                        pushes: pushes_r,
                    } => {
                        // Left frame consumed by the LAST pop of `rhs` (if it was matched at all):
                        // an inherited bottom frame of `rhs` continues exactly that group.
                        let mut last_matched: Option<PushFrame> = None;
                        for &req in pops_r {
                            if let Some(frame) = rem_pushes.pop() {
                                if let Err(err) = Self::check_match(frame, req) {
                                    return Self::Halted {
                                        prefix_pops: out_pops,
                                        error: err,
                                    };
                                }
                                last_matched = Some(frame);
                            } else {
                                out_pops.push(req);
                                last_matched = None;
                            }
                        }
                        rem_pushes.reserve(pushes_r.len());
                        for (idx, &pushed) in pushes_r.iter().enumerate() {
                            let mut frame = pushed;
                            if idx == 0
                                && frame.if_line.is_none()
                                && let Some(matched) = last_matched
                            {
                                // `#elif` / `#else` transition: keep the opening `#if` line of
                                // the matched left frame (itself possibly still inherited).
                                frame.if_line = matched.if_line;
                            }
                            rem_pushes.push(frame);
                        }
                        Self::Valid {
                            pops: out_pops,
                            pushes: rem_pushes,
                        }
                    }
                    Self::Halted {
                        prefix_pops: pops_r,
                        error: err_r,
                    } => {
                        for &req in pops_r {
                            if let Some(frame) = rem_pushes.pop() {
                                if let Err(err) = Self::check_match(frame, req) {
                                    return Self::Halted {
                                        prefix_pops: out_pops,
                                        error: err,
                                    };
                                }
                            } else {
                                out_pops.push(req);
                            }
                        }
                        Self::Halted {
                            prefix_pops: out_pops,
                            error: err_r.clone(),
                        }
                    }
                }
            }
        }
    }

    /// Anchor a reduced whole-file monoid value against an initially empty stack at BOF
    /// and assert zero unclosed frames remain at EOF.
    pub fn finalize(&self) -> Result<(), CondError> {
        match self {
            Self::Valid { pops, pushes } => {
                if let Some(&first_unmatched) = pops.first() {
                    return Err(Self::underflow_error(first_unmatched));
                }
                if let Some(unclosed) = pushes.first() {
                    // With no unmatched pops every frame's opening line is known; the fallback
                    // only guards hand-built elements that violate that invariant.
                    return Err(CondError::UnclosedConditional {
                        line: unclosed.if_line.unwrap_or(unclosed.directive_line),
                    });
                }
                Ok(())
            }
            Self::Halted {
                prefix_pops,
                error,
            } => {
                if let Some(&first_unmatched) = prefix_pops.first() {
                    return Err(Self::underflow_error(first_unmatched));
                }
                Err(error.clone())
            }
        }
    }

    /// Current conditional nesting depth if this prefix has no underflows or errors.
    pub fn active_depth(&self) -> Option<usize> {
        match self {
            Self::Valid { pops, pushes } if pops.is_empty() => Some(pushes.len()),
            _ => None,
        }
    }
}

impl Mul for CondMaskMonoid {
    type Output = CondMaskMonoid;

    #[inline]
    fn mul(self, rhs: CondMaskMonoid) -> Self::Output {
        self.combine(&rhs)
    }
}

impl Mul<&CondMaskMonoid> for &CondMaskMonoid {
    type Output = CondMaskMonoid;

    #[inline]
    fn mul(self, rhs: &CondMaskMonoid) -> Self::Output {
        self.combine(rhs)
    }
}

/// Inclusive sequential prefix scan over a slice of `CondMaskMonoid` elements.
///
/// Output element `i` equals `elements[0] * elements[1] * ... * elements[i]`.
pub fn sequential_cond_prefix_scan(elements: &[CondMaskMonoid]) -> Vec<CondMaskMonoid> {
    let mut out = Vec::with_capacity(elements.len());
    let mut acc = CondMaskMonoid::identity();
    for elem in elements {
        acc = acc.combine(elem);
        out.push(acc.clone());
    }
    out
}

/// Multi-threaded inclusive parallel prefix scan (two-phase chunked Blelloch/Hillis-Steele scan)
/// exploiting `CondMaskMonoid` associativity.
///
/// Produces bit-identical prefix products `out[i] = elements[0] * ... * elements[i]` to
/// [`sequential_cond_prefix_scan`] for any `workers >= 1`.
pub fn parallel_cond_prefix_scan(
    elements: &[CondMaskMonoid],
    workers: usize,
) -> Vec<CondMaskMonoid> {
    let n = elements.len();
    if n == 0 {
        return Vec::new();
    }
    let num_workers = workers.max(1).min(n);
    if num_workers <= 1 || n < 4 {
        return sequential_cond_prefix_scan(elements);
    }

    let chunk_size = n.div_ceil(num_workers);

    // Phase 1: Parallel local prefix scan within each chunk.
    let mut local_scans: Vec<Vec<CondMaskMonoid>> = thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in elements.chunks(chunk_size) {
            handles.push(s.spawn(move || sequential_cond_prefix_scan(chunk)));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("cond prefix scan worker panicked"))
            .collect()
    });

    // Phase 2: Sequential prefix scan over chunk totals (at most `num_workers` totals).
    let mut chunk_prefixes = Vec::with_capacity(local_scans.len());
    let mut carry = CondMaskMonoid::identity();
    for chunk_vec in &local_scans {
        chunk_prefixes.push(carry.clone());
        if let Some(last) = chunk_vec.last() {
            carry = carry.combine(last);
        }
    }

    // Phase 3: Parallel left-multiplication of each chunk's elements by its incoming carry.
    thread::scope(|s| {
        for (chunk_idx, (chunk_vec, prefix)) in local_scans
            .iter_mut()
            .zip(chunk_prefixes.iter())
            .enumerate()
        {
            if chunk_idx == 0 {
                continue;
            }
            s.spawn(move || {
                for elem in chunk_vec.iter_mut() {
                    *elem = prefix.combine(elem);
                }
            });
        }
    });

    let mut flat = Vec::with_capacity(n);
    for chunk_vec in local_scans {
        flat.extend(chunk_vec);
    }
    flat
}

/// Parallel associative reduction over a slice of `CondMaskMonoid` elements.
pub fn parallel_cond_reduce(elements: &[CondMaskMonoid], workers: usize) -> CondMaskMonoid {
    let n = elements.len();
    if n == 0 {
        return CondMaskMonoid::identity();
    }
    let num_workers = workers.max(1).min(n);
    if num_workers <= 1 || n < 4 {
        let mut acc = CondMaskMonoid::identity();
        for elem in elements {
            acc = acc.combine(elem);
        }
        return acc;
    }

    let chunk_size = n.div_ceil(num_workers);
    let partials: Vec<CondMaskMonoid> = thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in elements.chunks(chunk_size) {
            handles.push(s.spawn(move || {
                let mut acc = CondMaskMonoid::identity();
                for elem in chunk {
                    acc = acc.combine(elem);
                }
                acc
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("cond reduce worker panicked"))
            .collect()
    });

    let mut total = CondMaskMonoid::identity();
    for part in &partials {
        total = total.combine(part);
    }
    total
}

/// Validate conditional nesting via [`CondMaskMonoid`] and construct an `O(1)` jump table over a
/// file's `total_items` logical items.
///
/// For every item index `idx` holding `#if*`, `#elif*`, or `#else`, `jump_table[idx]` is
/// `Some(next_idx)` pointing to the immediately following sibling `#elif*`, `#else`, or closing
/// `#endif` of the same conditional group.
pub fn build_cond_jump_table(
    total_items: usize,
    directives: &[(usize, CondDirective)],
) -> Result<(CondMaskMonoid, Vec<Option<usize>>), CondError> {
    let mut monoid = CondMaskMonoid::identity();
    for &(_, dir) in directives {
        monoid = monoid.combine(&CondMaskMonoid::from_directive(dir));
    }
    monoid.finalize()?;

    let mut jump_table = vec![None; total_items];
    // Stack holds the item index of the active opener/branch (`#if*`, `#elif*`, or `#else`)
    // waiting to be linked to its next sibling or closing `#endif`.
    let mut open_chain_heads: Vec<usize> = Vec::new();

    for &(item_idx, dir) in directives {
        match dir.kind {
            CondDirectiveKind::If | CondDirectiveKind::Ifdef | CondDirectiveKind::Ifndef => {
                open_chain_heads.push(item_idx);
            }
            CondDirectiveKind::Elif
            | CondDirectiveKind::Elifdef
            | CondDirectiveKind::Elifndef
            | CondDirectiveKind::Else => {
                if let Some(prev_idx) = open_chain_heads.pop() {
                    jump_table[prev_idx] = Some(item_idx);
                }
                open_chain_heads.push(item_idx);
            }
            CondDirectiveKind::Endif => {
                if let Some(prev_idx) = open_chain_heads.pop() {
                    jump_table[prev_idx] = Some(item_idx);
                }
            }
        }
    }

    Ok((monoid, jump_table))
}

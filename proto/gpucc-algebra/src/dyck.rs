//! Delimiter nesting and preprocessor conditional-mask monoids (RFC-0001 §3.2).
//!
//! [`BicyclicDyck`] and [`ProductBicyclic`] count unmatched delimiters on CPU or GPU.
//! [`DyckMonoid`] also checks that matched delimiters have the same kind, at arbitrary depth.

use crate::{CopyMonoid, Monoid};

/// 8-byte aligned associative bicyclic monoid `(closes, opens)` (`<p, q | p q = 1>` normal form
/// `q^closes p^opens`) for Pass 2 delimiter nesting depth (`(`, `{`, `[` vs `)`, `}`, `]`) and
/// preprocessor `#if...#endif` tree scans.
///
/// Exact SPIR-V 1.6 `PhysicalStorageBuffer64` ABI layout (`BicyclicDyckMem`):
/// - byte offset 0: `closes: u32`
/// - byte offset 4: `opens: u32`
///
/// # Algebraic Associativity Domain
/// Over $\mathbb{N} \times \mathbb{N}$, `(a, b) * (c, d) = (a + c - min(b, c), d + b - min(b, c))` is
/// the free bicyclic monoid. In 32-bit hardware registers, `BicyclicDyck::combine` is strictly
/// associative over $\sum \text{closes} \le \text{u32::MAX} \land \sum \text{opens} \le \text{u32::MAX}$
/// and matches SPIR-V `GLSL.std.450` `UMin` + `OpIAdd` + `OpISub` bit-for-bit.
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct BicyclicDyck {
    /// Unmatched closing delimiters facing left (`a`).
    pub closes: u32,
    /// Unmatched opening delimiters facing right (`b`).
    pub opens: u32,
}

const _: () = assert!(core::mem::size_of::<BicyclicDyck>() == 8);
const _: () = assert!(core::mem::align_of::<BicyclicDyck>() == 8);
const _: () = assert!(core::mem::offset_of!(BicyclicDyck, closes) == 0);
const _: () = assert!(core::mem::offset_of!(BicyclicDyck, opens) == 4);

/// Alias used by `gpucc-ir::dyck`.
pub type Bicyclic = BicyclicDyck;

impl BicyclicDyck {
    pub const IDENTITY: Self = Self {
        closes: 0,
        opens: 0,
    };
    pub const NEUTRAL: Self = Self::IDENTITY;
    pub const OPEN: Self = Self {
        closes: 0,
        opens: 1,
    };
    pub const CLOSE: Self = Self {
        closes: 1,
        opens: 0,
    };

    #[inline(always)]
    pub const fn new(closes: u32, opens: u32) -> Self {
        Self { closes, opens }
    }

    /// Map an ASCII delimiter byte (`(`, `[`, `{` -> `OPEN`; `)`, `]`, `}` -> `CLOSE`) into the bicyclic monoid.
    #[inline(always)]
    pub const fn from_ascii_delimiter(b: u8) -> Self {
        match b {
            b'(' | b'[' | b'{' => Self::OPEN,
            b')' | b']' | b'}' => Self::CLOSE,
            _ => Self::NEUTRAL,
        }
    }

    /// True iff all delimiters in the scanned span cancelled cleanly (`closes == 0 && opens == 0`).
    #[inline(always)]
    pub const fn is_balanced(self) -> bool {
        self.closes == 0 && self.opens == 0
    }

    /// Return valid nesting depth `Some(opens)` if no unmatched close has occurred (`closes == 0`),
    /// or `None` if an unmatched closing delimiter underflowed the prefix.
    #[inline(always)]
    pub const fn net_depth(self) -> Option<u32> {
        if self.closes == 0 {
            Some(self.opens)
        } else {
            None
        }
    }

    /// TU boundary element `(closes = preceding_tu_len, opens = 0)`. A TU of `preceding_tu_len`
    /// bytes leaves at most that many unmatched opens, so composing this after it always leaves
    /// `opens == 0` for the next TU.
    #[inline(always)]
    pub const fn tu_boundary_drain(preceding_tu_len: u32) -> Self {
        Self::new(preceding_tu_len, 0)
    }

    /// Diagram-order composition `self ⊗ rhs`, usable in `const` contexts.
    #[inline(always)]
    pub const fn combine_const(self, rhs: Self) -> Self {
        let matched = if self.opens < rhs.closes {
            self.opens
        } else {
            rhs.closes
        };
        Self {
            closes: self.closes.wrapping_add(rhs.closes).wrapping_sub(matched),
            opens: rhs.opens.wrapping_add(self.opens).wrapping_sub(matched),
        }
    }
}

impl Monoid for BicyclicDyck {
    #[inline(always)]
    fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline(always)]
    fn combine(&self, other: &Self) -> Self {
        self.combine_const(*other)
    }

    #[inline(always)]
    fn as_bicyclic_dyck_slice(items: &[Self]) -> Option<&[BicyclicDyck]> {
        Some(items)
    }
}

impl CopyMonoid for BicyclicDyck {
    const IDENTITY: Self = Self::IDENTITY;
}

/// 24-byte `#[repr(C, align(8))]` direct product of 3 [`BicyclicDyck`] monoids tracking
/// `{}`, `()`, and `[]` delimiter balance independently.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ProductBicyclic(pub [BicyclicDyck; 3]);

const _: () = assert!(core::mem::size_of::<ProductBicyclic>() == 24);
const _: () = assert!(core::mem::align_of::<ProductBicyclic>() == 8);

impl ProductBicyclic {
    pub const IDENTITY: Self = Self([BicyclicDyck::IDENTITY; 3]);

    #[inline(always)]
    pub const fn combine_const(self, rhs: Self) -> Self {
        Self([
            self.0[0].combine_const(rhs.0[0]),
            self.0[1].combine_const(rhs.0[1]),
            self.0[2].combine_const(rhs.0[2]),
        ])
    }
}

impl Monoid for ProductBicyclic {
    #[inline(always)]
    fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline(always)]
    fn combine(&self, other: &Self) -> Self {
        self.combine_const(*other)
    }

    #[inline(always)]
    fn as_product_bicyclic_slice(items: &[Self]) -> Option<&[ProductBicyclic]> {
        Some(items)
    }
}

impl CopyMonoid for ProductBicyclic {
    const IDENTITY: Self = Self::IDENTITY;
}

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
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Brace,
            1 => Self::Paren,
            _ => Self::Bracket,
        }
    }
}

/// Compact sequence of 2-bit `DelimKind` tags: stores up to 64 levels inline in `u128`
/// with zero heap allocation, spilling into `overflow` only if nesting depth exceeds 64.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TagSeq {
    len: usize,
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
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn get(&self, idx: usize) -> DelimKind {
        assert!(idx < self.len());
        if idx < Self::INLINE_CAP {
            let bits = ((self.inline >> (idx * 2)) & 0b11) as u8;
            DelimKind::from_u8(bits)
        } else {
            self.overflow[idx - Self::INLINE_CAP]
        }
    }

    #[inline]
    pub fn push(&mut self, k: DelimKind) {
        let idx = self.len;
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
            // Keep unused bits zero for subsequent pushes and structural equality.
            self.inline &= (1u128 << (new_len * 2)) - 1;
        } else {
            self.overflow.truncate(new_len - Self::INLINE_CAP);
        }
        self.len = new_len;
    }

    pub fn extend_slice_from(&mut self, other: &Self, start: usize) {
        for idx in start..other.len() {
            self.push(other.get(idx));
        }
    }
}

/// Tagged Dyck monoid (polycyclic monoid `P₃`). A reduced word consists of unmatched
/// closes followed by unmatched opens, both in source order. Adjacent open/close pairs
/// of the same kind cancel; a different kind produces the absorbing `Mismatch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DyckMonoid {
    Valid { closes: TagSeq, opens: TagSeq },
    Mismatch,
}

impl DyckMonoid {
    pub fn open(kind: DelimKind) -> Self {
        Self::Valid {
            closes: TagSeq::new(),
            opens: TagSeq::singleton(kind),
        }
    }

    pub fn close(kind: DelimKind) -> Self {
        Self::Valid {
            closes: TagSeq::singleton(kind),
            opens: TagSeq::new(),
        }
    }

    /// Forget delimiter kinds. A mismatch or a count outside the `u32` wire domain
    /// has no [`Bicyclic`] representation.
    pub fn bicyclic_projection(&self) -> Option<Bicyclic> {
        match self {
            Self::Valid { closes, opens } => Some(Bicyclic {
                closes: closes.len().try_into().ok()?,
                opens: opens.len().try_into().ok()?,
            }),
            Self::Mismatch => None,
        }
    }
}

impl Monoid for DyckMonoid {
    fn identity() -> Self {
        Self::Valid {
            closes: TagSeq::new(),
            opens: TagSeq::new(),
        }
    }

    fn combine(&self, other: &Self) -> Self {
        let (
            Self::Valid {
                closes: left_closes,
                opens: left_opens,
            },
            Self::Valid {
                closes: right_closes,
                opens: right_opens,
            },
        ) = (self, other)
        else {
            return Self::Mismatch;
        };

        // Only pairs across the join can cancel, from the inside out.
        let cancel = left_opens.len().min(right_closes.len());
        for i in 0..cancel {
            if left_opens.get(left_opens.len() - 1 - i) != right_closes.get(i) {
                return Self::Mismatch;
            }
        }

        let mut closes = left_closes.clone();
        closes.extend_slice_from(right_closes, cancel);
        let opens = if cancel == left_opens.len() {
            right_opens.clone()
        } else {
            let mut remaining = left_opens.clone();
            remaining.truncate(left_opens.len() - cancel);
            remaining.extend_slice_from(right_opens, 0);
            remaining
        };
        Self::Valid { closes, opens }
    }
}

/// Per-level 3-state conditional compilation automaton state for [`CondMaskMonoid`]:
/// - [`CondLevelState::Active`] (`0`): level is neutral (outside `#if..#endif`) or inside its active taken branch.
/// - [`CondLevelState::Waiting`] (`1`): level entered `#if 0` (and any `#elif 0`s); no branch taken yet.
/// - [`CondLevelState::Done`] (`2`): an earlier branch at this level was already taken, so subsequent
///   `#elif` / `#else` branches at this level are skipped until `#endif`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CondLevelState {
    #[default]
    Active = 0,
    Waiting = 1,
    Done = 2,
}

/// Depth-annotated preprocessor conditional directive operation for [`CondMaskMonoid`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CondDirectiveOp {
    /// `#if` / `#ifdef` / `#ifndef` entering nesting `depth` (`0..42`) with evaluated `active` truth.
    EnterIf { depth: u8, active: bool },
    /// `#elif` / `#elifdef` / `#elifndef` at nesting `depth` (`0..42`): activates iff `active` is
    /// true **and** no earlier branch at `depth` was already taken.
    Elif { depth: u8, active: bool },
    /// `#else` at nesting `depth` (`0..42`): activates iff no earlier branch at `depth` was taken.
    Else { depth: u8 },
    /// Branch switch alias at nesting `depth` (`0..42`), equivalent to [`Self::Elif`].
    SwitchBranch { depth: u8, active: bool },
    /// `#endif` exiting nesting `depth` (`0..42`), restoring level `depth` to [`CondLevelState::Active`].
    ExitEndif { depth: u8 },
}

/// 16-byte `#[repr(C, align(16))]` preprocessor conditional `#if..#elif..#else..#endif` transfer
/// endomorphism monoid across **42 independent nesting levels** (`depth = 0..42`, 3 bits per level:
/// 21 levels in `lo` bits `0..63`, 21 levels in `hi` bits `0..63`, plus sticky overflow bit 63).
///
/// Every 3-bit lane `0..=7` bijectively encodes a distinct endomorphism in the closed 8-element
/// transformation monoid $M_8 \subset \text{End}(\{\text{Active}, \text{Waiting}, \text{Done}\})$:
/// - `0` (`0b000`): `Id`           — `(A -> A, W -> W, D -> D)` (plain code / identity)
/// - `1` (`0b001`): `ConstA`       — `(A -> A, W -> A, D -> A)` (`#if 1`, `#endif`)
/// - `2` (`0b010`): `ConstW`       — `(A -> W, W -> W, D -> W)` (`#if 0`)
/// - `3` (`0b011`): `ConstD`       — `(A -> D, W -> D, D -> D)` (locked skipped branch)
/// - `4` (`0b100`): `Elif0`        — `(A -> D, W -> W, D -> D)` (`#elif 0`)
/// - `5` (`0b101`): `Elif1`        — `(A -> D, W -> A, D -> D)` (`#elif 1`, `#else`)
/// - `6` (`0b110`): `ClearDone`    — `(A -> A, W -> W, D -> A)`
/// - `7` (`0b111`): `FlipWaitDone` — `(A -> A, W -> D, D -> A)`
///
/// Because `0..=7` is bijective with $M_8$ (`0 = Id`) and bit 63 composes via bitwise OR (`0 = Id`),
/// `(a.combine(&b)).combine(&c) == a.combine(&b.combine(&c))` and `IDENTITY.combine(&a) == a == a.combine(&IDENTITY)`
/// hold **universally across 100% of all $2^{128}$ bit patterns** of `CondMaskMonoid`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CondMaskMonoid {
    pub lo: u64,
    pub hi: u64,
}

const _: () = assert!(core::mem::size_of::<CondMaskMonoid>() == 16);
const _: () = assert!(core::mem::align_of::<CondMaskMonoid>() == 16);
const _: () = assert!(core::mem::offset_of!(CondMaskMonoid, lo) == 0);
const _: () = assert!(core::mem::offset_of!(CondMaskMonoid, hi) == 8);

const COND_LANE_BIT0_MASK: u64 = 0x1249_2492_4924_9249; // bit 0 of each of the 21 3-bit lanes (bits 0..63)
const COND_WORD_HIGH_BIT: u64 = 1u64 << 63;

impl CondMaskMonoid {
    pub const IDENTITY: Self = Self { lo: 0, hi: 0 };

    /// Number of conditional `#if` nesting levels tracked inline without bit aliasing (`0..42`).
    pub const MAX_INLINE_DEPTH: u8 = 42;

    #[inline(always)]
    pub const fn new(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    #[inline(always)]
    const fn with_lane_code(depth: u8, code: u64) -> Self {
        if depth < 21 {
            Self {
                lo: (code & 0b111) << ((depth as u32) * 3),
                hi: 0,
            }
        } else if depth < Self::MAX_INLINE_DEPTH {
            Self {
                lo: 0,
                hi: (code & 0b111) << (((depth - 21) as u32) * 3),
            }
        } else {
            // Never alias onto outer levels 0..42; record sticky depth-overflow bit instead.
            Self {
                lo: 0,
                hi: COND_WORD_HIGH_BIT,
            }
        }
    }

    /// Build a generator element for a conditional directive at nesting `depth` (`0..42`).
    #[inline(always)]
    pub const fn from_op(op: CondDirectiveOp) -> Self {
        match op {
            CondDirectiveOp::EnterIf { depth, active } => {
                Self::with_lane_code(depth, if active { 1 } else { 2 })
            }
            CondDirectiveOp::Elif { depth, active }
            | CondDirectiveOp::SwitchBranch { depth, active } => {
                Self::with_lane_code(depth, if active { 5 } else { 4 })
            }
            CondDirectiveOp::Else { depth } => Self::with_lane_code(depth, 5),
            CondDirectiveOp::ExitEndif { depth } => Self::with_lane_code(depth, 1),
        }
    }

    #[inline(always)]
    pub const fn if_branch(depth: u8, active: bool) -> Self {
        Self::from_op(CondDirectiveOp::EnterIf { depth, active })
    }

    #[inline(always)]
    pub const fn elif_branch(depth: u8, active: bool) -> Self {
        Self::from_op(CondDirectiveOp::Elif { depth, active })
    }

    #[inline(always)]
    pub const fn else_branch(depth: u8) -> Self {
        Self::from_op(CondDirectiveOp::Else { depth })
    }

    #[inline(always)]
    pub const fn endif_branch(depth: u8) -> Self {
        Self::from_op(CondDirectiveOp::ExitEndif { depth })
    }

    /// Extract the 3-bit $M_8$ endomorphism code (`0..=7`) for nesting `depth` (`0..42`).
    #[inline(always)]
    pub const fn lane_code(self, depth: u8) -> Option<u8> {
        if depth < 21 {
            Some(((self.lo >> ((depth as u32) * 3)) & 0b111) as u8)
        } else if depth < Self::MAX_INLINE_DEPTH {
            Some(((self.hi >> (((depth - 21) as u32) * 3)) & 0b111) as u8)
        } else {
            None
        }
    }

    /// Evaluate the 3-bit $M_8$ endomorphism `code` (`0..=7`) on a single [`CondLevelState`].
    #[inline(always)]
    pub const fn eval_code(code: u8, state: CondLevelState) -> CondLevelState {
        use CondLevelState::{Active as A, Done as D, Waiting as W};
        match (code & 0b111, state) {
            (0, s) => s,
            (1, _) => A,
            (2, _) => W,
            (3, _) => D,
            (4, W) => W,
            (4, _) => D,
            (5, W) => A,
            (5, _) => D,
            (6, W) => W,
            (6, _) => A,
            (_, W) => D,
            (_, _) => A,
        }
    }

    /// Evaluate this transfer at nesting `depth` (`0..42`) on `incoming` state.
    #[inline(always)]
    pub const fn eval_level(self, depth: u8, incoming: CondLevelState) -> Option<CondLevelState> {
        match self.lane_code(depth) {
            Some(code) => Some(Self::eval_code(code, incoming)),
            None => None,
        }
    }

    /// True iff any directive had `depth >= 42` (or `hi` bit 63 was set).
    #[inline(always)]
    pub const fn has_depth_overflow(self) -> bool {
        (self.hi & COND_WORD_HIGH_BIT) != 0
    }

    /// Checked active-line query from BOF (all 42 levels initially [`CondLevelState::Active`]);
    /// returns `None` if `depth >= 42` overflowed the 42-level inline fast-path.
    #[inline(always)]
    pub const fn is_active_checked(self) -> Option<bool> {
        if self.has_depth_overflow() {
            return None;
        }
        // From initial state `A`, `eval_code(c, A) == A` holds iff `c in {0, 1, 6, 7}`, i.e. `(b2 ^ b1) == 0`.
        let lo_inactive = ((self.lo >> 2) ^ (self.lo >> 1)) & COND_LANE_BIT0_MASK;
        let hi_inactive = ((self.hi >> 2) ^ (self.hi >> 1)) & COND_LANE_BIT0_MASK;
        Some((lo_inactive | hi_inactive) == 0)
    }

    /// True iff no `depth >= 42` overflow occurred and every conditional nesting level `0..42`
    /// evaluates to [`CondLevelState::Active`] from BOF.
    #[inline(always)]
    pub const fn is_active(self) -> bool {
        matches!(self.is_active_checked(), Some(true))
    }

    /// Branchless 21-lane 64-bit SWAR composition in $M_8^{21} \times (\{0, 1\}, \mid)$.
    #[inline(always)]
    const fn combine_word_swar(l: u64, r: u64) -> u64 {
        let m0 = COND_LANE_BIT0_MASK;
        let x0 = l & m0;
        let x1 = (l >> 1) & m0;
        let x2 = (l >> 2) & m0;
        let y0 = r & m0;
        let y1 = (r >> 1) & m0;
        let y2 = (r >> 2) & m0;

        let y_zero = !(y2 | y1 | y0) & m0;
        let x_is_2 = !x2 & x1 & !x0 & m0;
        let c_odd = y2 & x0;
        let c_two = y2 & x_is_2;
        let c_passthru_y = !y_zero & !c_odd & !c_two & m0;

        let z0 = (y_zero & x0) | c_odd | (c_two & y0) | (c_passthru_y & y0);
        let z1 = (y_zero & x1) | (c_odd & !y1) | (c_two & (!y0 | y1)) | (c_passthru_y & y1);
        let z2 = (y_zero & x2) | (c_passthru_y & y2);

        (z0 & m0) | ((z1 & m0) << 1) | ((z2 & m0) << 2) | ((l | r) & COND_WORD_HIGH_BIT)
    }

    /// Diagram-order composition `self ⊗ rhs` (`self` applied first, then `rhs`).
    #[inline(always)]
    pub const fn combine_const(self, rhs: Self) -> Self {
        Self {
            lo: Self::combine_word_swar(self.lo, rhs.lo),
            hi: Self::combine_word_swar(self.hi, rhs.hi),
        }
    }
}

// Compile-time exhaustive algebraic proof of M_8 endomorphism faithfulness, identity, and associativity.
const _: () = {
    use CondLevelState::{Active as A, Done as D, Waiting as W};
    let states = [A, W, D];
    let mut a = 0u8;
    while a < 8 {
        // Left & right identity
        assert!(CondMaskMonoid::combine_word_swar(0, a as u64) == a as u64);
        assert!(CondMaskMonoid::combine_word_swar(a as u64, 0) == a as u64);
        let mut b = 0u8;
        while b < 8 {
            let ab = CondMaskMonoid::combine_word_swar(a as u64, b as u64) as u8;
            // Faithfulness to End({A, W, D}): eval(ab, s) == eval(b, eval(a, s)) for all s
            let mut si = 0usize;
            while si < 3 {
                let s = states[si];
                let lhs = CondMaskMonoid::eval_code(ab, s) as u8;
                let rhs = CondMaskMonoid::eval_code(b, CondMaskMonoid::eval_code(a, s)) as u8;
                assert!(lhs == rhs);
                si += 1;
            }
            // Exhaustive 8^3 = 512 triple associativity
            let mut c = 0u8;
            while c < 8 {
                let lhs = CondMaskMonoid::combine_word_swar(ab as u64, c as u64);
                let bc = CondMaskMonoid::combine_word_swar(b as u64, c as u64);
                let rhs = CondMaskMonoid::combine_word_swar(a as u64, bc);
                assert!(lhs == rhs);
                c += 1;
            }
            b += 1;
        }
        a += 1;
    }
};

impl Monoid for CondMaskMonoid {
    #[inline(always)]
    fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline(always)]
    fn combine(&self, other: &Self) -> Self {
        self.combine_const(*other)
    }
}

impl CopyMonoid for CondMaskMonoid {
    const IDENTITY: Self = Self::IDENTITY;
}

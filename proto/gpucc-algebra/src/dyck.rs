//! `BicyclicDyck` (`Bicyclic`), `ProductBicyclic`, & `CondMaskMonoid`:
//! Canonical `#[repr(C)]` delimiter nesting and preprocessor conditional-mask monoids (RFC-0001 §3.2).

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

/// Depth-annotated preprocessor conditional directive operation for [`CondMaskMonoid`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CondDirectiveOp {
    /// `#if` / `#ifdef` / `#ifndef` entering nesting `depth` (`0..32`) with evaluated `active` truth.
    EnterIf { depth: u8, active: bool },
    /// `#elif` / `#elifdef` / `#elifndef` / `#else` updating branch truth at nesting `depth` (`0..32`).
    SwitchBranch { depth: u8, active: bool },
    /// `#endif` exiting nesting `depth` (`0..32`), restoring bit `depth` to `1`.
    ExitEndif { depth: u8 },
}

/// 16-byte `#[repr(C, align(16))]` preprocessor conditional `#if..#endif` nesting & 32-level
/// active-branch mask transfer monoid:
/// - `(closes, opens)` tracks exact `#if` / `#endif` bicyclic nesting balance,
/// - `(keep_mask, set_mask)` represents the exact boolean bitvector transfer
///   `M -> (M & keep_mask) | set_mask` across 32 conditional nesting levels (starting from
///   `u32::MAX`, a line is active iff all enclosing levels have bit `1`, i.e. `mask == u32::MAX`).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CondMaskMonoid {
    pub closes: u32,
    pub opens: u32,
    pub keep_mask: u32,
    pub set_mask: u32,
}

const _: () = assert!(core::mem::size_of::<CondMaskMonoid>() == 16);
const _: () = assert!(core::mem::align_of::<CondMaskMonoid>() == 16);
const _: () = assert!(core::mem::offset_of!(CondMaskMonoid, closes) == 0);
const _: () = assert!(core::mem::offset_of!(CondMaskMonoid, opens) == 4);
const _: () = assert!(core::mem::offset_of!(CondMaskMonoid, keep_mask) == 8);
const _: () = assert!(core::mem::offset_of!(CondMaskMonoid, set_mask) == 12);

impl Default for CondMaskMonoid {
    #[inline(always)]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl CondMaskMonoid {
    pub const IDENTITY: Self = Self {
        closes: 0,
        opens: 0,
        keep_mask: u32::MAX,
        set_mask: 0,
    };

    #[inline(always)]
    pub const fn new(closes: u32, opens: u32, keep_mask: u32, set_mask: u32) -> Self {
        Self {
            closes,
            opens,
            keep_mask,
            set_mask,
        }
    }

    /// Build a generator element for a conditional directive at nesting `depth` (`0..32`).
    #[inline(always)]
    pub const fn from_op(op: CondDirectiveOp) -> Self {
        match op {
            CondDirectiveOp::EnterIf { depth, active } => {
                let bit = 1u32 << ((depth & 31) as u32);
                Self {
                    closes: 0,
                    opens: 1,
                    keep_mask: !bit,
                    set_mask: if active { bit } else { 0 },
                }
            }
            CondDirectiveOp::SwitchBranch { depth, active } => {
                let bit = 1u32 << ((depth & 31) as u32);
                Self {
                    closes: 0,
                    opens: 0,
                    keep_mask: !bit,
                    set_mask: if active { bit } else { 0 },
                }
            }
            CondDirectiveOp::ExitEndif { depth } => {
                let bit = 1u32 << ((depth & 31) as u32);
                Self {
                    closes: 1,
                    opens: 0,
                    keep_mask: !bit,
                    set_mask: bit,
                }
            }
        }
    }

    #[inline(always)]
    pub const fn dyck(self) -> BicyclicDyck {
        BicyclicDyck {
            closes: self.closes,
            opens: self.opens,
        }
    }

    /// Evaluate the boolean bitmask transfer `(incoming_mask & keep_mask) | set_mask`.
    #[inline(always)]
    pub const fn apply_mask(self, incoming_mask: u32) -> u32 {
        (incoming_mask & self.keep_mask) | self.set_mask
    }

    /// True iff no unmatched `#endif` has occurred and every active conditional level evaluates true.
    #[inline(always)]
    pub const fn is_active(self) -> bool {
        self.closes == 0 && self.apply_mask(u32::MAX) == u32::MAX
    }

    #[inline(always)]
    pub const fn combine_const(self, rhs: Self) -> Self {
        let dyck = self.dyck().combine_const(rhs.dyck());
        Self {
            closes: dyck.closes,
            opens: dyck.opens,
            keep_mask: self.keep_mask & rhs.keep_mask,
            set_mask: (self.set_mask & rhs.keep_mask) | rhs.set_mask,
        }
    }
}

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

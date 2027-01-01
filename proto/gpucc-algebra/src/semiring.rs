//! Generic Closed Semirings, Kleene Algebras, Algebraic CFG Dataflow Engine, and
//! Compiler-Ready `#[repr(C)]` Transfer Semirings (`LivenessGenKill`, `KnownBitsEndo64`,
//! `ConstAffineEndo`).
//!
//! # Literature Foundations
//! - R. E. Tarjan (1981), *Fast Algorithms for Solving Path Problems*, JACM 28(3).
//! - G. A. Kildall (1973), *A Unified Approach to Global Program Optimization*, POPL '73.
//! - M. Sagiv, T. Reps, S. Horwitz (1996), *Precise Interprocedural Dataflow Analysis with
//!   Applications to Constant Propagation*, TCS 167.
//! - S. Dolan (2013), *Fun with Semirings: A Functional Pearl on the Abuse of Linear Algebra*,
//!   ICFP '13.
//! - Z. Kincaid, J. Breck, A. F. Boroujeni, T. Reps (2017/2018), *Compositional Recurrence
//!   Analysis Revisited* (PLDI '17) & *Algebraic Program Analysis* (POPL '18 / CAV '21).

use crate::{
    ComputeBackend, CopyMonoid, LivenessGenKill, LivenessTransfer, Monoid, Opposite, VRegBitSet,
    invert_odd_u64,
};

// ============================================================================
// 1. Core Algebraic Traits: JoinSemilattice, Semiring, StarSemiring & Action
// ============================================================================

/// An idempotent, commutative, associative join-semilattice `(L, bottom, join)`:
/// - `bottom().join(&x) == x == x.join(&bottom())`
/// - `x.join(&y) == y.join(&x)`
/// - `x.join(&x) == x`
/// - `x.join(&y).join(&z) == x.join(&y.join(&z))`
pub trait JoinSemilattice: Clone + Eq + 'static {
    /// Least element $\bot$ (unreachable / empty information).
    fn bottom() -> Self;

    /// Least upper bound $x \sqcup y$ (control-flow merge).
    fn join(&self, other: &Self) -> Self;

    /// In-place join returning `true` iff `self` strictly advanced (`new != old`).
    #[inline]
    fn join_assign(&mut self, other: &Self) -> bool {
        let merged = self.join(other);
        if merged != *self {
            *self = merged;
            true
        } else {
            false
        }
    }
}

/// An algebraic semiring `(S, zero, one, add, mul)` for path/dataflow summaries:
/// - `(S, add, zero)` is a commutative monoid ($\oplus$ path-merge, `zero()` = $\oplus$-identity
///   and $\otimes$-annihilator).
/// - `(S, mul, one)` is a monoid ($\otimes$ sequential composition in diagram/execution order:
///   `self` executes first, `other` executes second).
/// - `mul` distributes both left and right over `add`:
///   - `a.mul(&b.add(&c)) == a.mul(&b).add(&a.mul(&c))`
///   - `a.add(&b).mul(&c) == a.mul(&c).add(&b.mul(&c))`
pub trait Semiring: Clone + Eq + 'static {
    /// Additive identity $\mathbf{0}$ (unreachable / empty set of paths).
    fn zero() -> Self;

    /// Multiplicative identity $\mathbf{1}$ (empty / no-op execution path).
    fn one() -> Self;

    /// Path merge $a \oplus b$.
    fn add(&self, other: &Self) -> Self;

    /// Diagram-order sequential composition $a \otimes b$ (`self` first, then `other`).
    fn mul(&self, other: &Self) -> Self;

    #[inline]
    fn is_zero(&self) -> bool {
        *self == Self::zero()
    }

    #[inline]
    fn is_one(&self) -> bool {
        *self == Self::one()
    }
}

/// Closed / Kleene star semiring `(S, zero, one, add, mul, star)` supporting loop closure:
/// - Left unfolding: `1 ⊕ (x ⊗ x*) == x*`
/// - Right unfolding: `1 ⊕ (x* ⊗ x) == x*`
/// - Plus closure (`1+` loop trips): `x+ == x ⊗ x*`
pub trait StarSemiring: Semiring {
    /// 0-or-more trip Kleene closure $x^* = \bigoplus_{k \ge 0} x^k$.
    fn star(&self) -> Self;

    /// 1-or-more trip Kleene-plus closure $x^+ = x \otimes x^*$.
    #[inline]
    fn plus(&self) -> Self {
        self.mul(&self.star())
    }
}

/// Diagram-order semiring action of transfer summaries `S` on abstract dataflow states `D`:
/// - `act(&S::one(), &d) == d`
/// - `act(&S::zero(), &d) == D::bottom()`
/// - `act(&s, &D::bottom()) == D::bottom()`
/// - `act(&s1.mul(&s2), &d) == act(&s2, &act(&s1, &d))` (`s1` executes before `s2`)
/// - `act(&s1.add(&s2), &d) == act(&s1, &d).join(&act(&s2, &d))`
/// - `act(&s, &d1.join(&d2)) == act(&s, &d1).join(&act(&s, &d2))`
pub trait SemiringAction<S: Semiring>: JoinSemilattice {
    /// Propagate abstract state `state` across transfer summary `transfer`.
    fn act(transfer: &S, state: &Self) -> Self;
}

// ============================================================================
// 2. Monoid & Dual Adapters (`MulMonoid`, `AddMonoid`, `Opposite`, `WithZero`)
// ============================================================================

/// Multiplicative monoid adapter `(S, S::one(), S::mul)` allowing any straight-line instruction
/// sequence over `S: Semiring` to reduce in $O(\log N)$ parallel depth via [`ComputeBackend`].
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MulMonoid<S>(pub S);

impl<S> Monoid for MulMonoid<S>
where
    S: Semiring + core::fmt::Debug + Send + Sync,
{
    #[inline]
    fn identity() -> Self {
        Self(S::one())
    }

    #[inline]
    fn combine(&self, other: &Self) -> Self {
        Self(self.0.mul(&other.0))
    }
}

/// Additive monoid adapter `(S, S::zero(), S::add)` for parallel path-merge reductions.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AddMonoid<S>(pub S);

impl<S> Monoid for AddMonoid<S>
where
    S: Semiring + core::fmt::Debug + Send + Sync,
{
    #[inline]
    fn identity() -> Self {
        Self(S::zero())
    }

    #[inline]
    fn combine(&self, other: &Self) -> Self {
        Self(self.0.add(&other.0))
    }
}

/// Opposite semiring `Opposite<S>`: reverses sequential multiplication (`a ⊗^op b = b ⊗ a`)
/// while preserving `zero`, `one`, `add`, and `star`, turning backward dataflow propagation
/// along reversed CFG edges into standard forward semiring propagation.
impl<S: JoinSemilattice> JoinSemilattice for Opposite<S> {
    #[inline]
    fn bottom() -> Self {
        Self(S::bottom())
    }

    #[inline]
    fn join(&self, other: &Self) -> Self {
        Self(self.0.join(&other.0))
    }
}

impl<S: Semiring> Semiring for Opposite<S> {
    #[inline]
    fn zero() -> Self {
        Self(S::zero())
    }

    #[inline]
    fn one() -> Self {
        Self(S::one())
    }

    #[inline]
    fn add(&self, other: &Self) -> Self {
        Self(self.0.add(&other.0))
    }

    #[inline]
    fn mul(&self, other: &Self) -> Self {
        Self(other.0.mul(&self.0))
    }
}

impl<S: StarSemiring> StarSemiring for Opposite<S> {
    #[inline]
    fn star(&self) -> Self {
        Self(self.0.star())
    }

    #[inline]
    fn plus(&self) -> Self {
        Self(self.0.star().mul(&self.0))
    }
}

/// `#[repr(C)]` strict two-sided unreachable-path zero lift $S_0 = S \sqcup \{\mathbf{0}\}$.
///
/// Adjoins an explicit disjoint `Zero` (unreachable / absent CFG edge) to any transfer algebra
/// `S` (such as [`LivenessGenKill`] or [`LivenessTransfer`], whose native `(0, !0)` kill-all
/// element preserves upstream `gen_use` on right-multiplication), guaranteeing strict two-sided
/// annihilation `Zero ⊗ x == Zero == x ⊗ Zero` for Kleene matrix elimination $A^*$.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WithZero<S> {
    Zero,
    Val(S),
}

impl<S> Default for WithZero<S> {
    #[inline]
    fn default() -> Self {
        Self::Zero
    }
}

impl<S: Semiring> JoinSemilattice for WithZero<S> {
    #[inline]
    fn bottom() -> Self {
        Self::Zero
    }

    #[inline]
    fn join(&self, other: &Self) -> Self {
        self.add(other)
    }
}

impl<S: Semiring> Semiring for WithZero<S> {
    #[inline]
    fn zero() -> Self {
        Self::Zero
    }

    #[inline]
    fn one() -> Self {
        Self::Val(S::one())
    }

    #[inline]
    fn add(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Zero, x) | (x, Self::Zero) => x.clone(),
            (Self::Val(a), Self::Val(b)) => Self::Val(a.add(b)),
        }
    }

    #[inline]
    fn mul(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Zero, _) | (_, Self::Zero) => Self::Zero,
            (Self::Val(a), Self::Val(b)) => Self::Val(a.mul(b)),
        }
    }
}

impl<S: StarSemiring> StarSemiring for WithZero<S> {
    #[inline]
    fn star(&self) -> Self {
        match self {
            Self::Zero => Self::Val(S::one()),
            Self::Val(x) => Self::Val(x.star()),
        }
    }

    #[inline]
    fn plus(&self) -> Self {
        match self {
            Self::Zero => Self::Zero,
            Self::Val(x) => Self::Val(x.plus()),
        }
    }
}

impl<S> Monoid for WithZero<S>
where
    S: Semiring + core::fmt::Debug + Send + Sync,
{
    #[inline]
    fn identity() -> Self {
        Self::one()
    }

    #[inline]
    fn combine(&self, other: &Self) -> Self {
        self.mul(other)
    }
}

/// Self-action wrapper allowing any idempotent `S: Semiring` to act on itself via `(zero, add, mul)`
/// (useful for computing single-source path summaries directly via `solve_forward_dataflow`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SelfAction<S>(pub S);

impl<S: Semiring> JoinSemilattice for SelfAction<S> {
    #[inline]
    fn bottom() -> Self {
        Self(S::zero())
    }

    #[inline]
    fn join(&self, other: &Self) -> Self {
        Self(self.0.add(&other.0))
    }
}

impl<S: Semiring> SemiringAction<S> for SelfAction<S> {
    #[inline]
    fn act(transfer: &S, state: &Self) -> Self {
        Self(state.0.mul(transfer))
    }
}

/// Parallel inclusive scan over a straight-line basic block or instruction sequence using
/// `S`'s multiplicative monoid `(S, one(), mul)` in $O(\log N)$ parallel depth.
pub fn scan_straight_line_inclusive<S, B>(insts: &[S], backend: &B) -> Vec<S>
where
    S: Semiring + core::fmt::Debug + Send + Sync,
    B: ComputeBackend,
{
    let wrapped: Vec<MulMonoid<S>> = backend.parallel_map(insts.len(), |i| MulMonoid(insts[i].clone()));
    let scanned = backend.inclusive_scan(&wrapped);
    backend.parallel_map(scanned.len(), |i| scanned[i].0.clone())
}

/// Parallel exclusive scan + total block summary over a straight-line instruction sequence.
pub fn scan_straight_line_exclusive<S, B>(insts: &[S], backend: &B) -> (Vec<S>, S)
where
    S: Semiring + core::fmt::Debug + Send + Sync,
    B: ComputeBackend,
{
    let wrapped: Vec<MulMonoid<S>> = backend.parallel_map(insts.len(), |i| MulMonoid(insts[i].clone()));
    let (prefixes, total) = backend.exclusive_scan_with_total(&wrapped);
    let out = backend.parallel_map(prefixes.len(), |i| prefixes[i].0.clone());
    (out, total.0)
}

/// Pre-reduce a flat slice of instructions partitioned by `(start, len)` basic-block spans
/// into per-block `S` transfer summaries via [`ComputeBackend`].
pub fn reduce_basic_blocks<S, B>(
    insts: &[S],
    block_spans: &[(usize, usize)],
    backend: &B,
) -> Vec<S>
where
    S: Semiring + core::fmt::Debug + Send + Sync,
    B: ComputeBackend,
{
    let wrapped: Vec<MulMonoid<S>> = backend.parallel_map(insts.len(), |i| MulMonoid(insts[i].clone()));
    block_spans
        .iter()
        .map(|&(start, len)| backend.reduce(&wrapped[start..start + len]).0)
        .collect()
}

// ============================================================================
// 3. Instantiation #1: `LivenessGenKill` & `LivenessTransfer` + Action Domains
// ============================================================================

impl JoinSemilattice for LivenessGenKill {
    #[inline(always)]
    fn bottom() -> Self {
        Self::ZERO
    }

    #[inline(always)]
    fn join(&self, other: &Self) -> Self {
        LivenessGenKill::join(*self, *other)
    }
}

impl Semiring for LivenessGenKill {
    #[inline(always)]
    fn zero() -> Self {
        Self::ZERO
    }

    #[inline(always)]
    fn one() -> Self {
        Self::ONE
    }

    #[inline(always)]
    fn add(&self, other: &Self) -> Self {
        LivenessGenKill::join(*self, *other)
    }

    /// Forward program-order composition (`self` executes before `other`):
    /// `(self ⊗ other).apply(live_out) == self.apply(other.apply(live_out))`.
    /// For backward CFG edge propagation (`succ -> pred`), wrap in [`Opposite`].
    #[inline(always)]
    fn mul(&self, other: &Self) -> Self {
        self.combine_const(*other)
    }
}

impl StarSemiring for LivenessGenKill {
    #[inline(always)]
    fn star(&self) -> Self {
        self.kleene_star()
    }

    #[inline(always)]
    fn plus(&self) -> Self {
        self.kleene_plus()
    }
}

impl JoinSemilattice for LivenessTransfer {
    #[inline]
    fn bottom() -> Self {
        Self::zero()
    }

    #[inline]
    fn join(&self, other: &Self) -> Self {
        LivenessTransfer::join(self, other)
    }
}

impl Semiring for LivenessTransfer {
    #[inline]
    fn zero() -> Self {
        Self {
            gen_use: VRegBitSet::empty(),
            kill_def: VRegBitSet::universe(),
        }
    }

    #[inline]
    fn one() -> Self {
        Self::identity()
    }

    #[inline]
    fn add(&self, other: &Self) -> Self {
        LivenessTransfer::join(self, other)
    }

    #[inline]
    fn mul(&self, other: &Self) -> Self {
        self.combine(other)
    }
}

impl StarSemiring for LivenessTransfer {
    #[inline]
    fn star(&self) -> Self {
        self.kleene_star()
    }

    #[inline]
    fn plus(&self) -> Self {
        self.kleene_plus()
    }
}

impl JoinSemilattice for VRegBitSet {
    #[inline]
    fn bottom() -> Self {
        Self::empty()
    }

    #[inline]
    fn join(&self, other: &Self) -> Self {
        self.bit_or(other)
    }
}

/// Homogeneous 64-slot liveness abstract state distinguishing `Unreached` ($\bot$, no path)
/// from `Live(0)` (a reachable exit point with $\emptyset$ live registers), making affine
/// `(Gen, Kill)` transfers strictly distributive join-morphisms (`MFP == MOP`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LivenessState64 {
    #[default]
    Unreached,
    Live(u64),
}

impl LivenessState64 {
    #[inline(always)]
    pub const fn live_bits(self) -> u64 {
        match self {
            Self::Unreached => 0,
            Self::Live(bits) => bits,
        }
    }
}

impl JoinSemilattice for LivenessState64 {
    #[inline(always)]
    fn bottom() -> Self {
        Self::Unreached
    }

    #[inline(always)]
    fn join(&self, other: &Self) -> Self {
        match (*self, *other) {
            (Self::Unreached, x) | (x, Self::Unreached) => x,
            (Self::Live(a), Self::Live(b)) => Self::Live(a | b),
        }
    }
}

/// Backward liveness action via `WithZero<Opposite<LivenessGenKill>>` (or `Opposite<WithZero<LivenessGenKill>>`).
impl SemiringAction<WithZero<Opposite<LivenessGenKill>>> for LivenessState64 {
    #[inline(always)]
    fn act(transfer: &WithZero<Opposite<LivenessGenKill>>, state: &Self) -> Self {
        match (transfer, *state) {
            (WithZero::Zero, _) | (_, Self::Unreached) => Self::Unreached,
            (WithZero::Val(Opposite(gk)), Self::Live(live_out)) => Self::Live(gk.apply(live_out)),
        }
    }
}

impl SemiringAction<Opposite<WithZero<LivenessGenKill>>> for LivenessState64 {
    #[inline(always)]
    fn act(transfer: &Opposite<WithZero<LivenessGenKill>>, state: &Self) -> Self {
        match (&transfer.0, *state) {
            (WithZero::Zero, _) | (_, Self::Unreached) => Self::Unreached,
            (WithZero::Val(gk), Self::Live(live_out)) => Self::Live(gk.apply(live_out)),
        }
    }
}

/// Arbitrary-width homogeneous liveness state for [`LivenessTransfer`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LivenessState {
    #[default]
    Unreached,
    Live(VRegBitSet),
}

impl LivenessState {
    #[inline]
    pub fn into_bitset(self) -> VRegBitSet {
        match self {
            Self::Unreached => VRegBitSet::empty(),
            Self::Live(bs) => bs,
        }
    }
}

impl JoinSemilattice for LivenessState {
    #[inline]
    fn bottom() -> Self {
        Self::Unreached
    }

    #[inline]
    fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Unreached, x) | (x, Self::Unreached) => x.clone(),
            (Self::Live(a), Self::Live(b)) => Self::Live(a.bit_or(b)),
        }
    }
}

impl SemiringAction<WithZero<Opposite<LivenessTransfer>>> for LivenessState {
    #[inline]
    fn act(transfer: &WithZero<Opposite<LivenessTransfer>>, state: &Self) -> Self {
        match (transfer, state) {
            (WithZero::Zero, _) | (_, Self::Unreached) => Self::Unreached,
            (WithZero::Val(Opposite(lt)), Self::Live(live_out)) => Self::Live(lt.apply(live_out)),
        }
    }
}

// ============================================================================
// 4. Instantiation #2: `KnownBitsEndo64` (`16 B`, `#[repr(C, align(16))]`)
//    & `KnownBits64` Lattice
// ============================================================================

/// 16-byte `#[repr(C, align(16))]` 4-valued abstract domain `(known_zeros, known_ones)`
/// (LLVM `KnownBits` lattice):
/// - Reachable states satisfy `(known_zeros & known_ones) == 0`:
///   - `(kz=1, ko=0)` => bit is guaranteed `0`
///   - `(kz=0, ko=1)` => bit is guaranteed `1`
///   - `(kz=0, ko=0)` => bit is unknown (`?` / $\top$)
/// - Unreachable $\bot$ is canonically `(u64::MAX, u64::MAX)`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct KnownBits64 {
    pub known_zeros: u64,
    pub known_ones: u64,
}

const _: () = assert!(core::mem::size_of::<KnownBits64>() == 16);
const _: () = assert!(core::mem::align_of::<KnownBits64>() == 16);
const _: () = assert!(core::mem::offset_of!(KnownBits64, known_zeros) == 0);
const _: () = assert!(core::mem::offset_of!(KnownBits64, known_ones) == 8);

impl Default for KnownBits64 {
    #[inline(always)]
    fn default() -> Self {
        Self::UNKNOWN
    }
}

impl KnownBits64 {
    /// Unreachable $\bot$ (`known_zeros = !0, known_ones = !0`).
    pub const BOTTOM: Self = Self {
        known_zeros: u64::MAX,
        known_ones: u64::MAX,
    };

    /// Most imprecise reachable value $\top$ (zero bits known).
    pub const UNKNOWN: Self = Self {
        known_zeros: 0,
        known_ones: 0,
    };

    #[inline(always)]
    pub const fn from_constant(c: u64) -> Self {
        Self {
            known_zeros: !c,
            known_ones: c,
        }
    }

    #[inline(always)]
    pub const fn try_new(known_zeros: u64, known_ones: u64) -> Option<Self> {
        if (known_zeros & known_ones) == 0 {
            Some(Self {
                known_zeros,
                known_ones,
            })
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn is_bottom(self) -> bool {
        (self.known_zeros & self.known_ones) != 0
    }

    #[inline(always)]
    pub const fn as_constant(self) -> Option<u64> {
        if !self.is_bottom() && (self.known_zeros | self.known_ones) == u64::MAX {
            Some(self.known_ones)
        } else {
            None
        }
    }

    /// Number of guaranteed contiguous low-order zero bits (`0..=64`, i.e.
    /// `known_zeros.trailing_ones()` == `(!known_zeros).trailing_zeros()`);
    /// `>= 6` proves 64-byte pointer alignment (`alignas(64)`)!
    #[inline(always)]
    pub const fn min_alignment_log2(self) -> u32 {
        self.known_zeros.trailing_ones()
    }

    /// True iff `align` is a power of two and every bit below `align` is guaranteed zero.
    #[inline(always)]
    pub const fn proves_alignment(self, align: u64) -> bool {
        align.is_power_of_two() && (self.known_zeros & (align - 1)) == (align - 1)
    }

    /// Sign-bit proof: true iff bit 63 is guaranteed `0` (signed value `>= 0`).
    #[inline(always)]
    pub const fn is_known_non_negative(self) -> bool {
        (self.known_zeros & (1u64 << 63)) != 0
    }

    /// Sign-bit proof: true iff reachable and bit 63 is guaranteed `1` (signed value `< 0`).
    #[inline(always)]
    pub const fn is_known_negative(self) -> bool {
        !self.is_bottom() && (self.known_ones & (1u64 << 63)) != 0
    }

    /// Lattice join $a \sqcup b$ (retains bits known identically on both paths).
    #[inline(always)]
    pub const fn join_const(self, rhs: Self) -> Self {
        if self.is_bottom() {
            return rhs;
        }
        if rhs.is_bottom() {
            return self;
        }
        Self {
            known_zeros: self.known_zeros & rhs.known_zeros,
            known_ones: self.known_ones & rhs.known_ones,
        }
    }

    /// Lattice meet $a \sqcap b$ (refines information from conjunctive facts; collapses to
    /// [`Self::BOTTOM`] on conflicting bits).
    #[inline(always)]
    pub const fn meet_const(self, rhs: Self) -> Self {
        let kz = self.known_zeros | rhs.known_zeros;
        let ko = self.known_ones | rhs.known_ones;
        if (kz & ko) != 0 {
            Self::BOTTOM
        } else {
            Self {
                known_zeros: kz,
                known_ones: ko,
            }
        }
    }
}

impl JoinSemilattice for KnownBits64 {
    #[inline(always)]
    fn bottom() -> Self {
        Self::BOTTOM
    }

    #[inline(always)]
    fn join(&self, other: &Self) -> Self {
        self.join_const(*other)
    }
}

/// 16-byte `#[repr(C, align(16))]` 64-lane SWAR bitwise transfer endomorphism monoid & closed
/// star-semiring:
/// $$f(x) \;=\; (x \mathbin{\&} \text{and\_mask}) \mathbin{|} \text{or\_mask}.$$
///
/// Exact SPIR-V 1.6 `PhysicalStorageBuffer64` ABI layout:
/// - byte offset 0: `and_mask: u64`
/// - byte offset 8: `or_mask: u64`
///
/// # Per-Bit 3-State Transfer Encoding (`(and_mask & or_mask) == 0`) & Unreachable `ZERO`
/// - `(and=0, or=0)`: `ForceZero` ($x_i \mapsto 0$)
/// - `(and=0, or=1)`: `ForceOne` ($x_i \mapsto 1$)
/// - `(and=1, or=0)`: `PassThrough` ($x_i \mapsto x_i$, multiplicative identity [`Self::ONE`])
/// - [`Self::ZERO`] (`and_mask = u64::MAX, or_mask = u64::MAX`): disjoint unreachable-path
///   sentinel serving as additive $\oplus$-identity and strict two-sided $\otimes$-annihilator!
///
/// Diagram-order composition (`self` applied first, then `rhs`):
/// $$(a_1, o_1) \otimes (a_2, o_2) \;=\; \bigl(a_1 \mathbin{\&} a_2,\;\; (o_1 \mathbin{\&} a_2) \mathbin{|} o_2\bigr).$$
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct KnownBitsEndo64 {
    pub and_mask: u64,
    pub or_mask: u64,
}

const _: () = assert!(core::mem::size_of::<KnownBitsEndo64>() == 16);
const _: () = assert!(core::mem::align_of::<KnownBitsEndo64>() == 16);
const _: () = assert!(core::mem::offset_of!(KnownBitsEndo64, and_mask) == 0);
const _: () = assert!(core::mem::offset_of!(KnownBitsEndo64, or_mask) == 8);

impl Default for KnownBitsEndo64 {
    #[inline(always)]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl KnownBitsEndo64 {
    /// Multiplicative $\otimes$-identity: passes all 64 bits through unchanged (`(u64::MAX, 0)`).
    pub const IDENTITY: Self = Self {
        and_mask: u64::MAX,
        or_mask: 0,
    };

    pub const ONE: Self = Self::IDENTITY;

    /// Additive $\oplus$-identity and two-sided $\otimes$-annihilator (`(u64::MAX, u64::MAX)`).
    pub const ZERO: Self = Self {
        and_mask: u64::MAX,
        or_mask: u64::MAX,
    };

    /// Construct the canonical transfer `x -> (x & and_mask) | or_mask`, normalizing
    /// `and_mask &= !or_mask` so the invariant `(and_mask & or_mask) == 0` always holds.
    #[inline(always)]
    pub const fn new(and_mask: u64, or_mask: u64) -> Self {
        Self {
            and_mask: and_mask & !or_mask,
            or_mask,
        }
    }

    /// Validated constructor requiring `(and_mask & or_mask) == 0` verbatim.
    #[inline(always)]
    pub const fn try_new(and_mask: u64, or_mask: u64) -> Option<Self> {
        if (and_mask & or_mask) == 0 {
            Some(Self { and_mask, or_mask })
        } else {
            None
        }
    }

    /// Constant overwrite `x -> val` (`and_mask = 0, or_mask = val`).
    #[inline(always)]
    pub const fn constant(val: u64) -> Self {
        Self {
            and_mask: 0,
            or_mask: val,
        }
    }

    /// Bitwise AND `x -> x & mask`.
    #[inline(always)]
    pub const fn bit_and(mask: u64) -> Self {
        Self {
            and_mask: mask,
            or_mask: 0,
        }
    }

    /// Bitwise OR `x -> x | mask` (`and_mask = !mask, or_mask = mask`).
    #[inline(always)]
    pub const fn bit_or(mask: u64) -> Self {
        Self {
            and_mask: !mask,
            or_mask: mask,
        }
    }

    /// Bitwise clear `x -> x & !clear_mask`.
    #[inline(always)]
    pub const fn bit_clear(clear_mask: u64) -> Self {
        Self {
            and_mask: !clear_mask,
            or_mask: 0,
        }
    }

    #[inline(always)]
    pub const fn is_zero_sentinel(self) -> bool {
        self.and_mask == u64::MAX && self.or_mask == u64::MAX
    }

    /// True iff `(and_mask & or_mask) == 0` (a reachable 64-lane `{Zero, One, PassThrough}` transfer).
    #[inline(always)]
    pub const fn is_valid_transfer(self) -> bool {
        (self.and_mask & self.or_mask) == 0
    }

    /// Evaluate `(x & and_mask) | or_mask` on a 64-bit word (`None` if [`Self::ZERO`] unreachable).
    #[inline(always)]
    pub const fn apply(self, x: u64) -> Option<u64> {
        if self.is_zero_sentinel() {
            None
        } else {
            Some((x & self.and_mask) | self.or_mask)
        }
    }

    /// Branchless straight-line evaluation `(x & and_mask) | or_mask` for valid transfers.
    #[inline(always)]
    pub const fn eval_u64(self, x: u64) -> u64 {
        (x & self.and_mask) | self.or_mask
    }

    /// Propagate a [`KnownBits64`] abstract value across this bitwise transfer.
    #[inline(always)]
    pub const fn transfer_known_bits(self, kb: KnownBits64) -> KnownBits64 {
        if self.is_zero_sentinel() || kb.is_bottom() {
            return KnownBits64::BOTTOM;
        }
        KnownBits64 {
            known_zeros: (!self.and_mask & !self.or_mask) | (kb.known_zeros & self.and_mask),
            known_ones: self.or_mask | (kb.known_ones & self.and_mask),
        }
    }

    /// Output [`KnownBits64`] guaranteed unconditionally regardless of input `x`
    /// (equivalent to `self.transfer_known_bits(KnownBits64::UNKNOWN)`).
    #[inline(always)]
    pub const fn output_known_bits(self) -> KnownBits64 {
        self.transfer_known_bits(KnownBits64::UNKNOWN)
    }

    /// Mask of bits unconditionally forced to `0` by this transfer (`!and_mask & !or_mask`).
    #[inline(always)]
    pub const fn known_zeros(self) -> u64 {
        if self.is_zero_sentinel() {
            u64::MAX
        } else {
            !self.and_mask & !self.or_mask
        }
    }

    /// Mask of bits unconditionally forced to `1` by this transfer (`or_mask`).
    #[inline(always)]
    pub const fn known_ones(self) -> u64 {
        if self.is_zero_sentinel() {
            u64::MAX
        } else {
            self.or_mask
        }
    }

    /// Guaranteed power-of-two alignment exponent (`0..=64`) of the output (`trailing_ones` of
    /// `known_zeros`, i.e., `(!known_zeros).trailing_zeros()`: e.g. `>= 6` proves `alignas(64)`!).
    #[inline(always)]
    pub const fn min_alignment_log2(self) -> u32 {
        self.known_zeros().trailing_ones()
    }

    /// True iff `align` is a power of two and this transfer guarantees `output % align == 0`.
    #[inline(always)]
    pub const fn proves_alignment(self, align: u64) -> bool {
        self.output_known_bits().proves_alignment(align)
    }

    /// Sign-bit proof: true iff bit 63 is unconditionally cleared (`output >= 0` as `i64`).
    #[inline(always)]
    pub const fn is_known_non_negative(self) -> bool {
        self.output_known_bits().is_known_non_negative()
    }

    /// Sign-bit proof: true iff reachable and bit 63 is unconditionally set (`output < 0` as `i64`).
    #[inline(always)]
    pub const fn is_known_negative(self) -> bool {
        self.output_known_bits().is_known_negative()
    }

    /// Mask-elimination peephole: true iff a subsequent `& mask` is an exact algebraic no-op
    /// (`self ⊗ bit_and(mask) == self`).
    #[inline(always)]
    pub const fn is_and_mask_redundant(self, mask: u64) -> bool {
        let composed = self.combine_const(Self::bit_and(mask));
        composed.and_mask == self.and_mask && composed.or_mask == self.or_mask
    }

    /// Mask-elimination peephole: true iff a subsequent `| mask` is an exact algebraic no-op
    /// (`self ⊗ bit_or(mask) == self`).
    #[inline(always)]
    pub const fn is_or_mask_redundant(self, mask: u64) -> bool {
        let composed = self.combine_const(Self::bit_or(mask));
        composed.and_mask == self.and_mask && composed.or_mask == self.or_mask
    }

    /// Diagram-order sequential composition `self ⊗ rhs` (`self` applied first, then `rhs`):
    /// `(a1, o1) ⊗ (a2, o2) = (a1 & a2, (o1 & a2) | o2)`.
    #[inline(always)]
    pub const fn combine_const(self, rhs: Self) -> Self {
        if self.is_zero_sentinel() || rhs.is_zero_sentinel() {
            return Self::ZERO;
        }
        let a1 = self.and_mask & !self.or_mask;
        let o1 = self.or_mask;
        let a2 = rhs.and_mask & !rhs.or_mask;
        let o2 = rhs.or_mask;
        Self {
            and_mask: a1 & a2,
            or_mask: (o1 & a2) | o2,
        }
    }

    /// Pointwise Boolean-join path merge `self ⊕ rhs`:
    /// `(self ⊕ rhs).eval_u64(x) == self.eval_u64(x) | rhs.eval_u64(x)`, preserving
    /// `(and_mask & or_mask) == 0` across all 64 lanes.
    #[inline(always)]
    pub const fn add_const(self, rhs: Self) -> Self {
        if self.is_zero_sentinel() {
            return if rhs.is_zero_sentinel() {
                Self::ZERO
            } else {
                Self::new(rhs.and_mask, rhs.or_mask)
            };
        }
        if rhs.is_zero_sentinel() {
            return Self::new(self.and_mask, self.or_mask);
        }
        let a1 = self.and_mask & !self.or_mask;
        let o1 = self.or_mask;
        let a2 = rhs.and_mask & !rhs.or_mask;
        let o2 = rhs.or_mask;
        let or_joined = o1 | o2;
        Self {
            and_mask: (a1 | a2) & !or_joined,
            or_mask: or_joined,
        }
    }

    /// Kleene star closure `self* = 1 ⊕ self = (!or_mask, or_mask)` (`ZERO* = ONE`).
    #[inline(always)]
    pub const fn star_const(self) -> Self {
        if self.is_zero_sentinel() {
            Self::ONE
        } else {
            Self {
                and_mask: !self.or_mask,
                or_mask: self.or_mask,
            }
        }
    }
}

// Compile-time exhaustive algebraic proof across all 4^3 = 64 single-lane triples
// `{ZERO, ForceZero(0,0), ForceOne(0,1), PassThrough(1,0)}`.
const _: () = {
    let atoms = [
        KnownBitsEndo64::ZERO,
        KnownBitsEndo64::new(0, 0),
        KnownBitsEndo64::new(0, u64::MAX),
        KnownBitsEndo64::ONE,
    ];
    let mut i = 0usize;
    while i < 4 {
        let a = atoms[i];
        assert!(
            a.is_zero_sentinel() || a.is_valid_transfer(),
            "invariant (and_mask & or_mask) == 0 violated"
        );
        // Additive & multiplicative identities + two-sided ZERO annihilation
        let z_add_a = KnownBitsEndo64::ZERO.add_const(a);
        let a_add_z = a.add_const(KnownBitsEndo64::ZERO);
        assert!(z_add_a.and_mask == a.and_mask && z_add_a.or_mask == a.or_mask);
        assert!(a_add_z.and_mask == a.and_mask && a_add_z.or_mask == a.or_mask);

        let o_mul_a = KnownBitsEndo64::ONE.combine_const(a);
        let a_mul_o = a.combine_const(KnownBitsEndo64::ONE);
        assert!(o_mul_a.and_mask == a.and_mask && o_mul_a.or_mask == a.or_mask);
        assert!(a_mul_o.and_mask == a.and_mask && a_mul_o.or_mask == a.or_mask);

        assert!(KnownBitsEndo64::ZERO.combine_const(a).is_zero_sentinel());
        assert!(a.combine_const(KnownBitsEndo64::ZERO).is_zero_sentinel());

        // Kleene fixed-point: 1 ⊕ (a ⊗ a*) == a* == 1 ⊕ (a* ⊗ a)
        let a_star = a.star_const();
        let lhs_k = KnownBitsEndo64::ONE.add_const(a.combine_const(a_star));
        let rhs_k = KnownBitsEndo64::ONE.add_const(a_star.combine_const(a));
        assert!(lhs_k.and_mask == a_star.and_mask && lhs_k.or_mask == a_star.or_mask);
        assert!(rhs_k.and_mask == a_star.and_mask && rhs_k.or_mask == a_star.or_mask);

        let mut j = 0usize;
        while j < 4 {
            let b = atoms[j];
            let ab_add = a.add_const(b);
            let ba_add = b.add_const(a);
            assert!(ab_add.and_mask == ba_add.and_mask && ab_add.or_mask == ba_add.or_mask);

            let ab_mul = a.combine_const(b);
            let mut k = 0usize;
            while k < 4 {
                let c = atoms[k];
                // Associativity of mul and add
                let lhs_m = ab_mul.combine_const(c);
                let rhs_m = a.combine_const(b.combine_const(c));
                assert!(lhs_m.and_mask == rhs_m.and_mask && lhs_m.or_mask == rhs_m.or_mask);

                let lhs_a = ab_add.add_const(c);
                let rhs_a = a.add_const(b.add_const(c));
                assert!(lhs_a.and_mask == rhs_a.and_mask && lhs_a.or_mask == rhs_a.or_mask);

                // Left & right distributivity
                let ld_l = a.combine_const(b.add_const(c));
                let ld_r = a.combine_const(b).add_const(a.combine_const(c));
                assert!(ld_l.and_mask == ld_r.and_mask && ld_l.or_mask == ld_r.or_mask);

                let rd_l = a.add_const(b).combine_const(c);
                let rd_r = a.combine_const(c).add_const(b.combine_const(c));
                assert!(rd_l.and_mask == rd_r.and_mask && rd_l.or_mask == rd_r.or_mask);
                k += 1;
            }
            j += 1;
        }
        i += 1;
    }
};

impl Monoid for KnownBitsEndo64 {
    #[inline(always)]
    fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline(always)]
    fn combine(&self, other: &Self) -> Self {
        self.combine_const(*other)
    }
}

impl CopyMonoid for KnownBitsEndo64 {
    const IDENTITY: Self = Self::IDENTITY;
}

impl JoinSemilattice for KnownBitsEndo64 {
    #[inline(always)]
    fn bottom() -> Self {
        Self::ZERO
    }

    #[inline(always)]
    fn join(&self, other: &Self) -> Self {
        self.add_const(*other)
    }
}

impl Semiring for KnownBitsEndo64 {
    #[inline(always)]
    fn zero() -> Self {
        Self::ZERO
    }

    #[inline(always)]
    fn one() -> Self {
        Self::ONE
    }

    #[inline(always)]
    fn add(&self, other: &Self) -> Self {
        self.add_const(*other)
    }

    #[inline(always)]
    fn mul(&self, other: &Self) -> Self {
        self.combine_const(*other)
    }
}

impl StarSemiring for KnownBitsEndo64 {
    #[inline(always)]
    fn star(&self) -> Self {
        self.star_const()
    }
}

/// Homogeneous reachable 64-bit Boolean state lattice acted upon by [`KnownBitsEndo64`].
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ReachableBits64 {
    #[default]
    Unreached,
    Bits(u64),
}

impl JoinSemilattice for ReachableBits64 {
    #[inline(always)]
    fn bottom() -> Self {
        Self::Unreached
    }

    #[inline(always)]
    fn join(&self, other: &Self) -> Self {
        match (*self, *other) {
            (Self::Unreached, x) | (x, Self::Unreached) => x,
            (Self::Bits(a), Self::Bits(b)) => Self::Bits(a | b),
        }
    }
}

impl SemiringAction<KnownBitsEndo64> for ReachableBits64 {
    #[inline(always)]
    fn act(transfer: &KnownBitsEndo64, state: &Self) -> Self {
        match (*state, transfer.apply(match *state {
            Self::Unreached => 0,
            Self::Bits(x) => x,
        })) {
            (Self::Unreached, _) | (_, None) => Self::Unreached,
            (Self::Bits(_), Some(y)) => Self::Bits(y),
        }
    }
}

// ============================================================================
// 5. Instantiation #3: `FlatConst<T>` & `ConstAffineEndo` (`32 B`, `#[repr(C, align(16))]`)
// ============================================================================

/// Kildall (1973) flat constant-propagation lattice (`Bottom` $\sqsubseteq$ `Const(c)` $\sqsubseteq$ `Top`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum FlatConst<T = i64> {
    /// Unreachable program point ($\bot$).
    #[default]
    Bottom,
    /// Proven single compile-time constant $c$.
    Const(T),
    /// Overdefined / non-constant ($\top$).
    Top,
}

impl<T: Clone + Eq + 'static> JoinSemilattice for FlatConst<T> {
    #[inline]
    fn bottom() -> Self {
        Self::Bottom
    }

    #[inline]
    fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Bottom, x) | (x, Self::Bottom) => x.clone(),
            (Self::Top, _) | (_, Self::Top) => Self::Top,
            (Self::Const(a), Self::Const(b)) => {
                if a == b {
                    Self::Const(a.clone())
                } else {
                    Self::Top
                }
            }
        }
    }
}

impl FlatConst<i64> {
    /// Evaluate a general 64-bit two's-complement affine expression `mul * x + add` directly on a
    /// concrete lattice value (supports arbitrary even or odd `mul`).
    #[inline(always)]
    pub const fn eval_affine(self, mul: i64, add: i64) -> Self {
        match self {
            Self::Bottom => Self::Bottom,
            Self::Const(x) => Self::Const(mul.wrapping_mul(x).wrapping_add(add)),
            Self::Top => {
                if mul == 0 {
                    Self::Const(add)
                } else {
                    Self::Top
                }
            }
        }
    }
}

const TAG_ZERO: u8 = 0;
const TAG_TOP: u8 = 1;
const TAG_CONST: u8 = 2;
const TAG_COSET_AFFINE: u8 = 3;

#[inline(always)]
const fn low_bits_mask(bits: u8) -> u64 {
    if bits == 0 {
        0
    } else if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << (bits as u32)) - 1
    }
}

/// Solve `a_coeff * t ≡ b_rhs (mod 2^64)`, returning `Some((m_t, r_t))` representing the exact
/// 2-adic coset `t ≡ r_t (mod 2^{m_t})` (`0 <= m_t <= 64`), or `None` if no solution exists.
#[inline]
const fn solve_2adic_congruence(a_coeff: u64, b_rhs: u64) -> Option<(u8, u64)> {
    if a_coeff == 0 {
        return if b_rhs == 0 { Some((0, 0)) } else { None };
    }
    let k = a_coeff.trailing_zeros(); // 0..=63
    let rem_mask = if k == 0 { 0 } else { (1u64 << k) - 1 };
    if (b_rhs & rem_mask) != 0 {
        return None;
    }
    let a_odd = a_coeff >> k;
    let b_div = b_rhs >> k;
    let Some(inv_a) = invert_odd_u64(a_odd) else {
        return None;
    };
    let t0 = b_div.wrapping_mul(inv_a);
    let m_t = (64 - k) as u8; // 1..=64
    Some((m_t, t0 & low_bits_mask(m_t)))
}

/// Lift `t ∈ C_{m_t, r_t}` back into `x = r0 + 2^{m0} * t (mod 2^64)` (`0 <= m0 < 64`).
#[inline]
const fn lift_2adic_subcoset(m0: u8, r0: u64, m_t: u8, r_t: u64) -> (u8, u64) {
    if m_t == 0 {
        return (m0, r0 & low_bits_mask(m0));
    }
    let shifted = r_t << (m0 as u32);
    let x0 = r0.wrapping_add(shifted);
    let sum_m = m0.saturating_add(m_t);
    if sum_m >= 64 {
        (64, x0)
    } else {
        (sum_m, x0 & low_bits_mask(sum_m))
    }
}

/// 32-byte `#[repr(C, align(16))]` closed Kildall Constant & 2-adic Affine Transfer `StarSemiring`
/// acting faithfully on [`FlatConst<i64>`].
///
/// Represents the complete join- and composition-closed sub-semiring of
/// $\text{End}_{\sqcup}(\text{FlatConst}<\text{i64}>)$ generated by constant assignments
/// $x \mapsto c$ and invertible 64-bit affine transformations $x \mapsto \text{mul} \cdot x + \text{add}$:
/// - [`Self::ZERO`] (`Bottom` / unreachable path: $d \mapsto \bot$)
/// - [`Self::TOP`] (unknown / clobbering transfer: $\bot \mapsto \bot,\; d \neq \bot \mapsto \top$)
/// - `Const(c)` ($x \mapsto c$ for all $d \neq \bot$, including $\top \mapsto \text{Const}(c)$)
/// - `CosetAffine` ($x \mapsto \text{mul} \cdot x + \text{add} \pmod{2^{64}}$ on 2-adic coset
///   $x \equiv \text{residue} \pmod{2^{\text{log\_mod}}}$, $\top$ outside, canonicalized uniquely
///   so `PartialEq` coincides 1-to-1 with mathematical function equality!).
///
/// Loop closure [`Self::star_const`] stabilizes immediately in $\le 2$ steps (`1 ⊕ f`), retaining
/// exact `Const` fixed points where `f(c) == c` and mapping non-fixed inputs to `Top`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ConstAffineEndo {
    pub tag: u8,
    pub log_mod: u8,
    pub _pad: [u8; 6],
    pub residue: u64,
    pub mul: i64,
    pub add: i64,
}

const _: () = assert!(core::mem::size_of::<ConstAffineEndo>() == 32);
const _: () = assert!(core::mem::align_of::<ConstAffineEndo>() == 16);
const _: () = assert!(core::mem::offset_of!(ConstAffineEndo, tag) == 0);
const _: () = assert!(core::mem::offset_of!(ConstAffineEndo, log_mod) == 1);
const _: () = assert!(core::mem::offset_of!(ConstAffineEndo, residue) == 8);
const _: () = assert!(core::mem::offset_of!(ConstAffineEndo, mul) == 16);
const _: () = assert!(core::mem::offset_of!(ConstAffineEndo, add) == 24);

impl Default for ConstAffineEndo {
    #[inline(always)]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl ConstAffineEndo {
    /// Additive $\oplus$-identity and two-sided $\otimes$-annihilator (unreachable path).
    pub const ZERO: Self = Self {
        tag: TAG_ZERO,
        log_mod: 0,
        _pad: [0; 6],
        residue: 0,
        mul: 0,
        add: 0,
    };

    /// Clobbering transfer mapping every reachable input to [`FlatConst::Top`].
    pub const TOP: Self = Self {
        tag: TAG_TOP,
        log_mod: 0,
        _pad: [0; 6],
        residue: 0,
        mul: 0,
        add: 0,
    };

    /// Multiplicative $\otimes$-identity `f(x) = 1 * x + 0`.
    pub const IDENTITY: Self = Self {
        tag: TAG_COSET_AFFINE,
        log_mod: 0,
        _pad: [0; 6],
        residue: 0,
        mul: 1,
        add: 0,
    };

    pub const ONE: Self = Self::IDENTITY;

    /// Canonicalize a 2-adic coset-restricted odd-multiplier affine map.
    #[inline]
    const fn canonical_coset(log_mod: u8, residue: u64, mul_odd: i64, add: i64) -> Self {
        debug_assert!(log_mod <= 64 && (mul_odd & 1) != 0);
        let r_canon = residue & low_bits_mask(log_mod);
        let a_u64 = mul_odd as u64;
        let y_at_r = a_u64.wrapping_mul(r_canon).wrapping_add(add as u64);
        let a_canon = if log_mod >= 64 {
            1u64
        } else {
            a_u64 & low_bits_mask(64 - log_mod)
        };
        let b_canon = y_at_r.wrapping_sub(a_canon.wrapping_mul(r_canon));
        Self {
            tag: TAG_COSET_AFFINE,
            log_mod,
            _pad: [0; 6],
            residue: r_canon,
            mul: a_canon as i64,
            add: b_canon as i64,
        }
    }

    /// Constant assignment transfer `x = val` (`0 * x + val`).
    #[inline(always)]
    pub const fn constant(val: i64) -> Self {
        Self {
            tag: TAG_CONST,
            log_mod: 0,
            _pad: [0; 6],
            residue: 0,
            mul: 0,
            add: val,
        }
    }

    /// Copy-with-offset / induction step transfer `x = x + delta` (`1 * x + delta`).
    #[inline(always)]
    pub const fn offset(delta: i64) -> Self {
        Self::canonical_coset(0, 0, 1, delta)
    }

    /// Single-point fixed/guarded transfer mapping `Const(in_val) -> Const(out_val)` and all other
    /// reachable states to `Top`.
    #[inline(always)]
    pub const fn point(in_val: i64, out_val: i64) -> Self {
        Self::canonical_coset(64, in_val as u64, 1, out_val.wrapping_sub(in_val))
    }

    /// Construct an affine transfer `f(x) = mul * x + add`:
    /// - `mul == 0` => exact constant assignment [`Self::constant(add)`];
    /// - `(mul & 1) != 0` (invertible unit in $\mathbb{Z}_{2^{64}}^\times$, e.g. `±1, ±3, ±5, ...`) =>
    ///   exact bijective affine endomorphism;
    /// - even non-zero `mul` => sound [`Self::TOP`] over-approximation (since zero-divisors in
    ///   $\mathbb{Z}_{2^{64}}$ are non-injective on `FlatConst<i64>` and would violate `MFP == MOP`
    ///   join-distributivity; use [`FlatConst::eval_affine`] for direct concrete folding).
    #[inline(always)]
    pub const fn affine(mul: i64, add: i64) -> Self {
        if mul == 0 {
            Self::constant(add)
        } else if (mul & 1) != 0 {
            Self::canonical_coset(0, 0, mul, add)
        } else {
            Self::TOP
        }
    }

    /// Evaluate this transfer endomorphism on a [`FlatConst<i64>`] lattice state.
    #[inline]
    pub const fn apply(self, state: FlatConst<i64>) -> FlatConst<i64> {
        match (self.tag, state) {
            (TAG_ZERO, _) | (_, FlatConst::Bottom) => FlatConst::Bottom,
            (TAG_TOP, _) => FlatConst::Top,
            (TAG_CONST, _) => FlatConst::Const(self.add),
            (TAG_COSET_AFFINE, FlatConst::Top) => FlatConst::Top,
            (TAG_COSET_AFFINE, FlatConst::Const(x)) => {
                if ((x as u64) & low_bits_mask(self.log_mod)) == self.residue {
                    FlatConst::Const(self.mul.wrapping_mul(x).wrapping_add(self.add))
                } else {
                    FlatConst::Top
                }
            }
            _ => FlatConst::Top,
        }
    }

    /// Diagram-order sequential composition `self ⊗ rhs` (`self` applied first, then `rhs`):
    /// `(self ⊗ rhs).apply(d) == rhs.apply(self.apply(d))`.
    #[inline]
    pub const fn combine_const(self, rhs: Self) -> Self {
        if self.tag == TAG_ZERO || rhs.tag == TAG_ZERO {
            return Self::ZERO;
        }
        if rhs.tag == TAG_CONST {
            // Every non-ZERO self maps non-Bottom inputs to non-Bottom, which Const(c) maps to Const(c)!
            return rhs;
        }
        if self.tag == TAG_TOP || rhs.tag == TAG_TOP {
            return Self::TOP;
        }
        if self.tag == TAG_CONST {
            // self produces Const(self.add) on all reachable inputs; evaluate rhs at Const(self.add).
            return match rhs.apply(FlatConst::Const(self.add)) {
                FlatConst::Bottom => Self::ZERO,
                FlatConst::Const(y) => Self::constant(y),
                FlatConst::Top => Self::TOP,
            };
        }

        // Both `self` and `rhs` are TAG_COSET_AFFINE:
        // self: x in C_{m1, r1} -> y = a1 * x + b1
        // rhs:  y in C_{m2, r2} -> z = a2 * y + b2
        let m1 = self.log_mod;
        let r1 = self.residue;
        let a1 = self.mul;
        let b1 = self.add;

        let m2 = rhs.log_mod;
        let r2 = rhs.residue;
        let a2 = rhs.mul;
        let b2 = rhs.add;

        let a_comp = a2.wrapping_mul(a1);
        let b_comp = a2.wrapping_mul(b1).wrapping_add(b2);

        if m2 == 0 {
            return Self::canonical_coset(m1, r1, a_comp, b_comp);
        }
        if m1 >= 64 {
            let y = (a1 as u64).wrapping_mul(r1).wrapping_add(b1 as u64);
            return if (y & low_bits_mask(m2)) == r2 {
                Self::canonical_coset(64, r1, a_comp, b_comp)
            } else {
                Self::TOP
            };
        }

        // Require a1 * (r1 + 2^{m1} * t) + b1 ≡ r2 (mod 2^{m2}), where 1 <= m2 <= 64 and 0 <= m1 < 64.
        let shift = (64 - m2) as u32; // 0..=63
        let a1_shifted_m1 = (a1 as u64) << (m1 as u32);
        let a_coeff = a1_shifted_m1 << shift;
        let y_r1 = (a1 as u64).wrapping_mul(r1).wrapping_add(b1 as u64);
        let b_rhs = r2.wrapping_sub(y_r1) << shift;

        match solve_2adic_congruence(a_coeff, b_rhs) {
            Some((m_t, r_t)) => {
                let (m_new, r_new) = lift_2adic_subcoset(m1, r1, m_t, r_t);
                Self::canonical_coset(m_new, r_new, a_comp, b_comp)
            }
            None => Self::TOP,
        }
    }

    /// Pointwise join `self ⊕ rhs`: `(self ⊕ rhs).apply(d) == self.apply(d).join(&rhs.apply(d))`.
    #[inline]
    pub const fn add_const(self, rhs: Self) -> Self {
        if self.tag == TAG_ZERO {
            return rhs;
        }
        if rhs.tag == TAG_ZERO {
            return self;
        }
        if self.tag == TAG_TOP || rhs.tag == TAG_TOP {
            return Self::TOP;
        }

        match (self.tag, rhs.tag) {
            (TAG_CONST, TAG_CONST) => {
                if self.add == rhs.add {
                    self
                } else {
                    Self::TOP
                }
            }
            (TAG_CONST, TAG_COSET_AFFINE) => Self::join_const_with_coset(self.add, rhs),
            (TAG_COSET_AFFINE, TAG_CONST) => Self::join_const_with_coset(rhs.add, self),
            (TAG_COSET_AFFINE, TAG_COSET_AFFINE) => {
                let m_min = if self.log_mod < rhs.log_mod {
                    self.log_mod
                } else {
                    rhs.log_mod
                };
                let mask_min = low_bits_mask(m_min);
                if (self.residue & mask_min) != (rhs.residue & mask_min) {
                    return Self::TOP;
                }
                let (m12, r12) = if self.log_mod >= rhs.log_mod {
                    (self.log_mod, self.residue)
                } else {
                    (rhs.log_mod, rhs.residue)
                };

                if m12 >= 64 {
                    let y1 = (self.mul as u64)
                        .wrapping_mul(r12)
                        .wrapping_add(self.add as u64);
                    let y2 = (rhs.mul as u64)
                        .wrapping_mul(r12)
                        .wrapping_add(rhs.add as u64);
                    return if y1 == y2 {
                        Self::canonical_coset(64, r12, self.mul, self.add)
                    } else {
                        Self::TOP
                    };
                }

                // Solve (a1 - a2) * (r12 + 2^{m12} * t) ≡ (b2 - b1) (mod 2^64).
                let da = (self.mul as u64).wrapping_sub(rhs.mul as u64);
                let db = (rhs.add as u64).wrapping_sub(self.add as u64);
                let a_coeff = da << (m12 as u32);
                let b_rhs = db.wrapping_sub(da.wrapping_mul(r12));

                match solve_2adic_congruence(a_coeff, b_rhs) {
                    Some((m_t, r_t)) => {
                        let (m_new, r_new) = lift_2adic_subcoset(m12, r12, m_t, r_t);
                        Self::canonical_coset(m_new, r_new, self.mul, self.add)
                    }
                    None => Self::TOP,
                }
            }
            _ => Self::TOP,
        }
    }

    #[inline]
    const fn join_const_with_coset(c: i64, coset: Self) -> Self {
        // Solve coset.mul * x + coset.add ≡ c (mod 2^64) with odd coset.mul.
        let Some(inv_a) = invert_odd_u64(coset.mul as u64) else {
            return Self::TOP;
        };
        let x0 = (c as u64).wrapping_sub(coset.add as u64).wrapping_mul(inv_a);
        if (x0 & low_bits_mask(coset.log_mod)) == coset.residue {
            Self::point(x0 as i64, c)
        } else {
            Self::TOP
        }
    }

    /// Closed-form Kleene star `self* = 1 ⊕ self` (stabilizes in $\le 2$ steps: preserves
    /// `Const(c)` iff `f(c) == c`, `Top` elsewhere!).
    #[inline]
    pub const fn star_const(self) -> Self {
        Self::ONE.add_const(self)
    }
}

impl Monoid for ConstAffineEndo {
    #[inline(always)]
    fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline(always)]
    fn combine(&self, other: &Self) -> Self {
        self.combine_const(*other)
    }
}

impl CopyMonoid for ConstAffineEndo {
    const IDENTITY: Self = Self::IDENTITY;
}

impl JoinSemilattice for ConstAffineEndo {
    #[inline(always)]
    fn bottom() -> Self {
        Self::ZERO
    }

    #[inline(always)]
    fn join(&self, other: &Self) -> Self {
        self.add_const(*other)
    }
}

impl Semiring for ConstAffineEndo {
    #[inline(always)]
    fn zero() -> Self {
        Self::ZERO
    }

    #[inline(always)]
    fn one() -> Self {
        Self::ONE
    }

    #[inline(always)]
    fn add(&self, other: &Self) -> Self {
        self.add_const(*other)
    }

    #[inline(always)]
    fn mul(&self, other: &Self) -> Self {
        self.combine_const(*other)
    }
}

impl StarSemiring for ConstAffineEndo {
    #[inline(always)]
    fn star(&self) -> Self {
        self.star_const()
    }
}

impl SemiringAction<ConstAffineEndo> for FlatConst<i64> {
    #[inline]
    fn act(transfer: &ConstAffineEndo, state: &Self) -> Self {
        transfer.apply(*state)
    }
}

// ============================================================================
// 6. Generic Flat-CSR Algebraic CFG Dataflow Engine
//    (Gauss-Jordan Kleene $A^*$ Elimination + Tarjan SCC + RPO Worklist)
// ============================================================================

/// Validation error when constructing a [`FlatCfg`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CfgError {
    NodeOutOfBounds { edge_index: usize, node: u32, num_nodes: usize },
}

/// Zero-pointer Compressed Sparse Row (`CSR`) Control-Flow Graph storing both forward
/// (`succs`) and reverse (`preds`) adjacency slices alongside original edge indices `0..num_edges`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatCfg {
    pub num_nodes: usize,
    pub num_edges: usize,
    pub succ_offsets: Vec<u32>,
    pub succ_targets: Vec<u32>,
    pub succ_edge_ids: Vec<u32>,
    pub pred_offsets: Vec<u32>,
    pub pred_sources: Vec<u32>,
    pub pred_edge_ids: Vec<u32>,
}

impl FlatCfg {
    /// Build a validated flat CSR + reverse-CSR CFG in $O(V + E)$ counting-sort time.
    pub fn from_edges(num_nodes: usize, edges: &[(u32, u32)]) -> Result<Self, CfgError> {
        for (idx, &(u, v)) in edges.iter().enumerate() {
            if (u as usize) >= num_nodes {
                return Err(CfgError::NodeOutOfBounds {
                    edge_index: idx,
                    node: u,
                    num_nodes,
                });
            }
            if (v as usize) >= num_nodes {
                return Err(CfgError::NodeOutOfBounds {
                    edge_index: idx,
                    node: v,
                    num_nodes,
                });
            }
        }

        let num_edges = edges.len();
        let mut succ_offsets = vec![0u32; num_nodes + 1];
        let mut pred_offsets = vec![0u32; num_nodes + 1];

        for &(u, v) in edges {
            succ_offsets[u as usize + 1] += 1;
            pred_offsets[v as usize + 1] += 1;
        }
        for i in 0..num_nodes {
            succ_offsets[i + 1] += succ_offsets[i];
            pred_offsets[i + 1] += pred_offsets[i];
        }

        let mut succ_cursor = succ_offsets[..num_nodes].to_vec();
        let mut pred_cursor = pred_offsets[..num_nodes].to_vec();
        let mut succ_targets = vec![0u32; num_edges];
        let mut succ_edge_ids = vec![0u32; num_edges];
        let mut pred_sources = vec![0u32; num_edges];
        let mut pred_edge_ids = vec![0u32; num_edges];

        for (e_idx, &(u, v)) in edges.iter().enumerate() {
            let e_u32 = e_idx as u32;
            let sp = succ_cursor[u as usize] as usize;
            succ_targets[sp] = v;
            succ_edge_ids[sp] = e_u32;
            succ_cursor[u as usize] += 1;

            let pp = pred_cursor[v as usize] as usize;
            pred_sources[pp] = u;
            pred_edge_ids[pp] = e_u32;
            pred_cursor[v as usize] += 1;
        }

        Ok(Self {
            num_nodes,
            num_edges,
            succ_offsets,
            succ_targets,
            succ_edge_ids,
            pred_offsets,
            pred_sources,
            pred_edge_ids,
        })
    }

    /// Build a [`FlatCfg`] from per-node successor lists (`succs[u]` = outgoing targets of `u`).
    pub fn from_succs<AsRefSlice: AsRef<[u32]>>(succs: &[AsRefSlice]) -> Result<Self, CfgError> {
        let num_nodes = succs.len();
        let total_edges: usize = succs.iter().map(|s| s.as_ref().len()).sum();
        let mut edges = Vec::with_capacity(total_edges);
        for (u, list) in succs.iter().enumerate() {
            for &v in list.as_ref() {
                edges.push((u as u32, v));
            }
        }
        Self::from_edges(num_nodes, &edges)
    }

    /// Return the transposed CFG $G^{\text{rev}}$ (swapping `preds` and `succs` in $O(V + E)$
    /// while preserving original `edge_id`s `0..num_edges`).
    pub fn reversed(&self) -> Self {
        Self {
            num_nodes: self.num_nodes,
            num_edges: self.num_edges,
            succ_offsets: self.pred_offsets.clone(),
            succ_targets: self.pred_sources.clone(),
            succ_edge_ids: self.pred_edge_ids.clone(),
            pred_offsets: self.succ_offsets.clone(),
            pred_sources: self.succ_targets.clone(),
            pred_edge_ids: self.succ_edge_ids.clone(),
        }
    }

    #[inline]
    pub fn succs(&self, u: usize) -> &[u32] {
        let s = self.succ_offsets[u] as usize;
        let e = self.succ_offsets[u + 1] as usize;
        &self.succ_targets[s..e]
    }

    #[inline]
    pub fn preds(&self, u: usize) -> &[u32] {
        let s = self.pred_offsets[u] as usize;
        let e = self.pred_offsets[u + 1] as usize;
        &self.pred_sources[s..e]
    }

    #[inline]
    pub fn out_edges(&self, u: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let s = self.succ_offsets[u] as usize;
        let e = self.succ_offsets[u + 1] as usize;
        self.succ_targets[s..e]
            .iter()
            .zip(&self.succ_edge_ids[s..e])
            .map(|(&v, &eid)| (v as usize, eid as usize))
    }

    #[inline]
    pub fn in_edges(&self, u: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let s = self.pred_offsets[u] as usize;
        let e = self.pred_offsets[u + 1] as usize;
        self.pred_sources[s..e]
            .iter()
            .zip(&self.pred_edge_ids[s..e])
            .map(|(&p, &eid)| (p as usize, eid as usize))
    }

    /// Deterministic iterative DFS postorder across all nodes (seeded from `entries`, then any
    /// remaining unvisited components in ascending index order).
    pub fn postorder(&self, entries: &[u32]) -> Vec<u32> {
        let n = self.num_nodes;
        let mut visited = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let mut stack: Vec<(usize, usize)> = Vec::new();

        let mut visit_root = |root: usize| {
            if visited[root] {
                return;
            }
            visited[root] = true;
            stack.push((root, self.succ_offsets[root] as usize));
            while let Some((u, next_pos)) = stack.last_mut() {
                let u_idx = *u;
                let end_pos = self.succ_offsets[u_idx + 1] as usize;
                if *next_pos < end_pos {
                    let v = self.succ_targets[*next_pos] as usize;
                    *next_pos += 1;
                    if !visited[v] {
                        visited[v] = true;
                        stack.push((v, self.succ_offsets[v] as usize));
                    }
                } else {
                    stack.pop();
                    post.push(u_idx as u32);
                }
            }
        };

        for &e in entries {
            if (e as usize) < n {
                visit_root(e as usize);
            }
        }
        for root in 0..n {
            visit_root(root);
        }
        post
    }

    /// Deterministic Reverse-Postorder (`RPO`) over `self`.
    pub fn reverse_postorder(&self, entries: &[u32]) -> Vec<u32> {
        let mut ord = self.postorder(entries);
        ord.reverse();
        ord
    }

    /// Iterative (stack-safe) Tarjan Strongly Connected Components in topological condensation
    /// order (`sccs[0]` has no incoming edges from later SCCs; handles arbitrary irreducible
    /// multi-entry loops in $O(V + E)$).
    pub fn tarjan_sccs_topological(&self) -> Vec<Vec<u32>> {
        let n = self.num_nodes;
        let mut index = vec![u32::MAX; n];
        let mut lowlink = vec![u32::MAX; n];
        let mut on_stack = vec![false; n];
        let mut tarjan_stack: Vec<usize> = Vec::new();
        let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
        let mut next_idx = 0u32;
        let mut sccs_rev: Vec<Vec<u32>> = Vec::new();

        for start in 0..n {
            if index[start] != u32::MAX {
                continue;
            }
            index[start] = next_idx;
            lowlink[start] = next_idx;
            next_idx += 1;
            on_stack[start] = true;
            tarjan_stack.push(start);
            dfs_stack.push((start, self.succ_offsets[start] as usize));

            while let Some((u, pos)) = dfs_stack.last_mut() {
                let u_idx = *u;
                let end = self.succ_offsets[u_idx + 1] as usize;
                if *pos < end {
                    let v = self.succ_targets[*pos] as usize;
                    *pos += 1;
                    if index[v] == u32::MAX {
                        index[v] = next_idx;
                        lowlink[v] = next_idx;
                        next_idx += 1;
                        on_stack[v] = true;
                        tarjan_stack.push(v);
                        dfs_stack.push((v, self.succ_offsets[v] as usize));
                    } else if on_stack[v] && index[v] < lowlink[u_idx] {
                        lowlink[u_idx] = index[v];
                    }
                } else {
                    dfs_stack.pop();
                    if let Some(&(parent, _)) = dfs_stack.last()
                        && lowlink[u_idx] < lowlink[parent]
                    {
                        lowlink[parent] = lowlink[u_idx];
                    }
                    if lowlink[u_idx] == index[u_idx] {
                        let mut comp = Vec::new();
                        while let Some(w) = tarjan_stack.pop() {
                            on_stack[w] = false;
                            comp.push(w as u32);
                            if w == u_idx {
                                break;
                            }
                        }
                        comp.sort_unstable();
                        sccs_rev.push(comp);
                    }
                }
            }
        }

        sccs_rev.reverse();
        sccs_rev
    }
}

/// Threshold SCC size below which cyclic regions (both reducible and irreducible multi-entry loops)
/// are solved in exact closed form via Gauss-Jordan Kleene matrix elimination ($A_{\text{SCC}}^*$).
pub const GAUSS_JORDAN_SCC_LIMIT: usize = 64;

/// Compute the exact $N \times N$ all-pairs Kleene closure matrix $A^* = \bigoplus_{k \ge 0} A^k$
/// of row-major adjacency matrix `adj` (`N * N`) via Gauss-Jordan / Floyd-Warshall-Kleene
/// elimination in $O(N^3)$ semiring operations (with zero-pivot sparsity pruning).
pub fn kleene_closure_gauss_jordan<S: StarSemiring>(adj: &[S], n: usize) -> Vec<S> {
    assert_eq!(
        adj.len(),
        n * n,
        "kleene_closure_gauss_jordan: expected n * n adjacency matrix"
    );
    if n == 0 {
        return Vec::new();
    }

    let zero = S::zero();
    // `m` tracks non-empty path closure `A+`; finally `A* = I ⊕ A+`.
    let mut m = adj.to_vec();
    let mut col_k = vec![zero.clone(); n];
    let mut row_k = vec![zero.clone(); n];

    for k in 0..n {
        let star_kk = m[k * n + k].star();
        for i in 0..n {
            col_k[i] = m[i * n + k].clone();
        }
        for j in 0..n {
            row_k[j] = m[k * n + j].clone();
        }

        for (i, mik) in col_k.iter().enumerate() {
            if *mik == zero {
                continue;
            }
            let mik_star = mik.mul(&star_kk);
            let row_off = i * n;
            for (j, mkj) in row_k.iter().enumerate() {
                if *mkj == zero {
                    continue;
                }
                let via_k = mik_star.mul(mkj);
                m[row_off + j] = m[row_off + j].add(&via_k);
            }
        }
    }

    let one = S::one();
    for i in 0..n {
        m[i * n + i] = one.add(&m[i * n + i]);
    }
    m
}

/// Build the dense $V \times V$ edge adjacency matrix of `cfg` by summing parallel edges via $\oplus$.
pub fn build_cfg_adjacency_matrix<S: Semiring>(cfg: &FlatCfg, edge_weights: &[S]) -> Vec<S> {
    assert_eq!(
        edge_weights.len(),
        cfg.num_edges,
        "edge_weights length must match cfg.num_edges"
    );
    let n = cfg.num_nodes;
    let mut adj = vec![S::zero(); n * n];
    for u in 0..n {
        for (v, eid) in cfg.out_edges(u) {
            let cell = &mut adj[u * n + v];
            *cell = cell.add(&edge_weights[eid]);
        }
    }
    adj
}

/// Solve forward dataflow purely via global $V \times V$ Gauss-Jordan Kleene matrix elimination
/// ($A^*$): `out[v] = ⊔_u D::act(&A*[u, v], &init[u])`.
pub fn solve_forward_kleene_matrix<S, D>(
    cfg: &FlatCfg,
    edge_weights: &[S],
    init: &[D],
) -> Vec<D>
where
    S: StarSemiring,
    D: SemiringAction<S>,
{
    assert_eq!(init.len(), cfg.num_nodes, "init length must match cfg.num_nodes");
    let n = cfg.num_nodes;
    if n == 0 {
        return Vec::new();
    }
    let adj = build_cfg_adjacency_matrix(cfg, edge_weights);
    let a_star = kleene_closure_gauss_jordan(&adj, n);
    let bottom = D::bottom();
    let mut out = vec![bottom.clone(); n];
    for (u, init_u) in init.iter().enumerate() {
        if *init_u == bottom {
            continue;
        }
        let row = &a_star[u * n..(u + 1) * n];
        for v in 0..n {
            let contrib = D::act(&row[v], init_u);
            out[v].join_assign(&contrib);
        }
    }
    out
}

/// Solve backward dataflow purely via global $V \times V$ Gauss-Jordan Kleene matrix elimination
/// over `cfg.reversed()`.
pub fn solve_backward_kleene_matrix<S, D>(
    cfg: &FlatCfg,
    backward_edge_weights: &[S],
    exit_init: &[D],
) -> Vec<D>
where
    S: StarSemiring,
    D: SemiringAction<S>,
{
    solve_forward_kleene_matrix(&cfg.reversed(), backward_edge_weights, exit_init)
}

/// Pure deterministic Reverse-Postorder (`RPO`) iterative worklist dataflow solver.
pub fn solve_forward_iterative_rpo<S, D>(
    cfg: &FlatCfg,
    edge_weights: &[S],
    init: &[D],
) -> Vec<D>
where
    S: Semiring,
    D: SemiringAction<S>,
{
    assert_eq!(
        edge_weights.len(),
        cfg.num_edges,
        "edge_weights length must match cfg.num_edges"
    );
    assert_eq!(init.len(), cfg.num_nodes, "init length must match cfg.num_nodes");
    let n = cfg.num_nodes;
    if n == 0 {
        return Vec::new();
    }

    let bottom = D::bottom();
    let entries: Vec<u32> = init
        .iter()
        .enumerate()
        .filter_map(|(u, d)| (*d != bottom).then_some(u as u32))
        .collect();
    let rpo = cfg.reverse_postorder(&entries);
    let mut state = init.to_vec();

    let mut changed = true;
    while changed {
        changed = false;
        for &u_u32 in &rpo {
            let u = u_u32 as usize;
            let mut acc = init[u].clone();
            for (p, eid) in cfg.in_edges(u) {
                if state[p] != bottom {
                    let contrib = D::act(&edge_weights[eid], &state[p]);
                    acc.join_assign(&contrib);
                }
            }
            if acc != state[u] {
                state[u] = acc;
                changed = true;
            }
        }
    }
    state
}

/// Generic Algebraic Forward CFG Dataflow Solver:
/// 1. Condenses `cfg` into topological Strongly Connected Components via iterative Tarjan SCC.
/// 2. Accelerates 1-node self-loops in $O(1)$ closed form via `w_self.star()`.
/// 3. Solves cyclic regions (`|SCC| <= GAUSS_JORDAN_SCC_LIMIT`, both reducible natural loops and
///    irreducible multi-entry loops) via local Gauss-Jordan Kleene path elimination $A_{\text{SCC}}^*$.
/// 4. Contracts self-loops via `star()` + runs deterministic RPO worklist propagation and
///    fixed-point convergence verification on larger SCCs.
pub fn solve_forward_dataflow<S, D>(
    cfg: &FlatCfg,
    edge_weights: &[S],
    init: &[D],
) -> Vec<D>
where
    S: StarSemiring,
    D: SemiringAction<S>,
{
    assert_eq!(
        edge_weights.len(),
        cfg.num_edges,
        "edge_weights length must match cfg.num_edges"
    );
    assert_eq!(init.len(), cfg.num_nodes, "init length must match cfg.num_nodes");
    let n = cfg.num_nodes;
    if n == 0 {
        return Vec::new();
    }

    let bottom = D::bottom();
    let zero = S::zero();
    let mut state = init.to_vec();
    let sccs = cfg.tarjan_sccs_topological();

    let mut scc_id = vec![usize::MAX; n];
    let mut local_idx = vec![0usize; n];
    for (sid, comp) in sccs.iter().enumerate() {
        for (pos, &u) in comp.iter().enumerate() {
            scc_id[u as usize] = sid;
            local_idx[u as usize] = pos;
        }
    }

    for (sid, comp) in sccs.iter().enumerate() {
        // Step A: Accumulate finalized cross-SCC incoming contributions from earlier topological SCCs.
        for &u_u32 in comp {
            let u = u_u32 as usize;
            for (p, eid) in cfg.in_edges(u) {
                if scc_id[p] != sid && state[p] != bottom {
                    let contrib = D::act(&edge_weights[eid], &state[p]);
                    state[u].join_assign(&contrib);
                }
            }
        }

        let k = comp.len();
        if k == 1 {
            // Step B1: Single-node SCC with O(1) self-loop Kleene-star acceleration.
            let u = comp[0] as usize;
            let mut self_loop = zero.clone();
            let mut has_self_loop = false;
            for (v, eid) in cfg.out_edges(u) {
                if v == u {
                    self_loop = if has_self_loop {
                        self_loop.add(&edge_weights[eid])
                    } else {
                        has_self_loop = true;
                        edge_weights[eid].clone()
                    };
                }
            }
            if has_self_loop && state[u] != bottom {
                state[u] = D::act(&self_loop.star(), &state[u]);
            }
            continue;
        }

        if k <= GAUSS_JORDAN_SCC_LIMIT {
            // Step B2: Exact local Gauss-Jordan Kleene elimination A_SCC* over the cyclic region.
            let mut local_adj = vec![zero.clone(); k * k];
            for (li, &u_u32) in comp.iter().enumerate() {
                let u = u_u32 as usize;
                for (v, eid) in cfg.out_edges(u) {
                    if scc_id[v] == sid {
                        let lj = local_idx[v];
                        let cell = &mut local_adj[li * k + lj];
                        *cell = cell.add(&edge_weights[eid]);
                    }
                }
            }
            let local_star = kleene_closure_gauss_jordan(&local_adj, k);
            let seeds: Vec<D> = comp.iter().map(|&u| state[u as usize].clone()).collect();
            let mut solved = vec![bottom.clone(); k];
            for (li, seed_i) in seeds.iter().enumerate() {
                if *seed_i == bottom {
                    continue;
                }
                let row = &local_star[li * k..(li + 1) * k];
                for (lj, entry) in row.iter().enumerate() {
                    let contrib = D::act(entry, seed_i);
                    solved[lj].join_assign(&contrib);
                }
            }
            for (li, &u_u32) in comp.iter().enumerate() {
                state[u_u32 as usize] = solved[li].clone();
            }
        }

        // Step C: Deterministic RPO fixed-point verification (& self-loop-accelerated convergence
        // for giant SCCs > GAUSS_JORDAN_SCC_LIMIT).
        let seeds_snapshot: Vec<D> = comp.iter().map(|&u| state[u as usize].clone()).collect();
        let self_stars: Vec<Option<S>> = comp
            .iter()
            .map(|&u_u32| {
                let u = u_u32 as usize;
                let mut sl = zero.clone();
                let mut found = false;
                for (v, eid) in cfg.out_edges(u) {
                    if v == u {
                        sl = if found {
                            sl.add(&edge_weights[eid])
                        } else {
                            found = true;
                            edge_weights[eid].clone()
                        };
                    }
                }
                found.then(|| sl.star())
            })
            .collect();

        let mut changed = true;
        while changed {
            changed = false;
            for (li, &u_u32) in comp.iter().enumerate() {
                let u = u_u32 as usize;
                let mut acc = seeds_snapshot[li].clone();
                for (p, eid) in cfg.in_edges(u) {
                    if scc_id[p] == sid && p != u && state[p] != bottom {
                        let contrib = D::act(&edge_weights[eid], &state[p]);
                        acc.join_assign(&contrib);
                    }
                }
                if let Some(ref sl_star) = self_stars[li]
                    && acc != bottom
                {
                    acc = D::act(sl_star, &acc);
                }
                if acc != state[u] {
                    state[u] = acc;
                    changed = true;
                }
            }
        }
    }

    state
}

/// Generic Algebraic Backward CFG Dataflow Solver:
/// Solves `state[u] = exit_init[u] ⊔ ⊔_{e: u -> v} D::act(&backward_edge_weights[e], &state[v])`
/// by executing [`solve_forward_dataflow`] on `cfg.reversed()`.
pub fn solve_backward_dataflow<S, D>(
    cfg: &FlatCfg,
    backward_edge_weights: &[S],
    exit_init: &[D],
) -> Vec<D>
where
    S: StarSemiring,
    D: SemiringAction<S>,
{
    solve_forward_dataflow(&cfg.reversed(), backward_edge_weights, exit_init)
}

/// Solve 64-slot backward block-level liveness (`(live_in, live_out)`) algebraically from
/// per-block [`LivenessGenKill`] summaries (pre-reduced via [`ComputeBackend`]) and optional
/// per-block boundary `exit_live_out` masks.
pub fn solve_backward_liveness_gen_kill(
    cfg: &FlatCfg,
    block_summaries: &[LivenessGenKill],
    exit_live_out: &[u64],
) -> (Vec<u64>, Vec<u64>) {
    let n = cfg.num_nodes;
    assert_eq!(block_summaries.len(), n);
    assert_eq!(exit_live_out.len(), n);

    // Along forward CFG edge `u -> v`, `live_out[u] ⊇ live_in[v] = summary[v].apply(live_out[v])`.
    let mut back_edges = vec![WithZero::Zero; cfg.num_edges];
    for u in 0..n {
        for (v, eid) in cfg.out_edges(u) {
            back_edges[eid] = WithZero::Val(Opposite(block_summaries[v]));
        }
    }

    let init_out: Vec<LivenessState64> = exit_live_out
        .iter()
        .map(|&bits| LivenessState64::Live(bits))
        .collect();
    let solved_out = solve_backward_dataflow(cfg, &back_edges, &init_out);

    let mut live_out = Vec::with_capacity(n);
    let mut live_in = Vec::with_capacity(n);
    for (u, st) in solved_out.into_iter().enumerate() {
        let out_bits = st.live_bits();
        live_out.push(out_bits);
        live_in.push(block_summaries[u].apply(out_bits));
    }
    (live_in, live_out)
}

/// Solve arbitrary-width virtual-register backward block-level liveness (`(live_in, live_out)`)
/// algebraically using [`LivenessTransfer`] + [`WithZero<Opposite<LivenessTransfer>>`].
pub fn solve_backward_liveness_transfer(
    cfg: &FlatCfg,
    block_summaries: &[LivenessTransfer],
    exit_live_out: &[VRegBitSet],
) -> (Vec<VRegBitSet>, Vec<VRegBitSet>) {
    let n = cfg.num_nodes;
    assert_eq!(block_summaries.len(), n);
    assert_eq!(exit_live_out.len(), n);

    let mut back_edges = vec![WithZero::Zero; cfg.num_edges];
    for u in 0..n {
        for (v, eid) in cfg.out_edges(u) {
            back_edges[eid] = WithZero::Val(Opposite(block_summaries[v].clone()));
        }
    }

    let init_out: Vec<LivenessState> = exit_live_out
        .iter()
        .cloned()
        .map(LivenessState::Live)
        .collect();
    let solved_out = solve_backward_dataflow(cfg, &back_edges, &init_out);

    let mut live_out = Vec::with_capacity(n);
    let mut live_in = Vec::with_capacity(n);
    for (u, st) in solved_out.into_iter().enumerate() {
        let out_bs = st.into_bitset();
        let in_bs = block_summaries[u].apply(&out_bs);
        live_out.push(out_bs);
        live_in.push(in_bs);
    }
    (live_in, live_out)
}

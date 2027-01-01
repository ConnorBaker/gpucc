//! Exact embeddings of gpucc-ir's monoids into gpucc-vk's four GPU kernel monoids.
//!
//! Every codec here is a monoid *embedding*: `encode` is an injective homomorphism from the
//! gpucc-ir monoid (restricted to an explicitly checked domain) into the gpucc-vk kernel monoid,
//! and `decode` is its inverse on the image. A prefix scan can therefore run on the wire type
//! and be decoded element by element, and the result equals the gpucc-ir scan bit for bit.
//!
//! | gpucc-ir monoid | gpucc-vk kernel | Wire form | Exact domain (checked at run time) |
//! |---|---|---|---|
//! | `lexer::DfaEndo` (`[u8; 14]`) | `LexEndo16` | nibble `q` = `table[q]`; states 14 and 15 are fixed points | every table entry `< 14` |
//! | `layout_euler::AffineAlign` (`u32` x 3, overflow-checked) | `AffineAlign` (`u32, u32, u64`, wrapping) | field for field, `post_size` widened | `align` a power of two, `pre_pad < align`, every scanned `post_size <= u32::MAX` |
//! | `dyck::Bicyclic` | `BicyclicDyck` | field for field | `sum(closes) <= u32::MAX` and `sum(opens) <= u32::MAX` |
//! | `dyck::ProductBicyclic` | `BicyclicDyck` | three lanes in one slab, see [`ProductLayout`] | `sum(closes) + sum(opens)` over all three lanes `<= u32::MAX` |
//! | `layout_euler::EulerMonoid` (`i32`, `u32`, additive) | `PolyHashEndo64` | `mul = 1`, `hash = (delta as u32) << 32 \| enter_count` | `sum(abs(delta)) <= i32::MAX` and `sum(enter_count) <= u32::MAX` |
//!
//! Outside its domain a codec refuses (`None`), and the caller runs the scan on the CPU instead,
//! which reproduces gpucc-ir's own overflow behaviour (a panic or a wrap, depending on profile).
//!
//! gpucc-ir's `DyckMonoid` (tagged polycyclic, variable length), `LivenessTransfer` (bit-set
//! transfer functions), `MinAnsvKey`, `Opposite<M>` and `FlaggedMonoid<M>` have no kernel.

use gpucc_ir::algebra::Monoid as IrMonoid;
use gpucc_ir::dyck::{Bicyclic, ProductBicyclic};
use gpucc_ir::layout_euler::{AffineAlign as IrAffineAlign, EulerMonoid};
use gpucc_ir::lexer::{DfaEndo, N_STATES};
use gpucc_vk::{
    AffineAlign as VkAffineAlign, BicyclicDyck, GpuMonoid, LexEndo16, Monoid as VkMonoid,
    PolyHashEndo64,
};
use std::any::TypeId;
use std::ops::Range;

/// The four gpucc-vk SPIR-V scan kernels.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Kernel {
    LexEndo16,
    AffineAlign,
    BicyclicDyck,
    PolyHashEndo64,
}

impl Kernel {
    pub const ALL: [Self; 4] = [
        Self::LexEndo16,
        Self::AffineAlign,
        Self::BicyclicDyck,
        Self::PolyHashEndo64,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::LexEndo16 => "LexEndo16",
            Self::AffineAlign => "AffineAlign",
            Self::BicyclicDyck => "BicyclicDyck",
            Self::PolyHashEndo64 => "PolyHashEndo64",
        }
    }
}

/// Closed `TypeId` dispatch table over the five `gpucc-ir` monoid types with GPU embeddings.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum KernelDispatch {
    DfaEndo,
    AffineAlign,
    Bicyclic,
    ProductBicyclic,
    Euler,
}

impl KernelDispatch {
    /// Resolve `M` directly via `std::any::TypeId::of::<M>()` (zero string matching).
    #[inline]
    pub fn of<M: 'static>() -> Option<Self> {
        let id = TypeId::of::<M>();
        if id == TypeId::of::<DfaEndo>() {
            Some(Self::DfaEndo)
        } else if id == TypeId::of::<IrAffineAlign>() {
            Some(Self::AffineAlign)
        } else if id == TypeId::of::<Bicyclic>() {
            Some(Self::Bicyclic)
        } else if id == TypeId::of::<ProductBicyclic>() {
            Some(Self::ProductBicyclic)
        } else if id == TypeId::of::<EulerMonoid>() {
            Some(Self::Euler)
        } else {
            None
        }
    }

    #[inline]
    pub const fn kernel(self) -> Kernel {
        match self {
            Self::DfaEndo => Kernel::LexEndo16,
            Self::AffineAlign => Kernel::AffineAlign,
            Self::Bicyclic | Self::ProductBicyclic => Kernel::BicyclicDyck,
            Self::Euler => Kernel::PolyHashEndo64,
        }
    }
}

/// A gpucc-ir monoid with an exact element-wise embedding into one gpucc-vk kernel monoid.
///
/// Laws (property-tested in this module):
/// - `decode(encode(x)) == Some(x)` for every `x` that `encode` accepts;
/// - `encode(identity()) == Wire::IDENTITY`;
/// - `encode(a.combine(&b)) == encode(a).combine(encode(b))` whenever the running tally of the
///   whole sequence passes [`KernelMonoid::tally_in_domain`].
///
/// The set of implementors is closed: the backend dispatches on `TypeId` over exactly these types.
pub trait KernelMonoid: IrMonoid + Copy {
    /// The gpucc-vk monoid the scan actually runs on.
    type Wire: GpuMonoid;
    /// Per-sequence accumulator deciding whether the whole scan stays inside the exact domain.
    type Tally: Copy + Default + Send;
    const KERNEL: Kernel;

    /// Encode one element and add it to `tally`. `None` if the element itself has no wire form.
    fn encode(&self, tally: &mut Self::Tally) -> Option<Self::Wire>;

    /// Combine the tallies of two adjacent chunks (order does not matter).
    fn merge_tally(a: Self::Tally, b: Self::Tally) -> Self::Tally;

    /// True iff a sequence with this tally scans identically on the wire and in gpucc-ir.
    fn tally_in_domain(tally: &Self::Tally) -> bool;

    /// Decode one scanned wire element. `None` if it is not the image of any gpucc-ir value.
    fn decode(wire: Self::Wire) -> Option<Self>;

    /// Encode a single element on its own (a one-element sequence).
    fn to_wire(&self) -> Option<Self::Wire> {
        let mut tally = Self::Tally::default();
        let wire = self.encode(&mut tally)?;
        Self::tally_in_domain(&tally).then_some(wire)
    }
}

/// Two saturating `u64` sums; the domain checks compare them against 32-bit limits.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SumTally {
    pub first: u64,
    pub second: u64,
}

impl SumTally {
    #[inline]
    fn add(&mut self, first: u64, second: u64) {
        self.first = self.first.saturating_add(first);
        self.second = self.second.saturating_add(second);
    }

    #[inline]
    fn merged(a: Self, b: Self) -> Self {
        Self {
            first: a.first.saturating_add(b.first),
            second: a.second.saturating_add(b.second),
        }
    }
}

// ============================================================================
// lexer::DfaEndo  <->  LexEndo16
// ============================================================================

const _: () = assert!(N_STATES <= 16, "DfaEndo must fit LexEndo16's 16 nibbles");

/// Nibbles `N_STATES..16` of every encoded `DfaEndo`: those unused states map to themselves, so
/// the image is closed under `LexEndo16::combine` and the gpucc-ir identity maps to
/// `LexEndo16::IDENTITY`.
const LEX_PAD_NIBBLES: u64 = {
    let mut pad = 0u64;
    let mut q = N_STATES;
    while q < 16 {
        pad |= (q as u64) << (q * 4);
        q += 1;
    }
    pad
};

/// The nibbles of the real states `0..N_STATES`.
const LEX_STATE_MASK: u64 = if N_STATES == 16 {
    u64::MAX
} else {
    (1u64 << (N_STATES * 4)) - 1
};

const BYTE_LSBS: u64 = 0x0101_0101_0101_0101;
const BYTE_MSBS: u64 = 0x8080_8080_8080_8080;

/// Byte `i` of the result is nibble `i` of `x`.
#[inline(always)]
const fn spread_nibbles(x: u32) -> u64 {
    let mut t = x as u64;
    t = (t | (t << 16)) & 0x0000_FFFF_0000_FFFF;
    t = (t | (t << 8)) & 0x00FF_00FF_00FF_00FF;
    (t | (t << 4)) & 0x0F0F_0F0F_0F0F_0F0F
}

/// Inverse of [`spread_nibbles`]; every byte of `t` must be below 16.
#[inline(always)]
const fn squeeze_nibbles(t: u64) -> u32 {
    let mut t = (t | (t >> 4)) & 0x00FF_00FF_00FF_00FF;
    t = (t | (t >> 8)) & 0x0000_FFFF_0000_FFFF;
    (t | (t >> 16)) as u32
}

/// True iff every byte of `bytes` is a real state, i.e. below `N_STATES`.
///
/// Adding `0x80 - N_STATES` sets a byte's top bit exactly when the byte is `>= N_STATES`; bytes
/// `>= 0x80` are caught by the `bytes |` term (their carries can only add further hits).
#[inline(always)]
const fn all_bytes_are_states(bytes: u64) -> bool {
    let limit = BYTE_LSBS * (0x80 - N_STATES as u64);
    ((bytes | bytes.wrapping_add(limit)) & BYTE_MSBS) == 0
}

impl KernelMonoid for DfaEndo {
    type Wire = LexEndo16;
    type Tally = ();
    const KERNEL: Kernel = Kernel::LexEndo16;

    /// `LexEndo16::combine` computes `out[q] = rhs[self[q]]`, the same diagram order as
    /// `DfaEndo::combine` (`table[s] = other.table[self.table[s]]`).
    #[inline]
    fn encode(&self, _tally: &mut ()) -> Option<LexEndo16> {
        let mut bytes = [0u8; 16];
        bytes[..N_STATES].copy_from_slice(&self.table);
        let wide = u128::from_le_bytes(bytes);
        let (low, high) = (wide as u64, (wide >> 64) as u64);
        if !(all_bytes_are_states(low) && all_bytes_are_states(high)) {
            return None;
        }
        let packed = u64::from(squeeze_nibbles(low)) | (u64::from(squeeze_nibbles(high)) << 32);
        Some(LexEndo16(packed | LEX_PAD_NIBBLES))
    }

    #[inline]
    fn merge_tally(_a: (), _b: ()) {}

    #[inline]
    fn tally_in_domain(_tally: &()) -> bool {
        true
    }

    #[inline]
    fn decode(wire: LexEndo16) -> Option<Self> {
        let states = wire.0 & LEX_STATE_MASK;
        let low = spread_nibbles(states as u32);
        let high = spread_nibbles((states >> 32) as u32);
        let pads_fixed = (wire.0 & !LEX_STATE_MASK) == LEX_PAD_NIBBLES;
        if !(pads_fixed && all_bytes_are_states(low) && all_bytes_are_states(high)) {
            return None;
        }
        let bytes = (u128::from(low) | (u128::from(high) << 64)).to_le_bytes();
        let mut table = [0u8; N_STATES];
        table.copy_from_slice(&bytes[..N_STATES]);
        Some(Self { table })
    }
}

// ============================================================================
// layout_euler::AffineAlign  <->  gpucc_vk::AffineAlign
// ============================================================================

impl KernelMonoid for IrAffineAlign {
    type Wire = VkAffineAlign;
    type Tally = ();
    const KERNEL: Kernel = Kernel::AffineAlign;

    /// Both sides compute `F(x) = align_up(x + pre_pad, align) + post_size` with the same two-case
    /// composition; gpucc-ir checks `u32` overflow, gpucc-vk wraps in `u64`.
    #[inline]
    fn encode(&self, _tally: &mut ()) -> Option<VkAffineAlign> {
        VkAffineAlign::try_new(self.pre_pad, self.align, u64::from(self.post_size))
    }

    #[inline]
    fn merge_tally(_a: (), _b: ()) {}

    #[inline]
    fn tally_in_domain(_tally: &()) -> bool {
        true
    }

    /// Rejects any scanned element whose `post_size` left `u32`.
    ///
    /// Why checking every prefix is enough: in exact integers a prefix's `post_size` grows by
    /// less than `2^34` per element, so the first prefix above `u32::MAX` is still far below
    /// `2^64` and the wrapping `u64` kernel shows it unwrapped. If no prefix is rejected, every
    /// intermediate value of gpucc-ir's left fold is bounded by the accepted `post_size` of the
    /// same step (each is at most the next multiple of the alignment below `2^32`), so the
    /// overflow-checked `u32` fold computes the same numbers without overflowing.
    #[inline]
    fn decode(wire: VkAffineAlign) -> Option<Self> {
        Some(Self {
            align: wire.align(),
            pre_pad: wire.pre_pad(),
            post_size: u32::try_from(wire.post_size()).ok()?,
        })
    }
}

// ============================================================================
// dyck::Bicyclic  <->  BicyclicDyck
// ============================================================================

impl KernelMonoid for Bicyclic {
    type Wire = BicyclicDyck;
    /// `first = sum(closes)`, `second = sum(opens)`.
    type Tally = SumTally;
    const KERNEL: Kernel = Kernel::BicyclicDyck;

    #[inline]
    fn encode(&self, tally: &mut SumTally) -> Option<BicyclicDyck> {
        tally.add(u64::from(self.closes), u64::from(self.opens));
        Some(BicyclicDyck::new(self.closes, self.opens))
    }

    #[inline]
    fn merge_tally(a: SumTally, b: SumTally) -> SumTally {
        SumTally::merged(a, b)
    }

    /// Any product of a contiguous run has `closes <= sum(closes)` and `opens <= sum(opens)`, so
    /// within these bounds neither gpucc-ir's plain `u32` arithmetic nor the kernel's wrapping
    /// arithmetic ever overflows, in any association order.
    #[inline]
    fn tally_in_domain(tally: &SumTally) -> bool {
        tally.first <= u64::from(u32::MAX) && tally.second <= u64::from(u32::MAX)
    }

    #[inline]
    fn decode(wire: BicyclicDyck) -> Option<Self> {
        Some(Self {
            closes: wire.closes,
            opens: wire.opens,
        })
    }
}

// ============================================================================
// layout_euler::EulerMonoid  <->  PolyHashEndo64 { mul: 1, .. }
// ============================================================================

impl KernelMonoid for EulerMonoid {
    type Wire = PolyHashEndo64;
    /// `first = sum(abs(delta_depth))`, `second = sum(enter_count)`.
    type Tally = SumTally;
    const KERNEL: Kernel = Kernel::PolyHashEndo64;

    /// `PolyHashEndo64 { mul: 1, hash: h1 } ⊗ { mul: 1, hash: h2 } = { mul: 1, hash: h1 + h2 }`
    /// (mod `2^64`): the `mul == 1` elements are the additive group of `u64`. `enter_count` sits in
    /// the low half and `delta_depth` (two's complement) in the high half.
    #[inline]
    fn encode(&self, tally: &mut SumTally) -> Option<PolyHashEndo64> {
        tally.add(
            u64::from(self.delta_depth.unsigned_abs()),
            u64::from(self.enter_count),
        );
        let high = u64::from(self.delta_depth as u32) << 32;
        Some(PolyHashEndo64::new(1, high | u64::from(self.enter_count)))
    }

    #[inline]
    fn merge_tally(a: SumTally, b: SumTally) -> SumTally {
        SumTally::merged(a, b)
    }

    /// With `sum(enter_count) <= u32::MAX` the low half never carries into the high half, and with
    /// `sum(abs(delta)) <= i32::MAX` no partial sum of deltas leaves `i32`, so gpucc-ir's plain
    /// `i32`/`u32` additions never overflow, in any association order.
    #[inline]
    fn tally_in_domain(tally: &SumTally) -> bool {
        tally.first <= i32::MAX as u64 && tally.second <= u64::from(u32::MAX)
    }

    #[inline]
    fn decode(wire: PolyHashEndo64) -> Option<Self> {
        if wire.mul != 1 {
            return None;
        }
        Some(Self {
            delta_depth: (wire.hash >> 32) as u32 as i32,
            enter_count: wire.hash as u32,
        })
    }
}

// ============================================================================
// dyck::ProductBicyclic  <->  three BicyclicDyck lanes in one slab
// ============================================================================

/// Flat slab layout that scans a `ProductBicyclic` sequence with **one** `BicyclicDyck` scan.
///
/// `ProductBicyclic` is the direct product of three `Bicyclic` monoids (`{}`, `()`, `[]`), so its
/// scan is three independent lane scans. The slab holds the lanes back to back, separated by
/// gpucc-vk's `BicyclicDyck::tu_boundary_drain` element (the same trick as
/// `AdaptiveWaveEngine::dyck_multi_tu_wave`):
///
/// ```text
/// lane 0 (n elements) | drain(sum opens of lane 0) | lane 1 | drain(sum opens of lane 1) | lane 2
/// ```
///
/// A drain closes at least as many delimiters as its lane could have left open, so the running
/// state after it is `(base_closes, 0)`, and `(base_closes, 0) ⊗ (c, o) = (base_closes + c, o)`.
/// Lane `k`'s prefix `i` is therefore the scanned slab element with `base_closes` subtracted.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ProductLayout {
    n: usize,
}

impl ProductLayout {
    pub const LANES: usize = 3;

    /// Layout for `n >= 1` elements, or `None` if the slab length would overflow `usize`.
    pub fn new(n: usize) -> Option<Self> {
        if n == 0 {
            return None;
        }
        n.checked_mul(Self::LANES)?.checked_add(Self::LANES - 1)?;
        Some(Self { n })
    }

    /// Elements per lane.
    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Total slab elements: three lanes plus two drains.
    #[inline]
    pub fn wire_len(&self) -> usize {
        self.n * Self::LANES + (Self::LANES - 1)
    }

    /// Slab range of lane `lane`.
    #[inline]
    pub fn lane_range(&self, lane: usize) -> Range<usize> {
        let start = lane * (self.n + 1);
        start..start + self.n
    }

    /// Slab index of the drain that follows lane `lane` (`lane < LANES - 1`).
    #[inline]
    pub fn boundary_index(&self, lane: usize) -> usize {
        lane * (self.n + 1) + self.n
    }

    /// True iff the whole slab stays inside `BicyclicDyck`'s `u32` associativity domain: the
    /// drains add `sum(opens)` of lanes 0 and 1 to the slab's closes, so bound everything at once.
    pub fn in_domain(lane_tallies: &[SumTally; Self::LANES]) -> bool {
        let mut total = 0u64;
        for tally in lane_tallies {
            total = total
                .saturating_add(tally.first)
                .saturating_add(tally.second);
        }
        total <= u64::from(u32::MAX)
    }

    /// The drain written after a lane with this tally. Call only after [`Self::in_domain`].
    #[inline]
    pub fn boundary(lane_tally: &SumTally) -> BicyclicDyck {
        BicyclicDyck::tu_boundary_drain(lane_tally.second as u32)
    }

    /// Running state entering each lane, read from the scanned slab. `None` if a drain failed to
    /// zero the open count (cannot happen inside the domain).
    pub fn bases(&self, scanned: &[BicyclicDyck]) -> Option<[BicyclicDyck; Self::LANES]> {
        let mut bases = [BicyclicDyck::IDENTITY; Self::LANES];
        for (lane, base) in bases.iter_mut().enumerate().skip(1) {
            *base = *scanned.get(self.boundary_index(lane - 1))?;
            if base.opens != 0 {
                return None;
            }
        }
        Some(bases)
    }

    /// Inclusive prefix `items[0] ⊗ ... ⊗ items[i]` from the inclusive-scanned slab.
    #[inline]
    pub fn decode_at(
        &self,
        scanned: &[BicyclicDyck],
        bases: &[BicyclicDyck; Self::LANES],
        i: usize,
    ) -> Option<ProductBicyclic> {
        let mut out = [Bicyclic::default(); Self::LANES];
        for (lane, slot) in out.iter_mut().enumerate() {
            let prefix = scanned.get(self.lane_range(lane).start + i)?;
            *slot = Bicyclic {
                closes: prefix.closes.checked_sub(bases[lane].closes)?,
                opens: prefix.opens,
            };
        }
        Some(ProductBicyclic(out))
    }

    /// Single-threaded reference encoder (the backend fills the same layout in parallel).
    pub fn encode_flat(items: &[ProductBicyclic]) -> Option<(Self, Vec<BicyclicDyck>)> {
        let layout = Self::new(items.len())?;
        let mut slab = vec![BicyclicDyck::IDENTITY; layout.wire_len()];
        let mut tallies = [SumTally::default(); Self::LANES];
        for (lane, tally) in tallies.iter_mut().enumerate() {
            let range = layout.lane_range(lane);
            for (slot, item) in slab[range].iter_mut().zip(items) {
                *slot = item.0[lane].encode(tally)?;
            }
        }
        if !Self::in_domain(&tallies) {
            return None;
        }
        for (lane, tally) in tallies.iter().enumerate().take(Self::LANES - 1) {
            slab[layout.boundary_index(lane)] = Self::boundary(tally);
        }
        Some((layout, slab))
    }

    /// Single-threaded reference decoder for the inclusive-scanned slab.
    pub fn decode_flat(&self, scanned: &[BicyclicDyck]) -> Option<Vec<ProductBicyclic>> {
        let bases = self.bases(scanned)?;
        (0..self.n)
            .map(|i| self.decode_at(scanned, &bases, i))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpucc_ir::algebra::{ComputeBackend, SequentialBackend};
    use gpucc_vk::monoid::cpu_inclusive_scan;

    /// xorshift64*: deterministic, dependency-free test randomness.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    fn random_dfa(rng: &mut Rng) -> DfaEndo {
        let mut table = [0u8; N_STATES];
        for slot in &mut table {
            *slot = rng.below(N_STATES as u64) as u8;
        }
        DfaEndo { table }
    }

    fn random_affine(rng: &mut Rng) -> IrAffineAlign {
        let align = 1u32 << rng.below(13);
        IrAffineAlign {
            align,
            pre_pad: rng.below(u64::from(align)) as u32,
            post_size: rng.below(1 << 12) as u32,
        }
    }

    fn random_bicyclic(rng: &mut Rng) -> Bicyclic {
        Bicyclic {
            closes: rng.below(4) as u32,
            opens: rng.below(4) as u32,
        }
    }

    fn random_product(rng: &mut Rng) -> ProductBicyclic {
        ProductBicyclic([
            random_bicyclic(rng),
            random_bicyclic(rng),
            random_bicyclic(rng),
        ])
    }

    fn random_euler(rng: &mut Rng) -> EulerMonoid {
        EulerMonoid {
            delta_depth: rng.below(2001) as i32 - 1000,
            enter_count: rng.below(1000) as u32,
        }
    }

    /// Round trip, identity and homomorphism laws on random pairs.
    fn check_embedding_laws<K: KernelMonoid>(seed: u64, mut sample: impl FnMut(&mut Rng) -> K) {
        let mut rng = Rng(seed);
        assert_eq!(K::identity().to_wire(), Some(K::Wire::IDENTITY));
        assert_eq!(K::decode(K::Wire::IDENTITY), Some(K::identity()));
        for _ in 0..20_000 {
            let a = sample(&mut rng);
            let b = sample(&mut rng);
            let (wa, wb) = (a.to_wire().unwrap(), b.to_wire().unwrap());
            assert_eq!(K::decode(wa), Some(a), "round trip of {a:?}");
            assert_eq!(K::decode(wb), Some(b), "round trip of {b:?}");
            let ab = a.combine(&b);
            assert_eq!(
                wa.combine(wb),
                ab.to_wire().unwrap(),
                "encode({a:?} * {b:?}) != encode(a) * encode(b)"
            );
            assert_eq!(K::decode(wa.combine(wb)), Some(ab));
        }
    }

    /// The wire scan, decoded, equals gpucc-ir's sequential scan on random sequences.
    fn check_scan_equivalence<K: KernelMonoid>(seed: u64, mut sample: impl FnMut(&mut Rng) -> K) {
        let mut rng = Rng(seed);
        for len in [0usize, 1, 2, 3, 17, 255, 256, 257, 4099] {
            let items: Vec<K> = (0..len).map(|_| sample(&mut rng)).collect();
            let mut tally = K::Tally::default();
            let wire: Vec<K::Wire> = items
                .iter()
                .map(|item| item.encode(&mut tally).unwrap())
                .collect();
            assert!(K::tally_in_domain(&tally));
            let decoded: Vec<K> = cpu_inclusive_scan(&wire)
                .into_iter()
                .map(|w| K::decode(w).unwrap())
                .collect();
            assert_eq!(decoded, SequentialBackend.inclusive_scan(&items), "len {len}");
        }
    }

    #[test]
    fn dfa_endo_embeds_exactly_into_lex_endo16() {
        check_embedding_laws(0xD0FA, random_dfa);
        check_scan_equivalence(0xD0FB, random_dfa);
    }

    #[test]
    fn dfa_endo_generators_from_every_source_byte_round_trip_and_compose() {
        let lookaheads = [None, Some(b'/'), Some(b'*'), Some(b'"'), Some(b'('), Some(b'\n')];
        let mut generators = Vec::new();
        for byte in 0u8..=255 {
            for next in lookaheads {
                for next2 in [None, Some(b'(')] {
                    generators.push(DfaEndo::from_bytes(byte, next, next2));
                }
            }
        }
        generators.dedup();
        let wires: Vec<LexEndo16> = generators.iter().map(|g| g.to_wire().unwrap()).collect();
        for (generator, &wire) in generators.iter().zip(&wires) {
            assert_eq!(DfaEndo::decode(wire), Some(*generator));
            assert_eq!(wire.0 >> 56, 0xFE, "pad nibbles must stay fixed points");
        }
        let mut rng = Rng(0x1E7);
        for _ in 0..50_000 {
            let i = rng.below(generators.len() as u64) as usize;
            let j = rng.below(generators.len() as u64) as usize;
            assert_eq!(
                DfaEndo::decode(wires[i].combine(wires[j])),
                Some(generators[i].combine(&generators[j]))
            );
        }
    }

    #[test]
    fn nibble_spread_and_squeeze_are_inverse_and_state_check_is_exact() {
        let mut rng = Rng(0x5A17);
        for _ in 0..100_000 {
            let x = rng.next() as u32;
            let spread = spread_nibbles(x);
            for (i, byte) in spread.to_le_bytes().into_iter().enumerate() {
                assert_eq!(u32::from(byte), (x >> (4 * i)) & 0xF);
            }
            assert_eq!(squeeze_nibbles(spread), x);
            let bytes = rng.next();
            let expect = bytes.to_le_bytes().iter().all(|&b| usize::from(b) < N_STATES);
            assert_eq!(all_bytes_are_states(bytes), expect, "{bytes:#018x}");
            // Mostly-valid words with one planted out-of-range byte, at every position.
            let valid = spread_nibbles(x) % (BYTE_LSBS * N_STATES as u64 / 2 + 1);
            let position = rng.below(8) * 8;
            let planted = (valid & !(0xFF << position)) | (rng.below(256) << position);
            let expect = planted.to_le_bytes().iter().all(|&b| usize::from(b) < N_STATES);
            assert_eq!(all_bytes_are_states(planted), expect, "{planted:#018x}");
        }
        for byte in 0u64..=255 {
            for position in 0..8 {
                let word = byte << (position * 8);
                assert_eq!(all_bytes_are_states(word), (byte as usize) < N_STATES);
            }
        }
    }

    #[test]
    fn dfa_endo_codec_rejects_values_outside_the_embedding() {
        for position in 0..N_STATES {
            for value in [N_STATES as u8, 15, 16, 0x7F, 0x80, 0xFF] {
                let mut bad = DfaEndo::identity();
                bad.table[position] = value;
                assert_eq!(bad.to_wire(), None, "table[{position}] = {value}");
            }
        }
        for position in 0..N_STATES {
            for nibble in [14u64, 15] {
                let cleared = LexEndo16::IDENTITY.0 & !(0xF << (position * 4));
                let wire = LexEndo16(cleared | (nibble << (position * 4)));
                assert_eq!(DfaEndo::decode(wire), None, "nibble {position} = {nibble}");
            }
        }
        // A LexEndo16 that moves a real state onto pad state 15, or moves a pad state.
        assert_eq!(DfaEndo::decode(LexEndo16(LexEndo16::IDENTITY.0 | 0xF)), None);
        assert_eq!(DfaEndo::decode(LexEndo16::constant(0)), None);
        assert_eq!(
            DfaEndo::decode(LexEndo16(LEX_PAD_NIBBLES)),
            Some(DfaEndo { table: [0; N_STATES] })
        );
    }

    #[test]
    fn affine_align_embeds_exactly_into_vk_affine_align() {
        check_embedding_laws(0xAFF1, random_affine);
        check_scan_equivalence(0xAFF2, random_affine);
        // Plain struct fields, the form `layout_struct` scans.
        check_scan_equivalence(0xAFF3, |rng| {
            IrAffineAlign::field(1 << rng.below(7), rng.below(4096) as u32)
        });
    }

    #[test]
    fn affine_align_codec_rejects_invalid_and_overflowed_values() {
        let not_pow2 = IrAffineAlign { align: 3, pre_pad: 0, post_size: 1 };
        let pad_too_big = IrAffineAlign { align: 4, pre_pad: 4, post_size: 1 };
        assert_eq!(not_pow2.to_wire(), None);
        assert_eq!(pad_too_big.to_wire(), None);

        // Two fields whose exact layout needs 2^32 bytes: the u64 wire scan shows the true size
        // and decode refuses it, where gpucc-ir's checked u32 arithmetic would panic.
        let big = IrAffineAlign::field(1, u32::MAX).to_wire().unwrap();
        let one = IrAffineAlign::field(1, 1).to_wire().unwrap();
        let sum = big.combine(one);
        assert_eq!(sum.post_size(), 1 << 32);
        assert_eq!(IrAffineAlign::decode(sum), None);
        assert!(IrAffineAlign::decode(big).is_some());
    }

    #[test]
    fn bicyclic_embeds_exactly_into_bicyclic_dyck() {
        check_embedding_laws(0xB1C1, random_bicyclic);
        check_scan_equivalence(0xB1C2, random_bicyclic);
    }

    #[test]
    fn bicyclic_tally_bounds_the_u32_domain() {
        let mut tally = SumTally::default();
        let huge = Bicyclic { closes: u32::MAX, opens: 0 };
        huge.encode(&mut tally).unwrap();
        assert!(Bicyclic::tally_in_domain(&tally));
        Bicyclic { closes: 1, opens: 0 }.encode(&mut tally).unwrap();
        assert!(!Bicyclic::tally_in_domain(&tally));
        // Merging per-chunk tallies is the same as tallying the whole sequence.
        let merged = Bicyclic::merge_tally(
            SumTally { first: u64::from(u32::MAX), second: 3 },
            SumTally { first: 1, second: 4 },
        );
        assert_eq!(merged, SumTally { first: 1 << 32, second: 7 });
        assert!(!Bicyclic::tally_in_domain(&merged));
    }

    #[test]
    fn euler_monoid_embeds_exactly_into_unit_multiplier_poly_hash() {
        check_embedding_laws(0xE0_1E, random_euler);
        check_scan_equivalence(0xE0_2E, random_euler);
        check_scan_equivalence(0xE0_3E, |rng| {
            if rng.below(2) == 0 {
                EulerMonoid::enter()
            } else {
                EulerMonoid::exit()
            }
        });
    }

    #[test]
    fn euler_codec_handles_negative_depths_and_rejects_foreign_wires() {
        let down = EulerMonoid { delta_depth: -3, enter_count: 7 };
        let wire = down.to_wire().unwrap();
        assert_eq!(wire, PolyHashEndo64::new(1, 0xFFFF_FFFD_0000_0007));
        assert_eq!(EulerMonoid::decode(wire), Some(down));
        assert_eq!(EulerMonoid::decode(PolyHashEndo64::from_byte(b'x')), None);

        let mut tally = SumTally::default();
        EulerMonoid { delta_depth: i32::MAX, enter_count: 0 }.encode(&mut tally).unwrap();
        assert!(EulerMonoid::tally_in_domain(&tally));
        EulerMonoid { delta_depth: -1, enter_count: 0 }.encode(&mut tally).unwrap();
        assert!(!EulerMonoid::tally_in_domain(&tally), "conservative: bounds abs(delta)");
        assert_eq!(
            EulerMonoid { delta_depth: i32::MIN, enter_count: 0 }.to_wire(),
            None
        );
    }

    #[test]
    fn product_bicyclic_slab_scan_equals_three_independent_scans() {
        let mut rng = Rng(0x9D0C);
        for len in [1usize, 2, 3, 17, 255, 256, 257, 4099] {
            let items: Vec<ProductBicyclic> = (0..len).map(|_| random_product(&mut rng)).collect();
            let (layout, slab) = ProductLayout::encode_flat(&items).unwrap();
            assert_eq!(slab.len(), 3 * len + 2);
            assert_eq!(layout.wire_len(), slab.len());
            let decoded = layout.decode_flat(&cpu_inclusive_scan(&slab)).unwrap();
            assert_eq!(decoded, SequentialBackend.inclusive_scan(&items), "len {len}");
        }
    }

    #[test]
    fn product_bicyclic_lanes_stay_independent_when_a_lane_ends_unbalanced() {
        // Lane 0 ends with opens outstanding and lane 1 starts with closes: without the drain the
        // closes of lane 1 would cancel against lane 0's opens.
        let open0 = ProductBicyclic([
            Bicyclic { closes: 0, opens: 5 },
            Bicyclic { closes: 2, opens: 0 },
            Bicyclic { closes: 1, opens: 1 },
        ]);
        let items = vec![open0; 9];
        let (layout, slab) = ProductLayout::encode_flat(&items).unwrap();
        assert_eq!(slab[layout.boundary_index(0)], BicyclicDyck::new(45, 0));
        assert_eq!(slab[layout.boundary_index(1)], BicyclicDyck::new(0, 0));
        let scanned = cpu_inclusive_scan(&slab);
        assert_eq!(
            layout.decode_flat(&scanned).unwrap(),
            SequentialBackend.inclusive_scan(&items)
        );
    }

    #[test]
    fn product_layout_rejects_empty_and_out_of_domain_sequences() {
        assert_eq!(ProductLayout::new(0), None);
        assert!(ProductLayout::encode_flat(&[]).is_none());
        let heavy = ProductBicyclic([
            Bicyclic { closes: u32::MAX / 2, opens: 0 },
            Bicyclic { closes: 0, opens: u32::MAX / 2 },
            Bicyclic { closes: 2, opens: 0 },
        ]);
        assert!(ProductLayout::encode_flat(&[heavy]).is_none());
        let light = ProductBicyclic([
            Bicyclic { closes: u32::MAX / 2, opens: 0 },
            Bicyclic { closes: 0, opens: u32::MAX / 2 },
            Bicyclic { closes: 1, opens: 0 },
        ]);
        assert!(ProductLayout::encode_flat(&[light]).is_some());
    }
}

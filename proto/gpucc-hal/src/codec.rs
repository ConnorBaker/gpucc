//! Zero-copy `TypeId` GPU kernel dispatch and thin algebraic embeddings for `gpucc-hal`.
//!
//! Because `gpucc-algebra` defines the canonical `#[repr(C)]` monoids shared directly between
//! `gpucc-ir` and `gpucc-vk`, the four SPIR-V 1.6 kernel monoids require **zero element-by-element
//! repacking**:
//!
//! | Monoid | gpucc-vk kernel | Transfer into `UnifiedBuffer` | Domain check |
//! |---|---|---|---|
//! | `LexEndo16` (`u64`, 8 B) | `LexEndo16` | Direct `copy_from_slice` (`memcpy`) | Unconditional (`2^64`) |
//! | `AffineAlign` (`(u32, u32, u64)`, 16 B) | `AffineAlign` | Direct `copy_from_slice` (`memcpy`) | `align.is_power_of_two() && pre_pad < align` |
//! | `BicyclicDyck` / `Bicyclic` (`(u32, u32)`, 8 B) | `BicyclicDyck` | Direct `copy_from_slice` (`memcpy`) | `sum(closes) <= u32::MAX && sum(opens) <= u32::MAX` |
//! | `PolyHashEndo64` (`(u64, u64)`, 16 B) | `PolyHashEndo64` | Direct `copy_from_slice` (`memcpy`) | Unconditional (`2^128`) |
//!
//! Only IR types with different layouts (`gpucc_ir::lexer::DfaEndo` `[u8; 16]`, `ProductBicyclic` 3-lane slab,
//! and `EulerMonoid` `(i32, u32)` -> `PolyHashEndo64 { mul: 1, .. }`) use a thin homomorphic adapter.

use gpucc_algebra::{
    AffineAlign, BicyclicDyck, DfaEndo as AlgebraDfaEndo, EulerMonoid, LexEndo16, Monoid,
    PolyHashEndo64, ProductBicyclic,
};
use gpucc_ir::lexer::{DfaEndo, N_STATES};
use gpucc_vk::GpuMonoid;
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

/// Closed `TypeId` dispatch table over all monoid types accelerated on Vulkan 1.4.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum KernelDispatch {
    /// Zero-copy `LexEndo16` (`8 B` `#[repr(C)]`).
    LexEndo16,
    /// Zero-copy `#[repr(transparent)]` `gpucc_algebra::DfaEndo(LexEndo16)`.
    AlgebraDfaEndo,
    /// `gpucc_ir::lexer::DfaEndo` (`[u8; 16]`) packed via `gpucc_algebra::DfaEndo`.
    DfaEndo,
    /// Zero-copy `AffineAlign` (`16 B` `#[repr(C, align(16))]`).
    AffineAlign,
    /// Zero-copy `BicyclicDyck` / `Bicyclic` (`8 B` `#[repr(C, align(8))]`).
    Bicyclic,
    /// `ProductBicyclic` (`[BicyclicDyck; 3]`), 3 lanes in one `BicyclicDyck` slab.
    ProductBicyclic,
    /// Zero-copy `PolyHashEndo64` (`16 B` `#[repr(C, align(16))]`).
    PolyHashEndo64,
    /// `EulerMonoid` (`(i32, u32)`) embedded into `PolyHashEndo64 { mul: 1, .. }`.
    Euler,
}

impl KernelDispatch {
    /// Resolve `M` directly via `std::any::TypeId::of::<M>()` (zero string matching).
    #[inline]
    pub fn of<M: 'static>() -> Option<Self> {
        let id = TypeId::of::<M>();
        if id == TypeId::of::<LexEndo16>() {
            Some(Self::LexEndo16)
        } else if id == TypeId::of::<AlgebraDfaEndo>() {
            Some(Self::AlgebraDfaEndo)
        } else if id == TypeId::of::<DfaEndo>() {
            Some(Self::DfaEndo)
        } else if id == TypeId::of::<AffineAlign>() {
            Some(Self::AffineAlign)
        } else if id == TypeId::of::<BicyclicDyck>() {
            Some(Self::Bicyclic)
        } else if id == TypeId::of::<ProductBicyclic>() {
            Some(Self::ProductBicyclic)
        } else if id == TypeId::of::<PolyHashEndo64>() {
            Some(Self::PolyHashEndo64)
        } else if id == TypeId::of::<EulerMonoid>() {
            Some(Self::Euler)
        } else {
            None
        }
    }

    #[inline]
    pub const fn kernel(self) -> Kernel {
        match self {
            Self::LexEndo16 | Self::AlgebraDfaEndo | Self::DfaEndo => Kernel::LexEndo16,
            Self::AffineAlign => Kernel::AffineAlign,
            Self::Bicyclic | Self::ProductBicyclic => Kernel::BicyclicDyck,
            Self::PolyHashEndo64 | Self::Euler => Kernel::PolyHashEndo64,
        }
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
    pub fn add(&mut self, first: u64, second: u64) {
        self.first = self.first.saturating_add(first);
        self.second = self.second.saturating_add(second);
    }

    #[inline]
    pub fn merged(a: Self, b: Self) -> Self {
        Self {
            first: a.first.saturating_add(b.first),
            second: a.second.saturating_add(b.second),
        }
    }
}

/// Fast domain check for zero-copy `AffineAlign` slices (`align.is_power_of_two() && pre_pad < align`).
#[inline]
pub fn affine_slice_in_domain(items: &[AffineAlign]) -> bool {
    items.iter().all(|a| a.is_valid())
}

/// Fast `u32` associativity-domain check for zero-copy `BicyclicDyck` slices.
#[inline]
pub fn bicyclic_slice_in_domain(items: &[BicyclicDyck]) -> bool {
    let mut tally = SumTally::default();
    for item in items {
        tally.add(u64::from(item.closes), u64::from(item.opens));
    }
    tally.first <= u64::from(u32::MAX) && tally.second <= u64::from(u32::MAX)
}

/// A monoid whose representation differs from its target `GpuMonoid` wire type (`lexer::DfaEndo`
/// `[u8; 16]` -> `LexEndo16`, and `EulerMonoid` `(i32, u32)` -> `PolyHashEndo64`).
pub trait KernelMonoid: Monoid + Copy {
    type Wire: GpuMonoid;
    type Tally: Copy + Default + Send;
    const KERNEL: Kernel;

    fn encode(&self, tally: &mut Self::Tally) -> Option<Self::Wire>;
    fn merge_tally(a: Self::Tally, b: Self::Tally) -> Self::Tally;
    fn tally_in_domain(tally: &Self::Tally) -> bool;
    fn decode(wire: Self::Wire) -> Option<Self>;

    fn to_wire(&self) -> Option<Self::Wire> {
        let mut tally = Self::Tally::default();
        let wire = self.encode(&mut tally)?;
        Self::tally_in_domain(&tally).then_some(wire)
    }
}

// ============================================================================
// lexer::DfaEndo ([u8; 16])  <->  LexEndo16 (via gpucc_algebra::DfaEndo)
// ============================================================================

const _: () = assert!(N_STATES <= 16, "DfaEndo must fit LexEndo16's 16 nibbles");

impl KernelMonoid for DfaEndo {
    type Wire = LexEndo16;
    type Tally = ();
    const KERNEL: Kernel = Kernel::LexEndo16;

    #[inline]
    fn encode(&self, _tally: &mut ()) -> Option<LexEndo16> {
        AlgebraDfaEndo::pack_table::<N_STATES>(&self.table)
    }

    #[inline]
    fn merge_tally(_a: (), _b: ()) {}

    #[inline]
    fn tally_in_domain(_tally: &()) -> bool {
        true
    }

    #[inline]
    fn decode(wire: LexEndo16) -> Option<Self> {
        AlgebraDfaEndo::unpack_table::<N_STATES>(wire).map(|table| Self { table })
    }
}

// ============================================================================
// EulerMonoid ((i32, u32))  <->  PolyHashEndo64 { mul: 1, .. }
// ============================================================================

impl KernelMonoid for EulerMonoid {
    type Wire = PolyHashEndo64;
    type Tally = SumTally;
    const KERNEL: Kernel = Kernel::PolyHashEndo64;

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
// ProductBicyclic ([BicyclicDyck; 3])  <->  three BicyclicDyck lanes in one slab
// ============================================================================

/// Flat slab layout that scans a `ProductBicyclic` sequence with **one** `BicyclicDyck` scan:
/// `lane 0 (n) | drain(sum opens 0) | lane 1 (n) | drain(sum opens 1) | lane 2 (n)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ProductLayout {
    n: usize,
}

impl ProductLayout {
    pub const LANES: usize = 3;

    pub fn new(n: usize) -> Option<Self> {
        if n == 0 {
            return None;
        }
        n.checked_mul(Self::LANES)?.checked_add(Self::LANES - 1)?;
        Some(Self { n })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    #[inline]
    pub fn wire_len(&self) -> usize {
        self.n * Self::LANES + (Self::LANES - 1)
    }

    #[inline]
    pub fn lane_range(&self, lane: usize) -> Range<usize> {
        let start = lane * (self.n + 1);
        start..start + self.n
    }

    #[inline]
    pub fn boundary_index(&self, lane: usize) -> usize {
        lane * (self.n + 1) + self.n
    }

    pub fn in_domain(lane_tallies: &[SumTally; Self::LANES]) -> bool {
        let mut total = 0u64;
        for tally in lane_tallies {
            total = total
                .saturating_add(tally.first)
                .saturating_add(tally.second);
        }
        total <= u64::from(u32::MAX)
    }

    #[inline]
    pub fn boundary(lane_tally: &SumTally) -> BicyclicDyck {
        BicyclicDyck::tu_boundary_drain(lane_tally.second as u32)
    }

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

    #[inline]
    pub fn decode_at(
        &self,
        scanned: &[BicyclicDyck],
        bases: &[BicyclicDyck; Self::LANES],
        i: usize,
    ) -> Option<ProductBicyclic> {
        let mut out = [BicyclicDyck::default(); Self::LANES];
        for (lane, slot) in out.iter_mut().enumerate() {
            let prefix = scanned.get(self.lane_range(lane).start + i)?;
            *slot = BicyclicDyck {
                closes: prefix.closes.checked_sub(bases[lane].closes)?,
                opens: prefix.opens,
            };
        }
        Some(ProductBicyclic(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpucc_algebra::{ComputeBackend, CopyMonoid, SequentialBackend, cpu_inclusive_scan};

    fn encode_product_flat(items: &[ProductBicyclic]) -> Option<(ProductLayout, Vec<BicyclicDyck>)> {
        let layout = ProductLayout::new(items.len())?;
        let mut slab = vec![BicyclicDyck::IDENTITY; layout.wire_len()];
        let mut tallies = [SumTally::default(); ProductLayout::LANES];
        for (lane, tally) in tallies.iter_mut().enumerate() {
            let range = layout.lane_range(lane);
            for (slot, item) in slab[range].iter_mut().zip(items) {
                let elem = item.0[lane];
                tally.add(u64::from(elem.closes), u64::from(elem.opens));
                *slot = elem;
            }
        }
        if !ProductLayout::in_domain(&tallies) {
            return None;
        }
        for (lane, tally) in tallies.iter().enumerate().take(ProductLayout::LANES - 1) {
            slab[layout.boundary_index(lane)] = ProductLayout::boundary(tally);
        }
        Some((layout, slab))
    }

    fn decode_product_flat(
        layout: &ProductLayout,
        scanned: &[BicyclicDyck],
    ) -> Option<Vec<ProductBicyclic>> {
        let bases = layout.bases(scanned)?;
        (0..layout.len())
            .map(|i| layout.decode_at(scanned, &bases, i))
            .collect()
    }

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

    fn random_bicyclic(rng: &mut Rng) -> BicyclicDyck {
        BicyclicDyck {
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

    fn check_embedding_laws<K: KernelMonoid>(seed: u64, mut sample: impl FnMut(&mut Rng) -> K) {
        let mut rng = Rng(seed);
        assert_eq!(K::identity().to_wire(), Some(<K::Wire as CopyMonoid>::IDENTITY));
        assert_eq!(K::decode(<K::Wire as CopyMonoid>::IDENTITY), Some(K::identity()));
        for _ in 0..20_000 {
            let a = sample(&mut rng);
            let b = sample(&mut rng);
            let (wa, wb) = (a.to_wire().unwrap(), b.to_wire().unwrap());
            assert_eq!(K::decode(wa), Some(a), "round trip of {a:?}");
            assert_eq!(K::decode(wb), Some(b), "round trip of {b:?}");
            let ab = a.combine(&b);
            assert_eq!(
                wa.combine(&wb),
                ab.to_wire().unwrap(),
                "encode({a:?} * {b:?}) != encode(a) * encode(b)"
            );
            assert_eq!(K::decode(wa.combine(&wb)), Some(ab));
        }
    }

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
    fn shared_repr_c_monoids_have_identical_type_ids_across_ir_and_vk() {
        assert_eq!(
            TypeId::of::<gpucc_ir::algebra::LexEndo16>(),
            TypeId::of::<gpucc_vk::LexEndo16>()
        );
        assert_eq!(
            TypeId::of::<gpucc_ir::layout_euler::AffineAlign>(),
            TypeId::of::<gpucc_vk::AffineAlign>()
        );
        assert_eq!(
            TypeId::of::<gpucc_ir::dyck::Bicyclic>(),
            TypeId::of::<gpucc_vk::BicyclicDyck>()
        );
        assert_eq!(
            TypeId::of::<gpucc_ir::algebra::PolyHashEndo64>(),
            TypeId::of::<gpucc_vk::PolyHashEndo64>()
        );
    }

    #[test]
    fn dfa_endo_embeds_exactly_into_lex_endo16() {
        check_embedding_laws(0xD0FA, random_dfa);
        check_scan_equivalence(0xD0FB, random_dfa);
        // With no unused nibbles, the inverse must also round-trip arbitrary
        // wire words, not just the outputs of the encoder.
        let mut rng = Rng(0xD0FC);
        for _ in 0..20_000 {
            let wire = LexEndo16(rng.next());
            assert_eq!(DfaEndo::decode(wire).unwrap().to_wire(), Some(wire));
        }
    }

    #[test]
    fn dfa_endo_generators_from_every_source_byte_round_trip_and_compose() {
        let lookaheads = [
            None,
            Some(b'/'),
            Some(b'*'),
            Some(b'"'),
            Some(b'('),
            Some(b'\n'),
            Some(b'\''),
            Some(b'0'),
            Some(b'a'),
            Some(b'\\'),
        ];
        let mut generators = Vec::new();
        for byte in 0u8..=255 {
            for next in lookaheads {
                for next2 in [None, Some(b'('), Some(b'\'')] {
                    generators.push(DfaEndo::from_bytes(byte, next, next2));
                }
            }
        }
        generators.push(DfaEndo::from_window(b"1e+'5", 2));
        generators.sort_unstable_by_key(|g| g.table);
        generators.dedup();
        let wires: Vec<LexEndo16> = generators.iter().map(|g| g.to_wire().unwrap()).collect();
        for (a, &wa) in generators.iter().zip(&wires) {
            assert_eq!(DfaEndo::decode(wa), Some(*a));
            for (q, &dst) in a.table.iter().enumerate() {
                assert_eq!(wa.eval(q as u8), dst);
            }
            for (b, &wb) in generators.iter().zip(&wires) {
                assert_eq!(DfaEndo::decode(wa.combine(&wb)), Some(a.combine(b)));
            }
        }
    }

    #[test]
    fn dfa_endo_codec_uses_every_nibble_and_rejects_only_out_of_range_bytes() {
        assert_eq!(N_STATES, 16);
        assert_eq!(AlgebraDfaEndo::pad_nibbles::<N_STATES>(), 0);
        for value in 0..N_STATES as u8 {
            let wire = LexEndo16::constant(value);
            let dfa = DfaEndo {
                table: [value; N_STATES],
            };
            assert_eq!(DfaEndo::decode(wire), Some(dfa));
            assert_eq!(dfa.to_wire(), Some(wire));
        }
        for position in 0..N_STATES {
            let shift = position * 4;
            let cleared = LexEndo16::IDENTITY.0 & !(0xF << shift);
            for value in 0..=u8::MAX {
                let mut dfa = DfaEndo::identity();
                dfa.table[position] = value;
                if value < N_STATES as u8 {
                    let wire = LexEndo16(cleared | (u64::from(value) << shift));
                    assert_eq!(DfaEndo::decode(wire), Some(dfa));
                    assert_eq!(dfa.to_wire(), Some(wire));
                } else {
                    assert_eq!(dfa.to_wire(), None, "table[{position}] = {value}");
                }
            }
        }
    }

    #[test]
    fn zero_copy_domain_guards_for_affine_and_bicyclic() {
        let valid_aff = [AffineAlign::field(4, 12), AffineAlign::field(8, 16)];
        assert!(affine_slice_in_domain(&valid_aff));
        let bad_align = [AffineAlign {
            pre_pad: 0,
            align: 3,
            post_size: 1,
        }];
        let bad_pad = [AffineAlign {
            pre_pad: 4,
            align: 4,
            post_size: 1,
        }];
        assert!(!affine_slice_in_domain(&bad_align));
        assert!(!affine_slice_in_domain(&bad_pad));

        assert!(bicyclic_slice_in_domain(&[BicyclicDyck::new(u32::MAX, 0)]));
        assert!(!bicyclic_slice_in_domain(&[
            BicyclicDyck::new(u32::MAX, 0),
            BicyclicDyck::new(1, 0),
        ]));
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
        let down = EulerMonoid {
            delta_depth: -3,
            enter_count: 7,
        };
        let wire = down.to_wire().unwrap();
        assert_eq!(wire, PolyHashEndo64::new(1, 0xFFFF_FFFD_0000_0007));
        assert_eq!(EulerMonoid::decode(wire), Some(down));
        assert_eq!(EulerMonoid::decode(PolyHashEndo64::from_byte(b'x')), None);

        let mut tally = SumTally::default();
        EulerMonoid {
            delta_depth: i32::MAX,
            enter_count: 0,
        }
        .encode(&mut tally)
        .unwrap();
        assert!(EulerMonoid::tally_in_domain(&tally));
        EulerMonoid {
            delta_depth: -1,
            enter_count: 0,
        }
        .encode(&mut tally)
        .unwrap();
        assert!(!EulerMonoid::tally_in_domain(&tally));
        assert_eq!(
            EulerMonoid {
                delta_depth: i32::MIN,
                enter_count: 0,
            }
            .to_wire(),
            None
        );
    }

    #[test]
    fn product_bicyclic_slab_scan_equals_three_independent_scans() {
        let mut rng = Rng(0x9D0C);
        for len in [1usize, 2, 3, 17, 255, 256, 257, 4099] {
            let items: Vec<ProductBicyclic> = (0..len).map(|_| random_product(&mut rng)).collect();
            let (layout, slab) = encode_product_flat(&items).unwrap();
            assert_eq!(slab.len(), 3 * len + 2);
            assert_eq!(layout.wire_len(), slab.len());
            let decoded = decode_product_flat(&layout, &cpu_inclusive_scan(&slab)).unwrap();
            assert_eq!(decoded, SequentialBackend.inclusive_scan(&items), "len {len}");
        }
    }

    #[test]
    fn product_bicyclic_lanes_stay_independent_when_a_lane_ends_unbalanced() {
        let open0 = ProductBicyclic([
            BicyclicDyck { closes: 0, opens: 5 },
            BicyclicDyck { closes: 2, opens: 0 },
            BicyclicDyck { closes: 1, opens: 1 },
        ]);
        let items = vec![open0; 9];
        let (layout, slab) = encode_product_flat(&items).unwrap();
        assert_eq!(slab[layout.boundary_index(0)], BicyclicDyck::new(45, 0));
        assert_eq!(slab[layout.boundary_index(1)], BicyclicDyck::new(0, 0));
        let scanned = cpu_inclusive_scan(&slab);
        assert_eq!(
            decode_product_flat(&layout, &scanned).unwrap(),
            SequentialBackend.inclusive_scan(&items)
        );
    }

    #[test]
    fn product_layout_rejects_empty_and_out_of_domain_sequences() {
        assert_eq!(ProductLayout::new(0), None);
        assert!(encode_product_flat(&[]).is_none());
        let heavy = ProductBicyclic([
            BicyclicDyck {
                closes: u32::MAX / 2,
                opens: 0,
            },
            BicyclicDyck {
                closes: 0,
                opens: u32::MAX / 2,
            },
            BicyclicDyck {
                closes: 2,
                opens: 0,
            },
        ]);
        assert!(encode_product_flat(&[heavy, heavy]).is_none());
    }
}

#![forbid(unsafe_code)]
//! Exhaustive mathematical property tests for `gpucc_algebra::semiring`:
//! - SPIR-V / `#[repr(C)]` ABI size, alignment, and offset verification;
//! - Universal `JoinSemilattice`, `Semiring`, `StarSemiring`, `Monoid`, and `SemiringAction`
//!   proofs for `LivenessGenKill`, `LivenessTransfer`, `KnownBitsEndo64`, and `ConstAffineEndo`;
//! - Alignment, sign-bit, and mask-elimination peephole proofs for `KnownBitsEndo64` / `KnownBits64`;
//! - Exact equivalence between Gauss-Jordan Kleene matrix elimination ($A^*$), deterministic RPO
//!   iterative fixed-point, and SCC-accelerated `solve_forward_dataflow` / `solve_backward_dataflow`
//!   across acyclic, cyclic, nested-loop, large-SCC (`> 64`), and irreducible multi-entry CFGs.

use core::mem::{align_of, offset_of, size_of};
use gpucc_algebra::{
    AddMonoid, ComputeBackend, ConstAffineEndo, CopyMonoid, FlatCfg, FlatConst,
    GAUSS_JORDAN_SCC_LIMIT, JoinSemilattice, KnownBits64, KnownBitsEndo64, LivenessGenKill,
    LivenessState, LivenessState64, LivenessTransfer, Monoid, MulMonoid, Opposite,
    ParallelCpuBackend, ReachableBits64, SelfAction, Semiring, SemiringAction, SequentialBackend,
    StarSemiring, VRegBitSet, WithZero, blelloch_tree_exclusive_scan, kleene_closure_gauss_jordan,
    reduce_basic_blocks, scan_straight_line_exclusive, scan_straight_line_inclusive,
    solve_backward_dataflow, solve_backward_kleene_matrix, solve_backward_liveness_gen_kill,
    solve_backward_liveness_transfer, solve_forward_dataflow, solve_forward_iterative_rpo,
    solve_forward_kleene_matrix,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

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

fn assert_star_semiring_laws<S>(samples: &[S], require_right_zero_annihilation: bool)
where
    S: StarSemiring + core::fmt::Debug + Send + Sync,
{
    let zero = S::zero();
    let one = S::one();
    assert_eq!(zero.star(), one, "0* == 1 failed");

    for x in samples {
        // Additive identity & idempotence
        assert_eq!(zero.add(x), *x, "0 + x == x failed for {x:?}");
        assert_eq!(x.add(&zero), *x, "x + 0 == x failed for {x:?}");
        assert_eq!(x.add(x), *x, "idempotence x + x == x failed for {x:?}");

        // Multiplicative identity & zero annihilation
        assert_eq!(one.mul(x), *x, "1 * x == x failed for {x:?}");
        assert_eq!(x.mul(&one), *x, "x * 1 == x failed for {x:?}");
        assert_eq!(zero.mul(x), zero, "left zero annihilation 0 * x == 0 failed for {x:?}");
        if require_right_zero_annihilation {
            assert_eq!(x.mul(&zero), zero, "right zero annihilation x * 0 == 0 failed for {x:?}");
        }

        // Kleene fixed-point & plus laws: 1 ⊕ (x ⊗ x*) == x* == 1 ⊕ (x* ⊗ x)
        let xs = x.star();
        let xp = x.plus();
        assert_eq!(
            one.add(&x.mul(&xs)),
            xs,
            "left Kleene unfolding 1 + x * x* == x* failed for {x:?}"
        );
        assert_eq!(
            one.add(&xs.mul(x)),
            xs,
            "right Kleene unfolding 1 + x* * x == x* failed for {x:?}"
        );
        assert_eq!(xp, x.mul(&xs), "x+ == x * x* failed for {x:?}");
        assert_eq!(xp, xs.mul(x), "x * x* == x* * x failed for {x:?}");
        assert_eq!(xs.star(), xs, "(x*)* == x* failed for {x:?}");
        assert_eq!(xs.mul(&xs), xs, "x* * x* == x* failed for {x:?}");
    }

    let n = samples.len().min(22);
    for i in 0..n {
        let a = &samples[i];
        for j in 0..n {
            let b = &samples[j];
            assert_eq!(a.add(b), b.add(a), "add commutativity failed on ({a:?}, {b:?})");
            let ab_add = a.add(b);
            let ab_mul = a.mul(b);
            for k in 0..n {
                let c = &samples[k];
                // Associativity of add and mul
                assert_eq!(
                    ab_add.add(c),
                    a.add(&b.add(c)),
                    "add associativity failed on ({a:?}, {b:?}, {c:?})"
                );
                assert_eq!(
                    ab_mul.mul(c),
                    a.mul(&b.mul(c)),
                    "mul associativity failed on ({a:?}, {b:?}, {c:?})"
                );

                // Left & right distributivity of mul over add
                assert_eq!(
                    a.mul(&b.add(c)),
                    a.mul(b).add(&a.mul(c)),
                    "left distributivity failed on ({a:?}, {b:?}, {c:?})"
                );
                assert_eq!(
                    a.add(b).mul(c),
                    a.mul(c).add(&b.mul(c)),
                    "right distributivity failed on ({a:?}, {b:?}, {c:?})"
                );
            }
        }
    }

    // Verify `ComputeBackend` parallel prefix scans over `MulMonoid<S>` and `AddMonoid<S>`.
    let seq = SequentialBackend;
    let par = ParallelCpuBackend::with_threads_and_grain(4, 1);
    assert_eq!(
        scan_straight_line_inclusive(samples, &par),
        scan_straight_line_inclusive(samples, &seq)
    );
    assert_eq!(
        scan_straight_line_exclusive(samples, &par),
        scan_straight_line_exclusive(samples, &seq)
    );

    let mul_items: Vec<MulMonoid<S>> = samples.iter().cloned().map(MulMonoid).collect();
    let add_items: Vec<AddMonoid<S>> = samples.iter().cloned().map(AddMonoid).collect();
    assert_eq!(
        par.exclusive_scan_with_total(&mul_items),
        blelloch_tree_exclusive_scan(&mul_items)
    );
    assert_eq!(
        par.exclusive_scan_with_total(&add_items),
        blelloch_tree_exclusive_scan(&add_items)
    );
}

fn assert_semiring_action_laws<S, D>(transfers: &[S], states: &[D])
where
    S: StarSemiring + core::fmt::Debug,
    D: SemiringAction<S> + core::fmt::Debug,
{
    let zero = S::zero();
    let one = S::one();
    let bot = D::bottom();

    for d in states {
        assert_eq!(bot.join(d), *d);
        assert_eq!(d.join(&bot), *d);
        assert_eq!(d.join(d), *d);
        assert_eq!(D::act(&one, d), *d, "act(1, d) == d failed for {d:?}");
        assert_eq!(D::act(&zero, d), bot, "act(0, d) == bot failed for {d:?}");
    }

    for s in transfers {
        assert_eq!(D::act(s, &bot), bot, "strictness act(s, bot) == bot failed for {s:?}");
    }

    let nt = transfers.len().min(18);
    let nd = states.len().min(16);
    for s1 in &transfers[..nt] {
        for s2 in &transfers[..nt] {
            let s12_mul = s1.mul(s2);
            let s12_add = s1.add(s2);
            for d in &states[..nd] {
                assert_eq!(
                    D::act(&s12_mul, d),
                    D::act(s2, &D::act(s1, d)),
                    "sequential action homomorphism failed for ({s1:?}, {s2:?}, {d:?})"
                );
                assert_eq!(
                    D::act(&s12_add, d),
                    D::act(s1, d).join(&D::act(s2, d)),
                    "additive action distributivity failed for ({s1:?}, {s2:?}, {d:?})"
                );
            }
        }
        for d1 in &states[..nd] {
            for d2 in &states[..nd] {
                assert_eq!(
                    D::act(s1, &d1.join(d2)),
                    D::act(s1, d1).join(&D::act(s1, d2)),
                    "MFP==MOP state-join distributivity failed for ({s1:?}, {d1:?}, {d2:?})"
                );
            }
        }
    }
}

#[test]
fn semiring_repr_c_sizes_alignments_and_offsets_are_exact() {
    assert_eq!((size_of::<LivenessGenKill>(), align_of::<LivenessGenKill>()), (16, 16));
    assert_eq!(offset_of!(LivenessGenKill, gen_use), 0);
    assert_eq!(offset_of!(LivenessGenKill, kill_def), 8);

    assert_eq!((size_of::<KnownBitsEndo64>(), align_of::<KnownBitsEndo64>()), (16, 16));
    assert_eq!(offset_of!(KnownBitsEndo64, and_mask), 0);
    assert_eq!(offset_of!(KnownBitsEndo64, or_mask), 8);

    assert_eq!((size_of::<KnownBits64>(), align_of::<KnownBits64>()), (16, 16));
    assert_eq!(offset_of!(KnownBits64, known_zeros), 0);
    assert_eq!(offset_of!(KnownBits64, known_ones), 8);

    assert_eq!((size_of::<ConstAffineEndo>(), align_of::<ConstAffineEndo>()), (32, 16));
    assert_eq!(offset_of!(ConstAffineEndo, tag), 0);
    assert_eq!(offset_of!(ConstAffineEndo, log_mod), 1);
    assert_eq!(offset_of!(ConstAffineEndo, residue), 8);
    assert_eq!(offset_of!(ConstAffineEndo, mul), 16);
    assert_eq!(offset_of!(ConstAffineEndo, add), 24);
}

#[test]
fn liveness_gen_kill_and_arbitrary_width_transfer_satisfy_star_semiring_laws() {
    let mut rng = Rng::new(0x117E_2027_A16E);
    let mut gk_samples = vec![
        LivenessGenKill::ZERO,
        LivenessGenKill::ONE,
        LivenessGenKill::new(u64::MAX, 0),
        LivenessGenKill::new(u64::MAX, u64::MAX),
    ];
    for _ in 0..24 {
        gk_samples.push(LivenessGenKill::new(rng.next(), rng.next()));
    }
    // Direct `LivenessGenKill` (left-zero affine dioïd) + `WithZero` (strict two-sided zero):
    assert_star_semiring_laws(&gk_samples, false);

    let wz_gk: Vec<WithZero<LivenessGenKill>> = core::iter::once(WithZero::Zero)
        .chain(gk_samples.iter().copied().map(WithZero::Val))
        .collect();
    assert_star_semiring_laws(&wz_gk, true);

    let wz_opp_gk: Vec<WithZero<Opposite<LivenessGenKill>>> = core::iter::once(WithZero::Zero)
        .chain(gk_samples.iter().copied().map(|x| WithZero::Val(Opposite(x))))
        .collect();
    assert_star_semiring_laws(&wz_opp_gk, true);

    let states64 = vec![
        LivenessState64::Unreached,
        LivenessState64::Live(0),
        LivenessState64::Live(1),
        LivenessState64::Live(u64::MAX),
        LivenessState64::Live(0x5555_AAAA_1234_5678),
        LivenessState64::Live(rng.next()),
    ];
    assert_semiring_action_laws(&wz_opp_gk, &states64);

    // Arbitrary-width `LivenessTransfer` spanning inline (`0..512`) and overflow (`512..1024`) vregs!
    let mut lt_samples = vec![LivenessTransfer::zero(), LivenessTransfer::one()];
    for i in 0..20 {
        let mut g = VRegBitSet::from_u64(rng.next());
        let mut k = VRegBitSet::from_u64(rng.next());
        if i % 2 == 0 {
            g.set(512 + i * 17);
            k.set(600 + i * 13);
        }
        if i % 3 == 0 {
            k.set(512 + i * 17);
            g.set(900 + i);
        }
        lt_samples.push(LivenessTransfer::from_bitsets(g, k));
    }
    assert_star_semiring_laws(&lt_samples, false);

    let wz_opp_lt: Vec<WithZero<Opposite<LivenessTransfer>>> = core::iter::once(WithZero::Zero)
        .chain(lt_samples.into_iter().map(|lt| WithZero::Val(Opposite(lt))))
        .collect();
    assert_star_semiring_laws(&wz_opp_lt, true);

    let mut hi_bs = VRegBitSet::from_u64(0xCAFE_BABE);
    hi_bs.set(777);
    let lt_states = vec![
        LivenessState::Unreached,
        LivenessState::Live(VRegBitSet::empty()),
        LivenessState::Live(VRegBitSet::from_u64(0xFF00_00FF)),
        LivenessState::Live(hi_bs),
    ];
    assert_semiring_action_laws(&wz_opp_lt, &lt_states);
}

#[test]
fn known_bits_endo64_satisfies_star_semiring_peephole_alignment_and_sign_proofs() {
    let mut rng = Rng::new(0xB175_6464_E4D0);
    assert_eq!(<KnownBitsEndo64 as CopyMonoid>::IDENTITY, KnownBitsEndo64::ONE);
    assert_eq!(<KnownBitsEndo64 as Monoid>::identity(), KnownBitsEndo64::one());

    let mut samples = vec![
        KnownBitsEndo64::ZERO,
        KnownBitsEndo64::ONE,
        KnownBitsEndo64::constant(0),
        KnownBitsEndo64::constant(u64::MAX),
        KnownBitsEndo64::bit_and(0xFFFF_FFFF_FFFF_FFC0), // alignas(64)
        KnownBitsEndo64::bit_or(1u64 << 63),
        KnownBitsEndo64::bit_clear(1u64 << 63),
    ];
    for _ in 0..24 {
        let e = KnownBitsEndo64::new(rng.next(), rng.next());
        assert!(e.is_valid_transfer(), "constructed KnownBitsEndo64 must satisfy (a & o) == 0");
        samples.push(e);
    }

    assert_star_semiring_laws(&samples, true);
    let opp_samples: Vec<Opposite<KnownBitsEndo64>> = samples.iter().copied().map(Opposite).collect();
    assert_star_semiring_laws(&opp_samples, true);

    let r_states: Vec<ReachableBits64> = vec![
        ReachableBits64::Unreached,
        ReachableBits64::Bits(0),
        ReachableBits64::Bits(u64::MAX),
        ReachableBits64::Bits(0x0123_4567_89AB_CDEF),
        ReachableBits64::Bits(rng.next()),
    ];
    assert_semiring_action_laws(&samples, &r_states);

    // Exhaustive bitwise faithfulness & mask-elimination peephole verification against concrete u64 inputs:
    for &f in &samples {
        if f.is_zero_sentinel() {
            continue;
        }
        assert!(f.is_valid_transfer());
        for &g in &samples {
            if g.is_zero_sentinel() {
                continue;
            }
            let fg_mul = f.mul(&g);
            let fg_add = f.add(&g);
            assert!(fg_mul.is_valid_transfer());
            assert!(fg_add.is_valid_transfer());
            for _ in 0..8 {
                let x = rng.next();
                assert_eq!(fg_mul.eval_u64(x), g.eval_u64(f.eval_u64(x)));
                assert_eq!(fg_add.eval_u64(x), f.eval_u64(x) | g.eval_u64(x));
            }
        }

        // Mask-elimination peepholes: `f ⊗ bit_and(m) == f` iff `(f(x) & m) == f(x)` for all x!
        for mask in [
            u64::MAX,
            0u64,
            !63u64,
            0x7FFF_FFFF_FFFF_FFFF,
            f.or_mask | f.and_mask,
            !f.known_zeros(),
            f.known_ones(),
        ] {
            let and_redundant = f.is_and_mask_redundant(mask);
            let or_redundant = f.is_or_mask_redundant(mask);
            let mut concrete_and_same = true;
            let mut concrete_or_same = true;
            for x in [0u64, u64::MAX, 0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555, rng.next()] {
                let y = f.eval_u64(x);
                if (y & mask) != y {
                    concrete_and_same = false;
                }
                if (y | mask) != y {
                    concrete_or_same = false;
                }
            }
            assert_eq!(and_redundant, concrete_and_same);
            assert_eq!(or_redundant, concrete_or_same);
        }
    }

    // Alignment (`alignas(64)`) and sign-bit proofs via scan of bitwise instructions:
    // `p = raw_ptr; p &= !127; p |= 64; p &= !15;` -> low 6 bits are 0, bit 6 is 1 => alignas(64)!
    let seq_ops = [
        KnownBitsEndo64::bit_and(!127u64),
        KnownBitsEndo64::bit_or(64u64),
        KnownBitsEndo64::bit_and(!15u64),
        KnownBitsEndo64::bit_clear(1u64 << 63),
    ];
    let summary = ParallelCpuBackend::with_threads_and_grain(4, 1).reduce(&seq_ops);
    assert_eq!(summary.min_alignment_log2(), 6);
    assert!(summary.proves_alignment(64));
    assert!(!summary.proves_alignment(128));
    assert!(summary.is_known_non_negative());
    assert!(!summary.is_known_negative());
    assert!(summary.is_and_mask_redundant(!63u64));
    assert!(summary.is_or_mask_redundant(64u64));

    let neg = summary.mul(&KnownBitsEndo64::bit_or(1u64 << 63));
    assert!(neg.is_known_negative());
    assert!(!neg.is_known_non_negative());

    // `KnownBits64` meet/join lattice + `transfer_known_bits` composition homomorphism:
    let kb_a = KnownBits64::from_constant(0b1010_0000);
    let kb_b = KnownBits64::from_constant(0b1110_0000);
    let kb_joined = kb_a.join(&kb_b);
    assert!(kb_joined.proves_alignment(32));
    assert_eq!(kb_joined.as_constant(), None);
    assert_eq!(kb_joined.meet_const(kb_a), kb_a);
    assert_eq!(kb_a.meet_const(kb_b), KnownBits64::BOTTOM);
    assert_eq!(
        seq_ops[0].mul(&seq_ops[1]).transfer_known_bits(kb_joined),
        seq_ops[1].transfer_known_bits(seq_ops[0].transfer_known_bits(kb_joined))
    );
}

#[test]
fn const_affine_endo_satisfies_universal_star_semiring_and_2adic_fixed_point_laws() {
    let mut rng = Rng::new(0xAFF1_4EC0_4570);
    assert_eq!(<ConstAffineEndo as CopyMonoid>::IDENTITY, ConstAffineEndo::ONE);

    // Rich generator set covering ZERO, TOP, ONE, constants, offsets, odd multipliers (inducing
    // nontrivial 2-adic coset intersections!), point guards, and products/joins of them!
    let mut base = vec![
        ConstAffineEndo::ZERO,
        ConstAffineEndo::TOP,
        ConstAffineEndo::ONE,
        ConstAffineEndo::constant(0),
        ConstAffineEndo::constant(1),
        ConstAffineEndo::constant(-1),
        ConstAffineEndo::constant(42),
        ConstAffineEndo::constant(i64::MIN),
        ConstAffineEndo::constant(i64::MAX),
        ConstAffineEndo::offset(1),
        ConstAffineEndo::offset(-1),
        ConstAffineEndo::offset(i64::MIN),
        ConstAffineEndo::affine(-1, 0),
        ConstAffineEndo::affine(-1, 14), // fixed points at x = 7 and x = 7 ^ i64::MIN!
        ConstAffineEndo::affine(3, 0),   // fixed points at x = 0 and x = i64::MIN!
        ConstAffineEndo::affine(3, -10), // fixed points at x = 5 and 5 ^ i64::MIN!
        ConstAffineEndo::affine(5, -12), // 4x = 12 => 4 fixed points mod 2^62!
        ConstAffineEndo::affine(2, 9),   // exact image, widened on FlatConst
        ConstAffineEndo::point(7, 7),
        ConstAffineEndo::point(0, 99),
    ];
    // Include derived guards and non-singleton image cosets.
    for i in 3..15 {
        let joined = base[i].add(&base[i + 1]);
        let starred = base[i].star();
        base.push(joined);
        base.push(starred);
    }
    for k in 0..64 {
        let delta = 1i64 << k;
        let guarded = ConstAffineEndo::ONE.add(&ConstAffineEndo::affine(
            1i64.wrapping_add(delta),
            delta.wrapping_mul(-7),
        ));
        assert_eq!(guarded.log_mod, 64 - k);
        assert_eq!(guarded.image_coset(7), Some((64, 7)));
        base.push(guarded);
    }
    for _ in 0..12 {
        let odd_mul = ((rng.next() as i64) | 1).wrapping_mul(if rng.below(2) == 0 { 1 } else { -1 });
        let add = rng.next() as i64;
        base.push(ConstAffineEndo::affine(odd_mul, add));
    }

    assert_star_semiring_laws(&base, true);
    let opp_base: Vec<Opposite<ConstAffineEndo>> = base.iter().copied().map(Opposite).collect();
    assert_star_semiring_laws(&opp_base, true);

    // Randomized 3,000-triple stress test across all 5 Catalan 4-tuple parenthesizations + distributivity:
    for _ in 0..3_000 {
        let a = base[rng.below(base.len() as u64) as usize];
        let b = base[rng.below(base.len() as u64) as usize];
        let c = base[rng.below(base.len() as u64) as usize];
        let d = base[rng.below(base.len() as u64) as usize];

        let ab = a.mul(&b);
        let bc = b.mul(&c);
        let cd = c.mul(&d);
        let p1 = ab.mul(&c).mul(&d);
        let p2 = a.mul(&bc).mul(&d);
        let p3 = ab.mul(&cd);
        let p4 = a.mul(&bc.mul(&d));
        let p5 = a.mul(&b.mul(&cd));
        assert_eq!(p1, p2);
        assert_eq!(p1, p3);
        assert_eq!(p1, p4);
        assert_eq!(p1, p5);

        assert_eq!(a.mul(&b.add(&c)), a.mul(&b).add(&a.mul(&c)));
        assert_eq!(a.add(&b).mul(&c), a.mul(&c).add(&b.mul(&c)));
    }

    // Verify `SemiringAction<ConstAffineEndo>` across boundary & random `FlatConst<i64>` values
    // (including `i64::MIN` and `i64::MAX`!):
    let mut states = vec![
        FlatConst::Bottom,
        FlatConst::Top,
        FlatConst::Const(0),
        FlatConst::Const(1),
        FlatConst::Const(-1),
        FlatConst::Const(5),
        FlatConst::Const(7),
        FlatConst::Const(42),
        FlatConst::Const(i64::MIN),
        FlatConst::Const(i64::MAX),
        FlatConst::Const(7i64 ^ i64::MIN),
    ];
    for _ in 0..16 {
        states.push(FlatConst::Const(rng.next() as i64));
    }
    assert_semiring_action_laws(&base, &states);

    // Verify the <= 2-step Kleene star fixed-point theorem:
    // For EVERY non-ZERO transfer `f` and EVERY integer `c`:
    // `f.star().apply(Const(c)) == Const(c)` IFF `f.apply(Const(c)) == Const(c)` (else `Top`)!
    for &f in &base {
        if f == ConstAffineEndo::ZERO {
            assert_eq!(f.star(), ConstAffineEndo::ONE);
            continue;
        }
        let fs = f.star();
        for &st in &states {
            if let FlatConst::Const(c) = st {
                let expected = if f.apply(FlatConst::Const(c)) == FlatConst::Const(c) {
                    FlatConst::Const(c)
                } else {
                    FlatConst::Top
                };
                assert_eq!(
                    fs.apply(FlatConst::Const(c)),
                    expected,
                    "2-step loop star fixed-point property failed for f={f:?} at c={c}"
                );
            }
        }
    }
}

fn verify_all_forward_solvers_agree<S, D>(cfg: &FlatCfg, weights: &[S], init: &[D]) -> Vec<D>
where
    S: StarSemiring + core::fmt::Debug,
    D: SemiringAction<S> + core::fmt::Debug,
{
    let by_kleene = solve_forward_kleene_matrix(cfg, weights, init);
    let by_rpo = solve_forward_iterative_rpo(cfg, weights, init);
    let by_alg = solve_forward_dataflow(cfg, weights, init);
    assert_eq!(
        by_alg, by_kleene,
        "SCC/Gauss-Jordan algebraic solver disagreed with global A* Kleene matrix"
    );
    assert_eq!(
        by_rpo, by_kleene,
        "Iterative RPO fixed-point disagreed with global A* Kleene matrix"
    );
    by_alg
}

#[test]
fn gauss_jordan_kleene_matrix_equals_iterative_and_algebraic_dataflow_on_reducible_and_irreducible_cfgs() {
    // ------------------------------------------------------------------------
    // 1. Classic Irreducible Multi-Entry Loop (`0 -> 1`, `0 -> 2`, `1 <-> 2`, `1 -> 3`, `2 -> 3`,
    //    plus self-loop `2 -> 2` and unreachable island `4 <-> 5`)!
    // ------------------------------------------------------------------------
    // Program semantics on variable `x`:
    // - Entry 0 has `x = Const(10)`
    // - Edge 0 -> 1: `x = 7`
    // - Edge 0 -> 2: `x = x - 3` (10 - 3 = 7!)
    // - Edge 1 -> 2: `x = x` (7 -> 7!)
    // - Edge 2 -> 1: `x = 14 - x` (14 - 7 = 7!)
    // - Self-loop 2 -> 2: `x = 7` (7 -> 7!)
    // - Edges 1 -> 3 and 2 -> 3: `x = x + 35` (7 + 35 = 42!)
    // Even across an IRREDUCIBLE 2-entry loop with a self-loop and reflection `14 - x`, `x == 7`
    // is a simultaneous fixed point of EVERY cycle and entry path, so node 3 MUST prove `Const(42)`!
    let edges_irred = [
        (0u32, 1u32),
        (0, 2),
        (1, 2),
        (2, 1),
        (2, 2),
        (1, 3),
        (2, 3),
        (4, 5),
        (5, 4),
    ];
    let cfg_irred = FlatCfg::from_edges(6, &edges_irred).unwrap();
    let weights_const = [
        ConstAffineEndo::constant(7),
        ConstAffineEndo::offset(-3),
        ConstAffineEndo::ONE,
        ConstAffineEndo::affine(-1, 14),
        ConstAffineEndo::constant(7),
        ConstAffineEndo::offset(35),
        ConstAffineEndo::offset(35),
        ConstAffineEndo::offset(1),
        ConstAffineEndo::offset(1),
    ];
    let mut init_const = vec![FlatConst::Bottom; 6];
    init_const[0] = FlatConst::Const(10);

    let solved_irred = verify_all_forward_solvers_agree(&cfg_irred, &weights_const, &init_const);
    assert_eq!(
        solved_irred,
        vec![
            FlatConst::Const(10),
            FlatConst::Const(7),
            FlatConst::Const(7),
            FlatConst::Const(42),
            FlatConst::Bottom,
            FlatConst::Bottom,
        ]
    );

    // Now perturb entry `0` to `Const(11)` (`0 -> 2` gives `8 != 7`): must immediately widen
    // nodes `1, 2, 3` to `Top` across all 3 solvers!
    let mut init_perturbed = vec![FlatConst::Bottom; 6];
    init_perturbed[0] = FlatConst::Const(11);
    let solved_perturbed =
        verify_all_forward_solvers_agree(&cfg_irred, &weights_const, &init_perturbed);
    assert_eq!(
        solved_perturbed,
        vec![
            FlatConst::Const(11),
            FlatConst::Top,
            FlatConst::Top,
            FlatConst::Top,
            FlatConst::Bottom,
            FlatConst::Bottom,
        ]
    );

    // Also verify single-source path-summary `SelfAction<ConstAffineEndo>` matches Row 0 of `A*`!
    let mut self_init = vec![SelfAction(ConstAffineEndo::ZERO); 6];
    self_init[0] = SelfAction(ConstAffineEndo::ONE);
    let path_summaries = verify_all_forward_solvers_agree(&cfg_irred, &weights_const, &self_init);
    let adj = gpucc_algebra::build_cfg_adjacency_matrix(&cfg_irred, &weights_const);
    let a_star = kleene_closure_gauss_jordan(&adj, 6);
    for v in 0..6 {
        assert_eq!(path_summaries[v].0, a_star[v]);
    }

    // ------------------------------------------------------------------------
    // 2. Randomized Cyclic & Multi-Header Irreducible CFGs (100 random graphs!)
    //    across `ConstAffineEndo`, `KnownBitsEndo64`, and Backward `LivenessGenKill` + `LivenessTransfer`!
    // ------------------------------------------------------------------------
    let mut rng = Rng::new(0xCF60_A57A_2027);
    let par = ParallelCpuBackend::with_threads_and_grain(4, 1);

    for trial in 0..80 {
        let num_nodes = 4 + (trial % 13); // 4..=16 nodes
        let num_edges = num_nodes * 2 + (trial % 7);
        let mut edges = Vec::with_capacity(num_edges);
        for _ in 0..num_edges {
            let u = rng.below(num_nodes as u64) as u32;
            let v = rng.below(num_nodes as u64) as u32;
            edges.push((u, v));
        }
        // Inject explicit irreducible 2-header cross-edge gadget `(1 <-> 2)` entered from `0`!
        if num_nodes >= 4 {
            edges.push((0, 1));
            edges.push((0, 2));
            edges.push((1, 2));
            edges.push((2, 1));
        }
        let cfg = FlatCfg::from_edges(num_nodes, &edges).unwrap();

        // 2A. Forward `ConstAffineEndo` over `FlatConst<i64>`
        let ca_weights: Vec<ConstAffineEndo> = (0..cfg.num_edges)
            .map(|_| match rng.below(6) {
                0 => ConstAffineEndo::ONE,
                1 => ConstAffineEndo::constant((rng.below(5) as i64) - 2),
                2 => ConstAffineEndo::offset((rng.below(3) as i64) - 1),
                3 => ConstAffineEndo::affine(-1, (rng.below(4) as i64) * 2),
                4 => ConstAffineEndo::affine(3, -((rng.below(3) as i64) * 2)),
                _ => ConstAffineEndo::TOP,
            })
            .collect();
        let mut ca_init = vec![FlatConst::Bottom; num_nodes];
        ca_init[0] = FlatConst::Const((rng.below(5) as i64) - 2);
        if trial % 5 == 0 {
            ca_init[num_nodes - 1] = FlatConst::Const(1);
        }
        verify_all_forward_solvers_agree(&cfg, &ca_weights, &ca_init);

        // 2B. Forward `KnownBitsEndo64` over `ReachableBits64`
        let kb_weights: Vec<KnownBitsEndo64> = (0..cfg.num_edges)
            .map(|_| KnownBitsEndo64::new(rng.next(), rng.next()))
            .collect();
        let mut kb_init = vec![ReachableBits64::Unreached; num_nodes];
        kb_init[0] = ReachableBits64::Bits(rng.next());
        verify_all_forward_solvers_agree(&cfg, &kb_weights, &kb_init);

        // 2C. Backward `LivenessGenKill` & 700-vreg `LivenessTransfer` (pre-reduced from per-block
        // instruction sequences via `reduce_basic_blocks` on `ParallelCpuBackend`!)
        let mut flat_insts = Vec::new();
        let mut block_spans = Vec::with_capacity(num_nodes);
        for _ in 0..num_nodes {
            let start = flat_insts.len();
            let len = (rng.below(5) as usize) + 1;
            for _ in 0..len {
                flat_insts.push(LivenessGenKill::new(rng.next(), rng.next()));
            }
            block_spans.push((start, len));
        }
        let block_summaries = reduce_basic_blocks(&flat_insts, &block_spans, &par);
        let exit_live: Vec<u64> = (0..num_nodes)
            .map(|u| if cfg.succs(u).is_empty() { rng.next() & 0xFF } else { 0 })
            .collect();

        let (alg_in, alg_out) = solve_backward_liveness_gen_kill(&cfg, &block_summaries, &exit_live);

        // Compare against direct backward Kleene matrix `solve_backward_kleene_matrix` AND
        // Pass-5 reference iterative backward dataflow!
        let mut back_edges = vec![WithZero::Zero; cfg.num_edges];
        for u in 0..num_nodes {
            for (v, eid) in cfg.out_edges(u) {
                back_edges[eid] = WithZero::Val(Opposite(block_summaries[v]));
            }
        }
        let init_out64: Vec<LivenessState64> =
            exit_live.iter().copied().map(LivenessState64::Live).collect();
        let kleene_out = solve_backward_kleene_matrix(&cfg, &back_edges, &init_out64);
        let rpo_back_out = solve_backward_dataflow(&cfg, &back_edges, &init_out64);
        assert_eq!(rpo_back_out, kleene_out);

        let mut ref_in = vec![0u64; num_nodes];
        let mut ref_out = exit_live.clone();
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..num_nodes).rev() {
                let mut out = exit_live[b];
                for &s in cfg.succs(b) {
                    out |= ref_in[s as usize];
                }
                let inp = block_summaries[b].apply(out);
                if out != ref_out[b] || inp != ref_in[b] {
                    ref_out[b] = out;
                    ref_in[b] = inp;
                    changed = true;
                }
            }
        }
        assert_eq!(alg_out, ref_out, "backward liveness live_out mismatch on trial {trial}");
        assert_eq!(alg_in, ref_in, "backward liveness live_in mismatch on trial {trial}");

        // Also verify arbitrary-width (> 512 vregs) `solve_backward_liveness_transfer`!
        if trial < 20 {
            let lt_summaries: Vec<LivenessTransfer> = block_summaries
                .iter()
                .enumerate()
                .map(|(b, &gk)| {
                    let mut lt = LivenessTransfer::from(gk);
                    if (b + trial) % 3 == 0 {
                        lt.gen_use.set(650 + (b % 5));
                    }
                    if (b + trial) % 4 == 0 {
                        lt.kill_def.set(650 + ((b + 1) % 5));
                    }
                    lt
                })
                .collect();
            let lt_exit: Vec<VRegBitSet> = exit_live
                .iter()
                .map(|&lo| VRegBitSet::from_u64(lo))
                .collect();
            let (lt_in, lt_out) =
                solve_backward_liveness_transfer(&cfg, &lt_summaries, &lt_exit);

            let mut ref_lt_in = vec![VRegBitSet::empty(); num_nodes];
            let mut ref_lt_out = lt_exit.clone();
            let mut ch = true;
            while ch {
                ch = false;
                for b in (0..num_nodes).rev() {
                    let mut out = lt_exit[b].clone();
                    for &s in cfg.succs(b) {
                        out.bit_or_assign(&ref_lt_in[s as usize]);
                    }
                    let inp = lt_summaries[b].apply(&out);
                    if out != ref_lt_out[b] || inp != ref_lt_in[b] {
                        ref_lt_out[b] = out;
                        ref_lt_in[b] = inp;
                        ch = true;
                    }
                }
            }
            assert_eq!(lt_out, ref_lt_out);
            assert_eq!(lt_in, ref_lt_in);
        }
    }

    // ------------------------------------------------------------------------
    // 3. Giant Cyclic SCC (`N = GAUSS_JORDAN_SCC_LIMIT + 12 = 76` nodes in one single irreducible
    //    strongly connected component with self-loops!) exercising the `> GAUSS_JORDAN_SCC_LIMIT`
    //    self-loop-starred RPO convergence path against full 76x76 Gauss-Jordan A*!
    // ------------------------------------------------------------------------
    let big_n = GAUSS_JORDAN_SCC_LIMIT + 12;
    let mut big_edges = Vec::new();
    for u in 0..big_n {
        big_edges.push((u as u32, ((u + 1) % big_n) as u32));
        if u % 5 == 0 {
            big_edges.push((u as u32, ((u + 17) % big_n) as u32));
        }
        if u % 7 == 0 {
            big_edges.push((u as u32, u as u32)); // self-loop
        }
    }
    let big_cfg = FlatCfg::from_edges(big_n, &big_edges).unwrap();
    let big_weights: Vec<KnownBitsEndo64> = (0..big_cfg.num_edges)
        .map(|_| KnownBitsEndo64::new(rng.next(), rng.next()))
        .collect();
    let mut big_init = vec![ReachableBits64::Unreached; big_n];
    big_init[0] = ReachableBits64::Bits(0x1234_5678_9ABC_DEF0);
    verify_all_forward_solvers_agree(&big_cfg, &big_weights, &big_init);
}

#[test]
fn affine_images_distinguish_congruent_constants_and_even_zero_divisors() {
    use ConstAffineEndo as F;
    use FlatConst::{Const, Top};

    let four = F::constant(4);
    let joined = four.add(&F::constant(12));
    assert_eq!(joined.image_coset(0), Some((3, 4)));
    assert_eq!(joined.image_coset(i64::MIN), Some((3, 4)));
    assert_ne!(joined, F::TOP);
    assert_eq!(joined.apply(Top), Top); // Still a *flat* lattice at this interface.
    assert_eq!(joined.add(&F::constant(20)), joined);
    assert_ne!(joined.add(&F::constant(8)), joined);
    let guarded = F::ONE.add(&F::constant(12));
    assert_eq!(guarded, F::point(12, 12));
    assert_eq!(guarded.image_coset(4), Some((3, 4)));
    assert_eq!(guarded.image_coset(12), Some((64, 12)));
    let agree = F::ONE.add(&F::affine(9, 0));
    assert_eq!(agree.image_coset(1), Some((3, 1)));
    assert_eq!(agree.image_coset(8), Some((6, 8)));
    assert_eq!(agree.image_coset(0), Some((64, 0)));

    // A non-injective step widens on FlatConst, even when its exact image, or
    // that of a product of zero divisors, is a singleton. Only an actual
    // constant assignment can undo the widening on the flat lattice.
    let twice = F::affine(2, 0);
    let high = F::affine(i64::MIN, 0);
    for product in [twice.mul(&high), high.mul(&twice)] {
        assert_eq!(product.image_coset(17), Some((64, 0)));
        assert_eq!(product.apply(Const(17)), Top);
        assert_eq!(product.mul(&four), four);
    }
    assert_eq!(joined.mul(&twice).image_coset(0), Some((4, 8)));
    assert_eq!(joined.mul(&high).image_coset(0), Some((64, 0)));
    assert_eq!(F::TOP.mul(&twice).image_coset(0), Some((1, 0)));
    assert_eq!(F::affine(0, 4), four);
    assert_eq!(F::affine(-1, 0).apply(Const(i64::MIN)), Const(i64::MIN));
    assert_eq!(F::offset(i64::MIN).apply(Const(i64::MIN)), Const(0));
    assert_eq!(Const(i64::MIN).eval_affine(2, 0), Const(0));

    // Matrix closure must preserve that distinction through parallel edges,
    // a widening step and a subsequent constant overwrite.
    let cfg = FlatCfg::from_edges(5, &[(0, 1), (0, 1), (1, 2), (2, 3), (3, 4)]).unwrap();
    let weights = [four, F::constant(12), twice, high, four];
    let mut init = [SelfAction(F::ZERO); 5];
    init[0] = SelfAction(F::ONE);
    let paths = verify_all_forward_solvers_agree(&cfg, &weights, &init);
    assert_eq!(paths[1].0.image_coset(0), Some((3, 4)));
    assert_eq!(paths[2].0.image_coset(0), Some((4, 8)));
    assert_eq!(paths[3].0.image_coset(0), Some((64, 0)));
    let mut states = [FlatConst::Bottom; 5];
    states[0] = Const(0);
    let flat = verify_all_forward_solvers_agree(&cfg, &weights, &states);
    assert_eq!(flat, [Const(0), Top, Top, Top, Const(4)]);
    for (p, d) in paths.iter().zip(flat) {
        assert_eq!(p.0.apply(Const(0)), d);
    }
}

#[test]
fn solver_boundaries_and_irreducible_70_node_scc_with_dead_blocks() {
    use KnownBitsEndo64 as F;
    use ReachableBits64::{Bits, Unreached};

    let check = |cfg: &FlatCfg, weights: &[F], init: &[ReachableBits64], backward| {
        if backward {
            let solved = solve_backward_dataflow(cfg, weights, init);
            assert_eq!(solved, solve_backward_kleene_matrix(cfg, weights, init));
            assert_eq!(
                solved,
                solve_forward_iterative_rpo(&cfg.reversed(), weights, init)
            );
            solved
        } else {
            verify_all_forward_solvers_agree(cfg, weights, init)
        }
    };
    for backward in [false, true] {
        let empty = FlatCfg::from_edges(0, &[]).unwrap();
        assert!(check(&empty, &[], &[], backward).is_empty());
        let single = FlatCfg::from_edges(1, &[]).unwrap();
        assert_eq!(check(&single, &[], &[Bits(1)], backward), [Bits(1)]);
        let loops = FlatCfg::from_edges(1, &[(0, 0), (0, 0)]).unwrap();
        let weights = [F::bit_or(2), F::bit_or(4)];
        assert_eq!(check(&loops, &weights, &[Bits(1)], backward), [Bits(7)]);
        assert_eq!(check(&loops, &weights, &[Unreached], backward), [Unreached]);
    }

    // The descending ring is deliberately hostile to ascending node-ID sweeps.
    // Two independent entrances from 0, two exits to 71, and a dead SCC (72, 73).
    let mut edges = vec![(0, 70), (0, 35), (35, 71), (1, 71), (72, 73), (73, 72)];
    edges.extend((2..=70).map(|u| (u, u - 1)));
    edges.extend([(1, 70), (15, 15), (15, 15), (56, 56), (43, 18)]);
    let cfg = FlatCfg::from_edges(74, &edges).unwrap();
    let sccs = cfg.tarjan_sccs_topological();
    let ring = sccs.iter().find(|c| c.len() == 70).unwrap();
    assert!(ring.len() > GAUSS_JORDAN_SCC_LIMIT);
    let rpo: Vec<_> = cfg
        .reverse_postorder(&[])
        .into_iter()
        .filter(|u| (1..=70).contains(u))
        .collect();
    assert_eq!(ring, &rpo);
    let mut loop_bit = 2;
    let weights: Vec<_> = edges
        .iter()
        .map(|&(u, v)| match (u, v) {
            (0, 70) => F::bit_or(1 << 9),
            (0, 35) => F::bit_or(1 << 10),
            (35, 71) => F::bit_or(1 << 11),
            (1, 71) => F::bit_or(1 << 12),
            (72 | 73, _) => F::constant(u64::MAX),
            _ if u == v => {
                loop_bit *= 2;
                F::bit_or(loop_bit)
            }
            _ => F::ONE,
        })
        .collect();
    for (start, end, backward) in [(0, 71, false), (71, 0, true)] {
        let mut init = vec![Unreached; 74];
        init[start] = Bits(1 << 8);
        let solved = check(&cfg, &weights, &init, backward);
        assert_eq!(solved[start], init[start]);
        assert_eq!(solved[72..], [Unreached; 2]);
        assert_eq!(solved[end], Bits(0x1f00 | 0x1c));
        assert_eq!(
            solved[1..=70],
            [Bits((if backward { 0x1900 } else { 0x700 }) | 0x1c); 70]
        );
    }
}

#[test]
fn generated_affine_triples_match_concrete_path_images_and_both_distributive_laws() {
    use ConstAffineEndo as F;
    type Map = (i64, i64);
    fn eval((m, b): Map, x: i64) -> i64 {
        m.wrapping_mul(x).wrapping_add(b)
    }
    // Independent oracle: take the shared low bits of enumerated concrete path
    // results, without solving congruences or manipulating transfer fields.
    fn hull(mut values: impl Iterator<Item = i64>) -> Option<(u8, u64)> {
        let first = values.next()?;
        let diff = values.fold(0, |d, y| d | (first ^ y));
        let bits = diff.trailing_zeros();
        Some((bits as u8, first as u64 & ((1u128 << bits) - 1) as u64))
    }
    fn summary(maps: &[Map]) -> F {
        maps.iter()
            .fold(F::ZERO, |f, &(m, b)| f.add(&F::affine(m, b)))
    }
    fn family(rng: &mut Rng, anchor: i64) -> Vec<Map> {
        let m = match rng.below(10) {
            0 => 0,
            1 => 1,
            2 => -1,
            3 => 3,
            4 => i64::MAX,
            5 => 2,
            6 => 4,
            7 => i64::MIN,
            _ => (rng.next() as i64 | 1) << rng.below(64),
        };
        let b = match rng.below(4) {
            0 => i64::MIN,
            1 => i64::MAX,
            2 => 0,
            _ => rng.next() as i64,
        };
        let delta = 1i64 << rng.below(64);
        match rng.below(12) {
            0 => vec![],               // ZERO
            1 => vec![(0, 0), (0, 1)], // TOP
            2 => vec![(0, b)],
            3 => vec![(0, b), (0, b.wrapping_add(delta))],
            4 => vec![(1, b.wrapping_sub(anchor)), (0, b)], // point
            5..=7 => vec![
                (m, b),
                (
                    m.wrapping_add(delta),
                    b.wrapping_sub(delta.wrapping_mul(anchor)),
                ),
            ],
            8 => vec![(m, b), (m.wrapping_add(2), b), (m, b.wrapping_add(delta))],
            _ => vec![(m, b)],
        }
    }

    let mut rng = Rng::new(0x2AD1_C5E7);
    for _ in 0..5_000 {
        let x = rng.next() as i64;
        let paths = [
            family(&mut rng, x),
            family(&mut rng, x),
            family(&mut rng, x),
        ];
        let [a, b, c] = paths.each_ref().map(|p| summary(p));
        for f in [a, b, c] {
            assert_eq!(f.add(&f), f);
            assert_eq!(f.add(&F::ZERO), f);
            assert_eq!(f.mul(&F::ZERO), F::ZERO);
            assert_eq!(F::ZERO.mul(&f), F::ZERO);
            assert_eq!(f.mul(&F::ONE), f);
            assert_eq!(F::ONE.mul(&f), f);
            let star = f.star();
            assert_eq!(F::ONE.add(&f.mul(&star)), star);
            assert_eq!(F::ONE.add(&star.mul(&f)), star);
            assert_eq!(star.mul(&star), star);
        }
        assert_eq!(a.add(&b), b.add(&a));
        assert_eq!(a.add(&b).add(&c), a.add(&b.add(&c)));
        assert_eq!(a.mul(&b).mul(&c), a.mul(&b.mul(&c)));
        assert_eq!(a.mul(&b.add(&c)), a.mul(&b).add(&a.mul(&c)));
        assert_eq!(a.add(&b).mul(&c), a.mul(&c).add(&b.mul(&c)));

        let [first, second, _] = &paths;
        for input in [x, i64::MIN, rng.next() as i64] {
            let values = first.iter().map(|&f| eval(f, input));
            let joined = values.clone().chain(second.iter().map(|&g| eval(g, input)));
            let composed = values
                .clone()
                .flat_map(|y| second.iter().map(move |&g| eval(g, y)));
            let twice = values
                .clone()
                .flat_map(|y| first.iter().map(move |&f| eval(f, y)));
            assert_eq!(a.add(&b).image_coset(input), hull(joined));
            assert_eq!(a.mul(&b).image_coset(input), hull(composed));
            assert_eq!(
                a.star().image_coset(input),
                hull([input].into_iter().chain(values).chain(twice))
            );
            let state = FlatConst::Const(input);
            let collision = FlatConst::Const(input ^ i64::MIN);
            assert_eq!(a.mul(&b).apply(state), b.apply(a.apply(state)));
            assert_eq!(a.add(&b).apply(state), a.apply(state).join(&b.apply(state)));
            assert_eq!(
                a.apply(state.join(&collision)),
                a.apply(state).join(&a.apply(collision))
            );
        }
    }
}

#[test]
fn cofinite_tail_canonical_equality_hash_and_boundary_updates() {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let hash = |set: &VRegBitSet| {
        let mut hasher = DefaultHasher::new();
        set.hash(&mut hasher);
        hasher.finish()
    };
    for mut set in [VRegBitSet::empty(), VRegBitSet::universe()] {
        let mut padded = set.clone();
        padded.overflow.push(set.tail_fill);
        assert_eq!(padded, set);
        assert_eq!(hash(&padded), hash(&set));
        padded.bit_or_assign(&VRegBitSet::empty());
        assert!(padded.overflow.is_empty());

        // Setting/clearing a bit already equal to its implicit tail must not
        // allocate a large, immediately discarded explicit prefix.
        let full = set.tail_fill != 0;
        if full {
            set.set(65535);
        } else {
            set.clear_bit(65535);
        }
        assert_eq!(set.overflow.capacity(), 0);
        for i in [0, 63, 64, 65, 511, 512, 513, 1024] {
            let mut changed = set.clone();
            if full {
                changed.clear_bit(i);
            } else {
                changed.set_bit(i);
            }
            assert_ne!(changed, set);
            assert_eq!(changed.contains(i), !full);
            assert_eq!(changed.contains(i + 1), full);
            let mut padded = changed.clone();
            padded.overflow.extend([set.tail_fill; 2]);
            assert_eq!(padded, changed);
            assert_eq!(hash(&padded), hash(&changed));
            if full {
                changed.set_bit(i);
            } else {
                changed.clear_bit(i);
            }
            assert_eq!(changed, set);
            assert!(changed.overflow.is_empty());
        }
    }
    let mut hole = VRegBitSet::universe();
    for i in 512..576 {
        hole.clear_bit(i);
    }
    assert_eq!(hole.overflow, [0]); // Zero is significant in a co-finite tail.
    assert_ne!(hole, VRegBitSet::universe());
}

#[test]
fn mixed_finite_cofinite_sets_and_transfers_match_boolean_truth_tables() {
    let mut sets = vec![VRegBitSet::empty(), VRegBitSet::universe()];
    for indices in [&[0, 63, 64, 511, 512][..], &[63, 65, 511, 513, 1024]] {
        let mut finite = VRegBitSet::empty();
        let mut cofinite = VRegBitSet::universe();
        for &i in indices {
            finite.set(i);
            cofinite.clear_bit(i);
        }
        assert_eq!(VRegBitSet::universe().and_not(&finite), cofinite);
        sets.extend([finite, cofinite]);
    }
    let mut transfers = Vec::new();
    for a in &sets {
        for b in &sets {
            let union = a.bit_or(b);
            let intersection = a.bit_and(b);
            let difference = a.and_not(b);
            let mut assigned = a.clone();
            assigned.bit_or_assign(b);
            assert_eq!(assigned, union);
            for s in [&union, &intersection, &difference, &assigned] {
                assert_ne!(s.overflow.last(), Some(&s.tail_fill));
            }
            for i in (0..1088).chain([usize::MAX]) {
                let (x, y) = (a.contains(i), b.contains(i));
                assert_eq!(union.contains(i), x | y);
                assert_eq!(intersection.contains(i), x & y);
                assert_eq!(difference.contains(i), x & !y);
            }
            transfers.push(LivenessTransfer::from_bitsets(a.clone(), b.clone()));
        }
    }
    let zero = LivenessTransfer::zero();
    assert_eq!(zero.kill_def, VRegBitSet::universe());
    assert!(zero.as_gen_kill64().is_none());
    for a in &transfers {
        assert_eq!(a.add(&zero), *a);
        assert_eq!(zero.combine(a), zero);
        // The raw kill-all transfer retains upstream gen on the right. CFG
        // edges use a distinct unreachable path with two-sided annihilation.
        let edge = WithZero::Val(Opposite(a.clone()));
        assert_eq!(edge.mul(&WithZero::Zero), WithZero::Zero);
        assert_eq!(WithZero::Zero.mul(&edge), WithZero::Zero);
        assert_eq!(a.star(), LivenessTransfer::one().add(a));
        assert_eq!(a.star().mul(a), *a);
        assert_eq!(a.mul(&a.star()), *a);
        for b in &transfers {
            let seq = a.combine(b);
            let join = a.add(b);
            for i in [0, 63, 64, 65, 511, 512, 513, 1024, 1025, usize::MAX] {
                let (ga, ka) = (a.gen_use.contains(i), a.kill_def.contains(i));
                let (gb, kb) = (b.gen_use.contains(i), b.kill_def.contains(i));
                assert_eq!(seq.gen_use.contains(i), ga | (gb & !ka));
                assert_eq!(seq.kill_def.contains(i), ka | kb);
                assert_eq!(join.gen_use.contains(i), ga | gb);
                assert_eq!(join.kill_def.contains(i), ka & kb);
            }
            for input in &sets {
                assert_eq!(seq.apply(input), a.apply(&b.apply(input)));
                assert_eq!(join.apply(input), a.apply(input).bit_or(&b.apply(input)));
            }
        }
    }
}

#[test]
fn scc_condensation_matches_mutual_reachability_and_dfs_order() {
    // All directed four-node graphs without self-loops; self-loops never
    // change the partition. Compute reachability independently by Warshall.
    let arcs: Vec<_> = (0..4)
        .flat_map(|u| (0..4).map(move |v| (u, v)))
        .filter(|(u, v)| u != v)
        .collect();
    for mask in 0..(1 << arcs.len()) {
        let edges: Vec<_> = arcs
            .iter()
            .enumerate()
            .filter_map(|(i, &e)| (mask & (1 << i) != 0).then_some(e))
            .collect();
        let cfg = FlatCfg::from_edges(4, &edges).unwrap();
        let mut reach = [[false; 4]; 4];
        for (i, row) in reach.iter_mut().enumerate() {
            row[i] = true;
        }
        for &(u, v) in &edges {
            reach[u as usize][v as usize] = true;
        }
        for k in 0..4 {
            for i in 0..4 {
                for j in 0..4 {
                    reach[i][j] |= reach[i][k] && reach[k][j];
                }
            }
        }
        let rpo = cfg.reverse_postorder(&[]);
        let mut id = [usize::MAX; 4];
        for (index, comp) in cfg.tarjan_sccs_topological().iter().enumerate() {
            assert!(!comp.is_empty());
            assert!(comp.iter().eq(rpo.iter().filter(|u| comp.contains(u))));
            for &node in comp {
                assert_eq!(id[node as usize], usize::MAX);
                id[node as usize] = index;
            }
        }
        for i in 0..4 {
            assert_ne!(id[i], usize::MAX);
            for j in 0..4 {
                assert_eq!(id[i] == id[j], reach[i][j] && reach[j][i]);
                assert!(!reach[i][j] || id[i] <= id[j]);
            }
        }
    }
}

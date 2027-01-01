#![forbid(unsafe_code)]
//! Algebraic monoid law & SPIR-V 1.6 `#[repr(C)]` ABI layout verification for `gpucc-algebra`.

use core::mem::{align_of, offset_of, size_of};
use gpucc_algebra::{
    AffineAlign, AnsvKey, BicyclicDyck, ComputeBackend, CondDirectiveOp, CondLevelState,
    CondMaskMonoid, CopyMonoid, DelimKind, DyckMonoid, EulerMonoid, FlaggedMonoid, LexEndo16,
    LivenessGenKill, LivenessTransfer, MinAnsvKey, Monoid, N_DFA_STATES_14, Opposite,
    ParallelCpuBackend, PolyHashEndo64, ProductBicyclic, SequentialBackend, TagSeq, VRegBitSet,
    blelloch_tree_exclusive_scan, cpu_lex_cpp20_source_states,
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

fn assert_monoid_laws_and_scans<M: Monoid>(samples: &[M]) {
    let id = M::identity();
    for x in samples {
        assert_eq!(id.combine(x), *x, "left identity failed for {x:?}");
        assert_eq!(x.combine(&id), *x, "right identity failed for {x:?}");
    }

    let n = samples.len().min(28);
    for i in 0..n {
        for j in 0..n {
            let ab = samples[i].combine(&samples[j]);
            for k in 0..n {
                let lhs = ab.combine(&samples[k]);
                let rhs = samples[i].combine(&samples[j].combine(&samples[k]));
                assert_eq!(lhs, rhs, "associativity failed on ({i}, {j}, {k})");
            }
        }
    }

    let seq = SequentialBackend;
    let par = ParallelCpuBackend::with_threads_and_grain(4, 1);
    let (seq_exc, seq_tot) = seq.exclusive_scan_with_total(samples);
    let seq_inc = seq.inclusive_scan(samples);
    let (tree_exc, tree_tot) = blelloch_tree_exclusive_scan(samples);
    assert_eq!(seq_exc, tree_exc);
    assert_eq!(seq_tot, tree_tot);
    assert_eq!(par.exclusive_scan_with_total(samples), (seq_exc, seq_tot));
    assert_eq!(par.inclusive_scan(samples), seq_inc);

    let heads: Vec<bool> = (0..samples.len()).map(|i| i == 0 || i % 5 == 0).collect();
    assert_eq!(
        par.segmented_inclusive_scan(samples, &heads),
        seq.segmented_inclusive_scan(samples, &heads)
    );
}

#[test]
fn spirv_repr_c_sizes_alignments_and_field_offsets_are_exact() {
    assert_eq!((size_of::<LexEndo16>(), align_of::<LexEndo16>()), (8, 8));

    assert_eq!((size_of::<AffineAlign>(), align_of::<AffineAlign>()), (16, 16));
    assert_eq!(offset_of!(AffineAlign, pre_pad), 0);
    assert_eq!(offset_of!(AffineAlign, align), 4);
    assert_eq!(offset_of!(AffineAlign, post_size), 8);

    assert_eq!((size_of::<BicyclicDyck>(), align_of::<BicyclicDyck>()), (8, 8));
    assert_eq!(offset_of!(BicyclicDyck, closes), 0);
    assert_eq!(offset_of!(BicyclicDyck, opens), 4);

    assert_eq!(
        (size_of::<ProductBicyclic>(), align_of::<ProductBicyclic>()),
        (24, 8)
    );

    assert_eq!(
        (size_of::<CondMaskMonoid>(), align_of::<CondMaskMonoid>()),
        (16, 16)
    );
    assert_eq!(offset_of!(CondMaskMonoid, lo), 0);
    assert_eq!(offset_of!(CondMaskMonoid, hi), 8);

    assert_eq!(
        (size_of::<PolyHashEndo64>(), align_of::<PolyHashEndo64>()),
        (16, 16)
    );
    assert_eq!(offset_of!(PolyHashEndo64, mul), 0);
    assert_eq!(offset_of!(PolyHashEndo64, hash), 8);

    assert_eq!((size_of::<EulerMonoid>(), align_of::<EulerMonoid>()), (8, 8));
    assert_eq!(offset_of!(EulerMonoid, delta_depth), 0);
    assert_eq!(offset_of!(EulerMonoid, enter_count), 4);

    assert_eq!(
        (size_of::<LivenessGenKill>(), align_of::<LivenessGenKill>()),
        (16, 16)
    );
    assert_eq!(offset_of!(LivenessGenKill, gen_use), 0);
    assert_eq!(offset_of!(LivenessGenKill, kill_def), 8);
}

#[test]
fn all_canonical_monoids_satisfy_laws_and_parallel_scan_equivalence() {
    let mut rng = Rng::new(0xA16E_B2A0);

    let lex_samples: Vec<LexEndo16> = (0..40)
        .map(|i| {
            if i < 20 {
                LexEndo16::from_source_byte(rng.below(256) as u8)
            } else {
                LexEndo16(rng.next())
            }
        })
        .collect();
    assert_eq!(<LexEndo16 as CopyMonoid>::IDENTITY, LexEndo16::identity());
    let wire = Monoid::as_lex_endo16_slice(&lex_samples).unwrap();
    assert!(std::ptr::eq(wire, lex_samples.as_slice()));
    assert_monoid_laws_and_scans(&lex_samples);

    // Embed a smaller DFA by leaving its unused nibbles at the identity.
    let bounded: Vec<LexEndo16> = (0..32)
        .map(|_| {
            let mut d = LexEndo16::IDENTITY;
            for q in 0..N_DFA_STATES_14 as u8 {
                let next = rng.below(N_DFA_STATES_14 as u64) as u8;
                d = d.with_override(q, next);
                assert_eq!(d.eval(q), next);
            }
            for q in N_DFA_STATES_14 as u8..16 {
                assert_eq!(d.eval(q), q);
            }
            d
        })
        .collect();
    assert_monoid_laws_and_scans(&bounded);

    let aff_samples: Vec<AffineAlign> = (0..32)
        .map(|_| {
            let align = 1u32 << rng.below(8);
            AffineAlign::new(rng.below(u64::from(align)) as u32, align, rng.below(1024))
        })
        .collect();
    assert!(Monoid::as_affine_align_slice(&aff_samples).is_some());
    assert_monoid_laws_and_scans(&aff_samples);

    let dyck_samples: Vec<BicyclicDyck> = (0..32)
        .map(|_| BicyclicDyck::new(rng.below(4) as u32, rng.below(4) as u32))
        .collect();
    assert!(Monoid::as_bicyclic_dyck_slice(&dyck_samples).is_some());
    assert_monoid_laws_and_scans(&dyck_samples);

    let prod_samples: Vec<ProductBicyclic> = (0..32)
        .map(|_| {
            ProductBicyclic([
                BicyclicDyck::new(rng.below(3) as u32, rng.below(3) as u32),
                BicyclicDyck::new(rng.below(3) as u32, rng.below(3) as u32),
                BicyclicDyck::new(rng.below(3) as u32, rng.below(3) as u32),
            ])
        })
        .collect();
    assert_monoid_laws_and_scans(&prod_samples);

    let cond_samples: Vec<CondMaskMonoid> = (0..32)
        .map(|i| match i % 5 {
            0 => CondMaskMonoid::from_op(CondDirectiveOp::EnterIf {
                depth: (rng.below(42) as u8),
                active: rng.below(2) == 1,
            }),
            1 => CondMaskMonoid::from_op(CondDirectiveOp::Elif {
                depth: (rng.below(42) as u8),
                active: rng.below(2) == 1,
            }),
            2 => CondMaskMonoid::from_op(CondDirectiveOp::Else {
                depth: (rng.below(42) as u8),
            }),
            3 => CondMaskMonoid::from_op(CondDirectiveOp::ExitEndif {
                depth: (rng.below(42) as u8),
            }),
            _ => CondMaskMonoid::new(rng.next(), rng.next()),
        })
        .collect();
    assert_monoid_laws_and_scans(&cond_samples);

    let poly_samples: Vec<PolyHashEndo64> = (0..32)
        .map(|i| {
            if i < 16 {
                PolyHashEndo64::from_byte(rng.below(256) as u8)
            } else {
                PolyHashEndo64::new(rng.next(), rng.next())
            }
        })
        .collect();
    assert!(Monoid::as_poly_hash_slice(&poly_samples).is_some());
    assert_monoid_laws_and_scans(&poly_samples);

    let euler_samples: Vec<EulerMonoid> = (0..32)
        .map(|_| EulerMonoid::new(rng.below(9) as i32 - 4, rng.below(5) as u32))
        .collect();
    assert_monoid_laws_and_scans(&euler_samples);

    let gk_samples: Vec<LivenessGenKill> = (0..32)
        .map(|_| LivenessGenKill::new(rng.next(), rng.next()))
        .collect();
    assert_monoid_laws_and_scans(&gk_samples);
    for i in 0..16 {
        assert_eq!(gk_samples[i].combine(&gk_samples[i]), gk_samples[i]);
        let x = rng.next();
        assert_eq!(
            gk_samples[i].join(gk_samples[i + 1]).apply(x),
            gk_samples[i].apply(x) | gk_samples[i + 1].apply(x)
        );
        let composed = gk_samples[i].combine(&gk_samples[i + 1]);
        assert_eq!(
            composed.apply(x),
            gk_samples[i].apply(gk_samples[i + 1].apply(x))
        );
    }

    let lt_samples: Vec<LivenessTransfer> = gk_samples
        .iter()
        .enumerate()
        .map(|(idx, &gk)| {
            let mut lt = LivenessTransfer::from(gk);
            assert_eq!(lt.as_gen_kill64(), Some(gk));
            if idx % 3 == 0 {
                let mut g = VRegBitSet::from_u64(gk.gen_use);
                g.set(520 + idx);
                lt.gen_use = g;
                assert_eq!(lt.as_gen_kill64(), None);
            }
            lt
        })
        .collect();
    assert_monoid_laws_and_scans(&lt_samples);
    let opp: Vec<Opposite<LivenessGenKill>> = gk_samples.iter().copied().map(Opposite).collect();
    assert_monoid_laws_and_scans(&opp);
    let flagged: Vec<FlaggedMonoid<BicyclicDyck>> = dyck_samples
        .iter()
        .enumerate()
        .map(|(i, &val)| FlaggedMonoid {
            flag: i % 4 == 0,
            val,
        })
        .collect();
    assert_monoid_laws_and_scans(&flagged);
}

#[test]
fn tag_seq_truncation_and_slice_extension_cross_the_spill_boundary() {
    use DelimKind::{Brace, Bracket, Paren};

    let mut tags = TagSeq::new();
    for _ in 0..63 {
        tags.push(Paren);
    }
    let prefix = tags.clone();
    tags.push(Bracket); // The high bit of the final inline slot is set.
    let inline = tags.clone();
    tags.push(Paren);
    tags.push(Brace);
    assert_eq!(tags.get(63), Bracket);
    assert_eq!(tags.get(64), Paren);

    let source = tags.clone();
    tags.truncate(64);
    assert_eq!(tags, inline);
    tags.extend_slice_from(&source, 64);
    assert_eq!(tags, source);
    tags.truncate(63);
    assert_eq!(tags, prefix);
    tags.push(Brace); // A zero tag must not inherit the old high bit.
    assert_eq!(tags.get(63), Brace);

    // Read through the source spill while writing across a different destination boundary.
    tags.truncate(63);
    tags.extend_slice_from(&source, 62);
    assert_eq!(tags.len(), 67);
    for (i, kind) in [Paren, Bracket, Paren, Brace].into_iter().enumerate() {
        assert_eq!(tags.get(63 + i), kind);
    }
    tags.truncate(0);
    assert_eq!(tags, TagSeq::new());
    tags.push(Brace);
    assert_eq!(tags.get(0), Brace);
}

#[test]
fn tagged_dyck_laws_across_inline_and_overflow_nesting() {
    use DelimKind::{Brace, Bracket, Paren};
    use DyckMonoid::Mismatch;
    let (open, close) = (DyckMonoid::open, DyckMonoid::close);

    assert_eq!(TagSeq::INLINE_CAP, 64);
    let kinds = [Brace, Paren, Bracket];
    for (i, kind) in kinds.into_iter().enumerate() {
        assert_eq!(kind as usize, i);
        assert_eq!(DelimKind::from_u8(i as u8), kind);
    }
    let tags: Vec<_> = kinds.into_iter().cycle().take(131).collect();
    let opens: Vec<_> = tags.iter().copied().map(open).collect();
    let closes: Vec<_> = tags.iter().rev().copied().map(close).collect();
    let left = SequentialBackend.reduce(&opens);
    let right = SequentialBackend.reduce(&closes);
    assert_eq!(left.bicyclic_projection(), Some(BicyclicDyck::new(0, 131)));
    assert_eq!(right.bicyclic_projection(), Some(BicyclicDyck::new(131, 0)));
    assert_eq!(left.combine(&right), DyckMonoid::identity());
    assert_eq!(
        right.combine(&left).bicyclic_projection(),
        Some(BicyclicDyck::new(131, 131))
    );

    // Cancel through the spill boundary, then push a different tag over a cleared slot.
    let mut samples = vec![left.clone(), right.clone(), right.combine(&left)];
    for depth in [63, 64, 65] {
        let suffix = SequentialBackend.reduce(&closes[..tags.len() - depth]);
        let prefix = left.combine(&suffix);
        assert_eq!(prefix, SequentialBackend.reduce(&opens[..depth]));
        assert_eq!(prefix.combine(&open(Brace)).combine(&close(Brace)), prefix);
        samples.extend([suffix, prefix]);
    }
    // A wrong outermost close must still be detected after 130 successful cancellations.
    let inner = SequentialBackend.reduce(&closes[..130]);
    let wrong = inner.combine(&close(Bracket));
    assert_eq!(left.combine(&wrong), Mismatch);
    assert_eq!(Mismatch.bicyclic_projection(), None);
    samples.extend([inner, wrong]);
    for kind in kinds {
        samples.extend([open(kind), close(kind)]);
    }
    samples.push(Mismatch);
    for sample in &samples {
        assert_eq!(sample.combine(&Mismatch), Mismatch);
        assert_eq!(Mismatch.combine(sample), Mismatch);
    }
    assert_monoid_laws_and_scans(&samples);
}

#[test]
fn min_ansv_key_laws_and_lexicographic_priority() {
    let key = |depth, prec, tie, index| {
        MinAnsvKey(Some(AnsvKey {
            depth,
            prec,
            tie,
            index,
        }))
    };
    // Each candidate wins on an earlier field even if its later fields are larger.
    let candidates = [
        MinAnsvKey(None),
        key(u32::MAX, u8::MAX, u32::MAX, u32::MAX),
        key(2, 0, 0, 0),
        key(1, 3, 0, 0),
        key(1, 2, 9, 0),
        key(1, 2, 8, 7),
        key(1, 2, 8, 6),
    ];
    assert_eq!(MinAnsvKey::identity(), MinAnsvKey(None));
    for (i, a) in candidates.iter().enumerate() {
        for b in &candidates[i..] {
            assert_eq!(a.combine(b), *b);
            assert_eq!(b.combine(a), *b);
        }
    }
    assert_monoid_laws_and_scans(&candidates);
}

#[test]
fn cond_mask_monoid_nested_dead_branch_and_cpp20_lex_smoke() {
    // Top-level active -> outer `#if 0` (depth 0) -> inner `#if 1` (depth 1) -> inner `#endif` -> outer `#else` -> outer `#endif`.
    let ops = [
        CondMaskMonoid::IDENTITY,
        CondMaskMonoid::from_op(CondDirectiveOp::EnterIf {
            depth: 0,
            active: false,
        }),
        CondMaskMonoid::from_op(CondDirectiveOp::EnterIf {
            depth: 1,
            active: true,
        }),
        CondMaskMonoid::from_op(CondDirectiveOp::ExitEndif { depth: 1 }),
        CondMaskMonoid::from_op(CondDirectiveOp::SwitchBranch {
            depth: 0,
            active: true,
        }),
        CondMaskMonoid::from_op(CondDirectiveOp::ExitEndif { depth: 0 }),
    ];
    let scanned = SequentialBackend.inclusive_scan(&ops);
    let active: Vec<bool> = scanned.iter().map(|m| m.is_active()).collect();
    assert_eq!(active, vec![true, false, false, false, true, true]);

    let states = cpu_lex_cpp20_source_states(b"auto r = R\"(\"/*)\"; int x = 1'000;");
    assert_eq!(*states.last().unwrap(), gpucc_algebra::lex_state::CODE);
}

// ============================================================================
// RED-TEAM WAVE-2 EXHAUSTIVE PROPERTY & BOUNDARY REGRESSION SUITE
// ============================================================================

#[test]
fn redteam_cond_mask_exhaustive_triples_4tuples_depth35_and_universal_128bit_laws() {
    let id = CondMaskMonoid::identity();

    // 1. Exhaustive 7 single-directive atoms (`#if 0`, `#if 1`, `#elif 0`, `#elif 1`, `#else`,
    // `#endif`, plain code line) at every critical boundary depth (0, 1, 20, 21, 31, 32, 35, 41, 42):
    // verify ALL 7^3 = 343 triples AND ALL 7^4 = 2,401 4-tuples across all 5 Catalan parenthesizations!
    for depth in [0u8, 1, 20, 21, 31, 32, 33, 34, 35, 41, 42] {
        let atoms = [
            CondMaskMonoid::IDENTITY,
            CondMaskMonoid::if_branch(depth, false),
            CondMaskMonoid::if_branch(depth, true),
            CondMaskMonoid::elif_branch(depth, false),
            CondMaskMonoid::elif_branch(depth, true),
            CondMaskMonoid::else_branch(depth),
            CondMaskMonoid::endif_branch(depth),
        ];

        for a in &atoms {
            assert_eq!(id.combine(a), *a, "left identity failed at depth={depth}");
            assert_eq!(a.combine(&id), *a, "right identity failed at depth={depth}");
            for b in &atoms {
                let ab = a.combine(b);
                for c in &atoms {
                    let bc = b.combine(c);
                    let ab_c = ab.combine(c);
                    let a_bc = a.combine(&bc);
                    assert_eq!(ab_c, a_bc, "triple associativity failed at depth={depth}");
                    for d in &atoms {
                        let cd = c.combine(d);
                        let p1 = ab_c.combine(d); // ((a*b)*c)*d
                        let p2 = a_bc.combine(d); // (a*(b*c))*d
                        let p3 = ab.combine(&cd); // (a*b)*(c*d)
                        let p4 = a.combine(&bc.combine(d)); // a*((b*c)*d)
                        let p5 = a.combine(&b.combine(&cd)); // a*(b*(c*d))
                        assert_eq!(p1, p2);
                        assert_eq!(p1, p3);
                        assert_eq!(p1, p4);
                        assert_eq!(p1, p5);
                    }
                }
            }
        }
    }

    // 2. Cross-depth mixed 4-tuple exhaustive check (combining unmatched `#elif`/`#else`/`#endif`
    // fragments across depths 0, 20, 21, 31, 32, 35, and 42): 15^4 = 50,625 4-tuples!
    let mixed = [
        CondMaskMonoid::IDENTITY,
        CondMaskMonoid::if_branch(0, false),
        CondMaskMonoid::if_branch(0, true),
        CondMaskMonoid::elif_branch(0, false),
        CondMaskMonoid::elif_branch(0, true),
        CondMaskMonoid::else_branch(0),
        CondMaskMonoid::endif_branch(0),
        CondMaskMonoid::if_branch(20, false),
        CondMaskMonoid::else_branch(20),
        CondMaskMonoid::if_branch(21, true),
        CondMaskMonoid::elif_branch(31, true),
        CondMaskMonoid::if_branch(32, false),
        CondMaskMonoid::else_branch(32),
        CondMaskMonoid::if_branch(35, true),
        CondMaskMonoid::if_branch(42, false),
    ];
    for a in &mixed {
        for b in &mixed {
            let ab = a.combine(b);
            for c in &mixed {
                let bc = b.combine(c);
                let ab_c = ab.combine(c);
                let a_bc = a.combine(&bc);
                assert_eq!(ab_c, a_bc);
                for d in &mixed {
                    let cd = c.combine(d);
                    let p1 = ab_c.combine(d);
                    let p3 = ab.combine(&cd);
                    let p5 = a.combine(&b.combine(&cd));
                    assert_eq!(p1, p3);
                    assert_eq!(p1, p5);
                }
            }
        }
    }

    // 3. Universal 128-bit bit-pattern associativity & identity (including u64::MAX and bit 63!).
    let mut rng = Rng::new(0xC04D_AA55_1234_5678);
    let mut raw_vals = vec![
        CondMaskMonoid::new(0, 0),
        CondMaskMonoid::new(u64::MAX, u64::MAX),
        CondMaskMonoid::new(1u64 << 63, 0),
        CondMaskMonoid::new(0, 1u64 << 63),
        CondMaskMonoid::new(0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA),
    ];
    for _ in 0..64 {
        raw_vals.push(CondMaskMonoid::new(rng.next(), rng.next()));
    }
    for x in &raw_vals {
        assert_eq!(id.combine(x), *x);
        assert_eq!(x.combine(&id), *x);
    }
    for a in &raw_vals[..30] {
        for b in &raw_vals[..30] {
            let ab = a.combine(b);
            for c in &raw_vals[..30] {
                assert_eq!(ab.combine(c), a.combine(&b.combine(c)));
            }
        }
    }

    // 4. Exact C11/C++20 `#if..#elif..#else..#endif` branch-taken mutual exclusion at depths 0..=35:
    for d in 0u8..=35 {
        // `#if 1` -> `#elif 1` -> `#else` -> `#endif`: `[true, false, false, true]`
        let s1 = SequentialBackend.inclusive_scan(&[
            CondMaskMonoid::if_branch(d, true),
            CondMaskMonoid::elif_branch(d, true),
            CondMaskMonoid::else_branch(d),
            CondMaskMonoid::endif_branch(d),
        ]);
        assert_eq!(
            s1.iter().map(|m| m.is_active()).collect::<Vec<_>>(),
            vec![true, false, false, true],
            "mutual exclusion `#if 1; #elif 1; #else; #endif` failed at depth={d}"
        );

        // `#if 1` -> `#elif 0` -> `#else` -> `#endif`: `[true, false, false, true]`
        let s2 = SequentialBackend.inclusive_scan(&[
            CondMaskMonoid::if_branch(d, true),
            CondMaskMonoid::elif_branch(d, false),
            CondMaskMonoid::else_branch(d),
            CondMaskMonoid::endif_branch(d),
        ]);
        assert_eq!(
            s2.iter().map(|m| m.is_active()).collect::<Vec<_>>(),
            vec![true, false, false, true],
            "`#if 1; #elif 0; #else; #endif` failed at depth={d}"
        );

        // `#if 0` -> `#elif 0` -> `#else` -> `#endif`: `[false, false, true, true]`
        let s3 = SequentialBackend.inclusive_scan(&[
            CondMaskMonoid::if_branch(d, false),
            CondMaskMonoid::elif_branch(d, false),
            CondMaskMonoid::else_branch(d),
            CondMaskMonoid::endif_branch(d),
        ]);
        assert_eq!(
            s3.iter().map(|m| m.is_active()).collect::<Vec<_>>(),
            vec![false, false, true, true],
            "`#if 0; #elif 0; #else; #endif` failed at depth={d}"
        );

        // `#if 0` -> `#elif 1` -> `#elif 1` -> `#else` -> `#endif`: `[false, true, false, false, true]`
        let s4 = SequentialBackend.inclusive_scan(&[
            CondMaskMonoid::if_branch(d, false),
            CondMaskMonoid::elif_branch(d, true),
            CondMaskMonoid::elif_branch(d, true),
            CondMaskMonoid::else_branch(d),
            CondMaskMonoid::endif_branch(d),
        ]);
        assert_eq!(
            s4.iter().map(|m| m.is_active()).collect::<Vec<_>>(),
            vec![false, true, false, false, true],
            "`#if 0; #elif 1; #elif 1; #else; #endif` failed at depth={d}"
        );
    }

    // 5. 36-level deep `#if` nest (`depth = 0..=35`, crossing the 32-level boundary!):
    // Outer `depth = 0` is `#if 0` (DEAD); inner `depth = 1..=35` are ALL `#if 1`!
    // Must NEVER alias `depth = 32..=35` onto `depth = 0..=3`!
    let mut deep_dead = Vec::new();
    deep_dead.push(CondMaskMonoid::if_branch(0, false));
    for d in 1u8..=35 {
        deep_dead.push(CondMaskMonoid::if_branch(d, true));
    }
    for d in (1u8..=35).rev() {
        deep_dead.push(CondMaskMonoid::endif_branch(d));
    }
    deep_dead.push(CondMaskMonoid::else_branch(0));
    deep_dead.push(CondMaskMonoid::endif_branch(0));

    let par = ParallelCpuBackend::with_threads_and_grain(4, 1);
    let deep_scan = par.inclusive_scan(&deep_dead);
    assert_eq!(deep_scan, SequentialBackend.inclusive_scan(&deep_dead));
    // Every directive inside `#if 0` (1 + 35 enters + 35 exits = 71 prefixes) MUST remain inactive!
    for (idx, m) in deep_scan[..71].iter().enumerate() {
        assert!(
            !m.is_active(),
            "depth-35 `#if 0` nest leaked active=true at step {idx}: {m:?}"
        );
        assert_eq!(m.eval_level(0, CondLevelState::Active), Some(CondLevelState::Waiting));
    }
    // Outer `#else` and `#endif` at depth 0 become active again!
    assert!(deep_scan[71].is_active());
    assert!(deep_scan[72].is_active());
    assert!(!deep_scan[72].has_depth_overflow());

    // Depth >= 42 sets sticky overflow bit without corrupting levels 0..42:
    let over = CondMaskMonoid::if_branch(42, false);
    assert!(over.has_depth_overflow());
    assert_eq!(over.is_active_checked(), None);
    assert!(!over.is_active());
}

#[test]
fn redteam_liveness_gen_kill_semiring_distributivity_kleene_star_and_vreg_canonical_eq() {
    let id = LivenessGenKill::IDENTITY;

    // 1. Exhaustive 2-bit universe (`2^2 * 2^2 = 16` elements -> 4,096 triples) covering every
    // overlapping `(gen_use & kill_def) != 0` bit pattern!
    let mut small = Vec::with_capacity(16);
    for g in 0u64..4 {
        for k in 0u64..4 {
            small.push(LivenessGenKill::new(g, k));
        }
    }
    for &x in &small {
        assert_eq!(id.combine(&x), x);
        assert_eq!(x.combine(&id), x);
        assert_eq!(x.combine(&x), x, "combine diagonal idempotence");
        assert_eq!(x.join(x), x, "join idempotence");

        // Kleene-star fixed-point laws (both left & right!) and Kleene-plus:
        let xs = x.kleene_star();
        assert_eq!(id.join(x.combine(&xs)), xs, "1 + x * x* == x* failed for {x:?}");
        assert_eq!(id.join(xs.combine(&x)), xs, "1 + x* * x == x* failed for {x:?}");
        assert_eq!(xs.combine(&xs), xs, "x* * x* == x*");
        assert_eq!(x.kleene_plus(), x);

        for &y in &small {
            assert_eq!(x.join(y), y.join(x), "join commutativity");
            for live_out in 0u64..4 {
                assert_eq!(x.join(y).apply(live_out), x.apply(live_out) | y.apply(live_out));
                assert_eq!(x.combine(&y).apply(live_out), x.apply(y.apply(live_out)));
            }
            for &z in &small {
                assert_eq!(x.combine(&y).combine(&z), x.combine(&y.combine(&z)));
                assert_eq!(x.join(y).join(z), x.join(y.join(z)));
                // Left & right distributivity of `combine` over `join`:
                assert_eq!(
                    x.combine(&y.join(z)),
                    x.combine(&y).join(x.combine(&z)),
                    "left distributivity failed on ({x:?}, {y:?}, {z:?})"
                );
                assert_eq!(
                    x.join(y).combine(&z),
                    x.combine(&z).join(y.combine(&z)),
                    "right distributivity failed on ({x:?}, {y:?}, {z:?})"
                );
            }
        }
    }

    // 2. Randomized full 64-bit `LivenessGenKill` semiring & Kleene fixed-point verification:
    let mut rng = Rng::new(0x6E4B_1111_2027);
    for _ in 0..2_000 {
        let x = LivenessGenKill::new(rng.next(), rng.next());
        let y = LivenessGenKill::new(rng.next(), rng.next());
        let z = LivenessGenKill::new(rng.next(), rng.next());
        let xs = x.kleene_star();
        assert_eq!(id.join(x.combine(&xs)), xs);
        assert_eq!(id.join(xs.combine(&x)), xs);
        assert_eq!(x.combine(&y.join(z)), x.combine(&y).join(x.combine(&z)));
        assert_eq!(x.join(y).combine(&z), x.combine(&z).join(y.combine(&z)));
    }

    // 3. Un-trimmed `VRegBitSet { overflow: vec![0, 0] }` canonical equality, hash & `LivenessTransfer` identity:
    let mut dirty = VRegBitSet::from_u64(0xDEAD_BEEF);
    dirty.overflow = vec![0, 0, 0];
    let clean = VRegBitSet::from_u64(0xDEAD_BEEF);
    assert_eq!(dirty, clean);

    let lt_dirty = LivenessTransfer::from_bitsets(dirty.clone(), VRegBitSet {
        inline: [7, 0, 0, 0, 0, 0, 0, 0],
        overflow: vec![0],
        tail_fill: 0,
    });
    assert_eq!(
        lt_dirty.as_gen_kill64(),
        Some(LivenessGenKill::new(0xDEAD_BEEF, 7))
    );
    assert_eq!(LivenessTransfer::identity().combine(&lt_dirty), lt_dirty);
    assert_eq!(lt_dirty.combine(&LivenessTransfer::identity()), lt_dirty);
}

#[test]
fn redteam_affine_align_64bit_overflow_and_euler_wrapping_group_laws() {
    // 1. AffineAlign 64-bit domain (`post_size > u32::MAX` and near `u64::MAX`, `pre_pad > 0`,
    // `align` in `{1, 2, 4, 8, 16, 64, 4096, 1 << 31}`) associativity + `apply_u64` homomorphism:
    let aligns = [1u32, 2, 4, 8, 16, 64, 4096, 1u32 << 31];
    let sizes = [
        0u64,
        1,
        15,
        u64::from(u32::MAX),
        u64::from(u32::MAX) + 1,
        (1u64 << 48) + 37,
        u64::MAX - 8191,
        u64::MAX,
    ];
    let mut elems = vec![AffineAlign::IDENTITY];
    for &al in &aligns {
        for &pad in &[0u32, al / 2, al - 1] {
            if pad < al {
                for &sz in &sizes {
                    elems.push(AffineAlign::new(pad, al, sz));
                }
            }
        }
    }

    let mut rng = Rng::new(0xAFF1_4E64);
    for _ in 0..4_000 {
        let a = elems[rng.below(elems.len() as u64) as usize];
        let b = elems[rng.below(elems.len() as u64) as usize];
        let c = elems[rng.below(elems.len() as u64) as usize];
        let ab = a.combine(&b);
        assert!(ab.is_valid());
        assert_eq!(ab.combine(&c), a.combine(&b.combine(&c)));
        for x in [0u64, 1, 7, u64::from(u32::MAX) + 13, u64::MAX - 3, u64::MAX] {
            assert_eq!(ab.apply_u64(x), b.apply_u64(a.apply_u64(x)));
        }
    }

    // 2. EulerMonoid total abelian group associativity across `i32::MAX` / `i32::MIN` / `u32::MAX`:
    let extremes = [
        EulerMonoid::IDENTITY,
        EulerMonoid::new(i32::MAX, u32::MAX),
        EulerMonoid::new(i32::MIN, 1),
        EulerMonoid::new(1, u32::MAX),
        EulerMonoid::new(-1, 0),
    ];
    assert_monoid_laws_and_scans(&extremes);
}

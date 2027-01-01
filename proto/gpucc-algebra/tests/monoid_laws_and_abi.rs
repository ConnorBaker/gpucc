#![forbid(unsafe_code)]
//! Algebraic monoid law & SPIR-V 1.6 `#[repr(C)]` ABI layout verification for `gpucc-algebra`.

use core::mem::{align_of, offset_of, size_of};
use gpucc_algebra::{
    AffineAlign, BicyclicDyck, ComputeBackend, CondDirectiveOp, CondMaskMonoid, CopyMonoid,
    DfaEndo, EulerMonoid, FlaggedMonoid, LexEndo16, LivenessGenKill, LivenessTransfer, Monoid,
    Opposite, ParallelCpuBackend, PolyHashEndo64, ProductBicyclic, SequentialBackend, VRegBitSet,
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
    assert_eq!((size_of::<DfaEndo>(), align_of::<DfaEndo>()), (8, 8));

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
    assert_eq!(offset_of!(CondMaskMonoid, closes), 0);
    assert_eq!(offset_of!(CondMaskMonoid, opens), 4);
    assert_eq!(offset_of!(CondMaskMonoid, keep_mask), 8);
    assert_eq!(offset_of!(CondMaskMonoid, set_mask), 12);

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
    assert!(Monoid::as_lex_endo16_slice(&lex_samples).is_some());
    assert_monoid_laws_and_scans(&lex_samples);

    let dfa_samples: Vec<DfaEndo> = (0..32)
        .map(|_| {
            let mut tbl = [0u8; 14];
            for slot in &mut tbl {
                *slot = rng.below(14) as u8;
            }
            let d = DfaEndo::from_table(&tbl).unwrap();
            assert_eq!(d.to_table::<14>(), Some(tbl));
            d
        })
        .collect();
    assert_monoid_laws_and_scans(&dfa_samples);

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
        .map(|i| match i % 4 {
            0 => CondMaskMonoid::from_op(CondDirectiveOp::EnterIf {
                depth: (rng.below(8) as u8),
                active: rng.below(2) == 1,
            }),
            1 => CondMaskMonoid::from_op(CondDirectiveOp::SwitchBranch {
                depth: (rng.below(8) as u8),
                active: rng.below(2) == 1,
            }),
            2 => CondMaskMonoid::from_op(CondDirectiveOp::ExitEndif {
                depth: (rng.below(8) as u8),
            }),
            _ => CondMaskMonoid::new(
                rng.below(3) as u32,
                rng.below(3) as u32,
                rng.next() as u32,
                rng.next() as u32,
            ),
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
    assert!(scanned.last().unwrap().dyck().is_balanced());

    let states = cpu_lex_cpp20_source_states(b"auto r = R\"(\"/*)\"; int x = 1'000;");
    assert_eq!(*states.last().unwrap(), gpucc_algebra::lex_state::CODE);
}

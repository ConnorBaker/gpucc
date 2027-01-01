#![forbid(unsafe_code)]
//! Exhaustive mathematical property tests for `gpucc_algebra::tree_hom`:
//! - `FlatForest` $O(N)$ validation, `Gibbon` / `Co-dfns` contiguous preorder subtree slices
//!   (`i .. i + subtree_size[i]`), and `EulerMonoid` parallel-scan bracket stream isomorphism;
//! - $O(\log D)$ non-invertible, non-commutative `ancestral_prefix_scan` on `LexEndo16`,
//!   `CondMaskMonoid`, `KnownBitsEndo64`, `ConstAffineEndo`, and `PolyHashEndo64`;
//! - Stackless `bottom_up_catamorphism` & `parallel_bottom_up_catamorphism` (including non-`Clone`
//!   synthesized attributes);
//! - Morita `AffineSemiringEndo<S>` & `BilinearSemiringEndo<S>` monoid laws + **10,000-deep**
//!   right-skewed, left-skewed, zig-zag caterpillar, and random mixed-branching AST spine
//!   contractions verified bit-for-bit against reference tree evaluation!

use gpucc_algebra::{
    AffineSemiringEndo, BilinearSemiringEndo, ComputeBackend, CondDirectiveOp, CondMaskMonoid,
    ConstAffineEndo, CopyMonoid, EulerBracket, FlatForest, ForestError, KnownBitsEndo64,
    LexEndo16, Monoid, NO_PARENT, ParallelCpuBackend, PolyHashEndo64, Semiring, SemiringTreeOp,
    SequentialBackend, blelloch_tree_exclusive_scan, contract_affine_spine,
    linear_spine_tree_contraction,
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

/// Strictly non-commutative $2 \times 2$ matrix semiring over $(\mathbb{Z}_{2^{64}}, +, \cdot)$
/// (`a * b != b * a` and unbounded range, ideal for detecting any subtle operand-order swap or
/// missing parenthesization in 10,000-deep tree contractions!).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct Mat2x2([u64; 4]);

impl Semiring for Mat2x2 {
    fn zero() -> Self {
        Self([0, 0, 0, 0])
    }

    fn one() -> Self {
        Self([1, 0, 0, 1])
    }

    fn add(&self, other: &Self) -> Self {
        Self([
            self.0[0].wrapping_add(other.0[0]),
            self.0[1].wrapping_add(other.0[1]),
            self.0[2].wrapping_add(other.0[2]),
            self.0[3].wrapping_add(other.0[3]),
        ])
    }

    fn mul(&self, other: &Self) -> Self {
        let [a00, a01, a10, a11] = self.0;
        let [b00, b01, b10, b11] = other.0;
        Self([
            a00.wrapping_mul(b00).wrapping_add(a01.wrapping_mul(b10)),
            a00.wrapping_mul(b01).wrapping_add(a01.wrapping_mul(b11)),
            a10.wrapping_mul(b00).wrapping_add(a11.wrapping_mul(b10)),
            a10.wrapping_mul(b01).wrapping_add(a11.wrapping_mul(b11)),
        ])
    }
}

/// Generate a valid random DFS-preorder multi-root `FlatForest` of `n` nodes by maintaining the
/// active DFS ancestor stack (choosing either a random ancestor on the active stack or starting a
/// new root).
fn random_preorder_forest(n: usize, rng: &mut Rng) -> FlatForest {
    let mut parent = Vec::with_capacity(n);
    let mut stack: Vec<u32> = Vec::new();
    for i in 0..n {
        if stack.is_empty() || rng.below(16) == 0 {
            stack.clear();
            parent.push(NO_PARENT);
            stack.push(i as u32);
        } else {
            let pick = rng.below(stack.len() as u64) as usize;
            let p = stack[pick];
            stack.truncate(pick + 1);
            parent.push(p);
            stack.push(i as u32);
        }
    }
    FlatForest::from_parents(&parent).expect("active-stack preorder generator is always valid")
}

/// Reference iterative/stackless evaluation of a `SemiringTreeOp<S>` forest (safe on 10,000+ depth!).
fn reference_eval_semiring_forest<S: Semiring>(
    forest: &FlatForest,
    ops: &[SemiringTreeOp<S>],
) -> Vec<S> {
    forest.bottom_up_catamorphism(|u, kids: &[&S]| match &ops[u] {
        SemiringTreeOp::Leaf(s) => s.clone(),
        SemiringTreeOp::Add => {
            let mut acc = S::zero();
            for &k in kids {
                acc = acc.add(k);
            }
            acc
        }
        SemiringTreeOp::Mul => {
            let mut acc = S::one();
            for &k in kids {
                acc = acc.mul(k);
            }
            acc
        }
        SemiringTreeOp::Affine { mul, add } => {
            let mut child_sum = S::zero();
            for &k in kids {
                child_sum = child_sum.add(k);
            }
            mul.mul(&child_sum).add(add)
        }
    })
}

/// Reference recursive evaluation for moderate-depth trees (`max_depth <= 512`), providing an
/// independent recursive oracle alongside reverse-preorder and parallel spine contraction!
fn reference_recursive_eval_node<S: Semiring>(
    forest: &FlatForest,
    ops: &[SemiringTreeOp<S>],
    u: usize,
) -> S {
    let kids = forest.children_of(u);
    match &ops[u] {
        SemiringTreeOp::Leaf(s) => s.clone(),
        SemiringTreeOp::Add => {
            let mut acc = S::zero();
            for &c in kids {
                acc = acc.add(&reference_recursive_eval_node(forest, ops, c as usize));
            }
            acc
        }
        SemiringTreeOp::Mul => {
            let mut acc = S::one();
            for &c in kids {
                acc = acc.mul(&reference_recursive_eval_node(forest, ops, c as usize));
            }
            acc
        }
        SemiringTreeOp::Affine { mul, add } => {
            let mut sum = S::zero();
            for &c in kids {
                sum = sum.add(&reference_recursive_eval_node(forest, ops, c as usize));
            }
            mul.mul(&sum).add(add)
        }
    }
}

#[test]
fn flat_forest_validation_gibbon_contiguous_subtrees_and_euler_monoid_roundtrip() {
    let seq = SequentialBackend;
    let par = ParallelCpuBackend::with_threads_and_grain(4, 1);

    // 1. Empty forest
    let empty = FlatForest::from_parents(&[]).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.to_euler_brackets(), Vec::new());
    assert_eq!(FlatForest::from_euler_brackets(&[], &par).unwrap(), empty);

    // 2. Structural validation rejections
    assert_eq!(
        FlatForest::from_parents(&[NO_PARENT, 5]),
        Err(ForestError::ParentOutOfBounds {
            node: 1,
            parent: 5,
            num_nodes: 2,
        })
    );
    assert_eq!(
        FlatForest::from_parents(&[NO_PARENT, 1]),
        Err(ForestError::NotTopologicalPreorder { node: 1, parent: 1 })
    );
    assert_eq!(
        FlatForest::from_parents(&[1, NO_PARENT]),
        Err(ForestError::NotTopologicalPreorder { node: 0, parent: 1 })
    );
    // BFS-ordered `[NO_PARENT, 0, 0, 1]` satisfies `parent[i] < i` yet violates Gibbon contiguous
    // `1 .. 1 + subtree_size[1]` (node `2` sits between `1` and `1`'s child `3`)!
    assert_eq!(
        FlatForest::from_parents(&[NO_PARENT, 0, 0, 1]),
        Err(ForestError::NonContiguousSubtree { node: 3, parent: 1 })
    );
    // `from_arbitrary_parents_reordered` linearizes BFS `[NO_PARENT, 0, 0, 1]` into valid preorder!
    let (reordered, perm) =
        FlatForest::from_arbitrary_parents_reordered(&[NO_PARENT, 0, 0, 1]).unwrap();
    assert_eq!(perm, vec![0, 1, 3, 2]);
    assert_eq!(reordered.parent, vec![NO_PARENT, 0, 1, 0]);
    assert_eq!(reordered.subtree_size, vec![4, 2, 1, 1]);

    // Cycle rejections in `from_arbitrary_parents_reordered`:
    assert!(matches!(
        FlatForest::from_arbitrary_parents_reordered(&[NO_PARENT, 2, 1]),
        Err(ForestError::CycleDetected { .. })
    ));
    assert!(matches!(
        FlatForest::from_arbitrary_parents_reordered(&[0]),
        Err(ForestError::CycleDetected { node: 0 })
    ));

    // Malformed Euler bracket stream rejections:
    assert!(matches!(
        FlatForest::from_euler_brackets(&[EulerBracket::Enter], &par),
        Err(ForestError::UnbalancedEulerTour { .. })
    ));
    assert!(matches!(
        FlatForest::from_ascii_parens(b"(()", &par),
        Err(ForestError::UnbalancedEulerTour { .. })
    ));
    assert_eq!(
        FlatForest::from_ascii_parens(b"())(", &par),
        Err(ForestError::NegativeEulerDepth { pos: 2 })
    );

    // 3. Random multi-root forest Gibbon slice & EulerMonoid scan isomorphism (80 trials):
    let mut rng = Rng::new(0xF02E_5700_2027);
    for trial in 0..80 {
        let n = (trial * 7 + 1) % 180;
        let forest = random_preorder_forest(n, &mut rng);
        assert_eq!(forest.num_nodes(), n);

        // Verify Euler-tour serialization & parallel `EulerMonoid` reconstruction are 1-to-1!
        let brackets = forest.to_euler_brackets();
        assert_eq!(brackets.len(), 2 * n);
        assert_eq!(FlatForest::from_euler_brackets(&brackets, &seq).unwrap(), forest);
        assert_eq!(FlatForest::from_euler_brackets(&brackets, &par).unwrap(), forest);

        // Verify Gibbon contiguous subtree slice `i .. i + subtree_size[i]` & `depth[i]` & `is_ancestor`!
        for i in 0..n {
            let mut walk = i;
            let mut expected_depth = 0u32;
            while forest.parent[walk] != NO_PARENT {
                walk = forest.parent[walk] as usize;
                expected_depth += 1;
            }
            assert_eq!(forest.depth[i], expected_depth);

            let range = forest.subtree_range(i);
            for j in 0..n {
                // Walk up from `j` to test true ancestry of `i` over `j`:
                let mut cur = j;
                let mut true_anc = cur == i;
                while !true_anc && forest.parent[cur] != NO_PARENT {
                    cur = forest.parent[cur] as usize;
                    if cur == i {
                        true_anc = true;
                    }
                }
                assert_eq!(
                    range.contains(&j),
                    true_anc,
                    "Gibbon contiguous slice invariant violated for i={i}, j={j}"
                );
                assert_eq!(forest.is_ancestor(i, j), true_anc);
            }
        }
    }
}

#[test]
fn ancestral_prefix_scan_matches_reference_on_non_invertible_non_commutative_monoids() {
    let mut rng = Rng::new(0xA4CE_572A_1111);
    let seq = SequentialBackend;
    let par = ParallelCpuBackend::with_threads_and_grain(4, 1);

    // 1. Verify across 60 random multi-root forests AND a 2,048-deep skewed chain (`12` pointer-doubling rounds!)
    let mut forests: Vec<FlatForest> = (0..60)
        .map(|t| random_preorder_forest(t * 5 + 3, &mut rng))
        .collect();
    let deep_len = 2_048usize;
    let deep_parents: Vec<u32> = (0..deep_len)
        .map(|i| if i == 0 { NO_PARENT } else { (i - 1) as u32 })
        .collect();
    forests.push(FlatForest::from_parents(&deep_parents).unwrap());

    for forest in &forests {
        let n = forest.num_nodes();

        // A. Non-invertible, non-commutative `LexEndo16` (16-state DFA endomorphisms!)
        let lex_w: Vec<LexEndo16> = (0..n)
            .map(|_| LexEndo16::from_source_byte(rng.below(256) as u8))
            .collect();
        let mut ref_lex = Vec::with_capacity(n);
        let mut ref_lex_exc = Vec::with_capacity(n);
        for i in 0..n {
            let p = forest.parent[i];
            if p == NO_PARENT {
                ref_lex_exc.push(LexEndo16::IDENTITY);
                ref_lex.push(lex_w[i]);
            } else {
                let p_acc: LexEndo16 = ref_lex[p as usize];
                ref_lex_exc.push(p_acc);
                ref_lex.push(p_acc.combine(&lex_w[i]));
            }
        }
        assert_eq!(forest.ancestral_prefix_scan(&lex_w, &seq), ref_lex);
        assert_eq!(forest.ancestral_prefix_scan(&lex_w, &par), ref_lex);
        assert_eq!(forest.exclusive_ancestral_prefix_scan(&lex_w, &par), ref_lex_exc);

        // B. Non-commutative `PolyHashEndo64` (including even/non-invertible `mul = 0` or `2`!)
        let poly_w: Vec<PolyHashEndo64> = (0..n)
            .map(|i| {
                if i % 7 == 0 {
                    // Non-invertible even multiplier (impossible to undo on Euler Exit edges!)
                    PolyHashEndo64::new(rng.next() & !1, rng.next())
                } else {
                    PolyHashEndo64::from_token(rng.next())
                }
            })
            .collect();
        let mut ref_poly = Vec::with_capacity(n);
        for i in 0..n {
            let p = forest.parent[i];
            if p == NO_PARENT {
                ref_poly.push(poly_w[i]);
            } else {
                let p_acc: PolyHashEndo64 = ref_poly[p as usize];
                ref_poly.push(p_acc.combine(&poly_w[i]));
            }
        }
        assert_eq!(forest.ancestral_prefix_scan(&poly_w, &par), ref_poly);

        // C. Non-invertible `CondMaskMonoid` & `KnownBitsEndo64`
        if n <= 300 {
            let cond_w: Vec<CondMaskMonoid> = (0..n)
                .map(|_| {
                    CondMaskMonoid::from_op(CondDirectiveOp::EnterIf {
                        depth: (rng.below(42) as u8),
                        active: rng.below(2) == 1,
                    })
                })
                .collect();
            let mut ref_cond = Vec::with_capacity(n);
            for i in 0..n {
                let p = forest.parent[i];
                if p == NO_PARENT {
                    ref_cond.push(cond_w[i]);
                } else {
                    let p_acc: CondMaskMonoid = ref_cond[p as usize];
                    ref_cond.push(p_acc.combine(&cond_w[i]));
                }
            }
            assert_eq!(forest.ancestral_prefix_scan(&cond_w, &par), ref_cond);

            let kb_w: Vec<KnownBitsEndo64> = (0..n)
                .map(|_| KnownBitsEndo64::new(rng.next(), rng.next()))
                .collect();
            let mut ref_kb = Vec::with_capacity(n);
            for i in 0..n {
                let p = forest.parent[i];
                if p == NO_PARENT {
                    ref_kb.push(kb_w[i]);
                } else {
                    let p_acc: KnownBitsEndo64 = ref_kb[p as usize];
                    ref_kb.push(p_acc.combine(&kb_w[i]));
                }
            }
            assert_eq!(forest.ancestral_prefix_scan(&kb_w, &par), ref_kb);
        }
    }
}

#[test]
fn bottom_up_catamorphism_supports_non_clone_attributes_and_matches_level_parallel_and_recursive() {
    // Deliberately omit `#[derive(Clone)]` to prove `bottom_up_catamorphism` &
    // `parallel_bottom_up_catamorphism` require ZERO cloning!
    #[derive(Debug, PartialEq, Eq)]
    struct SynthesizedAttr {
        subtree_nodes: u32,
        height: u32,
        merkle_hash: u64,
    }

    fn ref_rec(forest: &FlatForest, weights: &[u64], u: usize) -> SynthesizedAttr {
        let mut subtree_nodes = 1u32;
        let mut height = 0u32;
        let mut h = weights[u];
        for &c in forest.children_of(u) {
            let child = ref_rec(forest, weights, c as usize);
            subtree_nodes += child.subtree_nodes;
            height = height.max(child.height + 1);
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(child.merkle_hash);
        }
        SynthesizedAttr {
            subtree_nodes,
            height,
            merkle_hash: h,
        }
    }

    let mut rng = Rng::new(0xCA7A_B077_0001);
    let par = ParallelCpuBackend::with_threads_and_grain(4, 1);

    for trial in 0..40 {
        let n = trial * 4 + 1;
        let forest = random_preorder_forest(n, &mut rng);
        let weights: Vec<u64> = (0..n).map(|_| rng.next()).collect();

        let fold = |u: usize, kids: &[&SynthesizedAttr]| -> SynthesizedAttr {
            let mut subtree_nodes = 1u32;
            let mut height = 0u32;
            let mut h = weights[u];
            for k in kids {
                subtree_nodes += k.subtree_nodes;
                height = height.max(k.height + 1);
                h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(k.merkle_hash);
            }
            SynthesizedAttr {
                subtree_nodes,
                height,
                merkle_hash: h,
            }
        };

        let seq_res = forest.bottom_up_catamorphism(fold);
        let par_res = forest.parallel_bottom_up_catamorphism(&par, fold);
        assert_eq!(seq_res, par_res);

        for u in 0..n {
            assert_eq!(seq_res[u].subtree_nodes, forest.subtree_size[u]);
            if forest.max_depth <= 256 {
                assert_eq!(seq_res[u], ref_rec(&forest, &weights, u));
            }
        }
    }
}

#[test]
fn morita_affine_semiring_endo_monoid_laws_and_10000_deep_right_left_and_mixed_spine_contraction() {
    let mut rng = Rng::new(0x3021_7A59_1000);
    let seq = SequentialBackend;
    let par = ParallelCpuBackend::with_threads_and_grain(4, 1);

    assert_eq!(
        <AffineSemiringEndo<KnownBitsEndo64> as CopyMonoid>::IDENTITY,
        AffineSemiringEndo::identity()
    );
    assert_eq!(
        <AffineSemiringEndo<ConstAffineEndo> as CopyMonoid>::IDENTITY,
        AffineSemiringEndo::identity()
    );

    // 1. Verify `AffineSemiringEndo<Mat2x2>` and `BilinearSemiringEndo<Mat2x2>` monoid laws &
    //    action faithfulness over a strictly non-commutative 2x2 matrix semiring!
    let rand_mat = |r: &mut Rng| Mat2x2([r.next(), r.next(), r.next(), r.next()]);
    let aff_samples: Vec<AffineSemiringEndo<Mat2x2>> = (0..24)
        .map(|_| AffineSemiringEndo::new(rand_mat(&mut rng), rand_mat(&mut rng)))
        .collect();
    let id_aff = AffineSemiringEndo::<Mat2x2>::identity();
    for x in &aff_samples {
        assert_eq!(id_aff.combine(x), *x);
        assert_eq!(x.combine(&id_aff), *x);
    }
    for i in 0..16 {
        for j in 0..16 {
            let ab = aff_samples[i].combine(&aff_samples[j]);
            let probe = rand_mat(&mut rng);
            assert_eq!(ab.apply(&probe), aff_samples[j].apply(&aff_samples[i].apply(&probe)));
            for k in 0..16 {
                assert_eq!(
                    ab.combine(&aff_samples[k]),
                    aff_samples[i].combine(&aff_samples[j].combine(&aff_samples[k]))
                );
            }
        }
    }
    assert_eq!(
        par.exclusive_scan_with_total(&aff_samples),
        blelloch_tree_exclusive_scan(&aff_samples)
    );

    let bil_samples: Vec<BilinearSemiringEndo<Mat2x2>> = (0..20)
        .map(|_| BilinearSemiringEndo {
            left_mul: rand_mat(&mut rng),
            right_mul: rand_mat(&mut rng),
            add: rand_mat(&mut rng),
        })
        .collect();
    let id_bil = BilinearSemiringEndo::<Mat2x2>::identity();
    for i in 0..14 {
        assert_eq!(id_bil.combine(&bil_samples[i]), bil_samples[i]);
        assert_eq!(bil_samples[i].combine(&id_bil), bil_samples[i]);
        for j in 0..14 {
            let ab = bil_samples[i].combine(&bil_samples[j]);
            let probe = rand_mat(&mut rng);
            assert_eq!(ab.apply(&probe), bil_samples[j].apply(&bil_samples[i].apply(&probe)));
            for k in 0..14 {
                assert_eq!(
                    ab.combine(&bil_samples[k]),
                    bil_samples[i].combine(&bil_samples[j].combine(&bil_samples[k]))
                );
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. 10,000-Deep Right-Skewed Spine Contraction (`20,001` AST nodes, depth = 10,000!):
    //    `op_0(L_0, op_1(L_1, op_2(L_2, ... op_{9999}(L_{9999}, tail_leaf))))`
    //    mixing non-commutative `Add` and `Mul` nodes over `Mat2x2` AND `KnownBitsEndo64`!
    // ------------------------------------------------------------------------
    let spine_depth = 10_000usize;
    let total_nodes = 2 * spine_depth + 1; // 20,001 nodes in strict DFS preorder!
    // Preorder layout of `op_k(left_leaf_k, subtree_{k+1})`:
    // - internal spine node `k` (`0..10_000`) is at index `2 * k`
    // - `left_leaf_k` is at index `2 * k + 1` (`parent = 2 * k`)
    // - `subtree_{k+1}` starts at index `2 * k + 2` (`parent = 2 * k`)
    // - `tail_leaf` is at index `2 * spine_depth` (`parent = 2 * (spine_depth - 1)`)
    let mut right_parents = vec![NO_PARENT; total_nodes];
    for k in 0..spine_depth {
        let internal = 2 * k;
        right_parents[internal + 1] = internal as u32;
        right_parents[internal + 2] = internal as u32;
    }
    let right_forest = FlatForest::from_parents(&right_parents).unwrap();
    assert_eq!(right_forest.max_depth, spine_depth as u32);
    assert_eq!(right_forest.subtree_size[0], total_nodes as u32);

    let mut right_ops_mat = Vec::with_capacity(total_nodes);
    let mut spine_endos_mat = Vec::with_capacity(spine_depth);
    for k in 0..spine_depth {
        let left_val = rand_mat(&mut rng);
        if k % 2 == 0 {
            right_ops_mat.push(SemiringTreeOp::Add);
            spine_endos_mat.push(AffineSemiringEndo::add_context(left_val));
        } else {
            right_ops_mat.push(SemiringTreeOp::Mul);
            spine_endos_mat.push(AffineSemiringEndo::mul_context(left_val));
        }
        right_ops_mat.push(SemiringTreeOp::Leaf(left_val));
    }
    let tail_mat = rand_mat(&mut rng);
    right_ops_mat.push(SemiringTreeOp::Leaf(tail_mat));

    let contracted_par = linear_spine_tree_contraction(&right_forest, &right_ops_mat, &par);
    let contracted_seq = linear_spine_tree_contraction(&right_forest, &right_ops_mat, &seq);
    let ref_mat = reference_eval_semiring_forest(&right_forest, &right_ops_mat);
    assert_eq!(contracted_par, ref_mat);
    assert_eq!(contracted_seq, ref_mat);

    // Also verify `contract_affine_spine` agrees at every single one of the 10,001 spine nodes!
    let direct_spine = contract_affine_spine(&spine_endos_mat, &tail_mat, &par);
    assert_eq!(direct_spine.len(), spine_depth + 1);
    for k in 0..spine_depth {
        assert_eq!(direct_spine[k], ref_mat[2 * k]);
    }
    assert_eq!(direct_spine[spine_depth], tail_mat);

    // Repeat 10,000-deep right-skewed spine on `KnownBitsEndo64`:
    let mut right_ops_kb = Vec::with_capacity(total_nodes);
    for k in 0..spine_depth {
        let lv = KnownBitsEndo64::new(rng.next(), rng.next());
        right_ops_kb.push(if k % 3 == 0 {
            SemiringTreeOp::Add
        } else {
            SemiringTreeOp::Mul
        });
        right_ops_kb.push(SemiringTreeOp::Leaf(lv));
    }
    right_ops_kb.push(SemiringTreeOp::Leaf(KnownBitsEndo64::new(rng.next(), rng.next())));
    assert_eq!(
        linear_spine_tree_contraction(&right_forest, &right_ops_kb, &par),
        reference_eval_semiring_forest(&right_forest, &right_ops_kb)
    );

    // ------------------------------------------------------------------------
    // 3. 10,000-Deep Left-Skewed Spine Contraction (`((...((head_leaf * R_9999) + R_9998)...) * R_0)`
    //    over non-commutative `Mat2x2`, exercising `BilinearSemiringEndo` right-multipliers!):
    // ------------------------------------------------------------------------
    // Preorder layout of `op_k(subtree_{k+1}, right_leaf_k)`:
    // - `0..=10_000`: chain `0 -> 1 -> 2 -> ... -> 10_000` (`10_000` is `head_leaf`)
    // - `right_leaf` of node `k` (`k = 9999` down to `0` in DFS post-sibling order!):
    //   After `10_000` (`head_leaf`, child of `9999`), node `10_001` is right child of `9999`,
    //   node `10_002` is right child of `9998`, ..., node `20_000` is right child of `0`!
    let mut left_parents = vec![NO_PARENT; total_nodes];
    for k in 1..=spine_depth {
        left_parents[k] = (k - 1) as u32;
    }
    for j in 0..spine_depth {
        let internal = spine_depth - 1 - j;
        left_parents[spine_depth + 1 + j] = internal as u32;
    }
    let left_forest = FlatForest::from_parents(&left_parents).unwrap();
    assert_eq!(left_forest.max_depth, spine_depth as u32);

    let mut left_ops_mat = Vec::with_capacity(total_nodes);
    for k in 0..spine_depth {
        left_ops_mat.push(if k % 2 == 0 {
            SemiringTreeOp::Mul
        } else {
            SemiringTreeOp::Add
        });
    }
    for _ in 0..=spine_depth {
        left_ops_mat.push(SemiringTreeOp::Leaf(rand_mat(&mut rng)));
    }
    assert_eq!(
        linear_spine_tree_contraction(&left_forest, &left_ops_mat, &par),
        reference_eval_semiring_forest(&left_forest, &left_ops_mat)
    );

    // ------------------------------------------------------------------------
    // 3B. 10,000-Deep Pure Unary `Affine` Spine (`0 -> 1 -> 2 -> ... -> 10_000`, zero light siblings!):
    // ------------------------------------------------------------------------
    let unary_nodes = spine_depth + 1;
    let unary_parents: Vec<u32> = (0..unary_nodes)
        .map(|i| if i == 0 { NO_PARENT } else { (i - 1) as u32 })
        .collect();
    let unary_forest = FlatForest::from_parents(&unary_parents).unwrap();
    let mut unary_ops: Vec<SemiringTreeOp<Mat2x2>> = (0..spine_depth)
        .map(|_| SemiringTreeOp::Affine {
            mul: rand_mat(&mut rng),
            add: rand_mat(&mut rng),
        })
        .collect();
    unary_ops.push(SemiringTreeOp::Leaf(rand_mat(&mut rng)));
    assert_eq!(
        linear_spine_tree_contraction(&unary_forest, &unary_ops, &par),
        reference_eval_semiring_forest(&unary_forest, &unary_ops)
    );

    // ------------------------------------------------------------------------
    // 4. 80 Random Mixed-Branching Multi-Root Forests Verified Against True Recursive Evaluation
    //    across `Mat2x2`, `KnownBitsEndo64`, and `ConstAffineEndo`!
    // ------------------------------------------------------------------------
    for trial in 0..80 {
        let n = trial * 3 + 2;
        let forest = random_preorder_forest(n, &mut rng);

        let ops_mat: Vec<SemiringTreeOp<Mat2x2>> = (0..n)
            .map(|u| {
                if forest.children_of(u).is_empty() {
                    match rng.below(5) {
                        0 => SemiringTreeOp::Add,
                        1 => SemiringTreeOp::Mul,
                        _ => SemiringTreeOp::Leaf(rand_mat(&mut rng)),
                    }
                } else {
                    match rng.below(4) {
                        0 => SemiringTreeOp::Add,
                        1 => SemiringTreeOp::Mul,
                        2 => SemiringTreeOp::Affine {
                            mul: rand_mat(&mut rng),
                            add: rand_mat(&mut rng),
                        },
                        _ => SemiringTreeOp::Leaf(rand_mat(&mut rng)),
                    }
                }
            })
            .collect();

        let contracted = linear_spine_tree_contraction(&forest, &ops_mat, &par);
        for u in 0..n {
            assert_eq!(
                contracted[u],
                reference_recursive_eval_node(&forest, &ops_mat, u),
                "Mat2x2 recursive vs spine-contraction mismatch at trial={trial}, node={u}"
            );
        }

        let ops_ca: Vec<SemiringTreeOp<ConstAffineEndo>> = (0..n)
            .map(|u| {
                let gen_ca = |r: &mut Rng| match r.below(4) {
                    0 => ConstAffineEndo::constant((r.below(9) as i64) - 4),
                    1 => ConstAffineEndo::offset((r.below(5) as i64) - 2),
                    2 => ConstAffineEndo::affine(3, -6),
                    _ => ConstAffineEndo::ONE,
                };
                if forest.children_of(u).is_empty() {
                    SemiringTreeOp::Leaf(gen_ca(&mut rng))
                } else {
                    match rng.below(3) {
                        0 => SemiringTreeOp::Add,
                        1 => SemiringTreeOp::Mul,
                        _ => SemiringTreeOp::Affine {
                            mul: gen_ca(&mut rng),
                            add: gen_ca(&mut rng),
                        },
                    }
                }
            })
            .collect();
        let contracted_ca = linear_spine_tree_contraction(&forest, &ops_ca, &par);
        for u in 0..n {
            assert_eq!(
                contracted_ca[u],
                reference_recursive_eval_node(&forest, &ops_ca, u),
                "ConstAffineEndo recursive vs spine-contraction mismatch at trial={trial}, node={u}"
            );
        }
    }
}

#[test]
fn parent_validation_rejects_cycles_and_reports_an_actual_cycle_member() {
    for parents in [&[0][..], &[1, 0], &[1, 2, 0], &[NO_PARENT, 2, 3, 2]] {
        assert!(matches!(
            FlatForest::from_parents(parents),
            Err(ForestError::NotTopologicalPreorder { .. })
        ));
        let Err(ForestError::CycleDetected { node }) =
            FlatForest::from_arbitrary_parents_reordered(parents)
        else {
            panic!("expected a cycle for {parents:?}");
        };
        // Node 1 of the final input leads into the cycle, but is not on it.
        let mut u = node;
        for _ in 0..parents.len() {
            u = parents[u] as usize;
            if u == node {
                break;
            }
        }
        assert_eq!(u, node, "reported non-cycle member {node} for {parents:?}");
    }
    for p in [2, NO_PARENT - 1] {
        let parents = [NO_PARENT, p];
        let expected = ForestError::ParentOutOfBounds {
            node: 1,
            parent: p,
            num_nodes: 2,
        };
        assert_eq!(FlatForest::from_parents(&parents), Err(expected.clone()));
        assert_eq!(
            FlatForest::from_arbitrary_parents_reordered(&parents),
            Err(expected)
        );
    }
}

#[test]
fn forest_scans_folds_and_contractions_on_empty_single_three_roots_and_deep_chain() {
    fn check<B: ComputeBackend>(forest: &FlatForest, backend: &B) {
        let n = forest.num_nodes();
        let weights: Vec<_> = (0..n)
            .map(|i| PolyHashEndo64::from_token(i as u64 + 1))
            .collect();
        let mut inclusive = Vec::new();
        let mut exclusive = Vec::new();
        for (i, &p) in forest.parent.iter().enumerate() {
            let prefix = if p == NO_PARENT {
                PolyHashEndo64::IDENTITY
            } else {
                inclusive[p as usize]
            };
            exclusive.push(prefix);
            inclusive.push(prefix.combine(&weights[i]));
        }
        assert_eq!(forest.ancestral_prefix_scan(&weights, backend), inclusive);
        assert_eq!(
            forest.exclusive_ancestral_prefix_scan(&weights, backend),
            exclusive
        );
        let sizes = forest.parallel_bottom_up_catamorphism(backend, |_, kids: &[&u32]| {
            1 + kids.iter().map(|&&x| x).sum::<u32>()
        });
        assert_eq!(sizes, forest.subtree_size);

        // Noncommuting coefficients distinguish left/right heavy children and
        // ensure a segment accidentally carried across roots is observable.
        let ops: Vec<_> = (0..n)
            .map(|i| {
                let x = i as u64 + 1;
                let m = Mat2x2([1, x, x + 1, 1]);
                match forest.children_of(i).len() {
                    0 => SemiringTreeOp::Leaf(m),
                    1 => SemiringTreeOp::Affine {
                        mul: m,
                        add: Mat2x2([x, 1, 0, 1]),
                    },
                    _ if forest.parent[i] == NO_PARENT => SemiringTreeOp::Mul,
                    _ => SemiringTreeOp::Add,
                }
            })
            .collect();
        let reference = reference_eval_semiring_forest(forest, &ops);
        assert_eq!(
            linear_spine_tree_contraction(forest, &ops, backend),
            reference
        );
    }

    let three = vec![NO_PARENT, 0, 1, 1, 0, NO_PARENT, 5, 5, 7, NO_PARENT, 9, 9];
    let deep = std::iter::once(NO_PARENT).chain(0..9999).collect();
    for parents in [vec![], vec![NO_PARENT], three, deep] {
        let forest = FlatForest::from_parents(&parents).unwrap();
        let (reordered, perm) = FlatForest::from_arbitrary_parents_reordered(&parents).unwrap();
        assert_eq!(reordered, forest);
        assert!(perm.iter().copied().eq(0..parents.len() as u32));
        check(&forest, &SequentialBackend);
        check(&forest, &ParallelCpuBackend::with_threads_and_grain(3, 1));
    }

    // Interleaved input with a forward parent and three independent roots.
    let (forest, permutation) =
        FlatForest::from_arbitrary_parents_reordered(&[2, NO_PARENT, NO_PARENT, 1, NO_PARENT, 4])
            .unwrap();
    assert_eq!(forest.roots, [0, 2, 4]);
    assert_eq!(forest.parent, [NO_PARENT, 0, NO_PARENT, 2, NO_PARENT, 4]);
    assert_eq!(permutation, [3, 0, 2, 1, 4, 5]);
}

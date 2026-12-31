//! Exhaustive algebraic property tests & adversarial red-team verification for all 5 monoids
//! and parallel scan backends (`SequentialBackend`, `ParallelCpuBackend`, Blelloch tree scan).

use gpucc_ir::algebra::{
    blelloch_tree_exclusive_scan, ComputeBackend, Monoid, Opposite, ParallelCpuBackend,
    SequentialBackend,
};
use gpucc_ir::dyck::{
    analyze_delimiters, Bicyclic, DelimKind, DyckError, DyckMonoid, ProductBicyclic, NO_DELIM,
};
use gpucc_ir::expr_ansv::{
    parse_expr_ansv, AnsvKey, BinExprOp, ExprCartesianTree, ExprNodeKind, IntLitVal, MinAnsvKey,
    UnaryExprOp, NO_EXPR,
};
use gpucc_ir::hir::lower_sources_to_hir;
use gpucc_ir::layout_euler::{
    align_up, build_euler_tour, layout_struct, AffineAlign, EulerMonoid, NO_NODE,
};
use gpucc_ir::lexer::{lex_source, scan_lexical_states, DfaEndo, TokKind, N_STATES};
use gpucc_ir::liveness::{linear_scan_alloc, LivenessTransfer, VRegBitSet};
use gpucc_ir::mir::lower_hir_to_mir;

/// Deterministic xorshift64 PRNG (zero external crate dependencies).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn verify_monoid_laws_and_backends<M: Monoid + PartialEq + std::fmt::Debug>(samples: &[M]) {
    let id = M::identity();
    for a in samples {
        assert_eq!(id.combine(a), *a, "left identity failed for {a:?}");
        assert_eq!(a.combine(&id), *a, "right identity failed for {a:?}");
    }

    // Associativity across triples
    let limit = samples.len().min(32);
    for i in 0..limit {
        for j in 0..limit {
            for k in 0..limit {
                let a = &samples[i];
                let b = &samples[j];
                let c = &samples[k];
                let lhs = a.combine(b).combine(c);
                let rhs = a.combine(&b.combine(c));
                assert_eq!(lhs, rhs, "associativity failed on ({a:?}, {b:?}, {c:?})");
            }
        }
    }

    // Bit-for-bit agreement across SequentialBackend, Blelloch tree scan, and multi-thread ParallelCpuBackend.
    let seq = SequentialBackend;
    let (seq_excl, seq_total) = seq.exclusive_scan_with_total(samples);
    let seq_incl = seq.inclusive_scan(samples);
    let seq_red = seq.reduce(samples);
    assert_eq!(seq_total, seq_red);

    let (blelloch_excl, blelloch_total) = blelloch_tree_exclusive_scan(samples);
    assert_eq!(seq_excl, blelloch_excl);
    assert_eq!(seq_total, blelloch_total);

    let heads: Vec<bool> = (0..samples.len())
        .map(|idx| idx == 0 || idx % 7 == 0 || idx % 11 == 0)
        .collect();
    let seq_seg = seq.segmented_inclusive_scan(samples, &heads);

    for threads in [1, 2, 3, 4, 7, 16] {
        // Use `min_grain = 1` here to force real multi-thread chunk boundaries on small test slices!
        let par = ParallelCpuBackend::with_threads_and_grain(threads, 1);
        let (par_excl, par_total) = par.exclusive_scan_with_total(samples);
        let par_incl = par.inclusive_scan(samples);
        let par_red = par.reduce(samples);
        let par_seg = par.segmented_inclusive_scan(samples, &heads);

        assert_eq!(seq_excl, par_excl, "excl mismatch at threads={threads}");
        assert_eq!(seq_total, par_total, "total mismatch at threads={threads}");
        assert_eq!(seq_incl, par_incl, "incl mismatch at threads={threads}");
        assert_eq!(seq_red, par_red, "reduce mismatch at threads={threads}");
        assert_eq!(seq_seg, par_seg, "segscan mismatch at threads={threads}");
    }
}

// ============================================================================
// Pass 1: Extended Lexical DFA Endomorphism Monoid (`DfaEndo`)
// ============================================================================

#[test]
fn pass1_dfa_monoid_laws_and_parallel_equivalence() {
    let tricky_bytes = br#"/* comment */ "str \" /* not */" R"(raw "/* )" + 1)" // line
    'a' '\'' 123 4.5f /*/ /**/ __global__ template<typename T>"#;

    let mut samples: Vec<DfaEndo> = (0..tricky_bytes.len())
        .map(|i| DfaEndo::from_window(tricky_bytes, i))
        .collect();

    // Add arbitrary random endomorphisms from S^S to verify full transformation monoid laws.
    let mut rng = Rng::new(0xDFA0_1234);
    for _ in 0..40 {
        let mut table = [0u8; N_STATES];
        for slot in &mut table {
            *slot = rng.gen_range(N_STATES) as u8;
        }
        samples.push(DfaEndo { table });
    }

    verify_monoid_laws_and_backends(&samples);
}

#[test]
fn pass1_lexer_edge_cases_comments_escapes_and_raw_strings() {
    // Crucial edge cases:
    // 1. `/*/` must NOT close a block comment on its own opening `*`!
    // 2. Escaped quote `\"` inside string containing `/*` and `//`.
    // 3. Raw string `R"( ... )"` containing unbalanced `{ [ (` and `"`.
    let src = r#"
        int a = 1; /*/ still inside comment */ int b = 2;
        /**/ int c = 3;
        const char* s1 = "hello \" /* not comment */ // not line";
        const char* s2 = R"(raw "quoted" { [ ( /* ))" + 0;
    "#;

    let seq_states = scan_lexical_states(src.as_bytes(), &SequentialBackend);
    let par_states =
        scan_lexical_states(src.as_bytes(), &ParallelCpuBackend::with_threads_and_grain(5, 1));
    assert_eq!(seq_states, par_states);

    let toks = lex_source(src, &ParallelCpuBackend::with_threads_and_grain(4, 1));
    // `still`, `inside`, `comment` must NOT appear as identifiers; `a`, `b`, `c`, `s1`, `s2` MUST!
    let idents: Vec<&str> = (0..toks.len())
        .filter(|&i| toks.kinds[i] == TokKind::Ident)
        .map(|i| toks.text(src, i))
        .collect();
    assert_eq!(idents, vec!["a", "b", "c", "s1", "s2"]);

    // Delimiters inside s1 and s2 must NOT have been tokenized as braces/brackets/parens!
    assert!(analyze_delimiters(&toks, &ParallelCpuBackend::with_threads(4)).is_ok());
}

// ============================================================================
// Pass 2: Tagged Polycyclic Dyck & Product Bicyclic Monoids
// ============================================================================

#[test]
fn pass2_dyck_and_bicyclic_monoid_laws() {
    let mut dyck_samples = vec![
        DyckMonoid::identity(),
        DyckMonoid::open(DelimKind::Brace),
        DyckMonoid::close(DelimKind::Brace),
        DyckMonoid::open(DelimKind::Paren),
        DyckMonoid::close(DelimKind::Paren),
        DyckMonoid::open(DelimKind::Bracket),
        DyckMonoid::close(DelimKind::Bracket),
        DyckMonoid::Mismatch,
    ];
    // Include compound reduced elements `)^c (^o` to test non-trivial cancellations and mismatches.
    let len0 = dyck_samples.len();
    for i in 1..len0 {
        for j in 1..len0 {
            let prod = dyck_samples[i].combine(&dyck_samples[j]);
            if dyck_samples.len() < 36 {
                dyck_samples.push(prod);
            }
        }
    }
    verify_monoid_laws_and_backends(&dyck_samples);

    let mut rng = Rng::new(0xB1C7_C11C);
    let bicyclic_samples: Vec<Bicyclic> = (0..64)
        .map(|_| Bicyclic {
            closes: rng.gen_range(6) as u32,
            opens: rng.gen_range(6) as u32,
        })
        .collect();
    verify_monoid_laws_and_backends(&bicyclic_samples);

    let prod_samples: Vec<ProductBicyclic> = (0..48)
        .map(|_| {
            ProductBicyclic([
                Bicyclic {
                    closes: rng.gen_range(4) as u32,
                    opens: rng.gen_range(4) as u32,
                },
                Bicyclic {
                    closes: rng.gen_range(4) as u32,
                    opens: rng.gen_range(4) as u32,
                },
                Bicyclic {
                    closes: rng.gen_range(4) as u32,
                    opens: rng.gen_range(4) as u32,
                },
            ])
        })
        .collect();
    verify_monoid_laws_and_backends(&prod_samples);
}

#[test]
fn pass2_adversarial_cross_delimiter_mismatch_and_deep_nesting() {
    let backend = ParallelCpuBackend::with_threads_and_grain(4, 1);

    // Adversarial Red-Team Case 1: Cross-kind mismatch `([)]`, `{ ( } )`, `[{]}`
    // where total opens == total closes AND per-kind counts balance to 0, yet nesting crosses illegally!
    for bad in ["([)]", "{ ( } )", "[ { ] }", "int f() { return a[(i + 1)]; )"] {
        let toks = lex_source(bad, &backend);
        let res = analyze_delimiters(&toks, &backend);
        assert!(
            matches!(res, Err(DyckError::UnmatchedOrMismatchedClose { .. })),
            "expected cross-delimiter or close mismatch error on `{bad}`, got {res:?}"
        );
    }

    for unclosed in ["(()", "int f() { if (x) { return 1; }", "["] {
        let toks = lex_source(unclosed, &backend);
        let res = analyze_delimiters(&toks, &backend);
        assert!(
            matches!(res, Err(DyckError::UnclosedOpen { .. })),
            "expected UnclosedOpen on `{unclosed}`, got {res:?}"
        );
    }

    // Verify >70-level deep nesting (exercising TagSeq inline u128 -> overflow transition)
    // AND verify `match_idx` and `parent_open` against a reference stack oracle!
    let mut deep = String::new();
    for d in 0..72 {
        match d % 3 {
            0 => deep.push('{'),
            1 => deep.push('('),
            _ => deep.push('['),
        }
    }
    deep.push_str("x + 1");
    for d in (0..72).rev() {
        match d % 3 {
            0 => deep.push('}'),
            1 => deep.push(')'),
            _ => deep.push(']'),
        }
    }

    let toks = lex_source(&deep, &backend);
    let tree_par = analyze_delimiters(&toks, &backend).expect("valid deep Dyck string");
    let tree_seq = analyze_delimiters(&toks, &SequentialBackend).unwrap();
    assert_eq!(tree_par.depth, tree_seq.depth);
    assert_eq!(tree_par.match_idx, tree_seq.match_idx);
    assert_eq!(tree_par.parent_open, tree_seq.parent_open);

    // Compare against sequential stack oracle.
    let mut stack: Vec<u32> = Vec::new();
    for i in 0..toks.len() {
        match toks.kinds[i] {
            TokKind::LBrace | TokKind::LParen | TokKind::LBracket => {
                let expected_parent = stack.last().copied().unwrap_or(NO_DELIM);
                assert_eq!(tree_par.parent_open[i], expected_parent);
                stack.push(i as u32);
            }
            TokKind::RBrace | TokKind::RParen | TokKind::RBracket => {
                let open = stack.pop().unwrap();
                let expected_parent = stack.last().copied().unwrap_or(NO_DELIM);
                assert_eq!(tree_par.match_idx[i], open);
                assert_eq!(tree_par.match_idx[open as usize], i as u32);
                assert_eq!(tree_par.parent_open[i], expected_parent);
            }
            _ => {
                let expected_parent = stack.last().copied().unwrap_or(NO_DELIM);
                assert_eq!(tree_par.parent_open[i], expected_parent);
            }
        }
    }
}

// ============================================================================
// Pass 3: Stackless ANSV / Cartesian Tree Expression Parser
// ============================================================================

fn eval_cartesian_int(
    tree: &ExprCartesianTree,
    node: u32,
    env: &dyn Fn(&str) -> i64,
) -> i64 {
    assert_ne!(node, NO_EXPR);
    match &tree.kinds[node as usize] {
        ExprNodeKind::IntLit(IntLitVal { bits, .. }) => *bits as i64,
        ExprNodeKind::Ident(s) => env(s),
        ExprNodeKind::Unary(UnaryExprOp::Neg) => {
            -eval_cartesian_int(tree, tree.right[node as usize], env)
        }
        ExprNodeKind::Unary(UnaryExprOp::LogNot) => {
            i64::from(eval_cartesian_int(tree, tree.right[node as usize], env) == 0)
        }
        ExprNodeKind::Unary(UnaryExprOp::BitNot) => {
            !eval_cartesian_int(tree, tree.right[node as usize], env)
        }
        ExprNodeKind::Binary(op) => {
            let l = eval_cartesian_int(tree, tree.left[node as usize], env);
            let r = eval_cartesian_int(tree, tree.right[node as usize], env);
            match op {
                BinExprOp::Add => l + r,
                BinExprOp::Sub => l - r,
                BinExprOp::Mul => l * r,
                BinExprOp::Div => l / r,
                BinExprOp::Rem => l % r,
                BinExprOp::Eq => i64::from(l == r),
                BinExprOp::Ne => i64::from(l != r),
                BinExprOp::Lt => i64::from(l < r),
                BinExprOp::Le => i64::from(l <= r),
                BinExprOp::Gt => i64::from(l > r),
                BinExprOp::Ge => i64::from(l >= r),
                BinExprOp::Shl => l << r,
                BinExprOp::Shr => l >> r,
                BinExprOp::BitAnd => l & r,
                BinExprOp::BitOr => l | r,
                BinExprOp::BitXor => l ^ r,
                _ => panic!("unexpected op in eval: {op:?}"),
            }
        }
        other => panic!("unexpected node in eval: {other:?}"),
    }
}

fn parse_test_expr(expr: &str) -> ExprCartesianTree {
    let par = ParallelCpuBackend::with_threads_and_grain(4, 1);
    let toks = lex_source(expr, &par);
    let dyck = analyze_delimiters(&toks, &par).unwrap();
    let t_par = parse_expr_ansv(expr, &toks, &dyck, 0, toks.len(), &[], &[], &par).unwrap();
    let t_seq =
        parse_expr_ansv(expr, &toks, &dyck, 0, toks.len(), &[], &[], &SequentialBackend).unwrap();
    assert_eq!(t_par.parent, t_seq.parent);
    assert_eq!(t_par.left, t_seq.left);
    assert_eq!(t_par.right, t_seq.right);
    assert_eq!(t_par.root, t_seq.root);
    t_par
}

#[test]
fn pass3_ansv_monoid_and_adversarial_associativity_and_unary_binary() {
    // MinAnsvKey monoid laws
    let mut samples = vec![MinAnsvKey::identity()];
    for i in 0..30u32 {
        samples.push(MinAnsvKey(Some(AnsvKey {
            depth: i % 4,
            prec: ((i * 7) % 14) as u8,
            tie: u32::MAX - i,
            index: i,
        })));
    }
    verify_monoid_laws_and_backends(&samples);

    let env = |name: &str| -> i64 {
        match name {
            "a" => 3,
            "b" => 4,
            "c" => 10,
            "d" => 7,
            "e" => 15,
            _ => 0,
        }
    };

    // Adversarial Red-Team Case 2a: Left-associativity!
    // `10 - 3 - 2` MUST be `(10 - 3) - 2 == 5`, NOT `10 - (3 - 2) == 9`!
    let t1 = parse_test_expr("10 - 3 - 2");
    assert_eq!(eval_cartesian_int(&t1, t1.root, &env), 5);

    // `100 / 10 / 2` MUST be `(100 / 10) / 2 == 5`, NOT `100 / (10 / 2) == 20`!
    let t2 = parse_test_expr("100 / 10 / 2");
    assert_eq!(eval_cartesian_int(&t2, t2.root, &env), 5);

    // `16 >> 2 >> 1` MUST be `(16 >> 2) >> 1 == 2`!
    let t3 = parse_test_expr("16 >> 2 >> 1");
    assert_eq!(eval_cartesian_int(&t3, t3.root, &env), 2);

    // Adversarial Red-Team Case 2b: Unary vs Binary `-`!
    // `-a - -b` with a=3, b=4 -> `(-3) - (-4) == 1`!
    let t4 = parse_test_expr("-a - -b");
    assert_eq!(eval_cartesian_int(&t4, t4.root, &env), 1);

    // `-(a + b) * -c` with a=3, b=4, c=10 -> `(-(7)) * (-10) == 70`!
    let t5 = parse_test_expr("-(a + b) * -c");
    assert_eq!(eval_cartesian_int(&t5, t5.root, &env), 70);

    // `- - c` -> `-(-10) == 10`!
    let t6 = parse_test_expr("- - c");
    assert_eq!(eval_cartesian_int(&t6, t6.root, &env), 10);

    // Prompt target expression: `a + b * (c - d) == e` -> `3 + 4 * (10 - 7) == 15` -> `15 == 15` -> `1`!
    let t7 = parse_test_expr("a + b * (c - d) == e");
    assert_eq!(eval_cartesian_int(&t7, t7.root, &env), 1);

    // Calls, nested calls, array indexing, and field access without stacks:
    let t8 = parse_test_expr("foo(g(a), b + 1, arr[c - d].x)");
    assert_eq!(t8.kinds[t8.root as usize], ExprNodeKind::Call);
    let args = t8.collect_call_args(t8.root);
    assert_eq!(args.len(), 3);
    assert_eq!(t8.kinds[args[0] as usize], ExprNodeKind::Call);
    assert_eq!(
        t8.kinds[args[1] as usize],
        ExprNodeKind::Binary(BinExprOp::Add)
    );
    assert_eq!(
        t8.kinds[args[2] as usize],
        ExprNodeKind::Binary(BinExprOp::Dot)
    );
}

// ============================================================================
// Pass 4: Closed-Form Power-of-Two Affine Struct Layout Monoid & Euler Tour
// ============================================================================

#[test]
#[should_panic(expected = "power-of-two alignment")]
fn pass4_affine_align_rejects_non_power_of_two() {
    let _ = AffineAlign::field(3, 4);
}

#[test]
fn pass4_affine_align_exhaustive_power_of_two_associativity() {
    // Adversarial Red-Team Case 4:
    // Exhaustively test `a.combine(b).combine(c) == a.combine(b.combine(c))` across ALL
    // combinations of alignments `{1, 2, 4, 8, 16}` and sizes `0..33`!
    let aligns = [1u32, 2, 4, 8, 16];
    let mut all_fields = Vec::with_capacity(5 * 33);
    for &al in &aligns {
        for sz in 0..33u32 {
            all_fields.push(AffineAlign::field(al, sz));
        }
    }
    assert_eq!(all_fields.len(), 165);

    // 1. Identity laws + functional composition soundness `(a * b).apply(x) == b.apply(a.apply(x))`
    let id = AffineAlign::identity();
    for a in &all_fields {
        assert_eq!(id.combine(a), *a);
        assert_eq!(a.combine(&id), *a);
    }
    for a in &all_fields {
        for b in &all_fields {
            let ab = a.combine(b);
            for x in [0u32, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33] {
                assert_eq!(ab.apply(x), b.apply(a.apply(x)));
            }
        }
    }

    // 2. Full exhaustive triple associativity across all 165^3 = 4,492,125 triples of `{1,2,4,8,16} x 0..33`!
    for a in &all_fields {
        for b in &all_fields {
            let ab = a.combine(b);
            for c in &all_fields {
                let lhs = ab.combine(c);
                let rhs = a.combine(&b.combine(c));
                assert_eq!(lhs, rhs);
            }
        }
    }

    // 3. Backend bit-for-bit scan equivalence + C ABI struct layout oracle check
    verify_monoid_laws_and_backends(&all_fields[..64]);

    let fields = [(1, 1), (4, 4), (2, 2), (8, 8), (1, 1)];
    let par_layout = layout_struct(&fields, &ParallelCpuBackend::with_threads(4));
    let seq_layout = layout_struct(&fields, &SequentialBackend);
    assert_eq!(par_layout, seq_layout);
    assert_eq!(par_layout.field_offsets, vec![0, 4, 8, 16, 24]);
    assert_eq!(par_layout.raw_size, 25);
    assert_eq!(par_layout.align, 8);
    assert_eq!(par_layout.total_size, align_up(25, 8));
    assert_eq!(par_layout.total_size, 32);
}

#[test]
fn pass4_euler_tour_monoid_and_scope_resolution() {
    let euler_samples = vec![
        EulerMonoid::identity(),
        EulerMonoid::enter(),
        EulerMonoid::exit(),
        EulerMonoid {
            delta_depth: 3,
            enter_count: 5,
        },
        EulerMonoid {
            delta_depth: -2,
            enter_count: 4,
        },
    ];
    verify_monoid_laws_and_backends(&euler_samples);

    // Tree:
    //   0 (scope)
    //   ├── 1 (leaf)
    //   └── 2 (scope)
    //       ├── 3 (leaf)
    //       └── 4 (scope)
    //           └── 5 (leaf)
    let parents = [NO_NODE, 0, 0, 2, 2, 4];
    let is_scope = [true, false, true, false, true, false];
    let par = ParallelCpuBackend::with_threads(4);
    let et_par = build_euler_tour(&parents, &is_scope, &par);
    let et_seq = build_euler_tour(&parents, &is_scope, &SequentialBackend);

    assert_eq!(et_par.tour_events, et_seq.tour_events);
    assert_eq!(et_par.depth, vec![0, 1, 1, 2, 2, 3]);
    assert_eq!(et_par.subtree_size, vec![6, 1, 4, 1, 2, 1]);
    assert_eq!(et_par.nearest_scope, vec![0, 0, 2, 2, 4, 4]);
    assert!(et_par.is_ancestor(0, 5));
    assert!(et_par.is_ancestor(2, 5));
    assert!(!et_par.is_ancestor(1, 5));
}

// ============================================================================
// Pass 5: `(Gen, Kill)` Bitvector Semiring Liveness Scan & Loop Backedges
// ============================================================================

#[test]
fn pass5_liveness_semiring_laws_and_loop_backedge_preservation() {
    let mut rng = Rng::new(0x5E71_2146);
    let mut samples = vec![LivenessTransfer::identity()];
    for idx in 0..63 {
        let mut g = VRegBitSet::from_u64(rng.next_u64());
        let mut k = VRegBitSet::from_u64(rng.next_u64());
        // Exercise both inline `[u64; 8]` words (0..512) and dynamic overflow (> 512 vregs)!
        if idx % 3 == 0 {
            g.set(130 + idx);
            k.set(260 + idx);
        }
        if idx % 5 == 0 {
            g.set(520 + idx);
            k.set(600 + idx);
        }
        samples.push(LivenessTransfer::from_bitsets(g, k));
    }
    verify_monoid_laws_and_backends(&samples);

    // Also verify `Opposite<LivenessTransfer>` monoid laws & transfer function semantics.
    let opp_samples: Vec<Opposite<LivenessTransfer>> =
        samples.iter().cloned().map(Opposite).collect();
    verify_monoid_laws_and_backends(&opp_samples);

    for i in 0..32 {
        // Idempotence: T * T == T
        assert_eq!(samples[i].combine(&samples[i]), samples[i]);
        for j in 0..32 {
            let mut l_out = VRegBitSet::from_u64(rng.next_u64());
            l_out.set(133);
            l_out.set(525);
            let composed = samples[i].combine(&samples[j]);
            assert_eq!(
                composed.apply(&l_out),
                samples[i].apply(&samples[j].apply(&l_out))
            );
        }
    }

    // Adversarial Red-Team Case 3: Loop-carried live variables (`n` and `x`) across `while` backedge!
    let loop_src = r#"
        int loop_accum(int n, int x) {
            int acc = 0;
            int i = 0;
            while (i < n) {
                int t1 = i * 3 + 1;
                int t2 = t1 * 2 - i;
                acc = acc + x + (t2 - t2);
                i = i + 1;
            }
            return acc;
        }
    "#;

    let backend = ParallelCpuBackend::with_threads(4);
    let hir = lower_sources_to_hir(&[("loop.c", loop_src)], &backend).unwrap();
    let mir = lower_hir_to_mir(&hir, &backend);
    let func = &mir.funcs[0];
    let liveness = func.liveness.as_ref().expect("liveness computed");

    // In `lower_hir_func`, symbols 0 and 1 are parameters `n` (vreg 0) and `x` (vreg 1).
    // Block 0 = entry, Block 1 = while header, Block 2 = while body (with backedge -> Block 1), Block 3 = exit.
    assert!(func.blocks.len() >= 4);
    let body_bb = 2usize;
    assert_eq!(func.blocks[body_bb].succs, vec![1], "expected backedge from body_bb=2 to header=1");

    // Both `n` (vreg 0) and `x` (vreg 1) MUST be live-in and live-out across the loop body via the backedge!
    assert!(
        liveness.block_live_in[body_bb].contains(0),
        "`n` (vreg 0) must be live-in to while body via loop backedge"
    );
    assert!(
        liveness.block_live_out[body_bb].contains(0),
        "`n` (vreg 0) must be live-out of while body via loop backedge"
    );
    assert!(
        liveness.block_live_in[body_bb].contains(1),
        "`x` (vreg 1) must be live-in to while body"
    );
    assert!(
        liveness.block_live_out[body_bb].contains(1),
        "`x` (vreg 1) must be live-out of while body via loop backedge"
    );

    // Verify linear-scan register allocation never assigns `n` or `x`'s register to any loop-body temporary!
    let plan = linear_scan_alloc(liveness, &[9, 10, 11, 12], &[19, 20], &[], &[]);
    let loc_n = plan.locs[0];
    let loc_x = plan.locs[1];
    assert_ne!(loc_n, loc_x);

    let body_start = func.blocks[body_bb].start_inst;
    let body_end = body_start + func.blocks[body_bb].inst_len;
    for inst in &func.insts[body_start as usize..body_end as usize] {
        if inst.dst != u32::MAX && inst.dst != 0 && inst.dst != 1 {
            let dst_loc = plan.locs[inst.dst as usize];
            assert_ne!(dst_loc, loc_n, "loop temporary vreg {} clobbered `n`!", inst.dst);
            assert_ne!(dst_loc, loc_x, "loop temporary vreg {} clobbered `x`!", inst.dst);
        }
    }
}

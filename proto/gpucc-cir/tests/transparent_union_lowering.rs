#![forbid(unsafe_code)]

use gpucc_cir::*;
use gpucc_cir::{CirExprKind as E, CirTypeTable as T, RecordMemberSpec as M};

const S: Span = Span::new(8, 42, 1);

fn var(a: &mut CirArena, ty: CirTypeId) -> ExprId {
    let v = a.fresh_temp_var("arg", ty, S);
    a.push_expr(CirExpr {
        kind: E::VarRef(v),
        ty,
        value_cat: ValueCat::LValue,
        span: S,
    })
}

fn call(a: &mut CirArena, callee: ExprId, args: &[ExprId]) -> ExprId {
    let args = a.push_expr_slice(args);
    a.push_expr(CirExpr {
        kind: E::Call { callee, args },
        ty: T::I32,
        value_cat: ValueCat::PRValue,
        span: S,
    })
}

#[test]
fn direct_and_checked_calls_choose_identical_members_and_keep_the_variadic_tail() {
    let mut t = T::default();
    let mut a = CirArena::new();
    let ip = t.intern_ptr(T::I32);
    let ci = t.intern_qualified(T::I32, TypeQuals::CONST);
    let cp = t.intern_ptr(ci);
    let fp = t.intern_ptr(T::F32);
    let vp = t.intern_ptr(T::VOID);
    let mut spec = RecordSpec::c_union(
        None,
        vec![
            M::field("n", T::I64),
            M::field("p", cp),
            M::field("f", fp),
            M::field("void", vp),
            M::field("real", T::F64),
        ],
    );
    spec.is_transparent_union = true;
    let (_, union) = t.register_record(spec).unwrap();
    let (sig, func_ty) = t.intern_func(FuncSig {
        ret_ty: T::I32,
        params: vec![T::I32, union],
        is_variadic: true,
    });
    let name = a.intern_str("f");
    let f = a.push_decl(CirDecl::Function {
        name,
        sig,
        func_ty,
        params: vec![],
        body: None,
        exec_space: ExecSpace::Host,
        linkage: Linkage::External,
        span: S,
    });
    let direct = a.push_untyped_expr(E::GlobalRef(f), S);
    let indirect = var(&mut a, t.intern_ptr(func_ty));
    let zero = a.int_lit(0, T::I32, S);
    let null = a.push_untyped_expr(E::NullPtrLit, S);
    let void_zero = a.push_untyped_expr(
        E::Cast {
            kind: CastKind::IntToPtr,
            src: zero,
            target_ty: vp,
        },
        S,
    );
    let ordinary = a.int_lit(2, T::I32, S);
    let tail = a.int_lit(3, T::I32, S);
    // An existing union object undergoes only the ordinary lvalue conversion,
    // never member selection. Check both raw CIR and checker-normalized calls.
    let existing = var(&mut a, union);
    for callee in [direct, indirect] {
        let id = call(&mut a, callee, &[ordinary, existing, tail]);
        let mut pass = DesugarTransparentUnionPass::new(&mut t);
        assert_eq!(pass.run_expr(&mut a, id), id);
        TypeChecker::new(&mut t, false).synth(&mut a, id).unwrap();
        let before = a.clone();
        assert_eq!(
            DesugarTransparentUnionPass::new(&mut t).run_expr(&mut a, id),
            id
        );
        assert_eq!(a, before);
        let E::Call { args, .. } = a.expr(id).kind else {
            panic!()
        };
        assert_eq!(
            a.expr(a.get_expr_slice(args)[1]).kind,
            E::Cast {
                kind: CastKind::LValueToRValue,
                src: existing,
                target_ty: union
            }
        );
    }
    let inputs = [
        (zero, 1, cp),
        (a.int_lit(0, T::I64, S), 1, cp),
        (null, 1, cp),
        (void_zero, 1, cp),
        (var(&mut a, fp), 2, fp),
        (var(&mut a, vp), 3, vp),
        (var(&mut a, ip), 1, cp),
        (var(&mut a, t.intern_array(T::F32, Some(3))), 2, fp),
        (a.int_lit(7, T::I16, S), 0, T::I64),
        (a.f64_lit(1.75, S), 4, T::F64),
    ];
    for (arg, idx, converted_ty) in inputs {
        for (callee, checked) in [
            (direct, false),
            (indirect, false),
            (direct, true),
            (indirect, true),
        ] {
            let id = call(&mut a, callee, &[ordinary, arg, tail]);
            if checked {
                assert_eq!(
                    TypeChecker::new(&mut t, false).synth(&mut a, id),
                    Ok(T::I32)
                );
            }
            let mut pass = DesugarTransparentUnionPass::new(&mut t);
            let lowered = pass.run_expr(&mut a, id);
            let E::Call { args, .. } = a.expr(lowered).kind else {
                panic!()
            };
            let [first, init, last] = *a.get_expr_slice(args) else {
                panic!()
            };
            assert_eq!((first, last), (ordinary, tail));
            let e = a.expr(init);
            assert_eq!((e.ty, e.span, e.value_cat), (union, S, ValueCat::PRValue));
            let E::InitList { elems } = e.kind else {
                panic!("{e:?}")
            };
            let [InitElem { designator, value }] = *a.get_init_elems(elems) else {
                panic!()
            };
            assert_eq!(designator, InitDesignator::Field(idx));
            assert_eq!(a.expr(value).ty, converted_ty);
            assert_eq!(a.expr(value).value_cat, ValueCat::PRValue);
            let n = a.exprs.len();
            assert_eq!(pass.run_expr(&mut a, lowered), lowered);
            assert_eq!(a.exprs.len(), n);
            assert_eq!(
                TypeChecker::new(&mut t, false).synth(&mut a, lowered),
                Ok(T::I32)
            );
        }
    }
}

#[test]
fn field_and_bitfield_designators_not_source_order_and_no_general_conversions() {
    let mut a = CirArena::new();
    let mut t = T::default();
    let mut spec = RecordSpec::c_union(
        None,
        vec![M::bitfield(Some("b"), T::U64, 64), M::field("n", T::I64)],
    );
    let (_, plain) = t.register_record(spec.clone()).unwrap();
    spec.is_transparent_union = true;
    let (_, u) = t.register_record(spec).unwrap();
    let (_, f) = t.intern_func(FuncSig {
        ret_ty: T::I32,
        params: vec![u],
        is_variadic: false,
    });
    let callee = var(&mut a, t.intern_ptr(f));
    let int = a.int_lit(42, T::I64, S);
    let uint = a.uint_lit(7, T::U64, S);
    for (arg, expected) in [
        (uint, InitDesignator::Bitfield(0)),
        (int, InitDesignator::Field(0)),
    ] {
        let id = call(&mut a, callee, &[arg]);
        let out = DesugarTransparentUnionPass::new(&mut t).run_expr(&mut a, id);
        let E::Call { args, .. } = a.expr(out).kind else {
            panic!()
        };
        let E::InitList { elems } = a.expr(a.get_expr_slice(args)[0]).kind else {
            panic!()
        };
        assert_eq!(
            a.get_init_elems(elems),
            [InitElem {
                designator: expected,
                value: arg
            }]
        );
        assert_eq!(
            TypeChecker::new(&mut t, false).synth(&mut a, out),
            Ok(T::I32)
        );
    }
    let already = var(&mut a, u);
    let other = var(&mut a, plain);
    for arg in [already, other] {
        let id = call(&mut a, callee, &[arg]);
        assert_eq!(
            DesugarTransparentUnionPass::new(&mut t).run_expr(&mut a, id),
            id
        );
    }
    let (_, f) = t.intern_func(FuncSig {
        ret_ty: T::I32,
        params: vec![plain],
        is_variadic: false,
    });
    let callee = var(&mut a, t.intern_ptr(f));
    let id = call(&mut a, callee, &[int]);
    assert_eq!(
        DesugarTransparentUnionPass::new(&mut t).run_expr(&mut a, id),
        id
    );
    let assign = a.push_untyped_expr(
        E::Assign {
            op: AssignOp::Assign,
            lhs: already,
            rhs: int,
        },
        S,
    );
    assert_eq!(
        DesugarTransparentUnionPass::new(&mut t).run_expr(&mut a, assign),
        assign
    );
    assert!(
        TypeChecker::new(&mut t, false)
            .synth(&mut a, assign)
            .is_err()
    );
}

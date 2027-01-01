#![forbid(unsafe_code)]

use gpucc_cir::*;
use gpucc_cir::{CirExprKind as E, CirTypeTable as T, FloatFormat::Ieee};

const S: Span = Span::DUMMY;

fn var(a: &mut CirArena, ty: CirTypeId) -> ExprId {
    let v = a.fresh_temp_var("operand", ty, S);
    a.push_untyped_expr(E::VarRef(v), S)
}

fn unary(a: &mut CirArena, op: UnaryOp, operand: ExprId) -> ExprId {
    a.push_untyped_expr(E::Unary { op, operand }, S)
}

fn make(a: &mut CirArena, r: f64, i: f64) -> ExprId {
    let real = a.f64_lit(r, S);
    let imag = a.f64_lit(i, S);
    a.push_untyped_expr(E::ComplexMake { real, imag }, S)
}

fn parts(a: &CirArena, id: ExprId) -> [ExprId; 2] {
    let E::ComplexMake { real, imag } = a.expr(id).kind else {
        panic!("not a constructor: {:?}", a.expr(id))
    };
    [real, imag]
}

fn values(a: &CirArena, id: ExprId) -> [f64; 2] {
    parts(a, id).map(|id| {
        let E::FloatLit(raw) = a.expr(id).kind else {
            panic!("not folded: {:?}", a.expr(id))
        };
        match a.expr(id).ty {
            T::F64 => f64::from_bits(raw as u64),
            T::F32 => f64::from(f32::from_bits(raw as u32)),
            _ => panic!(),
        }
    })
}

#[test]
fn corresponding_real_layout_including_long_double_and_bit_exact_projection() {
    for (target, bits, format, elem, size, align) in [
        (TargetLayoutConfig::sysv_amd64(), 32, Ieee, T::F32, 8, 4),
        (TargetLayoutConfig::aapcs64(), 64, Ieee, T::F64, 16, 8),
        (
            TargetLayoutConfig::sysv_amd64(),
            80,
            FloatFormat::X87Extended,
            T::F80_X87,
            32,
            16,
        ),
        (TargetLayoutConfig::aapcs64(), 128, Ieee, T::F128, 32, 16),
    ] {
        let mut t = T::new(target);
        let z = t.intern(CirType::Complex {
            elem_bits: bits,
            format,
        });
        assert_eq!(t.intern_complex(bits, format), z);
        assert_eq!(t.complex_element_ty(z), Some(elem));
        assert_eq!((t.size_of(z), t.align_of(z)), (size, align));
        assert!(t.is_complete(z) && t.is_complex(z) && t.is_scalar(z) && t.is_arithmetic(z));
        assert!(!t.is_real(z) && !t.is_integer(z) && !t.is_float(z));
        let (rid, _) = t
            .register_record(RecordSpec::c_struct(
                None,
                vec![
                    RecordMemberSpec::field("prefix", T::I8),
                    RecordMemberSpec::field("number", z),
                ],
            ))
            .unwrap();
        assert_eq!(t.field_offset(rid, 1), Some(u64::from(align)));
        let mut a = CirArena::new();
        let sign = 1u128 << (bits - 1);
        let [real, imag] = [0, sign].map(|v| {
            a.push_expr(CirExpr {
                kind: E::FloatLit(v),
                ty: elem,
                value_cat: ValueCat::PRValue,
                span: S,
            })
        });
        let val = a.push_untyped_expr(E::ComplexMake { real, imag }, S);
        let projection = unary(&mut a, UnaryOp::ComplexImag, val);
        let mut tc = TypeChecker::new(&mut t, false);
        assert_eq!(tc.typeof_expr(&a, val), Ok(z));
        assert_eq!(tc.synth(&mut a, projection), Ok(elem));
        assert_eq!(a.expr(projection).value_cat, ValueCat::PRValue);
        let folded = ConstFoldPass::new(&t).fold_expr(&mut a, projection);
        assert_eq!(a.expr(folded).kind, E::FloatLit(sign));
    }
}

#[test]
fn lvalue_projections_preserve_qualifiers_and_unevaluated_queries_are_pure() {
    let mut t = T::default();
    let z = t.intern_complex(32, Ieee);
    let mut a = CirArena::new();
    for q in [TypeQuals::NONE, TypeQuals::CONST, TypeQuals::VOLATILE] {
        let qualified = t.intern_qualified(z, q);
        let scalar = t.intern_qualified(T::F32, q);
        let ptr = t.intern_ptr(scalar);
        for op in [UnaryOp::ComplexReal, UnaryOp::ComplexImag] {
            let mut tc = TypeChecker::new(&mut t, false);
            let operand = var(&mut a, qualified);
            let E::VarRef(v) = a.expr(operand).kind else {
                unreachable!()
            };
            let field = unary(&mut a, op, operand);
            let addr = unary(&mut a, UnaryOp::AddrOf, field);
            let n = a.exprs.len();
            assert_eq!(
                tc.synth_unevaluated(&a, field),
                Ok((scalar, ValueCat::LValue))
            );
            assert_eq!(tc.typeof_expr(&a, addr), Ok(ptr));
            assert_eq!(a.exprs.len(), n);
            assert!(!tc.is_var_odr_used(v));
            assert_eq!(tc.synth(&mut a, addr), Ok(ptr));
            assert!(tc.is_var_odr_used(v));
            assert_eq!(a.expr(field).value_cat, ValueCat::LValue);
            assert_eq!(expr_has_side_effects(&a, tc.types, field), q.is_volatile());
            let one = a.int_lit(1, T::I32, S);
            let store = a.push_untyped_expr(
                E::Assign {
                    op: AssignOp::Assign,
                    lhs: field,
                    rhs: one,
                },
                S,
            );
            if q.is_const() {
                assert!(matches!(
                    tc.synth(&mut a, store),
                    Err(TypeError::AssignToConstLValue { .. })
                ));
            } else {
                assert_eq!(tc.synth(&mut a, store), Ok(T::F32));
            }
            let conj = unary(&mut a, UnaryOp::BitNot, operand);
            let part = unary(&mut a, op, conj);
            assert_eq!(
                tc.synth_unevaluated(&a, part),
                Ok((T::F32, ValueCat::PRValue))
            );
            assert_eq!(tc.synth(&mut a, part), Ok(T::F32));
            assert_eq!(a.expr(part).value_cat, ValueCat::PRValue);
            assert!(matches!(
                a.expr(conj).kind,
                E::Unary {
                    op: UnaryOp::ComplexConj,
                    ..
                }
            ));
            let bad_addr = unary(&mut a, UnaryOp::AddrOf, part);
            assert!(matches!(
                tc.synth(&mut a, bad_addr),
                Err(TypeError::NotAnLValue { .. })
            ));
        }
    }
}

#[test]
fn usual_arithmetic_conversions_choose_common_precision_and_reject_non_complex_operators() {
    let mut t = T::default();
    let z32 = t.intern_complex(32, Ieee);
    let z64 = t.intern_complex(64, Ieee);
    let z80 = t.intern_complex(80, FloatFormat::X87Extended);
    let vec = t.intern_vector(T::F32, 4);
    let ptr = t.intern_ptr(T::F32);
    let mut tc = TypeChecker::new(&mut t, false);
    for (x, y, expected, elem) in [
        (z32, T::I64, z32, T::F32),
        (z32, T::F64, z64, T::F64),
        (z64, T::F32, z64, T::F64),
        (z64, T::F80_X87, z80, T::F80_X87),
        (z32, z80, z80, T::F80_X87),
    ] {
        for (lt, rt) in [(x, y), (y, x)] {
            let mut a = CirArena::new();
            let lhs = var(&mut a, lt);
            let rhs = var(&mut a, rt);
            let sum = a.push_untyped_expr(
                E::Binary {
                    op: BinOp::Add,
                    lhs,
                    rhs,
                },
                S,
            );
            assert_eq!(tc.typeof_expr(&a, sum), Ok(expected));
            assert_eq!(tc.synth(&mut a, sum), Ok(expected));
            let E::Binary { lhs, rhs, .. } = a.expr(sum).kind else {
                panic!()
            };
            for (id, ty) in [(lhs, lt), (rhs, rt)] {
                assert_eq!(a.expr(id).ty, expected);
                if tc.types.is_real(ty) {
                    let [r, i] = parts(&a, id);
                    assert_eq!((a.expr(r).ty, a.expr(i).ty), (elem, elem));
                    assert_eq!(a.expr(i).kind, E::FloatLit(0));
                }
            }
        }
    }
    for op in [
        BinOp::Lt,
        BinOp::Gt,
        BinOp::Ge,
        BinOp::Le,
        BinOp::Rem,
        BinOp::BitAnd,
        BinOp::BitOr,
        BinOp::BitXor,
        BinOp::Shl,
        BinOp::Shr,
    ] {
        assert!(tc.usual_arithmetic_type(z32, z32, S, op).is_err());
        assert!(tc.usual_arithmetic_type(T::I32, z32, S, op).is_err());
    }
    for other in [vec, ptr, T::VOID] {
        assert!(tc.usual_arithmetic_type(other, z32, S, BinOp::Add).is_err());
    }
    let mut a = CirArena::new();
    let non_complex = a.f32_lit(1., S);
    for op in [
        UnaryOp::ComplexReal,
        UnaryOp::ComplexImag,
        UnaryOp::ComplexConj,
    ] {
        let bad = unary(&mut a, op, non_complex);
        assert!(tc.typeof_expr(&a, bad).is_err());
        assert!(tc.synth(&mut a, bad).is_err());
    }
}

#[test]
fn explicit_and_implicit_complex_casts_use_both_parts_only_for_truth() {
    let mut t = T::default();
    let z32 = t.intern_complex(32, Ieee);
    let mut a = CirArena::new();
    for explicit in [false, true] {
        let mut convert = |a: &mut CirArena, src, target_ty| {
            let mut tc = TypeChecker::new(&mut t, false);
            let id = if explicit {
                let cast = a.push_untyped_expr(
                    E::Cast {
                        kind: CastKind::BitCast,
                        src,
                        target_ty,
                    },
                    S,
                );
                assert_eq!(tc.synth(a, cast), Ok(target_ty));
                cast
            } else {
                tc.check(a, src, target_ty).unwrap()
            };
            assert_eq!(a.expr(id).ty, target_ty);
            ConstFoldPass::new(&t).fold_expr(a, id)
        };
        for (r, i, expected) in [
            (0., -0., false),
            (0., 1., true),
            (-2., 0., true),
            (0., f64::NAN, true),
        ] {
            let z = make(&mut a, r, i);
            let out = convert(&mut a, z, T::BOOL);
            assert_eq!(a.expr(out).kind, E::BoolLit(expected));
        }
        let z = make(&mut a, -2.5, 100.25);
        let i = convert(&mut a, z, T::I32);
        assert_eq!(a.expr(i).kind, E::IntLit(0xffff_fffe));
        let f = convert(&mut a, z, T::F32);
        assert_eq!(
            a.expr(f).kind,
            E::FloatLit(u128::from((-2.5_f32).to_bits()))
        );
        let narrowed = convert(&mut a, z, z32);
        assert_eq!(values(&a, narrowed), [-2.5, 100.25]);
        let integer = a.int_lit(-4, T::I16, S);
        let from_real = convert(&mut a, integer, z32);
        assert_eq!(values(&a, from_real), [-4., 0.]);
    }
}

#[test]
fn direct_and_lowered_folding_agree_on_scalar_results_and_complex_arithmetic() {
    for cpp in [false, true] {
        let mut t = T::default();
        for bits in [32, 64] {
            let ty = t.intern_complex(bits, Ieee);
            let mut a = CirArena::new();
            let [lhs, rhs] = [[3., 4.], [1., -2.]].map(|[r, i]| {
                let val = make(&mut a, r, i);
                a.expr_mut(val).ty = ty;
                val
            });
            for (op, expected) in [
                (BinOp::Add, [4., 2.]),
                (BinOp::Sub, [2., 6.]),
                (BinOp::Mul, [11., -2.]),
                (BinOp::Div, [-1., 2.]),
            ] {
                let id = a.push_untyped_expr(E::Binary { op, lhs, rhs }, S);
                assert_eq!(TypeChecker::new(&mut t, cpp).synth(&mut a, id), Ok(ty));
                let lowered = DesugarCompoundOpPass::new(&mut t).run_expr(&mut a, id);
                assert!(matches!(a.expr(lowered).kind, E::LetTmp { .. }));
                for root in [id, lowered] {
                    let out = ConstFoldPass::new(&t).fold_expr(&mut a, root);
                    assert_eq!(values(&a, out), expected, "{op:?}");
                }
            }
            for (op, expected) in [
                (UnaryOp::Plus, [3., 4.]),
                (UnaryOp::Neg, [-3., -4.]),
                (UnaryOp::ComplexConj, [3., -4.]),
                (UnaryOp::BitNot, [3., -4.]),
            ] {
                let id = unary(&mut a, op, lhs);
                assert_eq!(TypeChecker::new(&mut t, cpp).synth(&mut a, id), Ok(ty));
                let lowered = DesugarCompoundOpPass::new(&mut t).run_expr(&mut a, id);
                for root in [id, lowered] {
                    let out = ConstFoldPass::new(&t).fold_expr(&mut a, root);
                    assert_eq!(values(&a, out), expected, "{op:?}");
                }
            }
            let alt = make(&mut a, 3., -4.);
            a.expr_mut(alt).ty = ty;
            for (other, equal) in [(lhs, true), (rhs, false), (alt, false)] {
                for op in [BinOp::Eq, BinOp::Ne] {
                    let id = a.push_untyped_expr(
                        E::Binary {
                            op,
                            lhs,
                            rhs: other,
                        },
                        S,
                    );
                    let result_ty = if cpp { T::BOOL } else { T::I32 };
                    assert_eq!(
                        TypeChecker::new(&mut t, cpp).synth(&mut a, id),
                        Ok(result_ty)
                    );
                    let lowered = DesugarCompoundOpPass::new(&mut t).run_expr(&mut a, id);
                    let yes = (op == BinOp::Eq) == equal;
                    let expected = if cpp {
                        E::BoolLit(yes)
                    } else {
                        E::IntLit(u128::from(yes))
                    };
                    for root in [id, lowered] {
                        let out = ConstFoldPass::new(&t).fold_expr(&mut a, root);
                        assert_eq!(a.expr(out).kind, expected);
                    }
                }
            }
        }
    }
}

#[test]
fn division_scales_finite_operands_and_does_not_fold_zero_divisor() {
    let mut t = T::default();
    let mut a = CirArena::new();
    for (a0, c, expected) in [
        (f64::MAX, f64::MAX, 1.),
        (f64::MAX, 1., f64::MAX),
        (f64::from_bits(1), 1., f64::from_bits(1)),
        (f64::from_bits(2), f64::from_bits(1), 2.),
        (f64::MIN_POSITIVE, f64::MIN_POSITIVE, 1.),
        (f64::from_bits(1), f64::from_bits(1), 1.),
        (1., 0., 0.),
    ] {
        let lhs = make(&mut a, a0, a0);
        let rhs = make(&mut a, c, c);
        let id = a.push_untyped_expr(
            E::Binary {
                op: BinOp::Div,
                lhs,
                rhs,
            },
            S,
        );
        TypeChecker::new(&mut t, false).synth(&mut a, id).unwrap();
        let lowered = DesugarCompoundOpPass::new(&mut t).run_expr(&mut a, id);
        for root in [id, lowered] {
            let folded = ConstFoldPass::new(&t).fold_expr(&mut a, root);
            if c == 0. {
                assert!(!matches!(a.expr(folded).kind, E::ComplexMake { .. }));
            } else {
                assert_eq!(values(&a, folded), [expected, 0.]);
            }
        }
    }
}

fn call(a: &mut CirArena, t: &mut T, ret_ty: CirTypeId) -> ExprId {
    let (_, f) = t.intern_func(FuncSig {
        ret_ty,
        params: vec![],
        is_variadic: false,
    });
    let callee = var(a, t.intern_ptr(f));
    a.push_untyped_expr(
        E::Call {
            callee,
            args: ArgSlice::EMPTY,
        },
        S,
    )
}

// Walk every *edge*, not just distinct arena IDs: two uses of the same
// side-effecting expression would still evaluate it twice at runtime.
#[derive(Default)]
struct Uses {
    calls: usize,
    complex_ops: usize,
    stores: usize,
}
impl CirMapper for Uses {
    fn map_expr(&mut self, a: &mut CirArena, id: ExprId) -> ExprId {
        match a.expr(id).kind {
            E::Call { .. } => self.calls += 1,
            E::Binary { lhs, op, .. }
                if op != BinOp::Comma && ![T::F32, T::F64, T::BOOL].contains(&a.expr(lhs).ty) =>
            {
                self.complex_ops += 1
            }
            E::Assign { op, .. } => {
                assert_eq!(op, AssignOp::Assign);
                self.stores += 1;
            }
            _ => {}
        }
        id
    }
}

#[test]
fn lowering_evaluates_each_call_once_including_casts_and_compound_updates() {
    let mut t = T::default();
    let z32 = t.intern_complex(32, Ieee);
    let z64 = t.intern_complex(64, Ieee);
    let mut a = CirArena::new();
    for op in [
        BinOp::Add,
        BinOp::Sub,
        BinOp::Mul,
        BinOp::Div,
        BinOp::Eq,
        BinOp::Ne,
    ] {
        let lhs = call(&mut a, &mut t, z32);
        let rhs = call(&mut a, &mut t, z64);
        let expr = a.push_untyped_expr(E::Binary { op, lhs, rhs }, S);
        let ty = TypeChecker::new(&mut t, false).synth(&mut a, expr).unwrap();
        let lowered = DesugarCompoundOpPass::new(&mut t).run_expr(&mut a, expr);
        assert_eq!(a.expr(lowered).ty, ty);
        let folded = ConstFoldPass::new(&t).fold_expr(&mut a, lowered);
        assert!(expr_has_side_effects(&a, &t, folded));
        let mut uses = Uses::default();
        run_mapper_expr(&mut uses, &mut a, folded);
        assert_eq!((uses.calls, uses.complex_ops), (2, 0));
    }
    let ptr = t.intern_ptr(z32);
    let dest = call(&mut a, &mut t, ptr);
    let lhs = unary(&mut a, UnaryOp::Deref, dest);
    let rhs = call(&mut a, &mut t, z64);
    let update = a.push_untyped_expr(
        E::Assign {
            op: AssignOp::MulAssign,
            lhs,
            rhs,
        },
        S,
    );
    assert_eq!(
        TypeChecker::new(&mut t, false).synth(&mut a, update),
        Ok(z32)
    );
    let lowered = DesugarCompoundOpPass::new(&mut t).run_expr(&mut a, update);
    let mut uses = Uses::default();
    run_mapper_expr(&mut uses, &mut a, lowered);
    assert_eq!((uses.calls, uses.stores, uses.complex_ops), (2, 1, 0));

    // An imaginary initializer still runs when the real part alone is used.
    let real = a.f64_lit(0., S);
    let imag = call(&mut a, &mut t, T::F64);
    let z = a.push_untyped_expr(E::ComplexMake { real, imag }, S);
    for target in [T::BOOL, T::F64, z32] {
        let id = TypeChecker::new(&mut t, false)
            .check(&mut a, z, target)
            .unwrap();
        let out = ConstFoldPass::new(&t).fold_expr(&mut a, id);
        assert!(expr_has_side_effects(&a, &t, out));
        let mut uses = Uses::default();
        run_mapper_expr(&mut uses, &mut a, out);
        assert_eq!(uses.calls, 1);
    }
}

#[test]
fn tls_storage_and_complex_children_survive_module_checking_passes_and_compaction() {
    let mut t = T::default();
    let z = t.intern_complex(64, Ieee);
    let mut a = CirArena::new();
    a.int_lit(123, T::I32, S); // dead: force relocation
    let val = make(&mut a, 2., -3.);
    let double = a.int_lit(2, T::I32, S);
    let product = a.push_untyped_expr(
        E::Binary {
            op: BinOp::Mul,
            lhs: val,
            rhs: double,
        },
        S,
    );
    let storage = [
        ("external", true, Linkage::External),
        ("static", true, Linkage::Internal),
        ("ordinary", false, Linkage::Internal),
    ];
    let decls = storage.map(|(name, is_tls, linkage)| {
        let name = a.intern_str(name);
        a.push_decl(CirDecl::GlobalVar {
            name,
            ty: z,
            addr_space: AddrSpace::Default,
            init: Some(product),
            is_const: false,
            is_tls,
            linkage,
            align_override: Some(16),
            span: S,
        })
    });
    TypeChecker::new(&mut t, false)
        .check_module(&mut a)
        .unwrap();
    let mut pipeline = NanopassPipeline::new();
    pipeline
        .add_pass(OwnedDesugarCompoundOpPass)
        .add_pass(OwnedConstFoldPass);
    pipeline.run(&mut a, &mut t);
    let c = compact_arena(&a);
    for (d, expected) in decls.into_iter().zip(storage) {
        let CirDecl::GlobalVar {
            name,
            linkage,
            is_tls,
            init: Some(id),
            align_override: Some(16),
            ..
        } = *c.decl(d)
        else {
            panic!()
        };
        assert_eq!((c.get_str(name), is_tls, linkage), expected);
        assert_eq!(values(&c, id), [4., -6.]);
    }
}

#[test]
fn invalid_component_and_pointer_casts_are_rejected_and_const_member_cannot_be_written() {
    let mut t = T::default();
    let z = t.intern_complex(64, Ieee);
    let ptr = t.intern_ptr(T::F64);
    let (record, wrapper) = t
        .register_record(RecordSpec::c_struct(
            None,
            vec![RecordMemberSpec::field("z", z)],
        ))
        .unwrap();
    let base_ptr = t.intern_qualified(wrapper, TypeQuals::CONST);
    let base_ptr = t.intern_ptr(base_ptr);
    let scalar = t.intern_qualified(T::F64, TypeQuals::CONST);
    let mut a = CirArena::new();
    let mut tc = TypeChecker::new(&mut t, false);
    for (from, to) in [(z, ptr), (ptr, z)] {
        let src = var(&mut a, from);
        let cast = a.push_untyped_expr(
            E::Cast {
                kind: CastKind::BitCast,
                src,
                target_ty: to,
            },
            S,
        );
        assert!(matches!(
            tc.synth(&mut a, cast),
            Err(TypeError::InvalidConversion { .. })
        ));
        assert!(tc.check(&mut a, src, to).is_err());
        let imag = a.f64_lit(1., S);
        let bad = a.push_untyped_expr(E::ComplexMake { real: src, imag }, S);
        assert!(tc.typeof_expr(&a, bad).is_err());
        assert!(matches!(
            tc.synth(&mut a, bad),
            Err(TypeError::InvalidComplexComponent { .. })
        ));
    }
    let base = var(&mut a, base_ptr);
    let field = a.push_untyped_expr(
        E::MemberAccess {
            base,
            record,
            field_idx: 0,
            is_arrow: true,
        },
        S,
    );
    let lhs = unary(&mut a, UnaryOp::ComplexImag, field);
    assert_eq!(
        tc.synth_unevaluated(&a, lhs),
        Ok((scalar, ValueCat::LValue))
    );
    let rhs = a.f64_lit(1., S);
    let update = a.push_untyped_expr(
        E::Assign {
            op: AssignOp::Assign,
            lhs,
            rhs,
        },
        S,
    );
    assert!(matches!(
        tc.synth(&mut a, update),
        Err(TypeError::AssignToConstLValue { .. })
    ));
}

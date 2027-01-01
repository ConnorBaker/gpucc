#![forbid(unsafe_code)]

use gpucc_cir::*;
use gpucc_cir::{CirExprKind as E, CirTypeTable as T};

const S: Span = Span::DUMMY;

fn var(a: &mut CirArena, ty: CirTypeId) -> ExprId {
    let v = a.fresh_temp_var("operand", ty, S);
    a.push_untyped_expr(E::VarRef(v), S)
}

fn binary(a: &mut CirArena, op: BinOp, lhs: ExprId, rhs: ExprId) -> ExprId {
    a.push_untyped_expr(E::Binary { op, lhs, rhs }, S)
}

#[test]
fn usual_arithmetic_conversions_are_symmetric_after_integer_promotions() {
    for cpp in [false, true] {
        let mut types = T::default();
        let mut tc = TypeChecker::new(&mut types, cpp);
        for (x, y, expected) in [
            (T::I64, T::U32, T::I64),
            (T::I32, T::U32, T::U32),
            (T::I64, T::U64, T::U64),
            (T::I128, T::U64, T::I128),
            (T::I16, T::U16, T::I32),
            (T::I32, T::U64, T::U64),
        ] {
            for (lt, rt) in [(x, y), (y, x)] {
                let mut a = CirArena::new();
                let l = var(&mut a, lt);
                let r = var(&mut a, rt);
                let sum = binary(&mut a, BinOp::Add, l, r);
                assert_eq!(tc.typeof_expr(&a, sum), Ok(expected));
                assert_eq!(tc.synth(&mut a, sum), Ok(expected));
                let E::Binary { lhs, rhs, .. } = a.expr(sum).kind else {
                    panic!()
                };
                assert_eq!((a.expr(lhs).ty, a.expr(rhs).ty), (expected, expected));
            }
        }
    }
}

#[test]
fn pointer_difference_rejects_invalid_stride_and_incompatible_pointees() {
    let mut types = T::default();
    let (_, empty) = types
        .register_record(RecordSpec::c_struct(None, vec![]))
        .unwrap();
    let (_, incomplete) = types.declare_record(None, RecordKind::CStruct);
    let zero = types.intern_array(T::I32, Some(0));
    let (_, func) = types.intern_func(FuncSig {
        ret_ty: T::VOID,
        params: vec![],
        is_variadic: false,
    });
    let p = types.intern_ptr(T::I32);
    let q = types.intern_ptr(T::F32);
    let global = types.intern_ptr_ext(T::I32, AddrSpace::Global, TypeQuals::NONE);
    for cpp in [false, true] {
        let mut invalid = vec![
            (BinOp::Sub, p, q),
            (BinOp::Sub, p, global),
            (BinOp::Add, p, p),
        ];
        for ty in [T::VOID, empty, zero, incomplete, func] {
            let ptr = types.intern_ptr(ty);
            invalid.push((BinOp::Sub, ptr, ptr));
        }
        let mut tc = TypeChecker::new(&mut types, cpp);
        for (op, lty, rty) in invalid {
            let mut a = CirArena::new();
            let lhs = var(&mut a, lty);
            let rhs = var(&mut a, rty);
            let expr = binary(&mut a, op, lhs, rhs);
            assert!(tc.typeof_expr(&a, expr).is_err());
            assert!(tc.synth(&mut a, expr).is_err());
        }
    }
}

#[test]
fn member_pointers_accept_nullptr_in_equality_and_conditional_expressions() {
    let mut t = T::default();
    let (r, _) = t.declare_record(None, RecordKind::CxxClass);
    let sig = t.intern_func_sig(FuncSig {
        ret_ty: T::VOID,
        params: vec![],
        is_variadic: false,
    });
    let ptrs = [
        t.intern_ptr(T::I32),
        t.intern_member_data_ptr(r, T::I32),
        t.intern_member_func_ptr(r, sig),
    ];
    let mut tc = TypeChecker::new(&mut t, true);
    for ty in ptrs {
        let mut a = CirArena::new();
        let val = var(&mut a, ty);
        let other = var(&mut a, ty);
        let null = a.push_untyped_expr(E::NullPtrLit, S);
        let zero = a.int_lit(0, T::I32, S);
        let one = a.int_lit(1, T::I32, S);
        assert!(tc.check(&mut a, one, ty).is_err());
        for (l, r) in [(null, val), (val, null), (zero, val), (val, other)] {
            let cmp = binary(&mut a, BinOp::Eq, l, r);
            assert_eq!(tc.typeof_expr(&a, cmp), Ok(T::BOOL));
            assert_eq!(tc.synth(&mut a, cmp), Ok(T::BOOL));
            let E::Binary { lhs, rhs, .. } = a.expr(cmp).kind else {
                panic!()
            };
            assert_eq!((a.expr(lhs).ty, a.expr(rhs).ty), (ty, ty));
            let sel = a.push_untyped_expr(
                E::Select {
                    cond: one,
                    then_expr: l,
                    else_expr: r,
                },
                S,
            );
            assert_eq!(tc.typeof_expr(&a, sel), Ok(ty));
            assert_eq!(tc.synth(&mut a, sel), Ok(ty));
        }
        let rel = binary(&mut a, BinOp::Lt, val, null);
        assert!(tc.synth(&mut a, rel).is_err());
    }
}

#[test]
fn invalid_integer_division_remainder_and_shift_are_not_folded() {
    let t = T::default();
    let mut pass = ConstFoldPass::new(&t);
    let mut a = CirArena::new();
    let mut fold = |op, ty, x, y| {
        let lhs = a.int_lit(x, ty, S);
        let rhs = a.int_lit(y, ty, S);
        let root = a.push_expr(CirExpr {
            kind: E::Binary { op, lhs, rhs },
            ty,
            value_cat: ValueCat::PRValue,
            span: S,
        });
        let out = pass.fold_expr(&mut a, root);
        a.expr(out).kind
    };
    for (ty, min, width) in [
        (T::I32, i128::from(i32::MIN), 32),
        (T::I64, i128::from(i64::MIN), 64),
        (T::I128, i128::MIN, 128),
    ] {
        for op in [BinOp::Div, BinOp::Rem] {
            for divisor in [0, -1] {
                assert!(matches!(fold(op, ty, min, divisor), E::Binary { .. }));
            }
        }
        assert_eq!(fold(BinOp::Div, ty, -12, -3), E::IntLit(4));
        assert_eq!(fold(BinOp::Rem, ty, 17, -3), E::IntLit(2));
        for op in [BinOp::Shl, BinOp::Shr] {
            for shift in [-1, width, width + 1] {
                assert!(matches!(fold(op, ty, 1, shift), E::Binary { .. }));
            }
        }
        assert_eq!(
            fold(BinOp::Shl, ty, 1, width - 2),
            E::IntLit(1 << (width - 2))
        );
    }
    assert!(matches!(fold(BinOp::Shl, T::I32, -1, 1), E::Binary { .. }));
    assert!(matches!(fold(BinOp::Shl, T::I32, 1, 31), E::Binary { .. }));
    assert_eq!(fold(BinOp::Shl, T::U32, 1, 31), E::IntLit(1 << 31));
    assert!(matches!(fold(BinOp::Shl, T::U32, 1, 32), E::Binary { .. }));
}

#[test]
fn pointer_difference_has_explicit_element_stride_and_opt_in_void_extension() {
    let mut t = T::default();
    let (_, record) = t
        .register_record(RecordSpec::c_struct(
            None,
            vec![
                RecordMemberSpec::field("i", T::I32),
                RecordMemberSpec::field("c", T::I8),
            ],
        ))
        .unwrap();
    let mut tc = TypeChecker::new(&mut t, false);
    for (elem, stride) in [(T::I32, 4), (record, 8), (T::VOID, 1)] {
        tc.gnu_void_pointer_arithmetic = elem == T::VOID;
        let cv = tc.types.intern_qualified(elem, TypeQuals::CONST);
        let p = tc.types.intern_ptr(elem);
        let q = tc.types.intern_ptr(cv);
        let mut a = CirArena::new();
        let l = var(&mut a, p);
        let r = var(&mut a, q);
        let diff = binary(&mut a, BinOp::Sub, l, r);
        assert_eq!(tc.typeof_expr(&a, diff), Ok(T::I64));
        assert_eq!(a.exprs.len(), 3);
        assert_eq!(tc.synth(&mut a, diff), Ok(T::I64));
        let E::PtrDiff {
            lhs,
            rhs,
            stride: scale,
        } = a.expr(diff).kind
        else {
            panic!()
        };
        assert_eq!((a.expr(lhs).ty, a.expr(rhs).ty, scale), (p, q, stride));
        assert_eq!(tc.synth(&mut a, diff), Ok(T::I64));
        assert_eq!(tc.typeof_expr(&a, diff), Ok(T::I64));
    }
}

#[test]
fn nullptr_conversion_is_semantic_not_a_bitcast() {
    let mut t = T::default();
    let (record, _) = t.declare_record(None, RecordKind::CxxClass);
    let sig = t.intern_func_sig(FuncSig {
        ret_ty: T::VOID,
        params: vec![],
        is_variadic: false,
    });
    let ptr = t.intern_ptr(T::I32);
    let data = t.intern_member_data_ptr(record, T::I32);
    let func = t.intern_member_func_ptr(record, sig);
    let mut tc = TypeChecker::new(&mut t, true);
    for (ty, expected) in [
        (ptr, CastKind::NullToPointer),
        (data, CastKind::NullToMemberPointer),
        (func, CastKind::NullToMemberPointer),
    ] {
        let mut a = CirArena::new();
        let null = a.push_untyped_expr(E::NullPtrLit, S);
        let converted = tc.check(&mut a, null, ty).unwrap();
        assert_eq!(
            a.expr(converted).kind,
            E::Cast {
                kind: expected,
                src: null,
                target_ty: ty
            }
        );
        let zero = a.int_lit(0, T::I32, S);
        let z = tc.check(&mut a, zero, T::NULLPTR).unwrap();
        assert_eq!(a.expr(z).ty, T::NULLPTR);
        let v = var(&mut a, T::NULLPTR);
        let v = tc.check(&mut a, v, T::NULLPTR).unwrap();
        assert_eq!(a.expr(v).value_cat, ValueCat::PRValue);
    }
}

// Replace the single lvalue load by its raw input and let the real constant
// folder compute the resulting masks, extensions, updates and temporary uses.
struct Loads {
    raw: u128,
    old: Option<(VarId, u128)>,
}
impl CirMapper for Loads {
    fn map_expr(&mut self, a: &mut CirArena, id: ExprId) -> ExprId {
        let e = a.expr(id);
        if let E::Cast {
            kind: CastKind::LValueToRValue,
            src,
            ..
        } = e.kind
        {
            let val = match a.expr(src).kind {
                E::BitfieldAccess { .. }
                | E::Unary {
                    op: UnaryOp::Deref, ..
                } => Some(self.raw),
                E::VarRef(v) => self
                    .old
                    .filter(|(var, _)| v == *var)
                    .map(|(_, value)| value),
                _ => None,
            };
            if let Some(v) = val {
                return a.uint_lit(v, e.ty, S);
            }
        }
        id
    }
}

fn update_result(
    ty: CirTypeId,
    width: Option<u16>,
    op: UnaryOp,
    raw: u128,
    cpp: bool,
) -> (u128, u128) {
    let mut types = T::default();
    let mut a = CirArena::new();
    let operand = if let Some(width) = width {
        let (record, rt) = types
            .register_record(RecordSpec::c_struct(
                None,
                vec![RecordMemberSpec::bitfield(Some("x"), ty, width)],
            ))
            .unwrap();
        let base = var(&mut a, rt);
        a.push_untyped_expr(
            E::BitfieldAccess {
                base,
                record,
                bitfield_idx: 0,
                is_arrow: false,
            },
            S,
        )
    } else {
        var(&mut a, ty)
    };
    let expr = a.push_untyped_expr(E::Unary { operand, op }, S);
    TypeChecker::new(&mut types, cpp)
        .synth(&mut a, expr)
        .unwrap();
    let out = DesugarCompoundOpPass::new(&mut types).run_expr(&mut a, expr);
    assert_eq!(a.expr(out).value_cat, a.expr(expr).value_cat);
    let E::LetTmp { body, .. } = a.expr(out).kind else {
        panic!()
    };
    let mut loads = Loads { raw, old: None };
    let mut folder = ConstFoldPass::new(&types);
    let mut eval = |a: &mut CirArena, id, loads: &mut Loads| {
        let mapped = run_mapper_expr(loads, a, id);
        let folded = folder.fold_expr(a, mapped);
        let E::IntLit(v) = a.expr(folded).kind else {
            panic!("not a literal: {:?}", a.expr(folded))
        };
        v
    };
    let (store, post) = if matches!(op, UnaryOp::PostInc | UnaryOp::PostDec) {
        let E::LetTmp {
            init,
            body,
            tmp_var,
        } = a.expr(body).kind
        else {
            panic!()
        };
        let old = eval(&mut a, init, &mut loads);
        loads.old = Some((tmp_var, old));
        let E::Binary {
            op: BinOp::Comma,
            lhs,
            rhs,
        } = a.expr(body).kind
        else {
            panic!()
        };
        (lhs, Some(eval(&mut a, rhs, &mut loads)))
    } else {
        (body, None)
    };
    let E::Assign {
        op: AssignOp::Assign,
        rhs,
        ..
    } = a.expr(store).kind
    else {
        panic!()
    };
    let stored = eval(&mut a, rhs, &mut loads);
    (post.unwrap_or(stored), stored)
}

#[test]
fn postfix_snapshots_normalized_old_value_prefix_yields_stored_value() {
    for cpp in [false, true] {
        for (ty, width, raw, old, inc, dec) in [
            (T::I32, None, 5, 5, 6, 4),
            (T::U32, Some(5), 0xff, 31, 0, 30),
            (T::I32, Some(5), 0x1f, 0xffff_ffff, 0, 0xffff_fffe),
            (T::I32, Some(5), 0x30, 0xffff_fff0, 0xffff_fff1, 15),
            (T::I8, Some(3), 0x13, 3, 0xfc, 2),
        ] {
            for (op, returned, stored) in [
                (UnaryOp::PostInc, old, inc),
                (UnaryOp::PostDec, old, dec),
                (UnaryOp::PreInc, inc, inc),
                (UnaryOp::PreDec, dec, dec),
            ] {
                assert_eq!(
                    update_result(ty, width, op, raw, cpp),
                    (returned, stored),
                    "{op:?} raw={raw} width={width:?}"
                );
            }
        }
    }
}

#[test]
fn bitfield_compound_division_uses_promoted_signed_int_not_unsigned_storage() {
    let mut t = T::default();
    let (record, ty) = t
        .register_record(RecordSpec::c_struct(
            None,
            vec![RecordMemberSpec::bitfield(Some("x"), T::U32, 5)],
        ))
        .unwrap();
    let mut a = CirArena::new();
    let base = var(&mut a, ty);
    let lhs = a.push_untyped_expr(
        E::BitfieldAccess {
            base,
            record,
            bitfield_idx: 0,
            is_arrow: false,
        },
        S,
    );
    let rhs = a.int_lit(-2, T::I32, S);
    let expr = a.push_untyped_expr(
        E::Assign {
            op: AssignOp::DivAssign,
            lhs,
            rhs,
        },
        S,
    );
    TypeChecker::new(&mut t, false).synth(&mut a, expr).unwrap();
    let lowered = DesugarCompoundOpPass::new(&mut t).run_expr(&mut a, expr);
    let E::LetTmp { body, .. } = a.expr(lowered).kind else {
        panic!()
    };
    let E::Assign { rhs, .. } = a.expr(body).kind else {
        panic!()
    };
    let value = run_mapper_expr(&mut Loads { raw: 31, old: None }, &mut a, rhs);
    let out = ConstFoldPass::new(&t).fold_expr(&mut a, value);
    // (int)31 / -2 = -15, stored modulo 32. Unsigned division would yield 0.
    assert_eq!(a.expr(out).kind, E::IntLit(17));
}

#[test]
fn transparent_union_wraps_only_call_arguments_preferring_exact_member() {
    let mut t = T::default();
    let mut a = CirArena::new();
    let ptr = t.intern_ptr(T::I32);
    let const_i32 = t.intern_qualified(T::I32, TypeQuals::CONST);
    let const_ptr = t.intern_ptr(const_i32);
    let z = t.intern_complex(32, FloatFormat::Ieee);
    let mut spec = RecordSpec::c_union(
        None,
        vec![
            RecordMemberSpec::field("p", const_ptr),
            RecordMemberSpec::field("number", T::I64),
            RecordMemberSpec::field("fp", T::F64),
            RecordMemberSpec::field("complex", z),
        ],
    );
    let (_, ordinary) = t.register_record(spec.clone()).unwrap();
    spec.is_transparent_union = true;
    let (_, u) = t.register_record(spec).unwrap();
    let (_, f) = t.intern_func(FuncSig {
        ret_ty: T::VOID,
        params: vec![u],
        is_variadic: false,
    });
    let callee = var(&mut a, t.intern_ptr(f));
    let incompatible = t.intern_ptr(T::F32);
    let mut tc = TypeChecker::new(&mut t, false);
    for (ty, member, converted_ty) in [
        (ptr, 0, const_ptr),
        (T::I16, 1, T::I64),
        (T::F64, 2, T::F64),
        (z, 3, z),
    ] {
        let arg = var(&mut a, ty);
        assert!(
            tc.check(&mut a, arg, u).is_err(),
            "not a general assignment conversion"
        );
        let args = a.push_expr_slice(&[arg]);
        let call = a.push_untyped_expr(E::Call { callee, args }, S);
        for _ in 0..2 {
            assert_eq!(tc.synth(&mut a, call), Ok(T::VOID));
            let E::Call { args, .. } = a.expr(call).kind else {
                panic!()
            };
            let wrapped = a.expr(a.get_expr_slice(args)[0]);
            let E::Cast {
                kind: CastKind::TransparentUnionWrap { member_index },
                src,
                target_ty,
            } = wrapped.kind
            else {
                panic!("{:?}", wrapped)
            };
            assert_eq!((member_index, target_ty, wrapped.ty), (member, u, u));
            assert_eq!(a.expr(src).ty, converted_ty);
            assert_eq!(a.expr(src).value_cat, ValueCat::PRValue);
        }
    }
    for ty in [incompatible, ordinary, u] {
        let arg = var(&mut a, ty);
        let args = a.push_expr_slice(&[arg]);
        let call = a.push_untyped_expr(E::Call { callee, args }, S);
        let result = tc.synth(&mut a, call);
        if ty == u {
            assert_eq!(result, Ok(T::VOID));
            let E::Call { args, .. } = a.expr(call).kind else {
                panic!()
            };
            assert!(matches!(a.expr(a.get_expr_slice(args)[0]).kind,
                E::Cast {kind:CastKind::LValueToRValue, src, ..} if src == arg));
        } else {
            assert!(
                matches!(result,Err(TypeError::InvalidConversion {from,to,..}) if from == ty && to == u)
            );
        }
    }
}

#[test]
fn transparent_socket_union_accepts_c_null_arguments_and_preserves_pointer_choice() {
    let mut t = T::default();
    let members = ["sockaddr", "sockaddr_in", "sockaddr_un"].map(|tag| {
        let (_, ty) = t.declare_record(Some(tag.into()), RecordKind::CStruct);
        t.intern_ptr(ty)
    });
    let mut u = RecordSpec::c_union(
        Some("__SOCKADDR_ARG"),
        members
            .iter()
            .enumerate()
            .map(|(i, &ty)| RecordMemberSpec::field(format!("s{i}"), ty))
            .collect(),
    );
    u.is_transparent_union = true;
    let (_, addr) = t.register_record(u).unwrap();
    let len = t.intern_ptr(T::U32);
    let void_ptr = t.intern_ptr(T::VOID);
    let (_, f) = t.intern_func(FuncSig {
        ret_ty: T::I32,
        params: vec![T::I32, addr, len],
        is_variadic: false,
    });
    let mut a = CirArena::new();
    let callee = var(&mut a, t.intern_ptr(f));
    let fd = var(&mut a, T::I32);
    let zero = a.int_lit(0, T::I32, S);
    let void_zero = a.push_untyped_expr(
        E::Cast {
            kind: CastKind::IntToPtr,
            src: zero,
            target_ty: void_ptr,
        },
        S,
    );
    let nullptr = a.push_untyped_expr(E::NullPtrLit, S);
    let un = var(&mut a, members[2]);
    let mut tc = TypeChecker::new(&mut t, false);
    // accept(fd, 0, 0), accept(fd, (void *)0, 0), and C23 nullptr.
    for (arg, index) in [(zero, 0), (void_zero, 0), (nullptr, 0), (un, 2)] {
        let args = a.push_expr_slice(&[fd, arg, zero]);
        let call = a.push_untyped_expr(E::Call { callee, args }, S);
        assert_eq!(tc.synth(&mut a, call), Ok(T::I32));
        let E::Call { args, .. } = a.expr(call).kind else {
            panic!()
        };
        let args = a.get_expr_slice(args);
        let E::Cast {
            kind: CastKind::TransparentUnionWrap { member_index },
            src,
            target_ty,
        } = a.expr(args[1]).kind
        else {
            panic!()
        };
        assert_eq!((member_index, target_ty), (index, addr));
        assert_eq!(a.expr(src).ty, members[index as usize]);
        assert_eq!(a.expr(src).value_cat, ValueCat::PRValue);
        assert_eq!(a.expr(args[2]).ty, len);
    }
    for arg in [
        a.int_lit(1, T::I32, S),
        var(&mut a, T::I32),
        var(&mut a, len),
    ] {
        let args = a.push_expr_slice(&[fd, arg, zero]);
        let call = a.push_untyped_expr(E::Call { callee, args }, S);
        assert!(
            matches!(tc.synth(&mut a, call), Err(TypeError::InvalidConversion { to, .. }) if to == addr)
        );
    }
}

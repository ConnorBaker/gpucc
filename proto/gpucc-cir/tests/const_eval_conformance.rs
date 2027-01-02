//! Direct evaluation, not lowering to a fixture AST or parsing source text.
#![forbid(unsafe_code)]
use gpucc_cir::*;
use gpucc_cir::{
    CirConstError as ErrKind, CirConstVal as V, CirExprKind as E, CirStmtKind as S,
    CirTypeId as Ty, CirTypeTable as T, RecordMemberSpec as M,
};
const SP: Span = Span::DUMMY;

fn e(a: &mut CirArena, ty: Ty, kind: E) -> ExprId {
    let value_cat = if matches!(
        kind,
        E::VarRef(_)
            | E::GlobalRef(_)
            | E::Subscript { .. }
            | E::MemberAccess { .. }
            | E::BitfieldAccess { .. }
            | E::Unary {
                op: UnaryOp::Deref,
                ..
            }
    ) {
        ValueCat::LValue
    } else {
        ValueCat::PRValue
    };
    a.push_expr(CirExpr {
        kind,
        ty,
        value_cat,
        span: SP,
    })
}
fn bin(a: &mut CirArena, ty: Ty, op: BinOp, lhs: ExprId, rhs: ExprId) -> ExprId {
    e(a, ty, E::Binary { op, lhs, rhs })
}
fn unary(a: &mut CirArena, ty: Ty, op: UnaryOp, operand: ExprId) -> ExprId {
    e(a, ty, E::Unary { op, operand })
}
fn cast(a: &mut CirArena, target_ty: Ty, kind: CastKind, src: ExprId) -> ExprId {
    e(
        a,
        target_ty,
        E::Cast {
            kind,
            src,
            target_ty,
        },
    )
}
fn assign(a: &mut CirArena, op: AssignOp, lhs: ExprId, rhs: ExprId) -> StmtId {
    let id = e(a, a.expr(lhs).ty, E::Assign { op, lhs, rhs });
    a.push_stmt(S::Expr(id), SP)
}
fn local(a: &mut CirArena, ty: Ty, init: ExprId) -> (ExprId, StmtId) {
    let var = a.fresh_temp_var("obj", ty, SP);
    let decl = a.push_stmt(
        S::VarDecl {
            var,
            init: Some(init),
        },
        SP,
    );
    (e(a, ty, E::VarRef(var)), decl)
}
fn scope(a: &mut CirArena, stmts: &[StmtId]) -> StmtId {
    let body = a.push_stmt_slice(stmts);
    a.push_stmt(
        S::Scope {
            body,
            cleanups: CleanupSlice::EMPTY,
        },
        SP,
    )
}
fn stmt_expr(a: &mut CirArena, stmts: &[StmtId], result: ExprId) -> ExprId {
    let body = scope(a, stmts);
    e(
        a,
        a.expr(result).ty,
        E::StmtExpr {
            body,
            result: Some(result),
        },
    )
}
fn list(a: &mut CirArena, ty: Ty, items: &[(InitDesignator, ExprId)]) -> ExprId {
    let elems = a.push_init_elems(
        &items
            .iter()
            .map(|&(designator, value)| InitElem { designator, value })
            .collect::<Vec<_>>(),
    );
    e(a, ty, E::InitList { elems })
}
fn function(
    t: &mut T,
    a: &mut CirArena,
    ret_ty: Ty,
    params: &[VarId],
    body: Option<StmtId>,
) -> (DeclId, ExprId) {
    let name = a.intern_str(&format!("constexpr_{}", a.decls.len()));
    let (sig, func_ty) = t.intern_func(FuncSig {
        ret_ty,
        params: params.iter().map(|&v| a.var(v).ty).collect(),
        is_variadic: false,
    });
    let id = a.push_decl(CirDecl::Function {
        name,
        sig,
        func_ty,
        params: params.to_vec(),
        body,
        exec_space: ExecSpace::Host,
        linkage: Linkage::Internal,
        span: SP,
    });
    (id, e(a, func_ty, E::GlobalRef(id)))
}
fn call(a: &mut CirArena, ty: Ty, callee: ExprId, args: &[ExprId]) -> ExprId {
    let args = a.push_expr_slice(args);
    e(a, ty, E::Call { callee, args })
}

#[test]
fn recursive_checked_cir_frames_and_budget_are_isolated() {
    let mut module = CirModule::default();
    let (a, t) = (&mut module.arena, &mut module.types);
    let param = a.fresh_temp_var("n", T::I32, SP);
    let n = e(a, T::I32, E::VarRef(param));
    let (fact, callee) = function(t, a, T::I32, &[param], None);
    let one = a.int_lit(1, T::I32, SP);
    let small = bin(a, T::BOOL, BinOp::Le, n, one);
    let done = a.push_stmt(S::Return(Some(one)), SP);
    let test = a.push_stmt(
        S::If {
            cond: small,
            then_branch: done,
            else_branch: None,
        },
        SP,
    );
    let pred = bin(a, T::I32, BinOp::Sub, n, one);
    let recurse = call(a, T::I32, callee, &[pred]);
    // Read n *after* returning from the recursive invocation.
    let product = bin(a, T::I32, BinOp::Mul, recurse, n);
    let ret = a.push_stmt(S::Return(Some(product)), SP);
    let root = scope(a, &[test, ret]);
    let CirDecl::Function { body, .. } = a.decl_mut(fact) else {
        unreachable!()
    };
    *body = Some(root);
    TypeChecker::new(t, true).check_module(a).unwrap();
    let snapshot = a.clone();
    let eval = module.const_eval();
    assert_eq!(eval.eval_call(fact, &[V::i32(10)]), Ok(V::i32(3628800)));
    assert_eq!(
        eval.with_step_budget(10).eval_call(fact, &[V::i32(8)]),
        Err(ErrKind::StepLimit)
    );
    assert_eq!(
        eval.eval_call(fact, &[V::i32(13)]),
        Err(ErrKind::SignedOverflow)
    );
    assert_eq!(eval.eval_call(fact, &[V::i32(3)]), Ok(V::i32(6)));
    assert_eq!(module.arena, snapshot);
}

#[test]
fn for_switch_fallthrough_continue_break_and_do_while() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let [zero, one, two, three, four, five, ten] =
        [0, 1, 2, 3, 4, 5, 10].map(|n| a.int_lit(n, T::I32, SP));
    let (x, init_x) = local(a, T::I32, zero);
    let (i, init_i) = local(a, T::I32, zero);
    let cond = bin(a, T::BOOL, BinOp::Lt, i, five);
    let step = unary(a, T::I32, UnaryOp::PostInc, i);
    let skip = a.push_stmt(S::Continue, SP);
    let stop = a.push_stmt(S::Break, SP);
    let plus_ten = assign(a, AssignOp::AddAssign, x, ten);
    let plus_one = assign(a, AssignOp::AddAssign, x, one);
    let arm0 = a.push_stmt_slice(&[plus_ten]);
    let arm1 = a.push_stmt_slice(&[plus_one, stop]);
    let arm2 = a.push_stmt_slice(&[skip]);
    let other = a.push_stmt_slice(&[stop]);
    let cases = a.push_switch_cases(&[
        SwitchCase {
            value: Some(0),
            body: arm0,
        },
        SwitchCase {
            value: Some(1),
            body: arm1,
        },
        SwitchCase {
            value: Some(2),
            body: arm2,
        },
        SwitchCase {
            value: None,
            body: other,
        },
    ]);
    let switch = a.push_stmt(S::Switch { cond: i, cases }, SP);
    let plus_two = assign(a, AssignOp::AddAssign, x, two);
    let body = scope(a, &[switch, plus_two]);
    let for_loop = a.push_stmt(
        S::For {
            init: Some(init_i),
            cond: Some(cond),
            step: Some(step),
            body,
        },
        SP,
    );
    // x = 13 + 3 + 0 + 2 + 2 = 20
    let down = assign(a, AssignOp::SubAssign, x, four);
    let test = bin(a, T::BOOL, BinOp::Gt, x, three);
    let while_loop = a.push_stmt(
        S::While {
            cond: test,
            body: down,
            is_do_while: false,
        },
        SP,
    );
    let once = a.push_stmt(
        S::While {
            cond: zero,
            body: plus_one,
            is_do_while: true,
        },
        SP,
    );
    for (body, want) in [
        (vec![init_x, for_loop], 20),
        (vec![init_x, for_loop, while_loop, once], 1),
    ] {
        let ret = a.push_stmt(S::Return(Some(x)), SP);
        let mut stmts = body;
        stmts.push(ret);
        let root = scope(a, &stmts);
        let (id, _) = function(&mut t, a, T::I32, &[], Some(root));
        assert_eq!(
            CirConstEval::new(&t, a).eval_call(id, &[]),
            Ok(V::i32(want))
        );
    }
}

#[test]
fn constructor_and_pointer_mutator_record_array_and_packed_bitfields() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let array = t.intern_array(T::I32, Some(3));
    let (record, ty) = t
        .register_record(RecordSpec::c_struct(
            Some("R"),
            vec![
                M::field("data", array),
                M::bitfield(Some("s"), T::I32, 3),
                M::bitfield(Some("u"), T::U32, 6),
                M::field("count", T::I32),
            ],
        ))
        .unwrap();
    let ptr = t.intern_ptr(ty);
    let [zero, one, five, seven] = [0, 1, 5, 7].map(|n| a.int_lit(n, T::I32, SP));
    let values = list(a, array, &[(InitDesignator::ArrayIndex(1), five)]);
    let initial = list(
        a,
        ty,
        &[
            (InitDesignator::Field(0), values),
            (InitDesignator::Bitfield(0), seven),
            (InitDesignator::Bitfield(1), five),
            (InitDesignator::Field(1), seven),
        ],
    );
    let ret = a.push_stmt(S::Return(Some(initial)), SP);
    let (_, ctor) = function(&mut t, a, ty, &[], Some(ret));
    let new = call(a, ty, ctor, &[]);
    let (obj, decl) = local(a, ty, new);
    let this = a.fresh_temp_var("this", ptr, SP);
    let base = e(a, ptr, E::VarRef(this));
    let count = e(
        a,
        T::I32,
        E::MemberAccess {
            base,
            record,
            field_idx: 1,
            is_arrow: true,
        },
    );
    let inc = unary(a, T::I32, UnaryOp::PreInc, count);
    let ret = a.push_stmt(S::Return(Some(inc)), SP);
    let (_, mutator) = function(&mut t, a, T::I32, &[this], Some(ret));
    let addr = unary(a, ptr, UnaryOp::AddrOf, obj);
    let result = call(a, T::I32, mutator, &[addr]);
    let (eight, invoke) = local(a, T::I32, result);
    let (index, declare_i) = local(a, T::I32, one);
    let next = unary(a, T::I32, UnaryOp::PostInc, index);
    let data = e(
        a,
        array,
        E::MemberAccess {
            base: obj,
            record,
            field_idx: 0,
            is_arrow: false,
        },
    );
    let elt = e(
        a,
        T::I32,
        E::Subscript {
            base: data,
            index: next,
        },
    );
    let change = assign(a, AssignOp::AddAssign, elt, eight);
    let first = e(
        a,
        T::I32,
        E::Subscript {
            base: data,
            index: zero,
        },
    );
    let save_index = assign(a, AssignOp::Assign, first, index);
    let signed = e(
        a,
        T::I32,
        E::BitfieldAccess {
            base: obj,
            record,
            bitfield_idx: 0,
            is_arrow: false,
        },
    );
    let unsigned = e(
        a,
        T::U32,
        E::BitfieldAccess {
            base: obj,
            record,
            bitfield_idx: 1,
            is_arrow: false,
        },
    );
    let update_s = assign(a, AssignOp::SubAssign, signed, one);
    let large = a.uint_lit(0xff, T::U32, SP);
    let update_u = assign(a, AssignOp::Assign, unsigned, large);
    let root = stmt_expr(
        a,
        &[
            decl, invoke, declare_i, change, save_index, update_s, update_u,
        ],
        obj,
    );
    let eval = CirConstEval::new(&t, a);
    let value = eval.eval_expr(root).unwrap();
    assert_eq!(
        value,
        V::Record {
            record_id: record,
            fields: vec![
                V::Array(vec![V::i32(2), V::i32(13), V::i32(0)]),
                V::i32(-2),
                V::int(63, 32, false),
                V::i32(8)
            ]
        }
    );
    let bytes = eval.eval_initializer(ty, root).unwrap().bytes;
    assert_eq!(bytes.len(), t.size_of(ty) as usize);
    assert_eq!(&bytes[..8], &[2, 0, 0, 0, 13, 0, 0, 0]);
    assert_eq!(&bytes[12..16], &[0xfe, 1, 0, 0]);
    assert_eq!(&bytes[16..20], &8i32.to_le_bytes());
}

#[test]
fn short_circuit_unevaluated_queries_and_scoped_temporary() {
    let t = T::default();
    let a = &mut CirArena::new();
    let one = a.int_lit(1, T::I32, SP);
    let zero = a.int_lit(0, T::I32, SP);
    let ub = bin(a, T::I32, BinOp::Div, one, zero);
    let no = bin(a, T::BOOL, BinOp::LogicalAnd, zero, ub);
    let yes = bin(a, T::BOOL, BinOp::LogicalOr, one, ub);
    let select = e(
        a,
        T::I32,
        E::Select {
            cond: no,
            then_expr: ub,
            else_expr: one,
        },
    );
    let tmp_var = a.fresh_temp_var("saved", T::I32, SP);
    let tmp = e(a, T::I32, E::VarRef(tmp_var));
    let inner = e(
        a,
        T::I32,
        E::LetTmp {
            tmp_var,
            init: zero,
            body: tmp,
        },
    );
    let body = bin(a, T::I32, BinOp::Comma, inner, tmp);
    let root = e(
        a,
        T::I32,
        E::LetTmp {
            tmp_var,
            init: select,
            body,
        },
    );
    let size = e(a, T::U64, E::SizeOfExpr(ub));
    let ev = CirConstEval::new(&t, a);
    assert_eq!(ev.eval_expr(yes), Ok(V::Bool(true)));
    assert_eq!(ev.eval_expr(root), Ok(V::i32(1)));
    assert_eq!(ev.eval_expr(size), Ok(V::int(4, 64, false)));
    assert_eq!(ev.eval_expr(tmp), Err(ErrKind::Uninitialized));
    assert_eq!(ev.eval_expr(ub), Err(ErrKind::DivisionByZero));
}

#[test]
fn exact_integer_widths_signed_overflow_and_unsigned_wrap() {
    let t = T::default();
    let a = &mut CirArena::new();
    for (bits, st, ut) in [
        (8, T::I8, T::U8),
        (16, T::I16, T::U16),
        (32, T::I32, T::U32),
        (64, T::I64, T::U64),
        (128, T::I128, T::U128),
    ] {
        let mask = u128::MAX >> (128 - bits);
        let max = a.uint_lit(mask >> 1, st, SP);
        let min = a.uint_lit(1 << (bits - 1), st, SP);
        let one = a.int_lit(1, st, SP);
        let minus = a.int_lit(-1, st, SP);
        for (op, l, r) in [
            (BinOp::Add, max, one),
            (BinOp::Sub, min, one),
            (BinOp::Mul, min, minus),
            (BinOp::Div, min, minus),
            (BinOp::Rem, min, minus),
        ] {
            let x = bin(a, st, op, l, r);
            assert_eq!(
                CirConstEval::new(&t, a).eval_expr(x),
                Err(ErrKind::SignedOverflow)
            );
        }
        let umax = a.uint_lit(mask, ut, SP);
        let one = a.int_lit(1, ut, SP);
        let wrap = bin(a, ut, BinOp::Add, umax, one);
        let high = bin(a, T::BOOL, BinOp::Gt, umax, one);
        let signed = cast(a, T::I128, CastKind::IntegralExtend, minus);
        let ev = CirConstEval::new(&t, a);
        assert_eq!(ev.eval_expr(wrap), Ok(V::int(0, bits, false)));
        assert_eq!(ev.eval_expr(high), Ok(V::Bool(true)));
        assert_eq!(ev.eval_expr(signed).unwrap().as_i128(), Some(-1));
    }
}

#[test]
fn ieee_arithmetic_complex_projection_conjugation_and_binary128_precision() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    for (bits, elem) in [(32, T::F32), (64, T::F64), (128, T::F128)] {
        let ty = t.intern_complex(bits, FloatFormat::Ieee);
        let [lhs, rhs] = [(3, 4), (1, -2)].map(|(x, y)| {
            let [real, imag] = [x, y].map(|v| {
                let lit = a.int_lit(v, T::I32, SP);
                cast(a, elem, CastKind::IntToFloat, lit)
            });
            e(a, ty, E::ComplexMake { real, imag })
        });
        for (op, re, im) in [
            (BinOp::Add, 4, 2),
            (BinOp::Sub, 2, 6),
            (BinOp::Mul, 11, -2),
            (BinOp::Div, -1, 2),
        ] {
            let z = bin(a, ty, op, lhs, rhs);
            let conj = unary(a, ty, UnaryOp::ComplexConj, z);
            for (op, n) in [(UnaryOp::ComplexReal, re), (UnaryOp::ComplexImag, -im)] {
                let field = unary(a, elem, op, conj);
                let x = cast(a, T::I32, CastKind::FloatToInt, field);
                assert_eq!(CirConstEval::new(&t, a).eval_expr(x), Ok(V::i32(n)));
            }
        }
    }
    let one = 0x3fffu128 << 112;
    let l = e(a, T::F128, E::FloatLit(one + 1));
    let r = e(a, T::F128, E::FloatLit(one));
    let diff = bin(a, T::F128, BinOp::Sub, l, r);
    let eval = CirConstEval::new(&t, a);
    let expected = one - (112 << 112);
    assert_eq!(eval.eval_expr(diff), Ok(V::F128(expected)));
    assert_eq!(
        eval.eval_initializer(T::F128, diff).unwrap().bytes,
        expected.to_le_bytes()
    );
}

#[test]
fn symbol_plus_scaled_addend_string_identity_null_and_nested_relocations() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let array = t.intern_array(T::I32, Some(4));
    let ptr = t.intern_ptr(T::I32);
    let chr = t.intern_ptr(T::I8);
    let (_, ty) = t
        .register_record(RecordSpec::c_struct(
            None,
            vec![
                M::field("tag", T::I32),
                M::field("p", ptr),
                M::field("name", chr),
                M::field("nil", ptr),
            ],
        ))
        .unwrap();
    let name = a.intern_str("table");
    let data = a.push_decl(CirDecl::GlobalVar {
        name,
        ty: array,
        addr_space: AddrSpace::Default,
        init: None,
        is_const: false,
        is_tls: false,
        linkage: Linkage::External,
        align_override: None,
        span: SP,
    });
    let obj = e(a, array, E::GlobalRef(data));
    let first = cast(a, ptr, CastKind::ArrayToPtrDecay, obj);
    let three = a.int_lit(3, T::I64, SP);
    let addr = bin(a, ptr, BinOp::Add, first, three);
    let diff = e(
        a,
        T::I64,
        E::PtrDiff {
            lhs: first,
            rhs: addr,
            stride: 4,
        },
    );
    let bytes = a.push_bytes(b"abcde\0".to_vec());
    let string = e(a, t.intern_array(T::I8, Some(6)), E::StringLit(bytes));
    let decayed = cast(a, chr, CastKind::ArrayToPtrDecay, string);
    let tail = bin(a, chr, BinOp::Add, three, decayed);
    let byte = unary(a, T::I8, UnaryOp::Deref, tail);
    let tag = a.int_lit(42, T::I32, SP);
    let root = list(
        a,
        ty,
        &[
            (InitDesignator::Positional, tag),
            (InitDesignator::Field(1), addr),
            (InitDesignator::Positional, tail),
        ],
    );
    let eval = CirConstEval::new(&t, a);
    assert_eq!(eval.eval_expr(diff).unwrap().as_i128(), Some(-3));
    assert_eq!(eval.eval_expr(byte).unwrap().as_i128(), Some(b'd'.into()));
    assert_eq!(eval.eval_expr(addr), Ok(V::Global(data, 12)));
    assert_eq!(eval.eval_expr(tail), Ok(V::StringLit(bytes, 3)));
    let init = eval.eval_initializer(ty, root).unwrap();
    assert_eq!(init.bytes.len(), 32);
    assert_eq!(init.bytes[0], 42);
    assert!(init.bytes[1..].iter().all(|&x| x == 0));
    assert_eq!(
        init.relocs,
        [
            CirConstReloc {
                offset: 8,
                target: CirRelocTarget::Global(data),
                addend: 12
            },
            CirConstReloc {
                offset: 16,
                target: CirRelocTarget::StringLit(bytes),
                addend: 3
            }
        ]
    );
}

#[test]
fn pure_builtins_and_nonexecuting_constant_p() {
    use BuiltinId::*;
    let t = T::default();
    let a = &mut CirArena::new();
    for (id, n, want) in [
        (Clz, 4, 29),
        (Ctz, 16, 4),
        (Popcount, 0x1234, 5),
        (Clzll, 4, 61),
        (Ctzll, 1 << 50, 50),
        (Popcountll, u64::MAX, 64),
        (Bswap16, 0x1234, 0x3412),
        (Bswap32, 1, 1 << 24),
        (Bswap64, 2, 2 << 56),
        (ConstantP, 42, 1),
    ] {
        let arg = a.uint_lit(n.into(), T::U64, SP);
        let args = a.push_expr_slice(&[arg]);
        let x = e(a, T::U64, E::Builtin(id, args));
        assert_eq!(
            CirConstEval::new(&t, a).eval_expr(x),
            Ok(V::int(want, 64, false))
        );
    }
    for (id, ty, v, want) in [
        (Fabsf, T::F32, a.f32_lit(-1.25, SP), V::F32(1.25)),
        (Fabs, T::F64, a.f64_lit(-2.5, SP), V::F64(2.5)),
    ] {
        let args = a.push_expr_slice(&[v]);
        let x = e(a, ty, E::Builtin(id, args));
        assert_eq!(CirConstEval::new(&t, a).eval_expr(x), Ok(want));
    }
    let trap = e(a, T::VOID, E::Builtin(Trap, ExprSlice::EMPTY));
    let args = a.push_expr_slice(&[trap]);
    let probe = e(a, T::I32, E::Builtin(ConstantP, args));
    let eval = CirConstEval::new(&t, a);
    assert!(eval.eval_expr(trap).is_err());
    assert_eq!(eval.eval_expr(probe), Ok(V::i32(0)));
}

#[test]
fn out_of_bounds_volatile_uninitialized_escape_and_budget_diagnostics() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let array = t.intern_array(T::I32, Some(2));
    let obj = list(a, array, &[]);
    for n in [-1, 2] {
        let index = a.int_lit(n, T::I32, SP);
        let x = e(a, T::I32, E::Subscript { base: obj, index });
        assert_eq!(
            CirConstEval::new(&t, a).eval_expr(x),
            Err(ErrKind::OutOfBounds)
        );
    }
    let one = a.int_lit(1, T::I32, SP);
    let (x, decl) = local(a, T::I32, one);
    let ptr = unary(a, t.intern_ptr(T::I32), UnaryOp::AddrOf, x);
    let leak = stmt_expr(a, &[decl], ptr);
    let (v, decl) = local(a, t.intern_qualified(T::I32, TypeQuals::VOLATILE), one);
    let volatile = stmt_expr(a, &[decl], v);
    let empty = scope(a, &[]);
    let forever = a.push_stmt(
        S::For {
            init: None,
            cond: None,
            step: None,
            body: empty,
        },
        SP,
    );
    let infinite = stmt_expr(a, &[forever], one);
    let (id, func) = function(&mut t, a, T::I32, &[], None);
    let recurse = call(a, T::I32, func, &[]);
    let ret = a.push_stmt(S::Return(Some(recurse)), SP);
    let CirDecl::Function { body, .. } = a.decl_mut(id) else {
        unreachable!()
    };
    *body = Some(ret);
    let ev = CirConstEval::new(&t, a);
    assert!(ev.eval_expr(leak).is_err());
    assert!(ev.eval_expr(volatile).is_err());
    assert_eq!(ev.eval_expr(x), Err(ErrKind::Uninitialized));
    assert_eq!(
        ev.with_step_budget(30).eval_expr(infinite),
        Err(ErrKind::StepLimit)
    );
    assert_eq!(
        ev.with_step_budget(30).eval_expr(recurse),
        Err(ErrKind::StepLimit)
    );
    assert_eq!(ev.eval_expr(recurse), Err(ErrKind::RecursionLimit));
}

#[test]
fn reference_arguments_alias_the_caller_and_one_past_is_not_an_lvalue() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let reference = t.intern_ref(T::I32, false);
    let param = a.fresh_temp_var("ref", reference, SP);
    let x = e(a, T::I32, E::VarRef(param));
    let inc = unary(a, T::I32, UnaryOp::PostInc, x);
    let body = a.push_stmt(S::Return(Some(inc)), SP);
    let (_, bump) = function(&mut t, a, T::I32, &[param], Some(body));
    let array = t.intern_array(T::I32, Some(2));
    let init = list(a, array, &[]);
    let (data, decl) = local(a, array, init);
    let ptr = t.intern_ptr(T::I32);
    let base = cast(a, ptr, CastKind::ArrayToPtrDecay, data);
    let one = a.int_lit(1, T::I32, SP);
    let two = a.int_lit(2, T::I32, SP);
    let last = e(a, T::I32, E::Subscript { base, index: one });
    let end = e(a, T::I32, E::Subscript { base, index: two });
    let invoke = call(a, T::I32, bump, &[last]);
    let stmt = a.push_stmt(S::Expr(invoke), SP);
    let value = stmt_expr(a, &[decl, stmt], last);
    let past = unary(a, ptr, UnaryOp::AddrOf, end);
    let dist = e(
        a,
        T::I64,
        E::PtrDiff {
            lhs: past,
            rhs: base,
            stride: 4,
        },
    );
    let distance = stmt_expr(a, &[decl], dist);
    let bad = assign(a, AssignOp::Assign, end, one);
    let write = stmt_expr(a, &[decl, bad], last);
    let read = stmt_expr(a, &[decl], end);
    let ev = CirConstEval::new(&t, a);
    assert_eq!(ev.eval_expr(value), Ok(V::i32(1)));
    assert_eq!(ev.eval_expr(distance).unwrap().as_i128(), Some(2));
    assert_eq!(ev.eval_expr(write), Err(ErrKind::OutOfBounds));
    assert_eq!(ev.eval_expr(read), Err(ErrKind::OutOfBounds));
}

#[test]
fn packed_64_bit_initializer_straddles_nine_bytes_without_touching_neighbors() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let mut spec = RecordSpec::c_struct(
        None,
        vec![
            M::bitfield(Some("lo"), T::U8, 7),
            M::bitfield(Some("word"), T::U64, 64),
            M::bitfield(Some("hi"), T::U8, 1),
        ],
    );
    spec.packed = true;
    let (_, ty) = t.register_record(spec).unwrap();
    let word = 0x1234_5678_9abc_def0u128;
    let args = [(0x55, T::U8), (word, T::U64), (1, T::U8)]
        .map(|(n, t)| (InitDesignator::Positional, a.uint_lit(n, t, SP)));
    let root = list(a, ty, &args);
    let image = CirConstEval::new(&t, a).eval_initializer(ty, root).unwrap();
    assert_eq!(
        image.bytes,
        &((1u128 << 71) | (word << 7) | 0x55).to_le_bytes()[..9]
    );
}

#[test]
fn every_compound_assignment_uses_the_promoted_value_then_converts_for_store() {
    use AssignOp::*;
    let t = T::default();
    let a = &mut CirArena::new();
    for (op, want) in [
        (Assign, 3),
        (AddAssign, 23),
        (SubAssign, 17),
        (MulAssign, 60),
        (DivAssign, 6),
        (RemAssign, 2),
        (BitAndAssign, 0),
        (BitOrAssign, 23),
        (BitXorAssign, 23),
        (ShlAssign, 160),
        (ShrAssign, 2),
    ] {
        let initial = a.int_lit(20, T::U8, SP);
        let three = a.int_lit(3, T::I32, SP);
        let (x, decl) = local(a, T::U8, initial);
        let change = assign(a, op, x, three);
        let root = stmt_expr(a, &[decl, change], x);
        assert_eq!(
            CirConstEval::new(&t, a).eval_expr(root),
            Ok(V::int(want, 8, false)),
            "{op:?}"
        );
    }
    let initial = a.uint_lit(255, T::U8, SP);
    let (x, decl) = local(a, T::U8, initial);
    let incr = unary(a, T::U8, UnaryOp::PreInc, x);
    let args = a.push_expr_slice(&[incr]);
    let probe = e(a, T::I32, E::Builtin(BuiltinId::ConstantP, args));
    let statement = a.push_stmt(S::Expr(probe), SP);
    let root = stmt_expr(a, &[decl, statement], x);
    let rollover = stmt_expr(a, &[decl], incr);
    let eval = CirConstEval::new(&t, a);
    assert_eq!(eval.eval_expr(root), Ok(V::int(255, 8, false)));
    assert_eq!(eval.eval_expr(rollover), Ok(V::int(0, 8, false)));
}

#[test]
fn assigning_a_union_bitfield_switches_the_active_member() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let (record, ty) = t
        .register_record(RecordSpec::c_union(
            None,
            vec![
                M::bitfield(Some("u"), T::U32, 5),
                M::bitfield(Some("s"), T::I32, 3),
            ],
        ))
        .unwrap();
    let five = a.int_lit(5, T::I32, SP);
    let init = list(a, ty, &[(InitDesignator::Positional, five)]);
    let (base, decl) = local(a, ty, init);
    let [u, s] = [(0, T::U32), (1, T::I32)].map(|(bitfield_idx, ty)| {
        e(
            a,
            ty,
            E::BitfieldAccess {
                base,
                record,
                bitfield_idx,
                is_arrow: false,
            },
        )
    });
    let write = assign(a, AssignOp::Assign, s, five);
    let inactive = stmt_expr(a, &[decl, write], u);
    let active = stmt_expr(a, &[decl, write], s);
    let object = stmt_expr(a, &[decl, write], base);
    let ev = CirConstEval::new(&t, a);
    assert_eq!(ev.eval_expr(active), Ok(V::i32(-3)));
    assert_eq!(ev.eval_expr(inactive), Err(ErrKind::Uninitialized));
    assert_eq!(ev.eval_initializer(ty, object).unwrap().bytes, [5, 0, 0, 0]);
}

#[test]
fn a_saved_one_past_pointer_must_not_alias_the_next_struct_member() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let array = t.intern_array(T::I32, Some(2));
    let ptr = t.intern_ptr(T::I32);
    let (record, ty) = t
        .register_record(RecordSpec::c_struct(
            None,
            vec![M::field("arr", array), M::field("next", T::I32)],
        ))
        .unwrap();
    let zero = list(a, ty, &[]);
    let (obj, decl) = local(a, ty, zero);
    let arr = e(
        a,
        array,
        E::MemberAccess {
            base: obj,
            record,
            field_idx: 0,
            is_arrow: false,
        },
    );
    let base = cast(a, ptr, CastKind::ArrayToPtrDecay, arr);
    let [one, two] = [1, 2].map(|n| a.int_lit(n, T::I32, SP));
    let end = e(a, T::I32, E::Subscript { base, index: two });
    let addr = unary(a, ptr, UnaryOp::AddrOf, end);
    let (saved, save) = local(a, ptr, addr);
    let past = unary(a, T::I32, UnaryOp::Deref, saved);
    let store = assign(a, AssignOp::Assign, past, one);
    let read = stmt_expr(a, &[decl, save], past);
    let write = stmt_expr(a, &[decl, save, store], one);
    let back = bin(a, ptr, BinOp::Sub, saved, one);
    let last = unary(a, T::I32, UnaryOp::Deref, back);
    let valid = stmt_expr(a, &[decl, save], last);
    let distance = e(
        a,
        T::I64,
        E::PtrDiff {
            lhs: saved,
            rhs: base,
            stride: 4,
        },
    );
    let diff = stmt_expr(a, &[decl, save], distance);
    let beyond = bin(a, ptr, BinOp::Add, saved, one);
    let bad = bin(a, T::I32, BinOp::Comma, beyond, one);
    let out = stmt_expr(a, &[decl, save], bad);
    let before = bin(a, ptr, BinOp::Sub, base, one);
    let negative = bin(a, T::I32, BinOp::Comma, before, one);
    let underflow = stmt_expr(a, &[decl], negative);
    let ev = CirConstEval::new(&t, a);
    assert_eq!(ev.eval_expr(valid), Ok(V::i32(0)));
    assert_eq!(ev.eval_expr(diff).unwrap().as_i128(), Some(2));
    for root in [read, write, out, underflow] {
        assert_eq!(ev.eval_expr(root), Err(ErrKind::OutOfBounds));
    }
}

#[test]
fn assigning_an_ordinary_union_member_deactivates_the_bitfield() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let (record, ty) = t
        .register_record(RecordSpec::c_union(
            None,
            vec![
                M::bitfield(Some("flag"), T::U32, 1),
                M::field("word", T::U32),
            ],
        ))
        .unwrap();
    let init = list(a, ty, &[]);
    let (base, decl) = local(a, ty, init);
    let word = e(
        a,
        T::U32,
        E::MemberAccess {
            base,
            record,
            field_idx: 0,
            is_arrow: false,
        },
    );
    let one = a.uint_lit(1, T::U32, SP);
    let store = assign(a, AssignOp::Assign, word, one);
    let value = stmt_expr(a, &[decl, store], base);
    let ev = CirConstEval::new(&t, a);
    assert_eq!(
        ev.eval_expr(value),
        Ok(V::Record {
            record_id: record,
            fields: vec![V::Uninit, V::int(1, 32, false)]
        })
    );
}

#[test]
fn local_algebraic_folding_preserves_volatile_and_atomic_reads() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    for q in [TypeQuals::VOLATILE, TypeQuals::ATOMIC] {
        let ty = t.intern_qualified(T::I32, q);
        let var = a.fresh_temp_var("observable", ty, SP);
        let obj = e(a, ty, E::VarRef(var));
        let read = cast(a, T::I32, CastKind::LValueToRValue, obj);
        let zero = a.int_lit(0, T::I32, SP);
        for op in [BinOp::Mul, BinOp::BitAnd, BinOp::Comma] {
            let root = bin(a, T::I32, op, read, zero);
            let result = ConstFoldPass::new(&t).fold_expr(a, root);
            assert_eq!(result, root, "{op:?} {q:?}");
        }
    }
}

#[test]
fn one_past_an_array_of_records_is_not_a_base_for_the_first_member() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let (record, ty) = t
        .register_record(RecordSpec::c_struct(None, vec![M::field("first", T::I32)]))
        .unwrap();
    let array = t.intern_array(ty, Some(1));
    let name = a.intern_str("data");
    let g = a.push_decl(CirDecl::GlobalVar {
        name,
        ty: array,
        addr_space: AddrSpace::Default,
        init: None,
        is_const: false,
        is_tls: false,
        linkage: Linkage::Internal,
        align_override: None,
        span: SP,
    });
    let obj = e(a, array, E::GlobalRef(g));
    let base = cast(a, t.intern_ptr(ty), CastKind::ArrayToPtrDecay, obj);
    let index = a.int_lit(1, T::I32, SP);
    let past = e(a, ty, E::Subscript { base, index });
    let addr = unary(a, t.intern_ptr(ty), UnaryOp::AddrOf, past);
    let member = e(
        a,
        T::I32,
        E::MemberAccess {
            base: past,
            record,
            field_idx: 0,
            is_arrow: false,
        },
    );
    let invalid = unary(a, t.intern_ptr(T::I32), UnaryOp::AddrOf, member);
    let ev = CirConstEval::new(&t, a);
    assert_eq!(ev.eval_expr(addr), Ok(V::Global(g, 4)));
    assert_eq!(ev.eval_expr(invalid), Err(ErrKind::OutOfBounds));
}

#[test]
fn overlapping_union_members_do_not_alias_via_saved_addresses() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let (record, ty) = t
        .register_record(RecordSpec::c_union(
            None,
            vec![M::field("x", T::I32), M::field("y", T::I32)],
        ))
        .unwrap();
    let init = list(a, ty, &[]);
    let (base, decl) = local(a, ty, init);
    let [x, y] = [0, 1].map(|field_idx| {
        e(
            a,
            T::I32,
            E::MemberAccess {
                base,
                record,
                field_idx,
                is_arrow: false,
            },
        )
    });
    let ptr = t.intern_ptr(T::I32);
    let addr = unary(a, ptr, UnaryOp::AddrOf, y);
    let (saved, save) = local(a, ptr, addr);
    let indirect = unary(a, T::I32, UnaryOp::Deref, saved);
    let one = a.int_lit(1, T::I32, SP);
    let store = assign(a, AssignOp::Assign, indirect, one);
    let inactive = stmt_expr(a, &[decl, save], indirect);
    let active = stmt_expr(a, &[decl, save, store], y);
    let old = stmt_expr(a, &[decl, save, store], x);
    let ev = CirConstEval::new(&t, a);
    assert_eq!(ev.eval_expr(inactive), Err(ErrKind::Uninitialized));
    assert_eq!(ev.eval_expr(active), Ok(V::i32(1)));
    assert_eq!(ev.eval_expr(old), Err(ErrKind::Uninitialized));
}

#[test]
fn decay_of_a_row_retains_its_own_array_bound() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let row = t.intern_array(T::I32, Some(2));
    let matrix = t.intern_array(row, Some(2));
    let ptr = t.intern_ptr(T::I32);
    let init = list(a, matrix, &[]);
    let (base, decl) = local(a, matrix, init);
    let rows = cast(a, t.intern_ptr(row), CastKind::ArrayToPtrDecay, base);
    let [zero, two] = [0, 2].map(|n| a.int_lit(n, T::I32, SP));
    let first = e(
        a,
        row,
        E::Subscript {
            base: rows,
            index: zero,
        },
    );
    let data = cast(a, ptr, CastKind::ArrayToPtrDecay, first);
    let end = bin(a, ptr, BinOp::Add, data, two);
    let invalid = unary(a, T::I32, UnaryOp::Deref, end);
    let read = stmt_expr(a, &[decl], invalid);
    let ev = CirConstEval::new(&t, a);
    assert_eq!(ev.eval_expr(read), Err(ErrKind::OutOfBounds));
}

#[test]
fn writing_a_nested_bitfield_starts_the_new_union_member_lifetime() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let (inner, bit_ty) = t
        .register_record(RecordSpec::c_struct(
            None,
            vec![M::bitfield(Some("value"), T::I32, 4)],
        ))
        .unwrap();
    let (record, ty) = t
        .register_record(RecordSpec::c_union(
            None,
            vec![M::field("word", T::U32), M::field("bits", bit_ty)],
        ))
        .unwrap();
    let init = list(a, ty, &[]);
    let (base, decl) = local(a, ty, init);
    let bits = e(
        a,
        bit_ty,
        E::MemberAccess {
            base,
            record,
            field_idx: 1,
            is_arrow: false,
        },
    );
    let field = e(
        a,
        T::I32,
        E::BitfieldAccess {
            base: bits,
            record: inner,
            bitfield_idx: 0,
            is_arrow: false,
        },
    );
    let val = a.int_lit(14, T::I32, SP);
    let store = assign(a, AssignOp::Assign, field, val);
    let result = stmt_expr(a, &[decl, store], field);
    assert_eq!(CirConstEval::new(&t, a).eval_expr(result), Ok(V::i32(-2)));
}

#[test]
fn unevaluated_faults_cost_no_steps_and_do_not_prevent_folding() {
    let t = T::default();
    let a = &mut CirArena::new();
    let [zero, one, answer, max] = [0, 1, 42, i32::MAX].map(|n| a.int_lit(n.into(), T::I32, SP));
    let div = bin(a, T::I32, BinOp::Div, one, zero);
    let overflow = bin(a, T::I32, BinOp::Add, max, one);
    let and = bin(a, T::I32, BinOp::LogicalAnd, zero, div);
    let or = bin(a, T::I32, BinOp::LogicalOr, one, overflow);
    let select = e(
        a,
        T::I32,
        E::Select {
            cond: one,
            then_expr: answer,
            else_expr: div,
        },
    );
    let size = e(a, T::U64, E::SizeOfExpr(div));
    for (id, value, steps) in [
        (and, V::i32(0), 2),
        (or, V::i32(1), 2),
        (select, V::i32(42), 3),
        (size, V::int(4, 64, false), 1),
    ] {
        let ev = CirConstEval::new(&t, a);
        assert_eq!(
            ev.with_step_budget(steps - 1).eval_expr(id),
            Err(ErrKind::StepLimit)
        );
        assert_eq!(ev.with_step_budget(steps).eval_expr(id), Ok(value.clone()));
        let folded = ConstFoldPass::new(&t).fold_expr(a, id);
        assert_eq!(
            CirConstEval::new(&t, a)
                .with_step_budget(1)
                .eval_expr(folded),
            Ok(value)
        );
    }
    let ev = CirConstEval::new(&t, a);
    assert_eq!(ev.eval_expr(div), Err(ErrKind::DivisionByZero));
    assert_eq!(ev.eval_expr(overflow), Err(ErrKind::SignedOverflow));
}

#[test]
fn switch_break_in_while_and_continue_in_for_have_distinct_destinations() {
    let t = T::default();
    let a = &mut CirArena::new();
    let [zero, one, three] = [0, 1, 3].map(|n| a.int_lit(n, T::I32, SP));
    let (i, init) = local(a, T::I32, zero);
    let (count, start) = local(a, T::I32, zero);
    let cond = bin(a, T::BOOL, BinOp::Lt, i, three);
    let step = unary(a, T::I32, UnaryOp::PostInc, i);
    let stop = a.push_stmt(S::Break, SP);
    let skip = a.push_stmt(S::Continue, SP);
    let inc = assign(a, AssignOp::AddAssign, count, one);
    let next = a.push_stmt(S::Expr(step), SP);
    for is_for in [false, true] {
        let body = a.push_stmt_slice(&[if is_for { skip } else { stop }]);
        let cases = a.push_switch_cases(&[SwitchCase {
            value: Some(1),
            body,
        }]);
        let switch = a.push_stmt(S::Switch { cond: i, cases }, SP);
        let loop_stmt = if is_for {
            let body = scope(a, &[switch, inc]);
            a.push_stmt(
                S::For {
                    init: None,
                    cond: Some(cond),
                    step: Some(step),
                    body,
                },
                SP,
            )
        } else {
            let body = scope(a, &[switch, inc, next]);
            a.push_stmt(
                S::While {
                    cond,
                    body,
                    is_do_while: false,
                },
                SP,
            )
        };
        let root = stmt_expr(a, &[init, start, loop_stmt], count);
        let ev = CirConstEval::new(&t, a);
        assert_eq!(
            ev.with_step_budget(15).eval_expr(root),
            Err(ErrKind::StepLimit)
        );
        assert_eq!(
            ev.with_step_budget(100).eval_expr(root),
            Ok(V::i32(if is_for { 2 } else { 3 }))
        );
    }
}

#[test]
fn shared_bitfield_unit_and_zero_width_barrier_match_assignment_bytes() {
    for cfg in [
        TargetLayoutConfig::aapcs64(),
        TargetLayoutConfig::sysv_amd64(),
    ] {
        let mut t = T::new(cfg);
        let a = &mut CirArena::new();
        let (record, ty) = t
            .register_record(RecordSpec::c_struct(
                None,
                vec![
                    M::bitfield(Some("lo"), T::I32, 5),
                    M::bitfield(Some("mid"), T::U32, 9),
                    M::bitfield(None, T::U32, 0),
                    M::bitfield(Some("hi"), T::I32, 3),
                ],
            ))
            .unwrap();
        let values = [0x33, -2, 15].map(|n| a.int_lit(n, T::I32, SP));
        let direct = list(a, ty, &values.map(|x| (InitDesignator::Positional, x)));
        let empty = list(a, ty, &[]);
        let (base, decl) = local(a, ty, empty);
        let mut body = vec![decl];
        for (idx, (ty, rhs)) in [T::I32, T::U32, T::I32].into_iter().zip(values).enumerate() {
            let lhs = e(
                a,
                ty,
                E::BitfieldAccess {
                    base,
                    record,
                    bitfield_idx: idx as u32,
                    is_arrow: false,
                },
            );
            body.push(assign(a, AssignOp::Assign, lhs, rhs));
        }
        let assigned = stmt_expr(a, &body, base);
        let ev = CirConstEval::new(&t, a);
        for root in [assigned, direct] {
            assert_eq!(
                ev.eval_expr(root),
                Ok(V::Record {
                    record_id: record,
                    fields: vec![V::i32(-13), V::int(510, 32, false), V::i32(-1)]
                })
            );
            assert_eq!(
                ev.eval_initializer(ty, root).unwrap().bytes,
                [0xd3, 0x3f, 0, 0, 7, 0, 0, 0]
            );
        }
    }
}

#[test]
fn binary128_ties_subnormals_nan_and_signed_zero_through_typed_cir() {
    use BinOp::*;
    let t = T::default();
    let a = &mut CirArena::new();
    const U: u128 = 1 << 112;
    const SIGN: u128 = 1 << 127;
    let one = 0x3fff * U;
    let half_ulp = one - 113 * U;
    let nan = 0x7fff * U + U / 2 + 1;
    for (op, x, y, expected) in [
        (Add, one, half_ulp - 1, one),
        (Add, one, half_ulp, one),
        (Add, one, half_ulp + 1, one + 1),
        (Add, one + 1, half_ulp, one + 2),
        (Sub, U, U - 1, 1),
        (Add, U - 1, 1, U),
        (Div, 1, one + U, 0),
        (Div, 3, one + U, 2),
        (Mul, SIGN | 1, one - U, SIGN),
        (Mul, SIGN, one, SIGN),
        (Div, SIGN, SIGN | one, 0),
        (Add, SIGN, SIGN, SIGN),
    ] {
        let [x, y] = [x, y].map(|raw| e(a, T::F128, E::FloatLit(raw)));
        let result = bin(a, T::F128, op, x, y);
        let ev = CirConstEval::new(&t, a);
        assert_eq!(ev.eval_expr(result), Ok(V::F128(expected)));
        assert_eq!(
            ev.eval_initializer(T::F128, result).unwrap().bytes,
            expected.to_le_bytes()
        );
    }
    let [q, x, pos, neg] = [nan, one, 0, SIGN].map(|raw| e(a, T::F128, E::FloatLit(raw)));
    for (op, l, r, want) in [
        (Eq, q, q, false),
        (Ne, q, q, true),
        (Lt, q, x, false),
        (Le, x, q, false),
        (Gt, q, x, false),
        (Ge, x, q, false),
        (Eq, pos, neg, true),
    ] {
        let result = bin(a, T::BOOL, op, l, r);
        assert_eq!(
            CirConstEval::new(&t, a).eval_expr(result),
            Ok(V::Bool(want))
        );
    }
}

#[test]
fn binary128_integer_boundary_rounding_and_overflow() {
    let t = T::default();
    let a = &mut CirArena::new();
    let pow = |exp: u128| (0x3fff + exp) << 112;
    let sign = 1u128 << 127;
    for (ty, n, bits) in [
        (T::I128, sign, sign | pow(127)),
        (T::I128, sign - 1, pow(127)),
        (T::U128, u128::MAX, pow(128)),
        (T::U128, sign + 16384, pow(127)),
        (T::U128, sign + 16385, pow(127) + 1),
        (T::U128, sign + 49152, pow(127) + 2),
    ] {
        let n = a.uint_lit(n, ty, SP);
        let fp = cast(a, T::F128, CastKind::IntToFloat, n);
        assert_eq!(CirConstEval::new(&t, a).eval_expr(fp), Ok(V::F128(bits)));
    }
    for (ty, bits, want) in [
        (T::I128, sign | pow(127), Some(sign)),
        (T::I128, pow(127), None),
        (T::I128, sign | (pow(127) + 1), None),
        (T::U128, pow(128), None),
        (T::U128, pow(128) - 1, Some(u128::MAX - 32767)),
        (T::U128, sign | (pow(0) - 1), Some(0)),
        (T::U128, sign | pow(0), None),
        (T::I128, 0x7fff << 112, None),
        (T::U128, (0x7fff << 112) | 1, None),
    ] {
        let fp = e(a, T::F128, E::FloatLit(bits));
        let result = cast(a, ty, CastKind::FloatToInt, fp);
        assert_eq!(
            CirConstEval::new(&t, a).eval_expr(result),
            want.map(|raw| V::int(raw, 128, ty == T::I128))
                .ok_or(ErrKind::SignedOverflow)
        );
    }
}

#[test]
fn arithmetic_on_a_pointer_to_an_expired_array_is_rejected() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let array = t.intern_array(T::I32, Some(1));
    let ptr = t.intern_ptr(T::I32);
    let init = list(a, array, &[]);
    let (data, decl) = local(a, array, init);
    let first = cast(a, ptr, CastKind::ArrayToPtrDecay, data);
    let expired = stmt_expr(a, &[decl], first);
    let one = a.int_lit(1, T::I32, SP);
    let next = bin(a, ptr, BinOp::Add, expired, one);
    let hidden = bin(a, T::I32, BinOp::Comma, next, one);
    let ev = CirConstEval::new(&t, a);
    assert!(ev.eval_expr(expired).is_err());
    assert_eq!(ev.eval_expr(hidden), Err(ErrKind::OutOfBounds));
}

#[test]
fn absolute_integer_addresses_cannot_be_folded_as_unscaled_integer_addition() {
    let mut t = T::default();
    let a = &mut CirArena::new();
    let ptr = t.intern_ptr(T::I32);
    let raw = a.int_lit(0x1000, T::I64, SP);
    let p = cast(a, ptr, CastKind::IntToPtr, raw);
    let one = a.int_lit(1, T::I64, SP);
    let add = bin(a, ptr, BinOp::Add, p, one);
    let ev = CirConstEval::new(&t, a);
    // No enclosing object or valid bounds are known for this address.
    assert!(matches!(ev.eval_expr(add), Err(ErrKind::NotConstant(_))));
}

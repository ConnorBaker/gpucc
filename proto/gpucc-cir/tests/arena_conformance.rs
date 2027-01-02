#![forbid(unsafe_code)]

use gpucc_cir::*;
use gpucc_cir::{CirExprKind as E, CirStmtKind as St, CirTypeTable as T};

const S: Span = Span::DUMMY;

#[test]
fn compaction_relocates_all_side_pools_and_preserves_shared_edges() {
    let mut a = CirArena::new();
    let mut t = T::default();
    let (sig, func_ty) = t.intern_func(FuncSig {
        ret_ty: T::I32,
        params: vec![],
        is_variadic: false,
    });
    // Force an offset change in every index space rebuilt by compaction. In-bounds
    // stale handles are as bad as dangling ones, so check targets, not just lengths.
    for i in 0..24 {
        a.intern_str(&format!("dead{i}"));
        a.push_bytes(vec![0]);
        let dead = a.int_lit(-1, T::I32, S);
        let stmt = a.push_stmt(St::Break, S);
        a.push_expr_slice(&[dead]);
        let body = a.push_stmt_slice(&[stmt]);
        a.push_init_elems(&[InitElem {
            designator: InitDesignator::Positional,
            value: dead,
        }]);
        a.push_switch_cases(&[SwitchCase { value: None, body }]);
        a.push_catch_clauses(&[CatchClause {
            catch_ty: None,
            catch_var: None,
            body: stmt,
        }]);
        a.push_cleanup_slice(&[CleanupAction::UnwindLandingPad { handler: stmt }]);
        a.push_shuffle_mask(&[-1]);
    }
    let v = a.fresh_temp_var("v", T::I32, S);
    let name = a.intern_str("function");
    let custom = a.intern_str("custom");
    let bytes = a.push_bytes(b"live".to_vec());
    let string = a.push_untyped_expr(E::StringLit(bytes), S);
    let literal = a.int_lit(42, T::I32, S);
    let mask = a.push_shuffle_mask(&[1, 0]);
    let shuffle = a.push_untyped_expr(
        E::VectorShuffle {
            lhs: literal,
            rhs: literal,
            mask,
        },
        S,
    );
    let extra = a.push_expr_slice(&[string, shuffle]);
    let builtin = a.push_untyped_expr(E::Builtin(BuiltinId::Custom(custom), extra), S);
    let elems = a.push_init_elems(&[
        InitElem {
            designator: InitDesignator::ArrayIndex(7),
            value: literal,
        },
        InitElem {
            designator: InitDesignator::Bitfield(3),
            value: builtin,
        },
    ]);
    let list = a.push_untyped_expr(E::InitList { elems }, S);
    let callee = a.push_untyped_expr(E::GlobalRef(DeclId(0)), S);
    let args = a.push_expr_slice(&[list, builtin]);
    let call = a.push_untyped_expr(E::Call { callee, args }, S);
    let ret = a.push_stmt(St::Return(Some(call)), S);
    let handler = a.push_stmt(St::Throw(Some(literal)), S);
    let cases_body = a.push_stmt_slice(&[ret]);
    let cases = a.push_switch_cases(&[SwitchCase {
        value: Some(123),
        body: cases_body,
    }]);
    let switch = a.push_stmt(
        St::Switch {
            cond: literal,
            cases,
        },
        S,
    );
    let catches = a.push_catch_clauses(&[CatchClause {
        catch_ty: Some(T::I32),
        catch_var: Some(v),
        body: handler,
    }]);
    let attempt = a.push_stmt(
        St::TryCatch {
            try_body: switch,
            catches,
        },
        S,
    );
    let body = a.push_stmt_slice(&[attempt]);
    let cleanups = a.push_cleanup_slice(&[
        CleanupAction::UnwindLandingPad { handler },
        CleanupAction::AttrCleanup {
            var: v,
            cleanup_fn: DeclId(0),
        },
    ]);
    let scope = a.push_stmt(St::Scope { body, cleanups }, S);
    let decl = a.push_decl(CirDecl::Function {
        name,
        sig,
        func_ty,
        params: vec![],
        body: Some(scope),
        exec_space: ExecSpace::Host,
        linkage: Linkage::Internal,
        span: S,
    });
    let global = a.intern_str("global");
    let gd = a.push_decl(CirDecl::GlobalVar {
        name: global,
        ty: T::I32,
        addr_space: AddrSpace::Default,
        init: Some(literal),
        is_const: true,
        is_tls: false,
        linkage: Linkage::Internal,
        align_override: None,
        span: S,
    });
    // This function exercises every relocation pool, including a self-edge,
    // custom builtin name and byte literal. With only that root, extraction
    // and merge must be identical to ordinary compaction of the same graph.
    let (isolated, roots) = NanopassPipeline::new()
        .run_module_parallel(&t, &a, &[decl], &gpucc_algebra::SequentialBackend)
        .unwrap();
    let mut one = a.clone();
    one.decls.truncate(1);
    assert_eq!(roots, [decl]);
    assert_eq!(isolated, compact_arena(&one));

    let mut c = compact_arena(&a);
    assert_eq!((c.exprs.len(), c.stmts.len()), (7, 5));
    let CirDecl::GlobalVar {
        init: Some(lit), ..
    } = *c.decl(gd)
    else {
        panic!()
    };
    assert_eq!(c.expr(lit).kind, E::IntLit(42));
    let CirDecl::Function {
        body: Some(root),
        name,
        ..
    } = *c.decl(decl)
    else {
        panic!()
    };
    assert_eq!(c.get_str(name), "function");
    let St::Scope { body, cleanups } = c.stmt(root).kind else {
        panic!()
    };
    let [
        CleanupAction::UnwindLandingPad { handler },
        CleanupAction::AttrCleanup { var, cleanup_fn },
    ] = *c.get_cleanup_slice(cleanups)
    else {
        panic!()
    };
    assert_eq!((var, cleanup_fn), (v, decl));
    assert_eq!(c.stmt(handler).kind, St::Throw(Some(lit)));
    let St::TryCatch { try_body, catches } = c.stmt(c.get_stmt_slice(body)[0]).kind else {
        panic!()
    };
    assert_eq!(
        c.get_catch_clauses(catches),
        &[CatchClause {
            catch_ty: Some(T::I32),
            catch_var: Some(v),
            body: handler
        }]
    );
    let St::Switch { cond, cases } = c.stmt(try_body).kind else {
        panic!()
    };
    let case = c.get_switch_cases(cases)[0];
    assert_eq!((cond, case.value), (lit, Some(123)));
    let St::Return(Some(call)) = c.stmt(c.get_stmt_slice(case.body)[0]).kind else {
        panic!()
    };
    let E::Call { callee, args } = c.expr(call).kind else {
        panic!()
    };
    assert_eq!(c.expr(callee).kind, E::GlobalRef(decl));
    let [list, builtin] = *c.get_expr_slice(args) else {
        panic!()
    };
    let E::InitList { elems } = c.expr(list).kind else {
        panic!()
    };
    assert_eq!(
        c.get_init_elems(elems),
        &[
            InitElem {
                designator: InitDesignator::ArrayIndex(7),
                value: lit
            },
            InitElem {
                designator: InitDesignator::Bitfield(3),
                value: builtin
            }
        ]
    );
    let E::Builtin(BuiltinId::Custom(id), extra) = c.expr(builtin).kind else {
        panic!()
    };
    assert_eq!(c.get_str(id), "custom");
    let [string, shuffle] = *c.get_expr_slice(extra) else {
        panic!()
    };
    let E::StringLit(b) = c.expr(string).kind else {
        panic!()
    };
    assert_eq!(c.get_bytes(b), b"live");
    let E::VectorShuffle { lhs, rhs, mask } = c.expr(shuffle).kind else {
        panic!()
    };
    assert_eq!((lhs, rhs), (lit, lit));
    assert_eq!(c.get_shuffle_mask(mask), &[1, 0]);
    let new = c.fresh_temp_var("v", T::I32, S);
    assert_ne!(c.var(v).name, c.var(new).name);
}

#[test]
fn compact_typed_pointer_subtraction_inside_statement_expression() {
    let mut t = T::default();
    let mut a = CirArena::new();
    a.push_stmt(St::Continue, S);
    a.int_lit(0, T::I32, S);
    let p = t.intern_ptr(T::F64);
    let x = a.fresh_temp_var("p", p, S);
    let y = a.fresh_temp_var("q", p, S);
    let lhs = a.push_untyped_expr(E::VarRef(x), S);
    let rhs = a.push_untyped_expr(E::VarRef(y), S);
    let diff = a.push_untyped_expr(
        E::Binary {
            op: BinOp::Sub,
            lhs,
            rhs,
        },
        S,
    );
    let body = a.push_stmt(
        St::Scope {
            body: StmtSlice::EMPTY,
            cleanups: CleanupSlice::EMPTY,
        },
        S,
    );
    let stmt_expr = a.push_untyped_expr(
        E::StmtExpr {
            body,
            result: Some(diff),
        },
        S,
    );
    let mut tc = TypeChecker::new(&mut t, false);
    assert_eq!(tc.synth(&mut a, stmt_expr), Ok(T::I64));
    let name = a.intern_str("difference");
    let d = a.push_decl(CirDecl::GlobalVar {
        name,
        ty: T::I64,
        addr_space: AddrSpace::Default,
        init: Some(stmt_expr),
        is_const: false,
        is_tls: false,
        linkage: Linkage::Internal,
        align_override: None,
        span: S,
    });
    let mut c = compact_arena(&a);
    let CirDecl::GlobalVar {
        init: Some(root), ..
    } = *c.decl(d)
    else {
        panic!()
    };
    assert_eq!(tc.synth(&mut c, root), Ok(T::I64));
    let E::StmtExpr {
        body,
        result: Some(diff),
    } = c.expr(root).kind
    else {
        panic!()
    };
    assert_eq!(body, StmtId(0));
    let E::PtrDiff { lhs, rhs, stride } = c.expr(diff).kind else {
        panic!()
    };
    assert_eq!(stride, 8);
    for (id, var) in [(lhs, x), (rhs, y)] {
        let E::Cast {
            kind: CastKind::LValueToRValue,
            src,
            ..
        } = c.expr(id).kind
        else {
            panic!()
        };
        assert_eq!(c.expr(src).kind, E::VarRef(var));
    }
    assert!(!expr_has_side_effects(&c, &t, root));
}

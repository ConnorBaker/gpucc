#![forbid(unsafe_code)]

use gpucc_algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_cir::*;
use gpucc_cir::{CirExprKind as E, CirStmtKind as St, CirTypeTable as T, RecordMemberSpec as M};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const S: Span = Span::DUMMY;

fn variable(a: &mut CirArena, name: &str, ty: CirTypeId, is_param: bool) -> VarId {
    let name = a.intern_str(name);
    a.push_var(CirVar {
        name,
        ty,
        is_param,
        is_temporary: false,
        addr_space: AddrSpace::Default,
        align_override: None,
        span: S,
    })
}

fn functions(n: usize) -> (T, CirArena, Vec<DeclId>) {
    let mut t = T::default();
    let mut a = CirArena::new();
    let (record, obj) = t
        .register_record(RecordSpec::c_struct(
            None,
            vec![
                M::bitfield(Some("u"), T::U32, 3),
                M::bitfield(Some("s"), T::I32, 5),
            ],
        ))
        .unwrap();
    let iptr = t.intern_ptr(T::I32);
    let mut spec = RecordSpec::c_union(None, vec![M::field("i", T::I64), M::field("p", iptr)]);
    spec.is_transparent_union = true;
    let (_, union) = t.register_record(spec).unwrap();
    let z = t.intern_complex(64, FloatFormat::Ieee);
    let (sig, func_ty) = t.intern_func(FuncSig {
        ret_ty: T::I32,
        params: vec![union, obj, z],
        is_variadic: false,
    });
    let mut decls = Vec::new();
    for i in 0..n {
        let name = a.intern_str(&format!("f{i}"));
        let params = [("arg", union), ("r", obj), ("z", z)]
            .map(|(name, ty)| variable(&mut a, name, ty, true));
        let span = Span::new(1, i as u32 + 1, 1);
        decls.push(a.push_decl(CirDecl::Function {
            name,
            sig,
            func_ty,
            params: params.to_vec(),
            body: None,
            exec_space: ExecSpace::HostDevice,
            linkage: Linkage::Internal,
            span,
        }));
    }
    for i in 0..n {
        let CirDecl::Function { params, span, .. } = a.decl(decls[i]).clone() else {
            unreachable!()
        };
        let r = a.push_untyped_expr(E::VarRef(params[1]), span);
        let z = a.push_untyped_expr(E::VarRef(params[2]), span);
        let field = a.push_untyped_expr(
            E::BitfieldAccess {
                base: r,
                record,
                bitfield_idx: (i % 2) as u32,
                is_arrow: false,
            },
            span,
        );
        let lhs = a.int_lit(i as i128, T::I32, span);
        let rhs = a.int_lit(42, T::I32, span);
        let sum = a.push_untyped_expr(
            E::Binary {
                op: BinOp::Add,
                lhs,
                rhs,
            },
            span,
        );
        let inc = a.push_untyped_expr(
            E::Assign {
                op: AssignOp::AddAssign,
                lhs: field,
                rhs: sum,
            },
            span,
        );
        let inc = a.push_stmt(St::Expr(inc), span);
        let product = a.push_untyped_expr(
            E::Binary {
                op: BinOp::Mul,
                lhs: z,
                rhs: z,
            },
            span,
        );
        let arg = if i.is_multiple_of(2) {
            a.int_lit(0, T::I32, span)
        } else {
            a.int_lit(i as i128, T::I64, span)
        };
        let args = a.push_expr_slice(&[arg, r, product]);
        let callee = a.push_untyped_expr(E::GlobalRef(decls[(i + 1) % n]), span);
        let call = a.push_untyped_expr(E::Call { callee, args }, span);
        let call = a.push_stmt(St::Expr(call), span);
        let ret = a.push_stmt(St::Return(Some(field)), span);
        let body = a.push_stmt_slice(&[inc, call, ret]);
        let root = a.push_stmt(
            St::Scope {
                body,
                cleanups: CleanupSlice::EMPTY,
            },
            span,
        );
        let CirDecl::Function { body, .. } = a.decl_mut(decls[i]) else {
            unreachable!()
        };
        *body = Some(root);
    }
    TypeChecker::new(&mut t, false)
        .check_module(&mut a)
        .unwrap();
    (t, a, decls)
}

fn pipeline() -> NanopassPipeline {
    let mut pipeline = NanopassPipeline::new();
    pipeline
        .add_pass(OwnedDesugarCompoundOpPass)
        .add_pass(OwnedDesugarTransparentUnionPass)
        .add_pass(OwnedDesugarBitfieldPass)
        .add_pass(OwnedConstFoldPass);
    pipeline
}

#[test]
fn all_pools_and_ids_identical_on_128_mixed_functions() {
    let (mut t, a, decls) = functions(128);
    let pipeline = pipeline();
    let original = a.clone();
    let types = t.len();
    let start = Instant::now();
    let seq = pipeline
        .run_module_parallel(&t, &a, &decls, &SequentialBackend)
        .unwrap();
    let sequential = start.elapsed();
    // Default min_grain is 4096. Deliberately force a real multiworker run.
    let cpu = ParallelCpuBackend::with_threads_and_grain(4, 1);
    let start = Instant::now();
    let par = pipeline.run_module_parallel(&t, &a, &decls, &cpu).unwrap();
    let parallel = start.elapsed();
    eprintln!(
        "128 functions ({} live expressions): sequential {sequential:?} ({:.0} functions/s), 4 workers {parallel:?} ({:.0} functions/s)",
        seq.0.exprs.len(),
        128. / sequential.as_secs_f64(),
        128. / parallel.as_secs_f64()
    );
    assert_eq!(a, original);
    assert_eq!(t.len(), types);
    // Derived CirArena equality includes all side pools, interned strings,
    // bytes, private reverse map and the next synthetic temporary ID.
    assert_eq!(seq, par);
    let (mut out, ids) = par;
    assert_eq!(ids, decls);
    assert_eq!(out.decls.len(), 128);
    assert_eq!(compact_arena(&out), out);
    let mut names = HashSet::new();
    for v in &out.vars {
        if v.is_temporary {
            assert!(names.insert(out.get_str(v.name)));
        }
    }
    assert!(names.len() >= 4 * 128);
    let mut calls = 0;
    let mut folded = HashSet::new();
    for e in &out.exprs {
        assert!(e.ty.is_known() && (e.ty.0 as usize) < types);
        match e.kind {
            E::Assign { op, .. } => assert_eq!(op, AssignOp::Assign),
            E::BitfieldAccess { .. }
            | E::Cast {
                kind: CastKind::TransparentUnionWrap { .. },
                ..
            } => panic!("unlowered {e:?}"),
            E::Binary { op: BinOp::Mul, .. } => assert!(!t.is_complex(e.ty)),
            E::IntLit(v) if e.ty == T::I32 && v == u128::from(e.span.line - 1) + 42 => {
                folded.insert(e.span.line);
            }
            E::Call { callee, args } => {
                let i = (e.span.line - 1) as usize;
                let E::Cast {
                    kind: CastKind::FuncToPtrDecay,
                    src,
                    ..
                } = out.expr(callee).kind
                else {
                    panic!()
                };
                assert_eq!(out.expr(src).kind, E::GlobalRef(ids[(i + 1) % 128]));
                let [arg, r, product] = *out.get_expr_slice(args) else {
                    panic!()
                };
                let E::InitList { elems } = out.expr(arg).kind else {
                    panic!()
                };
                assert_eq!(
                    out.get_init_elems(elems)[0].designator,
                    InitDesignator::Field(if i.is_multiple_of(2) { 1 } else { 0 })
                );
                let E::Cast { src, .. } = out.expr(r).kind else {
                    panic!()
                };
                let CirDecl::Function { name, params, .. } = out.decl(ids[i]) else {
                    panic!()
                };
                assert_eq!(out.get_str(*name), format!("f{i}"));
                assert_eq!(out.expr(src).kind, E::VarRef(params[1]));
                assert!(matches!(out.expr(product).kind, E::LetTmp { .. }));
                calls += 1;
            }
            _ => {}
        }
    }
    assert_eq!((calls, folded.len()), (128, 128));
    TypeChecker::new(&mut t, false)
        .check_module(&mut out)
        .unwrap();
}

struct Probe(Arc<Mutex<HashSet<std::thread::ThreadId>>>);
impl Nanopass for Probe {
    fn name(&self) -> &'static str {
        "probe"
    }
    fn run_module(&mut self, _: &mut CirArena, _: &mut T) {
        unreachable!()
    }
    fn isolated_runner(&self) -> Option<IsolatedRunner<'_>> {
        Some(Box::new(|unit, _| {
            assert_eq!(unit.decls.len(), 2);
            assert!(matches!(
                unit.decls[0],
                CirDecl::Function { body: Some(_), .. }
            ));
            assert!(matches!(
                unit.decls[1],
                CirDecl::Function { body: None, .. }
            ));
            assert_eq!(unit.vars.len(), 3);
            self.0.lock().unwrap().insert(std::thread::current().id());
        }))
    }
}

#[test]
fn real_workers_isolate_definitions_reorder_roots_and_import_only_referenced_symbols() {
    let (t, a, ids) = functions(12);
    let workers = Arc::new(Mutex::new(HashSet::new()));
    let mut pipeline = NanopassPipeline::new();
    pipeline.add_pass(Probe(workers.clone()));
    let subset = [ids[11], ids[7], ids[0], ids[6]];
    let (out, roots) = pipeline
        .run_module_parallel(
            &t,
            &a,
            &subset,
            &ParallelCpuBackend::with_threads_and_grain(2, 1),
        )
        .unwrap();
    assert_eq!(workers.lock().unwrap().len(), 2);
    assert_eq!(roots, &ids[..4]);
    assert_eq!(out.vars.len(), 12);
    let names: Vec<_> = out
        .decls
        .iter()
        .map(|d| {
            let CirDecl::Function { name, .. } = d else {
                panic!()
            };
            out.get_str(*name)
        })
        .collect();
    assert_eq!(names, ["f11", "f7", "f0", "f6", "f8", "f1"]);
    for d in &out.decls[4..] {
        assert!(matches!(d,CirDecl::Function {body:None, params,..} if params.is_empty()));
    }
    let refs: Vec<_> = out
        .exprs
        .iter()
        .filter_map(|e| match e.kind {
            E::GlobalRef(id) => Some(id.0),
            _ => None,
        })
        .collect();
    assert_eq!(refs, [2, 4, 5, 1]);
    assert_eq!(compact_arena(&out), out);
}

#[test]
fn globals_cleanups_and_catches_relocate_without_cross_talk() {
    let (t, mut a, ids) = functions(3);
    let name = a.intern_str("tls");
    let lhs = a.int_lit(3, T::I32, S);
    let rhs = a.int_lit(7, T::I32, S);
    let init = a.push_expr(CirExpr {
        kind: E::Binary {
            op: BinOp::Mul,
            lhs,
            rhs,
        },
        ty: T::I32,
        value_cat: ValueCat::PRValue,
        span: S,
    });
    let global = a.push_decl(CirDecl::GlobalVar {
        name,
        ty: T::I32,
        addr_space: AddrSpace::Global,
        init: Some(init),
        is_const: false,
        is_tls: true,
        linkage: Linkage::WeakODR,
        align_override: Some(16),
        span: S,
    });
    let v = variable(&mut a, "local", T::I32, false);
    let catch = variable(&mut a, "caught", T::I32, false);
    let global_ref = a.push_untyped_expr(E::GlobalRef(global), S);
    let local = a.push_stmt(
        St::VarDecl {
            var: v,
            init: Some(global_ref),
        },
        S,
    );
    let read = a.push_untyped_expr(E::VarRef(catch), S);
    let handler = a.push_stmt(St::Throw(Some(read)), S);
    let catches = a.push_catch_clauses(&[CatchClause {
        catch_ty: Some(T::I32),
        catch_var: Some(catch),
        body: handler,
    }]);
    let attempt = a.push_stmt(
        St::TryCatch {
            try_body: local,
            catches,
        },
        S,
    );
    let body = a.push_stmt_slice(&[attempt]);
    let cleanups = a.push_cleanup_slice(&[
        CleanupAction::RaiiDtor {
            var: v,
            dtor: ids[0],
        },
        CleanupAction::AttrCleanup {
            var: v,
            cleanup_fn: ids[1],
        },
        CleanupAction::UnwindLandingPad { handler },
    ]);
    let scope = a.push_stmt(St::Scope { body, cleanups }, S);
    let CirDecl::Function { body, .. } = a.decl_mut(ids[2]) else {
        panic!()
    };
    *body = Some(scope);
    let mut p = NanopassPipeline::new();
    p.add_pass(OwnedConstFoldPass);
    let (out, roots) = p
        .run_module_parallel(
            &t,
            &a,
            &[global, ids[1], ids[2]],
            &ParallelCpuBackend::with_threads_and_grain(3, 1),
        )
        .unwrap();
    let CirDecl::GlobalVar {
        init: Some(init),
        is_tls: true,
        linkage: Linkage::WeakODR,
        align_override: Some(16),
        addr_space: AddrSpace::Global,
        ..
    } = *out.decl(roots[0])
    else {
        panic!()
    };
    assert_eq!(out.expr(init).kind, E::IntLit(21));
    let [
        CleanupAction::RaiiDtor { var, dtor },
        CleanupAction::AttrCleanup {
            var: v2,
            cleanup_fn,
        },
        CleanupAction::UnwindLandingPad { handler },
    ] = out.cleanups[..]
    else {
        panic!()
    };
    assert_eq!((var, dtor, cleanup_fn), (v2, DeclId(3), roots[1]));
    assert_eq!(out.get_str(out.var(var).name), "local");
    let [
        CatchClause {
            catch_var: Some(c),
            body,
            ..
        },
    ] = out.catch_clauses[..]
    else {
        panic!()
    };
    assert_eq!(body, handler);
    let St::Throw(Some(read)) = out.stmt(handler).kind else {
        panic!()
    };
    assert_eq!(out.expr(read).kind, E::VarRef(c));
    assert_eq!(out.get_str(out.var(c).name), "caught");
    assert!(out.stmts.iter().any(|s| matches!(s.kind,St::VarDecl {var:v,init:Some(e)} if v==var && out.expr(e).kind==E::GlobalRef(roots[0]))));
    assert_eq!(compact_arena(&out), out);
}

#[test]
fn empty_bad_roots_and_nonisolated_passes() {
    struct Global(bool);
    impl Nanopass for Global {
        fn name(&self) -> &'static str {
            "global"
        }
        fn run_module(&mut self, _: &mut CirArena, _: &mut T) {}
        fn isolated_runner(&self) -> Option<IsolatedRunner<'_>> {
            if !self.0 {
                return None;
            }
            Some(Box::new(|_, types| {
                types.intern_ptr(T::F128);
            }))
        }
    }
    let (t, a, ids) = functions(2);
    let mut p = NanopassPipeline::new();
    let cpu = ParallelCpuBackend::with_threads_and_grain(2, 1);
    assert_eq!(
        p.run_module_parallel(&t, &a, &[], &cpu).unwrap(),
        (CirArena::new(), vec![])
    );
    assert_eq!(
        p.run_module_parallel(&t, &a, &[ids[1], ids[1]], &cpu)
            .unwrap_err(),
        ParallelPassError::DuplicateDeclaration(ids[1])
    );
    assert_eq!(
        p.run_module_parallel(&t, &a, &[DeclId(4)], &cpu)
            .unwrap_err(),
        ParallelPassError::InvalidDeclaration(DeclId(4))
    );
    p.add_pass(Global(false));
    assert_eq!(
        p.run_module_parallel(&t, &a, &ids, &cpu).unwrap_err(),
        ParallelPassError::ModulePass("global")
    );
    let mut p = NanopassPipeline::new();
    let types = t.len();
    p.add_pass(Global(true));
    assert_eq!(
        p.run_module_parallel(&t, &a, &ids, &cpu).unwrap_err(),
        ParallelPassError::ChangedTypes {
            pass: "global",
            decl: ids[0]
        }
    );
    assert_eq!(t.len(), types);
}

#[test]
fn reordered_workers_share_global_and_literal_origins_but_not_temporaries() {
    let (mut t, mut a, ids) = functions(2);
    let name = a.intern_str("shared_global");
    let init = a.int_lit(39, T::I32, S);
    let global = a.push_decl(CirDecl::GlobalVar {
        name,
        ty: T::I32,
        addr_space: AddrSpace::Global,
        init: Some(init),
        is_const: false,
        is_tls: false,
        linkage: Linkage::External,
        align_override: None,
        span: S,
    });
    let g = a.push_untyped_expr(E::GlobalRef(global), S);
    a.push_bytes(b"dead".to_vec());
    let shared = a.push_bytes(b"shared\0".to_vec());
    for (i, &id) in ids.iter().enumerate() {
        let builtin = a.intern_str(&format!("builtin{i}"));
        // Preserve one explicit BytesId through distinct ExprIds and workers,
        // but never conflate another literal merely because its bytes match.
        let distinct = a.push_bytes(b"shared\0".to_vec());
        let bytes = a.push_bytes(vec![i as u8, 0xff, 0]);
        let [x, y, z, w] =
            [shared, shared, distinct, bytes].map(|b| a.push_untyped_expr(E::StringLit(b), S));
        let args = a.push_expr_slice(&[g, x, y, z, w, x]);
        let b = a.push_untyped_expr(E::Builtin(BuiltinId::Custom(builtin), args), S);
        let stmt = a.push_stmt(St::Expr(b), S);
        let CirDecl::Function {
            body: Some(old), ..
        } = *a.decl(id)
        else {
            panic!()
        };
        let body = a.push_stmt_slice(&[stmt, old]);
        let scope = a.push_stmt(
            St::Scope {
                body,
                cleanups: CleanupSlice::EMPTY,
            },
            S,
        );
        let CirDecl::Function { body, .. } = a.decl_mut(id) else {
            panic!()
        };
        *body = Some(scope);
    }
    TypeChecker::new(&mut t, false)
        .check_module(&mut a)
        .unwrap();
    let p = pipeline();
    let cpu = ParallelCpuBackend::with_threads_and_grain(2, 1);
    for input in [&[ids[1], global, ids[0]][..], &[ids[1], ids[0]][..]] {
        let seq = p
            .run_module_parallel(&t, &a, input, &SequentialBackend)
            .unwrap();
        let parallel = p.run_module_parallel(&t, &a, input, &cpu).unwrap();
        assert_eq!(seq, parallel);
        let (mut out, roots) = parallel;
        assert_eq!(out, compact_arena(&out));
        let gid = DeclId(if roots.len() == 3 { 1 } else { 2 });
        let CirDecl::GlobalVar { name, init, .. } = *out.decl(gid) else {
            panic!()
        };
        assert_eq!(out.get_str(name), "shared_global");
        assert_eq!(
            init.map(|e| out.expr(e).kind),
            (roots.len() == 3).then_some(E::IntLit(39))
        );
        let mut common = None;
        let mut other = HashSet::new();
        for (i, id) in [*roots.last().unwrap(), roots[0]].into_iter().enumerate() {
            let CirDecl::Function {
                body: Some(scope),
                name,
                ..
            } = *out.decl(id)
            else {
                panic!()
            };
            assert_eq!(out.get_str(name), format!("f{i}"));
            let St::Scope { body, .. } = out.stmt(scope).kind else {
                panic!()
            };
            let St::Expr(b) = out.stmt(out.get_stmt_slice(body)[0]).kind else {
                panic!()
            };
            let E::Builtin(BuiltinId::Custom(name), args) = out.expr(b).kind else {
                panic!()
            };
            assert_eq!(out.get_str(name), format!("builtin{i}"));
            let [g, x, y, z, w, again] = *out.get_expr_slice(args) else {
                panic!()
            };
            assert_eq!(out.expr(g).kind, E::GlobalRef(gid));
            assert_eq!(again, x);
            let [x, y, z, w] = [x, y, z, w].map(|e| match out.expr(e).kind {
                E::StringLit(id) => id,
                _ => panic!(),
            });
            assert_eq!(out.get_bytes(w), &[i as u8, 0xff, 0]);
            assert_eq!(out.get_bytes(x), b"shared\0");
            assert_eq!(out.get_bytes(z), b"shared\0");
            assert_eq!(x, y);
            assert_eq!(x, *common.get_or_insert(x));
            assert_ne!(x, z);
            assert!(other.insert(z));
        }
        let mut bound = HashSet::new();
        let mut used = HashSet::new();
        let mut calls = 0;
        for e in &out.exprs {
            match e.kind {
                E::Call { callee, .. } => {
                    let E::Cast {
                        kind: CastKind::FuncToPtrDecay,
                        src,
                        ..
                    } = out.expr(callee).kind
                    else {
                        panic!()
                    };
                    let target = if e.span.line == 1 {
                        roots[0]
                    } else {
                        *roots.last().unwrap()
                    };
                    assert_eq!(out.expr(src).kind, E::GlobalRef(target));
                    calls += 1;
                }
                E::LetTmp { tmp_var, .. } => {
                    assert!(bound.insert(tmp_var));
                    assert_eq!(out.var(tmp_var).span, e.span);
                }
                E::VarRef(v) if out.var(v).is_temporary => {
                    assert_eq!(out.var(v).span, e.span);
                    used.insert(v);
                }
                _ => {}
            }
        }
        assert_eq!(calls, 2);
        assert_eq!(bound, used);
        assert_eq!(
            bound.len(),
            out.vars.iter().filter(|v| v.is_temporary).count()
        );
        assert!(bound.len() >= 6);
        TypeChecker::new(&mut t, false)
            .check_module(&mut out)
            .unwrap();
    }
}

#[test]
fn swapping_a_root_and_its_import_is_not_an_isolated_pass() {
    struct Swap;
    impl Nanopass for Swap {
        fn name(&self) -> &'static str {
            "swap"
        }
        fn run_module(&mut self, _: &mut CirArena, _: &mut T) {
            unreachable!()
        }
        fn isolated_runner(&self) -> Option<IsolatedRunner<'_>> {
            Some(Box::new(|unit, _| unit.decls.swap(0, 1)))
        }
    }
    let (t, a, ids) = functions(2);
    let mut p = NanopassPipeline::new();
    p.add_pass(Swap);
    let cpu = ParallelCpuBackend::with_threads_and_grain(2, 1);
    assert_eq!(
        p.run_module_parallel(&t, &a, &ids, &cpu).err(),
        Some(ParallelPassError::ChangedSymbols {
            pass: "swap",
            decl: ids[0]
        })
    );
}

//! Graph-level checks, before MIR lowering or target selection.
use gpucc_algebra::ParallelCpuBackend;
use gpucc_cir::{CirExprKind as E, CirStmtKind as S, CirTypeTable as T, *};
const SP: Span = Span::DUMMY;

fn func(m: &mut CirModule, name: &str, space: ExecSpace, body: Option<StmtId>) -> DeclId {
    let name = m.arena.intern_str(name);
    let (sig, func_ty) = m.types.intern_func(FuncSig {
        ret_ty: T::VOID,
        params: vec![],
        is_variadic: false,
    });
    m.arena.push_decl(CirDecl::Function {
        name,
        sig,
        func_ty,
        params: vec![],
        body,
        exec_space: space,
        linkage: Linkage::External,
        span: SP,
    })
}
fn call(m: &mut CirModule, id: DeclId) -> StmtId {
    let a = &mut m.arena;
    let callee = a.push_untyped_expr(E::GlobalRef(id), SP);
    let c = a.push_untyped_expr(
        E::Call {
            callee,
            args: ArgSlice::EMPTY,
        },
        SP,
    );
    a.push_stmt(S::Expr(c), SP)
}
fn name(a: &CirArena, d: &CirDecl) -> String {
    match *d {
        CirDecl::Function { name, .. } | CirDecl::GlobalVar { name, .. } => a.get_str(name).into(),
    }
}
fn source() -> CirModule {
    let mut m = CirModule::default();
    let ret = m.arena.push_stmt(S::Return(None), SP);
    let leaf = func(&mut m, "leaf", ExecSpace::HostDevice, Some(ret));
    let next = call(&mut m, leaf);
    let helper = func(&mut m, "helper", ExecSpace::HostDevice, Some(next));
    func(&mut m, "unreachable", ExecSpace::HostDevice, Some(ret));
    let proto = func(&mut m, "kernel", ExecSpace::GlobalKernel, None);
    let a = &mut m.arena;
    let grid = a.int_lit(9, T::U32, SP);
    let block = a.int_lit(256, T::U32, SP);
    let config = a.push_expr_slice(&[grid, block]);
    let callee = a.push_untyped_expr(E::GlobalRef(proto), SP);
    let launch = a.push_untyped_expr(
        E::CudaLaunch {
            callee,
            config,
            args: ArgSlice::EMPTY,
        },
        SP,
    );
    let invoke = a.push_stmt(S::Expr(launch), SP);
    func(&mut m, "run", ExecSpace::Host, Some(invoke));
    let next = call(&mut m, helper);
    let device = func(&mut m, "device", ExecSpace::Device, Some(next));
    let next = call(&mut m, device);
    func(&mut m, "kernel", ExecSpace::GlobalKernel, Some(next));
    TypeChecker::new(&mut m.types, true)
        .check_module(&mut m.arena)
        .unwrap();
    m
}

#[test]
fn outline_transitive_closure_and_typed_launch_without_packing() {
    let m = source();
    let before = m.arena.clone();
    let mut split = outline_cuda_module(&m.types, &m.arena, &Default::default()).unwrap();
    assert_eq!(before, m.arena);
    let names = |a: &CirArena| a.decls.iter().map(|d| name(a, d)).collect::<Vec<_>>();
    assert_eq!(names(&split.device), ["device", "kernel", "helper", "leaf"]);
    let a = &split.host;
    let host = names(a);
    for symbol in [
        "leaf",
        "helper",
        "unreachable",
        "kernel",
        "run",
        "__cudaPushCallConfiguration",
        "__cudaPopCallConfiguration",
        "cudaLaunchKernel",
        "__cuda_module_ctor_tu0",
        "__cuda_module_dtor_tu0",
        "__cudaRegisterFunction",
        "__cudaUnregisterFatBinary",
        "atexit",
    ] {
        assert_eq!(host.iter().filter(|s| *s == symbol).count(), 1, "{symbol}");
    }
    assert!(!host.contains(&"device".into()));
    assert!(a.decls.iter().all(
        |d| !matches!(d, CirDecl::Function { exec_space, .. } if *exec_space != ExecSpace::Host)
    ));
    assert_eq!(
        name(a, a.decl(split.init_array.unwrap())),
        "__cuda_module_ctor_tu0"
    );
    assert!(split.has_launches);
    assert!(a.exprs.iter().all(|e| !matches!(
        e.kind,
        E::CudaLaunch { .. }
            | E::Binary {
                op: BinOp::Shl | BinOp::BitOr,
                ..
            }
    )));
    let E::Select {
        cond,
        then_expr,
        else_expr,
    } = a
        .exprs
        .iter()
        .find(|e| matches!(e.kind, E::Select { .. }))
        .unwrap()
        .kind
    else {
        unreachable!()
    };
    let E::Binary {
        op: BinOp::Eq, lhs, ..
    } = a.expr(cond).kind
    else {
        panic!()
    };
    let E::Call { callee, args } = a.expr(lhs).kind else {
        panic!()
    };
    let E::GlobalRef(push) = a.expr(callee).kind else {
        panic!()
    };
    assert_eq!(name(a, a.decl(push)), "__cudaPushCallConfiguration");
    assert_eq!(args.len, 4);
    for (&dim, first) in a.get_expr_slice(args)[..2].iter().zip([9, 256]) {
        let E::InitList { elems } = a.expr(dim).kind else {
            panic!()
        };
        let values = a
            .get_init_elems(elems)
            .iter()
            .map(|el| a.expr(el.value).kind)
            .collect::<Vec<_>>();
        assert_eq!(values, [E::IntLit(first), E::IntLit(1), E::IntLit(1)]);
        assert_eq!(split.types.size_of(a.expr(dim).ty), 12);
    }
    assert!(matches!(a.expr(then_expr).kind, E::Call { .. }));
    assert_eq!(a.expr(else_expr).ty, T::VOID);
    let CirDecl::Function { sig, .. } = *a.decl(push) else {
        panic!()
    };
    let sig = split.types.func_sig(sig);
    for abi in [&Aapcs64Abi as &dyn TargetAbi, &SysvAmd64Abi] {
        let plan = abi.classify_function(&split.types, sig);
        assert_eq!(plan.arg_reg_indices, [Some(0), Some(2), Some(4), Some(5)]);
        for arg in &plan.args[..2] {
            assert!(matches!(
                arg,
                AbiArgPlan::DirectReg(
                    AbiRegClass::GprPair
                        | AbiRegClass::SysvEightbytes([
                            EightbyteClass::Integer,
                            EightbyteClass::Integer
                        ])
                )
            ));
        }
    }
    TypeChecker::new(&mut split.types, true)
        .check_module(&mut split.host)
        .unwrap();
    TypeChecker::new(&mut split.types, true)
        .check_module(&mut split.device)
        .unwrap();
}

#[test]
fn launch_validation_and_device_reachability_diagnostics() {
    let mut m = source();
    let launch = m
        .arena
        .exprs
        .iter()
        .position(|e| matches!(e.kind, E::CudaLaunch { .. }))
        .unwrap();
    let id = ExprId(launch as u32);
    assert!(expr_has_side_effects(&m.arena, &m.types, id));
    assert!(m.const_eval().eval_expr(id).is_err());
    let E::CudaLaunch { callee, args, .. } = m.arena.expr(id).kind else {
        panic!()
    };
    m.arena.expr_mut(id).kind = E::CudaLaunch {
        callee,
        args,
        config: ExprSlice::EMPTY,
    };
    assert!(matches!(
        TypeChecker::new(&mut m.types, true).synth(&mut m.arena, id),
        Err(TypeError::InvalidCudaLaunch { .. })
    ));
    assert!(outline_cuda_module(&m.types, &m.arena, &Default::default()).is_err());
    let mut m = source();
    let CirDecl::Function { exec_space, .. } = m.arena.decl_mut(DeclId(0)) else {
        panic!()
    };
    *exec_space = ExecSpace::Host;
    assert!(
        outline_cuda_module(&m.types, &m.arena, &Default::default())
            .unwrap_err()
            .contains("host-only")
    );
}

#[test]
fn isolated_relocation_compaction_and_mapper_cover_new_nodes() {
    struct Inc;
    impl CirMapper for Inc {
        fn map_expr(&mut self, a: &mut CirArena, id: ExprId) -> ExprId {
            if let E::IntLit(n) = a.expr(id).kind {
                a.uint_lit(n + 1, a.expr(id).ty, SP)
            } else {
                id
            }
        }
    }
    let mut m = source();
    let a = &mut m.arena;
    let _ = a.intern_str("unused");
    let label = a.intern_str("again");
    let jump = a.push_stmt(S::Goto { target: label }, SP);
    let template = a.intern_str("mov %0");
    let constraint = a.intern_str("r");
    let memory = a.intern_str("memory");
    let clobbers = a.push_str_slice(&[memory]);
    let expr = a.int_lit(77, T::I32, SP);
    let inputs = a.push_asm_operands(&[AsmOperand { constraint, expr }]);
    let asm = a.push_stmt(
        S::InlineAsm {
            template,
            is_volatile: true,
            outputs: Default::default(),
            inputs,
            clobbers,
        },
        SP,
    );
    let land = a.push_stmt(S::Label { label, body: asm }, SP);
    let body = a.push_stmt_slice(&[jump, land]);
    let scope = a.push_stmt(
        S::Scope {
            body,
            cleanups: CleanupSlice::EMPTY,
        },
        SP,
    );
    for stmt in [land, jump, asm] {
        assert!(stmt_has_side_effects(a, &m.types, stmt));
    }
    let inline = func(&mut m, "inline", ExecSpace::Host, Some(scope));
    let mut a = compact_arena(&m.arena);
    run_mapper_module(&mut Inc, &mut a);
    let (a, roots) = NanopassPipeline::new()
        .add_pass(OwnedConstFoldPass)
        .run_module_parallel(
            &m.types,
            &a,
            &[inline, DeclId(4)],
            &ParallelCpuBackend::with_threads_and_grain(2, 1),
        )
        .unwrap();
    assert!(
        CirConstEval::new(&m.types, &a)
            .eval_call(roots[0], &[])
            .is_err()
    );
    let S::InlineAsm {
        template,
        inputs,
        clobbers,
        ..
    } = a
        .stmts
        .iter()
        .find(|s| matches!(s.kind, S::InlineAsm { .. }))
        .unwrap()
        .kind
    else {
        panic!()
    };
    assert_eq!(a.get_str(template), "mov %0");
    let op = a.get_asm_operands(inputs)[0];
    assert_eq!(a.get_str(op.constraint), "r");
    assert_eq!(a.expr(op.expr).kind, E::IntLit(78));
    assert_eq!(a.get_str(a.get_str_slice(clobbers)[0]), "memory");
    let E::CudaLaunch { config, .. } = a
        .exprs
        .iter()
        .find(|e| matches!(e.kind, E::CudaLaunch { .. }))
        .unwrap()
        .kind
    else {
        panic!()
    };
    assert_eq!(a.expr(a.get_expr_slice(config)[0]).kind, E::IntLit(10));
    for stmt in &a.stmts {
        if let S::Label { label, .. } | S::Goto { target: label } = stmt.kind {
            assert_eq!(a.get_str(label), "again");
        }
    }
}

#[test]
fn nodes_remain_unboxed() {
    fn copy<T: Copy>() -> usize {
        size_of::<T>()
    }
    let (stmt, expr) = (copy::<CirStmt>(), copy::<CirExpr>());
    println!("sizeof(CirStmt)={stmt} sizeof(CirExpr)={expr}");
    assert!(stmt <= 40 && expr <= 64);
}

#[test]
fn unevaluated_arguments_are_not_cuda_imports_and_bare_calls_fail() {
    let mut m = CirModule::default();
    let name = m.arena.intern_str("host_object");
    let global = m.arena.push_decl(CirDecl::GlobalVar {
        name,
        ty: T::I32,
        addr_space: AddrSpace::Default,
        init: None,
        is_const: false,
        is_tls: false,
        linkage: Linkage::External,
        align_override: None,
        span: SP,
    });
    let object = m.arena.push_untyped_expr(E::GlobalRef(global), SP);
    let size = m.arena.push_untyped_expr(E::SizeOfExpr(object), SP);
    let body = m.arena.push_stmt(S::Expr(size), SP);
    let k = func(&mut m, "k", ExecSpace::GlobalKernel, Some(body));
    TypeChecker::new(&mut m.types, true)
        .check_module(&mut m.arena)
        .unwrap();
    let split = outline_cuda_module(&m.types, &m.arena, &Default::default()).unwrap();
    assert_eq!(split.device_origins, [k]);
    assert!(
        split
            .device
            .exprs
            .iter()
            .any(|e| matches!(e.kind, E::SizeOfType(T::I32)))
    );
    let bare = call(&mut m, k);
    func(&mut m, "bad_call", ExecSpace::Host, Some(bare));
    assert!(matches!(
        TypeChecker::new(&mut m.types, true).check_module(&mut m.arena),
        Err(TypeError::InvalidCudaLaunch { .. })
    ));
    assert!(
        outline_cuda_module(&m.types, &m.arena, &Default::default())
            .unwrap_err()
            .contains("requires launch")
    );
}

#[test]
fn nested_asm_and_launch_slices_follow_reordered_roots_and_both_rewriters() {
    // Decoys ensure that a stale arena ID cannot accidentally match.
    let mut m = CirModule::default();
    let dead = m.arena.fresh_temp_var("dead", T::I32, SP);
    let dummy = m.arena.push_untyped_expr(E::VarRef(dead), SP);
    let constraint = m.arena.intern_str("decoy");
    m.arena.push_asm_operands(&[AsmOperand {
        constraint,
        expr: dummy,
    }]);
    m.arena.push_str_slice(&[constraint]);
    let done = m.arena.push_stmt(S::Return(None), SP);
    func(&mut m, "unused", ExecSpace::Host, Some(done));
    let kernel = func(&mut m, "k", ExecSpace::GlobalKernel, Some(done));
    let param = m.arena.fresh_temp_var("parameter", T::I32, SP);
    m.arena.vars[param.0 as usize].is_param = true;
    let (sig, func_ty) = m.types.intern_func(FuncSig {
        ret_ty: T::VOID,
        params: vec![T::I32],
        is_variadic: false,
    });
    if let CirDecl::Function {
        sig: s,
        func_ty: ty,
        params,
        ..
    } = m.arena.decl_mut(kernel)
    {
        *s = sig;
        *ty = func_ty;
        params.push(param);
    }
    let a = &mut m.arena;
    let var = a.fresh_temp_var("result", T::I32, SP);
    let output = a.push_untyped_expr(E::VarRef(var), SP);
    let decl = a.push_stmt(S::VarDecl { var, init: None }, SP);
    let [grid, block, shared, arg] = [10, 20, 30, 40].map(|n| a.int_lit(n, T::I32, SP));
    let config = a.push_expr_slice(&[grid, block, shared]);
    let args = a.push_expr_slice(&[arg]);
    let callee = a.push_untyped_expr(E::GlobalRef(kernel), SP);
    let launch = a.push_untyped_expr(
        E::CudaLaunch {
            callee,
            config,
            args,
        },
        SP,
    );
    let call = a.push_stmt(S::Expr(launch), SP);
    let [template, dst, src, cc, mem, label] =
        ["mov %0, %1", "=r", "r", "cc", "memory", "next"].map(|s| a.intern_str(s));
    let outputs = a.push_asm_operands(&[AsmOperand {
        constraint: dst,
        expr: output,
    }]);
    let inputs = a.push_asm_operands(&[
        AsmOperand {
            constraint: src,
            expr: arg,
        },
        AsmOperand {
            constraint: src,
            expr: grid,
        },
    ]);
    let clobbers = a.push_str_slice(&[cc, mem]);
    let asm = a.push_stmt(
        S::InlineAsm {
            template,
            is_volatile: true,
            outputs,
            inputs,
            clobbers,
        },
        SP,
    );
    let go = a.push_stmt(S::Goto { target: label }, SP);
    let land = a.push_stmt(S::Label { label, body: asm }, SP);
    let body = a.push_stmt_slice(&[decl, go, land, call]);
    let block = a.push_stmt(
        S::Scope {
            body,
            cleanups: CleanupSlice::EMPTY,
        },
        SP,
    );
    let host = func(&mut m, "run", ExecSpace::Host, Some(block));
    TypeChecker::new(&mut m.types, true)
        .check_module(&mut m.arena)
        .unwrap();
    struct AddOne;
    impl CirFolder for AddOne {
        fn fold_expr(&mut self, a: &mut CirArena, id: ExprId) -> ExprId {
            if let E::IntLit(x) = a.expr(id).kind {
                a.uint_lit(x + 1, a.expr(id).ty, SP)
            } else {
                walk_fold_expr(self, a, id)
            }
        }
    }
    struct Double;
    impl CirMapper for Double {
        fn map_expr(&mut self, a: &mut CirArena, id: ExprId) -> ExprId {
            let e = a.expr(id);
            match e.kind {
                E::IntLit(x) => a.uint_lit(x * 2, e.ty, e.span),
                E::VarRef(_) => a.push_expr(CirExpr {
                    span: Span::new(9, 8, 7),
                    ..e
                }),
                _ => id,
            }
        }
    }
    AddOne.fold_module(&mut m.arena);
    run_mapper_module(&mut Double, &mut m.arena);
    let a = compact_arena(&m.arena);
    let (a, roots) = NanopassPipeline::new()
        .add_pass(OwnedConstFoldPass)
        .run_module_parallel(
            &m.types,
            &a,
            &[host, kernel],
            &ParallelCpuBackend::with_threads_and_grain(2, 1),
        )
        .unwrap();
    let CirDecl::Function {
        body: Some(scope), ..
    } = *a.decl(roots[0])
    else {
        panic!()
    };
    let S::Scope { body, .. } = a.stmt(scope).kind else {
        panic!()
    };
    let [decl, go, land, launch] = *a.get_stmt_slice(body) else {
        panic!()
    };
    let S::VarDecl { var, .. } = a.stmt(decl).kind else {
        panic!()
    };
    let S::Goto { target } = a.stmt(go).kind else {
        panic!()
    };
    let S::Label { label, body } = a.stmt(land).kind else {
        panic!()
    };
    assert_eq!(target, label);
    assert_eq!(a.get_str(label), "next");
    let S::InlineAsm {
        template,
        outputs,
        inputs,
        clobbers,
        is_volatile,
    } = a.stmt(body).kind
    else {
        panic!()
    };
    assert!(is_volatile);
    assert_eq!(a.get_str(template), "mov %0, %1");
    assert_eq!(
        a.get_str_slice(clobbers)
            .iter()
            .map(|&id| a.get_str(id))
            .collect::<Vec<_>>(),
        ["cc", "memory"]
    );
    let [out] = *a.get_asm_operands(outputs) else {
        panic!()
    };
    assert_eq!(a.get_str(out.constraint), "=r");
    assert_eq!(a.expr(out.expr).kind, E::VarRef(var));
    assert_eq!(a.expr(out.expr).span, Span::new(9, 8, 7));
    let input = a.get_asm_operands(inputs);
    assert_eq!(input.len(), 2);
    for (op, n) in input.iter().zip([82, 22]) {
        assert_eq!(a.get_str(op.constraint), "r");
        assert_eq!(a.expr(op.expr).kind, E::IntLit(n));
    }
    let S::Expr(e) = a.stmt(launch).kind else {
        panic!()
    };
    let E::CudaLaunch {
        callee,
        config,
        args,
    } = a.expr(e).kind
    else {
        panic!()
    };
    let E::Cast {
        src,
        kind: CastKind::FuncToPtrDecay,
        ..
    } = a.expr(callee).kind
    else {
        panic!()
    };
    assert_eq!(a.expr(src).kind, E::GlobalRef(roots[1]));
    assert_eq!(
        a.get_expr_slice(config)
            .iter()
            .map(|&v| a.expr(v).kind)
            .collect::<Vec<_>>(),
        [22, 42, 62].map(E::IntLit)
    );
    assert_eq!(a.expr(a.get_expr_slice(args)[0]).kind, E::IntLit(82));
}

#[test]
fn cuda_rejects_conflicting_kernel_abi_and_unevaluated_wrong_arity() {
    let mut m = source();
    let launch = m
        .arena
        .exprs
        .iter()
        .position(|e| matches!(e.kind, E::CudaLaunch { .. }))
        .unwrap();
    let id = ExprId(launch as u32);
    let E::CudaLaunch { callee, config, .. } = m.arena.expr(id).kind else {
        panic!()
    };
    let one = m.arena.int_lit(1, T::I32, SP);
    let args = m.arena.push_expr_slice(&[one]);
    m.arena.expr_mut(id).kind = E::CudaLaunch {
        callee,
        config,
        args,
    };
    assert!(matches!(
        TypeChecker::new(&mut m.types, true).synth_unevaluated(&m.arena, id),
        Err(TypeError::ArityMismatch { .. })
    ));
    let mut m = source();
    let (sig, func_ty) = m.types.intern_func(FuncSig {
        ret_ty: T::VOID,
        params: vec![T::I32],
        is_variadic: false,
    });
    if let CirDecl::Function {
        sig: s, func_ty: t, ..
    } = m.arena.decl_mut(DeclId(3))
    {
        *s = sig;
        *t = func_ty;
    }
    assert!(
        outline_cuda_module(&m.types, &m.arena, &Default::default())
            .unwrap_err()
            .contains("conflicting redeclarations")
    );
    let ptr = m
        .types
        .intern_ptr_ext(T::I32, AddrSpace::Constant, TypeQuals::NONE);
    assert!(
        BuiltinId::CudaAtomicAdd
            .cuda_signature(&m.types, &[ptr, T::I32])
            .is_err()
    );
}

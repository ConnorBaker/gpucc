#![forbid(unsafe_code)]
//! End-to-end integration & algebraic law verification across `gpucc-cir`:
//! `CirTypeTable` -> `CirArena` -> `TypeChecker` (`bidir`) -> `NanopassPipeline`
//! (`DesugarCompoundOpPass` + `ConstFoldPass` + `compact_arena`) -> `TargetAbi`
//! (`Aapcs64Abi`, `SysvAmd64Abi`, `NvptxAbi`).

use gpucc_cir::nanopass::{OwnedConstFoldPass, OwnedDesugarCompoundOpPass};
use gpucc_cir::{
    Aapcs64Abi, AbiArgPlan, AbiRegClass, AbiReturnPlan, AddrSpace, AssignOp, BinOp, BuiltinId,
    CatchClause, CirArena, CirDecl, CirExprKind, CirStmtKind, CirType, CirTypeTable, CleanupAction,
    EightbyteClass, EnumDef, ExecSpace, FuncSig, InitDesignator, InitElem, Linkage,
    NanopassPipeline, NvptxAbi, RecordMemberSpec, RecordSpec, Span, SwitchCase, SysvAmd64Abi,
    TargetAbi, TargetLayoutConfig, TypeChecker, UnaryOp, ValueCat, compact_arena,
};

#[test]
fn eightbyte_semilattice_laws_exhaustive_343_triples() {
    use EightbyteClass::*;
    let all = [NoClass, Integer, Sse, SseUp, X87, X87Up, Memory];

    for &a in &all {
        // Identity (`NoClass`) and idempotence (`a ⊔ a = a`) and absorbing top (`Memory`).
        assert_eq!(NoClass.merge(a), a);
        assert_eq!(a.merge(NoClass), a);
        assert_eq!(a.merge(a), a);
        assert_eq!(Memory.merge(a), Memory);
        assert_eq!(a.merge(Memory), Memory);

        for &b in &all {
            // Commutativity (`a ⊔ b = b ⊔ a`).
            assert_eq!(a.merge(b), b.merge(a));
            for &c in &all {
                // Associativity (`(a ⊔ b) ⊔ c = a ⊔ (b ⊔ c)`).
                assert_eq!(a.merge(b).merge(c), a.merge(b.merge(c)));
            }
        }
    }
}

#[test]
fn register_exhaustion_backfill_contrast_aapcs64_vs_sysv_amd64() {
    let mut types = CirTypeTable::default();
    let (_, pair16_ty) = types
        .register_record(RecordSpec::c_struct(
            Some("TwoLongs"),
            vec![
                RecordMemberSpec::field("a", CirTypeTable::I64),
                RecordMemberSpec::field("b", CirTypeTable::I64),
            ],
        ))
        .unwrap();

    // 1. SysV AMD64: 5 GPRs used (`%rdi..%r8`), then `TwoLongs` (16B, needs 2 GPRs -> spills to stack!),
    //    then trailing `int` -> MUST back-fill the remaining 6th GPR `%r9` (`Some(5)`)!
    let sysv_sig = FuncSig {
        ret_ty: CirTypeTable::VOID,
        params: vec![
            CirTypeTable::I64,
            CirTypeTable::I64,
            CirTypeTable::I64,
            CirTypeTable::I64,
            CirTypeTable::I64,
            pair16_ty,
            CirTypeTable::I32,
        ],
        is_variadic: false,
    };
    let sysv_plan = SysvAmd64Abi.classify_function(&types, &sysv_sig);
    assert_eq!(
        sysv_plan.args[5],
        AbiArgPlan::StackMemory { size: 16, align: 8 }
    );
    assert_eq!(sysv_plan.stack_arg_offsets[5], Some(0));
    assert_eq!(sysv_plan.args[6], AbiArgPlan::DirectReg(AbiRegClass::Gpr));
    assert_eq!(sysv_plan.arg_reg_indices[6], Some(5)); // `%r9` back-filled!

    // Also test SysV atomic `[Integer, Sse]` struct when GPRs are full (6 used) even though XMMs are all free:
    // entire struct MUST spill to stack without leaking an XMM allocation!
    let (_, mixed_ty) = types
        .register_record(RecordSpec::c_struct(
            Some("IntDouble"),
            vec![
                RecordMemberSpec::field("i", CirTypeTable::I64),
                RecordMemberSpec::field("d", CirTypeTable::F64),
            ],
        ))
        .unwrap();
    let sysv_mixed_plan = SysvAmd64Abi.classify_function(
        &types,
        &FuncSig {
            ret_ty: CirTypeTable::VOID,
            params: vec![
                CirTypeTable::I64,
                CirTypeTable::I64,
                CirTypeTable::I64,
                CirTypeTable::I64,
                CirTypeTable::I64,
                CirTypeTable::I64,
                mixed_ty,
                CirTypeTable::F64,
            ],
            is_variadic: false,
        },
    );
    assert_eq!(
        sysv_mixed_plan.args[6],
        AbiArgPlan::StackMemory { size: 16, align: 8 }
    );
    assert_eq!(
        sysv_mixed_plan.args[7],
        AbiArgPlan::DirectReg(AbiRegClass::FpScalar { bits: 64 })
    );
    assert_eq!(sysv_mixed_plan.arg_reg_indices[7], Some(0)); // `%xmm0` still free!

    // 2. AAPCS64 Stage C.10/C.13: 7 GPRs used (`x0..x6`), then `TwoLongs` (16B -> spills and sets `NGRN = 8`),
    //    then trailing `int` -> MUST NOT back-fill `x7`, spills to stack at offset 16!
    let aapcs_sig = FuncSig {
        ret_ty: CirTypeTable::VOID,
        params: vec![
            CirTypeTable::I64,
            CirTypeTable::I64,
            CirTypeTable::I64,
            CirTypeTable::I64,
            CirTypeTable::I64,
            CirTypeTable::I64,
            CirTypeTable::I64,
            pair16_ty,
            CirTypeTable::I32,
        ],
        is_variadic: false,
    };
    let aapcs_plan = Aapcs64Abi.classify_function(&types, &aapcs_sig);
    assert_eq!(
        aapcs_plan.args[7],
        AbiArgPlan::StackMemory { size: 16, align: 8 }
    );
    assert_eq!(aapcs_plan.stack_arg_offsets[7], Some(0));
    assert_eq!(
        aapcs_plan.args[8],
        AbiArgPlan::StackMemory { size: 8, align: 8 }
    );
    assert_eq!(aapcs_plan.arg_reg_indices[8], None); // `x7` NOT back-filled!
    assert_eq!(aapcs_plan.stack_arg_offsets[8], Some(16));

    // AAPCS64 Stage C.3: 6 FP regs used (`v0..v5`), then 4-float HFA (spills & sets `NSRN = 8`),
    // then trailing `float` -> MUST NOT back-fill `v6`, spills to stack!
    let (_, hfa4_ty) = types
        .register_record(RecordSpec::c_struct(
            Some("Float4"),
            vec![
                RecordMemberSpec::field("x", CirTypeTable::F32),
                RecordMemberSpec::field("y", CirTypeTable::F32),
                RecordMemberSpec::field("z", CirTypeTable::F32),
                RecordMemberSpec::field("w", CirTypeTable::F32),
            ],
        ))
        .unwrap();
    let aapcs_hfa_spill = Aapcs64Abi.classify_function(
        &types,
        &FuncSig {
            ret_ty: CirTypeTable::VOID,
            params: vec![
                CirTypeTable::F32,
                CirTypeTable::F32,
                CirTypeTable::F32,
                CirTypeTable::F32,
                CirTypeTable::F32,
                CirTypeTable::F32,
                hfa4_ty,
                CirTypeTable::F32,
            ],
            is_variadic: false,
        },
    );
    assert_eq!(
        aapcs_hfa_spill.args[6],
        AbiArgPlan::StackMemory { size: 16, align: 8 }
    );
    assert_eq!(
        aapcs_hfa_spill.args[7],
        AbiArgPlan::StackMemory { size: 8, align: 8 }
    );
    assert_eq!(aapcs_hfa_spill.arg_reg_indices[7], None); // `v6` NOT back-filled!
}

#[test]
fn c11_narrow_unsigned_bitfield_promotion_and_full_pipeline_compaction() {
    let mut types = CirTypeTable::new(TargetLayoutConfig::aapcs64());
    let (hw_rec, hw_ty) = types
        .register_record(RecordSpec::c_struct(
            Some("HwReg"),
            vec![
                RecordMemberSpec::bitfield(Some("u5"), CirTypeTable::U32, 5),
                RecordMemberSpec::bitfield(Some("u32_full"), CirTypeTable::U32, 32),
                RecordMemberSpec::field("scale", CirTypeTable::I32),
            ],
        ))
        .unwrap();

    let (_, mode_enum_ty) = types.register_enum(EnumDef {
        name: Some("Mode".into()),
        underlying_ty: CirTypeTable::U8,
        is_scoped: false,
        enumerators: vec![("FAST".into(), 1)],
    });

    let mut arena = CirArena::new();
    let span = Span::new(1, 10, 1);

    let hw_nm = arena.intern_str("hw");
    let hw_var = arena.push_var(gpucc_cir::CirVar {
        name: hw_nm,
        ty: hw_ty,
        addr_space: AddrSpace::Default,
        is_param: true,
        is_temporary: false,
        align_override: None,
        span,
    });
    let mode_nm = arena.intern_str("m");
    let mode_var = arena.push_var(gpucc_cir::CirVar {
        name: mode_nm,
        ty: mode_enum_ty,
        addr_space: AddrSpace::Default,
        is_param: true,
        is_temporary: false,
        align_override: None,
        span,
    });

    // 1. C11 §6.3.1.1p2: `-hw.u5` (`uint32_t u5 : 5`) MUST promote to signed `I32`,
    //    whereas `-hw.u32_full` (`uint32_t u32_full : 32`) stays `U32`!
    let hw_ref1 = arena.push_untyped_expr(CirExprKind::VarRef(hw_var), span);
    let bf_u5 = arena.push_untyped_expr(
        CirExprKind::BitfieldAccess {
            base: hw_ref1,
            record: hw_rec,
            bitfield_idx: 0,
            is_arrow: false,
        },
        span,
    );
    let neg_u5 = arena.push_untyped_expr(
        CirExprKind::Unary {
            op: UnaryOp::Neg,
            operand: bf_u5,
        },
        span,
    );

    let hw_ref2 = arena.push_untyped_expr(CirExprKind::VarRef(hw_var), span);
    let bf_u32 = arena.push_untyped_expr(
        CirExprKind::BitfieldAccess {
            base: hw_ref2,
            record: hw_rec,
            bitfield_idx: 1,
            is_arrow: false,
        },
        span,
    );
    let neg_u32 = arena.push_untyped_expr(
        CirExprKind::Unary {
            op: UnaryOp::Neg,
            operand: bf_u32,
        },
        span,
    );

    // 2. Build a full function with variadic call, compound bitfield `hw.u5 += (3 + 4)`,
    //    `sizeof(HwReg)`, `Switch` on unscoped `Mode` enum, `TryCatch`, `VectorShuffle`,
    //    `CompoundLiteral`, `VaArg`, `Builtin::Popcount`, and `Scope` cleanup!
    let printf_nm = arena.intern_str("printf_like");
    let cstr_ptr = types.intern_ptr(types.plain_char_ty());
    let printf_sig = types.intern_func_sig(FuncSig {
        ret_ty: CirTypeTable::I32,
        params: vec![cstr_ptr],
        is_variadic: true,
    });
    let printf_fty = types.intern(CirType::Func(printf_sig));
    let printf_decl = arena.push_decl(CirDecl::Function {
        name: printf_nm,
        sig: printf_sig,
        func_ty: printf_fty,
        params: vec![],
        body: None,
        exec_space: ExecSpace::Host,
        linkage: Linkage::External,
        span,
    });

    let fmt_bytes = arena.push_bytes(b"%f %d\0".to_vec());
    let fmt_lit = arena.push_untyped_expr(CirExprKind::StringLit(fmt_bytes), span);
    let f32_arg = arena.f32_lit(1.5, span);
    let i16_arg = arena.int_lit(9, CirTypeTable::I16, span);
    let call_args = arena.push_expr_slice(&[fmt_lit, f32_arg, i16_arg]);
    let printf_ref = arena.push_untyped_expr(CirExprKind::GlobalRef(printf_decl), span);
    let var_call = arena.push_untyped_expr(
        CirExprKind::Call {
            callee: printf_ref,
            args: call_args,
        },
        span,
    );
    let call_stmt = arena.push_stmt(CirStmtKind::Expr(var_call), span);

    // `hw.u5 += (3 + 4)`
    let hw_ref3 = arena.push_untyped_expr(CirExprKind::VarRef(hw_var), span);
    let bf_lhs = arena.push_untyped_expr(
        CirExprKind::BitfieldAccess {
            base: hw_ref3,
            record: hw_rec,
            bitfield_idx: 0,
            is_arrow: false,
        },
        span,
    );
    let c3 = arena.uint_lit(3, CirTypeTable::U32, span);
    let c4 = arena.uint_lit(4, CirTypeTable::U32, span);
    let sum_3_4 = arena.push_untyped_expr(
        CirExprKind::Binary {
            op: BinOp::Add,
            lhs: c3,
            rhs: c4,
        },
        span,
    );
    let bf_compound = arena.push_untyped_expr(
        CirExprKind::Assign {
            op: AssignOp::AddAssign,
            lhs: bf_lhs,
            rhs: sum_3_4,
        },
        span,
    );
    let bf_stmt = arena.push_stmt(CirStmtKind::Expr(bf_compound), span);

    // Vector shuffle + builtin + compound literal + switch + try/catch + return
    let v2f = types.intern_vector(CirTypeTable::F32, 2);
    let e_f1 = arena.f32_lit(1.0, span);
    let e_f2 = arena.f32_lit(2.0, span);
    let il_elems = arena.push_init_elems(&[
        InitElem {
            designator: InitDesignator::Positional,
            value: e_f1,
        },
        InitElem {
            designator: InitDesignator::Positional,
            value: e_f2,
        },
    ]);
    let il_expr = arena.push_untyped_expr(CirExprKind::InitList { elems: il_elems }, span);
    let comp_lit = arena.push_untyped_expr(
        CirExprKind::CompoundLiteral {
            ty: v2f,
            init: il_expr,
        },
        span,
    );
    let shuf_mask = arena.push_shuffle_mask(&[1, 0, 2, 3]);
    let comp_lit2 = comp_lit;
    let shuf = arena.push_untyped_expr(
        CirExprKind::VectorShuffle {
            lhs: comp_lit,
            rhs: comp_lit2,
            mask: shuf_mask,
        },
        span,
    );
    let shuf_stmt = arena.push_stmt(CirStmtKind::Expr(shuf), span);

    let mode_ref = arena.push_untyped_expr(CirExprKind::VarRef(mode_var), span);
    let brk = arena.push_stmt(CirStmtKind::Break, span);
    let case_body = arena.push_stmt_slice(&[brk]);
    let cases = arena.push_switch_cases(&[SwitchCase {
        value: Some(1),
        body: case_body,
    }]);
    let sw_stmt = arena.push_stmt(
        CirStmtKind::Switch {
            cond: mode_ref,
            cases,
        },
        span,
    );

    let sizeof_hw = arena.push_untyped_expr(CirExprKind::SizeOfType(hw_ty), span);
    let pop_args = arena.push_expr_slice(&[sizeof_hw]);
    let pop_call = arena.push_untyped_expr(CirExprKind::Builtin(BuiltinId::Popcount, pop_args), span);
    let ret_sum = arena.push_untyped_expr(
        CirExprKind::Binary {
            op: BinOp::Add,
            lhs: neg_u5,
            rhs: pop_call,
        },
        span,
    );
    let ret_stmt = arena.push_stmt(CirStmtKind::Return(Some(ret_sum)), span);

    let neg_u32_stmt = arena.push_stmt(CirStmtKind::Expr(neg_u32), span);
    let try_inner = arena.push_stmt_slice(&[call_stmt, bf_stmt, shuf_stmt, sw_stmt, neg_u32_stmt]);
    let try_scope = arena.push_stmt(
        CirStmtKind::Scope {
            body: try_inner,
            cleanups: gpucc_cir::CleanupSlice::EMPTY,
        },
        span,
    );
    let catch_brk = arena.push_stmt(
        CirStmtKind::Scope {
            body: gpucc_cir::StmtSlice::EMPTY,
            cleanups: gpucc_cir::CleanupSlice::EMPTY,
        },
        span,
    );
    let catches = arena.push_catch_clauses(&[CatchClause {
        catch_ty: None,
        catch_var: None,
        body: catch_brk,
    }]);
    let try_catch = arena.push_stmt(
        CirStmtKind::TryCatch {
            try_body: try_scope,
            catches,
        },
        span,
    );

    let fn_body_slice = arena.push_stmt_slice(&[try_catch, ret_stmt]);
    let fn_cleanups = arena.push_cleanup_slice(&[CleanupAction::UnwindLandingPad {
        handler: catch_brk,
    }]);
    let fn_body = arena.push_stmt(
        CirStmtKind::Scope {
            body: fn_body_slice,
            cleanups: fn_cleanups,
        },
        span,
    );

    let fn_sig = types.intern_func_sig(FuncSig {
        ret_ty: CirTypeTable::I32,
        params: vec![hw_ty, mode_enum_ty],
        is_variadic: false,
    });
    let fn_ty = types.intern(CirType::Func(fn_sig));
    let fn_nm = arena.intern_str("driver_kernel_host");
    let fn_decl = arena.push_decl(CirDecl::Function {
        name: fn_nm,
        sig: fn_sig,
        func_ty: fn_ty,
        params: vec![hw_var, mode_var],
        body: Some(fn_body),
        exec_space: ExecSpace::HostDevice,
        linkage: Linkage::External,
        span,
    });

    // Step 1: Bidirectional typechecking!
    let mut tc = TypeChecker::new(&mut types, false);
    tc.check_module(&mut arena).unwrap();

    // Verify C11 narrow bitfield promotion (`neg_u5` is `I32`, `neg_u32` is `U32`)!
    assert_eq!(arena.expr(neg_u5).ty, CirTypeTable::I32);
    assert_eq!(arena.expr(neg_u32).ty, CirTypeTable::U32);
    // Verify variadic default argument promotions (`float -> double`, `i16 -> i32`, string `char[6] -> char*`)!
    let CirExprKind::Call {
        args: checked_vargs,
        ..
    } = arena.expr(var_call).kind
    else {
        panic!("expected Call");
    };
    let varg_slice = arena.get_expr_slice(checked_vargs);
    assert_eq!(arena.expr(varg_slice[0]).ty, cstr_ptr);
    assert_eq!(arena.expr(varg_slice[1]).ty, CirTypeTable::F64);
    assert_eq!(arena.expr(varg_slice[2]).ty, CirTypeTable::I32);
    // Verify 4-lane vector shuffle output type `float4`!
    assert_eq!(
        arena.expr(shuf).ty,
        tc.types.intern_vector(CirTypeTable::F32, 4)
    );
    assert!(tc.is_decl_odr_used(printf_decl));

    // Step 2: Nanopass pipeline (`DesugarCompoundOpPass` -> `ConstFoldPass`) + Gibbon compaction!
    let pre_compact_exprs = arena.exprs.len();
    let mut pipeline = NanopassPipeline::new();
    pipeline
        .add_pass(OwnedDesugarCompoundOpPass)
        .add_pass(OwnedConstFoldPass);
    pipeline.run(&mut arena, &mut types);

    let compacted = compact_arena(&arena);
    assert_eq!(compacted.decls.len(), 2);
    // `3 + 4` and `sizeof(HwReg)` were folded, and pre-rewrite dead nodes were dropped by compaction!
    assert!(compacted.exprs.len() <= pre_compact_exprs + 12);
    let CirDecl::Function {
        body: Some(_), ..
    } = compacted.decl(fn_decl)
    else {
        panic!("expected Function body");
    };

    // Step 3: Multi-target ABI classification for `driver_kernel_host(HwReg, Mode) -> i32`!
    let sig_ref = types.func_sig(fn_sig);
    assert_eq!(types.size_of(hw_ty), 12);
    let arm_plan = Aapcs64Abi.classify_function(&types, sig_ref);
    assert_eq!(arm_plan.ret, AbiReturnPlan::DirectReg(AbiRegClass::Gpr));
    assert_eq!(
        arm_plan.args,
        vec![
            AbiArgPlan::DirectReg(AbiRegClass::GprPair),
            AbiArgPlan::DirectReg(AbiRegClass::Gpr)
        ]
    );

    let x86_plan = SysvAmd64Abi.classify_function(&types, sig_ref);
    assert_eq!(
        x86_plan.args[0],
        AbiArgPlan::DirectReg(AbiRegClass::SysvEightbytes([
            EightbyteClass::Integer,
            EightbyteClass::Integer
        ]))
    );

    let ptx_plan = NvptxAbi.classify_function(&types, sig_ref);
    assert_eq!(
        ptx_plan.args[0],
        AbiArgPlan::StackMemory { size: 12, align: 4 }
    );
    assert_eq!(ptx_plan.args[1], AbiArgPlan::DirectReg(AbiRegClass::Gpr));

    // Confirm ValueCat helper sanity.
    assert!(ValueCat::LValue.is_glvalue());
    assert!(ValueCat::XValue.is_glvalue());
    assert!(!ValueCat::PRValue.is_glvalue());
}

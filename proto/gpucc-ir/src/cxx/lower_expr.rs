//! HIR Expression Lowerer (Members, Subscripts, Type Traits, Unary/Binary Operators, Ternary & Folds).

use crate::algebra::ComputeBackend;
use crate::constexpr_eval::{ConstIntKind, ConstVal};
use crate::cuda_abi::lookup_builtin_cuda_constant;
use crate::hir::{
    GpuBuiltin, HirBinOp, HirLValue, HirOpId, HirOpKind, HirScopeId, HirStmt, HirStmtId,
    HirTypeTable, HirUnaryOp,
};
use crate::itanium_mangle::{BuiltinType, OperatorKind};

use super::ast::*;
use super::cursor::join_ns_name;
use super::lower_stmt::{FuncLowerer, LoweredVal};
use super::templates::{common_cxx_numeric_type, is_numeric_or_unscoped_enum};
use super::types::*;

impl<'a, B: ComputeBackend + Clone> FuncLowerer<'a, B> {
    pub(super) fn lower_expr(
        &mut self,
        expr: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        self.expr_depth += 1;
        let res = self.lower_expr_inner(expr, scope, out);
        self.expr_depth -= 1;
        res
    }

    pub(super) fn lower_expr_inner(
        &mut self,
        expr: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        match expr {
            CxxExpr::IntLit { val, builtin } => {
                let cxx_ty = CxxType::Builtin(*builtin);
                let hir_ty = cxx_ty.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let op = self.push_op(HirOpKind::ConstInt(*val as i64), hir_ty);
                Ok(LoweredVal {
                    op,
                    cxx_ty,
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::FloatLit(f) => {
                let op = self.push_op(HirOpKind::ConstFloat(*f), HirTypeTable::F32);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::Float),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::Float64Lit(d) => {
                let op = self.push_op(HirOpKind::ConstDouble(*d), HirTypeTable::F64);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::Double),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::BoolLit(b) => {
                let op = self.push_op(HirOpKind::ConstInt(i64::from(*b)), HirTypeTable::I8);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::bool_ty(),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::CharLit(c) => {
                let op = self.push_op(HirOpKind::ConstInt(i64::from(*c)), HirTypeTable::I8);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::Char),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::StringLit(s) => {
                let sidx = self.compiler.rodata_strings.len() as u32;
                self.compiler.rodata_strings.push(s.clone());
                let pty = self.compiler.types.intern_ptr(HirTypeTable::I8);
                let op = self.push_op(HirOpKind::StringAddr(sidx), pty);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Ptr(Box::new(CxxType::Const(Box::new(CxxType::Builtin(
                        BuiltinType::Char,
                    ))))),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::Nullptr => {
                let pty = self.compiler.types.intern_ptr(HirTypeTable::I8);
                let op = self.push_op(HirOpKind::ConstInt(0), pty);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::Nullptr),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::IsConstantEvaluated => {
                let op = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I8);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::bool_ty(),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::NoexceptExpr(_) => {
                let op = self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I8);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::bool_ty(),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::TypeTrait { kind, args } => {
                let res = self.compiler.eval_type_trait(
                    *kind,
                    args,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                )?;
                let op = self.push_op(HirOpKind::ConstInt(i64::from(res)), HirTypeTable::I8);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::bool_ty(),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::IntegerPack(_) => {
                Err("`__integer_pack(N)` must be followed by `...` pack expansion".to_string())
            }
            CxxExpr::This => {
                let cid = self
                    .enclosing_class
                    .ok_or_else(|| "`this` used outside non-static member function".to_string())?;
                let tsym = self
                    .this_sym
                    .ok_or_else(|| "`this` used inside static member function".to_string())?;
                let pty = self.symbols[tsym.0 as usize].ty;
                let op = self.push_op(HirOpKind::Var(tsym), pty);
                let inner_cls =
                    if self.compiler.func_instances[self.inst_id.0 as usize].is_const_method {
                        CxxType::Const(Box::new(CxxType::Class(cid)))
                    } else {
                        CxxType::Class(cid)
                    };
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Ptr(Box::new(inner_cls)),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::SizeofPack(pname) => {
                let len = if let Some(tp) = self.subst_env.type_packs.get(pname) {
                    tp.len()
                } else if let Some(np) = self.subst_env.nttp_packs.get(pname) {
                    np.len()
                } else if let Some(vp) = self.subst_env.pack_vars.get(pname) {
                    vp.len()
                } else {
                    return Err(format!("unknown parameter pack `{pname}` in `sizeof...`"));
                };
                let op = self.push_op(HirOpKind::ConstInt(len as i64), HirTypeTable::U64);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::ULong),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::SizeofType(te) => {
                let ty = self.resolve_local_or_global_type(te, scope)?;
                let hty = ty.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let sz = self.compiler.types.size_of(hty);
                let op = self.push_op(HirOpKind::ConstInt(i64::from(sz)), HirTypeTable::U64);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::ULong),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::SizeofExpr(inner) => {
                // Unevaluated operand: snapshot state so `sizeof(Temp(1))` or `sizeof(i++)` emits zero code & zero RAII!
                let snap_ops = self.ops.len();
                let snap_args = self.call_args.len();
                let snap_stmts = self.stmts.len();
                let snap_syms = self.symbols.len();
                let snap_strs = self.compiler.rodata_strings.len();
                let discard_scope = self.push_scope(Some(scope));
                let mut discard = Vec::new();
                let lv = self.lower_expr(inner, discard_scope, &mut discard)?;
                let hty = lv.cxx_ty.non_ref().to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let sz = self.compiler.types.size_of(hty);
                self.scope_raii[discard_scope.0 as usize].clear();
                self.ops.truncate(snap_ops);
                self.call_args.truncate(snap_args);
                self.stmts.truncate(snap_stmts);
                self.symbols.truncate(snap_syms);
                self.compiler.rodata_strings.truncate(snap_strs);
                let op = self.push_op(HirOpKind::ConstInt(i64::from(sz)), HirTypeTable::U64);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::ULong),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::AlignofType(te) => {
                let ty = self.resolve_local_or_global_type(te, scope)?;
                let hty = ty.non_ref().to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let al = self.compiler.types.align_of(hty).max(1);
                let op = self.push_op(HirOpKind::ConstInt(i64::from(al)), HirTypeTable::U64);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::ULong),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::AlignofExpr(inner) => {
                let snap_ops = self.ops.len();
                let snap_args = self.call_args.len();
                let snap_stmts = self.stmts.len();
                let snap_syms = self.symbols.len();
                let discard_scope = self.push_scope(Some(scope));
                let mut discard = Vec::new();
                let lv = self.lower_expr(inner, discard_scope, &mut discard)?;
                let hty = lv.cxx_ty.non_ref().to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let al = self.compiler.types.align_of(hty).max(1);
                self.scope_raii[discard_scope.0 as usize].clear();
                self.ops.truncate(snap_ops);
                self.call_args.truncate(snap_args);
                self.stmts.truncate(snap_stmts);
                self.symbols.truncate(snap_syms);
                let op = self.push_op(HirOpKind::ConstInt(i64::from(al)), HirTypeTable::U64);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::ULong),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::Name(qn) => self.lower_name_expr(qn, scope),
            CxxExpr::Cast { ty, expr: inner } => {
                let target_ty = self.resolve_local_or_global_type(ty, scope)?;
                let val = self.lower_expr(inner, scope, out)?;
                if target_ty.is_void() {
                    return Ok(LoweredVal {
                        op: val.op,
                        cxx_ty: CxxType::void(),
                        is_lval: false,
                        lval: None,
                    });
                }
                if target_ty.is_ref() {
                    let ptr = self.take_address_for_reference(&val, &target_ty, scope, out)?;
                    let mut derefed = self.deref_reference_ptr(ptr, &target_ty);
                    // `static_cast<T&&>(x)` (`std::move(x)`) produces an xvalue (rvalue)!
                    if target_ty.is_rvalue_ref() {
                        derefed.is_lval = false;
                    }
                    return Ok(derefed);
                }
                let op = self.coerce_cxx_scalar(&val, &target_ty);
                Ok(LoweredVal {
                    op,
                    cxx_ty: target_ty.decay(),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::Construct { ty, args, is_brace } => {
                let target_ty = self.resolve_local_or_global_type(ty, scope)?;
                if let CxxType::Class(cid) = *target_ty.unqualified() {
                    let sty = self.compiler.classes[cid.0 as usize].hir_ty;
                    if let Some(dest_ptr) = self.take_result_slot(sty) {
                        self.construct_class_at(dest_ptr, cid, args, *is_brace, scope, out)?;
                        return Ok(self.class_val_at(dest_ptr, cid, false));
                    }
                    let tmp_name = self.fresh_tmp_name("ctor_tmp");
                    let tmp_sym = self.declare_raw_sym(tmp_name, sty, scope, false);
                    self.symbols[tmp_sym.0 as usize].address_taken = true;
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: tmp_sym,
                            init: None,
                        },
                        scope,
                    ));
                    self.construct_struct_in_place(tmp_sym, cid, args, *is_brace, scope, out)?;
                    self.register_raii_if_needed(scope, tmp_sym, &target_ty);
                    self.prvalue_temps.insert(tmp_sym);
                    let op = self.push_op(HirOpKind::Var(tmp_sym), sty);
                    return Ok(LoweredVal {
                        op,
                        cxx_ty: target_ty.decay(),
                        is_lval: false,
                        lval: Some(HirLValue::Var(tmp_sym)),
                    });
                }
                let exp = self.compiler.expand_call_args(args, &self.subst_env)?;
                if let Some(first) = exp.first() {
                    let v = self.lower_expr(first, scope, out)?;
                    let op = self.coerce_cxx_scalar(&v, &target_ty);
                    Ok(LoweredVal {
                        op,
                        cxx_ty: target_ty.decay(),
                        is_lval: false,
                        lval: None,
                    })
                } else {
                    let hty = target_ty.to_hir_type(
                        &mut self.compiler.types,
                        &self.compiler.classes,
                        &self.compiler.enums,
                    );
                    Ok(LoweredVal {
                        op: self.zero_op_for_hir(hty),
                        cxx_ty: target_ty.decay(),
                        is_lval: false,
                        lval: None,
                    })
                }
            }
            CxxExpr::Member {
                base,
                qualifier,
                field,
                is_arrow,
                ..
            } => self.lower_member_access(base, qualifier.as_ref(), field, *is_arrow, scope, out),
            CxxExpr::Index { base, index } => self.lower_index_expr(base, index, scope, out),
            CxxExpr::Unary { op, expr: inner } => self.lower_unary_expr(*op, inner, scope, out),
            CxxExpr::Binary { op, lhs, rhs } => self.lower_binary_expr(*op, lhs, rhs, scope, out),
            CxxExpr::Ternary {
                cond,
                then_e,
                else_e,
            } => self.lower_ternary_expr(cond, then_e, else_e, scope, out),
            CxxExpr::Fold {
                op,
                lhs,
                rhs,
                is_unary_left,
            } => self.lower_fold_expr(*op, lhs, rhs.as_deref(), *is_unary_left, scope, out),
            CxxExpr::Call { callee, args } => self.lower_call_expr(callee, args, scope, out),
            CxxExpr::CudaLaunch {
                callee,
                config,
                args,
            } => self.lower_cuda_launch_expr(callee, config, args, scope, out),
            CxxExpr::Lambda {
                capture_default,
                captures,
                exec_space,
                is_constexpr,
                is_mutable,
                params,
                ret_ty,
                body,
            } => self.lower_lambda_expr(
                *capture_default,
                captures,
                *exec_space,
                *is_constexpr,
                *is_mutable,
                params,
                ret_ty.as_ref(),
                body,
                scope,
                out,
            ),
            CxxExpr::InitList(_) => {
                Err("initializer list requires target type context".to_string())
            }
        }
    }

    pub(super) fn deref_reference_ptr(&mut self, ptr_op: HirOpId, ref_ty: &CxxType) -> LoweredVal {
        let inner_ty = ref_ty.non_ref().clone();
        let inner_hir = inner_ty.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let deref_op = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::Deref,
                arg: ptr_op,
            },
            inner_hir,
        );
        LoweredVal {
            op: deref_op,
            cxx_ty: inner_ty,
            is_lval: true,
            lval: Some(HirLValue::Deref(ptr_op)),
        }
    }

    pub(super) fn lower_name_expr(
        &mut self,
        qn: &CxxQualName,
        scope: HirScopeId,
    ) -> Result<LoweredVal, String> {
        if let Some(single) = qn.as_single_ident() {
            if let Some(lv) = self.lookup_local(single, scope) {
                if lv.is_ref_storage {
                    let pty = self.symbols[lv.sym.0 as usize].ty;
                    let ptr_op = self.push_op(HirOpKind::Var(lv.sym), pty);
                    return Ok(self.deref_reference_ptr(ptr_op, &lv.cxx_ty));
                }
                let hty = self.symbols[lv.sym.0 as usize].ty;
                let op = self.push_op(HirOpKind::Var(lv.sym), hty);
                return Ok(LoweredVal {
                    op,
                    cxx_ty: lv.cxx_ty,
                    is_lval: !lv.is_array_ptr,
                    lval: (!lv.is_array_ptr).then_some(HirLValue::Var(lv.sym)),
                });
            }

            if let Some(cv) = self.lookup_local_const(single, scope) {
                return Ok(self.const_val_to_lowered(&cv));
            }
            if let Some(&(bty, val)) = self.subst_env.nttps.get(single) {
                let cty = CxxType::Builtin(bty);
                let hty = cty.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let op = self.push_op(HirOpKind::ConstInt(val as i64), hty);
                return Ok(LoweredVal {
                    op,
                    cxx_ty: cty,
                    is_lval: false,
                    lval: None,
                });
            }

            if let Some(cid) = self.enclosing_class {
                if let Some((scty, scval)) =
                    self.compiler.find_static_const_in_hierarchy(cid, single)
                {
                    let hty = scty.to_hir_type(
                        &mut self.compiler.types,
                        &self.compiler.classes,
                        &self.compiler.enums,
                    );
                    let op = self.const_val_to_hir_op(&scval, hty);
                    return Ok(LoweredVal {
                        op,
                        cxx_ty: scty,
                        is_lval: false,
                        lval: None,
                    });
                }
                if let Some(tsym) = self.this_sym
                    && let Some((owner_cid, hir_fidx, mut fty)) =
                        self.compiler.find_field_in_hierarchy(cid, single)
                {
                    let is_const_m =
                        self.compiler.func_instances[self.inst_id.0 as usize].is_const_method;
                    if is_const_m && !fty.is_ref() && !fty.is_const_qualified() {
                        fty = CxxType::Const(Box::new(fty));
                    }
                    let this_pty = self.symbols[tsym.0 as usize].ty;
                    let this_ptr = self.push_op(HirOpKind::Var(tsym), this_pty);
                    let owner_ptr = self.base_subobject_ptr(this_ptr, cid, owner_cid);
                    return self.access_struct_field_by_hir_idx(
                        owner_cid, owner_ptr, hir_fidx, fty, true,
                    );
                }
            }

            if let Some(cidx) = self.compiler.resolve_constant_var_fq(&self.ns_path, single, false)
            {
                let cv = &self.compiler.constant_vars[cidx as usize];
                let cxx_ty = self.compiler.constant_var_cxx_tys[cidx as usize].clone();
                let op = self.push_op(
                    HirOpKind::ConstantVar {
                        idx: cidx,
                        is_array: cv.is_array,
                    },
                    cv.var_ty,
                );
                return Ok(LoweredVal {
                    op,
                    cxx_ty,
                    is_lval: false,
                    lval: None,
                });
            }

            for pfx in self.compiler.search_namespaces(&self.ns_path) {
                let cand = join_ns_name(&pfx, single);
                if let Some(cv) = self.compiler.const_env.get_const(&cand).cloned() {
                    return Ok(self.const_val_to_lowered(&cv));
                }
            }

            if let Some((bval, bty)) = lookup_builtin_cuda_constant(single) {
                let cxx_ty = if bty == HirTypeTable::U64 {
                    CxxType::Builtin(BuiltinType::ULong)
                } else {
                    CxxType::i32_ty()
                };
                let op = self.push_op(HirOpKind::ConstInt(bval), bty);
                return Ok(LoweredVal {
                    op,
                    cxx_ty,
                    is_lval: false,
                    lval: None,
                });
            }
        }

        // 2. Qualified `TypeOrAliasOrEnum::member` (`Size<Shape<4, 8>>::value`, `Color::Red`, `Base::kVal`)!
        if qn.segments.len() >= 2 {
            let prefix_len = qn.segments.len() - 1;
            let prefix_ty_expr = CxxTypeExpr::Named(CxxQualName {
                global_root: qn.global_root,
                segments: qn.segments[..prefix_len].to_vec(),
            });
            match self.resolve_local_or_global_type(&prefix_ty_expr, scope) {
                Ok(resolved_prefix) => {
                    let member = &qn.segments.last().unwrap().0;
                    match *resolved_prefix.unqualified() {
                        CxxType::Class(cid) => {
                            if let Some((scty, scval)) =
                                self.compiler.find_static_const_in_hierarchy(cid, member)
                            {
                                let hty = scty.to_hir_type(
                                    &mut self.compiler.types,
                                    &self.compiler.classes,
                                    &self.compiler.enums,
                                );
                                let op = self.const_val_to_hir_op(&scval, hty);
                                return Ok(LoweredVal {
                                    op,
                                    cxx_ty: scty,
                                    is_lval: false,
                                    lval: None,
                                });
                            }
                        }
                        CxxType::Enum(eid) => {
                            if let Some(eval_cv) =
                                self.compiler.enums[eid.0 as usize].enumerators.get(member).cloned()
                            {
                                let ety = CxxType::Enum(eid);
                                let hty = ety.to_hir_type(
                                    &mut self.compiler.types,
                                    &self.compiler.classes,
                                    &self.compiler.enums,
                                );
                                let op = self.const_val_to_hir_op(&eval_cv, hty);
                                return Ok(LoweredVal {
                                    op,
                                    cxx_ty: ety,
                                    is_lval: false,
                                    lval: None,
                                });
                            }
                        }
                        _ => {}
                    }
                }
                Err(e)
                    if self
                        .compiler
                        .resolve_class_group_fq(&self.ns_path, qn, prefix_len)
                        .is_some() =>
                {
                    return Err(e);
                }
                Err(_) => {}
            }
        }

        // 3. Qualified namespace `__constant__` variable or `constexpr` constant (`ns::d_coeff`, `ns::kConst`)
        let rel = qn
            .segments
            .iter()
            .map(|(s, _)| s.as_str())
            .collect::<Vec<_>>()
            .join("::");
        if let Some(cidx) =
            self.compiler
                .resolve_constant_var_fq(&self.ns_path, &rel, qn.global_root)
        {
            let cv = &self.compiler.constant_vars[cidx as usize];
            let cxx_ty = self.compiler.constant_var_cxx_tys[cidx as usize].clone();
            let op = self.push_op(
                HirOpKind::ConstantVar {
                    idx: cidx,
                    is_array: cv.is_array,
                },
                cv.var_ty,
            );
            return Ok(LoweredVal {
                op,
                cxx_ty,
                is_lval: false,
                lval: None,
            });
        }
        if qn.global_root {
            if let Some(cv) = self.compiler.const_env.get_const(&rel).cloned() {
                return Ok(self.const_val_to_lowered(&cv));
            }
        } else {
            for pfx in self.compiler.search_namespaces(&self.ns_path) {
                let cand = join_ns_name(&pfx, &rel);
                if let Some(cv) = self.compiler.const_env.get_const(&cand).cloned() {
                    return Ok(self.const_val_to_lowered(&cv));
                }
            }
        }

        Err(format!("undefined C++ identifier `{rel}`"))
    }

    pub(super) fn const_val_to_lowered(&mut self, cv: &ConstVal) -> LoweredVal {
        let cxx_ty = match cv {
            ConstVal::Bool(_) => CxxType::bool_ty(),
            ConstVal::Float(_) => CxxType::Builtin(BuiltinType::Float),
            ConstVal::Int { kind, .. } => match kind {
                ConstIntKind::Bool => CxxType::bool_ty(),
                ConstIntKind::I8 => CxxType::Builtin(BuiltinType::SChar),
                ConstIntKind::U8 => CxxType::Builtin(BuiltinType::UChar),
                ConstIntKind::I16 => CxxType::Builtin(BuiltinType::Short),
                ConstIntKind::U16 => CxxType::Builtin(BuiltinType::UShort),
                ConstIntKind::I32 => CxxType::Builtin(BuiltinType::Int),
                ConstIntKind::U32 => CxxType::Builtin(BuiltinType::UInt),
                ConstIntKind::I64 => CxxType::Builtin(BuiltinType::Long),
                ConstIntKind::U64 => CxxType::Builtin(BuiltinType::ULong),
            },
            _ => CxxType::i32_ty(),
        };
        let hty = cxx_ty.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let op = self.const_val_to_hir_op(cv, hty);
        LoweredVal {
            op,
            cxx_ty,
            is_lval: false,
            lval: None,
        }
    }

    pub(super) fn lower_member_access(
        &mut self,
        base_expr: &CxxExpr,
        qualifier: Option<&CxxQualName>,
        field: &str,
        is_arrow: bool,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        // Recognize CUDA thread/block/grid coordinate intrinsics (`threadIdx.{x,y,z}`, `blockIdx.{x,y,z}`, `blockDim.{x,y,z}`, `gridDim.{x,y,z}`)!
        if !is_arrow
            && qualifier.is_none()
            && let CxxExpr::Name(qn) = base_expr
            && let Some(obj) = qn.as_single_ident()
            && let Some(b) = match (obj, field) {
                ("threadIdx", "x") => Some(GpuBuiltin::ThreadIdxX),
                ("threadIdx", "y") => Some(GpuBuiltin::ThreadIdxY),
                ("threadIdx", "z") => Some(GpuBuiltin::ThreadIdxZ),
                ("blockIdx", "x") => Some(GpuBuiltin::BlockIdxX),
                ("blockIdx", "y") => Some(GpuBuiltin::BlockIdxY),
                ("blockIdx", "z") => Some(GpuBuiltin::BlockIdxZ),
                ("blockDim", "x") => Some(GpuBuiltin::BlockDimX),
                ("blockDim", "y") => Some(GpuBuiltin::BlockDimY),
                ("blockDim", "z") => Some(GpuBuiltin::BlockDimZ),
                ("gridDim", "x") => Some(GpuBuiltin::GridDimX),
                ("gridDim", "y") => Some(GpuBuiltin::GridDimY),
                ("gridDim", "z") => Some(GpuBuiltin::GridDimZ),
                _ => None,
            }
        {
            let op = self.push_op(HirOpKind::GpuBuiltin(b), HirTypeTable::I32);
            return Ok(LoweredVal {
                op,
                cxx_ty: CxxType::Builtin(BuiltinType::UInt),
                is_lval: false,
                lval: None,
            });
        }

        let base_val = self.lower_expr(base_expr, scope, out)?;
        let (cid, base_ptr, base_is_const) = if is_arrow {
            let CxxType::Ptr(inner) = base_val.cxx_ty.non_ref().unqualified() else {
                return Err("`->` base is not a pointer".to_string());
            };
            let is_c = inner.is_const_qualified();
            let CxxType::Class(cid) = *inner.unqualified() else {
                return Err("`->` pointer does not point to a struct/class".to_string());
            };
            (cid, base_val.op, is_c)
        } else {
            let is_c = base_val.cxx_ty.non_ref().is_const_qualified();
            let CxxType::Class(cid) = *base_val.cxx_ty.non_ref().unqualified() else {
                return Err("`.` base is not a struct/class".to_string());
            };
            let ptr = self.struct_addr_op(&base_val)?;
            (cid, ptr, is_c)
        };

        let search_cid = if let Some(qual_qn) = qualifier {
            let q_ty =
                self.resolve_local_or_global_type(&CxxTypeExpr::Named(qual_qn.clone()), scope)?;
            let CxxType::Class(qcid) = *q_ty.unqualified() else {
                return Err("member qualifier does not name a class".to_string());
            };
            if !self.compiler.is_same_or_base_of(qcid, cid) {
                return Err(format!(
                    "`{}` is not a base of `{}`",
                    self.compiler.classes[qcid.0 as usize].canonical_key,
                    self.compiler.classes[cid.0 as usize].canonical_key
                ));
            }
            qcid
        } else {
            cid
        };

        if let Some((scty, scval)) = self
            .compiler
            .find_static_const_in_hierarchy(search_cid, field)
        {
            let hty = scty.to_hir_type(
                &mut self.compiler.types,
                &self.compiler.classes,
                &self.compiler.enums,
            );
            let op = self.const_val_to_hir_op(&scval, hty);
            return Ok(LoweredVal {
                op,
                cxx_ty: scty,
                is_lval: false,
                lval: None,
            });
        }

        let (owner_cid, hir_fidx, mut fty) = self
            .compiler
            .find_field_in_hierarchy(search_cid, field)
            .ok_or_else(|| {
                format!(
                    "unknown field `{field}` on `{}`",
                    self.compiler.classes[search_cid.0 as usize].canonical_key
                )
            })?;
        if base_is_const && !fty.is_ref() && !fty.is_const_qualified() {
            fty = CxxType::Const(Box::new(fty));
        }
        let owner_ptr = self.base_subobject_ptr(base_ptr, cid, owner_cid);
        self.access_struct_field_by_hir_idx(
            owner_cid,
            owner_ptr,
            hir_fidx,
            fty,
            is_arrow || base_val.is_lval,
        )
    }

    pub(super) fn access_struct_field_by_hir_idx(
        &mut self,
        owner_cid: ClassId,
        owner_ptr: HirOpId,
        hir_field_idx: u16,
        fty: CxxType,
        is_lval: bool,
    ) -> Result<LoweredVal, String> {
        let sid = self.compiler.classes[owner_cid.0 as usize].struct_id;
        let f_hir = fty.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let field_op = self.push_op(
            HirOpKind::Field {
                base: owner_ptr,
                struct_id: sid,
                field_idx: hir_field_idx,
                is_arrow: true,
            },
            f_hir,
        );
        if fty.is_ref() {
            return Ok(self.deref_reference_ptr(field_op, &fty));
        }
        Ok(LoweredVal {
            op: field_op,
            cxx_ty: fty,
            is_lval,
            lval: Some(HirLValue::Field {
                base: owner_ptr,
                struct_id: sid,
                field_idx: hir_field_idx,
                is_arrow: true,
            }),
        })
    }

    pub(super) fn lower_index_expr(
        &mut self,
        base_e: &CxxExpr,
        idx_e: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let base_val = self.lower_expr(base_e, scope, out)?;
        let idx_val = self.lower_expr(idx_e, scope, out)?;

        if let CxxType::Class(cid) = *base_val.cxx_ty.non_ref().unqualified() {
            let allows_nonconst = !base_val.cxx_ty.non_ref().is_const_qualified();
            let fid = self.compiler.resolve_method_call_with_lvals(
                cid,
                "operator[]",
                None,
                std::slice::from_ref(&idx_val.cxx_ty),
                &[idx_val.is_lval],
                allows_nonconst,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
            )?;
            let receiver_ptr = self.struct_addr_op(&base_val)?;
            let owner_cid = self.compiler.func_instances[fid.0 as usize]
                .enclosing_class
                .unwrap_or(cid);
            let this_ptr = self.base_subobject_ptr(receiver_ptr, cid, owner_cid);
            return self.emit_call_to_func_instance(
                fid,
                Some(this_ptr),
                std::slice::from_ref(&idx_val),
                scope,
                out,
            );
        }

        let elem_cxx = match base_val.cxx_ty.non_ref().unqualified() {
            CxxType::Ptr(inner) | CxxType::Array(inner, _) => (**inner).clone(),
            _ => {
                return Err(
                    "subscripted value is neither a pointer/array nor a class with `operator[]`"
                        .to_string(),
                );
            }
        };
        let elem_hir = elem_cxx.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let idx_op = self.coerce_cxx_scalar(&idx_val, &CxxType::Builtin(BuiltinType::Long));
        let op = self.push_op(
            HirOpKind::Index {
                base: base_val.op,
                index: idx_op,
            },
            elem_hir,
        );
        let elem_is_subarray = matches!(elem_cxx.unqualified(), CxxType::Array(_, _));
        Ok(LoweredVal {
            op,
            cxx_ty: elem_cxx,
            is_lval: !elem_is_subarray,
            lval: (!elem_is_subarray).then_some(HirLValue::Index {
                base: base_val.op,
                index: idx_op,
            }),
        })
    }

    pub(super) fn lower_unary_expr(
        &mut self,
        op: UnaryOp,
        inner: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        match op {
            UnaryOp::Plus => self.lower_expr(inner, scope, out),
            UnaryOp::AddrOf => {
                let val = self.lower_expr(inner, scope, out)?;
                // Allow `&constant_var` even on scalar `__constant__` symbols!
                if let HirOpKind::ConstantVar { .. } = self.ops[val.op.0 as usize].kind {
                    let inner_ty = val.cxx_ty.non_ref().clone();
                    let elem_hir = inner_ty.to_hir_type(
                        &mut self.compiler.types,
                        &self.compiler.classes,
                        &self.compiler.enums,
                    );
                    let pty = self.compiler.types.intern_ptr(elem_hir);
                    let addr = self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::AddrOf,
                            arg: val.op,
                        },
                        pty,
                    );
                    return Ok(LoweredVal {
                        op: addr,
                        cxx_ty: CxxType::Ptr(Box::new(inner_ty)),
                        is_lval: false,
                        lval: None,
                    });
                }
                let lv = val
                    .lval
                    .as_ref()
                    .ok_or_else(|| "cannot take address `&` of rvalue".to_string())?;
                let inner_ty = val.cxx_ty.non_ref().clone();
                let elem_hir = inner_ty.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let addr = self.address_of_lvalue(lv, elem_hir);
                Ok(LoweredVal {
                    op: addr,
                    cxx_ty: CxxType::Ptr(Box::new(inner_ty)),
                    is_lval: false,
                    lval: None,
                })
            }
            UnaryOp::Deref => {
                let ptr_val = self.lower_expr(inner, scope, out)?;
                let CxxType::Ptr(elem_cxx) = ptr_val.cxx_ty.decay() else {
                    return Err("cannot dereference non-pointer expression".to_string());
                };
                let elem_hir = elem_cxx.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let deref = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::Deref,
                        arg: ptr_val.op,
                    },
                    elem_hir,
                );
                Ok(LoweredVal {
                    op: deref,
                    cxx_ty: (*elem_cxx).clone(),
                    is_lval: true,
                    lval: Some(HirLValue::Deref(ptr_val.op)),
                })
            }
            UnaryOp::Neg => {
                let v = self.lower_expr(inner, scope, out)?;
                let res_ty = if v.cxx_ty.is_double() {
                    CxxType::Builtin(BuiltinType::Double)
                } else if v.cxx_ty.is_float() {
                    CxxType::Builtin(BuiltinType::Float)
                } else {
                    common_cxx_numeric_type(&v.cxx_ty, &v.cxx_ty, &self.compiler.enums)
                };
                let arg = self.coerce_cxx_scalar(&v, &res_ty);
                let hty = self.ops[arg.0 as usize].ty;
                let neg = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::Neg,
                        arg,
                    },
                    hty,
                );
                Ok(LoweredVal {
                    op: neg,
                    cxx_ty: res_ty,
                    is_lval: false,
                    lval: None,
                })
            }
            UnaryOp::BitNot => {
                let v = self.lower_expr(inner, scope, out)?;
                if let CxxType::Class(cid) = *v.cxx_ty.non_ref().unqualified() {
                    let allows_nc = !v.cxx_ty.non_ref().is_const_qualified();
                    if let Ok(fid) = self.compiler.resolve_method_call(
                        cid,
                        "operator~",
                        None,
                        &[],
                        allows_nc,
                        &self.ns_path,
                        self.enclosing_class,
                        &self.subst_env,
                    ) {
                        let rptr = self.struct_addr_op(&v)?;
                        let owner = self.compiler.func_instances[fid.0 as usize]
                            .enclosing_class
                            .unwrap_or(cid);
                        let tptr = self.base_subobject_ptr(rptr, cid, owner);
                        return self.emit_call_to_func_instance(fid, Some(tptr), &[], scope, out);
                    }
                }
                let res_ty = common_cxx_numeric_type(&v.cxx_ty, &v.cxx_ty, &self.compiler.enums);
                let arg = self.coerce_cxx_scalar(&v, &res_ty);
                let hty = self.ops[arg.0 as usize].ty;
                let bn = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::BitNot,
                        arg,
                    },
                    hty,
                );
                Ok(LoweredVal {
                    op: bn,
                    cxx_ty: res_ty,
                    is_lval: false,
                    lval: None,
                })
            }
            UnaryOp::LogNot => {
                let v = self.lower_expr(inner, scope, out)?;
                let cond_i32 = self.to_cond_op(&v);
                let inv_i32 = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::LogNot,
                        arg: cond_i32,
                    },
                    HirTypeTable::I32,
                );
                let b8 = self.coerce_hir_op(inv_i32, HirTypeTable::I8);
                Ok(LoweredVal {
                    op: b8,
                    cxx_ty: CxxType::bool_ty(),
                    is_lval: false,
                    lval: None,
                })
            }
            UnaryOp::PreInc | UnaryOp::PostInc | UnaryOp::PreDec | UnaryOp::PostDec => {
                let v = self.lower_expr(inner, scope, out)?;
                let lv = v.lval.clone().ok_or_else(|| {
                    "operand of `++`/`--` must be a modifiable lvalue".to_string()
                })?;
                let hty = self.ops[v.op.0 as usize].ty;
                let save_old = matches!(op, UnaryOp::PostInc | UnaryOp::PostDec);
                let old_op = if save_old {
                    let tname = self.fresh_tmp_name("post_old");
                    let tsym = self.declare_raw_sym(tname, hty, scope, false);
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: tsym,
                            init: Some(v.op),
                        },
                        scope,
                    ));
                    Some(self.push_op(HirOpKind::Var(tsym), hty))
                } else {
                    None
                };

                let is_inc = matches!(op, UnaryOp::PreInc | UnaryOp::PostInc);
                let updated = if let CxxType::Ptr(elem_cxx) = v.cxx_ty.decay() {
                    let elem_hir = elem_cxx.to_hir_type(
                        &mut self.compiler.types,
                        &self.compiler.classes,
                        &self.compiler.enums,
                    );
                    let delta = if is_inc { 1 } else { -1 };
                    let idx = self.push_op(HirOpKind::ConstInt(delta), HirTypeTable::I64);
                    let elem = self.push_op(
                        HirOpKind::Index {
                            base: v.op,
                            index: idx,
                        },
                        elem_hir,
                    );
                    self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::AddrOf,
                            arg: elem,
                        },
                        hty,
                    )
                } else {
                    let one = if hty == HirTypeTable::F32 {
                        self.push_op(HirOpKind::ConstFloat(1.0), HirTypeTable::F32)
                    } else if hty == HirTypeTable::F64 {
                        self.push_op(HirOpKind::ConstDouble(1.0), HirTypeTable::F64)
                    } else {
                        self.push_op(HirOpKind::ConstInt(1), hty)
                    };
                    self.push_op(
                        HirOpKind::Binary {
                            op: if is_inc { HirBinOp::Add } else { HirBinOp::Sub },
                            lhs: v.op,
                            rhs: one,
                        },
                        hty,
                    )
                };
                out.push(self.push_stmt(
                    HirStmt::Assign {
                        target: lv.clone(),
                        value: updated,
                    },
                    scope,
                ));
                if let Some(old) = old_op {
                    Ok(LoweredVal {
                        op: old,
                        cxx_ty: v.cxx_ty.decay(),
                        is_lval: false,
                        lval: None,
                    })
                } else {
                    Ok(LoweredVal {
                        op: updated,
                        cxx_ty: v.cxx_ty,
                        is_lval: true,
                        lval: Some(lv),
                    })
                }
            }
        }
    }

    pub(super) fn lower_binary_expr(
        &mut self,
        op: BinOp,
        lhs_e: &CxxExpr,
        rhs_e: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        if op == BinOp::Comma {
            let _ = self.lower_expr(lhs_e, scope, out)?;
            return self.lower_expr(rhs_e, scope, out);
        }

        let lhs_val = self.lower_expr(lhs_e, scope, out)?;

        // Short-circuit `&&` / `||` on built-in types BEFORE evaluating `rhs_e`!
        if matches!(op, BinOp::LogAnd | BinOp::LogOr)
            && !matches!(lhs_val.cxx_ty.non_ref().unqualified(), CxxType::Class(_))
        {
            let l_cond = self.to_cond_op(&lhs_val);
            let rhs_scope = self.push_scope(Some(scope));
            let mut rhs_stmts = Vec::new();
            let rhs_val = self.lower_expr(rhs_e, rhs_scope, &mut rhs_stmts)?;
            if rhs_stmts.is_empty() && self.scope_raii[rhs_scope.0 as usize].is_empty() {
                let r_cond = self.to_cond_op(&rhs_val);
                let bop = if op == BinOp::LogAnd {
                    HirBinOp::LogAnd
                } else {
                    HirBinOp::LogOr
                };
                let b32 = self.push_op(
                    HirOpKind::Binary {
                        op: bop,
                        lhs: l_cond,
                        rhs: r_cond,
                    },
                    HirTypeTable::I32,
                );
                let b8 = self.coerce_hir_op(b32, HirTypeTable::I8);
                return Ok(LoweredVal {
                    op: b8,
                    cxx_ty: CxxType::bool_ty(),
                    is_lval: false,
                    lval: None,
                });
            }
            let res_name = self.fresh_tmp_name("sc_bool");
            let res_sym = self.declare_raw_sym(res_name, HirTypeTable::I8, scope, false);
            let default_bit = i64::from(op == BinOp::LogOr);
            let def_op = self.push_op(HirOpKind::ConstInt(default_bit), HirTypeTable::I8);
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym: res_sym,
                    init: Some(def_op),
                },
                scope,
            ));
            let r_cond = self.to_cond_op(&rhs_val);
            let r_b8 = self.coerce_hir_op(r_cond, HirTypeTable::I8);
            rhs_stmts.push(self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Var(res_sym),
                    value: r_b8,
                },
                rhs_scope,
            ));
            self.hoist_conditional_raii_from_branch(rhs_scope, scope, out, &mut rhs_stmts);
            let rhs_slice = self.pack_slice(&rhs_stmts);
            let (then_slice, else_slice) = if op == BinOp::LogAnd {
                (rhs_slice, (0, 0))
            } else {
                ((0, 0), rhs_slice)
            };
            out.push(self.push_stmt(
                HirStmt::If {
                    cond: l_cond,
                    then_slice,
                    else_slice,
                },
                scope,
            ));
            return Ok(LoweredVal {
                op: self.push_op(HirOpKind::Var(res_sym), HirTypeTable::I8),
                cxx_ty: CxxType::bool_ty(),
                is_lval: false,
                lval: None,
            });
        }

        let rhs_val = self.lower_expr(rhs_e, scope, out)?;

        // Overloaded operator resolution on class/struct/enum operands!
        let has_user_defined_operand = matches!(
            lhs_val.cxx_ty.non_ref().unqualified(),
            CxxType::Class(_) | CxxType::Enum(_)
        ) || matches!(
            rhs_val.cxx_ty.non_ref().unqualified(),
            CxxType::Class(_) | CxxType::Enum(_)
        );
        if has_user_defined_operand
            && let Some(opk) = op.to_operator_kind()
        {
            let op_name = operator_func_name(opk);
            if let CxxType::Class(cid) = *lhs_val.cxx_ty.non_ref().unqualified() {
                let allows_nc = !lhs_val.cxx_ty.non_ref().is_const_qualified();
                if let Ok(fid) = self.compiler.resolve_method_call_with_lvals(
                    cid,
                    op_name,
                    None,
                    std::slice::from_ref(&rhs_val.cxx_ty),
                    &[rhs_val.is_lval],
                    allows_nc,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                ) {
                    let receiver_ptr = self.struct_addr_op(&lhs_val)?;
                    let owner_cid = self.compiler.func_instances[fid.0 as usize]
                        .enclosing_class
                        .unwrap_or(cid);
                    let this_ptr = self.base_subobject_ptr(receiver_ptr, cid, owner_cid);
                    return self.emit_call_to_func_instance(
                        fid,
                        Some(this_ptr),
                        std::slice::from_ref(&rhs_val),
                        scope,
                        out,
                    );
                }
            }
            if op != BinOp::Assign {
                let mut search_ns = self.ns_path.clone();
                if search_ns.is_empty() {
                    match lhs_val.cxx_ty.non_ref().unqualified() {
                        CxxType::Class(cid) => {
                            search_ns = self.compiler.classes[cid.0 as usize].ns_path.clone();
                        }
                        CxxType::Enum(eid) => {
                            search_ns = self.compiler.enums[eid.0 as usize].ns_path.clone();
                        }
                        _ => {}
                    }
                }
                let qn = CxxQualName::simple(op_name.to_string());
                let atys = [lhs_val.cxx_ty.clone(), rhs_val.cxx_ty.clone()];
                let alvs = [lhs_val.is_lval, rhs_val.is_lval];
                if let Ok(fid) = self.compiler.resolve_free_or_static_call(
                    &qn,
                    &atys,
                    &alvs,
                    &search_ns,
                    self.enclosing_class,
                    &self.subst_env,
                ) {
                    return self.emit_call_to_func_instance(
                        fid,
                        None,
                        &[lhs_val, rhs_val],
                        scope,
                        out,
                    );
                }
            }
        }

        // Default struct/scalar assignment `s1 = s2`
        if op == BinOp::Assign {
            let lv = lhs_val
                .lval
                .clone()
                .ok_or_else(|| "left-hand side of `=` is not an lvalue".to_string())?;
            if let CxxType::Class(lcid) = *lhs_val.cxx_ty.non_ref().unqualified() {
                // Save `lhs`'s dynamic `vptr` across default memberwise assignment so polymorphic
                // base-reference assignment (`Base& b = d; b = other_base;`) never overwrites `d`'s `vptr`!
                let saved_vptr_sym = if self.compiler.classes[lcid.0 as usize].is_polymorphic {
                    let lhs_ptr = self.struct_addr_op(&lhs_val)?;
                    let u64_ptr = self.compiler.types.intern_ptr(HirTypeTable::U64);
                    let u64_ptr_ptr = self.compiler.types.intern_ptr(u64_ptr);
                    let slot_p = self.coerce_hir_op(lhs_ptr, u64_ptr_ptr);
                    let cur_vp = self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::Deref,
                            arg: slot_p,
                        },
                        u64_ptr,
                    );
                    let vtmp = self.fresh_tmp_name("keep_vptr");
                    let vsym = self.declare_raw_sym(vtmp, u64_ptr, scope, false);
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: vsym,
                            init: Some(cur_vp),
                        },
                        scope,
                    ));
                    Some((slot_p, vsym, u64_ptr))
                } else {
                    None
                };

                let rhs_op = if let CxxType::Class(rcid) = *rhs_val.cxx_ty.non_ref().unqualified()
                    && rcid != lcid
                    && self.compiler.is_same_or_base_of(lcid, rcid)
                {
                    let r_ptr = self.struct_addr_op(&rhs_val)?;
                    let b_ptr = self.base_subobject_ptr(r_ptr, rcid, lcid);
                    let b_sty = self.compiler.classes[lcid.0 as usize].hir_ty;
                    self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::Deref,
                            arg: b_ptr,
                        },
                        b_sty,
                    )
                } else {
                    rhs_val.op
                };

                out.push(self.push_stmt(
                    HirStmt::Assign {
                        target: lv.clone(),
                        value: rhs_op,
                    },
                    scope,
                ));
                if let Some((slot_p, vsym, u64_ptr)) = saved_vptr_sym {
                    let vp = self.push_op(HirOpKind::Var(vsym), u64_ptr);
                    out.push(self.push_stmt(
                        HirStmt::Assign {
                            target: HirLValue::Deref(slot_p),
                            value: vp,
                        },
                        scope,
                    ));
                }
                return Ok(LoweredVal {
                    op: lhs_val.op,
                    cxx_ty: lhs_val.cxx_ty,
                    is_lval: true,
                    lval: Some(lv),
                });
            }
            let coerced = self.coerce_cxx_scalar(&rhs_val, &lhs_val.cxx_ty.decay());
            out.push(self.push_stmt(
                HirStmt::Assign {
                    target: lv.clone(),
                    value: coerced,
                },
                scope,
            ));
            return Ok(LoweredVal {
                op: coerced,
                cxx_ty: lhs_val.cxx_ty,
                is_lval: true,
                lval: Some(lv),
            });
        }

        // Compound assignment `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`, `<<=`, `>>=`
        if let Some(base_op) = op.compound_base() {
            let lv = lhs_val.lval.clone().ok_or_else(|| {
                "left-hand side of compound assignment is not an lvalue".to_string()
            })?;
            let computed = self.eval_scalar_binary_values(base_op, &lhs_val, &rhs_val)?;
            let coerced = self.coerce_cxx_scalar(&computed, &lhs_val.cxx_ty.decay());
            out.push(self.push_stmt(
                HirStmt::Assign {
                    target: lv.clone(),
                    value: coerced,
                },
                scope,
            ));
            return Ok(LoweredVal {
                op: coerced,
                cxx_ty: lhs_val.cxx_ty,
                is_lval: true,
                lval: Some(lv),
            });
        }

        self.eval_scalar_binary_values(op, &lhs_val, &rhs_val)
    }

    pub(super) fn eval_scalar_binary_values(
        &mut self,
        op: BinOp,
        lhs_val: &LoweredVal,
        rhs_val: &LoweredVal,
    ) -> Result<LoweredVal, String> {
        let ld = lhs_val.cxx_ty.decay();
        let rd = rhs_val.cxx_ty.decay();

        // Pointer arithmetic (`ptr + k`, `k + ptr`, `ptr - k`, `ptr - ptr`)
        match (op, &ld, &rd) {
            (BinOp::Add, CxxType::Ptr(inner), _)
                if is_numeric_or_unscoped_enum(&rd, &self.compiler.enums) =>
            {
                let elem_hir = inner.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let pty =
                    ld.to_hir_type(&mut self.compiler.types, &self.compiler.classes, &self.compiler.enums);
                let base_ptr = self.coerce_hir_op(lhs_val.op, pty);
                let idx = self.coerce_cxx_scalar(rhs_val, &CxxType::Builtin(BuiltinType::Long));
                let elem = self.push_op(
                    HirOpKind::Index {
                        base: base_ptr,
                        index: idx,
                    },
                    elem_hir,
                );
                let addr = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: elem,
                    },
                    pty,
                );
                return Ok(LoweredVal {
                    op: addr,
                    cxx_ty: ld,
                    is_lval: false,
                    lval: None,
                });
            }
            (BinOp::Add, _, CxxType::Ptr(inner))
                if is_numeric_or_unscoped_enum(&ld, &self.compiler.enums) =>
            {
                let elem_hir = inner.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let pty =
                    rd.to_hir_type(&mut self.compiler.types, &self.compiler.classes, &self.compiler.enums);
                let base_ptr = self.coerce_hir_op(rhs_val.op, pty);
                let idx = self.coerce_cxx_scalar(lhs_val, &CxxType::Builtin(BuiltinType::Long));
                let elem = self.push_op(
                    HirOpKind::Index {
                        base: base_ptr,
                        index: idx,
                    },
                    elem_hir,
                );
                let addr = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: elem,
                    },
                    pty,
                );
                return Ok(LoweredVal {
                    op: addr,
                    cxx_ty: rd,
                    is_lval: false,
                    lval: None,
                });
            }
            (BinOp::Sub, CxxType::Ptr(inner), _)
                if is_numeric_or_unscoped_enum(&rd, &self.compiler.enums) =>
            {
                let elem_hir = inner.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let pty =
                    ld.to_hir_type(&mut self.compiler.types, &self.compiler.classes, &self.compiler.enums);
                let base_ptr = self.coerce_hir_op(lhs_val.op, pty);
                let idx = self.coerce_cxx_scalar(rhs_val, &CxxType::Builtin(BuiltinType::Long));
                let neg_idx = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::Neg,
                        arg: idx,
                    },
                    HirTypeTable::I64,
                );
                let elem = self.push_op(
                    HirOpKind::Index {
                        base: base_ptr,
                        index: neg_idx,
                    },
                    elem_hir,
                );
                let addr = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: elem,
                    },
                    pty,
                );
                return Ok(LoweredVal {
                    op: addr,
                    cxx_ty: ld,
                    is_lval: false,
                    lval: None,
                });
            }
            (BinOp::Sub, CxxType::Ptr(inner), CxxType::Ptr(_)) => {
                let elem_hir = inner.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let stride = i64::from(self.compiler.types.size_of(elem_hir).max(1));
                let l64 = self.coerce_hir_op(lhs_val.op, HirTypeTable::I64);
                let r64 = self.coerce_hir_op(rhs_val.op, HirTypeTable::I64);
                let diff = self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::Sub,
                        lhs: l64,
                        rhs: r64,
                    },
                    HirTypeTable::I64,
                );
                let out_op = if stride == 1 {
                    diff
                } else {
                    let s_op = self.push_op(HirOpKind::ConstInt(stride), HirTypeTable::I64);
                    self.push_op(
                        HirOpKind::Binary {
                            op: HirBinOp::Div,
                            lhs: diff,
                            rhs: s_op,
                        },
                        HirTypeTable::I64,
                    )
                };
                return Ok(LoweredVal {
                    op: out_op,
                    cxx_ty: CxxType::Builtin(BuiltinType::Long),
                    is_lval: false,
                    lval: None,
                });
            }
            _ => {}
        }

        let (hir_op, is_cmp) = match op {
            BinOp::Add => (HirBinOp::Add, false),
            BinOp::Sub => (HirBinOp::Sub, false),
            BinOp::Mul => (HirBinOp::Mul, false),
            BinOp::Div => (HirBinOp::Div, false),
            BinOp::Rem => (HirBinOp::Rem, false),
            BinOp::BitAnd => (HirBinOp::BitAnd, false),
            BinOp::BitOr => (HirBinOp::BitOr, false),
            BinOp::BitXor => (HirBinOp::BitXor, false),
            BinOp::Shl => (HirBinOp::Shl, false),
            BinOp::Shr => (HirBinOp::Shr, false),
            BinOp::Eq => (HirBinOp::Eq, true),
            BinOp::Ne => (HirBinOp::Ne, true),
            BinOp::Lt => (HirBinOp::Lt, true),
            BinOp::Le => (HirBinOp::Le, true),
            BinOp::Gt => (HirBinOp::Gt, true),
            BinOp::Ge => (HirBinOp::Ge, true),
            _ => return Err(format!("unsupported scalar binary op `{op:?}`")),
        };

        let involves_ptr = matches!(ld, CxxType::Ptr(_) | CxxType::Builtin(BuiltinType::Nullptr))
            || matches!(rd, CxxType::Ptr(_) | CxxType::Builtin(BuiltinType::Nullptr));
        if is_cmp && involves_ptr {
            let l = self.coerce_hir_op(lhs_val.op, HirTypeTable::U64);
            let r = self.coerce_hir_op(rhs_val.op, HirTypeTable::U64);
            let c32 = self.push_op(
                HirOpKind::Binary {
                    op: hir_op,
                    lhs: l,
                    rhs: r,
                },
                HirTypeTable::I32,
            );
            let b8 = self.coerce_hir_op(c32, HirTypeTable::I8);
            return Ok(LoweredVal {
                op: b8,
                cxx_ty: CxxType::bool_ty(),
                is_lval: false,
                lval: None,
            });
        }

        let common_cxx = if matches!(op, BinOp::Shl | BinOp::Shr) {
            common_cxx_numeric_type(&ld, &ld, &self.compiler.enums)
        } else {
            common_cxx_numeric_type(&ld, &rd, &self.compiler.enums)
        };

        let common_hir = common_cxx.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let lhs_op = self.coerce_cxx_scalar(lhs_val, &common_cxx);
        let rhs_op = if matches!(op, BinOp::Shl | BinOp::Shr) {
            let r = self.coerce_cxx_scalar(rhs_val, &CxxType::i32_ty());
            self.coerce_hir_op(r, common_hir)
        } else {
            self.coerce_cxx_scalar(rhs_val, &common_cxx)
        };

        if is_cmp {
            let c32 = self.push_op(
                HirOpKind::Binary {
                    op: hir_op,
                    lhs: lhs_op,
                    rhs: rhs_op,
                },
                HirTypeTable::I32,
            );
            let b8 = self.coerce_hir_op(c32, HirTypeTable::I8);
            Ok(LoweredVal {
                op: b8,
                cxx_ty: CxxType::bool_ty(),
                is_lval: false,
                lval: None,
            })
        } else {
            let res = self.push_op(
                HirOpKind::Binary {
                    op: hir_op,
                    lhs: lhs_op,
                    rhs: rhs_op,
                },
                common_hir,
            );
            Ok(LoweredVal {
                op: res,
                cxx_ty: common_cxx,
                is_lval: false,
                lval: None,
            })
        }
    }

    fn try_peek_ternary_construct_class(
        &mut self,
        then_e: &CxxExpr,
        else_e: &CxxExpr,
        scope: HirScopeId,
    ) -> Option<ClassId> {
        for cand in [then_e, else_e] {
            match cand {
                CxxExpr::Construct { ty, .. } => {
                    if let Ok(resolved) = self.resolve_local_or_global_type(ty, scope)
                        && !resolved.is_ref()
                        && let CxxType::Class(cid) = *resolved.unqualified()
                    {
                        return Some(cid);
                    }
                }
                CxxExpr::Ternary {
                    then_e: sub_t,
                    else_e: sub_e,
                    ..
                } => {
                    if let Some(cid) = self.try_peek_ternary_construct_class(sub_t, sub_e, scope) {
                        return Some(cid);
                    }
                }
                _ => {}
            }
        }
        None
    }

    pub(super) fn lower_ternary_expr(
        &mut self,
        cond_e: &CxxExpr,
        then_e: &CxxExpr,
        else_e: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let cond_v = self.lower_expr(cond_e, scope, out)?;
        let cond_op = self.to_cond_op(&cond_v);

        let offered_slot = self.peek_result_slot();
        let prealloc_prvalue_sym = if offered_slot.is_none()
            && let Some(pcid) = self.try_peek_ternary_construct_class(then_e, else_e, scope)
        {
            let sty = self.compiler.classes[pcid.0 as usize].hir_ty;
            let tmp_name = self.fresh_tmp_name("tern");
            let tmp_sym = self.declare_raw_sym(tmp_name, sty, scope, false);
            self.symbols[tmp_sym.0 as usize].address_taken = true;
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym: tmp_sym,
                    init: None,
                },
                scope,
            ));
            let ptr = self.addr_of_sym(tmp_sym);
            Some((tmp_sym, ptr, sty))
        } else {
            None
        };

        let active_slot = offered_slot.or_else(|| prealloc_prvalue_sym.map(|(_, p, s)| (p, s)));

        let then_scope = self.push_scope(Some(scope));
        let mut then_stmts = Vec::new();
        let (then_v, used_then) = if let Some(sl) = active_slot {
            self.lower_expr_into_slots(then_e, &[sl], then_scope, &mut then_stmts)?
        } else {
            (self.lower_expr(then_e, then_scope, &mut then_stmts)?, None)
        };

        let else_scope = self.push_scope(Some(scope));
        let mut else_stmts = Vec::new();
        let (else_v, used_else) = if let Some(sl) = active_slot {
            self.lower_expr_into_slots(else_e, &[sl], else_scope, &mut else_stmts)?
        } else {
            (self.lower_expr(else_e, else_scope, &mut else_stmts)?, None)
        };

        if then_v.cxx_ty.is_void() {
            self.hoist_conditional_raii_from_branch(then_scope, scope, out, &mut then_stmts);
            self.hoist_conditional_raii_from_branch(else_scope, scope, out, &mut else_stmts);
            let then_slice = self.pack_slice(&then_stmts);
            let else_slice = self.pack_slice(&else_stmts);
            out.push(self.push_stmt(
                HirStmt::If {
                    cond: cond_op,
                    then_slice,
                    else_slice,
                },
                scope,
            ));
            return Ok(LoweredVal {
                op: cond_op,
                cxx_ty: CxxType::void(),
                is_lval: false,
                lval: None,
            });
        }

        let res_cxx = if then_v.cxx_ty.decay() == else_v.cxx_ty.decay() {
            then_v.cxx_ty.decay()
        } else {
            common_cxx_numeric_type(&then_v.cxx_ty, &else_v.cxx_ty, &self.compiler.enums)
        };
        let res_hir = res_cxx.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );

        // C++17 guaranteed copy elision directly into `offered_slot` or `prealloc_prvalue_sym`!
        if let CxxType::Class(rcid) = *res_cxx.unqualified()
            && let Some((dest_ptr, slot_sty)) = active_slot
            && slot_sty == res_hir
        {
            if offered_slot.is_some() {
                let _ = self.take_result_slot(slot_sty);
            }
            if used_then.is_none() {
                self.convert_construct_class_at(dest_ptr, rcid, &then_v, then_scope, &mut then_stmts)?;
            }
            if used_else.is_none() {
                self.convert_construct_class_at(dest_ptr, rcid, &else_v, else_scope, &mut else_stmts)?;
            }
            self.hoist_conditional_raii_from_branch(then_scope, scope, out, &mut then_stmts);
            self.hoist_conditional_raii_from_branch(else_scope, scope, out, &mut else_stmts);
            let then_slice = self.pack_slice(&then_stmts);
            let else_slice = self.pack_slice(&else_stmts);
            out.push(self.push_stmt(
                HirStmt::If {
                    cond: cond_op,
                    then_slice,
                    else_slice,
                },
                scope,
            ));
            if let Some((tmp_sym, _, _)) = prealloc_prvalue_sym {
                self.prvalue_temps.insert(tmp_sym);
                self.register_raii_if_needed(scope, tmp_sym, &res_cxx);
                return Ok(LoweredVal {
                    op: self.push_op(HirOpKind::Var(tmp_sym), res_hir),
                    cxx_ty: res_cxx,
                    is_lval: false,
                    lval: Some(HirLValue::Var(tmp_sym)),
                });
            }
            return Ok(self.class_val_at(dest_ptr, rcid, false));
        }

        // ISO C++17 `[expr.cond]/4`: when both branches are lvalues of the same type `T` (and no
        // prvalue result slot was requested), `cond ? a : b` is a zero-copy lvalue `*(cond ? &a : &b)`!
        if active_slot.is_none()
            && then_v.is_lval
            && else_v.is_lval
            && then_v.cxx_ty.non_ref() == else_v.cxx_ty.non_ref()
            && let (Some(tlv), Some(elv)) = (then_v.lval.as_ref(), else_v.lval.as_ref())
        {
            let lval_cxx = then_v.cxx_ty.non_ref().clone();
            let elem_hir = lval_cxx.to_hir_type(
                &mut self.compiler.types,
                &self.compiler.classes,
                &self.compiler.enums,
            );
            let ptr_ty = self.compiler.types.intern_ptr(elem_hir);
            let ptr_name = self.fresh_tmp_name("tern_lv");
            let ptr_sym = self.declare_raw_sym(ptr_name, ptr_ty, scope, false);
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym: ptr_sym,
                    init: None,
                },
                scope,
            ));
            let t_addr_raw = self.address_of_lvalue(tlv, elem_hir);
            let t_addr = self.coerce_hir_op(t_addr_raw, ptr_ty);
            then_stmts.push(self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Var(ptr_sym),
                    value: t_addr,
                },
                then_scope,
            ));
            self.hoist_conditional_raii_from_branch(then_scope, scope, out, &mut then_stmts);

            let e_addr_raw = self.address_of_lvalue(elv, elem_hir);
            let e_addr = self.coerce_hir_op(e_addr_raw, ptr_ty);
            else_stmts.push(self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Var(ptr_sym),
                    value: e_addr,
                },
                else_scope,
            ));
            self.hoist_conditional_raii_from_branch(else_scope, scope, out, &mut else_stmts);

            let then_slice = self.pack_slice(&then_stmts);
            let else_slice = self.pack_slice(&else_stmts);
            out.push(self.push_stmt(
                HirStmt::If {
                    cond: cond_op,
                    then_slice,
                    else_slice,
                },
                scope,
            ));
            let ptr_var = self.push_op(HirOpKind::Var(ptr_sym), ptr_ty);
            return Ok(self.deref_reference_ptr(ptr_var, &CxxType::LValueRef(Box::new(lval_cxx))));
        }

        let tmp_name = self.fresh_tmp_name("tern");
        let tmp_sym = self.declare_raw_sym(tmp_name, res_hir, scope, false);
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: tmp_sym,
                init: None,
            },
            scope,
        ));

        if let CxxType::Class(rcid) = *res_cxx.unqualified() {
            self.symbols[tmp_sym.0 as usize].address_taken = true;
            let dst_p = self.addr_of_sym(tmp_sym);
            self.convert_construct_class_at(dst_p, rcid, &then_v, then_scope, &mut then_stmts)?;
            self.hoist_conditional_raii_from_branch(then_scope, scope, out, &mut then_stmts);

            let dst_p2 = self.addr_of_sym(tmp_sym);
            self.convert_construct_class_at(dst_p2, rcid, &else_v, else_scope, &mut else_stmts)?;
            self.hoist_conditional_raii_from_branch(else_scope, scope, out, &mut else_stmts);
            self.prvalue_temps.insert(tmp_sym);
        } else {
            let tv_op = self.coerce_cxx_scalar(&then_v, &res_cxx);
            then_stmts.push(self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Var(tmp_sym),
                    value: tv_op,
                },
                then_scope,
            ));
            self.hoist_conditional_raii_from_branch(then_scope, scope, out, &mut then_stmts);

            let ev_op = self.coerce_cxx_scalar(&else_v, &res_cxx);
            else_stmts.push(self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Var(tmp_sym),
                    value: ev_op,
                },
                else_scope,
            ));
            self.hoist_conditional_raii_from_branch(else_scope, scope, out, &mut else_stmts);
        }

        let then_slice = self.pack_slice(&then_stmts);
        let else_slice = self.pack_slice(&else_stmts);
        out.push(self.push_stmt(
            HirStmt::If {
                cond: cond_op,
                then_slice,
                else_slice,
            },
            scope,
        ));
        self.register_raii_if_needed(scope, tmp_sym, &res_cxx);
        Ok(LoweredVal {
            op: self.push_op(HirOpKind::Var(tmp_sym), res_hir),
            cxx_ty: res_cxx,
            is_lval: false,
            lval: Some(HirLValue::Var(tmp_sym)),
        })
    }

    pub(super) fn lower_fold_expr(
        &mut self,
        op: BinOp,
        lhs: &CxxExpr,
        rhs: Option<&CxxExpr>,
        is_unary_left: bool,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let desugared = if let Some(rhs_e) = rhs {
            if CxxCompiler::<B>::expr_mentions_pack(lhs, &self.subst_env) {
                let elems = self.compiler.expand_pack_pattern_expr(lhs, &self.subst_env)?;
                let mut acc = rhs_e.clone();
                for e in elems.into_iter().rev() {
                    acc = CxxExpr::Binary {
                        op,
                        lhs: Box::new(e),
                        rhs: Box::new(acc),
                    };
                }
                acc
            } else {
                let elems = self
                    .compiler
                    .expand_pack_pattern_expr(rhs_e, &self.subst_env)?;
                let mut acc = lhs.clone();
                for e in elems {
                    acc = CxxExpr::Binary {
                        op,
                        lhs: Box::new(acc),
                        rhs: Box::new(e),
                    };
                }
                acc
            }
        } else {
            let elems = self.compiler.expand_pack_pattern_expr(lhs, &self.subst_env)?;
            if elems.is_empty() {
                match op {
                    BinOp::LogAnd => CxxExpr::BoolLit(true),
                    BinOp::LogOr => CxxExpr::BoolLit(false),
                    BinOp::Add | BinOp::BitOr | BinOp::BitXor => CxxExpr::IntLit {
                        val: 0,
                        builtin: BuiltinType::Int,
                    },
                    BinOp::Mul => CxxExpr::IntLit {
                        val: 1,
                        builtin: BuiltinType::Int,
                    },
                    BinOp::BitAnd => CxxExpr::IntLit {
                        val: -1,
                        builtin: BuiltinType::Int,
                    },
                    BinOp::Comma => {
                        return Ok(LoweredVal {
                            op: self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32),
                            cxx_ty: CxxType::void(),
                            is_lval: false,
                            lval: None,
                        });
                    }
                    _ => {
                        return Err(format!(
                            "empty parameter pack in unary fold expression with `{op:?}`"
                        ));
                    }
                }
            } else if is_unary_left {
                let mut it = elems.into_iter();
                let mut acc = it.next().unwrap();
                for e in it {
                    acc = CxxExpr::Binary {
                        op,
                        lhs: Box::new(acc),
                        rhs: Box::new(e),
                    };
                }
                acc
            } else {
                let mut it = elems.into_iter().rev();
                let mut acc = it.next().unwrap();
                for e in it {
                    acc = CxxExpr::Binary {
                        op,
                        lhs: Box::new(e),
                        rhs: Box::new(acc),
                    };
                }
                acc
            }
        };
        self.lower_expr(&desugared, scope, out)
    }
}

pub(super) fn operator_func_name(opk: OperatorKind) -> &'static str {
    match opk {
        OperatorKind::Add => "operator+",
        OperatorKind::Sub => "operator-",
        OperatorKind::Mul => "operator*",
        OperatorKind::Div => "operator/",
        OperatorKind::Rem => "operator%",
        OperatorKind::BitAnd => "operator&",
        OperatorKind::BitOr => "operator|",
        OperatorKind::BitXor => "operator^",
        OperatorKind::BitNot => "operator~",
        OperatorKind::Shl => "operator<<",
        OperatorKind::Shr => "operator>>",
        OperatorKind::Assign => "operator=",
        OperatorKind::AddAssign => "operator+=",
        OperatorKind::SubAssign => "operator-=",
        OperatorKind::MulAssign => "operator*=",
        OperatorKind::DivAssign => "operator/=",
        OperatorKind::RemAssign => "operator%=",
        OperatorKind::BitAndAssign => "operator&=",
        OperatorKind::BitOrAssign => "operator|=",
        OperatorKind::BitXorAssign => "operator^=",
        OperatorKind::ShlAssign => "operator<<=",
        OperatorKind::ShrAssign => "operator>>=",
        OperatorKind::Eq => "operator==",
        OperatorKind::Ne => "operator!=",
        OperatorKind::Lt => "operator<",
        OperatorKind::Le => "operator<=",
        OperatorKind::Gt => "operator>",
        OperatorKind::Ge => "operator>=",
        OperatorKind::LogNot => "operator!",
        OperatorKind::LogAnd => "operator&&",
        OperatorKind::LogOr => "operator||",
        OperatorKind::Call => "operator()",
        OperatorKind::Index => "operator[]",
        OperatorKind::Arrow => "operator->",
        OperatorKind::Comma => "operator,",
        OperatorKind::Inc => "operator++",
        OperatorKind::Dec => "operator--",
        OperatorKind::UnaryPlus => "operator+",
        OperatorKind::UnaryNeg => "operator-",
        OperatorKind::AddrOf => "operator&",
        OperatorKind::Deref => "operator*",
        OperatorKind::Spaceship => "operator<=>",
    }
}

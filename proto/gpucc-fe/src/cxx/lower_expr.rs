//! HIR Expression Lowerer (Members, Subscripts, Type Traits, Unary/Binary Operators, Ternary & Folds).

use crate::cuda_abi::lookup_builtin_cuda_constant;
use crate::hir::{
    GpuBuiltin, HirBinOp, HirLValue, HirOpId, HirOpKind, HirScopeId, HirStmt, HirStmtId,
    HirTypeTable, HirUnaryOp,
};
use crate::itanium_mangle::{BuiltinType, OperatorKind};
use gpucc_algebra::ComputeBackend;
use gpucc_ir::constexpr_eval::{ConstIntKind, ConstVal};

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
            CxxExpr::NoexceptExpr(inner) => {
                let local_tys = self.collect_local_var_types(scope);
                let (_, _, can_throw) = self.compiler.infer_expr_unevaluated_ext(
                    inner,
                    &local_tys,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                )?;
                let op = self.push_op(HirOpKind::ConstInt(i64::from(!can_throw)), HirTypeTable::I8);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::bool_ty(),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::Requires { params, reqs } => {
                let tys = self.collect_local_var_types(scope);
                let saved = self.compiler.fn_param_scope.replace((self.enclosing_class, tys));
                let ok = self.compiler.eval_requires_expr(
                    params,
                    reqs,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                );
                self.compiler.fn_param_scope = saved;
                let op = self.push_op(HirOpKind::ConstInt(i64::from(ok)), HirTypeTable::I8);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::bool_ty(),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::PackIndex { pack_name, index } => {
                let locals = self.collect_constexpr_locals(scope);
                let idx = self
                    .compiler
                    .eval_cxx_constexpr(
                        index,
                        &self.ns_path,
                        self.enclosing_class,
                        &self.subst_env,
                        &locals,
                    )?
                    .as_i64()?;
                if idx < 0 {
                    return Err(format!("negative pack index {idx}"));
                }
                let idx_u = idx as usize;
                if let Some(vars) = self.subst_env.pack_vars.get(pack_name).cloned() {
                    let vname = vars
                        .get(idx_u)
                        .ok_or_else(|| format!("pack index {idx_u} out of bounds"))?
                        .clone();
                    return self.lower_name_expr(&CxxQualName::simple(vname), scope);
                }
                if let Some(nvals) = self.subst_env.nttp_packs.get(pack_name).cloned() {
                    let &(bty, val) = nvals
                        .get(idx_u)
                        .ok_or_else(|| format!("pack index {idx_u} out of bounds"))?;
                    return self.lower_expr_inner(&CxxExpr::IntLit { val, builtin: bty }, scope, out);
                }
                Err(format!("unknown parameter pack `{pack_name}` in pack indexing"))
            }
            CxxExpr::Throw(opt_e) => self.lower_throw_expr(opt_e.as_deref(), scope, out),
            CxxExpr::New {
                placement,
                ty,
                args,
                has_init,
                is_brace,
                array_len,
            } => self.lower_new_expr(
                placement.as_deref(),
                ty,
                args,
                *has_init,
                *is_brace,
                array_len.as_deref(),
                scope,
                out,
            ),
            CxxExpr::Delete { is_array, expr } => self.lower_delete_expr(*is_array, expr, scope, out),
            CxxExpr::PackExpand(_) => {
                Err("unexpanded `...` pack pattern outside initializer list".to_string())
            }
            CxxExpr::TypeTrait { kind, args } => {
                let tys = self.collect_local_var_types(scope);
                let saved = self.compiler.fn_param_scope.replace((self.enclosing_class, tys));
                let res = self.compiler.eval_type_trait(
                    *kind,
                    args,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                );
                self.compiler.fn_param_scope = saved;
                let res = res?;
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
                if self.compiler.tu_local_classes.contains(&cid)
                    && let Some((_, idx, ty)) = self.compiler.find_field_in_hierarchy(cid, "this")
                {
                    return self.access_struct_field(op, idx, ty, false);
                }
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
                // Unevaluated operand (`[expr.sizeof]/1`): deduce the static type without ODR-using
                // any referenced functions (e.g. `std::declval<T>()` or undefined SFINAE probes)!
                let sz = if let CxxExpr::StringLit(s) = inner.as_ref() {
                    (s.len() + 1) as u32
                } else {
                    let local_tys = self.collect_local_var_types(scope);
                    let ty = if let CxxExpr::Name(qn) = inner.as_ref()
                        && let Some(single) = qn.as_single_ident()
                        && !local_tys.contains_key(single)
                        && let Some(cid) = self.enclosing_class
                        && let Some(ty) = self.compiler.lookup_class_member_type(
                            cid, single, None, &self.ns_path, Some(cid), &self.subst_env,
                        )?
                    {
                        ty
                    } else {
                        self.compiler.infer_expr_unevaluated_ext(
                            inner, &local_tys, &self.ns_path, self.enclosing_class, &self.subst_env,
                        )?.0
                    };
                    let hty = ty.non_ref().to_hir_type(
                        &mut self.compiler.types,
                        &self.compiler.classes,
                        &self.compiler.enums,
                    );
                    self.compiler.types.size_of(hty)
                };
                let op = self.push_op(HirOpKind::ConstInt(i64::from(sz)), HirTypeTable::U64);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::ULong),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::AlignofType(te) => {
                let (_, al) = self.resolve_local_or_global_type_with_align(te, scope)?;
                let op = self.push_op(HirOpKind::ConstInt(i64::from(al.max(1))), HirTypeTable::U64);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::ULong),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::Offsetof { ty, steps } => {
                let root_ty = self.resolve_local_or_global_type(ty, scope)?;
                let off = self.compiler.eval_cxx_offsetof_steps(
                    &root_ty,
                    steps,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                )?;
                let op = self.push_op(HirOpKind::ConstInt(off as i64), HirTypeTable::U64);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::ULong),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::AlignofExpr(inner) => {
                let local_tys = self.collect_local_var_types(scope);
                let (ty, _, _) = self.compiler.infer_expr_unevaluated_ext(
                    inner,
                    &local_tys,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                )?;
                let hty = ty.non_ref().to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let mut al = self.compiler.types.align_of(hty).max(1);
                if let CxxExpr::Name(qn) = inner.as_ref() {
                    if let Some(single) = qn.as_single_ident()
                        && let Some(lv) = self.lookup_local(single, scope)
                    {
                        if let crate::hir::HirVarStorage::AutoAligned { align } =
                            self.symbols[lv.sym.0 as usize].storage
                        {
                            al = align.max(1);
                        }
                    } else {
                        let rel = qn
                            .segments
                            .iter()
                            .map(|(s, _)| s.as_str())
                            .collect::<Vec<_>>()
                            .join("::");
                        if let Some(gidx) = self.compiler.resolve_cxx_global_var_fq(
                            &self.ns_path,
                            &rel,
                            qn.global_root,
                        )? {
                            let gsym = &self.compiler.cxx_global_vars[gidx as usize].0;
                            if let Some(gv) =
                                self.compiler.globals.iter().rev().find(|g| &g.name == gsym)
                            {
                                al = al.max(gv.align);
                            }
                        }
                    }
                }
                let op = self.push_op(HirOpKind::ConstInt(i64::from(al)), HirTypeTable::U64);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::ULong),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::Name(qn) => match self.lower_name_expr(qn, scope) {
                Ok(v) => Ok(v),
                Err(e) => {
                    let Some((cty, cinit)) = self.lookup_global_class_const(qn) else {
                        return Err(e);
                    };
                    match cinit {
                        CxxExpr::InitList(items) => {
                            let ty_e = self.compiler.cxx_type_to_expr(&cty);
                            self.lower_expr_inner(
                                &CxxExpr::Construct {
                                    ty: ty_e,
                                    args: items.into_iter().map(CxxCallArg::Single).collect(),
                                    is_brace: true,
                                },
                                scope,
                                out,
                            )
                        }
                        other => self.lower_expr_inner(&other, scope, out),
                    }
                }
            },
            CxxExpr::Cast { kind, ty, expr: inner } => {
                let target_ty = self.resolve_local_or_global_type(ty, scope)?;
                let mut val = self.lower_expr(inner, scope, out)?;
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
                if target_ty.is_member_fn_ptr() {
                    return self.coerce_or_materialize_pmf(&val, &target_ty, scope, out);
                }
                if let Some(conv) =
                    self.try_apply_user_conversion_op(&val, &target_ty, scope, out)?
                {
                    val = conv;
                }
                if target_ty.vector_info().is_some() != val.cxx_ty.vector_info().is_some() {
                    return Err(
                        "cannot cast between 128-bit SIMD vector and non-vector scalar type"
                            .to_string(),
                    );
                }
                let op = if let (CxxType::Ptr(from), CxxType::Ptr(to)) =
                    (val.cxx_ty.decay(), target_ty.decay())
                    && let (CxxType::Class(base), CxxType::Class(derived)) =
                        (from.unqualified(), to.unqualified())
                    && base != derived
                {
                    let ty = self.compiler.classes[derived.0 as usize].hir_ty;
                    let ptr = self.compiler.types.intern_ptr(ty);
                    if *kind == CastKind::Reinterpret {
                        // [expr.reinterpret.cast] No base-subobject adjustment.
                        self.coerce_hir_op(val.op, ptr)
                    } else if *kind == CastKind::Static
                        && let Some(off) = self.compiler.cumulative_base_offset(*derived, *base)
                    {
                        if self.compiler.classes[derived.0 as usize].virtual_bases.iter()
                            .any(|&(id, _)| self.compiler.is_same_or_base_of(*base, id))
                        {
                            return Err("cannot static_cast down from a virtual base".into());
                        }
                        let addr = self.ptr_at_byte_offset(val.op, -i64::from(off), ptr);
                        if off == 0 { addr } else { self.preserve_null(&val, addr) }
                    } else {
                        self.coerce_cxx_scalar(&val, &target_ty)
                    }
                } else {
                    self.coerce_cxx_scalar(&val, &target_ty)
                };
                Ok(LoweredVal {
                    op,
                    cxx_ty: target_ty.decay(),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::Construct { ty, args, is_brace } => {
                // A class template name seen in a header may be hidden by
                // a local object or member, e.g. `function()` on a closure.
                if !is_brace && let CxxTypeExpr::Named(qn) = ty
                    && let Some(name) = qn.as_single_ident()
                    && (self.lookup_local(name, scope).is_some()
                        || self.enclosing_class.is_some_and(|cid| self.this_sym.is_some()
                            && self.compiler.find_field_in_hierarchy(cid, name).is_some()))
                {
                    return self.lower_call_expr(&CxxExpr::Name(qn.clone()), args, scope, out);
                }
                let target_ty = self.resolve_local_or_global_type(ty, scope)?;
                if let CxxType::Class(cid) = *target_ty.unqualified() {
                    let sty = self.compiler.classes[cid.0 as usize].hir_ty;
                    // `T()` value-initializes: for a class without user-provided constructors
                    // that zero-initializes every member, exactly like `T{}`.
                    let value_init = args.is_empty() && !self.compiler.class_has_user_ctors(cid);
                    let is_brace = &(*is_brace || value_init);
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
                if target_ty.vector_info().is_some() {
                    let exp = self.compiler.expand_call_args(args, &self.subst_env)?;
                    let op =
                        self.build_cxx_vector_init_op(&target_ty, &exp, *is_brace, scope, out)?;
                    return Ok(LoweredVal {
                        op,
                        cxx_ty: target_ty.decay(),
                        is_lval: false,
                        lval: None,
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
                    if target_ty.is_member_data_ptr() {
                        return Ok(LoweredVal {
                            op: self.push_op(HirOpKind::ConstInt(-1), HirTypeTable::I64),
                            cxx_ty: target_ty.decay(),
                            is_lval: false,
                            lval: None,
                        });
                    }
                    if target_ty.is_member_fn_ptr() {
                        let null_val = LoweredVal {
                            op: self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64),
                            cxx_ty: CxxType::Builtin(BuiltinType::Nullptr),
                            is_lval: false,
                            lval: None,
                        };
                        return self.coerce_or_materialize_pmf(&null_val, &target_ty, scope, out);
                    }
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
            CxxExpr::MemberPtrAccess {
                base,
                member_ptr,
                is_arrow,
            } => self.lower_member_ptr_access(base, member_ptr, *is_arrow, scope, out),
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
            CxxExpr::InitList(elems) => self.lower_standalone_init_list(elems, scope, out),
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
        if let Some("__func__" | "__FUNCTION__" | "__PRETTY_FUNCTION__") = qn.as_single_ident() {
            let instance = &self.compiler.func_instances[self.inst_id.0 as usize];
            let ast = &self.compiler.func_asts[instance.ast_idx];
            let name = if qn.as_single_ident() == Some("__PRETTY_FUNCTION__") {
                let scope = instance.enclosing_class.map(|id| self.compiler.classes[id.0 as usize].canonical_key.clone())
                    .unwrap_or_else(|| ast.ns_path.join("::"));
                if scope.is_empty() { ast.name.clone() } else { format!("{scope}::{}", ast.name) }
            } else {
                ast.name.clone()
            };
            return self.lower_expr(&CxxExpr::StringLit(name), scope, &mut Vec::new());
        }
        // 0. Check C++20 `concept` (`Concept<Args...>`) and C++17 variable template (`is_same_v<T, U>`)!
        if qn.segments.last().is_some_and(|(_, ta)| ta.is_some()) {
            if let Some(concept_res) = self.compiler.try_eval_concept_id(
                qn,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
            ) {
                let b = concept_res?;
                let op = self.push_op(HirOpKind::ConstInt(i64::from(b)), HirTypeTable::I8);
                return Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::bool_ty(),
                    is_lval: false,
                    lval: None,
                });
            }
            if let Some(vt_res) = self.compiler.try_eval_var_template(
                qn,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
            ) {
                let (vty, vcv) = vt_res?;
                let hty = vty.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let op = self.const_val_to_hir_op(&vcv, hty);
                return Ok(LoweredVal {
                    op,
                    cxx_ty: vty,
                    is_lval: false,
                    lval: None,
                });
            }
        }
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
                    return self.access_struct_field(owner_ptr, hir_fidx, fty, true);
                }
            }

            // In a `[this]` closure the captured pointer, not the closure
            // object, is the implicit receiver for enclosing-class fields.
            if let Some(cid) = self.enclosing_class
                && self.compiler.tu_local_classes.contains(&cid)
                && let Some((_, _, CxxType::Ptr(outer))) = self.compiler.find_field_in_hierarchy(cid, "this")
                && let CxxType::Class(owner) = *outer.unqualified()
                && self.compiler.find_field_in_hierarchy(owner, single).is_some()
            {
                return self.lower_member_access(&CxxExpr::This, None, single, true, scope, &mut Vec::new());
            }
            if let Some(gidx) =
                self.compiler
                    .resolve_cxx_global_var_fq(&self.ns_path, single, false)?
            {
                let (ref gsym, ref g_cxx_ty, g_hir_ty) =
                    self.compiler.cxx_global_vars[gidx as usize];
                let sym = gsym.clone();
                let cxx_ty = g_cxx_ty.clone();
                let is_arr = matches!(cxx_ty.unqualified(), CxxType::Array(..));
                let op = self.push_op(HirOpKind::GlobalVar(sym.clone()), g_hir_ty);
                return Ok(LoweredVal {
                    op,
                    cxx_ty,
                    is_lval: !is_arr,
                    lval: (!is_arr).then(|| HirLValue::GlobalVar(sym)),
                });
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
                    return Ok(self.named_const_to_lowered(&cand, &cv));
                }
            }

            if let Some(order) = ["__ATOMIC_RELAXED", "__ATOMIC_CONSUME", "__ATOMIC_ACQUIRE",
                "__ATOMIC_RELEASE", "__ATOMIC_ACQ_REL", "__ATOMIC_SEQ_CST"].iter().position(|&s| s == single)
            {
                return Ok(self.const_val_to_lowered(&ConstVal::i32(order as i32)));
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
        if let Some(gidx) =
            self.compiler
                .resolve_cxx_global_var_fq(&self.ns_path, &rel, qn.global_root)?
        {
            let (ref gsym, ref g_cxx_ty, g_hir_ty) =
                self.compiler.cxx_global_vars[gidx as usize];
            let sym = gsym.clone();
            let cxx_ty = g_cxx_ty.clone();
            let is_arr = matches!(cxx_ty.unqualified(), CxxType::Array(..));
            let op = self.push_op(HirOpKind::GlobalVar(sym.clone()), g_hir_ty);
            return Ok(LoweredVal {
                op,
                cxx_ty,
                is_lval: !is_arr,
                lval: (!is_arr).then(|| HirLValue::GlobalVar(sym)),
            });
        }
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
                return Ok(self.named_const_to_lowered(&rel, &cv));
            }
        } else {
            for pfx in self.compiler.search_namespaces(&self.ns_path) {
                let cand = join_ns_name(&pfx, &rel);
                if let Some(cv) = self.compiler.const_env.get_const(&cand).cloned() {
                    return Ok(self.named_const_to_lowered(&cand, &cv));
                }
            }
        }

        // 4. Function name / function pointer decay (`my_fn` or `ns::my_fn<T>`)!
        if let Some(fn_val) = self.try_lower_func_pointer_name(qn)? {
            return Ok(fn_val);
        }
        // 5. `Class::static_fn` function-to-pointer decay.
        if let Some(fn_val) = self.try_lower_static_method_name(qn, scope)? {
            return Ok(fn_val);
        }

        Err(format!("undefined C++ identifier `{rel}`"))
    }

    /// A named constant from `const_env`, typed with its declared type when one is recorded
    /// (an enumerator is a prvalue of its enumeration, not of the underlying integer type).
    fn named_const_to_lowered(&mut self, key: &str, cv: &ConstVal) -> LoweredVal {
        let Some(decl_ty) = self.compiler.const_decl_tys.get(key).cloned() else {
            return self.const_val_to_lowered(cv);
        };
        let hty = decl_ty.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let op = self.const_val_to_hir_op(cv, hty);
        LoweredVal {
            op,
            cxx_ty: decl_ty,
            is_lval: false,
            lval: None,
        }
    }

    fn lookup_global_class_const(&self, qn: &CxxQualName) -> Option<(CxxType, CxxExpr)> {
        if qn.segments.iter().any(|(_, ta)| ta.is_some()) {
            return None;
        }
        let rel = qn
            .segments
            .iter()
            .map(|(s, _)| s.as_str())
            .collect::<Vec<_>>()
            .join("::");
        if qn.global_root {
            return self.compiler.global_class_consts.get(&rel).cloned();
        }
        self.compiler
            .search_namespaces(&self.ns_path)
            .into_iter()
            .find_map(|pfx| {
                self.compiler
                    .global_class_consts
                    .get(&join_ns_name(&pfx, &rel))
                    .cloned()
            })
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

    /// [over.ref] `p->member` recursively applies a class' operator-> until
    /// a pointer is reached. Resolve each receiver exactly once.
    pub(super) fn lower_arrow_receiver(
        &mut self, mut val: LoweredVal, scope: HirScopeId, out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let mut seen = Vec::new();
        while let CxxType::Class(cid) = val.cxx_ty.decay() {
            if seen.contains(&cid) {
                return Err("circular `operator->` delegation".into());
            }
            seen.push(cid);
            let fid = self.compiler.resolve_method_call(
                cid, "operator->", None, &[], !val.cxx_ty.non_ref().is_const_qualified(),
                &self.ns_path, self.enclosing_class, &self.subst_env,
            )?;
            let ptr = self.struct_addr_op(&val)?;
            let owner = self.compiler.func_instances[fid.0 as usize].enclosing_class.unwrap_or(cid);
            let base = self.base_subobject_ptr(ptr, cid, owner);
            val = self.emit_call_to_func_instance(fid, Some(base), &[], scope, out)?;
        }
        Ok(val)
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

        let mut base_val = self.lower_expr(base_expr, scope, out)?;
        let (cid, base_ptr, base_is_const) = if is_arrow {
            base_val = self.lower_arrow_receiver(base_val, scope, out)?;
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
        self.access_struct_field(
            owner_ptr,
            hir_fidx,
            fty,
            is_arrow || base_val.is_lval,
        )
    }

    pub(super) fn access_struct_field(
        &mut self,
        owner_ptr: HirOpId,
        field: FieldLocation,
        fty: CxxType,
        is_lval: bool,
    ) -> Result<LoweredVal, String> {
        let record = &self.compiler.classes[field.record.0 as usize];
        let sid = record.struct_id;
        let pty = self.compiler.types.intern_ptr(record.hir_ty);
        let owner_ptr = self.ptr_at_byte_offset(owner_ptr, i64::from(field.record_offset), pty);
        let hir_field_idx = field.index;
        let f_hir = fty.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        if matches!(
            self.func_exec_space,
            gpucc_ir::mir::ExecSpace::Device | gpucc_ir::mir::ExecSpace::GlobalKernel
        ) {
            if (hir_field_idx & crate::hir::BITFIELD_MEMBER_FLAG) != 0 {
                let bidx = (hir_field_idx & !crate::hir::BITFIELD_MEMBER_FLAG) as usize;
                if self.compiler.types.structs[sid.0 as usize].bitfields[bidx].packed_byte_span != 0
                {
                    return Err(
                        "packed bit-field access is not supported in GPU device code".to_string(),
                    );
                }
            } else {
                let f_off = self.compiler.field_byte_offset(field);
                let f_al = self.compiler.types.align_of(f_hir).max(1);
                if f_off % f_al != 0 {
                    return Err(
                        "unaligned packed struct field access is not supported in GPU device code"
                            .to_string(),
                    );
                }
            }
        }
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

        if let Some((elem_b, lanes)) = base_val.cxx_ty.vector_info() {
            let mut elem_cxx = CxxType::Builtin(elem_b);
            if base_val.cxx_ty.non_ref().is_const_qualified() {
                elem_cxx = elem_cxx.with_const();
            }
            let elem_hir = CxxType::Builtin(elem_b).to_hir_type(
                &mut self.compiler.types,
                &self.compiler.classes,
                &self.compiler.enums,
            );
            let idx_op = self.coerce_cxx_scalar(&idx_val, &CxxType::Builtin(BuiltinType::Long));
            if base_val.is_lval && base_val.lval.is_some() {
                let base_hir = base_val.cxx_ty.decay().to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let vec_addr = self.address_of_lvalue(base_val.lval.as_ref().unwrap(), base_hir);
                let elem_ptr_ty = self.compiler.types.intern_ptr(elem_hir);
                let elem_ptr = self.coerce_hir_op(vec_addr, elem_ptr_ty);
                let op = self.push_op(
                    HirOpKind::Index {
                        base: elem_ptr,
                        index: idx_op,
                    },
                    elem_hir,
                );
                return Ok(LoweredVal {
                    op,
                    cxx_ty: elem_cxx,
                    is_lval: true,
                    lval: Some(HirLValue::Index {
                        base: elem_ptr,
                        index: idx_op,
                    }),
                });
            }
            let Some(lkind) = base_val.cxx_ty.simd_lane_kind(self.compiler.is_aarch64) else {
                return Err("invalid SIMD vector lane kind in subscript".to_string());
            };
            let vec_hir = crate::simd::intern_hir_type(lkind, &mut self.compiler.types);
            let vec_op = self.coerce_hir_op(base_val.op, vec_hir);
            let const_idx = crate::simd::eval_const_hir_int(&self.ops, idx_op).or_else(|| {
                self.eval_constexpr_in_scope(idx_e, scope)
                    .ok()
                    .and_then(|cv| cv.as_i64().ok())
            });
            if let Some(cidx) = const_idx {
                if cidx < 0 || cidx >= i64::from(lanes) {
                    return Err(format!(
                        "SIMD vector lane index {cidx} out of bounds 0..{lanes}"
                    ));
                }
                let op = self.push_op(
                    HirOpKind::Simd(crate::simd::HirSimdOp::ExtractLane {
                        vec: vec_op,
                        lane: cidx as u8,
                        kind: lkind,
                    }),
                    elem_hir,
                );
                return Ok(LoweredVal {
                    op,
                    cxx_ty: elem_cxx.decay(),
                    is_lval: false,
                    lval: None,
                });
            }
            let idx_i32 = self.coerce_hir_op(idx_op, HirTypeTable::I32);
            let op = self.push_op(
                HirOpKind::Simd(crate::simd::HirSimdOp::ExtractLaneDyn {
                    vec: vec_op,
                    index: idx_i32,
                    elem_ty: elem_hir,
                }),
                elem_hir,
            );
            return Ok(LoweredVal {
                op,
                cxx_ty: elem_cxx.decay(),
                is_lval: false,
                lval: None,
            });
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
            UnaryOp::Plus => {
                let v = self.lower_expr(inner, scope, out)?;
                if v.cxx_ty.vector_info().is_some() {
                    return Ok(LoweredVal {
                        op: v.op,
                        cxx_ty: v.cxx_ty.decay(),
                        is_lval: false,
                        lval: None,
                    });
                }
                Ok(v)
            }
            UnaryOp::AddrOf => {
                // Pointer-to-member literal `&Class::field` or `&Class::method`!
                if let CxxExpr::Name(qn) = inner
                    && qn.segments.len() >= 2
                    && let Some(mp_val) = self.try_lower_member_ptr_literal(qn, None, scope, out)?
                {
                    return Ok(mp_val);
                }
                let val = self.lower_expr(inner, scope, out)?;
                // `&fn_name` where `fn_name` already decayed to a function pointer `Ptr(Function)`!
                if matches!(
                    val.cxx_ty.unqualified(),
                    CxxType::Ptr(p) if matches!(p.unqualified(), CxxType::Function(_))
                ) {
                    return Ok(val);
                }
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
                if matches!(
                    lv,
                    HirLValue::Field { field_idx, .. }
                        if (field_idx & crate::hir::BITFIELD_MEMBER_FLAG) != 0
                ) {
                    return Err("cannot take address `&` of bit-field".to_string());
                }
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
                if let CxxType::Class(cid) = ptr_val.cxx_ty.decay() {
                    let fid = self.compiler.resolve_method_call(
                        cid, "operator*", None, &[], !ptr_val.cxx_ty.non_ref().is_const_qualified(),
                        &self.ns_path, self.enclosing_class, &self.subst_env,
                    )?;
                    let base = self.struct_addr_op(&ptr_val)?;
                    let owner = self.compiler.func_instances[fid.0 as usize].enclosing_class.unwrap_or(cid);
                    let ptr = self.base_subobject_ptr(base, cid, owner);
                    return self.emit_call_to_func_instance(fid, Some(ptr), &[], scope, out);
                }
                let CxxType::Ptr(elem_cxx) = ptr_val.cxx_ty.decay() else {
                    return Err("cannot dereference non-pointer expression".to_string());
                };
                if matches!(elem_cxx.unqualified(), CxxType::Function(_)) {
                    // `*fp` is a function lvalue that immediately decays back to `fp`
                    // (`[conv.func]`); loading through it would read the callee's code bytes.
                    return Ok(LoweredVal {
                        op: ptr_val.op,
                        cxx_ty: CxxType::Ptr(elem_cxx),
                        is_lval: false,
                        lval: None,
                    });
                }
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
                if let Some(kind) = v.cxx_ty.simd_lane_kind(self.compiler.is_aarch64) {
                    let res_ty = v.cxx_ty.decay();
                    let hty = res_ty.to_hir_type(
                        &mut self.compiler.types,
                        &self.compiler.classes,
                        &self.compiler.enums,
                    );
                    let arg = self.coerce_hir_op(v.op, hty);
                    let neg = self.push_op(
                        HirOpKind::Simd(crate::simd::HirSimdOp::Unary {
                            op: gpucc_ir::mir::simd::SimdUnaryOp::Neg,
                            arg,
                            kind,
                        }),
                        hty,
                    );
                    return Ok(LoweredVal {
                        op: neg,
                        cxx_ty: res_ty,
                        is_lval: false,
                        lval: None,
                    });
                }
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
                if let Some(kind) = v.cxx_ty.simd_lane_kind(self.compiler.is_aarch64) {
                    if kind.is_float() {
                        return Err(
                            "`~` cannot be applied to floating-point SIMD vector".to_string()
                        );
                    }
                    let res_ty = v.cxx_ty.decay();
                    let hty = res_ty.to_hir_type(
                        &mut self.compiler.types,
                        &self.compiler.classes,
                        &self.compiler.enums,
                    );
                    let arg = self.coerce_hir_op(v.op, hty);
                    let bn = self.push_op(
                        HirOpKind::Simd(crate::simd::HirSimdOp::Unary {
                            op: gpucc_ir::mir::simd::SimdUnaryOp::BitNot,
                            arg,
                            kind,
                        }),
                        hty,
                    );
                    return Ok(LoweredVal {
                        op: bn,
                        cxx_ty: res_ty,
                        is_lval: false,
                        lval: None,
                    });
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
                let mut v = self.lower_expr(inner, scope, out)?;
                if let CxxType::Class(cid) = *v.cxx_ty.non_ref().unqualified() {
                    let allows_nc = !v.cxx_ty.non_ref().is_const_qualified();
                    if let Ok(fid) = self.compiler.resolve_method_call(
                        cid,
                        "operator!",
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
                    if let Some(conv) =
                        self.try_apply_user_conversion_op(&v, &CxxType::bool_ty(), scope, out)?
                    {
                        v = conv;
                    }
                }
                if v.cxx_ty.vector_info().is_some() {
                    let zero = LoweredVal {
                        op: self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32),
                        cxx_ty: CxxType::i32_ty(),
                        is_lval: false,
                        lval: None,
                    };
                    return self.lower_cxx_vector_binary_values(BinOp::Eq, &v, &zero);
                }
                let cond_i32 = self.to_cond_op_in_scope(&v, scope, out)?;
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
                let is_inc = matches!(op, UnaryOp::PreInc | UnaryOp::PostInc);
                let save_old = matches!(op, UnaryOp::PostInc | UnaryOp::PostDec);
                if let CxxType::Class(cid) = v.cxx_ty.decay() {
                    let method = if is_inc { "operator++" } else { "operator--" };
                    let types = if save_old { vec![CxxType::i32_ty()] } else { Vec::new() };
                    let fid = self.compiler.resolve_method_call_with_lvals(
                        cid, method, None, &types, &[false], !v.cxx_ty.non_ref().is_const_qualified(),
                        &self.ns_path, self.enclosing_class, &self.subst_env,
                    )?;
                    let args: Vec<_> = types.into_iter().map(|cxx_ty| LoweredVal {
                        op: self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32),
                        cxx_ty, is_lval: false, lval: None,
                    }).collect();
                    let base = self.struct_addr_op(&v)?;
                    let owner = self.compiler.func_instances[fid.0 as usize].enclosing_class.unwrap_or(cid);
                    let ptr = self.base_subobject_ptr(base, cid, owner);
                    return self.emit_call_to_func_instance(fid, Some(ptr), &args, scope, out);
                }
                let lv = v.lval.clone().ok_or_else(|| {
                    "operand of `++`/`--` must be a modifiable lvalue".to_string()
                })?;
                let hty = self.ops[v.op.0 as usize].ty;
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
                } else if v.cxx_ty.vector_info().is_some() {
                    let one_val = LoweredVal {
                        op: self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I32),
                        cxx_ty: CxxType::i32_ty(),
                        is_lval: false,
                        lval: None,
                    };
                    let bop = if is_inc { BinOp::Add } else { BinOp::Sub };
                    self.lower_cxx_vector_binary_values(bop, &v, &one_val)?.op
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
                        // Prefix ++/-- returns the modified lvalue. Reusing
                        // `updated` would re-read the operand *after* storing
                        // and add the increment twice in `last - ++first`.
                        op: v.op,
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

        // Resolve an overloaded function template against a unary
        // manipulator parameter `S& (*)(S&)`, as in `out << endl`.
        if matches!(op, BinOp::Shl | BinOp::Shr)
            && let CxxExpr::Name(qn) = rhs_e
            && let CxxType::Class(cid) = lhs_val.cxx_ty.decay()
            && qn.segments.last().is_some_and(|(n, args)| args.is_none()
                && self.compiler.func_by_short_name.get(n).is_some_and(|list| list.iter().any(|&id|
                    !self.compiler.func_asts[id].tparams.is_empty())))
            && let Ok(manipulator) = self.compiler.resolve_free_or_static_call(
                qn, std::slice::from_ref(&lhs_val.cxx_ty), &[true], &self.ns_path,
                self.enclosing_class, &self.subst_env,
            )
        {
            let function = self.compiler.func_instances[manipulator.0 as usize].clone();
            let ty = CxxType::Ptr(Box::new(CxxType::Function(CxxFnType {
                ret: Box::new(function.ret_cxx_ty), params: function.param_cxx_tys,
                is_variadic: false, is_const: false, is_volatile: false,
                ref_qual: crate::itanium_mangle::FnRefQual::None, is_noexcept: false,
            })));
            let name = operator_func_name(op.to_operator_kind().unwrap());
            if let Ok(fid) = self.compiler.resolve_method_call_with_lvals(
                cid, name, None, std::slice::from_ref(&ty), &[false], true,
                &self.ns_path, self.enclosing_class, &self.subst_env,
            ) {
                let hir_ty = ty.to_hir_type(&mut self.compiler.types, &self.compiler.classes, &self.compiler.enums);
                let addr = self.push_op(HirOpKind::FuncAddr(function.mangled_name), hir_ty);
                let ptr = self.struct_addr_op(&lhs_val)?;
                let owner = self.compiler.func_instances[fid.0 as usize].enclosing_class.unwrap_or(cid);
                let receiver = self.base_subobject_ptr(ptr, cid, owner);
                let arg = LoweredVal { op: addr, cxx_ty: ty, is_lval: false, lval: None };
                return self.emit_call_to_func_instance(fid, Some(receiver), &[arg], scope, out);
            }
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
                    // A nonmember exact match outranks a pointer conversion
                    // to `const void*` (notably insertion of string literals).
                    if matches!(rhs_val.cxx_ty.decay(), CxxType::Ptr(_))
                        && let Some(CxxType::Ptr(to)) = self.compiler.func_instances[fid.0 as usize].param_cxx_tys.first()
                        && to.is_void()
                    {
                        let types = [lhs_val.cxx_ty.clone(), rhs_val.cxx_ty.clone()];
                        let lvals = [lhs_val.is_lval, rhs_val.is_lval];
                        let name = CxxQualName::simple(op_name);
                        if let Ok(free) = self.compiler.resolve_free_or_static_call(
                            &name, &types, &lvals, &self.ns_path, self.enclosing_class, &self.subst_env,
                        ) && self.compiler.func_instances[free.0 as usize].param_cxx_tys.get(1)
                            .is_some_and(|p| p.decay() == rhs_val.cxx_ty.decay())
                        {
                            return self.emit_call_to_func_instance(free, None, &[lhs_val, rhs_val], scope, out);
                        }
                    }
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

        // Convert class operands via user-defined `operator T()` when used with built-in scalar operators
        // (e.g. `std::true_type{} + 1` or `std::true_type{} && std::false_type{}`)!
        let mut lhs_val = lhs_val;
        let mut rhs_val = rhs_val;
        if op != BinOp::Assign {
            if matches!(lhs_val.cxx_ty.non_ref().unqualified(), CxxType::Class(_))
                && let Some(conv) =
                    self.try_apply_any_scalar_conversion_op(&lhs_val, scope, out)?
            {
                lhs_val = conv;
            }
            if matches!(rhs_val.cxx_ty.non_ref().unqualified(), CxxType::Class(_))
                && let Some(conv) =
                    self.try_apply_any_scalar_conversion_op(&rhs_val, scope, out)?
            {
                rhs_val = conv;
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
            if lhs_val.cxx_ty.is_member_fn_ptr() {
                let pmf_rhs =
                    self.coerce_or_materialize_pmf(&rhs_val, &lhs_val.cxx_ty.decay(), scope, out)?;
                out.push(self.push_stmt(
                    HirStmt::Assign {
                        target: lv.clone(),
                        value: pmf_rhs.op,
                    },
                    scope,
                ));
                return Ok(LoweredVal {
                    op: pmf_rhs.op,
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

        self.eval_scalar_binary_values_in_scope(op, &lhs_val, &rhs_val, scope, out)
    }

    pub(super) fn eval_scalar_binary_values(
        &mut self,
        op: BinOp,
        lhs_val: &LoweredVal,
        rhs_val: &LoweredVal,
    ) -> Result<LoweredVal, String> {
        let mut dummy = Vec::new();
        let sc = HirScopeId(0);
        self.eval_scalar_binary_values_in_scope(op, lhs_val, rhs_val, sc, &mut dummy)
    }

    pub(super) fn eval_scalar_binary_values_in_scope(
        &mut self,
        op: BinOp,
        lhs_val: &LoweredVal,
        rhs_val: &LoweredVal,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let ld = lhs_val.cxx_ty.decay();
        let rd = rhs_val.cxx_ty.decay();

        if ld.vector_info().is_some() || rd.vector_info().is_some() {
            return self.lower_cxx_vector_binary_values(op, lhs_val, rhs_val);
        }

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
            BinOp::Spaceship => {
                // Built-in scalar `<=>` (`(lhs > rhs) - (lhs < rhs)` as `i32`):
                let gt_v = self.eval_scalar_binary_values_in_scope(
                    BinOp::Gt, lhs_val, rhs_val, scope, out,
                )?;
                let lt_v = self.eval_scalar_binary_values_in_scope(
                    BinOp::Lt, lhs_val, rhs_val, scope, out,
                )?;
                let gt32 = self.coerce_hir_op(gt_v.op, HirTypeTable::I32);
                let lt32 = self.coerce_hir_op(lt_v.op, HirTypeTable::I32);
                let diff = self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::Sub,
                        lhs: gt32,
                        rhs: lt32,
                    },
                    HirTypeTable::I32,
                );
                return Ok(LoweredVal {
                    op: diff,
                    cxx_ty: CxxType::i32_ty(),
                    is_lval: false,
                    lval: None,
                });
            }
            _ => return Err(format!("unsupported scalar binary op `{op:?}`")),
        };

        // Pointer-to-data-member & Pointer-to-member-function `==` / `!=` (including against `nullptr`!)
        if matches!(op, BinOp::Eq | BinOp::Ne)
            && (ld.is_member_ptr() || rd.is_member_ptr())
        {
            return self.lower_member_ptr_eq(op == BinOp::Ne, lhs_val, rhs_val, scope, out);
        }

        let involves_ptr = matches!(ld, CxxType::Ptr(_) | CxxType::Builtin(BuiltinType::Nullptr))
            || matches!(rd, CxxType::Ptr(_) | CxxType::Builtin(BuiltinType::Nullptr));
        if is_cmp && involves_ptr {
            // [expr.eq] Compare in the composite pointer type: converting a
            // derived pointer to a secondary base changes its representation.
            let (lhs, rhs) = if let Some(common) = self.composite_pointer_type(&ld, &rd) {
                (self.coerce_cxx_scalar(lhs_val, &common), self.coerce_cxx_scalar(rhs_val, &common))
            } else {
                (lhs_val.op, rhs_val.op)
            };
            let l = self.coerce_hir_op(lhs, HirTypeTable::U64);
            let r = self.coerce_hir_op(rhs, HirTypeTable::U64);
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
        let cond_op = self.to_cond_op_in_scope(&cond_v, scope, out)?;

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

        let then_throws = matches!(then_e, CxxExpr::Throw(_));
        let else_throws = matches!(else_e, CxxExpr::Throw(_));

        if then_v.cxx_ty.is_void() && else_v.cxx_ty.is_void() {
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

        let res_cxx = if then_throws {
            else_v.cxx_ty.decay()
        } else if else_throws {
            then_v.cxx_ty.decay()
        } else if then_v.cxx_ty.decay() == else_v.cxx_ty.decay() {
            then_v.cxx_ty.decay()
        } else if let Some(cp) = self.composite_pointer_type(&then_v.cxx_ty, &else_v.cxx_ty) {
            cp
        } else if matches!(else_v.cxx_ty.decay(), CxxType::Class(_))
            && self.compiler.conversion_cost(&then_v.cxx_ty, then_v.is_lval, &else_v.cxx_ty.decay()).is_some()
        {
            else_v.cxx_ty.decay()
        } else if matches!(then_v.cxx_ty.decay(), CxxType::Class(_))
            && self.compiler.conversion_cost(&else_v.cxx_ty, else_v.is_lval, &then_v.cxx_ty.decay()).is_some()
        {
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
            if !then_throws && used_then.is_none() {
                self.convert_construct_class_at(dest_ptr, rcid, &then_v, then_scope, &mut then_stmts)?;
            }
            if !else_throws && used_else.is_none() {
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

        // ISO C++17 `[expr.cond]/2,4`: when one branch is a `throw` and the other is an lvalue, or
        // both branches are lvalues of the same type `T` (and no prvalue result slot was requested),
        // `cond ? a : b` is a zero-copy lvalue!
        let lval_pair_ok = active_slot.is_none()
            && ((then_throws && else_v.is_lval && else_v.lval.is_some())
                || (else_throws && then_v.is_lval && then_v.lval.is_some())
                || (then_v.is_lval
                    && else_v.is_lval
                    && then_v.cxx_ty.non_ref() == else_v.cxx_ty.non_ref()
                    && then_v.lval.is_some()
                    && else_v.lval.is_some()));
        if lval_pair_ok {
            let lval_cxx = if then_throws {
                else_v.cxx_ty.non_ref().clone()
            } else {
                then_v.cxx_ty.non_ref().clone()
            };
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
            if !then_throws {
                let tlv = then_v.lval.as_ref().unwrap();
                let t_addr_raw = self.address_of_lvalue(tlv, elem_hir);
                let t_addr = self.coerce_hir_op(t_addr_raw, ptr_ty);
                then_stmts.push(self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Var(ptr_sym),
                        value: t_addr,
                    },
                    then_scope,
                ));
            }
            self.hoist_conditional_raii_from_branch(then_scope, scope, out, &mut then_stmts);

            if !else_throws {
                let elv = else_v.lval.as_ref().unwrap();
                let e_addr_raw = self.address_of_lvalue(elv, elem_hir);
                let e_addr = self.coerce_hir_op(e_addr_raw, ptr_ty);
                else_stmts.push(self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Var(ptr_sym),
                        value: e_addr,
                    },
                    else_scope,
                ));
            }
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
            if !then_throws {
                let dst_p = self.addr_of_sym(tmp_sym);
                self.convert_construct_class_at(dst_p, rcid, &then_v, then_scope, &mut then_stmts)?;
            }
            self.hoist_conditional_raii_from_branch(then_scope, scope, out, &mut then_stmts);

            if !else_throws {
                let dst_p2 = self.addr_of_sym(tmp_sym);
                self.convert_construct_class_at(dst_p2, rcid, &else_v, else_scope, &mut else_stmts)?;
            }
            self.hoist_conditional_raii_from_branch(else_scope, scope, out, &mut else_stmts);
            self.prvalue_temps.insert(tmp_sym);
        } else {
            if !then_throws {
                let tv_op = if res_cxx.is_member_fn_ptr() {
                    self.coerce_or_materialize_pmf(&then_v, &res_cxx, then_scope, &mut then_stmts)?
                        .op
                } else {
                    self.coerce_cxx_scalar(&then_v, &res_cxx)
                };
                then_stmts.push(self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Var(tmp_sym),
                        value: tv_op,
                    },
                    then_scope,
                ));
            }
            self.hoist_conditional_raii_from_branch(then_scope, scope, out, &mut then_stmts);

            if !else_throws {
                let ev_op = if res_cxx.is_member_fn_ptr() {
                    self.coerce_or_materialize_pmf(&else_v, &res_cxx, else_scope, &mut else_stmts)?
                        .op
                } else {
                    self.coerce_cxx_scalar(&else_v, &res_cxx)
                };
                else_stmts.push(self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Var(tmp_sym),
                        value: ev_op,
                    },
                    else_scope,
                ));
            }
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

    /// ISO C++ `[expr.type]/4` composite pointer type for `?:` / comparisons: `nullptr` against an
    /// object, function or member pointer yields that pointer type, base/derived object pointers
    /// yield the base pointer, and base/derived member pointers yield the derived member pointer.
    pub(super) fn composite_pointer_type(&self, a: &CxxType, b: &CxxType) -> Option<CxxType> {
        let (ad, bd) = (a.decay(), b.decay());
        let is_null = |t: &CxxType| matches!(t, CxxType::Builtin(BuiltinType::Nullptr));
        let is_ptr_like = |t: &CxxType| matches!(t, CxxType::Ptr(_) | CxxType::MemberPtr { .. });
        if is_null(&ad) && is_ptr_like(&bd) {
            return Some(bd.unqualified().clone());
        }
        if is_null(&bd) && is_ptr_like(&ad) {
            return Some(ad.unqualified().clone());
        }
        match (ad.unqualified(), bd.unqualified()) {
            (CxxType::Ptr(ai), CxxType::Ptr(bi)) => {
                if ai.unqualified() == bi.unqualified() {
                    // Same pointee up to cv: union of the qualifiers.
                    let mut t = ai.unqualified().clone();
                    if ai.is_const_qualified() || bi.is_const_qualified() {
                        t = t.with_const();
                    }
                    if ai.is_volatile_qualified() || bi.is_volatile_qualified() {
                        t = t.with_volatile();
                    }
                    return Some(CxxType::Ptr(Box::new(t)));
                }
                if ai.is_void() || bi.is_void() {
                    let mut t = CxxType::void();
                    if ai.is_const_qualified() || bi.is_const_qualified() {
                        t = t.with_const();
                    }
                    return Some(CxxType::Ptr(Box::new(t)));
                }
                if let (CxxType::Class(ac), CxxType::Class(bc)) = (ai.unqualified(), bi.unqualified()) {
                    let pick = if self.compiler.is_same_or_base_of(*ac, *bc) {
                        Some(*ac)
                    } else if self.compiler.is_same_or_base_of(*bc, *ac) {
                        Some(*bc)
                    } else {
                        None
                    };
                    if let Some(base_c) = pick {
                        let mut t = CxxType::Class(base_c);
                        if ai.is_const_qualified() || bi.is_const_qualified() {
                            t = t.with_const();
                        }
                        return Some(CxxType::Ptr(Box::new(t)));
                    }
                }
                None
            }
            (
                CxxType::MemberPtr { class_ty: ac, member_ty: am },
                CxxType::MemberPtr { class_ty: bc, member_ty: bm },
            ) if am == bm => {
                if let (CxxType::Class(acid), CxxType::Class(bcid)) = (ac.unqualified(), bc.unqualified()) {
                    if self.compiler.is_same_or_base_of(*acid, *bcid) {
                        return Some(bd.unqualified().clone());
                    }
                    if self.compiler.is_same_or_base_of(*bcid, *acid) {
                        return Some(ad.unqualified().clone());
                    }
                }
                None
            }
            _ => None,
        }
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
        OperatorKind::New => "operator new",
        OperatorKind::NewArray => "operator new[]",
        OperatorKind::Delete => "operator delete",
        OperatorKind::DeleteArray => "operator delete[]",
        OperatorKind::Inc => "operator++",
        OperatorKind::Dec => "operator--",
        OperatorKind::UnaryPlus => "operator+",
        OperatorKind::UnaryNeg => "operator-",
        OperatorKind::AddrOf => "operator&",
        OperatorKind::Deref => "operator*",
        OperatorKind::Spaceship => "operator<=>",
        OperatorKind::ArrowStar => "operator->*",
    }
}

impl<'a, B: ComputeBackend + Clone> FuncLowerer<'a, B> {
    /// Call an external runtime function by symbol name (declaring it on first use).
    pub(super) fn emit_runtime_call(
        &mut self,
        name: &str,
        ret_ty: crate::hir::TypeId,
        param_tys: &[crate::hir::TypeId],
        args: &[HirOpId],
    ) -> HirOpId {
        if self.compiler.seen_externs.insert(name.to_string()) {
            self.compiler.extern_funcs.push(crate::hir::HirExternFunc {
                name: name.to_string(),
                exec_space: gpucc_ir::mir::ExecSpace::Host,
                ret_ty,
                param_tys: param_tys.to_vec(),
                variadic: false,
            });
        }
        let args_start = self.call_args.len() as u32;
        self.call_args.extend_from_slice(args);
        self.push_op(
            HirOpKind::Call {
                callee: name.to_string(),
                args_start,
                args_len: args.len() as u16,
            },
            ret_ty,
        )
    }

    /// `new T`, `new T(args)`, `new T{args}`, placement `new (p) T(...)`, and `new T[n]` for
    /// element types needing neither construction nor destruction. Allocation goes through the
    /// replaceable global `operator new` / `operator new[]` (`_Znwm` / `_Znam`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_new_expr(
        &mut self,
        placement: Option<&CxxExpr>,
        ty: &CxxTypeExpr,
        args: &[CxxCallArg],
        has_init: bool,
        is_brace: bool,
        array_len: Option<&CxxExpr>,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let elem_ty = self.resolve_local_or_global_type(ty, scope)?;
        if elem_ty.is_void() || elem_ty.is_ref() {
            return Err("cannot allocate an object of void or reference type".to_string());
        }
        let elem_hir = elem_ty.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let elem_size = i64::from(self.compiler.types.size_of(elem_hir));
        let ptr_hir = self.compiler.types.intern_ptr(elem_hir);
        let void_ptr = self.compiler.types.intern_ptr(HirTypeTable::VOID);
        let result_cxx = CxxType::Ptr(Box::new(elem_ty.clone()));
        let class_id = match *elem_ty.unqualified() {
            CxxType::Class(cid) => Some(cid),
            _ => None,
        };

        let raw_ptr = if let Some(len_e) = array_len {
            if placement.is_some() {
                return Err("placement `new T[n]` is not supported yet".to_string());
            }
            if let Some(cid) = class_id
                && (self.compiler.class_has_user_ctors(cid)
                    || self.compiler.classes[cid.0 as usize].has_nontrivial_dtor()
                    || self.compiler.classes[cid.0 as usize].is_polymorphic)
            {
                return Err(format!(
                    "`new {}[n]` for a class with constructors, a destructor or virtual functions is not supported yet",
                    self.compiler.classes[cid.0 as usize].canonical_key
                ));
            }
            if has_init && !args.is_empty() {
                return Err("`new T[n]{...}` with initializers is not supported yet".to_string());
            }
            let len_val = self.lower_expr(len_e, scope, out)?;
            let len_op = self.coerce_cxx_scalar(&len_val, &CxxType::Builtin(BuiltinType::ULong));
            let size_op = self.push_op(HirOpKind::ConstInt(elem_size), HirTypeTable::U64);
            let bytes = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Mul,
                    lhs: len_op,
                    rhs: size_op,
                },
                HirTypeTable::U64,
            );
            let bname = self.fresh_tmp_name("new_bytes");
            let bsym = self.declare_raw_sym(bname, HirTypeTable::U64, scope, false);
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym: bsym,
                    init: Some(bytes),
                },
                scope,
            ));
            let bytes_v = self.push_op(HirOpKind::Var(bsym), HirTypeTable::U64);
            let mem = self.emit_runtime_call("_Znam", void_ptr, &[HirTypeTable::U64], &[bytes_v]);
            let mem_name = self.fresh_tmp_name("new_arr");
            let mem_sym = self.declare_raw_sym(mem_name, void_ptr, scope, false);
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym: mem_sym,
                    init: Some(mem),
                },
                scope,
            ));
            if has_init {
                // `new T[n]()` / `new T[n]{}` value-initializes (zeroes) every element.
                let mem_v = self.push_op(HirOpKind::Var(mem_sym), void_ptr);
                let zero = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32);
                let bytes_v2 = self.push_op(HirOpKind::Var(bsym), HirTypeTable::U64);
                let ms = self.emit_runtime_call(
                    "memset",
                    void_ptr,
                    &[void_ptr, HirTypeTable::I32, HirTypeTable::U64],
                    &[mem_v, zero, bytes_v2],
                );
                out.push(self.push_stmt(HirStmt::Expr(ms), scope));
            }
            self.push_op(HirOpKind::Var(mem_sym), void_ptr)
        } else if let Some(place_e) = placement {
            let pv = self.lower_expr(place_e, scope, out)?;
            match pv.cxx_ty.non_ref().unqualified() {
                CxxType::Ptr(_) => pv.op,
                // Array storage (`char buf[N]`) decays to a pointer to its first element.
                CxxType::Array(elem, _) => {
                    let byte_ptr = CxxType::Ptr(elem.clone());
                    self.coerce_cxx_scalar(&pv, &byte_ptr)
                }
                _ => return Err("placement `new` address is not a pointer".to_string()),
            }
        } else {
            let size_op = self.push_op(HirOpKind::ConstInt(elem_size.max(1)), HirTypeTable::U64);
            self.emit_runtime_call("_Znwm", void_ptr, &[HirTypeTable::U64], &[size_op])
        };

        let typed = self.coerce_hir_op(raw_ptr, ptr_hir);
        let pname = self.fresh_tmp_name("new_ptr");
        let psym = self.declare_raw_sym(pname, ptr_hir, scope, false);
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: psym,
                init: Some(typed),
            },
            scope,
        ));
        if array_len.is_none() {
            let dest = self.push_op(HirOpKind::Var(psym), ptr_hir);
            if let Some(cid) = class_id {
                if has_init && args.is_empty() && !self.compiler.class_has_user_ctors(cid) {
                    // Value-initialization of a class without user-provided constructors
                    // zero-initializes the object before the implicit constructor runs.
                    let dest_v = self.coerce_hir_op(dest, void_ptr);
                    let zero = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32);
                    let size_op = self.push_op(HirOpKind::ConstInt(elem_size), HirTypeTable::U64);
                    let ms = self.emit_runtime_call(
                        "memset",
                        void_ptr,
                        &[void_ptr, HirTypeTable::I32, HirTypeTable::U64],
                        &[dest_v, zero, size_op],
                    );
                    out.push(self.push_stmt(HirStmt::Expr(ms), scope));
                }
                self.construct_class_at(dest, cid, args, is_brace, scope, out)?;
            } else if has_init {
                let exp = self.compiler.expand_call_args(args, &self.subst_env)?;
                let value = match exp.as_slice() {
                    [] => self.zero_op_for_hir(elem_hir),
                    [one] => {
                        let v = self.lower_expr(one, scope, out)?;
                        if elem_ty.is_member_fn_ptr() {
                            self.coerce_or_materialize_pmf(&v, &elem_ty, scope, out)?.op
                        } else {
                            self.coerce_cxx_scalar(&v, &elem_ty)
                        }
                    }
                    _ => return Err("too many initializers for a scalar `new` expression".to_string()),
                };
                out.push(self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Deref(dest),
                        value,
                    },
                    scope,
                ));
            }
        }
        Ok(LoweredVal {
            op: self.push_op(HirOpKind::Var(psym), ptr_hir),
            cxx_ty: result_cxx,
            is_lval: false,
            lval: None,
        })
    }

    /// `delete p` / `delete[] p`: null check, destructor (virtual dispatch through the vtable's
    /// complete-object destructor slot for polymorphic classes), then the global `operator delete`.
    pub(super) fn lower_delete_expr(
        &mut self,
        is_array: bool,
        expr: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let val = self.lower_expr(expr, scope, out)?;
        let CxxType::Ptr(pointee) = val.cxx_ty.non_ref().unqualified().clone() else {
            return Err("operand of `delete` is not a pointer".to_string());
        };
        if pointee.is_void() {
            return Err("cannot `delete` a pointer to void".to_string());
        }
        let pointee_hir = pointee.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let ptr_hir = self.compiler.types.intern_ptr(pointee_hir);
        let void_ptr = self.compiler.types.intern_ptr(HirTypeTable::VOID);
        let class_id = match *pointee.unqualified() {
            CxxType::Class(cid) => Some(cid),
            _ => None,
        };
        if is_array
            && let Some(cid) = class_id
            && (self.compiler.classes[cid.0 as usize].has_nontrivial_dtor()
                || self.compiler.classes[cid.0 as usize].is_polymorphic)
        {
            return Err(format!(
                "`delete[]` of `{}` (a class with a destructor) is not supported yet",
                self.compiler.classes[cid.0 as usize].canonical_key
            ));
        }

        let loaded = self.coerce_hir_op(val.op, ptr_hir);
        let pname = self.fresh_tmp_name("del_ptr");
        let psym = self.declare_raw_sym(pname, ptr_hir, scope, false);
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: psym,
                init: Some(loaded),
            },
            scope,
        ));

        let body_scope = self.push_scope(Some(scope));
        let mut body: Vec<HirStmtId> = Vec::new();
        let mut sized = !is_array;
        if let Some(cid) = class_id.filter(|_| !is_array) {
            let cls = self.compiler.classes[cid.0 as usize].clone();
            let this_p = self.push_op(HirOpKind::Var(psym), ptr_hir);
            let dtor_slot = cls
                .vtable_slots
                .iter()
                .position(|s| s.is_dtor && !s.is_deleting_dtor_slot);
            if let (true, Some(slot), Some(dfid)) = (cls.has_virtual_dtor, dtor_slot, cls.dtor_inst) {
                // The dynamic type (and so its size) is unknown: unsized deallocation.
                sized = false;
                let fn_ptr = self.load_vtable_fn_ptr(dfid, this_p, slot as u16);
                let args_start = self.call_args.len() as u32;
                self.call_args.push(this_p);
                let call = self.push_op(
                    HirOpKind::CallIndirect {
                        callee: fn_ptr,
                        args_start,
                        args_len: 1,
                    },
                    HirTypeTable::VOID,
                );
                body.push(self.push_stmt(HirStmt::Expr(call), body_scope));
            } else if let Some(d1) = cls.dtor_mangled_d1.clone() {
                let args_start = self.call_args.len() as u32;
                self.call_args.push(this_p);
                let call = self.push_op(
                    HirOpKind::Call {
                        callee: d1,
                        args_start,
                        args_len: 1,
                    },
                    HirTypeTable::VOID,
                );
                body.push(self.push_stmt(HirStmt::Expr(call), body_scope));
            }
        }
        let p_again = self.push_op(HirOpKind::Var(psym), ptr_hir);
        let p_void = self.coerce_hir_op(p_again, void_ptr);
        let free_call = if is_array {
            self.emit_runtime_call("_ZdaPv", HirTypeTable::VOID, &[void_ptr], &[p_void])
        } else if sized {
            let sz = i64::from(self.compiler.types.size_of(pointee_hir)).max(1);
            let sz_op = self.push_op(HirOpKind::ConstInt(sz), HirTypeTable::U64);
            self.emit_runtime_call(
                "_ZdlPvm",
                HirTypeTable::VOID,
                &[void_ptr, HirTypeTable::U64],
                &[p_void, sz_op],
            )
        } else {
            self.emit_runtime_call("_ZdlPv", HirTypeTable::VOID, &[void_ptr], &[p_void])
        };
        body.push(self.push_stmt(HirStmt::Expr(free_call), body_scope));

        let p_test = self.push_op(HirOpKind::Var(psym), ptr_hir);
        let null = self.push_op(HirOpKind::ConstInt(0), ptr_hir);
        let non_null = self.push_op(
            HirOpKind::Binary {
                op: HirBinOp::Ne,
                lhs: p_test,
                rhs: null,
            },
            HirTypeTable::I32,
        );
        let then_slice = self.pack_slice(&body);
        out.push(self.push_stmt(
            HirStmt::If {
                cond: non_null,
                then_slice,
                else_slice: (0, 0),
            },
            scope,
        ));
        Ok(LoweredVal {
            op: self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32),
            cxx_ty: CxxType::void(),
            is_lval: false,
            lval: None,
        })
    }

    pub(super) fn lower_throw_expr(
        &mut self,
        opt_expr: Option<&CxxExpr>,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let void_ptr = self.compiler.types.intern_ptr(HirTypeTable::I8);
        let Some(expr) = opt_expr else {
            self.ensure_cxxabi_extern("__cxa_rethrow", HirTypeTable::VOID, Vec::new());
            let astart = self.call_args.len() as u32;
            let cop = self.push_op(
                HirOpKind::Call {
                    callee: "__cxa_rethrow".to_string(),
                    args_start: astart,
                    args_len: 0,
                },
                HirTypeTable::VOID,
            );
            out.push(self.push_stmt(HirStmt::Expr(cop), scope));
            return Ok(LoweredVal {
                op: cop,
                cxx_ty: CxxType::void(),
                is_lval: false,
                lval: None,
            });
        };

        self.ensure_cxxabi_extern(
            "__cxa_allocate_exception",
            void_ptr,
            vec![HirTypeTable::U64],
        );
        self.ensure_cxxabi_extern(
            "__cxa_throw",
            HirTypeTable::VOID,
            vec![void_ptr, void_ptr, void_ptr],
        );

        let local_tys = self.collect_local_var_types(scope);
        let inferred_class = self
            .compiler
            .infer_expr_unevaluated_ext(
                expr,
                &local_tys,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
            )
            .ok()
            .and_then(|(t, _, _)| match t.decay() {
                CxxType::Class(cid) => Some(cid),
                _ => None,
            });

        if let Some(cid) = inferred_class {
            let thrown_ty = CxxType::Class(cid);
            let cls_hir = self.compiler.classes[cid.0 as usize].hir_ty;
            let byte_sz = u64::from(self.compiler.types.size_of(cls_hir).max(1));
            let sz_op = self.push_op(HirOpKind::ConstInt(byte_sz as i64), HirTypeTable::U64);
            let astart_alloc = self.call_args.len() as u32;
            self.call_args.push(sz_op);
            let alloc_call = self.push_op(
                HirOpKind::Call {
                    callee: "__cxa_allocate_exception".to_string(),
                    args_start: astart_alloc,
                    args_len: 1,
                },
                void_ptr,
            );
            let buf_name = self.fresh_tmp_name("exc_buf");
            let buf_sym = self.declare_raw_sym(buf_name, void_ptr, scope, false);
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym: buf_sym,
                    init: Some(alloc_call),
                },
                scope,
            ));

            // Construct the thrown class directly inside `buf_sym` under `__cxa_free_exception`
            // unwind protection (which closes BEFORE `__cxa_throw` takes ownership of `buf_sym`!).
            let free_scope = self.push_scope(Some(scope));
            self.push_raii_action(
                free_scope,
                super::lower_stmt::RaiiAction::UnwindOnlyPtrCall {
                    ptr_sym: buf_sym,
                    callee: "__cxa_free_exception".to_string(),
                },
            );
            let mut construct_stmts = Vec::new();
            let init_scope = self.push_scope(Some(free_scope));
            let cls_ptr_ty = self.compiler.types.intern_ptr(cls_hir);
            let buf_var = self.push_op(HirOpKind::Var(buf_sym), void_ptr);
            let typed_dest = self.coerce_hir_op(buf_var, cls_ptr_ty);
            self.init_class_at(typed_dest, cid, expr, init_scope, &mut construct_stmts)?;
            self.close_scope_raii(init_scope, &mut construct_stmts, true);
            self.close_scope_raii(free_scope, &mut construct_stmts, true);
            out.extend(construct_stmts);

            let tinfo_sym = self.compiler.ensure_rtti_type_info(&thrown_ty);
            let tinfo_slot = self.compiler.ensure_dw_ref_slot(&tinfo_sym);
            let tinfo_op = self.push_op(HirOpKind::GlobalVar(tinfo_slot), void_ptr);
            let dtor_op = if let Some(d1) =
                self.compiler.classes[cid.0 as usize].dtor_mangled_d1.clone()
            {
                let dtor_slot = self.compiler.ensure_dw_ref_slot(&d1);
                self.push_op(HirOpKind::GlobalVar(dtor_slot), void_ptr)
            } else {
                let z = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64);
                self.coerce_hir_op(z, void_ptr)
            };
            let buf_arg = self.push_op(HirOpKind::Var(buf_sym), void_ptr);
            let astart_throw = self.call_args.len() as u32;
            self.call_args.push(buf_arg);
            self.call_args.push(tinfo_op);
            self.call_args.push(dtor_op);
            let throw_call = self.push_op(
                HirOpKind::Call {
                    callee: "__cxa_throw".to_string(),
                    args_start: astart_throw,
                    args_len: 3,
                },
                HirTypeTable::VOID,
            );
            out.push(self.push_stmt(HirStmt::Expr(throw_call), scope));
            return Ok(LoweredVal {
                op: throw_call,
                cxx_ty: CxxType::void(),
                is_lval: false,
                lval: None,
            });
        }

        // Scalar / pointer / enum / member-pointer exception object (or fallback class path):
        let eval_scope = self.push_scope(Some(scope));
        let mut eval_stmts = Vec::new();
        let val = self.lower_expr(expr, eval_scope, &mut eval_stmts)?;
        let thrown_ty = val.cxx_ty.decay();
        let thrown_hir = thrown_ty.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        if let CxxType::Class(cid) = thrown_ty {
            let byte_sz = u64::from(self.compiler.types.size_of(thrown_hir).max(1));
            let sz_op = self.push_op(HirOpKind::ConstInt(byte_sz as i64), HirTypeTable::U64);
            let astart_alloc = self.call_args.len() as u32;
            self.call_args.push(sz_op);
            let alloc_call = self.push_op(
                HirOpKind::Call {
                    callee: "__cxa_allocate_exception".to_string(),
                    args_start: astart_alloc,
                    args_len: 1,
                },
                void_ptr,
            );
            let buf_name = self.fresh_tmp_name("exc_buf");
            let buf_sym = self.declare_raw_sym(buf_name, void_ptr, scope, false);
            eval_stmts.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym: buf_sym,
                    init: Some(alloc_call),
                },
                eval_scope,
            ));
            let cls_ptr_ty = self.compiler.types.intern_ptr(thrown_hir);
            let buf_var = self.push_op(HirOpKind::Var(buf_sym), void_ptr);
            let typed_dest = self.coerce_hir_op(buf_var, cls_ptr_ty);
            self.copy_construct_class_at(typed_dest, cid, &val, eval_scope, &mut eval_stmts)?;
            self.close_scope_raii(eval_scope, &mut eval_stmts, true);
            out.extend(eval_stmts);

            let tinfo_sym = self.compiler.ensure_rtti_type_info(&thrown_ty);
            let tinfo_slot = self.compiler.ensure_dw_ref_slot(&tinfo_sym);
            let tinfo_op = self.push_op(HirOpKind::GlobalVar(tinfo_slot), void_ptr);
            let dtor_op = if let Some(d1) =
                self.compiler.classes[cid.0 as usize].dtor_mangled_d1.clone()
            {
                let dtor_slot = self.compiler.ensure_dw_ref_slot(&d1);
                self.push_op(HirOpKind::GlobalVar(dtor_slot), void_ptr)
            } else {
                let z = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64);
                self.coerce_hir_op(z, void_ptr)
            };
            let buf_arg = self.push_op(HirOpKind::Var(buf_sym), void_ptr);
            let astart_throw = self.call_args.len() as u32;
            self.call_args.push(buf_arg);
            self.call_args.push(tinfo_op);
            self.call_args.push(dtor_op);
            let throw_call = self.push_op(
                HirOpKind::Call {
                    callee: "__cxa_throw".to_string(),
                    args_start: astart_throw,
                    args_len: 3,
                },
                HirTypeTable::VOID,
            );
            out.push(self.push_stmt(HirStmt::Expr(throw_call), scope));
            return Ok(LoweredVal {
                op: throw_call,
                cxx_ty: CxxType::void(),
                is_lval: false,
                lval: None,
            });
        }

        let payload_op = if thrown_ty.is_member_fn_ptr() {
            self.coerce_or_materialize_pmf(&val, &thrown_ty, eval_scope, &mut eval_stmts)?
                .op
        } else {
            self.coerce_cxx_scalar(&val, &thrown_ty)
        };
        let payload_name = self.fresh_tmp_name("exc_val");
        let payload_sym = self.declare_raw_sym(payload_name, thrown_hir, scope, false);
        eval_stmts.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: payload_sym,
                init: Some(payload_op),
            },
            eval_scope,
        ));
        self.close_scope_raii(eval_scope, &mut eval_stmts, true);
        out.extend(eval_stmts);

        let byte_sz = u64::from(self.compiler.types.size_of(thrown_hir).max(1));
        let sz_op = self.push_op(HirOpKind::ConstInt(byte_sz as i64), HirTypeTable::U64);
        let astart_alloc = self.call_args.len() as u32;
        self.call_args.push(sz_op);
        let alloc_call = self.push_op(
            HirOpKind::Call {
                callee: "__cxa_allocate_exception".to_string(),
                args_start: astart_alloc,
                args_len: 1,
            },
            void_ptr,
        );
        let buf_name = self.fresh_tmp_name("exc_buf");
        let buf_sym = self.declare_raw_sym(buf_name, void_ptr, scope, false);
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: buf_sym,
                init: Some(alloc_call),
            },
            scope,
        ));
        let typed_ptr_ty = self.compiler.types.intern_ptr(thrown_hir);
        let buf_var = self.push_op(HirOpKind::Var(buf_sym), void_ptr);
        let typed_buf = self.coerce_hir_op(buf_var, typed_ptr_ty);
        let payload_read = self.push_op(HirOpKind::Var(payload_sym), thrown_hir);
        out.push(self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Deref(typed_buf),
                value: payload_read,
            },
            scope,
        ));

        let tinfo_sym = self.compiler.ensure_rtti_type_info(&thrown_ty);
        let tinfo_slot = self.compiler.ensure_dw_ref_slot(&tinfo_sym);
        let tinfo_op = self.push_op(HirOpKind::GlobalVar(tinfo_slot), void_ptr);
        let null_dtor = {
            let z = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64);
            self.coerce_hir_op(z, void_ptr)
        };
        let buf_arg = self.push_op(HirOpKind::Var(buf_sym), void_ptr);
        let astart_throw = self.call_args.len() as u32;
        self.call_args.push(buf_arg);
        self.call_args.push(tinfo_op);
        self.call_args.push(null_dtor);
        let throw_call = self.push_op(
            HirOpKind::Call {
                callee: "__cxa_throw".to_string(),
                args_start: astart_throw,
                args_len: 3,
            },
            HirTypeTable::VOID,
        );
        out.push(self.push_stmt(HirStmt::Expr(throw_call), scope));
        Ok(LoweredVal {
            op: throw_call,
            cxx_ty: CxxType::void(),
            is_lval: false,
            lval: None,
        })
    }

    pub(super) fn try_lower_func_pointer_name(
        &mut self,
        qn: &CxxQualName,
    ) -> Result<Option<LoweredVal>, String> {
        let (short, raw_targs) = qn.segments.last().unwrap();
        let cands = self
            .compiler
            .func_by_short_name
            .get(short)
            .cloned()
            .unwrap_or_default();
        if cands.is_empty() {
            return Ok(None);
        }
        let allowed = self
            .compiler
            .build_allowed_namespaces_for_call(qn, &[], &self.ns_path);
        for ast_idx in cands {
            let ast = self.compiler.func_asts[ast_idx].clone();
            if ast.enclosing_class.is_some() || !allowed.iter().any(|a| a == &ast.ns_path) {
                continue;
            }
            let fn_targs = if !ast.tparams.is_empty() {
                let Some(rt) = raw_targs.as_deref() else {
                    continue;
                };
                let Ok(ct) = self.compiler.resolve_concrete_template_args(
                    rt,
                    Some(&ast.tparams),
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                ) else {
                    continue;
                };
                ct
            } else {
                Vec::new()
            };
            let fid = self
                .compiler
                .get_or_queue_func_instance(ast_idx, None, &fn_targs)?;
            let fi = self.compiler.func_instances[fid.0 as usize].clone();
            let fn_cxx = CxxType::Ptr(Box::new(CxxType::Function(CxxFnType {
                ret: Box::new(fi.ret_cxx_ty),
                params: fi.param_cxx_tys,
                is_variadic: ast.is_c_variadic,
                is_const: false,
                is_volatile: false,
                ref_qual: crate::itanium_mangle::FnRefQual::None,
                is_noexcept: ast.is_noexcept,
            })));
            let fn_hir = fn_cxx.to_hir_type(
                &mut self.compiler.types,
                &self.compiler.classes,
                &self.compiler.enums,
            );
            let op = self.push_op(HirOpKind::FuncAddr(fi.mangled_name), fn_hir);
            return Ok(Some(LoweredVal {
                op,
                cxx_ty: fn_cxx,
                is_lval: false,
                lval: None,
            }));
        }
        Ok(None)
    }

    /// `Class::static_fn` (or an unqualified static method name inside its class) as a function pointer.
    fn try_lower_static_method_name(
        &mut self,
        qn: &CxxQualName,
        scope: HirScopeId,
    ) -> Result<Option<LoweredVal>, String> {
        let (member, mtargs) = qn.segments.last().unwrap();
        if mtargs.is_some() {
            return Ok(None);
        }
        let start_cid = if qn.segments.len() >= 2 {
            let prefix_te = CxxTypeExpr::Named(CxxQualName {
                global_root: qn.global_root,
                segments: qn.segments[..qn.segments.len() - 1].to_vec(),
            });
            match self.resolve_local_or_global_type(&prefix_te, scope) {
                Ok(t) => match *t.unqualified() {
                    CxxType::Class(c) => c,
                    _ => return Ok(None),
                },
                Err(_) => return Ok(None),
            }
        } else if let Some(c) = self.enclosing_class {
            c
        } else {
            return Ok(None);
        };
        for owner_cid in self.compiler.class_lookup_order(start_cid) {
            let mids = self.compiler.classes[owner_cid.0 as usize]
                .method_ast_ids
                .clone();
            for mid in mids {
                let m = self.compiler.func_asts[mid].clone();
                if &m.name != member || !m.is_static || !m.tparams.is_empty() || m.is_deleted {
                    continue;
                }
                let fid = self
                    .compiler
                    .get_or_queue_func_instance(mid, Some(owner_cid), &[])?;
                let fi = self.compiler.func_instances[fid.0 as usize].clone();
                let fn_cxx = CxxType::Ptr(Box::new(CxxType::Function(CxxFnType {
                    ret: Box::new(fi.ret_cxx_ty),
                    params: fi.param_cxx_tys,
                    is_variadic: m.is_c_variadic,
                    is_const: false,
                    is_volatile: false,
                    ref_qual: crate::itanium_mangle::FnRefQual::None,
                    is_noexcept: m.is_noexcept,
                })));
                let fn_hir = fn_cxx.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let op = self.push_op(HirOpKind::FuncAddr(fi.mangled_name), fn_hir);
                return Ok(Some(LoweredVal {
                    op,
                    cxx_ty: fn_cxx,
                    is_lval: false,
                    lval: None,
                }));
            }
        }
        Ok(None)
    }

    /// Lower `&Class::field` (Itanium 8-byte `ptrdiff_t` offset) or `&Class::method`
    /// (16-byte `{ ptr, adj }` with exact ARM64 IHI0059 vs x86-64 Itanium encoding!).
    pub(super) fn try_lower_member_ptr_literal(
        &mut self,
        qn: &CxxQualName,
        expected_fn: Option<&CxxFnType>,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<Option<LoweredVal>, String> {
        if qn.segments.len() < 2 {
            return Ok(None);
        }
        let prefix_len = qn.segments.len() - 1;
        let prefix_te = CxxTypeExpr::Named(CxxQualName {
            global_root: qn.global_root,
            segments: qn.segments[..prefix_len].to_vec(),
        });
        let Ok(pty) = self.resolve_local_or_global_type(&prefix_te, scope) else {
            return Ok(None);
        };
        let CxxType::Class(req_cid) = *pty.unqualified() else {
            return Ok(None);
        };
        let member = &qn.segments[prefix_len].0;

        // 1. Data member `&Class::field` -> `field_byte_offset as i64`!
        if let Some((owner_cid, hir_fidx, fty)) =
            self.compiler.find_field_in_hierarchy(req_cid, member)
        {
            if hir_fidx.is_bitfield() {
                return Err("cannot form pointer-to-member to bit-field".to_string());
            }
            let field_off = self.compiler.field_byte_offset(hir_fidx);
            let op = self.push_op(HirOpKind::ConstInt(i64::from(field_off)), HirTypeTable::I64);
            let mp_ty = CxxType::MemberPtr {
                class_ty: Box::new(CxxType::Class(owner_cid)),
                member_ty: Box::new(fty.non_ref().clone()),
            };
            return Ok(Some(LoweredVal {
                op,
                cxx_ty: mp_ty,
                is_lval: false,
                lval: None,
            }));
        }

        // 2. Non-static member function `&Class::method` -> 16-byte `{ __ptr: i64, __adj: i64 }`!
        for owner_cid in self.compiler.class_lookup_order(req_cid) {
            let mids = self.compiler.classes[owner_cid.0 as usize]
                .method_ast_ids
                .clone();
            for mid in mids {
                let m = self.compiler.func_asts[mid].clone();
                if &m.name != member || !m.tparams.is_empty() || m.is_deleted {
                    continue;
                }
                let fid = self
                    .compiler
                    .get_or_queue_func_instance(mid, Some(owner_cid), &[])?;
                let fi = self.compiler.func_instances[fid.0 as usize].clone();
                if m.is_static {
                    // `&Class::static_fn` is an ordinary function pointer (`[expr.unary.op]/3`).
                    let sft = CxxFnType {
                        ret: Box::new(fi.ret_cxx_ty.clone()),
                        params: fi.param_cxx_tys.clone(),
                        is_variadic: m.is_c_variadic,
                        is_const: false,
                        is_volatile: false,
                        ref_qual: crate::itanium_mangle::FnRefQual::None,
                        is_noexcept: m.is_noexcept,
                    };
                    if let Some(exp) = expected_fn
                        && sft.params != exp.params
                    {
                        continue;
                    }
                    let fn_cxx = CxxType::Ptr(Box::new(CxxType::Function(sft)));
                    let fn_hir = fn_cxx.to_hir_type(
                        &mut self.compiler.types,
                        &self.compiler.classes,
                        &self.compiler.enums,
                    );
                    let op = self.push_op(HirOpKind::FuncAddr(fi.mangled_name), fn_hir);
                    return Ok(Some(LoweredVal {
                        op,
                        cxx_ty: fn_cxx,
                        is_lval: false,
                        lval: None,
                    }));
                }
                let cand_ft = CxxFnType {
                    ret: Box::new(fi.ret_cxx_ty.clone()),
                    params: fi.param_cxx_tys.clone(),
                    is_variadic: m.is_c_variadic,
                    is_const: m.is_const_method,
                    is_volatile: false,
                    ref_qual: m.ref_qual,
                    is_noexcept: m.is_noexcept,
                };
                if let Some(exp) = expected_fn
                    && (cand_ft.params != exp.params || cand_ft.is_const != exp.is_const)
                {
                    continue;
                }

                let (ptr_i64, adj_i64) = if let Some(vslot) = fi.vtable_slot_idx {
                    if self.compiler.is_aarch64 {
                        // ARM64 C++ ABI (IHI0059 §3.2.1): `ptr = 8 * vslot`, `adj = (0 << 1) | 1 = 1`!
                        let p = self.push_op(
                            HirOpKind::ConstInt(i64::from(vslot) * 8),
                            HirTypeTable::I64,
                        );
                        let a = self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I64);
                        (p, a)
                    } else {
                        // x86-64 Itanium C++ ABI (§2.3): `ptr = 8 * vslot + 1`, `adj = 0`!
                        let p = self.push_op(
                            HirOpKind::ConstInt(i64::from(vslot) * 8 + 1),
                            HirTypeTable::I64,
                        );
                        let a = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64);
                        (p, a)
                    }
                } else {
                    let (hir_ret, hir_params) = self.compiler.build_hir_signature_types(fid);
                    let fn_ptr_ty =
                        self.compiler
                            .types
                            .intern_fn_ptr(crate::hir::HirFnSig {
                                ret: hir_ret,
                                params: hir_params,
                                variadic: m.is_c_variadic,
                            });
                    let fn_addr = self.push_op(HirOpKind::FuncAddr(fi.mangled_name), fn_ptr_ty);
                    let p = self.coerce_hir_op(fn_addr, HirTypeTable::I64);
                    let a = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64);
                    (p, a)
                };

                let mp_ty = CxxType::MemberPtr {
                    class_ty: Box::new(CxxType::Class(owner_cid)),
                    member_ty: Box::new(CxxType::Function(cand_ft)),
                };
                return Ok(Some(
                    self.materialize_pmf_pair(ptr_i64, adj_i64, mp_ty, scope, out),
                ));
            }
        }
        Ok(None)
    }

    pub(super) fn materialize_pmf_pair(
        &mut self,
        ptr_i64: HirOpId,
        adj_i64: HirOpId,
        pmf_cxx_ty: CxxType,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> LoweredVal {
        let pmf_hir = CxxType::pmf_hir_type(&mut self.compiler.types);
        let crate::hir::HirType::Struct(sid) = *self.compiler.types.get(pmf_hir) else {
            unreachable!()
        };
        let tname = self.fresh_tmp_name("pmf");
        let tsym = self.declare_raw_sym(tname, pmf_hir, scope, false);
        self.symbols[tsym.0 as usize].address_taken = true;
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: tsym,
                init: None,
            },
            scope,
        ));
        let base_ptr = self.addr_of_sym(tsym);
        out.push(self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Field {
                    base: base_ptr,
                    struct_id: sid,
                    field_idx: 0,
                    is_arrow: true,
                },
                value: ptr_i64,
            },
            scope,
        ));
        out.push(self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Field {
                    base: base_ptr,
                    struct_id: sid,
                    field_idx: 1,
                    is_arrow: true,
                },
                value: adj_i64,
            },
            scope,
        ));
        LoweredVal {
            op: self.push_op(HirOpKind::Var(tsym), pmf_hir),
            cxx_ty: pmf_cxx_ty,
            is_lval: false,
            lval: Some(HirLValue::Var(tsym)),
        }
    }

    pub(super) fn extract_pmf_fields(
        &mut self,
        val: &LoweredVal,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> (HirOpId, HirOpId) {
        let pmf_hir = CxxType::pmf_hir_type(&mut self.compiler.types);
        let crate::hir::HirType::Struct(sid) = *self.compiler.types.get(pmf_hir) else {
            unreachable!()
        };
        let base_ptr = if let Ok(p) = self.struct_addr_op(val) {
            p
        } else {
            let tname = self.fresh_tmp_name("pmf_rd");
            let tsym = self.declare_raw_sym(tname, pmf_hir, scope, false);
            self.symbols[tsym.0 as usize].address_taken = true;
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym: tsym,
                    init: Some(val.op),
                },
                scope,
            ));
            self.addr_of_sym(tsym)
        };
        let f0 = self.push_op(
            HirOpKind::Field {
                base: base_ptr,
                struct_id: sid,
                field_idx: 0,
                is_arrow: true,
            },
            HirTypeTable::I64,
        );
        let f1 = self.push_op(
            HirOpKind::Field {
                base: base_ptr,
                struct_id: sid,
                field_idx: 1,
                is_arrow: true,
            },
            HirTypeTable::I64,
        );
        (f0, f1)
    }

    pub(super) fn coerce_or_materialize_pmf(
        &mut self,
        val: &LoweredVal,
        target_cxx: &CxxType,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let target_d = target_cxx.decay();
        if matches!(val.cxx_ty.decay(), CxxType::Builtin(BuiltinType::Nullptr)) {
            let z0 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64);
            let z1 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64);
            return Ok(self.materialize_pmf_pair(z0, z1, target_d, scope, out));
        }
        if let (
            CxxType::MemberPtr {
                class_ty: fc, ..
            },
            CxxType::MemberPtr {
                class_ty: tc, ..
            },
        ) = (val.cxx_ty.decay(), &target_d)
            && let (CxxType::Class(fcid), CxxType::Class(tcid)) =
                (fc.unqualified(), tc.unqualified())
            && fcid != tcid
            && self.compiler.is_same_or_base_of(*fcid, *tcid)
        {
            let delta = self
                .compiler
                .cumulative_base_offset(*tcid, *fcid)
                .unwrap_or(0);
            if delta > 0 {
                let (p_ptr, p_adj) = self.extract_pmf_fields(val, scope, out);
                let non_null_i32 = self.pmf_nonnull_cond_from_fields(p_ptr, p_adj);
                let non_null_i64 = self.coerce_hir_op(non_null_i32, HirTypeTable::I64);
                let step = if self.compiler.is_aarch64 {
                    i64::from(delta) * 2
                } else {
                    i64::from(delta)
                };
                let step_op = self.push_op(HirOpKind::ConstInt(step), HirTypeTable::I64);
                let scaled = self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::Mul,
                        lhs: non_null_i64,
                        rhs: step_op,
                    },
                    HirTypeTable::I64,
                );
                let new_adj = self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::Add,
                        lhs: p_adj,
                        rhs: scaled,
                    },
                    HirTypeTable::I64,
                );
                return Ok(self.materialize_pmf_pair(p_ptr, new_adj, target_d, scope, out));
            }
        }
        let mut res = val.clone();
        res.cxx_ty = target_d;
        Ok(res)
    }

    pub(super) fn pmf_nonnull_cond_from_fields(&mut self, p_ptr: HirOpId, p_adj: HirOpId) -> HirOpId {
        let zero64 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64);
        if self.compiler.is_aarch64 {
            // On ARM64 (IHI0059 §3.2.1), virtual slot 0 has `{ ptr: 0, adj: 1 }`,
            // so a PMF is non-null iff `(ptr | (adj & 1)) != 0`!
            let one64 = self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I64);
            let virt_bit = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::BitAnd,
                    lhs: p_adj,
                    rhs: one64,
                },
                HirTypeTable::I64,
            );
            let combined = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::BitOr,
                    lhs: p_ptr,
                    rhs: virt_bit,
                },
                HirTypeTable::I64,
            );
            self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Ne,
                    lhs: combined,
                    rhs: zero64,
                },
                HirTypeTable::I32,
            )
        } else {
            self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Ne,
                    lhs: p_ptr,
                    rhs: zero64,
                },
                HirTypeTable::I32,
            )
        }
    }

    fn lower_member_ptr_eq(
        &mut self,
        is_ne: bool,
        lhs_val: &LoweredVal,
        rhs_val: &LoweredVal,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let ld = lhs_val.cxx_ty.decay();
        let rd = rhs_val.cxx_ty.decay();
        let common_mp = if let (
            CxxType::MemberPtr {
                class_ty: lc, ..
            },
            CxxType::MemberPtr {
                class_ty: rc, ..
            },
        ) = (&ld, &rd)
            && let (CxxType::Class(lcid), CxxType::Class(rcid)) =
                (lc.unqualified(), rc.unqualified())
        {
            if self.compiler.is_same_or_base_of(*lcid, *rcid) {
                rd.clone()
            } else {
                ld.clone()
            }
        } else if ld.is_member_ptr() {
            ld.clone()
        } else {
            rd.clone()
        };

        let cmp_i32 = if common_mp.is_member_data_ptr() {
            let l64 = self.coerce_cxx_scalar(lhs_val, &common_mp);
            let r64 = self.coerce_cxx_scalar(rhs_val, &common_mp);
            self.push_op(
                HirOpKind::Binary {
                    op: if is_ne { HirBinOp::Ne } else { HirBinOp::Eq },
                    lhs: l64,
                    rhs: r64,
                },
                HirTypeTable::I32,
            )
        } else {
            let l_pmf = self.coerce_or_materialize_pmf(lhs_val, &common_mp, scope, out)?;
            let r_pmf = self.coerce_or_materialize_pmf(rhs_val, &common_mp, scope, out)?;
            let (lp, la) = self.extract_pmf_fields(&l_pmf, scope, out);
            let (rp, ra) = self.extract_pmf_fields(&r_pmf, scope, out);
            let eq_p = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Eq,
                    lhs: lp,
                    rhs: rp,
                },
                HirTypeTable::I32,
            );
            let eq_a = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Eq,
                    lhs: la,
                    rhs: ra,
                },
                HirTypeTable::I32,
            );
            let both_eq = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::BitAnd,
                    lhs: eq_p,
                    rhs: eq_a,
                },
                HirTypeTable::I32,
            );
            if is_ne {
                self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::LogNot,
                        arg: both_eq,
                    },
                    HirTypeTable::I32,
                )
            } else {
                both_eq
            }
        };
        let b8 = self.coerce_hir_op(cmp_i32, HirTypeTable::I8);
        Ok(LoweredVal {
            op: b8,
            cxx_ty: CxxType::bool_ty(),
            is_lval: false,
            lval: None,
        })
    }

    pub(super) fn lower_member_ptr_access(
        &mut self,
        base_e: &CxxExpr,
        mp_e: &CxxExpr,
        is_arrow: bool,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let base_val = self.lower_expr(base_e, scope, out)?;
        let mp_val = self.lower_expr(mp_e, scope, out)?;
        let CxxType::MemberPtr {
            class_ty,
            member_ty,
        } = mp_val.cxx_ty.decay()
        else {
            return Err("right-hand side of `.*` / `->*` is not a pointer-to-member".to_string());
        };
        if matches!(member_ty.as_ref(), CxxType::Function(_)) {
            return Err("pointer-to-member-function access must be called `(obj.*pmf)(args...)`".to_string());
        }
        let CxxType::Class(mp_owner_cid) = *class_ty.unqualified() else {
            return Err("pointer-to-member class is not a class".to_string());
        };
        let (obj_cid, raw_ptr, obj_is_const, obj_is_lval) = if is_arrow {
            let CxxType::Ptr(inner) = base_val.cxx_ty.non_ref().unqualified() else {
                return Err("`->*` left-hand side is not a pointer".to_string());
            };
            let is_c = inner.is_const_qualified();
            let CxxType::Class(cid) = *inner.unqualified() else {
                return Err("`->*` pointer target is not a class".to_string());
            };
            (cid, base_val.op, is_c, true)
        } else {
            let is_c = base_val.cxx_ty.non_ref().is_const_qualified();
            let CxxType::Class(cid) = *base_val.cxx_ty.non_ref().unqualified() else {
                return Err("`.*` left-hand side is not a class".to_string());
            };
            let p = self.struct_addr_op(&base_val)?;
            (cid, p, is_c, base_val.is_lval)
        };
        let owner_ptr = self.base_subobject_ptr(raw_ptr, obj_cid, mp_owner_cid);
        let i8_ptr = self.compiler.types.intern_ptr(HirTypeTable::I8);
        let base_i8 = self.coerce_hir_op(owner_ptr, i8_ptr);
        let off_i64 = self.coerce_hir_op(mp_val.op, HirTypeTable::I64);
        let byte_elem = self.push_op(
            HirOpKind::Index {
                base: base_i8,
                index: off_i64,
            },
            HirTypeTable::I8,
        );
        let raw_field_addr = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::AddrOf,
                arg: byte_elem,
            },
            i8_ptr,
        );
        let mut fty = (*member_ty).clone();
        if obj_is_const {
            fty = fty.with_const();
        }
        let f_hir = fty.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let typed_ptr_ty = self.compiler.types.intern_ptr(f_hir);
        let typed_ptr = self.coerce_hir_op(raw_field_addr, typed_ptr_ty);
        let deref_op = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::Deref,
                arg: typed_ptr,
            },
            f_hir,
        );
        Ok(LoweredVal {
            op: deref_op,
            cxx_ty: fty,
            is_lval: obj_is_lval,
            lval: Some(HirLValue::Deref(typed_ptr)),
        })
    }

    pub(super) fn expand_init_list_elems(
        &self,
        elems: &[CxxExpr],
    ) -> Result<Vec<CxxExpr>, String> {
        let mut out = Vec::with_capacity(elems.len());
        for e in elems {
            if let CxxExpr::PackExpand(pat) = e {
                out.extend(
                    self.compiler
                        .expand_pack_pattern_expr(pat, &self.subst_env)?,
                );
            } else {
                out.push(e.clone());
            }
        }
        Ok(out)
    }

    pub(super) fn lower_standalone_init_list(
        &mut self,
        raw_elems: &[CxxExpr],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let elems = self.expand_init_list_elems(raw_elems)?;
        if !self.compiler.class_groups.contains_key("std::initializer_list") || elems.is_empty() {
            return Err("initializer list requires target type context".to_string());
        }
        let backing_scope = self.var_decl_backing_scope.take().unwrap_or(scope);
        let local_tys = self.collect_local_var_types(scope);
        let (first_ty, _, _) = self.compiler.infer_expr_unevaluated_ext(
            &elems[0],
            &local_tys,
            &self.ns_path,
            self.enclosing_class,
            &self.subst_env,
        )?;
        let elem_ty = first_ty.decay();
        let elem_te = self.compiler.cxx_type_to_expr(&elem_ty);
        let cid = self.compiler.instantiate_or_get_class(
            "std::initializer_list",
            Some(&[CxxTemplateArgExpr::Type(elem_te)]),
            &self.ns_path,
            self.enclosing_class,
            &self.subst_env,
        )?;
        let sty = self.compiler.classes[cid.0 as usize].hir_ty;
        let il_name = self.fresh_tmp_name("init_list");
        let il_sym = self.declare_raw_sym(il_name, sty, backing_scope, false);
        self.symbols[il_sym.0 as usize].address_taken = true;
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: il_sym,
                init: None,
            },
            backing_scope,
        ));
        let dest_ptr = self.addr_of_sym(il_sym);
        self.populate_std_initializer_list_from_exprs_at(
            dest_ptr,
            cid,
            &elem_ty,
            &elems,
            scope,
            backing_scope,
            out,
        )?;
        Ok(LoweredVal {
            op: self.push_op(HirOpKind::Var(il_sym), sty),
            cxx_ty: CxxType::Class(cid),
            is_lval: false,
            lval: Some(HirLValue::Var(il_sym)),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn populate_std_initializer_list_from_exprs_at(
        &mut self,
        dest_ptr: HirOpId,
        il_cid: ClassId,
        elem_ty: &CxxType,
        exprs: &[CxxExpr],
        eval_scope: HirScopeId,
        backing_scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        let il_sid = self.compiler.classes[il_cid.0 as usize].struct_id;
        let first_own = self.compiler.classes[il_cid.0 as usize].first_own_hir_field_idx;
        let elem_hir = elem_ty.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let ptr_ty = self.compiler.types.intern_ptr(elem_hir);
        let count = exprs.len();

        let array_ptr_op = if count == 0 {
            self.push_op(HirOpKind::ConstInt(0), ptr_ty)
        } else {
            let arr_hir = self.compiler.types.intern_array(elem_hir, count as u32);
            let aname = self.fresh_tmp_name("il_backing");
            let asym = self.declare_raw_sym(aname, arr_hir, backing_scope, false);
            self.symbols[asym.0 as usize].address_taken = true;
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym: asym,
                    init: None,
                },
                backing_scope,
            ));
            let elem_dtor = match elem_ty.unqualified() {
                CxxType::Class(ecid) => {
                    self.compiler.classes[ecid.0 as usize].dtor_mangled_d1.clone()
                }
                _ => None,
            };
            for (i, fe) in exprs.iter().enumerate() {
                let elem_scope = self.push_scope(Some(eval_scope));
                let arr_op = self.push_op(HirOpKind::Var(asym), arr_hir);
                let idx_op = self.push_op(HirOpKind::ConstInt(i as i64), HirTypeTable::I64);
                let elem_lv = HirLValue::Index {
                    base: arr_op,
                    index: idx_op,
                };
                if let CxxType::Class(ecid) = *elem_ty.unqualified() {
                    let e_addr = self.address_of_lvalue(&elem_lv, elem_hir);
                    self.init_class_at(e_addr, ecid, fe, elem_scope, out)?;
                } else {
                    let coerced =
                        self.lower_and_coerce_nonclass_init(fe, elem_ty, elem_scope, out)?;
                    out.push(self.push_stmt(
                        HirStmt::Assign {
                            target: elem_lv,
                            value: coerced,
                        },
                        backing_scope,
                    ));
                }
                self.emit_scope_exit_raii(elem_scope, out);
                if let Some(ref dtor) = elem_dtor {
                    self.push_raii_action(
                        backing_scope,
                        super::lower_stmt::RaiiAction::ArrayElemDtor {
                            arr_sym: asym,
                            arr_hir,
                            elem_hir,
                            index: i as u32,
                            dtor: dtor.clone(),
                        },
                    );
                }
            }
            let arr_op = self.push_op(HirOpKind::Var(asym), arr_hir);
            let z_idx = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64);
            let elem0 = self.push_op(
                HirOpKind::Index {
                    base: arr_op,
                    index: z_idx,
                },
                elem_hir,
            );
            self.push_op(
                HirOpKind::Unary {
                    op: HirUnaryOp::AddrOf,
                    arg: elem0,
                },
                ptr_ty,
            )
        };

        let f0_hir = self.compiler.types.structs[il_sid.0 as usize].fields[first_own as usize].1;
        let f1_hir =
            self.compiler.types.structs[il_sid.0 as usize].fields[(first_own + 1) as usize].1;
        let ptr_coerced = self.coerce_hir_op(array_ptr_op, f0_hir);
        let len_op = self.push_op(HirOpKind::ConstInt(count as i64), f1_hir);
        out.push(self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Field {
                    base: dest_ptr,
                    struct_id: il_sid,
                    field_idx: first_own,
                    is_arrow: true,
                },
                value: ptr_coerced,
            },
            backing_scope,
        ));
        out.push(self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Field {
                    base: dest_ptr,
                    struct_id: il_sid,
                    field_idx: first_own + 1,
                    is_arrow: true,
                },
                value: len_op,
            },
            backing_scope,
        ));
        Ok(())
    }

    pub(super) fn try_apply_user_conversion_op(
        &mut self,
        val: &LoweredVal,
        target_cxx: &CxxType,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<Option<LoweredVal>, String> {
        let CxxType::Class(cid) = *val.cxx_ty.non_ref().unqualified() else {
            return Ok(None);
        };
        if let CxxType::Class(tcid) = *target_cxx.non_ref().unqualified()
            && self.compiler.is_same_or_base_of(tcid, cid)
        {
            return Ok(None);
        }
        let allows_nc = !val.cxx_ty.non_ref().is_const_qualified();
        for owner_cid in self.compiler.class_lookup_order(cid) {
            let mids = self.compiler.classes[owner_cid.0 as usize]
                .method_ast_ids
                .clone();
            for mid in mids {
                let m = self.compiler.func_asts[mid].clone();
                if m.is_deleted || (!allows_nc && !m.is_const_method) {
                    continue;
                }
                if let FuncSpecialKind::ConversionOp(ref conv_te) = m.special {
                    if !m.tparams.is_empty() {
                        if m.is_explicit {
                            continue;
                        }
                        let Some(args) = self.compiler.conversion_template_args(
                            &m, owner_cid, &target_cxx.decay(),
                        ) else { continue };
                        let fid = self.compiler.get_or_queue_func_instance(mid, Some(owner_cid), &args)?;
                        let ptr = self.struct_addr_op(val)?;
                        let receiver = self.base_subobject_ptr(ptr, cid, owner_cid);
                        return self.emit_call_to_func_instance(fid, Some(receiver), &[], scope, out).map(Some);
                    }
                    let cls_env = self.compiler.classes[owner_cid.0 as usize].subst_env.clone();
                    if let Ok(conv_ty) = self.compiler.resolve_type_expr(
                        conv_te,
                        &m.ns_path,
                        Some(owner_cid),
                        &cls_env,
                    ) {
                        let conv_lv = conv_ty.is_lvalue_ref();
                        if self
                            .compiler
                            .conversion_cost(conv_ty.non_ref(), conv_lv, target_cxx)
                            .is_some()
                        {
                            let fid = self.compiler.get_or_queue_func_instance(
                                mid,
                                Some(owner_cid),
                                &[],
                            )?;
                            let rptr = self.struct_addr_op(val)?;
                            let tptr = self.base_subobject_ptr(rptr, cid, owner_cid);
                            let converted =
                                self.emit_call_to_func_instance(fid, Some(tptr), &[], scope, out)?;
                            return Ok(Some(converted));
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    pub(super) fn try_apply_any_scalar_conversion_op(
        &mut self,
        val: &LoweredVal,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<Option<LoweredVal>, String> {
        let CxxType::Class(cid) = *val.cxx_ty.non_ref().unqualified() else {
            return Ok(None);
        };
        let allows_nc = !val.cxx_ty.non_ref().is_const_qualified();
        for owner_cid in self.compiler.class_lookup_order(cid) {
            let mids = self.compiler.classes[owner_cid.0 as usize]
                .method_ast_ids
                .clone();
            for mid in mids {
                let m = self.compiler.func_asts[mid].clone();
                if m.is_deleted || (!allows_nc && !m.is_const_method) || !m.tparams.is_empty() {
                    continue;
                }
                if let FuncSpecialKind::ConversionOp(ref conv_te) = m.special {
                    let cls_env = self.compiler.classes[owner_cid.0 as usize].subst_env.clone();
                    if let Ok(conv_ty) = self.compiler.resolve_type_expr(
                        conv_te,
                        &m.ns_path,
                        Some(owner_cid),
                        &cls_env,
                    ) && !matches!(conv_ty.non_ref().unqualified(), CxxType::Class(_))
                    {
                        let fid =
                            self.compiler
                                .get_or_queue_func_instance(mid, Some(owner_cid), &[])?;
                        let rptr = self.struct_addr_op(val)?;
                        let tptr = self.base_subobject_ptr(rptr, cid, owner_cid);
                        return Ok(Some(self.emit_call_to_func_instance(
                            fid,
                            Some(tptr),
                            &[],
                            scope,
                            out,
                        )?));
                    }
                }
            }
        }
        Ok(None)
    }

    pub(super) fn build_cxx_vector_init_op(
        &mut self,
        target_vec_ty: &CxxType,
        elems: &[CxxExpr],
        is_brace: bool,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<HirOpId, String> {
        let Some((elem_b, lanes)) = target_vec_ty.vector_info() else {
            return Err("expected SIMD vector type in vector initializer".to_string());
        };
        let vec_hir = target_vec_ty.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        if elems.is_empty() {
            return Ok(self.push_op(HirOpKind::Simd(crate::simd::HirSimdOp::Zero), vec_hir));
        }
        if elems.len() == 1 {
            let v0 = self.lower_expr(&elems[0], scope, out)?;
            if v0.cxx_ty.vector_info().is_some() {
                return Ok(self.coerce_hir_op(v0.op, vec_hir));
            }
            if !is_brace {
                return Err(
                    "parenthesized SIMD vector construction requires a vector argument (use `{...}` for lane list-initialization)"
                        .to_string(),
                );
            }
            let e0 = self.coerce_cxx_scalar(&v0, &CxxType::Builtin(elem_b));
            return crate::simd::build_vector_from_elements(
                vec_hir,
                &[e0],
                &mut self.ops,
                &mut self.compiler.types,
                |ops, _types, op_id, target_ty| {
                    let cur = ops[op_id.0 as usize].ty;
                    if cur == target_ty || target_ty == HirTypeTable::VOID {
                        op_id
                    } else {
                        let id = HirOpId(ops.len() as u32);
                        ops.push(crate::hir::HirOp {
                            kind: HirOpKind::Cast {
                                arg: op_id,
                                target_ty,
                            },
                            ty: target_ty,
                        });
                        id
                    }
                },
            );
        }
        if !is_brace {
            return Err(
                "parenthesized multi-element SIMD vector construction is invalid in C++ (use `{...}`)"
                    .to_string(),
            );
        }
        if elems.len() > lanes as usize {
            return Err(format!(
                "excess elements in SIMD vector initializer (expected at most {lanes}, got {})",
                elems.len()
            ));
        }
        let elem_cxx = CxxType::Builtin(elem_b);
        let mut elem_ops = Vec::with_capacity(elems.len());
        for e in elems {
            let v = self.lower_expr(e, scope, out)?;
            elem_ops.push(self.coerce_cxx_scalar(&v, &elem_cxx));
        }
        crate::simd::build_vector_from_elements(
            vec_hir,
            &elem_ops,
            &mut self.ops,
            &mut self.compiler.types,
            |ops, _types, op_id, target_ty| {
                let cur = ops[op_id.0 as usize].ty;
                if cur == target_ty || target_ty == HirTypeTable::VOID {
                    op_id
                } else {
                    let id = HirOpId(ops.len() as u32);
                    ops.push(crate::hir::HirOp {
                        kind: HirOpKind::Cast {
                            arg: op_id,
                            target_ty,
                        },
                        ty: target_ty,
                    });
                    id
                }
            },
        )
    }

    fn lower_cxx_vector_binary_values(
        &mut self,
        op: BinOp,
        lhs_val: &LoweredVal,
        rhs_val: &LoweredVal,
    ) -> Result<LoweredVal, String> {
        let ld = lhs_val.cxx_ty.decay();
        let rd = rhs_val.cxx_ty.decay();
        let res_cxx = self.compiler.infer_vector_binary_type(op, &ld, &rd)?;
        let hir_op = match op {
            BinOp::Add => HirBinOp::Add,
            BinOp::Sub => HirBinOp::Sub,
            BinOp::Mul => HirBinOp::Mul,
            BinOp::Div => HirBinOp::Div,
            BinOp::Rem => HirBinOp::Rem,
            BinOp::BitAnd => HirBinOp::BitAnd,
            BinOp::BitOr => HirBinOp::BitOr,
            BinOp::BitXor => HirBinOp::BitXor,
            BinOp::Shl => HirBinOp::Shl,
            BinOp::Shr => HirBinOp::Shr,
            BinOp::Eq => HirBinOp::Eq,
            BinOp::Ne => HirBinOp::Ne,
            BinOp::Lt => HirBinOp::Lt,
            BinOp::Le => HirBinOp::Le,
            BinOp::Gt => HirBinOp::Gt,
            BinOp::Ge => HirBinOp::Ge,
            _ => return Err(format!("unsupported SIMD vector binary operator `{op:?}`")),
        };
        let lhs_op = if let Some(lk) = ld.simd_lane_kind(self.compiler.is_aarch64) {
            let vty = crate::simd::intern_hir_type(lk, &mut self.compiler.types);
            self.coerce_hir_op(lhs_val.op, vty)
        } else {
            lhs_val.op
        };
        let rhs_op = if let Some(rk) = rd.simd_lane_kind(self.compiler.is_aarch64) {
            let vty = crate::simd::intern_hir_type(rk, &mut self.compiler.types);
            self.coerce_hir_op(rhs_val.op, vty)
        } else {
            rhs_val.op
        };
        let (simd_kind, simd_ty) = crate::simd::lower_vector_binary_op(
            hir_op,
            lhs_op,
            rhs_op,
            &mut self.ops,
            &mut self.compiler.types,
            |ops, _types, op_id, target_ty| {
                let cur = ops[op_id.0 as usize].ty;
                if cur == target_ty || target_ty == HirTypeTable::VOID {
                    op_id
                } else {
                    let id = HirOpId(ops.len() as u32);
                    ops.push(crate::hir::HirOp {
                        kind: HirOpKind::Cast {
                            arg: op_id,
                            target_ty,
                        },
                        ty: target_ty,
                    });
                    id
                }
            },
        )?;
        let raw_op = self.push_op(simd_kind, simd_ty);
        let res_hir = res_cxx.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let final_op = self.coerce_hir_op(raw_op, res_hir);
        Ok(LoweredVal {
            op: final_op,
            cxx_ty: res_cxx,
            is_lval: false,
            lval: None,
        })
    }
}

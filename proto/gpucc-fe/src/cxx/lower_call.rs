//! HIR Call, Virtual Vtable Dispatch, CUDA `<<<...>>>` Launch & Lambda Closure Lowerer.

use crate::cuda_abi::{resolve_builtin_cudart_host_func, resolve_cuda_device_intrinsic};
use crate::hir::{
    HirBinOp, HirExternFunc, HirFnSig, HirLValue, HirOpId, HirOpKind, HirScopeId, HirStmt,
    HirStmtId, HirType, HirTypeTable, HirUnaryOp, TypeId,
};
use crate::itanium_mangle::{AbiLinkage, BuiltinType, OperatorKind};
use gpucc_algebra::ComputeBackend;
use gpucc_ir::mir::{BitIntrinsicKind, ExecSpace, SymLinkage};
use rustc_hash::{FxHashMap, FxHashSet};

use super::ast::*;
use super::cursor::join_ns_name;
use super::lower_stmt::{FuncLowerer, LoweredVal};
use super::types::*;

impl<'a, B: ComputeBackend + Clone> FuncLowerer<'a, B> {
    /// Lower single-source C++17 CUDA kernel launch `callee<<<grid, block[, smem[, stream]]>>>(args...)`
    /// (including templated kernels `my_kernel<T, BLOCK><<<grid, block>>>(args...)`!).
    pub(super) fn lower_cuda_launch_expr(
        &mut self,
        callee_e: &CxxExpr,
        config_exprs: &[CxxExpr],
        raw_args: &[CxxCallArg],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let CxxExpr::Name(qn) = callee_e else {
            return Err("CUDA `<<<...>>>` launch callee must name a `__global__` kernel".to_string());
        };
        if config_exprs.len() < 2 || config_exprs.len() > 4 {
            return Err(format!(
                "CUDA `<<<...>>>` launch expects 2 to 4 config arguments, got {}",
                config_exprs.len()
            ));
        }

        self.compiler.has_cuda_launches = true;
        self.ensure_cuda_push_call_config_extern();

        // 1. Evaluate kernel arguments first so template argument deduction works identically to normal calls!
        let exp_args = self.compiler.expand_call_args(raw_args, &self.subst_env)?;
        let mut lowered_args = Vec::with_capacity(exp_args.len());
        let mut arg_tys = Vec::with_capacity(exp_args.len());
        let mut arg_lvals = Vec::with_capacity(exp_args.len());
        for ae in &exp_args {
            let lv = self.lower_expr(ae, scope, out)?;
            arg_tys.push(lv.cxx_ty.clone());
            arg_lvals.push(lv.is_lval);
            lowered_args.push(lv);
        }

        let kernel_fid = self.compiler.resolve_free_or_static_call(
            qn,
            &arg_tys,
            &arg_lvals,
            &self.ns_path,
            self.enclosing_class,
            &self.subst_env,
        )?;
        if self.compiler.func_instances[kernel_fid.0 as usize].exec_space != ExecSpace::GlobalKernel
        {
            return Err(format!(
                "function `{}` launched with `<<<...>>>` is not a `__global__` kernel",
                self.compiler.func_instances[kernel_fid.0 as usize].mangled_name
            ));
        }

        // 2. Pack `grid` and `block` (`dim3` or scalar `N -> dim3(N, 1, 1)`) into `(reg_lo, reg_hi)` 64b GPR pairs!
        let grid_val = self.lower_expr(&config_exprs[0], scope, out)?;
        let (grid_lo, grid_hi) = self.pack_dim3_or_scalar_to_u64_pair(&grid_val)?;

        let block_val = self.lower_expr(&config_exprs[1], scope, out)?;
        let (block_lo, block_hi) = self.pack_dim3_or_scalar_to_u64_pair(&block_val)?;

        let smem_op = if let Some(smem_e) = config_exprs.get(2) {
            let sv = self.lower_expr(smem_e, scope, out)?;
            self.coerce_cxx_scalar(&sv, &CxxType::Builtin(BuiltinType::ULong))
        } else {
            self.push_op(HirOpKind::ConstInt(0), HirTypeTable::U64)
        };

        let void_ptr_ty = self.compiler.types.intern_ptr(HirTypeTable::VOID);
        let stream_op = if let Some(st_e) = config_exprs.get(3) {
            let stv = self.lower_expr(st_e, scope, out)?;
            self.coerce_hir_op(stv.op, void_ptr_ty)
        } else {
            self.push_op(HirOpKind::ConstInt(0), void_ptr_ty)
        };

        // 3. Emit `if (__cudaPushCallConfiguration(g_lo, g_hi, b_lo, b_hi, smem, stream) == 0) { kernel_stub(args...); }`
        let push_start = self.call_args.len() as u32;
        self.call_args
            .extend_from_slice(&[grid_lo, grid_hi, block_lo, block_hi, smem_op, stream_op]);
        let push_call = self.push_op(
            HirOpKind::Call {
                callee: "__cudaPushCallConfiguration".to_string(),
                args_start: push_start,
                args_len: 6,
            },
            HirTypeTable::I32,
        );
        let zero_i32 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32);
        let cond_eq = self.push_op(
            HirOpKind::Binary {
                op: HirBinOp::Eq,
                lhs: push_call,
                rhs: zero_i32,
            },
            HirTypeTable::I32,
        );

        let then_scope = self.push_scope(Some(scope));
        let mut then_stmts = Vec::new();
        let _ = self.emit_call_to_func_instance(
            kernel_fid,
            None,
            &lowered_args,
            then_scope,
            &mut then_stmts,
        )?;
        self.emit_scope_exit_raii(then_scope, &mut then_stmts);
        let then_slice = self.pack_slice(&then_stmts);
        out.push(self.push_stmt(
            HirStmt::If {
                cond: cond_eq,
                then_slice,
                else_slice: (0, 0),
            },
            scope,
        ));

        Ok(LoweredVal {
            op: zero_i32,
            cxx_ty: CxxType::void(),
            is_lval: false,
            lval: None,
        })
    }

    fn ensure_cuda_push_call_config_extern(&mut self) {
        let name = "__cudaPushCallConfiguration".to_string();
        if self.compiler.seen_externs.insert(name.clone()) {
            let void_ptr = self.compiler.types.intern_ptr(HirTypeTable::VOID);
            self.compiler.extern_funcs.push(HirExternFunc {
                name,
                exec_space: ExecSpace::Host,
                ret_ty: HirTypeTable::I32,
                param_tys: vec![
                    HirTypeTable::U64,
                    HirTypeTable::U64,
                    HirTypeTable::U64,
                    HirTypeTable::U64,
                    HirTypeTable::U64,
                    void_ptr,
                ],
                variadic: false,
            });
        }
    }

    fn pack_dim3_or_scalar_to_u64_pair(
        &mut self,
        val: &LoweredVal,
    ) -> Result<(HirOpId, HirOpId), String> {
        let mask32 = self.push_op(HirOpKind::ConstInt(0xFFFF_FFFF), HirTypeTable::U64);
        let shift32 = self.push_op(HirOpKind::ConstInt(32), HirTypeTable::U64);

        if let CxxType::Class(cid) = val.cxx_ty.decay() {
            let cls = &self.compiler.classes[cid.0 as usize];
            if cls.fields.len() == 3 {
                let sid = cls.struct_id;
                let first_own = cls.first_own_hir_field_idx;
                let base_ptr = self.struct_addr_op(val)?;
                let fx = self.push_op(
                    HirOpKind::Field {
                        base: base_ptr,
                        struct_id: sid,
                        field_idx: first_own,
                        is_arrow: true,
                    },
                    HirTypeTable::U32,
                );
                let fy = self.push_op(
                    HirOpKind::Field {
                        base: base_ptr,
                        struct_id: sid,
                        field_idx: first_own + 1,
                        is_arrow: true,
                    },
                    HirTypeTable::U32,
                );
                let fz = self.push_op(
                    HirOpKind::Field {
                        base: base_ptr,
                        struct_id: sid,
                        field_idx: first_own + 2,
                        is_arrow: true,
                    },
                    HirTypeTable::U32,
                );
                let x64 = self.coerce_hir_op(fx, HirTypeTable::U64);
                let y64 = self.coerce_hir_op(fy, HirTypeTable::U64);
                let z64 = self.coerce_hir_op(fz, HirTypeTable::U64);
                let x_low = self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::BitAnd,
                        lhs: x64,
                        rhs: mask32,
                    },
                    HirTypeTable::U64,
                );
                let y_hi = self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::Shl,
                        lhs: y64,
                        rhs: shift32,
                    },
                    HirTypeTable::U64,
                );
                let lo = self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::BitOr,
                        lhs: x_low,
                        rhs: y_hi,
                    },
                    HirTypeTable::U64,
                );
                let hi = self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::BitAnd,
                        lhs: z64,
                        rhs: mask32,
                    },
                    HirTypeTable::U64,
                );
                return Ok((lo, hi));
            }
        }

        let n64 = self.coerce_cxx_scalar(val, &CxxType::Builtin(BuiltinType::ULong));
        let n_low = self.push_op(
            HirOpKind::Binary {
                op: HirBinOp::BitAnd,
                lhs: n64,
                rhs: mask32,
            },
            HirTypeTable::U64,
        );
        let y_one = self.push_op(HirOpKind::ConstInt(1i64 << 32), HirTypeTable::U64);
        let lo = self.push_op(
            HirOpKind::Binary {
                op: HirBinOp::BitOr,
                lhs: n_low,
                rhs: y_one,
            },
            HirTypeTable::U64,
        );
        let hi = self.push_op(HirOpKind::ConstInt(1), HirTypeTable::U64);
        Ok((lo, hi))
    }

    pub(super) fn lower_call_expr(
        &mut self,
        callee_e: &CxxExpr,
        raw_args: &[CxxCallArg],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        // Functional type construction `T(args...)` / `dim3(x, y, z)` / `Enum(x)` / `int(x)`!
        if let CxxExpr::Name(qn) = callee_e {
            let names_object = qn.as_single_ident().is_some_and(|single| {
                self.lookup_local(single, scope).is_some()
                    || (self.this_sym.is_some()
                        && self
                            .enclosing_class
                            .is_some_and(|cid| self.compiler.find_field_in_hierarchy(cid, single).is_some()))
            });
            let names_method = !qn.global_root
                && qn.segments.len() == 1
                && self
                    .enclosing_class
                    .is_some_and(|cid| self.class_hierarchy_has_method_named(cid, &qn.segments[0].0));
            let is_known_type = !names_object
                && !names_method
                && (self
                    .compiler
                    .resolve_class_group_fq(&self.ns_path, qn, qn.segments.len())
                    .is_some()
                    || self
                        .resolve_local_or_global_type(&CxxTypeExpr::Named(qn.clone()), scope)
                        .is_ok());
            if is_known_type {
                return self.lower_expr_inner(
                    &CxxExpr::Construct {
                        ty: CxxTypeExpr::Named(qn.clone()),
                        args: raw_args.to_vec(),
                        is_brace: false,
                    },
                    scope,
                    out,
                );
            }
        }

        let mut exp_args = self.compiler.expand_call_args(raw_args, &self.subst_env)?;
        if let CxxExpr::Name(qn) = callee_e
            && qn.as_single_ident() == Some("__builtin_constant_p")
        {
            let [arg] = exp_args.as_slice() else {
                return Err("`__builtin_constant_p` expects one argument".into());
            };
            // The operand is unevaluated. Never execute its side effects.
            let known = self.eval_constexpr_in_scope(arg, scope).is_ok();
            let op = self.push_op(HirOpKind::ConstInt(i64::from(known)), HirTypeTable::I32);
            return Ok(LoweredVal { op, cxx_ty: CxxType::i32_ty(), is_lval: false, lval: None });
        }
        if let CxxExpr::Name(qn) = callee_e
            && qn.as_single_ident() == Some("__builtin_assume")
        {
            let names_local = self.lookup_local("__builtin_assume", scope).is_some();
            if !names_local {
                if exp_args.len() != 1 {
                    return Err("`__builtin_assume` expects 1 argument".to_string());
                }
                let local_tys = self.collect_local_var_types(scope);
                let (arg_ty, _, _) = self.compiler.infer_expr_unevaluated_ext(
                    &exp_args[0],
                    &local_tys,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                )?;
                if arg_ty.is_void() {
                    return Err(
                        "`__builtin_assume` argument must be contextually convertible to `bool`"
                            .to_string(),
                    );
                }
                let op = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::VOID);
                return Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::void(),
                    is_lval: false,
                    lval: None,
                });
            }
        }
        // A braced argument initializes its parameter: when the overload set pins that
        // parameter's type, build the argument as `ParamType{elems...}` (converting each
        // element, and handling `{}`), instead of guessing a type from the first element.
        if let CxxExpr::Name(qn) = callee_e {
            let n_args = exp_args.len();
            for i in 0..n_args {
                let CxxExpr::InitList(elems) = &exp_args[i] else {
                    continue;
                };
                let names_local = qn
                    .as_single_ident()
                    .is_some_and(|s| self.lookup_local(s, scope).is_some());
                if names_local {
                    break;
                }
                let ns = self.ns_path.clone();
                if let Some(pty) =
                    self.compiler.unique_param_type_for_braced_arg(qn, i, n_args, &ns)
                {
                    let args: Vec<CxxCallArg> =
                        elems.iter().cloned().map(CxxCallArg::Single).collect();
                    exp_args[i] = CxxExpr::Construct {
                        ty: self.compiler.cxx_type_to_expr(&pty),
                        args,
                        is_brace: true,
                    };
                }
            }
        }
        let mut lowered_args = Vec::with_capacity(exp_args.len());
        let mut arg_tys = Vec::with_capacity(exp_args.len());
        let mut arg_lvals = Vec::with_capacity(exp_args.len());
        for ae in &exp_args {
            let lv = self.lower_expr(ae, scope, out)?;
            arg_tys.push(lv.cxx_ty.clone());
            arg_lvals.push(lv.is_lval);
            lowered_args.push(lv);
        }

        // 1. Explicit member method call `obj.method(args...)` / `ptr->method<T>(args...)` / `ptr->Base::method(...)`
        //    OR pseudo-destructor / explicit destructor call `obj.~T()` / `ptr->~T()`!
        if let CxxExpr::Member {
            base,
            qualifier,
            field,
            is_arrow,
            template_args,
            conversion_type,
        } = callee_e
        {
            if field.starts_with('~') {
                let base_val = self.lower_expr(base, scope, out)?;
                let (obj_ty, obj_ptr) = if *is_arrow {
                    let CxxType::Ptr(inner) = base_val.cxx_ty.non_ref().unqualified() else {
                        return Err("`->~T()` base is not a pointer".to_string());
                    };
                    ((**inner).clone(), Some(base_val.op))
                } else {
                    let ptr = self.struct_addr_op(&base_val).ok();
                    (base_val.cxx_ty.non_ref().clone(), ptr)
                };
                if let CxxType::Class(cid) = *obj_ty.unqualified()
                    && let Some(dtor_sym) =
                        self.compiler.classes[cid.0 as usize].dtor_mangled_d1.clone()
                    && let Some(this_p) = obj_ptr
                {
                    let astart = self.call_args.len() as u32;
                    self.call_args.push(this_p);
                    let cop = self.push_op(
                        HirOpKind::Call {
                            callee: dtor_sym,
                            args_start: astart,
                            args_len: 1,
                        },
                        HirTypeTable::VOID,
                    );
                    out.push(self.push_stmt(HirStmt::Expr(cop), scope));
                }
                let z = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32);
                return Ok(LoweredVal {
                    op: z,
                    cxx_ty: CxxType::void(),
                    is_lval: false,
                    lval: None,
                });
            }
            let base_val = self.lower_expr(base, scope, out)?;
            let (cid, base_ptr, allows_nc) = if *is_arrow {
                let base_val = self.lower_arrow_receiver(base_val, scope, out)?;
                let CxxType::Ptr(inner) = base_val.cxx_ty.non_ref().unqualified() else {
                    return Err("`->` method call base is not a pointer".to_string());
                };
                let nc = !inner.is_const_qualified();
                let CxxType::Class(cid) = *inner.unqualified() else {
                    return Err("`->` target is not a struct/class".to_string());
                };
                (cid, base_val.op, nc)
            } else {
                let nc = !base_val.cxx_ty.non_ref().is_const_qualified();
                let CxxType::Class(cid) = *base_val.cxx_ty.non_ref().unqualified() else {
                    return Err(format!("`.` method call base for `{field}` is not a struct/class"));
                };
                let ptr = self.struct_addr_op(&base_val)?;
                (cid, ptr, nc)
            };

            let lookup_cid = self.compiler.resolve_member_qualifier(
                cid,
                qualifier.as_ref(),
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
            )?;

            // A named member may itself be a callable object. Use the
            // already-evaluated receiver; don't repeat any side effects.
            if template_args.is_none()
                && let Some((owner, index, ty)) = self.compiler.find_field_in_hierarchy(lookup_cid, field)
                && let CxxType::Class(callable) = ty.decay()
            {
                let obj = self.base_subobject_ptr(base_ptr, cid, owner);
                let member = self.access_struct_field(obj, index, ty, true)?;
                let fid = self.compiler.resolve_method_call_with_lvals(
                    callable, "operator()", None, &arg_tys, &arg_lvals,
                    allows_nc && !member.cxx_ty.non_ref().is_const_qualified(),
                    &self.ns_path, self.enclosing_class, &self.subst_env,
                )?;
                let ptr = self.struct_addr_op(&member)?;
                let target = self.compiler.func_instances[fid.0 as usize].enclosing_class.unwrap_or(callable);
                let ptr = self.base_subobject_ptr(ptr, callable, target);
                return self.emit_call_to_func_instance(fid, Some(ptr), &lowered_args, scope, out);
            }
            let fid = if let Some(target) = conversion_type {
                let (owner, mid, args, _, _) = self.compiler.select_named_conversion(
                    lookup_cid,
                    target,
                    allows_nc,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                )?;
                self.compiler
                    .get_or_queue_func_instance(mid, Some(owner), &args)?
            } else {
                self.compiler.resolve_method_call_with_lvals(
                    lookup_cid,
                    field,
                    template_args.as_deref(),
                    &arg_tys,
                    &arg_lvals,
                    allows_nc,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                )?
            };
            let fi = self.compiler.func_instances[fid.0 as usize].clone();
            let this_ptr = if fi.has_this {
                let owner_cid = fi.enclosing_class.unwrap_or(lookup_cid);
                Some(self.base_subobject_ptr(base_ptr, cid, owner_cid))
            } else {
                None
            };

            // Indirect virtual dispatch via `_ZTV` vtable when `fi` is virtual and unqualified!
            let virtual_callee = if qualifier.is_none()
                && fi.has_this
                && self.func_exec_space == ExecSpace::Host
                && let Some(vslot) = fi.vtable_slot_idx
            {
                Some(self.load_vtable_fn_ptr(fid, this_ptr.unwrap(), vslot))
            } else {
                None
            };

            return self.emit_call_to_func_instance_with_target(
                fid,
                this_ptr,
                &lowered_args,
                virtual_callee,
                scope,
                out,
            );
        }

        // 1b. Pointer-to-member-function call `(obj.*pmf)(args...)` / `(ptr->*pmf)(args...)`!
        if let CxxExpr::MemberPtrAccess {
            base,
            member_ptr,
            is_arrow,
        } = callee_e
        {
            return self.lower_pmf_call_expr(
                base,
                member_ptr,
                *is_arrow,
                &lowered_args,
                scope,
                out,
            );
        }

        // 2. Identifier / Qualified name call!
        if let CxxExpr::Name(qn) = callee_e {
            if let Some(single) = qn.as_single_ident() {
                // (a) Local functor / lambda variable `fn(...)`!
                if self.lookup_local(single, scope).is_some()
                    || (self.enclosing_class.is_some()
                        && self.this_sym.is_some()
                        && self
                            .compiler
                            .find_field_in_hierarchy(self.enclosing_class.unwrap(), single)
                            .is_some())
                {
                    let obj_val = self.lower_name_expr(qn, scope)?;
                    // A local / member function pointer (or reference to function) hides any
                    // namespace-scope function of the same name: `int (*f)(int); f(1);`
                    if let CxxType::Ptr(inner) = obj_val.cxx_ty.decay()
                        && let CxxType::Function(ft) = inner.unqualified()
                    {
                        return self.emit_indirect_cxx_fn_type_call(
                            obj_val.op,
                            ft.clone(),
                            None,
                            &lowered_args,
                            scope,
                            out,
                        );
                    }
                    if let CxxType::Class(cid) = *obj_val.cxx_ty.non_ref().unqualified() {
                        let allows_nc = !obj_val.cxx_ty.non_ref().is_const_qualified();
                        let fid = self.compiler.resolve_method_call_with_lvals(
                            cid,
                            "operator()",
                            None,
                            &arg_tys,
                            &arg_lvals,
                            allows_nc,
                            &self.ns_path,
                            self.enclosing_class,
                            &self.subst_env,
                        )?;
                        let rptr = self.struct_addr_op(&obj_val)?;
                        let owner = self.compiler.func_instances[fid.0 as usize]
                            .enclosing_class
                            .unwrap_or(cid);
                        let this_ptr = self.base_subobject_ptr(rptr, cid, owner);
                        return self.emit_call_to_func_instance(
                            fid,
                            Some(this_ptr),
                            &lowered_args,
                            scope,
                            out,
                        );
                    }
                }
            }

            // (b) Compiler builtins (`__builtin_*`, `__gpucc_v128_*`, `std::addressof`)!
            if let Some(bval) =
                self.try_lower_cxx_compiler_builtin(qn, &exp_args, &lowered_args, scope, out)?
            {
                return Ok(bval);
            }

            // (c) Implicit `this->method(...)` or `Base::method(...)` inside class method!
            if let Some(cid) = self.enclosing_class {
                if !qn.global_root && qn.segments.len() == 1 {
                    let (mname, mtargs) = &qn.segments[0];
                    if self.class_hierarchy_has_method_named(cid, mname) {
                        let allows_nc =
                            !self.compiler.func_instances[self.inst_id.0 as usize].is_const_method;
                        if let Ok(fid) = self.compiler.resolve_method_call_with_lvals(
                            cid,
                            mname,
                            mtargs.as_deref(),
                            &arg_tys,
                            &arg_lvals,
                            allows_nc,
                            &self.ns_path,
                            self.enclosing_class,
                            &self.subst_env,
                        ) {
                            let fi = self.compiler.func_instances[fid.0 as usize].clone();
                            let this_ptr = if fi.has_this {
                                let tsym = self.this_sym.ok_or_else(|| {
                                    format!("cannot call non-static method `{mname}` without `this`")
                                })?;
                                let raw_this = self.push_op(
                                    HirOpKind::Var(tsym),
                                    self.symbols[tsym.0 as usize].ty,
                                );
                                let owner = fi.enclosing_class.unwrap_or(cid);
                                Some(self.base_subobject_ptr(raw_this, cid, owner))
                            } else {
                                None
                            };
                            let virtual_callee = if fi.has_this
                                && self.func_exec_space == ExecSpace::Host
                                && let Some(vslot) = fi.vtable_slot_idx
                            {
                                Some(self.load_vtable_fn_ptr(fid, this_ptr.unwrap(), vslot))
                            } else {
                                None
                            };
                            return self.emit_call_to_func_instance_with_target(
                                fid,
                                this_ptr,
                                &lowered_args,
                                virtual_callee,
                                scope,
                                out,
                            );
                        }
                    }
                } else if qn.segments.len() >= 2 && self.this_sym.is_some() {
                    // Qualified `Base::method(...)` inside derived non-static method!
                    let prefix_len = qn.segments.len() - 1;
                    let prefix_te = CxxTypeExpr::Named(CxxQualName {
                        global_root: qn.global_root,
                        segments: qn.segments[..prefix_len].to_vec(),
                    });
                    if let Ok(CxxType::Class(qcid)) = self
                        .resolve_local_or_global_type(&prefix_te, scope)
                        .map(|t| t.unqualified().clone())
                        && self.compiler.is_same_or_base_of(qcid, cid)
                    {
                        let (mname, mtargs) = &qn.segments[prefix_len];
                        let allows_nc =
                            !self.compiler.func_instances[self.inst_id.0 as usize].is_const_method;
                        if let Ok(fid) = self.compiler.resolve_method_call_with_lvals(
                            qcid,
                            mname,
                            mtargs.as_deref(),
                            &arg_tys,
                            &arg_lvals,
                            allows_nc,
                            &self.ns_path,
                            self.enclosing_class,
                            &self.subst_env,
                        ) {
                            let fi = self.compiler.func_instances[fid.0 as usize].clone();
                            let this_ptr = if fi.has_this {
                                let tsym = self.this_sym.unwrap();
                                let raw_this = self.push_op(
                                    HirOpKind::Var(tsym),
                                    self.symbols[tsym.0 as usize].ty,
                                );
                                let owner = fi.enclosing_class.unwrap_or(qcid);
                                Some(self.base_subobject_ptr(raw_this, cid, owner))
                            } else {
                                None
                            };
                            return self.emit_call_to_func_instance(
                                fid,
                                this_ptr,
                                &lowered_args,
                                scope,
                                out,
                            );
                        }
                    }
                }
            }

            // (d) CUDA device intrinsics (`__syncthreads()`, `__shfl_*`, `atomicAdd`, `fmaf`, ...)
            //     and host `libcudart.so` builtins (`cudaMalloc`, `cudaMemcpy`, `cudaMemcpyToSymbol`, ...)
            if qn.segments.len() == 1 && qn.segments[0].1.is_none() {
                let fn_name = qn.segments[0].0.as_str();
                if matches!(
                    self.func_exec_space,
                    ExecSpace::GlobalKernel | ExecSpace::Device | ExecSpace::HostDevice
                ) && let Some(dval) =
                    self.try_lower_cuda_device_intrinsic_call(fn_name, &lowered_args, scope, out)?
                {
                    return Ok(dval);
                }
            }

            // (e) Free / namespaced / static function or function template call!
            match self.compiler.resolve_free_or_static_call(
                qn,
                &arg_tys,
                &arg_lvals,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
            ) {
                Ok(fid) => {
                    return self.emit_call_to_func_instance(fid, None, &lowered_args, scope, out);
                }
                Err(user_err) => {
                    if qn.segments.len() == 1 && qn.segments[0].1.is_none() {
                        if let Some(cval) = self.try_lower_builtin_cudart_host_call(
                            &qn.segments[0].0,
                            &lowered_args,
                            scope,
                            out,
                        )? {
                            return Ok(cval);
                        }
                        if let Some(aval) =
                            self.try_lower_implicit_global_alloc_call(&qn.segments[0].0, &lowered_args)?
                        {
                            return Ok(aval);
                        }
                    }
                    return Err(user_err);
                }
            }
        }

        // 3. Arbitrary functor expression `expr(args...)` OR function pointer / reference `fn_ptr(args...)`!
        let obj_val = self.lower_expr(callee_e, scope, out)?;
        if let CxxType::Ptr(inner) = obj_val.cxx_ty.decay()
            && let CxxType::Function(ft) = inner.unqualified()
        {
            return self.emit_indirect_cxx_fn_type_call(
                obj_val.op,
                ft.clone(),
                None,
                &lowered_args,
                scope,
                out,
            );
        }
        if let CxxType::Class(cid) = *obj_val.cxx_ty.non_ref().unqualified() {
            let allows_nc = !obj_val.cxx_ty.non_ref().is_const_qualified();
            let fid = self.compiler.resolve_method_call_with_lvals(
                cid,
                "operator()",
                None,
                &arg_tys,
                &arg_lvals,
                allows_nc,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
            )?;
            let rptr = self.struct_addr_op(&obj_val)?;
            let owner = self.compiler.func_instances[fid.0 as usize]
                .enclosing_class
                .unwrap_or(cid);
            let this_ptr = self.base_subobject_ptr(rptr, cid, owner);
            return self.emit_call_to_func_instance(
                fid,
                Some(this_ptr),
                &lowered_args,
                scope,
                out,
            );
        }

        Err("callee is not a function or callable object with `operator()`".to_string())
    }

    fn class_hierarchy_has_method_named(&self, cid: ClassId, name: &str) -> bool {
        for c in self.compiler.class_lookup_order(cid) {
            if self.compiler.classes[c.0 as usize]
                .method_ast_ids
                .iter()
                .any(|&mid| self.compiler.func_asts[mid].name == name)
            {
                return true;
            }
        }
        false
    }

    pub(super) fn load_vtable_fn_ptr(
        &mut self,
        fid: FuncInstanceId,
        this_ptr: HirOpId,
        vslot: u16,
    ) -> HirOpId {
        let (hir_ret, hir_params) = self.compiler.build_hir_signature_types(fid);
        let fn_ptr_ty = self.compiler.types.intern_fn_ptr(HirFnSig {
            ret: hir_ret,
            params: hir_params,
            variadic: false,
        });
        let vtable_ptr_ty = self.compiler.types.intern_ptr(fn_ptr_ty);
        let vptr_slot_ptr_ty = self.compiler.types.intern_ptr(vtable_ptr_ty);
        let cast_this = self.coerce_hir_op(this_ptr, vptr_slot_ptr_ty);
        let vptr_op = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::Deref,
                arg: cast_this,
            },
            vtable_ptr_ty,
        );
        let slot_idx_op = self.push_op(HirOpKind::ConstInt(i64::from(vslot)), HirTypeTable::I64);
        self.push_op(
            HirOpKind::Index {
                base: vptr_op,
                index: slot_idx_op,
            },
            fn_ptr_ty,
        )
    }

    /// Keep scalar calls and atomics sequenced even when discarded, and
    /// avoid emitting them twice when a result has multiple consumers.
    fn materialize_builtin(
        &mut self, op: HirOpId, ty: TypeId, scope: HirScopeId, out: &mut Vec<HirStmtId>,
    ) -> HirOpId {
        let name = self.fresh_tmp_name("builtin_result");
        let sym = self.declare_raw_sym(name, ty, scope, false);
        out.push(self.push_stmt(HirStmt::VarDecl { sym, init: Some(op) }, scope));
        self.push_op(HirOpKind::Var(sym), ty)
    }

    fn try_lower_cxx_compiler_builtin(
        &mut self,
        qn: &CxxQualName,
        raw_arg_exprs: &[CxxExpr],
        args: &[LoweredVal],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<Option<LoweredVal>, String> {
        let is_std_addressof = qn.segments.len() == 2
            && qn.segments[0].0 == "std"
            && matches!(qn.segments[1].0.as_str(), "addressof" | "__addressof");
        let bname = if is_std_addressof {
            "__builtin_addressof"
        } else if qn.segments.len() == 1 && qn.segments[0].1.is_none() {
            qn.segments[0].0.as_str()
        } else {
            return Ok(None);
        };

        // 128-bit SIMD & NEON / SSE compiler intrinsics (`__builtin_shufflevector`, `__gpucc_v128_*`,
        // plus fallback NEON `vreinterpret*`, `vget_lane_*`, `vsli_n_*`, `vsriq_n_*`, `vcgtzq_*`, `vtstq_*`).
        let allow_simd_builtin = bname.starts_with("__builtin_")
            || bname.starts_with("__gpucc_v128_")
            || !self.compiler.func_by_short_name.contains_key(bname);
        if allow_simd_builtin {
            let arg_tys: Vec<CxxType> = args.iter().map(|a| a.cxx_ty.non_ref().clone()).collect();
            if let Some(ret_cxx_ty) = self.compiler.infer_simd_builtin_return_type(bname, &arg_tys)? {
                let mut arg_ops: Vec<HirOpId> = Vec::with_capacity(args.len());
                for (i, av) in args.iter().enumerate() {
                    if let Some(lk) = av.cxx_ty.decay().simd_lane_kind(self.compiler.is_aarch64) {
                        let vty = crate::simd::intern_hir_type(lk, &mut self.compiler.types);
                        arg_ops.push(self.coerce_hir_op(av.op, vty));
                    } else if av
                        .cxx_ty
                        .const_int_kind_for_target(&self.compiler.enums, self.compiler.is_aarch64)
                        .is_some()
                        && crate::simd::eval_const_hir_int(&self.ops, av.op).is_none()
                        && let Some(raw_e) = raw_arg_exprs.get(i)
                        && let Ok(cv) = self.eval_constexpr_in_scope(raw_e, scope)
                        && let Ok(iv) = cv.as_i64()
                    {
                        let hty = self.ops[av.op.0 as usize].ty;
                        arg_ops.push(self.push_op(HirOpKind::ConstInt(iv), hty));
                    } else {
                        arg_ops.push(av.op);
                    }
                }
                if let Some(simd_op) = crate::simd::try_lower_simd_builtin_call(
                    bname,
                    &arg_ops,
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
                )? {
                    let final_op = if ret_cxx_ty.is_void() {
                        out.push(self.push_stmt(HirStmt::Expr(simd_op), scope));
                        self.push_op(HirOpKind::ConstInt(0), HirTypeTable::VOID)
                    } else {
                        let ret_hir = ret_cxx_ty.to_hir_type(
                            &mut self.compiler.types,
                            &self.compiler.classes,
                            &self.compiler.enums,
                        );
                        self.coerce_hir_op(simd_op, ret_hir)
                    };
                    return Ok(Some(LoweredVal {
                        op: final_op,
                        cxx_ty: ret_cxx_ty,
                        is_lval: false,
                        lval: None,
                    }));
                }
            }
        }

        match bname {
            "fileno" if args.len() == 1 && self.compiler.alias_asts.contains_key("FILE")
                && !self.compiler.func_by_short_name.contains_key(bname) => {
                let ty = self.compiler.resolve_type_expr(
                    &CxxTypeExpr::Named(CxxQualName::simple("FILE")), &[], None,
                    &TemplateSubstEnv::default(),
                )?;
                if !matches!(args[0].cxx_ty.decay(), CxxType::Ptr(ref p) if p.unqualified() == &ty) {
                    return Err("fileno expects a FILE pointer".into());
                }
                let pty = self.ops[args[0].op.0 as usize].ty;
                let op = self.emit_runtime_call("fileno", HirTypeTable::I32, &[pty], &[args[0].op]);
                Ok(Some(LoweredVal { op, cxx_ty: CxxType::i32_ty(), is_lval: false, lval: None }))
            }
            "__atomic_thread_fence" if args.len() == 1 => {
                let op = self.push_op(HirOpKind::Fence, HirTypeTable::VOID);
                out.push(self.push_stmt(HirStmt::Expr(op), scope));
                Ok(Some(LoweredVal { op, cxx_ty: CxxType::void(), is_lval: false, lval: None }))
            }
            "__atomic_load_n" | "__atomic_fetch_add" | "__atomic_fetch_sub" | "__atomic_store_n"
            | "__atomic_compare_exchange_n" | "__atomic_exchange_n" => {
                let count = match bname {
                    "__atomic_load_n" => 2,
                    "__atomic_compare_exchange_n" => 6,
                    _ => 3,
                };
                if args.len() != count {
                    return Err(format!("`{bname}` expects {count} arguments"));
                }
                let CxxType::Ptr(pointee) = args[0].cxx_ty.decay() else {
                    return Err(format!("`{bname}` expects a pointer"));
                };
                let ty = pointee.unqualified().clone();
                let hir = ty.to_hir_type(&mut self.compiler.types, &self.compiler.classes, &self.compiler.enums);
                let ptr = args[0].op;
                if !matches!(self.compiler.types.get(hir), HirType::I8 | HirType::U8 | HirType::Bool
                    | HirType::I16 | HirType::U16 | HirType::I32 | HirType::U32 | HirType::I64
                    | HirType::U64 | HirType::Ptr(_))
                {
                    return Err(format!("`{bname}` requires an integer or pointer object"));
                }
                if bname == "__atomic_compare_exchange_n" {
                    // Strong CAS is permitted for the weak form. As in the
                    // C frontend, write back the observed value only on failure.
                    if !matches!(args[1].cxx_ty.decay(), CxxType::Ptr(t) if t.unqualified() == &ty) {
                        return Err("expected pointer to expected value in compare-exchange".into());
                    }
                    let address = args[1].op;
                    let load = self.push_op(HirOpKind::Unary { op: HirUnaryOp::Deref, arg: address }, hir);
                    let expected = self.materialize_builtin(load, hir, scope, out);
                    let desired = self.coerce_cxx_scalar(&args[2], &ty);
                    let cas = self.push_op(HirOpKind::AtomicCas { ptr, expected, desired }, hir);
                    let old = self.materialize_builtin(cas, hir, scope, out);
                    let cond = self.push_op(HirOpKind::Binary {
                        op: HirBinOp::Eq, lhs: old, rhs: expected,
                    }, HirTypeTable::I32);
                    let write = self.push_stmt(HirStmt::Assign {
                        target: HirLValue::Deref(address), value: old,
                    }, scope);
                    let else_slice = self.pack_slice(&[write]);
                    out.push(self.push_stmt(HirStmt::If { cond, then_slice: (0, 0), else_slice }, scope));
                    let op = self.coerce_hir_op(cond, HirTypeTable::I8);
                    return Ok(Some(LoweredVal { op, cxx_ty: CxxType::bool_ty(), is_lval: false, lval: None }));
                }
                let kind = if bname == "__atomic_load_n" {
                    HirOpKind::AtomicLoad { ptr }
                } else {
                    let val = self.coerce_cxx_scalar(&args[1], &ty);
                    match bname {
                        "__atomic_store_n" => {
                            let op = self.push_op(HirOpKind::AtomicStore { ptr, val }, HirTypeTable::VOID);
                            out.push(self.push_stmt(HirStmt::Expr(op), scope));
                            return Ok(Some(LoweredVal { op, cxx_ty: CxxType::void(), is_lval: false, lval: None }));
                        }
                        "__atomic_exchange_n" => HirOpKind::AtomicXchg { ptr, val },
                        "__atomic_fetch_sub" => HirOpKind::AtomicRmw { rmw_op: gpucc_ir::mir::ATOMIC_RMW_SUB, ptr, val },
                        _ => HirOpKind::AtomicFetchAdd { ptr, val },
                    }
                };
                let call = self.push_op(kind, hir);
                let op = self.materialize_builtin(call, hir, scope, out);
                Ok(Some(LoweredVal { op, cxx_ty: ty, is_lval: false, lval: None }))
            }
            "__builtin_strlen" | "__builtin_memcpy" | "__builtin_memmove"
            | "__builtin_memset" | "__builtin_memcmp" | "__builtin_memchr" => {
                let ptr = self.compiler.types.intern_ptr(HirTypeTable::I8);
                let mut params = vec![ptr];
                if bname != "__builtin_strlen" {
                    let fill = matches!(bname, "__builtin_memset" | "__builtin_memchr");
                    params.push(if fill { HirTypeTable::I32 } else { ptr });
                    params.push(HirTypeTable::U64);
                }
                if args.len() != params.len() {
                    return Err(format!("`{bname}` expects {} arguments", params.len()));
                }
                let ty = match bname {
                    "__builtin_strlen" => CxxType::Builtin(BuiltinType::ULong),
                    "__builtin_memcmp" => CxxType::i32_ty(),
                    _ => CxxType::Ptr(Box::new(CxxType::Builtin(BuiltinType::Void))),
                };
                let ret = ty.to_hir_type(&mut self.compiler.types, &self.compiler.classes, &self.compiler.enums);
                let ops: Vec<_> = args.iter().zip(&params)
                    .map(|(arg, &dest)| self.coerce_hir_op(arg.op, dest)).collect();
                let call = self.emit_runtime_call(&bname["__builtin_".len()..], ret, &params, &ops);
                // The result is often discarded, e.g. during vector relocation.
                // Materialize the call exactly once even in an expression statement.
                let op = self.materialize_builtin(call, ret, scope, out);
                Ok(Some(LoweredVal { op, cxx_ty: ty, is_lval: false, lval: None }))
            }
            "__builtin_addressof" => {
                if args.len() != 1 {
                    return Err("`__builtin_addressof` expects 1 argument".to_string());
                }
                let lv = args[0]
                    .lval
                    .as_ref()
                    .ok_or_else(|| "`__builtin_addressof` requires an lvalue".to_string())?;
                if matches!(
                    lv,
                    HirLValue::Field { field_idx, .. }
                        if (field_idx & crate::hir::BITFIELD_MEMBER_FLAG) != 0
                ) {
                    return Err("cannot take address of bit-field".to_string());
                }
                let inner_ty = args[0].cxx_ty.non_ref().clone();
                let elem_hir = inner_ty.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let addr = self.address_of_lvalue(lv, elem_hir);
                Ok(Some(LoweredVal {
                    op: addr,
                    cxx_ty: CxxType::Ptr(Box::new(inner_ty)),
                    is_lval: false,
                    lval: None,
                }))
            }
            "__builtin_expect" => {
                if args.len() != 2 {
                    return Err("`__builtin_expect` expects 2 arguments".to_string());
                }
                let x = self.coerce_cxx_scalar(&args[0], &CxxType::Builtin(BuiltinType::Long));
                let c = self.coerce_cxx_scalar(&args[1], &CxxType::Builtin(BuiltinType::Long));
                let op = self.push_op(HirOpKind::Comma { lhs: c, rhs: x }, HirTypeTable::I64);
                Ok(Some(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::Long),
                    is_lval: false,
                    lval: None,
                }))
            }
            "__builtin_assume_aligned" => {
                if args.len() != 2 && args.len() != 3 {
                    return Err("`__builtin_assume_aligned` expects 2 or 3 arguments".to_string());
                }
                if !matches!(
                    args[0].cxx_ty.non_ref().decay().unqualified(),
                    CxxType::Ptr(_) | CxxType::Builtin(BuiltinType::Nullptr)
                ) {
                    return Err(
                        "`__builtin_assume_aligned` first argument must be a pointer".to_string(),
                    );
                }
                let vp_cxx = CxxType::Ptr(Box::new(CxxType::void()));
                let vp_hir = self.compiler.types.intern_ptr(HirTypeTable::VOID);
                let p = self.coerce_cxx_scalar(&args[0], &vp_cxx);
                let mut seq =
                    self.coerce_cxx_scalar(&args[1], &CxxType::Builtin(BuiltinType::ULong));
                if args.len() == 3 {
                    let mis =
                        self.coerce_cxx_scalar(&args[2], &CxxType::Builtin(BuiltinType::ULong));
                    seq = self.push_op(
                        HirOpKind::Comma { lhs: seq, rhs: mis },
                        HirTypeTable::U64,
                    );
                }
                let op = self.push_op(HirOpKind::Comma { lhs: seq, rhs: p }, vp_hir);
                Ok(Some(LoweredVal {
                    op,
                    cxx_ty: vp_cxx,
                    is_lval: false,
                    lval: None,
                }))
            }
            "__builtin_assume" => {
                if args.len() != 1 {
                    return Err("`__builtin_assume` expects 1 argument".to_string());
                }
                let op = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::VOID);
                Ok(Some(LoweredVal {
                    op,
                    cxx_ty: CxxType::void(),
                    is_lval: false,
                    lval: None,
                }))
            }
            "__builtin_unreachable" | "__builtin_trap" | "__builtin_abort" => {
                if self.compiler.seen_externs.insert("abort".to_string()) {
                    self.compiler.extern_funcs.push(crate::hir::HirExternFunc {
                        name: "abort".to_string(),
                        exec_space: gpucc_ir::mir::ExecSpace::Host,
                        ret_ty: HirTypeTable::VOID,
                        param_tys: Vec::new(),
                        variadic: false,
                    });
                }
                let args_start = self.call_args.len() as u32;
                let call_op = self.push_op(
                    HirOpKind::Call {
                        callee: "abort".to_string(),
                        args_start,
                        args_len: 0,
                    },
                    HirTypeTable::VOID,
                );
                out.push(self.push_stmt(HirStmt::Expr(call_op), scope));
                let op = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::VOID);
                Ok(Some(LoweredVal {
                    op,
                    cxx_ty: CxxType::void(),
                    is_lval: false,
                    lval: None,
                }))
            }
            "__builtin_is_constant_evaluated"
            | "__builtin_is_corresponding_member"
            | "__builtin_is_pointer_interconvertible_with_class" => {
                let op = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I8);
                Ok(Some(LoweredVal {
                    op,
                    cxx_ty: CxxType::bool_ty(),
                    is_lval: false,
                    lval: None,
                }))
            }
            "__builtin_huge_valf" | "__builtin_inff" => {
                let op = self.push_op(HirOpKind::ConstFloat(f32::INFINITY), HirTypeTable::F32);
                Ok(Some(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::Float),
                    is_lval: false,
                    lval: None,
                }))
            }
            "__builtin_huge_val"
            | "__builtin_huge_vall"
            | "__builtin_huge_valf128"
            | "__builtin_inf"
            | "__builtin_infl"
            | "__builtin_inff128" => {
                let op = self.push_op(HirOpKind::ConstDouble(f64::INFINITY), HirTypeTable::F64);
                Ok(Some(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::Double),
                    is_lval: false,
                    lval: None,
                }))
            }
            "__builtin_nanf" | "__builtin_nansf" => {
                let op = self.push_op(HirOpKind::ConstFloat(f32::NAN), HirTypeTable::F32);
                Ok(Some(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::Float),
                    is_lval: false,
                    lval: None,
                }))
            }
            "__builtin_nan"
            | "__builtin_nanl"
            | "__builtin_nanf128"
            | "__builtin_nans"
            | "__builtin_nansl"
            | "__builtin_nansf128" => {
                let op = self.push_op(HirOpKind::ConstDouble(f64::NAN), HirTypeTable::F64);
                Ok(Some(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::Double),
                    is_lval: false,
                    lval: None,
                }))
            }
            "__builtin_bswap16" => {
                if args.len() != 1 {
                    return Err("`__builtin_bswap16` expects 1 argument".to_string());
                }
                let u32_arg = self.coerce_hir_op(args[0].op, HirTypeTable::U32);
                let b32 = self.push_op(
                    HirOpKind::BitIntrinsic {
                        kind: BitIntrinsicKind::Bswap32,
                        arg: u32_arg,
                    },
                    HirTypeTable::U32,
                );
                let sh16 = self.push_op(HirOpKind::ConstInt(16), HirTypeTable::U32);
                let shifted = self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::Shr,
                        lhs: b32,
                        rhs: sh16,
                    },
                    HirTypeTable::U32,
                );
                let res16 = self.coerce_hir_op(shifted, HirTypeTable::U16);
                Ok(Some(LoweredVal {
                    op: res16,
                    cxx_ty: CxxType::Builtin(BuiltinType::UShort),
                    is_lval: false,
                    lval: None,
                }))
            }
            "__builtin_clz"
            | "__builtin_clzl"
            | "__builtin_clzll"
            | "__builtin_ctz"
            | "__builtin_ctzl"
            | "__builtin_ctzll"
            | "__builtin_popcount"
            | "__builtin_popcountl"
            | "__builtin_popcountll"
            | "__builtin_bswap32"
            | "__builtin_bswap64" => {
                if args.len() != 1 {
                    return Err(format!("`{bname}` expects 1 argument"));
                }
                let (kind, arg_ty, ret_cxx, ret_hir) = match bname {
                    "__builtin_clz" => (
                        BitIntrinsicKind::Clz32,
                        HirTypeTable::U32,
                        CxxType::i32_ty(),
                        HirTypeTable::I32,
                    ),
                    "__builtin_clzl" | "__builtin_clzll" => (
                        BitIntrinsicKind::Clz64,
                        HirTypeTable::U64,
                        CxxType::i32_ty(),
                        HirTypeTable::I32,
                    ),
                    "__builtin_ctz" => (
                        BitIntrinsicKind::Ctz32,
                        HirTypeTable::U32,
                        CxxType::i32_ty(),
                        HirTypeTable::I32,
                    ),
                    "__builtin_ctzl" | "__builtin_ctzll" => (
                        BitIntrinsicKind::Ctz64,
                        HirTypeTable::U64,
                        CxxType::i32_ty(),
                        HirTypeTable::I32,
                    ),
                    "__builtin_popcount" => (
                        BitIntrinsicKind::Popcnt32,
                        HirTypeTable::U32,
                        CxxType::i32_ty(),
                        HirTypeTable::I32,
                    ),
                    "__builtin_popcountl" | "__builtin_popcountll" => (
                        BitIntrinsicKind::Popcnt64,
                        HirTypeTable::U64,
                        CxxType::i32_ty(),
                        HirTypeTable::I32,
                    ),
                    "__builtin_bswap32" => (
                        BitIntrinsicKind::Bswap32,
                        HirTypeTable::U32,
                        CxxType::Builtin(BuiltinType::UInt),
                        HirTypeTable::U32,
                    ),
                    "__builtin_bswap64" => (
                        BitIntrinsicKind::Bswap64,
                        HirTypeTable::U64,
                        CxxType::Builtin(BuiltinType::ULong),
                        HirTypeTable::U64,
                    ),
                    _ => unreachable!(),
                };
                let coerced = self.coerce_hir_op(args[0].op, arg_ty);
                let op = self.push_op(
                    HirOpKind::BitIntrinsic {
                        kind,
                        arg: coerced,
                    },
                    ret_hir,
                );
                Ok(Some(LoweredVal {
                    op,
                    cxx_ty: ret_cxx,
                    is_lval: false,
                    lval: None,
                }))
            }
            _ => Ok(None),
        }
    }

    fn try_lower_cuda_device_intrinsic_call(
        &mut self,
        name: &str,
        args: &[LoweredVal],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<Option<LoweredVal>, String> {
        let arg_hir_tys: Vec<TypeId> = args
            .iter()
            .map(|a| {
                a.cxx_ty.decay().to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                )
            })
            .collect();
        let Some((canon_callee, ret_hir, param_hirs)) =
            resolve_cuda_device_intrinsic(name, &arg_hir_tys, &mut self.compiler.types)?
        else {
            return Ok(None);
        };
        let astart = self.call_args.len() as u32;
        let alen = param_hirs.len() as u16;
        for (av, pty) in args.iter().zip(param_hirs.into_iter()) {
            let cop = self.coerce_hir_op(av.op, pty);
            self.call_args.push(cop);
        }
        let call_op = self.push_op(
            HirOpKind::Call {
                callee: canon_callee,
                args_start: astart,
                args_len: alen,
            },
            ret_hir,
        );
        if ret_hir == HirTypeTable::VOID {
            out.push(self.push_stmt(HirStmt::Expr(call_op), scope));
            return Ok(Some(LoweredVal {
                op: call_op,
                cxx_ty: CxxType::void(),
                is_lval: false,
                lval: None,
            }));
        }
        let ret_cxx = match ret_hir {
            HirTypeTable::F32 => CxxType::Builtin(BuiltinType::Float),
            HirTypeTable::U32 => CxxType::Builtin(BuiltinType::UInt),
            _ => CxxType::i32_ty(),
        };
        let rname = self.fresh_tmp_name("dev_intrin");
        let rsym = self.declare_raw_sym(rname, ret_hir, scope, false);
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: rsym,
                init: Some(call_op),
            },
            scope,
        ));
        Ok(Some(LoweredVal {
            op: self.push_op(HirOpKind::Var(rsym), ret_hir),
            cxx_ty: ret_cxx,
            is_lval: false,
            lval: None,
        }))
    }

    fn try_lower_implicit_global_alloc_call(
        &mut self,
        name: &str,
        args: &[LoweredVal],
    ) -> Result<Option<LoweredVal>, String> {
        let void_ptr = self.compiler.types.intern_ptr(HirTypeTable::VOID);
        let void_ptr_cxx = CxxType::Ptr(Box::new(CxxType::void()));
        match (name, args.len()) {
            ("operator new" | "operator new[]", 1)
                if CxxCompiler::<B>::type_is_integral(args[0].cxx_ty.non_ref().unqualified()) =>
            {
                let sym = if name == "operator new[]" {
                    "_Znam"
                } else {
                    "_Znwm"
                };
                let sz = self.coerce_hir_op(args[0].op, HirTypeTable::U64);
                let call = self.emit_runtime_call(sym, void_ptr, &[HirTypeTable::U64], &[sz]);
                Ok(Some(LoweredVal {
                    op: call,
                    cxx_ty: void_ptr_cxx,
                    is_lval: false,
                    lval: None,
                }))
            }
            ("operator delete" | "operator delete[]", 1 | 2) => {
                let p0_ok = matches!(
                    args[0].cxx_ty.non_ref().decay().unqualified(),
                    CxxType::Ptr(_) | CxxType::Builtin(BuiltinType::Nullptr)
                );
                let p1_ok = args.len() == 1
                    || CxxCompiler::<B>::type_is_integral(args[1].cxx_ty.non_ref().unqualified());
                if !p0_ok || !p1_ok {
                    return Ok(None);
                }
                let p_void = self.coerce_hir_op(args[0].op, void_ptr);
                let call = match (name == "operator delete[]", args.len()) {
                    (false, 1) => {
                        self.emit_runtime_call("_ZdlPv", HirTypeTable::VOID, &[void_ptr], &[p_void])
                    }
                    (true, 1) => {
                        self.emit_runtime_call("_ZdaPv", HirTypeTable::VOID, &[void_ptr], &[p_void])
                    }
                    (false, 2) => {
                        let sz = self.coerce_hir_op(args[1].op, HirTypeTable::U64);
                        self.emit_runtime_call(
                            "_ZdlPvm",
                            HirTypeTable::VOID,
                            &[void_ptr, HirTypeTable::U64],
                            &[p_void, sz],
                        )
                    }
                    (true, 2) => {
                        let sz = self.coerce_hir_op(args[1].op, HirTypeTable::U64);
                        self.emit_runtime_call(
                            "_ZdaPvm",
                            HirTypeTable::VOID,
                            &[void_ptr, HirTypeTable::U64],
                            &[p_void, sz],
                        )
                    }
                    _ => unreachable!(),
                };
                Ok(Some(LoweredVal {
                    op: call,
                    cxx_ty: CxxType::void(),
                    is_lval: false,
                    lval: None,
                }))
            }
            _ => Ok(None),
        }
    }

    fn try_lower_builtin_cudart_host_call(
        &mut self,
        name: &str,
        args: &[LoweredVal],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<Option<LoweredVal>, String> {
        // C++ `<cuda_runtime.h>` supports 3-, 4-, or 5-arg `cudaMemcpyToSymbol(symbol, src, count[, offset = 0[, kind = cudaMemcpyHostToDevice]])`
        // where `symbol` can be passed by symbol name (`const T&`) or pointer!
        if name == "cudaMemcpyToSymbol" && (3..=5).contains(&args.len()) {
            let (ret_hir, param_hirs) =
                resolve_builtin_cudart_host_func(name, 5, &mut self.compiler.types).unwrap();
            if self.compiler.seen_externs.insert(name.to_string()) {
                self.compiler.extern_funcs.push(HirExternFunc {
                    name: name.to_string(),
                    exec_space: ExecSpace::Host,
                    ret_ty: ret_hir,
                    param_tys: param_hirs.clone(),
                    variadic: false,
                });
            }
            let void_ptr = param_hirs[0];
            let sym_arg_op = match self.ops[args[0].op.0 as usize].kind {
                HirOpKind::ConstantVar { is_array: false, .. } => {
                    let addr = self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::AddrOf,
                            arg: args[0].op,
                        },
                        void_ptr,
                    );
                    self.coerce_hir_op(addr, void_ptr)
                }
                _ => self.coerce_hir_op(args[0].op, void_ptr),
            };
            let src_op = self.coerce_hir_op(args[1].op, void_ptr);
            let cnt_op = self.coerce_hir_op(args[2].op, HirTypeTable::U64);
            let off_op = if let Some(a3) = args.get(3) {
                self.coerce_hir_op(a3.op, HirTypeTable::U64)
            } else {
                self.push_op(HirOpKind::ConstInt(0), HirTypeTable::U64)
            };
            let kind_op = if let Some(a4) = args.get(4) {
                self.coerce_hir_op(a4.op, HirTypeTable::I32)
            } else {
                // `cudaMemcpyHostToDevice == 1`
                self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I32)
            };
            let astart = self.call_args.len() as u32;
            self.call_args
                .extend_from_slice(&[sym_arg_op, src_op, cnt_op, off_op, kind_op]);
            let cop = self.push_op(
                HirOpKind::Call {
                    callee: name.to_string(),
                    args_start: astart,
                    args_len: 5,
                },
                ret_hir,
            );
            let rname = self.fresh_tmp_name("cudart_ret");
            let rsym = self.declare_raw_sym(rname, ret_hir, scope, false);
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym: rsym,
                    init: Some(cop),
                },
                scope,
            ));
            return Ok(Some(LoweredVal {
                op: self.push_op(HirOpKind::Var(rsym), ret_hir),
                cxx_ty: CxxType::i32_ty(),
                is_lval: false,
                lval: None,
            }));
        }

        let Some((ret_hir, param_hirs)) =
            resolve_builtin_cudart_host_func(name, args.len(), &mut self.compiler.types)
        else {
            return Ok(None);
        };
        if args.len() != param_hirs.len() {
            return Err(format!(
                "`{name}` expects {} arguments, got {}",
                param_hirs.len(),
                args.len()
            ));
        }
        if self.compiler.seen_externs.insert(name.to_string()) {
            self.compiler.extern_funcs.push(HirExternFunc {
                name: name.to_string(),
                exec_space: ExecSpace::Host,
                ret_ty: ret_hir,
                param_tys: param_hirs.clone(),
                variadic: false,
            });
        }
        let astart = self.call_args.len() as u32;
        let alen = param_hirs.len() as u16;
        for (av, pty) in args.iter().zip(param_hirs.into_iter()) {
            let cop = self.coerce_hir_op(av.op, pty);
            self.call_args.push(cop);
        }
        let call_op = self.push_op(
            HirOpKind::Call {
                callee: name.to_string(),
                args_start: astart,
                args_len: alen,
            },
            ret_hir,
        );
        if ret_hir == HirTypeTable::VOID {
            out.push(self.push_stmt(HirStmt::Expr(call_op), scope));
            return Ok(Some(LoweredVal {
                op: call_op,
                cxx_ty: CxxType::void(),
                is_lval: false,
                lval: None,
            }));
        }
        let ret_cxx = if matches!(self.compiler.types.get(ret_hir), HirType::Ptr(_)) {
            CxxType::Ptr(Box::new(CxxType::Const(Box::new(CxxType::Builtin(
                BuiltinType::Char,
            )))))
        } else {
            CxxType::i32_ty()
        };
        let rname = self.fresh_tmp_name("cudart_ret");
        let rsym = self.declare_raw_sym(rname, ret_hir, scope, false);
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: rsym,
                init: Some(call_op),
            },
            scope,
        ));
        Ok(Some(LoweredVal {
            op: self.push_op(HirOpKind::Var(rsym), ret_hir),
            cxx_ty: ret_cxx,
            is_lval: false,
            lval: None,
        }))
    }

    pub(super) fn emit_call_to_func_instance(
        &mut self,
        fid: FuncInstanceId,
        this_ptr: Option<HirOpId>,
        args: &[LoweredVal],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        self.emit_call_to_func_instance_with_target(fid, this_ptr, args, None, scope, out)
    }

    pub(super) fn emit_call_to_func_instance_with_target(
        &mut self,
        fid: FuncInstanceId,
        this_ptr: Option<HirOpId>,
        args: &[LoweredVal],
        virtual_callee: Option<HirOpId>,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let fi = self.compiler.func_instances[fid.0 as usize].clone();
        // [dcl.fct.default] Evaluate omitted trailing arguments at each
        // call, with names and template parameters bound at the declaration.
        // In particular std::string::find defaults pos to 0 and substr/erase
        // default their count to npos; dropping those arguments is an ABI bug.
        let mut completed = Vec::new();
        let args = if args.len() < fi.param_cxx_tys.len() {
            completed.extend_from_slice(args);
            let ast = &self.compiler.func_asts[fi.ast_idx];
            let defaults: Vec<_> = ast.params.iter().skip(args.len())
                .map(|p| p.default.clone()).collect();
            let saved_ns = std::mem::replace(&mut self.ns_path, ast.ns_path.clone());
            let saved_env = std::mem::replace(&mut self.subst_env, fi.subst_env.clone());
            let saved_class = std::mem::replace(&mut self.enclosing_class, fi.enclosing_class);
            let saved_this = self.this_sym.take();
            let saved_default = std::mem::replace(&mut self.in_default_argument, true);
            let result = defaults.iter().try_for_each(|arg| {
                let expr = arg.as_ref().ok_or_else(|| format!("missing argument to `{}`", fi.mangled_name))?;
                let init;
                let expr = if let CxxExpr::InitList(items) = expr {
                    let target = fi.param_cxx_tys[completed.len()].decay();
                    init = CxxExpr::Construct {
                        ty: self.compiler.cxx_type_to_expr(&target),
                        args: items.iter().cloned().map(CxxCallArg::Single).collect(),
                        is_brace: true,
                    };
                    &init
                } else {
                    expr
                };
                let value = self.lower_expr(expr, scope, out)?;
                completed.push(value);
                Ok::<_, String>(())
            });
            self.in_default_argument = saved_default;
            self.this_sym = saved_this;
            self.enclosing_class = saved_class;
            self.subst_env = saved_env;
            self.ns_path = saved_ns;
            result?;
            completed.as_slice()
        } else {
            args
        };
        let mut staged_hir_args: Vec<HirOpId> = Vec::new();

        // 1. Hidden `__sret` pointer if `RetAbi::SretPtr`!
        let mut sret_in_place: Option<HirOpId> = None;
        let sret_tmp_sym = if let RetAbi::SretPtr { struct_ty } = fi.ret_abi {
            if let Some(dest_ptr) = self.take_result_slot(struct_ty) {
                staged_hir_args.push(dest_ptr);
                sret_in_place = Some(dest_ptr);
                None
            } else {
                let tname = self.fresh_tmp_name("sret_out");
                let tsym = self.declare_raw_sym(tname, struct_ty, scope, false);
                out.push(self.push_stmt(
                    HirStmt::VarDecl {
                        sym: tsym,
                        init: None,
                    },
                    scope,
                ));
                staged_hir_args.push(self.addr_of_sym(tsym));
                Some(tsym)
            }
        } else {
            None
        };

        // 2. Implicit `this` pointer parameter!
        if fi.has_this {
            let tp = this_ptr.ok_or_else(|| {
                format!("missing `this` pointer when calling `{}`", fi.mangled_name)
            })?;
            staged_hir_args.push(tp);
        }

        // 3. Marshal user arguments according to `ParamAbi`!
        let fixed_count = fi.param_cxx_tys.len();
        for ((arg_val, p_cxx_ty), p_abi) in args
            .iter()
            .take(fixed_count)
            .zip(fi.param_cxx_tys.iter())
            .zip(fi.param_abis.iter())
        {
            match *p_abi {
                ParamAbi::Scalar(_) => {
                    if p_cxx_ty.is_ref() {
                        let ptr =
                            self.take_address_for_reference(arg_val, p_cxx_ty, scope, out)?;
                        staged_hir_args.push(ptr);
                    } else {
                        let mut av = arg_val.clone();
                        if let Some(conv) =
                            self.try_apply_user_conversion_op(&av, p_cxx_ty, scope, out)?
                        {
                            av = conv;
                        }
                        staged_hir_args.push(self.coerce_cxx_scalar(&av, p_cxx_ty));
                    }
                }
                ParamAbi::TrivialByValStruct(struct_ty) => {
                    if p_cxx_ty.is_member_fn_ptr() {
                        let pmf_v =
                            self.coerce_or_materialize_pmf(arg_val, p_cxx_ty, scope, out)?;
                        staged_hir_args.push(pmf_v.op);
                    } else if arg_val.cxx_ty.decay() == p_cxx_ty.decay() {
                        staged_hir_args.push(arg_val.op);
                    } else {
                        let cname = self.fresh_tmp_name("triv_arg");
                        let csym = self.declare_raw_sym(cname, struct_ty, scope, false);
                        self.symbols[csym.0 as usize].address_taken = true;
                        out.push(self.push_stmt(
                            HirStmt::VarDecl {
                                sym: csym,
                                init: None,
                            },
                            scope,
                        ));
                        let dest_ptr = self.addr_of_sym(csym);
                        if let CxxType::Class(pcid) = p_cxx_ty.decay() {
                            self.convert_construct_class_at(dest_ptr, pcid, arg_val, scope, out)?;
                        }
                        staged_hir_args.push(self.push_op(HirOpKind::Var(csym), struct_ty));
                    }
                }
                ParamAbi::IndirectStruct { struct_ty } => {
                    let same_class = arg_val.cxx_ty.decay() == p_cxx_ty.decay();
                    if same_class
                        && let Some(tmp_sym) = self.adopt_prvalue_temp(arg_val)
                    {
                        staged_hir_args.push(self.addr_of_sym(tmp_sym));
                        continue;
                    }
                    let cname = self.fresh_tmp_name("arg_copy");
                    let csym = self.declare_raw_sym(cname, struct_ty, scope, false);
                    self.symbols[csym.0 as usize].address_taken = true;
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: csym,
                            init: None,
                        },
                        scope,
                    ));
                    let dest_ptr = self.addr_of_sym(csym);
                    if let CxxType::Class(pcid) = p_cxx_ty.decay() {
                        self.convert_construct_class_at(dest_ptr, pcid, arg_val, scope, out)?;
                    }
                    self.register_raii_if_needed(scope, csym, p_cxx_ty);
                    staged_hir_args.push(self.addr_of_sym(csym));
                }
            }
        }
        // Marshal any trailing C-style variadic (`...`) arguments with default C promotions!
        for var_arg in args.iter().skip(fixed_count) {
            if var_arg.cxx_ty.is_float() {
                staged_hir_args.push(
                    self.coerce_cxx_scalar(var_arg, &CxxType::Builtin(BuiltinType::Double)),
                );
            } else {
                staged_hir_args.push(var_arg.op);
            }
        }

        let call_ret_hir = match fi.ret_abi {
            RetAbi::Void => HirTypeTable::VOID,
            RetAbi::SretPtr { struct_ty } => self.compiler.types.intern_ptr(struct_ty),
            RetAbi::RegStruct { struct_ty } => struct_ty,
            RetAbi::Scalar(t) => t,
        };

        let args_start = self.call_args.len() as u32;
        let args_len = staged_hir_args.len() as u16;
        self.call_args.extend(staged_hir_args);

        let is_sret = matches!(fi.ret_abi, RetAbi::SretPtr { .. });
        let call_kind = match (virtual_callee, is_sret) {
            (Some(callee), true) => HirOpKind::CallIndirectSret {
                callee,
                args_start,
                args_len,
            },
            (Some(callee), false) => HirOpKind::CallIndirect {
                callee,
                args_start,
                args_len,
            },
            (None, true) => HirOpKind::CallSret {
                callee: fi.mangled_name.clone(),
                args_start,
                args_len,
            },
            (None, false) => HirOpKind::Call {
                callee: fi.mangled_name.clone(),
                args_start,
                args_len,
            },
        };
        let raw_call = self.push_op(call_kind, call_ret_hir);

        // 4. Unpack return value!
        match fi.ret_abi {
            RetAbi::Void => {
                out.push(self.push_stmt(HirStmt::Expr(raw_call), scope));
                Ok(LoweredVal {
                    op: raw_call,
                    cxx_ty: CxxType::void(),
                    is_lval: false,
                    lval: None,
                })
            }
            RetAbi::Scalar(_) => {
                if fi.ret_cxx_ty.is_ref() {
                    let pty = call_ret_hir;
                    let rname = self.fresh_tmp_name("ret_ref");
                    let rsym = self.declare_raw_sym(rname, pty, scope, false);
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: rsym,
                            init: Some(raw_call),
                        },
                        scope,
                    ));
                    let ptr_var = self.push_op(HirOpKind::Var(rsym), pty);
                    let mut derefed = self.deref_reference_ptr(ptr_var, &fi.ret_cxx_ty);
                    if fi.ret_cxx_ty.is_rvalue_ref() {
                        derefed.is_lval = false;
                    }
                    Ok(derefed)
                } else {
                    // Save non-void scalar calls into a temp if used inside statements so side effects
                    // always run at the call point in evaluation order!
                    let rname = self.fresh_tmp_name("ret_val");
                    let rsym = self.declare_raw_sym(rname, call_ret_hir, scope, false);
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: rsym,
                            init: Some(raw_call),
                        },
                        scope,
                    ));
                    Ok(LoweredVal {
                        op: self.push_op(HirOpKind::Var(rsym), call_ret_hir),
                        cxx_ty: fi.ret_cxx_ty,
                        is_lval: false,
                        lval: None,
                    })
                }
            }
            RetAbi::RegStruct { struct_ty } => {
                if let Some(dest_ptr) = self.take_result_slot(struct_ty) {
                    out.push(self.push_stmt(
                        HirStmt::Assign {
                            target: HirLValue::Deref(dest_ptr),
                            value: raw_call,
                        },
                        scope,
                    ));
                    if let CxxType::Class(rcid) = *fi.ret_cxx_ty.unqualified() {
                        return Ok(self.class_val_at(dest_ptr, rcid, false));
                    }
                    let op = self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::Deref,
                            arg: dest_ptr,
                        },
                        struct_ty,
                    );
                    return Ok(LoweredVal {
                        op,
                        cxx_ty: fi.ret_cxx_ty.decay(),
                        is_lval: false,
                        lval: Some(HirLValue::Deref(dest_ptr)),
                    });
                }
                let sname = self.fresh_tmp_name("ret_reg_out");
                let ssym = self.declare_raw_sym(sname, struct_ty, scope, false);
                self.symbols[ssym.0 as usize].address_taken = true;
                out.push(self.push_stmt(
                    HirStmt::VarDecl {
                        sym: ssym,
                        init: Some(raw_call),
                    },
                    scope,
                ));
                self.prvalue_temps.insert(ssym);
                Ok(LoweredVal {
                    op: self.push_op(HirOpKind::Var(ssym), struct_ty),
                    cxx_ty: fi.ret_cxx_ty.decay(),
                    is_lval: false,
                    lval: Some(HirLValue::Var(ssym)),
                })
            }
            RetAbi::SretPtr { struct_ty } => {
                out.push(self.push_stmt(HirStmt::Expr(raw_call), scope));
                if let Some(dest_ptr) = sret_in_place {
                    let op = self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::Deref,
                            arg: dest_ptr,
                        },
                        struct_ty,
                    );
                    return Ok(LoweredVal {
                        op,
                        cxx_ty: fi.ret_cxx_ty.decay(),
                        is_lval: false,
                        lval: Some(HirLValue::Deref(dest_ptr)),
                    });
                }
                let ssym = sret_tmp_sym.unwrap();
                self.register_raii_if_needed(scope, ssym, &fi.ret_cxx_ty);
                self.prvalue_temps.insert(ssym);
                Ok(LoweredVal {
                    op: self.push_op(HirOpKind::Var(ssym), struct_ty),
                    cxx_ty: fi.ret_cxx_ty.decay(),
                    is_lval: false,
                    lval: Some(HirLValue::Var(ssym)),
                })
            }
        }
    }

    // --- C++17 / CUDA Lambda Closure Lowering ---

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_lambda_expr(
        &mut self,
        capture_default: CaptureDefault,
        explicit_captures: &[LambdaCaptureItem],
        explicit_exec: Option<ExecSpace>,
        is_constexpr: bool,
        is_mutable: bool,
        params: &[CxxParamDecl],
        ret_ty_opt: Option<&CxxTypeExpr>,
        body: &[CxxStmt],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let lam_id = self.compiler.lambda_counter;
        self.compiler.lambda_counter += 1;
        let closure_name = format!("__lambda_{lam_id}");

        let mut cap_fields: Vec<(String, CxxType, Option<CxxExpr>)> = Vec::new();
        let mut cap_init_ops: Vec<HirOpId> = Vec::new();
        let mut seen_caps: FxHashSet<String> = FxHashSet::default();

        for item in explicit_captures {
            match item {
                LambdaCaptureItem::ByValue(vname) => {
                    if seen_caps.insert(vname.clone()) {
                        let lv =
                            self.lower_name_expr(&CxxQualName::simple(vname.clone()), scope)?;
                        let fty = lv.cxx_ty.decay();
                        let init_op = if matches!(fty.unqualified(), CxxType::Class(_)) {
                            lv.op
                        } else {
                            self.coerce_cxx_scalar(&lv, &fty)
                        };
                        cap_fields.push((vname.clone(), fty, None));
                        cap_init_ops.push(init_op);
                    }
                }
                LambdaCaptureItem::ByRef(vname) => {
                    if seen_caps.insert(vname.clone()) {
                        let lv =
                            self.lower_name_expr(&CxxQualName::simple(vname.clone()), scope)?;
                        let ref_ty = CxxType::LValueRef(Box::new(lv.cxx_ty.non_ref().clone()));
                        let ptr_op = self.take_address_for_reference(&lv, &ref_ty, scope, out)?;
                        cap_fields.push((vname.clone(), ref_ty, None));
                        cap_init_ops.push(ptr_op);
                    }
                }
                LambdaCaptureItem::Init {
                    name: cname,
                    is_ref,
                    expr,
                } => {
                    if seen_caps.insert(cname.clone()) {
                        let lv = self.lower_expr(expr, scope, out)?;
                        if *is_ref {
                            let ref_ty = CxxType::LValueRef(Box::new(lv.cxx_ty.non_ref().clone()));
                            let ptr_op =
                                self.take_address_for_reference(&lv, &ref_ty, scope, out)?;
                            cap_fields.push((cname.clone(), ref_ty, None));
                            cap_init_ops.push(ptr_op);
                        } else {
                            let fty = lv.cxx_ty.decay();
                            let init_op = if matches!(fty.unqualified(), CxxType::Class(_)) {
                                lv.op
                            } else {
                                self.coerce_cxx_scalar(&lv, &fty)
                            };
                            cap_fields.push((cname.clone(), fty, None));
                            cap_init_ops.push(init_op);
                        }
                    }
                }
                LambdaCaptureItem::This => {
                    let outer = self.lower_expr(&CxxExpr::This, scope, out)?;
                    cap_fields.push(("this".into(), outer.cxx_ty, None));
                    cap_init_ops.push(outer.op);
                }
            }
        }

        if capture_default != CaptureDefault::None {
            let param_set: FxHashSet<String> = params.iter().map(|p| p.name.clone()).collect();
            let mut free_idents = Vec::new();
            collect_referenced_idents_in_stmts(body, &param_set, &mut free_idents);

            for ident in free_idents {
                if seen_caps.contains(&ident) {
                    continue;
                }
                let is_capturable_local = self.lookup_local(&ident, scope).is_some()
                    || (self.enclosing_class.is_some()
                        && self.this_sym.is_some()
                        && self
                            .compiler
                            .find_field_in_hierarchy(self.enclosing_class.unwrap(), &ident)
                            .is_some());
                if !is_capturable_local {
                    continue;
                }
                seen_caps.insert(ident.clone());
                let lv = self.lower_name_expr(&CxxQualName::simple(ident.clone()), scope)?;
                match capture_default {
                    CaptureDefault::ByValue => {
                        let fty = lv.cxx_ty.decay();
                        let init_op = if matches!(fty.unqualified(), CxxType::Class(_)) {
                            lv.op
                        } else {
                            self.coerce_cxx_scalar(&lv, &fty)
                        };
                        cap_fields.push((ident, fty, None));
                        cap_init_ops.push(init_op);
                    }
                    CaptureDefault::ByRef => {
                        let ref_ty = CxxType::LValueRef(Box::new(lv.cxx_ty.non_ref().clone()));
                        let ptr_op = self.take_address_for_reference(&lv, &ref_ty, scope, out)?;
                        cap_fields.push((ident, ref_ty, None));
                        cap_init_ops.push(ptr_op);
                    }
                    CaptureDefault::None => unreachable!(),
                }
            }
        }

        let mut hir_fields: Vec<(String, TypeId)> = Vec::with_capacity(cap_fields.len().max(1));
        for (fname, fty, _) in &cap_fields {
            let fh = fty.to_hir_type(
                &mut self.compiler.types,
                &self.compiler.classes,
                &self.compiler.enums,
            );
            hir_fields.push((fname.clone(), fh));
        }
        if hir_fields.is_empty() {
            hir_fields.push(("__empty_pad".to_string(), HirTypeTable::I8));
        }
        let cid = ClassId(self.compiler.classes.len() as u32);
        self.compiler.tu_local_classes.insert(cid);
        let hir_struct_ty = self.compiler.types.register_struct(
            format!("cxx_{}_{}", cid.0, closure_name),
            hir_fields,
            &self.compiler.backend,
        );
        let HirType::Struct(sid) = *self.compiler.types.get(hir_struct_ty) else {
            unreachable!()
        };

        let lam_exec = match self.func_exec_space {
            // A lambda closure defined inside a `__global__` or `__device__` body can only ever
            // be invoked on the GPU device.
            ExecSpace::GlobalKernel | ExecSpace::Device => ExecSpace::Device,
            ExecSpace::HostDevice => explicit_exec.unwrap_or(ExecSpace::HostDevice),
            ExecSpace::Host => explicit_exec.unwrap_or(if is_constexpr {
                ExecSpace::HostDevice
            } else {
                ExecSpace::Host
            }),
        };

        let op_call_ast = CxxFuncAst {
            tu_idx: 0,
            ns_path: self.ns_path.clone(),
            enclosing_class: Some(CxxQualName::simple(closure_name.clone())),
            tparams: Vec::new(),
            requires_clause: None,
            linkage: AbiLinkage::CxxItanium,
            is_static: false,
            is_constexpr,
            is_const_method: !is_mutable,
            ref_qual: crate::itanium_mangle::FnRefQual::None,
            is_c_variadic: false,
            is_inline: false,
            in_class: false,
            is_explicit: false,
            is_virtual: false,
            is_pure_virtual: false,
            is_override: false,
            is_final: false,
            is_deleted: false,
            is_defaulted: false,
            is_noexcept: false,
            noexcept_expr: None,
            exec_space: lam_exec,
            has_explicit_exec_space: explicit_exec.is_some(),
            launch_bounds: None,
            name: "operator()".to_string(),
            special: FuncSpecialKind::Operator(OperatorKind::Call),
            ret_ty: ret_ty_opt.cloned().unwrap_or(CxxTypeExpr::Auto),
            params: params.to_vec(),
            body: Some(body.to_vec()),
        };
        let op_ast_idx = self.compiler.func_asts.len();
        self.compiler.func_asts.push(op_call_ast);

        let field_hir_indices: Vec<u16> = (0..cap_fields.len() as u16).collect();
        let canonical_key = join_ns_name(&self.ns_path, &closure_name);
        // Pack substitution round-trips concrete types through type-ids.
        // Closure types have no class template group: resolve their unique
        // TU-local synthetic name back to the same ClassId.
        self.compiler.resolved_aliases.insert(canonical_key.clone(), CxxType::Class(cid));
        self.compiler.classes.push(ConcreteClass {
            ns_path: self.ns_path.clone(),
            enclosing_class: None,
            name: closure_name.clone(),
            is_union: false,
            is_final: true,
            secondary_bases: Vec::new(),
            nonpublic_bases: Vec::new(),
            virtual_bases: Vec::new(),
            base_class: None,
            base_byte_offset: 0,
            first_own_hir_field_idx: 0,
            is_polymorphic: false,
            has_virtual_dtor: false,
            has_user_dtor: false,
            has_deleted_dtor: false,
            vtable_symbol: None,
            vtable_slots: Vec::new(),
            targs: None,
            canonical_key,
            hir_ty: hir_struct_ty,
            struct_id: sid,
            fields: cap_fields,
            field_hir_indices,
            is_packed: false,
            has_bitfields: false,
            static_consts: FxHashMap::default(),
            type_aliases: FxHashMap::default(),
            deferred_aliases: FxHashMap::default(),
            member_alias_alignments: FxHashMap::default(),
            alias_templates: Vec::new(),
            member_enums: FxHashMap::default(),
            dtor_inst: None,
            dtor_mangled_d1: None,
            dtor_mangled_d2: None,
            is_complete: true,
            copy_info: None,
            using_members: Vec::new(),
            method_ast_ids: vec![op_ast_idx],
            subst_env: self.subst_env.clone(),
        });

        let lam_fid = self
            .compiler
            .get_or_queue_func_instance(op_ast_idx, Some(cid), &[])?;
        self.compiler.func_instances[lam_fid.0 as usize].linkage = SymLinkage::Local;

        let ctmp_name = self.fresh_tmp_name("closure");
        let ctmp_sym = self.declare_raw_sym(ctmp_name, hir_struct_ty, scope, false);
        self.symbols[ctmp_sym.0 as usize].address_taken = true;
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: ctmp_sym,
                init: None,
            },
            scope,
        ));
        let pty = self.compiler.types.intern_ptr(hir_struct_ty);
        let cv = self.push_op(HirOpKind::Var(ctmp_sym), hir_struct_ty);
        let cptr = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::AddrOf,
                arg: cv,
            },
            pty,
        );

        if cap_init_ops.is_empty() {
            let z = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I8);
            out.push(self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Field {
                        base: cptr,
                        struct_id: sid,
                        field_idx: 0,
                        is_arrow: true,
                    },
                    value: z,
                },
                scope,
            ));
        } else {
            for (fidx, f_op) in cap_init_ops.into_iter().enumerate() {
                out.push(self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Field {
                            base: cptr,
                            struct_id: sid,
                            field_idx: fidx as u16,
                            is_arrow: true,
                        },
                        value: f_op,
                    },
                    scope,
                ));
            }
        }

        Ok(LoweredVal {
            op: self.push_op(HirOpKind::Var(ctmp_sym), hir_struct_ty),
            cxx_ty: CxxType::Class(cid),
            is_lval: false,
            lval: Some(HirLValue::Var(ctmp_sym)),
        })
    }

    /// Lower `(obj.*pmf)(args...)` / `(ptr->*pmf)(args...)` across both ARM64 (IHI0059 §3.2.1)
    /// and x86-64 (Itanium C++ ABI §2.3) for both non-virtual and virtual member functions!
    pub(super) fn lower_pmf_call_expr(
        &mut self,
        base_e: &CxxExpr,
        pmf_e: &CxxExpr,
        is_arrow: bool,
        lowered_args: &[LoweredVal],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let base_val = self.lower_expr(base_e, scope, out)?;
        let pmf_val = self.lower_expr(pmf_e, scope, out)?;
        let CxxType::MemberPtr {
            class_ty,
            member_ty,
        } = pmf_val.cxx_ty.decay()
        else {
            return Err("callee of `.*` / `->*` is not a pointer-to-member".to_string());
        };
        let CxxType::Function(ft) = (*member_ty).clone() else {
            return Err("callee of `(obj.*pm)(...)` is not a member function pointer".to_string());
        };
        let CxxType::Class(pmf_owner_cid) = *class_ty.unqualified() else {
            return Err("invalid PMF owner class".to_string());
        };
        let (obj_cid, raw_ptr) = if is_arrow {
            let CxxType::Ptr(inner) = base_val.cxx_ty.non_ref().unqualified() else {
                return Err("`->*` base is not a pointer".to_string());
            };
            let CxxType::Class(cid) = *inner.unqualified() else {
                return Err("`->*` pointer target is not a class".to_string());
            };
            (cid, base_val.op)
        } else {
            let CxxType::Class(cid) = *base_val.cxx_ty.non_ref().unqualified() else {
                return Err("`.*` base is not a class".to_string());
            };
            (cid, self.struct_addr_op(&base_val)?)
        };

        let owner_ptr = self.base_subobject_ptr(raw_ptr, obj_cid, pmf_owner_cid);
        let (pmf_ptr_i64, pmf_adj_i64) = self.extract_pmf_fields(&pmf_val, scope, out);

        // Compute `adj_this = (char*)owner_ptr + this_delta` and `is_virt`:
        // - ARM64 (IHI0059 §3.2.1): `this_delta = pmf.adj >> 1`, `is_virt = (pmf.adj & 1) != 0`, `vbyte_off = pmf.ptr`.
        // - x86-64 (Itanium §2.3):  `this_delta = pmf.adj`,      `is_virt = (pmf.ptr & 1) != 0`, `vbyte_off = pmf.ptr - 1`.
        let one64 = self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I64);
        let zero64 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64);
        let this_delta = if self.compiler.is_aarch64 {
            self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Shr,
                    lhs: pmf_adj_i64,
                    rhs: one64,
                },
                HirTypeTable::I64,
            )
        } else {
            pmf_adj_i64
        };

        let i8_ptr = self.compiler.types.intern_ptr(HirTypeTable::I8);
        let owner_i8 = self.coerce_hir_op(owner_ptr, i8_ptr);
        let adj_byte = self.push_op(
            HirOpKind::Index {
                base: owner_i8,
                index: this_delta,
            },
            HirTypeTable::I8,
        );
        let adj_this_raw = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::AddrOf,
                arg: adj_byte,
            },
            i8_ptr,
        );
        let owner_struct_ty = self.compiler.classes[pmf_owner_cid.0 as usize].hir_ty;
        let owner_ptr_ty = self.compiler.types.intern_ptr(owner_struct_ty);
        let tmp_nm = self.fresh_tmp_name("pmf_this");
        let adj_this_sym = self.declare_raw_sym(
            tmp_nm,
            owner_ptr_ty,
            scope,
            false,
        );
        let adj_this_init = self.coerce_hir_op(adj_this_raw, owner_ptr_ty);
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: adj_this_sym,
                init: Some(adj_this_init),
            },
            scope,
        ));

        // Build target `HirFnSig` (including hidden `sret` and `this`)!
        let ret_abi = self.compiler.compute_ret_abi(&ft.ret);
        let mut sig_params = Vec::new();
        let hir_ret_ty = match ret_abi {
            RetAbi::Void => HirTypeTable::VOID,
            RetAbi::Scalar(t) => t,
            RetAbi::RegStruct { struct_ty } => struct_ty,
            RetAbi::SretPtr { struct_ty } => {
                let sp = self.compiler.types.intern_ptr(struct_ty);
                sig_params.push(sp);
                sp
            }
        };
        sig_params.push(owner_ptr_ty);
        let mut param_abis = Vec::with_capacity(ft.params.len());
        for pty in &ft.params {
            let pabi = self.compiler.compute_param_abi(pty, false);
            match pabi {
                ParamAbi::Scalar(t) | ParamAbi::TrivialByValStruct(t) => sig_params.push(t),
                ParamAbi::IndirectStruct { struct_ty } => {
                    sig_params.push(self.compiler.types.intern_ptr(struct_ty));
                }
            }
            param_abis.push(pabi);
        }
        let fn_ptr_ty = self.compiler.types.intern_fn_ptr(HirFnSig {
            ret: hir_ret_ty,
            params: sig_params,
            variadic: ft.is_variadic,
        });

        let tmp_nm = self.fresh_tmp_name("pmf_fn");
        let fn_sym = self.declare_raw_sym(tmp_nm, fn_ptr_ty, scope, false);
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: fn_sym,
                init: None,
            },
            scope,
        ));

        let is_virt_cond = if self.compiler.is_aarch64 {
            let bit = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::BitAnd,
                    lhs: pmf_adj_i64,
                    rhs: one64,
                },
                HirTypeTable::I64,
            );
            self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Ne,
                    lhs: bit,
                    rhs: zero64,
                },
                HirTypeTable::I32,
            )
        } else {
            let bit = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::BitAnd,
                    lhs: pmf_ptr_i64,
                    rhs: one64,
                },
                HirTypeTable::I64,
            );
            self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Ne,
                    lhs: bit,
                    rhs: zero64,
                },
                HirTypeTable::I32,
            )
        };

        // Virtual branch: `fn_sym = *(FnPtr*)(*(i8**)adj_this + vbyte_off)`
        let mut virt_stmts = Vec::new();
        let i8_ptr_ptr = self.compiler.types.intern_ptr(i8_ptr);
        let adj_this_v = self.push_op(HirOpKind::Var(adj_this_sym), owner_ptr_ty);
        let vptr_slot = self.coerce_hir_op(adj_this_v, i8_ptr_ptr);
        let vtable_i8 = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::Deref,
                arg: vptr_slot,
            },
            i8_ptr,
        );
        let vbyte_off = if self.compiler.is_aarch64 {
            pmf_ptr_i64
        } else {
            self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Sub,
                    lhs: pmf_ptr_i64,
                    rhs: one64,
                },
                HirTypeTable::I64,
            )
        };
        let slot_byte = self.push_op(
            HirOpKind::Index {
                base: vtable_i8,
                index: vbyte_off,
            },
            HirTypeTable::I8,
        );
        let slot_addr_i8 = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::AddrOf,
                arg: slot_byte,
            },
            i8_ptr,
        );
        let fn_ptr_ptr = self.compiler.types.intern_ptr(fn_ptr_ty);
        let typed_slot_ptr = self.coerce_hir_op(slot_addr_i8, fn_ptr_ptr);
        let loaded_vfn = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::Deref,
                arg: typed_slot_ptr,
            },
            fn_ptr_ty,
        );
        virt_stmts.push(self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Var(fn_sym),
                value: loaded_vfn,
            },
            scope,
        ));

        // Direct branch: `fn_sym = (FnPtr)pmf_ptr_i64`
        let mut dir_stmts = Vec::new();
        let dir_fn = self.coerce_hir_op(pmf_ptr_i64, fn_ptr_ty);
        dir_stmts.push(self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Var(fn_sym),
                value: dir_fn,
            },
            scope,
        ));

        let then_slice = self.pack_slice(&virt_stmts);
        let else_slice = self.pack_slice(&dir_stmts);
        out.push(self.push_stmt(
            HirStmt::If {
                cond: is_virt_cond,
                then_slice,
                else_slice,
            },
            scope,
        ));

        let fn_op = self.push_op(HirOpKind::Var(fn_sym), fn_ptr_ty);
        let this_op = self.push_op(HirOpKind::Var(adj_this_sym), owner_ptr_ty);
        self.emit_indirect_cxx_fn_type_call(fn_op, ft, Some(this_op), lowered_args, scope, out)
    }

    pub(super) fn emit_indirect_cxx_fn_type_call(
        &mut self,
        callee_fn_op: HirOpId,
        ft: CxxFnType,
        this_ptr: Option<HirOpId>,
        args: &[LoweredVal],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let ret_abi = self.compiler.compute_ret_abi(&ft.ret);
        let mut staged_hir_args = Vec::new();

        let mut sret_in_place: Option<HirOpId> = None;
        let sret_tmp_sym = if let RetAbi::SretPtr { struct_ty } = ret_abi {
            if let Some(dest_ptr) = self.take_result_slot(struct_ty) {
                staged_hir_args.push(dest_ptr);
                sret_in_place = Some(dest_ptr);
                None
            } else {
                let tname = self.fresh_tmp_name("sret_ind");
                let tsym = self.declare_raw_sym(tname, struct_ty, scope, false);
                out.push(self.push_stmt(
                    HirStmt::VarDecl {
                        sym: tsym,
                        init: None,
                    },
                    scope,
                ));
                staged_hir_args.push(self.addr_of_sym(tsym));
                Some(tsym)
            }
        } else {
            None
        };

        if let Some(tp) = this_ptr {
            staged_hir_args.push(tp);
        }

        let fixed_count = ft.params.len();
        for (arg_val, p_cxx_ty) in args.iter().take(fixed_count).zip(ft.params.iter()) {
            let p_abi = self.compiler.compute_param_abi(p_cxx_ty, false);
            match p_abi {
                ParamAbi::Scalar(_) => {
                    if p_cxx_ty.is_ref() {
                        let ptr = self.take_address_for_reference(arg_val, p_cxx_ty, scope, out)?;
                        staged_hir_args.push(ptr);
                    } else {
                        let mut av = arg_val.clone();
                        if let Some(conv) =
                            self.try_apply_user_conversion_op(&av, p_cxx_ty, scope, out)?
                        {
                            av = conv;
                        }
                        staged_hir_args.push(self.coerce_cxx_scalar(&av, p_cxx_ty));
                    }
                }
                ParamAbi::TrivialByValStruct(struct_ty) => {
                    if p_cxx_ty.is_member_fn_ptr() {
                        let pmf_v =
                            self.coerce_or_materialize_pmf(arg_val, p_cxx_ty, scope, out)?;
                        staged_hir_args.push(pmf_v.op);
                    } else if arg_val.cxx_ty.decay() == p_cxx_ty.decay() {
                        staged_hir_args.push(arg_val.op);
                    } else {
                        let cname = self.fresh_tmp_name("triv_ind_arg");
                        let csym = self.declare_raw_sym(cname, struct_ty, scope, false);
                        self.symbols[csym.0 as usize].address_taken = true;
                        out.push(self.push_stmt(
                            HirStmt::VarDecl {
                                sym: csym,
                                init: None,
                            },
                            scope,
                        ));
                        let dest_ptr = self.addr_of_sym(csym);
                        if let CxxType::Class(pcid) = p_cxx_ty.decay() {
                            self.convert_construct_class_at(dest_ptr, pcid, arg_val, scope, out)?;
                        }
                        staged_hir_args.push(self.push_op(HirOpKind::Var(csym), struct_ty));
                    }
                }
                ParamAbi::IndirectStruct { struct_ty } => {
                    let cname = self.fresh_tmp_name("ind_arg_copy");
                    let csym = self.declare_raw_sym(cname, struct_ty, scope, false);
                    self.symbols[csym.0 as usize].address_taken = true;
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: csym,
                            init: None,
                        },
                        scope,
                    ));
                    let dest_ptr = self.addr_of_sym(csym);
                    if let CxxType::Class(pcid) = p_cxx_ty.decay() {
                        self.convert_construct_class_at(dest_ptr, pcid, arg_val, scope, out)?;
                    }
                    self.register_raii_if_needed(scope, csym, p_cxx_ty);
                    staged_hir_args.push(self.addr_of_sym(csym));
                }
            }
        }
        for var_arg in args.iter().skip(fixed_count) {
            if var_arg.cxx_ty.is_float() {
                staged_hir_args.push(
                    self.coerce_cxx_scalar(var_arg, &CxxType::Builtin(BuiltinType::Double)),
                );
            } else {
                staged_hir_args.push(var_arg.op);
            }
        }

        let call_ret_hir = match ret_abi {
            RetAbi::Void => HirTypeTable::VOID,
            RetAbi::SretPtr { struct_ty } => self.compiler.types.intern_ptr(struct_ty),
            RetAbi::RegStruct { struct_ty } => struct_ty,
            RetAbi::Scalar(t) => t,
        };
        let args_start = self.call_args.len() as u32;
        let args_len = staged_hir_args.len() as u16;
        self.call_args.extend(staged_hir_args);

        let is_sret = matches!(ret_abi, RetAbi::SretPtr { .. });
        let raw_call = self.push_op(
            if is_sret {
                HirOpKind::CallIndirectSret {
                    callee: callee_fn_op,
                    args_start,
                    args_len,
                }
            } else {
                HirOpKind::CallIndirect {
                    callee: callee_fn_op,
                    args_start,
                    args_len,
                }
            },
            call_ret_hir,
        );

        let ret_cxx_ty = (*ft.ret).clone();
        match ret_abi {
            RetAbi::Void => {
                out.push(self.push_stmt(HirStmt::Expr(raw_call), scope));
                Ok(LoweredVal {
                    op: raw_call,
                    cxx_ty: CxxType::void(),
                    is_lval: false,
                    lval: None,
                })
            }
            RetAbi::Scalar(_) => {
                if ret_cxx_ty.is_ref() {
                    let tmp_nm = self.fresh_tmp_name("ind_ret_ref");
                    let rsym = self.declare_raw_sym(
                        tmp_nm,
                        call_ret_hir,
                        scope,
                        false,
                    );
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: rsym,
                            init: Some(raw_call),
                        },
                        scope,
                    ));
                    let ptr_var = self.push_op(HirOpKind::Var(rsym), call_ret_hir);
                    let mut derefed = self.deref_reference_ptr(ptr_var, &ret_cxx_ty);
                    if ret_cxx_ty.is_rvalue_ref() {
                        derefed.is_lval = false;
                    }
                    Ok(derefed)
                } else {
                    let tmp_nm = self.fresh_tmp_name("ind_ret_val");
                    let rsym = self.declare_raw_sym(
                        tmp_nm,
                        call_ret_hir,
                        scope,
                        false,
                    );
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: rsym,
                            init: Some(raw_call),
                        },
                        scope,
                    ));
                    Ok(LoweredVal {
                        op: self.push_op(HirOpKind::Var(rsym), call_ret_hir),
                        cxx_ty: ret_cxx_ty,
                        is_lval: false,
                        lval: None,
                    })
                }
            }
            RetAbi::RegStruct { struct_ty } => {
                let tmp_nm = self.fresh_tmp_name("ind_ret_reg");
                let ssym = self.declare_raw_sym(
                    tmp_nm,
                    struct_ty,
                    scope,
                    false,
                );
                self.symbols[ssym.0 as usize].address_taken = true;
                out.push(self.push_stmt(
                    HirStmt::VarDecl {
                        sym: ssym,
                        init: Some(raw_call),
                    },
                    scope,
                ));
                self.prvalue_temps.insert(ssym);
                Ok(LoweredVal {
                    op: self.push_op(HirOpKind::Var(ssym), struct_ty),
                    cxx_ty: ret_cxx_ty.decay(),
                    is_lval: false,
                    lval: Some(HirLValue::Var(ssym)),
                })
            }
            RetAbi::SretPtr { struct_ty } => {
                out.push(self.push_stmt(HirStmt::Expr(raw_call), scope));
                if let Some(dest_ptr) = sret_in_place {
                    let op = self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::Deref,
                            arg: dest_ptr,
                        },
                        struct_ty,
                    );
                    return Ok(LoweredVal {
                        op,
                        cxx_ty: ret_cxx_ty.decay(),
                        is_lval: false,
                        lval: Some(HirLValue::Deref(dest_ptr)),
                    });
                }
                let ssym = sret_tmp_sym.unwrap();
                self.register_raii_if_needed(scope, ssym, &ret_cxx_ty);
                self.prvalue_temps.insert(ssym);
                Ok(LoweredVal {
                    op: self.push_op(HirOpKind::Var(ssym), struct_ty),
                    cxx_ty: ret_cxx_ty.decay(),
                    is_lval: false,
                    lval: Some(HirLValue::Var(ssym)),
                })
            }
        }
    }
}

pub(super) fn collect_referenced_idents_in_stmts(
    stmts: &[CxxStmt],
    bound: &FxHashSet<String>,
    out: &mut Vec<String>,
) {
    let mut local_bound = bound.clone();
    for st in super::ast::flatten_decl_groups(stmts) {
        match st {
            CxxStmt::Block(inner) => {
                collect_referenced_idents_in_stmts(inner, &local_bound, out);
            }
            CxxStmt::DeclGroup(_) => {} // flattened above
            CxxStmt::VarDecl {
                name,
                array_dims,
                init,
                ..
            } => {
                for le in array_dims.iter().flatten() {
                    collect_referenced_idents_in_expr(le, &local_bound, out);
                }
                match init {
                    VarInit::None => {}
                    VarInit::Copy(e) => {
                        collect_referenced_idents_in_expr(e, &local_bound, out);
                    }
                    VarInit::DirectParens(args) | VarInit::DirectBraces(args) => {
                        for a in args {
                            match a {
                                CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                                    collect_referenced_idents_in_expr(e, &local_bound, out);
                                }
                            }
                        }
                    }
                }
                local_bound.insert(name.clone());
            }
            CxxStmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                collect_referenced_idents_in_expr(cond, &local_bound, out);
                collect_referenced_idents_in_stmts(
                    std::slice::from_ref(then_branch.as_ref()),
                    &local_bound,
                    out,
                );
                if let Some(eb) = else_branch {
                    collect_referenced_idents_in_stmts(
                        std::slice::from_ref(eb.as_ref()),
                        &local_bound,
                        out,
                    );
                }
            }
            CxxStmt::Switch {
                cond, body, cases, ..
            } => {
                collect_referenced_idents_in_expr(cond, &local_bound, out);
                for (ce, _) in cases {
                    collect_referenced_idents_in_expr(ce, &local_bound, out);
                }
                collect_referenced_idents_in_stmts(body, &local_bound, out);
            }
            CxxStmt::While { cond, body } | CxxStmt::DoWhile { body, cond } => {
                collect_referenced_idents_in_expr(cond, &local_bound, out);
                collect_referenced_idents_in_stmts(
                    std::slice::from_ref(body.as_ref()),
                    &local_bound,
                    out,
                );
            }
            CxxStmt::For {
                init,
                cond,
                step,
                body,
            } => {
                let mut for_bound = local_bound.clone();
                if let Some(i_st) = init {
                    if let CxxStmt::VarDecl { name, .. } = i_st.as_ref() {
                        collect_referenced_idents_in_stmts(
                            std::slice::from_ref(i_st.as_ref()),
                            &for_bound,
                            out,
                        );
                        for_bound.insert(name.clone());
                    } else {
                        collect_referenced_idents_in_stmts(
                            std::slice::from_ref(i_st.as_ref()),
                            &for_bound,
                            out,
                        );
                    }
                }
                if let Some(c) = cond {
                    collect_referenced_idents_in_expr(c, &for_bound, out);
                }
                if let Some(s) = step {
                    collect_referenced_idents_in_expr(s, &for_bound, out);
                }
                collect_referenced_idents_in_stmts(
                    std::slice::from_ref(body.as_ref()),
                    &for_bound,
                    out,
                );
            }
            CxxStmt::Return(Some(e))
            | CxxStmt::Expr(e)
            | CxxStmt::StaticAssert { cond: e, .. } => {
                collect_referenced_idents_in_expr(e, &local_bound, out);
            }
            CxxStmt::InlineAsm(asm) => {
                for (_, e) in &asm.outputs {
                    collect_referenced_idents_in_expr(e, &local_bound, out);
                }
                for (_, e) in &asm.inputs {
                    collect_referenced_idents_in_expr(e, &local_bound, out);
                }
            }
            CxxStmt::TryCatch { try_body, catches } => {
                collect_referenced_idents_in_stmts(try_body, &local_bound, out);
                for c in catches {
                    let mut c_bound = local_bound.clone();
                    if let Some((_, Some(ref nm))) = c.param {
                        c_bound.insert(nm.clone());
                    }
                    collect_referenced_idents_in_stmts(&c.body, &c_bound, out);
                }
            }
            CxxStmt::Return(None)
            | CxxStmt::Label(_)
            | CxxStmt::Goto(_)
            | CxxStmt::UsingAlias { .. }
            | CxxStmt::Break
            | CxxStmt::Continue => {}
        }
    }
}

pub(super) fn collect_referenced_idents_in_expr(
    expr: &CxxExpr,
    bound: &FxHashSet<String>,
    out: &mut Vec<String>,
) {
    match expr {
        CxxExpr::Name(qn) => {
            if let Some(s) = qn.as_single_ident()
                && !bound.contains(s)
                && !out.iter().any(|x| x == s)
            {
                out.push(s.to_string());
            }
        }
        CxxExpr::Unary { expr: e, .. }
        | CxxExpr::Cast { expr: e, .. }
        | CxxExpr::Member { base: e, .. }
        | CxxExpr::SizeofExpr(e)
        | CxxExpr::AlignofExpr(e)
        | CxxExpr::NoexceptExpr(e)
        | CxxExpr::IntegerPack(e) => collect_referenced_idents_in_expr(e, bound, out),
        CxxExpr::Offsetof { steps, .. } => {
            for s in steps {
                if let CxxOffsetofStep::Index(e) = s {
                    collect_referenced_idents_in_expr(e, bound, out);
                }
            }
        }
        CxxExpr::Binary { lhs, rhs, .. } | CxxExpr::Index { base: lhs, index: rhs } => {
            collect_referenced_idents_in_expr(lhs, bound, out);
            collect_referenced_idents_in_expr(rhs, bound, out);
        }
        CxxExpr::Ternary {
            cond,
            then_e,
            else_e,
        } => {
            collect_referenced_idents_in_expr(cond, bound, out);
            collect_referenced_idents_in_expr(then_e, bound, out);
            collect_referenced_idents_in_expr(else_e, bound, out);
        }
        CxxExpr::Fold { lhs, rhs, .. } => {
            collect_referenced_idents_in_expr(lhs, bound, out);
            if let Some(r) = rhs {
                collect_referenced_idents_in_expr(r, bound, out);
            }
        }
        CxxExpr::Call { callee, args } => {
            collect_referenced_idents_in_expr(callee, bound, out);
            for a in args {
                match a {
                    CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                        collect_referenced_idents_in_expr(e, bound, out);
                    }
                }
            }
        }
        CxxExpr::CudaLaunch {
            callee,
            config,
            args,
        } => {
            collect_referenced_idents_in_expr(callee, bound, out);
            for c in config {
                collect_referenced_idents_in_expr(c, bound, out);
            }
            for a in args {
                match a {
                    CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                        collect_referenced_idents_in_expr(e, bound, out);
                    }
                }
            }
        }
        CxxExpr::Construct { args, .. } => {
            for a in args {
                match a {
                    CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                        collect_referenced_idents_in_expr(e, bound, out);
                    }
                }
            }
        }
        CxxExpr::MemberPtrAccess {
            base: lhs,
            member_ptr: rhs,
            ..
        } => {
            collect_referenced_idents_in_expr(lhs, bound, out);
            collect_referenced_idents_in_expr(rhs, bound, out);
        }
        CxxExpr::Throw(Some(e)) | CxxExpr::PackExpand(e) | CxxExpr::Delete { expr: e, .. } => {
            collect_referenced_idents_in_expr(e, bound, out);
        }
        CxxExpr::New {
            placement,
            args,
            array_len,
            ..
        } => {
            for e in placement.iter().chain(array_len.iter()) {
                collect_referenced_idents_in_expr(e, bound, out);
            }
            for a in args {
                match a {
                    CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                        collect_referenced_idents_in_expr(e, bound, out);
                    }
                }
            }
        }
        CxxExpr::PackIndex {
            pack_name,
            index: e,
        } => {
            if !bound.contains(pack_name) && !out.iter().any(|x| x == pack_name) {
                out.push(pack_name.clone());
            }
            collect_referenced_idents_in_expr(e, bound, out);
        }
        CxxExpr::InitList(elems) => {
            for e in elems {
                collect_referenced_idents_in_expr(e, bound, out);
            }
        }
        CxxExpr::Lambda { params, body, .. } => {
            let mut inner_bound = bound.clone();
            for p in params {
                inner_bound.insert(p.name.clone());
            }
            collect_referenced_idents_in_stmts(body, &inner_bound, out);
        }
        _ => {}
    }
}

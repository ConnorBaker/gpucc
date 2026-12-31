//! Overload Resolution, `libstdc++` Type-Trait Intrinsics & Itanium Mangling Bridge.

use std::collections::HashMap;

use crate::algebra::ComputeBackend;
use crate::hir::{ExecSpace, HirExternFunc, HirTypeTable, SymLinkage, TypeId};
use crate::itanium_mangle::{
    mangle_function, BuiltinType, CtorVariant, DtorVariant, MangleFuncDecl, MangleTemplateArg,
    MangleType, NameSegment,
};

use super::ast::*;
use super::templates::{
    common_cxx_numeric_type, is_numeric_or_unscoped_enum, strip_ref_const_for_deduction,
};
use super::types::*;

impl<B: ComputeBackend + Clone> CxxCompiler<B> {
    pub(super) fn compute_param_abi(&mut self, ty: &CxxType, is_global_kernel: bool) -> ParamAbi {
        if ty.is_ref() {
            let hty = ty.to_hir_type(&mut self.types, &self.classes, &self.enums);
            return ParamAbi::Scalar(hty);
        }
        if let CxxType::Class(cid) = *ty.unqualified() {
            let struct_ty = self.classes[cid.0 as usize].hir_ty;
            if is_global_kernel {
                return ParamAbi::TrivialByValStruct(struct_ty);
            }
            if self.class_nontrivial_for_calls(cid) {
                return ParamAbi::IndirectStruct { struct_ty };
            }
            return ParamAbi::TrivialByValStruct(struct_ty);
        }
        let hty = ty.to_hir_type(&mut self.types, &self.classes, &self.enums);
        ParamAbi::Scalar(hty)
    }

    pub(super) fn compute_ret_abi(&mut self, ty: &CxxType) -> RetAbi {
        if ty.is_void() {
            return RetAbi::Void;
        }
        if ty.is_ref() {
            let hty = ty.to_hir_type(&mut self.types, &self.classes, &self.enums);
            return RetAbi::Scalar(hty);
        }
        if let CxxType::Class(cid) = *ty.unqualified() {
            let cls = &self.classes[cid.0 as usize];
            let struct_ty = cls.hir_ty;
            let sid = cls.struct_id;
            let nontrivial = self.class_nontrivial_for_calls(cid);
            if !nontrivial && self.types.classify_small_struct_ret(sid).is_some() {
                return RetAbi::RegStruct { struct_ty };
            }
            return RetAbi::SretPtr { struct_ty };
        }
        let hty = ty.to_hir_type(&mut self.types, &self.classes, &self.enums);
        RetAbi::Scalar(hty)
    }



    /// Build `MangleType` for a function template signature, preserving `T_` / `T0_` / `DpT_`
    /// for the function template's own template parameters per Itanium C++ ABI §5.1.8!
    pub(super) fn type_expr_to_fn_template_mangle_type(
        &mut self,
        texpr: &CxxTypeExpr,
        fn_tparams: &[CxxTemplateParam],
        is_param_pack: bool,
        ns: &[String],
        cur_class: Option<ClassId>,
        full_env: &TemplateSubstEnv,
    ) -> Result<MangleType, String> {
        let inner = self.type_expr_to_fn_template_mangle_inner(
            texpr, fn_tparams, ns, cur_class, full_env,
        )?;
        if is_param_pack && !matches!(inner, MangleType::PackExpansion(_)) {
            Ok(MangleType::PackExpansion(Box::new(inner)))
        } else {
            Ok(inner)
        }
    }

    pub(super) fn type_expr_to_fn_template_mangle_inner(
        &mut self,
        texpr: &CxxTypeExpr,
        fn_tparams: &[CxxTemplateParam],
        ns: &[String],
        cur_class: Option<ClassId>,
        full_env: &TemplateSubstEnv,
    ) -> Result<MangleType, String> {
        match texpr {
            CxxTypeExpr::Auto => Ok(MangleType::Builtin(BuiltinType::Auto)),
            CxxTypeExpr::Builtin(b) => Ok(MangleType::Builtin(*b)),
            CxxTypeExpr::Const(i) => Ok(MangleType::Const(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::Volatile(i) => Ok(MangleType::Volatile(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::Ptr(i) | CxxTypeExpr::Array(i, _) => Ok(MangleType::Ptr(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::LValueRef(i) => Ok(MangleType::LValueRef(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::RValueRef(i) => Ok(MangleType::RValueRef(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::PackExpand(i) => Ok(MangleType::PackExpansion(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::UnderlyingType(_) | CxxTypeExpr::Decltype(_) => {
                let concrete = self.resolve_type_expr(texpr, ns, cur_class, full_env)?;
                Ok(concrete.to_mangle_type(&self.classes, &self.enums))
            }
            CxxTypeExpr::Named(qn) => {
                if let Some(single) = qn.as_single_ident()
                    && let Some((tp_idx, CxxTemplateParam::Type { .. })) = fn_tparams
                        .iter()
                        .enumerate()
                        .find(|(_, p)| p.name() == single)
                {
                    return Ok(MangleType::TemplateParam(tp_idx as u32));
                }
                if let Some(dep) =
                    self.dependent_class_mangle_type(qn, fn_tparams, ns, cur_class, full_env)?
                {
                    return Ok(dep);
                }
                let concrete = self.resolve_type_expr(texpr, ns, cur_class, full_env)?;
                Ok(concrete.to_mangle_type(&self.classes, &self.enums))
            }
        }
    }

    pub(super) fn fn_tparam_index(
        fn_tparams: &[CxxTemplateParam],
        name: &str,
    ) -> Option<(u32, bool)> {
        fn_tparams
            .iter()
            .enumerate()
            .find(|(_, p)| p.name() == name)
            .map(|(i, p)| (i as u32, matches!(p, CxxTemplateParam::Type { .. })))
    }

    pub(super) fn type_expr_mentions_fn_tparam(
        texpr: &CxxTypeExpr,
        fn_tparams: &[CxxTemplateParam],
    ) -> bool {
        match texpr {
            CxxTypeExpr::Builtin(_) | CxxTypeExpr::Auto | CxxTypeExpr::Decltype(_) => false,
            CxxTypeExpr::Const(i)
            | CxxTypeExpr::Volatile(i)
            | CxxTypeExpr::Ptr(i)
            | CxxTypeExpr::LValueRef(i)
            | CxxTypeExpr::RValueRef(i)
            | CxxTypeExpr::Array(i, _)
            | CxxTypeExpr::PackExpand(i)
            | CxxTypeExpr::UnderlyingType(i) => Self::type_expr_mentions_fn_tparam(i, fn_tparams),
            CxxTypeExpr::Named(qn) => {
                if let Some(single) = qn.as_single_ident()
                    && Self::fn_tparam_index(fn_tparams, single).is_some()
                {
                    return true;
                }
                qn.segments.iter().any(|(_, targs)| {
                    targs.as_ref().is_some_and(|ta| {
                        ta.iter()
                            .any(|a| Self::targ_expr_mentions_fn_tparam(a, fn_tparams))
                    })
                })
            }
        }
    }

    pub(super) fn targ_expr_mentions_fn_tparam(
        arg: &CxxTemplateArgExpr,
        fn_tparams: &[CxxTemplateParam],
    ) -> bool {
        match arg {
            CxxTemplateArgExpr::Type(te) => Self::type_expr_mentions_fn_tparam(te, fn_tparams),
            CxxTemplateArgExpr::Expr(CxxExpr::Name(qn)) => qn
                .as_single_ident()
                .is_some_and(|s| Self::fn_tparam_index(fn_tparams, s).is_some()),
            CxxTemplateArgExpr::Expr(_) => false,
            CxxTemplateArgExpr::PackExpand(inner) => {
                Self::targ_expr_mentions_fn_tparam(inner, fn_tparams)
            }
        }
    }

    pub(super) fn dependent_class_mangle_type(
        &mut self,
        qn: &CxxQualName,
        fn_tparams: &[CxxTemplateParam],
        ns: &[String],
        cur_class: Option<ClassId>,
        full_env: &TemplateSubstEnv,
    ) -> Result<Option<MangleType>, String> {
        let Some((last_name, Some(raw_targs))) = qn.segments.last() else {
            return Ok(None);
        };
        if qn.segments[..qn.segments.len() - 1]
            .iter()
            .any(|(_, ta)| ta.is_some())
        {
            return Ok(None);
        }
        if !raw_targs
            .iter()
            .any(|a| Self::targ_expr_mentions_fn_tparam(a, fn_tparams))
        {
            return Ok(None);
        }
        let Some(fq_cls) = self.resolve_class_group_fq(ns, qn, qn.segments.len()) else {
            return Ok(None);
        };
        let group = self.class_groups.get(&fq_cls).cloned().unwrap_or_default();
        let Some(primary_idx) = group
            .iter()
            .copied()
            .find(|&i| self.class_asts[i].spec_pattern.is_none())
        else {
            return Ok(None);
        };
        let primary_ns = self.class_asts[primary_idx].ns_path.clone();
        let primary_params = self.class_asts[primary_idx].tparams.clone();
        if raw_targs.len() > primary_params.len() || primary_params.iter().any(|p| p.is_pack()) {
            return Ok(None);
        }

        let mut margs = Vec::with_capacity(raw_targs.len());
        for (arg, param) in raw_targs.iter().zip(primary_params.iter()) {
            let bare_name = match arg {
                CxxTemplateArgExpr::Type(CxxTypeExpr::Named(aqn)) => aqn.as_single_ident(),
                CxxTemplateArgExpr::Expr(CxxExpr::Name(aqn)) => aqn.as_single_ident(),
                _ => None,
            };
            let bare_param = bare_name.and_then(|n| Self::fn_tparam_index(fn_tparams, n));
            let marg = match (arg, param, bare_param) {
                (_, CxxTemplateParam::NonType { .. }, Some((idx, false))) => {
                    MangleTemplateArg::TemplateParamExpr(idx)
                }
                (CxxTemplateArgExpr::Type(te), CxxTemplateParam::Type { .. }, _) => {
                    MangleTemplateArg::Type(self.type_expr_to_fn_template_mangle_inner(
                        te, fn_tparams, ns, cur_class, full_env,
                    )?)
                }
                (_, CxxTemplateParam::NonType { .. }, None)
                    if !Self::targ_expr_mentions_fn_tparam(arg, fn_tparams) =>
                {
                    let concrete = self.resolve_concrete_template_args(
                        std::slice::from_ref(arg),
                        Some(std::slice::from_ref(param)),
                        ns,
                        cur_class,
                        full_env,
                    )?;
                    match concrete.first() {
                        Some(c) => c.to_mangle_arg(&self.classes, &self.enums),
                        None => return Ok(None),
                    }
                }
                _ => return Ok(None),
            };
            margs.push(marg);
        }

        let mut segs: Vec<NameSegment> = primary_ns
            .iter()
            .map(|s| NameSegment::ident(s.clone()))
            .collect();
        segs.push(NameSegment::ident_with_targs(last_name.clone(), margs));
        Ok(Some(MangleType::Named(segs)))
    }

    /// Instantiate or fetch a `FuncInstance` for `func_asts[ast_idx]`, queuing its body for HIR lowering.
    pub(super) fn get_or_queue_func_instance(
        &mut self,
        ast_idx: usize,
        enclosing_class: Option<ClassId>,
        fn_targs: &[ConcreteTemplateArg],
    ) -> Result<FuncInstanceId, String> {
        let what = self.func_asts[ast_idx].name.clone();
        self.enter_instantiation(&what)?;
        let res = self.get_or_queue_func_instance_inner(ast_idx, enclosing_class, fn_targs);
        self.inst_nest_depth -= 1;
        res
    }

    pub(super) fn get_or_queue_func_instance_inner(
        &mut self,
        ast_idx: usize,
        enclosing_class: Option<ClassId>,
        fn_targs: &[ConcreteTemplateArg],
    ) -> Result<FuncInstanceId, String> {
        let ast = self.func_asts[ast_idx].clone();
        if ast.is_deleted {
            return Err(format!("call to deleted function `{}`", ast.name));
        }

        let mut env = if let Some(cid) = enclosing_class {
            self.classes[cid.0 as usize].subst_env.clone()
        } else {
            TemplateSubstEnv::default()
        };

        let mut complete_fn_targs = fn_targs.to_vec();
        if !ast.tparams.is_empty() && complete_fn_targs.len() < ast.tparams.len() {
            for (tp, arg) in ast.tparams.iter().zip(complete_fn_targs.iter()) {
                Self::bind_single_tparam(&mut env, tp, arg);
            }
            for tp in &ast.tparams[complete_fn_targs.len()..] {
                match tp {
                    CxxTemplateParam::Type {
                        default: Some(def_ty),
                        ..
                    } => {
                        let t =
                            self.resolve_type_expr(def_ty, &ast.ns_path, enclosing_class, &env)?;
                        let ca = ConcreteTemplateArg::Type(t);
                        Self::bind_single_tparam(&mut env, tp, &ca);
                        complete_fn_targs.push(ca);
                    }
                    CxxTemplateParam::NonType {
                        ty: p_ty_e,
                        default: Some(def_e),
                        ..
                    } => {
                        let p_ty = self
                            .resolve_type_expr(p_ty_e, &ast.ns_path, enclosing_class, &env)
                            .unwrap_or(CxxType::i32_ty());
                        let bty = match *p_ty.unqualified() {
                            CxxType::Builtin(b) => b,
                            CxxType::Enum(eid) => self.enums[eid.0 as usize].underlying_ty,
                            _ => BuiltinType::Int,
                        };
                        let locals = env.to_constexpr_locals();
                        let v = self
                            .eval_cxx_constexpr(
                                def_e,
                                &ast.ns_path,
                                enclosing_class,
                                &env,
                                &locals,
                            )?
                            .as_i128()?;
                        let ca = ConcreteTemplateArg::Int { ty: bty, val: v };
                        Self::bind_single_tparam(&mut env, tp, &ca);
                        complete_fn_targs.push(ca);
                    }
                    CxxTemplateParam::Type { is_pack: true, .. }
                    | CxxTemplateParam::NonType { is_pack: true, .. } => break,
                    _ => {
                        return Err(format!(
                            "missing template argument `{}` for function `{}`",
                            tp.name(),
                            ast.name
                        ));
                    }
                }
            }
        }
        if !ast.tparams.is_empty() {
            self.bind_template_params_with_packs(&ast.tparams, &complete_fn_targs, &mut env)?;
        }

        let mut param_cxx_tys = Vec::new();
        let mut expanded_param_names = Vec::new();
        for p in &ast.params {
            if p.is_pack {
                let pack_arity = self.determine_param_pack_arity(&p.ty, &env)?;
                let mut pack_var_names = Vec::with_capacity(pack_arity);
                for k in 0..pack_arity {
                    let sub_te = self.subst_type_pack_elem(&p.ty, k, &env);
                    let pty =
                        self.resolve_type_expr(&sub_te, &ast.ns_path, enclosing_class, &env)?;
                    let ename = format!("__pack_{}_{}", p.name, k);
                    param_cxx_tys.push(pty);
                    expanded_param_names.push(ename.clone());
                    pack_var_names.push(ename);
                }
                env.pack_vars.insert(p.name.clone(), pack_var_names);
            } else {
                let pty = self.resolve_type_expr(&p.ty, &ast.ns_path, enclosing_class, &env)?;
                param_cxx_tys.push(pty);
                expanded_param_names.push(p.name.clone());
            }
        }

        let ret_cxx_ty = if matches!(ast.ret_ty, CxxTypeExpr::Auto) {
            let body = ast
                .body
                .as_ref()
                .ok_or_else(|| format!("`auto` function `{}` requires a body", ast.name))?;
            self.deduce_auto_return_type(
                body,
                &expanded_param_names,
                &param_cxx_tys,
                &ast.ns_path,
                enclosing_class,
                &env,
            )?
        } else {
            self.resolve_type_expr(&ast.ret_ty, &ast.ns_path, enclosing_class, &env)?
        };

        // Evaluate optional CUDA `__launch_bounds__(max_threads[, min_blocks])` (supports NTTPs / constexpr!).
        let launch_bounds = if let Some((ref max_e, ref opt_min_e)) = ast.launch_bounds {
            let locals = env.to_constexpr_locals();
            let max_t = self
                .eval_cxx_constexpr(max_e, &ast.ns_path, enclosing_class, &env, &locals)?
                .as_i64()?;
            let min_b = if let Some(min_e) = opt_min_e {
                Some(
                    self.eval_cxx_constexpr(min_e, &ast.ns_path, enclosing_class, &env, &locals)?
                        .as_i64()? as u32,
                )
            } else {
                None
            };
            Some((max_t as u32, min_b))
        } else {
            None
        };

        let (mangled_name, secondary_alias_name) = self.mangle_cxx_func_instance(
            &ast,
            enclosing_class,
            &complete_fn_targs,
            &ret_cxx_ty,
            &param_cxx_tys,
            &env,
        )?;

        if let Some(&existing) = self.func_inst_by_key.get(&mangled_name) {
            if !self.func_instances[existing.0 as usize].has_body && ast.body.is_some() {
                self.func_instances[existing.0 as usize].ast_idx = ast_idx;
                self.func_instances[existing.0 as usize].has_body = true;
                self.pending_func_queue.push(existing);
            }
            return Ok(existing);
        }

        let is_template_inst = !ast.tparams.is_empty()
            || enclosing_class
                .map(|cid| self.classes[cid.0 as usize].targs.is_some())
                .unwrap_or(false);

        let linkage = if ast.is_static {
            SymLinkage::Local
        } else if is_template_inst {
            SymLinkage::Weak
        } else {
            SymLinkage::Global
        };

        let has_this = enclosing_class.is_some() && !ast.is_static;
        let this_hir_ty = if let Some(cid) = enclosing_class.filter(|_| has_this) {
            let s_ty = self.classes[cid.0 as usize].hir_ty;
            Some(self.types.intern_ptr(s_ty))
        } else {
            None
        };

        let is_kernel = ast.exec_space == ExecSpace::GlobalKernel;
        let ret_abi = self.compute_ret_abi(&ret_cxx_ty);
        let mut param_abis = Vec::with_capacity(param_cxx_tys.len());
        for pty in &param_cxx_tys {
            param_abis.push(self.compute_param_abi(pty, is_kernel));
        }

        if is_template_inst && ast.body.is_some() {
            self.unique_template_insts.push(mangled_name.clone());
        }

        let inst_depth = self.lowering_inst_depth.map_or(0, |d| d + 1);
        if inst_depth > MAX_TEMPLATE_INSTANTIATION_DEPTH {
            return Err(format!(
                "template instantiation depth exceeds maximum of {MAX_TEMPLATE_INSTANTIATION_DEPTH} while instantiating `{}`",
                ast.name
            ));
        }

        let fid = FuncInstanceId(self.func_instances.len() as u32);
        self.func_instances.push(FuncInstance {
            ast_idx,
            enclosing_class,
            mangled_name: mangled_name.clone(),
            secondary_alias_name,
            exec_space: ast.exec_space,
            has_explicit_exec_space: ast.has_explicit_exec_space,
            launch_bounds,
            linkage,
            has_this,
            is_const_method: ast.is_const_method,
            vtable_slot_idx: None,
            ret_cxx_ty,
            param_cxx_tys,
            expanded_param_names,
            ret_abi,
            this_hir_ty,
            param_abis,
            subst_env: env,
            has_body: ast.body.is_some(),
            inst_depth,
        });
        self.func_inst_by_key.insert(mangled_name.clone(), fid);

        if ast.body.is_some() {
            self.pending_func_queue.push(fid);
        } else if !ast.is_pure_virtual && !self.seen_externs.contains(&mangled_name) {
            self.seen_externs.insert(mangled_name.clone());
            let (hir_ret, hir_params) = self.build_hir_signature_types(fid);
            self.extern_funcs.push(HirExternFunc {
                name: mangled_name,
                exec_space: ast.exec_space,
                ret_ty: hir_ret,
                param_tys: hir_params,
                variadic: false,
            });
        }

        Ok(fid)
    }

    pub(super) fn build_hir_signature_types(
        &mut self,
        fid: FuncInstanceId,
    ) -> (TypeId, Vec<TypeId>) {
        let fi = self.func_instances[fid.0 as usize].clone();
        let mut params = Vec::new();
        let ret_ty = match fi.ret_abi {
            RetAbi::Void => HirTypeTable::VOID,
            RetAbi::Scalar(t) => t,
            RetAbi::RegStruct { struct_ty } => struct_ty,
            RetAbi::SretPtr { struct_ty } => {
                let pty = self.types.intern_ptr(struct_ty);
                params.push(pty);
                pty
            }
        };
        if let Some(this_ty) = fi.this_hir_ty {
            params.push(this_ty);
        }
        for pabi in &fi.param_abis {
            match *pabi {
                ParamAbi::Scalar(t) | ParamAbi::TrivialByValStruct(t) => params.push(t),
                ParamAbi::IndirectStruct { struct_ty } => {
                    params.push(self.types.intern_ptr(struct_ty));
                }
            }
        }
        (ret_ty, params)
    }

    pub(super) fn determine_param_pack_arity(
        &self,
        ty: &CxxTypeExpr,
        env: &TemplateSubstEnv,
    ) -> Result<usize, String> {
        match ty {
            CxxTypeExpr::Named(qn) => {
                if let Some(s) = qn.as_single_ident()
                    && let Some(ts) = env.type_packs.get(s)
                {
                    return Ok(ts.len());
                }
                for (_, ta) in &qn.segments {
                    if let Some(list) = ta {
                        for a in list {
                            if let CxxTemplateArgExpr::Type(sub) = a
                                && let Ok(n) = self.determine_param_pack_arity(sub, env)
                            {
                                return Ok(n);
                            }
                        }
                    }
                }
                Err("parameter pack does not reference a template type pack".to_string())
            }
            CxxTypeExpr::Const(i)
            | CxxTypeExpr::Volatile(i)
            | CxxTypeExpr::Ptr(i)
            | CxxTypeExpr::LValueRef(i)
            | CxxTypeExpr::RValueRef(i)
            | CxxTypeExpr::Array(i, _)
            | CxxTypeExpr::PackExpand(i)
            | CxxTypeExpr::UnderlyingType(i) => self.determine_param_pack_arity(i, env),
            _ => Err("parameter pack does not reference a template type pack".to_string()),
        }
    }

    pub(super) fn mangle_cxx_func_instance(
        &mut self,
        ast: &CxxFuncAst,
        enclosing_class: Option<ClassId>,
        complete_fn_targs: &[ConcreteTemplateArg],
        ret_cxx_ty: &CxxType,
        param_cxx_tys: &[CxxType],
        env: &TemplateSubstEnv,
    ) -> Result<(String, Option<String>), String> {
        let mut prefix_segs: Vec<NameSegment> = if let Some(cid) = enclosing_class {
            self.classes[cid.0 as usize].mangle_segments(&self.classes, &self.enums)
        } else {
            ast.ns_path
                .iter()
                .map(|s| NameSegment::ident(s.clone()))
                .collect()
        };

        let fn_mangle_targs: Option<Vec<MangleTemplateArg>> = if !ast.tparams.is_empty() {
            let mut margs = Vec::new();
            let mut ai = 0usize;
            for (pi, tp) in ast.tparams.iter().enumerate() {
                if tp.is_pack() {
                    let rem = ast.tparams.len() - 1 - pi;
                    let pack_end = complete_fn_targs.len() - rem;
                    let pack_items: Vec<MangleTemplateArg> = complete_fn_targs[ai..pack_end]
                        .iter()
                        .map(|a| a.to_mangle_arg(&self.classes, &self.enums))
                        .collect();
                    margs.push(MangleTemplateArg::Pack(pack_items));
                    ai = pack_end;
                } else {
                    margs.push(complete_fn_targs[ai].to_mangle_arg(&self.classes, &self.enums));
                    ai += 1;
                }
            }
            Some(margs)
        } else {
            None
        };

        let (m_ret_ty, m_param_tys) = if !ast.tparams.is_empty() {
            let r = self.type_expr_to_fn_template_mangle_type(
                &ast.ret_ty,
                &ast.tparams,
                false,
                &ast.ns_path,
                enclosing_class,
                env,
            )?;
            let mut ps = Vec::with_capacity(ast.params.len());
            for p in &ast.params {
                ps.push(self.type_expr_to_fn_template_mangle_type(
                    &p.ty,
                    &ast.tparams,
                    p.is_pack,
                    &ast.ns_path,
                    enclosing_class,
                    env,
                )?);
            }
            (Some(r), ps)
        } else {
            let ps: Vec<MangleType> = param_cxx_tys
                .iter()
                .map(|t| t.to_mangle_type(&self.classes, &self.enums))
                .collect();
            (
                Some(ret_cxx_ty.to_mangle_type(&self.classes, &self.enums)),
                ps,
            )
        };

        let make_decl = |last_seg: NameSegment| MangleFuncDecl {
            linkage: ast.linkage,
            path: {
                let mut p = prefix_segs.clone();
                p.push(last_seg);
                p
            },
            is_const_method: ast.is_const_method,
            is_volatile_method: false,
            ret_ty: m_ret_ty.clone(),
            param_tys: m_param_tys.clone(),
        };

        match &ast.special {
            FuncSpecialKind::Constructor { .. } => {
                let mut seg1 = NameSegment::ctor(CtorVariant::Complete);
                seg1.template_args = fn_mangle_targs.clone();
                let mut seg2 = NameSegment::ctor(CtorVariant::Base);
                seg2.template_args = fn_mangle_targs;
                let c1 = mangle_function(&make_decl(seg1));
                let c2 = mangle_function(&make_decl(seg2));
                Ok((c1, Some(c2)))
            }
            FuncSpecialKind::Destructor => {
                let d1 = mangle_function(&make_decl(NameSegment::dtor(DtorVariant::Complete)));
                let d2 = mangle_function(&make_decl(NameSegment::dtor(DtorVariant::Base)));
                Ok((d1, Some(d2)))
            }
            FuncSpecialKind::Operator(opk) => {
                let mut seg = NameSegment::operator(*opk);
                seg.template_args = fn_mangle_targs;
                let m = mangle_function(&make_decl(seg));
                Ok((m, None))
            }
            FuncSpecialKind::Normal => {
                prefix_segs.push(NameSegment {
                    name: crate::itanium_mangle::UnqualifiedName::Identifier(ast.name.clone()),
                    template_args: fn_mangle_targs,
                });
                let m = mangle_function(&MangleFuncDecl {
                    linkage: ast.linkage,
                    path: prefix_segs,
                    is_const_method: ast.is_const_method,
                    is_volatile_method: false,
                    ret_ty: m_ret_ty,
                    param_tys: m_param_tys,
                });
                Ok((m, None))
            }
        }
    }

    // --- `auto` Return Type Deduction ---

    pub(super) fn deduce_auto_return_type(
        &mut self,
        stmts: &[CxxStmt],
        param_names: &[String],
        param_tys: &[CxxType],
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<CxxType, String> {
        let mut local_tys: HashMap<String, CxxType> = HashMap::new();
        let mut walk_cls = cur_class;
        while let Some(cid) = walk_cls {
            let fields = self.classes[cid.0 as usize].fields.clone();
            for (fname, fty, _) in fields {
                local_tys.entry(fname).or_insert(fty);
            }
            walk_cls = self.classes[cid.0 as usize].base_class;
        }
        for (pname, pty) in param_names.iter().zip(param_tys.iter()) {
            local_tys.insert(pname.clone(), pty.decay());
        }
        if let Some(deduced) =
            self.deduce_return_in_stmts(stmts, &mut local_tys, ns, cur_class, env)?
        {
            Ok(deduced)
        } else {
            Ok(CxxType::void())
        }
    }

    pub(super) fn deduce_return_in_stmts(
        &mut self,
        stmts: &[CxxStmt],
        local_tys: &mut HashMap<String, CxxType>,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<Option<CxxType>, String> {
        for st in stmts {
            match st {
                CxxStmt::Return(None) => return Ok(Some(CxxType::void())),
                CxxStmt::Return(Some(e)) => {
                    let t = self.infer_expr_type_light(e, local_tys, ns, cur_class, env)?;
                    return Ok(Some(t.decay()));
                }
                CxxStmt::VarDecl { ty, name, init, .. } => {
                    let vty = if matches!(ty, CxxTypeExpr::Auto) {
                        match init {
                            VarInit::Copy(e) => self
                                .infer_expr_type_light(e, local_tys, ns, cur_class, env)?
                                .decay(),
                            _ => CxxType::i32_ty(),
                        }
                    } else {
                        self.resolve_type_expr(ty, ns, cur_class, env)
                            .unwrap_or_else(|_| CxxType::i32_ty())
                            .decay()
                    };
                    local_tys.insert(name.clone(), vty);
                }
                CxxStmt::Block(inner) => {
                    let mut sub = local_tys.clone();
                    if let Some(r) =
                        self.deduce_return_in_stmts(inner, &mut sub, ns, cur_class, env)?
                    {
                        return Ok(Some(r));
                    }
                }
                CxxStmt::If {
                    is_constexpr,
                    cond,
                    then_branch,
                    else_branch,
                } => {
                    if *is_constexpr {
                        let locals = env.to_constexpr_locals();
                        let take_then = self
                            .eval_cxx_constexpr(cond, ns, cur_class, env, &locals)?
                            .as_bool()?;
                        if take_then {
                            let mut sub = local_tys.clone();
                            if let Some(r) = self.deduce_return_in_stmts(
                                std::slice::from_ref(then_branch.as_ref()),
                                &mut sub,
                                ns,
                                cur_class,
                                env,
                            )? {
                                return Ok(Some(r));
                            }
                        } else if let Some(eb) = else_branch {
                            let mut sub = local_tys.clone();
                            if let Some(r) = self.deduce_return_in_stmts(
                                std::slice::from_ref(eb.as_ref()),
                                &mut sub,
                                ns,
                                cur_class,
                                env,
                            )? {
                                return Ok(Some(r));
                            }
                        }
                    } else {
                        let mut sub = local_tys.clone();
                        if let Some(r) = self.deduce_return_in_stmts(
                            std::slice::from_ref(then_branch.as_ref()),
                            &mut sub,
                            ns,
                            cur_class,
                            env,
                        )? {
                            return Ok(Some(r));
                        }
                        if let Some(eb) = else_branch {
                            let mut sub2 = local_tys.clone();
                            if let Some(r) = self.deduce_return_in_stmts(
                                std::slice::from_ref(eb.as_ref()),
                                &mut sub2,
                                ns,
                                cur_class,
                                env,
                            )? {
                                return Ok(Some(r));
                            }
                        }
                    }
                }
                CxxStmt::While { body, .. }
                | CxxStmt::DoWhile { body, .. }
                | CxxStmt::For { body, .. } => {
                    let mut sub = local_tys.clone();
                    if let Some(r) = self.deduce_return_in_stmts(
                        std::slice::from_ref(body.as_ref()),
                        &mut sub,
                        ns,
                        cur_class,
                        env,
                    )? {
                        return Ok(Some(r));
                    }
                }
                _ => {}
            }
        }
        Ok(None)
    }

    pub(super) fn infer_expr_type_light(
        &mut self,
        expr: &CxxExpr,
        local_tys: &HashMap<String, CxxType>,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<CxxType, String> {
        match expr {
            CxxExpr::IntLit { builtin, .. } => Ok(CxxType::Builtin(*builtin)),
            CxxExpr::FloatLit(_) => Ok(CxxType::Builtin(BuiltinType::Float)),
            CxxExpr::Float64Lit(_) => Ok(CxxType::Builtin(BuiltinType::Double)),
            CxxExpr::BoolLit(_)
            | CxxExpr::TypeTrait { .. }
            | CxxExpr::NoexceptExpr(_)
            | CxxExpr::IsConstantEvaluated => Ok(CxxType::bool_ty()),
            CxxExpr::CharLit(_) => Ok(CxxType::Builtin(BuiltinType::Char)),
            CxxExpr::StringLit(_) => Ok(CxxType::Ptr(Box::new(CxxType::Const(Box::new(
                CxxType::Builtin(BuiltinType::Char),
            ))))),
            CxxExpr::Nullptr => Ok(CxxType::Builtin(BuiltinType::Nullptr)),
            CxxExpr::SizeofPack(_)
            | CxxExpr::SizeofType(_)
            | CxxExpr::SizeofExpr(_)
            | CxxExpr::AlignofType(_)
            | CxxExpr::AlignofExpr(_) => Ok(CxxType::Builtin(BuiltinType::ULong)),
            CxxExpr::Cast { ty, .. } | CxxExpr::Construct { ty, .. } => {
                self.resolve_type_expr(ty, ns, cur_class, env)
            }
            CxxExpr::Name(qn) => {
                if let Some(s) = qn.as_single_ident() {
                    if let Some(t) = local_tys.get(s) {
                        return Ok(t.clone());
                    }
                    if let Some(&(bty, _)) = env.nttps.get(s) {
                        return Ok(CxxType::Builtin(bty));
                    }
                    if let Some(cid) = cur_class
                        && let Some((t, _)) = self.find_static_const_in_hierarchy(cid, s)
                    {
                        return Ok(t);
                    }
                }
                if qn.segments.len() >= 2 {
                    let prefix_len = qn.segments.len() - 1;
                    let prefix_te = CxxTypeExpr::Named(CxxQualName {
                        global_root: qn.global_root,
                        segments: qn.segments[..prefix_len].to_vec(),
                    });
                    if let Ok(pty) = self.resolve_type_expr(&prefix_te, ns, cur_class, env) {
                        let member = &qn.segments.last().unwrap().0;
                        match *pty.unqualified() {
                            CxxType::Class(cid) => {
                                if let Some((t, _)) =
                                    self.find_static_const_in_hierarchy(cid, member)
                                {
                                    return Ok(t);
                                }
                            }
                            CxxType::Enum(eid) => return Ok(CxxType::Enum(eid)),
                            _ => {}
                        }
                    }
                }
                Ok(CxxType::i32_ty())
            }
            CxxExpr::Unary { op, expr: e } => {
                let inner = self.infer_expr_type_light(e, local_tys, ns, cur_class, env)?;
                match op {
                    UnaryOp::LogNot => Ok(CxxType::bool_ty()),
                    UnaryOp::Deref => match inner.non_ref().unqualified() {
                        CxxType::Ptr(p) => Ok((**p).clone()),
                        _ => Ok(inner),
                    },
                    UnaryOp::AddrOf => Ok(CxxType::Ptr(Box::new(inner.non_ref().clone()))),
                    _ => Ok(inner),
                }
            }
            CxxExpr::Binary { op, lhs, rhs } => {
                if matches!(
                    op,
                    BinOp::Eq
                        | BinOp::Ne
                        | BinOp::Lt
                        | BinOp::Le
                        | BinOp::Gt
                        | BinOp::Ge
                        | BinOp::LogAnd
                        | BinOp::LogOr
                ) {
                    return Ok(CxxType::bool_ty());
                }
                let lt = self.infer_expr_type_light(lhs, local_tys, ns, cur_class, env)?;
                let rt = self.infer_expr_type_light(rhs, local_tys, ns, cur_class, env)?;
                Ok(common_cxx_numeric_type(&lt, &rt, &self.enums))
            }
            CxxExpr::Ternary { then_e, else_e, .. } => {
                let lt = self.infer_expr_type_light(then_e, local_tys, ns, cur_class, env)?;
                let rt = self.infer_expr_type_light(else_e, local_tys, ns, cur_class, env)?;
                if lt.decay() == rt.decay() {
                    Ok(lt.decay())
                } else {
                    Ok(common_cxx_numeric_type(&lt, &rt, &self.enums))
                }
            }
            CxxExpr::Fold { op, lhs, rhs, .. } => {
                if matches!(op, BinOp::LogAnd | BinOp::LogOr) {
                    return Ok(CxxType::bool_ty());
                }
                let elems = if let Some(r) = rhs {
                    if Self::expr_mentions_pack(lhs, env) {
                        let mut v = self.expand_pack_pattern_expr(lhs, env)?;
                        v.push((**r).clone());
                        v
                    } else {
                        let mut v = vec![(**lhs).clone()];
                        v.extend(self.expand_pack_pattern_expr(r, env)?);
                        v
                    }
                } else {
                    self.expand_pack_pattern_expr(lhs, env)?
                };
                if elems.is_empty() {
                    return Ok(CxxType::i32_ty());
                }
                let mut acc =
                    self.infer_expr_type_light(&elems[0], local_tys, ns, cur_class, env)?;
                for e in &elems[1..] {
                    let t = self.infer_expr_type_light(e, local_tys, ns, cur_class, env)?;
                    acc = common_cxx_numeric_type(&acc, &t, &self.enums);
                }
                Ok(acc)
            }
            CxxExpr::Call { callee, args } => {
                let exp_args = self.expand_call_args(args, env)?;
                let mut arg_tys = Vec::with_capacity(exp_args.len());
                for a in &exp_args {
                    arg_tys.push(self.infer_expr_type_light(a, local_tys, ns, cur_class, env)?);
                }
                if let CxxExpr::Name(qn) = callee.as_ref()
                    && let Ok(fid) =
                        self.resolve_free_or_static_call_constexpr(qn, &arg_tys, ns, cur_class, env)
                {
                    return Ok(self.func_instances[fid.0 as usize].ret_cxx_ty.clone());
                }
                Ok(CxxType::i32_ty())
            }
            _ => Ok(CxxType::i32_ty()),
        }
    }

    // --- Function & Method Overload + Template Deduction ---

    pub(super) fn conversion_cost(
        &self,
        from_ty: &CxxType,
        from_is_lval: bool,
        to_ty: &CxxType,
    ) -> Option<u32> {
        let from_d = from_ty.decay();
        let to_d = to_ty.decay();

        // Reference parameter binding rules (`T&`, `const T&`, `T&&`)
        if let CxxType::LValueRef(inner_to) = to_ty {
            let to_is_const = inner_to.is_const_qualified();
            let to_is_vol = inner_to.is_volatile_qualified();
            let target_base = inner_to.unqualified();
            let from_is_const = from_ty.non_ref().is_const_qualified();
            let from_is_vol = from_ty.non_ref().is_volatile_qualified();
            if from_is_vol && !to_is_vol {
                return None;
            }
            if !to_is_const {
                if !from_is_lval || from_is_const {
                    return None;
                }
                if &from_d == target_base {
                    return Some(0);
                }
                if let (CxxType::Class(fcid), CxxType::Class(tcid)) = (&from_d, target_base)
                    && self.is_same_or_base_of(*tcid, *fcid)
                {
                    return Some(1);
                }
                return None;
            } else {
                if &from_d == target_base {
                    return Some(if from_is_lval { 0 } else { 1 });
                }
                if let (CxxType::Class(fcid), CxxType::Class(tcid)) = (&from_d, target_base)
                    && self.is_same_or_base_of(*tcid, *fcid)
                {
                    return Some(if from_is_lval { 1 } else { 2 });
                }
                if is_numeric_or_unscoped_enum(&from_d, &self.enums)
                    && is_numeric_or_unscoped_enum(target_base, &self.enums)
                    && !matches!(target_base, CxxType::Enum(_))
                {
                    return Some(3);
                }
                return None;
            }
        }
        if let CxxType::RValueRef(inner_to) = to_ty {
            if from_is_lval {
                return None;
            }
            let to_is_const = inner_to.is_const_qualified();
            let to_is_vol = inner_to.is_volatile_qualified();
            let from_is_const = from_ty.non_ref().is_const_qualified();
            let from_is_vol = from_ty.non_ref().is_volatile_qualified();
            if (from_is_const && !to_is_const) || (from_is_vol && !to_is_vol) {
                return None;
            }
            let target_base = inner_to.unqualified();
            if &from_d == target_base {
                return Some(0);
            }
            if let (CxxType::Class(fcid), CxxType::Class(tcid)) = (&from_d, target_base)
                && self.is_same_or_base_of(*tcid, *fcid)
            {
                return Some(1);
            }
            if is_numeric_or_unscoped_enum(&from_d, &self.enums)
                && is_numeric_or_unscoped_enum(target_base, &self.enums)
                && !matches!(target_base, CxxType::Enum(_))
            {
                return Some(3);
            }
            return None;
        }

        // By-value parameter matching
        if from_d == to_d {
            return Some(0);
        }

        // Derived-by-value to Base-by-value slicing conversion
        if let (CxxType::Class(fcid), CxxType::Class(tcid)) = (&from_d, &to_d)
            && self.is_same_or_base_of(*tcid, *fcid)
        {
            return Some(2);
        }

        // Pointer conversions (`nullptr` -> `T*`, `T*` -> `const T*`, `Derived*` -> `[const] Base*`, `T*` -> `void*`)
        if let CxxType::Ptr(to_inner) = &to_d {
            if matches!(from_d, CxxType::Builtin(BuiltinType::Nullptr)) {
                return Some(1);
            }
            if let CxxType::Ptr(from_inner) = &from_d {
                let cv_ok = (!from_inner.is_const_qualified() || to_inner.is_const_qualified())
                    && (!from_inner.is_volatile_qualified() || to_inner.is_volatile_qualified());
                if !cv_ok {
                    return None;
                }
                if from_inner.unqualified() == to_inner.unqualified() {
                    return Some(1);
                }
                if let (CxxType::Class(fcid), CxxType::Class(tcid)) =
                    (from_inner.unqualified(), to_inner.unqualified())
                    && self.is_same_or_base_of(*tcid, *fcid)
                {
                    return Some(1);
                }
                if to_inner.is_void() {
                    return Some(2);
                }
            }
            return None;
        }

        // Numeric promotions & standard conversions (unscoped `enum` converts to integer, NOT vice-versa!)
        if is_numeric_or_unscoped_enum(&from_d, &self.enums)
            && is_numeric_or_unscoped_enum(&to_d, &self.enums)
            && !matches!(to_d, CxxType::Enum(_))
        {
            if !from_d.is_float() && !to_d.is_float() {
                return Some(2);
            }
            return Some(3);
        }

        None
    }

    pub(super) fn resolve_free_or_static_call_constexpr(
        &mut self,
        qn: &CxxQualName,
        arg_tys: &[CxxType],
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<FuncInstanceId, String> {
        let lval_flags = vec![true; arg_tys.len()];
        self.resolve_free_or_static_call(
            qn,
            arg_tys,
            &lval_flags,
            caller_ns,
            caller_class,
            caller_env,
        )
    }

    pub(super) fn resolve_free_or_static_call(
        &mut self,
        qn: &CxxQualName,
        arg_tys: &[CxxType],
        arg_is_lval: &[bool],
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<FuncInstanceId, String> {
        if qn.segments.len() >= 2 {
            let prefix_len = qn.segments.len() - 1;
            let prefix_te = CxxTypeExpr::Named(CxxQualName {
                global_root: qn.global_root,
                segments: qn.segments[..prefix_len].to_vec(),
            });
            match self.resolve_type_expr(&prefix_te, caller_ns, caller_class, caller_env) {
                Ok(prefix_ty) => {
                    if let CxxType::Class(cid) = *prefix_ty.unqualified() {
                        let (mname, m_targs) = &qn.segments[prefix_len];
                        return self.resolve_method_call_with_lvals(
                            cid,
                            mname,
                            m_targs.as_deref(),
                            arg_tys,
                            arg_is_lval,
                            true,
                            caller_ns,
                            caller_class,
                            caller_env,
                        );
                    }
                }
                Err(e) => {
                    let prefix_rel = qn.segments[..prefix_len]
                        .iter()
                        .map(|(s, _)| s.as_str())
                        .collect::<Vec<_>>()
                        .join("::");
                    let is_known_alias = self
                        .search_namespaces(caller_ns)
                        .into_iter()
                        .any(|p| {
                            let cand = super::cursor::join_ns_name(&p, &prefix_rel);
                            self.alias_asts.contains_key(&cand)
                        });
                    if is_known_alias
                        || self
                            .resolve_class_group_fq(caller_ns, qn, prefix_len)
                            .is_some()
                    {
                        return Err(e);
                    }
                }
            }
        }

        let (fn_short, explicit_raw_targs) = qn.segments.last().unwrap();
        let req_ns_prefix: Option<Vec<String>> = if qn.segments.len() > 1 {
            Some(
                qn.segments[..qn.segments.len() - 1]
                    .iter()
                    .map(|(s, _)| s.clone())
                    .collect(),
            )
        } else if qn.global_root {
            Some(Vec::new())
        } else {
            None
        };

        let candidate_indices: Vec<usize> = self
            .func_by_short_name
            .get(fn_short)
            .cloned()
            .unwrap_or_default();
        if candidate_indices.is_empty() {
            let fmt_qn = qn
                .segments
                .iter()
                .map(|(s, _)| s.as_str())
                .collect::<Vec<_>>()
                .join("::");
            return Err(format!(
                "no matching C++ function overload for `{fmt_qn}` with {} arguments",
                arg_tys.len()
            ));
        }

        let allowed_namespaces: Vec<Vec<String>> = if let Some(req) = req_ns_prefix {
            if qn.global_root {
                vec![req]
            } else {
                let mut v = Vec::new();
                for pfx in self.search_namespaces(caller_ns) {
                    let mut combined = pfx;
                    combined.extend(req.iter().cloned());
                    v.push(combined);
                }
                v
            }
        } else {
            self.search_namespaces(caller_ns)
        };

        self.pick_best_overload(
            &candidate_indices,
            None,
            Some(&allowed_namespaces),
            explicit_raw_targs.as_deref(),
            arg_tys,
            arg_is_lval,
            true,
            caller_ns,
            caller_class,
            caller_env,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_method_call(
        &mut self,
        cid: ClassId,
        method_name: &str,
        explicit_raw_targs: Option<&[CxxTemplateArgExpr]>,
        arg_tys: &[CxxType],
        obj_allows_nonconst: bool,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<FuncInstanceId, String> {
        let lvals = vec![true; arg_tys.len()];
        self.resolve_method_call_with_lvals(
            cid,
            method_name,
            explicit_raw_targs,
            arg_tys,
            &lvals,
            obj_allows_nonconst,
            caller_ns,
            caller_class,
            caller_env,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_method_call_with_lvals(
        &mut self,
        cid: ClassId,
        method_name: &str,
        explicit_raw_targs: Option<&[CxxTemplateArgExpr]>,
        arg_tys: &[CxxType],
        arg_is_lval: &[bool],
        obj_allows_nonconst: bool,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<FuncInstanceId, String> {
        // Walk `cid -> base_class`: per C++ name lookup, the first class in the inheritance chain
        // declaring `method_name` forms the overload set (derived methods hide base methods of the same name).
        let mut cur = Some(cid);
        while let Some(owner_cid) = cur {
            let method_ids = self.classes[owner_cid.0 as usize].method_ast_ids.clone();
            let has_name_at_level = method_ids.iter().any(|&mid| {
                let m = &self.func_asts[mid];
                m.name == method_name
                    && !matches!(
                        m.special,
                        FuncSpecialKind::Constructor { .. } | FuncSpecialKind::Destructor
                    )
            });
            if has_name_at_level {
                let filtered: Vec<usize> = method_ids
                    .into_iter()
                    .filter(|&mid| {
                        let m = &self.func_asts[mid];
                        m.name == method_name
                            && !matches!(
                                m.special,
                                FuncSpecialKind::Constructor { .. } | FuncSpecialKind::Destructor
                            )
                            && (obj_allows_nonconst || m.is_const_method || m.is_static)
                    })
                    .collect();
                return self.pick_best_overload(
                    &filtered,
                    Some(owner_cid),
                    None,
                    explicit_raw_targs,
                    arg_tys,
                    arg_is_lval,
                    obj_allows_nonconst,
                    caller_ns,
                    caller_class,
                    caller_env,
                );
            }
            cur = self.classes[owner_cid.0 as usize].base_class;
        }
        Err(format!(
            "no method `{method_name}` found on `{}`",
            self.classes[cid.0 as usize].canonical_key
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_constructor_call(
        &mut self,
        cid: ClassId,
        arg_tys: &[CxxType],
        arg_is_lval: &[bool],
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<Option<FuncInstanceId>, String> {
        let method_ids = self.classes[cid.0 as usize].method_ast_ids.clone();
        let ctors: Vec<usize> = method_ids
            .into_iter()
            .filter(|&mid| {
                matches!(
                    self.func_asts[mid].special,
                    FuncSpecialKind::Constructor { .. }
                )
            })
            .collect();
        if ctors.is_empty() {
            return Ok(None);
        }
        let fid = self.pick_best_overload(
            &ctors,
            Some(cid),
            None,
            None,
            arg_tys,
            arg_is_lval,
            true,
            caller_ns,
            caller_class,
            caller_env,
        )?;
        Ok(Some(fid))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn pick_best_overload(
        &mut self,
        candidates: &[usize],
        enclosing_class: Option<ClassId>,
        allowed_ns: Option<&[Vec<String>]>,
        explicit_raw_targs: Option<&[CxxTemplateArgExpr]>,
        arg_tys: &[CxxType],
        arg_is_lval: &[bool],
        _obj_allows_nonconst: bool,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<FuncInstanceId, String> {
        let mut best: Option<((u32, u8, u8), usize, Vec<ConcreteTemplateArg>)> = None;

        for &ast_idx in candidates {
            let ast = self.func_asts[ast_idx].clone();
            if enclosing_class.is_none() && ast.enclosing_class.is_some() {
                continue;
            }
            if let Some(ns_list) = allowed_ns
                && !ns_list.iter().any(|n| n == &ast.ns_path)
            {
                continue;
            }
            if ast.tparams.is_empty() && explicit_raw_targs.is_some() {
                continue;
            }

            let concrete_targs = if !ast.tparams.is_empty() {
                let Some(deduced) = self.try_deduce_func_template_args(
                    &ast,
                    enclosing_class,
                    explicit_raw_targs,
                    arg_tys,
                    caller_ns,
                    caller_class,
                    caller_env,
                ) else {
                    continue;
                };
                deduced
            } else {
                Vec::new()
            };

            let mut env = if let Some(cid) = enclosing_class {
                self.classes[cid.0 as usize].subst_env.clone()
            } else {
                TemplateSubstEnv::default()
            };
            if !ast.tparams.is_empty()
                && self
                    .bind_template_params_with_packs(&ast.tparams, &concrete_targs, &mut env)
                    .is_err()
            {
                continue;
            }

            let mut exp_param_tys = Vec::new();
            let mut ok_params = true;
            for p in &ast.params {
                if p.is_pack {
                    let Ok(arity) = self.determine_param_pack_arity(&p.ty, &env) else {
                        ok_params = false;
                        break;
                    };
                    for k in 0..arity {
                        let sub = self.subst_type_pack_elem(&p.ty, k, &env);
                        let Ok(t) =
                            self.resolve_type_expr(&sub, &ast.ns_path, enclosing_class, &env)
                        else {
                            ok_params = false;
                            break;
                        };
                        exp_param_tys.push(t);
                    }
                } else {
                    let Ok(t) = self.resolve_type_expr(&p.ty, &ast.ns_path, enclosing_class, &env)
                    else {
                        ok_params = false;
                        break;
                    };
                    exp_param_tys.push(t);
                }
            }
            if !ok_params || exp_param_tys.len() != arg_tys.len() {
                continue;
            }

            let mut total_cost = 0u32;
            let mut viable = true;
            for (i, (aty, pty)) in arg_tys.iter().zip(exp_param_tys.iter()).enumerate() {
                let is_lv = arg_is_lval.get(i).copied().unwrap_or(false);
                if let Some(c) = self.conversion_cost(aty, is_lv, pty) {
                    total_cost += c;
                } else {
                    viable = false;
                    break;
                }
            }
            if !viable {
                continue;
            }

            let tmpl_penalty = u8::from(!ast.tparams.is_empty());
            let body_penalty = u8::from(ast.body.is_none() && !ast.is_pure_virtual && !ast.is_deleted);
            let key = (total_cost, tmpl_penalty, body_penalty);
            if best.as_ref().is_none_or(|(bk, _, _)| key < *bk) {
                best = Some((key, ast_idx, concrete_targs));
            }
        }

        let Some((_, best_idx, best_targs)) = best else {
            let sample_name = candidates
                .first()
                .map(|&i| self.func_asts[i].name.as_str())
                .unwrap_or("<unknown>");
            return Err(format!(
                "no matching C++ function overload for `{sample_name}` with {} arguments",
                arg_tys.len()
            ));
        };

        if self.func_asts[best_idx].is_deleted {
            return Err(format!(
                "use of deleted function `{}`",
                self.func_asts[best_idx].name
            ));
        }

        if !self.func_asts[best_idx].tparams.is_empty() {
            self.total_template_calls += 1;
        }
        self.get_or_queue_func_instance(best_idx, enclosing_class, &best_targs)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_deduce_func_template_args(
        &mut self,
        ast: &CxxFuncAst,
        enclosing_class: Option<ClassId>,
        explicit_raw_targs: Option<&[CxxTemplateArgExpr]>,
        arg_tys: &[CxxType],
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Option<Vec<ConcreteTemplateArg>> {
        let explicit_concrete = if let Some(raw) = explicit_raw_targs {
            self.resolve_concrete_template_args(
                raw,
                Some(&ast.tparams),
                caller_ns,
                caller_class,
                caller_env,
            )
            .ok()?
        } else {
            Vec::new()
        };

        let mut env = if let Some(cid) = enclosing_class {
            self.classes[cid.0 as usize].subst_env.clone()
        } else {
            TemplateSubstEnv::default()
        };

        let mut exp_i = 0usize;
        for (pi, tp) in ast.tparams.iter().enumerate() {
            if exp_i >= explicit_concrete.len() {
                break;
            }
            if tp.is_pack() {
                let rem = ast.tparams.len() - 1 - pi;
                if explicit_concrete.len() >= exp_i + rem {
                    let pack_end = explicit_concrete.len() - rem;
                    match tp {
                        CxxTemplateParam::Type { name, .. } => {
                            let mut ts = Vec::new();
                            for item in &explicit_concrete[exp_i..pack_end] {
                                if let ConcreteTemplateArg::Type(t) = item {
                                    ts.push(t.clone());
                                }
                            }
                            env.type_packs.insert(name.clone(), ts);
                        }
                        CxxTemplateParam::NonType { name, .. } => {
                            let mut ns = Vec::new();
                            for item in &explicit_concrete[exp_i..pack_end] {
                                if let ConcreteTemplateArg::Int { ty, val } = item {
                                    ns.push((*ty, *val));
                                }
                            }
                            env.nttp_packs.insert(name.clone(), ns);
                        }
                    }
                    exp_i = pack_end;
                }
            } else {
                Self::bind_single_tparam(&mut env, tp, &explicit_concrete[exp_i]);
                exp_i += 1;
            }
        }

        let mut call_i = 0usize;
        for (pi, pdecl) in ast.params.iter().enumerate() {
            if pdecl.is_pack {
                let rem_params = ast.params.len() - 1 - pi;
                if arg_tys.len() < call_i + rem_params {
                    return None;
                }
                let pack_end = arg_tys.len() - rem_params;
                let slice = &arg_tys[call_i..pack_end];
                if let Some(pack_tp_name) =
                    Self::find_type_pack_name_in_param(&pdecl.ty, &ast.tparams)
                    && !env.type_packs.contains_key(&pack_tp_name)
                {
                    let mut deduced_pack = Vec::with_capacity(slice.len());
                    for actual_arg in slice {
                        let mut tmp = TemplateSubstEnv::default();
                        let single_tp = vec![CxxTemplateParam::Type {
                            name: pack_tp_name.clone(),
                            is_pack: false,
                            default: None,
                        }];
                        let stripped_pat = strip_ref_const_for_deduction(&pdecl.ty, actual_arg);
                        let _ = self.unify_type_pattern(
                            &ast.ns_path,
                            &single_tp,
                            &stripped_pat.0,
                            &stripped_pat.1,
                            &mut tmp,
                        );
                        deduced_pack.push(
                            tmp.types
                                .remove(&pack_tp_name)
                                .unwrap_or_else(|| actual_arg.decay()),
                        );
                    }
                    env.type_packs.insert(pack_tp_name, deduced_pack);
                }
                call_i = pack_end;
            } else {
                if call_i >= arg_tys.len() {
                    if pdecl.default.is_some() {
                        continue;
                    }
                    return None;
                }
                self.deduce_single_param_type(
                    &ast.ns_path,
                    &ast.tparams,
                    &pdecl.ty,
                    &arg_tys[call_i],
                    &mut env,
                );
                call_i += 1;
            }
        }

        let mut out = Vec::new();
        for tp in &ast.tparams {
            match tp {
                CxxTemplateParam::Type {
                    name,
                    is_pack: true,
                    ..
                } => {
                    let ts = env.type_packs.get(name).cloned().unwrap_or_default();
                    for t in ts {
                        out.push(ConcreteTemplateArg::Type(t));
                    }
                }
                CxxTemplateParam::NonType {
                    name,
                    is_pack: true,
                    ..
                } => {
                    let ns = env.nttp_packs.get(name).cloned().unwrap_or_default();
                    for (bty, v) in ns {
                        out.push(ConcreteTemplateArg::Int { ty: bty, val: v });
                    }
                }
                CxxTemplateParam::Type {
                    name,
                    is_pack: false,
                    default,
                } => {
                    if let Some(t) = env.types.get(name).cloned() {
                        out.push(ConcreteTemplateArg::Type(t));
                    } else if let Some(def_ty) = default {
                        let t = self
                            .resolve_type_expr(def_ty, &ast.ns_path, enclosing_class, &env)
                            .ok()?;
                        env.types.insert(name.clone(), t.clone());
                        out.push(ConcreteTemplateArg::Type(t));
                    } else {
                        return None;
                    }
                }
                CxxTemplateParam::NonType {
                    name,
                    ty: p_ty_e,
                    is_pack: false,
                    default,
                } => {
                    if let Some(&(bty, val)) = env.nttps.get(name) {
                        out.push(ConcreteTemplateArg::Int { ty: bty, val });
                    } else if let Some(def_e) = default {
                        let p_ty = self
                            .resolve_type_expr(p_ty_e, &ast.ns_path, enclosing_class, &env)
                            .unwrap_or_else(|_| CxxType::i32_ty());
                        let bty = match *p_ty.unqualified() {
                            CxxType::Builtin(b) => b,
                            CxxType::Enum(eid) => self.enums[eid.0 as usize].underlying_ty,
                            _ => BuiltinType::Int,
                        };
                        let locals = env.to_constexpr_locals();
                        let val = self
                            .eval_cxx_constexpr(def_e, &ast.ns_path, enclosing_class, &env, &locals)
                            .ok()?
                            .as_i128()
                            .ok()?;
                        env.nttps.insert(name.clone(), (bty, val));
                        out.push(ConcreteTemplateArg::Int { ty: bty, val });
                    } else {
                        return None;
                    }
                }
            }
        }
        Some(out)
    }

    pub(super) fn find_type_pack_name_in_param(
        ty: &CxxTypeExpr,
        tparams: &[CxxTemplateParam],
    ) -> Option<String> {
        match ty {
            CxxTypeExpr::Named(qn) => {
                if let Some(s) = qn.as_single_ident()
                    && tparams.iter().any(|p| p.name() == s && p.is_pack())
                {
                    return Some(s.to_string());
                }
                qn.segments.iter().find_map(|(_, ta)| {
                    ta.as_ref().and_then(|list| {
                        list.iter().find_map(|a| match a {
                            CxxTemplateArgExpr::Type(sub) => {
                                Self::find_type_pack_name_in_param(sub, tparams)
                            }
                            _ => None,
                        })
                    })
                })
            }
            CxxTypeExpr::Const(i)
            | CxxTypeExpr::Volatile(i)
            | CxxTypeExpr::Ptr(i)
            | CxxTypeExpr::LValueRef(i)
            | CxxTypeExpr::RValueRef(i)
            | CxxTypeExpr::Array(i, _)
            | CxxTypeExpr::PackExpand(i)
            | CxxTypeExpr::UnderlyingType(i) => Self::find_type_pack_name_in_param(i, tparams),
            _ => None,
        }
    }

    pub(super) fn deduce_single_param_type(
        &self,
        fn_ns: &[String],
        tparams: &[CxxTemplateParam],
        param_pat: &CxxTypeExpr,
        arg_ty: &CxxType,
        env: &mut TemplateSubstEnv,
    ) {
        let (pat, act) = strip_ref_const_for_deduction(param_pat, arg_ty);
        let _ = self.unify_type_pattern(fn_ns, tparams, &pat, &act, env);
    }
}

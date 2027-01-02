//! Overload Resolution, `libstdc++` Type-Trait Intrinsics & Itanium Mangling Bridge.

use crate::hir::{HirExternFunc, HirTypeTable, TypeId};
use crate::itanium_mangle::{
    BuiltinType, CtorVariant, DtorVariant, FnRefQual, MangleFuncDecl, MangleTemplateArg,
    MangleType, NameSegment, UnqualifiedName, mangle_function_ext,
};
use gpucc_algebra::ComputeBackend;
use gpucc_ir::mir::{ExecSpace, SymLinkage};
use rustc_hash::FxHashMap;

use super::ast::*;
use super::cursor::join_ns_name;
use super::lower_expr::operator_func_name;
use super::templates::{
    common_cxx_numeric_type, is_numeric_or_unscoped_enum, strip_ref_const_for_deduction,
};
use super::types::*;

/// ISO C++17/20 expression value category (`[basic.lval]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ValueCat {
    PrValue,
    LValue,
    XValue,
}

const ELLIPSIS_CONVERSION_COST: u32 = 1000;

impl<B: ComputeBackend + Clone> CxxCompiler<B> {
    pub(super) fn compute_param_abi(&mut self, ty: &CxxType, is_global_kernel: bool) -> ParamAbi {
        if ty.is_ref() {
            let hty = ty.to_hir_type(&mut self.types, &self.classes, &self.enums);
            return ParamAbi::Scalar(hty);
        }
        if ty.is_member_fn_ptr() {
            let pmf_ty = CxxType::pmf_hir_type(&mut self.types);
            return ParamAbi::TrivialByValStruct(pmf_ty);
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
        if ty.is_member_fn_ptr() {
            let pmf_ty = CxxType::pmf_hir_type(&mut self.types);
            return RetAbi::RegStruct { struct_ty: pmf_ty };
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
            CxxTypeExpr::Auto | CxxTypeExpr::DecltypeAuto | CxxTypeExpr::AutoConstrained(_) => {
                Ok(MangleType::Builtin(BuiltinType::Auto))
            }
            CxxTypeExpr::Builtin(b) => Ok(MangleType::Builtin(*b)),
            CxxTypeExpr::Const(i) => Ok(MangleType::Const(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::Volatile(i) => Ok(MangleType::Volatile(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::Ptr(i) => Ok(MangleType::Ptr(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::Array(i, opt_len) => {
                let len = if let Some(le) = opt_len {
                    let locals = full_env.to_constexpr_locals();
                    self.eval_cxx_constexpr(le, ns, cur_class, full_env, &locals)
                        .ok()
                        .and_then(|v| v.as_i64().ok())
                        .filter(|&n| n > 0)
                        .and_then(|n| u32::try_from(n).ok())
                } else {
                    None
                };
                Ok(MangleType::Array {
                    len,
                    elem: Box::new(self.type_expr_to_fn_template_mangle_inner(
                        i, fn_tparams, ns, cur_class, full_env,
                    )?),
                })
            }
            CxxTypeExpr::LValueRef(i) => Ok(MangleType::LValueRef(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::RValueRef(i) => Ok(MangleType::RValueRef(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::MemberPtr {
                class_ty,
                member_ty,
            } => Ok(MangleType::MemberPtr {
                class_ty: Box::new(self.type_expr_to_fn_template_mangle_inner(
                    class_ty, fn_tparams, ns, cur_class, full_env,
                )?),
                member_ty: Box::new(self.type_expr_to_fn_template_mangle_inner(
                    member_ty, fn_tparams, ns, cur_class, full_env,
                )?),
            }),
            CxxTypeExpr::Function {
                ret,
                params,
                is_variadic,
                is_const,
                is_volatile,
                ref_qual,
                is_noexcept,
            } => {
                let r = self.type_expr_to_fn_template_mangle_inner(
                    ret, fn_tparams, ns, cur_class, full_env,
                )?;
                let mut ps = Vec::with_capacity(params.len());
                for p in params {
                    ps.push(self.type_expr_to_fn_template_mangle_inner(
                        p, fn_tparams, ns, cur_class, full_env,
                    )?);
                }
                Ok(MangleType::Function {
                    ret: Box::new(r),
                    params: ps,
                    is_variadic: *is_variadic,
                    is_const: *is_const,
                    is_volatile: *is_volatile,
                    ref_qual: *ref_qual,
                    is_noexcept: *is_noexcept,
                })
            }
            CxxTypeExpr::PackExpand(i) => Ok(MangleType::PackExpansion(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::UnderlyingType(_)
            | CxxTypeExpr::TypeTransform { .. }
            | CxxTypeExpr::Decltype { .. }
            | CxxTypeExpr::VectorBytes { .. }
            | CxxTypeExpr::Attributed { .. } => {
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
            CxxTypeExpr::Builtin(_)
            | CxxTypeExpr::Auto
            | CxxTypeExpr::DecltypeAuto
            | CxxTypeExpr::AutoConstrained(_)
            | CxxTypeExpr::Decltype { .. } => false,
            CxxTypeExpr::Const(i)
            | CxxTypeExpr::Volatile(i)
            | CxxTypeExpr::Ptr(i)
            | CxxTypeExpr::LValueRef(i)
            | CxxTypeExpr::RValueRef(i)
            | CxxTypeExpr::Array(i, _)
            | CxxTypeExpr::PackExpand(i)
            | CxxTypeExpr::UnderlyingType(i)
            | CxxTypeExpr::TypeTransform { arg: i, .. }
            | CxxTypeExpr::VectorBytes { elem: i, .. }
            | CxxTypeExpr::Attributed { inner: i, .. } => {
                Self::type_expr_mentions_fn_tparam(i, fn_tparams)
            }
            CxxTypeExpr::MemberPtr {
                class_ty,
                member_ty,
            } => {
                Self::type_expr_mentions_fn_tparam(class_ty, fn_tparams)
                    || Self::type_expr_mentions_fn_tparam(member_ty, fn_tparams)
            }
            CxxTypeExpr::Function { ret, params, .. } => {
                Self::type_expr_mentions_fn_tparam(ret, fn_tparams)
                    || params
                        .iter()
                        .any(|p| Self::type_expr_mentions_fn_tparam(p, fn_tparams))
            }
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

        let friend_cid = self.func_friend_class.get(&ast_idx).copied();
        let type_ctx_class = enclosing_class.or(friend_cid);

        let mut env = if let Some(cid) = type_ctx_class {
            self.classes[cid.0 as usize].subst_env.clone()
        } else {
            TemplateSubstEnv::default()
        };

        let mut complete_fn_targs = fn_targs.to_vec();
        // An empty pack consumes zero arguments. In `template<class T,
        // class... Args, class = enable_if_t<...>>` deduction already
        // supplied the trailing default; never append it a second time.
        if complete_fn_targs.len() < ast.tparams.iter().filter(|p| !p.is_pack()).count() {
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
                            self.resolve_type_expr(def_ty, &ast.ns_path, type_ctx_class, &env)?;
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
                            .resolve_type_expr(p_ty_e, &ast.ns_path, type_ctx_class, &env)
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
                                type_ctx_class,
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
                    let raw_pty =
                        self.resolve_type_expr(&sub_te, &ast.ns_path, type_ctx_class, &env)?;
                    let pty = Self::normalize_fn_param_type(raw_pty)?;
                    let ename = format!("__pack_{}_{}", p.name, k);
                    param_cxx_tys.push(pty);
                    expanded_param_names.push(ename.clone());
                    pack_var_names.push(ename);
                }
                env.pack_vars.insert(p.name.clone(), pack_var_names);
            } else {
                let raw_pty = self.resolve_type_expr(&p.ty, &ast.ns_path, type_ctx_class, &env)?;
                let pty = Self::normalize_fn_param_type(raw_pty)?;
                param_cxx_tys.push(pty);
                expanded_param_names.push(p.name.clone());
            }
        }

        let ret_cxx_ty = match &ast.ret_ty {
            CxxTypeExpr::Auto | CxxTypeExpr::AutoConstrained(_) => {
                let body = ast
                    .body
                    .as_ref()
                    .ok_or_else(|| format!("`auto` function `{}` requires a body", ast.name))?;
                let deduced = self.deduce_auto_return_type(
                    body,
                    &expanded_param_names,
                    &param_cxx_tys,
                    &ast.ns_path,
                    type_ctx_class,
                    &env,
                    false,
                )?;
                if let CxxTypeExpr::AutoConstrained(cqn) = &ast.ret_ty {
                    let mut full_qn = cqn.clone();
                    let d_arg = CxxTemplateArgExpr::Type(self.cxx_type_to_expr(&deduced));
                    let last = full_qn.segments.last_mut().unwrap();
                    match &mut last.1 {
                        Some(existing) => existing.insert(0, d_arg),
                        None => last.1 = Some(vec![d_arg]),
                    }
                    if !self
                        .try_eval_concept_id(&full_qn, &ast.ns_path, type_ctx_class, &env)
                        .and_then(|r| r.ok())
                        .unwrap_or(false)
                    {
                        return Err(format!(
                            "return type constraint not satisfied on `{}`",
                            ast.name
                        ));
                    }
                }
                deduced
            }
            CxxTypeExpr::DecltypeAuto => {
                let body = ast.body.as_ref().ok_or_else(|| {
                    format!("`decltype(auto)` function `{}` requires a body", ast.name)
                })?;
                self.deduce_auto_return_type(
                    body,
                    &expanded_param_names,
                    &param_cxx_tys,
                    &ast.ns_path,
                    type_ctx_class,
                    &env,
                    true,
                )?
            }
            other_ret => {
                let params: FxHashMap<String, CxxType> = expanded_param_names
                    .iter()
                    .cloned()
                    .zip(param_cxx_tys.iter().cloned())
                    .collect();
                let saved = self.fn_param_scope.replace((type_ctx_class, params));
                let r = self.resolve_type_expr(other_ret, &ast.ns_path, type_ctx_class, &env);
                self.fn_param_scope = saved;
                r?
            }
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

        // A dependent `decltype(param-expression)` return type is mangled through its
        // substituted type, so the parameters must be visible here too.
        let mangle_scope: FxHashMap<String, CxxType> = expanded_param_names
            .iter()
            .cloned()
            .zip(param_cxx_tys.iter().cloned())
            .collect();
        let saved_scope = self.fn_param_scope.replace((enclosing_class, mangle_scope));
        let mangled = self.mangle_cxx_func_instance(
            &ast,
            enclosing_class,
            &complete_fn_targs,
            &ret_cxx_ty,
            &param_cxx_tys,
            &env,
        );
        self.fn_param_scope = saved_scope;
        let (mangled_name, secondary_alias_name) = mangled?;

        let primary_idx = ast_idx;
        let mut ast_idx = ast_idx;
        if (!ast.tparams.is_empty() || enclosing_class.is_some())
            && let Some(specs) = self.func_specializations.get(&ast.name).cloned()
        {
            let empty = TemplateSubstEnv::default();
            for (index, args) in specs {
                let spec = self.func_asts[index].clone();
                if spec.params.len() != param_cxx_tys.len()
                    || spec.is_const_method != ast.is_const_method
                    || spec.ref_qual != ast.ref_qual
                {
                    continue;
                }
                // A member specialization is for exactly one class specialization.
                // Match *after* deduction and mangling of the selected overload, so
                // Box<int> cannot replace the body for Box<long> (or a free operator).
                match (&spec.enclosing_class, enclosing_class) {
                    (None, None) if spec.ns_path == ast.ns_path => {}
                    (Some(owner), Some(cid)) => {
                        let Some(fq) =
                            self.resolve_class_group_fq(&spec.ns_path, owner, owner.segments.len())
                        else {
                            continue;
                        };
                        let raw = owner.segments.last().unwrap().1.as_deref();
                        let Ok((_, _, owner_args)) =
                            self.class_arguments(&fq, raw, &spec.ns_path, None, &empty)
                        else {
                            continue;
                        };
                        if self.class_cache.get(&(fq, owner_args)) != Some(&cid) {
                            continue;
                        }
                    }
                    _ => continue,
                }
                if let Some(raw) = args.as_deref()
                    && !self
                        .resolve_concrete_template_args(
                            raw,
                            Some(&ast.tparams),
                            &spec.ns_path,
                            enclosing_class,
                            &empty,
                        )
                        .is_ok_and(|given| complete_fn_targs.starts_with(&given))
                {
                    continue;
                }
                if spec.params.iter().zip(&param_cxx_tys).all(|(p, ty)| {
                    self.resolve_type_expr(&p.ty, &spec.ns_path, enclosing_class, &empty)
                        .and_then(Self::normalize_fn_param_type)
                        .is_ok_and(|t| &t == ty)
                }) && self
                    .resolve_type_expr(&spec.ret_ty, &spec.ns_path, enclosing_class, &empty)
                    .as_ref()
                    == Ok(&ret_cxx_ty)
                {
                    ast_idx = index;
                    expanded_param_names = spec.params.iter().map(|p| p.name.clone()).collect();
                    if spec.body.is_some() { break; }
                }
            }
        }
        let ast = &self.func_asts[ast_idx].clone();
        let mut has_body = ast.body.is_some();
        if has_body && !ast.tparams.is_empty() && enclosing_class.is_none() && !ast.is_inline
            && let Some(declarations) = self.extern_functions.get(&ast.name).cloned()
        {
            // [temp.explicit] Non-template members have their own class
            // declarations. A free function is identified by its instantiated
            // prototype (including explicit arguments when supplied).
            let empty = TemplateSubstEnv::default();
            for d in declarations {
                if d.ns_path != ast.ns_path || d.params.len() != param_cxx_tys.len() {
                    continue;
                }
                if let Some(raw) = d.qual_name.segments.last().unwrap().1.as_deref()
                    && !self.resolve_concrete_template_args(raw, Some(&ast.tparams), &d.ns_path, None, &empty)
                        .is_ok_and(|params| complete_fn_targs.starts_with(&params))
                {
                    continue;
                }
                if d.params.iter().zip(&param_cxx_tys).all(|(decl, ty)| {
                    self.resolve_type_expr(&decl.ty, &d.ns_path, None, &empty)
                        .and_then(Self::normalize_fn_param_type).is_ok_and(|t| &t == ty)
                }) {
                    has_body = false;
                    break;
                }
            }
        }
        if let Some(&existing) = self.func_inst_by_key.get(&mangled_name) {
            if !self.func_instances[existing.0 as usize].has_body && has_body {
                self.before_declaration();
                self.func_instances[existing.0 as usize].ast_idx = ast_idx;
                self.func_instances[existing.0 as usize].has_body = true;
                // The defining declaration decides: `inline R C::f() { ... }` after a plain
                // in-class declaration is still an inline function.
                if (ast.is_inline || ast.in_class)
                    && self.func_instances[existing.0 as usize].linkage == SymLinkage::Global
                {
                    self.func_instances[existing.0 as usize].linkage = SymLinkage::Weak;
                }
                self.pending_func_queue.push(existing);
            }
            return Ok(existing);
        }

        let is_template_or_friend = primary_idx == ast_idx
            && (!ast.tparams.is_empty()
                || friend_cid.is_some()
                || enclosing_class.is_some_and(|cid| self.classes[cid.0 as usize].targs.is_some()));

        // Inline functions (declared `inline`/`constexpr`, defined or defaulted inside their
        // class) have vague linkage like template instances: every TU that uses one emits
        // it, and the linker keeps a single copy. A `static` MEMBER function has external
        // linkage; only a namespace-scope `static` function is TU-local.
        let is_inline_fn = ast.is_inline
            || (ast.in_class && (ast.body.is_some() || ast.is_defaulted));
        let tu_local = self.targs_are_tu_local(&complete_fn_targs)
            || enclosing_class.is_some_and(|cid| self.class_is_tu_local(cid));
        let linkage = if (ast.is_static && enclosing_class.is_none()) || tu_local {
            SymLinkage::Local
        } else if is_template_or_friend || is_inline_fn {
            SymLinkage::Weak
        } else {
            SymLinkage::Global
        };

        self.before_declaration();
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

        if (!ast.tparams.is_empty()
            || enclosing_class
                .map(|cid| self.classes[cid.0 as usize].targs.is_some())
                .unwrap_or(false))
            && ast.body.is_some()
        {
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
            has_body,
            inst_depth,
        });
        self.func_inst_by_key.insert(mangled_name.clone(), fid);

        if has_body {
            self.pending_func_queue.push(fid);
        } else if !ast.is_pure_virtual && !self.seen_externs.contains(&mangled_name) {
            self.seen_externs.insert(mangled_name.clone());
            let (hir_ret, hir_params) = self.build_hir_signature_types(fid);
            self.extern_funcs.push(HirExternFunc {
                name: mangled_name,
                exec_space: ast.exec_space,
                ret_ty: hir_ret,
                param_tys: hir_params,
                variadic: ast.is_c_variadic,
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
            | CxxTypeExpr::UnderlyingType(i)
            | CxxTypeExpr::TypeTransform { arg: i, .. }
            | CxxTypeExpr::VectorBytes { elem: i, .. }
            | CxxTypeExpr::Attributed { inner: i, .. } => self.determine_param_pack_arity(i, env),
            CxxTypeExpr::MemberPtr {
                class_ty,
                member_ty,
            } => self
                .determine_param_pack_arity(class_ty, env)
                .or_else(|_| self.determine_param_pack_arity(member_ty, env)),
            CxxTypeExpr::Function { ret, params, .. } => {
                if let Ok(n) = self.determine_param_pack_arity(ret, env) {
                    return Ok(n);
                }
                for p in params {
                    if let Ok(n) = self.determine_param_pack_arity(p, env) {
                        return Ok(n);
                    }
                }
                Err("parameter pack does not reference a template type pack".to_string())
            }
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

        let (rq, cvar) = (ast.ref_qual, ast.is_c_variadic);
        let mangle_fn =
            |d: &MangleFuncDecl| postprocess_vector_mangling(mangle_function_ext(d, rq, cvar));
        let make_decl = |last_seg: NameSegment, ret_override: Option<MangleType>| MangleFuncDecl {
            linkage: ast.linkage,
            path: {
                let mut p = prefix_segs.clone();
                p.push(last_seg);
                p
            },
            is_const_method: ast.is_const_method,
            is_volatile_method: false,
            ret_ty: ret_override,
            param_tys: m_param_tys.clone(),
        };

        match &ast.special {
            FuncSpecialKind::Constructor { .. } => {
                let mut seg1 = NameSegment::ctor(CtorVariant::Complete);
                seg1.template_args = fn_mangle_targs.clone();
                let mut seg2 = NameSegment::ctor(CtorVariant::Base);
                seg2.template_args = fn_mangle_targs;
                let c1 = mangle_fn(&make_decl(seg1, None));
                let c2 = mangle_fn(&make_decl(seg2, None));
                Ok((c1, Some(c2)))
            }
            FuncSpecialKind::Destructor => {
                let d1 = mangle_fn(&make_decl(NameSegment::dtor(DtorVariant::Complete), None));
                let d2 = mangle_fn(&make_decl(NameSegment::dtor(DtorVariant::Base), None));
                Ok((d1, Some(d2)))
            }
            FuncSpecialKind::Operator(opk) => {
                let mut seg = NameSegment::operator(*opk);
                seg.template_args = fn_mangle_targs;
                let m = mangle_fn(&make_decl(seg, m_ret_ty));
                Ok((m, None))
            }
            FuncSpecialKind::ConversionOp(_) => {
                // A conversion function template encodes its dependent target
                // in the name, not the concrete type of this instantiation.
                let conv_mty = m_ret_ty.unwrap();
                let seg = NameSegment {
                    name: UnqualifiedName::ConversionOp(Box::new(conv_mty)),
                    template_args: fn_mangle_targs,
                };
                let m = mangle_fn(&make_decl(seg, None));
                Ok((m, None))
            }
            FuncSpecialKind::Normal => {
                prefix_segs.push(NameSegment {
                    name: UnqualifiedName::Identifier(ast.name.clone()),
                    template_args: fn_mangle_targs,
                });
                let m = mangle_fn(&MangleFuncDecl {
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

    // --- `auto` & `decltype(auto)` Return Type Deduction ---

    #[allow(clippy::too_many_arguments)]
    pub(super) fn deduce_auto_return_type(
        &mut self,
        stmts: &[CxxStmt],
        param_names: &[String],
        param_tys: &[CxxType],
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
        preserve_decltype: bool,
    ) -> Result<CxxType, String> {
        let mut local_tys: FxHashMap<String, CxxType> = FxHashMap::default();
        let mut walk_cls = cur_class;
        while let Some(cid) = walk_cls {
            let fields = self.classes[cid.0 as usize].fields.clone();
            for (fname, fty, _) in fields {
                local_tys.entry(fname).or_insert(fty);
            }
            walk_cls = self.classes[cid.0 as usize].base_class;
        }
        for (pname, pty) in param_names.iter().zip(param_tys.iter()) {
            local_tys.insert(
                pname.clone(),
                if preserve_decltype {
                    pty.clone()
                } else {
                    pty.decay()
                },
            );
        }
        if let Some(deduced) = self.deduce_return_in_stmts(
            stmts,
            &mut local_tys,
            ns,
            cur_class,
            env,
            preserve_decltype,
        )? {
            Ok(deduced)
        } else {
            Ok(CxxType::void())
        }
    }

    pub(super) fn deduce_return_in_stmts(
        &mut self,
        stmts: &[CxxStmt],
        local_tys: &mut FxHashMap<String, CxxType>,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
        preserve_decltype: bool,
    ) -> Result<Option<CxxType>, String> {
        for st in super::ast::flatten_decl_groups(stmts) {
            match st {
                CxxStmt::Return(None) => return Ok(Some(CxxType::void())),
                CxxStmt::Return(Some(e)) => {
                    if preserve_decltype {
                        let t =
                            self.infer_decltype_unevaluated(e, false, local_tys, ns, cur_class, env)?;
                        return Ok(Some(t));
                    }
                    let t = self.infer_expr_type_light(e, local_tys, ns, cur_class, env)?;
                    return Ok(Some(t.decay()));
                }
                CxxStmt::VarDecl { ty, name, init, .. } => {
                    let vty = if matches!(ty, CxxTypeExpr::Auto | CxxTypeExpr::AutoConstrained(_)) {
                        match init {
                            VarInit::Copy(e) => self
                                .infer_expr_type_light(e, local_tys, ns, cur_class, env)?
                                .decay(),
                            _ => CxxType::i32_ty(),
                        }
                    } else if matches!(ty, CxxTypeExpr::DecltypeAuto) {
                        match init {
                            VarInit::Copy(e) => self.infer_decltype_unevaluated(
                                e, false, local_tys, ns, cur_class, env,
                            )?,
                            _ => CxxType::i32_ty(),
                        }
                    } else {
                        let t = self
                            .resolve_type_expr(ty, ns, cur_class, env)
                            .unwrap_or_else(|_| CxxType::i32_ty());
                        if preserve_decltype { t } else { t.decay() }
                    };
                    local_tys.insert(name.clone(), vty);
                }
                CxxStmt::Block(inner) => {
                    let mut sub = local_tys.clone();
                    if let Some(r) = self.deduce_return_in_stmts(
                        inner,
                        &mut sub,
                        ns,
                        cur_class,
                        env,
                        preserve_decltype,
                    )? {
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
                                preserve_decltype,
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
                                preserve_decltype,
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
                            preserve_decltype,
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
                                preserve_decltype,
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
                        preserve_decltype,
                    )? {
                        return Ok(Some(r));
                    }
                }
                CxxStmt::Switch { body, .. } => {
                    let mut sub = local_tys.clone();
                    if let Some(r) = self.deduce_return_in_stmts(
                        body,
                        &mut sub,
                        ns,
                        cur_class,
                        env,
                        preserve_decltype,
                    )? {
                        return Ok(Some(r));
                    }
                }
                _ => {}
            }
        }
        Ok(None)
    }

    // --- Unevaluated `decltype(...)` & SFINAE / `requires` Expression Type Inference ---

    pub(super) fn infer_expr_type_light(
        &mut self,
        expr: &CxxExpr,
        local_tys: &FxHashMap<String, CxxType>,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<CxxType, String> {
        let (ty, _, _) = self.infer_expr_unevaluated_ext(expr, local_tys, ns, cur_class, env)?;
        Ok(ty.non_ref().clone())
    }

    pub(super) fn infer_decltype_unevaluated(
        &mut self,
        expr: &CxxExpr,
        is_parenthesized_id: bool,
        local_tys: &FxHashMap<String, CxxType>,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<CxxType, String> {
        if !is_parenthesized_id {
            if let CxxExpr::Name(qn) = expr
                && let Some(declared) =
                    self.lookup_entity_declared_type(qn, local_tys, ns, cur_class, env)?
            {
                return Ok(declared);
            }
            if let CxxExpr::Member {
                base,
                qualifier,
                field,
                is_arrow,
                ..
            } = expr
                && !field.starts_with('~')
            {
                let (bty, _, _) =
                    self.infer_expr_unevaluated_ext(base, local_tys, ns, cur_class, env)?;
                let cid_opt = if *is_arrow {
                    match bty.non_ref().unqualified() {
                        CxxType::Ptr(p) => match p.unqualified() {
                            CxxType::Class(cid) => Some(*cid),
                            _ => None,
                        },
                        _ => None,
                    }
                } else {
                    match bty.non_ref().unqualified() {
                        CxxType::Class(cid) => Some(*cid),
                        _ => None,
                    }
                };
                if let Some(cid) = cid_opt {
                    let search_cid =
                        self.resolve_member_qualifier(cid, qualifier.as_ref(), ns, cur_class, env)?;
                    if let Some((_, scty, _)) =
                        self.find_static_const_in_hierarchy(search_cid, field)
                    {
                        return Ok(scty);
                    }
                    if let Some((_, _, fty)) = self.find_field_in_hierarchy(search_cid, field) {
                        return Ok(fty);
                    }
                }
            }
        }

        let (ty, cat, _) = self.infer_expr_unevaluated_ext(expr, local_tys, ns, cur_class, env)?;
        if ty.is_void() {
            return Ok(ty);
        }
        Ok(match cat {
            ValueCat::LValue => CxxType::LValueRef(Box::new(ty.non_ref().clone())),
            ValueCat::XValue => CxxType::RValueRef(Box::new(ty.non_ref().clone())),
            ValueCat::PrValue => ty.non_ref().clone(),
        })
    }

    fn lookup_entity_declared_type(
        &mut self,
        qn: &CxxQualName,
        local_tys: &FxHashMap<String, CxxType>,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<Option<CxxType>, String> {
        if qn.segments.last().is_some_and(|(_, ta)| ta.is_some()) {
            if self.try_eval_concept_id(qn, ns, cur_class, env).is_some() {
                return Ok(Some(CxxType::bool_ty()));
            }
            if let Some(vt_res) = self.try_eval_var_template(qn, ns, cur_class, env) {
                return Ok(Some(vt_res?.0.with_const()));
            }
        }
        if let Some(s) = qn.as_single_ident() {
            if let Some(t) = local_tys.get(s) {
                return Ok(Some(t.clone()));
            }
            if let Some(&(bty, _)) = env.nttps.get(s) {
                return Ok(Some(CxxType::Builtin(bty)));
            }
            if let Some(cid) = cur_class {
                if let Some((_, t, _)) = self.find_static_const_in_hierarchy(cid, s) {
                    return Ok(Some(t.with_const()));
                }
                if let Some((_, _, fty)) = self.find_field_in_hierarchy(cid, s) {
                    return Ok(Some(fty));
                }
            }
            if let Some(cidx) = self.resolve_constant_var_fq(ns, s, false) {
                return Ok(Some(self.constant_var_cxx_tys[cidx as usize].clone()));
            }
            if let Some(gidx) = self.resolve_cxx_global_var_fq(ns, s, false)? {
                return Ok(Some(self.cxx_global_vars[gidx as usize].1.clone()));
            }
        }
        if qn.segments.len() >= 2 {
            let rel = qn
                .segments
                .iter()
                .map(|(seg, _)| seg.as_str())
                .collect::<Vec<_>>()
                .join("::");
            if let Some(gidx) = self.resolve_cxx_global_var_fq(ns, &rel, qn.global_root)? {
                return Ok(Some(self.cxx_global_vars[gidx as usize].1.clone()));
            }
            let prefix_len = qn.segments.len() - 1;
            let prefix_te = CxxTypeExpr::Named(CxxQualName {
                global_root: qn.global_root,
                segments: qn.segments[..prefix_len].to_vec(),
            });
            if let Ok(pty) = self.resolve_type_expr(&prefix_te, ns, cur_class, env) {
                let member = &qn.segments.last().unwrap().0;
                match *pty.unqualified() {
                    CxxType::Class(cid) => {
                        if let Some((_, t, _)) = self.find_static_const_in_hierarchy(cid, member) {
                            return Ok(Some(t.with_const()));
                        }
                        if let Some((_, _, fty)) = self.find_field_in_hierarchy(cid, member) {
                            return Ok(Some(fty));
                        }
                    }
                    CxxType::Enum(eid)
                        if self.enums[eid.0 as usize].enumerators.contains_key(member) =>
                    {
                        return Ok(Some(CxxType::Enum(eid)));
                    }
                    _ => {}
                }
            } else if self.resolve_class_group_fq(ns, qn, prefix_len).is_some() {
                let _ = self.resolve_type_expr(&prefix_te, ns, cur_class, env)?;
            }
        }
        Ok(None)
    }

    /// Infer `(type, value_category, can_throw)` of `expr` in an unevaluated operand
    /// (`decltype`, `noexcept`, `sizeof`, `requires`) with ZERO codegen or extern side effects!
    pub(super) fn infer_expr_unevaluated_ext(
        &mut self,
        expr: &CxxExpr,
        local_tys: &FxHashMap<String, CxxType>,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<(CxxType, ValueCat, bool), String> {
        match expr {
            CxxExpr::IntLit { builtin, .. } => {
                Ok((CxxType::Builtin(*builtin), ValueCat::PrValue, false))
            }
            CxxExpr::FloatLit(_) => Ok((CxxType::Builtin(BuiltinType::Float), ValueCat::PrValue, false)),
            CxxExpr::Float64Lit(_) => {
                Ok((CxxType::Builtin(BuiltinType::Double), ValueCat::PrValue, false))
            }
            CxxExpr::BoolLit(_) | CxxExpr::IsConstantEvaluated => {
                Ok((CxxType::bool_ty(), ValueCat::PrValue, false))
            }
            CxxExpr::TypeTrait { kind, args } => {
                let _ = self.eval_type_trait(*kind, args, ns, cur_class, env)?;
                Ok((CxxType::bool_ty(), ValueCat::PrValue, false))
            }
            CxxExpr::NoexceptExpr(inner) => {
                let _ = self.infer_expr_unevaluated_ext(inner, local_tys, ns, cur_class, env)?;
                Ok((CxxType::bool_ty(), ValueCat::PrValue, false))
            }
            CxxExpr::Requires { params, reqs } => {
                let _ = self.eval_requires_expr(params, reqs, ns, cur_class, env);
                Ok((CxxType::bool_ty(), ValueCat::PrValue, false))
            }
            CxxExpr::CharLit(_) => Ok((CxxType::Builtin(BuiltinType::Char), ValueCat::PrValue, false)),
            CxxExpr::StringLit(s) => Ok((
                CxxType::Array(
                    Box::new(CxxType::Const(Box::new(CxxType::Builtin(BuiltinType::Char)))),
                    (s.len() + 1) as u32,
                ),
                ValueCat::LValue,
                false,
            )),
            CxxExpr::Nullptr => Ok((CxxType::Builtin(BuiltinType::Nullptr), ValueCat::PrValue, false)),
            CxxExpr::This => {
                let cid = cur_class.ok_or_else(|| "`this` outside class".to_string())?;
                Ok((CxxType::Ptr(Box::new(CxxType::Class(cid))), ValueCat::PrValue, false))
            }
            CxxExpr::Throw(_) => Ok((CxxType::void(), ValueCat::PrValue, true)),
            CxxExpr::New { ty, .. } => {
                let t = self.resolve_type_expr(ty, ns, cur_class, env)?;
                if t.is_void() || t.is_ref() {
                    return Err("cannot allocate an object of void or reference type".to_string());
                }
                Ok((CxxType::Ptr(Box::new(t)), ValueCat::PrValue, true))
            }
            CxxExpr::Delete { expr, .. } => {
                let (t, _, _) = self.infer_expr_unevaluated_ext(expr, local_tys, ns, cur_class, env)?;
                if !matches!(t.non_ref().unqualified(), CxxType::Ptr(_)) {
                    return Err("operand of `delete` is not a pointer".to_string());
                }
                Ok((CxxType::void(), ValueCat::PrValue, false))
            }
            CxxExpr::PackIndex { pack_name, index } => {
                let locals = env.to_constexpr_locals();
                let idx = self
                    .eval_cxx_constexpr(index, ns, cur_class, env, &locals)?
                    .as_i64()? as usize;
                if let Some(vars) = env.pack_vars.get(pack_name) {
                    let v = vars
                        .get(idx)
                        .ok_or_else(|| "pack index out of bounds".to_string())?;
                    let t = local_tys
                        .get(v)
                        .cloned()
                        .unwrap_or_else(CxxType::i32_ty);
                    return Ok((t.non_ref().clone(), ValueCat::LValue, false));
                }
                if let Some(nvals) = env.nttp_packs.get(pack_name) {
                    let &(bty, _) = nvals
                        .get(idx)
                        .ok_or_else(|| "pack index out of bounds".to_string())?;
                    return Ok((CxxType::Builtin(bty), ValueCat::PrValue, false));
                }
                Err(format!("unknown pack `{pack_name}`"))
            }
            CxxExpr::SizeofPack(pname) => {
                if !env.type_packs.contains_key(pname)
                    && !env.nttp_packs.contains_key(pname)
                    && !env.pack_vars.contains_key(pname)
                {
                    return Err(format!("unknown pack `{pname}`"));
                }
                Ok((CxxType::Builtin(BuiltinType::ULong), ValueCat::PrValue, false))
            }
            CxxExpr::SizeofType(te) | CxxExpr::AlignofType(te) => {
                let ty = self.resolve_type_expr(te, ns, cur_class, env)?;
                if ty.is_void() || matches!(ty.unqualified(), CxxType::Function(_)) {
                    return Err("`sizeof`/`alignof` on incomplete/function type".to_string());
                }
                Ok((CxxType::Builtin(BuiltinType::ULong), ValueCat::PrValue, false))
            }
            CxxExpr::Offsetof { ty, steps } => {
                let root_ty = self.resolve_type_expr(ty, ns, cur_class, env)?;
                let _ = self.eval_cxx_offsetof_steps(&root_ty, steps, ns, cur_class, env)?;
                Ok((CxxType::Builtin(BuiltinType::ULong), ValueCat::PrValue, false))
            }
            CxxExpr::SizeofExpr(inner) | CxxExpr::AlignofExpr(inner) => {
                let (ty, _, _) =
                    self.infer_expr_unevaluated_ext(inner, local_tys, ns, cur_class, env)?;
                if ty.is_void() {
                    return Err("`sizeof`/`alignof` on `void` expression".to_string());
                }
                Ok((CxxType::Builtin(BuiltinType::ULong), ValueCat::PrValue, false))
            }
            CxxExpr::Cast { ty, expr: inner, .. } => {
                let target_ty = self.resolve_type_expr(ty, ns, cur_class, env)?;
                let (from_ty, from_cat, inner_throw) =
                    self.infer_expr_unevaluated_ext(inner, local_tys, ns, cur_class, env)?;
                if target_ty.is_void() {
                    return Ok((CxxType::void(), ValueCat::PrValue, inner_throw));
                }
                if target_ty.is_lvalue_ref() {
                    return Ok((target_ty.non_ref().clone(), ValueCat::LValue, inner_throw));
                }
                if target_ty.is_rvalue_ref() {
                    return Ok((target_ty.non_ref().clone(), ValueCat::XValue, inner_throw));
                }
                let _ = (from_ty, from_cat);
                Ok((target_ty, ValueCat::PrValue, inner_throw))
            }
            CxxExpr::Construct { ty, args, .. } => {
                let target_ty = self.resolve_type_expr(ty, ns, cur_class, env)?;
                let exp_args = self.expand_call_args(args, env)?;
                let mut arg_trait_tys = Vec::with_capacity(exp_args.len());
                let mut any_throw = false;
                for ae in &exp_args {
                    let (at, acat, ath) =
                        self.infer_expr_unevaluated_ext(ae, local_tys, ns, cur_class, env)?;
                    any_throw |= ath;
                    let wrapped = match acat {
                        ValueCat::LValue => CxxType::LValueRef(Box::new(at.non_ref().clone())),
                        ValueCat::XValue => CxxType::RValueRef(Box::new(at.non_ref().clone())),
                        ValueCat::PrValue => at.non_ref().clone(),
                    };
                    arg_trait_tys.push(wrapped);
                }
                if !target_ty.is_void() {
                    if let CxxType::Class(cid) = *target_ty.unqualified()
                        && let Some(elem_ty) = self.is_std_initializer_list_class(cid)
                    {
                        for a in &arg_trait_tys {
                            if self
                                .conversion_cost(a.non_ref(), a.is_lvalue_ref(), &elem_ty)
                                .is_none()
                            {
                                return Err("incompatible initializer_list element".to_string());
                            }
                        }
                        return Ok((target_ty, ValueCat::PrValue, any_throw));
                    }
                    let (ok, _, nt) = self.eval_constructible_for_sfinae(&target_ty, &arg_trait_tys);
                    if !ok {
                        return Err(format!(
                            "cannot construct `{}` in unevaluated context",
                            target_ty.display_key(&self.classes, &self.enums)
                        ));
                    }
                    any_throw |= !nt;
                }
                Ok((target_ty, ValueCat::PrValue, any_throw))
            }
            CxxExpr::Name(qn) => {
                if let Some(decl_ty) =
                    self.lookup_entity_declared_type(qn, local_tys, ns, cur_class, env)?
                {
                    let is_enum_or_prval = matches!(decl_ty.unqualified(), CxxType::Enum(_))
                        && qn.segments.len() >= 2;
                    let cat = if is_enum_or_prval {
                        ValueCat::PrValue
                    } else {
                        ValueCat::LValue
                    };
                    return Ok((decl_ty.non_ref().clone(), cat, false));
                }
                let rel = qn
                    .segments
                    .iter()
                    .map(|(s, _)| s.as_str())
                    .collect::<Vec<_>>()
                    .join("::");
                let const_key = if qn.global_root {
                    self.const_env.get_const(&rel).is_some().then(|| rel.clone())
                } else {
                    self.search_namespaces(ns)
                        .into_iter()
                        .map(|p| join_ns_name(&p, &rel))
                        .find(|k| self.const_env.get_const(k).is_some())
                };
                if let Some(key) = const_key {
                    if let Some(decl_ty) = self.const_decl_tys.get(&key) {
                        return Ok((decl_ty.clone(), ValueCat::PrValue, false));
                    }
                    return Ok((CxxType::i32_ty(), ValueCat::LValue, false));
                }
                if let Some(fn_ty) = self.try_resolve_named_func_type(qn, ns, cur_class, env)? {
                    return Ok((fn_ty, ValueCat::LValue, false));
                }
                Err(format!("unknown identifier `{rel}` in unevaluated expression"))
            }
            CxxExpr::Member {
                base,
                qualifier,
                field,
                is_arrow,
                ..
            } => {
                let (bty, bcat, bth) =
                    self.infer_expr_unevaluated_ext(base, local_tys, ns, cur_class, env)?;
                let obj_ty = if *is_arrow {
                    match bty.non_ref().unqualified() {
                        CxxType::Ptr(inner) => (**inner).clone(),
                        _ => return Err("`->` on non-pointer".to_string()),
                    }
                } else {
                    bty.non_ref().clone()
                };
                if field.starts_with('~') {
                    let (ok, nt) = self.eval_destructible_for_sfinae(&obj_ty);
                    if !ok {
                        return Err("destructor is deleted or unavailable".to_string());
                    }
                    return Ok((CxxType::void(), ValueCat::PrValue, bth || !nt));
                }
                let CxxType::Class(cid) = *obj_ty.unqualified() else {
                    return Err(format!("member `{field}` requested on non-class type"));
                };
                let search_cid =
                    self.resolve_member_qualifier(cid, qualifier.as_ref(), ns, cur_class, env)?;
                if let Some((_, scty, _)) = self.find_static_const_in_hierarchy(search_cid, field) {
                    return Ok((scty, ValueCat::LValue, bth));
                }
                if let Some((_, _, mut fty)) = self.find_field_in_hierarchy(search_cid, field) {
                    if obj_ty.is_const_qualified() && !fty.is_ref() {
                        fty = fty.with_const();
                    }
                    let cat = if fty.is_lvalue_ref() || *is_arrow || bcat == ValueCat::LValue {
                        ValueCat::LValue
                    } else {
                        ValueCat::XValue
                    };
                    return Ok((fty.non_ref().clone(), cat, bth));
                }
                Err(format!(
                    "no member `{field}` on `{}`",
                    self.classes[search_cid.0 as usize].canonical_key
                ))
            }
            CxxExpr::MemberPtrAccess {
                base,
                member_ptr,
                is_arrow,
            } => {
                let (bty, bcat, bth) =
                    self.infer_expr_unevaluated_ext(base, local_tys, ns, cur_class, env)?;
                let (mpty, _, mth) =
                    self.infer_expr_unevaluated_ext(member_ptr, local_tys, ns, cur_class, env)?;
                let CxxType::MemberPtr {
                    class_ty,
                    member_ty,
                } = mpty.non_ref().unqualified().clone()
                else {
                    return Err("right-hand side of `.*`/`->*` is not a pointer-to-member".to_string());
                };
                let CxxType::Class(owner_cid) = *class_ty.unqualified() else {
                    return Err("invalid pointer-to-member class".to_string());
                };
                let (obj_ty, obj_cat) = if *is_arrow {
                    let CxxType::Ptr(inner) = bty.non_ref().unqualified() else {
                        return Err("left-hand side of `->*` must be a pointer".to_string());
                    };
                    ((**inner).clone(), ValueCat::LValue)
                } else {
                    (bty.non_ref().clone(), bcat)
                };
                let CxxType::Class(obj_cid) = *obj_ty.unqualified() else {
                    return Err("left-hand side of `.*`/`->*` does not name a class".to_string());
                };
                if !self.is_same_or_base_of(owner_cid, obj_cid) {
                    return Err("incompatible class in `.*`/`->*`".to_string());
                }
                if let CxxType::Function(ft) = member_ty.as_ref() {
                    if obj_ty.is_const_qualified() && !ft.is_const {
                        return Err("calling non-const PMF on const object".to_string());
                    }
                    match ft.ref_qual {
                        FnRefQual::LValue if obj_cat != ValueCat::LValue => {
                            return Err("`&`-qualified PMF requires lvalue object".to_string());
                        }
                        FnRefQual::RValue if obj_cat == ValueCat::LValue => {
                            return Err("`&&`-qualified PMF requires rvalue object".to_string());
                        }
                        _ => {}
                    }
                    return Ok(((*member_ty).clone(), ValueCat::PrValue, bth || mth));
                }
                let mut res_ty = (*member_ty).clone();
                if obj_ty.is_const_qualified() {
                    res_ty = res_ty.with_const();
                }
                let res_cat = if obj_cat == ValueCat::LValue {
                    ValueCat::LValue
                } else {
                    ValueCat::XValue
                };
                Ok((res_ty, res_cat, bth || mth))
            }
            CxxExpr::Unary { op, expr: e } => {
                if *op == UnaryOp::AddrOf
                    && let CxxExpr::Name(qn) = e.as_ref()
                    && qn.segments.len() >= 2
                {
                    if let Some(mp_ty) = self.try_resolve_member_ptr_literal_type(qn, ns, cur_class, env)? {
                        return Ok((mp_ty, ValueCat::PrValue, false));
                    }
                }
                let (inner, icat, ith) =
                    self.infer_expr_unevaluated_ext(e, local_tys, ns, cur_class, env)?;
                match op {
                    UnaryOp::AddrOf => {
                        if icat != ValueCat::LValue {
                            return Err("cannot take address `&` of rvalue".to_string());
                        }
                        if self.expr_names_bitfield_unevaluated(e, local_tys, ns, cur_class, env) {
                            return Err("cannot take address `&` of bit-field".to_string());
                        }
                        Ok((
                            CxxType::Ptr(Box::new(inner.non_ref().clone())),
                            ValueCat::PrValue,
                            ith,
                        ))
                    }
                    UnaryOp::Deref => {
                        if let CxxType::Class(cid) = *inner.non_ref().unqualified() {
                            let allows_nc = !inner.non_ref().is_const_qualified();
                            let (rty, nt) = self.resolve_method_sig_unevaluated(
                                cid,
                                "operator*",
                                None,
                                &[],
                                &[],
                                allows_nc,
                                ns,
                                cur_class,
                                env,
                            )?;
                            return Ok(Self::ret_type_to_uneval_tuple(rty, ith || !nt));
                        }
                        match inner.decay() {
                            CxxType::Ptr(p) if !p.is_void() => {
                                Ok(((*p).clone(), ValueCat::LValue, ith))
                            }
                            _ => Err("cannot dereference non-pointer".to_string()),
                        }
                    }
                    UnaryOp::PreInc | UnaryOp::PreDec => {
                        if let CxxType::Class(cid) = *inner.non_ref().unqualified() {
                            let op_nm = if *op == UnaryOp::PreInc {
                                "operator++"
                            } else {
                                "operator--"
                            };
                            let allows_nc = !inner.non_ref().is_const_qualified();
                            let (rty, nt) = self.resolve_method_sig_unevaluated(
                                cid, op_nm, None, &[], &[], allows_nc, ns, cur_class, env,
                            )?;
                            return Ok(Self::ret_type_to_uneval_tuple(rty, ith || !nt));
                        }
                        if icat != ValueCat::LValue || inner.non_ref().is_const_qualified() {
                            return Err("`++`/`--` requires modifiable lvalue".to_string());
                        }
                        Ok((inner, ValueCat::LValue, ith))
                    }
                    UnaryOp::PostInc | UnaryOp::PostDec => {
                        if let CxxType::Class(cid) = *inner.non_ref().unqualified() {
                            let op_nm = if *op == UnaryOp::PostInc {
                                "operator++"
                            } else {
                                "operator--"
                            };
                            let allows_nc = !inner.non_ref().is_const_qualified();
                            let (rty, nt) = self.resolve_method_sig_unevaluated(
                                cid,
                                op_nm,
                                None,
                                &[CxxType::i32_ty()],
                                &[false],
                                allows_nc,
                                ns,
                                cur_class,
                                env,
                            )?;
                            return Ok(Self::ret_type_to_uneval_tuple(rty, ith || !nt));
                        }
                        if icat != ValueCat::LValue || inner.non_ref().is_const_qualified() {
                            return Err("postfix `++`/`--` requires modifiable lvalue".to_string());
                        }
                        Ok((inner.decay(), ValueCat::PrValue, ith))
                    }
                    UnaryOp::LogNot => {
                        if let CxxType::Class(cid) = *inner.non_ref().unqualified() {
                            let allows_nc = !inner.non_ref().is_const_qualified();
                            if let Ok((rty, nt)) = self.resolve_method_sig_unevaluated(
                                cid, "operator!", None, &[], &[], allows_nc, ns, cur_class, env,
                            ) {
                                return Ok(Self::ret_type_to_uneval_tuple(rty, ith || !nt));
                            }
                        }
                        if self
                            .conversion_cost(
                                inner.non_ref(),
                                icat == ValueCat::LValue,
                                &CxxType::bool_ty(),
                            )
                            .is_none()
                        {
                            return Err("operand of `!` is not contextually convertible to `bool`".to_string());
                        }
                        if inner.vector_info().is_some() {
                            let mty = self.infer_vector_binary_type(
                                BinOp::Eq,
                                &inner.decay(),
                                &CxxType::i32_ty(),
                            )?;
                            return Ok((mty, ValueCat::PrValue, ith));
                        }
                        Ok((CxxType::bool_ty(), ValueCat::PrValue, ith))
                    }
                    UnaryOp::Plus | UnaryOp::Neg | UnaryOp::BitNot => {
                        if let CxxType::Class(cid) = *inner.non_ref().unqualified() {
                            let op_nm = match op {
                                UnaryOp::Plus => "operator+",
                                UnaryOp::Neg => "operator-",
                                _ => "operator~",
                            };
                            let allows_nc = !inner.non_ref().is_const_qualified();
                            let (rty, nt) = self.resolve_method_sig_unevaluated(
                                cid, op_nm, None, &[], &[], allows_nc, ns, cur_class, env,
                            )?;
                            return Ok(Self::ret_type_to_uneval_tuple(rty, ith || !nt));
                        }
                        if let Some((elem_b, _)) = inner.vector_info() {
                            if *op == UnaryOp::BitNot
                                && matches!(
                                    elem_b,
                                    BuiltinType::Float
                                        | BuiltinType::Double
                                        | BuiltinType::LongDouble
                                )
                            {
                                return Err(
                                    "`~` cannot be applied to floating-point SIMD vector"
                                        .to_string(),
                                );
                            }
                            return Ok((inner.decay(), ValueCat::PrValue, ith));
                        }
                        if !is_numeric_or_unscoped_enum(&inner, &self.enums)
                            && !(*op == UnaryOp::Plus && matches!(inner.decay(), CxxType::Ptr(_)))
                        {
                            return Err(format!("invalid operand to unary `{op:?}`"));
                        }
                        if *op == UnaryOp::BitNot && inner.is_float() {
                            return Err("`~` cannot be applied to floating-point type".to_string());
                        }
                        let res = if *op == UnaryOp::Plus && matches!(inner.decay(), CxxType::Ptr(_))
                        {
                            inner.decay()
                        } else {
                            common_cxx_numeric_type(&inner, &inner, &self.enums)
                        };
                        Ok((res, ValueCat::PrValue, ith))
                    }
                }
            }
            CxxExpr::Index { base, index } => {
                let (bty, bcat, bth) =
                    self.infer_expr_unevaluated_ext(base, local_tys, ns, cur_class, env)?;
                let (ity, icat, ith) =
                    self.infer_expr_unevaluated_ext(index, local_tys, ns, cur_class, env)?;
                if let CxxType::Class(cid) = *bty.non_ref().unqualified() {
                    let allows_nc = !bty.non_ref().is_const_qualified();
                    let (rty, nt) = self.resolve_method_sig_unevaluated(
                        cid,
                        "operator[]",
                        None,
                        std::slice::from_ref(ity.non_ref()),
                        &[icat == ValueCat::LValue],
                        allows_nc,
                        ns,
                        cur_class,
                        env,
                    )?;
                    return Ok(Self::ret_type_to_uneval_tuple(rty, bth || ith || !nt));
                }
                let _ = bcat;
                if let Some((elem_b, _)) = bty.vector_info()
                    && is_numeric_or_unscoped_enum(&ity, &self.enums)
                {
                    let mut elem_ty = CxxType::Builtin(elem_b);
                    if bty.non_ref().is_const_qualified() {
                        elem_ty = elem_ty.with_const();
                    }
                    let cat = if bcat == ValueCat::LValue {
                        ValueCat::LValue
                    } else {
                        ValueCat::PrValue
                    };
                    return Ok((elem_ty, cat, bth || ith));
                }
                match bty.non_ref().unqualified() {
                    CxxType::Ptr(elem) | CxxType::Array(elem, _)
                        if !elem.is_void() && is_numeric_or_unscoped_enum(&ity, &self.enums) =>
                    {
                        Ok(((**elem).clone(), ValueCat::LValue, bth || ith))
                    }
                    _ => Err("invalid subscript expression".to_string()),
                }
            }
            CxxExpr::Binary { op, lhs, rhs } => {
                let (lt, lcat, lth) =
                    self.infer_expr_unevaluated_ext(lhs, local_tys, ns, cur_class, env)?;
                let (rt, rcat, rth) =
                    self.infer_expr_unevaluated_ext(rhs, local_tys, ns, cur_class, env)?;
                if *op == BinOp::Comma {
                    return Ok((rt, rcat, lth || rth));
                }
                let has_ud = matches!(
                    lt.non_ref().unqualified(),
                    CxxType::Class(_) | CxxType::Enum(_)
                ) || matches!(
                    rt.non_ref().unqualified(),
                    CxxType::Class(_) | CxxType::Enum(_)
                );
                if has_ud && let Some(opk) = op.to_operator_kind() {
                    let op_nm = operator_func_name(opk);
                    if let CxxType::Class(cid) = *lt.non_ref().unqualified() {
                        let allows_nc = !lt.non_ref().is_const_qualified();
                        if let Ok((rty, nt)) = self.resolve_method_sig_unevaluated(
                            cid,
                            op_nm,
                            None,
                            std::slice::from_ref(rt.non_ref()),
                            &[rcat == ValueCat::LValue],
                            allows_nc,
                            ns,
                            cur_class,
                            env,
                        ) {
                            return Ok(Self::ret_type_to_uneval_tuple(rty, lth || rth || !nt));
                        }
                    }
                    if *op != BinOp::Assign {
                        let qn = CxxQualName::simple(op_nm.to_string());
                        let atys = [lt.non_ref().clone(), rt.non_ref().clone()];
                        let alvs = [lcat == ValueCat::LValue, rcat == ValueCat::LValue];
                        if let Ok((rty, nt)) = self.resolve_free_sig_unevaluated(
                            &qn, &atys, &alvs, ns, cur_class, env,
                        ) {
                            return Ok(Self::ret_type_to_uneval_tuple(rty, lth || rth || !nt));
                        }
                    }
                }

                if op.is_assignment() {
                    if lcat != ValueCat::LValue || lt.non_ref().is_const_qualified() {
                        return Err("assignment requires modifiable lvalue".to_string());
                    }
                    if lt.vector_info().is_some() {
                        if let Some(base_op) = op.compound_base() {
                            let _ = self.infer_vector_binary_type(base_op, &lt.decay(), &rt.decay())?;
                        } else if self
                            .conversion_cost(
                                rt.non_ref(),
                                rcat == ValueCat::LValue,
                                &lt.decay(),
                            )
                            .is_none()
                        {
                            return Err("incompatible vector rhs in assignment".to_string());
                        }
                        return Ok((lt, ValueCat::LValue, lth || rth));
                    }
                    if let CxxType::Class(lcid) = *lt.non_ref().unqualified() {
                        if *op == BinOp::Assign {
                            let lhs_ref = CxxType::LValueRef(Box::new(CxxType::Class(lcid)));
                            let rhs_tr = match rcat {
                                ValueCat::LValue => CxxType::LValueRef(Box::new(rt.non_ref().clone())),
                                ValueCat::XValue => CxxType::RValueRef(Box::new(rt.non_ref().clone())),
                                ValueCat::PrValue => rt.non_ref().clone(),
                            };
                            let (ok, nt) = self.eval_assignable_for_sfinae(&lhs_ref, &rhs_tr);
                            if !ok {
                                return Err("class is not assignable".to_string());
                            }
                            return Ok((lt, ValueCat::LValue, lth || rth || !nt));
                        }
                        return Err("no overloaded compound assignment on class".to_string());
                    }
                    if self
                        .conversion_cost(
                            rt.non_ref(),
                            rcat == ValueCat::LValue,
                            &lt.decay(),
                        )
                        .is_none()
                    {
                        return Err("incompatible rhs in scalar assignment".to_string());
                    }
                    return Ok((lt, ValueCat::LValue, lth || rth));
                }

                let ld = lt.decay();
                let rd = rt.decay();
                if ld.vector_info().is_some() || rd.vector_info().is_some() {
                    let vres = self.infer_vector_binary_type(*op, &ld, &rd)?;
                    return Ok((vres, ValueCat::PrValue, lth || rth));
                }
                if matches!(op, BinOp::LogAnd | BinOp::LogOr) {
                    if self
                        .conversion_cost(lt.non_ref(), lcat == ValueCat::LValue, &CxxType::bool_ty())
                        .is_some()
                        && self
                            .conversion_cost(
                                rt.non_ref(),
                                rcat == ValueCat::LValue,
                                &CxxType::bool_ty(),
                            )
                            .is_some()
                    {
                        return Ok((CxxType::bool_ty(), ValueCat::PrValue, lth || rth));
                    }
                    return Err("operands of `&&`/`||` not convertible to `bool`".to_string());
                }
                if matches!(op, BinOp::Eq | BinOp::Ne) {
                    let ptr_cmp = (matches!(ld, CxxType::Ptr(_))
                        && (matches!(rd, CxxType::Builtin(BuiltinType::Nullptr))
                            || self.conversion_cost(&ld, false, &rd).is_some()
                            || self.conversion_cost(&rd, false, &ld).is_some()))
                        || (matches!(rd, CxxType::Ptr(_))
                            && matches!(ld, CxxType::Builtin(BuiltinType::Nullptr)))
                        || (matches!(ld, CxxType::Builtin(BuiltinType::Nullptr))
                            && matches!(rd, CxxType::Builtin(BuiltinType::Nullptr)));
                    let mp_cmp = (ld.is_member_ptr()
                        && (matches!(rd, CxxType::Builtin(BuiltinType::Nullptr))
                            || self.conversion_cost(&ld, false, &rd).is_some()
                            || self.conversion_cost(&rd, false, &ld).is_some()))
                        || (rd.is_member_ptr()
                            && matches!(ld, CxxType::Builtin(BuiltinType::Nullptr)));
                    let enum_cmp = matches!((&ld, &rd), (CxxType::Enum(a), CxxType::Enum(b)) if a == b);
                    if ptr_cmp
                        || mp_cmp
                        || enum_cmp
                        || (is_numeric_or_unscoped_enum(&ld, &self.enums)
                            && is_numeric_or_unscoped_enum(&rd, &self.enums))
                    {
                        return Ok((CxxType::bool_ty(), ValueCat::PrValue, lth || rth));
                    }
                    return Err("incomparable operands in `==`/`!=`".to_string());
                }
                if matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Spaceship) {
                    let ptr_ord = matches!((&ld, &rd), (CxxType::Ptr(_), CxxType::Ptr(_)))
                        && (self.conversion_cost(&ld, false, &rd).is_some()
                            || self.conversion_cost(&rd, false, &ld).is_some());
                    let enum_ord =
                        matches!((&ld, &rd), (CxxType::Enum(a), CxxType::Enum(b)) if a == b);
                    if ptr_ord
                        || enum_ord
                        || (is_numeric_or_unscoped_enum(&ld, &self.enums)
                            && is_numeric_or_unscoped_enum(&rd, &self.enums))
                    {
                        return Ok((
                            if *op == BinOp::Spaceship {
                                CxxType::i32_ty()
                            } else {
                                CxxType::bool_ty()
                            },
                            ValueCat::PrValue,
                            lth || rth,
                        ));
                    }
                    return Err("incomparable operands in relational operator".to_string());
                }
                if *op == BinOp::Add {
                    if matches!(ld, CxxType::Ptr(_)) && is_numeric_or_unscoped_enum(&rd, &self.enums) {
                        return Ok((ld, ValueCat::PrValue, lth || rth));
                    }
                    if matches!(rd, CxxType::Ptr(_)) && is_numeric_or_unscoped_enum(&ld, &self.enums) {
                        return Ok((rd, ValueCat::PrValue, lth || rth));
                    }
                }
                if *op == BinOp::Sub {
                    if matches!(ld, CxxType::Ptr(_)) && is_numeric_or_unscoped_enum(&rd, &self.enums) {
                        return Ok((ld, ValueCat::PrValue, lth || rth));
                    }
                    if matches!((&ld, &rd), (CxxType::Ptr(a), CxxType::Ptr(b)) if a.unqualified() == b.unqualified())
                    {
                        return Ok((
                            CxxType::Builtin(BuiltinType::Long),
                            ValueCat::PrValue,
                            lth || rth,
                        ));
                    }
                }
                if is_numeric_or_unscoped_enum(&ld, &self.enums)
                    && is_numeric_or_unscoped_enum(&rd, &self.enums)
                {
                    if matches!(
                        op,
                        BinOp::Rem | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr
                    ) && (ld.is_float() || rd.is_float())
                    {
                        return Err("bitwise/modulo operator invalid on floating-point".to_string());
                    }
                    return Ok((
                        common_cxx_numeric_type(&ld, &rd, &self.enums),
                        ValueCat::PrValue,
                        lth || rth,
                    ));
                }
                Err(format!("invalid binary `{op:?}` operands"))
            }
            CxxExpr::Ternary {
                cond,
                then_e,
                else_e,
            } => {
                let (ct, ccat, cth) =
                    self.infer_expr_unevaluated_ext(cond, local_tys, ns, cur_class, env)?;
                if self
                    .conversion_cost(ct.non_ref(), ccat == ValueCat::LValue, &CxxType::bool_ty())
                    .is_none()
                {
                    return Err("ternary condition not convertible to `bool`".to_string());
                }
                let (lt, lcat, lth) =
                    self.infer_expr_unevaluated_ext(then_e, local_tys, ns, cur_class, env)?;
                let (rt, rcat, rth) =
                    self.infer_expr_unevaluated_ext(else_e, local_tys, ns, cur_class, env)?;
                let th = cth || lth || rth;
                if lt.is_void() && rt.is_void() {
                    return Ok((CxxType::void(), ValueCat::PrValue, th));
                }
                if matches!(then_e.as_ref(), CxxExpr::Throw(_)) && !rt.is_void() {
                    return Ok((rt, rcat, th));
                }
                if matches!(else_e.as_ref(), CxxExpr::Throw(_)) && !lt.is_void() {
                    return Ok((lt, lcat, th));
                }
                if lt.is_void() || rt.is_void() {
                    return Err("mismatched `void` in ternary operator".to_string());
                }
                if lcat == rcat && lt.non_ref() == rt.non_ref() {
                    return Ok((lt, lcat, th));
                }
                let ld = lt.decay();
                let rd = rt.decay();
                if ld == rd {
                    return Ok((ld, ValueCat::PrValue, th));
                }
                if is_numeric_or_unscoped_enum(&ld, &self.enums)
                    && is_numeric_or_unscoped_enum(&rd, &self.enums)
                {
                    return Ok((
                        common_cxx_numeric_type(&ld, &rd, &self.enums),
                        ValueCat::PrValue,
                        th,
                    ));
                }
                if self.conversion_cost(lt.non_ref(), lcat == ValueCat::LValue, &rd).is_some()
                    && self
                        .conversion_cost(rt.non_ref(), rcat == ValueCat::LValue, &ld)
                        .is_none()
                {
                    return Ok((rd, ValueCat::PrValue, th));
                }
                if self.conversion_cost(rt.non_ref(), rcat == ValueCat::LValue, &ld).is_some()
                    && self
                        .conversion_cost(lt.non_ref(), lcat == ValueCat::LValue, &rd)
                        .is_none()
                {
                    return Ok((ld, ValueCat::PrValue, th));
                }
                Err("incompatible operand types in ternary `?:`".to_string())
            }
            CxxExpr::Fold { op, lhs, rhs, .. } => {
                if matches!(op, BinOp::LogAnd | BinOp::LogOr) {
                    return Ok((CxxType::bool_ty(), ValueCat::PrValue, false));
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
                    return Ok((CxxType::i32_ty(), ValueCat::PrValue, false));
                }
                let mut acc = self
                    .infer_expr_unevaluated_ext(&elems[0], local_tys, ns, cur_class, env)?
                    .0;
                for e in &elems[1..] {
                    let t = self
                        .infer_expr_unevaluated_ext(e, local_tys, ns, cur_class, env)?
                        .0;
                    acc = common_cxx_numeric_type(&acc, &t, &self.enums);
                }
                Ok((acc, ValueCat::PrValue, false))
            }
            CxxExpr::Call { callee, args } => {
                self.infer_call_unevaluated(callee, args, local_tys, ns, cur_class, env)
            }
            CxxExpr::Lambda { .. } => Ok((CxxType::i32_ty(), ValueCat::PrValue, false)),
            _ => Err("unsupported expression in unevaluated context".to_string()),
        }
    }

    fn ret_type_to_uneval_tuple(ret_ty: CxxType, can_throw: bool) -> (CxxType, ValueCat, bool) {
        if ret_ty.is_lvalue_ref() {
            (ret_ty.non_ref().clone(), ValueCat::LValue, can_throw)
        } else if ret_ty.is_rvalue_ref() {
            (ret_ty.non_ref().clone(), ValueCat::XValue, can_throw)
        } else {
            (ret_ty, ValueCat::PrValue, can_throw)
        }
    }

    fn eval_destructible_for_sfinae(&self, ty: &CxxType) -> (bool, bool) {
        if ty.is_ref() {
            return (true, true);
        }
        if ty.is_void() {
            return (false, false);
        }
        match ty.unqualified() {
            CxxType::Function(_) | CxxType::Array(_, 0) => (false, false),
            CxxType::Array(elem, _) => self.eval_destructible_for_sfinae(elem),
            CxxType::Class(cid) => {
                let cls = &self.classes[cid.0 as usize];
                if cls.has_deleted_dtor {
                    return (false, false);
                }
                if let Some(d_inst) = cls.dtor_inst {
                    let d_ast = &self.func_asts[self.func_instances[d_inst.0 as usize].ast_idx];
                    let explicit_false =
                        matches!(d_ast.noexcept_expr, Some(CxxExpr::BoolLit(false)));
                    return (true, !explicit_false);
                }
                (true, true)
            }
            _ => (true, true),
        }
    }

    fn eval_constructible_for_sfinae(
        &mut self,
        target: &CxxType,
        args: &[CxxType],
    ) -> (bool, bool, bool) {
        let te_target = self.cxx_type_to_expr(target);
        let mut te_args = Vec::with_capacity(1 + args.len());
        te_args.push(te_target);
        for a in args {
            te_args.push(self.cxx_type_to_expr(a));
        }
        let empty = TemplateSubstEnv::default();
        let ok = self
            .eval_type_trait(TypeTraitKind::IsConstructible, &te_args, &[], None, &empty)
            .unwrap_or(false);
        let nt = ok
            && self
                .eval_type_trait(
                    TypeTraitKind::IsNothrowConstructible,
                    &te_args,
                    &[],
                    None,
                    &empty,
                )
                .unwrap_or(false);
        (ok, false, nt)
    }

    fn eval_assignable_for_sfinae(&mut self, lhs: &CxxType, rhs: &CxxType) -> (bool, bool) {
        let te_args = vec![self.cxx_type_to_expr(lhs), self.cxx_type_to_expr(rhs)];
        let empty = TemplateSubstEnv::default();
        let ok = self
            .eval_type_trait(TypeTraitKind::IsAssignable, &te_args, &[], None, &empty)
            .unwrap_or(false);
        let nt = ok
            && self
                .eval_type_trait(
                    TypeTraitKind::IsNothrowAssignable,
                    &te_args,
                    &[],
                    None,
                    &empty,
                )
                .unwrap_or(false);
        (ok, nt)
    }

    fn infer_call_unevaluated(
        &mut self,
        callee_e: &CxxExpr,
        raw_args: &[CxxCallArg],
        local_tys: &FxHashMap<String, CxxType>,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<(CxxType, ValueCat, bool), String> {
        if let CxxExpr::Name(qn) = callee_e {
            let is_local = qn
                .as_single_ident()
                .is_some_and(|s| local_tys.contains_key(s));
            if !is_local
                && (self.resolve_class_group_fq(ns, qn, qn.segments.len()).is_some()
                    || self
                        .resolve_type_expr(&CxxTypeExpr::Named(qn.clone()), ns, cur_class, env)
                        .is_ok())
            {
                return self.infer_expr_unevaluated_ext(
                    &CxxExpr::Construct {
                        ty: CxxTypeExpr::Named(qn.clone()),
                        args: raw_args.to_vec(),
                        is_brace: false,
                    },
                    local_tys,
                    ns,
                    cur_class,
                    env,
                );
            }
        }

        let exp_args = self.expand_call_args(raw_args, env)?;
        let mut arg_tys = Vec::with_capacity(exp_args.len());
        let mut arg_lvals = Vec::with_capacity(exp_args.len());
        let mut args_throw = false;
        for ae in &exp_args {
            let (at, acat, ath) =
                self.infer_expr_unevaluated_ext(ae, local_tys, ns, cur_class, env)?;
            args_throw |= ath;
            arg_tys.push(at.non_ref().clone());
            arg_lvals.push(acat == ValueCat::LValue);
        }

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
                if !arg_tys.is_empty() {
                    return Err("destructor call takes 0 arguments".to_string());
                }
                let (_, _, dth) =
                    self.infer_expr_unevaluated_ext(callee_e, local_tys, ns, cur_class, env)?;
                return Ok((CxxType::void(), ValueCat::PrValue, args_throw || dth));
            }
            let (bty, _, bth) =
                self.infer_expr_unevaluated_ext(base, local_tys, ns, cur_class, env)?;
            let obj_ty = if *is_arrow {
                match bty.non_ref().unqualified() {
                    CxxType::Ptr(inner) => (**inner).clone(),
                    _ => return Err("`->` method call on non-pointer".to_string()),
                }
            } else {
                bty.non_ref().clone()
            };
            let allows_nc = !obj_ty.is_const_qualified();
            let CxxType::Class(cid) = *obj_ty.unqualified() else {
                return Err("method call on non-class".to_string());
            };
            let lookup_cid =
                self.resolve_member_qualifier(cid, qualifier.as_ref(), ns, cur_class, env)?;
            if let Some(target) = conversion_type {
                let (_, _, _, ret, nt) = self
                    .select_named_conversion(lookup_cid, target, allows_nc, ns, cur_class, env)?;
                return Ok(Self::ret_type_to_uneval_tuple(ret, bth || !nt));
            }
            let (rty, nt) = self.resolve_method_sig_unevaluated(
                lookup_cid,
                field,
                template_args.as_deref(),
                &arg_tys,
                &arg_lvals,
                allows_nc,
                ns,
                cur_class,
                env,
            )?;
            return Ok(Self::ret_type_to_uneval_tuple(rty, args_throw || bth || !nt));
        }

        if let CxxExpr::MemberPtrAccess { .. } = callee_e {
            let (fn_ty, _, mth) =
                self.infer_expr_unevaluated_ext(callee_e, local_tys, ns, cur_class, env)?;
            let CxxType::Function(ft) = fn_ty else {
                return Err("calling a pointer-to-data-member as a function".to_string());
            };
            if ft.is_variadic {
                if arg_tys.len() < ft.params.len() {
                    return Err("too few arguments to PMF call".to_string());
                }
            } else if arg_tys.len() != ft.params.len() {
                return Err("wrong number of arguments to PMF call".to_string());
            }
            for (i, pty) in ft.params.iter().enumerate() {
                if self.conversion_cost(&arg_tys[i], arg_lvals[i], pty).is_none() {
                    return Err("incompatible argument in PMF call".to_string());
                }
            }
            return Ok(Self::ret_type_to_uneval_tuple(
                (*ft.ret).clone(),
                args_throw || mth || !ft.is_noexcept,
            ));
        }

        if let CxxExpr::Name(qn) = callee_e {
            if let Some(single) = qn.as_single_ident()
                && !local_tys.contains_key(single)
            {
                let allow_simd_builtin = single.starts_with("__builtin_")
                    || single.starts_with("__gpucc_v128_")
                    || !self.func_by_short_name.contains_key(single);
                if allow_simd_builtin
                    && let Some(simd_ret) = self.infer_simd_builtin_return_type(single, &arg_tys)?
                {
                    return Ok((simd_ret, ValueCat::PrValue, false));
                }
                match single {
                    "__builtin_addressof" => {
                        if arg_tys.len() != 1 || !arg_lvals[0] {
                            return Err("`__builtin_addressof` requires 1 lvalue".to_string());
                        }
                        return Ok((
                            CxxType::Ptr(Box::new(arg_tys[0].clone())),
                            ValueCat::PrValue,
                            false,
                        ));
                    }
                    "__builtin_assume_aligned" => {
                        if arg_tys.len() != 2 && arg_tys.len() != 3 {
                            return Err(
                                "`__builtin_assume_aligned` expects 2 or 3 arguments".to_string()
                            );
                        }
                        if !matches!(
                            arg_tys[0].non_ref().decay().unqualified(),
                            CxxType::Ptr(_) | CxxType::Builtin(BuiltinType::Nullptr)
                        ) {
                            return Err(
                                "`__builtin_assume_aligned` first argument must be a pointer"
                                    .to_string(),
                            );
                        }
                        return Ok((
                            CxxType::Ptr(Box::new(CxxType::void())),
                            ValueCat::PrValue,
                            false,
                        ));
                    }
                    "__builtin_assume" => {
                        if arg_tys.len() != 1 {
                            return Err("`__builtin_assume` expects 1 argument".to_string());
                        }
                        if arg_tys[0].is_void() {
                            return Err(
                                "`__builtin_assume` argument must be contextually convertible to `bool`"
                                    .to_string(),
                            );
                        }
                        return Ok((CxxType::void(), ValueCat::PrValue, false));
                    }
                    "__builtin_unreachable" | "__builtin_trap" | "__builtin_abort" => {
                        return Ok((CxxType::void(), ValueCat::PrValue, false));
                    }
                    "__builtin_is_constant_evaluated"
                    | "__builtin_is_corresponding_member"
                    | "__builtin_is_pointer_interconvertible_with_class" => {
                        return Ok((CxxType::bool_ty(), ValueCat::PrValue, false));
                    }
                    "__builtin_huge_valf" | "__builtin_inff" | "__builtin_nanf"
                    | "__builtin_nansf" => {
                        return Ok((
                            CxxType::Builtin(BuiltinType::Float),
                            ValueCat::PrValue,
                            false,
                        ));
                    }
                    "__builtin_huge_val"
                    | "__builtin_huge_vall"
                    | "__builtin_huge_valf128"
                    | "__builtin_inf"
                    | "__builtin_infl"
                    | "__builtin_inff128"
                    | "__builtin_nan"
                    | "__builtin_nanl"
                    | "__builtin_nanf128"
                    | "__builtin_nans"
                    | "__builtin_nansl"
                    | "__builtin_nansf128" => {
                        return Ok((
                            CxxType::Builtin(BuiltinType::Double),
                            ValueCat::PrValue,
                            false,
                        ));
                    }
                    _ => {}
                }
            }
            if qn.segments.len() == 2
                && qn.segments[0].0 == "std"
                && qn.segments[1].0 == "addressof"
                && arg_tys.len() == 1
                && arg_lvals[0]
            {
                return Ok((
                    CxxType::Ptr(Box::new(arg_tys[0].clone())),
                    ValueCat::PrValue,
                    false,
                ));
            }

            if !qn.global_root
                && qn.segments.len() == 1
                && !local_tys.contains_key(&qn.segments[0].0)
                && let Some(cid) = cur_class
            {
                let (mname, mtargs) = &qn.segments[0];
                if let Ok((rty, nt)) = self.resolve_method_sig_unevaluated(
                    cid,
                    mname,
                    mtargs.as_deref(),
                    &arg_tys,
                    &arg_lvals,
                    true,
                    ns,
                    cur_class,
                    env,
                ) {
                    return Ok(Self::ret_type_to_uneval_tuple(rty, args_throw || !nt));
                }
            }

            if !qn
                .as_single_ident()
                .is_some_and(|s| local_tys.contains_key(s))
            {
                match self
                    .resolve_free_sig_unevaluated(qn, &arg_tys, &arg_lvals, ns, cur_class, env)
                {
                    Ok((rty, nt)) => {
                        return Ok(Self::ret_type_to_uneval_tuple(rty, args_throw || !nt));
                    }
                    Err(e) => {
                        if qn.segments.len() == 1 && qn.segments[0].1.is_none() {
                            match (qn.segments[0].0.as_str(), arg_tys.len()) {
                                ("operator new" | "operator new[]", 1)
                                    if Self::type_is_integral(arg_tys[0].non_ref().unqualified()) =>
                                {
                                    return Ok((
                                        CxxType::Ptr(Box::new(CxxType::void())),
                                        ValueCat::PrValue,
                                        true,
                                    ));
                                }
                                ("operator delete" | "operator delete[]", 1 | 2)
                                    if matches!(
                                        arg_tys[0].non_ref().decay().unqualified(),
                                        CxxType::Ptr(_) | CxxType::Builtin(BuiltinType::Nullptr)
                                    ) && (arg_tys.len() == 1
                                        || Self::type_is_integral(
                                            arg_tys[1].non_ref().unqualified(),
                                        )) =>
                                {
                                    return Ok((CxxType::void(), ValueCat::PrValue, args_throw));
                                }
                                _ => {}
                            }
                        }
                        super::types::sfinae_trace(|| {
                            format!(
                                "unevaluated call `{}` rejected: {e}",
                                qn.segments.last().unwrap().0
                            )
                        });
                    }
                }
            }
        }

        let (cty, _, cth) =
            self.infer_expr_unevaluated_ext(callee_e, local_tys, ns, cur_class, env)?;
        let target = cty.non_ref().unqualified();
        match target {
            CxxType::Function(ft) => {
                if (ft.is_variadic && arg_tys.len() < ft.params.len())
                    || (!ft.is_variadic && arg_tys.len() != ft.params.len())
                {
                    return Err("wrong arity for function call".to_string());
                }
                for (i, pty) in ft.params.iter().enumerate() {
                    if self.conversion_cost(&arg_tys[i], arg_lvals[i], pty).is_none() {
                        return Err("incompatible argument to function".to_string());
                    }
                }
                Ok(Self::ret_type_to_uneval_tuple(
                    (*ft.ret).clone(),
                    args_throw || cth || !ft.is_noexcept,
                ))
            }
            CxxType::Ptr(inner) if matches!(inner.unqualified(), CxxType::Function(_)) => {
                let CxxType::Function(ft) = inner.unqualified() else {
                    unreachable!()
                };
                if (ft.is_variadic && arg_tys.len() < ft.params.len())
                    || (!ft.is_variadic && arg_tys.len() != ft.params.len())
                {
                    return Err("wrong arity for function pointer call".to_string());
                }
                for (i, pty) in ft.params.iter().enumerate() {
                    if self.conversion_cost(&arg_tys[i], arg_lvals[i], pty).is_none() {
                        return Err("incompatible argument to function pointer".to_string());
                    }
                }
                Ok(Self::ret_type_to_uneval_tuple(
                    (*ft.ret).clone(),
                    args_throw || cth || !ft.is_noexcept,
                ))
            }
            CxxType::Class(cid) => {
                let cid = *cid;
                let allows_nc = !cty.non_ref().is_const_qualified();
                let (rty, nt) = self.resolve_method_sig_unevaluated(
                    cid,
                    "operator()",
                    None,
                    &arg_tys,
                    &arg_lvals,
                    allows_nc,
                    ns,
                    cur_class,
                    env,
                )?;
                Ok(Self::ret_type_to_uneval_tuple(rty, args_throw || cth || !nt))
            }
            _ => Err("expression is not callable".to_string()),
        }
    }

    pub(super) fn try_resolve_member_ptr_literal_type(
        &mut self,
        qn: &CxxQualName,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<Option<CxxType>, String> {
        if qn.segments.len() < 2 {
            return Ok(None);
        }
        let prefix_len = qn.segments.len() - 1;
        let prefix_te = CxxTypeExpr::Named(CxxQualName {
            global_root: qn.global_root,
            segments: qn.segments[..prefix_len].to_vec(),
        });
        let Ok(pty) = self.resolve_type_expr(&prefix_te, ns, cur_class, env) else {
            return Ok(None);
        };
        let CxxType::Class(cid) = *pty.unqualified() else {
            return Ok(None);
        };
        let member = &qn.segments[prefix_len].0;
        if let Some((owner_cid, hir_fidx, fty)) = self.find_field_in_hierarchy(cid, member) {
            if hir_fidx.is_bitfield() {
                return Err("cannot form pointer-to-member to bit-field".to_string());
            }
            return Ok(Some(CxxType::MemberPtr {
                class_ty: Box::new(CxxType::Class(owner_cid)),
                member_ty: Box::new(fty.non_ref().clone()),
            }));
        }
        for owner_cid in self.class_lookup_order(cid) {
            let mids = self.classes[owner_cid.0 as usize].method_ast_ids.clone();
            for mid in mids {
                let m = self.func_asts[mid].clone();
                if &m.name == member && !m.is_static && m.tparams.is_empty() {
                    let cls_env = self.classes[owner_cid.0 as usize].subst_env.clone();
                    let ret = self.resolve_type_expr(&m.ret_ty, &m.ns_path, Some(owner_cid), &cls_env)?;
                    let mut ps = Vec::with_capacity(m.params.len());
                    for p in &m.params {
                        let pt = self.resolve_type_expr(&p.ty, &m.ns_path, Some(owner_cid), &cls_env)?;
                        ps.push(Self::normalize_fn_param_type(pt)?);
                    }
                    let fn_ty = CxxType::Function(CxxFnType {
                        ret: Box::new(ret),
                        params: ps,
                        is_variadic: m.is_c_variadic,
                        is_const: m.is_const_method,
                        is_volatile: false,
                        ref_qual: m.ref_qual,
                        is_noexcept: m.is_noexcept,
                    });
                    return Ok(Some(CxxType::MemberPtr {
                        class_ty: Box::new(CxxType::Class(owner_cid)),
                        member_ty: Box::new(fn_ty),
                    }));
                }
            }
        }
        Ok(None)
    }

    pub(super) fn try_resolve_named_func_type(
        &mut self,
        qn: &CxxQualName,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<Option<CxxType>, String> {
        let (short, raw_targs) = qn.segments.last().unwrap();
        let cands = self
            .func_by_short_name
            .get(short)
            .cloned()
            .unwrap_or_default();
        if cands.is_empty() {
            return Ok(None);
        }
        let allowed = self.build_allowed_namespaces_for_call(qn, &[], ns);
        for ast_idx in cands {
            let ast = self.func_asts[ast_idx].clone();
            if ast.enclosing_class.is_some() || !allowed.iter().any(|a| a == &ast.ns_path) {
                continue;
            }
            let mut f_env = TemplateSubstEnv::default();
            if !ast.tparams.is_empty() {
                let Some(rt) = raw_targs.as_deref() else {
                    continue;
                };
                let Ok(ct) = self.resolve_concrete_template_args(
                    rt,
                    Some(&ast.tparams),
                    ns,
                    cur_class,
                    env,
                ) else {
                    continue;
                };
                if self
                    .bind_template_params_with_packs(&ast.tparams, &ct, &mut f_env)
                    .is_err()
                {
                    continue;
                }
            }
            let Ok(ret) = self.resolve_type_expr(&ast.ret_ty, &ast.ns_path, None, &f_env) else {
                continue;
            };
            let mut ps = Vec::new();
            let mut ok = true;
            for p in &ast.params {
                if let Ok(pt) = self.resolve_type_expr(&p.ty, &ast.ns_path, None, &f_env)
                    && let Ok(npt) = Self::normalize_fn_param_type(pt)
                {
                    ps.push(npt);
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            return Ok(Some(CxxType::Function(CxxFnType {
                ret: Box::new(ret),
                params: ps,
                is_variadic: ast.is_c_variadic,
                is_const: false,
                is_volatile: false,
                ref_qual: FnRefQual::None,
                is_noexcept: ast.is_noexcept,
            })));
        }
        Ok(None)
    }

    // --- Function & Method Overload + Template Deduction ---

    pub(super) fn conversion_cost(
        &self,
        from_ty: &CxxType,
        from_is_lval: bool,
        to_ty: &CxxType,
    ) -> Option<u32> {
        self.conversion_cost_inner(from_ty, from_is_lval, to_ty, true)
    }

    fn conversion_cost_inner(
        &self,
        from_ty: &CxxType,
        from_is_lval: bool,
        to_ty: &CxxType,
        allow_udc: bool,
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
            if from_is_lval
                && (!from_is_const || to_is_const)
                && from_ty.non_ref().unqualified() == target_base
            {
                return Some(0);
            }
            if !to_is_const {
                if !from_is_lval || from_is_const {
                    if allow_udc
                        && let CxxType::Class(fcid) = &from_d
                        && let Some(c) = self.try_conversion_op_cost(*fcid, !from_is_const, to_ty)
                    {
                        return Some(c);
                    }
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
                if allow_udc
                    && let CxxType::Class(fcid) = &from_d
                    && let Some(c) = self.try_conversion_op_cost(*fcid, true, to_ty)
                {
                    return Some(c);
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
                if matches!(target_base, CxxType::Ptr(_)) && matches!(from_d, CxxType::Ptr(_)) {
                    return self.conversion_cost_inner(&from_d, from_is_lval, target_base, false);
                }
                if is_numeric_or_unscoped_enum(&from_d, &self.enums)
                    && is_numeric_or_unscoped_enum(target_base, &self.enums)
                    && !matches!(target_base, CxxType::Enum(_))
                {
                    return Some(3);
                }
                if allow_udc
                    && let CxxType::Class(fcid) = &from_d
                    && let Some(c) = self.try_conversion_op_cost(*fcid, !from_is_const, to_ty)
                {
                    return Some(c);
                }
                if allow_udc
                    && let CxxType::Class(tcid) = target_base
                    && let Some(c) = self.try_converting_ctor_cost(*tcid, from_ty, from_is_lval)
                {
                    return Some(c);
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
            if allow_udc
                && let CxxType::Class(fcid) = &from_d
                && let Some(c) = self.try_conversion_op_cost(*fcid, !from_is_const, to_ty)
            {
                return Some(c);
            }
            if allow_udc
                && let CxxType::Class(tcid) = target_base
                && let Some(c) = self.try_converting_ctor_cost(*tcid, from_ty, from_is_lval)
            {
                return Some(c);
            }
            return None;
        }

        if from_d == to_d {
            return Some(0);
        }

        if let (CxxType::Class(fcid), CxxType::Class(tcid)) = (&from_d, &to_d)
            && self.is_same_or_base_of(*tcid, *fcid)
        {
            return Some(2);
        }

        if let CxxType::Ptr(to_inner) = &to_d {
            if matches!(from_d, CxxType::Builtin(BuiltinType::Nullptr)) {
                return Some(1);
            }
            if let CxxType::Ptr(from_inner) = &from_d {
                if let (CxxType::Function(fft), CxxType::Function(tft)) =
                    (from_inner.unqualified(), to_inner.unqualified())
                    && Self::fn_type_convertible(fft, tft)
                {
                    return Some(1);
                }
                let cv_ok = (!from_inner.is_const_qualified() || to_inner.is_const_qualified())
                    && (!from_inner.is_volatile_qualified() || to_inner.is_volatile_qualified());
                if !cv_ok {
                    return None;
                }
                if Self::ptr_qual_convertible(from_inner, to_inner) {
                    return Some(1);
                }
                if let (CxxType::Class(fcid), CxxType::Class(tcid)) =
                    (from_inner.unqualified(), to_inner.unqualified())
                    && self.is_same_or_base_of(*tcid, *fcid)
                {
                    return Some(1);
                }
                if to_inner.is_void() && !matches!(from_inner.unqualified(), CxxType::Function(_)) {
                    return Some(2);
                }
            }
            if allow_udc
                && let CxxType::Class(fcid) = &from_d
                && let Some(c) = self.try_conversion_op_cost(
                    *fcid,
                    !from_ty.non_ref().is_const_qualified(),
                    to_ty,
                )
            {
                return Some(c);
            }
            return None;
        }

        if let CxxType::MemberPtr {
            class_ty: to_cls,
            member_ty: to_mem,
        } = &to_d
        {
            if matches!(from_d, CxxType::Builtin(BuiltinType::Nullptr)) {
                return Some(1);
            }
            if let CxxType::MemberPtr {
                class_ty: from_cls,
                member_ty: from_mem,
            } = &from_d
                && let (CxxType::Class(fcid), CxxType::Class(tcid)) =
                    (from_cls.unqualified(), to_cls.unqualified())
                && self.is_same_or_base_of(*fcid, *tcid)
            {
                if let (CxxType::Function(fft), CxxType::Function(tft)) =
                    (from_mem.as_ref(), to_mem.as_ref())
                {
                    if Self::fn_type_convertible(fft, tft) {
                        return Some(1);
                    }
                } else {
                    let cv_ok = (!from_mem.is_const_qualified() || to_mem.is_const_qualified())
                        && (!from_mem.is_volatile_qualified() || to_mem.is_volatile_qualified());
                    if cv_ok && from_mem.unqualified() == to_mem.unqualified() {
                        return Some(1);
                    }
                }
            }
            return None;
        }

        if to_d.is_bool() && (matches!(from_d, CxxType::Ptr(_)) || from_d.is_member_ptr()) {
            return Some(3);
        }

        if is_numeric_or_unscoped_enum(&from_d, &self.enums)
            && is_numeric_or_unscoped_enum(&to_d, &self.enums)
            && !matches!(to_d, CxxType::Enum(_))
        {
            if !from_d.is_float() && !to_d.is_float() {
                return Some(2);
            }
            return Some(3);
        }

        if allow_udc
            && let CxxType::Class(fcid) = &from_d
            && let Some(c) = self.try_conversion_op_cost(
                *fcid,
                !from_ty.non_ref().is_const_qualified(),
                to_ty,
            )
        {
            return Some(c);
        }

        if allow_udc
            && let CxxType::Class(tcid) = &to_d
            && let Some(c) = self.try_converting_ctor_cost(*tcid, from_ty, from_is_lval)
        {
            return Some(c);
        }

        None
    }

    /// Implicit conversion `From -> To` through a non-`explicit`, non-template converting
    /// constructor of `To` (`[class.conv.ctor]`); its argument may only use a standard conversion.
    fn try_converting_ctor_cost(
        &self,
        tcid: ClassId,
        from_ty: &CxxType,
        from_is_lval: bool,
    ) -> Option<u32> {
        let cls = &self.classes[tcid.0 as usize];
        let mut best: Option<u32> = None;
        for &mid in &cls.method_ast_ids {
            let m = &self.func_asts[mid];
            if m.is_deleted
                || m.is_explicit
                || m.is_c_variadic
                || !m.tparams.is_empty()
                || !matches!(m.special, FuncSpecialKind::Constructor { .. })
                || m.params.is_empty()
                || m.params[0].is_pack
                || m.params.iter().skip(1).any(|p| p.default.is_none())
            {
                continue;
            }
            let Some(pty) = self.peek_resolved_type_immutable(&m.params[0].ty, tcid) else {
                continue;
            };
            // Copy / move constructors are not conversions from another type.
            if pty.non_ref().unqualified() == &CxxType::Class(tcid) {
                continue;
            }
            if let Some(sub) = self.conversion_cost_inner(from_ty, from_is_lval, &pty, false) {
                let c = 5 + sub;
                best = Some(best.map_or(c, |b| b.min(c)));
            }
        }
        best
    }

    /// Converting member templates, e.g. iterator -> const_iterator. Deduce
    /// their arguments and test SFINAE before admitting the user conversion.
    /// A second user conversion is not allowed for the constructor argument.
    fn has_converting_ctor_template(&mut self, cid: ClassId, from: &CxxType, lvalue: bool) -> bool {
        for id in self.classes[cid.0 as usize].method_ast_ids.clone() {
            let m = self.func_asts[id].clone();
            if !matches!(m.special, FuncSpecialKind::Constructor { .. }) || m.tparams.is_empty()
                || m.is_explicit || m.is_deleted || m.params.is_empty() || m.params[0].is_pack
                || m.params.iter().skip(1).any(|p| p.default.is_none())
            {
                continue;
            }
            let mut env = self.classes[cid.0 as usize].subst_env.clone();
            let Some(args) = self.try_deduce_func_template_args(
                &m, Some(cid), None, std::slice::from_ref(from), &[lvalue], &m.ns_path, Some(cid), &env,
            ) else { continue };
            if self.bind_template_params_with_packs(&m.tparams, &args, &mut env).is_ok()
                && self.check_type_param_constraints(&m.tparams, &m.ns_path, Some(cid), &env)
                && m.requires_clause.as_ref().is_none_or(|req|
                    self.eval_constraint_satisfied(req, &m.ns_path, Some(cid), &env))
                && let Ok(ty) = self.resolve_type_expr(&m.params[0].ty, &m.ns_path, Some(cid), &env)
                && self.conversion_cost_inner(from, lvalue, &ty, false).is_some()
            {
                return true;
            }
        }
        false
    }

    fn fn_type_convertible(from: &CxxFnType, to: &CxxFnType) -> bool {
        from.ret == to.ret
            && from.params == to.params
            && from.is_variadic == to.is_variadic
            && from.is_const == to.is_const
            && from.is_volatile == to.is_volatile
            && from.ref_qual == to.ref_qual
            && (from.is_noexcept == to.is_noexcept || (from.is_noexcept && !to.is_noexcept))
    }

    fn ptr_qual_convertible(from_inner: &CxxType, to_inner: &CxxType) -> bool {
        let cv_ok = (!from_inner.is_const_qualified() || to_inner.is_const_qualified())
            && (!from_inner.is_volatile_qualified() || to_inner.is_volatile_qualified());
        if !cv_ok {
            return false;
        }
        if from_inner.unqualified() == to_inner.unqualified() {
            return true;
        }
        if to_inner.is_const_qualified()
            && let (CxxType::Ptr(f_sub), CxxType::Ptr(t_sub)) =
                (from_inner.unqualified(), to_inner.unqualified())
        {
            return Self::ptr_qual_convertible(f_sub, t_sub);
        }
        false
    }

    fn try_conversion_op_cost(
        &self,
        cid: ClassId,
        allows_nonconst: bool,
        to_ty: &CxxType,
    ) -> Option<u32> {
        for c in self.class_lookup_order(cid) {
            let cls = &self.classes[c.0 as usize];
            for &mid in &cls.method_ast_ids {
                let m = &self.func_asts[mid];
                if m.is_deleted || (!allows_nonconst && !m.is_const_method) {
                    continue;
                }
                if let FuncSpecialKind::ConversionOp(ref conv_te) = m.special
                    && let Some(conv_ty) = self.peek_resolved_type_immutable(conv_te, c)
                {
                    let conv_lval = conv_ty.is_lvalue_ref();
                    if let Some(sub) =
                        self.conversion_cost_inner(conv_ty.non_ref(), conv_lval, to_ty, false)
                    {
                        return Some(4 + sub);
                    }
                }
            }
        }
        None
    }

    pub(super) fn peek_resolved_type_immutable(
        &self,
        te: &CxxTypeExpr,
        cid: ClassId,
    ) -> Option<CxxType> {
        match te {
            CxxTypeExpr::Builtin(b) => Some(CxxType::Builtin(*b)),
            CxxTypeExpr::Const(i) => Some(self.peek_resolved_type_immutable(i, cid)?.with_const()),
            CxxTypeExpr::Volatile(i) => {
                Some(self.peek_resolved_type_immutable(i, cid)?.with_volatile())
            }
            CxxTypeExpr::Ptr(i) => Some(CxxType::Ptr(Box::new(
                self.peek_resolved_type_immutable(i, cid)?,
            ))),
            CxxTypeExpr::LValueRef(i) => Some(CxxType::LValueRef(Box::new(
                self.peek_resolved_type_immutable(i, cid)?,
            ))),
            CxxTypeExpr::RValueRef(i) => Some(CxxType::RValueRef(Box::new(
                self.peek_resolved_type_immutable(i, cid)?,
            ))),
            CxxTypeExpr::Attributed { inner, .. } => self.peek_resolved_type_immutable(inner, cid),
            CxxTypeExpr::Named(qn) => {
                if let Some(s) = qn.as_single_ident() {
                    if let Some(t) = self.classes[cid.0 as usize].subst_env.types.get(s) {
                        return Some(t.clone());
                    }
                    let mut walk = Some(cid);
                    while let Some(wc) = walk {
                        if let Some(t) = self.classes[wc.0 as usize].type_aliases.get(s) {
                            return Some(t.clone());
                        }
                        walk = self.classes[wc.0 as usize].base_class;
                    }
                    if s == self.classes[cid.0 as usize].name {
                        return Some(CxxType::Class(cid)); // injected-class-name
                    }
                }
                // Already-instantiated non-template classes, enums and plain aliases.
                if qn.segments.iter().any(|(_, ta)| ta.is_some()) {
                    return None;
                }
                let ns = &self.classes[cid.0 as usize].ns_path;
                if let Some(fq) = self.resolve_class_group_fq(ns, qn, qn.segments.len())
                    && let Some(&found) = self.class_cache.get(&(fq, None))
                {
                    return Some(CxxType::Class(found));
                }
                let rel = qn
                    .segments
                    .iter()
                    .map(|(s, _)| s.as_str())
                    .collect::<Vec<_>>()
                    .join("::");
                if let Some(eid) = self.resolve_enum_fq(ns, &rel, qn.global_root) {
                    return Some(CxxType::Enum(eid));
                }
                for pfx in self.search_namespaces(ns) {
                    if let Some(t) = self.resolved_aliases.get(&join_ns_name(&pfx, &rel)) {
                        return Some(t.clone());
                    }
                }
                if qn.segments.len() == 1 || (qn.segments.len() == 2 && qn.segments[0].0 == "std") {
                    let short = qn.segments.last().unwrap().0.as_str();
                    if let Some(b) = super::parser_type::fallback_std_alias_builtin(short) {
                        return Some(CxxType::Builtin(b));
                    }
                }
                None
            }
            _ => None,
        }
    }

    pub(super) fn resolve_free_or_static_call_constexpr(
        &mut self,
        qn: &CxxQualName,
        arg_tys: &[CxxType],
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<FuncInstanceId, String> {
        if !qn.global_root && qn.segments.len() == 1
            && let Some(cid) = caller_class
        {
            let (name, args) = &qn.segments[0];
            if self.classes[cid.0 as usize].method_ast_ids.iter()
                .any(|&idx| self.func_asts[idx].name == *name && self.func_asts[idx].is_static)
            {
                return self.resolve_method_call_with_lvals(
                    cid, name, args.as_deref(), arg_tys, &vec![true; arg_tys.len()],
                    false, caller_ns, caller_class, caller_env,
                );
            }
        }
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

    /// For a braced argument `f(..., {a, b}, ...)`: the type of parameter `idx` when every
    /// overload of `qn` callable with `n_args` arguments is a non-template free function and
    /// they all agree on it. The braced list is then an initializer for exactly that type.
    pub(super) fn unique_param_type_for_braced_arg(
        &mut self,
        qn: &CxxQualName,
        idx: usize,
        n_args: usize,
        caller_ns: &[String],
    ) -> Option<CxxType> {
        let (short, raw_targs) = qn.segments.last()?;
        if raw_targs.is_some() {
            return None;
        }
        let cands = self.func_by_short_name.get(short).cloned().unwrap_or_default();
        let allowed = self.build_allowed_namespaces_for_call(qn, &[], caller_ns);
        let mut found: Option<CxxType> = None;
        for ast_idx in cands {
            let ast = self.func_asts[ast_idx].clone();
            if !allowed.iter().any(|a| a == &ast.ns_path) {
                continue;
            }
            let required = ast.params.iter().filter(|p| p.default.is_none() && !p.is_pack).count();
            let accepts = n_args >= required && (n_args <= ast.params.len() || ast.is_c_variadic);
            if !accepts {
                continue;
            }
            if ast.enclosing_class.is_some() || !ast.tparams.is_empty() || idx >= ast.params.len() {
                return None;
            }
            let env = TemplateSubstEnv::default();
            let pty = self
                .resolve_type_expr(&ast.params[idx].ty, &ast.ns_path, None, &env)
                .ok()?
                .decay();
            match &found {
                Some(prev) if *prev != pty => return None,
                _ => found = Some(pty),
            }
        }
        found
    }

    /// `T{a, b, ...}` / `T x = {a, b, ...}` phase one ([over.match.list]): a non-template
    /// constructor whose first parameter is `std::initializer_list<E>` (the others defaulted)
    /// is preferred whenever every element converts implicitly to `E`.
    pub(super) fn find_initializer_list_ctor(
        &mut self,
        cid: ClassId,
        elem_tys: &[(CxxType, bool)],
    ) -> Option<(ClassId, CxxType)> {
        let env = self.classes[cid.0 as usize].subst_env.clone();
        let mut best: Option<(u32, ClassId, CxxType)> = None;
        for mid in self.classes[cid.0 as usize].method_ast_ids.clone() {
            let ast = self.func_asts[mid].clone();
            if !matches!(ast.special, FuncSpecialKind::Constructor { .. })
                || !ast.tparams.is_empty()
                || ast.is_deleted
                || ast.params.is_empty()
                || ast.params[1..].iter().any(|p| p.default.is_none())
            {
                continue;
            }
            let Ok(p0) = self.resolve_type_expr(&ast.params[0].ty, &ast.ns_path, Some(cid), &env)
            else {
                continue;
            };
            let CxxType::Class(il_cid) = *p0.non_ref().unqualified() else {
                continue;
            };
            let Some(elem_ty) = self.is_std_initializer_list_class(il_cid) else {
                continue;
            };
            let mut total = 0u32;
            let mut ok = true;
            for (ety, is_lv) in elem_tys {
                match self.conversion_cost(ety, *is_lv, &elem_ty) {
                    Some(c) => total += c,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && best.as_ref().is_none_or(|(c, _, _)| total < *c) {
                best = Some((total, il_cid, elem_ty));
            }
        }
        best.map(|(_, il, e)| (il, e))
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

        let allowed_namespaces = self.build_allowed_namespaces_for_call(qn, arg_tys, caller_ns);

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

    /// Build the list of namespaces searched for `qn(arg_tys...)`, combining lexical + `using namespace`
    /// scopes with `using ns::fn;` declarations AND ISO C++ `[basic.lookup.argdep]` ADL associated namespaces!
    pub(super) fn build_allowed_namespaces_for_call(
        &self,
        qn: &CxxQualName,
        arg_tys: &[CxxType],
        caller_ns: &[String],
    ) -> Vec<Vec<String>> {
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

        if let Some(req) = req_ns_prefix {
            let mut v = Vec::new();
            let prefixes = if qn.global_root { vec![Vec::new()] } else { self.search_namespaces(caller_ns) };
            let short = &qn.segments.last().unwrap().0;
            for mut combined in prefixes {
                combined.extend(req.iter().cloned());
                // Qualified lookup also sees namespace using-declarations
                // (e.g. `namespace std { using ::printf; }`).
                let key = combined.join("::");
                if let Some(imports) = self.using_namespaces.get(&key) {
                    for target in imports {
                        if !v.contains(target) {
                            v.push(target.clone());
                        }
                    }
                }
                if let Some(list) = self.using_funcs.get(&key) {
                    for (target, imported) in list {
                        if imported == short && !v.contains(target) {
                            v.push(target.clone());
                        }
                    }
                }
                if !v.contains(&combined) {
                    v.push(combined);
                }
            }
            return v;
        }

        let mut allowed = self.search_namespaces(caller_ns);
        let fn_short = &qn.segments[0].0;
        for pfx in self.search_namespaces(caller_ns) {
            let key = pfx.join("::");
            if let Some(list) = self.using_funcs.get(&key) {
                for (target_ns, imported_fn) in list {
                    if imported_fn == fn_short && !allowed.contains(target_ns) {
                        allowed.push(target_ns.clone());
                    }
                }
            }
        }
        for aty in arg_tys {
            self.collect_associated_namespaces(aty, &mut allowed);
        }
        allowed
    }

    pub(super) fn collect_associated_namespaces(
        &self,
        ty: &CxxType,
        out: &mut Vec<Vec<String>>,
    ) {
        match ty {
            CxxType::Builtin(_) | CxxType::Vector { .. } => {}
            CxxType::Const(i)
            | CxxType::Volatile(i)
            | CxxType::Ptr(i)
            | CxxType::LValueRef(i)
            | CxxType::RValueRef(i)
            | CxxType::Array(i, _) => self.collect_associated_namespaces(i, out),
            CxxType::Function(ft) => {
                self.collect_associated_namespaces(&ft.ret, out);
                for p in &ft.params {
                    self.collect_associated_namespaces(p, out);
                }
            }
            CxxType::MemberPtr {
                class_ty,
                member_ty,
            } => {
                self.collect_associated_namespaces(class_ty, out);
                self.collect_associated_namespaces(member_ty, out);
            }
            CxxType::Enum(eid) => {
                let en = &self.enums[eid.0 as usize];
                if let Some(cid) = en.enclosing_class {
                    self.collect_associated_namespaces(&CxxType::Class(cid), out);
                } else if !out.contains(&en.ns_path) {
                    out.push(en.ns_path.clone());
                }
            }
            CxxType::Class(cid) => {
                let cls = &self.classes[cid.0 as usize];
                if !out.contains(&cls.ns_path) {
                    out.push(cls.ns_path.clone());
                }
                if let Some(bcid) = cls.base_class {
                    self.collect_associated_namespaces(&CxxType::Class(bcid), out);
                }
                if let Some(ref targs) = cls.targs {
                    for ta in targs {
                        if let ConcreteTemplateArg::Type(sub_ty) = ta {
                            self.collect_associated_namespaces(sub_ty, out);
                        }
                    }
                }
            }
        }
    }

    pub(super) fn resolve_free_sig_unevaluated(
        &mut self,
        qn: &CxxQualName,
        arg_tys: &[CxxType],
        arg_is_lval: &[bool],
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<(CxxType, bool), String> {
        if qn.segments.len() >= 2 {
            let prefix_len = qn.segments.len() - 1;
            let prefix_te = CxxTypeExpr::Named(CxxQualName {
                global_root: qn.global_root,
                segments: qn.segments[..prefix_len].to_vec(),
            });
            if let Ok(prefix_ty) =
                self.resolve_type_expr(&prefix_te, caller_ns, caller_class, caller_env)
                && let CxxType::Class(cid) = *prefix_ty.unqualified()
            {
                let (mname, m_targs) = &qn.segments[prefix_len];
                return self.resolve_method_sig_unevaluated(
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
        let (fn_short, explicit_raw_targs) = qn.segments.last().unwrap();
        let cands = self
            .func_by_short_name
            .get(fn_short)
            .cloned()
            .unwrap_or_default();
        if cands.is_empty() {
            return Err(format!("unknown function `{fn_short}`"));
        }
        let allowed = self.build_allowed_namespaces_for_call(qn, arg_tys, caller_ns);
        let (best_idx, _, ret_ty, is_nt) = self.select_best_overload_candidate(
            &cands,
            None,
            Some(&allowed),
            explicit_raw_targs.as_deref(),
            None,
            arg_tys,
            arg_is_lval,
            true,
            caller_ns,
            caller_class,
            caller_env,
        )?;
        if self.func_asts[best_idx].is_deleted {
            return Err(format!("deleted function `{fn_short}`"));
        }
        Ok((ret_ty, is_nt))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_method_sig_unevaluated(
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
    ) -> Result<(CxxType, bool), String> {
        for owner_cid in self.class_lookup_order(cid) {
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
                let (best_idx, _, ret_ty, is_nt) = self.select_best_overload_candidate(
                    &filtered,
                    Some(owner_cid),
                    None,
                    explicit_raw_targs,
                    None,
                    arg_tys,
                    arg_is_lval,
                    obj_allows_nonconst,
                    caller_ns,
                    caller_class,
                    caller_env,
                )?;
                if self.func_asts[best_idx].is_deleted {
                    return Err(format!("deleted method `{method_name}`"));
                }
                return Ok((ret_ty, is_nt));
            }
        }
        Err(format!("no method `{method_name}`"))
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
        for owner_cid in self.class_lookup_order(cid) {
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
                let selected = self.pick_best_overload(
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
                if !matches!(&selected, Err(e) if e.starts_with("no matching"))
                    || !self.classes[owner_cid.0 as usize].using_members.iter().any(|n| n == method_name)
                {
                    return selected;
                }
            }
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
        obj_allows_nonconst: bool,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<FuncInstanceId, String> {
        let (best_idx, best_targs, _, _) = self.select_best_overload_candidate(
            candidates,
            enclosing_class,
            allowed_ns,
            explicit_raw_targs,
            None,
            arg_tys,
            arg_is_lval,
            obj_allows_nonconst,
            caller_ns,
            caller_class,
            caller_env,
        )?;

        if self.func_asts[best_idx].is_deleted {
            return Err(format!(
                "use of deleted function `{}`",
                self.func_asts[best_idx].name
            ));
        }

        let fid = self.get_or_queue_func_instance(best_idx, enclosing_class, &best_targs)?;
        if !self.func_asts[best_idx].tparams.is_empty() {
            self.total_template_calls += 1;
        }
        Ok(fid)
    }

    /// Core SFINAE-aware, C++20 constraint-ordered overload resolver (purely side-effect-free on
    /// `pending_func_queue` and `extern_funcs` so unevaluated `decltype`/`noexcept`/`requires` never
    /// odr-use `std::declval` or bodyless SFINAE probe functions!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_best_overload_candidate(
        &mut self,
        candidates: &[usize],
        enclosing_class: Option<ClassId>,
        allowed_ns: Option<&[Vec<String>]>,
        explicit_raw_targs: Option<&[CxxTemplateArgExpr]>,
        conversion_target: Option<&CxxType>,
        arg_tys: &[CxxType],
        arg_is_lval: &[bool],
        obj_allows_nonconst: bool,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<(usize, Vec<ConcreteTemplateArg>, CxxType, bool), String> {
        struct ViableCand {
            ast_idx: usize,
            concrete_targs: Vec<ConcreteTemplateArg>,
            exp_param_tys: Vec<CxxType>,
            ret_ty: CxxType,
            is_nothrow: bool,
            total_cost: u32,
            is_template: bool,
            body_penalty: u8,
        }
        let mut viable_cands: Vec<ViableCand> = Vec::new();

        for &ast_idx in candidates {
            let ast = self.func_asts[ast_idx].clone();
            if enclosing_class.is_none() && ast.enclosing_class.is_some() {
                {
                    super::types::sfinae_trace(|| {
                        format!("candidate `{}` discarded at overload.rs:{}", ast.name, line!())
                    });
                    continue;
                }
            }
            if let Some(ns_list) = allowed_ns
                && !ns_list.iter().any(|n| n == &ast.ns_path)
            {
                {
                    super::types::sfinae_trace(|| {
                        format!("candidate `{}` discarded at overload.rs:{}", ast.name, line!())
                    });
                    continue;
                }
            }
            if ast.tparams.is_empty() && explicit_raw_targs.is_some() {
                {
                    super::types::sfinae_trace(|| {
                        format!("candidate `{}` discarded at overload.rs:{}", ast.name, line!())
                    });
                    continue;
                }
            }

            let viable = self.try_substitution(|this| {
                let friend_cid = this.func_friend_class.get(&ast_idx).copied();
                let type_ctx_class = enclosing_class.or(friend_cid);

                let concrete_targs = if !ast.tparams.is_empty()
                    && let Some(target) = conversion_target
                {
                    this.conversion_template_args(&ast, type_ctx_class?, target)?
                } else if !ast.tparams.is_empty() {
                    this.try_deduce_func_template_args(
                        &ast,
                        type_ctx_class,
                        explicit_raw_targs,
                        arg_tys,
                        arg_is_lval,
                        caller_ns,
                        caller_class,
                        caller_env,
                    )?
                } else {
                    Vec::new()
                };

                let mut env = if let Some(cid) = type_ctx_class {
                    this.classes[cid.0 as usize].subst_env.clone()
                } else {
                    TemplateSubstEnv::default()
                };
                if !ast.tparams.is_empty()
                    && this
                        .bind_template_params_with_packs(&ast.tparams, &concrete_targs, &mut env)
                        .is_err()
                {
                    return None;
                }

                if !this.check_type_param_constraints(&ast.tparams, &ast.ns_path, type_ctx_class, &env)
                {
                    return None;
                }
                if let Some(ref req_e) = ast.requires_clause
                    && !this.eval_constraint_satisfied(req_e, &ast.ns_path, type_ctx_class, &env)
                {
                    return None;
                }

                let mut exp_param_tys = Vec::new();
                let mut exp_param_names = Vec::new();
                let mut min_required = 0usize;
                for p in &ast.params {
                    if p.is_pack {
                        let arity = this.determine_param_pack_arity(&p.ty, &env).ok()?;
                        let mut pvars = Vec::with_capacity(arity);
                        for k in 0..arity {
                            let sub = this.subst_type_pack_elem(&p.ty, k, &env);
                            let raw_t = this.resolve_type_expr(&sub, &ast.ns_path, type_ctx_class, &env).ok()?;
                            let t = Self::normalize_fn_param_type(raw_t).ok()?;
                            let enm = format!("__pack_{}_{}", p.name, k);
                            pvars.push(enm.clone());
                            exp_param_names.push(enm);
                            exp_param_tys.push(t);
                            min_required += 1;
                        }
                        env.pack_vars.insert(p.name.clone(), pvars);
                    } else {
                        let raw_t = this.resolve_type_expr(&p.ty, &ast.ns_path, type_ctx_class, &env).ok()?;
                        let t = Self::normalize_fn_param_type(raw_t).ok()?;
                        if p.default.is_none() {
                            min_required += 1;
                        }
                        exp_param_names.push(p.name.clone());
                        exp_param_tys.push(t);
                    }
                }
                if arg_tys.len() < min_required {
                    return None;
                }
                if !ast.is_c_variadic && arg_tys.len() > exp_param_tys.len() {
                    return None;
                }

                let ret_ty = match &ast.ret_ty {
                    CxxTypeExpr::Auto | CxxTypeExpr::AutoConstrained(_) | CxxTypeExpr::DecltypeAuto => {
                        let deduced = this.deduce_auto_return_type(
                            ast.body.as_ref()?,
                            &exp_param_names,
                            &exp_param_tys,
                            &ast.ns_path,
                            type_ctx_class,
                            &env,
                            matches!(ast.ret_ty, CxxTypeExpr::DecltypeAuto),
                        ).ok()?;
                        if let CxxTypeExpr::AutoConstrained(cqn) = &ast.ret_ty {
                            let mut full_qn = cqn.clone();
                            let d_arg = CxxTemplateArgExpr::Type(this.cxx_type_to_expr(&deduced));
                            let last = full_qn.segments.last_mut().unwrap();
                            match &mut last.1 {
                                Some(existing) => existing.insert(0, d_arg),
                                None => last.1 = Some(vec![d_arg]),
                            }
                            if !this
                                .try_eval_concept_id(&full_qn, &ast.ns_path, type_ctx_class, &env)
                                .and_then(|r| r.ok())
                                .unwrap_or(false)
                            {
                                return None;
                            }
                        }
                        deduced
                    }
                    other_ret => {
                        let params: FxHashMap<String, CxxType> = exp_param_names
                            .iter()
                            .cloned()
                            .zip(exp_param_tys.iter().cloned())
                            .collect();
                        let saved = this.fn_param_scope.replace((type_ctx_class, params));
                        let resolved = this.resolve_type_expr(
                            other_ret,
                            &ast.ns_path,
                            type_ctx_class,
                            &env,
                        );
                        this.fn_param_scope = saved;
                        resolved.inspect_err(|e| sfinae_trace(|| {
                            format!("candidate `{}`: return type substitution failed: {e}", ast.name)
                        })).ok()?
                    }
                };

                if conversion_target.is_some_and(|target| *target != ret_ty) {
                    return None;
                }
                let mut total_cost = 0u32;
                for (i, aty) in arg_tys.iter().enumerate() {
                    if i < exp_param_tys.len() {
                        let is_lv = arg_is_lval.get(i).copied().unwrap_or(false);
                        if let Some(c) = this.conversion_cost(aty, is_lv, &exp_param_tys[i]) {
                            total_cost += c;
                        } else if let CxxType::Class(target) = exp_param_tys[i].decay()
                            && !exp_param_tys[i].is_lvalue_nonconst_ref()
                            && this.probe_only(|p| {
                                p.has_converting_ctor_template(target, aty, is_lv)
                                    || (!matches!(ast.special, FuncSpecialKind::Constructor { .. })
                                        && p.has_conversion_template(aty, target))
                            })
                        {
                            total_cost += 5;
                        } else {
                            return None;
                        }
                    } else {
                        total_cost += ELLIPSIS_CONVERSION_COST;
                    }
                }

                let is_nothrow = if let Some(ref ne_e) = ast.noexcept_expr {
                    let locals = env.to_constexpr_locals();
                    this.eval_cxx_constexpr(ne_e, &ast.ns_path, type_ctx_class, &env, &locals)
                        .and_then(|v| v.as_bool())
                        .unwrap_or(ast.is_noexcept)
                } else {
                    ast.is_noexcept
                };

                let is_template = !ast.tparams.is_empty();
                let body_penalty =
                    u8::from(ast.body.is_none() && !ast.is_pure_virtual && !ast.is_deleted);
                Some(ViableCand {
                    ast_idx,
                    concrete_targs,
                    exp_param_tys,
                    ret_ty,
                    is_nothrow,
                    total_cost,
                    is_template,
                    body_penalty,
                })
            });
            if let Some(candidate) = viable {
                viable_cands.push(candidate);
            } else {
                sfinae_trace(|| format!("candidate `{}` discarded during substitution", ast.name));
            }
        }

        if viable_cands.is_empty() {
            let sample_name = candidates
                .first()
                .map(|&i| self.func_asts[i].name.as_str())
                .unwrap_or("<unknown>");
            return Err(format!(
                "no matching C++ function overload for `{sample_name}` with {} arguments",
                arg_tys.len()
            ));
        }

        // `[over.ics.rank]/3.2.6`: reference binding with less cv-qualification (`T&` vs `const T&`,
        // including the implicit object parameter `C&` vs `const C&` on non-const objects!) wins
        // when conversion costs tie!
        let ref_cv_strictly_better = |a: &ViableCand, b: &ViableCand| -> bool {
            let mut any_better = false;
            if enclosing_class.is_some() && obj_allows_nonconst {
                let fa = &self.func_asts[a.ast_idx];
                let fb = &self.func_asts[b.ast_idx];
                if !fa.is_static && !fb.is_static {
                    if fa.is_const_method && !fb.is_const_method {
                        return false;
                    }
                    if !fa.is_const_method && fb.is_const_method {
                        any_better = true;
                    }
                }
            }
            for (i, &is_lv) in arg_is_lval.iter().enumerate() {
                let (Some(pa), Some(pb)) = (a.exp_param_tys.get(i), b.exp_param_tys.get(i)) else {
                    continue;
                };
                if pa.is_ref() && pb.is_ref() && pa.is_lvalue_ref() == is_lv
                    && pb.is_lvalue_ref() == is_lv && pa.non_ref().unqualified() == pb.non_ref().unqualified()
                {
                    let (ia, ib) = (pa.non_ref(), pb.non_ref());
                    let ca = u8::from(ia.is_const_qualified())
                        + u8::from(ia.is_volatile_qualified()) * 2;
                    let cb = u8::from(ib.is_const_qualified())
                        + u8::from(ib.is_volatile_qualified()) * 2;
                    if (ca & !cb) != 0 {
                        return false;
                    }
                    if ca != cb && (cb & !ca) != 0 {
                        any_better = true;
                    }
                }
            }
            any_better
        };

        // Pairwise ISO C++ `[over.match.best]` comparison: returns `Ordering::Less` when `a` beats `b`.
        let compare_cands = |a: &ViableCand, b: &ViableCand| -> Option<std::cmp::Ordering> {
            if a.total_cost != b.total_cost {
                return Some(a.total_cost.cmp(&b.total_cost));
            }
            let a_ref_better = ref_cv_strictly_better(a, b);
            let b_ref_better = ref_cv_strictly_better(b, a);
            match (a_ref_better, b_ref_better) {
                (true, false) => return Some(std::cmp::Ordering::Less),
                (false, true) => return Some(std::cmp::Ordering::Greater),
                _ => {}
            }
            if a.is_template != b.is_template {
                return Some(a.is_template.cmp(&b.is_template));
            }
            if a.is_template && b.is_template {
                let a_ge_b = self.func_template_at_least_as_specialized(
                    a.ast_idx,
                    b.ast_idx,
                    arg_tys.len(),
                );
                let b_ge_a = self.func_template_at_least_as_specialized(
                    b.ast_idx,
                    a.ast_idx,
                    arg_tys.len(),
                );
                match (a_ge_b, b_ge_a) {
                    (true, false) => return Some(std::cmp::Ordering::Less),
                    (false, true) => return Some(std::cmp::Ordering::Greater),
                    _ => {}
                }
            }
            let a_sub_b = self.func_constraints_subsume(a.ast_idx, b.ast_idx);
            let b_sub_a = self.func_constraints_subsume(b.ast_idx, a.ast_idx);
            match (a_sub_b, b_sub_a) {
                (true, false) => return Some(std::cmp::Ordering::Less),
                (false, true) => return Some(std::cmp::Ordering::Greater),
                _ => {}
            }
            None
        };

        let is_same_redecl = |a: &ViableCand, b: &ViableCand| -> bool {
            let fa = &self.func_asts[a.ast_idx];
            let fb = &self.func_asts[b.ast_idx];
            fa.ns_path == fb.ns_path
                && fa.enclosing_class == fb.enclosing_class
                && fa.name == fb.name
                && fa.is_const_method == fb.is_const_method
                && fa.ref_qual == fb.ref_qual
                && fa.tparams.len() == fb.tparams.len()
                && fa.params.len() == fb.params.len()
                && a.exp_param_tys == b.exp_param_tys
                && (fa.tparams.is_empty() || Self::same_param_types(fa, fb, 0))
                && fa.requires_clause == fb.requires_clause
                && fa
                    .tparams
                    .iter()
                    .zip(fb.tparams.iter())
                    .all(|(ta, tb)| match (ta, tb) {
                        (
                            CxxTemplateParam::Type {
                                is_pack: pa,
                                constraint: ca,
                                ..
                            },
                            CxxTemplateParam::Type {
                                is_pack: pb,
                                constraint: cb,
                                ..
                            },
                        ) => pa == pb && ca == cb,
                        (
                            CxxTemplateParam::NonType {
                                is_pack: pa,
                                ty: tya,
                                ..
                            },
                            CxxTemplateParam::NonType {
                                is_pack: pb,
                                ty: tyb,
                                ..
                            },
                        ) => pa == pb && tya == tyb,
                        _ => false,
                    })
        };

        let winner_pos = (0..viable_cands.len()).find(|&i| {
            (0..viable_cands.len()).all(|j| {
                if i == j {
                    return true;
                }
                match compare_cands(&viable_cands[i], &viable_cands[j]) {
                    Some(std::cmp::Ordering::Less) => true,
                    Some(_) => false,
                    None => {
                        is_same_redecl(&viable_cands[i], &viable_cands[j])
                            && (viable_cands[i].body_penalty < viable_cands[j].body_penalty
                                || (viable_cands[i].body_penalty == viable_cands[j].body_penalty
                                    && i < j))
                    }
                }
            })
        });

        let Some(w) = winner_pos else {
            let sample_name = self.func_asts[viable_cands[0].ast_idx].name.as_str();
            return Err(format!(
                "ambiguous C++ function overload for `{sample_name}` with {} arguments",
                arg_tys.len()
            ));
        };
        let win = viable_cands.swap_remove(w);
        Ok((win.ast_idx, win.concrete_targs, win.ret_ty, win.is_nothrow))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_deduce_func_template_args(
        &mut self,
        ast: &CxxFuncAst,
        enclosing_class: Option<ClassId>,
        explicit_raw_targs: Option<&[CxxTemplateArgExpr]>,
        arg_tys: &[CxxType],
        arg_is_lval: &[bool],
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
                    for (k_off, actual_arg) in slice.iter().enumerate() {
                        let is_lv = arg_is_lval.get(call_i + k_off).copied().unwrap_or(false);
                        let ded_arg = if is_lv {
                            CxxType::LValueRef(Box::new(actual_arg.non_ref().clone()))
                        } else {
                            actual_arg.clone()
                        };
                        let mut tmp = TemplateSubstEnv::default();
                        let single_tp = vec![CxxTemplateParam::Type {
                            name: pack_tp_name.clone(),
                            is_pack: false,
                            default: None,
                            constraint: None,
                        }];
                        self.deduce_single_param_type(
                            &ast.ns_path,
                            &single_tp,
                            &pdecl.ty,
                            &ded_arg,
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
                let ded_arg = if arg_is_lval.get(call_i).copied().unwrap_or(false) {
                    CxxType::LValueRef(Box::new(arg_tys[call_i].non_ref().clone()))
                } else {
                    arg_tys[call_i].clone()
                };
                // A deduced argument must agree across parameter occurrences.
                // Explicitly supplied arguments, however, permit conversions.
                let mut trial = env.clone();
                let matched = self.deduce_single_param_type(
                    &ast.ns_path, &ast.tparams, &pdecl.ty, &ded_arg, &mut trial,
                );
                if matched {
                    env = trial;
                } else if Self::type_expr_mentions_fn_tparam(
                    &pdecl.ty, &ast.tparams[explicit_concrete.len().min(ast.tparams.len())..],
                ) && !self.is_nondeduced_type_pattern(&ast.ns_path, &pdecl.ty) {
                    return None;
                }
                call_i += 1;
            }
        }

        self.finish_function_deduction(ast, enclosing_class, env)
    }

    fn has_conversion_template(&mut self, source: &CxxType, target: ClassId) -> bool {
        let CxxType::Class(cid) = source.decay() else { return false };
        for owner in self.class_lookup_order(cid) {
            for mid in self.classes[owner.0 as usize].method_ast_ids.clone() {
                let m = &self.func_asts[mid];
                if !matches!(m.special, FuncSpecialKind::ConversionOp(_))
                    || m.tparams.is_empty() || m.is_deleted || m.is_explicit
                    || (source.non_ref().is_const_qualified() && !m.is_const_method)
                {
                    continue;
                }
                let method = m.clone();
                if self.conversion_template_args(&method, owner, &CxxType::Class(target)).is_some() {
                    return true;
                }
            }
        }
        false
    }

    /// An explicit conversion-function-id names the exact target type. Keep
    /// it separate from the conversion template's deduced arguments and
    /// don't enqueue code while checking an unevaluated call.
    pub(super) fn select_named_conversion(
        &mut self,
        cid: ClassId,
        target: &CxxTypeExpr,
        allows_nc: bool,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<(ClassId, usize, Vec<ConcreteTemplateArg>, CxxType, bool), String> {
        let ty = match target {
            CxxTypeExpr::Named(q) => self.resolve_member_type(cid, q, ns, cur_class, env)?,
            _ => self.resolve_type_expr(target, ns, cur_class, env)?,
        };
        for owner in self.class_lookup_order(cid) {
            let methods: Vec<_> = self.classes[owner.0 as usize]
                .method_ast_ids
                .iter()
                .copied()
                .filter(|&mid| {
                    let m = &self.func_asts[mid];
                    matches!(m.special, FuncSpecialKind::ConversionOp(_))
                        && (allows_nc || m.is_const_method)
                })
                .collect();
            let selected = self.select_best_overload_candidate(
                &methods,
                Some(owner),
                None,
                None,
                Some(&ty),
                &[],
                &[],
                allows_nc,
                ns,
                cur_class,
                env,
            );
            if matches!(&selected, Err(e) if e.starts_with("no matching")) {
                continue;
            }
            let (mid, args, ret, nt) = selected?;
            if self.func_asts[mid].is_deleted {
                return Err("use of deleted conversion function".into());
            }
            return Ok((owner, mid, args, ret, nt));
        }
        Err("no matching conversion function".into())
    }

    /// [temp.deduct.conv] Deduce the template arguments of a conversion
    /// function from its conversion-type-id and the requested target type.
    pub(super) fn conversion_template_args(
        &mut self,
        method: &CxxFuncAst,
        owner: ClassId,
        target: &CxxType,
    ) -> Option<Vec<ConcreteTemplateArg>> {
        let FuncSpecialKind::ConversionOp(pattern) = &method.special else { return None };
        let mut env = self.classes[owner.0 as usize].subst_env.clone();
        if !self.unify_type_pattern(&method.ns_path, &method.tparams, pattern, target, &mut env) {
            return None;
        }
        self.try_substitution(|this| {
            let args = this.finish_function_deduction(method, Some(owner), env.clone())?;
            this.bind_template_params_with_packs(&method.tparams, &args, &mut env).ok()?;
            if !this.check_type_param_constraints(&method.tparams, &method.ns_path, Some(owner), &env)
                || method.requires_clause.as_ref().is_some_and(|req|
                    !this.eval_constraint_satisfied(req, &method.ns_path, Some(owner), &env))
            {
                return None;
            }
            let ty = this.resolve_type_expr(pattern, &method.ns_path, Some(owner), &env).ok()?;
            (ty == *target).then_some(args)
        })
    }

    fn finish_function_deduction(
        &mut self,
        ast: &CxxFuncAst,
        enclosing_class: Option<ClassId>,
        mut env: TemplateSubstEnv,
    ) -> Option<Vec<ConcreteTemplateArg>> {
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
                    ..
                } => {
                    if let Some(t) = env.types.get(name).cloned() {
                        out.push(ConcreteTemplateArg::Type(t));
                    } else if let Some(def_ty) = default {
                        let t = self
                            .resolve_type_expr(def_ty, &ast.ns_path, enclosing_class, &env)
                            .inspect_err(|e| sfinae_trace(|| format!("{}: default type {name}: {e}", ast.name)))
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
                    let p_ty = self
                        .resolve_type_expr(p_ty_e, &ast.ns_path, enclosing_class, &env)
                        .inspect_err(|e| sfinae_trace(|| format!("{}: NTTP {name}: {e}", ast.name)))
                        .ok()?;
                    let bty = match *p_ty.unqualified() {
                        CxxType::Builtin(b) => b,
                        CxxType::Enum(eid) => self.enums[eid.0 as usize].underlying_ty,
                        _ => BuiltinType::Int,
                    };
                    if let Some(&(_, val)) = env.nttps.get(name) {
                        env.nttps.insert(name.clone(), (bty, val));
                        out.push(ConcreteTemplateArg::Int { ty: bty, val });
                    } else if let Some(def_e) = default {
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
            | CxxTypeExpr::UnderlyingType(i)
            | CxxTypeExpr::TypeTransform { arg: i, .. }
            | CxxTypeExpr::VectorBytes { elem: i, .. }
            | CxxTypeExpr::Attributed { inner: i, .. } => {
                Self::find_type_pack_name_in_param(i, tparams)
            }
            CxxTypeExpr::MemberPtr {
                class_ty,
                member_ty,
            } => Self::find_type_pack_name_in_param(class_ty, tparams)
                .or_else(|| Self::find_type_pack_name_in_param(member_ty, tparams)),
            CxxTypeExpr::Function { ret, params, .. } => {
                Self::find_type_pack_name_in_param(ret, tparams).or_else(|| {
                    params
                        .iter()
                        .find_map(|p| Self::find_type_pack_name_in_param(p, tparams))
                })
            }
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
    ) -> bool {
        if let CxxTypeExpr::RValueRef(inner_pat) = param_pat
            && let CxxTypeExpr::Named(qn) = inner_pat.as_ref()
            && let Some(tp_name) = qn.as_single_ident()
            && tparams.iter().any(
                |p| matches!(p, CxxTemplateParam::Type { name, is_pack: false, .. } if name == tp_name),
            )
            && arg_ty.is_lvalue_ref()
        {
            return env.types.entry(tp_name.to_string()).or_insert_with(|| arg_ty.clone()) == arg_ty;
        }
        if let CxxTypeExpr::LValueRef(inner_pat) = param_pat
            && matches!(
                inner_pat.as_ref(),
                CxxTypeExpr::Array(_, _) | CxxTypeExpr::Const(_)
            )
            && matches!(arg_ty.non_ref().unqualified(), CxxType::Array(_, _))
        {
            let mut p_unqual = inner_pat.as_ref();
            while let CxxTypeExpr::Const(i) | CxxTypeExpr::Volatile(i) = p_unqual {
                p_unqual = i;
            }
            return self.unify_type_pattern(
                fn_ns,
                tparams,
                p_unqual,
                arg_ty.non_ref().unqualified(),
                env,
            );
        }
        let (pat, act) = strip_ref_const_for_deduction(param_pat, arg_ty);
        if let CxxTypeExpr::Named(ref qn) = pat
            && qn.segments.last().is_some_and(|(_, args)| args.is_some())
            && let CxxType::Class(id) = act
        {
            // [temp.deduct.call] A simple-template-id may be deduced from a
            // base class (including a more distant specialization of the same
            // template). Don't leak partial bindings from a failed match.
            let mut pending = vec![id];
            while let Some(candidate) = pending.pop() {
                let mut trial = env.clone();
                if self.unify_type_pattern(fn_ns, tparams, &pat, &CxxType::Class(candidate), &mut trial) {
                    *env = trial;
                    return true;
                }
                pending.extend(self.classes[candidate.0 as usize].direct_bases().rev());
            }
            false
        } else {
            self.deduce_call_pattern_with_qual_conv(fn_ns, tparams, &pat, &act, false, env)
        }
    }

    /// [temp.deduct.call]/4.2 + [conv.qual]: under pointer / pointer-to-member
    /// indirections in call deduction, the parameter pointee may carry extra cv
    /// qualifiers (provided every outer pointer level was `const` when adding
    /// `const` deeper than the first pointer level).
    fn deduce_call_pattern_with_qual_conv(
        &self,
        fn_ns: &[String],
        tparams: &[CxxTemplateParam],
        pat: &CxxTypeExpr,
        act: &CxxType,
        can_add_cv: bool,
        env: &mut TemplateSubstEnv,
    ) -> bool {
        let mut p_cur = pat;
        let mut a_cur = act.clone();
        let mut had_const = false;
        if can_add_cv {
            loop {
                match p_cur {
                    CxxTypeExpr::Const(inner) => {
                        had_const = true;
                        p_cur = inner;
                        a_cur = a_cur.strip_top_const().unwrap_or(a_cur);
                    }
                    CxxTypeExpr::Volatile(inner) => {
                        p_cur = inner;
                        a_cur = a_cur.strip_top_volatile().unwrap_or(a_cur);
                    }
                    CxxTypeExpr::Attributed { inner, .. } => {
                        p_cur = inner;
                    }
                    _ => break,
                }
            }
        }
        match (p_cur, &a_cur) {
            (CxxTypeExpr::Ptr(inner_p), CxxType::Ptr(inner_a)) => {
                let next_can_add = if can_add_cv { had_const } else { true };
                self.deduce_call_pattern_with_qual_conv(
                    fn_ns,
                    tparams,
                    inner_p,
                    inner_a,
                    next_can_add,
                    env,
                )
            }
            (
                CxxTypeExpr::MemberPtr {
                    class_ty: cls_p,
                    member_ty: mem_p,
                },
                CxxType::MemberPtr {
                    class_ty: cls_a,
                    member_ty: mem_a,
                },
            ) => {
                let next_can_add = if can_add_cv { had_const } else { true };
                self.unify_type_pattern(fn_ns, tparams, cls_p, cls_a, env)
                    && self.deduce_call_pattern_with_qual_conv(
                        fn_ns,
                        tparams,
                        mem_p,
                        mem_a,
                        next_can_add,
                        env,
                    )
            }
            _ => self.unify_type_pattern(fn_ns, tparams, p_cur, &a_cur, env),
        }
    }

    pub(super) fn expr_names_bitfield_unevaluated(
        &mut self,
        expr: &CxxExpr,
        local_tys: &FxHashMap<String, CxxType>,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> bool {
        match expr {
            CxxExpr::Name(qn) => {
                if let Some(s) = qn.as_single_ident()
                    && !local_tys.contains_key(s)
                    && let Some(cid) = cur_class
                    && let Some((_, fidx, _)) = self.find_field_in_hierarchy(cid, s)
                {
                    return fidx.is_bitfield();
                }
                false
            }
            CxxExpr::Member {
                base,
                qualifier,
                field,
                is_arrow,
                ..
            } => {
                let Ok((bty, _, _)) =
                    self.infer_expr_unevaluated_ext(base, local_tys, ns, cur_class, env)
                else {
                    return false;
                };
                let obj_ty = if *is_arrow {
                    match bty.non_ref().unqualified() {
                        CxxType::Ptr(inner) => (**inner).clone(),
                        _ => return false,
                    }
                } else {
                    bty.non_ref().clone()
                };
                let CxxType::Class(cid) = *obj_ty.unqualified() else {
                    return false;
                };
                let search_cid = self
                    .resolve_member_qualifier(cid, qualifier.as_ref(), ns, cur_class, env)
                    .unwrap_or(cid);
                self.find_field_in_hierarchy(search_cid, field)
                    .is_some_and(|(_, fidx, _)| fidx.is_bitfield())
            }
            _ => false,
        }
    }

    pub(super) fn infer_vector_binary_type(
        &self,
        op: BinOp,
        ld: &CxxType,
        rd: &CxxType,
    ) -> Result<CxxType, String> {
        if matches!(op, BinOp::LogAnd | BinOp::LogOr | BinOp::Spaceship) {
            return Err(format!("operator `{op:?}` is not supported on SIMD vectors"));
        }
        let is_float_b = |b: BuiltinType| {
            matches!(
                b,
                BuiltinType::Float | BuiltinType::Double | BuiltinType::LongDouble
            )
        };
        let is_bitwise_or_rem_or_shift = matches!(
            op,
            BinOp::Rem
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr
        );
        let v_ty = match (ld.vector_info(), rd.vector_info()) {
            (Some((le, ll)), Some((re, rl))) => {
                if ll != rl {
                    return Err("SIMD binary operands must have equal lane count".to_string());
                }
                if is_bitwise_or_rem_or_shift && (is_float_b(le) || is_float_b(re)) {
                    return Err(format!(
                        "operator `{op:?}` is not valid on floating-point SIMD vectors"
                    ));
                }
                if le != re {
                    let same_64_signed = matches!(
                        (le, re),
                        (BuiltinType::Long, BuiltinType::LongLong)
                            | (BuiltinType::LongLong, BuiltinType::Long)
                    );
                    let same_64_unsigned = matches!(
                        (le, re),
                        (BuiltinType::ULong, BuiltinType::ULongLong)
                            | (BuiltinType::ULongLong, BuiltinType::ULong)
                    );
                    let allows_sign_mix = matches!(
                        op,
                        BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr
                    );
                    if !same_64_signed && !same_64_unsigned && !allows_sign_mix {
                        return Err(format!(
                            "incompatible SIMD vector types `{}` and `{}` in `{op:?}`",
                            ld.display_key(&self.classes, &self.enums),
                            rd.display_key(&self.classes, &self.enums)
                        ));
                    }
                }
                ld.clone()
            }
            (Some((le, _)), None) => {
                if !is_numeric_or_unscoped_enum(rd, &self.enums) {
                    return Err("scalar operand in SIMD binary op must be numeric".to_string());
                }
                if is_bitwise_or_rem_or_shift && (is_float_b(le) || rd.is_float()) {
                    return Err(format!(
                        "operator `{op:?}` requires integer SIMD vector and integer scalar"
                    ));
                }
                ld.clone()
            }
            (None, Some((re, _))) => {
                if !is_numeric_or_unscoped_enum(ld, &self.enums) {
                    return Err("scalar operand in SIMD binary op must be numeric".to_string());
                }
                if is_bitwise_or_rem_or_shift && (is_float_b(re) || ld.is_float()) {
                    return Err(format!(
                        "operator `{op:?}` requires integer scalar and integer SIMD vector"
                    ));
                }
                rd.clone()
            }
            (None, None) => return Err("not a SIMD vector operation".to_string()),
        };

        if matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        ) {
            v_ty.vector_cmp_mask_type()
                .ok_or_else(|| "invalid vector comparison mask type".to_string())
        } else {
            Ok(v_ty)
        }
    }

    pub(super) fn infer_simd_builtin_return_type(
        &self,
        name: &str,
        arg_tys: &[CxxType],
    ) -> Result<Option<CxxType>, String> {
        use gpucc_ir::mir::simd::SimdLaneKind;

        let parse_suf = |s: &str| -> Option<SimdLaneKind> {
            match s {
                "i8" | "s8" => Some(SimdLaneKind::I8x16),
                "u8" | "p8" => Some(SimdLaneKind::U8x16),
                "i16" | "s16" => Some(SimdLaneKind::I16x8),
                "u16" | "p16" => Some(SimdLaneKind::U16x8),
                "i32" | "s32" => Some(SimdLaneKind::I32x4),
                "u32" => Some(SimdLaneKind::U32x4),
                "i64" | "s64" => Some(SimdLaneKind::I64x2),
                "u64" | "p64" => Some(SimdLaneKind::U64x2),
                "f32" => Some(SimdLaneKind::F32x4),
                "f64" => Some(SimdLaneKind::F64x2),
                _ => None,
            }
        };

        if name == "__builtin_shufflevector" {
            let v0 = arg_tys
                .first()
                .ok_or_else(|| "`__builtin_shufflevector` expects vector arguments".to_string())?
                .decay();
            if v0.vector_info().is_none() {
                return Err("`__builtin_shufflevector` first operand must be a vector".to_string());
            }
            return Ok(Some(v0));
        }

        if let Some(rest) = name.strip_prefix("vreinterpretq_")
            && let Some((dst_s, src_s)) = rest.split_once('_')
            && let (Some(dst_k), Some(_)) = (parse_suf(dst_s), parse_suf(src_s))
        {
            return Ok(Some(CxxType::from_simd_lane_kind(dst_k)));
        }
        if let Some(rest) = name.strip_prefix("vreinterpret_")
            && let Some((dst_s, src_s)) = rest.split_once('_')
            && parse_suf(dst_s).is_some()
            && parse_suf(src_s).is_some()
        {
            return Ok(Some(CxxType::Builtin(BuiltinType::ULong)));
        }
        if let Some(suf) = name.strip_prefix("vget_lane_")
            && let Some(k) = parse_suf(suf)
            && !k.is_float()
        {
            let CxxType::Vector { elem, .. } = CxxType::from_simd_lane_kind(k) else {
                unreachable!()
            };
            return Ok(Some(CxxType::Builtin(elem)));
        }
        if name == "vsli_n_u8" || name == "vsli_n_s8" {
            return Ok(Some(CxxType::Builtin(BuiltinType::ULong)));
        }
        if name == "vsriq_n_u8" || name == "vsriq_n_s8" {
            return Ok(Some(
                arg_tys
                    .first()
                    .cloned()
                    .unwrap_or_else(|| CxxType::from_simd_lane_kind(SimdLaneKind::U8x16))
                    .decay(),
            ));
        }
        if let Some(suf) = name
            .strip_prefix("vcgtzq_")
            .or_else(|| name.strip_prefix("vtstq_"))
            && let Some(src_k) = parse_suf(suf)
        {
            let u_k = match src_k {
                SimdLaneKind::I8x16 | SimdLaneKind::U8x16 => SimdLaneKind::U8x16,
                SimdLaneKind::I16x8 | SimdLaneKind::U16x8 => SimdLaneKind::U16x8,
                SimdLaneKind::I32x4 | SimdLaneKind::U32x4 | SimdLaneKind::F32x4 => {
                    SimdLaneKind::U32x4
                }
                SimdLaneKind::I64x2 | SimdLaneKind::U64x2 | SimdLaneKind::F64x2 => {
                    SimdLaneKind::U64x2
                }
            };
            return Ok(Some(CxxType::from_simd_lane_kind(u_k)));
        }

        let Some(suffix) = name.strip_prefix("__gpucc_v128_") else {
            return Ok(None);
        };

        if let Some(z_suf) = suffix.strip_prefix("zero_") {
            if z_suf == "i64" {
                return Ok(Some(CxxType::Vector {
                    elem: BuiltinType::LongLong,
                    lanes: 2,
                }));
            }
            let k = parse_suf(z_suf)
                .ok_or_else(|| format!("unknown SIMD zero suffix `{z_suf}`"))?;
            return Ok(Some(CxxType::from_simd_lane_kind(k)));
        }
        if let Some(s_suf) = suffix
            .strip_prefix("splat_")
            .or_else(|| suffix.strip_prefix("loadu_"))
        {
            let k = parse_suf(s_suf)
                .ok_or_else(|| format!("unknown SIMD lane suffix `{s_suf}`"))?;
            return Ok(Some(CxxType::from_simd_lane_kind(k)));
        }

        let first_vec = || -> Result<CxxType, String> {
            arg_tys
                .first()
                .map(CxxType::decay)
                .ok_or_else(|| format!("`{name}` expects at least 1 argument"))
        };

        Ok(Some(match suffix {
            "storeu" => CxxType::void(),
            "get_lane" | "hadd_all" => {
                let v = first_vec()?;
                let (elem_b, _) = v
                    .vector_info()
                    .ok_or_else(|| format!("`{name}` requires a 128-bit vector operand"))?;
                CxxType::Builtin(elem_b)
            }
            "movemask_epi8" | "movemask_ps" => CxxType::i32_ty(),
            "cvt_s32_f32" | "cvt_u32_f32" => CxxType::from_simd_lane_kind(SimdLaneKind::F32x4),
            "cvt_f32_s32" => CxxType::from_simd_lane_kind(SimdLaneKind::I32x4),
            "cvt_f32_u32" => CxxType::from_simd_lane_kind(SimdLaneKind::U32x4),
            "bsl" => arg_tys
                .get(1)
                .map(CxxType::decay)
                .ok_or_else(|| "`__gpucc_v128_bsl` expects 3 arguments".to_string())?,
            "set_lane" | "shuffle_ps" | "shuffle_epi32" | "ext_bytes" | "fma" | "fms"
            | "blendv_ps" | "blendv_pd" | "blendv_epi8" | "andnot" | "min" | "max" | "qadd"
            | "qsub" | "padd" | "shl_scalar" | "shr_scalar" | "abs" | "sqrt" => first_vec()?,
            _ => return Err(format!("unknown SIMD builtin `{name}`")),
        }))
    }
}

//! Compile-Time `constexpr` Evaluation Bridge & C++17 Variadic Pack Expansion.

use crate::cuda_abi::lookup_builtin_cuda_constant;
use crate::itanium_mangle::BuiltinType;
use gpucc_algebra::ComputeBackend;
use gpucc_ir::constexpr_eval::{
    ConstBinOp, ConstExpr, ConstFuncDef, ConstIntKind, ConstStmt, ConstUnaryOp, ConstVal,
};
use rustc_hash::FxHashMap;

use super::ast::*;
use super::cursor::join_ns_name;
use super::types::*;

// The IR evaluator's locals argument has a fixed, non-generic hasher. Resolve
// the caller's local references here instead of copying the whole Fx map into
// another map at that boundary. Registered function bodies are lowered without
// caller bindings: their variables must still be resolved at invocation time.
fn const_variable(name: &str, locals: &FxHashMap<String, ConstVal>) -> ConstExpr {
    match locals.get(name) {
        Some(value) => ConstExpr::Lit(value.clone()),
        None => ConstExpr::Var(name.to_owned()),
    }
}

impl<B: ComputeBackend + Clone> CxxCompiler<B> {
    // --- `constexpr` Expression & Function Bridge ---

    pub(super) fn eval_cxx_constexpr(
        &mut self,
        expr: &CxxExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
        locals: &FxHashMap<String, ConstVal>,
    ) -> Result<ConstVal, String> {
        let ce = self.lower_to_const_expr(expr, ns, cur_class, env, locals)?;
        self.const_env.eval_expr(&ce, &Default::default())
    }

    /// A braced initializer for a class constructs the whole object, even
    /// when there is only one field. A scalar uses the single element.
    pub(super) fn eval_const_initializer(
        &mut self,
        ty: Option<&CxxType>,
        init: &CxxExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
        locals: &FxHashMap<String, ConstVal>,
    ) -> Result<ConstVal, String> {
        if ty.is_some_and(CxxType::is_member_data_ptr) && matches!(init, CxxExpr::Nullptr) {
            return Ok(ConstVal::i64(-1));
        }
        if let CxxExpr::InitList(items) = init {
            if let Some(CxxType::Class(cid)) = ty.map(CxxType::unqualified) {
                let args: Vec<_> = items.iter().cloned().map(CxxCallArg::Single).collect();
                let ce = self.const_struct_init(*cid, &args, ns, cur_class, env, locals)?;
                return self.const_env.eval_expr(&ce, &Default::default());
            }
            if let [item] = items.as_slice() {
                return self.eval_cxx_constexpr(item, ns, cur_class, env, locals);
            }
            if items.is_empty() {
                return Ok(ConstVal::i32(0));
            }
        }
        self.eval_cxx_constexpr(init, ns, cur_class, env, locals)
    }

    /// Contextual conversion to `bool` of a constant (the `static_assert` condition): class
    /// values go through their constexpr conversion function (`true_type` -> `bool`).
    pub(super) fn const_val_as_bool(&mut self, val: ConstVal) -> Result<bool, String> {
        let ConstVal::Struct { ref type_name, .. } = val else {
            return val.as_bool();
        };
        let Some(cid) = self
            .classes
            .iter()
            .position(|c| &c.canonical_key == type_name)
            .map(|i| ClassId(i as u32))
        else {
            return val.as_bool();
        };
        let mut walk = Some(cid);
        while let Some(owner) = walk {
            let mids = self.classes[owner.0 as usize].method_ast_ids.clone();
            for mid in mids {
                let m = self.func_asts[mid].clone();
                if m.is_deleted || !m.tparams.is_empty() || !m.is_constexpr {
                    continue;
                }
                let FuncSpecialKind::ConversionOp(ref conv_te) = m.special else {
                    continue;
                };
                let cls_env = self.classes[owner.0 as usize].subst_env.clone();
                let Ok(conv_ty) = self.resolve_type_expr(conv_te, &m.ns_path, Some(owner), &cls_env)
                else {
                    continue;
                };
                if !matches!(conv_ty.non_ref().unqualified(), CxxType::Builtin(_) | CxxType::Enum(_)) {
                    continue;
                }
                let fid = self.get_or_queue_func_instance(mid, Some(owner), &[])?;
                self.ensure_constexpr_func_registered(fid)?;
                let sym = self.func_instances[fid.0 as usize].mangled_name.clone();
                let ce = ConstExpr::MethodCall {
                    base: Box::new(ConstExpr::Lit(val)),
                    callee: sym,
                    args: Vec::new(),
                };
                return self.const_env.eval_expr(&ce, &Default::default())?.as_bool();
            }
            walk = self.classes[owner.0 as usize].base_class;
        }
        val.as_bool()
    }

    fn lower_to_const_expr(
        &mut self,
        expr: &CxxExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
        locals: &FxHashMap<String, ConstVal>,
    ) -> Result<ConstExpr, String> {
        match expr {
            CxxExpr::IntLit { val, builtin } => {
                let ck = CxxType::Builtin(*builtin)
                    .const_int_kind()
                    .unwrap_or(ConstIntKind::I32);
                Ok(ConstExpr::Lit(ConstVal::typed_int(*val, ck)))
            }
            CxxExpr::FloatLit(f) => Ok(ConstExpr::Lit(ConstVal::Float(*f))),
            CxxExpr::Float64Lit(d) => Ok(ConstExpr::Lit(ConstVal::Float(*d as f32))),
            CxxExpr::BoolLit(b) => Ok(ConstExpr::Lit(ConstVal::Bool(*b))),
            CxxExpr::CharLit(c) => Ok(ConstExpr::Lit(ConstVal::typed_int(
                i128::from(*c),
                ConstIntKind::I8,
            ))),
            CxxExpr::Nullptr => Ok(ConstExpr::Lit(ConstVal::u64(0))),
            CxxExpr::IsConstantEvaluated => Ok(ConstExpr::Lit(ConstVal::Bool(true))),
            CxxExpr::NoexceptExpr(inner) => {
                let empty_locals = FxHashMap::default();
                let (_, _, can_throw) =
                    self.infer_expr_unevaluated_ext(inner, &empty_locals, ns, cur_class, env)?;
                Ok(ConstExpr::Lit(ConstVal::Bool(!can_throw)))
            }
            CxxExpr::Requires { params, reqs } => {
                let ok = self.eval_requires_expr(params, reqs, ns, cur_class, env);
                Ok(ConstExpr::Lit(ConstVal::Bool(ok)))
            }
            CxxExpr::PackIndex { pack_name, index } => {
                let index_locals = env.to_constexpr_locals();
                let idx = self
                    .eval_cxx_constexpr(index, ns, cur_class, env, &index_locals)?
                    .as_i64()?;
                if idx < 0 {
                    return Err(format!("negative pack index {idx}"));
                }
                let idx_u = idx as usize;
                if let Some(vars) = env.pack_vars.get(pack_name) {
                    let v = vars
                        .get(idx_u)
                        .ok_or_else(|| format!("pack index {idx_u} out of bounds"))?;
                    return Ok(const_variable(v, locals));
                }
                if let Some(nvals) = env.nttp_packs.get(pack_name) {
                    let &(bty, val) = nvals
                        .get(idx_u)
                        .ok_or_else(|| format!("pack index {idx_u} out of bounds"))?;
                    let ck = CxxType::Builtin(bty)
                        .const_int_kind_for_target(&self.enums, self.is_aarch64)
                        .unwrap_or(ConstIntKind::I64);
                    return Ok(ConstExpr::Lit(ConstVal::typed_int(val, ck)));
                }
                Err(format!("unknown value pack `{pack_name}` in pack indexing"))
            }
            CxxExpr::TypeTrait { kind, args } => {
                let res = self.eval_type_trait(*kind, args, ns, cur_class, env)?;
                Ok(ConstExpr::Lit(ConstVal::Bool(res)))
            }
            CxxExpr::SizeofPack(pname) => {
                let len = if let Some(tp) = env.type_packs.get(pname) {
                    tp.len()
                } else if let Some(np) = env.nttp_packs.get(pname) {
                    np.len()
                } else if let Some(vp) = env.pack_vars.get(pname) {
                    vp.len()
                } else {
                    return Err(format!("unknown parameter pack `{pname}` in `sizeof...`"));
                };
                Ok(ConstExpr::Lit(ConstVal::u64(len as u64)))
            }
            CxxExpr::SizeofType(te) => {
                let ty = self.resolve_type_expr(te, ns, cur_class, env)?;
                let hty = self.query_hir_type(&ty);
                let sz = self.types.size_of(hty);
                Ok(ConstExpr::Lit(ConstVal::u64(u64::from(sz))))
            }
            CxxExpr::SizeofExpr(inner) => {
                let sz = if let CxxExpr::StringLit(s) = inner.as_ref() {
                    (s.len() + 1) as u64
                } else {
                    let local_tys: FxHashMap<String, CxxType> = match &self.fn_param_scope {
                        Some((ctx, outer)) if *ctx == cur_class => outer.clone(),
                        _ => FxHashMap::default(),
                    };
                    let (ty, _, _) =
                        self.infer_expr_unevaluated_ext(inner, &local_tys, ns, cur_class, env)?;
                    let hty = self.query_hir_type(ty.non_ref());
                    u64::from(self.types.size_of(hty))
                };
                Ok(ConstExpr::Lit(ConstVal::u64(sz)))
            }
            CxxExpr::AlignofType(te) => {
                let (_, eff_al) =
                    self.resolve_type_with_effective_align(te, ns, cur_class, env)?;
                Ok(ConstExpr::Lit(ConstVal::u64(u64::from(eff_al.max(1)))))
            }
            CxxExpr::Offsetof { ty, steps } => {
                let root_ty = self.resolve_type_expr(ty, ns, cur_class, env)?;
                let off = self.eval_cxx_offsetof_steps(&root_ty, steps, ns, cur_class, env)?;
                Ok(ConstExpr::Lit(ConstVal::u64(off)))
            }
            CxxExpr::AlignofExpr(inner) => {
                let local_tys: FxHashMap<String, CxxType> = match &self.fn_param_scope {
                    Some((ctx, outer)) if *ctx == cur_class => outer.clone(),
                    _ => FxHashMap::default(),
                };
                let (ty, _, _) =
                    self.infer_expr_unevaluated_ext(inner, &local_tys, ns, cur_class, env)?;
                let hty = self.query_hir_type(ty.non_ref());
                let al = u64::from(self.types.align_of(hty).max(1));
                Ok(ConstExpr::Lit(ConstVal::u64(al)))
            }
            CxxExpr::Name(qn) => {
                // 0. Check C++20 `concept` (`Concept<Args...>`) and C++17 variable template (`is_same_v<T, U>`)!
                if qn.segments.last().is_some_and(|(_, ta)| ta.is_some()) {
                    if let Some(concept_res) = self.try_eval_concept_id(qn, ns, cur_class, env) {
                        return Ok(ConstExpr::Lit(ConstVal::Bool(concept_res?)));
                    }
                    if let Some(vt_res) = self.try_eval_var_template(qn, ns, cur_class, env) {
                        return Ok(ConstExpr::Lit(vt_res?.1));
                    }
                }
                // 1. Check `TypeOrAliasOrEnum::member` (`Size<Shape<4, 8>>::value`, `Color::Red`, `Derived::kInherited`)!
                if qn.segments.len() >= 2 {
                    let prefix_len = qn.segments.len() - 1;
                    let prefix_ty_expr = CxxTypeExpr::Named(CxxQualName {
                        global_root: qn.global_root,
                        segments: qn.segments[..prefix_len].to_vec(),
                    });
                    match self.resolve_type_expr(&prefix_ty_expr, ns, cur_class, env) {
                        Ok(resolved_prefix) => {
                            let member = &qn.segments.last().unwrap().0;
                            match *resolved_prefix.unqualified() {
                                CxxType::Class(cid) => {
                                    if let Some((_, _, val)) =
                                        self.find_static_const_in_hierarchy(cid, member)
                                    {
                                        return Ok(ConstExpr::Lit(val));
                                    }
                                }
                                CxxType::Enum(eid) => {
                                    if let Some(val) =
                                        self.enums[eid.0 as usize].enumerators.get(member)
                                    {
                                        return Ok(ConstExpr::Lit(val.clone()));
                                    }
                                }
                                _ => {}
                            }
                        }
                        // `Cls<..>::member_alias::value`: the prefix names a class (possibly
                        // through member aliases), so its failure is the real diagnostic.
                        Err(e)
                            if (1..=prefix_len)
                                .any(|k| self.resolve_class_group_fq(ns, qn, k).is_some()) =>
                        {
                            return Err(e);
                        }
                        Err(_) => {}
                    }
                }
                if let Some(single) = qn.as_single_ident() {
                    if let Some(&(bty, v)) = env.nttps.get(single) {
                        let ck = CxxType::Builtin(bty)
                            .const_int_kind()
                            .unwrap_or(ConstIntKind::I32);
                        return Ok(ConstExpr::Lit(ConstVal::typed_int(v, ck)));
                    }
                    let mut owner = cur_class;
                    while let Some(cid) = owner {
                        if let Some((_, _, val)) = self.find_static_const_in_hierarchy(cid, single)
                        {
                            return Ok(ConstExpr::Lit(val));
                        }
                        owner = self.classes[cid.0 as usize].enclosing_class;
                    }
                    for pfx in self.search_namespaces(ns) {
                        let cand = join_ns_name(&pfx, single);
                        if let Some(v) = self.const_env.get_const(&cand) {
                            return Ok(ConstExpr::Lit(v.clone()));
                        }
                    }
                    for prefix in self.search_namespaces(ns) {
                        if let Some(imports) = self.using_funcs.get(&prefix.join("::")) {
                            for (target, name) in imports {
                                if name == single
                                    && let Some(v) = self.const_env.get_const(&join_ns_name(target, name))
                                {
                                    return Ok(ConstExpr::Lit(v.clone()));
                                }
                            }
                        }
                    }
                    // Both LP64 host targets have native atomics through 64 bits.
                    // Preprocessed input can retain these GCC built-in constants.
                    if let Some(kind) = single.strip_prefix("__GCC_ATOMIC_")
                        .and_then(|s| s.strip_suffix("_LOCK_FREE"))
                        && matches!(kind, "BOOL" | "CHAR" | "CHAR16_T" | "CHAR32_T" | "WCHAR_T"
                            | "SHORT" | "INT" | "LONG" | "LLONG" | "POINTER")
                    {
                        return Ok(ConstExpr::Lit(ConstVal::i32(2)));
                    }
                    if let Some((bval, _)) = lookup_builtin_cuda_constant(single) {
                        return Ok(ConstExpr::Lit(ConstVal::i32(bval as i32)));
                    }
                    return Ok(const_variable(single, locals));
                }
                // Qualified namespace/enum constant `a::b::kVal` or `a::Color::Red`
                let rel = qn
                    .segments
                    .iter()
                    .map(|(s, _)| s.as_str())
                    .collect::<Vec<_>>()
                    .join("::");
                if qn.global_root {
                    if let Some(v) = self.const_env.get_const(&rel) {
                        return Ok(ConstExpr::Lit(v.clone()));
                    }
                } else {
                    for pfx in self.search_namespaces(ns) {
                        let cand = join_ns_name(&pfx, &rel);
                        if let Some(v) = self.const_env.get_const(&cand) {
                            return Ok(ConstExpr::Lit(v.clone()));
                        }
                    }
                }
                Ok(const_variable(&rel, locals))
            }
            CxxExpr::Unary { op, expr: inner } => {
                if *op == UnaryOp::AddrOf
                    && let CxxExpr::Name(qn) = inner.as_ref()
                    && qn.segments.len() >= 2
                {
                    let prefix_len = qn.segments.len() - 1;
                    let prefix_te = CxxTypeExpr::Named(CxxQualName {
                        global_root: qn.global_root,
                        segments: qn.segments[..prefix_len].to_vec(),
                    });
                    if let Ok(pty) = self.resolve_type_expr(&prefix_te, ns, cur_class, env)
                        && let CxxType::Class(cid) = *pty.unqualified()
                    {
                        let member = &qn.segments.last().unwrap().0;
                        if let Some((owner_cid, hir_fidx, _)) =
                            self.find_field_in_hierarchy(cid, member)
                        {
                            if hir_fidx.is_bitfield() {
                                return Err(
                                    "cannot form pointer-to-member to bit-field".to_string()
                                );
                            }
                            let base_off = self.cumulative_base_offset(cid, owner_cid).unwrap_or(0);
                            let field_off = self.field_byte_offset(hir_fidx);
                            let total_off = i64::from(base_off + field_off);
                            return Ok(ConstExpr::Lit(ConstVal::i64(total_off)));
                        }
                    }
                }
                if *op == UnaryOp::LogNot {
                    let empty_locals = FxHashMap::default();
                    if let Ok(inner_ty) =
                        self.infer_expr_type_light(inner, &empty_locals, ns, cur_class, env)
                        && inner_ty.is_member_data_ptr()
                    {
                        let arg = Box::new(self.lower_to_const_expr(inner, ns, cur_class, env, locals)?);
                        return Ok(ConstExpr::Binary {
                            op: ConstBinOp::Eq,
                            lhs: arg,
                            rhs: Box::new(ConstExpr::Lit(ConstVal::i64(-1))),
                        });
                    }
                }
                let cop = match op {
                    UnaryOp::Plus => ConstUnaryOp::Plus,
                    UnaryOp::Neg => ConstUnaryOp::Neg,
                    UnaryOp::BitNot => ConstUnaryOp::BitNot,
                    UnaryOp::LogNot => ConstUnaryOp::LogNot,
                    other => return Err(format!("unsupported unary `{other:?}` in constexpr")),
                };
                Ok(ConstExpr::Unary {
                    op: cop,
                    arg: Box::new(self.lower_to_const_expr(inner, ns, cur_class, env, locals)?),
                })
            }
            CxxExpr::Binary { op, lhs, rhs } => {
                let cop = op
                    .to_const_binop()
                    .ok_or_else(|| format!("unsupported binary `{op:?}` in constexpr"))?;
                if matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne)
                    && matches!(&**lhs, CxxExpr::Construct { .. } | CxxExpr::Call { .. })
                    && let Some(opk) = op.to_operator_kind()
                    && let Some(left) = self.approx_constexpr_class(lhs, ns, cur_class, env)
                    && let Some(right) = self.approx_constexpr_class(rhs, ns, cur_class, env)
                {
                    let name = CxxQualName::simple(super::lower_expr::operator_func_name(opk));
                    let args = [CxxType::Class(left), CxxType::Class(right)];
                    let inst = self.resolve_free_or_static_call(
                        &name, &args, &[false, false], ns, cur_class, env,
                    )?;
                    self.ensure_constexpr_func_registered(inst)?;
                    let callee = self.func_instances[inst.0 as usize].mangled_name.clone();
                    return Ok(ConstExpr::Call {
                        callee,
                        args: vec![
                            self.lower_to_const_expr(lhs, ns, cur_class, env, locals)?,
                            self.lower_to_const_expr(rhs, ns, cur_class, env, locals)?,
                        ],
                    });
                }
                if matches!(op, BinOp::Eq | BinOp::Ne) {
                    let empty_locals = FxHashMap::default();
                    let lhs_pdm = self
                        .infer_expr_type_light(lhs, &empty_locals, ns, cur_class, env)
                        .is_ok_and(|t| t.is_member_data_ptr());
                    let rhs_pdm = self
                        .infer_expr_type_light(rhs, &empty_locals, ns, cur_class, env)
                        .is_ok_and(|t| t.is_member_data_ptr());
                    if lhs_pdm && matches!(rhs.as_ref(), CxxExpr::Nullptr) {
                        return Ok(ConstExpr::Binary {
                            op: cop,
                            lhs: Box::new(self.lower_to_const_expr(lhs, ns, cur_class, env, locals)?),
                            rhs: Box::new(ConstExpr::Lit(ConstVal::i64(-1))),
                        });
                    }
                    if rhs_pdm && matches!(lhs.as_ref(), CxxExpr::Nullptr) {
                        return Ok(ConstExpr::Binary {
                            op: cop,
                            lhs: Box::new(ConstExpr::Lit(ConstVal::i64(-1))),
                            rhs: Box::new(self.lower_to_const_expr(rhs, ns, cur_class, env, locals)?),
                        });
                    }
                }
                Ok(ConstExpr::Binary {
                    op: cop,
                    lhs: Box::new(self.lower_to_const_expr(lhs, ns, cur_class, env, locals)?),
                    rhs: Box::new(self.lower_to_const_expr(rhs, ns, cur_class, env, locals)?),
                })
            }
            CxxExpr::Ternary {
                cond,
                then_e,
                else_e,
            } => Ok(ConstExpr::Ternary {
                cond: Box::new(self.lower_to_const_expr(cond, ns, cur_class, env, locals)?),
                then_expr: Box::new(self.lower_to_const_expr(then_e, ns, cur_class, env, locals)?),
                else_expr: Box::new(self.lower_to_const_expr(else_e, ns, cur_class, env, locals)?),
            }),
            CxxExpr::Cast { ty, expr: inner, .. } => {
                let cty = self.resolve_type_expr(ty, ns, cur_class, env)?;
                if cty.is_member_data_ptr() && matches!(inner.as_ref(), CxxExpr::Nullptr) {
                    return Ok(ConstExpr::Lit(ConstVal::i64(-1)));
                }
                let arg = Box::new(self.lower_to_const_expr(inner, ns, cur_class, env, locals)?);
                if cty.is_bool() {
                    let empty_locals = FxHashMap::default();
                    if self
                        .infer_expr_type_light(inner, &empty_locals, ns, cur_class, env)
                        .is_ok_and(|t| t.is_member_data_ptr())
                    {
                        return Ok(ConstExpr::Binary {
                            op: ConstBinOp::Ne,
                            lhs: arg,
                            rhs: Box::new(ConstExpr::Lit(ConstVal::i64(-1))),
                        });
                    }
                    Ok(ConstExpr::CastBool(arg))
                } else if cty.is_float() {
                    Ok(ConstExpr::CastFloat(arg))
                } else if let Some(ik) = cty.const_int_kind_for_target(&self.enums, self.is_aarch64) {
                    Ok(ConstExpr::CastInt { arg, kind: ik })
                } else {
                    Ok(*arg)
                }
            }
            CxxExpr::Fold {
                op,
                lhs,
                rhs,
                is_unary_left,
            } => {
                let cop = op
                    .to_const_binop()
                    .ok_or_else(|| format!("invalid fold operator `{op:?}`"))?;
                if let Some(rhs_e) = rhs {
                    let lhs_has_pack = Self::expr_mentions_pack(lhs, env);
                    if lhs_has_pack {
                        let elems_ast = self.expand_pack_pattern_expr(lhs, env)?;
                        let mut elems = Vec::with_capacity(elems_ast.len());
                        for ea in &elems_ast {
                            elems.push(self.lower_to_const_expr(ea, ns, cur_class, env, locals)?);
                        }
                        let init = Box::new(self.lower_to_const_expr(rhs_e, ns, cur_class, env, locals)?);
                        Ok(ConstExpr::FoldBinary {
                            op: cop,
                            init,
                            elems,
                            is_right_fold: true,
                        })
                    } else {
                        let elems_ast = self.expand_pack_pattern_expr(rhs_e, env)?;
                        let mut elems = Vec::with_capacity(elems_ast.len());
                        for ea in &elems_ast {
                            elems.push(self.lower_to_const_expr(ea, ns, cur_class, env, locals)?);
                        }
                        let init = Box::new(self.lower_to_const_expr(lhs, ns, cur_class, env, locals)?);
                        Ok(ConstExpr::FoldBinary {
                            op: cop,
                            init,
                            elems,
                            is_right_fold: false,
                        })
                    }
                } else {
                    let elems_ast = self.expand_pack_pattern_expr(lhs, env)?;
                    let mut elems = Vec::with_capacity(elems_ast.len());
                    for ea in &elems_ast {
                        elems.push(self.lower_to_const_expr(ea, ns, cur_class, env, locals)?);
                    }
                    Ok(ConstExpr::FoldUnary {
                        op: cop,
                        elems,
                        is_right_fold: !*is_unary_left,
                    })
                }
            }
            CxxExpr::Call { callee, args } => {
                if let CxxExpr::Name(qn) = callee.as_ref()
                    && let Some(bname) = qn.as_single_ident()
                {
                    match bname {
                        "__builtin_is_constant_evaluated" => {
                            return Ok(ConstExpr::Lit(ConstVal::Bool(true)));
                        }
                        "__builtin_assume_aligned" => {
                            let expanded_args = self.expand_call_args(args, env)?;
                            if expanded_args.len() != 2 && expanded_args.len() != 3 {
                                return Err(
                                    "`__builtin_assume_aligned` expects 2 or 3 arguments"
                                        .to_string(),
                                );
                            }
                            let _ = self.lower_to_const_expr(&expanded_args[1], ns, cur_class, env, locals)?;
                            if expanded_args.len() == 3 {
                                let _ = self.lower_to_const_expr(
                                    &expanded_args[2], ns, cur_class, env, locals,
                                )?;
                            }
                            return self.lower_to_const_expr(&expanded_args[0], ns, cur_class, env, locals);
                        }
                        "__builtin_assume" => {
                            let expanded_args = self.expand_call_args(args, env)?;
                            if expanded_args.len() != 1 {
                                return Err("`__builtin_assume` expects 1 argument".to_string());
                            }
                            return Ok(ConstExpr::Lit(ConstVal::Void));
                        }
                        "__builtin_is_corresponding_member"
                        | "__builtin_is_pointer_interconvertible_with_class" => {
                            return Ok(ConstExpr::Lit(ConstVal::Bool(false)));
                        }
                        "__builtin_huge_val"
                        | "__builtin_huge_valf"
                        | "__builtin_huge_vall"
                        | "__builtin_huge_valf128"
                        | "__builtin_inf"
                        | "__builtin_inff"
                        | "__builtin_infl"
                        | "__builtin_inff128" => {
                            return Ok(ConstExpr::Lit(ConstVal::Float(f32::INFINITY)));
                        }
                        "__builtin_nan"
                        | "__builtin_nanf"
                        | "__builtin_nanl"
                        | "__builtin_nanf128"
                        | "__builtin_nans"
                        | "__builtin_nansf"
                        | "__builtin_nansl"
                        | "__builtin_nansf128" => {
                            return Ok(ConstExpr::Lit(ConstVal::Float(f32::NAN)));
                        }
                        _ => {}
                    }
                }
                let expanded_args = self.expand_call_args(args, env)?;
                let mut c_args = Vec::with_capacity(expanded_args.len());
                let mut arg_approx_tys = Vec::with_capacity(expanded_args.len());
                for ea in &expanded_args {
                    let ce = self.lower_to_const_expr(ea, ns, cur_class, env, locals)?;
                    arg_approx_tys.push(self.approx_constexpr_arg_type(ea, ns, cur_class, env));
                    c_args.push(ce);
                }

                if let CxxExpr::Name(qn) = callee.as_ref() {
                    // Functional cast `T(x)` in constexpr (e.g. `int(Is)` or `Enum(0)`):
                    if expanded_args.len() <= 1
                        && let Ok(cty) =
                            self.resolve_type_expr(&CxxTypeExpr::Named(qn.clone()), ns, cur_class, env)
                        && !matches!(cty.unqualified(), CxxType::Class(_))
                    {
                        if let Some(arg0) = c_args.into_iter().next() {
                            let arg = Box::new(arg0);
                            if cty.is_bool() {
                                return Ok(ConstExpr::CastBool(arg));
                            } else if cty.is_float() {
                                return Ok(ConstExpr::CastFloat(arg));
                            } else if let Some(ik) = cty.const_int_kind_with_enums(&self.enums) {
                                return Ok(ConstExpr::CastInt { arg, kind: ik });
                            }
                            return Ok(*arg);
                        }
                        return Ok(ConstExpr::Lit(ConstVal::i32(0)));
                    }

                    let inst_id = self.resolve_free_or_static_call_constexpr(
                        qn,
                        &arg_approx_tys,
                        ns,
                        cur_class,
                        env,
                    )?;
                    self.ensure_constexpr_func_registered(inst_id)?;
                    let sym = self.func_instances[inst_id.0 as usize].mangled_name.clone();
                    return Ok(ConstExpr::Call {
                        callee: sym,
                        args: c_args,
                    });
                }
                if let CxxExpr::Member {
                    base,
                    field,
                    is_arrow: false,
                    template_args,
                    qualifier,
                    conversion_type,
                } = callee.as_ref()
                {
                    let base_ce = self.lower_to_const_expr(base, ns, cur_class, env, locals)?;
                    if let Some(cid) = self.approx_constexpr_class(base, ns, cur_class, env) {
                        let owner = self.resolve_member_qualifier(
                            cid,
                            qualifier.as_ref(),
                            ns,
                            cur_class,
                            env,
                        )?;
                        let inst_id = if let Some(target) = conversion_type {
                            let (owner, mid, args, _, _) = self
                                .select_named_conversion(owner, target, true, ns, cur_class, env)?;
                            self.get_or_queue_func_instance(mid, Some(owner), &args)?
                        } else {
                            self.resolve_method_call(
                                owner,
                                field,
                                template_args.as_deref(),
                                &arg_approx_tys,
                                true,
                                ns,
                                cur_class,
                                env,
                            )?
                        };
                        self.ensure_constexpr_func_registered(inst_id)?;
                        let sym = self.func_instances[inst_id.0 as usize].mangled_name.clone();
                        return Ok(ConstExpr::MethodCall {
                            base: Box::new(base_ce),
                            callee: sym,
                            args: c_args,
                        });
                    }
                }
                if let Some(cid) = self.approx_constexpr_class(callee, ns, cur_class, env) {
                    let base_ce = self.lower_to_const_expr(callee, ns, cur_class, env, locals)?;
                    let inst_id = self.resolve_method_call(
                        cid,
                        "operator()",
                        None,
                        &arg_approx_tys,
                        true,
                        ns,
                        cur_class,
                        env,
                    )?;
                    self.ensure_constexpr_func_registered(inst_id)?;
                    let sym = self.func_instances[inst_id.0 as usize].mangled_name.clone();
                    return Ok(ConstExpr::MethodCall {
                        base: Box::new(base_ce),
                        callee: sym,
                        args: c_args,
                    });
                }
                Err(format!("unsupported constexpr call target `{callee:?}`"))
            }
            CxxExpr::Construct { ty, args, .. } => {
                let cty = self.resolve_type_expr(ty, ns, cur_class, env)?;
                if let CxxType::Class(cid) = cty.unqualified() {
                    if let [CxxCallArg::Single(arg)] = args.as_slice()
                        && self.approx_constexpr_class(arg, ns, cur_class, env) == Some(*cid)
                        && !self.class_copy_info(*cid).nontrivial
                    {
                        return self.lower_to_const_expr(arg, ns, cur_class, env, locals);
                    }
                    return self.const_struct_init(*cid, args, ns, cur_class, env, locals);
                }
                if let Some(first) = args.first() {
                    let CxxCallArg::Single(e) = first else {
                        return Err("unexpected pack in scalar construct".to_string());
                    };
                    let inner = Box::new(self.lower_to_const_expr(e, ns, cur_class, env, locals)?);
                    if cty.is_bool() {
                        Ok(ConstExpr::CastBool(inner))
                    } else if cty.is_float() {
                        Ok(ConstExpr::CastFloat(inner))
                    } else if let Some(ik) = cty.const_int_kind_with_enums(&self.enums) {
                        Ok(ConstExpr::CastInt {
                            arg: inner,
                            kind: ik,
                        })
                    } else {
                        Ok(*inner)
                    }
                } else {
                    Ok(ConstExpr::Lit(ConstVal::i32(0)))
                }
            }
            CxxExpr::MemberPtrAccess {
                base,
                member_ptr,
                is_arrow: false,
            } => {
                let b = self.lower_to_const_expr(base, ns, cur_class, env, locals)?;
                let empty_locals = FxHashMap::default();
                let mty =
                    self.infer_expr_type_light(member_ptr, &empty_locals, ns, cur_class, env)?;
                if let CxxType::MemberPtr { class_ty, .. } = mty.unqualified()
                    && let CxxType::Class(cid) = *class_ty.unqualified()
                {
                    let locals = env.to_constexpr_locals();
                    let byte_off = self
                        .eval_cxx_constexpr(member_ptr, ns, cur_class, env, &locals)?
                        .as_i64()?;
                    if byte_off < 0 {
                        return Err("dereferencing null pointer-to-data-member in constexpr".to_string());
                    }
                    let mut cur = Some(cid);
                    while let Some(c) = cur {
                        let base_off = i64::from(self.cumulative_base_offset(cid, c).unwrap_or(0));
                        let cls = &self.classes[c.0 as usize];
                        let sid = cls.struct_id;
                        for (fidx, (fname, _, _)) in cls.fields.iter().enumerate() {
                            let h_idx = cls.field_hir_indices[fidx];
                            if (h_idx & crate::hir::BITFIELD_MEMBER_FLAG) != 0 {
                                continue;
                            }
                            let f_off = i64::from(
                                self.types.structs[sid.0 as usize].layout.field_offsets
                                    [h_idx as usize],
                            );
                            if base_off + f_off == byte_off {
                                return Ok(ConstExpr::Field {
                                    base: Box::new(b),
                                    field: fname.clone(),
                                });
                            }
                        }
                        cur = cls.base_class;
                    }
                }
                Err("could not resolve `.*` field in constexpr".to_string())
            }
            CxxExpr::Member {
                base,
                field,
                is_arrow: false,
                ..
            } => {
                let b = self.lower_to_const_expr(base, ns, cur_class, env, locals)?;
                Ok(ConstExpr::Field {
                    base: Box::new(b),
                    field: field.clone(),
                })
            }
            other => Err(format!("expression `{other:?}` is not valid in constexpr")),
        }
    }

    pub(super) fn approx_constexpr_class(
        &mut self,
        expr: &CxxExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Option<ClassId> {
        match expr {
            CxxExpr::Call { .. } | CxxExpr::Name(_) => {
                let params = match &self.fn_param_scope {
                    Some((owner, locals)) if *owner == cur_class => locals.clone(),
                    _ => FxHashMap::default(),
                };
                let ty = self.infer_expr_type_light(expr, &params, ns, cur_class, env).ok()?;
                match ty.decay() {
                    CxxType::Class(cid) => Some(cid),
                    _ => None,
                }
            }
            CxxExpr::Construct { ty, .. } => {
                match self.resolve_type_expr(ty, ns, cur_class, env).ok()?.unqualified() {
                    CxxType::Class(cid) => Some(*cid),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(super) fn approx_constexpr_arg_type(
        &mut self,
        expr: &CxxExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> CxxType {
        match expr {
            CxxExpr::IntLit { builtin, .. } => CxxType::Builtin(*builtin),
            CxxExpr::FloatLit(_) => CxxType::Builtin(BuiltinType::Float),
            CxxExpr::Float64Lit(_) => CxxType::Builtin(BuiltinType::Double),
            CxxExpr::BoolLit(_) | CxxExpr::TypeTrait { .. } => CxxType::Builtin(BuiltinType::Bool),
            CxxExpr::CharLit(_) => CxxType::Builtin(BuiltinType::Char),
            CxxExpr::Cast { ty, .. } | CxxExpr::Construct { ty, .. } => self
                .resolve_type_expr(ty, ns, cur_class, env)
                .unwrap_or_else(|_| CxxType::i32_ty()),
            _ => CxxType::i32_ty(),
        }
    }

    /// Memberwise constant initialization of class `cid` from positional `args` (missing
    /// members take their default member initializer, else zero).
    fn const_struct_init(
        &mut self,
        cid: ClassId,
        args: &[CxxCallArg],
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
        locals: &FxHashMap<String, ConstVal>,
    ) -> Result<ConstExpr, String> {
        let expanded = self.expand_call_args(args, env)?;
        let cls_fields = self.classes[cid.0 as usize].fields.clone();
        let tname = self.classes[cid.0 as usize].canonical_key.clone();
        let mut f_inits = Vec::with_capacity(cls_fields.len());
        for (idx, (fname, _, def_e)) in cls_fields.iter().enumerate() {
            let ce = if let Some(arg_e) = expanded.get(idx) {
                self.lower_to_const_expr(arg_e, ns, cur_class, env, locals)?
            } else if let Some(de) = def_e {
                let cls_ns = self.classes[cid.0 as usize].ns_path.clone();
                let cls_env = self.classes[cid.0 as usize].subst_env.clone();
                self.lower_to_const_expr(de, &cls_ns, Some(cid), &cls_env, locals)?
            } else {
                ConstExpr::Lit(ConstVal::i32(0))
            };
            f_inits.push((fname.clone(), ce));
        }
        Ok(ConstExpr::StructInit {
            type_name: tname,
            fields: f_inits,
        })
    }

    pub(super) fn ensure_constexpr_func_registered(
        &mut self,
        inst_id: FuncInstanceId,
    ) -> Result<(), String> {
        let sym = self.func_instances[inst_id.0 as usize].mangled_name.clone();
        if self.const_env.funcs.contains_key(&sym) {
            return Ok(());
        }
        self.enter_instantiation(&sym)?;
        let res = self.register_constexpr_func_body(inst_id, sym);
        self.inst_nest_depth -= 1;
        res
    }

    pub(super) fn register_constexpr_func_body(
        &mut self,
        inst_id: FuncInstanceId,
        sym: String,
    ) -> Result<(), String> {
        let fi = self.func_instances[inst_id.0 as usize].clone();
        let ast = self.func_asts[fi.ast_idx].clone();
        let _ = (ast.tu_idx, ast.is_constexpr, fi.has_explicit_exec_space);
        let Some(ref body_stmts) = ast.body else {
            return Err(format!("constexpr function `{}` has no body", ast.name));
        };
        let mut c_params = Vec::with_capacity(fi.expanded_param_names.len());
        for (pname, pty) in fi.expanded_param_names.iter().zip(fi.param_cxx_tys.iter()) {
            c_params.push((pname.clone(), pty.const_int_kind_with_enums(&self.enums)));
        }
        let ret_ik = fi.ret_cxx_ty.const_int_kind_with_enums(&self.enums);
        self.set_const_func(sym.clone(), ConstFuncDef {
            symbol: sym.clone(),
            params: c_params.clone(),
            has_this: fi.has_this,
            ret_int_kind: ret_ik,
            body: Vec::new(),
        });
        let mut c_stmts = Vec::new();
        let saved_ret = self.constexpr_ret_ty.replace(fi.ret_cxx_ty.clone());
        let locals = fi.expanded_param_names.iter().cloned()
            .zip(fi.param_cxx_tys.iter().cloned()).collect();
        let saved = self.fn_param_scope.replace((fi.enclosing_class, locals));
        let mut env = fi.subst_env.clone();
        let result = body_stmts.iter().try_for_each(|st| {
            if let CxxStmt::UsingAlias { name, target, .. } = st {
                let ty = self.resolve_type_expr(target, &ast.ns_path, fi.enclosing_class, &env)?;
                env.types.insert(name.clone(), ty);
                return Ok(());
            }
            self.lower_stmt_to_const(st, &ast.ns_path, fi.enclosing_class, &env, &mut c_stmts)
        });
        self.fn_param_scope = saved;
        self.constexpr_ret_ty = saved_ret;
        if let Err(e) = result {
            self.remove_const_func(sym);
            return Err(e);
        }
        self.set_const_func(sym.clone(), ConstFuncDef {
            symbol: sym,
            params: c_params,
            has_this: fi.has_this,
            ret_int_kind: ret_ik,
            body: c_stmts,
        });
        Ok(())
    }

    pub(super) fn lower_stmt_to_const(
        &mut self,
        stmt: &CxxStmt,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
        out: &mut Vec<ConstStmt>,
    ) -> Result<(), String> {
        let locals = &FxHashMap::default();
        match stmt {
            CxxStmt::Block(inner) => {
                let mut sub = Vec::new();
                for s in inner {
                    self.lower_stmt_to_const(s, ns, cur_class, env, &mut sub)?;
                }
                out.push(ConstStmt::Block(sub));
            }
            CxxStmt::DeclGroup(inner) => {
                for s in inner {
                    self.lower_stmt_to_const(s, ns, cur_class, env, out)?;
                }
            }
            CxxStmt::UsingAlias { .. } => {}
            CxxStmt::StaticAssert { cond, message } => {
                let ce = self.lower_to_const_expr(cond, ns, cur_class, env, locals)?;
                out.push(ConstStmt::StaticAssert {
                    cond: ce,
                    message: message.clone(),
                });
            }
            CxxStmt::VarDecl { ty, name, init, .. } => {
                let kind = if matches!(ty, CxxTypeExpr::Auto) {
                    None
                } else {
                    self.resolve_type_expr(ty, ns, cur_class, env)
                        .ok()
                        .and_then(|t| t.const_int_kind_with_enums(&self.enums))
                };
                let init_ce = match init {
                    VarInit::None => None,
                    VarInit::Copy(e) => Some(self.lower_to_const_expr(e, ns, cur_class, env, locals)?),
                    VarInit::DirectParens(args) | VarInit::DirectBraces(args) => {
                        if let Some(CxxCallArg::Single(e)) = args.first() {
                            Some(self.lower_to_const_expr(e, ns, cur_class, env, locals)?)
                        } else {
                            None
                        }
                    }
                };
                out.push(ConstStmt::VarDecl {
                    name: name.clone(),
                    kind,
                    init: init_ce,
                });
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
                        self.lower_stmt_to_const(then_branch, ns, cur_class, env, out)?;
                    } else if let Some(eb) = else_branch {
                        self.lower_stmt_to_const(eb, ns, cur_class, env, out)?;
                    }
                } else {
                    let c = self.lower_to_const_expr(cond, ns, cur_class, env, locals)?;
                    let mut tb = Vec::new();
                    self.lower_stmt_to_const(then_branch, ns, cur_class, env, &mut tb)?;
                    let mut eb = Vec::new();
                    if let Some(e_ast) = else_branch {
                        self.lower_stmt_to_const(e_ast, ns, cur_class, env, &mut eb)?;
                    }
                    out.push(ConstStmt::If {
                        cond: c,
                        then_body: tb,
                        else_body: eb,
                    });
                }
            }
            CxxStmt::While { cond, body } => {
                let c = self.lower_to_const_expr(cond, ns, cur_class, env, locals)?;
                let mut b = Vec::new();
                self.lower_stmt_to_const(body, ns, cur_class, env, &mut b)?;
                out.push(ConstStmt::While { cond: c, body: b });
            }
            CxxStmt::DoWhile { body, cond } => {
                let mut b = Vec::new();
                self.lower_stmt_to_const(body, ns, cur_class, env, &mut b)?;
                let c = self.lower_to_const_expr(cond, ns, cur_class, env, locals)?;
                b.push(ConstStmt::If {
                    cond: ConstExpr::Unary {
                        op: ConstUnaryOp::LogNot,
                        arg: Box::new(c),
                    },
                    then_body: vec![ConstStmt::Break],
                    else_body: Vec::new(),
                });
                out.push(ConstStmt::While {
                    cond: ConstExpr::Lit(ConstVal::Bool(true)),
                    body: b,
                });
            }
            CxxStmt::For {
                init,
                cond,
                step,
                body,
            } => {
                let init_s = if let Some(i) = init {
                    let mut tmp = Vec::new();
                    self.lower_stmt_to_const(i, ns, cur_class, env, &mut tmp)?;
                    tmp.into_iter().next().map(Box::new)
                } else {
                    None
                };
                let cond_e = match cond {
                    Some(c) => Some(self.lower_to_const_expr(c, ns, cur_class, env, locals)?),
                    None => None,
                };
                let step_s = if let Some(se) = step {
                    let mut tmp = Vec::new();
                    self.lower_expr_stmt_to_const(se, ns, cur_class, env, &mut tmp)?;
                    tmp.into_iter().next().map(Box::new)
                } else {
                    None
                };
                let mut b = Vec::new();
                self.lower_stmt_to_const(body, ns, cur_class, env, &mut b)?;
                out.push(ConstStmt::For {
                    init: init_s,
                    cond: cond_e,
                    step: step_s,
                    body: b,
                });
            }
            CxxStmt::Return(e) => {
                let ce = match e {
                    // `return {a, b};` copy-list-initializes the (class) return object.
                    Some(CxxExpr::InitList(items))
                        if matches!(
                            self.constexpr_ret_ty.as_ref().map(|t| t.unqualified()),
                            Some(CxxType::Class(_))
                        ) =>
                    {
                        let Some(CxxType::Class(cid)) =
                            self.constexpr_ret_ty.as_ref().map(|t| t.unqualified().clone())
                        else {
                            unreachable!()
                        };
                        let args: Vec<CxxCallArg> =
                            items.iter().cloned().map(CxxCallArg::Single).collect();
                        Some(self.const_struct_init(cid, &args, ns, cur_class, env, locals)?)
                    }
                    Some(x) => Some(self.lower_to_const_expr(x, ns, cur_class, env, locals)?),
                    None => None,
                };
                out.push(ConstStmt::Return(ce));
            }
            CxxStmt::Switch { .. } => {
                return Err("`switch` cannot be evaluated in `constexpr` yet".to_string());
            }
            CxxStmt::Label(_) => {}
            CxxStmt::Goto(_) => return Err("`goto` is not a constant expression".into()),
            CxxStmt::Break => out.push(ConstStmt::Break),
            CxxStmt::Continue => out.push(ConstStmt::Continue),
            CxxStmt::Expr(e) => {
                self.lower_expr_stmt_to_const(e, ns, cur_class, env, out)?;
            }
            CxxStmt::InlineAsm(_) | CxxStmt::TryCatch { .. } => {
                return Err("`asm` / `try` cannot be evaluated in `constexpr`".to_string());
            }
        }
        Ok(())
    }

    pub(super) fn lower_expr_stmt_to_const(
        &mut self,
        expr: &CxxExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
        out: &mut Vec<ConstStmt>,
    ) -> Result<(), String> {
        let locals = &FxHashMap::default();
        match expr {
            CxxExpr::Binary { op, lhs, rhs } if op.is_assignment() => {
                let c_op = op.compound_base().and_then(|b| b.to_const_binop());
                let val = self.lower_to_const_expr(rhs, ns, cur_class, env, locals)?;
                if let CxxExpr::Name(qn) = lhs.as_ref()
                    && let Some(vname) = qn.as_single_ident()
                {
                    out.push(ConstStmt::Assign {
                        name: vname.to_string(),
                        op: c_op,
                        value: val,
                    });
                    return Ok(());
                }
                if let CxxExpr::Member {
                    base,
                    field,
                    is_arrow: false,
                    ..
                } = lhs.as_ref()
                    && let CxxExpr::Name(qn) = base.as_ref()
                    && let Some(vname) = qn.as_single_ident()
                {
                    out.push(ConstStmt::FieldAssign {
                        var_name: vname.to_string(),
                        field: field.clone(),
                        op: c_op,
                        value: val,
                    });
                    return Ok(());
                }
                Err("unsupported assignment target in constexpr function".to_string())
            }
            CxxExpr::Unary {
                op: op @ (UnaryOp::PreInc | UnaryOp::PostInc | UnaryOp::PreDec | UnaryOp::PostDec),
                expr: inner,
            } => {
                if let CxxExpr::Name(qn) = inner.as_ref()
                    && let Some(vname) = qn.as_single_ident()
                {
                    let bop = if matches!(op, UnaryOp::PreInc | UnaryOp::PostInc) {
                        ConstBinOp::Add
                    } else {
                        ConstBinOp::Sub
                    };
                    out.push(ConstStmt::Assign {
                        name: vname.to_string(),
                        op: Some(bop),
                        value: ConstExpr::Lit(ConstVal::i32(1)),
                    });
                    return Ok(());
                }
                Err("unsupported `++`/`--` target in constexpr function".to_string())
            }
            other => {
                let ce = self.lower_to_const_expr(other, ns, cur_class, env, locals)?;
                out.push(ConstStmt::Expr(ce));
                Ok(())
            }
        }
    }

    // --- Variadic Parameter Pack Expansion Helpers ---

    fn qname_mentions_pack(qn: &CxxQualName, env: &TemplateSubstEnv) -> bool {
        if !qn.global_root && qn.segments[0].1.is_none() {
            let s = qn.segments[0].0.as_str();
            if env.pack_vars.contains_key(s)
                || env.nttp_packs.contains_key(s)
                || env.type_packs.contains_key(s)
            {
                return true;
            }
        }
        qn.segments.iter().any(|(_, ta)| {
            ta.as_ref().is_some_and(|list| {
                list.iter().any(|a| match a {
                    CxxTemplateArgExpr::Type(t) => Self::type_expr_mentions_pack(t, env),
                    CxxTemplateArgExpr::Expr(e) => Self::expr_mentions_pack(e, env),
                    CxxTemplateArgExpr::PackExpand(_) => false,
                })
            })
        })
    }

    fn qname_pack_arity(qn: &CxxQualName, env: &TemplateSubstEnv) -> Option<usize> {
        if !qn.global_root && qn.segments[0].1.is_none() {
            let s = qn.segments[0].0.as_str();
            if let Some(v) = env.pack_vars.get(s) {
                return Some(v.len());
            }
            if let Some(v) = env.nttp_packs.get(s) {
                return Some(v.len());
            }
            if let Some(v) = env.type_packs.get(s) {
                return Some(v.len());
            }
        }
        qn.segments.iter().find_map(|(_, ta)| {
            ta.as_ref().and_then(|list| {
                list.iter().find_map(|a| match a {
                    CxxTemplateArgExpr::Type(t) => Self::find_type_pack_arity(t, env),
                    CxxTemplateArgExpr::Expr(e) => Self::find_pack_arity(e, env),
                    CxxTemplateArgExpr::PackExpand(_) => None,
                })
            })
        })
    }

    pub(super) fn expr_mentions_pack(expr: &CxxExpr, env: &TemplateSubstEnv) -> bool {
        match expr {
            CxxExpr::Name(qn) => Self::qname_mentions_pack(qn, env),
            CxxExpr::Unary { expr: e, .. }
            | CxxExpr::Cast { expr: e, .. }
            | CxxExpr::Member { base: e, .. }
            | CxxExpr::NoexceptExpr(e)
            | CxxExpr::SizeofExpr(e)
            | CxxExpr::AlignofExpr(e) => Self::expr_mentions_pack(e, env),
            CxxExpr::Binary { lhs, rhs, .. }
            | CxxExpr::Index { base: lhs, index: rhs }
            | CxxExpr::MemberPtrAccess {
                base: lhs,
                member_ptr: rhs,
                ..
            } => Self::expr_mentions_pack(lhs, env) || Self::expr_mentions_pack(rhs, env),
            CxxExpr::Ternary {
                cond,
                then_e,
                else_e,
            } => {
                Self::expr_mentions_pack(cond, env)
                    || Self::expr_mentions_pack(then_e, env)
                    || Self::expr_mentions_pack(else_e, env)
            }
            CxxExpr::Call { callee, args } | CxxExpr::CudaLaunch { callee, args, .. } => {
                Self::expr_mentions_pack(callee, env)
                    || args.iter().any(|a| match a {
                        CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                            Self::expr_mentions_pack(e, env)
                        }
                    })
            }
            CxxExpr::Construct { ty, args, .. } => {
                Self::type_expr_mentions_pack(ty, env)
                    || args.iter().any(|a| match a {
                        CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                            Self::expr_mentions_pack(e, env)
                        }
                    })
            }
            CxxExpr::SizeofType(ty) | CxxExpr::AlignofType(ty) => {
                Self::type_expr_mentions_pack(ty, env)
            }
            CxxExpr::Offsetof { ty, steps } => {
                Self::type_expr_mentions_pack(ty, env)
                    || steps.iter().any(|s| match s {
                        CxxOffsetofStep::Field(_) => false,
                        CxxOffsetofStep::Index(e) => Self::expr_mentions_pack(e, env),
                    })
            }
            CxxExpr::TypeTrait { args, .. } => {
                args.iter().any(|t| Self::type_expr_mentions_pack(t, env))
            }
            _ => false,
        }
    }

    pub(super) fn type_expr_mentions_pack(ty: &CxxTypeExpr, env: &TemplateSubstEnv) -> bool {
        match ty {
            CxxTypeExpr::Named(qn) => {
                if let Some(s) = qn.as_single_ident()
                    && (env.type_packs.contains_key(s) || env.nttp_packs.contains_key(s))
                {
                    return true;
                }
                qn.segments.iter().any(|(_, ta)| {
                    ta.as_ref().is_some_and(|list| {
                        list.iter().any(|a| match a {
                            CxxTemplateArgExpr::Type(t) => Self::type_expr_mentions_pack(t, env),
                            CxxTemplateArgExpr::Expr(e) => Self::expr_mentions_pack(e, env),
                            CxxTemplateArgExpr::PackExpand(_) => false,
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
            | CxxTypeExpr::Attributed { inner: i, .. } => Self::type_expr_mentions_pack(i, env),
            CxxTypeExpr::MemberPtr {
                class_ty,
                member_ty,
            } => {
                Self::type_expr_mentions_pack(class_ty, env)
                    || Self::type_expr_mentions_pack(member_ty, env)
            }
            CxxTypeExpr::Function { ret, params, .. } => {
                Self::type_expr_mentions_pack(ret, env)
                    || params
                        .iter()
                        .any(|p| Self::type_expr_mentions_pack(p, env))
            }
            CxxTypeExpr::Decltype { expr, .. } => Self::expr_mentions_pack(expr, env),
            _ => false,
        }
    }

    pub(super) fn find_pack_arity(expr: &CxxExpr, env: &TemplateSubstEnv) -> Option<usize> {
        match expr {
            CxxExpr::Name(qn) => Self::qname_pack_arity(qn, env),
            CxxExpr::Unary { expr: e, .. }
            | CxxExpr::Cast { expr: e, .. }
            | CxxExpr::Member { base: e, .. }
            | CxxExpr::NoexceptExpr(e)
            | CxxExpr::SizeofExpr(e)
            | CxxExpr::AlignofExpr(e) => Self::find_pack_arity(e, env),
            CxxExpr::Binary { lhs, rhs, .. }
            | CxxExpr::Index { base: lhs, index: rhs }
            | CxxExpr::MemberPtrAccess {
                base: lhs,
                member_ptr: rhs,
                ..
            } => Self::find_pack_arity(lhs, env).or_else(|| Self::find_pack_arity(rhs, env)),
            CxxExpr::Ternary {
                cond,
                then_e,
                else_e,
            } => Self::find_pack_arity(cond, env)
                .or_else(|| Self::find_pack_arity(then_e, env))
                .or_else(|| Self::find_pack_arity(else_e, env)),
            CxxExpr::Call { callee, args } => Self::find_pack_arity(callee, env).or_else(|| {
                args.iter().find_map(|a| match a {
                    CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                        Self::find_pack_arity(e, env)
                    }
                })
            }),
            CxxExpr::Construct { ty, args, .. } => Self::find_type_pack_arity(ty, env).or_else(|| {
                args.iter().find_map(|a| match a {
                    CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                        Self::find_pack_arity(e, env)
                    }
                })
            }),
            CxxExpr::SizeofType(ty) | CxxExpr::AlignofType(ty) => {
                Self::find_type_pack_arity(ty, env)
            }
            CxxExpr::Offsetof { ty, steps } => {
                Self::find_type_pack_arity(ty, env).or_else(|| {
                    steps.iter().find_map(|s| match s {
                        CxxOffsetofStep::Field(_) => None,
                        CxxOffsetofStep::Index(e) => Self::find_pack_arity(e, env),
                    })
                })
            }
            CxxExpr::TypeTrait { args, .. } => {
                args.iter().find_map(|t| Self::find_type_pack_arity(t, env))
            }
            _ => None,
        }
    }

    pub(super) fn find_type_pack_arity(ty: &CxxTypeExpr, env: &TemplateSubstEnv) -> Option<usize> {
        match ty {
            CxxTypeExpr::Named(qn) => {
                if let Some(s) = qn.as_single_ident() {
                    if let Some(v) = env.type_packs.get(s) {
                        return Some(v.len());
                    }
                    if let Some(v) = env.nttp_packs.get(s) {
                        return Some(v.len());
                    }
                }
                qn.segments.iter().find_map(|(_, ta)| {
                    ta.as_ref().and_then(|list| {
                        list.iter().find_map(|a| match a {
                            CxxTemplateArgExpr::Type(t) => Self::find_type_pack_arity(t, env),
                            CxxTemplateArgExpr::Expr(e) => Self::find_pack_arity(e, env),
                            CxxTemplateArgExpr::PackExpand(_) => None,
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
            | CxxTypeExpr::Attributed { inner: i, .. } => Self::find_type_pack_arity(i, env),
            CxxTypeExpr::MemberPtr {
                class_ty,
                member_ty,
            } => Self::find_type_pack_arity(class_ty, env)
                .or_else(|| Self::find_type_pack_arity(member_ty, env)),
            CxxTypeExpr::Function { ret, params, .. } => Self::find_type_pack_arity(ret, env)
                .or_else(|| params.iter().find_map(|p| Self::find_type_pack_arity(p, env))),
            CxxTypeExpr::Decltype { expr, .. } => Self::find_pack_arity(expr, env),
            _ => None,
        }
    }

    fn subst_qname_pack_elem(
        &self,
        qn: &CxxQualName,
        elem_idx: usize,
        env: &TemplateSubstEnv,
    ) -> CxxQualName {
        let mut global_root = qn.global_root;
        let mut out_segs: Vec<(String, Option<Vec<CxxTemplateArgExpr>>)> = Vec::new();
        let mut start_idx = 0usize;
        if !qn.global_root
            && qn.segments[0].1.is_none()
            && let Some(ts) = env.type_packs.get(&qn.segments[0].0)
            && let CxxTypeExpr::Named(type_qn) = self.cxx_type_to_expr(&ts[elem_idx])
        {
            global_root = type_qn.global_root;
            out_segs.extend(type_qn.segments);
            start_idx = 1;
        }
        for (seg_nm, seg_ta) in &qn.segments[start_idx..] {
            let new_ta = seg_ta.as_ref().map(|list| {
                list.iter()
                    .map(|a| match a {
                        CxxTemplateArgExpr::Type(CxxTypeExpr::Named(qn))
                            if qn.as_single_ident().is_some_and(|id| env.nttp_packs.contains_key(id)) =>
                        {
                            // A bare identifier in an ambiguous template argument
                            // was parsed as a type. `get<I>(t)...` expands I as
                            // the value of the corresponding non-type parameter.
                            CxxTemplateArgExpr::Expr(self.subst_pack_elem(
                                &CxxExpr::Name(qn.clone()), elem_idx, env,
                            ))
                        }
                        CxxTemplateArgExpr::Type(t) => {
                            CxxTemplateArgExpr::Type(self.subst_type_pack_elem(t, elem_idx, env))
                        }
                        CxxTemplateArgExpr::Expr(e) => {
                            CxxTemplateArgExpr::Expr(self.subst_pack_elem(e, elem_idx, env))
                        }
                        other => other.clone(),
                    })
                    .collect()
            });
            out_segs.push((seg_nm.clone(), new_ta));
        }
        CxxQualName {
            global_root,
            segments: out_segs,
        }
    }

    pub(super) fn subst_pack_elem(
        &self,
        expr: &CxxExpr,
        elem_idx: usize,
        env: &TemplateSubstEnv,
    ) -> CxxExpr {
        match expr {
            CxxExpr::Name(qn) => {
                if let Some(s) = qn.as_single_ident() {
                    if let Some(vars) = env.pack_vars.get(s) {
                        return CxxExpr::Name(CxxQualName::simple(vars[elem_idx].clone()));
                    }
                    if let Some(nvals) = env.nttp_packs.get(s) {
                        let (bty, val) = nvals[elem_idx];
                        return CxxExpr::IntLit { val, builtin: bty };
                    }
                }
                CxxExpr::Name(self.subst_qname_pack_elem(qn, elem_idx, env))
            }
            CxxExpr::Unary { op, expr: e } => CxxExpr::Unary {
                op: *op,
                expr: Box::new(self.subst_pack_elem(e, elem_idx, env)),
            },
            CxxExpr::Binary { op, lhs, rhs } => CxxExpr::Binary {
                op: *op,
                lhs: Box::new(self.subst_pack_elem(lhs, elem_idx, env)),
                rhs: Box::new(self.subst_pack_elem(rhs, elem_idx, env)),
            },
            CxxExpr::Ternary {
                cond,
                then_e,
                else_e,
            } => CxxExpr::Ternary {
                cond: Box::new(self.subst_pack_elem(cond, elem_idx, env)),
                then_e: Box::new(self.subst_pack_elem(then_e, elem_idx, env)),
                else_e: Box::new(self.subst_pack_elem(else_e, elem_idx, env)),
            },
            CxxExpr::Cast { kind, ty, expr: e } => {
                let sub_ty = self.subst_type_pack_elem(ty, elem_idx, env);
                CxxExpr::Cast {
                    kind: *kind,
                    ty: sub_ty,
                    expr: Box::new(self.subst_pack_elem(e, elem_idx, env)),
                }
            }
            CxxExpr::Member {
                base,
                qualifier,
                field,
                is_arrow,
                template_args,
                conversion_type,
            } => CxxExpr::Member {
                base: Box::new(self.subst_pack_elem(base, elem_idx, env)),
                qualifier: qualifier.clone(),
                field: field.clone(),
                is_arrow: *is_arrow,
                template_args: template_args.clone(),
                conversion_type: conversion_type
                    .as_ref()
                    .map(|ty| Box::new(self.subst_type_pack_elem(ty, elem_idx, env))),
            },
            CxxExpr::Index { base, index } => CxxExpr::Index {
                base: Box::new(self.subst_pack_elem(base, elem_idx, env)),
                index: Box::new(self.subst_pack_elem(index, elem_idx, env)),
            },
            CxxExpr::Call { callee, args } => CxxExpr::Call {
                callee: Box::new(self.subst_pack_elem(callee, elem_idx, env)),
                args: args
                    .iter()
                    .map(|a| match a {
                        CxxCallArg::Single(e) => {
                            CxxCallArg::Single(self.subst_pack_elem(e, elem_idx, env))
                        }
                        other => other.clone(),
                    })
                    .collect(),
            },
            CxxExpr::Construct { ty, args, is_brace } => CxxExpr::Construct {
                ty: self.subst_type_pack_elem(ty, elem_idx, env),
                args: args
                    .iter()
                    .map(|a| match a {
                        CxxCallArg::Single(e) => {
                            CxxCallArg::Single(self.subst_pack_elem(e, elem_idx, env))
                        }
                        other => other.clone(),
                    })
                    .collect(),
                is_brace: *is_brace,
            },
            CxxExpr::New {
                placement,
                ty,
                args,
                has_init,
                is_brace,
                array_len,
            } => CxxExpr::New {
                placement: placement
                    .as_ref()
                    .map(|p| Box::new(self.subst_pack_elem(p, elem_idx, env))),
                ty: self.subst_type_pack_elem(ty, elem_idx, env),
                args: args
                    .iter()
                    .map(|a| match a {
                        CxxCallArg::Single(e) => {
                            CxxCallArg::Single(self.subst_pack_elem(e, elem_idx, env))
                        }
                        other => other.clone(),
                    })
                    .collect(),
                has_init: *has_init,
                is_brace: *is_brace,
                array_len: array_len
                    .as_ref()
                    .map(|l| Box::new(self.subst_pack_elem(l, elem_idx, env))),
            },
            CxxExpr::Delete { is_array, expr } => CxxExpr::Delete {
                is_array: *is_array,
                expr: Box::new(self.subst_pack_elem(expr, elem_idx, env)),
            },
            CxxExpr::SizeofType(ty) => {
                CxxExpr::SizeofType(self.subst_type_pack_elem(ty, elem_idx, env))
            }
            CxxExpr::SizeofExpr(e) => {
                CxxExpr::SizeofExpr(Box::new(self.subst_pack_elem(e, elem_idx, env)))
            }
            CxxExpr::AlignofType(ty) => {
                CxxExpr::AlignofType(self.subst_type_pack_elem(ty, elem_idx, env))
            }
            CxxExpr::Offsetof { ty, steps } => CxxExpr::Offsetof {
                ty: Box::new(self.subst_type_pack_elem(ty, elem_idx, env)),
                steps: steps
                    .iter()
                    .map(|s| match s {
                        CxxOffsetofStep::Field(f) => CxxOffsetofStep::Field(f.clone()),
                        CxxOffsetofStep::Index(e) => {
                            CxxOffsetofStep::Index(Box::new(self.subst_pack_elem(e, elem_idx, env)))
                        }
                    })
                    .collect(),
            },
            CxxExpr::AlignofExpr(e) => {
                CxxExpr::AlignofExpr(Box::new(self.subst_pack_elem(e, elem_idx, env)))
            }
            CxxExpr::NoexceptExpr(e) => {
                CxxExpr::NoexceptExpr(Box::new(self.subst_pack_elem(e, elem_idx, env)))
            }
            CxxExpr::MemberPtrAccess {
                base,
                member_ptr,
                is_arrow,
            } => CxxExpr::MemberPtrAccess {
                base: Box::new(self.subst_pack_elem(base, elem_idx, env)),
                member_ptr: Box::new(self.subst_pack_elem(member_ptr, elem_idx, env)),
                is_arrow: *is_arrow,
            },
            CxxExpr::TypeTrait { kind, args } => CxxExpr::TypeTrait {
                kind: *kind,
                args: args
                    .iter()
                    .map(|t| self.subst_type_pack_elem(t, elem_idx, env))
                    .collect(),
            },
            other => other.clone(),
        }
    }

    pub(super) fn subst_type_pack_elem(
        &self,
        ty: &CxxTypeExpr,
        elem_idx: usize,
        env: &TemplateSubstEnv,
    ) -> CxxTypeExpr {
        match ty {
            CxxTypeExpr::Named(qn) => {
                if let Some(s) = qn.as_single_ident()
                    && let Some(ts) = env.type_packs.get(s)
                {
                    return self.cxx_type_to_expr(&ts[elem_idx]);
                }
                let segs = qn
                    .segments
                    .iter()
                    .map(|(nm, ta)| {
                        let new_ta = ta.as_ref().map(|list| {
                            list.iter()
                                .map(|a| match a {
                                    CxxTemplateArgExpr::Type(sub_t) => CxxTemplateArgExpr::Type(
                                        self.subst_type_pack_elem(sub_t, elem_idx, env),
                                    ),
                                    CxxTemplateArgExpr::Expr(sub_e) => CxxTemplateArgExpr::Expr(
                                        self.subst_pack_elem(sub_e, elem_idx, env),
                                    ),
                                    other => other.clone(),
                                })
                                .collect()
                        });
                        (nm.clone(), new_ta)
                    })
                    .collect();
                CxxTypeExpr::Named(CxxQualName {
                    global_root: qn.global_root,
                    segments: segs,
                })
            }
            CxxTypeExpr::Const(i) => {
                CxxTypeExpr::Const(Box::new(self.subst_type_pack_elem(i, elem_idx, env)))
            }
            CxxTypeExpr::Volatile(i) => {
                CxxTypeExpr::Volatile(Box::new(self.subst_type_pack_elem(i, elem_idx, env)))
            }
            CxxTypeExpr::Ptr(i) => {
                CxxTypeExpr::Ptr(Box::new(self.subst_type_pack_elem(i, elem_idx, env)))
            }
            CxxTypeExpr::LValueRef(i) => {
                CxxTypeExpr::LValueRef(Box::new(self.subst_type_pack_elem(i, elem_idx, env)))
            }
            CxxTypeExpr::RValueRef(i) => {
                CxxTypeExpr::RValueRef(Box::new(self.subst_type_pack_elem(i, elem_idx, env)))
            }
            CxxTypeExpr::Array(i, len) => CxxTypeExpr::Array(
                Box::new(self.subst_type_pack_elem(i, elem_idx, env)),
                len.clone(),
            ),
            CxxTypeExpr::UnderlyingType(i) => {
                CxxTypeExpr::UnderlyingType(Box::new(self.subst_type_pack_elem(i, elem_idx, env)))
            }
            CxxTypeExpr::TypeTransform { kind, arg } => CxxTypeExpr::TypeTransform {
                kind: *kind,
                arg: Box::new(self.subst_type_pack_elem(arg, elem_idx, env)),
            },
            CxxTypeExpr::MemberPtr {
                class_ty,
                member_ty,
            } => CxxTypeExpr::MemberPtr {
                class_ty: Box::new(self.subst_type_pack_elem(class_ty, elem_idx, env)),
                member_ty: Box::new(self.subst_type_pack_elem(member_ty, elem_idx, env)),
            },
            CxxTypeExpr::Function {
                ret,
                params,
                is_variadic,
                is_const,
                is_volatile,
                ref_qual,
                is_noexcept,
            } => CxxTypeExpr::Function {
                ret: Box::new(self.subst_type_pack_elem(ret, elem_idx, env)),
                params: params
                    .iter()
                    .map(|p| self.subst_type_pack_elem(p, elem_idx, env))
                    .collect(),
                is_variadic: *is_variadic,
                is_const: *is_const,
                is_volatile: *is_volatile,
                ref_qual: *ref_qual,
                is_noexcept: *is_noexcept,
            },
            CxxTypeExpr::Decltype {
                expr,
                is_parenthesized_id,
            } => CxxTypeExpr::Decltype {
                expr: Box::new(self.subst_pack_elem(expr, elem_idx, env)),
                is_parenthesized_id: *is_parenthesized_id,
            },
            CxxTypeExpr::VectorBytes { elem, bytes } => CxxTypeExpr::VectorBytes {
                elem: Box::new(self.subst_type_pack_elem(elem, elem_idx, env)),
                bytes: Box::new(self.subst_pack_elem(bytes, elem_idx, env)),
            },
            CxxTypeExpr::Attributed {
                inner,
                is_packed,
                align_specs,
            } => CxxTypeExpr::Attributed {
                inner: Box::new(self.subst_type_pack_elem(inner, elem_idx, env)),
                is_packed: *is_packed,
                align_specs: align_specs.clone(),
            },
            other => other.clone(),
        }
    }

    pub(super) fn expand_pack_pattern_expr(
        &self,
        pattern: &CxxExpr,
        env: &TemplateSubstEnv,
    ) -> Result<Vec<CxxExpr>, String> {
        let arity = Self::find_pack_arity(pattern, env)
            .ok_or_else(|| "fold or pack expansion contains no parameter pack".to_string())?;
        let mut elems = Vec::with_capacity(arity);
        for k in 0..arity {
            elems.push(self.subst_pack_elem(pattern, k, env));
        }
        Ok(elems)
    }

    pub(super) fn expand_call_args(
        &self,
        args: &[CxxCallArg],
        env: &TemplateSubstEnv,
    ) -> Result<Vec<CxxExpr>, String> {
        let mut out = Vec::with_capacity(args.len());
        for a in args {
            match a {
                CxxCallArg::Single(e) => out.push(e.clone()),
                CxxCallArg::PackExpand(pat) => {
                    out.extend(self.expand_pack_pattern_expr(pat, env)?);
                }
            }
        }
        Ok(out)
    }

    /// Evaluate `__builtin_offsetof(Type, member.sub[idx]...)` across C++ records, base subobjects,
    /// and fixed-size array members while rejecting bit-field designators.
    pub(super) fn eval_cxx_offsetof_steps(
        &mut self,
        root_ty: &CxxType,
        steps: &[CxxOffsetofStep],
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<u64, String> {
        if steps.is_empty() {
            return Err("empty member designator in `__builtin_offsetof`".to_string());
        }
        let mut cur_ty = root_ty.non_ref().unqualified().clone();
        let mut total_off: u64 = 0;
        let locals = env.to_constexpr_locals();
        for step in steps {
            match step {
                CxxOffsetofStep::Field(fname) => {
                    let CxxType::Class(cid) = *cur_ty.unqualified() else {
                        return Err(
                            "`__builtin_offsetof` target is not a class, struct, or union"
                                .to_string(),
                        );
                    };
                    let Some((owner_cid, hir_fidx, fty)) =
                        self.find_field_in_hierarchy(cid, fname)
                    else {
                        return Err(format!(
                            "no member named `{fname}` in `{}` for `__builtin_offsetof`",
                            self.classes[cid.0 as usize].canonical_key
                        ));
                    };
                    if hir_fidx.is_bitfield() {
                        return Err(format!(
                            "cannot apply `__builtin_offsetof` to bit-field `{fname}`"
                        ));
                    }
                    let base_off = self.cumulative_base_offset(cid, owner_cid).unwrap_or(0);
                    let field_off = self.field_byte_offset(hir_fidx);
                    total_off = total_off
                        .checked_add(u64::from(base_off) + u64::from(field_off))
                        .ok_or_else(|| "`__builtin_offsetof` byte offset overflow".to_string())?;
                    cur_ty = fty;
                }
                CxxOffsetofStep::Index(idx_expr) => {
                    let CxxType::Array(elem_ty, _) = cur_ty.unqualified().clone() else {
                        return Err(
                            "`[...]` in `__builtin_offsetof` applied to non-array member"
                                .to_string(),
                        );
                    };
                    let idx_val = self
                        .eval_cxx_constexpr(idx_expr, ns, cur_class, env, &locals)?
                        .as_i64()?;
                    if idx_val < 0 {
                        return Err("negative array index in `__builtin_offsetof`".to_string());
                    }
                    let elem_hir = self.query_hir_type(&elem_ty);
                    let stride = u64::from(self.types.size_of(elem_hir));
                    let delta = (idx_val as u64)
                        .checked_mul(stride)
                        .ok_or_else(|| "`__builtin_offsetof` array offset overflow".to_string())?;
                    total_off = total_off
                        .checked_add(delta)
                        .ok_or_else(|| "`__builtin_offsetof` byte offset overflow".to_string())?;
                    cur_ty = *elem_ty;
                }
            }
        }
        Ok(total_off)
    }
}

//! GCC `libstdc++` `<type_traits>` & `<utility>` Compiler Type-Trait Intrinsics.

use crate::itanium_mangle::BuiltinType;
use gpucc_algebra::ComputeBackend;

use super::ast::*;
use super::templates::is_numeric_or_unscoped_enum;
use super::types::*;

impl<B: ComputeBackend + Clone> CxxCompiler<B> {
    // --- Compiler Type-Trait Intrinsics (`<type_traits>` & `<utility>`) ---

    pub(super) fn eval_type_trait(
        &mut self,
        kind: TypeTraitKind,
        raw_args: &[CxxTypeExpr],
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<bool, String> {
        let mut expanded_raw: Vec<CxxTypeExpr> = Vec::with_capacity(raw_args.len());
        for ra in raw_args {
            if let CxxTypeExpr::PackExpand(inner) = ra {
                let mut tmp = Vec::new();
                self.expand_template_arg_pack(
                    &CxxTemplateArgExpr::Type((**inner).clone()),
                    ns,
                    cur_class,
                    env,
                    &mut tmp,
                )?;
                for item in tmp {
                    if let CxxTemplateArgExpr::Type(te) = item {
                        expanded_raw.push(te);
                    }
                }
            } else {
                expanded_raw.push(ra.clone());
            }
        }

        let mut args = Vec::with_capacity(expanded_raw.len());
        for te in &expanded_raw {
            args.push(self.resolve_type_expr(te, ns, cur_class, env)?);
        }

        let require_arity = |n: usize| -> Result<(), String> {
            if args.len() != n {
                Err(format!(
                    "type trait `{kind:?}` expects {n} type argument(s), got {}",
                    args.len()
                ))
            } else {
                Ok(())
            }
        };

        Ok(match kind {
            TypeTraitKind::IsSame => {
                require_arity(2)?;
                args[0] == args[1]
            }
            TypeTraitKind::IsEnum => {
                require_arity(1)?;
                !args[0].is_ref() && matches!(args[0].unqualified(), CxxType::Enum(_))
            }
            TypeTraitKind::IsUnion => {
                require_arity(1)?;
                !args[0].is_ref()
                    && matches!(args[0].unqualified(), CxxType::Class(cid) if self.classes[cid.0 as usize].is_union)
            }
            TypeTraitKind::IsClass => {
                require_arity(1)?;
                !args[0].is_ref()
                    && matches!(args[0].unqualified(), CxxType::Class(cid) if !self.classes[cid.0 as usize].is_union)
            }
            TypeTraitKind::IsFunction => {
                require_arity(1)?;
                !args[0].is_ref() && matches!(args[0], CxxType::Function(_))
            }
            TypeTraitKind::IsPointer => {
                require_arity(1)?;
                !args[0].is_ref() && matches!(args[0].unqualified(), CxxType::Ptr(_))
            }
            TypeTraitKind::IsReference => {
                require_arity(1)?;
                args[0].is_ref()
            }
            TypeTraitKind::IsLValueReference => {
                require_arity(1)?;
                args[0].is_lvalue_ref()
            }
            TypeTraitKind::IsRValueReference => {
                require_arity(1)?;
                args[0].is_rvalue_ref()
            }
            TypeTraitKind::IsMemberPointer => {
                require_arity(1)?;
                !args[0].is_ref() && args[0].is_member_ptr()
            }
            TypeTraitKind::IsMemberObjectPointer => {
                require_arity(1)?;
                !args[0].is_ref() && args[0].is_member_data_ptr()
            }
            TypeTraitKind::IsMemberFunctionPointer => {
                require_arity(1)?;
                !args[0].is_ref() && args[0].is_member_fn_ptr()
            }
            TypeTraitKind::IsVoid => {
                require_arity(1)?;
                !args[0].is_ref() && args[0].is_void()
            }
            TypeTraitKind::IsNullPointer => {
                require_arity(1)?;
                !args[0].is_ref()
                    && matches!(
                        args[0].unqualified(),
                        CxxType::Builtin(BuiltinType::Nullptr)
                    )
            }
            TypeTraitKind::IsIntegral => {
                require_arity(1)?;
                Self::type_is_integral(&args[0])
            }
            TypeTraitKind::IsFloatingPoint => {
                require_arity(1)?;
                Self::type_is_floating_point(&args[0])
            }
            TypeTraitKind::IsArithmetic => {
                require_arity(1)?;
                Self::type_is_integral(&args[0]) || Self::type_is_floating_point(&args[0])
            }
            TypeTraitKind::IsFundamental => {
                require_arity(1)?;
                Self::type_is_fundamental(&args[0])
            }
            TypeTraitKind::IsCompound => {
                require_arity(1)?;
                !Self::type_is_fundamental(&args[0])
            }
            TypeTraitKind::IsScalar => {
                require_arity(1)?;
                Self::type_is_scalar(&args[0])
            }
            TypeTraitKind::IsObject => {
                require_arity(1)?;
                !args[0].is_ref()
                    && !args[0].is_void()
                    && !matches!(args[0].unqualified(), CxxType::Function(_))
            }
            TypeTraitKind::IsConst => {
                require_arity(1)?;
                !args[0].is_ref() && args[0].is_const_qualified()
            }
            TypeTraitKind::IsVolatile => {
                require_arity(1)?;
                !args[0].is_ref() && args[0].is_volatile_qualified()
            }
            TypeTraitKind::IsSigned => {
                require_arity(1)?;
                self.type_is_signed_arith(&args[0])
            }
            TypeTraitKind::IsUnsigned => {
                require_arity(1)?;
                (Self::type_is_integral(&args[0]) || Self::type_is_floating_point(&args[0]))
                    && !self.type_is_signed_arith(&args[0])
            }
            TypeTraitKind::IsArray => {
                require_arity(1)?;
                !args[0].is_ref() && matches!(args[0].unqualified(), CxxType::Array(_, _))
            }
            TypeTraitKind::IsBoundedArray => {
                require_arity(1)?;
                !args[0].is_ref()
                    && matches!(args[0].unqualified(), CxxType::Array(_, n) if *n > 0)
            }
            TypeTraitKind::IsUnboundedArray => {
                require_arity(1)?;
                !args[0].is_ref() && matches!(args[0].unqualified(), CxxType::Array(_, 0))
            }
            TypeTraitKind::IsFinal => {
                require_arity(1)?;
                !args[0].is_ref()
                    && matches!(
                        args[0].unqualified(),
                        CxxType::Class(cid) if !self.classes[cid.0 as usize].is_union && self.classes[cid.0 as usize].is_final
                    )
            }
            TypeTraitKind::IsPolymorphic => {
                require_arity(1)?;
                !args[0].is_ref()
                    && matches!(
                        args[0].unqualified(),
                        CxxType::Class(cid) if !self.classes[cid.0 as usize].is_union && self.classes[cid.0 as usize].is_polymorphic
                    )
            }
            TypeTraitKind::IsAbstract => {
                require_arity(1)?;
                self.type_is_abstract(&args[0])
            }
            TypeTraitKind::IsEmpty => {
                require_arity(1)?;
                self.type_is_empty(&args[0])
            }
            TypeTraitKind::IsBaseOf => {
                require_arity(2)?;
                if args[0].is_ref() || args[1].is_ref() {
                    false
                } else if let (CxxType::Class(bcid), CxxType::Class(dcid)) =
                    (args[0].unqualified(), args[1].unqualified())
                {
                    !self.classes[bcid.0 as usize].is_union
                        && !self.classes[dcid.0 as usize].is_union
                        && self.is_same_or_base_of(*bcid, *dcid)
                } else {
                    false
                }
            }
            TypeTraitKind::HasVirtualDestructor => {
                require_arity(1)?;
                !args[0].is_ref()
                    && matches!(
                        args[0].unqualified(),
                        CxxType::Class(cid) if self.classes[cid.0 as usize].has_virtual_dtor
                    )
            }
            TypeTraitKind::IsDestructible => {
                require_arity(1)?;
                self.eval_destructible(&args[0]).0
            }
            TypeTraitKind::IsNothrowDestructible => {
                require_arity(1)?;
                let (ok, nt) = self.eval_destructible(&args[0]);
                ok && nt
            }
            TypeTraitKind::HasTrivialDestructor => {
                require_arity(1)?;
                self.type_has_trivial_destructor(&args[0])
            }
            TypeTraitKind::IsTriviallyCopyable => {
                require_arity(1)?;
                self.type_is_trivially_copyable(&args[0])
            }
            TypeTraitKind::IsTrivial => {
                require_arity(1)?;
                self.type_is_trivial(&args[0])
            }
            TypeTraitKind::IsStandardLayout => {
                require_arity(1)?;
                self.type_is_standard_layout(&args[0])
            }
            TypeTraitKind::IsPod => {
                require_arity(1)?;
                self.type_is_trivial(&args[0]) && self.type_is_standard_layout(&args[0])
            }
            TypeTraitKind::IsConstructible => {
                if args.is_empty() {
                    return Err("`__is_constructible` requires at least 1 type argument".to_string());
                }
                self.eval_constructible(&args[0], &args[1..]).0
            }
            TypeTraitKind::IsTriviallyConstructible => {
                if args.is_empty() {
                    return Err(
                        "`__is_trivially_constructible` requires at least 1 type argument"
                            .to_string(),
                    );
                }
                let (ok, triv, _) = self.eval_constructible(&args[0], &args[1..]);
                ok && triv
            }
            TypeTraitKind::IsNothrowConstructible => {
                if args.is_empty() {
                    return Err(
                        "`__is_nothrow_constructible` requires at least 1 type argument"
                            .to_string(),
                    );
                }
                let (ok, _, nothrow) = self.eval_constructible(&args[0], &args[1..]);
                ok && nothrow
            }
            TypeTraitKind::IsAssignable => {
                require_arity(2)?;
                self.eval_assignable(&args[0], &args[1]).0
            }
            TypeTraitKind::IsTriviallyAssignable => {
                require_arity(2)?;
                let (ok, triv, _) = self.eval_assignable(&args[0], &args[1]);
                ok && triv
            }
            TypeTraitKind::IsNothrowAssignable => {
                require_arity(2)?;
                let (ok, _, nothrow) = self.eval_assignable(&args[0], &args[1]);
                ok && nothrow
            }
            TypeTraitKind::IsAggregate => {
                require_arity(1)?;
                if args[0].is_ref() {
                    false
                } else {
                    match args[0].unqualified() {
                        CxxType::Array(_, _) => true,
                        CxxType::Class(cid) => {
                            let cls = &self.classes[cid.0 as usize];
                            !cls.is_polymorphic && !self.class_has_user_ctors(*cid)
                        }
                        _ => false,
                    }
                }
            }
            TypeTraitKind::IsConvertible => {
                require_arity(2)?;
                self.eval_convertible(&args[0], &args[1]).0
            }
            TypeTraitKind::IsNothrowConvertible => {
                require_arity(2)?;
                let (ok, nothrow) = self.eval_convertible(&args[0], &args[1]);
                ok && nothrow
            }
            TypeTraitKind::IsLiteralType => {
                require_arity(1)?;
                args[0].is_void() || self.type_has_trivial_destructor(&args[0])
            }
            TypeTraitKind::HasUniqueObjectRepresentations => {
                require_arity(1)?;
                self.type_has_unique_obj_reps(&args[0])
            }
            TypeTraitKind::ReferenceConvertsFromTemporary
            | TypeTraitKind::ReferenceConstructsFromTemporary => {
                require_arity(2)?;
                self.eval_ref_binds_to_temporary(&args[0], &args[1], kind == TypeTraitKind::ReferenceConstructsFromTemporary)
            }
            TypeTraitKind::IsLayoutCompatible => {
                require_arity(2)?;
                args[0].unqualified() == args[1].unqualified()
            }
            TypeTraitKind::IsPointerInterconvertibleBaseOf => {
                require_arity(2)?;
                if args[0].is_ref() || args[1].is_ref() {
                    false
                } else if let (CxxType::Class(bcid), CxxType::Class(dcid)) =
                    (args[0].unqualified(), args[1].unqualified())
                {
                    !self.classes[bcid.0 as usize].is_union
                        && !self.classes[dcid.0 as usize].is_union
                        && self.type_is_standard_layout(&args[1])
                        && self.cumulative_base_offset(*dcid, *bcid) == Some(0)
                } else {
                    false
                }
            }
            TypeTraitKind::IsInvocable => {
                if args.is_empty() {
                    return Err("`__is_invocable` requires at least 1 type argument".to_string());
                }
                self.eval_invocable(&args[0], &args[1..]).0
            }
            TypeTraitKind::IsNothrowInvocable => {
                if args.is_empty() {
                    return Err(
                        "`__is_nothrow_invocable` requires at least 1 type argument".to_string()
                    );
                }
                let (ok, nt) = self.eval_invocable(&args[0], &args[1..]);
                ok && nt
            }
        })
    }

    pub(super) fn type_is_integral(ty: &CxxType) -> bool {
        !ty.is_ref()
            && matches!(
                ty.unqualified(),
                CxxType::Builtin(
                    BuiltinType::Bool
                        | BuiltinType::Char
                        | BuiltinType::SChar
                        | BuiltinType::UChar
                        | BuiltinType::Short
                        | BuiltinType::UShort
                        | BuiltinType::Int
                        | BuiltinType::UInt
                        | BuiltinType::Long
                        | BuiltinType::ULong
                        | BuiltinType::LongLong
                        | BuiltinType::ULongLong
                        | BuiltinType::Int128
                        | BuiltinType::UInt128
                        | BuiltinType::WChar
                        | BuiltinType::Char16
                        | BuiltinType::Char32
                )
            )
    }

    fn type_is_floating_point(ty: &CxxType) -> bool {
        !ty.is_ref()
            && matches!(
                ty.unqualified(),
                CxxType::Builtin(BuiltinType::Float | BuiltinType::Double | BuiltinType::LongDouble)
            )
    }

    fn type_is_fundamental(ty: &CxxType) -> bool {
        Self::type_is_integral(ty)
            || Self::type_is_floating_point(ty)
            || (!ty.is_ref()
                && matches!(
                    ty.unqualified(),
                    CxxType::Builtin(BuiltinType::Void | BuiltinType::Nullptr)
                ))
    }

    fn type_is_scalar(ty: &CxxType) -> bool {
        if ty.is_ref() {
            return false;
        }
        Self::type_is_integral(ty)
            || Self::type_is_floating_point(ty)
            || matches!(
                ty.unqualified(),
                CxxType::Enum(_)
                    | CxxType::Ptr(_)
                    | CxxType::MemberPtr { .. }
                    | CxxType::Builtin(BuiltinType::Nullptr)
            )
    }

    fn type_is_signed_arith(&self, ty: &CxxType) -> bool {
        if ty.is_ref() {
            return false;
        }
        match ty.unqualified() {
            CxxType::Builtin(
                BuiltinType::Float
                | BuiltinType::Double
                | BuiltinType::LongDouble
                | BuiltinType::SChar
                | BuiltinType::Short
                | BuiltinType::Int
                | BuiltinType::Long
                | BuiltinType::LongLong
                | BuiltinType::Int128
                | BuiltinType::WChar,
            ) => true,
            CxxType::Builtin(BuiltinType::Char) => !self.is_aarch64,
            _ => false,
        }
    }

    fn eval_destructible(&self, ty: &CxxType) -> (bool, bool) {
        if ty.is_ref() {
            return (true, true);
        }
        if ty.is_void() {
            return (false, false);
        }
        match ty.unqualified() {
            CxxType::Function(_) | CxxType::Array(_, 0) => (false, false),
            CxxType::Builtin(_)
            | CxxType::Ptr(_)
            | CxxType::Enum(_)
            | CxxType::MemberPtr { .. }
            | CxxType::Vector { .. } => (true, true),
            CxxType::Array(elem, _) => self.eval_destructible(elem),
            CxxType::Class(cid) => {
                let cls = &self.classes[cid.0 as usize];
                if cls.has_deleted_dtor {
                    return (false, false);
                }
                if let Some(d_inst) = cls.dtor_inst {
                    let d_ast = &self.func_asts[self.func_instances[d_inst.0 as usize].ast_idx];
                    let explicit_false = matches!(d_ast.noexcept_expr, Some(CxxExpr::BoolLit(false)));
                    return (true, !explicit_false);
                }
                (true, true)
            }
            _ => (false, false),
        }
    }

    fn eval_ref_binds_to_temporary(
        &mut self,
        to: &CxxType,
        from: &CxxType,
        allow_direct_init: bool,
    ) -> bool {
        if !to.is_ref() {
            return false;
        }
        let can_bind = if allow_direct_init {
            self.eval_constructible(to, std::slice::from_ref(from)).0
        } else {
            self.eval_convertible(from, to).0
        };
        if !can_bind {
            return false;
        }
        let to_base = to.decay();
        let from_base = from.decay();
        let same_or_derived = to_base == from_base
            || matches!(
                (&to_base, &from_base),
                (CxxType::Class(bc), CxxType::Class(dc)) if self.is_same_or_base_of(*bc, *dc)
            );
        if !same_or_derived {
            return true;
        }
        // When `from` is a prvalue (`!from.is_ref()`), binding a reference materializes a temporary!
        !from.is_ref()
    }

    fn eval_invocable(&mut self, fn_ty: &CxxType, call_args: &[CxxType]) -> (bool, bool) {
        let mut arg_vals = Vec::with_capacity(call_args.len());
        let mut arg_lvs = Vec::with_capacity(call_args.len());
        for a in call_args {
            arg_lvs.push(a.is_lvalue_ref());
            arg_vals.push(a.non_ref().clone());
        }

        let target = fn_ty.non_ref().unqualified();
        match target {
            CxxType::Function(ft) => self.check_fn_sig_args(ft, &arg_vals, &arg_lvs),
            CxxType::Ptr(inner) if matches!(inner.unqualified(), CxxType::Function(_)) => {
                let CxxType::Function(ft) = inner.unqualified() else {
                    unreachable!()
                };
                self.check_fn_sig_args(ft, &arg_vals, &arg_lvs)
            }
            CxxType::MemberPtr {
                class_ty,
                member_ty,
            } => {
                let Some(obj_arg) = arg_vals.first() else {
                    return (false, false);
                };
                let CxxType::Class(owner_cid) = *class_ty.unqualified() else {
                    return (false, false);
                };
                let obj_cid_opt = match obj_arg.unqualified() {
                    CxxType::Class(cid) => Some(*cid),
                    CxxType::Ptr(p) => match p.unqualified() {
                        CxxType::Class(cid) => Some(*cid),
                        _ => None,
                    },
                    _ => None,
                };
                let Some(obj_cid) = obj_cid_opt else {
                    return (false, false);
                };
                if !self.is_same_or_base_of(owner_cid, obj_cid) {
                    return (false, false);
                }
                if let CxxType::Function(ft) = member_ty.as_ref() {
                    self.check_fn_sig_args(ft, &arg_vals[1..], &arg_lvs[1..])
                } else {
                    let ok = arg_vals.len() == 1;
                    (ok, ok)
                }
            }
            CxxType::Class(cid) => {
                let cid = *cid;
                let op_cands: Vec<usize> = self.classes[cid.0 as usize]
                    .method_ast_ids
                    .iter()
                    .copied()
                    .filter(|&mid| self.func_asts[mid].name == "operator()")
                    .collect();
                if let Some(best) =
                    self.pick_best_candidate_raw(&op_cands, Some(cid), &arg_vals, &arg_lvs)
                {
                    let ast = &self.func_asts[best];
                    if !ast.is_deleted {
                        return (true, ast.is_noexcept);
                    }
                }
                (false, false)
            }
            _ => (false, false),
        }
    }

    fn check_fn_sig_args(
        &self,
        ft: &CxxFnType,
        arg_vals: &[CxxType],
        arg_lvs: &[bool],
    ) -> (bool, bool) {
        if ft.is_variadic {
            if arg_vals.len() < ft.params.len() {
                return (false, false);
            }
        } else if arg_vals.len() != ft.params.len() {
            return (false, false);
        }
        for (i, pty) in ft.params.iter().enumerate() {
            if self
                .conversion_cost(&arg_vals[i], arg_lvs[i], pty)
                .is_none()
            {
                return (false, false);
            }
        }
        (true, ft.is_noexcept)
    }

    fn type_is_abstract(&self, ty: &CxxType) -> bool {
        !ty.is_ref()
            && matches!(
                ty.unqualified(),
                CxxType::Class(cid)
                    if !self.classes[cid.0 as usize].is_union
                        && self.classes[cid.0 as usize].vtable_slots.iter().any(|s| s.is_pure)
            )
    }

    fn type_is_empty(&self, ty: &CxxType) -> bool {
        if ty.is_ref() {
            return false;
        }
        let CxxType::Class(cid) = *ty.unqualified() else {
            return false;
        };
        let cls = &self.classes[cid.0 as usize];
        if cls.is_union || cls.is_polymorphic || !cls.fields.is_empty() {
            return false;
        }
        cls.direct_bases().all(|bc| self.type_is_empty(&CxxType::Class(bc)))
    }

    fn type_has_trivial_destructor(&self, ty: &CxxType) -> bool {
        if ty.is_void() {
            return false;
        }
        if ty.is_ref() {
            return true;
        }
        match ty.unqualified() {
            CxxType::Function(_) | CxxType::Array(_, 0) => false,
            CxxType::Builtin(_)
            | CxxType::Ptr(_)
            | CxxType::Enum(_)
            | CxxType::MemberPtr { .. }
            | CxxType::Vector { .. } => true,
            CxxType::Array(elem, _) => self.type_has_trivial_destructor(elem),
            CxxType::Class(cid) => {
                let cls = &self.classes[cid.0 as usize];
                !cls.has_deleted_dtor && !cls.has_nontrivial_dtor()
            }
            CxxType::Const(i)
            | CxxType::Volatile(i)
            | CxxType::LValueRef(i)
            | CxxType::RValueRef(i) => self.type_has_trivial_destructor(i),
        }
    }

    fn class_has_user_copy_or_move_assign(&mut self, cid: ClassId) -> (bool, bool, bool) {
        // Returns `(has_user_provided_assign, copy_assign_deleted, move_assign_deleted)`.
        let own = CxxType::Class(cid);
        let env = self.classes[cid.0 as usize].subst_env.clone();
        let mut user_provided = false;
        let mut copy_del = false;
        let mut move_del = false;
        for mid in self.classes[cid.0 as usize].method_ast_ids.clone() {
            let ast = self.func_asts[mid].clone();
            if ast.name != "operator=" || !ast.tparams.is_empty() || ast.params.len() != 1 {
                continue;
            }
            if let Ok(pty) = self.resolve_type_expr(&ast.params[0].ty, &ast.ns_path, Some(cid), &env)
            {
                let is_copy_sig = pty.decay() == own && !pty.is_rvalue_ref();
                let is_move_sig = matches!(&pty, CxxType::RValueRef(i) if *i.unqualified() == own);
                if is_copy_sig {
                    if ast.is_deleted {
                        copy_del = true;
                    } else if !ast.is_defaulted {
                        user_provided = true;
                    }
                } else if is_move_sig {
                    if ast.is_deleted {
                        move_del = true;
                    } else if !ast.is_defaulted {
                        user_provided = true;
                    }
                }
            }
        }
        (user_provided, copy_del, move_del)
    }

    fn type_is_trivially_copyable(&mut self, ty: &CxxType) -> bool {
        if ty.is_void() || ty.is_ref() {
            return false;
        }
        match ty.unqualified() {
            CxxType::Builtin(_)
            | CxxType::Ptr(_)
            | CxxType::Enum(_)
            | CxxType::MemberPtr { .. }
            | CxxType::Vector { .. } => true,
            CxxType::Array(elem, len) => *len > 0 && self.type_is_trivially_copyable(elem),
            CxxType::Class(cid) => {
                let cid = *cid;
                if self.classes[cid.0 as usize].is_polymorphic
                    || !self.type_has_trivial_destructor(&CxxType::Class(cid))
                {
                    return false;
                }
                let cinfo = self.class_copy_info(cid);
                if cinfo.nontrivial {
                    return false;
                }
                let (user_assign, copy_assign_del, move_assign_del) =
                    self.class_has_user_copy_or_move_assign(cid);
                if user_assign {
                    return false;
                }
                if cinfo.copy_deleted && cinfo.move_deleted && copy_assign_del && move_assign_del {
                    return false;
                }
                let bases: Vec<_> = self.classes[cid.0 as usize].direct_bases().collect();
                if bases.into_iter().any(|b| !self.type_is_trivially_copyable(&CxxType::Class(b))) {
                    return false;
                }
                for (_, fty, _) in self.classes[cid.0 as usize].fields.clone() {
                    if fty.is_ref() || !self.type_is_trivially_copyable(&fty) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }

    pub(super) fn type_is_trivially_default_constructible(&mut self, ty: &CxxType) -> bool {
        if ty.is_void() || ty.is_ref() {
            return false;
        }
        match ty.unqualified() {
            CxxType::Builtin(_)
            | CxxType::Ptr(_)
            | CxxType::Enum(_)
            | CxxType::MemberPtr { .. }
            | CxxType::Vector { .. } => true,
            CxxType::Array(elem, len) => {
                *len > 0 && self.type_is_trivially_default_constructible(elem)
            }
            CxxType::Class(cid) => {
                let cid = *cid;
                if self.classes[cid.0 as usize].is_polymorphic
                    || self.classes[cid.0 as usize].has_deleted_dtor
                {
                    return false;
                }
                if self.classes[cid.0 as usize]
                    .fields
                    .iter()
                    .any(|(_, fty, def)| fty.is_ref() || def.is_some())
                {
                    return false;
                }
                // Check user-declared constructors: either none at all, or a `T() = default;`!
                let ctors: Vec<CxxFuncAst> = self.classes[cid.0 as usize]
                    .method_ast_ids
                    .iter()
                    .filter_map(|&mid| {
                        let a = &self.func_asts[mid];
                        matches!(a.special, FuncSpecialKind::Constructor { .. }).then(|| a.clone())
                    })
                    .collect();
                if !ctors.is_empty() {
                    let has_defaulted_zero_ctor = ctors.iter().any(|c| {
                        c.tparams.is_empty()
                            && !c.is_deleted
                            && c.is_defaulted
                            && c.params.iter().all(|p| p.default.is_some())
                    });
                    if !has_defaulted_zero_ctor {
                        return false;
                    }
                }
                let bases: Vec<_> = self.classes[cid.0 as usize].direct_bases().collect();
                if bases.into_iter().any(|b| !self.type_is_trivially_default_constructible(&CxxType::Class(b))) {
                    return false;
                }
                for (_, fty, _) in self.classes[cid.0 as usize].fields.clone() {
                    if !self.type_is_trivially_default_constructible(&fty) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }

    fn type_is_trivial(&mut self, ty: &CxxType) -> bool {
        self.type_is_trivially_copyable(ty) && self.type_is_trivially_default_constructible(ty)
    }

    fn type_is_standard_layout(&self, ty: &CxxType) -> bool {
        if ty.is_void() || ty.is_ref() {
            return false;
        }
        match ty.unqualified() {
            CxxType::Builtin(_)
            | CxxType::Ptr(_)
            | CxxType::Enum(_)
            | CxxType::MemberPtr { .. }
            | CxxType::Vector { .. } => true,
            CxxType::Array(elem, _) => self.type_is_standard_layout(elem),
            CxxType::Class(cid) => {
                let cls = &self.classes[cid.0 as usize];
                if cls.is_polymorphic {
                    return false;
                }
                // [class.prop] All data members must originate in a single
                // class, and there may be at most one base of a given type.
                let mut seen = Vec::new();
                let mut has_data = !cls.fields.is_empty();
                for base in cls.direct_bases() {
                    if !self.type_is_standard_layout(&CxxType::Class(base)) {
                        return false;
                    }
                    for ancestor in self.class_lookup_order(base) {
                        if seen.contains(&ancestor) {
                            return false;
                        }
                        seen.push(ancestor);
                        if !self.classes[ancestor.0 as usize].fields.is_empty() {
                            if has_data { return false; }
                            has_data = true;
                        }
                    }
                }
                if let Some((_, ty, _)) = cls.fields.first()
                    && let CxxType::Class(first) = ty.unqualified()
                    && seen.contains(first)
                {
                    return false;
                }
                cls.fields
                    .iter()
                    .all(|(_, fty, _)| !fty.is_ref() && self.type_is_standard_layout(fty))
            }
            _ => false,
        }
    }

    fn type_has_unique_obj_reps(&mut self, ty: &CxxType) -> bool {
        if ty.is_void() || ty.is_ref() || !self.type_is_trivially_copyable(ty) {
            return false;
        }
        match ty.unqualified() {
            CxxType::Builtin(b) => !matches!(
                b,
                BuiltinType::Void
                    | BuiltinType::Float
                    | BuiltinType::Double
                    | BuiltinType::LongDouble
                    | BuiltinType::Nullptr
            ),
            CxxType::Ptr(_) | CxxType::Enum(_) | CxxType::MemberPtr { .. } => true,
            CxxType::Vector { elem, .. } => !matches!(
                elem,
                BuiltinType::Float | BuiltinType::Double | BuiltinType::LongDouble
            ),
            CxxType::Array(elem, len) => *len > 0 && self.type_has_unique_obj_reps(elem),
            CxxType::Class(cid) => {
                let cid = *cid;
                if self.classes[cid.0 as usize].is_union || self.type_is_empty(&CxxType::Class(cid))
                {
                    return false;
                }
                let mut leaf_bits = 0u64;
                for c in self.class_lookup_order(cid) {
                    let sid = self.classes[c.0 as usize].struct_id;
                    let f_indices = self.classes[c.0 as usize].field_hir_indices.clone();
                    for (idx, (_, fty, _)) in self.classes[c.0 as usize].fields.clone().into_iter().enumerate() {
                        if !self.type_has_unique_obj_reps(&fty) {
                            return false;
                        }
                        let f_hidx = f_indices.get(idx).copied().unwrap_or(idx as u16);
                        if (f_hidx & crate::hir::BITFIELD_MEMBER_FLAG) != 0 {
                            let bidx = (f_hidx & !crate::hir::BITFIELD_MEMBER_FLAG) as usize;
                            leaf_bits += u64::from(self.types.structs[sid.0 as usize].bitfields[bidx].bit_width);
                        } else {
                            let fh = fty.to_hir_type(&mut self.types, &self.classes, &self.enums);
                            leaf_bits += u64::from(self.types.size_of(fh)) * 8;
                        }
                    }
                }
                let total_sz = self.types.size_of(self.classes[cid.0 as usize].hir_ty);
                leaf_bits > 0 && leaf_bits == u64::from(total_sz) * 8
            }
            _ => false,
        }
    }

    /// Evaluate `(is_constructible, is_trivially_constructible, is_nothrow_constructible)`.
    fn eval_constructible(&mut self, target: &CxxType, args: &[CxxType]) -> (bool, bool, bool) {
        if target.is_void() || self.type_is_abstract(target) {
            return (false, false, false);
        }

        // Reference initialization `T&` / `T&&` requires exactly 1 argument!
        if target.is_ref() {
            if args.len() != 1 {
                return (false, false, false);
            }
            let arg_is_lval = args[0].is_lvalue_ref();
            let arg_val_ty = args[0].non_ref().clone();
            let ok = self
                .conversion_cost(&arg_val_ty, arg_is_lval, target)
                .is_some();
            return (ok, ok, ok);
        }

        match target.unqualified().clone() {
            CxxType::Array(elem, len) => {
                if !args.is_empty() || len == 0 {
                    return (false, false, false);
                }
                self.eval_constructible(&elem, &[])
            }
            CxxType::Builtin(_)
            | CxxType::Ptr(_)
            | CxxType::Enum(_)
            | CxxType::MemberPtr { .. }
            | CxxType::Vector { .. } => {
                if args.is_empty() {
                    return (true, true, true);
                }
                if args.len() == 1 {
                    let arg_is_lval = args[0].is_lvalue_ref();
                    let arg_val_ty = args[0].non_ref().clone();
                    let target_unqual = target.unqualified().clone();
                    // Allow explicit scalar/enum casts in direct-init `T(arg)` as well as implicit conversions:
                    let ok = self
                        .conversion_cost(&arg_val_ty, arg_is_lval, &target_unqual)
                        .is_some()
                        || (matches!(target_unqual, CxxType::Enum(_))
                            && is_numeric_or_unscoped_enum(&arg_val_ty, &self.enums))
                        || (matches!(arg_val_ty.unqualified(), CxxType::Enum(_))
                            && is_numeric_or_unscoped_enum(&target_unqual, &self.enums));
                    return (ok, ok, ok);
                }
                (false, false, false)
            }
            CxxType::Class(cid) => {
                if self.classes[cid.0 as usize].has_deleted_dtor {
                    return (false, false, false);
                }
                let mut arg_val_tys = Vec::with_capacity(args.len());
                let mut arg_lvals = Vec::with_capacity(args.len());
                for a in args {
                    arg_lvals.push(a.is_lvalue_ref());
                    arg_val_tys.push(a.non_ref().clone());
                }

                // 0-argument default construction
                if args.is_empty() {
                    if !self.class_has_user_ctors(cid) {
                        // Implicit default constructor: valid iff no reference fields lack defaults,
                        // base is default-constructible, and all fields are default-constructible.
                        if let Some(bcid) = self.classes[cid.0 as usize].base_class
                            && !self.eval_constructible(&CxxType::Class(bcid), &[]).0
                        {
                            return (false, false, false);
                        }
                        let mut all_nothrow = true;
                        for (_, fty, def_e) in self.classes[cid.0 as usize].fields.clone() {
                            if def_e.is_some() {
                                continue;
                            }
                            if fty.is_ref() {
                                return (false, false, false);
                            }
                            let (f_ok, _, f_nt) = self.eval_constructible(&fty, &[]);
                            if !f_ok {
                                return (false, false, false);
                            }
                            all_nothrow &= f_nt;
                        }
                        let triv =
                            self.type_is_trivially_default_constructible(&CxxType::Class(cid));
                        return (true, triv, all_nothrow);
                    }
                    if let Some(best_mid) =
                        self.find_best_method_ast_including_deleted(cid, true, &[], &[])
                    {
                        let ast = &self.func_asts[best_mid];
                        if ast.is_deleted {
                            return (false, false, false);
                        }
                        let is_def = ast.is_defaulted;
                        let is_nt = ast.is_noexcept;
                        let triv = is_def
                            && self.type_is_trivially_default_constructible(&CxxType::Class(cid));
                        let nothrow = is_nt || is_def;
                        return (true, triv, nothrow);
                    }
                    return (false, false, false);
                }

                // 1-argument same-or-derived-class copy / move construction
                if args.len() == 1
                    && let CxxType::Class(src_cid) = *arg_val_tys[0].unqualified()
                    && self.is_same_or_base_of(cid, src_cid)
                {
                    if let Some(best_mid) = self.find_best_method_ast_including_deleted(
                        cid,
                        true,
                        &arg_val_tys,
                        &arg_lvals,
                    ) {
                        let ast = &self.func_asts[best_mid];
                        if ast.is_deleted {
                            return (false, false, false);
                        }
                        let is_def = ast.is_defaulted;
                        let is_nt = ast.is_noexcept;
                        let triv =
                            is_def && self.type_is_trivially_copyable(&CxxType::Class(cid));
                        let nothrow = is_nt || is_def;
                        return (true, triv, nothrow);
                    }
                    // Implicit copy/move constructor!
                    let cinfo = self.class_copy_info(cid);
                    let src_is_const = arg_val_tys[0].is_const_qualified();
                    let needs_copy = arg_lvals[0] || src_is_const;
                    if needs_copy && cinfo.copy_deleted {
                        return (false, false, false);
                    }
                    if !needs_copy && cinfo.move_deleted && cinfo.copy_deleted {
                        return (false, false, false);
                    }
                    let triv = !cinfo.nontrivial
                        && !self.classes[cid.0 as usize].is_polymorphic
                        && self.type_has_trivial_destructor(&CxxType::Class(cid));
                    return (true, triv, true);
                }

                // General user-declared constructor overload match
                if let Some(best_mid) = self.find_best_method_ast_including_deleted(
                    cid,
                    true,
                    &arg_val_tys,
                    &arg_lvals,
                ) {
                    let ast = &self.func_asts[best_mid];
                    if ast.is_deleted {
                        return (false, false, false);
                    }
                    return (true, false, ast.is_noexcept);
                }
                (false, false, false)
            }
            _ => (false, false, false),
        }
    }

    /// Evaluate `(is_assignable, is_trivially_assignable, is_nothrow_assignable)` for `declval<Lhs>() = declval<Rhs>()`.
    fn eval_assignable(&mut self, lhs: &CxxType, rhs: &CxxType) -> (bool, bool, bool) {
        if lhs.is_void() || rhs.is_void() {
            return (false, false, false);
        }
        let lhs_is_lval = lhs.is_lvalue_ref();
        let lhs_nonref = lhs.non_ref();
        let lhs_is_const = lhs_nonref.is_const_qualified();
        if matches!(lhs_nonref.unqualified(), CxxType::Array(_, _)) {
            return (false, false, false);
        }

        let rhs_is_lval = rhs.is_lvalue_ref();
        let rhs_val_ty = rhs.non_ref().clone();

        if let CxxType::Class(cid) = *lhs_nonref.unqualified() {
            // Check explicit `operator=` declarations first!
            let assign_cands: Vec<usize> = self.classes[cid.0 as usize]
                .method_ast_ids
                .iter()
                .copied()
                .filter(|&mid| {
                    let m = &self.func_asts[mid];
                    m.name == "operator=" && (!lhs_is_const || m.is_const_method)
                })
                .collect();
            let has_any_explicit_assign = self.classes[cid.0 as usize]
                .method_ast_ids
                .iter()
                .any(|&mid| self.func_asts[mid].name == "operator=");

            if !assign_cands.is_empty()
                && let Some(best_mid) = self.pick_best_candidate_raw(
                    &assign_cands,
                    Some(cid),
                    std::slice::from_ref(&rhs_val_ty),
                    &[rhs_is_lval],
                )
            {
                let ast = &self.func_asts[best_mid];
                if ast.is_deleted {
                    return (false, false, false);
                }
                let is_def = ast.is_defaulted;
                let is_nt = ast.is_noexcept;
                let triv = is_def && self.type_is_trivially_copyable(&CxxType::Class(cid));
                let nothrow = is_nt || is_def;
                return (true, triv, nothrow);
            }
            if has_any_explicit_assign && lhs_is_const {
                return (false, false, false);
            }

            // Implicit copy/move assignment operator:
            if lhs_is_const {
                return (false, false, false);
            }
            let has_const_or_ref_field = self.classes[cid.0 as usize]
                .fields
                .iter()
                .any(|(_, fty, _)| fty.is_ref() || fty.is_const_qualified());
            if has_const_or_ref_field {
                return (false, false, false);
            }
            let CxxType::Class(rhs_cid) = *rhs_val_ty.unqualified() else {
                return (false, false, false);
            };
            if !self.is_same_or_base_of(cid, rhs_cid) {
                return (false, false, false);
            }
            let cinfo = self.class_copy_info(cid);
            let (_, copy_assign_del, move_assign_del) = self.class_has_user_copy_or_move_assign(cid);
            let needs_copy = rhs_is_lval || rhs_val_ty.is_const_qualified();
            if needs_copy
                && (copy_assign_del || cinfo.move_ctor.is_some() || cinfo.move_deleted)
            {
                return (false, false, false);
            }
            if !needs_copy && move_assign_del && copy_assign_del {
                return (false, false, false);
            }
            let triv = !self.classes[cid.0 as usize].is_polymorphic
                && !cinfo.nontrivial
                && self.type_is_trivially_copyable(&CxxType::Class(cid));
            return (true, triv, true);
        }

        // Builtin / pointer / enum assignment: left-hand side MUST be a modifiable lvalue (`T&`, non-const)!
        if !lhs_is_lval || lhs_is_const {
            return (false, false, false);
        }
        let target_scalar = lhs_nonref.unqualified().clone();
        let ok = self
            .conversion_cost(&rhs_val_ty, rhs_is_lval, &target_scalar)
            .is_some();
        (ok, ok, ok)
    }

    fn eval_convertible(&mut self, from: &CxxType, to: &CxxType) -> (bool, bool) {
        if from.is_void() && to.is_void() {
            return (true, true);
        }
        if from.is_void()
            || to.is_void()
            || matches!(to.unqualified(), CxxType::Array(_, _))
            || self.type_is_abstract(to)
        {
            return (false, false);
        }
        let from_is_lval = from.is_lvalue_ref();
        let from_val = from.non_ref().clone();
        if self.conversion_cost(&from_val, from_is_lval, to).is_some() {
            return (true, true);
        }
        let (ok, _, nt) = self.eval_constructible(to, std::slice::from_ref(from));
        (ok, ok && nt)
    }

    fn find_best_method_ast_including_deleted(
        &mut self,
        cid: ClassId,
        constructors_only: bool,
        arg_tys: &[CxxType],
        arg_lvals: &[bool],
    ) -> Option<usize> {
        let cands: Vec<usize> = self.classes[cid.0 as usize]
            .method_ast_ids
            .iter()
            .copied()
            .filter(|&mid| {
                let is_ctor =
                    matches!(self.func_asts[mid].special, FuncSpecialKind::Constructor { .. });
                is_ctor == constructors_only
            })
            .collect();
        self.pick_best_candidate_raw(&cands, Some(cid), arg_tys, arg_lvals)
    }

    fn pick_best_candidate_raw(
        &mut self,
        candidates: &[usize],
        enclosing_class: Option<ClassId>,
        arg_tys: &[CxxType],
        arg_is_lval: &[bool],
    ) -> Option<usize> {
        self.probe_only(|this| {
            this.trait_candidate(candidates, enclosing_class, arg_tys, arg_is_lval)
        })
    }

    fn trait_candidate(
        &mut self,
        candidates: &[usize],
        enclosing_class: Option<ClassId>,
        arg_tys: &[CxxType],
        arg_is_lval: &[bool],
    ) -> Option<usize> {
        let empty_env = TemplateSubstEnv::default();
        let mut best: Option<((u32, u8), usize)> = None;
        for &ast_idx in candidates {
            let ast = self.func_asts[ast_idx].clone();
            let concrete_targs = if !ast.tparams.is_empty() {
                let Some(d) = self.try_deduce_func_template_args(
                    &ast,
                    enclosing_class,
                    None,
                    arg_tys,
                    arg_is_lval,
                    &ast.ns_path,
                    enclosing_class,
                    &empty_env,
                ) else {
                    continue;
                };
                d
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
            let mut min_required = 0usize;
            let mut ok = true;
            for p in &ast.params {
                if p.is_pack {
                    let Ok(arity) = self.determine_param_pack_arity(&p.ty, &env) else {
                        ok = false;
                        break;
                    };
                    for k in 0..arity {
                        let sub = self.subst_type_pack_elem(&p.ty, k, &env);
                        let Ok(t) =
                            self.resolve_type_expr(&sub, &ast.ns_path, enclosing_class, &env)
                        else {
                            ok = false;
                            break;
                        };
                        exp_param_tys.push(t);
                        min_required += 1;
                    }
                } else {
                    let Ok(t) =
                        self.resolve_type_expr(&p.ty, &ast.ns_path, enclosing_class, &env)
                    else {
                        ok = false;
                        break;
                    };
                    if p.default.is_none() {
                        min_required += 1;
                    }
                    exp_param_tys.push(t);
                }
            }
            if !ok || arg_tys.len() < min_required || arg_tys.len() > exp_param_tys.len() {
                continue;
            }
            let mut total_cost = 0u32;
            let mut viable = true;
            for (i, aty) in arg_tys.iter().enumerate() {
                let is_lv = arg_is_lval.get(i).copied().unwrap_or(false);
                if let Some(c) = self.conversion_cost(aty, is_lv, &exp_param_tys[i]) {
                    total_cost += c;
                } else {
                    viable = false;
                    break;
                }
            }
            if !viable {
                continue;
            }
            let key = (total_cost, u8::from(!ast.tparams.is_empty()));
            if best.as_ref().is_none_or(|(bk, _)| key < *bk) {
                best = Some((key, ast_idx));
            }
        }
        best.map(|(_, idx)| idx)
    }
}

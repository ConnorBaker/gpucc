//! GCC `libstdc++` `<type_traits>` & `<utility>` Compiler Type-Trait Intrinsics.

use crate::algebra::ComputeBackend;
use crate::itanium_mangle::BuiltinType;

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
        })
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
        cls.base_class
            .is_none_or(|bc| self.type_is_empty(&CxxType::Class(bc)))
    }

    fn type_has_trivial_destructor(&self, ty: &CxxType) -> bool {
        if ty.is_void() {
            return false;
        }
        if ty.is_ref() {
            return true;
        }
        match ty.unqualified() {
            CxxType::Builtin(_) | CxxType::Ptr(_) | CxxType::Enum(_) => true,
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
            CxxType::Builtin(_) | CxxType::Ptr(_) | CxxType::Enum(_) => true,
            CxxType::Array(elem, _) => self.type_is_trivially_copyable(elem),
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
                if let Some(bcid) = self.classes[cid.0 as usize].base_class
                    && !self.type_is_trivially_copyable(&CxxType::Class(bcid))
                {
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

    fn type_is_trivially_default_constructible(&mut self, ty: &CxxType) -> bool {
        if ty.is_void() || ty.is_ref() {
            return false;
        }
        match ty.unqualified() {
            CxxType::Builtin(_) | CxxType::Ptr(_) | CxxType::Enum(_) => true,
            CxxType::Array(elem, _) => self.type_is_trivially_default_constructible(elem),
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
                if let Some(bcid) = self.classes[cid.0 as usize].base_class
                    && !self.type_is_trivially_default_constructible(&CxxType::Class(bcid))
                {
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

    fn count_classes_with_own_fields_in_hierarchy(&self, cid: ClassId) -> usize {
        let mut count = 0usize;
        let mut cur = Some(cid);
        while let Some(c) = cur {
            if !self.classes[c.0 as usize].fields.is_empty() {
                count += 1;
            }
            cur = self.classes[c.0 as usize].base_class;
        }
        count
    }

    fn type_is_standard_layout(&self, ty: &CxxType) -> bool {
        if ty.is_void() || ty.is_ref() {
            return false;
        }
        match ty.unqualified() {
            CxxType::Builtin(_) | CxxType::Ptr(_) | CxxType::Enum(_) => true,
            CxxType::Array(elem, _) => self.type_is_standard_layout(elem),
            CxxType::Class(cid) => {
                let cls = &self.classes[cid.0 as usize];
                if cls.is_polymorphic {
                    return false;
                }
                if self.count_classes_with_own_fields_in_hierarchy(*cid) > 1 {
                    return false;
                }
                if let Some(bcid) = cls.base_class
                    && !self.type_is_standard_layout(&CxxType::Class(bcid))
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
            CxxType::Ptr(_) | CxxType::Enum(_) => true,
            CxxType::Array(elem, len) => *len > 0 && self.type_has_unique_obj_reps(elem),
            CxxType::Class(cid) => {
                let cid = *cid;
                if self.classes[cid.0 as usize].is_union || self.type_is_empty(&CxxType::Class(cid))
                {
                    return false;
                }
                let mut leaf_bytes = 0u32;
                let mut cur = Some(cid);
                while let Some(c) = cur {
                    for (_, fty, _) in self.classes[c.0 as usize].fields.clone() {
                        if !self.type_has_unique_obj_reps(&fty) {
                            return false;
                        }
                        let fh = fty.to_hir_type(&mut self.types, &self.classes, &self.enums);
                        leaf_bytes += self.types.size_of(fh);
                    }
                    cur = self.classes[c.0 as usize].base_class;
                }
                let total_sz = self.types.size_of(self.classes[cid.0 as usize].hir_ty);
                leaf_bytes > 0 && leaf_bytes == total_sz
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
            CxxType::Builtin(_) | CxxType::Ptr(_) | CxxType::Enum(_) => {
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

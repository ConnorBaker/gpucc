//! Class Template Monomorphizer, Inheritance/Vtable Layout, `[temp.class.order]` & `constexpr` Bridge.

use std::collections::HashMap;

use crate::algebra::ComputeBackend;
use crate::constexpr_eval::{ConstIntKind, ConstVal};
use crate::hir::{
    DataReloc, GlobalSectionKind, HirGlobalVar, HirType, HirTypeTable, StructId, SymLinkage,
};
use crate::itanium_mangle::{mangle_type_str, AbiLinkage, BuiltinType};

use super::ast::*;
use super::cursor::join_ns_name;
use super::parser_type::fallback_std_alias_builtin;
use super::types::*;

impl<B: ComputeBackend + Clone> CxxCompiler<B> {
    /// Instantiate an unscoped or `enum class` enumeration at namespace or class scope.
    pub(super) fn instantiate_enum(
        &mut self,
        enum_ast: &CxxEnumAst,
        enclosing_class: Option<ClassId>,
        subst_env: &TemplateSubstEnv,
    ) -> Result<EnumId, String> {
        let canonical_key = if let Some(cid) = enclosing_class {
            format!("{}::{}", self.classes[cid.0 as usize].canonical_key, enum_ast.name)
        } else {
            join_ns_name(&enum_ast.ns_path, &enum_ast.name)
        };
        if let Some(&existing) = self.enum_by_fq.get(&canonical_key) {
            return Ok(existing);
        }

        let underlying_ty = if let Some(ref ute) = enum_ast.underlying_ty {
            let resolved =
                self.resolve_type_expr(ute, &enum_ast.ns_path, enclosing_class, subst_env)?;
            match *resolved.unqualified() {
                CxxType::Builtin(b) => b,
                _ => return Err("enumeration underlying type must be an integral builtin type".to_string()),
            }
        } else {
            BuiltinType::Int
        };
        let ck = CxxType::Builtin(underlying_ty)
            .const_int_kind()
            .unwrap_or(ConstIntKind::I32);

        let eid = EnumId(self.enums.len() as u32);
        self.enums.push(ConcreteEnum {
            ns_path: enum_ast.ns_path.clone(),
            enclosing_class,
            name: enum_ast.name.clone(),
            canonical_key: canonical_key.clone(),
            is_scoped: enum_ast.is_scoped,
            underlying_ty,
            enumerators: HashMap::new(),
        });
        self.enum_by_fq.insert(canonical_key.clone(), eid);

        let mut locals = subst_env.to_constexpr_locals();
        let mut next_val: i128 = 0;
        let mut enumerators = HashMap::with_capacity(enum_ast.enumerators.len());

        for (ename, opt_expr) in &enum_ast.enumerators {
            let raw_val = if let Some(init_e) = opt_expr {
                self.eval_cxx_constexpr(
                    init_e,
                    &enum_ast.ns_path,
                    enclosing_class,
                    subst_env,
                    &locals,
                )?
                .as_i128()?
            } else {
                next_val
            };
            let cv = ConstVal::typed_int(raw_val, ck);
            next_val = cv.as_i128()? + 1;
            locals.insert(ename.clone(), cv.clone());
            enumerators.insert(ename.clone(), cv.clone());

            // Register `Enum::Enumerator` for both `enum` and `enum class`.
            self.const_env
                .insert_const(format!("{canonical_key}::{ename}"), cv.clone());

            // For unscoped `enum`, also inject `Enumerator` into enclosing class or namespace!
            if !enum_ast.is_scoped {
                if let Some(cid) = enclosing_class {
                    let cls_key = self.classes[cid.0 as usize].canonical_key.clone();
                    self.const_env
                        .insert_const(format!("{cls_key}::{ename}"), cv.clone());
                    self.classes[cid.0 as usize]
                        .static_consts
                        .insert(ename.clone(), (CxxType::Enum(eid), cv));
                } else {
                    self.const_env
                        .insert_const(join_ns_name(&enum_ast.ns_path, ename), cv);
                }
            }
        }

        self.enums[eid.0 as usize].enumerators = enumerators;
        Ok(eid)
    }

    pub(super) fn class_has_nonempty_storage(&self, cid: ClassId) -> bool {
        let cls = &self.classes[cid.0 as usize];
        if cls.is_polymorphic || !cls.fields.is_empty() {
            return true;
        }
        cls.base_class
            .is_some_and(|bc| self.class_has_nonempty_storage(bc))
    }

    /// Itanium C++ ABI §2.2 / §2.4 "POD for the purpose of layout":
    /// Only C++98 POD base classes keep `nvsize == sizeof` (protecting tail padding);
    /// non-POD base classes (e.g. polymorphic classes, classes with base classes, user ctors/dtors,
    /// reference fields, or non-POD fields) have `nvsize == dsize`, allowing `Derived`'s first own
    /// fields to pack directly into `Base`'s tail padding identically to `g++ -O2`!
    pub(super) fn class_is_pod_for_itanium_layout(&self, cid: ClassId) -> bool {
        let cls = &self.classes[cid.0 as usize];
        if cls.is_polymorphic
            || cls.base_class.is_some()
            || self.class_has_user_ctors(cid)
            || cls.has_user_dtor
            || cls.has_nontrivial_dtor()
        {
            return false;
        }
        if cls
            .method_ast_ids
            .iter()
            .any(|&mid| self.func_asts[mid].name == "operator=" && !self.func_asts[mid].is_defaulted)
        {
            return false;
        }
        for (_, fty, def_init) in &cls.fields {
            if fty.is_ref() || def_init.is_some() {
                return false;
            }
            let mut cur = fty.unqualified();
            while let CxxType::Array(inner, _) = cur {
                cur = inner.unqualified();
            }
            if let CxxType::Class(fcid) = *cur
                && !self.class_is_pod_for_itanium_layout(fcid)
            {
                return false;
            }
        }
        true
    }

    pub(super) fn find_field_in_hierarchy(
        &self,
        cid: ClassId,
        field_name: &str,
    ) -> Option<(ClassId, u16, CxxType)> {
        let mut cur = Some(cid);
        while let Some(c) = cur {
            let cls = &self.classes[c.0 as usize];
            if let Some((fidx, (_, fty, _))) = cls
                .fields
                .iter()
                .enumerate()
                .find(|(_, (fnm, _, _))| fnm == field_name)
            {
                return Some((c, cls.first_own_hir_field_idx + (fidx as u16), fty.clone()));
            }
            cur = cls.base_class;
        }
        None
    }

    pub(super) fn find_static_const_in_hierarchy(
        &self,
        cid: ClassId,
        member_name: &str,
    ) -> Option<(CxxType, ConstVal)> {
        let mut cur = Some(cid);
        while let Some(c) = cur {
            let cls = &self.classes[c.0 as usize];
            if let Some(pair) = cls.static_consts.get(member_name) {
                return Some(pair.clone());
            }
            cur = cls.base_class;
        }
        None
    }

    /// Instantiate or retrieve a concrete class or class template specialization (selecting
    /// explicit full specialization -> most-specific partial specialization -> primary template!).
    pub(super) fn instantiate_or_get_class(
        &mut self,
        fq_name: &str,
        raw_targs: Option<&[CxxTemplateArgExpr]>,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<ClassId, String> {
        self.enter_instantiation(fq_name)?;
        let res = self.instantiate_or_get_class_inner(
            fq_name,
            raw_targs,
            caller_ns,
            caller_class,
            caller_env,
        );
        self.inst_nest_depth -= 1;
        res
    }

    pub(super) fn instantiate_or_get_class_inner(
        &mut self,
        fq_name: &str,
        raw_targs: Option<&[CxxTemplateArgExpr]>,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<ClassId, String> {
        let group_indices = self
            .class_groups
            .get(fq_name)
            .cloned()
            .ok_or_else(|| format!("unknown struct/class `{fq_name}`"))?;

        // Find primary template (if any) to determine primary parameter kinds & defaults!
        let primary_idx = group_indices
            .iter()
            .copied()
            .find(|&idx| {
                self.class_asts[idx].spec_pattern.is_none() && self.class_asts[idx].has_body
            })
            .or_else(|| {
                group_indices
                    .iter()
                    .copied()
                    .find(|&idx| self.class_asts[idx].spec_pattern.is_none())
            });

        let concrete_targs: Option<Vec<ConcreteTemplateArg>> = if let Some(raw) = raw_targs {
            let primary_params = primary_idx.map(|pidx| self.class_asts[pidx].tparams.clone());
            let mut args = self.resolve_concrete_template_args(
                raw,
                primary_params.as_deref(),
                caller_ns,
                caller_class,
                caller_env,
            )?;
            // Fill default template arguments from primary template if omitted!
            if let Some(pidx) = primary_idx {
                let p_ast = self.class_asts[pidx].clone();
                if args.len() < p_ast.tparams.len() {
                    let mut tmp_env = TemplateSubstEnv::default();
                    for (tp, arg) in p_ast.tparams.iter().zip(args.iter()) {
                        Self::bind_single_tparam(&mut tmp_env, tp, arg);
                    }
                    for tp in &p_ast.tparams[args.len()..] {
                        match tp {
                            CxxTemplateParam::Type {
                                default: Some(def_ty),
                                ..
                            } => {
                                let t = self.resolve_type_expr(
                                    def_ty,
                                    &p_ast.ns_path,
                                    None,
                                    &tmp_env,
                                )?;
                                let ca = ConcreteTemplateArg::Type(t);
                                Self::bind_single_tparam(&mut tmp_env, tp, &ca);
                                args.push(ca);
                            }
                            CxxTemplateParam::NonType {
                                ty: p_ty_e,
                                default: Some(def_e),
                                ..
                            } => {
                                let p_ty = self
                                    .resolve_type_expr(p_ty_e, &p_ast.ns_path, None, &tmp_env)
                                    .unwrap_or(CxxType::i32_ty());
                                let bty = match *p_ty.unqualified() {
                                    CxxType::Builtin(b) => b,
                                    CxxType::Enum(eid) => self.enums[eid.0 as usize].underlying_ty,
                                    _ => BuiltinType::Int,
                                };
                                let locals = tmp_env.to_constexpr_locals();
                                let v = self
                                    .eval_cxx_constexpr(
                                        def_e,
                                        &p_ast.ns_path,
                                        None,
                                        &tmp_env,
                                        &locals,
                                    )?
                                    .as_i128()?;
                                let ca = ConcreteTemplateArg::Int { ty: bty, val: v };
                                Self::bind_single_tparam(&mut tmp_env, tp, &ca);
                                args.push(ca);
                            }
                            CxxTemplateParam::Type { is_pack: true, .. }
                            | CxxTemplateParam::NonType { is_pack: true, .. } => break,
                            _ => {
                                return Err(format!(
                                    "missing template argument for parameter `{}` of `{fq_name}`",
                                    tp.name()
                                ));
                            }
                        }
                    }
                }
            }
            Some(args)
        } else {
            if let Some(pidx) = primary_idx
                && !self.class_asts[pidx].tparams.is_empty()
            {
                return Err(format!(
                    "class template `{fq_name}` requires template argument list `<...>`"
                ));
            }
            None
        };

        let cache_key = (fq_name.to_string(), concrete_targs.clone());
        if let Some(&cid) = self.class_cache.get(&cache_key) {
            return Ok(cid);
        }

        let canonical_key = if let Some(ref c_args) = concrete_targs {
            let arg_strs: Vec<String> = c_args
                .iter()
                .map(|a| a.display_key(&self.classes, &self.enums))
                .collect();
            format!("{fq_name}<{}>", arg_strs.join(", "))
        } else {
            fq_name.to_string()
        };

        // Select the class AST definition to instantiate:
        // 1. Explicit full specialization (`spec_pattern.is_some() && tparams.is_empty()`)
        // 2. The unique most-specialized matching partial specialization (`[temp.class.order]`)
        // 3. Primary definition (`spec_pattern.is_none() && has_body`)
        let mut chosen: Option<(usize, TemplateSubstEnv)> = None;

        if let Some(ref c_args) = concrete_targs {
            let mut partial_matches: Vec<(usize, TemplateSubstEnv)> = Vec::new();
            for &g_idx in &group_indices {
                let cand_ast = self.class_asts[g_idx].clone();
                if !cand_ast.has_body {
                    continue;
                }
                if let Some(ref pat) = cand_ast.spec_pattern {
                    if cand_ast.tparams.is_empty() {
                        let empty_env = TemplateSubstEnv::default();
                        if let Ok(spec_args) = self.resolve_concrete_template_args(
                            pat,
                            None,
                            &cand_ast.ns_path,
                            None,
                            &empty_env,
                        ) && &spec_args == c_args
                        {
                            chosen = Some((g_idx, empty_env));
                            break;
                        }
                    } else if let Some(unified_env) = self.unify_partial_specialization(
                        &cand_ast.ns_path,
                        &cand_ast.tparams,
                        pat,
                        c_args,
                    ) {
                        partial_matches.push((g_idx, unified_env));
                    }
                }
            }
            if chosen.is_none() && !partial_matches.is_empty() {
                let winner = self.select_most_specialized_partial(&partial_matches);
                match winner {
                    Some(w) => chosen = Some(partial_matches.swap_remove(w)),
                    None => {
                        let cands: Vec<String> = partial_matches
                            .iter()
                            .map(|(idx, _)| self.describe_partial_spec(*idx))
                            .collect();
                        return Err(format!(
                            "ambiguous partial specializations for `{canonical_key}`: none of {} is more specialized than all the others",
                            cands.join(" / ")
                        ));
                    }
                }
            }
        }

        if chosen.is_none() {
            let pidx = primary_idx.ok_or_else(|| {
                format!("no matching primary definition or specialization for `{fq_name}`")
            })?;
            let p_ast = self.class_asts[pidx].clone();
            let mut env = TemplateSubstEnv::default();
            if let Some(ref c_args) = concrete_targs {
                self.bind_template_params_with_packs(&p_ast.tparams, c_args, &mut env)?;
            }
            chosen = Some((pidx, env));
        }

        let (chosen_idx, subst_env) = chosen.unwrap();
        let cls_ast = self.class_asts[chosen_idx].clone();

        // Resolve single-inheritance base class (if any) before reserving layout!
        if cls_ast.bases.len() > 1 {
            return Err(format!(
                "multiple inheritance on `{canonical_key}` is not supported yet"
            ));
        }
        let base_cid: Option<ClassId> = if let Some(base_te) = cls_ast.bases.first() {
            let bty = self.resolve_type_expr(base_te, &cls_ast.ns_path, None, &subst_env)?;
            let CxxType::Class(bcid) = *bty.unqualified() else {
                return Err(format!(
                    "base specifier on `{canonical_key}` does not name a class type"
                ));
            };
            if self.classes[bcid.0 as usize].is_union {
                return Err("cannot inherit from a `union` type".to_string());
            }
            if self.classes[bcid.0 as usize].is_final {
                return Err(format!(
                    "cannot derive `{canonical_key}` from `final` class `{}`",
                    self.classes[bcid.0 as usize].canonical_key
                ));
            }
            Some(bcid)
        } else {
            None
        };

        let base_is_poly = base_cid.is_some_and(|bc| self.classes[bc.0 as usize].is_polymorphic);
        let base_has_virt_dtor =
            base_cid.is_some_and(|bc| self.classes[bc.0 as usize].has_virtual_dtor);
        let own_declares_virtual = cls_ast
            .methods
            .iter()
            .any(|m| m.is_virtual || m.is_override || m.is_pure_virtual);
        let is_polymorphic = !cls_ast.is_union && (base_is_poly || own_declares_virtual);
        let has_own_vptr_field = !base_is_poly && is_polymorphic;

        // Reserve `ClassId` early (with placeholder `hir_ty`) so self-referential pointers (`Node* next;`) work!
        let cid = ClassId(self.classes.len() as u32);
        self.classes.push(ConcreteClass {
            ns_path: cls_ast.ns_path.clone(),
            name: cls_ast.name.clone(),
            is_union: cls_ast.is_union,
            is_final: cls_ast.is_final,
            base_class: base_cid,
            base_byte_offset: 0,
            base_hir_field_idx: None,
            first_own_hir_field_idx: 0,
            is_polymorphic,
            has_virtual_dtor: base_has_virt_dtor,
            has_user_dtor: false,
            has_deleted_dtor: false,
            vtable_symbol: None,
            vtable_slots: Vec::new(),
            targs: concrete_targs.clone(),
            canonical_key: canonical_key.clone(),
            hir_ty: HirTypeTable::VOID,
            struct_id: StructId(0),
            fields: Vec::new(),
            static_consts: HashMap::new(),
            type_aliases: HashMap::new(),
            alias_templates: cls_ast.alias_templates.clone(),
            member_enums: HashMap::new(),
            dtor_inst: None,
            dtor_mangled_d1: None,
            dtor_mangled_d2: None,
            is_complete: false,
            copy_info: None,
            method_ast_ids: Vec::new(),
            subst_env: subst_env.clone(),
        });
        self.class_cache.insert(cache_key, cid);

        // 1. Instantiate member enums first (member aliases, fields, or constants may reference them!).
        for en_ast in &cls_ast.enums {
            let eid = self.instantiate_enum(en_ast, Some(cid), &subst_env)?;
            self.classes[cid.0 as usize]
                .member_enums
                .insert(en_ast.name.clone(), eid);
        }

        // 2. Resolve member `using` / `typedef` type aliases.
        for (alias_name, alias_expr) in &cls_ast.type_aliases {
            let resolved =
                self.resolve_type_expr(alias_expr, &cls_ast.ns_path, Some(cid), &subst_env)?;
            self.classes[cid.0 as usize]
                .type_aliases
                .insert(alias_name.clone(), resolved);
        }

        // 3. Resolve non-static data fields & compute Pass 4 `AffineAlign` struct/union layout
        //    with Itanium C++ ABI primary `__vptr` at offset 0 and Empty Base Optimization (EBO)!
        let mut hir_fields: Vec<(String, crate::hir::TypeId)> = Vec::new();
        if has_own_vptr_field {
            let void_ptr = self.types.intern_ptr(HirTypeTable::I8);
            let vptr_ty = self.types.intern_ptr(void_ptr);
            hir_fields.push(("__vptr".to_string(), vptr_ty));
        }

        let mut base_hir_field_idx: Option<u16> = None;
        if let Some(bcid) = base_cid
            && self.class_has_nonempty_storage(bcid)
        {
            let b_fidx = hir_fields.len() as u16;
            if self.class_is_pod_for_itanium_layout(bcid) {
                hir_fields.push(("__base".to_string(), self.classes[bcid.0 as usize].hir_ty));
            } else {
                // Non-POD for Itanium layout (`nvsize == dsize`): flatten `Base`'s `HirStructDef`
                // fields directly so `Derived`'s trailing fields pack into `Base`'s tail padding!
                let base_sid = self.classes[bcid.0 as usize].struct_id;
                let base_subfields = self.types.structs[base_sid.0 as usize].fields.clone();
                for (i, (bf_name, bf_ty)) in base_subfields.into_iter().enumerate() {
                    hir_fields.push((format!("__base_{i}_{bf_name}"), bf_ty));
                }
            }
            base_hir_field_idx = Some(b_fidx);
        }

        let first_own_hir_field_idx = hir_fields.len() as u16;
        let mut resolved_fields = Vec::with_capacity(cls_ast.fields.len());
        for f in &cls_ast.fields {
            let fty = self.resolve_type_expr(&f.ty, &cls_ast.ns_path, Some(cid), &subst_env)?;
            let hir_fty = fty.to_hir_type(&mut self.types, &self.classes, &self.enums);
            resolved_fields.push((f.name.clone(), fty, f.default_init.clone()));
            hir_fields.push((f.name.clone(), hir_fty));
        }
        if hir_fields.is_empty() {
            hir_fields.push(("__empty_pad".to_string(), HirTypeTable::I8));
        }

        let hir_struct_name = format!("cxx_{}_{}", cid.0, cls_ast.name);
        let hir_ty = if cls_ast.is_union {
            self.types.register_union(hir_struct_name, hir_fields)
        } else {
            self.types
                .register_struct(hir_struct_name, hir_fields, &self.backend)
        };
        let HirType::Struct(sid) = *self.types.get(hir_ty) else {
            unreachable!()
        };
        let base_byte_offset = if let Some(bfi) = base_hir_field_idx {
            self.types.structs[sid.0 as usize].layout.field_offsets[bfi as usize]
        } else {
            0
        };
        self.classes[cid.0 as usize].hir_ty = hir_ty;
        self.classes[cid.0 as usize].struct_id = sid;
        self.classes[cid.0 as usize].base_hir_field_idx = base_hir_field_idx;
        self.classes[cid.0 as usize].base_byte_offset = base_byte_offset;
        self.classes[cid.0 as usize].first_own_hir_field_idx = first_own_hir_field_idx;
        self.classes[cid.0 as usize].fields = resolved_fields;

        // 4. Evaluate `static constexpr` members into `ConstEnv` & `ConcreteClass::static_consts`!
        let mut class_locals = subst_env.to_constexpr_locals();
        for (enm, (_, ev)) in &self.classes[cid.0 as usize].static_consts {
            class_locals.insert(enm.clone(), ev.clone());
        }
        for sc in &cls_ast.static_consts {
            let sc_ty = self.resolve_type_expr(&sc.ty, &cls_ast.ns_path, Some(cid), &subst_env)?;
            let mut val = self.eval_cxx_constexpr(
                &sc.init,
                &cls_ast.ns_path,
                Some(cid),
                &subst_env,
                &class_locals,
            )?;
            if let Some(ik) = sc_ty.const_int_kind_with_enums(&self.enums) {
                val = val.cast_to_int(ik)?;
            }
            class_locals.insert(sc.name.clone(), val.clone());
            let member_fq = format!("{canonical_key}::{}", sc.name);
            self.const_env.insert_const(member_fq, val.clone());
            self.classes[cid.0 as usize]
                .static_consts
                .insert(sc.name.clone(), (sc_ty, val));
        }

        // 5. Evaluate class-scope `static_assert` declarations!
        for (sa_cond, sa_msg) in &cls_ast.static_asserts {
            let v = self.eval_cxx_constexpr(
                sa_cond,
                &cls_ast.ns_path,
                Some(cid),
                &subst_env,
                &class_locals,
            )?;
            if !v.as_bool()? {
                return Err(if sa_msg.is_empty() {
                    "static_assert failed".to_string()
                } else {
                    format!("static_assert failed: {sa_msg}")
                });
            }
        }

        // 6. Register inline methods (plus any out-of-line methods belonging to this class)!
        let mut method_ids = Vec::new();
        for mut m_ast in cls_ast.methods {
            if matches!(m_ast.special, FuncSpecialKind::Destructor) && base_has_virt_dtor {
                m_ast.is_virtual = true;
            }
            if m_ast.body.is_none() && !m_ast.is_deleted && !m_ast.is_defaulted && !m_ast.is_pure_virtual {
                if let Some(ool_body_and_inits) =
                    self.find_out_of_line_method_def(&cls_ast.ns_path, &cls_ast.name, &m_ast)
                {
                    m_ast.body = ool_body_and_inits.0;
                    if let Some(inits) = ool_body_and_inits.1 {
                        m_ast.special = FuncSpecialKind::Constructor { inits };
                    }
                }
            }
            let mid = self.func_asts.len();
            self.func_asts.push(m_ast);
            method_ids.push(mid);
        }
        self.classes[cid.0 as usize].method_ast_ids = method_ids.clone();

        // Synthesize bodies for `= default` constructors when needed.
        for &mid in &method_ids {
            if self.func_asts[mid].is_defaulted
                && self.func_asts[mid].body.is_none()
                && matches!(
                    self.func_asts[mid].special,
                    FuncSpecialKind::Constructor { .. }
                )
            {
                // A defaulted 0-arg constructor gets an empty body (member/base/vptr init runs in prologue);
                // defaulted copy/move constructors are handled by `class_copy_info` + `copy_construct_class_at`.
                if self.func_asts[mid].params.is_empty() {
                    self.func_asts[mid].body = Some(Vec::new());
                }
            }
        }

        // Check base and member destructor requirements!
        let base_dtor_inst = base_cid.and_then(|bc| self.classes[bc.0 as usize].dtor_inst);
        let base_dtor_deleted =
            base_cid.is_some_and(|bc| self.classes[bc.0 as usize].has_deleted_dtor);
        let member_dtor_inst =
            self.classes[cid.0 as usize]
                .fields
                .iter()
                .find_map(|(_, fty, _)| {
                    if fty.is_ref() {
                        return None;
                    }
                    let mut cur = fty.unqualified();
                    while let CxxType::Array(inner, _) = cur {
                        cur = inner.unqualified();
                    }
                    match cur {
                        CxxType::Class(fcid) => self.classes[fcid.0 as usize].dtor_inst,
                        _ => None,
                    }
                });
        let member_dtor_deleted =
            self.classes[cid.0 as usize]
                .fields
                .iter()
                .any(|(_, fty, _)| {
                    if fty.is_ref() {
                        return false;
                    }
                    let mut cur = fty.unqualified();
                    while let CxxType::Array(inner, _) = cur {
                        cur = inner.unqualified();
                    }
                    matches!(cur, CxxType::Class(fcid) if self.classes[fcid.0 as usize].has_deleted_dtor)
                });

        let mut explicit_dtor_mid: Option<usize> = None;
        for &mid in &method_ids {
            if matches!(self.func_asts[mid].special, FuncSpecialKind::Destructor) {
                explicit_dtor_mid = Some(mid);
                break;
            }
        }

        if let Some(dmid) = explicit_dtor_mid {
            let d_ast = self.func_asts[dmid].clone();
            if d_ast.is_deleted || base_dtor_deleted || member_dtor_deleted {
                self.classes[cid.0 as usize].has_deleted_dtor = true;
            } else if d_ast.is_defaulted
                && !d_ast.is_virtual
                && base_dtor_inst.is_none()
                && member_dtor_inst.is_none()
            {
                // Explicitly defaulted trivial destructor (`~T() = default;`): keeps class trivially destructible!
            } else {
                if d_ast.is_defaulted && self.func_asts[dmid].body.is_none() {
                    self.func_asts[dmid].body = Some(Vec::new());
                }
                self.classes[cid.0 as usize].has_user_dtor = !d_ast.is_defaulted;
                self.classes[cid.0 as usize].has_virtual_dtor = d_ast.is_virtual;
                if !d_ast.is_pure_virtual || self.func_asts[dmid].body.is_some() {
                    let d_inst = self.get_or_queue_func_instance(dmid, Some(cid), &[])?;
                    if d_ast.is_defaulted {
                        self.func_instances[d_inst.0 as usize].linkage = SymLinkage::Weak;
                    }
                    let d1 = self.func_instances[d_inst.0 as usize].mangled_name.clone();
                    let d2 = self.func_instances[d_inst.0 as usize]
                        .secondary_alias_name
                        .clone();
                    self.classes[cid.0 as usize].dtor_inst = Some(d_inst);
                    self.classes[cid.0 as usize].dtor_mangled_d1 = Some(d1);
                    self.classes[cid.0 as usize].dtor_mangled_d2 = d2;
                }
            }
        } else if base_dtor_deleted || member_dtor_deleted {
            self.classes[cid.0 as usize].has_deleted_dtor = true;
        } else if base_has_virt_dtor || base_dtor_inst.is_some() || member_dtor_inst.is_some() {
            // Implicitly-defined destructor (`[class.dtor]`): chains member and base destructors
            // (and overrides a virtual base destructor when `base_has_virt_dtor`!).
            let ref_inst = base_dtor_inst.or(member_dtor_inst);
            let (tu_idx, exec_space, has_exp_exec) = if let Some(ri) = ref_inst {
                let a = &self.func_asts[self.func_instances[ri.0 as usize].ast_idx];
                (a.tu_idx, a.exec_space, a.has_explicit_exec_space)
            } else {
                (0, crate::hir::ExecSpace::Host, false)
            };
            let implicit_dtor = CxxFuncAst {
                tu_idx,
                ns_path: cls_ast.ns_path.clone(),
                enclosing_class: Some(CxxQualName::simple(cls_ast.name.clone())),
                tparams: Vec::new(),
                linkage: AbiLinkage::CxxItanium,
                is_static: false,
                is_constexpr: false,
                is_const_method: false,
                is_virtual: base_has_virt_dtor,
                is_pure_virtual: false,
                is_override: false,
                is_final: false,
                is_deleted: false,
                is_defaulted: true,
                is_noexcept: true,
                exec_space,
                has_explicit_exec_space: has_exp_exec,
                launch_bounds: None,
                name: format!("~{}", cls_ast.name),
                special: FuncSpecialKind::Destructor,
                ret_ty: CxxTypeExpr::Builtin(BuiltinType::Void),
                params: Vec::new(),
                body: Some(Vec::new()),
            };
            let mid = self.func_asts.len();
            self.func_asts.push(implicit_dtor);
            self.classes[cid.0 as usize].method_ast_ids.push(mid);
            let d_inst = self.get_or_queue_func_instance(mid, Some(cid), &[])?;
            self.func_instances[d_inst.0 as usize].linkage = SymLinkage::Weak;
            let d1 = self.func_instances[d_inst.0 as usize].mangled_name.clone();
            let d2 = self.func_instances[d_inst.0 as usize]
                .secondary_alias_name
                .clone();
            self.classes[cid.0 as usize].dtor_inst = Some(d_inst);
            self.classes[cid.0 as usize].dtor_mangled_d1 = Some(d1);
            self.classes[cid.0 as usize].dtor_mangled_d2 = d2;
            self.classes[cid.0 as usize].has_virtual_dtor = base_has_virt_dtor;
        }

        // 7. Build Itanium C++ ABI `_ZTV...` vtable layout and emit weak `.data` vtable global!
        if is_polymorphic {
            self.build_and_emit_class_vtable(cid)?;
        }

        self.classes[cid.0 as usize].is_complete = true;
        Ok(cid)
    }

    fn build_and_emit_class_vtable(&mut self, cid: ClassId) -> Result<(), String> {
        let mut slots: Vec<VirtualSlot> = if let Some(bcid) = self.classes[cid.0 as usize].base_class
        {
            self.classes[bcid.0 as usize].vtable_slots.clone()
        } else {
            Vec::new()
        };

        let all_mids = self.classes[cid.0 as usize].method_ast_ids.clone();
        let cls_env = self.classes[cid.0 as usize].subst_env.clone();

        // Process virtual methods & overrides in declaration order (preserving Itanium ABI slot order!).
        for mid in all_mids {
            let m_ast = self.func_asts[mid].clone();
            if m_ast.is_static || !m_ast.tparams.is_empty() || m_ast.is_deleted {
                continue;
            }
            match m_ast.special {
                FuncSpecialKind::Constructor { .. } => continue,
                FuncSpecialKind::Destructor => {
                    if !self.classes[cid.0 as usize].has_virtual_dtor && !m_ast.is_virtual {
                        continue;
                    }
                    let d_inst = self.classes[cid.0 as usize].dtor_inst;
                    let d1_sym = self.classes[cid.0 as usize].dtor_mangled_d1.clone();
                    let is_pure = m_ast.is_pure_virtual && d_inst.is_none();

                    if let Some(sidx) = slots
                        .iter()
                        .position(|s| s.is_dtor && !s.is_deleting_dtor_slot)
                    {
                        if slots[sidx].is_final {
                            return Err(format!(
                                "cannot override `final` virtual destructor in `{}`",
                                self.classes[cid.0 as usize].canonical_key
                            ));
                        }
                        if let Some(di) = d_inst {
                            self.func_instances[di.0 as usize].vtable_slot_idx = Some(sidx as u16);
                        }
                        for off in [0usize, 1usize] {
                            if let Some(slot) = slots.get_mut(sidx + off) {
                                slot.method_name = m_ast.name.clone();
                                slot.is_pure = is_pure;
                                slot.is_final = m_ast.is_final;
                                slot.target_mangled_sym = if is_pure { None } else { d1_sym.clone() };
                                slot.target_inst = if is_pure { None } else { d_inst };
                            }
                        }
                    } else {
                        let sidx = slots.len() as u16;
                        if let Some(di) = d_inst {
                            self.func_instances[di.0 as usize].vtable_slot_idx = Some(sidx);
                        }
                        // Itanium C++ ABI §2.5.2: a virtual destructor occupies TWO vtable entries:
                        // slot `sidx` = complete object destructor (`D1`),
                        // slot `sidx + 1` = deleting destructor (`D0`).
                        slots.push(VirtualSlot {
                            method_name: m_ast.name.clone(),
                            is_dtor: true,
                            is_deleting_dtor_slot: false,
                            is_const_method: false,
                            is_pure,
                            is_final: m_ast.is_final,
                            ret_cxx_ty: CxxType::void(),
                            param_cxx_tys: Vec::new(),
                            target_mangled_sym: if is_pure { None } else { d1_sym.clone() },
                            target_inst: if is_pure { None } else { d_inst },
                        });
                        slots.push(VirtualSlot {
                            method_name: m_ast.name,
                            is_dtor: true,
                            is_deleting_dtor_slot: true,
                            is_const_method: false,
                            is_pure,
                            is_final: m_ast.is_final,
                            ret_cxx_ty: CxxType::void(),
                            param_cxx_tys: Vec::new(),
                            target_mangled_sym: if is_pure { None } else { d1_sym },
                            target_inst: if is_pure { None } else { d_inst },
                        });
                    }
                }
                FuncSpecialKind::Normal | FuncSpecialKind::Operator(_) => {
                    if m_ast.params.iter().any(|p| p.is_pack) {
                        continue;
                    }
                    let mut m_param_tys = Vec::with_capacity(m_ast.params.len());
                    for p in &m_ast.params {
                        m_param_tys.push(self.resolve_type_expr(
                            &p.ty,
                            &m_ast.ns_path,
                            Some(cid),
                            &cls_env,
                        )?);
                    }
                    let existing_slot = slots.iter().position(|s| {
                        !s.is_dtor
                            && s.method_name == m_ast.name
                            && s.is_const_method == m_ast.is_const_method
                            && s.param_cxx_tys == m_param_tys
                    });

                    if let Some(sidx) = existing_slot {
                        if slots[sidx].is_final {
                            return Err(format!(
                                "cannot override `final` virtual method `{}` in `{}`",
                                m_ast.name, self.classes[cid.0 as usize].canonical_key
                            ));
                        }
                        self.func_asts[mid].is_virtual = true;
                        let ret_ty = if matches!(m_ast.ret_ty, CxxTypeExpr::Auto) {
                            slots[sidx].ret_cxx_ty.clone()
                        } else {
                            self.resolve_type_expr(
                                &m_ast.ret_ty,
                                &m_ast.ns_path,
                                Some(cid),
                                &cls_env,
                            )?
                        };
                        let inst_id = self.get_or_queue_func_instance(mid, Some(cid), &[])?;
                        self.func_instances[inst_id.0 as usize].vtable_slot_idx = Some(sidx as u16);
                        if m_ast.is_pure_virtual {
                            slots[sidx].is_pure = true;
                            slots[sidx].is_final = m_ast.is_final;
                            slots[sidx].ret_cxx_ty = ret_ty;
                            slots[sidx].target_mangled_sym = None;
                            slots[sidx].target_inst = None;
                        } else {
                            let sym = self.func_instances[inst_id.0 as usize].mangled_name.clone();
                            slots[sidx].is_pure = false;
                            slots[sidx].is_final = m_ast.is_final;
                            slots[sidx].ret_cxx_ty = ret_ty;
                            slots[sidx].target_mangled_sym = Some(sym);
                            slots[sidx].target_inst = Some(inst_id);
                        }
                    } else if m_ast.is_override {
                        return Err(format!(
                            "method `{}` in `{}` is marked `override` but does not override any base virtual method",
                            m_ast.name, self.classes[cid.0 as usize].canonical_key
                        ));
                    } else if m_ast.is_virtual || m_ast.is_pure_virtual {
                        let sidx = slots.len();
                        let inst_id = self.get_or_queue_func_instance(mid, Some(cid), &[])?;
                        self.func_instances[inst_id.0 as usize].vtable_slot_idx = Some(sidx as u16);
                        let ret_ty = self.func_instances[inst_id.0 as usize].ret_cxx_ty.clone();
                        let (target_sym, target_inst) = if m_ast.is_pure_virtual {
                            (None, None)
                        } else {
                            let sym = self.func_instances[inst_id.0 as usize].mangled_name.clone();
                            (Some(sym), Some(inst_id))
                        };
                        slots.push(VirtualSlot {
                            method_name: m_ast.name,
                            is_dtor: false,
                            is_deleting_dtor_slot: false,
                            is_const_method: m_ast.is_const_method,
                            is_pure: m_ast.is_pure_virtual,
                            is_final: m_ast.is_final,
                            ret_cxx_ty: ret_ty,
                            param_cxx_tys: m_param_tys,
                            target_mangled_sym: target_sym,
                            target_inst,
                        });
                    }
                }
            }
        }

        let mty = CxxType::Class(cid).to_mangle_type(&self.classes, &self.enums);
        let vtable_sym = format!("_ZTV{}", mangle_type_str(&mty));

        if self.emitted_vtables.insert(vtable_sym.clone()) {
            // Primary vtable layout:
            //   qword 0 (`offset 0`):  offset-to-top = 0
            //   qword 1 (`offset 8`):  RTTI pointer  = 0
            //   qwords 2.. (`offset 16 + 8*i`): virtual function pointers (`vptr == &_ZTV... + 16`)
            let total_qwords = (2 + slots.len()) as u32;
            let byte_size = total_qwords * 8;
            let mut relocs = Vec::with_capacity(slots.len());
            for (i, slot) in slots.iter().enumerate() {
                if let Some(ref fn_sym) = slot.target_mangled_sym {
                    relocs.push(DataReloc {
                        offset: ((2 + i) * 8) as u64,
                        symbol: fn_sym.clone(),
                        addend: 0,
                    });
                }
            }
            let vt_ty = self.types.intern_array(HirTypeTable::U64, total_qwords);
            self.globals.push(HirGlobalVar {
                name: vtable_sym.clone(),
                ty: vt_ty,
                linkage: SymLinkage::Weak,
                section: GlobalSectionKind::Data,
                size: byte_size,
                align: 8,
                init_bytes: vec![0u8; byte_size as usize],
                relocs,
            });
        }

        self.classes[cid.0 as usize].vtable_symbol = Some(vtable_sym);
        self.classes[cid.0 as usize].vtable_slots = slots;
        Ok(())
    }

    /// True when `cid` declares any user constructor OTHER than an implicit copy/move constructor.
    pub(super) fn class_has_user_ctors(&self, cid: ClassId) -> bool {
        self.classes[cid.0 as usize]
            .method_ast_ids
            .iter()
            .any(|&mid| matches!(self.func_asts[mid].special, FuncSpecialKind::Constructor { .. }))
    }

    pub(super) fn class_has_user_move_assign(&mut self, cid: ClassId) -> bool {
        let own = CxxType::Class(cid);
        let env = self.classes[cid.0 as usize].subst_env.clone();
        for mid in self.classes[cid.0 as usize].method_ast_ids.clone() {
            let ast = self.func_asts[mid].clone();
            if ast.name != "operator=" || !ast.tparams.is_empty() || ast.params.len() != 1 {
                continue;
            }
            if let Ok(CxxType::RValueRef(inner)) =
                self.resolve_type_expr(&ast.params[0].ty, &ast.ns_path, Some(cid), &env)
                && *inner.unqualified() == own
            {
                return true;
            }
        }
        false
    }

    /// User-provided copy constructor `T(const T&)` / `T(T&)` and move constructor `T(T&&)` of
    /// `cid`, and whether copying a `cid` runs any user code (its own, a base's, or a member's).
    pub(super) fn class_copy_info(&mut self, cid: ClassId) -> ClassCopyInfo {
        if let Some(info) = self.classes[cid.0 as usize].copy_info {
            return info;
        }
        let own = CxxType::Class(cid);
        let env = self.classes[cid.0 as usize].subst_env.clone();
        let mut info = ClassCopyInfo::default();
        let mut saw_explicit_copy_decl = false;

        for mid in self.classes[cid.0 as usize].method_ast_ids.clone() {
            let ast = self.func_asts[mid].clone();
            if !matches!(ast.special, FuncSpecialKind::Constructor { .. })
                || !ast.tparams.is_empty()
                || ast.params.is_empty()
                || ast.params[0].is_pack
                || ast.params[1..].iter().any(|p| p.default.is_none())
            {
                continue;
            }
            match self.resolve_type_expr(&ast.params[0].ty, &ast.ns_path, Some(cid), &env) {
                Ok(CxxType::LValueRef(inner)) if *inner.unqualified() == own => {
                    saw_explicit_copy_decl = true;
                    if ast.is_deleted {
                        info.copy_deleted = true;
                    } else if !ast.is_defaulted {
                        info.copy_ctor = Some(mid);
                    }
                }
                Ok(CxxType::RValueRef(inner)) if *inner.unqualified() == own => {
                    if ast.is_deleted {
                        info.move_deleted = true;
                    } else if !ast.is_defaulted {
                        info.move_ctor = Some(mid);
                    }
                }
                _ => {}
            }
        }

        // `[class.copy.ctor]/6`: declaring a move constructor or move assignment operator
        // implicitly deletes the undeclared copy constructor.
        if !saw_explicit_copy_decl
            && (info.move_ctor.is_some()
                || info.move_deleted
                || self.class_has_user_move_assign(cid))
        {
            info.copy_deleted = true;
        }

        info.nontrivial = info.copy_ctor.is_some()
            || info.move_ctor.is_some()
            || self.classes[cid.0 as usize].is_polymorphic;

        if let Some(bcid) = self.classes[cid.0 as usize].base_class {
            let binfo = self.class_copy_info(bcid);
            if binfo.nontrivial {
                info.nontrivial = true;
            }
            if binfo.copy_deleted {
                info.copy_deleted = true;
            }
        }

        for (_, fty, _) in self.classes[cid.0 as usize].fields.clone() {
            if fty.is_ref() {
                continue;
            }
            let mut cur = fty.unqualified();
            while let CxxType::Array(inner, _) = cur {
                cur = inner.unqualified();
            }
            if let CxxType::Class(fcid) = *cur
                && fcid != cid
            {
                let finfo = self.class_copy_info(fcid);
                if finfo.nontrivial {
                    info.nontrivial = true;
                }
                if finfo.copy_deleted {
                    info.copy_deleted = true;
                }
            }
        }

        if self.classes[cid.0 as usize].is_complete {
            self.classes[cid.0 as usize].copy_info = Some(info);
        }
        info
    }

    /// Itanium C++ ABI §3.1.1 / §3.1.3 "non-trivial for the purposes of calls":
    /// a class with a non-trivial destructor, a non-trivial copy or move constructor, a vtable
    /// (`is_polymorphic`), or all copy/move ctors deleted is ALWAYS passed by invisible reference
    /// and returned via hidden `sret` regardless of byte size!
    pub(super) fn class_nontrivial_for_calls(&mut self, cid: ClassId) -> bool {
        let cls = &self.classes[cid.0 as usize];
        if cls.is_polymorphic || cls.has_nontrivial_dtor() || cls.has_deleted_dtor {
            return true;
        }
        let cinfo = self.class_copy_info(cid);
        cinfo.nontrivial || (cinfo.copy_deleted && cinfo.move_deleted)
    }

    // --- C++17 `[temp.class.order]` two-way partial ordering of partial specializations ---

    pub(super) fn describe_partial_spec(&self, class_ast_idx: usize) -> String {
        let ast = &self.class_asts[class_ast_idx];
        let n_pat = ast.spec_pattern.as_ref().map_or(0, |p| p.len());
        format!(
            "`{}<...>` ({} template parameter(s), {} pattern argument(s))",
            join_ns_name(&ast.ns_path, &ast.name),
            ast.tparams.len(),
            n_pat
        )
    }

    pub(super) fn select_most_specialized_partial(
        &self,
        matches: &[(usize, TemplateSubstEnv)],
    ) -> Option<usize> {
        if matches.len() == 1 {
            return Some(0);
        }
        (0..matches.len()).find(|&i| {
            (0..matches.len()).all(|j| {
                if i == j {
                    return true;
                }
                let (a, b) = (matches[i].0, matches[j].0);
                let a_ge_b = self.partial_spec_at_least_as_specialized(a, b);
                let b_ge_a = self.partial_spec_at_least_as_specialized(b, a);
                match (a_ge_b, b_ge_a) {
                    (true, false) => true,
                    (true, true) => {
                        !self.partial_spec_has_pack_expansion(a)
                            || self.partial_spec_has_pack_expansion(b)
                    }
                    _ => false,
                }
            })
        })
    }

    pub(super) fn partial_spec_has_pack_expansion(&self, class_ast_idx: usize) -> bool {
        self.class_asts[class_ast_idx]
            .spec_pattern
            .as_ref()
            .is_some_and(|p| p.iter().any(|a| matches!(a, CxxTemplateArgExpr::PackExpand(_))))
    }

    pub(super) fn partial_spec_at_least_as_specialized(&self, a_idx: usize, b_idx: usize) -> bool {
        let a = &self.class_asts[a_idx];
        let b = &self.class_asts[b_idx];
        let (Some(a_pat), Some(b_pat)) = (&a.spec_pattern, &b.spec_pattern) else {
            return false;
        };
        let p_side = PatternSide {
            ns: &b.ns_path,
            tparams: &b.tparams,
        };
        let a_side = PatternSide {
            ns: &a.ns_path,
            tparams: &a.tparams,
        };
        let mut bindings: HashMap<String, Vec<CxxTemplateArgExpr>> = HashMap::new();
        if !self.unify_pattern_lists(&p_side, b_pat, &a_side, a_pat, &mut bindings) {
            return false;
        }
        b.tparams.iter().all(|tp| bindings.contains_key(tp.name()))
    }

    pub(super) fn unify_pattern_lists(
        &self,
        p_side: &PatternSide<'_>,
        p_args: &[CxxTemplateArgExpr],
        a_side: &PatternSide<'_>,
        a_args: &[CxxTemplateArgExpr],
        bindings: &mut HashMap<String, Vec<CxxTemplateArgExpr>>,
    ) -> bool {
        let mut ai = 0usize;
        for (pi, p) in p_args.iter().enumerate() {
            if let CxxTemplateArgExpr::PackExpand(inner) = p {
                if pi + 1 != p_args.len() {
                    return false;
                }
                let Some(tp) = p_side.param_named_by(inner).filter(|tp| tp.is_pack()) else {
                    return false;
                };
                let rest: Vec<CxxTemplateArgExpr> = a_args[ai.min(a_args.len())..]
                    .iter()
                    .map(canonical_pattern_arg)
                    .collect();
                match bindings.get(tp.name()) {
                    Some(prev) if *prev != rest => return false,
                    Some(_) => {}
                    None => {
                        bindings.insert(tp.name().to_string(), rest);
                    }
                }
                ai = a_args.len();
                continue;
            }
            let Some(a) = a_args.get(ai) else {
                return false;
            };
            if matches!(a, CxxTemplateArgExpr::PackExpand(_)) {
                return false;
            }
            if !self.unify_pattern_arg(p_side, p, a_side, a, bindings) {
                return false;
            }
            ai += 1;
        }
        ai == a_args.len()
    }

    pub(super) fn unify_pattern_arg(
        &self,
        p_side: &PatternSide<'_>,
        p: &CxxTemplateArgExpr,
        a_side: &PatternSide<'_>,
        a: &CxxTemplateArgExpr,
        bindings: &mut HashMap<String, Vec<CxxTemplateArgExpr>>,
    ) -> bool {
        let a_param = a_side.param_named_by(a);
        if let Some(tp) = p_side.param_named_by(p) {
            if tp.is_pack() {
                return false;
            }
            let a_is_type = match (a, a_param) {
                (_, Some(ap)) => matches!(ap, CxxTemplateParam::Type { .. }),
                (CxxTemplateArgExpr::Type(_), None) => true,
                (CxxTemplateArgExpr::Expr(_), None) => false,
                (CxxTemplateArgExpr::PackExpand(_), None) => return false,
            };
            if matches!(tp, CxxTemplateParam::Type { .. }) != a_is_type {
                return false;
            }
            let bound = vec![canonical_pattern_arg(a)];
            return match bindings.get(tp.name()) {
                Some(prev) => *prev == bound,
                None => {
                    bindings.insert(tp.name().to_string(), bound);
                    true
                }
            };
        }
        if a_param.is_some() {
            return false;
        }
        match (p, a) {
            (CxxTemplateArgExpr::Type(pt), CxxTemplateArgExpr::Type(at)) => {
                self.unify_pattern_type(p_side, pt, a_side, at, bindings)
            }
            (CxxTemplateArgExpr::Expr(pe), CxxTemplateArgExpr::Expr(ae)) => {
                match (pattern_literal_value(pe), pattern_literal_value(ae)) {
                    (Some(x), Some(y)) => x == y,
                    _ => pe == ae,
                }
            }
            _ => false,
        }
    }

    pub(super) fn unify_pattern_type(
        &self,
        p_side: &PatternSide<'_>,
        p: &CxxTypeExpr,
        a_side: &PatternSide<'_>,
        a: &CxxTypeExpr,
        bindings: &mut HashMap<String, Vec<CxxTemplateArgExpr>>,
    ) -> bool {
        fn peel_cv(mut t: &CxxTypeExpr) -> (bool, bool, &CxxTypeExpr) {
            let mut c = false;
            let mut v = false;
            loop {
                match t {
                    CxxTypeExpr::Const(i) => {
                        c = true;
                        t = i;
                    }
                    CxxTypeExpr::Volatile(i) => {
                        v = true;
                        t = i;
                    }
                    _ => return (c, v, t),
                }
            }
        }

        let (p_c, p_v, p_base) = peel_cv(p);
        let (a_c, a_v, a_base) = peel_cv(a);
        if p_c || p_v {
            if (p_c && !a_c) || (p_v && !a_v) {
                return false;
            }
            let mut rem_a = a_base.clone();
            if a_v && !p_v {
                rem_a = CxxTypeExpr::Volatile(Box::new(rem_a));
            }
            if a_c && !p_c {
                rem_a = CxxTypeExpr::Const(Box::new(rem_a));
            }
            return self.unify_pattern_type(p_side, p_base, a_side, &rem_a, bindings);
        }

        if let CxxTypeExpr::Named(pq) = p
            && pq
                .as_single_ident()
                .is_some_and(|s| p_side.tparams.iter().any(|tp| tp.name() == s))
        {
            return self.unify_pattern_arg(
                p_side,
                &CxxTemplateArgExpr::Type(p.clone()),
                a_side,
                &CxxTemplateArgExpr::Type(a.clone()),
                bindings,
            );
        }
        match (p, a) {
            (CxxTypeExpr::Builtin(x), CxxTypeExpr::Builtin(y)) => x == y,
            (CxxTypeExpr::Ptr(pi), CxxTypeExpr::Ptr(ai))
            | (CxxTypeExpr::LValueRef(pi), CxxTypeExpr::LValueRef(ai))
            | (CxxTypeExpr::RValueRef(pi), CxxTypeExpr::RValueRef(ai)) => {
                self.unify_pattern_type(p_side, pi, a_side, ai, bindings)
            }
            (CxxTypeExpr::Array(pi, pl), CxxTypeExpr::Array(ai, al)) => {
                pl == al && self.unify_pattern_type(p_side, pi, a_side, ai, bindings)
            }
            (CxxTypeExpr::Named(pq), CxxTypeExpr::Named(aq)) => {
                if aq
                    .as_single_ident()
                    .is_some_and(|s| a_side.tparams.iter().any(|tp| tp.name() == s))
                {
                    return false;
                }
                let p_fq = self.resolve_class_group_fq(p_side.ns, pq, pq.segments.len());
                let a_fq = self.resolve_class_group_fq(a_side.ns, aq, aq.segments.len());
                match (p_fq, a_fq) {
                    (Some(x), Some(y)) => {
                        x == y
                            && match (
                                &pq.segments.last().unwrap().1,
                                &aq.segments.last().unwrap().1,
                            ) {
                                (None, None) => true,
                                (Some(ps), Some(as_)) => {
                                    self.unify_pattern_lists(p_side, ps, a_side, as_, bindings)
                                }
                                _ => false,
                            }
                    }
                    _ => p == a,
                }
            }
            _ => false,
        }
    }

    pub(super) fn find_out_of_line_method_def(
        &self,
        cls_ns: &[String],
        cls_name: &str,
        decl: &CxxFuncAst,
    ) -> Option<(Option<Vec<CxxStmt>>, Option<Vec<MemberInit>>)> {
        let mut arity_match: Option<&CxxFuncAst> = None;
        for f in &self.func_asts {
            if f.body.is_none() {
                continue;
            }
            let Some(ref enc) = f.enclosing_class else {
                continue;
            };
            if enc.segments.last().map(|(s, _)| s.as_str()) != Some(cls_name) {
                continue;
            }
            let mut full_enc_ns = f.ns_path.clone();
            for (seg, _) in &enc.segments[..enc.segments.len() - 1] {
                full_enc_ns.push(seg.clone());
            }
            if !enc.global_root && full_enc_ns != cls_ns && f.ns_path != cls_ns {
                continue;
            }
            let same_kind = match (&decl.special, &f.special) {
                (FuncSpecialKind::Destructor, FuncSpecialKind::Destructor) => true,
                (FuncSpecialKind::Constructor { .. }, FuncSpecialKind::Constructor { .. }) => {
                    f.params.len() == decl.params.len()
                }
                (FuncSpecialKind::Operator(a), FuncSpecialKind::Operator(b)) => {
                    a == b
                        && f.params.len() == decl.params.len()
                        && f.is_const_method == decl.is_const_method
                }
                (FuncSpecialKind::Normal, FuncSpecialKind::Normal) => {
                    f.name == decl.name
                        && f.params.len() == decl.params.len()
                        && f.is_const_method == decl.is_const_method
                }
                _ => false,
            };
            if same_kind {
                let same_param_types = f.params.len() == decl.params.len()
                    && f.params
                        .iter()
                        .zip(decl.params.iter())
                        .all(|(a, b)| a.ty == b.ty && a.is_pack == b.is_pack);
                if same_param_types {
                    arity_match = Some(f);
                    break;
                }
                if arity_match.is_none() {
                    arity_match = Some(f);
                }
            }
        }
        let f = arity_match?;
        let inits = match &f.special {
            FuncSpecialKind::Constructor { inits } => Some(inits.clone()),
            _ => None,
        };
        Some((f.body.clone(), inits))
    }

    pub(super) fn bind_single_tparam(
        env: &mut TemplateSubstEnv,
        tp: &CxxTemplateParam,
        arg: &ConcreteTemplateArg,
    ) {
        match (tp, arg) {
            (CxxTemplateParam::Type { name, .. }, ConcreteTemplateArg::Type(t)) => {
                env.types.insert(name.clone(), t.clone());
            }
            (CxxTemplateParam::NonType { name, .. }, ConcreteTemplateArg::Int { ty, val }) => {
                env.nttps.insert(name.clone(), (*ty, *val));
            }
            _ => {}
        }
    }

    pub(super) fn bind_template_params_with_packs(
        &self,
        tparams: &[CxxTemplateParam],
        args: &[ConcreteTemplateArg],
        env: &mut TemplateSubstEnv,
    ) -> Result<(), String> {
        let mut arg_i = 0usize;
        for (pi, tp) in tparams.iter().enumerate() {
            if tp.is_pack() {
                let remaining_non_pack = tparams[pi + 1..].len();
                if args.len() < arg_i + remaining_non_pack {
                    return Err("insufficient arguments for template parameter list".to_string());
                }
                let pack_end = args.len() - remaining_non_pack;
                let slice = &args[arg_i..pack_end];
                match tp {
                    CxxTemplateParam::Type { name, .. } => {
                        let mut ts = Vec::with_capacity(slice.len());
                        for item in slice {
                            let ConcreteTemplateArg::Type(t) = item else {
                                return Err(format!("expected type argument in pack `{name}`"));
                            };
                            ts.push(t.clone());
                        }
                        env.type_packs.insert(name.clone(), ts);
                    }
                    CxxTemplateParam::NonType { name, .. } => {
                        let mut ns = Vec::with_capacity(slice.len());
                        for item in slice {
                            let ConcreteTemplateArg::Int { ty, val } = item else {
                                return Err(format!(
                                    "expected integral non-type argument in pack `{name}`"
                                ));
                            };
                            ns.push((*ty, *val));
                        }
                        env.nttp_packs.insert(name.clone(), ns);
                    }
                }
                arg_i = pack_end;
            } else {
                if arg_i >= args.len() {
                    return Err(format!(
                        "missing template argument for parameter `{}`",
                        tp.name()
                    ));
                }
                Self::bind_single_tparam(env, tp, &args[arg_i]);
                arg_i += 1;
            }
        }
        if arg_i != args.len() {
            return Err(format!(
                "too many template arguments: expected {}, got {}",
                tparams.len(),
                args.len()
            ));
        }
        Ok(())
    }

    /// Structural unification for C++17 class template partial specialization
    /// (e.g., `template<int A, int B> struct Size<Shape<A, B>>` against `[Type(Shape<4, 8>)]`!).
    pub(super) fn unify_partial_specialization(
        &self,
        spec_ns: &[String],
        tparams: &[CxxTemplateParam],
        patterns: &[CxxTemplateArgExpr],
        actuals: &[ConcreteTemplateArg],
    ) -> Option<TemplateSubstEnv> {
        let mut env = TemplateSubstEnv::default();
        if !self.unify_arg_list(spec_ns, tparams, patterns, actuals, &mut env) {
            return None;
        }
        for tp in tparams {
            let bound = match tp {
                CxxTemplateParam::Type {
                    name,
                    is_pack: false,
                    ..
                } => env.types.contains_key(name),
                CxxTemplateParam::Type {
                    name,
                    is_pack: true,
                    ..
                } => env.type_packs.contains_key(name),
                CxxTemplateParam::NonType {
                    name,
                    is_pack: false,
                    ..
                } => env.nttps.contains_key(name),
                CxxTemplateParam::NonType {
                    name,
                    is_pack: true,
                    ..
                } => env.nttp_packs.contains_key(name),
            };
            if !bound {
                return None;
            }
        }
        Some(env)
    }

    pub(super) fn unify_arg_list(
        &self,
        spec_ns: &[String],
        tparams: &[CxxTemplateParam],
        patterns: &[CxxTemplateArgExpr],
        actuals: &[ConcreteTemplateArg],
        env: &mut TemplateSubstEnv,
    ) -> bool {
        let mut ai = 0usize;
        for (pi, pat) in patterns.iter().enumerate() {
            if let CxxTemplateArgExpr::PackExpand(inner_pat) = pat {
                let rem = patterns.len() - 1 - pi;
                if actuals.len() < ai + rem {
                    return false;
                }
                let pack_end = actuals.len() - rem;
                let slice = &actuals[ai..pack_end];
                if !self.unify_pack_pattern(spec_ns, tparams, inner_pat, slice, env) {
                    return false;
                }
                ai = pack_end;
                continue;
            }
            if ai >= actuals.len() {
                return false;
            }
            if !self.unify_single_arg(spec_ns, tparams, pat, &actuals[ai], env) {
                return false;
            }
            ai += 1;
        }
        ai == actuals.len()
    }

    pub(super) fn unify_pack_pattern(
        &self,
        _spec_ns: &[String],
        tparams: &[CxxTemplateParam],
        inner_pat: &CxxTemplateArgExpr,
        slice: &[ConcreteTemplateArg],
        env: &mut TemplateSubstEnv,
    ) -> bool {
        let single_name = match inner_pat {
            CxxTemplateArgExpr::Type(CxxTypeExpr::Named(qn)) => qn.as_single_ident(),
            CxxTemplateArgExpr::Expr(CxxExpr::Name(qn)) => qn.as_single_ident(),
            _ => None,
        };
        let Some(pname) = single_name else {
            return false;
        };
        let Some(tp) = tparams.iter().find(|p| p.name() == pname && p.is_pack()) else {
            return false;
        };
        match tp {
            CxxTemplateParam::Type { .. } => {
                let mut ts = Vec::with_capacity(slice.len());
                for item in slice {
                    let ConcreteTemplateArg::Type(t) = item else {
                        return false;
                    };
                    ts.push(t.clone());
                }
                env.type_packs.insert(pname.to_string(), ts);
                true
            }
            CxxTemplateParam::NonType { .. } => {
                let mut ns = Vec::with_capacity(slice.len());
                for item in slice {
                    let ConcreteTemplateArg::Int { ty, val } = item else {
                        return false;
                    };
                    ns.push((*ty, *val));
                }
                env.nttp_packs.insert(pname.to_string(), ns);
                true
            }
        }
    }

    pub(super) fn unify_single_arg(
        &self,
        spec_ns: &[String],
        tparams: &[CxxTemplateParam],
        pat: &CxxTemplateArgExpr,
        actual: &ConcreteTemplateArg,
        env: &mut TemplateSubstEnv,
    ) -> bool {
        match pat {
            CxxTemplateArgExpr::Type(texpr) => match actual {
                ConcreteTemplateArg::Type(act_ty) => {
                    self.unify_type_pattern(spec_ns, tparams, texpr, act_ty, env)
                }
                ConcreteTemplateArg::Int {
                    ty: act_bty,
                    val: act_val,
                } => {
                    if let CxxTypeExpr::Named(qn) = texpr
                        && let Some(name) = qn.as_single_ident()
                        && let Some(CxxTemplateParam::NonType { is_pack: false, .. }) =
                            tparams.iter().find(|p| p.name() == name)
                    {
                        if let Some(&(_, prev_v)) = env.nttps.get(name) {
                            return prev_v == *act_val;
                        }
                        env.nttps.insert(name.to_string(), (*act_bty, *act_val));
                        return true;
                    }
                    false
                }
            },
            CxxTemplateArgExpr::Expr(e) => {
                let ConcreteTemplateArg::Int {
                    ty: act_bty,
                    val: act_val,
                } = actual
                else {
                    return false;
                };
                match e {
                    CxxExpr::Name(qn) if qn.as_single_ident().is_some() => {
                        let name = qn.as_single_ident().unwrap();
                        if let Some(CxxTemplateParam::NonType { is_pack: false, .. }) =
                            tparams.iter().find(|p| p.name() == name)
                        {
                            if let Some(&(_, prev_v)) = env.nttps.get(name) {
                                return prev_v == *act_val;
                            }
                            env.nttps.insert(name.to_string(), (*act_bty, *act_val));
                            return true;
                        }
                        false
                    }
                    CxxExpr::IntLit { val, .. } => *val == *act_val,
                    CxxExpr::Unary {
                        op: UnaryOp::Neg,
                        expr: inner,
                    } => {
                        if let CxxExpr::IntLit { val, .. } = inner.as_ref() {
                            (-*val) == *act_val
                        } else {
                            false
                        }
                    }
                    CxxExpr::BoolLit(b) => i128::from(*b) == *act_val,
                    _ => false,
                }
            }
            CxxTemplateArgExpr::PackExpand(_) => false,
        }
    }

    /// Syntactically expand a non-dependent `using`/`typedef` or alias template `qn` inside a
    /// template deduction pattern (e.g. `std::index_sequence<Is...>` -> `std::integer_sequence<size_t, Is...>`).
    fn try_expand_alias_in_pattern(&self, ns: &[String], qn: &CxxQualName) -> Option<CxxTypeExpr> {
        if qn.segments[..qn.segments.len() - 1]
            .iter()
            .any(|(_, ta)| ta.is_some())
        {
            return None;
        }
        let rel = qn
            .segments
            .iter()
            .map(|(s, _)| s.as_str())
            .collect::<Vec<_>>()
            .join("::");
        let raw_targs = qn.segments.last()?.1.as_deref();
        let candidates: Vec<String> = if qn.global_root {
            vec![rel]
        } else {
            self.search_namespaces(ns)
                .into_iter()
                .map(|p| join_ns_name(&p, &rel))
                .collect()
        };
        for cand in candidates {
            if raw_targs.is_none()
                && let Some(resolved) = self.resolved_aliases.get(&cand)
            {
                return Some(self.cxx_type_to_expr(resolved));
            }
            if let Some(alias_ast) = self.alias_asts.get(&cand) {
                if alias_ast.tparams.is_empty() {
                    if raw_targs.is_none() {
                        return Some(qualify_pattern_type_expr(&alias_ast.target, &alias_ast.ns_path));
                    }
                } else if let Some(targs) = raw_targs {
                    let mut map: HashMap<String, CxxTemplateArgExpr> = HashMap::new();
                    if alias_ast.tparams.len() == targs.len() {
                        for (tp, ta) in alias_ast.tparams.iter().zip(targs.iter()) {
                            map.insert(tp.name().to_string(), ta.clone());
                        }
                        let sub = subst_alias_pattern_type(&alias_ast.target, &map);
                        return Some(qualify_pattern_type_expr(&sub, &alias_ast.ns_path));
                    }
                }
            }
        }
        if qn.segments.iter().all(|(_, ta)| ta.is_none()) {
            let short = if qn.segments.len() == 1 {
                Some(qn.segments[0].0.as_str())
            } else if qn.segments.len() == 2 && qn.segments[0].0 == "std" {
                Some(qn.segments[1].0.as_str())
            } else {
                None
            };
            if let Some(s) = short
                && let Some(bty) = fallback_std_alias_builtin(s)
            {
                return Some(CxxTypeExpr::Builtin(bty));
            }
        }
        None
    }

    pub(super) fn unify_type_pattern(
        &self,
        spec_ns: &[String],
        tparams: &[CxxTemplateParam],
        pat: &CxxTypeExpr,
        actual: &CxxType,
        env: &mut TemplateSubstEnv,
    ) -> bool {
        match pat {
            CxxTypeExpr::Builtin(b) => actual == &CxxType::Builtin(*b),
            CxxTypeExpr::Const(inner_p) => {
                let Some(stripped) = actual.strip_top_const() else {
                    return false;
                };
                self.unify_type_pattern(spec_ns, tparams, inner_p, &stripped, env)
            }
            CxxTypeExpr::Volatile(inner_p) => {
                let Some(stripped) = actual.strip_top_volatile() else {
                    return false;
                };
                self.unify_type_pattern(spec_ns, tparams, inner_p, &stripped, env)
            }
            CxxTypeExpr::Ptr(inner_p) => {
                let CxxType::Ptr(inner_a) = actual else {
                    return false;
                };
                self.unify_type_pattern(spec_ns, tparams, inner_p, inner_a, env)
            }
            CxxTypeExpr::LValueRef(inner_p) => {
                let CxxType::LValueRef(inner_a) = actual else {
                    return false;
                };
                self.unify_type_pattern(spec_ns, tparams, inner_p, inner_a, env)
            }
            CxxTypeExpr::RValueRef(inner_p) => {
                let CxxType::RValueRef(inner_a) = actual else {
                    return false;
                };
                self.unify_type_pattern(spec_ns, tparams, inner_p, inner_a, env)
            }
            CxxTypeExpr::Array(elem_p, opt_len_p) => {
                let CxxType::Array(elem_a, act_len) = actual else {
                    return false;
                };
                if let Some(len_e) = opt_len_p {
                    if let CxxExpr::Name(qn) = len_e.as_ref()
                        && let Some(nm) = qn.as_single_ident()
                        && let Some(CxxTemplateParam::NonType { is_pack: false, .. }) =
                            tparams.iter().find(|p| p.name() == nm)
                    {
                        let v = i128::from(*act_len);
                        if let Some(&(_, prev)) = env.nttps.get(nm)
                            && prev != v
                        {
                            return false;
                        }
                        env.nttps.insert(nm.to_string(), (BuiltinType::ULong, v));
                    } else if let Some(lit_v) = pattern_literal_value(len_e)
                        && lit_v != i128::from(*act_len)
                    {
                        return false;
                    }
                }
                self.unify_type_pattern(spec_ns, tparams, elem_p, elem_a, env)
            }
            CxxTypeExpr::Named(qn) => {
                if let Some(single) = qn.as_single_ident()
                    && let Some(CxxTemplateParam::Type { is_pack: false, .. }) =
                        tparams.iter().find(|p| p.name() == single)
                {
                    if let Some(prev) = env.types.get(single) {
                        return prev == actual;
                    }
                    env.types.insert(single.to_string(), actual.clone());
                    return true;
                }

                // Expand non-dependent `typedef` / `using` / alias templates (`size_t`, `std::index_sequence<Is...>`)!
                if self.resolve_class_group_fq(spec_ns, qn, qn.segments.len()).is_none()
                    && let Some(expanded) = self.try_expand_alias_in_pattern(spec_ns, qn)
                    && &expanded != pat
                {
                    return self.unify_type_pattern(spec_ns, tparams, &expanded, actual, env);
                }

                // Match concrete enum type
                if qn.segments.iter().all(|(_, ta)| ta.is_none())
                    && let CxxType::Enum(eid) = actual
                {
                    let rel = qn
                        .segments
                        .iter()
                        .map(|(s, _)| s.as_str())
                        .collect::<Vec<_>>()
                        .join("::");
                    if self.resolve_enum_fq(spec_ns, &rel, qn.global_root) == Some(*eid) {
                        return true;
                    }
                }

                // Match concrete class or class template specialization `Shape<A, B>` against `CxxType::Class(cid)`!
                let CxxType::Class(cid) = actual else {
                    return false;
                };
                let Some(pat_fq) = self.resolve_class_group_fq(spec_ns, qn, qn.segments.len()) else {
                    return false;
                };
                let act_cls = &self.classes[cid.0 as usize];
                let act_fq = join_ns_name(&act_cls.ns_path, &act_cls.name);
                if pat_fq != act_fq {
                    return false;
                }
                match (&qn.segments.last().unwrap().1, &act_cls.targs) {
                    (None, None) => true,
                    (Some(sub_pats), Some(sub_acts)) => {
                        self.unify_arg_list(spec_ns, tparams, sub_pats, sub_acts, env)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

}

fn subst_alias_pattern_type(
    ty: &CxxTypeExpr,
    map: &HashMap<String, CxxTemplateArgExpr>,
) -> CxxTypeExpr {
    match ty {
        CxxTypeExpr::Named(qn) => {
            if let Some(s) = qn.as_single_ident()
                && let Some(CxxTemplateArgExpr::Type(rep)) = map.get(s)
            {
                return rep.clone();
            }
            let segs = qn
                .segments
                .iter()
                .map(|(nm, ta)| {
                    let new_ta = ta.as_ref().map(|list| {
                        list.iter()
                            .map(|a| subst_alias_pattern_arg(a, map))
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
        CxxTypeExpr::Const(i) => CxxTypeExpr::Const(Box::new(subst_alias_pattern_type(i, map))),
        CxxTypeExpr::Volatile(i) => {
            CxxTypeExpr::Volatile(Box::new(subst_alias_pattern_type(i, map)))
        }
        CxxTypeExpr::Ptr(i) => CxxTypeExpr::Ptr(Box::new(subst_alias_pattern_type(i, map))),
        CxxTypeExpr::LValueRef(i) => {
            CxxTypeExpr::LValueRef(Box::new(subst_alias_pattern_type(i, map)))
        }
        CxxTypeExpr::RValueRef(i) => {
            CxxTypeExpr::RValueRef(Box::new(subst_alias_pattern_type(i, map)))
        }
        CxxTypeExpr::Array(i, l) => {
            CxxTypeExpr::Array(Box::new(subst_alias_pattern_type(i, map)), l.clone())
        }
        other => other.clone(),
    }
}

fn subst_alias_pattern_arg(
    arg: &CxxTemplateArgExpr,
    map: &HashMap<String, CxxTemplateArgExpr>,
) -> CxxTemplateArgExpr {
    match arg {
        CxxTemplateArgExpr::PackExpand(inner) => {
            let single = match inner.as_ref() {
                CxxTemplateArgExpr::Type(CxxTypeExpr::Named(qn)) => qn.as_single_ident(),
                CxxTemplateArgExpr::Expr(CxxExpr::Name(qn)) => qn.as_single_ident(),
                _ => None,
            };
            if let Some(s) = single
                && let Some(rep) = map.get(s)
            {
                return rep.clone();
            }
            CxxTemplateArgExpr::PackExpand(Box::new(subst_alias_pattern_arg(inner, map)))
        }
        CxxTemplateArgExpr::Type(te) => {
            if let CxxTypeExpr::Named(qn) = te
                && let Some(s) = qn.as_single_ident()
                && let Some(rep) = map.get(s)
            {
                return rep.clone();
            }
            CxxTemplateArgExpr::Type(subst_alias_pattern_type(te, map))
        }
        CxxTemplateArgExpr::Expr(CxxExpr::Name(qn)) => {
            if let Some(s) = qn.as_single_ident()
                && let Some(rep) = map.get(s)
            {
                return rep.clone();
            }
            arg.clone()
        }
        other => other.clone(),
    }
}

fn qualify_pattern_type_expr(ty: &CxxTypeExpr, alias_ns: &[String]) -> CxxTypeExpr {
    if alias_ns.is_empty() {
        return ty.clone();
    }
    match ty {
        CxxTypeExpr::Named(qn) if !qn.global_root && qn.segments.len() == 1 => {
            // Qualify single-segment class template target inside `namespace std` (e.g. `integer_sequence<...>`)
            // when it is not a bare template parameter name.
            if qn.segments[0].1.is_some() {
                let mut segs: Vec<(String, Option<Vec<CxxTemplateArgExpr>>)> =
                    alias_ns.iter().map(|s| (s.clone(), None)).collect();
                segs.extend(qn.segments.clone());
                return CxxTypeExpr::Named(CxxQualName {
                    global_root: true,
                    segments: segs,
                });
            }
            ty.clone()
        }
        _ => ty.clone(),
    }
}

pub(super) struct PatternSide<'p> {
    pub(super) ns: &'p [String],
    pub(super) tparams: &'p [CxxTemplateParam],
}

impl<'p> PatternSide<'p> {
    pub(super) fn param_named_by(&self, arg: &CxxTemplateArgExpr) -> Option<&'p CxxTemplateParam> {
        let name = match arg {
            CxxTemplateArgExpr::Type(CxxTypeExpr::Named(qn)) => qn.as_single_ident(),
            CxxTemplateArgExpr::Expr(CxxExpr::Name(qn)) => qn.as_single_ident(),
            _ => None,
        }?;
        self.tparams.iter().find(|tp| tp.name() == name)
    }
}

pub(super) fn canonical_pattern_arg(arg: &CxxTemplateArgExpr) -> CxxTemplateArgExpr {
    match arg {
        CxxTemplateArgExpr::Expr(CxxExpr::Name(qn)) if qn.as_single_ident().is_some() => {
            CxxTemplateArgExpr::Type(CxxTypeExpr::Named(qn.clone()))
        }
        other => other.clone(),
    }
}

pub(super) fn pattern_literal_value(e: &CxxExpr) -> Option<i128> {
    match e {
        CxxExpr::IntLit { val, .. } => Some(*val),
        CxxExpr::BoolLit(b) => Some(i128::from(*b)),
        CxxExpr::CharLit(c) => Some(i128::from(*c)),
        CxxExpr::Unary {
            op: UnaryOp::Neg,
            expr,
        } => pattern_literal_value(expr).map(|v| -v),
        _ => None,
    }
}

pub(super) fn strip_ref_const_for_deduction(
    pat: &CxxTypeExpr,
    arg: &CxxType,
) -> (CxxTypeExpr, CxxType) {
    let p_noref = match pat {
        CxxTypeExpr::LValueRef(i) | CxxTypeExpr::RValueRef(i) => i.as_ref(),
        other => other,
    };
    let mut p_unqual = p_noref;
    while let CxxTypeExpr::Const(i) | CxxTypeExpr::Volatile(i) = p_unqual {
        p_unqual = i;
    }
    (p_unqual.clone(), arg.decay())
}

pub(super) fn is_numeric_or_unscoped_enum(ty: &CxxType, enums: &[ConcreteEnum]) -> bool {
    match ty.non_ref().unqualified() {
        CxxType::Builtin(b) => !matches!(b, BuiltinType::Void | BuiltinType::Nullptr),
        CxxType::Enum(eid) => !enums[eid.0 as usize].is_scoped,
        _ => false,
    }
}

pub(super) fn common_cxx_numeric_type(a: &CxxType, b: &CxxType, enums: &[ConcreteEnum]) -> CxxType {
    let ad = a.decay();
    let bd = b.decay();
    if ad.is_double() || bd.is_double() {
        return CxxType::Builtin(BuiltinType::Double);
    }
    if ad.is_float() || bd.is_float() {
        return CxxType::Builtin(BuiltinType::Float);
    }
    let ak = ad
        .const_int_kind_with_enums(enums)
        .unwrap_or(ConstIntKind::I32);
    let bk = bd
        .const_int_kind_with_enums(enums)
        .unwrap_or(ConstIntKind::I32);
    match ConstIntKind::common_arith_type(ak, bk) {
        ConstIntKind::U64 => CxxType::Builtin(BuiltinType::ULong),
        ConstIntKind::I64 => CxxType::Builtin(BuiltinType::Long),
        ConstIntKind::U32 => CxxType::Builtin(BuiltinType::UInt),
        _ => CxxType::Builtin(BuiltinType::Int),
    }
}

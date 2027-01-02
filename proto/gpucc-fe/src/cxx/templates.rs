//! Class Template Monomorphizer, Inheritance/Vtable Layout, `[temp.class.order]` & `constexpr` Bridge.

use std::collections::{BTreeMap, BTreeSet};

use crate::hir::{HirAggLayoutAttr, HirAggMemberSpec, HirGlobalVar, HirType, HirTypeTable};
use crate::itanium_mangle::{AbiLinkage, BuiltinType, mangle_type_str};
use gpucc_algebra::{ComputeBackend, align_up};
use gpucc_ir::constexpr_eval::{ConstIntKind, ConstVal};
use gpucc_ir::mir::{DataReloc, GlobalSectionKind, SymLinkage};
use rustc_hash::{FxHashMap, FxHashSet};

use super::ast::*;
use super::cursor::join_ns_name;
use super::parser_type::fallback_std_alias_builtin;
use super::types::*;


#[derive(Clone, Debug)]
pub(super) enum NormConstraint {
    True,
    Atom(String),
    And(Box<NormConstraint>, Box<NormConstraint>),
    Or(Box<NormConstraint>, Box<NormConstraint>),
}

impl NormConstraint {
    const MAX_CLAUSES: usize = 256;

    pub(super) fn and(lhs: Self, rhs: Self) -> Self {
        match (lhs, rhs) {
            (Self::True, other) | (other, Self::True) => other,
            (l, r) => Self::And(Box::new(l), Box::new(r)),
        }
    }

    pub(super) fn or(lhs: Self, rhs: Self) -> Self {
        match (lhs, rhs) {
            (Self::True, _) | (_, Self::True) => Self::True,
            (l, r) => Self::Or(Box::new(l), Box::new(r)),
        }
    }

    pub(super) fn to_dnf(&self) -> Vec<BTreeSet<String>> {
        match self {
            Self::True => vec![BTreeSet::new()],
            Self::Atom(a) => {
                let mut s = BTreeSet::new();
                s.insert(a.clone());
                vec![s]
            }
            Self::Or(l, r) => {
                let mut out = l.to_dnf();
                if out.len() < Self::MAX_CLAUSES {
                    for c in r.to_dnf() {
                        if out.len() >= Self::MAX_CLAUSES {
                            break;
                        }
                        out.push(c);
                    }
                }
                out
            }
            Self::And(l, r) => {
                let dl = l.to_dnf();
                let dr = r.to_dnf();
                let mut out = Vec::with_capacity((dl.len() * dr.len()).min(Self::MAX_CLAUSES));
                'outer: for cl in &dl {
                    for cr in &dr {
                        if out.len() >= Self::MAX_CLAUSES {
                            break 'outer;
                        }
                        let mut merged = cl.clone();
                        merged.extend(cr.iter().cloned());
                        out.push(merged);
                    }
                }
                out
            }
        }
    }

    pub(super) fn to_cnf(&self) -> Vec<BTreeSet<String>> {
        match self {
            Self::True => Vec::new(),
            Self::Atom(a) => {
                let mut s = BTreeSet::new();
                s.insert(a.clone());
                vec![s]
            }
            Self::And(l, r) => {
                let mut out = l.to_cnf();
                if out.len() < Self::MAX_CLAUSES {
                    for c in r.to_cnf() {
                        if out.len() >= Self::MAX_CLAUSES {
                            break;
                        }
                        out.push(c);
                    }
                }
                out
            }
            Self::Or(l, r) => {
                let cl = l.to_cnf();
                let cr = r.to_cnf();
                if cl.is_empty() || cr.is_empty() {
                    return Vec::new();
                }
                let mut out = Vec::with_capacity((cl.len() * cr.len()).min(Self::MAX_CLAUSES));
                'outer: for a in &cl {
                    for b in &cr {
                        if out.len() >= Self::MAX_CLAUSES {
                            break 'outer;
                        }
                        let mut merged = a.clone();
                        merged.extend(b.iter().cloned());
                        out.push(merged);
                    }
                }
                out
            }
        }
    }
}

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

        let explicit_uty = if let Some(ref ute) = enum_ast.underlying_ty {
            let resolved =
                self.resolve_type_expr(ute, &enum_ast.ns_path, enclosing_class, subst_env)?;
            match *resolved.unqualified() {
                CxxType::Builtin(b) => Some(b),
                _ => {
                    return Err(
                        "enumeration underlying type must be an integral builtin type".to_string(),
                    );
                }
            }
        } else {
            None
        };
        let explicit_ck = explicit_uty.and_then(|b| CxxType::Builtin(b).const_int_kind());

        self.before_declaration();
        let eid = EnumId(self.enums.len() as u32);
        self.enums.push(ConcreteEnum {
            ns_path: enum_ast.ns_path.clone(),
            enclosing_class,
            name: enum_ast.name.clone(),
            canonical_key: canonical_key.clone(),
            is_scoped: enum_ast.is_scoped,
            underlying_ty: explicit_uty.unwrap_or(BuiltinType::Int),
            enumerators: FxHashMap::default(),
        });
        self.enum_by_fq.insert(canonical_key.clone(), eid);

        let mut locals = subst_env.to_constexpr_locals();
        let mut next_val: i128 = 0;
        let mut raw_pairs: Vec<(String, i128)> = Vec::with_capacity(enum_ast.enumerators.len());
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
            let norm_for_seq = if let Some(ck) = explicit_ck {
                ck.normalize(raw_val)
            } else {
                raw_val
            };
            raw_pairs.push((ename.clone(), norm_for_seq));
            next_val = norm_for_seq + 1;
            let seq_ck = explicit_ck.unwrap_or_else(|| {
                if norm_for_seq >= i128::from(i32::MIN) && norm_for_seq <= i128::from(i32::MAX) {
                    ConstIntKind::I32
                } else if norm_for_seq >= 0 && norm_for_seq <= i128::from(u32::MAX) {
                    ConstIntKind::U32
                } else if norm_for_seq >= i128::from(i64::MIN)
                    && norm_for_seq <= i128::from(i64::MAX)
                {
                    ConstIntKind::I64
                } else {
                    ConstIntKind::U64
                }
            });
            locals.insert(ename.clone(), ConstVal::typed_int(norm_for_seq, seq_ck));
        }

        let final_uty = if let Some(uty) = explicit_uty {
            uty
        } else if enum_ast.is_scoped {
            BuiltinType::Int
        } else if enum_ast.is_packed {
            let has_neg = raw_pairs.iter().any(|&(_, v)| v < 0);
            if !has_neg {
                if raw_pairs.iter().all(|&(_, v)| v <= i128::from(u8::MAX)) {
                    BuiltinType::UChar
                } else if raw_pairs.iter().all(|&(_, v)| v <= i128::from(u16::MAX)) {
                    BuiltinType::UShort
                } else if raw_pairs.iter().all(|&(_, v)| v <= i128::from(u32::MAX)) {
                    BuiltinType::UInt
                } else {
                    BuiltinType::ULong
                }
            } else if raw_pairs
                .iter()
                .all(|&(_, v)| v >= i128::from(i8::MIN) && v <= i128::from(i8::MAX))
            {
                BuiltinType::SChar
            } else if raw_pairs
                .iter()
                .all(|&(_, v)| v >= i128::from(i16::MIN) && v <= i128::from(i16::MAX))
            {
                BuiltinType::Short
            } else if raw_pairs
                .iter()
                .all(|&(_, v)| v >= i128::from(i32::MIN) && v <= i128::from(i32::MAX))
            {
                BuiltinType::Int
            } else {
                BuiltinType::Long
            }
        } else {
            let has_neg = raw_pairs.iter().any(|&(_, v)| v < 0);
            if !has_neg {
                if raw_pairs.iter().all(|&(_, v)| v <= i128::from(i32::MAX)) {
                    BuiltinType::Int
                } else if raw_pairs.iter().all(|&(_, v)| v <= i128::from(u32::MAX)) {
                    BuiltinType::UInt
                } else {
                    BuiltinType::ULong
                }
            } else if raw_pairs
                .iter()
                .all(|&(_, v)| v >= i128::from(i32::MIN) && v <= i128::from(i32::MAX))
            {
                BuiltinType::Int
            } else {
                BuiltinType::Long
            }
        };

        self.enums[eid.0 as usize].underlying_ty = final_uty;
        let final_ck = CxxType::Builtin(final_uty)
            .const_int_kind()
            .unwrap_or(ConstIntKind::I32);
        let mut enumerators =
            FxHashMap::with_capacity_and_hasher(raw_pairs.len(), Default::default());

        for (ename, raw_val) in raw_pairs {
            let cv = ConstVal::typed_int(raw_val, final_ck);
            enumerators.insert(ename.clone(), cv.clone());

            self.const_env
                .insert_const(format!("{canonical_key}::{ename}"), cv.clone());
            self.const_decl_tys
                .insert(format!("{canonical_key}::{ename}"), CxxType::Enum(eid));

            if !enum_ast.is_scoped {
                if let Some(cid) = enclosing_class {
                    let cls_key = self.classes[cid.0 as usize].canonical_key.clone();
                    self.const_env
                        .insert_const(format!("{cls_key}::{ename}"), cv.clone());
                    self.classes[cid.0 as usize]
                        .static_consts
                        .insert(ename, (CxxType::Enum(eid), cv));
                } else {
                    let fq = join_ns_name(&enum_ast.ns_path, &ename);
                    self.const_decl_tys.insert(fq.clone(), CxxType::Enum(eid));
                    self.const_env.insert_const(fq, cv);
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
        cls.direct_bases().any(|bc| self.class_has_nonempty_storage(bc))
    }

    /// Empty subobjects that would conflict with an empty base at the same
    /// address (Itanium §2.4). Include indirect bases, not just direct tags.
    fn empty_subobjects(&self, cid: ClassId, start: u32, out: &mut Vec<(ClassId, u32)>) {
        let cls = &self.classes[cid.0 as usize];
        if !self.class_has_nonempty_storage(cid) {
            out.push((cid, start));
        }
        for (base, offset) in cls.direct_base_offsets() {
            self.empty_subobjects(base, start + offset, out);
        }
        for ((_, ty, _), &idx) in cls.fields.iter().zip(&cls.field_hir_indices) {
            if let CxxType::Class(member) = *ty.unqualified() && member != cid {
                let off = self.types.structs[cls.struct_id.0 as usize].layout.field_offsets[idx as usize];
                self.empty_subobjects(member, start + off, out);
            }
        }
    }

    /// Itanium C++ ABI §2.2 / §2.4 "POD for the purpose of layout":
    /// Only C++98 POD base classes keep `nvsize == sizeof` (protecting tail padding);
    /// non-POD base classes (e.g. polymorphic classes, classes with base classes, user ctors/dtors,
    /// reference fields, or non-POD fields) have `nvsize == dsize`, allowing `Derived`'s first own
    /// fields to pack directly into `Base`'s tail padding identically to `g++ -O2`!
    pub(super) fn class_is_pod_for_itanium_layout(&self, cid: ClassId) -> bool {
        let cls = &self.classes[cid.0 as usize];
        if cls.is_packed || cls.has_bitfields {
            return true;
        }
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

    pub(super) fn field_byte_offset(&self, field: FieldLocation) -> u32 {
        let sid = self.classes[field.record.0 as usize].struct_id;
        field.record_offset + self.types.structs[sid.0 as usize].layout.field_offsets[field.index as usize]
    }

    pub(super) fn find_field_in_hierarchy(
        &self,
        cid: ClassId,
        field_name: &str,
    ) -> Option<(ClassId, FieldLocation, CxxType)> {
        let cls = &self.classes[cid.0 as usize];
        for ((name, ty, _), &index) in cls.fields.iter().zip(&cls.field_hir_indices) {
            let field = FieldLocation { record: cid, record_offset: 0, index };
            if !name.is_empty() && name == field_name {
                return Some((cid, field, ty.clone()));
            }
            // Anonymous records are single subobjects. Inject only their names;
            // retain the whole path to the leaf (union offsets may be zero).
            if name.is_empty()
                && let CxxType::Class(inner) = *ty.unqualified()
                && let Some((_, mut leaf, member_ty)) = self.find_field_in_hierarchy(inner, field_name)
            {
                leaf.record_offset += self.field_byte_offset(field);
                return Some((cid, leaf, member_ty));
            }
        }
        cls.direct_bases()
            .chain(cls.virtual_bases.iter().map(|b| b.0))
            .find_map(|base| self.find_field_in_hierarchy(base, field_name))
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
            for &(base, _) in cls.secondary_bases.iter().chain(&cls.virtual_bases) {
                if let Some(value) = self.find_static_const_in_hierarchy(base, member_name) {
                    return Some(value);
                }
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
        res.inspect_err(|e| sfinae_trace(||format!("instantiating {fq_name}: {e}")))
    }

    /// Resolve explicitly given and defaulted arguments identically for
    /// a use and for an explicit instantiation declaration.
    pub(super) fn class_arguments(
        &mut self,
        fq_name: &str,
        raw_targs: Option<&[CxxTemplateArgExpr]>,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<(Vec<usize>, Option<usize>, Option<Vec<ConcreteTemplateArg>>), String> {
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
                    for pos in args.len()..p_ast.tparams.len() {
                        // [temp.param] Defaults are cumulative across declarations.
                        // Resolve them with the parameter names in scope where the
                        // default appeared, not those of a later definition.
                        let params = group_indices.iter().find_map(|&idx| {
                            let decl = &self.class_asts[idx];
                            (decl.spec_pattern.is_none() && matches!(decl.tparams.get(pos),
                                Some(CxxTemplateParam::Type { default: Some(_), .. }
                                    | CxxTemplateParam::NonType { default: Some(_), .. })))
                                .then(|| decl.tparams.clone())
                        }).unwrap_or_else(|| p_ast.tparams.clone());
                        let owner = self.class_template_owners.get(fq_name).copied();
                        let mut tmp_env = owner.map(|id| self.classes[id.0 as usize].subst_env.clone()).unwrap_or_default();
                        for (tp, arg) in params.iter().zip(args.iter()) {
                            Self::bind_single_tparam(&mut tmp_env, tp, arg);
                        }
                        let tp = &params[pos];
                        match tp {
                            CxxTemplateParam::Type {
                                default: Some(def_ty),
                                ..
                            } => {
                                let t = self.resolve_type_expr(
                                    def_ty,
                                    &p_ast.ns_path,
                                    owner,
                                    &tmp_env,
                                )?;
                                let ca = ConcreteTemplateArg::Type(t);
                                args.push(ca);
                            }
                            CxxTemplateParam::NonType {
                                ty: p_ty_e,
                                default: Some(def_e),
                                ..
                            } => {
                                let p_ty = self
                                    .resolve_type_expr(p_ty_e, &p_ast.ns_path, owner, &tmp_env)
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
                                        owner,
                                        &tmp_env,
                                        &locals,
                                    )?
                                    .as_i128()?;
                                let ca = ConcreteTemplateArg::Int { ty: bty, val: v };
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

        Ok((group_indices, primary_idx, concrete_targs))
    }

    pub(super) fn instantiate_or_get_class_inner(
        &mut self,
        fq_name: &str,
        raw_targs: Option<&[CxxTemplateArgExpr]>,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<ClassId, String> {
        let (group_indices, primary_idx, concrete_targs) = self.class_arguments(
            fq_name, raw_targs, caller_ns, caller_class, caller_env,
        )?;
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
                        cand_ast.requires_clause.as_ref(),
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
            let mut env = if let Some(&owner) = self.class_template_owners.get(fq_name) {
                let parent = &self.classes[owner.0 as usize];
                let mut env = parent.subst_env.clone();
                env.types.insert(parent.name.clone(), CxxType::Class(owner));
                env.types.extend(parent.type_aliases.clone());
                env
            } else if p_ast.is_local() {
                let mut env = caller_env.clone();
                if let Some(cid) = caller_class {
                    let parent = &self.classes[cid.0 as usize];
                    env.types.extend(parent.type_aliases.clone());
                    env.types.insert(parent.name.clone(), CxxType::Class(cid));
                }
                env
            } else {
                TemplateSubstEnv::default()
            };
            if let Some(ref c_args) = concrete_targs {
                self.bind_template_params_with_packs(&p_ast.tparams, c_args, &mut env)?;
            }
            if !self.check_type_param_constraints(&p_ast.tparams, &p_ast.ns_path, None, &env) {
                return Err(format!(
                    "template parameter constraint not satisfied for `{canonical_key}`"
                ));
            }
            if let Some(ref req_e) = p_ast.requires_clause
                && !self.eval_constraint_satisfied(req_e, &p_ast.ns_path, None, &env)
            {
                return Err(format!(
                    "`requires` constraint not satisfied for `{canonical_key}`"
                ));
            }
            chosen = Some((pidx, env));
        }

        let (chosen_idx, subst_env) = chosen.unwrap();
        let cls_ast = self.class_asts[chosen_idx].clone();
        let result = self.instantiate_class_ast(
            cls_ast,
            canonical_key,
            cache_key.clone(),
            concrete_targs,
            subst_env,
            self.class_template_owners.get(fq_name).copied(),
        );
        if result.is_err() {
            self.class_cache.remove(&cache_key);
        }
        result
    }

    fn instantiate_class_ast(
        &mut self,
        cls_ast: CxxClassAst,
        canonical_key: String,
        cache_key: (String, Option<Vec<ConcreteTemplateArg>>),
        concrete_targs: Option<Vec<ConcreteTemplateArg>>,
        subst_env: TemplateSubstEnv,
        enclosing_class: Option<ClassId>,
    ) -> Result<ClassId, String> {
        self.before_declaration();
        let mut imported = false;
        if concrete_targs.is_some() {
            let declarations: Vec<_> = self.extern_classes.iter().filter(|(ns, q)| {
                q.segments.last().is_some_and(|(n, _)| n == &cls_ast.name)
                    && self.resolve_class_group_fq(ns, q, q.segments.len()).as_ref() == Some(&cache_key.0)
            }).cloned().collect();
            for (ns, q) in declarations {
                let raw = q.segments.last().unwrap().1.as_deref();
                let (_, _, declared) = self.class_arguments(
                    &cache_key.0, raw, &ns, None, &TemplateSubstEnv::default(),
                )?;
                if declared == concrete_targs {
                    imported = true;
                    break;
                }
            }
        }
        // Reserve before resolving bases (CRTP). Use a real incomplete HIR
        // type so recursive pointer types refer to the eventual definition.
        let cid = ClassId(self.classes.len() as u32);
        let hir_struct_name = format!("cxx_{}_{}", cid.0, cls_ast.name);
        let placeholder = if cls_ast.is_union {
            self.types.ensure_incomplete_union(hir_struct_name.clone())
        } else {
            self.types.ensure_incomplete_struct(hir_struct_name.clone())
        };
        let HirType::Struct(placeholder_sid) = *self.types.get(placeholder) else { unreachable!() };
        self.classes.push(ConcreteClass {
            ns_path: cls_ast.ns_path.clone(),
            enclosing_class,
            name: cls_ast.name.clone(),
            is_union: cls_ast.is_union,
            is_final: cls_ast.is_final,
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
            targs: concrete_targs.clone(),
            canonical_key: canonical_key.clone(),
            hir_ty: placeholder,
            struct_id: placeholder_sid,
            fields: Vec::new(),
            field_hir_indices: Vec::new(),
            is_packed: cls_ast.is_packed,
            has_bitfields: false,
            static_consts: FxHashMap::default(),
            type_aliases: FxHashMap::default(),
            deferred_aliases: FxHashMap::default(),
            member_alias_alignments: FxHashMap::default(),
            alias_templates: cls_ast.alias_templates.clone(),
            member_enums: FxHashMap::default(),
            dtor_inst: None,
            dtor_mangled_d1: None,
            dtor_mangled_d2: None,
            is_complete: false,
            copy_info: None,
            using_members: cls_ast.using_members,
            method_ast_ids: Vec::new(),
            subst_env: subst_env.clone(),
        });
        self.class_cache.insert(cache_key, cid);

        let mut bases = Vec::with_capacity(cls_ast.bases.len());
        let mut virtual_bases = Vec::new();
        for (index, (base_te, public)) in cls_ast.bases.iter().enumerate() {
            let bty =
                self.resolve_type_expr(base_te, &cls_ast.ns_path, enclosing_class, &subst_env)?;
            let CxxType::Class(bcid) = *bty.unqualified() else {
                return Err(format!(
                    "base specifier on `{canonical_key}` does not name a class type"
                ));
            };
            if !self.classes[bcid.0 as usize].is_complete
                && !(imported && cls_ast.virtual_bases.contains(&index) && bcid != cid)
            {
                return Err(format!("incomplete base class of `{canonical_key}`"));
            }
            if self.classes[bcid.0 as usize].is_union {
                return Err("cannot inherit from a `union` type".to_string());
            }
            if self.classes[bcid.0 as usize].is_final {
                return Err(format!(
                    "cannot derive `{canonical_key}` from `final` class `{}`",
                    self.classes[bcid.0 as usize].canonical_key
                ));
            }
            if bases.contains(&bcid) {
                return Err(format!("duplicate base class in `{canonical_key}`"));
            }
            if !public {
                self.classes[cid.0 as usize].nonpublic_bases.push(bcid);
            }
            if cls_ast.virtual_bases.contains(&index) {
                virtual_bases.push(bcid);
            } else {
                bases.push(bcid);
            }
            for &(id, _) in &self.classes[bcid.0 as usize].virtual_bases {
                if !virtual_bases.contains(&id) {
                    virtual_bases.push(id);
                }
            }
        }
        // Only externally supplied virtual-base constructors, destructors
        // and vtables are supported; never generate a partial vtable or VTT.
        if !imported && !virtual_bases.is_empty() {
            return Err(format!("virtual base classes are not supported yet (in `{canonical_key}`)"));
        }
        let base_cid = bases.first().copied();
        let base_is_poly = base_cid.is_some_and(|bc| self.classes[bc.0 as usize].is_polymorphic);
        let base_has_virt_dtor =
            base_cid.is_some_and(|bc| self.classes[bc.0 as usize].has_virtual_dtor);
        let own_declares_virtual = cls_ast
            .methods
            .iter()
            .any(|m| m.is_virtual || m.is_override || m.is_pure_virtual);
        let is_polymorphic = !cls_ast.is_union && (base_is_poly || own_declares_virtual || !virtual_bases.is_empty());
        if !imported && bases.iter().skip(1).any(|b| self.classes[b.0 as usize].is_polymorphic)
        {
            return Err(format!("polymorphic multiple inheritance on `{canonical_key}` is not supported yet"));
        }
        let has_own_vptr_field = !base_is_poly && is_polymorphic;

        let cls = &mut self.classes[cid.0 as usize];
        cls.base_class = base_cid;
        cls.secondary_bases = bases.iter().skip(1).map(|&id| (id, 0)).collect();
        cls.is_polymorphic = is_polymorphic;
        cls.has_virtual_dtor = base_has_virt_dtor;

        // 1. Instantiate member enums first (member aliases, fields, or constants may reference them!).
        for en_ast in &cls_ast.enums {
            let eid = self.instantiate_enum(en_ast, Some(cid), &subst_env)?;
            self.classes[cid.0 as usize]
                .member_enums
                .insert(en_ast.name.clone(), eid);
        }

        // 1b. Register inline methods (plus any out-of-line methods belonging to this class) BEFORE
        //     member aliases, so `typedef decltype(__test<_From, _To>(0)) type;` can see them!
        let mut method_ids = Vec::new();
        for mut m_ast in cls_ast.methods {
            if matches!(m_ast.special, FuncSpecialKind::Destructor) && base_has_virt_dtor {
                m_ast.is_virtual = true;
            }
            if m_ast.body.is_none() && !m_ast.is_deleted && !m_ast.is_defaulted && !m_ast.is_pure_virtual {
                if let Some(definition_idx) =
                    self.find_out_of_line_method_def(&cls_ast.ns_path, &cls_ast.name, &m_ast)
                {
                    let definition = &self.func_asts[definition_idx];
                    m_ast.body = definition.body.clone();
                    let own_start = definition.tparams.len().saturating_sub(m_ast.tparams.len());
                    for (decl, def) in m_ast.tparams.iter_mut().zip(&definition.tparams[own_start..]) {
                        match decl {
                            CxxTemplateParam::Type { name, .. } | CxxTemplateParam::NonType { name, .. } => {
                                *name = def.name().to_string();
                            }
                        }
                    }
                    m_ast.ret_ty = definition.ret_ty.clone();
                    for (decl, def) in m_ast.params.iter_mut().zip(&definition.params) {
                        decl.name = def.name.clone();
                        decl.ty = def.ty.clone();
                    }
                    // Defined outside the class: inline only if either declaration says so.
                    m_ast.in_class = false;
                    m_ast.is_inline |= definition.is_inline;
                    m_ast.special = definition.special.clone();
                }
            }
            if imported && is_polymorphic && m_ast.tparams.is_empty() && !m_ast.is_constexpr
                && !m_ast.is_defaulted && !m_ast.is_deleted
                && !(m_ast.in_class && matches!(m_ast.special, FuncSpecialKind::Operator(_))
                    && m_ast.params.iter().any(|p| matches!(&p.ty,
                        CxxTypeExpr::Ptr(t) if matches!(t.as_ref(), CxxTypeExpr::Function { .. }))))
            {
                m_ast.body = None;
            }
            let mid = self.func_asts.len();
            self.func_asts.push(m_ast);
            method_ids.push(mid);
        }
        self.classes[cid.0 as usize].method_ast_ids = method_ids.clone();

        // [temp.inst] Instantiating an enclosing class instantiates the
        // *declarations* of member classes, not their definitions. Group by
        // the enclosing specialization so that e.g. different vectors' nested
        // storage types have distinct layouts and substitution environments.
        for nested in &cls_ast.nested_classes {
            let key = format!("{canonical_key}::{}", nested.name);
            let idx = self.class_asts.len();
            let mut ast = nested.clone();
            ast.ns_path = cls_ast.ns_path.clone();
            self.class_asts.push(ast);
            self.class_template_owners.insert(key.clone(), cid);
            self.class_groups.entry(key).or_default().push(idx);
        }
        for vt in cls_ast.member_var_templates {
            let key = format!("{canonical_key}::{}", vt.name);
            let idx = self.var_template_asts.len();
            self.var_template_asts.push(vt);
            self.var_template_groups.entry(key).or_default().push(idx);
        }
        // Respect declaration order: a static constant can use an earlier
        // alias and a later alias can use that constant (std::ratio::type).
        let mut remaining_aliases = cls_ast.type_aliases.as_slice();
        // Evaluate `static constexpr` members into `ConstEnv` & `ConcreteClass::static_consts`!
        let mut class_locals = subst_env.to_constexpr_locals();
        for (enm, (_, ev)) in &self.classes[cid.0 as usize].static_consts {
            class_locals.insert(enm.clone(), ev.clone());
        }
        for sc in &cls_ast.static_consts {
            let consumed = cls_ast.type_aliases.len() - remaining_aliases.len();
            let (preceding, next) = remaining_aliases.split_at(sc.preceding_aliases - consumed);
            remaining_aliases = next;
            for (name, expr) in preceding {
                self.resolve_and_install_member_alias(cid, &cls_ast.ns_path, name, expr, &subst_env)?;
            }
            let sc_is_auto = {
                let mut t = &sc.ty;
                while let CxxTypeExpr::Const(i) | CxxTypeExpr::Volatile(i) = t {
                    t = i;
                }
                matches!(t, CxxTypeExpr::Auto)
            };
            let sc_ty = if sc_is_auto {
                // `static constexpr auto k = init;` takes the (decayed) type of its initializer.
                let no_locals = FxHashMap::default();
                let (t, _, _) = self.infer_expr_unevaluated_ext(
                    &sc.init,
                    &no_locals,
                    &cls_ast.ns_path,
                    Some(cid),
                    &subst_env,
                )?;
                t.decay().with_const()
            } else {
                self.resolve_type_expr(&sc.ty, &cls_ast.ns_path, Some(cid), &subst_env)?
            };
            let mut val = if sc_ty.is_member_data_ptr() && matches!(sc.init, CxxExpr::Nullptr) {
                ConstVal::i64(-1)
            } else {
                let init = match (&sc.init, sc_ty.unqualified()) {
                    (CxxExpr::InitList(items), CxxType::Class(_)) => CxxExpr::Construct {
                        ty: sc.ty.clone(),
                        args: items.iter().cloned().map(CxxCallArg::Single).collect(),
                        is_brace: true,
                    },
                    (CxxExpr::InitList(items), _) if items.len() == 1 => items[0].clone(),
                    _ => sc.init.clone(),
                };
                self.eval_cxx_constexpr(&init, &cls_ast.ns_path, Some(cid), &subst_env, &class_locals)?
            };
            if let Some(ik) = sc_ty.const_int_kind_for_target(&self.enums, self.is_aarch64) {
                val = val.cast_to_int(ik)?;
            }
            class_locals.insert(sc.name.clone(), val.clone());
            let member_fq = format!("{canonical_key}::{}", sc.name);
            self.const_env.insert_const(member_fq, val.clone());
            self.classes[cid.0 as usize]
                .static_consts
                .insert(sc.name.clone(), (sc_ty, val));
        }

        for (alias_name, alias_expr) in remaining_aliases {
            self.resolve_and_install_member_alias(
                cid,
                &cls_ast.ns_path,
                alias_name,
                alias_expr,
                &subst_env,
            )?;
        }

        // 3. Resolve record-level `alignas` / `aligned(N)`, `packed`, non-static data fields, & bitfields!
        let class_explicit_align =
            self.eval_align_specs(&cls_ast.align_specs, &cls_ast.ns_path, Some(cid), &subst_env)?;

        let mut member_specs: Vec<HirAggMemberSpec> = Vec::new();
        if cls_ast.is_packed {
            member_specs.push(HirAggMemberSpec::LayoutAttr(
                crate::hir::HirAggLayoutAttr::StructPacked,
            ));
        }
        if let Some(ca) = class_explicit_align {
            member_specs.push(HirAggMemberSpec::LayoutAttr(
                crate::hir::HirAggLayoutAttr::StructAlign(ca),
            ));
        }

        let mut reg_field_counter: u16 = 0;
        let mut bitfield_counter: u16 = 0;
        let mut has_nonzero_storage_member = false;
        let mut class_has_bitfields = false;

        if has_own_vptr_field {
            let void_ptr = self.types.intern_ptr(HirTypeTable::I8);
            let vptr_ty = self.types.intern_ptr(void_ptr);
            if cls_ast.is_packed {
                member_specs.push(HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::FieldAlign(8)));
            }
            member_specs.push(HirAggMemberSpec::Regular("__vptr".to_string(), vptr_ty));
            reg_field_counter += 1;
            has_nonzero_storage_member = true;
        }

        // Itanium §2.4: empty bases try offset zero first, and contribute to
        // alignment and sizeof, but not dsize. Two subobjects of the same
        // type must have distinct addresses, even through different bases.
        let mut empty = FxHashSet::default();
        let mut empty_extent = 0;
        let mut cursor = if has_own_vptr_field { 8 } else { 0 };
        let mut base_offsets = Vec::with_capacity(bases.len());
        for (idx, &bcid) in bases.iter().enumerate() {
            let base = &self.classes[bcid.0 as usize];
            let layout = &self.types.structs[base.struct_id.0 as usize].layout;
            let align = layout.align;
            let is_empty = !self.class_has_nonempty_storage(bcid);
            let mut nested = Vec::new();
            self.empty_subobjects(bcid, 0, &mut nested);
            let mut offset = if is_empty { 0 } else { align_up(cursor, align) };
            while nested.iter().any(|&(ty, sub)| empty.contains(&(ty, offset + sub))) {
                offset = (offset + align).max(align_up(cursor, align));
            }
            empty.extend(nested.into_iter().map(|(ty, sub)| (ty, offset + sub)));
            base_offsets.push(offset);
            if is_empty {
                if align > 1 {
                    member_specs.push(HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::StructAlign(align)));
                }
                empty_extent = empty_extent.max(offset + layout.total_size);
                continue;
            }
            if offset > align_up(cursor, align) {
                let padding = self.types.intern_array(HirTypeTable::I8, offset - cursor);
                member_specs.push(HirAggMemberSpec::Regular("__base_pad".into(), padding));
                reg_field_counter += 1;
            }
            // Packing a derived record never lowers its base alignments.
            let pod = self.class_is_pod_for_itanium_layout(bcid);
            if cls_ast.is_packed || !pod {
                member_specs.push(HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::FieldAlign(align)));
            }
            if pod {
                member_specs.push(HirAggMemberSpec::Regular(format!("__base_{idx}"), base.hir_ty));
                reg_field_counter += 1;
                cursor = offset + self.types.size_of(base.hir_ty);
            } else {
                // Reuse non-POD tail padding, but align the *whole* base, not
                // merely its first field. The complete object's virtual bases
                // are appended separately, once per most-derived class.
                let def = &self.types.structs[base.struct_id.0 as usize];
                let count = def.fields.len() - base.virtual_bases.len();
                for (i, (name, ty)) in def.fields[..count].iter().enumerate() {
                    // Preserve alignment attributes on fields of the base too.
                    // These aren't encoded in the field's TypeId, only in the
                    // already computed offsets of the nonvirtual subobject.
                    if i != 0 {
                        let expected = offset + def.layout.field_offsets[i];
                        let natural = align_up(cursor, self.types.align_of(*ty).max(1));
                        if expected < natural {
                            member_specs.push(HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::FieldPacked));
                        }
                        if expected != natural || cls_ast.is_packed {
                            let required = 1 << expected.trailing_zeros().min(align.trailing_zeros());
                            member_specs.push(HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::FieldAlign(required)));
                        }
                    }
                    member_specs.push(HirAggMemberSpec::Regular(format!("__base_{idx}_{i}_{name}"), *ty));
                    reg_field_counter += 1;
                    cursor = offset + def.layout.field_offsets[i] + self.types.size_of(*ty);
                }
            }
            has_nonzero_storage_member = true;
        }

        let first_own_hir_field_idx = reg_field_counter;
        let mut resolved_fields = Vec::with_capacity(cls_ast.fields.len());
        let mut field_hir_indices = Vec::with_capacity(cls_ast.fields.len());

        for f in &cls_ast.fields {
            if let Some(ref bw_expr) = f.bit_width {
                class_has_bitfields = true;
                let fty = self.resolve_type_expr(&f.ty, &cls_ast.ns_path, Some(cid), &subst_env)?;
                let locals = subst_env.to_constexpr_locals();
                let bw_val = self
                    .eval_cxx_constexpr(bw_expr, &cls_ast.ns_path, Some(cid), &subst_env, &locals)?
                    .as_i64()?;
                if bw_val < 0 {
                    return Err(format!(
                        "negative width ({bw_val}) for bit-field `{}` in `{canonical_key}`",
                        f.name
                    ));
                }
                if !f.name.is_empty() && bw_val == 0 {
                    return Err(format!(
                        "zero width for named bit-field `{}` in `{canonical_key}`",
                        f.name
                    ));
                }
                let base_b = match *fty.unqualified() {
                    CxxType::Builtin(b) => b,
                    CxxType::Enum(eid) => self.enums[eid.0 as usize].underlying_ty,
                    _ => {
                        return Err(format!(
                            "bit-field `{}` in `{canonical_key}` must have integral or enumeration type",
                            f.name
                        ));
                    }
                };
                if matches!(
                    base_b,
                    BuiltinType::Void
                        | BuiltinType::Float
                        | BuiltinType::Double
                        | BuiltinType::LongDouble
                        | BuiltinType::Nullptr
                        | BuiltinType::Int128
                        | BuiltinType::UInt128
                ) {
                    return Err(format!(
                        "bit-field `{}` in `{canonical_key}` has invalid underlying type `{base_b:?}`",
                        f.name
                    ));
                }
                let hir_fty = fty.to_hir_type(&mut self.types, &self.classes, &self.enums);
                let type_bits = i64::from(self.types.size_of(hir_fty)) * 8;
                if bw_val > 64 || (bw_val > type_bits && base_b != BuiltinType::Bool) {
                    return Err(format!(
                        "width of bit-field `{}` ({bw_val}) exceeds its type width ({type_bits})",
                        f.name
                    ));
                }
                let is_bool = base_b == BuiltinType::Bool;
                let is_signed = match base_b {
                    BuiltinType::SChar
                    | BuiltinType::Short
                    | BuiltinType::Int
                    | BuiltinType::Long
                    | BuiltinType::LongLong
                    | BuiltinType::WChar => true,
                    BuiltinType::Char => !self.is_aarch64,
                    _ => false,
                };
                if f.is_packed {
                    member_specs.push(HirAggMemberSpec::LayoutAttr(
                        crate::hir::HirAggLayoutAttr::FieldPacked,
                    ));
                }
                if bw_val > 0 {
                    has_nonzero_storage_member = true;
                }
                if f.name.is_empty() {
                    member_specs.push(HirAggMemberSpec::Bitfield {
                        name: None,
                        base_ty: hir_fty,
                        bit_width: bw_val as u8,
                        is_signed,
                        is_bool,
                    });
                } else {
                    let encoded = crate::hir::BITFIELD_MEMBER_FLAG | bitfield_counter;
                    bitfield_counter += 1;
                    member_specs.push(HirAggMemberSpec::Bitfield {
                        name: Some(f.name.clone()),
                        base_ty: hir_fty,
                        bit_width: bw_val as u8,
                        is_signed,
                        is_bool,
                    });
                    resolved_fields.push((f.name.clone(), fty, f.default_init.clone()));
                    field_hir_indices.push(encoded);
                }
            } else {
                let (fty, f_alias_align) = self.resolve_type_with_effective_align(
                    &f.ty,
                    &cls_ast.ns_path,
                    Some(cid),
                    &subst_env,
                )?;
                let hir_fty = fty.to_hir_type(&mut self.types, &self.classes, &self.enums);
                let nat_f_align = self.types.align_of(hir_fty).max(1);
                let f_exp_align =
                    self.eval_align_specs(&f.align_specs, &cls_ast.ns_path, Some(cid), &subst_env)?;
                let underaligned_alias = !cls_ast.is_packed
                    && !f.is_packed
                    && f_exp_align.is_none()
                    && f_alias_align < nat_f_align;
                if !empty.is_empty() && !class_has_bitfields {
                    let mut align = if f.is_packed || cls_ast.is_packed { 1 } else { f_alias_align };
                    align = align.max(f_exp_align.unwrap_or(1));
                    let mut offset = align_up(cursor, align);
                    if let CxxType::Class(member) = *fty.unqualified() {
                        let mut nested = Vec::new();
                        self.empty_subobjects(member, 0, &mut nested);
                        while nested.iter().any(|&(ty, sub)| empty.contains(&(ty, offset + sub))) {
                            offset += align;
                        }
                        if offset > align_up(cursor, align) {
                            let padding = self.types.intern_array(HirTypeTable::I8, offset - cursor);
                            member_specs.push(HirAggMemberSpec::Regular("__member_pad".into(), padding));
                            reg_field_counter += 1;
                        }
                    }
                    cursor = offset + self.types.size_of(hir_fty);
                }
                if f.is_packed || underaligned_alias {
                    member_specs.push(HirAggMemberSpec::LayoutAttr(
                        crate::hir::HirAggLayoutAttr::FieldPacked,
                    ));
                }
                let eff_field_align =
                    match (f_exp_align, f.is_packed || cls_ast.is_packed || underaligned_alias) {
                        (Some(ea), true) => Some(ea),
                        (Some(ea), false) => Some(ea.max(f_alias_align)),
                        (None, true) if underaligned_alias => Some(f_alias_align),
                        (None, false) if f_alias_align > nat_f_align => Some(f_alias_align),
                        _ => None,
                    };
                if let Some(fa) = eff_field_align {
                    member_specs.push(HirAggMemberSpec::LayoutAttr(
                        crate::hir::HirAggLayoutAttr::FieldAlign(fa),
                    ));
                }
                let fidx = reg_field_counter;
                reg_field_counter += 1;
                has_nonzero_storage_member = true;
                member_specs.push(HirAggMemberSpec::Regular(f.name.clone(), hir_fty));
                resolved_fields.push((f.name.clone(), fty, f.default_init.clone()));
                field_hir_indices.push(fidx);
            }
        }
        let first_virtual = reg_field_counter as usize;
        for (index, &id) in virtual_bases.iter().enumerate() {
            member_specs.push(HirAggMemberSpec::Regular(
                format!("__vbase_{index}"), self.classes[id.0 as usize].hir_ty,
            ));
        }
        if !has_nonzero_storage_member {
            member_specs.push(HirAggMemberSpec::Regular(
                "__empty_pad".to_string(),
                HirTypeTable::I8,
            ));
        }

        if let Some(&pending) = virtual_bases.iter().find(|b| !self.classes[b.0 as usize].is_complete) {
            self.pending_base_layouts.entry(pending).or_default().push((cid, member_specs.clone()));
        }
        let hir_ty = if cls_ast.is_union {
            self.types
                .register_union_with_members(hir_struct_name, member_specs)
        } else {
            self.types
                .register_struct_with_members(hir_struct_name, member_specs, &self.backend)
        };
        let HirType::Struct(sid) = *self.types.get(hir_ty) else {
            unreachable!()
        };
        self.types.abi_irregular_structs.remove(&sid);

        let layout = &mut self.types.structs[sid.0 as usize].layout;
        layout.total_size = layout.total_size.max(align_up(empty_extent, layout.align));
        for ((_, offset), &pos) in self.classes[cid.0 as usize].secondary_bases.iter_mut()
            .zip(base_offsets.iter().skip(1))
        {
            *offset = pos;
        }
        for (i, &id) in virtual_bases.iter().enumerate() {
            let off = self.types.structs[sid.0 as usize].layout.field_offsets[first_virtual + i];
            self.classes[cid.0 as usize].virtual_bases.push((id, off));
        }
        self.classes[cid.0 as usize].hir_ty = hir_ty;
        self.classes[cid.0 as usize].struct_id = sid;
        self.classes[cid.0 as usize].base_byte_offset = base_offsets.first().copied().unwrap_or(0);
        self.classes[cid.0 as usize].first_own_hir_field_idx = first_own_hir_field_idx;
        self.classes[cid.0 as usize].fields = resolved_fields;
        self.classes[cid.0 as usize].field_hir_indices = field_hir_indices;
        self.classes[cid.0 as usize].has_bitfields = class_has_bitfields;

        // 5. Evaluate class-scope `static_assert` declarations!
        for (sa_cond, sa_msg) in &cls_ast.static_asserts {
            let v = self.eval_cxx_constexpr(
                sa_cond,
                &cls_ast.ns_path,
                Some(cid),
                &subst_env,
                &class_locals,
            )?;
            if !self.const_val_as_bool(v)? {
                return Err(if sa_msg.is_empty() {
                    "static_assert failed".to_string()
                } else {
                    format!("static_assert failed: {sa_msg}")
                });
            }
        }

        // Register inline `friend` functions declared inside this class (associating them with `cid`
        // for template parameter substitution & ADL while keeping `enclosing_class = None`)!
        for mut f_ast in cls_ast.friends {
            f_ast.enclosing_class = None;
            let f_idx = self.func_asts.len();
            self.func_by_short_name
                .entry(f_ast.name.clone())
                .or_default()
                .push(f_idx);
            self.func_asts.push(f_ast);
            self.func_friend_class.insert(f_idx, cid);
        }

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
        let base_dtor_inst = bases.iter().find_map(|bc| self.classes[bc.0 as usize].dtor_inst);
        let base_dtor_deleted = bases.iter().any(|bc| self.classes[bc.0 as usize].has_deleted_dtor);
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
                (0, gpucc_ir::mir::ExecSpace::Host, false)
            };
            let implicit_dtor = CxxFuncAst {
                tu_idx,
                ns_path: cls_ast.ns_path.clone(),
                enclosing_class: Some(CxxQualName::simple(cls_ast.name.clone())),
                tparams: Vec::new(),
                requires_clause: None,
                linkage: AbiLinkage::CxxItanium,
                is_static: false,
                is_constexpr: false,
                is_const_method: false,
                ref_qual: crate::itanium_mangle::FnRefQual::None,
                is_c_variadic: false,
                is_inline: true,
                in_class: false,
                is_explicit: false,
                is_virtual: base_has_virt_dtor,
                is_pure_virtual: false,
                is_override: false,
                is_final: false,
                is_deleted: false,
                is_defaulted: true,
                is_noexcept: true,
                noexcept_expr: None,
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
        if is_polymorphic && !imported {
            self.build_and_emit_class_vtable(cid)?;
        }

        self.classes[cid.0 as usize].is_complete = true;
        if let Some(pending) = self.pending_base_layouts.remove(&cid) {
            for (derived, specs) in pending {
                let cls = &mut self.classes[derived.0 as usize];
                let def = &mut self.types.structs[cls.struct_id.0 as usize];
                def.is_complete = false;
                let name = def.name.clone();
                self.types.register_struct_with_members(name, specs, &self.backend);
                let offsets = &self.types.structs[cls.struct_id.0 as usize].layout.field_offsets;
                let start = offsets.len() - cls.virtual_bases.len();
                for ((_, offset), &new) in cls.virtual_bases.iter_mut().zip(&offsets[start..]) {
                    *offset = new;
                }
            }
        }
        Ok(cid)
    }

    fn resolve_and_install_member_alias(
        &mut self,
        cid: ClassId,
        ns_path: &[String],
        alias_name: &str,
        alias_expr: &CxxTypeExpr,
        subst_env: &TemplateSubstEnv,
    ) -> Result<(), String> {
        if let CxxTypeExpr::Named(qn) = alias_expr
            && qn.segments.last().is_some_and(|(_, args)| args.is_some())
            && self.resolve_class_group_fq(ns_path, qn, qn.segments.len()).is_some()
        {
            self.classes[cid.0 as usize].deferred_aliases
                .insert(alias_name.to_string(), alias_expr.clone());
            return Ok(());
        }
        let had_vec = matches!(alias_expr, CxxTypeExpr::VectorBytes { .. })
            || matches!(
                alias_expr,
                CxxTypeExpr::Attributed { inner, .. }
                    if matches!(inner.as_ref(), CxxTypeExpr::VectorBytes { .. })
            );
        let is_packed_alias = matches!(
            alias_expr,
            CxxTypeExpr::Attributed {
                is_packed: true,
                ..
            }
        );
        let (resolved, eff_align) =
            self.resolve_type_with_effective_align(alias_expr, ns_path, Some(cid), subst_env)
                .map_err(|e| format!("in `{}::{alias_name}`: {e}", self.classes[cid.0 as usize].canonical_key))?;
        let hty = resolved
            .non_ref()
            .to_hir_type(&mut self.types, &self.classes, &self.enums);
        let nat_align = self.types.align_of(hty).max(1);
        if eff_align != nat_align {
            self.classes[cid.0 as usize]
                .member_alias_alignments
                .insert(alias_name.to_string(), (eff_align, had_vec || is_packed_alias));
        }
        self.classes[cid.0 as usize]
            .type_aliases
            .insert(alias_name.to_string(), resolved);
        Ok(())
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
                FuncSpecialKind::Normal
                | FuncSpecialKind::Operator(_)
                | FuncSpecialKind::ConversionOp(_) => {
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
        let vtable_sym = format!("_ZTV{}", postprocess_vector_mangling(mangle_type_str(&mty)));
        // Itanium ABI §5.2.3: if a non-template class has a key function,
        // its vtable belongs to the TU defining that function. In particular,
        // a declaration-only virtual destructor need not be exported by the
        // DSO just because an included header mentions the class.
        let cls = &self.classes[cid.0 as usize];
        let external_key = cls.targs.is_none() && cls.method_ast_ids.iter()
            .map(|&id| &self.func_asts[id])
            .find(|m| m.is_virtual && !m.is_pure_virtual && !m.is_inline
                && !m.is_deleted && !m.is_defaulted && (!m.in_class || m.body.is_none()))
            .is_some_and(|key| key.body.is_none());
        if external_key {
            self.classes[cid.0 as usize].vtable_symbol = Some(vtable_sym);
            self.classes[cid.0 as usize].vtable_slots = slots;
            return Ok(());
        }
        let rtti_sym = self.ensure_rtti_type_info(&CxxType::Class(cid));

        if self.emitted_vtables.insert(vtable_sym.clone()) {
            // Primary vtable layout:
            //   qword 0 (`offset 0`):  offset-to-top = 0
            //   qword 1 (`offset 8`):  RTTI pointer  = &_ZTI<Class>
            //   qwords 2.. (`offset 16 + 8*i`): virtual function pointers (`vptr == &_ZTV... + 16`)
            let total_qwords = (2 + slots.len()) as u32;
            let byte_size = total_qwords * 8;
            let mut relocs = Vec::with_capacity(1 + slots.len());
            relocs.push(DataReloc {
                offset: 8,
                symbol: rtti_sym,
                addend: 0,
            });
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

    /// Ensure an 8-byte local `.data` indirect pointer slot `DW.ref.<target>` exists so host code
    /// can load external / weak addresses (`&_ZTI*`, `&_ZN*D1Ev`) PC-relatively in PIE and `-fPIC`
    /// builds without text relocations.
    pub(super) fn ensure_dw_ref_slot(&mut self, target_sym: &str) -> String {
        let slot_name = format!("DW.ref.{target_sym}");
        if !self.globals.iter().any(|g| g.name == slot_name) {
            let void_ptr = self.types.intern_ptr(HirTypeTable::I8);
            self.globals.push(HirGlobalVar {
                name: slot_name.clone(),
                ty: void_ptr,
                linkage: SymLinkage::Local,
                section: GlobalSectionKind::Data,
                size: 8,
                align: 8,
                init_bytes: vec![0u8; 8],
                relocs: vec![DataReloc {
                    offset: 0,
                    symbol: target_sym.to_string(),
                    addend: 0,
                }],
            });
        }
        slot_name
    }

    /// Ensure the Itanium C++ ABI §2.9.5 `_ZTI<type>` (and `_ZTS<type>` for non-runtime types)
    /// exists for `raw_ty` (after `[except.throw]` / `[except.handle]` decay) and return `_ZTI...`.
    pub(super) fn ensure_rtti_type_info(&mut self, raw_ty: &CxxType) -> String {
        let decayed = raw_ty.decay();
        self.ensure_rtti_for_unqualified(&decayed)
    }

    fn ensure_rtti_for_unqualified(&mut self, ty: &CxxType) -> String {
        let clean = ty.unqualified();
        let mty = clean.to_mangle_type(&self.classes, &self.enums);
        let type_code = postprocess_vector_mangling(mangle_type_str(&mty));
        let zti_sym = format!("_ZTI{type_code}");

        // Itanium C++ ABI §2.9.2: fundamental types `X`, `X*`, and `const X*` are defined in
        // `libsupc++` / `libstdc++` and referenced externally.
        let provided_by_runtime = match clean {
            CxxType::Builtin(_) => true,
            CxxType::Ptr(inner) => match inner.as_ref() {
                CxxType::Builtin(_) => true,
                CxxType::Const(sub) => matches!(sub.as_ref(), CxxType::Builtin(_)),
                _ => false,
            },
            _ => false,
        };
        if provided_by_runtime || !self.emitted_rtti.insert(zti_sym.clone()) {
            return zti_sym;
        }

        let zts_sym = format!("_ZTS{type_code}");
        let mut zts_bytes = Vec::with_capacity(type_code.len() + 1);
        zts_bytes.extend_from_slice(type_code.as_bytes());
        zts_bytes.push(0);
        let zts_len = zts_bytes.len() as u32;
        let zts_ty = self.types.intern_array(HirTypeTable::I8, zts_len);
        self.globals.push(HirGlobalVar {
            name: zts_sym.clone(),
            ty: zts_ty,
            linkage: SymLinkage::Weak,
            section: GlobalSectionKind::Rodata,
            size: zts_len,
            align: 1,
            init_bytes: zts_bytes,
            relocs: Vec::new(),
        });

        let (byte_size, init_bytes, relocs): (u32, Vec<u8>, Vec<DataReloc>) = match clean {
            CxxType::Class(cid) => {
                let base_opt = self.classes[cid.0 as usize].base_class;
                let base_off = self.classes[cid.0 as usize].base_byte_offset;
                match base_opt {
                    None => (
                        16,
                        vec![0u8; 16],
                        vec![
                            DataReloc {
                                offset: 0,
                                symbol: "_ZTVN10__cxxabiv117__class_type_infoE".to_string(),
                                addend: 16,
                            },
                            DataReloc {
                                offset: 8,
                                symbol: zts_sym,
                                addend: 0,
                            },
                        ],
                    ),
                    Some(bcid) if base_off == 0
                        && self.classes[cid.0 as usize].secondary_bases.is_empty()
                        && self.classes[cid.0 as usize].nonpublic_bases.is_empty() => {
                        let base_zti = self.ensure_rtti_for_unqualified(&CxxType::Class(bcid));
                        (
                            24,
                            vec![0u8; 24],
                            vec![
                                DataReloc {
                                    offset: 0,
                                    symbol: "_ZTVN10__cxxabiv120__si_class_type_infoE".to_string(),
                                    addend: 16,
                                },
                                DataReloc {
                                    offset: 8,
                                    symbol: zts_sym,
                                    addend: 0,
                                },
                                DataReloc {
                                    offset: 16,
                                    symbol: base_zti,
                                    addend: 0,
                                },
                            ],
                        )
                    }
                    Some(_) => {
                        // Itanium §2.9.5: all direct bases, in declaration order.
                        // __si_class_type_info cannot describe multiple bases,
                        // non-public inheritance or a non-zero base offset.
                        let cls = &self.classes[cid.0 as usize];
                        let bases: Vec<_> = cls.direct_base_offsets().collect();
                        let mut bytes = vec![0u8; 24 + 16 * bases.len()];
                        bytes[20..24].copy_from_slice(&(bases.len() as u32).to_le_bytes());
                        let mut relocs = vec![
                            DataReloc {
                                offset: 0,
                                symbol: "_ZTVN10__cxxabiv121__vmi_class_type_infoE".into(),
                                addend: 16,
                            },
                            DataReloc { offset: 8, symbol: zts_sym, addend: 0 },
                        ];
                        let mut seen = FxHashSet::default();
                        for (i, (base, offset)) in bases.into_iter().enumerate() {
                            if self.class_lookup_order(base).iter().any(|&id| !seen.insert(id)) {
                                bytes[16] = 1; // __non_diamond_repeat_mask
                            }
                            let public = !self.classes[cid.0 as usize].nonpublic_bases.contains(&base);
                            let flags = (i64::from(offset) << 8) | if public { 2 } else { 0 };
                            let pos = 24 + i * 16;
                            bytes[pos + 8..pos + 16].copy_from_slice(&flags.to_le_bytes());
                            relocs.push(DataReloc {
                                offset: pos as u64,
                                symbol: self.ensure_rtti_for_unqualified(&CxxType::Class(base)),
                                addend: 0,
                            });
                        }
                        (bytes.len() as u32, bytes, relocs)
                    }
                }
            }
            CxxType::Enum(_) => (
                16,
                vec![0u8; 16],
                vec![
                    DataReloc {
                        offset: 0,
                        symbol: "_ZTVN10__cxxabiv116__enum_type_infoE".to_string(),
                        addend: 16,
                    },
                    DataReloc {
                        offset: 8,
                        symbol: zts_sym,
                        addend: 0,
                    },
                ],
            ),
            CxxType::Ptr(pointee) => {
                let mut flags = 0u32;
                if pointee.is_const_qualified() {
                    flags |= 0x1;
                }
                if pointee.is_volatile_qualified() {
                    flags |= 0x2;
                }
                let target_zti = self.ensure_rtti_for_unqualified(pointee.unqualified());
                let mut bytes = vec![0u8; 32];
                bytes[16..20].copy_from_slice(&flags.to_le_bytes());
                (
                    32,
                    bytes,
                    vec![
                        DataReloc {
                            offset: 0,
                            symbol: "_ZTVN10__cxxabiv119__pointer_type_infoE".to_string(),
                            addend: 16,
                        },
                        DataReloc {
                            offset: 8,
                            symbol: zts_sym,
                            addend: 0,
                        },
                        DataReloc {
                            offset: 24,
                            symbol: target_zti,
                            addend: 0,
                        },
                    ],
                )
            }
            CxxType::Function(_) => (
                16,
                vec![0u8; 16],
                vec![
                    DataReloc {
                        offset: 0,
                        symbol: "_ZTVN10__cxxabiv120__function_type_infoE".to_string(),
                        addend: 16,
                    },
                    DataReloc {
                        offset: 8,
                        symbol: zts_sym,
                        addend: 0,
                    },
                ],
            ),
            CxxType::MemberPtr {
                class_ty,
                member_ty,
            } => {
                let mut flags = 0u32;
                if member_ty.is_const_qualified() {
                    flags |= 0x1;
                }
                if member_ty.is_volatile_qualified() {
                    flags |= 0x2;
                }
                let target_zti = self.ensure_rtti_for_unqualified(member_ty.unqualified());
                let ctx_zti = self.ensure_rtti_for_unqualified(class_ty.unqualified());
                let mut bytes = vec![0u8; 40];
                bytes[16..20].copy_from_slice(&flags.to_le_bytes());
                (
                    40,
                    bytes,
                    vec![
                        DataReloc {
                            offset: 0,
                            symbol: "_ZTVN10__cxxabiv129__pointer_to_member_type_infoE"
                                .to_string(),
                            addend: 16,
                        },
                        DataReloc {
                            offset: 8,
                            symbol: zts_sym,
                            addend: 0,
                        },
                        DataReloc {
                            offset: 24,
                            symbol: target_zti,
                            addend: 0,
                        },
                        DataReloc {
                            offset: 32,
                            symbol: ctx_zti,
                            addend: 0,
                        },
                    ],
                )
            }
            _ => (
                16,
                vec![0u8; 16],
                vec![
                    DataReloc {
                        offset: 0,
                        symbol: "_ZTVN10__cxxabiv117__class_type_infoE".to_string(),
                        addend: 16,
                    },
                    DataReloc {
                        offset: 8,
                        symbol: zts_sym,
                        addend: 0,
                    },
                ],
            ),
        };

        let zti_ty = self.types.intern_array(HirTypeTable::U64, byte_size / 8);
        self.globals.push(HirGlobalVar {
            name: zti_sym.clone(),
            ty: zti_ty,
            linkage: SymLinkage::Weak,
            section: GlobalSectionKind::Data,
            size: byte_size,
            align: 8,
            init_bytes,
            relocs,
        });
        zti_sym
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

        let bases: Vec<_> = self.classes[cid.0 as usize].direct_bases().collect();
        for bcid in bases {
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
                        let a_no_pack = !self.partial_spec_has_pack_expansion(a);
                        let b_has_pack = self.partial_spec_has_pack_expansion(b);
                        if a_no_pack && b_has_pack {
                            return true;
                        }
                        if !a_no_pack && !b_has_pack {
                            return false;
                        }
                        let a_sub_b = self.class_partial_constraints_subsume(a, b);
                        let b_sub_a = self.class_partial_constraints_subsume(b, a);
                        a_sub_b && !b_sub_a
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
        let mut bindings: FxHashMap<String, Vec<CxxTemplateArgExpr>> = FxHashMap::default();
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
        bindings: &mut FxHashMap<String, Vec<CxxTemplateArgExpr>>,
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
        bindings: &mut FxHashMap<String, Vec<CxxTemplateArgExpr>>,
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
        bindings: &mut FxHashMap<String, Vec<CxxTemplateArgExpr>>,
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
                    CxxTypeExpr::Attributed { inner, .. } => {
                        t = inner;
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
        // Expand non-dependent alias templates (such as `__void_t<...>` -> `void`!) on either side
        // so `[temp.class.order]` orders SFINAE `void_t<typename T::type>` above fallback `void`!
        if let CxxTypeExpr::Named(pq) = p
            && self.resolve_class_group_fq(p_side.ns, pq, pq.segments.len()).is_none()
            && let Some(exp_p) = self.try_expand_alias_in_pattern(p_side.ns, pq)
            && &exp_p != p
        {
            return self.unify_pattern_type(p_side, &exp_p, a_side, a, bindings);
        }
        if let CxxTypeExpr::Named(aq) = a
            && !aq
                .as_single_ident()
                .is_some_and(|s| a_side.tparams.iter().any(|tp| tp.name() == s))
            && self.resolve_class_group_fq(a_side.ns, aq, aq.segments.len()).is_none()
            && let Some(exp_a) = self.try_expand_alias_in_pattern(a_side.ns, aq)
            && &exp_a != a
        {
            return self.unify_pattern_type(p_side, p, a_side, &exp_a, bindings);
        }
        match (p, a) {
            (CxxTypeExpr::Builtin(x), CxxTypeExpr::Builtin(y)) => x == y,
            (CxxTypeExpr::Ptr(pi), CxxTypeExpr::Ptr(ai))
            | (CxxTypeExpr::LValueRef(pi), CxxTypeExpr::LValueRef(ai))
            | (CxxTypeExpr::RValueRef(pi), CxxTypeExpr::RValueRef(ai)) => {
                self.unify_pattern_type(p_side, pi, a_side, ai, bindings)
            }
            (
                CxxTypeExpr::MemberPtr {
                    class_ty: pc,
                    member_ty: pm,
                },
                CxxTypeExpr::MemberPtr {
                    class_ty: ac,
                    member_ty: am,
                },
            ) => {
                self.unify_pattern_type(p_side, pc, a_side, ac, bindings)
                    && self.unify_pattern_type(p_side, pm, a_side, am, bindings)
            }
            (
                CxxTypeExpr::Function {
                    ret: pr,
                    params: pps,
                    is_variadic: pv,
                    is_const: pc,
                    is_volatile: pvol,
                    ref_qual: prq,
                    is_noexcept: pne,
                },
                CxxTypeExpr::Function {
                    ret: ar,
                    params: aps,
                    is_variadic: av,
                    is_const: ac,
                    is_volatile: avol,
                    ref_qual: arq,
                    is_noexcept: ane,
                },
            ) => {
                if pv != av || pc != ac || pvol != avol || prq != arq || pne != ane {
                    return false;
                }
                if !self.unify_pattern_type(p_side, pr, a_side, ar, bindings) {
                    return false;
                }
                let p_targs: Vec<CxxTemplateArgExpr> = pps
                    .iter()
                    .map(|t| match t {
                        CxxTypeExpr::PackExpand(inner) => CxxTemplateArgExpr::PackExpand(Box::new(
                            CxxTemplateArgExpr::Type((**inner).clone()),
                        )),
                        other => CxxTemplateArgExpr::Type(other.clone()),
                    })
                    .collect();
                let a_targs: Vec<CxxTemplateArgExpr> = aps
                    .iter()
                    .map(|t| match t {
                        CxxTypeExpr::PackExpand(inner) => CxxTemplateArgExpr::PackExpand(Box::new(
                            CxxTemplateArgExpr::Type((**inner).clone()),
                        )),
                        other => CxxTemplateArgExpr::Type(other.clone()),
                    })
                    .collect();
                self.unify_pattern_lists(p_side, &p_targs, a_side, &a_targs, bindings)
            }
            (CxxTypeExpr::Array(pi, pl), CxxTypeExpr::Array(ai, al)) => {
                // The bound is itself a template argument position: `T[N]` deduces `N`.
                let bound_ok = match (pl, al) {
                    (None, None) => true,
                    (Some(pe), Some(ae)) => self.unify_pattern_arg(
                        p_side,
                        &CxxTemplateArgExpr::Expr((**pe).clone()),
                        a_side,
                        &CxxTemplateArgExpr::Expr((**ae).clone()),
                        bindings,
                    ),
                    _ => false,
                };
                bound_ok && self.unify_pattern_type(p_side, pi, a_side, ai, bindings)
            }
            (
                CxxTypeExpr::VectorBytes {
                    elem: pe,
                    bytes: pb,
                },
                CxxTypeExpr::VectorBytes {
                    elem: ae,
                    bytes: ab,
                },
            ) => {
                self.unify_pattern_arg(
                    p_side,
                    &CxxTemplateArgExpr::Expr((**pb).clone()),
                    a_side,
                    &CxxTemplateArgExpr::Expr((**ab).clone()),
                    bindings,
                ) && self.unify_pattern_type(p_side, pe, a_side, ae, bindings)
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

    /// [temp.over.link] Template parameter names may change between
    /// declarations; match them by position, not spelling.
    pub(super) fn same_param_types(f: &CxxFuncAst, decl: &CxxFuncAst, own_start: usize) -> bool {
        if f.params.len() != decl.params.len() {
            return false;
        }
        let mut rename: FxHashMap<_, _> = f.tparams[own_start..]
            .iter()
            .zip(&decl.tparams)
            .map(|(from, to)| {
                (
                    from.name().to_string(),
                    CxxTemplateArgExpr::Type(CxxTypeExpr::Named(CxxQualName::simple(to.name()))),
                )
            })
            .collect();
        let mut injected_names = FxHashMap::default();
        // In its own class template `Box` is the injected name for `Box<T>`.
        // Normalize the short spelling on *either* side, without equating
        // unrelated template-ids such as Box<int> and Box<long>.
        if let Some(owner) = &f.enclosing_class
            && let Some((name, Some(args))) = owner.segments.last()
        {
            let injected = CxxQualName {
                global_root: false,
                segments: vec![(name.clone(), Some(args.clone()))],
            };
            let arg = CxxTemplateArgExpr::Type(CxxTypeExpr::Named(injected));
            rename.insert(name.clone(), arg.clone());
            injected_names.insert(name.clone(), arg);
        }
        let same = |a: &CxxTypeExpr, b: &CxxTypeExpr| {
            a == b
                || subst_alias_pattern_type(a, &rename)
                    == subst_alias_pattern_type(b, &injected_names)
        };
        // The conversion-type-id, unlike an ordinary function's return type,
        // distinguishes overloads even though they all have zero parameters.
        if let (FuncSpecialKind::ConversionOp(a), FuncSpecialKind::ConversionOp(b)) =
            (&f.special, &decl.special)
        {
            return same(a, b);
        }
        f.params
            .iter()
            .zip(&decl.params)
            .all(|(a, b)| a.is_pack == b.is_pack && same(&a.ty, &b.ty))
    }

    pub(super) fn find_out_of_line_method_def(
        &self,
        cls_ns: &[String],
        cls_name: &str,
        decl: &CxxFuncAst,
    ) -> Option<usize> {
        // This index includes namespace declarations, but not specializations
        // or copies already attached to other concrete classes.
        for &index in self.func_by_short_name.get(&decl.name)? {
            let f = &self.func_asts[index];
            if f.body.is_none() || f.in_class || f.ref_qual != decl.ref_qual {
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
                // A member of an inline namespace may be defined in its parent.
                let imported = self.using_namespaces.get(&full_enc_ns.join("::"));
                if !imported.is_some_and(|paths| paths.iter().any(|ns| ns == cls_ns)) {
                    continue;
                }
            }
            let same_kind = match (&decl.special, &f.special) {
                (FuncSpecialKind::Destructor, FuncSpecialKind::Destructor) => true,
                (FuncSpecialKind::Constructor { .. }, FuncSpecialKind::Constructor { .. }) => {
                    f.params.len() == decl.params.len()
                }
                (FuncSpecialKind::ConversionOp(_), FuncSpecialKind::ConversionOp(_)) => {
                    f.is_const_method == decl.is_const_method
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
                let Some(own_start) = f.tparams.len().checked_sub(decl.tparams.len()) else {
                    continue;
                };
                let same_param_types = Self::same_param_types(f, decl, own_start);
                if same_param_types {
                    return Some(index);
                }
            }
        }
        None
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

    /// 2-Pass Structural Unification + SFINAE Verification for C++17/20 partial specializations:
    /// - Pass 1 deduces template arguments from all deducible positions (deferring non-deduced
    ///   contexts like `std::void_t<typename T::type>`, `__enable_if_t<B>`, `decltype(...)`).
    /// - Pass 2 substitutes `env` back into `patterns`; any substitution `Err` is treated as SFINAE
    ///   (`None`), and the substituted concrete arguments must equal `actuals`!
    pub(super) fn unify_partial_specialization(
        &mut self,
        spec_ns: &[String],
        tparams: &[CxxTemplateParam],
        patterns: &[CxxTemplateArgExpr],
        actuals: &[ConcreteTemplateArg],
        requires: Option<&CxxExpr>,
    ) -> Option<TemplateSubstEnv> {
        self.try_substitution(|this| {
            let env = this.unify_partial_specialization_inner(spec_ns, tparams, patterns, actuals)?;
            if !this.check_type_param_constraints(tparams, spec_ns, None, &env)
                || requires.is_some_and(|e| !this.eval_constraint_satisfied(e, spec_ns, None, &env))
            {
                return None;
            }
            Some(env)
        })
    }

    fn unify_partial_specialization_inner(
        &mut self,
        spec_ns: &[String],
        tparams: &[CxxTemplateParam],
        patterns: &[CxxTemplateArgExpr],
        actuals: &[ConcreteTemplateArg],
    ) -> Option<TemplateSubstEnv> {
        let mut env = TemplateSubstEnv::default();
        let mut had_deferred = false;
        if !self.unify_arg_list_pass1(
            spec_ns,
            tparams,
            patterns,
            actuals,
            &mut env,
            &mut had_deferred,
        ) {
            return None;
        }
        for tp in tparams {
            match tp {
                CxxTemplateParam::Type {
                    name,
                    is_pack: false,
                    default,
                    ..
                } => {
                    if !env.types.contains_key(name) {
                        let def_ty = default.as_ref()?;
                        let t = self.resolve_type_expr(def_ty, spec_ns, None, &env).ok()?;
                        env.types.insert(name.clone(), t);
                    }
                }
                CxxTemplateParam::Type {
                    name,
                    is_pack: true,
                    ..
                } => {
                    if !env.type_packs.contains_key(name) {
                        return None;
                    }
                }
                CxxTemplateParam::NonType {
                    name,
                    ty: p_ty_e,
                    is_pack: false,
                    default,
                } => {
                    let p_ty = self.resolve_type_expr(p_ty_e, spec_ns, None, &env).ok()?;
                    if !env.nttps.contains_key(name) {
                        let def_e = default.as_ref()?;
                        let bty = match *p_ty.unqualified() {
                            CxxType::Builtin(b) => b,
                            CxxType::Enum(eid) => self.enums[eid.0 as usize].underlying_ty,
                            _ => BuiltinType::Int,
                        };
                        let locals = env.to_constexpr_locals();
                        let val = self
                            .eval_cxx_constexpr(def_e, spec_ns, None, &env, &locals)
                            .ok()?
                            .as_i128()
                            .ok()?;
                        env.nttps.insert(name.clone(), (bty, val));
                    }
                }
                CxxTemplateParam::NonType {
                    name,
                    is_pack: true,
                    ..
                } => {
                    if !env.nttp_packs.contains_key(name) {
                        return None;
                    }
                }
            }
        }
        if had_deferred {
            let resolved_pats = self
                .resolve_concrete_template_args(patterns, None, spec_ns, None, &env)
                .ok()?;
            if resolved_pats.len() != actuals.len() {
                return None;
            }
            for (rp, act) in resolved_pats.iter().zip(actuals.iter()) {
                let eq = match (rp, act) {
                    (ConcreteTemplateArg::Type(t1), ConcreteTemplateArg::Type(t2)) => t1 == t2,
                    (
                        ConcreteTemplateArg::Int { val: v1, .. },
                        ConcreteTemplateArg::Int { val: v2, .. },
                    ) => v1 == v2,
                    _ => false,
                };
                if !eq {
                    return None;
                }
            }
        }
        Some(env)
    }

    pub(super) fn is_nondeduced_type_pattern(&self, spec_ns: &[String], pat: &CxxTypeExpr) -> bool {
        match pat {
            CxxTypeExpr::Decltype { .. }
            | CxxTypeExpr::TypeTransform { .. }
            | CxxTypeExpr::UnderlyingType(_) => true,
            CxxTypeExpr::Named(qn) => {
                // Qualified nested dependent type (`typename T::type` / `__enable_if_t<...>::type`)
                if qn.segments.len() >= 2 && self.resolve_class_group_fq(spec_ns, qn, qn.segments.len()).is_none() {
                    return true;
                }
                // Alias template (e.g. `std::void_t<...>`, `__enable_if_t<...>`)
                if qn.segments.last().is_some_and(|(_, ta)| ta.is_some())
                    && self
                        .resolve_class_group_fq(spec_ns, qn, qn.segments.len())
                        .is_none()
                {
                    let rel = qn
                        .segments
                        .iter()
                        .map(|(s, _)| s.as_str())
                        .collect::<Vec<_>>()
                        .join("::");
                    let is_alias_tmpl = if qn.global_root {
                        self.alias_asts.contains_key(&rel)
                    } else {
                        self.search_namespaces(spec_ns)
                            .into_iter()
                            .any(|p| self.alias_asts.contains_key(&join_ns_name(&p, &rel)))
                    };
                    if is_alias_tmpl {
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn unify_arg_list_pass1(
        &self,
        spec_ns: &[String],
        tparams: &[CxxTemplateParam],
        patterns: &[CxxTemplateArgExpr],
        actuals: &[ConcreteTemplateArg],
        env: &mut TemplateSubstEnv,
        had_deferred: &mut bool,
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
            let is_nondeduced = match (pat, &actuals[ai]) {
                (CxxTemplateArgExpr::Type(te), ConcreteTemplateArg::Type(_)) => {
                    self.is_nondeduced_type_pattern(spec_ns, te)
                }
                (CxxTemplateArgExpr::Expr(e), ConcreteTemplateArg::Int { .. }) => {
                    let is_bare_tp = matches!(e, CxxExpr::Name(qn) if qn.as_single_ident().is_some_and(|nm| tparams.iter().any(|p| p.name() == nm)));
                    !is_bare_tp && pattern_literal_value(e).is_none()
                }
                _ => false,
            };
            if is_nondeduced {
                *had_deferred = true;
                ai += 1;
                continue;
            }
            if !self.unify_single_arg(spec_ns, tparams, pat, &actuals[ai], env) {
                return false;
            }
            ai += 1;
        }
        ai == actuals.len()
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
        spec_ns: &[String],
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
        if let Some(pname) = single_name
            && let Some(tp) = tparams.iter().find(|p| p.name() == pname && p.is_pack())
        {
            return match tp {
                CxxTemplateParam::Type { .. } => {
                    let mut ts = Vec::with_capacity(slice.len());
                    for item in slice {
                        let ConcreteTemplateArg::Type(t) = item else {
                            return false;
                        };
                        ts.push(t.clone());
                    }
                    if let Some(prev) = env.type_packs.get(pname) {
                        return prev == &ts;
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
                    if let Some(prev) = env.nttp_packs.get(pname) {
                        return prev == &ns;
                    }
                    env.nttp_packs.insert(pname.to_string(), ns);
                    true
                }
            };
        }

        // Structured pack pattern (`const _Ts*...`, `Wrapper<_Ts>...`):
        if let CxxTemplateArgExpr::Type(pat_te) = inner_pat
            && let Some(pack_name) = Self::find_type_pack_name_in_param(pat_te, tparams)
        {
            let single_tp = vec![CxxTemplateParam::Type {
                name: pack_name.clone(),
                is_pack: false,
                default: None,
                constraint: None,
            }];
            let mut deduced = Vec::with_capacity(slice.len());
            for item in slice {
                let ConcreteTemplateArg::Type(act_t) = item else {
                    return false;
                };
                let mut tmp = TemplateSubstEnv::default();
                if !self.unify_type_pattern(spec_ns, &single_tp, pat_te, act_t, &mut tmp) {
                    return false;
                }
                let Some(t) = tmp.types.remove(&pack_name) else {
                    return false;
                };
                deduced.push(t);
            }
            if let Some(prev) = env.type_packs.get(&pack_name) {
                return prev == &deduced;
            }
            env.type_packs.insert(pack_name, deduced);
            return true;
        }
        false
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
                        && let Some(&(_, bound)) = env.nttps.get(name)
                    {
                        return bound == *act_val;
                    }
                    if let CxxTypeExpr::Named(qn) = texpr
                        && let Some(name) = qn.as_single_ident()
                        && let Some(CxxTemplateParam::NonType { is_pack: false, .. }) =
                            tparams.iter().find(|p| p.name() == name)
                    {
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
                        if let Some(&(_, bound)) = env.nttps.get(name) {
                            return bound == *act_val;
                        }
                        if let Some(CxxTemplateParam::NonType { is_pack: false, .. }) =
                            tparams.iter().find(|p| p.name() == name)
                        {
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
                    // Constant alias templates like `template<typename...> using void_t = void;`
                    // expand directly to `void` regardless of arity!
                    if matches!(alias_ast.target, CxxTypeExpr::Builtin(_)) {
                        return Some(alias_ast.target.clone());
                    }
                    let mut map: FxHashMap<String, CxxTemplateArgExpr> = FxHashMap::default();
                    // 1:1 syntactic mapping: a pack parameter must be fed by exactly one
                    // pack-expansion argument (`index_sequence<Is...>`), a scalar one by a scalar.
                    if alias_ast.tparams.len() == targs.len()
                        && alias_ast.tparams.iter().zip(targs.iter()).all(|(tp, ta)| {
                            tp.is_pack() == matches!(ta, CxxTemplateArgExpr::PackExpand(_))
                        })
                    {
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
            CxxTypeExpr::Attributed { inner, .. } => {
                self.unify_type_pattern(spec_ns, tparams, inner, actual, env)
            }
            CxxTypeExpr::VectorBytes { elem, bytes } => {
                let CxxType::Vector {
                    elem: act_elem,
                    lanes: act_lanes,
                } = actual
                else {
                    return false;
                };
                if let Some(bv) = pattern_literal_value(bytes)
                    && bv != 16
                {
                    return false;
                } else if let CxxExpr::Name(qn) = bytes.as_ref()
                    && let Some(nm) = qn.as_single_ident()
                    && let Some(CxxTemplateParam::NonType { is_pack: false, .. }) =
                        tparams.iter().find(|p| p.name() == nm)
                {
                    if let Some(&(_, prev)) = env.nttps.get(nm)
                        && prev != 16
                    {
                        return false;
                    }
                    env.nttps.insert(nm.to_string(), (BuiltinType::ULong, 16));
                }
                let _ = act_lanes;
                self.unify_type_pattern(
                    spec_ns,
                    tparams,
                    elem,
                    &CxxType::Builtin(*act_elem),
                    env,
                )
            }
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
            CxxTypeExpr::MemberPtr {
                class_ty: cls_p,
                member_ty: mem_p,
            } => {
                let CxxType::MemberPtr {
                    class_ty: cls_a,
                    member_ty: mem_a,
                } = actual
                else {
                    return false;
                };
                self.unify_type_pattern(spec_ns, tparams, cls_p, cls_a, env)
                    && self.unify_type_pattern(spec_ns, tparams, mem_p, mem_a, env)
            }
            CxxTypeExpr::Function {
                ret: ret_p,
                params: params_p,
                is_variadic,
                is_const,
                is_volatile,
                ref_qual,
                is_noexcept,
            } => {
                let CxxType::Function(aft) = actual else {
                    return false;
                };
                if *is_variadic != aft.is_variadic
                    || *is_const != aft.is_const
                    || *is_volatile != aft.is_volatile
                    || *ref_qual != aft.ref_qual
                    || *is_noexcept != aft.is_noexcept
                {
                    return false;
                }
                if !self.unify_type_pattern(spec_ns, tparams, ret_p, &aft.ret, env) {
                    return false;
                }
                let p_args: Vec<CxxTemplateArgExpr> = params_p
                    .iter()
                    .map(|p| match p {
                        CxxTypeExpr::PackExpand(inner) => CxxTemplateArgExpr::PackExpand(Box::new(
                            CxxTemplateArgExpr::Type((**inner).clone()),
                        )),
                        other => CxxTemplateArgExpr::Type(other.clone()),
                    })
                    .collect();
                let a_args: Vec<ConcreteTemplateArg> = aft
                    .params
                    .iter()
                    .cloned()
                    .map(ConcreteTemplateArg::Type)
                    .collect();
                self.unify_arg_list(spec_ns, tparams, &p_args, &a_args, env)
            }
            CxxTypeExpr::Array(elem_p, opt_len_p) => {
                let CxxType::Array(elem_a, act_len) = actual else {
                    return false;
                };
                // `T[]` only matches arrays of unknown bound, `T[N]` only bounded ones.
                if opt_len_p.is_none() != (*act_len == 0) {
                    return false;
                }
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

                if let Some(single) = qn.as_single_ident()
                    && let Some(previous) = env.types.get(single)
                {
                    return previous == actual;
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

    // --- C++20 `concept`, `requires` Expressions & C++17 Variable Templates ---

    /// Check whether `cid` is `std::initializer_list<E>` (returns `Some(E)`).
    pub(super) fn is_std_initializer_list_class(&self, cid: ClassId) -> Option<CxxType> {
        let cls = &self.classes[cid.0 as usize];
        if cls.name != "initializer_list" {
            return None;
        }
        let in_std = cls.ns_path.first().is_some_and(|s| s == "std");
        if !in_std {
            return None;
        }
        match cls.targs.as_deref() {
            Some([ConcreteTemplateArg::Type(elem_ty)]) => Some(elem_ty.clone()),
            _ => None,
        }
    }

    pub(super) fn resolve_concept_fq(
        &self,
        ns: &[String],
        qn: &CxxQualName,
    ) -> Option<String> {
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
        if qn.global_root {
            return self.concept_asts.contains_key(&rel).then_some(rel);
        }
        for pfx in self.search_namespaces(ns) {
            let cand = join_ns_name(&pfx, &rel);
            if self.concept_asts.contains_key(&cand) {
                return Some(cand);
            }
        }
        None
    }

    /// Evaluate a concept-id `Concept<Args...>` if `qn` names a C++20 `concept`.
    pub(super) fn try_eval_concept_id(
        &mut self,
        qn: &CxxQualName,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Option<Result<bool, String>> {
        let raw_targs = qn.segments.last()?.1.as_deref()?;
        let fq = self.resolve_concept_fq(caller_ns, qn)?;
        let concept = self.concept_asts.get(&fq)?.clone();
        Some(self.eval_concept_ast(&concept, raw_targs, caller_ns, caller_class, caller_env))
    }

    fn eval_concept_ast(
        &mut self,
        concept: &CxxConceptAst,
        raw_targs: &[CxxTemplateArgExpr],
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<bool, String> {
        let Ok(mut args) = self.resolve_concrete_template_args(
            raw_targs,
            Some(&concept.tparams),
            caller_ns,
            caller_class,
            caller_env,
        ) else {
            return Ok(false);
        };
        if args.len() < concept.tparams.len() {
            let mut tmp_env = TemplateSubstEnv::default();
            for (tp, a) in concept.tparams.iter().zip(args.iter()) {
                Self::bind_single_tparam(&mut tmp_env, tp, a);
            }
            for tp in &concept.tparams[args.len()..] {
                match tp {
                    CxxTemplateParam::Type {
                        default: Some(def_ty),
                        ..
                    } => {
                        let Ok(t) =
                            self.resolve_type_expr(def_ty, &concept.ns_path, None, &tmp_env)
                        else {
                            return Ok(false);
                        };
                        let ca = ConcreteTemplateArg::Type(t);
                        Self::bind_single_tparam(&mut tmp_env, tp, &ca);
                        args.push(ca);
                    }
                    CxxTemplateParam::NonType {
                        ty: p_ty_e,
                        default: Some(def_e),
                        ..
                    } => {
                        let Ok(p_ty) =
                            self.resolve_type_expr(p_ty_e, &concept.ns_path, None, &tmp_env)
                        else {
                            return Ok(false);
                        };
                        let bty = match *p_ty.unqualified() {
                            CxxType::Builtin(b) => b,
                            CxxType::Enum(eid) => self.enums[eid.0 as usize].underlying_ty,
                            _ => BuiltinType::Int,
                        };
                        let locals = tmp_env.to_constexpr_locals();
                        let Ok(cv) = self.eval_cxx_constexpr(
                            def_e,
                            &concept.ns_path,
                            None,
                            &tmp_env,
                            &locals,
                        ) else {
                            return Ok(false);
                        };
                        let Ok(v) = cv.as_i128() else {
                            return Ok(false);
                        };
                        let ca = ConcreteTemplateArg::Int { ty: bty, val: v };
                        Self::bind_single_tparam(&mut tmp_env, tp, &ca);
                        args.push(ca);
                    }
                    CxxTemplateParam::Type { is_pack: true, .. }
                    | CxxTemplateParam::NonType { is_pack: true, .. } => break,
                    _ => return Ok(false),
                }
            }
        }
        let mut c_env = TemplateSubstEnv::default();
        if self
            .bind_template_params_with_packs(&concept.tparams, &args, &mut c_env)
            .is_err()
        {
            return Ok(false);
        }
        Ok(self.eval_constraint_satisfied(&concept.expr, &concept.ns_path, None, &c_env))
    }

    /// Evaluate a C++20 constraint expression with short-circuit `&&` / `||` and SFINAE -> `false`
    /// on invalid atomic constraints (`[temp.constr.atomic]`).
    pub(super) fn eval_constraint_satisfied(
        &mut self,
        expr: &CxxExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> bool {
        match expr {
            CxxExpr::Binary {
                op: BinOp::LogAnd,
                lhs,
                rhs,
            } => {
                self.eval_constraint_satisfied(lhs, ns, cur_class, env)
                    && self.eval_constraint_satisfied(rhs, ns, cur_class, env)
            }
            CxxExpr::Binary {
                op: BinOp::LogOr,
                lhs,
                rhs,
            } => {
                self.eval_constraint_satisfied(lhs, ns, cur_class, env)
                    || self.eval_constraint_satisfied(rhs, ns, cur_class, env)
            }
            CxxExpr::Requires { params, reqs } => {
                self.eval_requires_expr(params, reqs, ns, cur_class, env)
            }
            other => {
                let locals = env.to_constexpr_locals();
                self.eval_cxx_constexpr(other, ns, cur_class, env, &locals)
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
            }
        }
    }

    /// Check `template<Concept T>` / `template<Concept<Args...> T>` type-constraints on `tparams`.
    pub(super) fn check_type_param_constraints(
        &mut self,
        tparams: &[CxxTemplateParam],
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> bool {
        for tp in tparams {
            let CxxTemplateParam::Type {
                name,
                is_pack,
                constraint: Some(cqn),
                ..
            } = tp
            else {
                continue;
            };
            let check_one = |this: &mut Self, ty: &CxxType| -> bool {
                let mut full_qn = cqn.clone();
                let ty_arg = CxxTemplateArgExpr::Type(this.cxx_type_to_expr(ty));
                let last = full_qn.segments.last_mut().unwrap();
                match &mut last.1 {
                    Some(existing) => existing.insert(0, ty_arg),
                    None => last.1 = Some(vec![ty_arg]),
                }
                this.try_eval_concept_id(&full_qn, ns, cur_class, env)
                    .and_then(|r| r.ok())
                    .unwrap_or(false)
            };
            if *is_pack {
                let Some(ts) = env.type_packs.get(name).cloned() else {
                    return false;
                };
                for t in &ts {
                    if !check_one(self, t) {
                        return false;
                    }
                }
            } else {
                let Some(t) = env.types.get(name).cloned() else {
                    return false;
                };
                if !check_one(self, &t) {
                    return false;
                }
            }
        }
        true
    }

    /// C++20 `[temp.constr.normal]` & `[temp.constr.order]` DNF/CNF constraint normalization and
    /// subsumption (`P` subsumes `Q` iff every disjunctive clause of `DNF(P)` intersects every
    /// conjunctive clause of `CNF(Q)`), plus `[temp.func.order]` function template partial ordering!
    pub(super) fn func_constraints_subsume(&self, a_idx: usize, b_idx: usize) -> bool {
        let a = &self.func_asts[a_idx];
        let b = &self.func_asts[b_idx];
        let p = self.normalize_decl_constraints(
            &a.ns_path,
            &a.tparams,
            a.requires_clause.as_ref(),
            &format!("fn:{a_idx}"),
            None,
        );
        let q = self.normalize_decl_constraints(
            &b.ns_path,
            &b.tparams,
            b.requires_clause.as_ref(),
            &format!("fn:{b_idx}"),
            None,
        );
        Self::norm_constraint_subsumes(&p, &q)
    }

    pub(super) fn class_partial_constraints_subsume(&self, a_idx: usize, b_idx: usize) -> bool {
        let a = &self.class_asts[a_idx];
        let b = &self.class_asts[b_idx];
        let mut b_map: Option<FxHashMap<String, String>> = None;
        if let (Some(ap), Some(bp)) = (&a.spec_pattern, &b.spec_pattern) {
            let p_side = PatternSide {
                ns: &b.ns_path,
                tparams: &b.tparams,
            };
            let a_side = PatternSide {
                ns: &a.ns_path,
                tparams: &a.tparams,
            };
            let mut bindings = FxHashMap::default();
            if self.unify_pattern_lists(&p_side, bp, &a_side, ap, &mut bindings) {
                let a_pos = Self::positional_param_map(&a.tparams);
                b_map = Some(Self::mapped_param_map(&b.tparams, &bindings, &a_pos));
            }
        }
        let p = self.normalize_decl_constraints(
            &a.ns_path,
            &a.tparams,
            a.requires_clause.as_ref(),
            &format!("cls:{a_idx}"),
            None,
        );
        let q = self.normalize_decl_constraints(
            &b.ns_path,
            &b.tparams,
            b.requires_clause.as_ref(),
            &format!("cls:{b_idx}"),
            b_map.as_ref(),
        );
        Self::norm_constraint_subsumes(&p, &q)
    }

    pub(super) fn var_partial_constraints_subsume(&self, a_idx: usize, b_idx: usize) -> bool {
        let a = &self.var_template_asts[a_idx];
        let b = &self.var_template_asts[b_idx];
        let mut b_map: Option<FxHashMap<String, String>> = None;
        if let (Some(ap), Some(bp)) = (&a.spec_pattern, &b.spec_pattern) {
            let p_side = PatternSide {
                ns: &b.ns_path,
                tparams: &b.tparams,
            };
            let a_side = PatternSide {
                ns: &a.ns_path,
                tparams: &a.tparams,
            };
            let mut bindings = FxHashMap::default();
            if self.unify_pattern_lists(&p_side, bp, &a_side, ap, &mut bindings) {
                let a_pos = Self::positional_param_map(&a.tparams);
                b_map = Some(Self::mapped_param_map(&b.tparams, &bindings, &a_pos));
            }
        }
        let p = self.normalize_decl_constraints(
            &a.ns_path,
            &a.tparams,
            a.requires_clause.as_ref(),
            &format!("vt:{a_idx}"),
            None,
        );
        let q = self.normalize_decl_constraints(
            &b.ns_path,
            &b.tparams,
            b.requires_clause.as_ref(),
            &format!("vt:{b_idx}"),
            b_map.as_ref(),
        );
        Self::norm_constraint_subsumes(&p, &q)
    }

    /// ISO C++ `[temp.func.order]` / `[temp.deduct.partial]`: returns `true` if function template `a_idx`
    /// is at least as specialized as function template `b_idx` for a call with `n_call_args` arguments.
    pub(super) fn func_template_at_least_as_specialized(
        &self,
        a_idx: usize,
        b_idx: usize,
        n_call_args: usize,
    ) -> bool {
        let a = &self.func_asts[a_idx];
        let b = &self.func_asts[b_idx];
        if a.tparams.is_empty() || b.tparams.is_empty() {
            return false;
        }
        let a_has_pack = a.params.last().is_some_and(|p| p.is_pack);
        let b_has_pack = b.params.last().is_some_and(|p| p.is_pack);
        let n_fixed_a = if a_has_pack {
            a.params.len() - 1
        } else {
            a.params.len()
        };
        let n_fixed_b = if b_has_pack {
            b.params.len() - 1
        } else {
            b.params.len()
        };
        let n_cmp = if !a_has_pack && !b_has_pack {
            n_call_args.min(a.params.len()).min(b.params.len())
        } else {
            n_call_args.max(n_fixed_a).max(n_fixed_b)
        };

        let p_side = PatternSide {
            ns: &b.ns_path,
            tparams: &b.tparams,
        };
        let a_side = PatternSide {
            ns: &a.ns_path,
            tparams: &a.tparams,
        };
        let mut bindings: FxHashMap<String, Vec<CxxTemplateArgExpr>> = FxHashMap::default();
        let mut b_used_params: Vec<&CxxTypeExpr> = Vec::new();

        for i in 0..n_cmp {
            let b_p = if i < n_fixed_b {
                Some((&b.params[i].ty, false))
            } else if b_has_pack {
                Some((&b.params.last().unwrap().ty, true))
            } else {
                None
            };
            let a_p = if i < n_fixed_a {
                Some((&a.params[i].ty, false))
            } else if a_has_pack {
                Some((&a.params.last().unwrap().ty, true))
            } else {
                None
            };
            let (Some((b_te, b_is_pack)), Some((a_te, a_is_pack))) = (b_p, a_p) else {
                return false;
            };
            b_used_params.push(b_te);
            if a_is_pack && !b_is_pack {
                // `A` takes a pack where `B` takes a fixed parameter: `A` is NOT more specialized than `B`.
                return false;
            }
            if b_is_pack && !a_is_pack {
                // `B` has a trailing parameter pack matching `A`'s remaining fixed argument(s).
                let (_, _, b_inner) = Self::peel_ref_for_partial_order(b_te);
                let (_, _, a_inner) = Self::peel_ref_for_partial_order(a_te);
                let mut elem_bind: FxHashMap<String, Vec<CxxTemplateArgExpr>> = FxHashMap::default();
                let single_p_params: Vec<CxxTemplateParam> = b
                    .tparams
                    .iter()
                    .map(|tp| match tp {
                        CxxTemplateParam::Type {
                            name,
                            default,
                            constraint,
                            ..
                        } => CxxTemplateParam::Type {
                            name: name.clone(),
                            is_pack: false,
                            default: default.clone(),
                            constraint: constraint.clone(),
                        },
                        CxxTemplateParam::NonType {
                            name, ty, default, ..
                        } => CxxTemplateParam::NonType {
                            name: name.clone(),
                            ty: ty.clone(),
                            is_pack: false,
                            default: default.clone(),
                        },
                    })
                    .collect();
                let single_b_side = PatternSide {
                    ns: &b.ns_path,
                    tparams: &single_p_params,
                };
                if !self.unify_pattern_type(
                    &single_b_side,
                    b_inner,
                    &a_side,
                    a_inner,
                    &mut elem_bind,
                ) {
                    return false;
                }
                for (k, v) in elem_bind {
                    let is_b_pack = b.tparams.iter().any(|tp| tp.name() == k && tp.is_pack());
                    if is_b_pack {
                        bindings.entry(k).or_default().extend(v);
                    } else if let Some(prev) = bindings.get(&k) {
                        if *prev != v {
                            return false;
                        }
                    } else {
                        bindings.insert(k, v);
                    }
                }
                continue;
            }
            if b_is_pack && a_is_pack {
                let (_, _, b_inner) = Self::peel_ref_for_partial_order(b_te);
                let (_, _, a_inner) = Self::peel_ref_for_partial_order(a_te);
                let single_b: Vec<CxxTemplateParam> =
                    Self::depack_tparams_for_partial_order(&b.tparams);
                let single_a: Vec<CxxTemplateParam> =
                    Self::depack_tparams_for_partial_order(&a.tparams);
                let sb_side = PatternSide {
                    ns: &b.ns_path,
                    tparams: &single_b,
                };
                let sa_side = PatternSide {
                    ns: &a.ns_path,
                    tparams: &single_a,
                };
                if !self.unify_pattern_type(&sb_side, b_inner, &sa_side, a_inner, &mut bindings) {
                    return false;
                }
                break;
            }

            // `[temp.deduct.partial]/7-9`: reference & top-level cv handling!
            let (b_lref, b_rref, b_stripped) = Self::peel_ref_for_partial_order(b_te);
            let (a_lref, a_rref, a_stripped) = Self::peel_ref_for_partial_order(a_te);
            let b_was_ref = b_lref || b_rref;
            let a_was_ref = a_lref || a_rref;
            if b_was_ref && a_was_ref {
                // `[temp.deduct.partial]/9`: lvalue reference `T&` is more specialized than rvalue
                // reference `T&&` (so `B = T&` does NOT match `A = T&&`!).
                if b_lref && a_rref {
                    return false;
                }
                if !self.unify_pattern_type(&p_side, b_stripped, &a_side, a_stripped, &mut bindings)
                {
                    return false;
                }
            } else {
                let b_unqual = Self::strip_top_cv_type_expr(b_stripped);
                let a_unqual = Self::strip_top_cv_type_expr(a_stripped);
                if !self.unify_pattern_type(&p_side, b_unqual, &a_side, a_unqual, &mut bindings) {
                    return false;
                }
            }
        }

        // Handle trailing empty pack in `B` when `n_cmp == n_fixed_b` (`f(T)` vs `f(T, Ts...)` on 1 arg)!
        if b_has_pack && n_cmp == n_fixed_b {
            b_used_params.push(&b.params.last().unwrap().ty);
            for tp in &b.tparams {
                if tp.is_pack()
                    && Self::type_expr_mentions_fn_tparam(
                        &b.params.last().unwrap().ty,
                        std::slice::from_ref(tp),
                    )
                {
                    bindings.entry(tp.name().to_string()).or_default();
                }
            }
        }

        // `[temp.deduct.partial]/11`: every template parameter of `B` that is actually used in the
        // compared function parameter types must have been deduced!
        for tp in &b.tparams {
            let used = b_used_params
                .iter()
                .any(|pte| Self::type_expr_mentions_fn_tparam(pte, std::slice::from_ref(tp)));
            if used && !bindings.contains_key(tp.name()) {
                return false;
            }
        }
        true
    }

    fn peel_ref_for_partial_order(te: &CxxTypeExpr) -> (bool, bool, &CxxTypeExpr) {
        match te {
            CxxTypeExpr::LValueRef(inner) => (true, false, inner),
            CxxTypeExpr::RValueRef(inner) => (false, true, inner),
            other => (false, false, other),
        }
    }

    fn strip_top_cv_type_expr(mut te: &CxxTypeExpr) -> &CxxTypeExpr {
        while let CxxTypeExpr::Const(i) | CxxTypeExpr::Volatile(i) = te {
            te = i;
        }
        te
    }

    fn depack_tparams_for_partial_order(tparams: &[CxxTemplateParam]) -> Vec<CxxTemplateParam> {
        tparams
            .iter()
            .map(|tp| match tp {
                CxxTemplateParam::Type {
                    name,
                    default,
                    constraint,
                    ..
                } => CxxTemplateParam::Type {
                    name: name.clone(),
                    is_pack: false,
                    default: default.clone(),
                    constraint: constraint.clone(),
                },
                CxxTemplateParam::NonType {
                    name, ty, default, ..
                } => CxxTemplateParam::NonType {
                    name: name.clone(),
                    ty: ty.clone(),
                    is_pack: false,
                    default: default.clone(),
                },
            })
            .collect()
    }

    fn positional_param_map(tparams: &[CxxTemplateParam]) -> FxHashMap<String, String> {
        tparams
            .iter()
            .enumerate()
            .map(|(i, tp)| (tp.name().to_string(), format!("$TP{i}")))
            .collect()
    }

    fn mapped_param_map(
        b_tparams: &[CxxTemplateParam],
        bindings: &FxHashMap<String, Vec<CxxTemplateArgExpr>>,
        a_map: &FxHashMap<String, String>,
    ) -> FxHashMap<String, String> {
        let mut out = FxHashMap::default();
        for (i, tp) in b_tparams.iter().enumerate() {
            let mapped = if let Some(args) = bindings.get(tp.name()) {
                args.iter()
                    .map(|arg| Self::format_targ_for_constraint(arg, a_map))
                    .collect::<Vec<_>>()
                    .join(",")
            } else {
                format!("$TP{i}")
            };
            out.insert(tp.name().to_string(), mapped);
        }
        out
    }

    fn normalize_decl_constraints(
        &self,
        ns: &[String],
        tparams: &[CxxTemplateParam],
        requires_clause: Option<&CxxExpr>,
        decl_tag: &str,
        override_map: Option<&FxHashMap<String, String>>,
    ) -> NormConstraint {
        let owned_map;
        let param_map = if let Some(m) = override_map {
            m
        } else {
            owned_map = Self::positional_param_map(tparams);
            &owned_map
        };
        let mut acc = NormConstraint::True;
        for tp in tparams {
            if let CxxTemplateParam::Type {
                name,
                constraint: Some(cqn),
                ..
            } = tp
            {
                let mut full_qn = cqn.clone();
                let arg_te = CxxTypeExpr::Named(CxxQualName::simple(name));
                let last = full_qn.segments.last_mut().unwrap();
                match &mut last.1 {
                    Some(existing) => existing.insert(0, CxxTemplateArgExpr::Type(arg_te)),
                    None => last.1 = Some(vec![CxxTemplateArgExpr::Type(arg_te)]),
                }
                let sub = self.normalize_constraint_expr(
                    ns,
                    &CxxExpr::Name(full_qn),
                    decl_tag,
                    param_map,
                    0,
                );
                acc = NormConstraint::and(acc, sub);
            }
        }
        if let Some(req) = requires_clause {
            let sub = self.normalize_constraint_expr(ns, req, decl_tag, param_map, 0);
            acc = NormConstraint::and(acc, sub);
        }
        acc
    }

    fn normalize_constraint_expr(
        &self,
        ns: &[String],
        expr: &CxxExpr,
        origin_tag: &str,
        param_map: &FxHashMap<String, String>,
        depth: u32,
    ) -> NormConstraint {
        if depth > 24 {
            return NormConstraint::Atom(format!(
                "{origin_tag}:{}",
                Self::format_expr_for_constraint(expr, param_map)
            ));
        }
        match expr {
            CxxExpr::Binary {
                op: BinOp::LogAnd,
                lhs,
                rhs,
            } => NormConstraint::and(
                self.normalize_constraint_expr(ns, lhs, origin_tag, param_map, depth),
                self.normalize_constraint_expr(ns, rhs, origin_tag, param_map, depth),
            ),
            CxxExpr::Binary {
                op: BinOp::LogOr,
                lhs,
                rhs,
            } => NormConstraint::or(
                self.normalize_constraint_expr(ns, lhs, origin_tag, param_map, depth),
                self.normalize_constraint_expr(ns, rhs, origin_tag, param_map, depth),
            ),
            CxxExpr::Name(qn) if qn.segments.last().is_some_and(|(_, ta)| ta.is_some()) => {
                if let Some(fq) = self.resolve_concept_fq(ns, qn)
                    && let Some(concept) = self.concept_asts.get(&fq)
                {
                    let raw_targs = qn.segments.last().unwrap().1.as_deref().unwrap_or(&[]);
                    let mut sub_map = FxHashMap::default();
                    for (idx, tp) in concept.tparams.iter().enumerate() {
                        if tp.is_pack() {
                            let rest = raw_targs[idx.min(raw_targs.len())..]
                                .iter()
                                .map(|a| Self::format_targ_for_constraint(a, param_map))
                                .collect::<Vec<_>>()
                                .join(",");
                            sub_map.insert(tp.name().to_string(), rest);
                            break;
                        } else if let Some(arg) = raw_targs.get(idx) {
                            sub_map.insert(
                                tp.name().to_string(),
                                Self::format_targ_for_constraint(arg, param_map),
                            );
                        } else {
                            sub_map.insert(tp.name().to_string(), format!("$DEF{idx}"));
                        }
                    }
                    return self.normalize_constraint_expr(
                        &concept.ns_path,
                        &concept.expr,
                        &format!("concept:{fq}"),
                        &sub_map,
                        depth + 1,
                    );
                }
                NormConstraint::Atom(format!(
                    "{origin_tag}:{}",
                    Self::format_expr_for_constraint(expr, param_map)
                ))
            }
            _ => NormConstraint::Atom(format!(
                "{origin_tag}:{}",
                Self::format_expr_for_constraint(expr, param_map)
            )),
        }
    }

    fn format_targ_for_constraint(
        arg: &CxxTemplateArgExpr,
        param_map: &FxHashMap<String, String>,
    ) -> String {
        match arg {
            CxxTemplateArgExpr::Type(te) => Self::format_type_for_constraint(te, param_map),
            CxxTemplateArgExpr::Expr(e) => Self::format_expr_for_constraint(e, param_map),
            CxxTemplateArgExpr::PackExpand(inner) => {
                format!("{}...", Self::format_targ_for_constraint(inner, param_map))
            }
        }
    }

    fn format_type_for_constraint(
        te: &CxxTypeExpr,
        param_map: &FxHashMap<String, String>,
    ) -> String {
        match te {
            CxxTypeExpr::Builtin(b) => format!("{b:?}"),
            CxxTypeExpr::Named(qn) => {
                if let Some(single) = qn.as_single_ident()
                    && let Some(mapped) = param_map.get(single)
                {
                    return mapped.clone();
                }
                Self::format_qname_for_constraint(qn, param_map)
            }
            CxxTypeExpr::Const(i) => format!("const({})", Self::format_type_for_constraint(i, param_map)),
            CxxTypeExpr::Volatile(i) => format!("vol({})", Self::format_type_for_constraint(i, param_map)),
            CxxTypeExpr::Ptr(i) => format!("{}*", Self::format_type_for_constraint(i, param_map)),
            CxxTypeExpr::LValueRef(i) => format!("{}&", Self::format_type_for_constraint(i, param_map)),
            CxxTypeExpr::RValueRef(i) => format!("{}&&", Self::format_type_for_constraint(i, param_map)),
            CxxTypeExpr::Array(i, n) => format!(
                "{}[{}]",
                Self::format_type_for_constraint(i, param_map),
                n.as_ref()
                    .map_or_else(String::new, |e| Self::format_expr_for_constraint(e, param_map))
            ),
            CxxTypeExpr::PackExpand(i) => format!("{}...", Self::format_type_for_constraint(i, param_map)),
            other => format!("{other:?}"),
        }
    }

    fn format_qname_for_constraint(
        qn: &CxxQualName,
        param_map: &FxHashMap<String, String>,
    ) -> String {
        let mut s = if qn.global_root {
            String::from("::")
        } else {
            String::new()
        };
        for (idx, (seg, targs)) in qn.segments.iter().enumerate() {
            if idx > 0 {
                s.push_str("::");
            }
            if idx == 0
                && !qn.global_root
                && targs.is_none()
                && let Some(mapped) = param_map.get(seg)
            {
                s.push_str(mapped);
            } else {
                s.push_str(seg);
            }
            if let Some(args) = targs {
                s.push('<');
                for (ai, a) in args.iter().enumerate() {
                    if ai > 0 {
                        s.push(',');
                    }
                    s.push_str(&Self::format_targ_for_constraint(a, param_map));
                }
                s.push('>');
            }
        }
        s
    }

    fn format_expr_for_constraint(
        expr: &CxxExpr,
        param_map: &FxHashMap<String, String>,
    ) -> String {
        match expr {
            CxxExpr::Name(qn) => Self::format_qname_for_constraint(qn, param_map),
            CxxExpr::IntLit { val, .. } => val.to_string(),
            CxxExpr::BoolLit(b) => b.to_string(),
            CxxExpr::SizeofType(te) => {
                format!("sizeof({})", Self::format_type_for_constraint(te, param_map))
            }
            CxxExpr::AlignofType(te) => {
                format!("alignof({})", Self::format_type_for_constraint(te, param_map))
            }
            CxxExpr::Offsetof { ty, steps } => {
                format!(
                    "offsetof({},{steps:?})",
                    Self::format_type_for_constraint(ty, param_map)
                )
            }
            CxxExpr::Unary { op, expr: e } => {
                format!("({op:?} {})", Self::format_expr_for_constraint(e, param_map))
            }
            CxxExpr::Binary { op, lhs, rhs } => format!(
                "({} {op:?} {})",
                Self::format_expr_for_constraint(lhs, param_map),
                Self::format_expr_for_constraint(rhs, param_map)
            ),
            CxxExpr::Requires { params, reqs } => {
                let mut p_map: BTreeMap<String, String> =
                    param_map.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                let mut ps = Vec::with_capacity(params.len());
                for (pi, p) in params.iter().enumerate() {
                    let pt = Self::format_type_for_constraint(&p.ty, param_map);
                    ps.push(pt);
                    if !p.name.is_empty() {
                        p_map.insert(p.name.clone(), format!("$RP{pi}"));
                    }
                }
                format!("req({ps:?}:{reqs:?}:{p_map:?})")
            }
            other => format!("{other:?}"),
        }
    }

    fn norm_constraint_subsumes(p: &NormConstraint, q: &NormConstraint) -> bool {
        let cnf_q = q.to_cnf();
        if cnf_q.is_empty() {
            // `Q` is unconstrained (`True`); `P` strictly subsumes `Q` iff `P` is constrained!
            return !matches!(p, NormConstraint::True);
        }
        let dnf_p = p.to_dnf();
        dnf_p
            .iter()
            .all(|pi| cnf_q.iter().all(|qj| !pi.is_disjoint(qj)))
    }

    /// Evaluate a C++20 `requires [(Params...)] { RequiresItem... }` expression (`[expr.prim.req]`).
    pub(super) fn eval_requires_expr(
        &mut self,
        params: &[CxxParamDecl],
        reqs: &[RequiresItem],
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> bool {
        // Names of the enclosing function (its parameters and locals) stay visible inside a
        // requires-expression written in that function; the expression's own parameters shadow.
        let mut local_tys: FxHashMap<String, CxxType> = match &self.fn_param_scope {
            Some((ctx, outer)) if *ctx == cur_class => outer.clone(),
            _ => FxHashMap::default(),
        };
        for p in params {
            if p.is_pack {
                let Ok(arity) = self.determine_param_pack_arity(&p.ty, env) else {
                    return false;
                };
                for k in 0..arity {
                    let sub = self.subst_type_pack_elem(&p.ty, k, env);
                    let Ok(t) = self.resolve_type_expr(&sub, ns, cur_class, env) else {
                        return false;
                    };
                    local_tys.insert(format!("__pack_{}_{}", p.name, k), t);
                }
            } else {
                let Ok(t) = self.resolve_type_expr(&p.ty, ns, cur_class, env) else {
                    return false;
                };
                local_tys.insert(p.name.clone(), t);
            }
        }

        for item in reqs {
            match item {
                RequiresItem::Simple(e) => {
                    if self
                        .infer_expr_unevaluated_ext(e, &local_tys, ns, cur_class, env)
                        .is_err()
                    {
                        return false;
                    }
                }
                RequiresItem::Type(te) => {
                    if self.resolve_type_expr(te, ns, cur_class, env).is_err() {
                        return false;
                    }
                }
                RequiresItem::Nested(ce) => {
                    if !self.eval_constraint_satisfied(ce, ns, cur_class, env) {
                        return false;
                    }
                }
                RequiresItem::Compound {
                    expr,
                    is_noexcept,
                    ret_constraint,
                } => {
                    let Ok((expr_ty, val_cat, can_throw)) =
                        self.infer_expr_unevaluated_ext(expr, &local_tys, ns, cur_class, env)
                    else {
                        return false;
                    };
                    if *is_noexcept && can_throw {
                        return false;
                    }
                    if let Some(rc_te) = ret_constraint {
                        let decl_ty = match val_cat {
                            super::overload::ValueCat::LValue => {
                                CxxType::LValueRef(Box::new(expr_ty.non_ref().clone()))
                            }
                            super::overload::ValueCat::XValue => {
                                CxxType::RValueRef(Box::new(expr_ty.non_ref().clone()))
                            }
                            super::overload::ValueCat::PrValue => expr_ty.non_ref().clone(),
                        };
                        if let CxxTypeExpr::Named(cqn) = rc_te
                            && self.resolve_concept_fq(ns, cqn).is_some()
                        {
                            let mut full_qn = cqn.clone();
                            let d_arg = CxxTemplateArgExpr::Type(self.cxx_type_to_expr(&decl_ty));
                            let last = full_qn.segments.last_mut().unwrap();
                            match &mut last.1 {
                                Some(existing) => existing.insert(0, d_arg),
                                None => last.1 = Some(vec![d_arg]),
                            }
                            let ok = self
                                .try_eval_concept_id(&full_qn, ns, cur_class, env)
                                .and_then(|r| r.ok())
                                .unwrap_or(false);
                            if !ok {
                                return false;
                            }
                        } else {
                            let Ok(target_ty) =
                                self.resolve_type_expr(rc_te, ns, cur_class, env)
                            else {
                                return false;
                            };
                            let is_lv = matches!(val_cat, super::overload::ValueCat::LValue);
                            if decl_ty != target_ty
                                && !(decl_ty.is_void() && target_ty.is_void())
                                && self
                                    .conversion_cost(expr_ty.non_ref(), is_lv, &target_ty)
                                    .is_none()
                            {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        true
    }

    /// Resolve and evaluate a C++17 variable template specialization (`is_same_v<T, U>`, `is_pointer_v<T*>`, ...).
    pub(super) fn try_eval_var_template(
        &mut self,
        qn: &CxxQualName,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Option<Result<(CxxType, ConstVal), String>> {
        let raw_targs = qn.segments.last()?.1.as_deref()?;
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
        if !qn.global_root && qn.segments.len() == 1 && let Some(owner) = caller_class {
            let member = format!("{}::{rel}", self.classes[owner.0 as usize].canonical_key);
            if self.var_template_groups.contains_key(&member) {
                return Some(self.eval_var_template_fq(
                    &member, raw_targs, caller_ns, caller_class, caller_env,
                ));
            }
        }
        let fq = if qn.global_root {
            self.var_template_groups.contains_key(&rel).then_some(rel)?
        } else {
            self.search_namespaces(caller_ns)
                .into_iter()
                .map(|p| join_ns_name(&p, &rel))
                .find(|cand| self.var_template_groups.contains_key(cand))?
        };
        Some(self.eval_var_template_fq(&fq, raw_targs, caller_ns, caller_class, caller_env))
    }

    fn eval_var_template_fq(
        &mut self,
        fq: &str,
        raw_targs: &[CxxTemplateArgExpr],
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<(CxxType, ConstVal), String> {
        let group = self.var_template_groups.get(fq).cloned().unwrap_or_default();
        let owner = caller_class.filter(|id| fq.rsplit_once("::")
            .is_some_and(|(prefix, _)| prefix == self.classes[id.0 as usize].canonical_key));
        let primary_idx = group
            .iter()
            .copied()
            .find(|&i| self.var_template_asts[i].spec_pattern.is_none());
        let primary_params = primary_idx.map(|i| self.var_template_asts[i].tparams.clone());

        let mut c_args = self.resolve_concrete_template_args(
            raw_targs,
            primary_params.as_deref(),
            caller_ns,
            caller_class,
            caller_env,
        )?;
        if let Some(pidx) = primary_idx {
            let p_ast = self.var_template_asts[pidx].clone();
            if c_args.len() < p_ast.tparams.len() {
                let mut tmp_env = TemplateSubstEnv::default();
                for (tp, arg) in p_ast.tparams.iter().zip(c_args.iter()) {
                    Self::bind_single_tparam(&mut tmp_env, tp, arg);
                }
                for tp in &p_ast.tparams[c_args.len()..] {
                    match tp {
                        CxxTemplateParam::Type {
                            default: Some(def_ty),
                            ..
                        } => {
                            let t =
                                self.resolve_type_expr(def_ty, &p_ast.ns_path, None, &tmp_env)?;
                            let ca = ConcreteTemplateArg::Type(t);
                            Self::bind_single_tparam(&mut tmp_env, tp, &ca);
                            c_args.push(ca);
                        }
                        CxxTemplateParam::NonType {
                            ty: p_ty_e,
                            default: Some(def_e),
                            ..
                        } => {
                            let p_ty =
                                self.resolve_type_expr(p_ty_e, &p_ast.ns_path, None, &tmp_env)?;
                            let bty = match *p_ty.unqualified() {
                                CxxType::Builtin(b) => b,
                                CxxType::Enum(eid) => self.enums[eid.0 as usize].underlying_ty,
                                _ => BuiltinType::Int,
                            };
                            let locals = tmp_env.to_constexpr_locals();
                            let v = self
                                .eval_cxx_constexpr(def_e, &p_ast.ns_path, None, &tmp_env, &locals)?
                                .as_i128()?;
                            let ca = ConcreteTemplateArg::Int { ty: bty, val: v };
                            Self::bind_single_tparam(&mut tmp_env, tp, &ca);
                            c_args.push(ca);
                        }
                        CxxTemplateParam::Type { is_pack: true, .. }
                        | CxxTemplateParam::NonType { is_pack: true, .. } => break,
                        _ => {
                            return Err(format!(
                                "missing template argument `{}` for variable template `{fq}`",
                                tp.name()
                            ));
                        }
                    }
                }
            }
        }

        let cache_key = (fq.to_string(), c_args.clone());
        if let Some(cached) = self.var_template_cache.get(&cache_key) {
            return Ok(cached.clone());
        }

        self.enter_instantiation(fq)?;
        let res = (|| -> Result<(CxxType, ConstVal), String> {
            let mut chosen: Option<(usize, TemplateSubstEnv)> = None;
            let mut partial_matches: Vec<(usize, TemplateSubstEnv)> = Vec::new();

            for &v_idx in &group {
                let cand = self.var_template_asts[v_idx].clone();
                if let Some(ref pat) = cand.spec_pattern {
                    if cand.tparams.is_empty() {
                        let empty_env = TemplateSubstEnv::default();
                        if let Ok(spec_args) = self.resolve_concrete_template_args(
                            pat,
                            None,
                            &cand.ns_path,
                            None,
                            &empty_env,
                        ) && spec_args == c_args
                        {
                            chosen = Some((v_idx, empty_env));
                            break;
                        }
                    } else if let Some(u_env) = self.unify_partial_specialization(
                        &cand.ns_path,
                        &cand.tparams,
                        pat,
                        &c_args,
                        cand.requires_clause.as_ref(),
                    ) {
                        partial_matches.push((v_idx, u_env));
                    }
                }
            }

            if chosen.is_none() && !partial_matches.is_empty() {
                // Select most specialized variable template partial specialization!
                let winner = (0..partial_matches.len()).find(|&i| {
                    (0..partial_matches.len()).all(|j| {
                        if i == j {
                            return true;
                        }
                        let a = &self.var_template_asts[partial_matches[i].0];
                        let b = &self.var_template_asts[partial_matches[j].0];
                        let (Some(ap), Some(bp)) = (&a.spec_pattern, &b.spec_pattern) else {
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
                        let mut b1 = FxHashMap::default();
                        let a_ge_b = self.unify_pattern_lists(&p_side, bp, &a_side, ap, &mut b1)
                            && b.tparams.iter().all(|tp| b1.contains_key(tp.name()));
                        let mut b2 = FxHashMap::default();
                        let b_ge_a = self.unify_pattern_lists(&a_side, ap, &p_side, bp, &mut b2)
                            && a.tparams.iter().all(|tp| b2.contains_key(tp.name()));
                        match (a_ge_b, b_ge_a) {
                            (true, false) => true,
                            (true, true) => {
                                let ai = partial_matches[i].0;
                                let bj = partial_matches[j].0;
                                self.var_partial_constraints_subsume(ai, bj)
                                    && !self.var_partial_constraints_subsume(bj, ai)
                            }
                            _ => false,
                        }
                    })
                });
                if let Some(w) = winner.or((partial_matches.len() == 1).then_some(0)) {
                    chosen = Some(partial_matches.swap_remove(w));
                }
            }

            if chosen.is_none() {
                let pidx = primary_idx.ok_or_else(|| {
                    format!("no primary or matching specialization for variable template `{fq}`")
                })?;
                let p_ast = self.var_template_asts[pidx].clone();
                let mut env = owner.map(|id| self.classes[id.0 as usize].subst_env.clone()).unwrap_or_default();
                self.bind_template_params_with_packs(&p_ast.tparams, &c_args, &mut env)?;
                if !self.check_type_param_constraints(&p_ast.tparams, &p_ast.ns_path, None, &env) {
                    return Err(format!("constraint failed for variable template `{fq}`"));
                }
                if let Some(ref req_e) = p_ast.requires_clause
                    && !self.eval_constraint_satisfied(req_e, &p_ast.ns_path, None, &env)
                {
                    return Err(format!("`requires` failed for variable template `{fq}`"));
                }
                chosen = Some((pidx, env));
            }

            let (v_idx, v_env) = chosen.unwrap();
            let v_ast = self.var_template_asts[v_idx].clone();
            let v_ty = if matches!(v_ast.ty, CxxTypeExpr::Auto)
                || matches!(&v_ast.ty, CxxTypeExpr::Const(i) if matches!(i.as_ref(), CxxTypeExpr::Auto))
            {
                CxxType::bool_ty()
            } else {
                self.resolve_type_expr(&v_ast.ty, &v_ast.ns_path, owner, &v_env)?
            };
            let locals = v_env.to_constexpr_locals();
            let mut val =
                self.eval_cxx_constexpr(&v_ast.init, &v_ast.ns_path, owner, &v_env, &locals)?;
            if !matches!(v_ast.ty, CxxTypeExpr::Auto)
                && !matches!(&v_ast.ty, CxxTypeExpr::Const(i) if matches!(i.as_ref(), CxxTypeExpr::Auto))
                && let Some(ik) = v_ty.const_int_kind_for_target(&self.enums, self.is_aarch64)
            {
                val = val.cast_to_int(ik)?;
            }
            let out_ty = match &val {
                ConstVal::Bool(_) if matches!(v_ast.ty, CxxTypeExpr::Auto) => CxxType::bool_ty(),
                _ => v_ty,
            };
            Ok((out_ty, val))
        })();
        self.inst_nest_depth -= 1;
        if let Ok(ref pair) = res {
            self.var_template_cache.insert(cache_key, pair.clone());
        }
        res
    }
}

fn subst_alias_pattern_type(
    ty: &CxxTypeExpr,
    map: &FxHashMap<String, CxxTemplateArgExpr>,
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
    map: &FxHashMap<String, CxxTemplateArgExpr>,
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

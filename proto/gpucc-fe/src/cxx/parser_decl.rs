//! C++17/20 Declaration, Namespace, Template, Class/Inheritance, Enum & Type Parser.

use crate::itanium_mangle::{AbiLinkage, BuiltinType, FnRefQual, OperatorKind};
use crate::lexer::TokKind;
use gpucc_ir::mir::ExecSpace;
use rustc_hash::FxHashSet;

use super::ast::*;
use super::cursor::*;
use super::parser_type::{STD_FIXED_WIDTH_ALIAS_NAMES, fallback_std_alias_builtin};

pub(super) const BUILTIN_NEON_TYPE_NAMES: &[&str] = &[
    "int8x16_t",
    "poly8x16_t",
    "uint8x16_t",
    "int16x8_t",
    "poly16x8_t",
    "uint16x8_t",
    "int32x4_t",
    "uint32x4_t",
    "int64x2_t",
    "poly64x2_t",
    "uint64x2_t",
    "float32x4_t",
    "float64x2_t",
    "int8x8_t",
    "poly8x8_t",
    "uint8x8_t",
    "int16x4_t",
    "poly16x4_t",
    "uint16x4_t",
    "int32x2_t",
    "uint32x2_t",
    "int64x1_t",
    "poly64x1_t",
    "uint64x1_t",
    "float32x2_t",
    "float64x1_t",
    "int8x16x2_t",
    "int8x16x3_t",
    "int8x16x4_t",
    "uint8x16x2_t",
    "uint8x16x3_t",
    "uint8x16x4_t",
    "int16x8x2_t",
    "int16x8x3_t",
    "int16x8x4_t",
    "uint16x8x2_t",
    "uint16x8x3_t",
    "uint16x8x4_t",
    "int32x4x2_t",
    "int32x4x3_t",
    "int32x4x4_t",
    "uint32x4x2_t",
    "uint32x4x3_t",
    "uint32x4x4_t",
    "int64x2x2_t",
    "int64x2x3_t",
    "int64x2x4_t",
    "uint64x2x2_t",
    "uint64x2x3_t",
    "uint64x2x4_t",
    "float32x4x2_t",
    "float32x4x3_t",
    "float32x4x4_t",
    "float64x2x2_t",
    "float64x2x3_t",
    "float64x2x4_t",
];

pub(super) struct CxxParser {
    pub(super) tu_idx: usize,
    pub(super) known_class_templates: FxHashSet<String>,
    pub(super) known_expr_templates: FxHashSet<String>,
    pub(super) known_concepts: FxHashSet<String>,
    pub(super) known_type_names: FxHashSet<String>,
    pub(super) current_ns: Vec<String>,
    pub(super) local_func_protos: Vec<CxxFuncAst>,
    pub(super) pending_nested_classes: Vec<CxxClassAst>,
    pub(super) using_funcs: Vec<(Vec<String>, Vec<String>, String)>,
    pub(super) anon_record_counter: u32,
    pub(super) in_template_class_depth: u32,
    pub(super) active_outer_tp_names: Vec<String>,
    /// Byte offset of the class member being parsed (diagnostics only).
    pub(super) err_pos_hint: usize,
}

#[derive(Clone, Default)]
pub(super) struct DeclQuals {
    pub(super) is_static: bool,
    pub(super) is_extern: bool,
    pub(super) is_thread_local: bool,
    pub(super) extern_c: bool,
    pub(super) extern_cxx: bool,
    pub(super) is_inline: bool,
    /// A real `inline` specifier (not `__noinline__`).
    pub(super) is_inline_kw: bool,
    pub(super) is_constexpr: bool,
    pub(super) is_virtual: bool,
    pub(super) is_friend: bool,
    pub(super) is_explicit: bool,
    pub(super) has_host: bool,
    pub(super) has_device: bool,
    pub(super) has_global: bool,
    pub(super) has_constant: bool,
    pub(super) launch_bounds: Option<(CxxExpr, Option<CxxExpr>)>,
    pub(super) attrs: CxxParsedAttrs,
}

impl DeclQuals {
    pub(super) fn exec_space(&self) -> (ExecSpace, bool) {
        if self.has_global {
            (ExecSpace::GlobalKernel, true)
        } else if self.has_host && self.has_device {
            (ExecSpace::HostDevice, true)
        } else if self.has_device {
            (ExecSpace::Device, true)
        } else if self.has_host {
            (ExecSpace::Host, true)
        } else {
            (ExecSpace::Host, false)
        }
    }
}

impl CxxParser {
    pub(super) fn new(tu_idx: usize) -> Self {
        let mut known_type_names = FxHashSet::default();
        for builtin_ty in ["dim3", "va_list", "__builtin_va_list", "max_align_t", "std::max_align_t"] {
            known_type_names.insert(builtin_ty.to_string());
        }
        for &alias in STD_FIXED_WIDTH_ALIAS_NAMES {
            known_type_names.insert(alias.to_string());
            known_type_names.insert(format!("std::{alias}"));
        }
        for &neon_ty in BUILTIN_NEON_TYPE_NAMES {
            known_type_names.insert(neon_ty.to_string());
        }
        Self {
            tu_idx,
            known_class_templates: FxHashSet::default(),
            known_expr_templates: FxHashSet::default(),
            known_concepts: FxHashSet::default(),
            known_type_names,
            current_ns: Vec::new(),
            local_func_protos: Vec::new(),
            pending_nested_classes: Vec::new(),
            using_funcs: Vec::new(),
            anon_record_counter: 0,
            in_template_class_depth: 0,
            active_outer_tp_names: Vec::new(),
            err_pos_hint: 0,
        }
    }

    pub(super) fn register_type_name(&mut self, ns: &[String], short: &str, is_template: bool) {
        self.known_type_names.insert(short.to_string());
        let fq = join_ns_name(ns, short);
        self.known_type_names.insert(fq.clone());
        if is_template {
            self.known_class_templates.insert(short.to_string());
            self.known_class_templates.insert(fq);
        }
    }

    pub(super) fn register_expr_template_name(&mut self, ns: &[String], short: &str) {
        self.known_expr_templates.insert(short.to_string());
        self.known_expr_templates.insert(join_ns_name(ns, short));
    }

    pub(super) fn register_concept_name(&mut self, ns: &[String], short: &str) {
        self.known_concepts.insert(short.to_string());
        self.known_concepts.insert(join_ns_name(ns, short));
        self.register_expr_template_name(ns, short);
    }

    pub(super) fn is_known_concept_qn(&self, qn: &CxxQualName) -> bool {
        if qn.segments.len() == 1 {
            self.known_concepts.contains(&qn.segments[0].0)
        } else {
            let joined = qn
                .segments
                .iter()
                .map(|(s, _)| s.as_str())
                .collect::<Vec<_>>()
                .join("::");
            self.known_concepts.contains(&joined)
                || self.known_concepts.contains(&qn.segments.last().unwrap().0)
        }
    }

    pub(super) fn parse_unit(
        &mut self,
        cur: &mut TokCursor<'_>,
        out: &mut CxxParsedUnit,
    ) -> Result<(), String> {
        let mut ns_stack = Vec::new();
        self.parse_namespace_items(cur, &mut ns_stack, AbiLinkage::CxxItanium, out)?;
        out.classes.append(&mut self.pending_nested_classes);
        out.funcs.append(&mut self.local_func_protos);
        Ok(())
    }

    pub(super) fn parse_namespace_items(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &mut Vec<String>,
        ambient_linkage: AbiLinkage,
        out: &mut CxxParsedUnit,
    ) -> Result<(), String> {
        self.parse_namespace_items_inner(cur, ns_stack, ambient_linkage, out)
            .map_err(|e| {
                if e.contains(" at byte ") {
                    e
                } else {
                    let here = cur.byte_offset() as usize;
                    format!("{e} at byte {}", here.max(self.err_pos_hint))
                }
            })
    }

    fn parse_namespace_items_inner(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &mut Vec<String>,
        ambient_linkage: AbiLinkage,
        out: &mut CxxParsedUnit,
    ) -> Result<(), String> {
        self.current_ns = ns_stack.clone();
        while !cur.is_eof() {
            self.current_ns = ns_stack.clone();
            self.err_pos_hint = 0;
            let pre_attr_pos = cur.pos;
            let mut eof_probe = *cur;
            eof_probe.skip_attributes();
            if eof_probe.is_eof() {
                break;
            }
            if eof_probe.eat_kind(TokKind::Semi) {
                *cur = eof_probe;
                continue;
            }
            let saved_before_lead = *cur;
            let mut lead_attrs = self.parse_cxx_attrs(cur, &[], false)?;

            // 1. `[inline] namespace [a[::b]] [attrs] { ... }` or namespace alias `namespace x = y::z;`
            let is_inline_ns = cur.is_word("inline")
                && cur.pos + 1 < cur.limit
                && cur.tokens.text(cur.src, cur.pos + 1) == "namespace";
            if is_inline_ns {
                cur.advance(); // `inline`
            }
            if cur.eat_word("namespace") {
                cur.skip_attributes();
                // Check namespace alias `namespace fs = std::filesystem;`
                if cur.peek_kind() == Some(TokKind::Ident)
                    && cur.pos + 1 < cur.limit
                    && cur.tokens.kinds[cur.pos + 1] == TokKind::Assign
                {
                    let _alias = self.expect_ident(cur)?;
                    cur.expect_kind(TokKind::Assign)?;
                    let _target = self.parse_ns_path(cur)?;
                    cur.expect_kind(TokKind::Semi)?;
                    continue;
                }

                let mut pushed = 0usize;
                let parent_ns = ns_stack.clone();
                if cur.peek_kind() == Some(TokKind::Ident) {
                    loop {
                        let inline_seg = cur.eat_word("inline");
                        let _ = inline_seg;
                        let seg = cur.peek_text().to_string();
                        cur.advance();
                        ns_stack.push(seg);
                        pushed += 1;
                        cur.skip_attributes();
                        if !cur.eat_kind(TokKind::ColonColon) {
                            break;
                        }
                        let _ = cur.eat_word("inline");
                        if cur.peek_kind() != Some(TokKind::Ident) {
                            return Err("expected namespace identifier after `::`".to_string());
                        }
                    }
                }
                if is_inline_ns && pushed > 0 {
                    // Inline namespace members are directly visible in the enclosing namespace!
                    out.using_namespaces
                        .push((parent_ns, ns_stack.clone()));
                }
                cur.skip_attributes();
                if cur.peek_kind() != Some(TokKind::LBrace) {
                    return Err("expected `{` opening namespace body".to_string());
                }
                let lbrace = cur.pos;
                let rbrace = cur.dyck.match_idx[lbrace] as usize;
                let mut body_cur = cur.sub_cursor(lbrace + 1, rbrace);
                self.parse_namespace_items(&mut body_cur, ns_stack, ambient_linkage, out)?;
                for _ in 0..pushed {
                    ns_stack.pop();
                }
                cur.pos = rbrace + 1;
                continue;
            }

            // 2. `extern "C" { ... }` or `extern "C++" { ... }` block
            if cur.peek_kind() == Some(TokKind::KwExtern)
                && cur.pos + 2 < cur.limit
                && cur.tokens.kinds[cur.pos + 1] == TokKind::StringLit
                && cur.tokens.kinds[cur.pos + 2] == TokKind::LBrace
            {
                let lang = decode_str_lit(cur.tokens.text(cur.src, cur.pos + 1));
                if lang == "C" || lang == "C++" {
                    let blk_linkage = if lang == "C" {
                        AbiLinkage::ExternC
                    } else {
                        AbiLinkage::CxxItanium
                    };
                    let lbrace = cur.pos + 2;
                    let rbrace = cur.dyck.match_idx[lbrace] as usize;
                    let mut body_cur = cur.sub_cursor(lbrace + 1, rbrace);
                    self.parse_namespace_items(&mut body_cur, ns_stack, blk_linkage, out)?;
                    cur.pos = rbrace + 1;
                    continue;
                }
            }

            // 3. `static_assert(cond[, "msg"]);`
            if cur.eat_word("static_assert") {
                let (cond, msg) = self.parse_static_assert_tail(cur, &[])?;
                out.static_asserts.push((ns_stack.clone(), cond, msg));
                continue;
            }

            // 4. `using Alias = Type;`, `using namespace foo::bar;`, or `using ::foo;`
            if cur.eat_word("using") {
                if cur.eat_word("namespace") {
                    cur.skip_attributes();
                    let target = self.parse_ns_path(cur)?;
                    cur.expect_kind(TokKind::Semi)?;
                    out.using_namespaces.push((ns_stack.clone(), target));
                    continue;
                }
                let _ = cur.eat_kind(TokKind::KwTypename);
                // Check `using Alias [attrs] = Type;` vs `using ::foo::bar;`
                let saved_using = *cur;
                if cur.peek_kind() == Some(TokKind::Ident) {
                    let alias_name = self.expect_ident(cur)?;
                    let mut u_attrs = lead_attrs.clone();
                    u_attrs.merge(self.parse_cxx_attrs(cur, &[], false)?);
                    if cur.eat_kind(TokKind::Assign) {
                        let mut target_ty = self.parse_type_expr(cur, &[])?;
                        target_ty = peel_type_attrs(target_ty, &mut u_attrs);
                        let _had_vec = u_attrs.vector_bytes.is_some();
                        if let Some(vb) = u_attrs.vector_bytes.take() {
                            target_ty = CxxTypeExpr::VectorBytes {
                                elem: Box::new(target_ty),
                                bytes: Box::new(vb),
                            };
                        }
                        cur.expect_kind(TokKind::Semi)?;
                        self.register_type_name(ns_stack, &alias_name, false);
                        let has_align = !u_attrs.align_specs.is_empty();
                        out.aliases.push(CxxAliasAst {
                            ns_path: ns_stack.to_vec(),
                            tparams: Vec::new(),
                            name: alias_name,
                            target: target_ty,
                            align_specs: u_attrs.align_specs,
                            allow_underalign: has_align || u_attrs.is_packed,
                        });
                        continue;
                    }
                }
                *cur = saved_using;
                // Using-declaration `using ::int8_t;` / `using std::size_t;` / `using std::swap;`
                let qn = self.parse_qual_name_in_type(cur, &[])?;
                cur.expect_kind(TokKind::Semi)?;
                if let Some((short, None)) = qn.segments.last() {
                    let short_name = short.clone();
                    if self.is_builtin_name(&short_name)
                        || fallback_std_alias_builtin(&short_name).is_some()
                        || self.known_type_names.contains(&short_name)
                    {
                        let is_tmpl = self.known_class_templates.contains(&short_name);
                        self.register_type_name(ns_stack, &short_name, is_tmpl);
                        // `using ns::T;` introduces `T` here (skip the `using ::T;` self-cycle).
                        if (!ns_stack.is_empty() || qn.segments.len() >= 2) && !is_tmpl {
                            out.aliases.push(CxxAliasAst {
                                ns_path: ns_stack.to_vec(),
                                tparams: Vec::new(),
                                name: short_name.clone(),
                                target: CxxTypeExpr::Named(qn.clone()),
                                align_specs: Vec::new(),
                                allow_underalign: false,
                            });
                        }
                    }
                    if qn.global_root || qn.segments.len() >= 2 {
                        let target_ns: Vec<String> = qn.segments[..qn.segments.len() - 1]
                            .iter()
                            .map(|(s, _)| s.clone())
                            .collect();
                        self.using_funcs
                            .push((ns_stack.clone(), target_ns, short_name));
                    }
                }
                continue;
            }

            // 4b. `typedef ...;`
            if cur.eat_word("typedef") {
                self.parse_typedef_into_unit(cur, ns_stack, lead_attrs, out)?;
                continue;
            }

            // 4c. `enum [class | struct] [Name] [: Base] { ... };`
            if cur.is_word("enum") && self.looks_like_enum_decl(cur) {
                let mut en = self.parse_enum_decl(cur, ns_stack, &[])?;
                en.is_packed |= lead_attrs.is_packed;
                out.enums.push(en);
                continue;
            }

            // [temp.explicit] `extern template` declares a specialization whose
            // definition is supplied by another TU. It neither introduces a new
            // overload nor requests emission like an explicit instantiation does.
            if cur.peek_kind() == Some(TokKind::KwExtern)
                && cur.next_kind() == Some(TokKind::KwTemplate)
            {
                cur.pos += 2;
                if self.is_record_keyword(cur) {
                    cur.advance();
                    cur.skip_attributes();
                    let name = self.parse_qual_name_in_type(cur, &[])?;
                    if name.segments.last().is_none_or(|(_, args)| args.is_none()) {
                        return Err("expected a template-id in explicit instantiation".into());
                    }
                    out.extern_classes.push((ns_stack.clone(), name));
                } else {
                    // Function instantiation declarations may name an operator
                    // and omit explicit arguments (deduced from the prototype).
                    let _ = self.parse_decl_quals(cur, &[])?;
                    let _ = self.parse_type_expr(cur, &[])?;
                    let qual_name = if cur.is_word("operator") {
                        CxxQualName::simple(self.parse_func_or_operator_unqualified_name(cur)?.0)
                    } else {
                        self.parse_qual_name_in_type(cur, &[])?
                    };
                    let (params, _) = self.parse_param_list_ext(cur, &[])?;
                    out.extern_functions.push(ExplicitFuncInstAst {
                        ns_path: ns_stack.clone(), qual_name, params,
                    });
                    self.parse_method_post_quals_ext(
                        cur, &[], &mut false, &mut false, &mut FnRefQual::None,
                        &mut false, &mut false, &mut false, &mut false, &mut None,
                    )?;
                }
                cur.expect_kind(TokKind::Semi)?;
                continue;
            }

            // 5. `template < ... >` (class template, partial/explicit specialization, alias template, or function template)
            //    OR explicit function template instantiation `template Ret fn<Args...>(params);`!
            if cur.eat_kind(TokKind::KwTemplate) {
                if cur.peek_kind() != Some(TokKind::Lt) {
                    let _quals = self.parse_decl_quals(cur, &[])?;
                    let _ret_ty = self.parse_type_expr(cur, &[])?;
                    let qname = self.parse_qual_name(cur, &[])?;
                    let params = self.parse_param_list(cur, &[])?;
                    cur.expect_kind(TokKind::Semi)?;
                    out.explicit_insts.push(ExplicitFuncInstAst {
                        ns_path: ns_stack.clone(),
                        qual_name: qname,
                        params,
                    });
                    continue;
                }
                // Out-of-class definitions of member templates have one head per
                // enclosing class template, followed by the member's own head.
                let mut tparams = self.parse_template_param_list(cur)?;
                let explicit_specialization = tparams.is_empty();
                while cur.eat_kind(TokKind::KwTemplate) {
                    tparams.extend(self.parse_template_param_list(cur)?);
                }
                let tnames: Vec<String> =
                    tparams.iter().map(|p| p.name().to_string()).collect();
                let mut tmpl_attrs = lead_attrs;
                tmpl_attrs.merge(self.parse_cxx_attrs(cur, &tnames, false)?);
                let lead_req = if cur.eat_word("requires") {
                    Some(self.parse_constraint_expr(cur, &tnames)?)
                } else {
                    None
                };
                tmpl_attrs.merge(self.parse_cxx_attrs(cur, &tnames, false)?);
                if cur.eat_word("concept") {
                    let cname = self.expect_ident(cur)?;
                    cur.skip_attributes();
                    cur.expect_kind(TokKind::Assign)?;
                    let expr = self.parse_expr(cur, &tnames)?;
                    cur.expect_kind(TokKind::Semi)?;
                    self.register_concept_name(ns_stack, &cname);
                    out.concepts.push(CxxConceptAst {
                        ns_path: ns_stack.to_vec(),
                        tparams,
                        name: cname,
                        expr,
                    });
                } else if self.is_record_keyword(cur) {
                    let (mut cls, _) =
                        self.parse_class_decl_ext(cur, ns_stack, tparams, tmpl_attrs)?;
                    cls.requires_clause = lead_req;
                    out.classes.push(cls);
                } else if cur.eat_word("using") {
                    let alias_name = self.expect_ident(cur)?;
                    let mut u_attrs = tmpl_attrs;
                    u_attrs.merge(self.parse_cxx_attrs(cur, &tnames, false)?);
                    cur.expect_kind(TokKind::Assign)?;
                    let mut target_ty = self.parse_type_expr(cur, &tnames)?;
                    target_ty = peel_type_attrs(target_ty, &mut u_attrs);
                    let _had_vec = u_attrs.vector_bytes.is_some();
                    if let Some(vb) = u_attrs.vector_bytes.take() {
                        target_ty = CxxTypeExpr::VectorBytes {
                            elem: Box::new(target_ty),
                            bytes: Box::new(vb),
                        };
                    }
                    cur.expect_kind(TokKind::Semi)?;
                    self.register_type_name(ns_stack, &alias_name, true);
                    let has_align = !u_attrs.align_specs.is_empty();
                    out.aliases.push(CxxAliasAst {
                        ns_path: ns_stack.to_vec(),
                        tparams,
                        name: alias_name,
                        target: target_ty,
                        align_specs: u_attrs.align_specs,
                        allow_underalign: has_align || u_attrs.is_packed,
                    });
                } else {
                    if self.try_parse_deduction_guide(cur, &tnames)? {
                        continue;
                    }
                    // Check variable template `template<...> [inline] constexpr bool is_same_v[<...>] = ...;`
                    let saved_vt = *cur;
                    let vquals = self.parse_decl_quals(cur, &tnames)?;
                    if (vquals.is_constexpr
                        || vquals.is_inline
                        || vquals.is_static
                        || cur.peek_kind() == Some(TokKind::KwConst))
                        && self.looks_like_var_template_decl(cur, &tnames)
                    {
                        let vty = self.parse_type_expr(cur, &tnames)?;
                        let vqn = self.parse_qual_name_in_type(cur, &tnames)?;
                        if vqn.segments.len() == 1 && cur.eat_kind(TokKind::Assign) {
                            let (vname, spec_pattern) = vqn.segments.into_iter().next().unwrap();
                            let vinit = if cur.peek_kind() == Some(TokKind::LBrace) {
                                self.parse_init_list_expr(cur, &tnames)?
                            } else {
                                self.parse_expr(cur, &tnames)?
                            };
                            cur.expect_kind(TokKind::Semi)?;
                            self.register_expr_template_name(ns_stack, &vname);
                            out.var_templates.push(CxxVarTemplateAst {
                                ns_path: ns_stack.to_vec(),
                                tparams,
                                requires_clause: lead_req,
                                name: vname,
                                spec_pattern,
                                ty: vty,
                                init: vinit,
                            });
                            continue;
                        }
                        self.skip_to_top_level_semi(cur)?;
                        continue;
                    }
                    if self.looks_like_out_of_line_static_member_redecl(cur) {
                        self.skip_to_top_level_semi(cur)?;
                        continue;
                    }
                    *cur = saved_vt;
                    let mut spec_args = None;
                    if explicit_specialization {
                        let mut p = *cur;
                        self.parse_decl_quals(&mut p, &[])?;
                        if self.parse_type_expr(&mut p, &[]).is_ok() && p.peek_kind() == Some(TokKind::Ident)
                            && p.next_kind() == Some(TokKind::Lt) && !p.is_word("operator")
                        {
                            p.advance();
                            let args = self.parse_template_arg_list(&mut p, &[])?;
                            if p.peek_kind() == Some(TokKind::LParen) {
                                spec_args = Some(args);
                            }
                        }
                    }
                    let mut fn_ast = self.parse_func_or_method_decl(
                        cur,
                        ns_stack,
                        None,
                        tparams,
                        ambient_linkage,
                    )?;
                    fn_ast.requires_clause =
                        Self::combine_requires(lead_req, fn_ast.requires_clause.take());
                    if !fn_ast.tparams.is_empty() {
                        self.register_expr_template_name(ns_stack, &fn_ast.name);
                    }
                    if explicit_specialization && fn_ast.enclosing_class.is_none() {
                        out.func_specializations.push((fn_ast, spec_args));
                    } else {
                        out.funcs.push(fn_ast);
                    }
                }
                continue;
            }

            // 6. Concrete `struct Name { ... };`, `class Name { ... };`, or `union Name { ... };`
            if self.is_record_keyword(cur) && self.looks_like_class_def_or_fwd(cur) {
                let (cls, ate_semi) =
                    self.parse_class_decl_ext(cur, ns_stack, Vec::new(), lead_attrs)?;
                let cls_name = cls.name.clone();
                out.classes.push(cls);
                if !ate_semi {
                    let default_quals = DeclQuals::default();
                    let rec_ty = CxxTypeExpr::Named(CxxQualName::simple(cls_name));
                    self.parse_global_var_decls_with_base(
                        cur,
                        ns_stack,
                        &default_quals,
                        ambient_linkage,
                        rec_ty,
                        out,
                    )?;
                }
                continue;
            }

            if self.try_parse_deduction_guide(cur, &[])? {
                continue;
            }
            // 7. CUDA `__constant__` variable, global/namespace `constexpr` constant, OR function/out-of-line method!
            let mut quals = self.parse_decl_quals(cur, &[])?;
            lead_attrs.merge(std::mem::take(&mut quals.attrs));
            quals.attrs = lead_attrs;
            if self.is_record_keyword(cur) && self.looks_like_class_def_or_fwd(cur) {
                let cls_lead = std::mem::take(&mut quals.attrs);
                let (cls, ate_semi) =
                    self.parse_class_decl_ext(cur, ns_stack, Vec::new(), cls_lead)?;
                let cls_name = cls.name.clone();
                out.classes.push(cls);
                if !ate_semi {
                    let var_linkage = if quals.extern_c {
                        AbiLinkage::ExternC
                    } else if quals.extern_cxx {
                        AbiLinkage::CxxItanium
                    } else {
                        ambient_linkage
                    };
                    let rec_ty = CxxTypeExpr::Named(CxxQualName::simple(cls_name));
                    self.parse_global_var_decls_with_base(
                        cur,
                        ns_stack,
                        &quals,
                        var_linkage,
                        rec_ty,
                        out,
                    )?;
                }
                continue;
            }
            if quals.has_constant {
                let cvar = self.parse_constant_var_decl(cur, ns_stack, &quals)?;
                out.constant_vars.push(cvar);
                continue;
            }
            if quals.is_constexpr && self.looks_like_constexpr_var_decl(cur) {
                let mut c_attrs = quals.attrs.clone();
                let mut ty = self.parse_type_expr(cur, &[])?;
                ty = peel_type_attrs(ty, &mut c_attrs);
                let cname = self.expect_ident(cur)?;
                c_attrs.merge(self.parse_cxx_attrs(cur, &[], true)?);
                if let Some(vb) = c_attrs.vector_bytes.take() {
                    ty = CxxTypeExpr::VectorBytes {
                        elem: Box::new(ty),
                        bytes: Box::new(vb),
                    };
                }
                // `constexpr T x = e;`, `constexpr T x = {..};`, `constexpr T x{..};`, `constexpr T x;`
                let has_assign = cur.eat_kind(TokKind::Assign);
                let init = if cur.peek_kind() == Some(TokKind::LBrace) {
                    self.parse_init_list_expr(cur, &[])?
                } else if has_assign {
                    self.parse_expr(cur, &[])?
                } else {
                    CxxExpr::InitList(Vec::new())
                };
                cur.expect_kind(TokKind::Semi)?;
                out.global_consts
                    .push((ns_stack.clone(), cname, ty, init));
                continue;
            }
            // Also support `static const int kVal = expr;` at namespace/global scope!
            if (quals.is_static || quals.is_inline) && self.looks_like_static_const_integral_decl(cur) {
                let ty = self.parse_type_expr(cur, &[])?;
                let cname = self.expect_ident(cur)?;
                cur.expect_kind(TokKind::Assign)?;
                let init = self.parse_expr(cur, &[])?;
                cur.expect_kind(TokKind::Semi)?;
                out.global_consts
                    .push((ns_stack.clone(), cname, ty, init));
                continue;
            }
            // Skip out-of-line static data member redeclarations (`const bool numeric_limits<bool>::is_specialized;`)
            if self.looks_like_out_of_line_static_member_redecl(cur) {
                self.skip_to_top_level_semi(cur)?;
                continue;
            }
            // File-scope / namespace-scope global variable declarations & definitions
            // (e.g. CMake's `char const* info_compiler = "INFO" ":" "compiler[GNU]";`,
            // `char const info_sizeof_dptr[] = { ... };`, `extern int g;`, `int g = 42;`)!
            if self.looks_like_non_func_var_decl(cur) {
                let var_linkage = if quals.extern_c {
                    AbiLinkage::ExternC
                } else if quals.extern_cxx {
                    AbiLinkage::CxxItanium
                } else {
                    ambient_linkage
                };
                self.parse_global_var_decls_into_unit(cur, ns_stack, &quals, var_linkage, out)?;
                continue;
            }
            *cur = saved_before_lead;
            let fn_ast =
                self.parse_func_or_method_decl(cur, ns_stack, None, Vec::new(), ambient_linkage)?;
            if fn_ast.tparams.is_empty() && fn_ast.enclosing_class.is_none() {
                let header_end = cur.pos.min(cur.tokens.len());
                let base_d = cur.dyck.depth.get(pre_attr_pos).copied().unwrap_or(0);
                if let Ok(da) = crate::simd::scan_gnu_decl_attrs_in_range(
                    cur.src,
                    cur.tokens,
                    cur.dyck,
                    pre_attr_pos,
                    header_end,
                    base_d,
                ) && (!da.ctors.is_empty() || !da.dtors.is_empty())
                {
                    out.fn_ctor_dtor_attrs.push((
                        ns_stack.clone(),
                        fn_ast.name.clone(),
                        da.ctors,
                        da.dtors,
                    ));
                }
            }
            out.funcs.push(fn_ast);
        }
        Ok(())
    }

    // [temp.deduct.guide] A deduction guide is not a function declaration:
    // there is no return type before its name and no emitted function body.
    fn try_parse_deduction_guide(
        &mut self, cur: &mut TokCursor<'_>, known_tps: &[String],
    ) -> Result<bool, String> {
        let mut p = *cur;
        if p.eat_word("explicit") && p.peek_kind() == Some(TokKind::LParen) {
            p.pos = p.dyck.match_idx[p.pos] as usize + 1;
        }
        if p.peek_kind() != Some(TokKind::Ident) || p.next_kind() != Some(TokKind::LParen)
            || !self.known_class_templates.contains(p.peek_text())
        {
            return Ok(false);
        }
        let name = p.peek_text();
        p.advance();
        let mut tail = p;
        tail.pos = p.dyck.match_idx[p.pos] as usize + 1;
        if !tail.eat_kind(TokKind::Arrow) {
            return Ok(false);
        }
        self.parse_param_list_ext(&mut p, known_tps)?;
        let target = self.parse_qual_name_in_type(&mut tail, known_tps)?;
        if !matches!(target.segments.last(), Some((n, Some(_))) if n == name) {
            return Err(format!("deduction guide for `{name}` must return a specialization of `{name}`"));
        }
        if tail.eat_word("requires") {
            self.parse_constraint_expr(&mut tail, known_tps)?;
        }
        tail.expect_kind(TokKind::Semi)?;
        *cur = tail;
        Ok(true)
    }

    pub(super) fn is_record_keyword(&self, cur: &TokCursor<'_>) -> bool {
        matches!(cur.peek_kind(), Some(TokKind::KwStruct | TokKind::KwClass))
            || cur.is_word("union")
    }

    fn skip_to_top_level_semi(&self, cur: &mut TokCursor<'_>) -> Result<(), String> {
        while !cur.is_eof() {
            match cur.peek_kind() {
                Some(TokKind::Semi) => {
                    cur.advance();
                    return Ok(());
                }
                Some(TokKind::LParen | TokKind::LBrace | TokKind::LBracket) => {
                    let close = cur.dyck.match_idx[cur.pos] as usize;
                    cur.pos = close + 1;
                }
                _ => cur.advance(),
            }
        }
        Err("unexpected EOF while scanning for `;`".to_string())
    }

    pub(super) fn looks_like_enum_decl(&self, cur: &TokCursor<'_>) -> bool {
        let mut probe = *cur;
        probe.advance(); // `enum`
        let _ = probe.eat_kind(TokKind::KwClass) || probe.eat_kind(TokKind::KwStruct);
        probe.skip_attributes();
        if probe.peek_kind() == Some(TokKind::Ident) {
            probe.advance();
            probe.skip_attributes();
        }
        matches!(
            probe.peek_kind(),
            Some(TokKind::LBrace | TokKind::Colon | TokKind::Semi)
        )
    }

    pub(super) fn parse_enum_decl(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        known_tps: &[String],
    ) -> Result<CxxEnumAst, String> {
        let enum_start = cur.pos;
        if !cur.eat_word("enum") {
            return Err("expected `enum`".to_string());
        }
        let is_scoped = cur.eat_kind(TokKind::KwClass) || cur.eat_kind(TokKind::KwStruct);
        let mut enum_attrs = self.parse_cxx_attrs(cur, known_tps, false)?;
        let name = if cur.peek_kind() == Some(TokKind::Ident) {
            self.expect_ident(cur)?
        } else {
            format!("__anon_enum_{}", cur.pos)
        };
        enum_attrs.merge(self.parse_cxx_attrs(cur, known_tps, false)?);
        let underlying_ty = if cur.eat_kind(TokKind::Colon) {
            Some(self.parse_type_expr(cur, known_tps)?)
        } else {
            None
        };
        enum_attrs.merge(self.parse_cxx_attrs(cur, known_tps, false)?);
        self.register_type_name(ns_stack, &name, false);

        if cur.eat_kind(TokKind::Semi) {
            if enum_attrs.is_packed {
                return Err(format!(
                    "`packed` attribute cannot be applied to forward enum declaration `{name}`"
                ));
            }
            return Ok(CxxEnumAst {
                ns_path: ns_stack.to_vec(),
                name,
                is_scoped,
                is_packed: false,
                underlying_ty,
                enumerators: Vec::new(),
            });
        }

        if cur.peek_kind() != Some(TokKind::LBrace) {
            return Err(format!("expected `{{` or `;` in `enum {name}`"));
        }
        let lbrace = cur.pos;
        let rbrace = cur.dyck.match_idx[lbrace] as usize;
        let mut ecur = cur.sub_cursor(lbrace + 1, rbrace);
        let mut enumerators = Vec::new();
        while !ecur.is_eof() {
            ecur.skip_attributes();
            if ecur.is_eof() {
                break;
            }
            let ename = self.expect_ident(&mut ecur)?;
            ecur.skip_attributes();
            let einit = if ecur.eat_kind(TokKind::Assign) {
                Some(self.parse_expr_prec(&mut ecur, known_tps, 2, false)?)
            } else {
                None
            };
            enumerators.push((ename, einit));
            if !ecur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        cur.pos = rbrace + 1;
        enum_attrs.merge(self.parse_cxx_attrs(cur, &[], false)?);
        let base_d = cur.dyck.depth.get(enum_start).copied().unwrap_or(0);
        let is_packed = enum_attrs.is_packed
            || crate::simd::scan_gnu_decl_attrs_in_range(
                cur.src,
                cur.tokens,
                cur.dyck,
                enum_start,
                cur.pos,
                base_d,
            )
            .map(|da| da.is_packed)
            .unwrap_or(false);
        let _ = cur.eat_kind(TokKind::Semi);
        Ok(CxxEnumAst {
            ns_path: ns_stack.to_vec(),
            name,
            is_scoped,
            is_packed,
            underlying_ty,
            enumerators,
        })
    }

    fn parse_typedef_into_unit(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        mut lead_attrs: CxxParsedAttrs,
        out: &mut CxxParsedUnit,
    ) -> Result<(), String> {
        lead_attrs.merge(self.parse_cxx_attrs(cur, &[], false)?);
        // Handle `typedef struct [Tag] { ... } Alias;` / `typedef union [Tag] { ... } Alias;` / `typedef enum [Tag] { ... } Alias;`
        let base_ty = if self.is_record_keyword(cur) && self.looks_like_inline_typedef_record(cur) {
            let mut cls = self.parse_inline_typedef_record(cur, ns_stack)?;
            if cls.name.starts_with("__gpucc_anon_record_")
                && cur.peek_kind() == Some(TokKind::Ident)
                && matches!(cur.next_kind(), Some(TokKind::Semi | TokKind::Comma))
            {
                // The first typedef-name for an unnamed class is its name
                // for linkage purposes, e.g. glibc's __mbstate_t.
                cls.name = cur.peek_text().to_string();
            }
            let rname = cls.name.clone();
            out.classes.push(cls);
            CxxTypeExpr::Named(CxxQualName::simple(rname))
        } else if cur.is_word("enum") && self.looks_like_enum_decl(cur) {
            let en = self.parse_enum_decl_no_semi(cur, ns_stack)?;
            let ename = en.name.clone();
            out.enums.push(en);
            CxxTypeExpr::Named(CxxQualName::simple(ename))
        } else {
            let mut bt = self.parse_type_expr(cur, &[])?;
            bt = peel_type_attrs(bt, &mut lead_attrs);
            bt
        };

        // General typedef declarator(s) (`typedef int (*Fn)(double);`, `typedef int (C::*Pmf)(int) const;`, `typedef T A, *B;`)
        let mut first = true;
        let clean_base = strip_ptr_ref_for_multi(&base_ty);
        loop {
            let (mut item_ty, alias_name) = if first {
                first = false;
                let (t, opt_n, _) =
                    self.apply_typedef_tail(base_ty.clone(), cur)?;
                (t, opt_n.ok_or_else(|| "expected typedef alias name".to_string())?)
            } else {
                let (t, opt_n, _) =
                    self.apply_typedef_tail(clean_base.clone(), cur)?;
                (t, opt_n.ok_or_else(|| "expected typedef alias name".to_string())?)
            };
            let mut item_attrs = lead_attrs.clone();
            item_ty = peel_type_attrs(item_ty, &mut item_attrs);
            item_attrs.merge(self.parse_cxx_attrs(cur, &[], true)?);
            let _had_vec = item_attrs.vector_bytes.is_some();
            if let Some(vb) = item_attrs.vector_bytes.take() {
                item_ty = CxxTypeExpr::VectorBytes {
                    elem: Box::new(item_ty),
                    bytes: Box::new(vb),
                };
            }
            let is_trivial_self_cycle = item_attrs.align_specs.is_empty()
                && matches!(
                    &item_ty,
                    CxxTypeExpr::Named(qn)
                        if (!qn.global_root || ns_stack.is_empty())
                            && qn.as_single_ident() == Some(alias_name.as_str())
                );
            self.register_type_name(ns_stack, &alias_name, false);
            if !is_trivial_self_cycle {
                let has_align = !item_attrs.align_specs.is_empty();
                out.aliases.push(CxxAliasAst {
                    ns_path: ns_stack.to_vec(),
                    tparams: Vec::new(),
                    name: alias_name,
                    target: item_ty,
                    align_specs: item_attrs.align_specs,
                    allow_underalign: has_align || item_attrs.is_packed,
                });
            }
            if !cur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        cur.expect_kind(TokKind::Semi)?;
        Ok(())
    }

    fn apply_typedef_tail(
        &mut self,
        base: CxxTypeExpr,
        cur: &mut TokCursor<'_>,
    ) -> Result<(CxxTypeExpr, Option<String>, bool), String> {
        // One declarator grammar for `typedef int (*Fn)(double);`, `typedef int (C::*Pmf)(int) const;`,
        // `typedef T A[3];`, `typedef T *B;` and function typedefs `typedef int F(int);`.
        let (mut ty, name, is_pack) = self.apply_declarator_ops(base, cur, &[], true)?;
        if name.is_some() && cur.peek_kind() == Some(TokKind::LParen) {
            ty = self.parse_fn_type_suffix_for_typedef(ty, cur)?;
        }
        Ok((ty, name, is_pack))
    }

    fn looks_like_inline_typedef_record(&self, cur: &TokCursor<'_>) -> bool {
        let mut p = *cur;
        p.advance(); // struct/class/union
        p.skip_attributes();
        if p.peek_kind() == Some(TokKind::Ident) {
            p.advance();
            p.skip_attributes();
        }
        p.peek_kind() == Some(TokKind::LBrace)
    }

    fn parse_inline_typedef_record(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
    ) -> Result<CxxClassAst, String> {
        let (cls, _) =
            self.parse_class_decl_inner(cur, ns_stack, Vec::new(), CxxParsedAttrs::default(), false)?;
        Ok(cls)
    }

    fn parse_enum_decl_no_semi(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
    ) -> Result<CxxEnumAst, String> {
        let enum_start = cur.pos;
        cur.advance(); // enum
        let is_scoped = cur.eat_kind(TokKind::KwClass) || cur.eat_kind(TokKind::KwStruct);
        let mut enum_attrs = self.parse_cxx_attrs(cur, &[], false)?;
        let name = if cur.peek_kind() == Some(TokKind::Ident) {
            self.expect_ident(cur)?
        } else {
            format!("__anon_enum_{}", cur.pos)
        };
        enum_attrs.merge(self.parse_cxx_attrs(cur, &[], false)?);
        self.register_type_name(ns_stack, &name, false);
        let lbrace = cur.pos;
        let rbrace = cur.dyck.match_idx[lbrace] as usize;
        let mut ecur = cur.sub_cursor(lbrace + 1, rbrace);
        let mut enumerators = Vec::new();
        while !ecur.is_eof() {
            ecur.skip_attributes();
            if ecur.is_eof() {
                break;
            }
            let ename = self.expect_ident(&mut ecur)?;
            ecur.skip_attributes();
            let einit = if ecur.eat_kind(TokKind::Assign) {
                Some(self.parse_expr_prec(&mut ecur, &[], 2, false)?)
            } else {
                None
            };
            enumerators.push((ename, einit));
            if !ecur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        cur.pos = rbrace + 1;
        enum_attrs.merge(self.parse_cxx_attrs(cur, &[], false)?);
        let base_d = cur.dyck.depth.get(enum_start).copied().unwrap_or(0);
        let is_packed = enum_attrs.is_packed
            || crate::simd::scan_gnu_decl_attrs_in_range(
                cur.src,
                cur.tokens,
                cur.dyck,
                enum_start,
                cur.pos,
                base_d,
            )
            .map(|da| da.is_packed)
            .unwrap_or(false);
        Ok(CxxEnumAst {
            ns_path: ns_stack.to_vec(),
            name,
            is_scoped,
            is_packed,
            underlying_ty: None,
            enumerators,
        })
    }

    fn parse_constant_var_decl(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        quals: &DeclQuals,
    ) -> Result<CxxConstantVarAst, String> {
        let mut c_attrs = quals.attrs.clone();
        let mut elem_ty = self.parse_type_expr(cur, &[])?;
        elem_ty = peel_type_attrs(elem_ty, &mut c_attrs);
        let name = self.expect_ident(cur)?;
        c_attrs.merge(self.parse_cxx_attrs(cur, &[], true)?);
        let array_len = if cur.peek_kind() == Some(TokKind::LBracket) {
            let lbr = cur.pos;
            let rbr = cur.dyck.match_idx[lbr] as usize;
            let len_opt = if lbr + 1 == rbr {
                None
            } else {
                let mut lcur = cur.sub_cursor(lbr + 1, rbr);
                Some(self.parse_expr(&mut lcur, &[])?)
            };
            cur.pos = rbr + 1;
            Some(len_opt)
        } else {
            None
        };
        c_attrs.merge(self.parse_cxx_attrs(cur, &[], true)?);
        if let Some(vb) = c_attrs.vector_bytes.take() {
            elem_ty = CxxTypeExpr::VectorBytes {
                elem: Box::new(elem_ty),
                bytes: Box::new(vb),
            };
        }
        let init = if cur.eat_kind(TokKind::Assign) {
            if cur.peek_kind() == Some(TokKind::LBrace) {
                Some(self.parse_init_list_expr(cur, &[])?)
            } else {
                Some(self.parse_expr(cur, &[])?)
            }
        } else {
            None
        };
        cur.expect_kind(TokKind::Semi)?;
        Ok(CxxConstantVarAst {
            ns_path: ns_stack.to_vec(),
            name,
            elem_ty,
            array_len,
            is_static: quals.is_static,
            is_extern: quals.is_extern,
            align_specs: c_attrs.align_specs,
            init,
        })
    }

    pub(super) fn looks_like_class_def_or_fwd(&self, cur: &TokCursor<'_>) -> bool {
        let mut probe = *cur;
        probe.advance(); // struct/class/union
        probe.skip_attributes();
        if probe.peek_kind() == Some(TokKind::LBrace) {
            return true; // unnamed record definition
        }
        if probe.peek_kind() != Some(TokKind::Ident) {
            return false;
        }
        probe.advance();
        while probe.eat_kind(TokKind::ColonColon) {
            if !probe.eat_kind(TokKind::Ident) {
                return false;
            }
        }
        probe.skip_attributes();
        if probe.peek_kind() == Some(TokKind::Lt) {
            let mut depth = 0i32;
            while !probe.is_eof() {
                match probe.peek_kind() {
                    Some(TokKind::Lt) => {
                        depth += 1;
                        probe.advance();
                    }
                    Some(TokKind::Gt) => {
                        depth -= 1;
                        probe.advance();
                        if depth == 0 {
                            break;
                        }
                    }
                    Some(TokKind::Shr) => {
                        if depth >= 2 {
                            depth -= 2;
                            probe.advance();
                            if depth == 0 {
                                break;
                            }
                        } else {
                            let _ = probe.consume_template_gt();
                            break;
                        }
                    }
                    Some(TokKind::LParen | TokKind::LBracket) => {
                        probe.pos = probe.dyck.match_idx[probe.pos] as usize + 1;
                    }
                    _ => probe.advance(),
                }
            }
        }
        probe.skip_attributes();
        let _ = probe.eat_word("final");
        probe.skip_attributes();
        matches!(
            probe.peek_kind(),
            Some(TokKind::LBrace | TokKind::Semi | TokKind::Colon)
        )
    }

    fn looks_like_var_template_decl(
        &mut self,
        cur: &TokCursor<'_>,
        known_tps: &[String],
    ) -> bool {
        let mut probe = *cur;
        if self.parse_type_expr(&mut probe, known_tps).is_err() {
            return false;
        }
        if self.parse_qual_name_in_type(&mut probe, known_tps).is_err() {
            return false;
        }
        matches!(
            probe.peek_kind(),
            Some(TokKind::Assign | TokKind::Semi | TokKind::LBrace)
        )
    }

    fn looks_like_out_of_line_static_member_redecl(&mut self, cur: &TokCursor<'_>) -> bool {
        let mut probe = *cur;
        let _ = self.parse_decl_quals(&mut probe, &[]);
        if self.parse_type_expr(&mut probe, &[]).is_err() {
            return false;
        }
        let Ok(qn) = self.parse_qual_name_in_type(&mut probe, &[]) else {
            return false;
        };
        qn.segments.len() >= 2 && probe.peek_kind() == Some(TokKind::Semi)
    }

    pub(super) fn looks_like_var_const_decl(&mut self, cur: &TokCursor<'_>) -> bool {
        let mut probe = *cur;
        if self.parse_type_expr(&mut probe, &[]).is_err() {
            return false;
        }
        if probe.peek_kind() != Some(TokKind::Ident) || probe.is_word("operator") {
            return false;
        }
        probe.advance();
        probe.peek_kind() == Some(TokKind::Assign)
    }

    fn looks_like_constexpr_var_decl(&mut self, cur: &TokCursor<'_>) -> bool {
        let mut probe = *cur;
        if self.parse_type_expr(&mut probe, &[]).is_err() {
            return false;
        }
        if probe.peek_kind() != Some(TokKind::Ident) || probe.is_word("operator") {
            return false;
        }
        probe.advance();
        probe.skip_attributes();
        matches!(
            probe.peek_kind(),
            Some(TokKind::Assign | TokKind::LBrace | TokKind::Semi)
        )
    }

    fn looks_like_static_const_integral_decl(&mut self, cur: &TokCursor<'_>) -> bool {
        if cur.peek_kind() != Some(TokKind::KwConst) {
            return false;
        }
        self.looks_like_var_const_decl(cur)
    }

    fn looks_like_non_func_var_decl(&mut self, cur: &TokCursor<'_>) -> bool {
        let mut probe = *cur;
        let Ok((mut ty, Some(name), false)) =
            self.parse_declarator_type_and_name(&mut probe, &[], true)
        else {
            return false;
        };
        if name == "operator" {
            return false;
        }
        while let CxxTypeExpr::Attributed { inner, .. } = ty {
            ty = *inner;
        }
        if matches!(ty, CxxTypeExpr::Function { .. }) {
            return false;
        }
        probe.skip_attributes();
        matches!(
            probe.peek_kind(),
            Some(TokKind::Semi | TokKind::Assign | TokKind::LBrace | TokKind::Comma)
        )
    }

    fn parse_global_var_decls_into_unit(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        quals: &DeclQuals,
        linkage: AbiLinkage,
        out: &mut CxxParsedUnit,
    ) -> Result<(), String> {
        let base_spec = self.parse_base_type_spec(cur, &[])?;
        self.parse_global_var_decls_with_base(cur, ns_stack, quals, linkage, base_spec, out)
    }

    fn parse_global_var_decls_with_base(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        quals: &DeclQuals,
        linkage: AbiLinkage,
        mut base_spec: CxxTypeExpr,
        out: &mut CxxParsedUnit,
    ) -> Result<(), String> {
        let mut spec_attrs = quals.attrs.clone();
        base_spec = peel_type_attrs(base_spec, &mut spec_attrs);
        if let Some(vb) = spec_attrs.vector_bytes.take() {
            base_spec = CxxTypeExpr::VectorBytes {
                elem: Box::new(base_spec),
                bytes: Box::new(vb),
            };
        }
        loop {
            let mut item_attrs = spec_attrs.clone();
            let (mut ty, opt_name, _) =
                self.apply_declarator_ops(base_spec.clone(), cur, &[], true)?;
            ty = peel_type_attrs(ty, &mut item_attrs);
            let name = opt_name.ok_or_else(|| "expected global variable identifier".to_string())?;
            item_attrs.merge(self.parse_cxx_attrs(cur, &[], true)?);
            if let Some(vb) = item_attrs.vector_bytes.take() {
                ty = CxxTypeExpr::VectorBytes {
                    elem: Box::new(ty),
                    bytes: Box::new(vb),
                };
            }
            let init = if cur.eat_kind(TokKind::Assign) {
                if cur.peek_kind() == Some(TokKind::LBrace) {
                    Some(self.parse_init_list_expr(cur, &[])?)
                } else {
                    Some(self.parse_expr_prec(cur, &[], 2, false)?)
                }
            } else if cur.peek_kind() == Some(TokKind::LBrace) {
                Some(self.parse_init_list_expr(cur, &[])?)
            } else {
                None
            };
            item_attrs.merge(self.parse_cxx_attrs(cur, &[], true)?);
            out.global_vars.push(CxxGlobalVarAst {
                ns_path: ns_stack.to_vec(),
                name,
                ty,
                linkage,
                is_static: quals.is_static,
                is_thread_local: quals.is_thread_local,
                is_extern: quals.is_extern && !quals.extern_c && !quals.extern_cxx
                    || (quals.is_extern && init.is_none()),
                is_inline: quals.is_inline_kw,
                align_specs: item_attrs.align_specs,
                init,
            });
            if !cur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        cur.expect_kind(TokKind::Semi)?;
        Ok(())
    }

    pub(super) fn parse_decl_quals(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<DeclQuals, String> {
        let mut q = DeclQuals::default();
        loop {
            q.attrs.merge(self.parse_cxx_attrs(cur, known_tps, false)?);
            if cur.eat_kind(TokKind::KwStatic) {
                q.is_static = true;
            } else if cur.eat_kind(TokKind::KwExtern) {
                q.is_extern = true;
                if cur.peek_kind() == Some(TokKind::StringLit) {
                    let lang = decode_str_lit(cur.peek_text());
                    if lang == "C" {
                        q.extern_c = true;
                        cur.advance();
                    } else if lang == "C++" {
                        q.extern_cxx = true;
                        cur.advance();
                    }
                }
            } else if cur.eat_kind(TokKind::KwHost) {
                q.has_host = true;
            } else if cur.eat_kind(TokKind::KwDevice) {
                q.has_device = true;
            } else if cur.eat_kind(TokKind::KwGlobal) {
                q.has_global = true;
            } else if cur.eat_word("__constant__") {
                q.has_constant = true;
            } else if cur.eat_word("__launch_bounds__") {
                q.launch_bounds = Some(self.parse_launch_bounds_args(cur, known_tps)?);
            } else if cur.eat_word("inline")
                || cur.eat_word("__inline__")
                || cur.eat_word("__inline")
                || cur.eat_word("__forceinline__")
            {
                q.is_inline = true;
                q.is_inline_kw = true;
            } else if cur.eat_word("__noinline__") {
                q.is_inline = true;
            } else if cur.eat_word("constexpr") {
                q.is_constexpr = true;
            } else if cur.eat_word("mutable") {
                // `mutable` is a storage class specifier, not the field's type.
            } else if q.is_extern && (cur.eat_word("__thread") || cur.eat_word("thread_local")) {
                q.is_thread_local = true;
            } else if cur.eat_word("virtual") {
                q.is_virtual = true;
            } else if cur.eat_word("friend") {
                q.is_friend = true;
            } else if cur.eat_word("explicit") {
                if cur.peek_kind() == Some(TokKind::LParen) {
                    let close = cur.dyck.match_idx[cur.pos] as usize;
                    cur.pos = close + 1;
                }
                q.is_explicit = true;
            } else {
                break;
            }
        }
        Ok(q)
    }

    fn parse_launch_bounds_args(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<(CxxExpr, Option<CxxExpr>), String> {
        if cur.peek_kind() != Some(TokKind::LParen) {
            return Err("expected `(` after `__launch_bounds__`".to_string());
        }
        let lp = cur.pos;
        let rp = cur.dyck.match_idx[lp] as usize;
        cur.pos = rp + 1;
        let mut lb_cur = cur.sub_cursor(lp + 1, rp);
        let max_t = self.parse_expr_prec(&mut lb_cur, known_tps, 2, false)?;
        let min_b = if lb_cur.eat_kind(TokKind::Comma) {
            let b = self.parse_expr_prec(&mut lb_cur, known_tps, 2, false)?;
            // Ignore optional 3rd SM90 cluster bound argument if present
            if lb_cur.eat_kind(TokKind::Comma) {
                let _ = self.parse_expr_prec(&mut lb_cur, known_tps, 2, false)?;
            }
            Some(b)
        } else {
            None
        };
        Ok((max_t, min_b))
    }

    pub(super) fn parse_ns_path(&self, cur: &mut TokCursor<'_>) -> Result<Vec<String>, String> {
        let _ = cur.eat_kind(TokKind::ColonColon);
        let mut path = Vec::new();
        path.push(self.expect_ident(cur)?);
        while cur.eat_kind(TokKind::ColonColon) {
            path.push(self.expect_ident(cur)?);
        }
        Ok(path)
    }

    pub(super) fn expect_ident(&self, cur: &mut TokCursor<'_>) -> Result<String, String> {
        if cur.peek_kind() == Some(TokKind::Ident) {
            let s = cur.peek_text().to_string();
            cur.advance();
            Ok(s)
        } else {
            Err(format!(
                "expected identifier, found `{}` ({:?}) at byte {}",
                cur.peek_text(),
                cur.peek_kind(),
                cur.byte_offset()
            ))
        }
    }

    pub(super) fn parse_static_assert_tail(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<(CxxExpr, String), String> {
        if cur.peek_kind() != Some(TokKind::LParen) {
            return Err("expected `(` after `static_assert`".to_string());
        }
        let lparen = cur.pos;
        let rparen = cur.dyck.match_idx[lparen] as usize;
        let d_inner = cur.dyck.depth[lparen] + 1;

        let comma_pos = (rparen >= lparen + 3
            && cur.tokens.kinds[rparen - 1] == TokKind::StringLit
            && cur.tokens.kinds[rparen - 2] == TokKind::Comma
            && cur.dyck.depth[rparen - 2] == d_inner)
            .then_some(rparen - 2);

        let cond_end = comma_pos.unwrap_or(rparen);
        let mut cond_cur = cur.sub_cursor(lparen + 1, cond_end);
        let cond = self.parse_expr(&mut cond_cur, known_tps)?;

        let msg = if let Some(cp) = comma_pos {
            let msg_cur = cur.sub_cursor(cp + 1, rparen);
            if msg_cur.peek_kind() == Some(TokKind::StringLit) {
                decode_str_lit(msg_cur.peek_text())
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        cur.pos = rparen + 1;
        cur.expect_kind(TokKind::Semi)?;
        Ok((cond, msg))
    }

    pub(super) fn parse_template_param_list(
        &mut self,
        cur: &mut TokCursor<'_>,
    ) -> Result<Vec<CxxTemplateParam>, String> {
        cur.expect_kind(TokKind::Lt)?;
        let mut params = Vec::new();
        if cur.can_close_template_gt() {
            cur.consume_template_gt()?;
            return Ok(params);
        }

        let mut known_tp_names: Vec<String> = Vec::new();
        loop {
            cur.skip_attributes();
            // Template-template parameter `template<...> class C` -> parse as type param `C`
            if cur.eat_kind(TokKind::KwTemplate) && cur.peek_kind() == Some(TokKind::Lt) {
                let _ = self.parse_template_param_list(cur)?;
            }
            // `typename enable_if<C, bool>::type = true` is an unnamed NON-type parameter whose
            // type merely starts with `typename`; a type parameter's name is never followed by
            // `::` or `<`.
            let typename_starts_nttp_type = cur.peek_kind() == Some(TokKind::KwTypename)
                && (cur.next_kind() == Some(TokKind::ColonColon)
                    || (cur.next_kind() == Some(TokKind::Ident)
                        && cur.pos + 2 < cur.limit
                        && matches!(
                            cur.tokens.kinds[cur.pos + 2],
                            TokKind::ColonColon | TokKind::Lt
                        )));
            if !typename_starts_nttp_type
                && matches!(cur.peek_kind(), Some(TokKind::KwTypename | TokKind::KwClass))
            {
                cur.advance();
                let is_pack = cur.eat_ellipsis();
                let name = if cur.peek_kind() == Some(TokKind::Ident) {
                    self.expect_ident(cur)?
                } else {
                    format!("__anon_tp_{}", params.len())
                };
                let default = if cur.eat_kind(TokKind::Assign) {
                    Some(self.parse_type_expr(cur, &known_tp_names)?)
                } else {
                    None
                };
                known_tp_names.push(name.clone());
                params.push(CxxTemplateParam::Type {
                    name,
                    is_pack,
                    default,
                    constraint: None,
                });
            } else {
                // Check C++20 constrained type parameter `template<Concept T>` / `template<ns::Concept<U>... Ts>`:
                let saved_cp = *cur;
                let mut matched_concept: Option<CxxQualName> = None;
                if matches!(cur.peek_kind(), Some(TokKind::Ident | TokKind::ColonColon))
                    && !self.is_builtin_type_start(cur)
                    && !cur.is_word("auto")
                {
                    if let Ok(cqn) = self.parse_qual_name_in_type(cur, &known_tp_names)
                        && self.is_known_concept_qn(&cqn)
                    {
                        matched_concept = Some(cqn);
                    } else {
                        *cur = saved_cp;
                    }
                }

                if let Some(constraint_qn) = matched_concept {
                    let is_pack = cur.eat_ellipsis();
                    let name = if cur.peek_kind() == Some(TokKind::Ident) {
                        self.expect_ident(cur)?
                    } else {
                        format!("__anon_tp_{}", params.len())
                    };
                    let default = if cur.eat_kind(TokKind::Assign) {
                        Some(self.parse_type_expr(cur, &known_tp_names)?)
                    } else {
                        None
                    };
                    known_tp_names.push(name.clone());
                    params.push(CxxTemplateParam::Type {
                        name,
                        is_pack,
                        default,
                        constraint: Some(constraint_qn),
                    });
                } else {
                    let mut ty = self.parse_type_expr(cur, &known_tp_names)?;
                    let mut is_pack = false;
                    if let CxxTypeExpr::PackExpand(inner) = ty {
                        ty = *inner;
                        is_pack = true;
                    } else if cur.eat_ellipsis() {
                        is_pack = true;
                    }
                    let name = if cur.peek_kind() == Some(TokKind::Ident) {
                        self.expect_ident(cur)?
                    } else {
                        format!("__anon_nttp_{}", params.len())
                    };
                    let default = if cur.eat_kind(TokKind::Assign) {
                        Some(self.parse_template_default_expr(cur, &known_tp_names)?)
                    } else {
                        None
                    };
                    params.push(CxxTemplateParam::NonType {
                        name,
                        ty,
                        is_pack,
                        default,
                    });
                }
            }

            if cur.eat_kind(TokKind::Comma) {
                continue;
            }
            cur.consume_template_gt()?;
            break;
        }
        Ok(params)
    }

    pub(super) fn parse_template_default_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        tparams: &[String],
    ) -> Result<CxxExpr, String> {
        self.parse_expr_prec(cur, tparams, 2, true)
    }

    pub(super) fn parse_class_decl(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        tparams: Vec<CxxTemplateParam>,
    ) -> Result<CxxClassAst, String> {
        Ok(self
            .parse_class_decl_ext(cur, ns_stack, tparams, CxxParsedAttrs::default())?
            .0)
    }

    pub(super) fn parse_class_decl_ext(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        tparams: Vec<CxxTemplateParam>,
        lead_attrs: CxxParsedAttrs,
    ) -> Result<(CxxClassAst, bool), String> {
        self.parse_class_decl_inner(cur, ns_stack, tparams, lead_attrs, true)
    }

    fn parse_class_decl_inner(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        tparams: Vec<CxxTemplateParam>,
        mut cls_attrs: CxxParsedAttrs,
        eat_trailing_semi: bool,
    ) -> Result<(CxxClassAst, bool), String> {
        let is_union = cur.is_word("union");
        let public_by_default = !cur.is_word("class");
        if !self.is_record_keyword(cur) {
            return Err("expected `struct`, `class`, or `union`".to_string());
        }
        cur.advance();
        let mut tp_names = self.active_outer_tp_names.clone();
        for p in &tparams {
            let pn = p.name().to_string();
            if !tp_names.contains(&pn) {
                tp_names.push(pn);
            }
        }
        cls_attrs.merge(self.parse_cxx_attrs(cur, &tp_names, false)?);
        // `class Outer::Nested { ... };` defines the previously declared
        // member in its class scope, not a new namespace-level class.
        let mut qualified_ns = ns_stack.to_vec();
        while cur.peek_kind() == Some(TokKind::Ident)
            && cur.next_kind() == Some(TokKind::ColonColon)
        {
            qualified_ns.push(self.expect_ident(cur)?);
            cur.advance();
        }
        // Unnamed `struct { ... } member;` gets a unique synthetic tag.
        let mut name = if cur.peek_kind() == Some(TokKind::LBrace) {
            self.anon_record_counter += 1;
            format!("__gpucc_anon_record_{}_{}", self.tu_idx, self.anon_record_counter)
        } else {
            self.expect_ident(cur)?
        };
        cls_attrs.merge(self.parse_cxx_attrs(cur, &tp_names, false)?);

        // Check for explicit or partial specialization `< PatternArgs... >`!
        let spec_pattern = loop {
            let args = if cur.peek_kind() == Some(TokKind::Lt) {
                Some(self.parse_template_arg_list(cur, &tp_names)?)
            } else {
                None
            };
            if !cur.eat_kind(TokKind::ColonColon) {
                break args;
            }
            qualified_ns.push(name);
            name = self.expect_ident(cur)?;
        };
        let ns_stack = qualified_ns.as_slice();
        cls_attrs.merge(self.parse_cxx_attrs(cur, &tp_names, false)?);
        let is_final = cur.eat_word("final");
        cls_attrs.merge(self.parse_cxx_attrs(cur, &tp_names, false)?);

        let own_is_tmpl = !tparams.is_empty() || spec_pattern.is_some();
        let is_tmpl = own_is_tmpl || self.in_template_class_depth > 0;
        self.register_type_name(ns_stack, &name, own_is_tmpl);

        if cur.eat_kind(TokKind::Semi) {
            if cls_attrs.is_packed || !cls_attrs.align_specs.is_empty() {
                return Err(format!(
                    "`packed` or `aligned`/`alignas` attribute cannot be applied to forward declaration of `{name}`"
                ));
            }
            return Ok((
                CxxClassAst::forward(ns_stack, name, is_union, is_final, tparams, spec_pattern),
                true,
            ));
        }

        let prev_outer_len = self.active_outer_tp_names.len();
        if own_is_tmpl {
            self.in_template_class_depth += 1;
        }
        for p in &tparams {
            let pn = p.name().to_string();
            if !self.active_outer_tp_names.contains(&pn) {
                self.active_outer_tp_names.push(pn);
            }
        }
        let body_res = self.parse_class_bases_and_body(
            cur,
            ns_stack,
            name,
            is_union,
            public_by_default,
            is_final,
            is_tmpl,
            tparams,
            spec_pattern,
            cls_attrs,
            &tp_names,
            eat_trailing_semi,
        );
        self.active_outer_tp_names.truncate(prev_outer_len);
        if own_is_tmpl {
            self.in_template_class_depth -= 1;
        }
        body_res
    }

    #[allow(clippy::too_many_arguments)]
    fn parse_class_bases_and_body(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        name: String,
        is_union: bool,
        public_by_default: bool,
        is_final: bool,
        is_tmpl: bool,
        tparams: Vec<CxxTemplateParam>,
        spec_pattern: Option<Vec<CxxTemplateArgExpr>>,
        mut cls_attrs: CxxParsedAttrs,
        tp_names: &[String],
        eat_trailing_semi: bool,
    ) -> Result<(CxxClassAst, bool), String> {

        // Parse optional inheritance base-specifier-list `: [public|protected|private] Base1 [, ...]`!
        let mut bases = Vec::new();
        let mut virtual_bases = Vec::new();
        if cur.eat_kind(TokKind::Colon) {
            loop {
                cur.skip_attributes();
                let mut public = public_by_default;
                loop {
                    if cur.eat_word("virtual") {
                        virtual_bases.push(bases.len());
                    } else if cur.eat_word("public") {
                        public = true;
                    } else if cur.eat_word("protected") || cur.eat_word("private") {
                        public = false;
                    } else {
                        break;
                    }
                    cur.skip_attributes();
                }
                let base_ty = self.parse_type_expr(cur, &tp_names)?;
                let _ = cur.eat_ellipsis();
                bases.push((base_ty, public));
                if !cur.eat_kind(TokKind::Comma) {
                    break;
                }
            }
        }

        cls_attrs.merge(self.parse_cxx_attrs(cur, &tp_names, false)?);
        if cur.peek_kind() != Some(TokKind::LBrace) {
            return Err(format!("expected `{{` or `;` in struct/class `{name}`"));
        }
        let lbrace = cur.pos;
        let rbrace = cur.dyck.match_idx[lbrace] as usize;
        let mut body_cur = cur.sub_cursor(lbrace + 1, rbrace);

        let mut fields = Vec::new();
        let mut member_var_templates = Vec::new();
        let mut static_consts = Vec::new();
        let mut type_aliases = Vec::new();
        let mut alias_templates = Vec::new();
        let mut nested_classes = Vec::new();
        let mut enums = Vec::new();
        let mut static_asserts = Vec::new();
        let mut using_members = Vec::new();
        let mut methods = Vec::new();
        let mut friends = Vec::new();
        let mut local_tp_names = tp_names.to_vec();
        local_tp_names.push(name.clone());

        let class_qname = CxxQualName::simple(name.clone());

        while !body_cur.is_eof() {
            self.err_pos_hint = body_cur.byte_offset() as usize;
            let mut eof_probe = body_cur;
            eof_probe.skip_attributes();
            if eof_probe.is_eof() {
                break;
            }
            if eof_probe.eat_kind(TokKind::Semi) {
                body_cur = eof_probe;
                continue;
            }
            let member_lead_attrs = self.parse_cxx_attrs(&mut body_cur, &local_tp_names, false)?;
            // Access specifiers `public:`, `private:`, `protected:`
            if (body_cur.is_word("public")
                || body_cur.is_word("private")
                || body_cur.is_word("protected"))
                && body_cur.pos + 1 < body_cur.limit
                && body_cur.tokens.kinds[body_cur.pos + 1] == TokKind::Colon
            {
                body_cur.pos += 2;
                continue;
            }

            // `static_assert(...)` inside class body
            if body_cur.eat_word("static_assert") {
                let (cond, msg) = self.parse_static_assert_tail(&mut body_cur, &local_tp_names)?;
                static_asserts.push((cond, msg));
                continue;
            }

            // `using Alias = Type;` or `using Base::foo;` inside class body
            if body_cur.eat_word("using") {
                let _ = body_cur.eat_kind(TokKind::KwTypename);
                let saved_u = body_cur;
                if body_cur.peek_kind() == Some(TokKind::Ident) {
                    let alias_name = self.expect_ident(&mut body_cur)?;
                    let mut u_attrs = member_lead_attrs;
                    u_attrs.merge(self.parse_cxx_attrs(&mut body_cur, &local_tp_names, false)?);
                    if body_cur.eat_kind(TokKind::Assign) {
                        let mut target_ty = self.parse_type_expr(&mut body_cur, &local_tp_names)?;
                        target_ty = Self::wrap_type_with_attrs(target_ty, u_attrs);
                        body_cur.expect_kind(TokKind::Semi)?;
                        local_tp_names.push(alias_name.clone());
                        type_aliases.push((alias_name, target_ty));
                        continue;
                    }
                }
                body_cur = saved_u;
                let mut probe = body_cur;
                if let Ok(name) = self.parse_qual_name_in_type(&mut probe, &local_tp_names)
                    && name.segments.len() > 1 && probe.peek_kind() == Some(TokKind::Semi)
                {
                    using_members.push(name.segments.last().unwrap().0.clone());
                }
                self.skip_to_top_level_semi(&mut body_cur)?;
                continue;
            }

            // `typedef Type Alias;` inside class body
            if body_cur.eat_word("typedef") {
                let (mut target_ty, opt_name, _) =
                    self.parse_declarator_type_and_name(&mut body_cur, &local_tp_names, true)?;
                let alias_name =
                    opt_name.ok_or_else(|| "expected alias name in member typedef".to_string())?;
                let mut t_attrs = member_lead_attrs;
                t_attrs.merge(self.parse_cxx_attrs(&mut body_cur, &local_tp_names, true)?);
                target_ty = Self::wrap_type_with_attrs(target_ty, t_attrs);
                body_cur.expect_kind(TokKind::Semi)?;
                local_tp_names.push(alias_name.clone());
                type_aliases.push((alias_name, target_ty));
                continue;
            }

            // Nested non-template `struct` / `class` / `union` inside class body
            if self.is_record_keyword(&body_cur) && self.looks_like_class_def_or_fwd(&body_cur) {
                let mut nested_ns = ns_stack.to_vec();
                nested_ns.push(name.clone());
                let (nested_cls, ate_semi) = self.parse_class_decl_ext(
                    &mut body_cur,
                    &nested_ns,
                    Vec::new(),
                    member_lead_attrs,
                )?;
                let nested_name = nested_cls.name.clone();
                let nested_is_anon = nested_name.starts_with("__gpucc_anon_record_");
                local_tp_names.push(nested_name.clone());
                if nested_cls.has_body || !is_tmpl {
                    nested_classes.push(nested_cls);
                }
                // `struct T { ... } a, *b;`: member declarators of the just-defined record type.
                // Only when the record's `}` was not directly followed by `;`.
                if !ate_semi
                    && matches!(body_cur.peek_kind(), Some(TokKind::Ident | TokKind::Star))
                {
                    let nested_ty = CxxTypeExpr::Named(CxxQualName::simple(nested_name));
                    loop {
                        let mut f_attrs = CxxParsedAttrs::default();
                        let (mut fty, fname, _) = self.apply_declarator_ops(
                            nested_ty.clone(),
                            &mut body_cur,
                            &local_tp_names,
                            true,
                        )?;
                        fty = peel_type_attrs(fty, &mut f_attrs);
                        let fname = fname
                            .ok_or_else(|| format!("expected member name after nested record in `{name}`"))?;
                        f_attrs.merge(self.parse_cxx_attrs(&mut body_cur, &local_tp_names, true)?);
                        fields.push(CxxFieldAst {
                            name: fname,
                            ty: fty,
                            bit_width: None,
                            is_packed: f_attrs.is_packed,
                            align_specs: f_attrs.align_specs,
                            default_init: None,
                        });
                        if !body_cur.eat_kind(TokKind::Comma) {
                            break;
                        }
                    }
                    body_cur.expect_kind(TokKind::Semi)?;
                } else if nested_is_anon {
                    // An anonymous union (or GNU anonymous struct) occupies
                    // one field. Inject the members only during lookup.
                    fields.push(CxxFieldAst {
                        name: String::new(),
                        ty: CxxTypeExpr::Named(CxxQualName::simple(nested_name)),
                        bit_width: None,
                        is_packed: false,
                        align_specs: Vec::new(),
                        default_init: None,
                    });
                }
                continue;
            }

            // `enum [class] Name { ... };` inside class body
            if body_cur.is_word("enum") && self.looks_like_enum_decl(&body_cur) {
                let mut en = self.parse_enum_decl(&mut body_cur, ns_stack, &local_tp_names)?;
                en.is_packed |= member_lead_attrs.is_packed;
                local_tp_names.push(en.name.clone());
                enums.push(en);
                continue;
            }

            // Member `template<...>` (member alias template, nested class template, friend function template, or member function template)
            if body_cur.eat_kind(TokKind::KwTemplate) {
                let m_tps = self.parse_template_param_list(&mut body_cur)?;
                body_cur.skip_attributes();
                let mut combined_tps = local_tp_names.clone();
                for tp in &m_tps {
                    if !combined_tps.contains(&tp.name().to_string()) {
                        combined_tps.push(tp.name().to_string());
                    }
                }
                let m_lead_req = if body_cur.eat_word("requires") {
                    Some(self.parse_constraint_expr(&mut body_cur, &combined_tps)?)
                } else {
                    None
                };
                body_cur.skip_attributes();
                if body_cur.eat_word("using") {
                    let alias_name = self.expect_ident(&mut body_cur)?;
                    body_cur.skip_attributes();
                    body_cur.expect_kind(TokKind::Assign)?;
                    let target_ty = self.parse_type_expr(&mut body_cur, &combined_tps)?;
                    body_cur.expect_kind(TokKind::Semi)?;
                    local_tp_names.push(alias_name.clone());
                    alias_templates.push((m_tps, alias_name, target_ty));
                    continue;
                }
                if self.is_record_keyword(&body_cur) && self.looks_like_class_def_or_fwd(&body_cur)
                {
                    let mut nested_ns = ns_stack.to_vec();
                    nested_ns.push(name.clone());
                    let mut nested = self.parse_class_decl(&mut body_cur, &nested_ns, m_tps)?;
                    nested.requires_clause = m_lead_req;
                    local_tp_names.push(nested.name.clone());
                    nested_classes.push(nested);
                    continue;
                }
                let saved_mf = body_cur;
                let mf_quals = self.parse_decl_quals(&mut body_cur, &combined_tps)?;
                if mf_quals.is_friend {
                    body_cur = saved_mf;
                    if self.friend_has_inline_body(&body_cur) {
                        let mut f_ast = self.parse_func_or_method_decl(
                            &mut body_cur,
                            ns_stack,
                            None,
                            m_tps,
                            AbiLinkage::CxxItanium,
                        )?;
                        f_ast.requires_clause =
                            Self::combine_requires(m_lead_req, f_ast.requires_clause.take());
                        friends.push(f_ast);
                    } else {
                        self.skip_friend_decl(&mut body_cur)?;
                    }
                    continue;
                }
                // Check static constexpr member variable template (`template<...> static constexpr bool _S_v = ...;`)
                if mf_quals.is_static
                    && (mf_quals.is_constexpr || body_cur.peek_kind() == Some(TokKind::KwConst))
                    && self.looks_like_var_template_decl(&body_cur, &combined_tps)
                {
                    let ty = self.parse_type_expr(&mut body_cur, &combined_tps)?;
                    let qn = self.parse_qual_name_in_type(&mut body_cur, &combined_tps)?;
                    let (name, spec_pattern) = qn.segments.into_iter().last().unwrap();
                    if body_cur.eat_kind(TokKind::Assign) {
                        let init = self.parse_expr(&mut body_cur, &combined_tps)?;
                        member_var_templates.push(CxxVarTemplateAst {
                            ns_path: ns_stack.to_vec(), tparams: m_tps, requires_clause: m_lead_req,
                            name, spec_pattern, ty, init,
                        });
                    }
                    body_cur.expect_kind(TokKind::Semi)?;
                    continue;
                }
                body_cur = saved_mf;
                let mut m = self.parse_class_member_func(
                    &mut body_cur,
                    ns_stack,
                    &name,
                    &class_qname,
                    m_tps,
                    &combined_tps,
                )?;
                m.requires_clause = Self::combine_requires(m_lead_req, m.requires_clause.take());
                methods.push(m);
                continue;
            }

            let saved_member = body_cur;
            let mquals = self.parse_decl_quals(&mut body_cur, &local_tp_names)?;

            // `friend ...;` inside class body (inline hidden friends on concrete structs become free functions in `ns_stack`!)
            if mquals.is_friend {
                if self.friend_has_inline_body(&saved_member) {
                    body_cur = saved_member;
                    let f_ast = self.parse_func_or_method_decl(
                        &mut body_cur,
                        ns_stack,
                        None,
                        Vec::new(),
                        AbiLinkage::CxxItanium,
                    )?;
                    friends.push(f_ast);
                } else {
                    self.skip_friend_decl(&mut body_cur)?;
                }
                continue;
            }

            // User-defined conversion operator `[explicit] [constexpr] operator <Type>() [const] [noexcept] { ... }`
            if body_cur.is_word("operator") {
                body_cur = saved_member;
                let m = self.parse_class_member_func(
                    &mut body_cur,
                    ns_stack,
                    &name,
                    &class_qname,
                    Vec::new(),
                    &local_tp_names,
                )?;
                methods.push(m);
                continue;
            }

            // Destructor `[virtual] ~ClassName() { ... }`
            if body_cur.peek_kind() == Some(TokKind::Tilde) {
                body_cur.Pos_or_rewind(saved_member);
                let m = self.parse_class_member_func(
                    &mut body_cur,
                    ns_stack,
                    &name,
                    &class_qname,
                    Vec::new(),
                    &local_tp_names,
                )?;
                methods.push(m);
                continue;
            }

            // Constructor `[explicit] [constexpr] ClassName ( ... ) [: init_list] { ... }`
            if body_cur.is_word(&name)
                && body_cur.pos + 1 < body_cur.limit
                && body_cur.tokens.kinds[body_cur.pos + 1] == TokKind::LParen
            {
                body_cur = saved_member;
                let m = self.parse_class_member_func(
                    &mut body_cur,
                    ns_stack,
                    &name,
                    &class_qname,
                    Vec::new(),
                    &local_tp_names,
                )?;
                methods.push(m);
                continue;
            }

            // `static constexpr Type kName = expr;` or `static const Integral kName = expr;`
            if mquals.is_static && !self.looks_like_member_method(&body_cur, &local_tp_names) {
                // Static members (including `static const id* const facets[]`)
                // are declarations, not subobjects contributing to layout.
                let (fty, fname, _) = self.parse_declarator_type_and_name(
                    &mut body_cur, &local_tp_names, true,
                )?;
                let fname = fname.ok_or_else(|| format!("expected static member name in `{name}`"))?;
                if body_cur.eat_kind(TokKind::Assign) || body_cur.peek_kind() == Some(TokKind::LBrace) {
                    let init = if body_cur.peek_kind() == Some(TokKind::LBrace) {
                        self.parse_init_list_expr(&mut body_cur, &local_tp_names)?
                    } else {
                        self.parse_expr(&mut body_cur, &local_tp_names)?
                    };
                    body_cur.expect_kind(TokKind::Semi)?;
                    static_consts.push(CxxStaticConstAst {
                        preceding_aliases: type_aliases.len(),
                        name: fname,
                        ty: fty,
                        init,
                    });
                } else {
                    body_cur.expect_kind(TokKind::Semi)?;
                }
                continue;
            }

            // Distinguish member method vs non-static data field(s)
            if mquals.is_virtual || self.looks_like_member_method(&body_cur, &local_tp_names) {
                body_cur = saved_member;
                let m = self.parse_class_member_func(
                    &mut body_cur,
                    ns_stack,
                    &name,
                    &class_qname,
                    Vec::new(),
                    &local_tp_names,
                )?;
                methods.push(m);
            } else {
                body_cur = saved_member;
                let dq = self.parse_decl_quals(&mut body_cur, &local_tp_names)?;
                let mut spec_attrs = member_lead_attrs;
                spec_attrs.merge(dq.attrs);
                let (mut fty_first, opt_fname, _) =
                    self.parse_declarator_type_and_name(&mut body_cur, &local_tp_names, true)?;
                fty_first = peel_type_attrs(fty_first, &mut spec_attrs);
                if let Some(vb) = spec_attrs.vector_bytes.take() {
                    fty_first = CxxTypeExpr::VectorBytes {
                        elem: Box::new(fty_first),
                        bytes: Box::new(vb),
                    };
                }
                // Anonymous bitfield `int : 0;` or `unsigned : 4;`
                if opt_fname.is_none() && body_cur.eat_kind(TokKind::Colon) {
                    let bw = self.parse_expr_prec(&mut body_cur, &local_tp_names, 2, false)?;
                    let post_bf_attrs =
                        self.parse_cxx_attrs(&mut body_cur, &local_tp_names, true)?;
                    if !spec_attrs.align_specs.is_empty() || !post_bf_attrs.align_specs.is_empty()
                    {
                        return Err(format!(
                            "`aligned` / `alignas` attribute cannot be applied to bit-field in `{name}`"
                        ));
                    }
                    body_cur.expect_kind(TokKind::Semi)?;
                    fields.push(CxxFieldAst {
                        name: String::new(),
                        ty: fty_first,
                        bit_width: Some(bw),
                        is_packed: spec_attrs.is_packed || post_bf_attrs.is_packed,
                        align_specs: Vec::new(),
                        default_init: None,
                    });
                    continue;
                }
                let first_fname =
                    opt_fname.ok_or_else(|| format!("expected field name in `{name}`"))?;
                let base_no_ptr = strip_ptr_ref_for_multi(&fty_first);
                let mut first_field = true;
                let mut cur_fty = fty_first;
                let mut cur_fname = first_fname;
                loop {
                    let mut field_attrs = CxxParsedAttrs {
                        is_packed: spec_attrs.is_packed,
                        align_specs: spec_attrs.align_specs.clone(),
                        vector_bytes: None,
                    };
                    if !first_field {
                        let mut t = base_no_ptr.clone();
                        while body_cur.eat_kind(TokKind::Star) {
                            t = CxxTypeExpr::Ptr(Box::new(t));
                        }
                        field_attrs.merge(self.parse_cxx_attrs(
                            &mut body_cur,
                            &local_tp_names,
                            false,
                        )?);
                        cur_fname = self.expect_ident(&mut body_cur)?;
                        while body_cur.peek_kind() == Some(TokKind::LBracket) {
                            let lb = body_cur.pos;
                            let rb = body_cur.dyck.match_idx[lb] as usize;
                            let len_e = if lb + 1 < rb {
                                let mut lc = body_cur.sub_cursor(lb + 1, rb);
                                Some(Box::new(self.parse_expr(&mut lc, &local_tp_names)?))
                            } else {
                                None
                            };
                            body_cur.pos = rb + 1;
                            t = CxxTypeExpr::Array(Box::new(t), len_e);
                        }
                        cur_fty = t;
                    }
                    first_field = false;
                    field_attrs.merge(self.parse_cxx_attrs(
                        &mut body_cur,
                        &local_tp_names,
                        true,
                    )?);
                    if let Some(vb) = field_attrs.vector_bytes.take() {
                        cur_fty = CxxTypeExpr::VectorBytes {
                            elem: Box::new(cur_fty),
                            bytes: Box::new(vb),
                        };
                    }
                    let bit_width = if body_cur.eat_kind(TokKind::Colon) {
                        let bw = self.parse_expr_prec(&mut body_cur, &local_tp_names, 2, false)?;
                        field_attrs.merge(self.parse_cxx_attrs(
                            &mut body_cur,
                            &local_tp_names,
                            true,
                        )?);
                        Some(bw)
                    } else {
                        None
                    };
                    let default_init = if body_cur.eat_kind(TokKind::Assign) {
                        Some(self.parse_expr_prec(&mut body_cur, &local_tp_names, 2, false)?)
                    } else if body_cur.peek_kind() == Some(TokKind::LBrace) {
                        Some(self.parse_init_list_expr(&mut body_cur, &local_tp_names)?)
                    } else {
                        None
                    };
                    field_attrs.merge(self.parse_cxx_attrs(
                        &mut body_cur,
                        &local_tp_names,
                        true,
                    )?);
                    if bit_width.is_some() && !field_attrs.align_specs.is_empty() {
                        return Err(format!(
                            "`aligned` / `alignas` attribute cannot be applied to bit-field `{cur_fname}` in `{name}`"
                        ));
                    }
                    fields.push(CxxFieldAst {
                        name: cur_fname.clone(),
                        ty: cur_fty.clone(),
                        bit_width,
                        is_packed: field_attrs.is_packed,
                        align_specs: field_attrs.align_specs,
                        default_init,
                    });
                    if !body_cur.eat_kind(TokKind::Comma) {
                        break;
                    }
                }
                body_cur.expect_kind(TokKind::Semi)?;
            }
        }

        cur.pos = rbrace + 1;
        cls_attrs.merge(self.parse_cxx_attrs(cur, tp_names, false)?);
        let ate_semi = if eat_trailing_semi {
            cur.eat_kind(TokKind::Semi)
        } else {
            false
        };

        Ok((
            CxxClassAst {
                ns_path: ns_stack.to_vec(),
                name,
                is_union,
                is_final,
                is_packed: cls_attrs.is_packed,
                align_specs: cls_attrs.align_specs,
                bases,
                virtual_bases,
                tparams,
                requires_clause: None,
                spec_pattern,
                fields,
                member_var_templates,
                static_consts,
                type_aliases,
                alias_templates,
                nested_classes,
                enums,
                static_asserts,
                using_members,
                methods,
                friends,
                has_body: true,
            },
            ate_semi,
        ))
    }

    fn friend_has_inline_body(&self, cur: &TokCursor<'_>) -> bool {
        let mut p = *cur;
        let mut saw_paren = false;
        while !p.is_eof() {
            match p.peek_kind() {
                Some(TokKind::Semi) => return false,
                Some(TokKind::KwStruct | TokKind::KwClass) if !saw_paren => return false,
                Some(TokKind::LParen) => {
                    saw_paren = true;
                    p.pos = p.dyck.match_idx[p.pos] as usize + 1;
                }
                Some(TokKind::LBracket) => {
                    p.pos = p.dyck.match_idx[p.pos] as usize + 1;
                }
                Some(TokKind::LBrace) => return saw_paren,
                _ => p.advance(),
            }
        }
        false
    }

    fn skip_friend_decl(&self, cur: &mut TokCursor<'_>) -> Result<(), String> {
        while !cur.is_eof() {
            match cur.peek_kind() {
                Some(TokKind::Semi) => {
                    cur.advance();
                    return Ok(());
                }
                Some(TokKind::LBrace) => {
                    let close = cur.dyck.match_idx[cur.pos] as usize;
                    cur.pos = close + 1;
                    let _ = cur.eat_kind(TokKind::Semi);
                    return Ok(());
                }
                Some(TokKind::LParen | TokKind::LBracket) => {
                    let close = cur.dyck.match_idx[cur.pos] as usize;
                    cur.pos = close + 1;
                }
                _ => cur.advance(),
            }
        }
        Ok(())
    }

    pub(super) fn looks_like_member_method(
        &mut self,
        cur: &TokCursor<'_>,
        tparams: &[String],
    ) -> bool {
        let mut probe = *cur;
        if self.parse_type_expr(&mut probe, tparams).is_err() {
            return false;
        }
        probe.skip_attributes();
        if probe.is_word("operator") {
            return true;
        }
        if probe.peek_kind() == Some(TokKind::Ident) {
            probe.advance();
            probe.skip_attributes();
            return probe.peek_kind() == Some(TokKind::LParen);
        }
        false
    }

    pub(super) fn parse_class_member_func(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        class_name: &str,
        class_qname: &CxxQualName,
        mut tparams: Vec<CxxTemplateParam>,
        known_tps: &[String],
    ) -> Result<CxxFuncAst, String> {
        let quals = self.parse_decl_quals(cur, known_tps)?;
        let (exec_space, has_explicit_exec_space) = quals.exec_space();

        // Destructor `[virtual] ~ClassName()`
        if cur.eat_kind(TokKind::Tilde) {
            let dname = self.expect_ident(cur)?;
            if dname != class_name {
                return Err(format!(
                    "destructor `~{dname}` does not match class `{class_name}`"
                ));
            }
            let (params, is_c_variadic) = self.parse_param_list_ext(cur, known_tps)?;
            let mut is_override = false;
            let mut is_final = false;
            let mut is_noexcept = true; // C++11+ destructors are implicitly noexcept!
            let mut ref_qual = FnRefQual::None;
            let mut noexcept_expr = None;
            self.parse_method_post_quals_ext(
                cur,
                known_tps,
                &mut false,
                &mut false,
                &mut ref_qual,
                &mut false,
                &mut is_override,
                &mut is_final,
                &mut is_noexcept,
                &mut noexcept_expr,
            )?;
            let trail_req = if cur.eat_word("requires") {
                Some(self.parse_constraint_expr(cur, known_tps)?)
            } else {
                None
            };
            let (body, is_pure_virtual, is_defaulted, is_deleted) =
                self.parse_optional_func_body_ext(cur, known_tps)?;
            return Ok(CxxFuncAst {
                tu_idx: self.tu_idx,
                ns_path: ns_stack.to_vec(),
                enclosing_class: Some(class_qname.clone()),
                tparams,
                requires_clause: trail_req,
                linkage: AbiLinkage::CxxItanium,
                is_static: false,
                is_constexpr: quals.is_constexpr,
                is_const_method: false,
                ref_qual,
                is_c_variadic,
                is_inline: quals.is_inline_kw || quals.is_constexpr,
                in_class: true,
                is_explicit: quals.is_explicit,
                is_virtual: quals.is_virtual || is_override || is_pure_virtual,
                is_pure_virtual,
                is_override,
                is_final,
                is_deleted,
                is_defaulted,
                is_noexcept,
                noexcept_expr,
                exec_space,
                has_explicit_exec_space,
                launch_bounds: quals.launch_bounds,
                name: format!("~{class_name}"),
                special: FuncSpecialKind::Destructor,
                ret_ty: CxxTypeExpr::Builtin(BuiltinType::Void),
                params,
                body,
            });
        }

        // Constructor `ClassName(...) [: Base(...), member(expr), ...] { ... }`
        if cur.is_word(class_name)
            && cur.pos + 1 < cur.limit
            && cur.tokens.kinds[cur.pos + 1] == TokKind::LParen
        {
            cur.advance();
            let (mut params, is_c_variadic) = self.parse_param_list_ext(cur, known_tps)?;
            Self::desugar_abbreviated_auto_params(&mut tparams, &mut params);
            let mut is_constexpr = quals.is_constexpr;
            let mut is_noexcept = false;
            let mut ref_qual = FnRefQual::None;
            let mut noexcept_expr = None;
            self.parse_method_post_quals_ext(
                cur,
                known_tps,
                &mut false,
                &mut false,
                &mut ref_qual,
                &mut is_constexpr,
                &mut false,
                &mut false,
                &mut is_noexcept,
                &mut noexcept_expr,
            )?;
            let trail_req = if cur.eat_word("requires") {
                Some(self.parse_constraint_expr(cur, known_tps)?)
            } else {
                None
            };
            let inits = self.parse_ctor_init_list(cur, known_tps)?;
            let (body, _, is_defaulted, is_deleted) =
                self.parse_optional_func_body_ext(cur, known_tps)?;
            return Ok(CxxFuncAst {
                tu_idx: self.tu_idx,
                ns_path: ns_stack.to_vec(),
                enclosing_class: Some(class_qname.clone()),
                tparams,
                requires_clause: trail_req,
                linkage: AbiLinkage::CxxItanium,
                is_static: false,
                is_constexpr,
                is_const_method: false,
                ref_qual,
                is_c_variadic,
                is_inline: quals.is_inline_kw || quals.is_constexpr,
                in_class: true,
                is_explicit: quals.is_explicit,
                is_virtual: false,
                is_pure_virtual: false,
                is_override: false,
                is_final: false,
                is_deleted,
                is_defaulted,
                is_noexcept,
                noexcept_expr,
                exec_space,
                has_explicit_exec_space,
                launch_bounds: quals.launch_bounds,
                name: class_name.to_string(),
                special: FuncSpecialKind::Constructor { inits },
                ret_ty: CxxTypeExpr::Builtin(BuiltinType::Void),
                params,
                body,
            });
        }

        // User-defined conversion operator `[explicit] [constexpr] operator <Type>() [const] [noexcept] { ... }`
        if cur.eat_word("operator") {
            let conv_ty = self.parse_conversion_type_id(cur, known_tps)?;
            let (params, is_c_variadic) = self.parse_param_list_ext(cur, known_tps)?;
            let mut is_const_method = false;
            let mut is_constexpr = quals.is_constexpr;
            let mut is_override = false;
            let mut is_final = false;
            let mut is_noexcept = false;
            let mut ref_qual = FnRefQual::None;
            let mut noexcept_expr = None;
            self.parse_method_post_quals_ext(
                cur,
                known_tps,
                &mut is_const_method,
                &mut false,
                &mut ref_qual,
                &mut is_constexpr,
                &mut is_override,
                &mut is_final,
                &mut is_noexcept,
                &mut noexcept_expr,
            )?;
            let trail_req = if cur.eat_word("requires") {
                Some(self.parse_constraint_expr(cur, known_tps)?)
            } else {
                None
            };
            let (body, is_pure_virtual, is_defaulted, is_deleted) =
                self.parse_optional_func_body_ext(cur, known_tps)?;
            return Ok(CxxFuncAst {
                tu_idx: self.tu_idx,
                ns_path: ns_stack.to_vec(),
                enclosing_class: Some(class_qname.clone()),
                tparams,
                requires_clause: trail_req,
                linkage: AbiLinkage::CxxItanium,
                is_static: false,
                is_constexpr,
                is_const_method,
                ref_qual,
                is_c_variadic,
                is_inline: quals.is_inline_kw || quals.is_constexpr,
                in_class: true,
                is_explicit: quals.is_explicit,
                is_virtual: quals.is_virtual || is_override || is_pure_virtual,
                is_pure_virtual,
                is_override,
                is_final,
                is_deleted,
                is_defaulted,
                is_noexcept,
                noexcept_expr,
                exec_space,
                has_explicit_exec_space,
                launch_bounds: quals.launch_bounds,
                name: "operator_conv".to_string(),
                special: FuncSpecialKind::ConversionOp(conv_ty.clone()),
                ret_ty: conv_ty,
                params,
                body,
            });
        }

        // Regular method or overloaded member `operator...`
        let mut ret_ty = self.parse_type_expr(cur, known_tps)?;
        cur.skip_attributes();
        let (raw_name, op_sym) = self.parse_func_or_operator_unqualified_name(cur)?;
        let (mut params, is_c_variadic) = self.parse_param_list_ext(cur, known_tps)?;
        let mut ext_tps = known_tps.to_vec();
        Self::desugar_abbreviated_auto_params(&mut tparams, &mut params);
        for tp in &tparams {
            if !ext_tps.contains(&tp.name().to_string()) {
                ext_tps.push(tp.name().to_string());
            }
        }
        let mut is_const_method = false;
        let mut is_constexpr = quals.is_constexpr;
        let mut is_override = false;
        let mut is_final = false;
        let mut is_noexcept = false;
        let mut ref_qual = FnRefQual::None;
        let mut noexcept_expr = None;
        self.parse_method_post_quals_ext(
            cur,
            &ext_tps,
            &mut is_const_method,
            &mut false,
            &mut ref_qual,
            &mut is_constexpr,
            &mut is_override,
            &mut is_final,
            &mut is_noexcept,
            &mut noexcept_expr,
        )?;
        if matches!(ret_ty, CxxTypeExpr::Auto) && cur.eat_kind(TokKind::Arrow) {
            ret_ty = self.parse_type_expr(cur, &ext_tps)?;
            self.parse_method_post_quals_ext(
                cur,
                &ext_tps,
                &mut is_const_method,
                &mut false,
                &mut ref_qual,
                &mut is_constexpr,
                &mut is_override,
                &mut is_final,
                &mut is_noexcept,
                &mut noexcept_expr,
            )?;
        }
        let trail_req = if cur.eat_word("requires") {
            Some(self.parse_constraint_expr(cur, &ext_tps)?)
        } else {
            None
        };
        let special = if let Some(sym) = op_sym {
            let total_arity = if quals.is_static {
                params.len()
            } else {
                params.len() + 1
            };
            let opk = OperatorKind::from_symbol(&sym, Some(total_arity))
                .ok_or_else(|| format!("unsupported overloaded operator `operator{sym}`"))?;
            FuncSpecialKind::Operator(opk)
        } else {
            FuncSpecialKind::Normal
        };
        let (body, is_pure_virtual, is_defaulted, is_deleted) =
            self.parse_optional_func_body_ext(cur, &ext_tps)?;

        Ok(CxxFuncAst {
            tu_idx: self.tu_idx,
            ns_path: ns_stack.to_vec(),
            enclosing_class: Some(class_qname.clone()),
            tparams,
            requires_clause: trail_req,
            linkage: AbiLinkage::CxxItanium,
            is_static: quals.is_static,
            is_constexpr,
            is_const_method,
            ref_qual,
            is_c_variadic,
            is_inline: quals.is_inline_kw || quals.is_constexpr,
            in_class: true,
            is_explicit: quals.is_explicit,
            is_virtual: quals.is_virtual || is_override || is_pure_virtual,
            is_pure_virtual,
            is_override,
            is_final,
            is_deleted,
            is_defaulted,
            is_noexcept,
            noexcept_expr,
            exec_space,
            has_explicit_exec_space,
            launch_bounds: quals.launch_bounds,
            name: raw_name,
            special,
            ret_ty,
            params,
            body,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn parse_method_post_quals_ext(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        is_const: &mut bool,
        is_volatile: &mut bool,
        ref_qual: &mut FnRefQual,
        is_constexpr: &mut bool,
        is_override: &mut bool,
        is_final: &mut bool,
        is_noexcept: &mut bool,
        noexcept_expr: &mut Option<CxxExpr>,
    ) -> Result<(), String> {
        loop {
            cur.skip_attributes();
            if cur.eat_kind(TokKind::KwConst) {
                *is_const = true;
            } else if cur.eat_word("volatile") || cur.eat_word("__volatile__") {
                *is_volatile = true;
            } else if cur.eat_kind(TokKind::Amp) {
                *ref_qual = FnRefQual::LValue;
            } else if cur.eat_kind(TokKind::AmpAmp) {
                *ref_qual = FnRefQual::RValue;
            } else if cur.eat_word("constexpr") {
                *is_constexpr = true;
            } else if cur.eat_word("override") {
                *is_override = true;
            } else if cur.eat_word("final") {
                *is_final = true;
            } else if cur.eat_word("noexcept") || cur.eat_word("__noexcept") {
                if cur.peek_kind() == Some(TokKind::LParen) {
                    let nlp = cur.pos;
                    let close = cur.dyck.match_idx[nlp] as usize;
                    let mut inner = cur.sub_cursor(nlp + 1, close);
                    if inner.is_word("false") && nlp + 2 == close {
                        *is_noexcept = false;
                    } else if inner.is_word("true") && nlp + 2 == close {
                        *is_noexcept = true;
                    } else {
                        let e = self.parse_expr(&mut inner, known_tps)?;
                        *is_noexcept = true;
                        *noexcept_expr = Some(e);
                    }
                    cur.pos = close + 1;
                } else {
                    *is_noexcept = true;
                }
            } else if cur.is_word("throw")
                && cur.pos + 2 < cur.limit + 1
                && cur.tokens.kinds[cur.pos + 1] == TokKind::LParen
                && cur.dyck.match_idx[cur.pos + 1] as usize == cur.pos + 2
            {
                // Deprecated dynamic exception specification `throw()` == `noexcept`.
                cur.pos += 3;
                *is_noexcept = true;
            } else {
                break;
            }
        }
        Ok(())
    }

    pub(super) fn parse_func_or_method_decl(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        enclosing: Option<CxxQualName>,
        mut tparams: Vec<CxxTemplateParam>,
        ambient_linkage: AbiLinkage,
    ) -> Result<CxxFuncAst, String> {
        let mut tp_names: Vec<String> = tparams.iter().map(|p| p.name().to_string()).collect();
        let quals = self.parse_decl_quals(cur, &tp_names)?;
        let (exec_space, has_explicit_exec_space) = quals.exec_space();
        let linkage = if quals.extern_c {
            AbiLinkage::ExternC
        } else if quals.extern_cxx {
            AbiLinkage::CxxItanium
        } else {
            ambient_linkage
        };

        // Constructors, destructors and conversion operators have no leading return type.
        if let Some((cls_qname, is_dtor)) = self.try_detect_out_of_line_special_member(cur, &tp_names) {
            let cls_short = cls_qname.segments.last().unwrap().0.clone();
            if cur.is_word("operator") {
                // Reuse the in-class conversion-type-id and post-qualifier parser.
                let mut op = self.parse_class_member_func(
                    cur, ns_stack, &cls_short, &cls_qname, tparams, &tp_names,
                )?;
                op.in_class = false;
                op.is_constexpr |= quals.is_constexpr;
                op.is_inline |= quals.is_inline_kw || quals.is_constexpr;
                op.exec_space = exec_space;
                op.has_explicit_exec_space = has_explicit_exec_space;
                return Ok(op);
            }
            let (mut params, is_c_variadic) = self.parse_param_list_ext(cur, &tp_names)?;
            Self::desugar_abbreviated_auto_params(&mut tparams, &mut params);
            for tp in &tparams {
                if !tp_names.contains(&tp.name().to_string()) {
                    tp_names.push(tp.name().to_string());
                }
            }
            let mut is_noexcept = is_dtor;
            let mut ref_qual = FnRefQual::None;
            let mut noexcept_expr = None;
            self.parse_method_post_quals_ext(
                cur,
                &tp_names,
                &mut false,
                &mut false,
                &mut ref_qual,
                &mut false,
                &mut false,
                &mut false,
                &mut is_noexcept,
                &mut noexcept_expr,
            )?;
            let trail_req = if cur.eat_word("requires") {
                Some(self.parse_constraint_expr(cur, &tp_names)?)
            } else {
                None
            };
            let inits = if !is_dtor {
                self.parse_ctor_init_list(cur, &tp_names)?
            } else {
                Vec::new()
            };
            let (body, _, is_defaulted, is_deleted) =
                self.parse_optional_func_body_ext(cur, &tp_names)?;
            return Ok(CxxFuncAst {
                tu_idx: self.tu_idx,
                ns_path: ns_stack.to_vec(),
                enclosing_class: Some(cls_qname),
                tparams,
                requires_clause: trail_req,
                linkage: AbiLinkage::CxxItanium,
                is_static: false,
                is_constexpr: quals.is_constexpr,
                is_const_method: false,
                ref_qual,
                is_c_variadic,
                is_inline: quals.is_inline_kw || quals.is_constexpr,
                in_class: false,
                is_explicit: quals.is_explicit,
                is_virtual: quals.is_virtual,
                is_pure_virtual: false,
                is_override: false,
                is_final: false,
                is_deleted,
                is_defaulted,
                is_noexcept,
                noexcept_expr,
                exec_space,
                has_explicit_exec_space,
                launch_bounds: quals.launch_bounds,
                name: if is_dtor {
                    format!("~{cls_short}")
                } else {
                    cls_short
                },
                special: if is_dtor {
                    FuncSpecialKind::Destructor
                } else {
                    FuncSpecialKind::Constructor { inits }
                },
                ret_ty: CxxTypeExpr::Builtin(BuiltinType::Void),
                params,
                body,
            });
        }

        let mut ret_ty = self.parse_type_expr(cur, &tp_names)?;
        cur.skip_attributes();
        let mut quals = quals;
        if cur.eat_word("inline") || cur.eat_word("__inline__") {
            quals.is_inline_kw = true;
        }
        let mut launch_bounds = quals.launch_bounds;
        if cur.eat_word("__launch_bounds__") {
            launch_bounds = Some(self.parse_launch_bounds_args(cur, &tp_names)?);
        }
        cur.skip_attributes();

        // Parse optional qualified scope prefix `Class::` / `ns::Class<T>::` before function/operator name!
        let mut scope_segs: Vec<(String, Option<Vec<CxxTemplateArgExpr>>)> = Vec::new();
        let global_root = cur.eat_kind(TokKind::ColonColon);
        loop {
            if cur.is_word("operator") {
                break;
            }
            let seg_ident = self.expect_ident(cur)?;
            let seg_targs = if cur.peek_kind() == Some(TokKind::Lt)
                && self.should_parse_targs_on_declarator(cur)
            {
                Some(self.parse_template_arg_list(cur, &tp_names)?)
            } else {
                None
            };
            if cur.eat_kind(TokKind::ColonColon) {
                scope_segs.push((seg_ident, seg_targs));
            } else {
                let (mut params, is_c_variadic) = self.parse_param_list_ext(cur, &tp_names)?;
                Self::desugar_abbreviated_auto_params(&mut tparams, &mut params);
                for tp in &tparams {
                    if !tp_names.contains(&tp.name().to_string()) {
                        tp_names.push(tp.name().to_string());
                    }
                }
                let mut is_const_method = false;
                let mut is_constexpr = quals.is_constexpr;
                let mut is_override = false;
                let mut is_final = false;
                let mut is_noexcept = false;
                let mut ref_qual = FnRefQual::None;
                let mut noexcept_expr = None;
                self.parse_method_post_quals_ext(
                    cur,
                    &tp_names,
                    &mut is_const_method,
                    &mut false,
                    &mut ref_qual,
                    &mut is_constexpr,
                    &mut is_override,
                    &mut is_final,
                    &mut is_noexcept,
                    &mut noexcept_expr,
                )?;
                if matches!(ret_ty, CxxTypeExpr::Auto) && cur.eat_kind(TokKind::Arrow) {
                    ret_ty = self.parse_type_expr(cur, &tp_names)?;
                    self.parse_method_post_quals_ext(
                        cur,
                        &tp_names,
                        &mut is_const_method,
                        &mut false,
                        &mut ref_qual,
                        &mut is_constexpr,
                        &mut is_override,
                        &mut is_final,
                        &mut is_noexcept,
                        &mut noexcept_expr,
                    )?;
                }
                let trail_req = if cur.eat_word("requires") {
                    Some(self.parse_constraint_expr(cur, &tp_names)?)
                } else {
                    None
                };
                let eff_class = if !scope_segs.is_empty() {
                    Some(CxxQualName {
                        global_root,
                        segments: scope_segs,
                    })
                } else {
                    enclosing
                };
                let (body, is_pure_virtual, is_defaulted, is_deleted) =
                    self.parse_optional_func_body_ext(cur, &tp_names)?;
                return Ok(CxxFuncAst {
                    tu_idx: self.tu_idx,
                    ns_path: ns_stack.to_vec(),
                    enclosing_class: eff_class,
                    tparams,
                    requires_clause: trail_req,
                    linkage,
                    is_static: quals.is_static,
                    is_constexpr,
                    is_const_method,
                    ref_qual,
                    is_c_variadic,
                    is_inline: quals.is_inline_kw || quals.is_constexpr,
                    in_class: false,
                    is_explicit: quals.is_explicit,
                    is_virtual: quals.is_virtual || is_override || is_pure_virtual,
                    is_pure_virtual,
                    is_override,
                    is_final,
                    is_deleted,
                    is_defaulted,
                    is_noexcept,
                    noexcept_expr,
                    exec_space,
                    has_explicit_exec_space,
                    launch_bounds,
                    name: seg_ident,
                    special: FuncSpecialKind::Normal,
                    ret_ty,
                    params,
                    body,
                });
            }
        }

        // Overloaded `operator...` (either free function or out-of-line `Class::operator...`)
        let (raw_name, op_sym) = self.parse_func_or_operator_unqualified_name(cur)?;
        let (mut params, is_c_variadic) = self.parse_param_list_ext(cur, &tp_names)?;
        Self::desugar_abbreviated_auto_params(&mut tparams, &mut params);
        for tp in &tparams {
            if !tp_names.contains(&tp.name().to_string()) {
                tp_names.push(tp.name().to_string());
            }
        }
        let mut is_const_method = false;
        let mut is_constexpr = quals.is_constexpr;
        let mut is_override = false;
        let mut is_final = false;
        let mut is_noexcept = false;
        let mut ref_qual = FnRefQual::None;
        let mut noexcept_expr = None;
        self.parse_method_post_quals_ext(
            cur,
            &tp_names,
            &mut is_const_method,
            &mut false,
            &mut ref_qual,
            &mut is_constexpr,
            &mut is_override,
            &mut is_final,
            &mut is_noexcept,
            &mut noexcept_expr,
        )?;
        if matches!(ret_ty, CxxTypeExpr::Auto) && cur.eat_kind(TokKind::Arrow) {
            ret_ty = self.parse_type_expr(cur, &tp_names)?;
            self.parse_method_post_quals_ext(
                cur,
                &tp_names,
                &mut is_const_method,
                &mut false,
                &mut ref_qual,
                &mut is_constexpr,
                &mut is_override,
                &mut is_final,
                &mut is_noexcept,
                &mut noexcept_expr,
            )?;
        }
        let trail_req = if cur.eat_word("requires") {
            Some(self.parse_constraint_expr(cur, &tp_names)?)
        } else {
            None
        };
        let eff_class = if !scope_segs.is_empty() {
            Some(CxxQualName {
                global_root,
                segments: scope_segs,
            })
        } else {
            enclosing
        };
        let total_arity = if eff_class.is_some() && !quals.is_static {
            params.len() + 1
        } else {
            params.len()
        };
        let special = if let Some(sym) = op_sym {
            FuncSpecialKind::Operator(OperatorKind::from_symbol(&sym, Some(total_arity))
                .ok_or_else(|| format!("unsupported operator `operator{sym}`"))?)
        } else {
            FuncSpecialKind::Normal
        };
        let (body, is_pure_virtual, is_defaulted, is_deleted) =
            self.parse_optional_func_body_ext(cur, &tp_names)?;

        Ok(CxxFuncAst {
            tu_idx: self.tu_idx,
            ns_path: ns_stack.to_vec(),
            enclosing_class: eff_class,
            tparams,
            requires_clause: trail_req,
            linkage,
            is_static: quals.is_static,
            is_constexpr,
            is_const_method,
            ref_qual,
            is_c_variadic,
            is_inline: quals.is_inline_kw || quals.is_constexpr,
            in_class: false,
            is_explicit: quals.is_explicit,
            is_virtual: quals.is_virtual || is_override || is_pure_virtual,
            is_pure_virtual,
            is_override,
            is_final,
            is_deleted,
            is_defaulted,
            is_noexcept,
            noexcept_expr,
            exec_space,
            has_explicit_exec_space,
            launch_bounds,
            name: raw_name,
            special,
            ret_ty,
            params,
            body,
        })
    }

    /// C++20 `[dcl.fct]/18`: desugar abbreviated `auto` / `Concept auto` function parameters into
    /// implicit trailing template type parameters so deduction, constraints, and mangling work uniformly!
    pub(super) fn desugar_abbreviated_auto_params(
        tparams: &mut Vec<CxxTemplateParam>,
        params: &mut [CxxParamDecl],
    ) {
        fn replace_auto(
            ty: &CxxTypeExpr,
            tparams: &mut Vec<CxxTemplateParam>,
            is_pack: bool,
        ) -> Option<CxxTypeExpr> {
            match ty {
                CxxTypeExpr::Auto => {
                    let tp_name = format!("__auto_tp_{}", tparams.len());
                    tparams.push(CxxTemplateParam::Type {
                        name: tp_name.clone(),
                        is_pack,
                        default: None,
                        constraint: None,
                    });
                    Some(CxxTypeExpr::Named(CxxQualName::simple(tp_name)))
                }
                CxxTypeExpr::AutoConstrained(cqn) => {
                    let tp_name = format!("__auto_tp_{}", tparams.len());
                    tparams.push(CxxTemplateParam::Type {
                        name: tp_name.clone(),
                        is_pack,
                        default: None,
                        constraint: Some(cqn.clone()),
                    });
                    Some(CxxTypeExpr::Named(CxxQualName::simple(tp_name)))
                }
                CxxTypeExpr::Const(i) => {
                    replace_auto(i, tparams, is_pack).map(|r| CxxTypeExpr::Const(Box::new(r)))
                }
                CxxTypeExpr::Volatile(i) => {
                    replace_auto(i, tparams, is_pack).map(|r| CxxTypeExpr::Volatile(Box::new(r)))
                }
                CxxTypeExpr::Ptr(i) => {
                    replace_auto(i, tparams, is_pack).map(|r| CxxTypeExpr::Ptr(Box::new(r)))
                }
                CxxTypeExpr::LValueRef(i) => {
                    replace_auto(i, tparams, is_pack).map(|r| CxxTypeExpr::LValueRef(Box::new(r)))
                }
                CxxTypeExpr::RValueRef(i) => {
                    replace_auto(i, tparams, is_pack).map(|r| CxxTypeExpr::RValueRef(Box::new(r)))
                }
                CxxTypeExpr::Attributed {
                    inner,
                    is_packed,
                    align_specs,
                } => replace_auto(inner, tparams, is_pack).map(|r| CxxTypeExpr::Attributed {
                    inner: Box::new(r),
                    is_packed: *is_packed,
                    align_specs: align_specs.clone(),
                }),
                _ => None,
            }
        }

        for p in params.iter_mut() {
            if let Some(new_ty) = replace_auto(&p.ty, tparams, p.is_pack) {
                p.ty = new_ty;
            }
        }
    }

    pub(super) fn combine_requires(a: Option<CxxExpr>, b: Option<CxxExpr>) -> Option<CxxExpr> {
        match (a, b) {
            (Some(x), Some(y)) => Some(CxxExpr::Binary {
                op: BinOp::LogAnd,
                lhs: Box::new(x),
                rhs: Box::new(y),
            }),
            (Some(x), None) => Some(x),
            (None, Some(y)) => Some(y),
            (None, None) => None,
        }
    }

    /// Parse a C++20 `requires` clause (`constraint-logical-or-expression`, `[temp.pre]`),
    /// carefully avoiding consuming `{` of a following function/class body!
    pub(super) fn parse_constraint_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        let mut lhs = self.parse_constraint_and_expr(cur, known_tps)?;
        while cur.eat_kind(TokKind::PipePipe) {
            let rhs = self.parse_constraint_and_expr(cur, known_tps)?;
            lhs = CxxExpr::Binary {
                op: BinOp::LogOr,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_constraint_and_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        let mut lhs = self.parse_constraint_atom(cur, known_tps)?;
        while cur.eat_kind(TokKind::AmpAmp) {
            let rhs = self.parse_constraint_atom(cur, known_tps)?;
            lhs = CxxExpr::Binary {
                op: BinOp::LogAnd,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_constraint_atom(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        cur.skip_attributes();
        if cur.eat_kind(TokKind::Bang) {
            let inner = self.parse_constraint_atom(cur, known_tps)?;
            return Ok(CxxExpr::Unary {
                op: UnaryOp::LogNot,
                expr: Box::new(inner),
            });
        }
        if cur.peek_kind() == Some(TokKind::LParen) {
            return self.parse_primary_expr(cur, known_tps);
        }
        if cur.eat_word("requires") {
            return self.parse_requires_expr(cur, known_tps);
        }
        if cur.eat_word("true") {
            return Ok(CxxExpr::BoolLit(true));
        }
        if cur.eat_word("false") {
            return Ok(CxxExpr::BoolLit(false));
        }
        if cur.is_builtin_call_head()
            && TypeTraitKind::from_builtin_name(cur.peek_text()).is_some()
        {
            return self.parse_primary_expr(cur, known_tps);
        }
        if cur.is_word("noexcept") || cur.is_word("sizeof") || cur.is_word("alignof") {
            return self.parse_primary_expr(cur, known_tps);
        }
        // Qualified name / concept-id `Concept<T>` / `Trait<T>::value` / `Trait<T>()` (do NOT consume `{`!)
        let qn = self.parse_qual_name(cur, known_tps)?;
        let mut atom = CxxExpr::Name(qn);
        while cur.peek_kind() == Some(TokKind::LParen) {
            let args = self.parse_call_args_delimited(cur, TokKind::LParen, known_tps)?;
            atom = CxxExpr::Call {
                callee: Box::new(atom),
                args,
            };
        }
        Ok(atom)
    }

    pub(super) fn should_parse_targs_on_declarator(&self, cur: &TokCursor<'_>) -> bool {
        let mut probe = *cur;
        let mut depth = 0i32;
        while !probe.is_eof() {
            match probe.peek_kind() {
                Some(TokKind::Lt) => {
                    depth += 1;
                    probe.advance();
                }
                Some(TokKind::Gt) => {
                    depth -= 1;
                    probe.advance();
                    if depth == 0 {
                        return matches!(probe.peek_kind(), Some(TokKind::ColonColon | TokKind::LParen));
                    }
                }
                Some(TokKind::Shr) => {
                    if depth >= 2 {
                        depth -= 2;
                        probe.advance();
                        if depth == 0 {
                            return matches!(probe.peek_kind(), Some(TokKind::ColonColon | TokKind::LParen));
                        }
                    } else {
                        return false;
                    }
                }
                Some(TokKind::LParen | TokKind::LBracket) => {
                    probe.pos = probe.dyck.match_idx[probe.pos] as usize + 1;
                }
                _ => probe.advance(),
            }
        }
        false
    }

    pub(super) fn try_detect_out_of_line_special_member(
        &mut self,
        cur: &mut TokCursor<'_>,
        tp_names: &[String],
    ) -> Option<(CxxQualName, bool)> {
        let saved = *cur;
        let global_root = cur.eat_kind(TokKind::ColonColon);
        let mut segs = Vec::new();
        loop {
            if cur.peek_kind() != Some(TokKind::Ident) {
                *cur = saved;
                return None;
            }
            let id = cur.peek_text().to_string();
            cur.advance();
            let targs = if cur.peek_kind() == Some(TokKind::Lt) {
                self.parse_template_arg_list(cur, tp_names).ok()
            } else {
                None
            };
            segs.push((id, targs));
            if !cur.eat_kind(TokKind::ColonColon) {
                *cur = saved;
                return None;
            }
            let cls_name = &segs.last().unwrap().0;
            if cur.is_word("operator") {
                return Some((CxxQualName { global_root, segments: segs }, false));
            }
            if cur.peek_kind() == Some(TokKind::Tilde) {
                cur.advance();
                if cur.is_word(cls_name) {
                    cur.advance();
                    if cur.peek_kind() == Some(TokKind::LParen) {
                        return Some((
                            CxxQualName {
                                global_root,
                                segments: segs,
                            },
                            true,
                        ));
                    }
                }
                *cur = saved;
                return None;
            }
            if cur.is_word(cls_name)
                && cur.pos + 1 < cur.limit
                && cur.tokens.kinds[cur.pos + 1] == TokKind::LParen
            {
                cur.advance();
                return Some((
                    CxxQualName {
                        global_root,
                        segments: segs,
                    },
                    false,
                ));
            }
        }
    }

    pub(super) fn parse_func_or_operator_unqualified_name(
        &self,
        cur: &mut TokCursor<'_>,
    ) -> Result<(String, Option<String>), String> {
        if cur.eat_word("operator") {
            let sym = match cur.peek_kind() {
                Some(TokKind::LParen) => {
                    cur.advance();
                    cur.expect_kind(TokKind::RParen)?;
                    "()".to_string()
                }
                Some(TokKind::LBracket) => {
                    cur.advance();
                    cur.expect_kind(TokKind::RBracket)?;
                    "[]".to_string()
                }
                // C++20 three-way comparison `<=>` (`TokKind::Le` + contiguous `TokKind::Gt`)
                Some(TokKind::Le)
                    if !cur.split_shr
                        && cur.pos + 1 < cur.limit
                        && cur.tokens.kinds[cur.pos + 1] == TokKind::Gt
                        && cur.tokens.offsets[cur.pos + 1]
                            == cur.tokens.offsets[cur.pos]
                                + u32::from(cur.tokens.lengths[cur.pos]) =>
                {
                    cur.pos += 2;
                    "<=>".to_string()
                }
                // Pointer-to-member `->*` (`TokKind::Arrow` + contiguous `TokKind::Star`)
                Some(TokKind::Arrow)
                    if !cur.split_shr
                        && cur.pos + 1 < cur.limit
                        && cur.tokens.kinds[cur.pos + 1] == TokKind::Star
                        && cur.tokens.offsets[cur.pos + 1]
                            == cur.tokens.offsets[cur.pos]
                                + u32::from(cur.tokens.lengths[cur.pos]) =>
                {
                    cur.pos += 2;
                    "->*".to_string()
                }
                // Check split compound-assignment tokens (`<<=`, `>>=`, `%=`, `&=`, `|=`, `^=`) first!
                Some(
                    tk @ (TokKind::Percent
                    | TokKind::Amp
                    | TokKind::Pipe
                    | TokKind::Caret
                    | TokKind::Shl
                    | TokKind::Shr),
                ) if !cur.split_shr
                    && cur.pos + 1 < cur.limit
                    && cur.tokens.kinds[cur.pos + 1] == TokKind::Assign
                    && cur.tokens.offsets[cur.pos + 1]
                        == cur.tokens.offsets[cur.pos] + u32::from(cur.tokens.lengths[cur.pos]) =>
                {
                    let base = match tk {
                        TokKind::Percent => "%=",
                        TokKind::Amp => "&=",
                        TokKind::Pipe => "|=",
                        TokKind::Caret => "^=",
                        TokKind::Shl => "<<=",
                        TokKind::Shr => ">>=",
                        _ => unreachable!(),
                    };
                    cur.pos += 2;
                    base.to_string()
                }
                Some(
                    TokKind::Plus
                    | TokKind::Minus
                    | TokKind::Star
                    | TokKind::Slash
                    | TokKind::Percent
                    | TokKind::Amp
                    | TokKind::Pipe
                    | TokKind::Caret
                    | TokKind::Tilde
                    | TokKind::Bang
                    | TokKind::Assign
                    | TokKind::Lt
                    | TokKind::Gt
                    | TokKind::Le
                    | TokKind::Ge
                    | TokKind::EqEq
                    | TokKind::Ne
                    | TokKind::Shl
                    | TokKind::Shr
                    | TokKind::AmpAmp
                    | TokKind::PipePipe
                    | TokKind::PlusEq
                    | TokKind::MinusEq
                    | TokKind::StarEq
                    | TokKind::SlashEq
                    | TokKind::PlusPlus
                    | TokKind::MinusMinus
                    | TokKind::Arrow
                    | TokKind::Comma,
                ) => {
                    let s = cur.peek_text().to_string();
                    cur.advance();
                    s
                }
                // A literal operator has an identifier suffix, not one of the
                // punctuation operators (`operator ""sv`, `operator "" _km`).
                Some(TokKind::StringLit) if cur.is_word("\"\"") => {
                    cur.advance();
                    let suffix = self.expect_ident(cur)?;
                    return Ok((format!("operator\"\"{suffix}"), None));
                }
                // Allocation / deallocation functions: `operator new`, `operator new[]`,
                // `operator delete`, `operator delete[]`.
                Some(TokKind::Ident) if cur.is_word("new") || cur.is_word("delete") => {
                    let mut s = format!(" {}", cur.peek_text());
                    cur.advance();
                    if cur.peek_kind() == Some(TokKind::LBracket)
                        && cur.pos + 1 < cur.limit
                        && cur.tokens.kinds[cur.pos + 1] == TokKind::RBracket
                    {
                        cur.pos += 2;
                        s.push_str("[]");
                    }
                    s
                }
                other => return Err(format!("unexpected token `{other:?}` after `operator`")),
            };
            Ok((format!("operator{sym}"), Some(sym)))
        } else {
            let n = self.expect_ident(cur)?;
            Ok((n, None))
        }
    }

    pub(super) fn parse_ctor_init_list(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<Vec<MemberInit>, String> {
        if !cur.eat_kind(TokKind::Colon) {
            return Ok(Vec::new());
        }
        let mut inits = Vec::new();
        loop {
            let target = self.parse_qual_name_in_type(cur, known_tps)?;
            let (is_brace, args) = if cur.peek_kind() == Some(TokKind::LParen) {
                (
                    false,
                    self.parse_call_args_delimited(cur, TokKind::LParen, known_tps)?,
                )
            } else if cur.peek_kind() == Some(TokKind::LBrace) {
                (
                    true,
                    self.parse_call_args_delimited(cur, TokKind::LBrace, known_tps)?,
                )
            } else {
                return Err("expected `(` or `{` in constructor initializer".to_string());
            };
            inits.push(MemberInit {
                target,
                is_brace,
                args,
            });
            if !cur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        Ok(inits)
    }

    /// Returns `(body, is_pure_virtual, is_defaulted, is_deleted)`.
    fn parse_optional_func_body_ext(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<(Option<Vec<CxxStmt>>, bool, bool, bool), String> {
        cur.skip_attributes();
        if cur.eat_kind(TokKind::Semi) {
            return Ok((None, false, false, false));
        }
        if cur.eat_kind(TokKind::Assign) {
            if cur.eat_word("default") {
                cur.expect_kind(TokKind::Semi)?;
                return Ok((Some(Vec::new()), false, true, false));
            }
            if cur.eat_word("delete") {
                cur.expect_kind(TokKind::Semi)?;
                return Ok((None, false, false, true));
            }
            if cur.peek_kind() == Some(TokKind::IntLit) && cur.peek_text() == "0" {
                cur.advance();
                cur.expect_kind(TokKind::Semi)?;
                return Ok((None, true, false, false));
            }
            return Err(format!(
                "unexpected `= {}` after function header",
                cur.peek_text()
            ));
        }
        if cur.peek_kind() != Some(TokKind::LBrace) {
            return Err(format!(
                "expected `{{` or `;` after function header, found `{}`",
                cur.peek_text()
            ));
        }
        Ok((Some(self.parse_brace_stmts(cur, known_tps)?), false, false, false))
    }

}


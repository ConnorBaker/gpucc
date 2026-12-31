//! C++17/20 Declaration, Namespace, Template, Class/Inheritance, Enum & Type Parser.

use std::collections::HashSet;

use crate::hir::ExecSpace;
use crate::itanium_mangle::{AbiLinkage, BuiltinType, OperatorKind};
use crate::lexer::TokKind;

use super::ast::*;
use super::cursor::*;
use super::parser_type::{fallback_std_alias_builtin, STD_FIXED_WIDTH_ALIAS_NAMES};

pub(super) struct CxxParser {
    pub(super) tu_idx: usize,
    pub(super) known_class_templates: HashSet<String>,
    pub(super) known_type_names: HashSet<String>,
    pub(super) current_ns: Vec<String>,
    pub(super) local_func_protos: Vec<CxxFuncAst>,
}

#[derive(Clone, Default)]
pub(super) struct DeclQuals {
    pub(super) is_static: bool,
    pub(super) is_extern: bool,
    pub(super) extern_c: bool,
    pub(super) extern_cxx: bool,
    pub(super) is_inline: bool,
    pub(super) is_constexpr: bool,
    pub(super) is_virtual: bool,
    pub(super) is_friend: bool,
    pub(super) is_explicit: bool,
    pub(super) has_host: bool,
    pub(super) has_device: bool,
    pub(super) has_global: bool,
    pub(super) has_constant: bool,
    pub(super) launch_bounds: Option<(CxxExpr, Option<CxxExpr>)>,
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
        let mut known_type_names = HashSet::new();
        for builtin_ty in ["dim3", "va_list", "__builtin_va_list", "max_align_t", "std::max_align_t"] {
            known_type_names.insert(builtin_ty.to_string());
        }
        for &alias in STD_FIXED_WIDTH_ALIAS_NAMES {
            known_type_names.insert(alias.to_string());
            known_type_names.insert(format!("std::{alias}"));
        }
        Self {
            tu_idx,
            known_class_templates: HashSet::new(),
            known_type_names,
            current_ns: Vec::new(),
            local_func_protos: Vec::new(),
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

    pub(super) fn parse_unit(
        &mut self,
        cur: &mut TokCursor<'_>,
        out: &mut CxxParsedUnit,
    ) -> Result<(), String> {
        let mut ns_stack = Vec::new();
        self.parse_namespace_items(cur, &mut ns_stack, AbiLinkage::CxxItanium, out)?;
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
        self.current_ns = ns_stack.clone();
        while !cur.is_eof() {
            self.current_ns = ns_stack.clone();
            cur.skip_attributes();
            if cur.is_eof() {
                break;
            }
            if cur.eat_kind(TokKind::Semi) {
                continue;
            }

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
                let (cond, msg) = self.parse_static_assert_tail(cur)?;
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
                    cur.skip_attributes();
                    if cur.eat_kind(TokKind::Assign) {
                        let target_ty = self.parse_type_expr(cur, &[])?;
                        cur.expect_kind(TokKind::Semi)?;
                        self.register_type_name(ns_stack, &alias_name, false);
                        out.aliases.push(CxxAliasAst {
                            ns_path: ns_stack.to_vec(),
                            tparams: Vec::new(),
                            name: alias_name,
                            target: target_ty,
                        });
                        continue;
                    }
                }
                *cur = saved_using;
                // Using-declaration `using ::int8_t;` / `using std::size_t;`
                let qn = self.parse_qual_name_in_type(cur, &[])?;
                cur.expect_kind(TokKind::Semi)?;
                if let Some((short, None)) = qn.segments.last() {
                    let short_name = short.clone();
                    if self.is_builtin_name(&short_name)
                        || fallback_std_alias_builtin(&short_name).is_some()
                        || self.known_type_names.contains(&short_name)
                    {
                        self.register_type_name(ns_stack, &short_name, false);
                        if !ns_stack.is_empty() {
                            out.aliases.push(CxxAliasAst {
                                ns_path: ns_stack.to_vec(),
                                tparams: Vec::new(),
                                name: short_name,
                                target: CxxTypeExpr::Named(qn),
                            });
                        }
                    }
                }
                continue;
            }

            // 4b. `typedef ...;`
            if cur.eat_word("typedef") {
                self.parse_typedef_into_unit(cur, ns_stack, out)?;
                continue;
            }

            // 4c. `enum [class | struct] [Name] [: Base] { ... };`
            if cur.is_word("enum") && self.looks_like_enum_decl(cur) {
                let en = self.parse_enum_decl(cur, ns_stack, &[])?;
                out.enums.push(en);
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
                let tparams = self.parse_template_param_list(cur)?;
                cur.skip_attributes();
                if self.is_record_keyword(cur) {
                    let cls = self.parse_class_decl(cur, ns_stack, tparams)?;
                    out.classes.push(cls);
                } else if cur.eat_word("using") {
                    let alias_name = self.expect_ident(cur)?;
                    cur.skip_attributes();
                    cur.expect_kind(TokKind::Assign)?;
                    let tnames: Vec<String> =
                        tparams.iter().map(|p| p.name().to_string()).collect();
                    let target_ty = self.parse_type_expr(cur, &tnames)?;
                    cur.expect_kind(TokKind::Semi)?;
                    self.register_type_name(ns_stack, &alias_name, true);
                    out.aliases.push(CxxAliasAst {
                        ns_path: ns_stack.to_vec(),
                        tparams,
                        name: alias_name,
                        target: target_ty,
                    });
                } else {
                    // Check variable template `template<...> inline constexpr bool is_same_v = ...;`
                    let saved_vt = *cur;
                    let tnames: Vec<String> =
                        tparams.iter().map(|p| p.name().to_string()).collect();
                    let vquals = self.parse_decl_quals(cur, &tnames)?;
                    if vquals.is_constexpr && self.looks_like_var_template_decl(cur, &tnames) {
                        self.skip_to_top_level_semi(cur)?;
                        continue;
                    }
                    *cur = saved_vt;
                    let fn_ast = self.parse_func_or_method_decl(
                        cur,
                        ns_stack,
                        None,
                        tparams,
                        ambient_linkage,
                    )?;
                    out.funcs.push(fn_ast);
                }
                continue;
            }

            // 6. Concrete `struct Name { ... };`, `class Name { ... };`, or `union Name { ... };`
            if self.is_record_keyword(cur) && self.looks_like_class_def_or_fwd(cur) {
                let cls = self.parse_class_decl(cur, ns_stack, Vec::new())?;
                out.classes.push(cls);
                continue;
            }

            // 7. CUDA `__constant__` variable, global/namespace `constexpr` constant, OR function/out-of-line method!
            let saved = *cur;
            let quals = self.parse_decl_quals(cur, &[])?;
            if quals.has_constant {
                let cvar = self.parse_constant_var_decl(cur, ns_stack, &quals)?;
                out.constant_vars.push(cvar);
                continue;
            }
            if quals.is_constexpr && self.looks_like_var_const_decl(cur) {
                let ty = self.parse_type_expr(cur, &[])?;
                let cname = self.expect_ident(cur)?;
                cur.expect_kind(TokKind::Assign)?;
                let init = self.parse_expr(cur, &[])?;
                cur.expect_kind(TokKind::Semi)?;
                out.global_consts
                    .push((ns_stack.clone(), cname, ty, init));
                continue;
            }
            // Also support `static const int kVal = expr;` at namespace/global scope!
            if quals.is_static && self.looks_like_static_const_integral_decl(cur) {
                let ty = self.parse_type_expr(cur, &[])?;
                let cname = self.expect_ident(cur)?;
                cur.expect_kind(TokKind::Assign)?;
                let init = self.parse_expr(cur, &[])?;
                cur.expect_kind(TokKind::Semi)?;
                out.global_consts
                    .push((ns_stack.clone(), cname, ty, init));
                continue;
            }
            // Skip `extern` non-function variable declarations from C/system headers (`extern int errno;`)
            if quals.is_extern && !quals.extern_c && !quals.extern_cxx && self.looks_like_non_func_var_decl(cur) {
                self.skip_to_top_level_semi(cur)?;
                continue;
            }
            *cur = saved;
            let fn_ast =
                self.parse_func_or_method_decl(cur, ns_stack, None, Vec::new(), ambient_linkage)?;
            out.funcs.push(fn_ast);
        }
        Ok(())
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

    fn looks_like_enum_decl(&self, cur: &TokCursor<'_>) -> bool {
        let mut probe = *cur;
        probe.advance(); // `enum`
        let _ = probe.eat_kind(TokKind::KwClass) || probe.eat_kind(TokKind::KwStruct);
        probe.skip_attributes();
        if probe.peek_kind() == Some(TokKind::Ident) {
            probe.advance();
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
        if !cur.eat_word("enum") {
            return Err("expected `enum`".to_string());
        }
        let is_scoped = cur.eat_kind(TokKind::KwClass) || cur.eat_kind(TokKind::KwStruct);
        cur.skip_attributes();
        let name = if cur.peek_kind() == Some(TokKind::Ident) {
            self.expect_ident(cur)?
        } else {
            format!("__anon_enum_{}", cur.pos)
        };
        let underlying_ty = if cur.eat_kind(TokKind::Colon) {
            Some(self.parse_type_expr(cur, known_tps)?)
        } else {
            None
        };
        self.register_type_name(ns_stack, &name, false);

        if cur.eat_kind(TokKind::Semi) {
            return Ok(CxxEnumAst {
                ns_path: ns_stack.to_vec(),
                name,
                is_scoped,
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
        let _ = cur.eat_kind(TokKind::Semi);
        Ok(CxxEnumAst {
            ns_path: ns_stack.to_vec(),
            name,
            is_scoped,
            underlying_ty,
            enumerators,
        })
    }

    fn parse_typedef_into_unit(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        out: &mut CxxParsedUnit,
    ) -> Result<(), String> {
        cur.skip_attributes();
        // Handle `typedef struct [Tag] { ... } Alias;` / `typedef union [Tag] { ... } Alias;` / `typedef enum [Tag] { ... } Alias;`
        let base_ty = if self.is_record_keyword(cur) && self.looks_like_inline_typedef_record(cur) {
            let cls = self.parse_inline_typedef_record(cur, ns_stack)?;
            let rname = cls.name.clone();
            out.classes.push(cls);
            CxxTypeExpr::Named(CxxQualName::simple(rname))
        } else if cur.is_word("enum") && self.looks_like_enum_decl(cur) {
            let en = self.parse_enum_decl_no_semi(cur, ns_stack)?;
            let ename = en.name.clone();
            out.enums.push(en);
            CxxTypeExpr::Named(CxxQualName::simple(ename))
        } else {
            self.parse_type_expr(cur, &[])?
        };

        // Function-pointer typedef `typedef Ret (*Name)(Params...);` -> alias to `void*` placeholder
        if cur.peek_kind() == Some(TokKind::LParen) {
            let lp = cur.pos;
            let rp = cur.dyck.match_idx[lp] as usize;
            let mut pcur = cur.sub_cursor(lp + 1, rp);
            let _ = pcur.eat_kind(TokKind::Star);
            pcur.skip_attributes();
            if pcur.peek_kind() == Some(TokKind::Ident) {
                let alias_name = self.expect_ident(&mut pcur)?;
                self.register_type_name(ns_stack, &alias_name, false);
                out.aliases.push(CxxAliasAst {
                    ns_path: ns_stack.to_vec(),
                    tparams: Vec::new(),
                    name: alias_name,
                    target: CxxTypeExpr::Ptr(Box::new(CxxTypeExpr::Builtin(BuiltinType::Void))),
                });
            }
            self.skip_to_top_level_semi(cur)?;
            return Ok(());
        }

        let clean_base = strip_ptr_ref_for_multi(&base_ty);
        let mut first = true;
        loop {
            let mut item_ty = if first {
                first = false;
                base_ty.clone()
            } else {
                let mut t = clean_base.clone();
                while cur.eat_kind(TokKind::Star) {
                    t = CxxTypeExpr::Ptr(Box::new(t));
                    while cur.eat_kind(TokKind::KwConst) {
                        t = CxxTypeExpr::Const(Box::new(t));
                    }
                }
                t
            };
            cur.skip_attributes();
            let alias_name = self.expect_ident(cur)?;
            while cur.peek_kind() == Some(TokKind::LBracket) {
                let lbr = cur.pos;
                let rbr = cur.dyck.match_idx[lbr] as usize;
                let len_e = if lbr + 1 < rbr {
                    let mut lcur = cur.sub_cursor(lbr + 1, rbr);
                    Some(Box::new(self.parse_expr(&mut lcur, &[])?))
                } else {
                    None
                };
                cur.pos = rbr + 1;
                item_ty = CxxTypeExpr::Array(Box::new(item_ty), len_e);
            }
            cur.skip_attributes();
            let is_trivial_self_cycle = matches!(
                &item_ty,
                CxxTypeExpr::Named(qn)
                    if (!qn.global_root || ns_stack.is_empty())
                        && qn.as_single_ident() == Some(alias_name.as_str())
            );
            self.register_type_name(ns_stack, &alias_name, false);
            if !is_trivial_self_cycle {
                out.aliases.push(CxxAliasAst {
                    ns_path: ns_stack.to_vec(),
                    tparams: Vec::new(),
                    name: alias_name,
                    target: item_ty,
                });
            }
            if !cur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        cur.expect_kind(TokKind::Semi)?;
        Ok(())
    }

    fn looks_like_inline_typedef_record(&self, cur: &TokCursor<'_>) -> bool {
        let mut p = *cur;
        p.advance(); // struct/class/union
        p.skip_attributes();
        if p.peek_kind() == Some(TokKind::Ident) {
            p.advance();
        }
        p.peek_kind() == Some(TokKind::LBrace)
    }

    fn parse_inline_typedef_record(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
    ) -> Result<CxxClassAst, String> {
        let is_union = cur.is_word("union");
        cur.advance();
        cur.skip_attributes();
        let name = if cur.peek_kind() == Some(TokKind::Ident) {
            self.expect_ident(cur)?
        } else {
            format!("__anon_rec_{}", cur.pos)
        };
        self.register_type_name(ns_stack, &name, false);
        let lbrace = cur.pos;
        let rbrace = cur.dyck.match_idx[lbrace] as usize;
        let mut body_cur = cur.sub_cursor(lbrace + 1, rbrace);
        let mut fields = Vec::new();
        while !body_cur.is_eof() {
            body_cur.skip_attributes();
            if body_cur.is_eof() || body_cur.eat_kind(TokKind::Semi) {
                continue;
            }
            let fty_base = self.parse_type_expr(&mut body_cur, &[])?;
            let fname = self.expect_ident(&mut body_cur)?;
            let mut fty = fty_base;
            while body_cur.peek_kind() == Some(TokKind::LBracket) {
                let lb = body_cur.pos;
                let rb = body_cur.dyck.match_idx[lb] as usize;
                let len_e = if lb + 1 < rb {
                    let mut lc = body_cur.sub_cursor(lb + 1, rb);
                    Some(Box::new(self.parse_expr(&mut lc, &[])?))
                } else {
                    None
                };
                body_cur.pos = rb + 1;
                fty = CxxTypeExpr::Array(Box::new(fty), len_e);
            }
            body_cur.skip_attributes();
            body_cur.expect_kind(TokKind::Semi)?;
            fields.push(CxxFieldAst {
                name: fname,
                ty: fty,
                default_init: None,
            });
        }
        cur.pos = rbrace + 1;
        Ok(CxxClassAst {
            ns_path: ns_stack.to_vec(),
            name,
            is_union,
            is_final: false,
            bases: Vec::new(),
            tparams: Vec::new(),
            spec_pattern: None,
            fields,
            static_consts: Vec::new(),
            type_aliases: Vec::new(),
            alias_templates: Vec::new(),
            enums: Vec::new(),
            static_asserts: Vec::new(),
            methods: Vec::new(),
            has_body: true,
        })
    }

    fn parse_enum_decl_no_semi(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
    ) -> Result<CxxEnumAst, String> {
        cur.advance(); // enum
        let is_scoped = cur.eat_kind(TokKind::KwClass) || cur.eat_kind(TokKind::KwStruct);
        cur.skip_attributes();
        let name = if cur.peek_kind() == Some(TokKind::Ident) {
            self.expect_ident(cur)?
        } else {
            format!("__anon_enum_{}", cur.pos)
        };
        self.register_type_name(ns_stack, &name, false);
        let lbrace = cur.pos;
        let rbrace = cur.dyck.match_idx[lbrace] as usize;
        let mut ecur = cur.sub_cursor(lbrace + 1, rbrace);
        let mut enumerators = Vec::new();
        while !ecur.is_eof() {
            let ename = self.expect_ident(&mut ecur)?;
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
        Ok(CxxEnumAst {
            ns_path: ns_stack.to_vec(),
            name,
            is_scoped,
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
        let elem_ty = self.parse_type_expr(cur, &[])?;
        let name = self.expect_ident(cur)?;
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
            init,
        })
    }

    pub(super) fn looks_like_class_def_or_fwd(&self, cur: &TokCursor<'_>) -> bool {
        let mut probe = *cur;
        probe.advance(); // struct/class/union
        probe.skip_attributes();
        if probe.peek_kind() != Some(TokKind::Ident) {
            return false;
        }
        probe.advance();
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
        let _ = probe.eat_word("final");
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
        if self.parse_qual_name(&mut probe, known_tps).is_err() {
            return false;
        }
        matches!(
            probe.peek_kind(),
            Some(TokKind::Assign | TokKind::Semi | TokKind::LBrace)
        )
    }

    pub(super) fn looks_like_var_const_decl(&mut self, cur: &TokCursor<'_>) -> bool {
        let mut probe = *cur;
        if self.parse_type_expr(&mut probe, &[]).is_err() {
            return false;
        }
        if probe.peek_kind() != Some(TokKind::Ident) {
            return false;
        }
        probe.advance();
        probe.peek_kind() == Some(TokKind::Assign)
    }

    fn looks_like_static_const_integral_decl(&mut self, cur: &TokCursor<'_>) -> bool {
        if cur.peek_kind() != Some(TokKind::KwConst) {
            return false;
        }
        self.looks_like_var_const_decl(cur)
    }

    fn looks_like_non_func_var_decl(&mut self, cur: &TokCursor<'_>) -> bool {
        let mut probe = *cur;
        if self.parse_type_expr(&mut probe, &[]).is_err() {
            return false;
        }
        if probe.peek_kind() != Some(TokKind::Ident) {
            return false;
        }
        probe.advance();
        matches!(
            probe.peek_kind(),
            Some(TokKind::Semi | TokKind::LBracket | TokKind::Assign | TokKind::Comma)
        )
    }

    pub(super) fn parse_decl_quals(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<DeclQuals, String> {
        let mut q = DeclQuals::default();
        loop {
            cur.skip_attributes();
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
                || cur.eat_word("__noinline__")
            {
                q.is_inline = true;
            } else if cur.eat_word("constexpr") {
                q.is_constexpr = true;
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
                "expected identifier, found `{}` ({:?})",
                cur.peek_text(),
                cur.peek_kind()
            ))
        }
    }

    pub(super) fn parse_static_assert_tail(
        &mut self,
        cur: &mut TokCursor<'_>,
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
        let cond = self.parse_expr(&mut cond_cur, &[])?;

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
            // Template-template parameter `template<...> class C` -> parse as type param `C`
            if cur.eat_kind(TokKind::KwTemplate) && cur.peek_kind() == Some(TokKind::Lt) {
                let _ = self.parse_template_param_list(cur)?;
            }
            if matches!(cur.peek_kind(), Some(TokKind::KwTypename | TokKind::KwClass)) {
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
        let is_union = cur.is_word("union");
        if !self.is_record_keyword(cur) {
            return Err("expected `struct`, `class`, or `union`".to_string());
        }
        cur.advance();
        cur.skip_attributes();
        let name = self.expect_ident(cur)?;
        cur.skip_attributes();
        let tp_names: Vec<String> = tparams.iter().map(|p| p.name().to_string()).collect();

        // Check for explicit or partial specialization `< PatternArgs... >`!
        let spec_pattern = if cur.peek_kind() == Some(TokKind::Lt) {
            Some(self.parse_template_arg_list(cur, &tp_names)?)
        } else {
            None
        };
        cur.skip_attributes();
        let is_final = cur.eat_word("final");

        let is_tmpl = !tparams.is_empty() || spec_pattern.is_some();
        self.register_type_name(ns_stack, &name, is_tmpl);

        if cur.eat_kind(TokKind::Semi) {
            return Ok(CxxClassAst {
                ns_path: ns_stack.to_vec(),
                name,
                is_union,
                is_final,
                bases: Vec::new(),
                tparams,
                spec_pattern,
                fields: Vec::new(),
                static_consts: Vec::new(),
                type_aliases: Vec::new(),
                alias_templates: Vec::new(),
                enums: Vec::new(),
                static_asserts: Vec::new(),
                methods: Vec::new(),
                has_body: false,
            });
        }

        // Parse optional inheritance base-specifier-list `: [public|protected|private] Base1 [, ...]`!
        let mut bases = Vec::new();
        if cur.eat_kind(TokKind::Colon) {
            loop {
                cur.skip_attributes();
                while cur.eat_word("public")
                    || cur.eat_word("protected")
                    || cur.eat_word("private")
                    || cur.eat_word("virtual")
                {}
                let base_ty = self.parse_type_expr(cur, &tp_names)?;
                let _ = cur.eat_ellipsis();
                bases.push(base_ty);
                if !cur.eat_kind(TokKind::Comma) {
                    break;
                }
            }
        }

        cur.skip_attributes();
        if cur.peek_kind() != Some(TokKind::LBrace) {
            return Err(format!("expected `{{` or `;` in struct/class `{name}`"));
        }
        let lbrace = cur.pos;
        let rbrace = cur.dyck.match_idx[lbrace] as usize;
        let mut body_cur = cur.sub_cursor(lbrace + 1, rbrace);

        let mut fields = Vec::new();
        let mut static_consts = Vec::new();
        let mut type_aliases = Vec::new();
        let mut alias_templates = Vec::new();
        let mut enums = Vec::new();
        let mut static_asserts = Vec::new();
        let mut methods = Vec::new();
        let mut local_tp_names = tp_names.clone();
        local_tp_names.push(name.clone());

        let class_qname = CxxQualName::simple(name.clone());

        while !body_cur.is_eof() {
            body_cur.skip_attributes();
            if body_cur.is_eof() {
                break;
            }
            if body_cur.eat_kind(TokKind::Semi) {
                continue;
            }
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
                let (cond, msg) = self.parse_static_assert_tail(&mut body_cur)?;
                static_asserts.push((cond, msg));
                continue;
            }

            // `using Alias = Type;` or `using Base::foo;` inside class body
            if body_cur.eat_word("using") {
                let _ = body_cur.eat_kind(TokKind::KwTypename);
                let saved_u = body_cur;
                if body_cur.peek_kind() == Some(TokKind::Ident) {
                    let alias_name = self.expect_ident(&mut body_cur)?;
                    body_cur.skip_attributes();
                    if body_cur.eat_kind(TokKind::Assign) {
                        let target_ty = self.parse_type_expr(&mut body_cur, &local_tp_names)?;
                        body_cur.expect_kind(TokKind::Semi)?;
                        local_tp_names.push(alias_name.clone());
                        type_aliases.push((alias_name, target_ty));
                        continue;
                    }
                }
                body_cur = saved_u;
                self.skip_to_top_level_semi(&mut body_cur)?;
                continue;
            }

            // `typedef Type Alias;` inside class body
            if body_cur.eat_word("typedef") {
                let target_ty = self.parse_type_expr(&mut body_cur, &local_tp_names)?;
                body_cur.skip_attributes();
                let alias_name = self.expect_ident(&mut body_cur)?;
                body_cur.skip_attributes();
                body_cur.expect_kind(TokKind::Semi)?;
                local_tp_names.push(alias_name.clone());
                type_aliases.push((alias_name, target_ty));
                continue;
            }

            // `enum [class] Name { ... };` inside class body
            if body_cur.is_word("enum") && self.looks_like_enum_decl(&body_cur) {
                let en = self.parse_enum_decl(&mut body_cur, ns_stack, &local_tp_names)?;
                local_tp_names.push(en.name.clone());
                enums.push(en);
                continue;
            }

            // Member `template<...>` (member alias template, nested class template, or member function template)
            if body_cur.eat_kind(TokKind::KwTemplate) {
                let m_tps = self.parse_template_param_list(&mut body_cur)?;
                body_cur.skip_attributes();
                let mut combined_tps = local_tp_names.clone();
                for tp in &m_tps {
                    if !combined_tps.contains(&tp.name().to_string()) {
                        combined_tps.push(tp.name().to_string());
                    }
                }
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
                    // Skip nested member class template declaration
                    let _ = self.parse_class_decl(&mut body_cur, ns_stack, m_tps)?;
                    continue;
                }
                let m = self.parse_class_member_func(
                    &mut body_cur,
                    ns_stack,
                    &name,
                    &class_qname,
                    m_tps,
                    &combined_tps,
                )?;
                methods.push(m);
                continue;
            }

            let saved_member = body_cur;
            let mquals = self.parse_decl_quals(&mut body_cur, &local_tp_names)?;

            // `friend ...;` inside class body
            if mquals.is_friend {
                self.skip_friend_decl(&mut body_cur)?;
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
            if mquals.is_static
                && (mquals.is_constexpr || body_cur.peek_kind() == Some(TokKind::KwConst))
                && !self.looks_like_member_method(&body_cur, &local_tp_names)
            {
                let fty = self.parse_type_expr(&mut body_cur, &local_tp_names)?;
                let fname = self.expect_ident(&mut body_cur)?;
                if body_cur.eat_kind(TokKind::Assign) {
                    let init = self.parse_expr(&mut body_cur, &local_tp_names)?;
                    body_cur.expect_kind(TokKind::Semi)?;
                    static_consts.push(CxxStaticConstAst {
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
                let _ = self.parse_decl_quals(&mut body_cur, &local_tp_names)?;
                let fty_base = self.parse_type_expr(&mut body_cur, &local_tp_names)?;
                let base_no_ptr = strip_ptr_ref_for_multi(&fty_base);
                let mut first_field = true;
                loop {
                    let mut fty = if first_field {
                        first_field = false;
                        fty_base.clone()
                    } else {
                        let mut t = base_no_ptr.clone();
                        while body_cur.eat_kind(TokKind::Star) {
                            t = CxxTypeExpr::Ptr(Box::new(t));
                        }
                        t
                    };
                    body_cur.skip_attributes();
                    let fname = self.expect_ident(&mut body_cur)?;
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
                        fty = CxxTypeExpr::Array(Box::new(fty), len_e);
                    }
                    body_cur.skip_attributes();
                    let default_init = if body_cur.eat_kind(TokKind::Assign) {
                        Some(self.parse_expr_prec(&mut body_cur, &local_tp_names, 2, false)?)
                    } else if body_cur.peek_kind() == Some(TokKind::LBrace) {
                        Some(self.parse_init_list_expr(&mut body_cur, &local_tp_names)?)
                    } else {
                        None
                    };
                    fields.push(CxxFieldAst {
                        name: fname,
                        ty: fty,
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
        let _ = cur.eat_kind(TokKind::Semi);

        Ok(CxxClassAst {
            ns_path: ns_stack.to_vec(),
            name,
            is_union,
            is_final,
            bases,
            tparams,
            spec_pattern,
            fields,
            static_consts,
            type_aliases,
            alias_templates,
            enums,
            static_asserts,
            methods,
            has_body: true,
        })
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
        tparams: Vec<CxxTemplateParam>,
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
            let params = self.parse_param_list(cur, known_tps)?;
            let mut is_override = false;
            let mut is_final = false;
            let mut is_noexcept = true; // C++11+ destructors are implicitly noexcept!
            self.parse_method_post_quals(
                cur,
                &mut false,
                &mut false,
                &mut is_override,
                &mut is_final,
                &mut is_noexcept,
            );
            let (body, is_pure_virtual, is_defaulted, is_deleted) =
                self.parse_optional_func_body_ext(cur, known_tps)?;
            return Ok(CxxFuncAst {
                tu_idx: self.tu_idx,
                ns_path: ns_stack.to_vec(),
                enclosing_class: Some(class_qname.clone()),
                tparams,
                linkage: AbiLinkage::CxxItanium,
                is_static: false,
                is_constexpr: quals.is_constexpr,
                is_const_method: false,
                is_virtual: quals.is_virtual || is_override || is_pure_virtual,
                is_pure_virtual,
                is_override,
                is_final,
                is_deleted,
                is_defaulted,
                is_noexcept,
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
            let params = self.parse_param_list(cur, known_tps)?;
            let mut is_constexpr = quals.is_constexpr;
            let mut is_noexcept = false;
            self.parse_method_post_quals(
                cur,
                &mut false,
                &mut is_constexpr,
                &mut false,
                &mut false,
                &mut is_noexcept,
            );
            let inits = self.parse_ctor_init_list(cur, known_tps)?;
            let (body, _, is_defaulted, is_deleted) =
                self.parse_optional_func_body_ext(cur, known_tps)?;
            return Ok(CxxFuncAst {
                tu_idx: self.tu_idx,
                ns_path: ns_stack.to_vec(),
                enclosing_class: Some(class_qname.clone()),
                tparams,
                linkage: AbiLinkage::CxxItanium,
                is_static: false,
                is_constexpr,
                is_const_method: false,
                is_virtual: false,
                is_pure_virtual: false,
                is_override: false,
                is_final: false,
                is_deleted,
                is_defaulted,
                is_noexcept,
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

        // Regular method or overloaded member `operator...`
        let mut ret_ty = self.parse_type_expr(cur, known_tps)?;
        cur.skip_attributes();
        let (raw_name, op_sym) = self.parse_func_or_operator_unqualified_name(cur)?;
        let params = self.parse_param_list(cur, known_tps)?;
        let mut is_const_method = false;
        let mut is_constexpr = quals.is_constexpr;
        let mut is_override = false;
        let mut is_final = false;
        let mut is_noexcept = false;
        self.parse_method_post_quals(
            cur,
            &mut is_const_method,
            &mut is_constexpr,
            &mut is_override,
            &mut is_final,
            &mut is_noexcept,
        );
        if matches!(ret_ty, CxxTypeExpr::Auto) && cur.eat_kind(TokKind::Arrow) {
            ret_ty = self.parse_type_expr(cur, known_tps)?;
            self.parse_method_post_quals(
                cur,
                &mut is_const_method,
                &mut is_constexpr,
                &mut is_override,
                &mut is_final,
                &mut is_noexcept,
            );
        }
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
            self.parse_optional_func_body_ext(cur, known_tps)?;

        Ok(CxxFuncAst {
            tu_idx: self.tu_idx,
            ns_path: ns_stack.to_vec(),
            enclosing_class: Some(class_qname.clone()),
            tparams,
            linkage: AbiLinkage::CxxItanium,
            is_static: quals.is_static,
            is_constexpr,
            is_const_method,
            is_virtual: quals.is_virtual || is_override || is_pure_virtual,
            is_pure_virtual,
            is_override,
            is_final,
            is_deleted,
            is_defaulted,
            is_noexcept,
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

    fn parse_method_post_quals(
        &self,
        cur: &mut TokCursor<'_>,
        is_const: &mut bool,
        is_constexpr: &mut bool,
        is_override: &mut bool,
        is_final: &mut bool,
        is_noexcept: &mut bool,
    ) {
        loop {
            cur.skip_attributes();
            if cur.eat_kind(TokKind::KwConst) {
                *is_const = true;
            } else if cur.eat_word("volatile") {
                // ignore method volatile qualifier
            } else if cur.eat_kind(TokKind::Amp) || cur.eat_kind(TokKind::AmpAmp) {
                // method ref-qualifier `&` / `&&`
            } else if cur.eat_word("constexpr") {
                *is_constexpr = true;
            } else if cur.eat_word("override") {
                *is_override = true;
            } else if cur.eat_word("final") {
                *is_final = true;
            } else if cur.eat_word("noexcept") {
                if cur.peek_kind() == Some(TokKind::LParen) {
                    let close = cur.dyck.match_idx[cur.pos] as usize;
                    let inner = cur.sub_cursor(cur.pos + 1, close);
                    *is_noexcept = !inner.is_word("false");
                    cur.pos = close + 1;
                } else {
                    *is_noexcept = true;
                }
            } else {
                break;
            }
        }
    }

    pub(super) fn parse_func_or_method_decl(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        enclosing: Option<CxxQualName>,
        tparams: Vec<CxxTemplateParam>,
        ambient_linkage: AbiLinkage,
    ) -> Result<CxxFuncAst, String> {
        let tp_names: Vec<String> = tparams.iter().map(|p| p.name().to_string()).collect();
        let quals = self.parse_decl_quals(cur, &tp_names)?;
        let (exec_space, has_explicit_exec_space) = quals.exec_space();
        let linkage = if quals.extern_c {
            AbiLinkage::ExternC
        } else if quals.extern_cxx {
            AbiLinkage::CxxItanium
        } else {
            ambient_linkage
        };

        // Check for out-of-line constructor `ns::Class::Class(...)` or destructor `ns::Class::~Class()`!
        if let Some((cls_qname, is_dtor)) = self.try_detect_out_of_line_ctor_dtor(cur, &tp_names) {
            let cls_short = cls_qname.segments.last().unwrap().0.clone();
            let params = self.parse_param_list(cur, &tp_names)?;
            let mut is_noexcept = is_dtor;
            self.parse_method_post_quals(
                cur,
                &mut false,
                &mut false,
                &mut false,
                &mut false,
                &mut is_noexcept,
            );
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
                linkage: AbiLinkage::CxxItanium,
                is_static: false,
                is_constexpr: quals.is_constexpr,
                is_const_method: false,
                is_virtual: quals.is_virtual,
                is_pure_virtual: false,
                is_override: false,
                is_final: false,
                is_deleted,
                is_defaulted,
                is_noexcept,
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
                let params = self.parse_param_list(cur, &tp_names)?;
                let mut is_const_method = false;
                let mut is_constexpr = quals.is_constexpr;
                let mut is_override = false;
                let mut is_final = false;
                let mut is_noexcept = false;
                self.parse_method_post_quals(
                    cur,
                    &mut is_const_method,
                    &mut is_constexpr,
                    &mut is_override,
                    &mut is_final,
                    &mut is_noexcept,
                );
                if matches!(ret_ty, CxxTypeExpr::Auto) && cur.eat_kind(TokKind::Arrow) {
                    ret_ty = self.parse_type_expr(cur, &tp_names)?;
                    self.parse_method_post_quals(
                        cur,
                        &mut is_const_method,
                        &mut is_constexpr,
                        &mut is_override,
                        &mut is_final,
                        &mut is_noexcept,
                    );
                }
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
                    linkage,
                    is_static: quals.is_static,
                    is_constexpr,
                    is_const_method,
                    is_virtual: quals.is_virtual || is_override || is_pure_virtual,
                    is_pure_virtual,
                    is_override,
                    is_final,
                    is_deleted,
                    is_defaulted,
                    is_noexcept,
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
        let params = self.parse_param_list(cur, &tp_names)?;
        let mut is_const_method = false;
        let mut is_constexpr = quals.is_constexpr;
        let mut is_override = false;
        let mut is_final = false;
        let mut is_noexcept = false;
        self.parse_method_post_quals(
            cur,
            &mut is_const_method,
            &mut is_constexpr,
            &mut is_override,
            &mut is_final,
            &mut is_noexcept,
        );
        if matches!(ret_ty, CxxTypeExpr::Auto) && cur.eat_kind(TokKind::Arrow) {
            ret_ty = self.parse_type_expr(cur, &tp_names)?;
        }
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
        let sym = op_sym.unwrap();
        let opk = OperatorKind::from_symbol(&sym, Some(total_arity))
            .ok_or_else(|| format!("unsupported operator `operator{sym}`"))?;
        let (body, is_pure_virtual, is_defaulted, is_deleted) =
            self.parse_optional_func_body_ext(cur, &tp_names)?;

        Ok(CxxFuncAst {
            tu_idx: self.tu_idx,
            ns_path: ns_stack.to_vec(),
            enclosing_class: eff_class,
            tparams,
            linkage,
            is_static: quals.is_static,
            is_constexpr,
            is_const_method,
            is_virtual: quals.is_virtual || is_override || is_pure_virtual,
            is_pure_virtual,
            is_override,
            is_final,
            is_deleted,
            is_defaulted,
            is_noexcept,
            exec_space,
            has_explicit_exec_space,
            launch_bounds,
            name: raw_name,
            special: FuncSpecialKind::Operator(opk),
            ret_ty,
            params,
            body,
        })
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
                        return probe.peek_kind() == Some(TokKind::ColonColon);
                    }
                }
                Some(TokKind::Shr) => {
                    if depth >= 2 {
                        depth -= 2;
                        probe.advance();
                        if depth == 0 {
                            return probe.peek_kind() == Some(TokKind::ColonColon);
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

    pub(super) fn try_detect_out_of_line_ctor_dtor(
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


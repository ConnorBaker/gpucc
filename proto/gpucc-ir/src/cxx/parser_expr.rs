//! C++17/20 & Single-Source CUDA Statement & Pratt Expression Parser
//! (`<<<...>>>`, `__shared__`, `asm`, Type Traits, `__integer_pack`, Folds & Lambdas).

use crate::expr_ansv::parse_int_literal;
use crate::hir::ExecSpace;
use crate::itanium_mangle::BuiltinType;
use crate::lexer::TokKind;

use super::ast::*;
use super::cursor::*;
use super::parser_decl::CxxParser;

impl CxxParser {
    pub(super) fn parse_brace_stmts(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<Vec<CxxStmt>, String> {
        if cur.peek_kind() != Some(TokKind::LBrace) {
            return Err("expected `{`".to_string());
        }
        let lbrace = cur.pos;
        let rbrace = cur.dyck.match_idx[lbrace] as usize;
        let mut bcur = cur.sub_cursor(lbrace + 1, rbrace);
        let mut local_tps = known_tps.to_vec();
        let mut stmts = Vec::new();
        while !bcur.is_eof() {
            bcur.skip_attributes();
            if bcur.is_eof() {
                break;
            }
            if bcur.eat_kind(TokKind::Semi) {
                continue;
            }
            let s = self.parse_stmt(&mut bcur, &mut local_tps)?;
            stmts.push(s);
        }
        cur.pos = rbrace + 1;
        Ok(stmts)
    }

    pub(super) fn parse_stmt(
        &mut self,
        cur: &mut TokCursor<'_>,
        local_tps: &mut Vec<String>,
    ) -> Result<CxxStmt, String> {
        cur.skip_attributes();
        if cur.peek_kind() == Some(TokKind::LBrace) {
            let inner_tps = local_tps.clone();
            return Ok(CxxStmt::Block(self.parse_brace_stmts(cur, &inner_tps)?));
        }

        if cur.eat_word("static_assert") {
            let (cond, message) = self.parse_static_assert_tail(cur)?;
            return Ok(CxxStmt::StaticAssert { cond, message });
        }

        if cur.eat_word("using") {
            let name = self.expect_ident(cur)?;
            cur.skip_attributes();
            cur.expect_kind(TokKind::Assign)?;
            let target = self.parse_type_expr(cur, local_tps)?;
            cur.expect_kind(TokKind::Semi)?;
            local_tps.push(name.clone());
            return Ok(CxxStmt::UsingAlias { name, target });
        }

        if cur.eat_word("typedef") {
            let target = self.parse_type_expr(cur, local_tps)?;
            cur.skip_attributes();
            let name = self.expect_ident(cur)?;
            cur.skip_attributes();
            cur.expect_kind(TokKind::Semi)?;
            local_tps.push(name.clone());
            return Ok(CxxStmt::UsingAlias { name, target });
        }

        // Inline PTX `asm` / `__asm__` / `__asm` `[volatile | __volatile__]` `("..." [: ...]);`
        if cur.is_word("asm") || cur.is_word("__asm__") || cur.is_word("__asm") {
            return self.parse_inline_asm_stmt(cur, local_tps);
        }

        if (cur.is_word("break") || cur.is_word("continue"))
            && cur.pos + 1 < cur.limit
            && cur.tokens.kinds[cur.pos + 1] == TokKind::Semi
        {
            let is_break = cur.is_word("break");
            cur.advance();
            cur.expect_kind(TokKind::Semi)?;
            return Ok(if is_break {
                CxxStmt::Break
            } else {
                CxxStmt::Continue
            });
        }

        if cur.eat_kind(TokKind::KwReturn) {
            if cur.eat_kind(TokKind::Semi) {
                return Ok(CxxStmt::Return(None));
            }
            let e = if cur.peek_kind() == Some(TokKind::LBrace) {
                self.parse_init_list_expr(cur, local_tps)?
            } else {
                self.parse_expr(cur, local_tps)?
            };
            cur.expect_kind(TokKind::Semi)?;
            return Ok(CxxStmt::Return(Some(e)));
        }

        if cur.eat_kind(TokKind::KwIf) {
            let is_constexpr = cur.eat_word("constexpr");
            let cond = self.parse_paren_cond(cur, local_tps)?;
            let mut then_tps = local_tps.clone();
            let then_branch = Box::new(self.parse_stmt(cur, &mut then_tps)?);
            let else_branch = if cur.eat_kind(TokKind::KwElse) {
                let mut else_tps = local_tps.clone();
                Some(Box::new(self.parse_stmt(cur, &mut else_tps)?))
            } else {
                None
            };
            return Ok(CxxStmt::If {
                is_constexpr,
                cond,
                then_branch,
                else_branch,
            });
        }

        if cur.eat_kind(TokKind::KwWhile) {
            let cond = self.parse_paren_cond(cur, local_tps)?;
            let mut body_tps = local_tps.clone();
            let body = Box::new(self.parse_stmt(cur, &mut body_tps)?);
            return Ok(CxxStmt::While { cond, body });
        }

        if cur.eat_word("do") {
            let mut body_tps = local_tps.clone();
            let body = Box::new(self.parse_stmt(cur, &mut body_tps)?);
            if !cur.eat_kind(TokKind::KwWhile) {
                return Err("expected `while` after `do` body".to_string());
            }
            let cond = self.parse_paren_cond(cur, local_tps)?;
            cur.expect_kind(TokKind::Semi)?;
            return Ok(CxxStmt::DoWhile { body, cond });
        }

        if cur.eat_kind(TokKind::KwFor) {
            if cur.peek_kind() != Some(TokKind::LParen) {
                return Err("expected `(` after `for`".to_string());
            }
            let lparen = cur.pos;
            let rparen = cur.dyck.match_idx[lparen] as usize;
            cur.pos = rparen + 1;

            let mut fcur = cur.sub_cursor(lparen + 1, rparen);
            let mut for_tps = local_tps.clone();
            let init = if fcur.eat_kind(TokKind::Semi) {
                None
            } else if let Some(vd) = self.try_parse_var_decl_stmt(&mut fcur, &for_tps)? {
                Some(Box::new(vd))
            } else {
                let e = self.parse_expr(&mut fcur, &for_tps)?;
                fcur.expect_kind(TokKind::Semi)?;
                Some(Box::new(CxxStmt::Expr(e)))
            };
            let cond = if fcur.eat_kind(TokKind::Semi) {
                None
            } else {
                let c = self.parse_expr(&mut fcur, &for_tps)?;
                fcur.expect_kind(TokKind::Semi)?;
                Some(c)
            };
            let step = if fcur.is_eof() {
                None
            } else {
                Some(self.parse_expr(&mut fcur, &for_tps)?)
            };

            let body = Box::new(self.parse_stmt(cur, &mut for_tps)?);
            return Ok(CxxStmt::For {
                init,
                cond,
                step,
                body,
            });
        }

        if let Some(vdecl) = self.try_parse_var_decl_stmt(cur, local_tps)? {
            return Ok(vdecl);
        }

        let expr = self.parse_expr(cur, local_tps)?;
        cur.expect_kind(TokKind::Semi)?;
        Ok(CxxStmt::Expr(expr))
    }

    fn parse_inline_asm_stmt(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxStmt, String> {
        cur.advance(); // `asm` / `__asm__` / `__asm`
        let is_volatile = cur.eat_word("volatile") || cur.eat_word("__volatile__");
        if cur.peek_kind() != Some(TokKind::LParen) {
            return Err("expected `(` after `asm`".to_string());
        }
        let lp = cur.pos;
        let rp = cur.dyck.match_idx[lp] as usize;
        cur.pos = rp + 1;
        cur.expect_kind(TokKind::Semi)?;

        let inner_d = cur.dyck.depth[lp] + 1;
        let mut acur = cur.sub_cursor(lp + 1, rp);
        let mut template = String::new();
        let mut saw_str = false;
        while acur.peek_kind() == Some(TokKind::StringLit) {
            saw_str = true;
            template.push_str(&decode_str_lit(acur.peek_text()));
            acur.advance();
        }
        if !saw_str {
            return Err("expected string literal template inside `asm(...)`".to_string());
        }

        // Split `: outputs : inputs : clobbers` at `inner_d` (note `::` in C++ lexes as `ColonColon` when empty `::`!)
        let mut sections: Vec<(usize, usize)> = Vec::new();
        if !acur.is_eof() {
            let mut sec_start;
            if acur.eat_kind(TokKind::Colon) {
                sec_start = acur.pos;
            } else if acur.eat_kind(TokKind::ColonColon) {
                sections.push((acur.pos, acur.pos)); // empty outputs section before second `:`
                sec_start = acur.pos;
            } else {
                return Err("expected `:` or `)` after `asm` template string".to_string());
            }
            while !acur.is_eof() {
                if acur.dyck.depth[acur.pos] == inner_d {
                    if acur.peek_kind() == Some(TokKind::Colon) {
                        sections.push((sec_start, acur.pos));
                        acur.advance();
                        sec_start = acur.pos;
                        continue;
                    } else if acur.peek_kind() == Some(TokKind::ColonColon) {
                        sections.push((sec_start, acur.pos));
                        sections.push((acur.pos, acur.pos));
                        acur.advance();
                        sec_start = acur.pos;
                        continue;
                    }
                }
                acur.advance();
            }
            sections.push((sec_start, rp));
        }

        let mut outputs = Vec::new();
        if let Some(&(s, e)) = sections.first()
            && s < e
        {
            outputs = self.parse_asm_operand_list(cur, s, e, known_tps)?;
        }
        let mut inputs = Vec::new();
        if let Some(&(s, e)) = sections.get(1)
            && s < e
        {
            inputs = self.parse_asm_operand_list(cur, s, e, known_tps)?;
        }
        let mut clobbers = Vec::new();
        if let Some(&(s, e)) = sections.get(2)
            && s < e
        {
            let mut ccur = cur.sub_cursor(s, e);
            while !ccur.is_eof() {
                if ccur.peek_kind() != Some(TokKind::StringLit) {
                    return Err("expected string literal in `asm` clobber list".to_string());
                }
                clobbers.push(decode_str_lit(ccur.peek_text()));
                ccur.advance();
                if !ccur.eat_kind(TokKind::Comma) {
                    break;
                }
            }
        }

        Ok(CxxStmt::InlineAsm(CxxInlineAsmAst {
            template,
            is_volatile,
            outputs,
            inputs,
            clobbers,
        }))
    }

    fn parse_asm_operand_list(
        &mut self,
        parent_cur: &TokCursor<'_>,
        start: usize,
        end: usize,
        known_tps: &[String],
    ) -> Result<Vec<(String, CxxExpr)>, String> {
        let mut ocur = parent_cur.sub_cursor(start, end);
        let mut out = Vec::new();
        while !ocur.is_eof() {
            // Optional symbolic operand name `[sym]`
            if ocur.peek_kind() == Some(TokKind::LBracket) {
                let close = ocur.dyck.match_idx[ocur.pos] as usize;
                ocur.pos = close + 1;
            }
            if ocur.peek_kind() != Some(TokKind::StringLit) {
                return Err("expected constraint string literal in `asm` operand".to_string());
            }
            let constraint = decode_str_lit(ocur.peek_text());
            ocur.advance();
            let expr = self.parse_paren_cond(&mut ocur, known_tps)?;
            out.push((constraint, expr));
            if !ocur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        Ok(out)
    }

    pub(super) fn parse_paren_cond(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        if cur.peek_kind() != Some(TokKind::LParen) {
            return Err("expected `(` before condition".to_string());
        }
        let lparen = cur.pos;
        let rparen = cur.dyck.match_idx[lparen] as usize;
        let mut ccur = cur.sub_cursor(lparen + 1, rparen);
        let e = self.parse_expr(&mut ccur, known_tps)?;
        cur.pos = rparen + 1;
        Ok(e)
    }

    pub(super) fn try_parse_var_decl_stmt(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<Option<CxxStmt>, String> {
        let saved = *cur;
        let mut is_constexpr = false;
        let mut has_extern = false;
        let mut has_shared = false;
        loop {
            cur.skip_attributes();
            if cur.eat_word("constexpr") {
                is_constexpr = true;
            } else if cur.eat_kind(TokKind::KwStatic) {
                // local static
            } else if cur.eat_kind(TokKind::KwExtern) {
                has_extern = true;
            } else if cur.eat_word("__shared__") {
                has_shared = true;
            } else {
                break;
            }
        }

        let storage = if has_shared && has_extern {
            CxxVarStorage::SharedExternDynamic
        } else if has_shared {
            CxxVarStorage::SharedStatic
        } else {
            CxxVarStorage::Auto
        };

        let can_start_type = is_constexpr
            || has_shared
            || matches!(
                cur.peek_kind(),
                Some(
                    TokKind::KwConst
                        | TokKind::KwStruct
                        | TokKind::KwClass
                        | TokKind::KwTypename
                        | TokKind::Ident
                        | TokKind::ColonColon
                )
            )
            || self.is_builtin_type_start(cur);
        if !can_start_type {
            *cur = saved;
            return Ok(None);
        }

        if !is_constexpr
            && !has_shared
            && (matches!(
                cur.peek_text(),
                "true" | "false" | "nullptr" | "this" | "sizeof" | "alignof" | "__alignof__"
            ) || TypeTraitKind::from_builtin_name(cur.peek_text()).is_some())
        {
            *cur = saved;
            return Ok(None);
        }

        let Ok(ty) = self.parse_type_expr(cur, known_tps) else {
            *cur = saved;
            return Ok(None);
        };
        cur.skip_attributes();

        if cur.peek_kind() != Some(TokKind::Ident) {
            *cur = saved;
            return Ok(None);
        }
        let var_name = cur.peek_text().to_string();
        cur.advance();
        cur.skip_attributes();

        match cur.peek_kind() {
            Some(TokKind::Semi) => {
                // Guard against `a * b;` where `a` is a local variable, not a known type!
                if !has_shared && !self.is_plausible_decl_type(&ty, known_tps, is_constexpr) {
                    *cur = saved;
                    return Ok(None);
                }
                cur.advance();
                Ok(Some(CxxStmt::VarDecl {
                    is_constexpr,
                    storage,
                    ty,
                    name: var_name,
                    array_dims: Vec::new(),
                    init: VarInit::None,
                }))
            }
            Some(TokKind::LBracket) => {
                let mut dims = Vec::new();
                while cur.peek_kind() == Some(TokKind::LBracket) {
                    let lbr = cur.pos;
                    let rbr = cur.dyck.match_idx[lbr] as usize;
                    let dim_e = if lbr + 1 == rbr {
                        None
                    } else {
                        let mut lcur = cur.sub_cursor(lbr + 1, rbr);
                        Some(self.parse_expr(&mut lcur, known_tps)?)
                    };
                    cur.pos = rbr + 1;
                    dims.push(dim_e);
                }
                cur.skip_attributes();
                let init = if cur.eat_kind(TokKind::Assign) {
                    if cur.peek_kind() == Some(TokKind::LBrace) {
                        VarInit::Copy(self.parse_init_list_expr(cur, known_tps)?)
                    } else {
                        VarInit::Copy(self.parse_expr(cur, known_tps)?)
                    }
                } else if cur.peek_kind() == Some(TokKind::LBrace) {
                    VarInit::Copy(self.parse_init_list_expr(cur, known_tps)?)
                } else {
                    VarInit::None
                };
                cur.expect_kind(TokKind::Semi)?;
                Ok(Some(CxxStmt::VarDecl {
                    is_constexpr,
                    storage,
                    ty,
                    name: var_name,
                    array_dims: dims,
                    init,
                }))
            }
            Some(TokKind::Assign) => {
                cur.advance();
                let init_expr = if cur.peek_kind() == Some(TokKind::LBrace) {
                    self.parse_init_list_expr(cur, known_tps)?
                } else {
                    self.parse_expr_prec(cur, known_tps, 2, false)?
                };
                if cur.eat_kind(TokKind::Comma) {
                    let mut multi = vec![CxxStmt::VarDecl {
                        is_constexpr,
                        storage,
                        ty: ty.clone(),
                        name: var_name,
                        array_dims: Vec::new(),
                        init: VarInit::Copy(init_expr),
                    }];
                    let base_ty = strip_ptr_ref_for_multi(&ty);
                    loop {
                        let mut item_ty = base_ty.clone();
                        while cur.eat_kind(TokKind::Star) {
                            item_ty = CxxTypeExpr::Ptr(Box::new(item_ty));
                        }
                        if cur.eat_kind(TokKind::Amp) {
                            item_ty = CxxTypeExpr::LValueRef(Box::new(item_ty));
                        }
                        let next_name = self.expect_ident(cur)?;
                        let next_init = if cur.eat_kind(TokKind::Assign) {
                            VarInit::Copy(self.parse_expr_prec(cur, known_tps, 2, false)?)
                        } else {
                            VarInit::None
                        };
                        multi.push(CxxStmt::VarDecl {
                            is_constexpr,
                            storage,
                            ty: item_ty,
                            name: next_name,
                            array_dims: Vec::new(),
                            init: next_init,
                        });
                        if !cur.eat_kind(TokKind::Comma) {
                            break;
                        }
                    }
                    cur.expect_kind(TokKind::Semi)?;
                    return Ok(Some(CxxStmt::Block(multi)));
                }
                cur.expect_kind(TokKind::Semi)?;
                Ok(Some(CxxStmt::VarDecl {
                    is_constexpr,
                    storage,
                    ty,
                    name: var_name,
                    array_dims: Vec::new(),
                    init: VarInit::Copy(init_expr),
                }))
            }
            Some(TokKind::Comma) => {
                if !has_shared && !self.is_plausible_decl_type(&ty, known_tps, is_constexpr) {
                    *cur = saved;
                    return Ok(None);
                }
                cur.advance();
                let base_ty = strip_ptr_ref_for_multi(&ty);
                let mut multi = vec![CxxStmt::VarDecl {
                    is_constexpr,
                    storage,
                    ty,
                    name: var_name,
                    array_dims: Vec::new(),
                    init: VarInit::None,
                }];
                loop {
                    let mut item_ty = base_ty.clone();
                    while cur.eat_kind(TokKind::Star) {
                        item_ty = CxxTypeExpr::Ptr(Box::new(item_ty));
                    }
                    let next_name = self.expect_ident(cur)?;
                    let next_init = if cur.eat_kind(TokKind::Assign) {
                        VarInit::Copy(self.parse_expr_prec(cur, known_tps, 2, false)?)
                    } else {
                        VarInit::None
                    };
                    multi.push(CxxStmt::VarDecl {
                        is_constexpr,
                        storage,
                        ty: item_ty,
                        name: next_name,
                        array_dims: Vec::new(),
                        init: next_init,
                    });
                    if !cur.eat_kind(TokKind::Comma) {
                        break;
                    }
                }
                cur.expect_kind(TokKind::Semi)?;
                Ok(Some(CxxStmt::Block(multi)))
            }
            Some(TokKind::LParen) => {
                if !self.is_plausible_decl_type(&ty, known_tps, is_constexpr) {
                    *cur = saved;
                    return Ok(None);
                }
                // Check block-scope function prototype (`void terminate() noexcept __attribute__((...));`,
                // `extern int helper(int x);`, or C++ most-vexing-parse `T f();`):
                let lp = cur.pos;
                let rp = cur.dyck.match_idx[lp] as usize;
                let looks_like_fn_proto = has_extern
                    || matches!(ty, CxxTypeExpr::Builtin(BuiltinType::Void))
                    || lp + 1 == rp
                    || {
                        let inner = cur.sub_cursor(lp + 1, rp);
                        self.is_builtin_type_start(&inner)
                            || matches!(
                                inner.peek_kind(),
                                Some(
                                    TokKind::KwConst
                                        | TokKind::KwStruct
                                        | TokKind::KwClass
                                        | TokKind::KwTypename
                                )
                            )
                            || (inner.peek_kind() == Some(TokKind::Ident)
                                && self.known_type_names.contains(inner.peek_text()))
                    };
                if looks_like_fn_proto {
                    let mut pprobe = *cur;
                    if let Ok(params) = self.parse_param_list(&mut pprobe, known_tps) {
                        pprobe.skip_attributes();
                        let mut is_noexcept = false;
                        if pprobe.eat_word("noexcept") || pprobe.eat_word("__noexcept") {
                            is_noexcept = true;
                            if pprobe.peek_kind() == Some(TokKind::LParen) {
                                let nlp = pprobe.pos;
                                pprobe.pos = (pprobe.dyck.match_idx[nlp] as usize) + 1;
                            }
                        }
                        pprobe.skip_attributes();
                        if pprobe.eat_kind(TokKind::Semi) {
                            *cur = pprobe;
                            self.local_func_protos.push(CxxFuncAst {
                                tu_idx: self.tu_idx,
                                ns_path: self.current_ns.clone(),
                                enclosing_class: None,
                                tparams: Vec::new(),
                                linkage: crate::itanium_mangle::AbiLinkage::CxxItanium,
                                is_static: false,
                                is_constexpr: false,
                                is_const_method: false,
                                is_virtual: false,
                                is_pure_virtual: false,
                                is_override: false,
                                is_final: false,
                                is_deleted: false,
                                is_defaulted: false,
                                is_noexcept,
                                exec_space: crate::hir::ExecSpace::Host,
                                has_explicit_exec_space: false,
                                launch_bounds: None,
                                name: var_name,
                                special: FuncSpecialKind::Normal,
                                ret_ty: ty,
                                params,
                                body: None,
                            });
                            return Ok(Some(CxxStmt::Block(Vec::new())));
                        }
                    }
                }
                let args = self.parse_call_args_delimited(cur, TokKind::LParen, known_tps)?;
                cur.expect_kind(TokKind::Semi)?;
                Ok(Some(CxxStmt::VarDecl {
                    is_constexpr,
                    storage,
                    ty,
                    name: var_name,
                    array_dims: Vec::new(),
                    init: VarInit::DirectParens(args),
                }))
            }
            Some(TokKind::LBrace) => {
                if !self.is_plausible_decl_type(&ty, known_tps, is_constexpr) {
                    *cur = saved;
                    return Ok(None);
                }
                let args = self.parse_call_args_delimited(cur, TokKind::LBrace, known_tps)?;
                cur.expect_kind(TokKind::Semi)?;
                Ok(Some(CxxStmt::VarDecl {
                    is_constexpr,
                    storage,
                    ty,
                    name: var_name,
                    array_dims: Vec::new(),
                    init: VarInit::DirectBraces(args),
                }))
            }
            _ => {
                *cur = saved;
                Ok(None)
            }
        }
    }

    pub(super) fn is_plausible_decl_type(
        &self,
        ty: &CxxTypeExpr,
        known_tps: &[String],
        is_constexpr: bool,
    ) -> bool {
        if is_constexpr {
            return true;
        }
        match ty {
            CxxTypeExpr::Builtin(_)
            | CxxTypeExpr::Auto
            | CxxTypeExpr::Const(_)
            | CxxTypeExpr::Volatile(_)
            | CxxTypeExpr::UnderlyingType(_)
            | CxxTypeExpr::Decltype(_) => true,
            CxxTypeExpr::Ptr(inner)
            | CxxTypeExpr::LValueRef(inner)
            | CxxTypeExpr::RValueRef(inner)
            | CxxTypeExpr::Array(inner, _)
            | CxxTypeExpr::PackExpand(inner) => {
                self.is_plausible_decl_type(inner, known_tps, false)
            }
            CxxTypeExpr::Named(qn) => {
                if qn.segments.len() > 1 || qn.segments[0].1.is_some() {
                    return true;
                }
                let n = &qn.segments[0].0;
                self.known_type_names.contains(n)
                    || self.is_builtin_name(n)
                    || known_tps.iter().any(|tp| tp == n)
            }
        }
    }

    // --- Expression Parsing (Pratt Precedence Climbing + C++17 Folds + Lambdas + CUDA `<<<...>>>`) ---

    pub(super) fn parse_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        self.parse_expr_prec(cur, known_tps, 1, false)
    }

    pub(super) fn parse_expr_prec(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        min_prec: u8,
        stop_at_template_gt: bool,
    ) -> Result<CxxExpr, String> {
        let mut lhs = self.parse_prefix_expr(cur, known_tps, stop_at_template_gt)?;

        loop {
            if cur.is_eof() {
                break;
            }
            if stop_at_template_gt && cur.can_close_template_gt() {
                break;
            }

            // Ternary `cond ? then_e : else_e` (precedence 2, right-associative)
            if min_prec <= 2 && cur.peek_kind() == Some(TokKind::Question) {
                cur.advance();
                let then_e = self.parse_expr_prec(cur, known_tps, 1, false)?;
                cur.expect_kind(TokKind::Colon)?;
                let else_e = self.parse_expr_prec(cur, known_tps, 2, stop_at_template_gt)?;
                lhs = CxxExpr::Ternary {
                    cond: Box::new(lhs),
                    then_e: Box::new(then_e),
                    else_e: Box::new(else_e),
                };
                continue;
            }

            let Some((op, prec, right_assoc, tok_width)) =
                self.peek_binop_ext(cur, stop_at_template_gt)
            else {
                break;
            };
            if prec < min_prec {
                break;
            }
            for _ in 0..tok_width {
                cur.advance();
            }
            let next_min = if right_assoc { prec } else { prec + 1 };
            let rhs = self.parse_expr_prec(cur, known_tps, next_min, stop_at_template_gt)?;
            lhs = CxxExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }

        Ok(lhs)
    }

    pub(super) fn peek_binop(
        &self,
        cur: &TokCursor<'_>,
        stop_at_template_gt: bool,
    ) -> Option<(BinOp, u8, bool)> {
        self.peek_binop_ext(cur, stop_at_template_gt)
            .map(|(op, prec, ra, _)| (op, prec, ra))
    }

    fn peek_binop_ext(
        &self,
        cur: &TokCursor<'_>,
        stop_at_template_gt: bool,
    ) -> Option<(BinOp, u8, bool, usize)> {
        if cur.is_ellipsis() {
            return None;
        }
        let tk = cur.peek_kind()?;
        if stop_at_template_gt && matches!(tk, TokKind::Gt | TokKind::Shr) {
            return None;
        }
        // Check split compound-assignment pairs (`%=`, `&=`, `|=`, `^=`, `<<=`, `>>=`)
        if !cur.split_shr
            && cur.pos + 1 < cur.limit
            && cur.tokens.kinds[cur.pos + 1] == TokKind::Assign
            && cur.tokens.offsets[cur.pos + 1]
                == cur.tokens.offsets[cur.pos] + u32::from(cur.tokens.lengths[cur.pos])
        {
            match tk {
                TokKind::Percent => return Some((BinOp::RemAssign, 2, true, 2)),
                TokKind::Amp => return Some((BinOp::BitAndAssign, 2, true, 2)),
                TokKind::Pipe => return Some((BinOp::BitOrAssign, 2, true, 2)),
                TokKind::Caret => return Some((BinOp::BitXorAssign, 2, true, 2)),
                TokKind::Shl => return Some((BinOp::ShlAssign, 2, true, 2)),
                TokKind::Shr => return Some((BinOp::ShrAssign, 2, true, 2)),
                _ => {}
            }
        }
        Some(match tk {
            TokKind::Comma => (BinOp::Comma, 1, false, 1),
            TokKind::Assign => (BinOp::Assign, 2, true, 1),
            TokKind::PlusEq => (BinOp::AddAssign, 2, true, 1),
            TokKind::MinusEq => (BinOp::SubAssign, 2, true, 1),
            TokKind::StarEq => (BinOp::MulAssign, 2, true, 1),
            TokKind::SlashEq => (BinOp::DivAssign, 2, true, 1),
            TokKind::PipePipe => (BinOp::LogOr, 3, false, 1),
            TokKind::AmpAmp => (BinOp::LogAnd, 4, false, 1),
            TokKind::Pipe => (BinOp::BitOr, 5, false, 1),
            TokKind::Caret => (BinOp::BitXor, 6, false, 1),
            TokKind::Amp => (BinOp::BitAnd, 7, false, 1),
            TokKind::EqEq => (BinOp::Eq, 8, false, 1),
            TokKind::Ne => (BinOp::Ne, 8, false, 1),
            TokKind::Lt => (BinOp::Lt, 9, false, 1),
            TokKind::Le => (BinOp::Le, 9, false, 1),
            TokKind::Gt => (BinOp::Gt, 9, false, 1),
            TokKind::Ge => (BinOp::Ge, 9, false, 1),
            TokKind::Shl => (BinOp::Shl, 10, false, 1),
            TokKind::Shr => (BinOp::Shr, 10, false, 1),
            TokKind::Plus => (BinOp::Add, 11, false, 1),
            TokKind::Minus => (BinOp::Sub, 11, false, 1),
            TokKind::Star => (BinOp::Mul, 12, false, 1),
            TokKind::Slash => (BinOp::Div, 12, false, 1),
            TokKind::Percent => (BinOp::Rem, 12, false, 1),
            _ => return None,
        })
    }

    pub(super) fn parse_prefix_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        stop_at_template_gt: bool,
    ) -> Result<CxxExpr, String> {
        let _ = cur.eat_word("__extension__");
        // C-style cast `(Type)expr`
        if cur.peek_kind() == Some(TokKind::LParen) && !cur.split_shr {
            let lparen = cur.pos;
            let rparen = cur.dyck.match_idx[lparen] as usize;
            if rparen + 1 < cur.limit && self.can_follow_c_cast(cur, rparen + 1) {
                let mut tcur = cur.sub_cursor(lparen + 1, rparen);
                if let Ok(ty) = self.parse_type_expr(&mut tcur, known_tps)
                    && tcur.is_eof()
                    && self.is_plausible_decl_type(&ty, known_tps, false)
                {
                    cur.pos = rparen + 1;
                    let operand =
                        self.parse_prefix_expr(cur, known_tps, stop_at_template_gt)?;
                    return Ok(CxxExpr::Cast {
                        ty,
                        expr: Box::new(operand),
                    });
                }
            }
        }

        let uop = match cur.peek_kind() {
            Some(TokKind::Plus) => Some(UnaryOp::Plus),
            Some(TokKind::Minus) => Some(UnaryOp::Neg),
            Some(TokKind::Bang) => Some(UnaryOp::LogNot),
            Some(TokKind::Tilde) => Some(UnaryOp::BitNot),
            Some(TokKind::Star) => Some(UnaryOp::Deref),
            Some(TokKind::Amp) => Some(UnaryOp::AddrOf),
            Some(TokKind::PlusPlus) => Some(UnaryOp::PreInc),
            Some(TokKind::MinusMinus) => Some(UnaryOp::PreDec),
            _ => None,
        };
        if let Some(op) = uop {
            cur.advance();
            let expr = self.parse_prefix_expr(cur, known_tps, stop_at_template_gt)?;
            return Ok(CxxExpr::Unary {
                op,
                expr: Box::new(expr),
            });
        }

        let primary = self.parse_primary_expr(cur, known_tps)?;
        self.parse_postfix_tail(cur, primary, known_tps)
    }

    pub(super) fn can_follow_c_cast(&self, cur: &TokCursor<'_>, idx: usize) -> bool {
        let tk = cur.tokens.kinds[idx];
        matches!(
            tk,
            TokKind::Ident
                | TokKind::IntLit
                | TokKind::FloatLit
                | TokKind::CharLit
                | TokKind::StringLit
                | TokKind::LParen
                | TokKind::Star
                | TokKind::Amp
                | TokKind::Minus
                | TokKind::Plus
                | TokKind::Bang
                | TokKind::Tilde
        )
    }

    pub(super) fn parse_primary_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        // 1. Parenthesized expression OR C++17 Fold Expression `(... op E)` / `(E op ...)` / `(A op ... op B)`!
        if cur.peek_kind() == Some(TokKind::LParen) {
            let lparen = cur.pos;
            let rparen = cur.dyck.match_idx[lparen] as usize;
            let mut pcur = cur.sub_cursor(lparen + 1, rparen);
            cur.pos = rparen + 1;

            if pcur.eat_ellipsis() {
                let Some((op, _, _)) = self.peek_binop(&pcur, false) else {
                    return Err("expected fold operator after `(...`".to_string());
                };
                pcur.advance();
                let rhs_pat = self.parse_expr(&mut pcur, known_tps)?;
                return Ok(CxxExpr::Fold {
                    op,
                    lhs: Box::new(rhs_pat),
                    rhs: None,
                    is_unary_left: true,
                });
            }

            if let Some(fold_expr) = self.try_parse_paren_fold(&pcur, lparen, rparen, known_tps)? {
                return Ok(fold_expr);
            }

            return self.parse_expr(&mut pcur, known_tps);
        }

        // 2. C++17 / CUDA Lambda `[captures] [quals] [(params)] [quals] [-> Ret] { body }`
        if cur.peek_kind() == Some(TokKind::LBracket) {
            return self.parse_lambda_expr(cur, known_tps);
        }

        // 3. Brace initializer list `{ e1, e2, ... }`
        if cur.peek_kind() == Some(TokKind::LBrace) {
            return self.parse_init_list_expr(cur, known_tps);
        }

        // 4. Literals & keywords
        match cur.peek_kind() {
            Some(TokKind::IntLit) => {
                let lit = parse_int_literal(cur.peek_text())?;
                cur.advance();
                let builtin = match (lit.is_long, lit.is_unsigned) {
                    (false, false) => BuiltinType::Int,
                    (false, true) => BuiltinType::UInt,
                    (true, false) => BuiltinType::Long,
                    (true, true) => BuiltinType::ULong,
                };
                let val = if lit.is_unsigned {
                    i128::from(lit.bits)
                } else if !lit.is_long {
                    i128::from(lit.bits as i32)
                } else {
                    i128::from(lit.bits as i64)
                };
                return Ok(CxxExpr::IntLit { val, builtin });
            }
            Some(TokKind::FloatLit) => {
                let raw_full = cur.peek_text();
                let is_f32 = raw_full.ends_with('f') || raw_full.ends_with('F');
                let raw = raw_full.trim_end_matches(['f', 'F', 'l', 'L']);
                cur.advance();
                if is_f32 {
                    let v: f32 = raw
                        .parse()
                        .map_err(|e| format!("invalid float literal `{raw}`: {e}"))?;
                    return Ok(CxxExpr::FloatLit(v));
                } else {
                    let v: f64 = raw
                        .parse()
                        .map_err(|e| format!("invalid double literal `{raw}`: {e}"))?;
                    return Ok(CxxExpr::Float64Lit(v));
                }
            }
            Some(TokKind::CharLit) => {
                let ch = decode_char_lit(cur.peek_text());
                cur.advance();
                return Ok(CxxExpr::CharLit(ch));
            }
            Some(TokKind::StringLit) => {
                let s = decode_str_lit(cur.peek_text());
                cur.advance();
                return Ok(CxxExpr::StringLit(s));
            }
            _ => {}
        }

        if cur.eat_word("true") {
            return Ok(CxxExpr::BoolLit(true));
        }
        if cur.eat_word("false") {
            return Ok(CxxExpr::BoolLit(false));
        }
        if cur.eat_word("nullptr") {
            return Ok(CxxExpr::Nullptr);
        }
        if cur.eat_word("this") {
            return Ok(CxxExpr::This);
        }

        // Compiler type-trait builtins (`__is_same`, `__is_trivial`, `__is_constructible`, ...)
        if cur.peek_kind() == Some(TokKind::Ident)
            && !cur.split_shr
            && let Some(trait_kind) = TypeTraitKind::from_builtin_name(cur.peek_text())
        {
            cur.advance();
            if cur.peek_kind() != Some(TokKind::LParen) {
                return Err(format!("expected `(` after type-trait `{trait_kind:?}`"));
            }
            let lp = cur.pos;
            let rp = cur.dyck.match_idx[lp] as usize;
            cur.pos = rp + 1;
            let mut tcur = cur.sub_cursor(lp + 1, rp);
            let mut targs = Vec::new();
            while !tcur.is_eof() {
                let ty = self.parse_type_expr(&mut tcur, known_tps)?;
                targs.push(ty);
                if !tcur.eat_kind(TokKind::Comma) {
                    break;
                }
            }
            return Ok(CxxExpr::TypeTrait {
                kind: trait_kind,
                args: targs,
            });
        }

        // GCC `libstdc++` `__integer_pack(N)`
        if cur.eat_word("__integer_pack") {
            let inner = self.parse_paren_cond(cur, known_tps)?;
            return Ok(CxxExpr::IntegerPack(Box::new(inner)));
        }

        // `__builtin_is_constant_evaluated()`
        if cur.eat_word("__builtin_is_constant_evaluated") {
            cur.expect_kind(TokKind::LParen)?;
            cur.expect_kind(TokKind::RParen)?;
            return Ok(CxxExpr::IsConstantEvaluated);
        }

        // `noexcept(expr)` operator
        if cur.eat_word("noexcept") {
            let inner = self.parse_paren_cond(cur, known_tps)?;
            return Ok(CxxExpr::NoexceptExpr(Box::new(inner)));
        }

        // `sizeof...(Pack)` and `sizeof(TypeOrExpr)` / `sizeof expr`
        if cur.eat_word("sizeof") {
            if cur.eat_ellipsis() {
                cur.expect_kind(TokKind::LParen)?;
                let pname = self.expect_ident(cur)?;
                cur.expect_kind(TokKind::RParen)?;
                return Ok(CxxExpr::SizeofPack(pname));
            }
            if cur.peek_kind() == Some(TokKind::LParen) {
                let lp = cur.pos;
                let rp = cur.dyck.match_idx[lp] as usize;
                cur.pos = rp + 1;
                let mut scur = cur.sub_cursor(lp + 1, rp);
                let saved = scur;
                if let Ok(ty) = self.parse_type_expr(&mut scur, known_tps)
                    && scur.is_eof()
                    && self.is_plausible_decl_type(&ty, known_tps, false)
                {
                    return Ok(CxxExpr::SizeofType(ty));
                }
                scur = saved;
                let e = self.parse_expr(&mut scur, known_tps)?;
                return Ok(CxxExpr::SizeofExpr(Box::new(e)));
            }
            let e = self.parse_prefix_expr(cur, known_tps, false)?;
            return Ok(CxxExpr::SizeofExpr(Box::new(e)));
        }

        // `alignof(TypeOrExpr)` / `__alignof__(TypeOrExpr)` / `__alignof(TypeOrExpr)`
        if cur.eat_word("alignof") || cur.eat_word("__alignof__") || cur.eat_word("__alignof") {
            if cur.peek_kind() == Some(TokKind::LParen) {
                let lp = cur.pos;
                let rp = cur.dyck.match_idx[lp] as usize;
                cur.pos = rp + 1;
                let mut scur = cur.sub_cursor(lp + 1, rp);
                let saved = scur;
                if let Ok(ty) = self.parse_type_expr(&mut scur, known_tps)
                    && scur.is_eof()
                    && self.is_plausible_decl_type(&ty, known_tps, false)
                {
                    return Ok(CxxExpr::AlignofType(ty));
                }
                scur = saved;
                let e = self.parse_expr(&mut scur, known_tps)?;
                return Ok(CxxExpr::AlignofExpr(Box::new(e)));
            }
            let e = self.parse_prefix_expr(cur, known_tps, false)?;
            return Ok(CxxExpr::AlignofExpr(Box::new(e)));
        }

        // C++ named casts: `static_cast<T>(e)`, `reinterpret_cast<T>(e)`, `const_cast<T>(e)`
        if cur.is_word("static_cast")
            || cur.is_word("reinterpret_cast")
            || cur.is_word("const_cast")
        {
            cur.advance();
            cur.expect_kind(TokKind::Lt)?;
            let ty = self.parse_type_expr(cur, known_tps)?;
            cur.consume_template_gt()?;
            let inner = self.parse_paren_cond(cur, known_tps)?;
            return Ok(CxxExpr::Cast {
                ty,
                expr: Box::new(inner),
            });
        }

        // Functional builtin cast `int(x)` / `float(x)` / `bool(x)` / `long(x)` / `size_t(x)`
        if self.is_builtin_type_start(cur) {
            let bty = self.parse_builtin_type(cur)?;
            if cur.peek_kind() == Some(TokKind::LParen) {
                let lp = cur.pos;
                let rp = cur.dyck.match_idx[lp] as usize;
                if lp + 1 == rp {
                    cur.pos = rp + 1;
                    return Ok(CxxExpr::Cast {
                        ty: CxxTypeExpr::Builtin(bty),
                        expr: Box::new(CxxExpr::IntLit {
                            val: 0,
                            builtin: bty,
                        }),
                    });
                }
                let e = self.parse_paren_cond(cur, known_tps)?;
                return Ok(CxxExpr::Cast {
                    ty: CxxTypeExpr::Builtin(bty),
                    expr: Box::new(e),
                });
            }
            if cur.peek_kind() == Some(TokKind::LBrace) {
                let args = self.parse_call_args_delimited(cur, TokKind::LBrace, known_tps)?;
                let e = match args.into_iter().next() {
                    Some(CxxCallArg::Single(x)) => x,
                    _ => CxxExpr::IntLit {
                        val: 0,
                        builtin: bty,
                    },
                };
                return Ok(CxxExpr::Cast {
                    ty: CxxTypeExpr::Builtin(bty),
                    expr: Box::new(e),
                });
            }
            return Err(format!("unexpected builtin type `{bty:?}` in expression"));
        }

        // Qualified/unqualified identifier, temporary construction `Type{...}` / `Type(...)`, or variable/fn reference!
        let qname = self.parse_qual_name(cur, known_tps)?;
        if cur.peek_kind() == Some(TokKind::LBrace) {
            let args = self.parse_call_args_delimited(cur, TokKind::LBrace, known_tps)?;
            return Ok(CxxExpr::Construct {
                ty: CxxTypeExpr::Named(qname),
                args,
                is_brace: true,
            });
        }
        Ok(CxxExpr::Name(qname))
    }

    pub(super) fn try_parse_paren_fold(
        &mut self,
        pcur: &TokCursor<'_>,
        lparen: usize,
        rparen: usize,
        known_tps: &[String],
    ) -> Result<Option<CxxExpr>, String> {
        let inner_d = pcur.dyck.depth[lparen] + 1;
        let mut ell_idx = None;
        let mut i = lparen + 1;
        while i + 2 < rparen {
            if pcur.dyck.depth[i] == inner_d
                && pcur.tokens.kinds[i] == TokKind::Dot
                && pcur.tokens.kinds[i + 1] == TokKind::Dot
                && pcur.tokens.kinds[i + 2] == TokKind::Dot
                && pcur.tokens.offsets[i + 1] == pcur.tokens.offsets[i] + 1
                && pcur.tokens.offsets[i + 2] == pcur.tokens.offsets[i] + 2
                && i > lparen + 1
            {
                let op_cur = pcur.sub_cursor(i - 1, i);
                if self.peek_binop(&op_cur, false).is_some() {
                    ell_idx = Some(i);
                    break;
                }
            }
            i += 1;
        }
        let Some(ell) = ell_idx else {
            return Ok(None);
        };
        let op1_tok = ell - 1;
        let op1_cur = pcur.sub_cursor(op1_tok, ell);
        let (op1, _, _) = self
            .peek_binop(&op1_cur, false)
            .ok_or_else(|| "invalid operator before `...` in fold expression".to_string())?;
        let mut lhs_cur = pcur.sub_cursor(lparen + 1, op1_tok);
        let lhs = self.parse_expr(&mut lhs_cur, known_tps)?;

        let after_ell = ell + 3;
        if after_ell == rparen {
            return Ok(Some(CxxExpr::Fold {
                op: op1,
                lhs: Box::new(lhs),
                rhs: None,
                is_unary_left: false,
            }));
        }

        let op2_cur = pcur.sub_cursor(after_ell, after_ell + 1);
        let (op2, _, _) = self
            .peek_binop(&op2_cur, false)
            .ok_or_else(|| "expected matching binary operator after `...` in fold".to_string())?;
        if op1 != op2 {
            return Err(format!(
                "mismatched operators `{op1:?}` and `{op2:?}` in binary fold expression"
            ));
        }
        let mut rhs_cur = pcur.sub_cursor(after_ell + 1, rparen);
        let rhs = self.parse_expr(&mut rhs_cur, known_tps)?;
        Ok(Some(CxxExpr::Fold {
            op: op1,
            lhs: Box::new(lhs),
            rhs: Some(Box::new(rhs)),
            is_unary_left: false,
        }))
    }

    pub(super) fn parse_postfix_tail(
        &mut self,
        cur: &mut TokCursor<'_>,
        mut base: CxxExpr,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        loop {
            match cur.peek_kind() {
                // Single-source CUDA kernel launch: `callee<<<grid, block[, smem[, stream]]>>>(args...)`!
                Some(TokKind::CudaLll) => {
                    cur.advance(); // consume `<<<`
                    let mut config = Vec::with_capacity(4);
                    loop {
                        let cfg_e = self.parse_expr_prec(cur, known_tps, 2, true)?;
                        config.push(cfg_e);
                        if cur.eat_kind(TokKind::Comma) {
                            continue;
                        }
                        break;
                    }
                    if !(2..=4).contains(&config.len()) {
                        return Err(format!(
                            "CUDA `<<<...>>>` launch configuration expects 2 to 4 arguments `(grid, block[, smem[, stream]])`, got {}",
                            config.len()
                        ));
                    }
                    cur.consume_template_gt()?;
                    cur.consume_template_gt()?;
                    cur.consume_template_gt()?;
                    let args = self.parse_call_args_delimited(cur, TokKind::LParen, known_tps)?;
                    base = CxxExpr::CudaLaunch {
                        callee: Box::new(base),
                        config,
                        args,
                    };
                }
                Some(TokKind::LParen) => {
                    let args = self.parse_call_args_delimited(cur, TokKind::LParen, known_tps)?;
                    if let CxxExpr::Name(ref qn) = base {
                        let is_type = if qn.segments.len() == 1 && qn.segments[0].1.is_none() {
                            let n = &qn.segments[0].0;
                            self.known_type_names.contains(n) || known_tps.iter().any(|tp| tp == n)
                        } else if qn.segments.iter().all(|(_, ta)| ta.is_none()) {
                            let joined = qn
                                .segments
                                .iter()
                                .map(|(s, _)| s.as_str())
                                .collect::<Vec<_>>()
                                .join("::");
                            self.known_type_names.contains(&joined)
                        } else {
                            qn.segments.last().unwrap().1.is_some()
                                && self
                                    .known_class_templates
                                    .contains(&qn.segments.last().unwrap().0)
                        };
                        if is_type {
                            base = CxxExpr::Construct {
                                ty: CxxTypeExpr::Named(qn.clone()),
                                args,
                                is_brace: false,
                            };
                            continue;
                        }
                    }
                    base = CxxExpr::Call {
                        callee: Box::new(base),
                        args,
                    };
                }
                Some(TokKind::LBracket) => {
                    let lbr = cur.pos;
                    let rbr = cur.dyck.match_idx[lbr] as usize;
                    let mut icur = cur.sub_cursor(lbr + 1, rbr);
                    let idx = self.parse_expr(&mut icur, known_tps)?;
                    cur.pos = rbr + 1;
                    base = CxxExpr::Index {
                        base: Box::new(base),
                        index: Box::new(idx),
                    };
                }
                Some(tk @ (TokKind::Dot | TokKind::Arrow)) if tk == TokKind::Arrow || !cur.is_ellipsis() => {
                    let is_arrow = tk == TokKind::Arrow;
                    cur.advance();
                    let _ = cur.eat_kind(TokKind::KwTemplate);
                    let (qualifier, field, template_args) =
                        self.parse_member_name_with_optional_qual(cur, known_tps)?;
                    base = CxxExpr::Member {
                        base: Box::new(base),
                        qualifier,
                        field,
                        is_arrow,
                        template_args,
                    };
                }
                Some(TokKind::PlusPlus) => {
                    cur.advance();
                    base = CxxExpr::Unary {
                        op: UnaryOp::PostInc,
                        expr: Box::new(base),
                    };
                }
                Some(TokKind::MinusMinus) => {
                    cur.advance();
                    base = CxxExpr::Unary {
                        op: UnaryOp::PostDec,
                        expr: Box::new(base),
                    };
                }
                _ => break,
            }
        }
        Ok(base)
    }

    fn parse_member_name_with_optional_qual(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<(Option<CxxQualName>, String, Option<Vec<CxxTemplateArgExpr>>), String> {
        if cur.is_word("operator") {
            let fname = self.parse_func_or_operator_unqualified_name(cur)?.0;
            let targs = if cur.peek_kind() == Some(TokKind::Lt)
                && self.can_parse_template_args_in_expr(cur, &fname, known_tps)
            {
                Some(self.parse_template_arg_list(cur, known_tps)?)
            } else {
                None
            };
            return Ok((None, fname, targs));
        }

        let global_root = cur.eat_kind(TokKind::ColonColon);
        let mut qual_segs = Vec::new();
        loop {
            let _ = cur.eat_kind(TokKind::KwTemplate);
            if cur.is_word("operator") {
                let fname = self.parse_func_or_operator_unqualified_name(cur)?.0;
                let qual = (!qual_segs.is_empty()).then_some(CxxQualName {
                    global_root,
                    segments: qual_segs,
                });
                return Ok((qual, fname, None));
            }
            let seg = self.expect_ident(cur)?;
            let seg_targs = if cur.peek_kind() == Some(TokKind::Lt)
                && (self.should_parse_targs_on_declarator(cur)
                    || self.can_parse_template_args_in_expr(cur, &seg, known_tps))
            {
                Some(self.parse_template_arg_list(cur, known_tps)?)
            } else {
                None
            };
            if cur.eat_kind(TokKind::ColonColon) {
                qual_segs.push((seg, seg_targs));
            } else {
                let qual = (!qual_segs.is_empty()).then_some(CxxQualName {
                    global_root,
                    segments: qual_segs,
                });
                return Ok((qual, seg, seg_targs));
            }
        }
    }

    pub(super) fn parse_call_args_delimited(
        &mut self,
        cur: &mut TokCursor<'_>,
        open_kind: TokKind,
        known_tps: &[String],
    ) -> Result<Vec<CxxCallArg>, String> {
        if cur.peek_kind() != Some(open_kind) {
            return Err(format!("expected `{open_kind:?}`"));
        }
        let open = cur.pos;
        let close = cur.dyck.match_idx[open] as usize;
        cur.pos = close + 1;
        if open + 1 == close {
            return Ok(Vec::new());
        }
        let mut acur = cur.sub_cursor(open + 1, close);
        let mut args = Vec::new();
        while !acur.is_eof() {
            let e = if acur.peek_kind() == Some(TokKind::LBrace) {
                self.parse_init_list_expr(&mut acur, known_tps)?
            } else {
                self.parse_expr_prec(&mut acur, known_tps, 2, false)?
            };
            let item = if acur.eat_ellipsis() {
                CxxCallArg::PackExpand(e)
            } else {
                CxxCallArg::Single(e)
            };
            args.push(item);
            if !acur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        Ok(args)
    }

    pub(super) fn parse_init_list_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        let lbrace = cur.pos;
        let rbrace = cur.dyck.match_idx[lbrace] as usize;
        cur.pos = rbrace + 1;
        if lbrace + 1 == rbrace {
            return Ok(CxxExpr::InitList(Vec::new()));
        }
        let mut icur = cur.sub_cursor(lbrace + 1, rbrace);
        let mut elems = Vec::new();
        while !icur.is_eof() {
            let e = if icur.peek_kind() == Some(TokKind::LBrace) {
                self.parse_init_list_expr(&mut icur, known_tps)?
            } else {
                self.parse_expr_prec(&mut icur, known_tps, 2, false)?
            };
            elems.push(e);
            if !icur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        Ok(CxxExpr::InitList(elems))
    }

    pub(super) fn parse_lambda_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        let lbr = cur.pos;
        let rbr = cur.dyck.match_idx[lbr] as usize;
        cur.pos = rbr + 1;

        let mut ccur = cur.sub_cursor(lbr + 1, rbr);
        let mut capture_default = CaptureDefault::None;
        let mut captures = Vec::new();

        if !ccur.is_eof() {
            if ccur.peek_kind() == Some(TokKind::Assign)
                && (ccur.pos + 1 == ccur.limit
                    || ccur.tokens.kinds[ccur.pos + 1] == TokKind::Comma)
            {
                capture_default = CaptureDefault::ByValue;
                ccur.advance();
                let _ = ccur.eat_kind(TokKind::Comma);
            } else if ccur.peek_kind() == Some(TokKind::Amp)
                && (ccur.pos + 1 == ccur.limit
                    || ccur.tokens.kinds[ccur.pos + 1] == TokKind::Comma)
            {
                capture_default = CaptureDefault::ByRef;
                ccur.advance();
                let _ = ccur.eat_kind(TokKind::Comma);
            }

            while !ccur.is_eof() {
                if ccur.eat_word("this") {
                    captures.push(LambdaCaptureItem::This);
                } else {
                    let is_ref = ccur.eat_kind(TokKind::Amp);
                    let cname = self.expect_ident(&mut ccur)?;
                    if ccur.eat_kind(TokKind::Assign) {
                        let expr = self.parse_expr_prec(&mut ccur, known_tps, 2, false)?;
                        captures.push(LambdaCaptureItem::Init {
                            name: cname,
                            is_ref,
                            expr,
                        });
                    } else if is_ref {
                        captures.push(LambdaCaptureItem::ByRef(cname));
                    } else {
                        captures.push(LambdaCaptureItem::ByValue(cname));
                    }
                }
                if !ccur.eat_kind(TokKind::Comma) {
                    break;
                }
            }
        }

        let mut has_host = false;
        let mut has_device = false;
        let mut is_constexpr = false;
        let mut is_mutable = false;

        let parse_lambda_quals =
            |c: &mut TokCursor<'_>, hh: &mut bool, hd: &mut bool, ce: &mut bool, mu: &mut bool| {
                loop {
                    c.skip_attributes();
                    if c.eat_kind(TokKind::KwHost) {
                        *hh = true;
                    } else if c.eat_kind(TokKind::KwDevice) {
                        *hd = true;
                    } else if c.eat_word("constexpr") {
                        *ce = true;
                    } else if c.eat_word("mutable") {
                        *mu = true;
                    } else if c.eat_word("noexcept") {
                        if c.peek_kind() == Some(TokKind::LParen) {
                            let close = c.dyck.match_idx[c.pos] as usize;
                            c.pos = close + 1;
                        }
                    } else {
                        break;
                    }
                }
            };

        parse_lambda_quals(
            cur,
            &mut has_host,
            &mut has_device,
            &mut is_constexpr,
            &mut is_mutable,
        );

        let params = if cur.peek_kind() == Some(TokKind::LParen) {
            self.parse_param_list(cur, known_tps)?
        } else {
            Vec::new()
        };

        parse_lambda_quals(
            cur,
            &mut has_host,
            &mut has_device,
            &mut is_constexpr,
            &mut is_mutable,
        );

        let ret_ty = if cur.eat_kind(TokKind::Arrow) {
            Some(self.parse_type_expr(cur, known_tps)?)
        } else {
            None
        };

        parse_lambda_quals(
            cur,
            &mut has_host,
            &mut has_device,
            &mut is_constexpr,
            &mut is_mutable,
        );

        let exec_space = if has_host && has_device {
            Some(ExecSpace::HostDevice)
        } else if has_device {
            Some(ExecSpace::Device)
        } else if has_host {
            Some(ExecSpace::Host)
        } else {
            None
        };

        let body = self.parse_brace_stmts(cur, known_tps)?;
        Ok(CxxExpr::Lambda {
            capture_default,
            captures,
            exec_space,
            is_constexpr,
            is_mutable,
            params,
            ret_ty,
            body,
        })
    }
}

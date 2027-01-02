//! C++17/20 & Single-Source CUDA Statement & Pratt Expression Parser
//! (`<<<...>>>`, `__shared__`, `asm`, Type Traits, `__integer_pack`, Folds & Lambdas).

use crate::expr_ansv::parse_int_literal;
use crate::itanium_mangle::BuiltinType;
use crate::lexer::TokKind;
use gpucc_ir::mir::ExecSpace;

use super::ast::*;
use super::cursor::*;
use super::parser_decl::{CxxParser, StorageClass};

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
            let mut probe = bcur;
            probe.skip_attributes();
            if probe.is_eof() {
                break;
            }
            if probe.eat_kind(TokKind::Semi) {
                bcur = probe;
                continue;
            }
            let s = self.parse_stmt(&mut bcur, &mut local_tps)?;
            stmts.push(s);
        }
        cur.pos = rbrace + 1;
        Ok(stmts)
    }

    // [stmt.label] Labels have a distinct function-wide namespace. Test
    // before declaration lookahead even for a known typedef or variable.
    fn take_statement_label(cur: &mut TokCursor<'_>) -> Option<String> {
        if cur.peek_kind() == Some(TokKind::Ident)
            && cur.next_kind() == Some(TokKind::Colon)
            && !matches!(cur.peek_text(), "case" | "default")
        {
            let name = cur.peek_text().to_owned();
            cur.pos += 2; // `:`, never `::`
            Some(name)
        } else {
            None
        }
    }

    pub(super) fn parse_stmt(
        &mut self,
        cur: &mut TokCursor<'_>,
        local_tps: &mut Vec<String>,
    ) -> Result<CxxStmt, String> {
        let lead_attrs = self.parse_cxx_attrs(cur, local_tps, false)?;
        if cur.eat_kind(TokKind::Semi) {
            return Ok(CxxStmt::Block(Vec::new()));
        }
        if cur.peek_kind() == Some(TokKind::LBrace) {
            let inner_tps = local_tps.clone();
            return Ok(CxxStmt::Block(self.parse_brace_stmts(cur, &inner_tps)?));
        }

        if let Some(name) = Self::take_statement_label(cur) {
            let stmt = self.parse_stmt(cur, local_tps)?;
            return Ok(CxxStmt::DeclGroup(vec![CxxStmt::Label(name), stmt]));
        }
        if cur.eat_word("goto") {
            let name = self.expect_ident(cur)?;
            cur.expect_kind(TokKind::Semi)?;
            return Ok(CxxStmt::Goto(name));
        }

        if cur.eat_word("static_assert") {
            let (cond, message) = self.parse_static_assert_tail(cur, local_tps)?;
            return Ok(CxxStmt::StaticAssert { cond, message });
        }

        if cur.eat_word("try") {
            cur.skip_attributes();
            let inner_tps = local_tps.clone();
            let try_body = self.parse_brace_stmts(cur, &inner_tps)?;
            let mut catches = Vec::new();
            while cur.eat_word("catch") {
                cur.skip_attributes();
                if cur.peek_kind() != Some(TokKind::LParen) {
                    return Err("expected `(` after `catch`".to_string());
                }
                let lp = cur.pos;
                let rp = cur.dyck.match_idx[lp] as usize;
                cur.pos = rp + 1;
                let mut ccur = cur.sub_cursor(lp + 1, rp);
                ccur.skip_attributes();
                let param = if ccur.eat_ellipsis() {
                    None
                } else {
                    let (pty, pname, _) =
                        self.parse_declarator_type_and_name(&mut ccur, local_tps, true)?;
                    Some((pty, pname))
                };
                cur.skip_attributes();
                let mut catch_tps = local_tps.clone();
                let body = self.parse_brace_stmts(cur, &catch_tps)?;
                let _ = &mut catch_tps;
                catches.push(CxxCatchClause { param, body });
            }
            if catches.is_empty() {
                return Err("expected at least one `catch` handler after `try` block".to_string());
            }
            return Ok(CxxStmt::TryCatch { try_body, catches });
        }

        if cur.eat_word("using") {
            if cur.eat_word("namespace") {
                cur.skip_attributes();
                let _target = self.parse_ns_path(cur)?;
                cur.expect_kind(TokKind::Semi)?;
                return Ok(CxxStmt::Block(Vec::new()));
            }
            let _ = cur.eat_kind(TokKind::KwTypename);
            let saved_u = *cur;
            if cur.peek_kind() == Some(TokKind::Ident) {
                let name = self.expect_ident(cur)?;
                let mut u_attrs = lead_attrs.clone();
                u_attrs.merge(self.parse_cxx_attrs(cur, local_tps, false)?);
                if cur.eat_kind(TokKind::Assign) {
                    let mut target = self.parse_type_expr(cur, local_tps)?;
                    target = peel_type_attrs(target, &mut u_attrs);
                    let _had_vec = u_attrs.vector_bytes.is_some();
                    if let Some(vb) = u_attrs.vector_bytes.take() {
                        target = CxxTypeExpr::VectorBytes {
                            elem: Box::new(target),
                            bytes: Box::new(vb),
                        };
                    }
                    cur.expect_kind(TokKind::Semi)?;
                    local_tps.push(name.clone());
                    let has_align = !u_attrs.align_specs.is_empty();
                    return Ok(CxxStmt::UsingAlias {
                        name,
                        target,
                        align_specs: u_attrs.align_specs,
                        allow_underalign: has_align || u_attrs.is_packed,
                    });
                }
            }
            *cur = saved_u;
            let path = self.parse_ns_path(cur)?;
            cur.expect_kind(TokKind::Semi)?;
            if path.len() >= 2 {
                let fn_name = path.last().unwrap().clone();
                let target_ns = path[..path.len() - 1].to_vec();
                self.using_funcs
                    .push((self.current_ns.clone(), target_ns, fn_name));
            }
            return Ok(CxxStmt::Block(Vec::new()));
        }

        if self.is_record_keyword(cur) && self.looks_like_class_def_or_fwd(cur) {
            let mut local_ns = self.current_ns.clone();
            self.anon_record_counter += 1;
            local_ns.push(format!(
                "__local_scope_{}_{}",
                self.tu_idx, self.anon_record_counter
            ));
            let saved = self.active_outer_tp_names.len();
            self.active_outer_tp_names.extend(local_tps.iter().cloned());
            let parsed_class = self.parse_class_decl_ext(cur, &local_ns, Vec::new(), lead_attrs);
            self.active_outer_tp_names.truncate(saved);
            let (cls, ate_semi) = parsed_class?;
            let short_name = cls.name.clone();
            let fq_qn = CxxQualName {
                global_root: true,
                segments: local_ns
                    .iter()
                    .cloned()
                    .chain(std::iter::once(short_name.clone()))
                    .map(|s| (s, None))
                    .collect(),
            };
            self.pending_nested_classes.push(cls);
            local_tps.push(short_name.clone());
            let alias_stmt = CxxStmt::UsingAlias {
                name: short_name,
                target: CxxTypeExpr::Named(fq_qn.clone()),
                align_specs: Vec::new(),
                allow_underalign: false,
            };
            if ate_semi {
                return Ok(alias_stmt);
            }
            let base_ty = Self::eat_cv_qualifiers(cur, CxxTypeExpr::Named(fq_qn));
            let mut group = vec![alias_stmt];
            let rest = self.finish_decl_group_tail(
                cur,
                local_tps,
                &base_ty,
                false,
                CxxVarStorage::Auto,
                &CxxParsedAttrs::default(),
            )?;
            group.extend(rest);
            return Ok(CxxStmt::DeclGroup(group));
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
            let (mut init, cond) = self.parse_selection_cond(cur, local_tps)?;
            let mut then_tps = local_tps.clone();
            let then_branch = Box::new(self.parse_stmt(cur, &mut then_tps)?);
            let else_branch = if cur.eat_kind(TokKind::KwElse) {
                let mut else_tps = local_tps.clone();
                Some(Box::new(self.parse_stmt(cur, &mut else_tps)?))
            } else {
                None
            };
            let branch = CxxStmt::If {
                is_constexpr,
                cond,
                then_branch,
                else_branch,
            };
            if init.is_empty() {
                return Ok(branch);
            }
            init.push(branch);
            return Ok(CxxStmt::Block(init));
        }

        if cur.is_word("switch") && cur.next_kind() == Some(TokKind::LParen) {
            cur.advance();
            let cond = self.parse_paren_cond(cur, local_tps)?;
            if cur.peek_kind() != Some(TokKind::LBrace) {
                return Err("`switch` body must be a `{ ... }` block".to_string());
            }
            let lb = cur.pos;
            let rb = cur.dyck.match_idx[lb] as usize;
            let mut bcur = cur.sub_cursor(lb + 1, rb);
            let mut body_tps = local_tps.clone();
            let mut body = Vec::new();
            let mut cases = Vec::new();
            let mut default_idx = None;
            while !bcur.is_eof() {
                let mut probe = bcur;
                probe.skip_attributes();
                if probe.is_eof() {
                    break;
                }
                if probe.eat_kind(TokKind::Semi) {
                    bcur = probe;
                    continue;
                }
                // A named label may be stacked immediately before a case
                // or default. Keep both destinations in the same switch body.
                if let Some(label) = Self::take_statement_label(&mut probe) {
                    body.push(CxxStmt::Label(label));
                    bcur = probe;
                    continue;
                }
                if bcur.eat_word("case") {
                    let k = self.parse_expr_prec(&mut bcur, &body_tps, 2, false)?;
                    if bcur.is_ellipsis() {
                        return Err("GNU `case lo ... hi:` ranges are not supported".to_string());
                    }
                    bcur.expect_kind(TokKind::Colon)?;
                    cases.push((k, body.len() as u32));
                    continue;
                }
                if bcur.is_word("default") && bcur.next_kind() == Some(TokKind::Colon)
                {
                    bcur.advance();
                    bcur.advance();
                    if default_idx.is_some() {
                        return Err("multiple `default:` labels in one `switch`".to_string());
                    }
                    default_idx = Some(body.len() as u32);
                    continue;
                }
                body.push(self.parse_stmt(&mut bcur, &mut body_tps)?);
            }
            cur.pos = rb + 1;
            return Ok(CxxStmt::Switch {
                cond,
                body,
                cases,
                default_idx,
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

            // Check for C++11/17/20 range-based `for (T x : range_expr) body`!
            let inner_d = cur.dyck.depth[lparen] + 1;
            let mut range_colon = None;
            for ti in (lparen + 1)..rparen {
                if cur.dyck.depth[ti] == inner_d {
                    if cur.tokens.kinds[ti] == TokKind::Semi {
                        break;
                    }
                    if cur.tokens.kinds[ti] == TokKind::Colon {
                        range_colon = Some(ti);
                        break;
                    }
                }
            }
            if let Some(colon_pos) = range_colon {
                let mut dcur = cur.sub_cursor(lparen + 1, colon_pos);
                let mut quals = self.parse_decl_quals(&mut dcur, local_tps)?;
                let base = self.parse_spec_type(&mut dcur, local_tps, &mut quals, true)?;
                let is_ce = quals.is_constexpr;
                let (elem_ty, opt_vname, _) =
                    self.apply_declarator_ops(base, &mut dcur, local_tps, true)?;
                let vname =
                    opt_vname.ok_or_else(|| "expected loop variable name in range-`for`".to_string())?;
                let mut rcur = cur.sub_cursor(colon_pos + 1, rparen);
                let range_expr = if rcur.peek_kind() == Some(TokKind::LBrace) {
                    self.parse_init_list_expr(&mut rcur, local_tps)?
                } else {
                    self.parse_expr(&mut rcur, local_tps)?
                };
                let mut for_tps = local_tps.clone();
                let user_body = self.parse_stmt(cur, &mut for_tps)?;

                let rng_name = format!("__for_rng_{lparen}");
                let it_name = format!("__for_it_{lparen}");
                let end_name = format!("__for_end_{lparen}");
                let rng_expr = CxxExpr::Name(CxxQualName::simple(rng_name.clone()));
                let it_expr = CxxExpr::Name(CxxQualName::simple(it_name.clone()));
                let end_expr = CxxExpr::Name(CxxQualName::simple(end_name.clone()));

                let rng_decl = CxxStmt::VarDecl {
                    is_constexpr: false,
                    storage: CxxVarStorage::Auto,
                    ty: CxxTypeExpr::RValueRef(Box::new(CxxTypeExpr::Auto)),
                    name: rng_name,
                    array_dims: Vec::new(),
                    align_specs: Vec::new(),
                    init: VarInit::Copy(range_expr),
                };
                let it_decl = CxxStmt::VarDecl {
                    is_constexpr: false,
                    storage: CxxVarStorage::Auto,
                    ty: CxxTypeExpr::Auto,
                    name: it_name,
                    array_dims: Vec::new(),
                    align_specs: Vec::new(),
                    init: VarInit::Copy(CxxExpr::Call {
                        callee: Box::new(CxxExpr::Member {
                            base: Box::new(rng_expr.clone()),
                            qualifier: None,
                            field: "begin".to_string(),
                            is_arrow: false,
                            template_args: None,
                            conversion_type: None,
                        }),
                        args: Vec::new(),
                    }),
                };
                let end_decl = CxxStmt::VarDecl {
                    is_constexpr: false,
                    storage: CxxVarStorage::Auto,
                    ty: CxxTypeExpr::Auto,
                    name: end_name,
                    array_dims: Vec::new(),
                    align_specs: Vec::new(),
                    init: VarInit::Copy(CxxExpr::Call {
                        callee: Box::new(CxxExpr::Member {
                            base: Box::new(rng_expr),
                            qualifier: None,
                            field: "end".to_string(),
                            is_arrow: false,
                            template_args: None,
                            conversion_type: None,
                        }),
                        args: Vec::new(),
                    }),
                };
                let elem_decl = CxxStmt::VarDecl {
                    is_constexpr: is_ce,
                    storage: CxxVarStorage::Auto,
                    ty: elem_ty,
                    name: vname,
                    array_dims: Vec::new(),
                    align_specs: Vec::new(),
                    init: VarInit::Copy(CxxExpr::Unary {
                        op: UnaryOp::Deref,
                        expr: Box::new(it_expr.clone()),
                    }),
                };
                let loop_stmt = CxxStmt::For {
                    init: None,
                    cond: Some(CxxExpr::Binary {
                        op: BinOp::Ne,
                        lhs: Box::new(it_expr.clone()),
                        rhs: Box::new(end_expr),
                    }),
                    step: Some(CxxExpr::Unary {
                        op: UnaryOp::PreInc,
                        expr: Box::new(it_expr),
                    }),
                    body: Box::new(CxxStmt::Block(vec![elem_decl, user_body])),
                };
                return Ok(CxxStmt::Block(vec![rng_decl, it_decl, end_decl, loop_stmt]));
            }

            let mut fcur = cur.sub_cursor(lparen + 1, rparen);
            let mut for_tps = local_tps.clone();
            let init = if fcur.eat_kind(TokKind::Semi) {
                None
            } else {
                let for_saved = fcur;
                let for_lead = self.parse_cxx_attrs(&mut fcur, &for_tps, false)?;
                if let Some(vd) =
                    self.try_parse_var_decl_stmt(&mut fcur, &mut for_tps, &for_lead)?
                {
                    Some(Box::new(vd))
                } else {
                    fcur = for_saved;
                    let e = self.parse_expr(&mut fcur, &for_tps)?;
                    fcur.expect_kind(TokKind::Semi)?;
                    Some(Box::new(CxxStmt::Expr(e)))
                }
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

        if let Some(vdecl) = self.try_parse_var_decl_stmt(cur, local_tps, &lead_attrs)? {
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

    /// [stmt.select] Both an init-statement and a condition-declaration
    /// live through *both* branches, but not past the selection statement.
    fn parse_selection_cond(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<(Vec<CxxStmt>, CxxExpr), String> {
        let lp = cur.pos;
        cur.expect_kind(TokKind::LParen)?;
        let rp = cur.dyck.match_idx[lp] as usize;
        let mut inner = cur.sub_cursor(lp + 1, rp);
        cur.pos = rp + 1;
        let mut init = Vec::new();
        if (lp + 1..rp).any(|i| {
            cur.tokens.kinds[i] == TokKind::Semi && cur.dyck.depth[i] == cur.dyck.depth[lp] + 1
        }) && !inner.eat_kind(TokKind::Semi) {
            init.push(self.parse_stmt(&mut inner, &mut known_tps.to_vec())?);
        }
        let mut probe = inner;
        if let Ok(mut quals) = self.parse_decl_quals(&mut probe, known_tps)
            && let Ok(base) = self.parse_spec_type(&mut probe, known_tps, &mut quals, true)
            && let Ok((ty, Some(name), false)) =
                self.apply_declarator_ops(base, &mut probe, known_tps, true)
            && matches!(probe.peek_kind(), Some(TokKind::Assign | TokKind::LBrace))
        {
            let value = if probe.eat_kind(TokKind::Assign) {
                VarInit::Copy(if probe.peek_kind() == Some(TokKind::LBrace) {
                    self.parse_init_list_expr(&mut probe, known_tps)?
                } else {
                    self.parse_expr(&mut probe, known_tps)?
                })
            } else {
                VarInit::DirectBraces(self.parse_call_args_delimited(
                    &mut probe, TokKind::LBrace, known_tps,
                )?)
            };
            let cond = CxxExpr::Name(CxxQualName::simple(name.clone()));
            init.push(CxxStmt::VarDecl {
                is_constexpr: quals.is_constexpr,
                storage: CxxVarStorage::Auto,
                ty,
                name,
                array_dims: Vec::new(),
                align_specs: Vec::new(),
                init: value,
            });
            return Ok((init, cond));
        }
        Ok((init, self.parse_expr(&mut inner, known_tps)?))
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
        known_tps: &mut Vec<String>,
        lead_attrs: &CxxParsedAttrs,
    ) -> Result<Option<CxxStmt>, String> {
        let saved = *cur;
        let mut quals = self.parse_decl_quals(cur, known_tps)?;
        let is_constexpr = quals.is_constexpr;
        let has_shared = quals.attrs.cuda.shared || lead_attrs.cuda.shared;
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
                "true"
                    | "false"
                    | "nullptr"
                    | "this"
                    | "sizeof"
                    | "alignof"
                    | "__alignof__"
                    | "operator"
                    | "new"
                    | "delete"
                    | "throw"
            ) || (cur.is_builtin_call_head()
                && TypeTraitKind::from_builtin_name(cur.peek_text()).is_some()))
        {
            *cur = saved;
            return Ok(None);
        }

        let Ok(base) = self.parse_spec_type(cur, known_tps, &mut quals, true) else {
            *cur = saved;
            return Ok(None);
        };
        let is_constexpr = quals.is_constexpr;
        let has_extern = quals.is_extern();
        let mut decl_spec_attrs = lead_attrs.clone();
        decl_spec_attrs.merge(quals.attrs);
        let has_shared = decl_spec_attrs.cuda.shared;
        let storage = if has_shared && has_extern {
            CxxVarStorage::SharedExternDynamic
        } else if has_shared {
            CxxVarStorage::SharedStatic
        } else if has_extern || quals.storage == StorageClass::Static || quals.is_thread_local {
            CxxVarStorage::NonAutomatic {
                is_extern: has_extern,
                is_thread_local: quals.is_thread_local,
            }
        } else {
            CxxVarStorage::Auto
        };
        let after_spec = *cur;
        let mut first_attrs = decl_spec_attrs.clone();
        let (mut ty, var_name) = if quals.storage != StorageClass::Typedef
            && let Ok((t, _, _)) = self.apply_declarator_ops(base.clone(), cur, known_tps, false)
            && {
                let mid = self.parse_cxx_attrs(cur, known_tps, false)?;
                first_attrs.merge(mid);
                cur.peek_kind() == Some(TokKind::Ident)
            } {
            let nm = cur.peek_text().to_string();
            cur.advance();
            first_attrs.merge(self.parse_cxx_attrs(cur, known_tps, true)?);
            (t, nm)
        } else {
            *cur = after_spec;
            first_attrs = decl_spec_attrs.clone();
            // `T (*p)...` / `T (C::*p)...`: only a declaration when `T` really names a type;
            // `ns::f(*p);` and `f(*p) = v;` are expression statements.
            if cur.peek_kind() == Some(TokKind::LParen)
                && !is_constexpr
                && quals.storage != StorageClass::Typedef
                && !self.is_known_type_strict(&base, known_tps)
            {
                *cur = saved;
                return Ok(None);
            }
            let Ok((t, Some(nm), _)) = self.apply_declarator_ops(base, cur, known_tps, true) else {
                *cur = saved;
                return Ok(None);
            };
            first_attrs.merge(self.parse_cxx_attrs(cur, known_tps, true)?);
            (t, nm)
        };
        ty = peel_type_attrs(ty, &mut first_attrs);
        if let Some(vb) = first_attrs.vector_bytes.take() {
            ty = CxxTypeExpr::VectorBytes {
                elem: Box::new(ty),
                bytes: Box::new(vb),
            };
        }

        if quals.storage == StorageClass::Typedef {
            cur.expect_kind(TokKind::Semi)?;
            known_tps.push(var_name.clone());
            return Ok(Some(CxxStmt::UsingAlias {
                name: var_name,
                target: ty,
                allow_underalign: !first_attrs.align_specs.is_empty() || first_attrs.is_packed,
                align_specs: first_attrs.align_specs,
            }));
        }

        // Bare `T x;` cannot be an expression: T may be a typedef
        // injected by the enclosing class of an out-of-line definition.
        // In contrast `a * b;` may well be an expression.
        let plausible = matches!(ty, CxxTypeExpr::Named(_))
            || self.is_plausible_decl_type(&ty, known_tps, is_constexpr);
        match cur.peek_kind() {
            Some(TokKind::Semi) => {
                if !has_shared && !plausible {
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
                    align_specs: first_attrs.align_specs,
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
                first_attrs.merge(self.parse_cxx_attrs(cur, known_tps, true)?);
                if let Some(vb) = first_attrs.vector_bytes.take() {
                    ty = CxxTypeExpr::VectorBytes {
                        elem: Box::new(ty),
                        bytes: Box::new(vb),
                    };
                }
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
                let base_ty = strip_ptr_ref_for_multi(&ty);
                let first = CxxStmt::VarDecl {
                    is_constexpr,
                    storage,
                    ty,
                    name: var_name,
                    array_dims: dims,
                    align_specs: first_attrs.align_specs,
                    init,
                };
                Ok(Some(self.finish_decl_group(
                    cur,
                    known_tps,
                    first,
                    &base_ty,
                    is_constexpr,
                    storage,
                    &decl_spec_attrs,
                )?))
            }
            Some(TokKind::Assign) => {
                cur.advance();
                let init_expr = if cur.peek_kind() == Some(TokKind::LBrace) {
                    self.parse_init_list_expr(cur, known_tps)?
                } else {
                    self.parse_expr_prec(cur, known_tps, 2, false)?
                };
                let base_ty = strip_ptr_ref_for_multi(&ty);
                let first = CxxStmt::VarDecl {
                    is_constexpr,
                    storage,
                    ty,
                    name: var_name,
                    array_dims: Vec::new(),
                    align_specs: first_attrs.align_specs,
                    init: VarInit::Copy(init_expr),
                };
                Ok(Some(self.finish_decl_group(
                    cur,
                    known_tps,
                    first,
                    &base_ty,
                    is_constexpr,
                    storage,
                    &decl_spec_attrs,
                )?))
            }
            Some(TokKind::Comma) => {
                if !has_shared && !plausible {
                    *cur = saved;
                    return Ok(None);
                }
                let base_ty = strip_ptr_ref_for_multi(&ty);
                let first = CxxStmt::VarDecl {
                    is_constexpr,
                    storage,
                    ty,
                    name: var_name,
                    array_dims: Vec::new(),
                    align_specs: first_attrs.align_specs,
                    init: VarInit::None,
                };
                Ok(Some(self.finish_decl_group(
                    cur,
                    known_tps,
                    first,
                    &base_ty,
                    is_constexpr,
                    storage,
                    &decl_spec_attrs,
                )?))
            }
            Some(TokKind::LParen) => {
                if !plausible {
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
                    if let Ok((params, _)) = self.parse_param_list_ext(&mut pprobe, known_tps)
                        && (has_extern || params.iter().all(|param| {
                            !matches!(&param.ty, CxxTypeExpr::Named(qn) if qn.segments.len() > 1)
                                || self.is_known_type_strict(&param.ty, known_tps)
                        }))
                    {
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
                                requires_clause: None,
                                linkage: crate::itanium_mangle::AbiLinkage::CxxItanium,
                                is_static: false,
                                is_constexpr: false,
                                is_const_method: false,
                                ref_qual: crate::itanium_mangle::FnRefQual::None,
                                is_c_variadic: false,
                                is_inline: false,
                                in_class: false,
                                is_explicit: false,
                                is_virtual: false,
                                is_pure_virtual: false,
                                is_override: false,
                                is_final: false,
                                is_deleted: false,
                                is_defaulted: false,
                                is_noexcept,
                                noexcept_expr: None,
                                exec_space: gpucc_ir::mir::ExecSpace::Host,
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
                let base_ty = strip_ptr_ref_for_multi(&ty);
                let first = CxxStmt::VarDecl {
                    is_constexpr,
                    storage,
                    ty,
                    name: var_name,
                    array_dims: Vec::new(),
                    align_specs: first_attrs.align_specs,
                    init: VarInit::DirectParens(args),
                };
                Ok(Some(self.finish_decl_group(
                    cur,
                    known_tps,
                    first,
                    &base_ty,
                    is_constexpr,
                    storage,
                    &decl_spec_attrs,
                )?))
            }
            Some(TokKind::LBrace) => {
                if !plausible {
                    *cur = saved;
                    return Ok(None);
                }
                let args = self.parse_call_args_delimited(cur, TokKind::LBrace, known_tps)?;
                let base_ty = strip_ptr_ref_for_multi(&ty);
                let first = CxxStmt::VarDecl {
                    is_constexpr,
                    storage,
                    ty,
                    name: var_name,
                    array_dims: Vec::new(),
                    align_specs: first_attrs.align_specs,
                    init: VarInit::DirectBraces(args),
                };
                Ok(Some(self.finish_decl_group(
                    cur,
                    known_tps,
                    first,
                    &base_ty,
                    is_constexpr,
                    storage,
                    &decl_spec_attrs,
                )?))
            }
            _ => {
                *cur = saved;
                Ok(None)
            }
        }
    }

    /// Parses the `, declarator [init]`... tail of a simple-declaration and its closing `;`.
    /// Every declarator of the group lives in the enclosing scope (`CxxStmt::DeclGroup`).
    #[allow(clippy::too_many_arguments)]
    fn finish_decl_group(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        first: CxxStmt,
        base_ty: &CxxTypeExpr,
        is_constexpr: bool,
        storage: CxxVarStorage,
        spec_attrs: &CxxParsedAttrs,
    ) -> Result<CxxStmt, String> {
        if cur.eat_kind(TokKind::Semi) {
            return Ok(first);
        }
        let mut multi = vec![first];
        if cur.eat_kind(TokKind::Comma) {
            multi.extend(self.finish_decl_group_tail(
                cur,
                known_tps,
                base_ty,
                is_constexpr,
                storage,
                spec_attrs,
            )?);
            return Ok(CxxStmt::DeclGroup(multi));
        }
        cur.expect_kind(TokKind::Semi)?;
        Ok(CxxStmt::DeclGroup(multi))
    }

    fn finish_decl_group_tail(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        base_ty: &CxxTypeExpr,
        is_constexpr: bool,
        storage: CxxVarStorage,
        spec_attrs: &CxxParsedAttrs,
    ) -> Result<Vec<CxxStmt>, String> {
        let mut multi = Vec::new();
        loop {
            let mut item_attrs = spec_attrs.clone();
            let mut item_ty = peel_type_attrs(base_ty.clone(), &mut item_attrs);
            loop {
                item_attrs.merge(self.parse_cxx_attrs(cur, known_tps, false)?);
                if cur.eat_kind(TokKind::Star) {
                    item_ty = CxxTypeExpr::Ptr(Box::new(item_ty));
                    while cur.eat_kind(TokKind::KwConst) {
                        item_ty = CxxTypeExpr::Const(Box::new(item_ty));
                    }
                } else if cur.eat_kind(TokKind::Amp) {
                    item_ty = CxxTypeExpr::LValueRef(Box::new(item_ty));
                } else if cur.eat_kind(TokKind::AmpAmp) {
                    item_ty = CxxTypeExpr::RValueRef(Box::new(item_ty));
                } else {
                    break;
                }
            }
            let name = self.expect_ident(cur)?;
            item_attrs.merge(self.parse_cxx_attrs(cur, known_tps, true)?);
            let mut array_dims = Vec::new();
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
                array_dims.push(dim_e);
            }
            item_attrs.merge(self.parse_cxx_attrs(cur, known_tps, true)?);
            if let Some(vb) = item_attrs.vector_bytes.take() {
                item_ty = CxxTypeExpr::VectorBytes {
                    elem: Box::new(item_ty),
                    bytes: Box::new(vb),
                };
            }
            let init = if cur.eat_kind(TokKind::Assign) {
                if cur.peek_kind() == Some(TokKind::LBrace) {
                    VarInit::Copy(self.parse_init_list_expr(cur, known_tps)?)
                } else {
                    VarInit::Copy(self.parse_expr_prec(cur, known_tps, 2, false)?)
                }
            } else if cur.peek_kind() == Some(TokKind::LBrace) {
                if array_dims.is_empty() {
                    VarInit::DirectBraces(self.parse_call_args_delimited(
                        cur,
                        TokKind::LBrace,
                        known_tps,
                    )?)
                } else {
                    VarInit::Copy(self.parse_init_list_expr(cur, known_tps)?)
                }
            } else if cur.peek_kind() == Some(TokKind::LParen) {
                VarInit::DirectParens(self.parse_call_args_delimited(
                    cur,
                    TokKind::LParen,
                    known_tps,
                )?)
            } else {
                VarInit::None
            };
            multi.push(CxxStmt::VarDecl {
                is_constexpr,
                storage,
                ty: item_ty,
                name,
                array_dims,
                align_specs: item_attrs.align_specs,
                init,
            });
            if !cur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        cur.expect_kind(TokKind::Semi)?;
        Ok(multi)
    }

    /// Stricter than `is_plausible_decl_type`: a qualified name must end in a registered type name.
    pub(super) fn is_known_type_strict(&self, ty: &CxxTypeExpr, known_tps: &[String]) -> bool {
        match ty {
            CxxTypeExpr::Const(inner)
            | CxxTypeExpr::Volatile(inner)
            | CxxTypeExpr::VectorBytes { elem: inner, .. }
            | CxxTypeExpr::Attributed { inner, .. } => self.is_known_type_strict(inner, known_tps),
            CxxTypeExpr::Named(qn) => {
                let (last, targs) = qn.segments.last().unwrap();
                if targs.is_some() {
                    return true;
                }
                let joined = qn
                    .segments
                    .iter()
                    .map(|(s, _)| s.as_str())
                    .collect::<Vec<_>>()
                    .join("::");
                if qn.segments.len() > 1 {
                    return self.known_type_names.contains(&joined)
                        || self
                            .known_type_names
                            .iter()
                            .any(|k| k.ends_with(&format!("::{joined}")))
                        || known_tps.iter().any(|tp| *tp == qn.segments[0].0);
                }
                self.known_type_names.contains(last)
                    || self.is_builtin_name(last)
                    || known_tps.iter().any(|tp| tp == last)
            }
            _ => true,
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
            | CxxTypeExpr::DecltypeAuto
            | CxxTypeExpr::AutoConstrained(_)
            | CxxTypeExpr::Const(_)
            | CxxTypeExpr::Volatile(_)
            | CxxTypeExpr::UnderlyingType(_)
            | CxxTypeExpr::TypeTransform { .. }
            | CxxTypeExpr::Decltype { .. }
            | CxxTypeExpr::MemberPtr { .. }
            | CxxTypeExpr::Function { .. } => true,
            CxxTypeExpr::Ptr(inner)
            | CxxTypeExpr::LValueRef(inner)
            | CxxTypeExpr::RValueRef(inner)
            | CxxTypeExpr::Array(inner, _)
            | CxxTypeExpr::PackExpand(inner)
            | CxxTypeExpr::VectorBytes { elem: inner, .. }
            | CxxTypeExpr::Attributed { inner, .. } => {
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

            // Pointer-to-member access `obj.*pm` and `ptr->*pm` (precedence 14, left-associative)
            if min_prec <= 14 && let Some(is_arrow) = Self::peek_member_ptr_access_op(cur) {
                cur.advance();
                cur.advance();
                let rhs = self.parse_expr_prec(cur, known_tps, 15, stop_at_template_gt)?;
                lhs = CxxExpr::MemberPtrAccess {
                    base: Box::new(lhs),
                    member_ptr: Box::new(rhs),
                    is_arrow,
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
        // Check C++20 three-way comparison `<=>` (`TokKind::Le` + contiguous `TokKind::Gt`)
        if !cur.split_shr
            && tk == TokKind::Le
            && cur.pos + 1 < cur.limit
            && cur.tokens.kinds[cur.pos + 1] == TokKind::Gt
            && cur.tokens.offsets[cur.pos + 1] == cur.tokens.offsets[cur.pos] + 2
        {
            return Some((BinOp::Spaceship, 10, false, 2));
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
            TokKind::Shl => (BinOp::Shl, 11, false, 1),
            TokKind::Shr => (BinOp::Shr, 11, false, 1),
            TokKind::Plus => (BinOp::Add, 12, false, 1),
            TokKind::Minus => (BinOp::Sub, 12, false, 1),
            TokKind::Star => (BinOp::Mul, 13, false, 1),
            TokKind::Slash => (BinOp::Div, 13, false, 1),
            TokKind::Percent => (BinOp::Rem, 13, false, 1),
            _ => return None,
        })
    }

    fn peek_member_ptr_access_op(cur: &TokCursor<'_>) -> Option<bool> {
        if cur.split_shr || cur.is_ellipsis() || cur.pos + 1 >= cur.limit {
            return None;
        }
        if cur.tokens.kinds[cur.pos + 1] != TokKind::Star {
            return None;
        }
        match cur.peek_kind()? {
            TokKind::Dot
                if cur.tokens.offsets[cur.pos + 1] == cur.tokens.offsets[cur.pos] + 1 =>
            {
                Some(false)
            }
            TokKind::Arrow
                if cur.tokens.offsets[cur.pos + 1] == cur.tokens.offsets[cur.pos] + 2 =>
            {
                Some(true)
            }
            _ => None,
        }
    }

    pub(super) fn parse_prefix_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        stop_at_template_gt: bool,
    ) -> Result<CxxExpr, String> {
        let _ = cur.eat_word("__extension__");

        if cur.eat_word("throw") {
            if cur.is_eof()
                || matches!(
                    cur.peek_kind(),
                    Some(
                        TokKind::Semi
                            | TokKind::Comma
                            | TokKind::RParen
                            | TokKind::RBrace
                            | TokKind::RBracket
                            | TokKind::Colon
                    )
                )
            {
                return Ok(CxxExpr::Throw(None));
            }
            let e = self.parse_expr_prec(cur, known_tps, 2, stop_at_template_gt)?;
            return Ok(CxxExpr::Throw(Some(Box::new(e))));
        }

        // `[::]new [(placement...)] Type[(args...) | {args...}]` and `[::]delete [[]]` (parsed for header/SFINAE templates)
        if cur.is_word("new")
            || (cur.peek_kind() == Some(TokKind::ColonColon)
                && cur.pos + 1 < cur.limit
                && cur.tokens.text(cur.src, cur.pos + 1) == "new")
        {
            let _ = cur.eat_kind(TokKind::ColonColon);
            cur.advance(); // `new`
            let mut place_expr: Option<CxxExpr> = None;
            if cur.peek_kind() == Some(TokKind::LParen) {
                let lp = cur.pos;
                let rp = cur.dyck.match_idx[lp] as usize;
                let mut tcur = cur.sub_cursor(lp + 1, rp);
                let is_paren_type = self
                    .parse_type_expr(&mut tcur, known_tps)
                    .is_ok_and(|ty| tcur.is_eof() && self.is_plausible_decl_type(&ty, known_tps, false));
                if !is_paren_type {
                    let p_args = self.parse_call_args_delimited(cur, TokKind::LParen, known_tps)?;
                    if let Some(CxxCallArg::Single(pe)) = p_args.into_iter().next() {
                        place_expr = Some(pe);
                    }
                }
            }
            let mut array_len: Option<Box<CxxExpr>> = None;
            let ty = if cur.peek_kind() == Some(TokKind::LParen) {
                let lp = cur.pos;
                let rp = cur.dyck.match_idx[lp] as usize;
                cur.pos = rp + 1;
                let mut tcur = cur.sub_cursor(lp + 1, rp);
                self.parse_type_expr(&mut tcur, known_tps)?
            } else {
                // new-type-id: type-specifier-seq, then `*` / `* const` declarators, then `[n]`.
                let mut t = self.parse_base_type_spec(cur, known_tps)?;
                loop {
                    if cur.eat_kind(TokKind::Star) {
                        t = CxxTypeExpr::Ptr(Box::new(t));
                    } else if cur.eat_kind(TokKind::KwConst) {
                        t = CxxTypeExpr::Const(Box::new(t));
                    } else {
                        break;
                    }
                }
                if cur.peek_kind() == Some(TokKind::LBracket) {
                    let lb = cur.pos;
                    let rb = cur.dyck.match_idx[lb] as usize;
                    let mut lcur = cur.sub_cursor(lb + 1, rb);
                    array_len = Some(Box::new(self.parse_expr(&mut lcur, known_tps)?));
                    cur.pos = rb + 1;
                    if cur.peek_kind() == Some(TokKind::LBracket) {
                        return Err("multi-dimensional `new T[a][b]` is not supported yet".to_string());
                    }
                }
                t
            };
            let (args, has_init, is_brace) = if cur.peek_kind() == Some(TokKind::LParen) {
                (self.parse_call_args_delimited(cur, TokKind::LParen, known_tps)?, true, false)
            } else if cur.peek_kind() == Some(TokKind::LBrace) {
                (self.parse_call_args_delimited(cur, TokKind::LBrace, known_tps)?, true, true)
            } else {
                (Vec::new(), false, false)
            };
            return Ok(CxxExpr::New {
                placement: place_expr.map(Box::new),
                ty,
                args,
                has_init,
                is_brace,
                array_len,
            });
        }

        if cur.is_word("delete")
            || (cur.peek_kind() == Some(TokKind::ColonColon)
                && cur.pos + 1 < cur.limit
                && cur.tokens.text(cur.src, cur.pos + 1) == "delete")
        {
            let _ = cur.eat_kind(TokKind::ColonColon);
            cur.advance(); // `delete`
            let mut is_array = false;
            if cur.peek_kind() == Some(TokKind::LBracket)
                && (cur.dyck.match_idx[cur.pos] as usize) == cur.pos + 1
            {
                is_array = true;
                cur.pos += 2;
            }
            let operand = self.parse_prefix_expr(cur, known_tps, stop_at_template_gt)?;
            return Ok(CxxExpr::Delete {
                is_array,
                expr: Box::new(operand),
            });
        }
        // C-style cast `(Type)expr`
        if cur.peek_kind() == Some(TokKind::LParen) && !cur.split_shr {
            let lparen = cur.pos;
            let rparen = cur.dyck.match_idx[lparen] as usize;
            if rparen + 1 < cur.limit && self.can_follow_c_cast(cur, rparen + 1) {
                let mut tcur = cur.sub_cursor(lparen + 1, rparen);
                if let Ok(ty) = self.parse_type_expr(&mut tcur, known_tps)
                    && tcur.is_eof()
                    && self.is_plausible_decl_type(&ty, known_tps, false)
                    // `(std::min)(x, y)` is a call, not a C-style cast.
                    && (cur.tokens.kinds[rparen + 1] != TokKind::LParen
                        || self.is_known_type_strict(&ty, known_tps))
                {
                    cur.pos = rparen + 1;
                    let operand =
                        self.parse_prefix_expr(cur, known_tps, stop_at_template_gt)?;
                    return Ok(CxxExpr::Cast {
                        kind: CastKind::Static,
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
                | TokKind::ColonColon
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
                | TokKind::PlusPlus
                | TokKind::MinusMinus
                | TokKind::KwSizeof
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
                cur.advance();
                return parse_cxx_float_lit(raw_full);
            }
            Some(TokKind::CharLit) => {
                let ch = decode_char_lit(cur.peek_text());
                cur.advance();
                return Ok(CxxExpr::CharLit(ch));
            }
            Some(TokKind::StringLit) => {
                let mut s = decode_str_lit(cur.peek_text());
                cur.advance();
                while cur.peek_kind() == Some(TokKind::StringLit) {
                    s.push_str(&decode_str_lit(cur.peek_text()));
                    cur.advance();
                }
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

        // C++20 `requires [(Params...)] { reqs...; }` expression
        if cur.eat_word("requires") {
            return self.parse_requires_expr(cur, known_tps);
        }

        // Predefined IEEE-754 `<limits>` / `<climits>` GCC compiler macro fallbacks
        if cur.peek_kind() == Some(TokKind::Ident)
            && !cur.split_shr
            && let Some(limit_lit) = lookup_builtin_gcc_limit_macro(cur.peek_text())
        {
            cur.advance();
            return Ok(limit_lit);
        }

        // Compiler type-trait builtins (`__is_same`, `__is_trivial`, `__is_constructible`, ...)
        if cur.is_builtin_call_head()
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

        // `__builtin_offsetof(Type, member.sub[idx]...)` (`<cstddef>` `offsetof(T, m)` in C++)
        if cur.eat_word("__builtin_offsetof") {
            if cur.peek_kind() != Some(TokKind::LParen) {
                return Err("expected `(` after `__builtin_offsetof`".to_string());
            }
            let lp = cur.pos;
            let rp = cur.dyck.match_idx[lp] as usize;
            cur.pos = rp + 1;
            let inner_d = cur.dyck.depth[lp] + 1;
            let comma_pos = ((lp + 1)..rp)
                .find(|&k| cur.dyck.depth[k] == inner_d && cur.tokens.kinds[k] == TokKind::Comma)
                .ok_or_else(|| "`__builtin_offsetof` expects `(type, member)`".to_string())?;
            let mut tcur = cur.sub_cursor(lp + 1, comma_pos);
            let ty = self.parse_type_expr(&mut tcur, known_tps)?;
            if !tcur.is_eof() {
                return Err("unexpected tokens after type in `__builtin_offsetof`".to_string());
            }
            let mut dcur = cur.sub_cursor(comma_pos + 1, rp);
            let first_field = self.expect_ident(&mut dcur)?;
            let mut steps = vec![CxxOffsetofStep::Field(first_field)];
            while !dcur.is_eof() {
                if dcur.eat_kind(TokKind::Dot) {
                    steps.push(CxxOffsetofStep::Field(self.expect_ident(&mut dcur)?));
                } else if dcur.peek_kind() == Some(TokKind::LBracket) {
                    let lb = dcur.pos;
                    let rb = dcur.dyck.match_idx[lb] as usize;
                    let mut icur = dcur.sub_cursor(lb + 1, rb);
                    dcur.pos = rb + 1;
                    let idx_e = self.parse_expr(&mut icur, known_tps)?;
                    steps.push(CxxOffsetofStep::Index(Box::new(idx_e)));
                } else {
                    return Err(format!(
                        "unexpected token `{}` in `__builtin_offsetof` designator",
                        dcur.peek_text()
                    ));
                }
            }
            return Ok(CxxExpr::Offsetof {
                ty: Box::new(ty),
                steps,
            });
        }

        // C++ named casts: `static_cast<T>(e)`, `reinterpret_cast<T>(e)`, `const_cast<T>(e)`, `dynamic_cast<T>(e)`
        if cur.is_word("static_cast")
            || cur.is_word("reinterpret_cast")
            || cur.is_word("const_cast")
            || cur.is_word("dynamic_cast")
        {
            let kind = match cur.peek_text() {
                "static_cast" => CastKind::Static,
                "reinterpret_cast" => CastKind::Reinterpret,
                _ => CastKind::Other,
            };
            cur.advance();
            cur.expect_kind(TokKind::Lt)?;
            let ty = self.parse_type_expr(cur, known_tps)?;
            cur.consume_template_gt()?;
            let inner = self.parse_paren_cond(cur, known_tps)?;
            return Ok(CxxExpr::Cast {
                kind,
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
                        kind: CastKind::Static,
                        ty: CxxTypeExpr::Builtin(bty),
                        expr: Box::new(CxxExpr::IntLit {
                            val: 0,
                            builtin: bty,
                        }),
                    });
                }
                let e = self.parse_paren_cond(cur, known_tps)?;
                return Ok(CxxExpr::Cast {
                    kind: CastKind::Static,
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
                    kind: CastKind::Static,
                    ty: CxxTypeExpr::Builtin(bty),
                    expr: Box::new(e),
                });
            }
            return Err(format!("unexpected builtin type `{bty:?}` in expression"));
        }

        // `typename T::type{...}` / `typename T::type(...)`: functional cast to a dependent type.
        if cur.eat_kind(TokKind::KwTypename) {
            let tqn = self.parse_qual_name_in_type(cur, known_tps)?;
            let (open, is_brace) = match cur.peek_kind() {
                Some(TokKind::LBrace) => (TokKind::LBrace, true),
                Some(TokKind::LParen) => (TokKind::LParen, false),
                _ => return Err("expected `(` or `{` after `typename T::type` in expression".to_string()),
            };
            let args = self.parse_call_args_delimited(cur, open, known_tps)?;
            return Ok(CxxExpr::Construct {
                ty: CxxTypeExpr::Named(tqn),
                args,
                is_brace,
            });
        }

        // Qualified/unqualified identifier, pack indexing `Pack...[idx]`, temporary construction `Type{...}`, or variable/fn reference!
        let qname = self.parse_qual_name(cur, known_tps)?;
        if qname.as_single_ident().is_some()
            && cur.is_ellipsis()
            && cur.pos + 3 < cur.limit
            && cur.tokens.kinds[cur.pos + 3] == TokKind::LBracket
        {
            let pack_name = qname.segments[0].0.clone();
            cur.eat_ellipsis();
            let lb = cur.pos;
            let rb = cur.dyck.match_idx[lb] as usize;
            cur.pos = rb + 1;
            let mut icur = cur.sub_cursor(lb + 1, rb);
            let idx = self.parse_expr(&mut icur, known_tps)?;
            return Ok(CxxExpr::PackIndex {
                pack_name,
                index: Box::new(idx),
            });
        }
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
                Some(tk @ (TokKind::Dot | TokKind::Arrow))
                    if (tk == TokKind::Arrow || !cur.is_ellipsis())
                        && Self::peek_member_ptr_access_op(cur).is_none() =>
                {
                    let is_arrow = tk == TokKind::Arrow;
                    cur.advance();
                    let _ = cur.eat_kind(TokKind::KwTemplate);
                    base = self.parse_member_expr(base, is_arrow, cur, known_tps)?;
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

    fn parse_member_expr(
        &mut self,
        base: CxxExpr,
        is_arrow: bool,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        let global_root = cur.eat_kind(TokKind::ColonColon);
        let mut segments = Vec::new();
        let mut conversion_type = None;
        let (field, template_args) = loop {
            let _ = cur.eat_kind(TokKind::KwTemplate);
            if cur.eat_kind(TokKind::Tilde) {
                let dtor_name = if self.is_builtin_type_start(cur) {
                    format!("{:?}", self.parse_builtin_type(cur)?)
                } else if cur.is_word("decltype") || cur.is_word("__decltype") {
                    cur.advance();
                    if cur.peek_kind() == Some(TokKind::LParen) {
                        let rb = cur.dyck.match_idx[cur.pos] as usize;
                        cur.pos = rb + 1;
                    }
                    "decltype".to_string()
                } else {
                    let nm = self.expect_ident(cur)?;
                    self.try_expr_template_args(cur, &nm, known_tps);
                    nm
                };
                break (format!("~{dtor_name}"), None);
            }
            if cur.is_word("operator") {
                let mut probe = *cur;
                if let Ok((name, _)) = self.parse_func_or_operator_unqualified_name(&mut probe) {
                    *cur = probe;
                    let args = self.try_expr_template_args(cur, &name, known_tps);
                    break (name, args);
                }
                cur.advance();
                conversion_type = Some(Box::new(self.parse_conversion_type_id(cur, known_tps)?));
                if cur.peek_kind() != Some(TokKind::LParen)
                    || cur.next_kind() != Some(TokKind::RParen)
                {
                    return Err("expected `()` after conversion-type-id".into());
                }
                break ("operator_conv".into(), None);
            }
            let seg = self.expect_ident(cur)?;
            let args = self.try_expr_template_args(cur, &seg, known_tps);
            if !cur.eat_kind(TokKind::ColonColon) {
                break (seg, args);
            }
            segments.push((seg, args));
        };
        let qualifier = (!segments.is_empty()).then_some(CxxQualName {
            global_root,
            segments,
        });
        Ok(CxxExpr::Member {
            base: Box::new(base),
            qualifier,
            field,
            is_arrow,
            template_args,
            conversion_type,
        })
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
            let item = if icur.eat_ellipsis() {
                CxxExpr::PackExpand(Box::new(e))
            } else {
                e
            };
            elems.push(item);
            if !icur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        Ok(CxxExpr::InitList(elems))
    }

    pub(super) fn parse_requires_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        cur.skip_attributes();
        let params = if cur.peek_kind() == Some(TokKind::LParen) {
            self.parse_param_list(cur, known_tps)?
        } else {
            Vec::new()
        };
        cur.skip_attributes();
        if cur.peek_kind() != Some(TokKind::LBrace) {
            return Err("expected `{` opening `requires` expression body".to_string());
        }
        let lb = cur.pos;
        let rb = cur.dyck.match_idx[lb] as usize;
        cur.pos = rb + 1;
        let mut rcur = cur.sub_cursor(lb + 1, rb);
        let mut reqs = Vec::new();
        while !rcur.is_eof() {
            rcur.skip_attributes();
            if rcur.is_eof() {
                break;
            }
            if rcur.eat_kind(TokKind::Semi) {
                continue;
            }
            if rcur.peek_kind() == Some(TokKind::LBrace) {
                let elb = rcur.pos;
                let erb = rcur.dyck.match_idx[elb] as usize;
                rcur.pos = erb + 1;
                let mut ecur = rcur.sub_cursor(elb + 1, erb);
                let expr = self.parse_expr(&mut ecur, known_tps)?;
                let is_noexcept = rcur.eat_word("noexcept") || rcur.eat_word("__noexcept");
                let ret_constraint = if rcur.eat_kind(TokKind::Arrow) {
                    Some(self.parse_type_expr(&mut rcur, known_tps)?)
                } else {
                    None
                };
                rcur.expect_kind(TokKind::Semi)?;
                reqs.push(RequiresItem::Compound {
                    expr,
                    is_noexcept,
                    ret_constraint,
                });
            } else if rcur.eat_word("requires") {
                let c = self.parse_expr(&mut rcur, known_tps)?;
                rcur.expect_kind(TokKind::Semi)?;
                reqs.push(RequiresItem::Nested(c));
            } else if rcur.peek_kind() == Some(TokKind::KwTypename) {
                let ty = self.parse_type_expr(&mut rcur, known_tps)?;
                rcur.expect_kind(TokKind::Semi)?;
                reqs.push(RequiresItem::Type(ty));
            } else {
                let e = self.parse_expr(&mut rcur, known_tps)?;
                rcur.expect_kind(TokKind::Semi)?;
                reqs.push(RequiresItem::Simple(e));
            }
        }
        Ok(CxxExpr::Requires { params, reqs })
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

fn parse_cxx_float_lit(raw_full: &str) -> Result<CxxExpr, String> {
    let clean = crate::expr_ansv::strip_float_digit_separators(raw_full)?;
    let lower = clean.to_ascii_lowercase();
    let (core, is_f32) = if let Some(s) = lower.strip_suffix("f128") {
        (s, false)
    } else if let Some(s) = lower.strip_suffix("f64x") {
        (s, false)
    } else if let Some(s) = lower.strip_suffix("f32x") {
        (s, false)
    } else if let Some(s) = lower.strip_suffix("f64") {
        (s, false)
    } else if let Some(s) = lower.strip_suffix("f32") {
        (s, true)
    } else if let Some(s) = lower.strip_suffix("f16") {
        (s, true)
    } else if let Some(s) = lower.strip_suffix("bf16") {
        (s, true)
    } else if let Some(s) = lower.strip_suffix('f') {
        (s, true)
    } else if let Some(s) = lower.strip_suffix(['l', 'q']) {
        (s, false)
    } else {
        (lower.as_str(), false)
    };

    let v64 = if let Some(hex_body) = core.strip_prefix("0x") {
        parse_hex_float_f64(hex_body)?
    } else {
        core.parse::<f64>()
            .map_err(|e| format!("invalid floating literal `{raw_full}`: {e}"))?
    };

    if is_f32 {
        Ok(CxxExpr::FloatLit(v64 as f32))
    } else {
        Ok(CxxExpr::Float64Lit(v64))
    }
}

fn parse_hex_float_f64(hex_body: &str) -> Result<f64, String> {
    let (mant_str, exp_str) = match hex_body.split_once('p') {
        Some((m, e)) => (m, e),
        None => (hex_body, "0"),
    };
    let exp2: i32 = exp_str.parse::<i32>().unwrap_or(0);
    let (int_part, frac_part) = match mant_str.split_once('.') {
        Some((i, f)) => (i, f),
        None => (mant_str, ""),
    };
    let mut mant = 0.0f64;
    for ch in int_part.chars() {
        let d = ch
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex float `{hex_body}`"))?;
        mant = mant * 16.0 + f64::from(d);
    }
    let mut scale = 1.0 / 16.0;
    for ch in frac_part.chars() {
        let d = ch
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex float `{hex_body}`"))?;
        mant += f64::from(d) * scale;
        scale /= 16.0;
    }
    Ok(mant * 2.0f64.powi(exp2))
}

fn lookup_builtin_gcc_limit_macro(name: &str) -> Option<CxxExpr> {
    let i32_lit = |v: i128| CxxExpr::IntLit {
        val: v,
        builtin: BuiltinType::Int,
    };
    Some(match name {
        "__CHAR_BIT__" => i32_lit(8),
        "__SCHAR_MAX__" => i32_lit(127),
        "__SHRT_MAX__" => i32_lit(32767),
        "__INT_MAX__" => i32_lit(2_147_483_647),
        "__LONG_MAX__" | "__LONG_LONG_MAX__" | "__PTRDIFF_MAX__" => CxxExpr::IntLit {
            val: i128::from(i64::MAX),
            builtin: BuiltinType::Long,
        },
        "__SIZE_MAX__" => CxxExpr::IntLit {
            val: i128::from(u64::MAX),
            builtin: BuiltinType::ULong,
        },
        "__WCHAR_MAX__" => i32_lit(2_147_483_647),
        "__WCHAR_MIN__" => i32_lit(-2_147_483_648),
        // IEEE-754 binary32 (`float`)
        "__FLT_MANT_DIG__" => i32_lit(24),
        "__FLT_DIG__" => i32_lit(6),
        "__FLT_DECIMAL_DIG__" => i32_lit(9),
        "__FLT_RADIX__" => i32_lit(2),
        "__FLT_MIN_EXP__" => i32_lit(-125),
        "__FLT_MIN_10_EXP__" => i32_lit(-37),
        "__FLT_MAX_EXP__" => i32_lit(128),
        "__FLT_MAX_10_EXP__" => i32_lit(38),
        "__FLT_HAS_DENORM__" | "__FLT_HAS_INFINITY__" | "__FLT_HAS_QUIET_NAN__" => i32_lit(1),
        "__FLT_IS_IEC_60559__" => i32_lit(1),
        "__FLT_MAX__" => CxxExpr::FloatLit(f32::MAX),
        "__FLT_MIN__" | "__FLT_NORM_MAX__" => CxxExpr::FloatLit(f32::MIN_POSITIVE),
        "__FLT_EPSILON__" => CxxExpr::FloatLit(f32::EPSILON),
        "__FLT_DENORM_MIN__" => CxxExpr::FloatLit(f32::from_bits(1)),
        // IEEE-754 binary64 (`double`) and `long double` (mapped to `f64` in HIR)
        "__DBL_MANT_DIG__" | "__LDBL_MANT_DIG__" => i32_lit(53),
        "__DBL_DIG__" | "__LDBL_DIG__" => i32_lit(15),
        "__DBL_DECIMAL_DIG__" | "__LDBL_DECIMAL_DIG__" | "__DECIMAL_DIG__" => i32_lit(17),
        "__DBL_MIN_EXP__" | "__LDBL_MIN_EXP__" => i32_lit(-1021),
        "__DBL_MIN_10_EXP__" | "__LDBL_MIN_10_EXP__" => i32_lit(-307),
        "__DBL_MAX_EXP__" | "__LDBL_MAX_EXP__" => i32_lit(1024),
        "__DBL_MAX_10_EXP__" | "__LDBL_MAX_10_EXP__" => i32_lit(308),
        "__DBL_HAS_DENORM__"
        | "__DBL_HAS_INFINITY__"
        | "__DBL_HAS_QUIET_NAN__"
        | "__DBL_IS_IEC_60559__"
        | "__LDBL_HAS_DENORM__"
        | "__LDBL_HAS_INFINITY__"
        | "__LDBL_HAS_QUIET_NAN__"
        | "__LDBL_IS_IEC_60559__" => i32_lit(1),
        "__DBL_MAX__" | "__LDBL_MAX__" => CxxExpr::Float64Lit(f64::MAX),
        "__DBL_MIN__" | "__LDBL_MIN__" | "__DBL_NORM_MAX__" | "__LDBL_NORM_MAX__" => {
            CxxExpr::Float64Lit(f64::MIN_POSITIVE)
        }
        "__DBL_EPSILON__" | "__LDBL_EPSILON__" => CxxExpr::Float64Lit(f64::EPSILON),
        "__DBL_DENORM_MIN__" | "__LDBL_DENORM_MIN__" => CxxExpr::Float64Lit(f64::from_bits(1)),
        _ => return None,
    })
}

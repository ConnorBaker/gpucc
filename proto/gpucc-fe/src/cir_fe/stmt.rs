use super::*;

impl<B: ComputeBackend> Parser<'_, B> {
    fn scope_stmt(&mut self, out: &[StmtId], cleanups: &[CleanupAction], i: usize) -> StmtId {
        let body = self.a.push_stmt_slice(out);
        let cleanups = self.a.push_cleanup_slice(cleanups);
        self.a.push_stmt(S::Scope { body, cleanups }, self.span(i))
    }
    pub(super) fn block(
        &mut self,
        i: &mut usize,
        end: usize,
        stmt_expr: bool,
    ) -> Result<(StmtId, Option<ExprId>)> {
        let start = *i;
        self.expect(start, "{")?;
        let close = self.close(start, end)?;
        *i += 1;
        self.scopes.push(Scope::default());
        let mut stmts = vec![];
        while *i < close {
            if self.decl_start(*i) {
                self.declaration(i, close, &mut stmts)?;
            } else {
                stmts.push(self.statement(i, close)?);
            }
        }
        if *i != close {
            return Err(self.err(*i, "expected end of block"));
        }
        let result = if stmt_expr
            && let Some(&last) = stmts.last()
            && let S::Expr(e) = self.a.stmt(last).kind
        {
            stmts.pop();
            Some(e)
        } else {
            None
        };
        let scope = self.scopes.pop().unwrap();
        let body = self.scope_stmt(&stmts, &scope.cleanups, start);
        *i += 1;
        Ok((body, result))
    }
    fn condition(&mut self, lo: usize, hi: usize) -> Result<ExprId> {
        let value = self.expr(lo, hi)?;
        if matches!(
            self.kind(self.a.expr(value).ty),
            T::Array { .. } | T::Func(_)
        ) {
            return self.check(value, Types::BOOL);
        }
        if !self.t.is_scalar(self.a.expr(value).ty) {
            return Err(self.err(lo, "expected scalar condition"));
        }
        if matches!(
            self.t.unqualified(self.a.expr(value).ty),
            Types::I128 | Types::U128 | Types::F80_X87 | Types::F128
        ) {
            return self.check(value, Types::BOOL);
        }
        Ok(value)
    }
    fn paren_condition(&mut self, i: &mut usize, end: usize) -> Result<ExprId> {
        self.expect(*i, "(")?;
        let close = self.close(*i, end)?;
        let e = self.condition(*i + 1, close)?;
        *i = close + 1;
        Ok(e)
    }
    fn statement(&mut self, i: &mut usize, end: usize) -> Result<StmtId> {
        let at = *i;
        self.enter(at)?;
        let s = self.statement_inner(i, end)?;
        self.nesting -= 1;
        Ok(s)
    }
    fn statement_inner(&mut self, i: &mut usize, end: usize) -> Result<StmtId> {
        let at = *i;
        if at >= end {
            return Err(self.err(at, "expected statement"));
        }
        if self.word(at) == "{" {
            return Ok(self.block(i, end, false)?.0);
        }
        if self.word(at) == ";" {
            *i += 1;
            return Ok(self.scope_stmt(&[], &[], at));
        }
        *i += 1;
        let kind = match self.word(at) {
            "if" => {
                let cond = self.paren_condition(i, end)?;
                let then_branch = self.statement(i, end)?;
                let else_branch = if *i < end && self.word(*i) == "else" {
                    *i += 1;
                    Some(self.statement(i, end)?)
                } else {
                    None
                };
                S::If {
                    cond,
                    then_branch,
                    else_branch,
                }
            }
            "while" => {
                let cond = self.paren_condition(i, end)?;
                self.loops += 1;
                let body = self.statement(i, end)?;
                self.loops -= 1;
                S::While {
                    cond,
                    body,
                    is_do_while: false,
                }
            }
            "do" => {
                self.loops += 1;
                let body = self.statement(i, end)?;
                self.loops -= 1;
                self.expect(*i, "while")?;
                *i += 1;
                let cond = self.paren_condition(i, end)?;
                self.expect(*i, ";")?;
                *i += 1;
                S::While {
                    cond,
                    body,
                    is_do_while: true,
                }
            }
            "for" => {
                self.expect(*i, "(")?;
                let close = self.close(*i, end)?;
                *i += 1;
                self.scopes.push(Scope::default());
                let mut initial = vec![];
                if self.decl_start(*i) {
                    self.declaration(i, close, &mut initial)?;
                } else if self.word(*i) == ";" {
                    *i += 1;
                } else {
                    initial.push(self.statement(i, close)?);
                }
                let init = match initial.as_slice() {
                    [] => None,
                    [id] => Some(*id),
                    _ => Some(self.scope_stmt(&initial, &[], at)),
                };
                let semi = self.until(*i, close, &[";"]);
                if semi == close {
                    return Err(self.err(semi, "expected `;` in loop"));
                }
                let cond = if *i == semi {
                    None
                } else {
                    Some(self.condition(*i, semi)?)
                };
                let step = if semi + 1 == close {
                    None
                } else {
                    Some(self.expr(semi + 1, close)?)
                };
                *i = close + 1;
                self.loops += 1;
                let body = self.statement(i, end)?;
                self.loops -= 1;
                let loop_stmt = self.a.push_stmt(
                    S::For {
                        init,
                        cond,
                        step,
                        body,
                    },
                    self.span(at),
                );
                let scope = self.scopes.pop().unwrap();
                return Ok(self.scope_stmt(&[loop_stmt], &scope.cleanups, at));
            }
            "switch" => return self.switch(i, end, at),
            "break" | "continue" => {
                if self.loops == 0 && (self.switches == 0 || self.word(at) == "continue") {
                    return Err(self.err(at, "invalid control transfer outside loop or switch"));
                }
                self.expect(*i, ";")?;
                *i += 1;
                if self.word(at) == "break" {
                    S::Break
                } else {
                    S::Continue
                }
            }
            "return" => {
                let semi = self.until(*i, end, &[";"]);
                self.expect(semi, ";")?;
                let ty = self
                    .current
                    .ok_or_else(|| self.err(at, "return outside function"))?
                    .1;
                let e = if *i == semi {
                    None
                } else {
                    let e = self.build(*i, semi)?;
                    Some(if matches!(self.kind(ty), T::Enum(_)) {
                        let c = self.cast(e, ty, at)?;
                        self.synth(c)?
                    } else {
                        self.check(e, ty)?
                    })
                };
                *i = semi + 1;
                S::Return(e)
            }
            _ => {
                let semi = self.until(at, end, &[";"]);
                self.expect(semi, ";")?;
                let e = self.expr(at, semi)?;
                *i = semi + 1;
                S::Expr(e)
            }
        };
        Ok(self.a.push_stmt(kind, self.span(at)))
    }
    fn switch(&mut self, i: &mut usize, end: usize, at: usize) -> Result<StmtId> {
        let cond = self.paren_condition(i, end)?;
        if !self.t.is_integral_or_unscoped_enum(self.a.expr(cond).ty) {
            return Err(self.err(at, "switch needs an integer"));
        }
        let (mut tc, a) = self.checker();
        let ty = tc.integer_promote_expr_type(a, cond, a.expr(cond).ty);
        let cond = tc.check(a, cond, ty).map_err(|err| self.err(at, err))?;
        self.expect(*i, "{")?;
        let close = self.close(*i, end)?;
        *i += 1;
        self.scopes.push(Scope::default());
        self.switches += 1;
        let mut arms = vec![];
        let mut seen = std::collections::BTreeMap::new();
        let mut has_default = false;
        let mut ranges = vec![];
        while *i < close {
            let case = *i;
            let range = match self.word(*i) {
                "default" => {
                    *i += 1;
                    None
                }
                "case" => {
                    let split = self.until(*i + 1, close, &[":", "..."]);
                    let lo = self.constant(*i + 1, split)?;
                    *i = split;
                    let hi = if self.word(split) == "..." {
                        *i = self.until(split + 1, close, &[":"]);
                        self.constant(split + 1, *i)?
                    } else {
                        lo
                    };
                    if hi < lo {
                        return Err(self.err(case, "empty case range"));
                    }
                    Some((lo, hi))
                }
                _ => return Err(self.err(*i, "expected `case` or `default`")),
            };
            self.expect(*i, ":")?;
            *i += 1;
            let mut items = vec![];
            while *i < close && !matches!(self.word(*i), "case" | "default") {
                if self.decl_start(*i) {
                    self.declaration(i, close, &mut items)?;
                } else {
                    items.push(self.statement(i, close)?);
                }
            }
            let value = if let Some((lo, hi)) = range {
                if seen
                    .range(..=hi)
                    .next_back()
                    .is_some_and(|(_, prev)| *prev >= lo)
                {
                    return Err(self.err(case, "overlapping switch cases"));
                }
                seen.insert(lo, hi);
                if lo != hi {
                    ranges.push((lo, hi));
                }
                Some(lo)
            } else {
                if has_default {
                    return Err(self.err(case, "duplicate default"));
                }
                has_default = true;
                None
            };
            arms.push(SwitchCase {
                value,
                body: self.a.push_stmt_slice(&items),
            });
        }
        *i += 1;
        // A GNU range is one switch label, not O(hi-lo) labels. Map all
        // values in the range to its lower endpoint in a local temporary;
        // this preserves evaluation count, fall-through, break and continue.
        let cond = if ranges.is_empty() {
            cond
        } else {
            let tmp_var = self.a.fresh_temp_var("switch", ty, self.span(at));
            let value = self.raw(E::VarRef(tmp_var), at);
            let mut statements = vec![];
            for (lo, hi) in ranges {
                let lo = self.a.int_lit(lo, ty, self.span(at));
                let hi = self.a.int_lit(hi, ty, self.span(at));
                let ge = self.bin(Op::Ge, value, lo, at);
                let le = self.bin(Op::Le, value, hi, at);
                let test = self.bin(Op::LogicalAnd, ge, le, at);
                let store = self.raw(
                    E::Assign {
                        op: AssignOp::Assign,
                        lhs: value,
                        rhs: lo,
                    },
                    at,
                );
                let then_branch = self.a.push_stmt(S::Expr(store), self.span(at));
                statements.push(self.a.push_stmt(
                    S::If {
                        cond: test,
                        then_branch,
                        else_branch: None,
                    },
                    self.span(at),
                ));
            }
            let body = self.scope_stmt(&statements, &[], at);
            let body = self.raw(
                E::StmtExpr {
                    body,
                    result: Some(value),
                },
                at,
            );
            let id = self.raw(
                E::LetTmp {
                    tmp_var,
                    init: cond,
                    body,
                },
                at,
            );
            self.synth(id)?
        };
        self.switches -= 1;
        let cases = self.a.push_switch_cases(&arms);
        let stmt = self.a.push_stmt(S::Switch { cond, cases }, self.span(at));
        let scope = self.scopes.pop().unwrap();
        Ok(self.scope_stmt(&[stmt], &scope.cleanups, at))
    }
}

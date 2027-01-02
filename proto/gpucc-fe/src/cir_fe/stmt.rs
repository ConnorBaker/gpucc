use super::*;
use gpucc_ir::lower_cir::{cir_goto, cir_label};

pub(super) struct Switch {
    ty: Ty,
    labels: Vec<(StmtId, usize, Option<i128>)>,
    seen: std::collections::BTreeMap<i128, i128>,
    default: bool,
    vm_depth: usize,
}

impl<B: ComputeBackend> Parser<'_, B> {
    pub(super) fn scope_stmt(
        &mut self,
        out: &[StmtId],
        cleanups: &[CleanupAction],
        i: usize,
    ) -> StmtId {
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
        let depth = self.active_vm.len();
        let mut stmts = vec![];
        while *i < close {
            if matches!(self.word(*i), "case" | "default") {
                stmts.push(self.case_label(i, close)?);
            } else if self.named_label(*i) {
                // A standalone label targets the following position, even at
                // block end, before a declaration, or shadowing a typedef.
                stmts.push(self.label(i)?);
            } else if self.decl_start(*i) {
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
        self.active_vm.truncate(depth);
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
    fn named_label(&self, i: usize) -> bool {
        self.ident(i) && self.word(i + 1) == ":"
    }
    fn label(&mut self, i: &mut usize) -> Result<StmtId> {
        let name = self.word(*i).to_owned();
        let label = self.a.intern_str(&name);
        if self.labels.insert(label, self.active_vm.clone()).is_some() {
            return Err(self.err(*i, format!("duplicate label `{name}`")));
        }
        let span = self.span(*i);
        *i += 2;
        Ok(cir_label(&mut self.a, &name, span))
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
        if matches!(self.word(at), "case" | "default") || self.named_label(at) {
            let label = if self.named_label(at) {
                self.label(i)?
            } else {
                self.case_label(i, end)?
            };
            if *i == end {
                return Ok(label);
            }
            let stmt = self.statement(i, end)?;
            return Ok(self.scope_stmt(&[label, stmt], &[], at));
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
            "asm" | "__asm" | "__asm__" => return self.inline_asm(at, i, end),
            "goto" => {
                if self.word(*i) == "*" {
                    return Err(self.err(*i, "computed goto is not supported"));
                }
                if !self.ident(*i) {
                    return Err(self.err(*i, "expected label after goto"));
                }
                let name = self.word(*i).to_owned();
                let target = self.a.intern_str(&name);
                self.gotos.push((target, at, self.active_vm.clone()));
                self.expect(*i + 1, ";")?;
                *i += 2;
                S::Goto { target }
            }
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
                let depth = self.active_vm.len();
                let mut initial = vec![];
                if self.decl_start(*i) {
                    self.declaration(i, close, &mut initial)?;
                } else if self.word(*i) == ";" {
                    *i += 1;
                } else {
                    initial.push(self.statement(i, close)?);
                }
                // Keep all init declarators alive until the for scope ends;
                // a nested scope here would run VLA/attribute cleanups too soon.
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
                        init: None,
                        cond,
                        step,
                        body,
                    },
                    self.span(at),
                );
                self.active_vm.truncate(depth);
                let scope = self.scopes.pop().unwrap();
                initial.push(loop_stmt);
                return Ok(self.scope_stmt(&initial, &scope.cleanups, at));
            }
            "switch" => return self.switch(i, end, at),
            "break" | "continue" => {
                if self.loops == 0 && (self.switches.is_empty() || self.word(at) == "continue") {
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
    fn case_value(&mut self, lo: usize, hi: usize, ty: Ty) -> Result<i128> {
        if ty != Types::U128 {
            return self.constant(lo, hi);
        }
        let value = self.expr(lo, hi)?;
        if !self.t.is_integral_or_unscoped_enum(self.a.expr(value).ty) {
            return Err(self.err(lo, "case needs an integer constant"));
        }
        let value = self.check(value, ty)?;
        let bits = CirConstEval::new(&self.t, &self.a)
            .eval_expr(value)
            .map_err(|err| self.err(lo, err))?
            .raw_bits()
            .ok_or("invalid case value")?;
        Ok(bits as i128)
    }
    fn case_label(&mut self, i: &mut usize, end: usize) -> Result<StmtId> {
        let at = *i;
        let switch = self
            .switches
            .last()
            .ok_or_else(|| self.err(at, "case outside switch"))?;
        if self.active_vm.len() != switch.vm_depth {
            return Err(self.err(at, "switch enters a variably modified declaration's scope"));
        }
        let ty = switch.ty;
        let T::Int { bits, signed } = self.kind(ty) else {
            return Err(self.err(at, "invalid switch type"));
        };
        // C17 6.8.4.2: convert *before* duplicate detection, e.g. -1 and
        // UINT_MAX denote the same label under an unsigned int control.
        let convert = |v: i128| {
            let shift = 128 - bits;
            if signed {
                (v << shift) >> shift
            } else {
                (((v as u128) << shift) >> shift) as i128
            }
        };
        *i += 1;
        let value = if self.word(at) == "default" {
            if std::mem::replace(&mut self.switches.last_mut().unwrap().default, true) {
                return Err(self.err(at, "duplicate default"));
            }
            None
        } else {
            let split = self.until(*i, end, &[":", "..."]);
            let lo = convert(self.case_value(*i, split, ty)?);
            *i = split;
            let hi = if self.word(split) == "..." {
                *i = self.until(split + 1, end, &[":"]);
                convert(self.case_value(split + 1, *i, ty)?)
            } else {
                lo
            };
            // Bias unsigned 128-bit keys so interval ordering is unsigned,
            // while keeping the exact source bits for generated comparisons.
            let bias = if ty == Types::U128 { i128::MIN } else { 0 };
            if (hi ^ bias) < (lo ^ bias) {
                return Err(self.err(at, "empty case range"));
            }
            let seen = &mut self.switches.last_mut().unwrap().seen;
            if seen
                .range(..=hi ^ bias)
                .next_back()
                .is_some_and(|(_, prev)| *prev ^ bias >= lo ^ bias)
            {
                return Err(self.err(at, "overlapping switch cases"));
            }
            seen.insert(lo ^ bias, hi);
            Some(lo)
        };
        self.expect(*i, ":")?;
        *i += 1;
        let span = self.span(at);
        let label = cir_label(&mut self.a, &format!(".case.{at}"), span);
        self.switches
            .last_mut()
            .unwrap()
            .labels
            .push((label, at, value));
        Ok(label)
    }
    fn switch(&mut self, i: &mut usize, end: usize, at: usize) -> Result<StmtId> {
        // A switch expression undergoes integer promotions, *not* the
        // truth conversion performed by if/while (including for TImode).
        self.expect(*i, "(")?;
        let close = self.close(*i, end)?;
        let cond = self.expr(*i + 1, close)?;
        *i = close + 1;
        if !self.t.is_integral_or_unscoped_enum(self.a.expr(cond).ty) {
            return Err(self.err(at, "switch needs an integer"));
        }
        let (mut tc, a) = self.checker();
        let ty = tc.integer_promote_expr_type(a, cond, a.expr(cond).ty);
        let cond = tc.check(a, cond, ty).map_err(|err| self.err(at, err))?;
        self.switches.push(Switch {
            ty,
            labels: vec![],
            seen: Default::default(),
            default: false,
            vm_depth: self.active_vm.len(),
        });
        let compound = self.word(*i) == "{";
        let body = self.statement(i, end)?;
        let Switch { labels, seen, .. } = self.switches.pop().unwrap();
        let wide = self.t.size_of(ty) > 8;
        let mut arms = vec![];
        let mut cleanups = CleanupSlice::EMPTY;
        // Keep ordinary switches structured (including for CirConstEval).
        // A nested case can enter a loop or either branch of an if. Dispatch
        // those arms to actual CIR labels without cloning the body, preserving
        // the innermost break/continue targets and fallthrough (Duff's device).
        if compound
            && let S::Scope {
                body: stmts,
                cleanups: actions,
            } = self.a.stmt(body).kind
        {
            let stmts = self.a.get_stmt_slice(stmts).to_vec();
            let mut cursor = 0;
            for (idx, &(_, _, value)) in labels.iter().enumerate() {
                if stmts.get(cursor) != Some(&labels[idx].0) {
                    break;
                }
                cursor += 1;
                let start = cursor;
                let next = labels.get(idx + 1).map(|l| l.0);
                while cursor < stmts.len() && Some(stmts[cursor]) != next {
                    cursor += 1;
                }
                arms.push(SwitchCase {
                    value,
                    body: self.a.push_stmt_slice(&stmts[start..cursor]),
                });
            }
            if arms.len() == labels.len() {
                cleanups = actions;
            }
        }
        if arms.len() != labels.len() {
            arms.clear();
            for (idx, &(_, pos, value)) in labels.iter().enumerate() {
                let span = self.span(pos);
                let branch = cir_goto(&mut self.a, &format!(".case.{pos}"), span);
                // Place the source body after the last unconditional branch,
                // still inside the switch so a break exits it normally.
                let code = [branch, body];
                let len = if idx + 1 == labels.len() { 2 } else { 1 };
                arms.push(SwitchCase {
                    value,
                    body: self.a.push_stmt_slice(&code[..len]),
                });
            }
        }
        // MIR dispatch keys are at most 64 bits. Preserve all 128 input
        // bits in comparisons, map matches (including GNU ranges) to arm
        // ordinals and evaluate the original control exactly once.
        let cond = if !wide && seen.iter().all(|(lo, hi)| lo == hi) {
            cond
        } else {
            let span = self.span(at);
            let tmp_var = self.a.fresh_temp_var("switch", ty, span);
            let value = self.raw(E::VarRef(tmp_var), at);
            let key = self.a.fresh_temp_var("arm", Types::I32, span);
            let none = self.int(-1, at);
            let mut statements = vec![self.a.push_stmt(
                S::VarDecl {
                    var: key,
                    init: Some(none),
                },
                span,
            )];
            let result = self.raw(E::VarRef(key), at);
            for (idx, arm) in arms.iter_mut().enumerate() {
                let Some(lo) = arm.value else { continue };
                let hi = seen[&(if ty == Types::U128 {
                    lo ^ i128::MIN
                } else {
                    lo
                })];
                let low = self.a.int_lit(lo, ty, span);
                let test = if lo == hi {
                    self.bin(Op::Eq, value, low, at)
                } else {
                    let high = self.a.int_lit(hi, ty, span);
                    let ge = self.bin(Op::Ge, value, low, at);
                    let le = self.bin(Op::Le, value, high, at);
                    self.bin(Op::LogicalAnd, ge, le, at)
                };
                arm.value = Some(idx as i128);
                let index = self.int(idx as i128, at);
                let store = self.raw(
                    E::Assign {
                        op: AssignOp::Assign,
                        lhs: result,
                        rhs: index,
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
                    result: Some(result),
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
        let cases = self.a.push_switch_cases(&arms);
        let stmt = self.a.push_stmt(S::Switch { cond, cases }, self.span(at));
        let body = self.a.push_stmt_slice(&[stmt]);
        Ok(self.a.push_stmt(S::Scope { body, cleanups }, self.span(at)))
    }
}

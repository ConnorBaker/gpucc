//! GNU asm uses ParseWave delimiter indices even inside operand expressions.
//! The preprocessing boundary resolves symbolic operands to their ordinals.
use super::*;
use gpucc_preproc::norm::decode_c_string_literal;

impl<B: ComputeBackend> Parser<'_, B> {
    fn asm_string(&self, pos: &mut usize, end: usize) -> Result<String> {
        let start = *pos;
        let mut text = String::new();
        while *pos < end && self.v.tokens[*pos].kind == k::STRING {
            text.push_str(&decode_c_string_literal(self.word(*pos)));
            *pos += 1;
        }
        if start == *pos || text.contains('\0') {
            return Err(self.err(start, "expected asm string literal"));
        }
        Ok(text)
    }

    pub(super) fn inline_asm(&mut self, at: usize, i: &mut usize, end: usize) -> Result<StmtId> {
        let mut is_volatile = false;
        while *i < end {
            match self.word(*i) {
                "volatile" | "__volatile__" | "__volatile" => is_volatile = true,
                "inline" | "__inline__" | "__inline" => (),
                "goto" => return Err(self.err(*i, "unsupported asm goto")),
                _ => break,
            }
            *i += 1;
        }
        self.expect(*i, "(")?;
        let close = self.close(*i, end)?;
        let mut pos = *i + 1;
        let text = self.asm_string(&mut pos, close)?;
        let template = self.a.intern_str(&text);
        let mut args = [vec![], vec![]];
        let mut clobbers = vec![];
        let mut section = 0;
        while pos < close {
            let colons = self.word(pos);
            if !matches!(colons, ":" | "::") || section + colons.len() > 3 {
                return Err(self.err(pos, "expected asm operand separator"));
            }
            section += colons.len();
            pos += 1;
            let next = self.until(pos, close, &[":", "::"]);
            if next > pos && self.word(next - 1) == "," {
                return Err(self.err(next - 1, "missing asm operand"));
            }
            for (mut lo, hi) in self.parts(pos, next) {
                let text = self.asm_string(&mut lo, hi)?;
                let constraint = self.a.intern_str(&text);
                if section == 3 {
                    if lo != hi {
                        return Err(self.err(lo, "unexpected token after clobber"));
                    }
                    clobbers.push(constraint);
                } else {
                    self.expect(lo, "(")?;
                    if self.close(lo, hi)? + 1 != hi {
                        return Err(self.err(lo, "malformed asm operand"));
                    }
                    let expr = self.expr(lo + 1, hi - 1)?;
                    // Check immediacy before the optimizer can drop a comma
                    // operand, a volatile read or a call returning a constant.
                    if section == 2
                        && matches!(text.as_str(), "i" | "n" | "I" | "J" | "K" | "L" | "M" | "N")
                        && (!self.t.is_integral_or_unscoped_enum(self.a.expr(expr).ty)
                            || expr_has_side_effects(&self.a, &self.t, expr)
                            || CirConstEval::new(&self.t, &self.a).eval_expr(expr).is_err())
                    {
                        return Err(
                            self.err(lo, "immediate asm constraint requires a constant integer")
                        );
                    }
                    args[section - 1].push(AsmOperand { constraint, expr });
                }
            }
            pos = next;
        }
        self.expect(close + 1, ";")?;
        *i = close + 2;
        let outputs = self.a.push_asm_operands(&args[0]);
        let inputs = self.a.push_asm_operands(&args[1]);
        let clobbers = self.a.push_str_slice(&clobbers);
        let stmt = self.a.push_stmt(
            S::InlineAsm {
                template,
                is_volatile: is_volatile || args[0].is_empty(),
                outputs,
                inputs,
                clobbers,
            },
            self.span(at),
        );
        let (mut tc, a) = self.checker();
        tc.check_stmt(a, stmt).map_err(|e| self.err(at, e))?;
        Ok(stmt)
    }
}

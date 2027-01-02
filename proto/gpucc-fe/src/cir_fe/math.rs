//! Type-generic math and nontrapping IEEE predicates. No runtime floating
//! comparison is used, not even x == x, which can trap for signaling NaNs.
use super::*;

impl<B: ComputeBackend> Parser<'_, B> {
    pub(super) fn fp_predicate(
        &mut self,
        name: &str,
        parts: &[(usize, usize)],
        at: usize,
    ) -> Result<ExprId> {
        let classify = name == "fpclassify";
        if parts.len() != if classify { 6 } else { 1 } {
            return Err(self.err(at, "invalid floating predicate arity"));
        }
        let (lo, hi) = parts[parts.len() - 1];
        let value = self.expr(lo, hi)?;
        // Suffixed builtins have a fixed prototype, unlike the generic
        // forms. Convert at the call boundary, never via a comparison.
        let value = match name {
            "isnanf" | "isinff" | "isfinitef" | "finitef" | "signbitf" => {
                self.check(value, Types::F32)?
            }
            "isnanl" | "isinfl" | "isfinitel" | "finitel" | "signbitl" => {
                let t = self.t.long_double_ty();
                self.check(value, t)?
            }
            "finite" => self.check(value, Types::F64)?,
            _ => value,
        };
        let ty = self.t.unqualified(self.a.expr(value).ty);
        let T::Float { bits, .. } = self.kind(ty) else {
            return Err(self.err(lo, "floating argument required"));
        };
        let op = if classify {
            FpTest::Class
        } else if name == "isinf_sign" {
            FpTest::InfSign
        } else if name.starts_with("isinf") {
            FpTest::Infinite
        } else if name.starts_with("isnan") {
            FpTest::Nan
        } else if name.starts_with("signbit") {
            FpTest::Sign
        } else if name == "isnormal" {
            FpTest::Normal
        } else {
            FpTest::Finite
        };
        let test = self.intrinsic(BuiltinId::FpTest { op, bits }, &[value], Types::I32, at);
        let constant = if expr_has_side_effects(&self.a, &self.t, value) {
            None
        } else {
            CirConstEval::new(&self.t, &self.a)
                .eval_expr(test)
                .ok()
                .and_then(|v| v.as_i128())
        };
        if !classify {
            return Ok(if let Some(n) = constant {
                self.int(n, at)
            } else {
                test
            });
        }
        let mut results = Vec::new();
        for &(lo, hi) in &parts[..5] {
            let e = self.expr(lo, hi)?;
            results.push(self.check(e, Types::I32)?);
        }
        if let Some(n) = constant {
            return Ok(results[n as usize]);
        }
        let tmp_var = self.a.fresh_temp_var("fpclass", Types::I32, self.span(at));
        let key = self.raw(E::VarRef(tmp_var), at);
        let mut body = results[4];
        for n in (0..4).rev() {
            let case = self.int(n as i128, at);
            let cond = self.bin(Op::Eq, key, case, at);
            body = self.raw(
                E::Select {
                    cond,
                    then_expr: results[n],
                    else_expr: body,
                },
                at,
            );
        }
        Ok(self.raw(
            E::LetTmp {
                tmp_var,
                init: test,
                body,
            },
            at,
        ))
    }

    pub(super) fn tgmath(&mut self, parts: &[(usize, usize)], at: usize) -> Result<ExprId> {
        // Function designators are unevaluated. Their common arity gives
        // the split even when the actual arguments are themselves names.
        let mut candidates = vec![];
        let mut arity = None;
        for (n, &(mut lo, mut hi)) in parts.iter().enumerate() {
            if arity.is_some_and(|k| n + k == parts.len()) {
                break;
            }
            while lo < hi && self.word(lo) == "(" && self.close(lo, hi)? == hi - 1 {
                lo += 1;
                hi -= 1;
            }
            if self.word(lo) == "&" {
                lo += 1;
            }
            if hi != lo + 1 {
                break;
            }
            let Some(Binding::Global(id)) = self.lookup(self.word(lo)) else {
                break;
            };
            let CirDecl::Function { sig, .. } = *self.a.decl(id) else {
                break;
            };
            let sig = self.t.func_sig(sig);
            if sig.is_variadic
                || arity
                    .replace(sig.params.len())
                    .is_some_and(|k| k != sig.params.len())
            {
                return Err(self.err(lo, "inconsistent tgmath signatures"));
            }
            candidates.push((id, sig.params.clone()));
        }
        let Some(arity) = arity else {
            return Err(self.err(at, "expected tgmath function designators"));
        };
        if candidates.len() < 2 || candidates.len() + arity != parts.len() {
            return Err(self.err(at, "invalid tgmath candidates or arity"));
        }
        let mut args = vec![];
        let mut want_complex = false;
        let mut precision = 32;
        let mut varying = vec![];
        for (i, &(lo, hi)) in parts[candidates.len()..].iter().enumerate() {
            let e = self.expr(lo, hi)?;
            args.push(e);
            if candidates.iter().all(|(_, p)| p[i] == candidates[0].1[i]) {
                continue;
            }
            let ty = self.a.expr(e).ty;
            want_complex |= self.t.is_complex(ty);
            let elem = self.t.complex_element_ty(ty).unwrap_or(ty);
            let bits = match self.kind(elem) {
                T::Float { bits, .. } => bits,
                _ if self.t.is_integral_or_unscoped_enum(elem) => 64,
                _ => return Err(self.err(lo, "expected arithmetic tgmath argument")),
            };
            precision = precision.max(bits);
            varying.push(i);
        }
        if varying.is_empty() {
            return Err(self.err(at, "no type-generic parameter"));
        }
        let have_real = candidates
            .iter()
            .any(|(_, p)| !self.t.is_complex(p[varying[0]]));
        let &(id, _) = candidates
            .iter()
            .find(|(_, p)| {
                varying.iter().all(|&i| {
                    let param = p[i];
                    let elem = self.t.complex_element_ty(param).unwrap_or(param);
                    matches!(self.kind(elem),T::Float{bits,..} if bits==precision)
                        && self.t.is_complex(param) == (want_complex || !have_real)
                })
            })
            .ok_or_else(|| self.err(at, "no matching tgmath function"))?;
        let CirDecl::Function { name, sig, .. } = *self.a.decl(id) else {
            unreachable!()
        };
        let name = self.a.get_str(name);
        if args.len() == 1
            && matches!(
                name,
                "creal"
                    | "crealf"
                    | "creall"
                    | "cimag"
                    | "cimagf"
                    | "cimagl"
                    | "conj"
                    | "conjf"
                    | "conjl"
            )
        {
            let op = if name.starts_with("creal") {
                U::ComplexReal
            } else if name.starts_with("cimag") {
                U::ComplexImag
            } else {
                U::ComplexConj
            };
            let operand = self.check(args[0], self.t.func_sig(sig).params[0])?;
            return Ok(self.raw(E::Unary { op, operand }, at));
        }
        let callee = self.raw(E::GlobalRef(id), at);
        let args = self.a.push_expr_slice(&args);
        Ok(self.raw(E::Call { callee, args }, at))
    }
}

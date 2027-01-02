//! Standard library builtins. A nonconstant operation uses the real LP64
//! prototype, including size_t and pointer returns (never implicit int).
use super::*;

impl<B: ComputeBackend> Parser<'_, B> {
    fn known_bytes(&self, e: ExprId) -> Option<&[u8]> {
        let CirConstVal::StringLit(lit, off) =
            CirConstEval::new(&self.t, &self.a).eval_expr(e).ok()?
        else {
            return None;
        };
        self.a.get_bytes(lit).get(usize::try_from(off).ok()?..)
    }
    fn object_bytes(&self, mut id: ExprId, subobject: bool) -> Option<u64> {
        // Walk back to the base before clamping: (&a[4] - 2) still
        // points inside a, even though the first offset seen is negative.
        let mut offset = 0i128;
        let mut addressed = false;
        loop {
            let expr = self.a.expr(id);
            match expr.kind {
                E::Cast { src, .. } => id = src,
                E::Unary {
                    op: U::AddrOf,
                    operand,
                } => {
                    addressed = true;
                    id = operand;
                }
                E::Unary {
                    op: U::Deref,
                    operand,
                } if addressed => {
                    addressed = false;
                    id = operand;
                }
                E::Binary {
                    op: Op::Add | Op::Sub,
                    lhs,
                    rhs,
                }
                | E::Subscript {
                    base: lhs,
                    index: rhs,
                } => {
                    let (p, n) = if self.pointee(self.a.expr(lhs).ty).is_some() {
                        (lhs, rhs)
                    } else {
                        (rhs, lhs)
                    };
                    let n = CirConstEval::new(&self.t, &self.a)
                        .eval_expr(n)
                        .ok()?
                        .as_i128()?;
                    let stride = self.t.size_of(self.pointee(self.a.expr(p).ty)?).max(1);
                    let delta = i128::from(stride).checked_mul(n)?;
                    offset = if matches!(expr.kind, E::Binary { op: Op::Sub, .. }) {
                        offset.checked_sub(delta)?
                    } else {
                        offset.checked_add(delta)?
                    };
                    id = p;
                    addressed = false;
                }
                E::MemberAccess {
                    base,
                    record,
                    field_idx,
                    is_arrow,
                } if !subobject => {
                    offset = offset.checked_add(i128::from(
                        self.t.record_layout(record)?.fields[field_idx as usize].byte_offset,
                    ))?;
                    id = base;
                    addressed = !is_arrow;
                }
                E::VarRef(v) if self.vla_sizes.contains_key(&v) => return None,
                _ if self.t.is_complete(expr.ty)
                    && (addressed || matches!(self.kind(expr.ty), T::Array { .. })) =>
                {
                    return Some(
                        self.t
                            .size_of(expr.ty)
                            .saturating_sub(offset.try_into().unwrap_or(u64::MAX)),
                    );
                }
                _ => return None,
            }
        }
    }
    pub(super) fn libc_builtin(
        &mut self,
        name: &str,
        parts: &[(usize, usize)],
        at: usize,
    ) -> Result<ExprId> {
        let vp = self.t.intern_ptr(Types::VOID);
        let cp = self.t.intern_ptr(self.t.plain_char_ty());
        let size = Types::U64;
        let int = Types::I32;
        let (ret, params): (Ty, &[Ty]) = match name {
            "object_size" => {
                let &[(lo, hi), (a, b)] = parts else {
                    return Err(self.err(at, "object_size requires two arguments"));
                };
                let arg = self.expr(lo, hi)?;
                let mode = self.constant(a, b)?;
                if !(0..=3).contains(&mode) {
                    return Err(self.err(a, "object_size mode must be in 0..3"));
                }
                let value = if expr_has_side_effects(&self.a, &self.t, arg) {
                    None
                } else {
                    self.object_bytes(arg, mode & 1 != 0)
                };
                let value = value.unwrap_or(if mode < 2 { u64::MAX } else { 0 });
                return Ok(self.a.uint_lit(value.into(), size, self.span(at)));
            }
            "memcmp" => (int, &[vp, vp, size]),
            "strlen" => (size, &[cp]),
            "strcmp" => (int, &[cp, cp]),
            "strncmp" => (int, &[cp, cp, size]),
            "strcpy" => (cp, &[cp, cp]),
            "strncpy" => (cp, &[cp, cp, size]),
            "strchr" | "strrchr" => (cp, &[cp, int]),
            "malloc" => (vp, &[size]),
            "calloc" => (vp, &[size, size]),
            "realloc" => (vp, &[vp, size]),
            "free" => (Types::VOID, &[vp]),
            "abort" => (Types::VOID, &[]),
            "exit" => (Types::VOID, &[int]),
            "__clear_cache" | "clear_cache" => (Types::VOID, &[vp, vp]),
            _ => unreachable!(),
        };
        if params.len() != parts.len() {
            return Err(self.err(at, format!("wrong number of arguments to {name}")));
        }
        let mut args = Vec::with_capacity(parts.len());
        for (&(lo, hi), &param) in parts.iter().zip(params) {
            let e = self.expr(lo, hi)?;
            let arg = if self.t.is_pointer(param) {
                self.cast(e, param, lo)?
            } else {
                self.check(e, param)?
            };
            args.push(arg);
        }
        if matches!(name, "clear_cache" | "__clear_cache") {
            if self.opts.target == TargetArch::X86_64 {
                // Coherent I/D caches; still evaluate both arguments once.
                let seq = self.bin(Op::Comma, args[0], args[1], at);
                return self.cast(seq, Types::VOID, at);
            }
            return Ok(self.custom("__clear_cache", &args, ret, at));
        }
        if !args.is_empty()
            && args
                .iter()
                .all(|&e| !expr_has_side_effects(&self.a, &self.t, e))
            && let Some(a) = self.known_bytes(args[0])
        {
            let integer = |idx: usize| {
                CirConstEval::new(&self.t, &self.a)
                    .eval_expr(args[idx])
                    .ok()?
                    .as_i128()
            };
            let c_len = |s: &[u8]| s.iter().position(|&c| c == 0).unwrap_or(s.len());
            match name {
                "strlen" => return Ok(self.a.uint_lit(c_len(a) as u128, size, self.span(at))),
                "strchr" | "strrchr" if let Some(ch) = integer(1) => {
                    let mut bytes = a.iter().take(c_len(a) + 1);
                    let pos = if name == "strchr" {
                        bytes.position(|&b| b == ch as u8)
                    } else {
                        bytes.rposition(|&b| b == ch as u8)
                    };
                    if let Some(pos) = pos {
                        let off = self.a.uint_lit(pos as u128, size, self.span(at));
                        return Ok(self.bin(Op::Add, args[0], off, at));
                    }
                    return Ok(self.a.uint_lit(0, cp, self.span(at)));
                }
                "strcmp" | "strncmp" | "memcmp" if let Some(b) = self.known_bytes(args[1]) => {
                    let n = if name == "strcmp" {
                        Some(usize::MAX)
                    } else {
                        integer(2).and_then(|n| usize::try_from(n).ok())
                    };
                    if let Some(n) = n
                        && (name != "memcmp" || a.len().min(b.len()) >= n)
                    {
                        let mut diff = 0;
                        for (&x, &y) in a.iter().zip(b).take(n) {
                            diff = i128::from(x) - i128::from(y);
                            if diff != 0 || name != "memcmp" && x == 0 {
                                break;
                            }
                        }
                        return Ok(self.int(diff, at));
                    }
                }
                _ => (),
            }
        }
        Ok(self.custom(name, &args, ret, at))
    }
}

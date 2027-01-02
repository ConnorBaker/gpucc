use super::*;
use BuiltinId as Builtin;

impl<B: ComputeBackend> Parser<'_, B> {
    pub(super) fn bin(&mut self, op: Op, lhs: ExprId, rhs: ExprId, at: usize) -> ExprId {
        self.raw(E::Binary { op, lhs, rhs }, at)
    }
    pub(super) fn intrinsic(&mut self, b: BuiltinId, args: &[ExprId], ty: Ty, at: usize) -> ExprId {
        let args = self.a.push_expr_slice(args);
        self.value(E::Builtin(b, args), ty, at)
    }
    pub(super) fn custom(&mut self, name: &str, args: &[ExprId], ty: Ty, at: usize) -> ExprId {
        let sym = self.a.intern_str(name);
        self.intrinsic(Builtin::Custom(sym), args, ty, at)
    }
    fn offset_of(&mut self, mut ty: Ty, mut i: usize, end: usize) -> Result<ExprId> {
        let start = i;
        let mut off = 0u64;
        while i < end {
            if self.word(i) == "[" {
                let close = self.close(i, end)?;
                let index = u64::try_from(self.constant(i + 1, close)?)
                    .map_err(|_| self.err(i, "negative index"))?;
                ty = self
                    .pointee(ty)
                    .ok_or_else(|| self.err(i, "expected array"))?;
                off = off
                    .checked_add(
                        index
                            .checked_mul(self.t.size_of(ty))
                            .ok_or("offset overflow")?,
                    )
                    .ok_or("offset overflow")?;
                i = close + 1;
            } else {
                if i != start {
                    self.expect(i, ".")?;
                    i += 1;
                }
                for (r, m) in self.member_path(ty, i)? {
                    let Member::Field(f) = m else {
                        return Err(self.err(i, "offsetof on bitfield"));
                    };
                    let field = &self.t.record_layout(r).unwrap().fields[f as usize];
                    off = off
                        .checked_add(field.byte_offset)
                        .ok_or("offset overflow")?;
                    ty = field.ty;
                }
                i += 1;
            }
        }
        Ok(self.a.uint_lit(off.into(), Types::U64, self.span(start)))
    }
    fn generic(&mut self, parts: &[(usize, usize)], at: usize) -> Result<ExprId> {
        let Some((&(lo, hi), arms)) = parts.split_first() else {
            return Err(self.err(at, "missing generic argument"));
        };
        let control = self.expr(lo, hi)?;
        let ty = self.ty(control)?;
        let ty = match self.kind(ty) {
            T::Array { elem, .. } => self.t.intern_ptr(elem),
            T::Func(_) => self.t.intern_ptr(ty),
            _ => self.t.unqualified(ty),
        };
        let mut selected = None;
        let mut fallback = None;
        let mut seen = FxHashSet::default();
        for &(start, end) in arms {
            let colon = self.until(start, end, &[":"]);
            if colon == end {
                return Err(self.err(start, "missing association value"));
            }
            let value = (colon + 1, end);
            if self.word(start) == "default" {
                if fallback.replace(value).is_some() {
                    return Err(self.err(start, "duplicate default association"));
                }
            } else {
                let candidate = self.type_name(start, colon)?;
                if !seen.insert(candidate) {
                    return Err(self.err(start, "duplicate association"));
                }
                if ty == candidate {
                    selected = Some(value);
                }
            }
        }
        let (lo, hi) = selected
            .or(fallback)
            .ok_or_else(|| self.err(at, "no matching generic association"))?;
        self.build(lo, hi)
    }
    pub(super) fn builtin(&mut self, at: usize, close: usize) -> Result<Option<ExprId>> {
        let w = self.word(at);
        if !w.starts_with("__")
            && matches!(self.lookup(w), Some(Binding::Local(_) | Binding::Global(_)))
        {
            return Ok(None);
        }
        if !(w.starts_with("__builtin_")
            || w.starts_with("__atomic_")
            || w.starts_with("__sync_")
            || matches!(
                w,
                "_Generic"
                    | "offsetof"
                    | "va_start"
                    | "va_end"
                    | "va_arg"
                    | "va_copy"
                    | "__va_copy"
                    | "creal"
                    | "crealf"
                    | "creall"
                    | "cimag"
                    | "cimagf"
                    | "cimagl"
                    | "conj"
                    | "conjf"
                    | "conjl"
                    | "memcpy"
                    | "memmove"
                    | "memset"
                    | "fabs"
                    | "fabsf"
                    | "sqrt"
                    | "sqrtf"
                    | "fma"
                    | "fmaf"
            ))
        {
            return Ok(None);
        }
        let name = w.strip_prefix("__builtin_").unwrap_or(w).to_string();
        let name = name.as_str();
        let parts = self.parts(at + 2, close);
        let arg = |n: usize| {
            parts.get(n).copied().ok_or_else(|| {
                format!(
                    "missing argument to {name} at byte {}",
                    self.v.tokens[at].offset
                )
            })
        };
        let result = match name {
            "_Generic" => self.generic(&parts, at)?,
            "types_compatible_p" => {
                let (a, b) = arg(0)?;
                let (c, d) = arg(1)?;
                let lhs = self.type_name(a, b)?;
                let rhs = self.type_name(c, d)?;
                self.int(
                    (self.t.unqualified(lhs) == self.t.unqualified(rhs)).into(),
                    at,
                )
            }
            "choose_expr" => {
                let (lo, hi) = arg(0)?;
                let (lo, hi) = arg(if self.constant(lo, hi)? != 0 { 1 } else { 2 })?;
                self.build(lo, hi)?
            }
            "constant_p" => {
                let (lo, hi) = arg(0)?;
                let expr = self.expr(lo, hi)?;
                let probe = self.intrinsic(Builtin::ConstantP, &[expr], Types::I32, at);
                let v = CirConstEval::new(&self.t, &self.a)
                    .eval_expr(probe)
                    .map_err(|e| self.err(at, e))?;
                self.int(v.as_i128().unwrap_or(0), at)
            }
            "offsetof" => {
                let (a, b) = arg(0)?;
                let (c, d) = arg(1)?;
                let ty = self.type_name(a, b)?;
                self.offset_of(ty, c, d)?
            }
            "va_arg" => {
                let (a, b) = arg(0)?;
                let (c, d) = arg(1)?;
                let list = self.expr(a, b)?;
                let ty = self.type_name(c, d)?;
                self.va_arg(list, ty, at)?
            }
            "va_start" | "c23_va_start" | "va_copy" | "__va_copy" | "va_end" => {
                let (lo, hi) = arg(0)?;
                let list = self.expr(lo, hi)?;
                let ptr = self.va_pointer(list, at)?;
                match name {
                    "va_copy" | "__va_copy" => {
                        let (lo, hi) = arg(1)?;
                        let other = self.expr(lo, hi)?;
                        let src = self.va_pointer(other, at)?;
                        let l = self.raw(
                            E::Unary {
                                op: U::Deref,
                                operand: ptr,
                            },
                            at,
                        );
                        let r = self.raw(
                            E::Unary {
                                op: U::Deref,
                                operand: src,
                            },
                            at,
                        );
                        let copy = self.raw(
                            E::Assign {
                                op: AssignOp::Assign,
                                lhs: l,
                                rhs: r,
                            },
                            at,
                        );
                        self.cast(copy, Types::VOID, at)?
                    }
                    "va_end" => self.cast(ptr, Types::VOID, at)?,
                    _ => self.custom("__gpucc_va_start", &[ptr], Types::VOID, at),
                }
            }
            "shufflevector" => {
                let (a, b) = arg(0)?;
                let (c, d) = arg(1)?;
                let lhs = self.build(a, b)?;
                let rhs = self.build(c, d)?;
                let mut mask = vec![];
                for &(lo, hi) in &parts[2..] {
                    mask.push(
                        self.constant(lo, hi)?
                            .try_into()
                            .map_err(|_| self.err(lo, "invalid lane"))?,
                    );
                }
                let mask = self.a.push_shuffle_mask(&mask);
                self.raw(E::VectorShuffle { lhs, rhs, mask }, at)
            }
            "assume_aligned" | "expect" | "expect_with_probability" => {
                let (a, b) = arg(0)?;
                let e = self.build(a, b)?;
                if name == "assume_aligned" {
                    let ptr = self.t.intern_ptr(Types::VOID);
                    self.cast(e, ptr, at)?
                } else {
                    let x = self.check(e, Types::I64)?;
                    let (lo, hi) = arg(1)?;
                    let expected = self.expr(lo, hi)?;
                    let expected = self.check(expected, Types::I64)?;
                    self.intrinsic(Builtin::Expect, &[x, expected], Types::I64, at)
                }
            }
            "assume" | "prefetch" => {
                let zero = self.int(0, at);
                self.cast(zero, Types::VOID, at)?
            }
            "unreachable" | "trap" if self.opts.target != TargetArch::Ptx => {
                self.custom(".cir.trap", &[], Types::VOID, at)
            }
            "unreachable" | "trap" | "abort" => self.custom("abort", &[], Types::VOID, at),
            "inf" | "inff" | "infl" | "huge_val" | "huge_valf" | "huge_vall" | "nan" | "nanf"
            | "nanl" | "nans" | "nansf" | "nansl" => {
                let nan = name.starts_with("nan");
                let ty = if matches!(name, "inff" | "huge_valf" | "nanf" | "nansf") {
                    Types::F32
                } else if matches!(name, "infl" | "huge_vall" | "nanl" | "nansl") {
                    self.t.long_double_ty()
                } else {
                    Types::F64
                };
                let bits = match ty {
                    Types::F128 => (0x7fffu128 << 112) | ((nan as u128) << 111),
                    Types::F80_X87 => (0x7fffu128 << 64) | (1 << 63) | ((nan as u128) << 62),
                    Types::F32 => if nan { f32::NAN } else { f32::INFINITY }.to_bits().into(),
                    _ => if nan { f64::NAN } else { f64::INFINITY }.to_bits().into(),
                };
                self.value(E::FloatLit(bits), ty, at)
            }
            "creal" | "crealf" | "creall" | "cimag" | "cimagf" | "cimagl" | "conj" | "conjf"
            | "conjl" => {
                let (lo, hi) = arg(0)?;
                let e = self.build(lo, hi)?;
                let (bits, fmt) = if name.ends_with('f') {
                    (32, FloatFormat::Ieee)
                } else if matches!(name, "creall" | "cimagl" | "conjl") {
                    self.t.layout_config().long_double
                } else {
                    (64, FloatFormat::Ieee)
                };
                let ty = self.t.intern_complex(bits, fmt);
                let operand = self.check(e, ty)?;
                let op = if name.starts_with("creal") {
                    U::ComplexReal
                } else if name.starts_with("cimag") {
                    U::ComplexImag
                } else {
                    U::ComplexConj
                };
                self.raw(E::Unary { op, operand }, at)
            }
            "complex" => {
                let (a, b) = arg(0)?;
                let (c, d) = arg(1)?;
                let real = self.build(a, b)?;
                let imag = self.build(c, d)?;
                self.raw(E::ComplexMake { real, imag }, at)
            }
            "memcpy" | "memmove" | "memset" => {
                let vp = self.t.intern_ptr(Types::VOID);
                let mut args = vec![];
                for n in 0..3 {
                    let (a, b) = arg(n)?;
                    let e = self.build(a, b)?;
                    let ty = if n == 2 {
                        Types::U64
                    } else if n == 1 && name == "memset" {
                        Types::I32
                    } else {
                        vp
                    };
                    args.push(self.cast(e, ty, at)?);
                }
                let b = match name {
                    "memcpy" => Builtin::Memcpy,
                    "memmove" => Builtin::Memmove,
                    _ => Builtin::Memset,
                };
                self.intrinsic(b, &args, vp, at)
            }
            "fabs" | "fabsf" | "sqrt" | "sqrtf" | "fma" | "fmaf" | "fabsl" | "sqrtl" | "fmal" => {
                let ty = if name.ends_with('f') {
                    Types::F32
                } else if name.ends_with('l') {
                    self.t.long_double_ty()
                } else {
                    Types::F64
                };
                let mut args = vec![];
                for n in 0..if name.starts_with("fma") { 3 } else { 1 } {
                    let (a, b) = arg(n)?;
                    let e = self.build(a, b)?;
                    args.push(self.check(e, ty)?);
                }
                let b = match name {
                    "fabs" => Builtin::Fabs,
                    "fabsf" => Builtin::Fabsf,
                    "sqrt" => Builtin::Sqrt,
                    "sqrtf" => Builtin::Sqrtf,
                    "fma" => Builtin::Fma,
                    "fmaf" => Builtin::Fmaf,
                    _ => Builtin::Custom(self.a.intern_str(name)),
                };
                let expr = self.intrinsic(b, &args, ty, at);
                if !expr_has_side_effects(&self.a, &self.t, expr)
                    && let Ok(value) = CirConstEval::new(&self.t, &self.a).eval_expr(expr)
                    && let Some(raw) = value.raw_bits()
                {
                    self.value(E::FloatLit(raw), ty, at)
                } else {
                    expr
                }
            }
            _ if name.starts_with("__atomic_") || name.starts_with("__sync_") => {
                let mut args = vec![];
                for (lo, hi) in parts {
                    args.push(self.expr(lo, hi)?);
                }
                self.atomic(name, &args, at)?
            }
            _ => {
                let (op, ty) = match name {
                    "clz" => (Builtin::Clz, Types::U32),
                    "clzl" | "clzll" => (Builtin::Clzll, Types::U64),
                    "ctz" | "ffs" => (Builtin::Ctz, Types::U32),
                    "ctzl" | "ctzll" | "ffsl" | "ffsll" => (Builtin::Ctzll, Types::U64),
                    "popcount" => (Builtin::Popcount, Types::U32),
                    "popcountl" | "popcountll" => (Builtin::Popcountll, Types::U64),
                    "bswap16" | "bswap32" => (Builtin::Bswap32, Types::U32),
                    "bswap64" => (Builtin::Bswap64, Types::U64),
                    _ => return Ok(None),
                };
                let (lo, hi) = arg(0)?;
                let e = self.build(lo, hi)?;
                let e = self.check(e, ty)?;
                if name.starts_with("ffs") {
                    let tmp_var = self.a.fresh_temp_var("ffs", ty, self.span(at));
                    let cond = self.raw(E::VarRef(tmp_var), at);
                    let ctz = self.intrinsic(op, &[cond], Types::I32, at);
                    let one = self.int(1, at);
                    let else_expr = self.int(0, at);
                    let then_expr = self.bin(Op::Add, ctz, one, at);
                    let body = self.raw(
                        E::Select {
                            cond,
                            then_expr,
                            else_expr,
                        },
                        at,
                    );
                    self.raw(
                        E::LetTmp {
                            tmp_var,
                            init: e,
                            body,
                        },
                        at,
                    )
                } else if name == "bswap16" {
                    let raw = self.intrinsic(op, &[e], ty, at);
                    let bits = self.int(16, at);
                    let hi = self.bin(Op::Shr, raw, bits, at);
                    self.cast(hi, Types::U16, at)?
                } else {
                    self.intrinsic(
                        op,
                        &[e],
                        if name.starts_with("bswap") {
                            ty
                        } else {
                            Types::I32
                        },
                        at,
                    )
                }
            }
        };
        Ok(Some(result))
    }
}

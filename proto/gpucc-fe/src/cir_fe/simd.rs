//! GNU vectors, ACLE short vectors and compiler resource-header operations.
//! Keep type construction, immediacy checks and result inference in CIR; no
//! machine register layout is needed until lower_cir.
use super::*;

fn element(s: &str) -> Option<Ty> {
    Some(match s {
        "i8" | "s8" | "Int8" => Types::I8,
        "p8" | "u8" | "Uint8" | "Poly8" => Types::U8,
        "i16" | "s16" | "Int16" => Types::I16,
        "p16" | "u16" | "Uint16" | "Poly16" => Types::U16,
        "i32" | "s32" | "Int32" => Types::I32,
        "u32" | "Uint32" => Types::U32,
        "i64" | "s64" | "Int64" => Types::I64,
        "u64" | "p64" | "Uint64" | "Poly64" => Types::U64,
        "f32" | "Float32" => Types::F32,
        "f64" | "Float64" => Types::F64,
        _ => return None,
    })
}

pub(super) fn acle_type(name: &str) -> Option<(Ty, u16)> {
    let (elem, n) = name
        .strip_prefix("__")?
        .strip_suffix("_t")?
        .split_once('x')?;
    let elem = element(elem)?;
    let lanes = n.parse::<u16>().ok()?;
    let bytes = match elem {
        Types::I8 | Types::U8 => 1,
        Types::I16 | Types::U16 => 2,
        Types::I32 | Types::U32 | Types::F32 => 4,
        _ => 8,
    };
    matches!(u32::from(lanes) * bytes, 8 | 16).then_some((elem, lanes))
}

impl<B: ComputeBackend> Parser<'_, B> {
    fn simd_type(&mut self, suffix: &str, at: usize) -> Result<Ty> {
        let (width, s) = suffix.strip_prefix("d_").map_or((16, suffix), |s| (8, s));
        let elem = element(s).ok_or_else(|| self.err(at, "invalid SIMD element"))?;
        Ok(self
            .t
            .intern_vector(elem, (width / self.t.size_of(elem)) as u16))
    }

    pub(super) fn simd_builtin(&mut self, at: usize, close: usize) -> Result<Option<ExprId>> {
        use SimdOp::*;
        let w = self.word(at);
        let direct = w.starts_with("vreinterpret")
            || w.starts_with("vtstq_")
            || w.starts_with("vcgtzq_")
            || matches!(w, "vsli_n_u8" | "vsli_n_s8" | "vsriq_n_u8" | "vsriq_n_s8");
        let op = if let Some(name) = w.strip_prefix("__gpucc_v128_") {
            name
        } else if w == "__builtin_convertvector" {
            "convert"
        } else if w == "__builtin_shuffle" {
            "shuffle"
        } else if direct && self.lookup(w).is_none() {
            w
        } else {
            return Ok(None);
        }
        .to_owned();
        let op = op.as_str();
        let parts = self.parts(at + 2, close);
        let mut args = Vec::with_capacity(parts.len());
        let mut dest = None;
        for (n, &(lo, hi)) in parts.iter().enumerate() {
            if op == "convert" && n == 1 {
                dest = Some(self.type_name(lo, hi)?);
            } else {
                args.push(self.expr(lo, hi)?);
            }
        }
        let error = || {
            format!(
                "invalid arguments to `{}` at byte {}",
                self.word(at),
                self.span(at).col - 1
            )
        };
        if let Some(suffix) = op.strip_prefix("zero_") {
            if !args.is_empty() {
                return Err(error());
            }
            let ty = self.simd_type(suffix, at)?;
            return Ok(Some(self.intrinsic(BuiltinId::Simd(Zero), &[], ty, at)));
        }
        if let Some(suffix) = op.strip_prefix("splat_") {
            let &[x] = args.as_slice() else {
                return Err(error());
            };
            let ty = self.simd_type(suffix, at)?;
            return Ok(Some(self.check(x, ty)?));
        }
        if let Some(suffix) = op.strip_prefix("loadu_") {
            let &[p] = args.as_slice() else {
                return Err(error());
            };
            let ty = self.simd_type(suffix, at)?;
            let pt = self.t.intern_ptr(ty);
            let operand = self.cast(p, pt, at)?;
            return Ok(Some(self.raw(
                E::Unary {
                    op: U::Deref,
                    operand,
                },
                at,
            )));
        }
        if op == "storeu" {
            let &[p, rhs] = args.as_slice() else {
                return Err(error());
            };
            let ty = self.a.expr(rhs).ty;
            if !self.t.is_vector(ty) {
                return Err(error());
            }
            let pt = self.t.intern_ptr(ty);
            let operand = self.cast(p, pt, at)?;
            let lhs = self.raw(
                E::Unary {
                    op: U::Deref,
                    operand,
                },
                at,
            );
            let store = self.raw(
                E::Assign {
                    op: AssignOp::Assign,
                    lhs,
                    rhs,
                },
                at,
            );
            let store = self.synth(store)?;
            return Ok(Some(self.cast(store, Types::VOID, at)?));
        }
        let &x = args.first().ok_or_else(error)?;
        let ty = self.t.unqualified(self.a.expr(x).ty);
        let T::Vector { elem, lanes } = self.kind(ty) else {
            return Err(error());
        };
        let bytes = self.t.size_of(ty);
        let lane_ty = |id| self.t.unqualified(self.a.expr(id).ty);
        let imm = |id| {
            if expr_has_side_effects(&self.a, &self.t, id) {
                return Err(error());
            }
            CirConstEval::new(&self.t, &self.a)
                .eval_expr(id)
                .ok()
                .and_then(|v| v.as_i128())
                .ok_or_else(error)
        };
        let (opcode, result) = match (op, args.as_slice()) {
            ("shuffle", [_, mask]) | ("shuffle", [_, _, mask]) => {
                let T::Vector { elem: m, lanes: n } = self.kind(lane_ty(*mask)) else {
                    return Err(error());
                };
                if lanes != n
                    || !lanes.is_power_of_two()
                    || !self.t.is_integer(m)
                    || self.t.size_of(m) != self.t.size_of(elem)
                    || args.len() == 3 && lane_ty(args[1]) != ty
                {
                    return Err(error());
                }
                (Shuffle, ty)
            }
            ("low" | "high", [_]) if bytes == 16 => {
                (Half(op == "high"), self.t.intern_vector(elem, lanes / 2))
            }
            ("combine", [_, b]) if bytes == 8 && lane_ty(*b) == ty => {
                (Combine, self.t.intern_vector(elem, lanes * 2))
            }
            ("get_lane", [_, idx]) | ("set_lane", [_, _, idx]) => {
                let lane = imm(*idx)?;
                if !(0..i128::from(lanes)).contains(&lane) {
                    return Err(self.err(at, "invalid SIMD lane"));
                }
                let lane_index = self.int(lane, at);
                return Ok(Some(if op == "get_lane" {
                    self.raw(
                        E::VectorSubscript {
                            vec_expr: x,
                            lane_index,
                        },
                        at,
                    )
                } else {
                    let value = self.check(args[1], elem)?;
                    self.raw(
                        E::VectorInsertLane {
                            vec_expr: x,
                            lane_index,
                            value,
                        },
                        at,
                    )
                }));
            }
            ("shuffle_ps", [_, _, i]) | ("shuffle_epi32", [_, i]) if lanes == 4 && bytes == 16 => {
                let bits = imm(*i)? as u8;
                let mask = std::array::from_fn::<_, 4, _>(|n| {
                    ((bits >> (2 * n)) & 3) + if n >= 2 && op == "shuffle_ps" { 4 } else { 0 }
                });
                args.pop();
                (Shuffle32(mask), ty)
            }
            ("ext_bytes", [_, b, i]) if lane_ty(*b) == ty => {
                let offset = imm(*i)?;
                if !(0..=i128::from(bytes)).contains(&offset) {
                    return Err(error());
                }
                args.pop();
                (ExtBytes(offset as u8), ty)
            }
            ("bsl", [_, a, b])
                if lane_ty(*a) == lane_ty(*b) && self.t.size_of(lane_ty(*a)) == bytes =>
            {
                (BitSelect, lane_ty(*a))
            }
            ("fma" | "fms" | "blendv_ps" | "blendv_pd" | "blendv_epi8", [_, a, b])
                if lane_ty(*a) == ty && lane_ty(*b) == ty =>
            {
                let opc = match op {
                    "fma" => Fma,
                    "fms" => Fms,
                    "blendv_ps" => Blend32,
                    "blendv_pd" => Blend64,
                    _ => Blend8,
                };
                if op.starts_with("blend") {
                    args.swap(0, 2);
                }
                (opc, ty)
            }
            ("shl_scalar" | "shr_scalar", [_, b]) => {
                args[1] = self.check(*b, Types::I32)?;
                (if op == "shl_scalar" { Shl } else { Shr }, ty)
            }
            ("andnot" | "min" | "max" | "qadd" | "qsub" | "padd", [_, b]) if lane_ty(*b) == ty => {
                let opc = match op {
                    "andnot" => AndNot,
                    "min" => Min,
                    "max" => Max,
                    "qadd" => QAdd,
                    "qsub" => QSub,
                    _ => PairwiseAdd,
                };
                (opc, ty)
            }
            ("abs", [_]) => (Abs, ty),
            ("sqrt", [_]) => (Sqrt, ty),
            ("hadd_all", [_]) => (HorizontalAdd, elem),
            ("movemask_epi8", [_]) => (Mask8, Types::I32),
            ("movemask_ps", [_]) => (Mask32, Types::I32),
            ("convert", [_]) => {
                let dst = dest.ok_or_else(error)?;
                if !matches!(self.kind(dst), T::Vector{lanes:l,..} if l==lanes) {
                    return Err(error());
                }
                (Convert, dst)
            }
            (name, [_]) if name.starts_with("cvt_") => {
                let (a, b) = name[4..].split_once('_').ok_or_else(error)?;
                if element(a) != Some(elem) {
                    return Err(error());
                }
                (
                    Convert,
                    self.t.intern_vector(element(b).ok_or_else(error)?, lanes),
                )
            }
            (name, [_]) if name.starts_with("vreinterpret") => {
                let (width, tail) = if let Some(t) = name.strip_prefix("vreinterpretq_") {
                    (16, t)
                } else {
                    (8, name.strip_prefix("vreinterpret_").ok_or_else(error)?)
                };
                let (a, b) = tail.split_once('_').ok_or_else(error)?;
                if element(b) != Some(elem) || width != bytes {
                    return Err(error());
                }
                let dst = element(a).ok_or_else(error)?;
                let dst = self
                    .t
                    .intern_vector(dst, (width / self.t.size_of(dst)) as u16);
                return Ok(Some(self.cast(x, dst, at)?));
            }
            (name, [_, b]) if name.starts_with("vtstq_") && lane_ty(*b) == ty => {
                let both = self.bin(Op::BitAnd, x, *b, at);
                let zero = self.int(0, at);
                let cmp = self.bin(Op::Ne, both, zero, at);
                let mask = self.t.intern_int((self.t.size_of(elem) * 8) as u16, false);
                let ret = self.t.intern_vector(mask, lanes);
                return Ok(Some(self.cast(cmp, ret, at)?));
            }
            (name, [_]) if name.starts_with("vcgtzq_") => {
                let zero = self.int(0, at);
                let cmp = self.bin(Op::Gt, x, zero, at);
                let mask = self.t.intern_int((self.t.size_of(elem) * 8) as u16, false);
                let ret = self.t.intern_vector(mask, lanes);
                return Ok(Some(self.cast(cmp, ret, at)?));
            }
            ("vsli_n_u8" | "vsli_n_s8" | "vsriq_n_u8" | "vsriq_n_s8", [_, b, i])
                if lane_ty(*b) == ty =>
            {
                let n = imm(*i)?;
                let left = op.starts_with("vsli");
                if !(if left { 0..8 } else { 1..9 }).contains(&n) {
                    return Err(error());
                }
                let mask = self.int(if left { (1 << n) - 1 } else { 255 ^ (255 >> n) }, at);
                let mask = self.check(mask, ty)?;
                let shift = self.intrinsic(
                    BuiltinId::Simd(if left { Shl } else { Shr }),
                    &args[1..],
                    ty,
                    at,
                );
                args = vec![mask, x, shift];
                (BitSelect, ty)
            }
            _ => return Err(error()),
        };
        Ok(Some(self.intrinsic(
            BuiltinId::Simd(opcode),
            &args,
            result,
            at,
        )))
    }
}

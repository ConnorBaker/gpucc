use super::*;
use std::cmp::Ordering;

fn signed_int(x: u128, n: u16) -> i128 {
    ((x << (128 - n)) as i128) >> (128 - n)
}

impl V {
    pub(crate) fn mask_for_bits(n: u16) -> u128 {
        u128::MAX
            .checked_shr(128u32.saturating_sub(n.into()))
            .unwrap_or(0)
    }
    pub fn int(raw: u128, bits: u16, signed: bool) -> Self {
        assert!((1..=128).contains(&bits));
        V::Int {
            raw: raw & Self::mask_for_bits(bits),
            bits,
            signed,
        }
    }
    pub fn i32(x: i32) -> Self {
        Self::int(x as u128, 32, true)
    }
    pub fn as_i128(&self) -> Option<i128> {
        match *self {
            V::Int {
                raw,
                bits,
                signed: true,
            } => Some(signed_int(raw, bits)),
            V::Int { raw, .. } => raw.try_into().ok(),
            V::Bool(b) => Some(b.into()),
            _ => None,
        }
    }
    pub fn raw_bits(&self) -> Option<u128> {
        Some(match *self {
            V::Int { raw, .. } | V::F128(raw) | V::FloatBits(raw) => raw,
            V::Bool(b) => b.into(),
            V::F32(f) => f.to_bits().into(),
            V::F64(f) => f.to_bits().into(),
            V::NullPtr => 0,
            _ => return None,
        })
    }
    pub(super) fn complex(a: Self, b: Self) -> Self {
        V::Complex {
            real: Box::new(a),
            imag: Box::new(b),
        }
    }
    pub(super) fn index(&self) -> Result<usize> {
        self.as_i128()
            .and_then(|i| usize::try_from(i).ok())
            .ok_or(Error::OutOfBounds)
    }
    pub(crate) fn truth(&self) -> Result<bool> {
        Ok(match self {
            V::Bool(x) => *x,
            V::Int { raw, .. } => *raw != 0,
            V::F32(x) => *x != 0.0,
            V::F64(x) => *x != 0.0,
            V::F128(x) => x << 1 != 0,
            V::Complex { real, imag } => real.truth()? || imag.truth()?,
            V::NullPtr => false,
            V::Global(..) | V::StringLit(..) | V::Local(..) | V::Subobject(_) => true,
            _ => return Err(Error::NotConstant("expected scalar condition")),
        })
    }
    pub(super) fn initialized(self) -> Result<Self> {
        if self == V::Uninit {
            Err(Error::Uninitialized)
        } else {
            Ok(self)
        }
    }
    pub(super) fn finish(mut self, types: &Types) -> Eval<Self> {
        fn check(v: &mut V, types: &Types) -> Result<()> {
            // Public constants carry a relocation, not evaluator-local bounds.
            if let V::Subobject(_) = v {
                *v = v.base_address().clone();
            }
            match v {
                V::Local(..) => Err(Error::NotConstant(
                    "address of automatic storage escapes constant evaluation",
                )),
                V::Uninit => Err(Error::Uninitialized),
                V::Complex { real, imag } => {
                    check(real, types)?;
                    check(imag, types)
                }
                V::Array(v) => v.iter_mut().try_for_each(|v| check(v, types)),
                V::Record { fields, record_id } => {
                    let l = types
                        .record_layout(*record_id)
                        .ok_or(Error::Uninitialized)?;
                    let union = types.record_def(*record_id).kind.is_union();
                    for (v, &m) in fields.iter_mut().zip(&l.member_order) {
                        if union && *v == V::Uninit
                            || matches!(m, Member::Bitfield(i) if l.bitfields[i as usize].name.is_none())
                        {
                            continue;
                        }
                        check(v, types)?;
                    }
                    Ok(())
                }
                _ => Ok(()),
            }
        }
        check(&mut self, types)?;
        Ok(self)
    }
    fn magnitude(&self) -> Result<(bool, u128)> {
        let value = match *self {
            V::Int {
                raw, signed: false, ..
            } => return Ok((false, raw)),
            V::Int { .. } | V::Bool(_) => {
                let n = self.as_i128().ok_or(Error::SignedOverflow)?;
                return Ok((n < 0, n.unsigned_abs()));
            }
            V::F32(x) => quad::widen(x.to_bits().into(), 23, 127),
            V::F64(x) => quad::widen(x.to_bits(), 52, 1023),
            V::F128(x) => x,
            _ => return Err(Error::NotConstant("expected arithmetic value")),
        };
        quad::to_int(value).ok_or(Error::SignedOverflow)
    }
    fn float_binary(&self, other: &V, op: BinOp) -> Result<V> {
        use BinOp::*;
        let invalid = Error::NotConstant("invalid floating operation");
        if op == Div && !other.truth()? {
            return Err(Error::DivisionByZero);
        }
        match (self, other) {
            (V::F32(a), V::F32(b)) => Ok(V::F32(match op {
                Add => a + b,
                Sub => a - b,
                Mul => a * b,
                Div => a / b,
                _ => return Err(invalid),
            })),
            (V::F64(a), V::F64(b)) => Ok(V::F64(match op {
                Add => a + b,
                Sub => a - b,
                Mul => a * b,
                Div => a / b,
                _ => return Err(invalid),
            })),
            (V::F128(a), V::F128(b)) => Ok(V::F128(quad::binary(op, *a, *b).ok_or(invalid)?)),
            _ => Err(invalid),
        }
    }
    fn compare(&self, b: &V, op: BinOp) -> Result<bool> {
        use BinOp::*;
        let ord = match (self, b) {
            (
                V::Int {
                    raw: a,
                    signed: false,
                    ..
                },
                V::Int { raw: b, .. },
            ) => Some(a.cmp(b)),
            (V::Int { .. } | V::Bool(_), V::Int { .. } | V::Bool(_)) => Some(
                self.as_i128()
                    .ok_or(Error::SignedOverflow)?
                    .cmp(&b.as_i128().ok_or(Error::SignedOverflow)?),
            ),
            (V::F32(a), V::F32(b)) => a.partial_cmp(b),
            (V::F64(a), V::F64(b)) => a.partial_cmp(b),
            (V::F128(a), V::F128(b)) => quad::compare(*a, *b),
            (V::Complex { real: a, imag: c }, V::Complex { real: b, imag: d })
                if matches!(op, Eq | Ne) =>
            {
                return Ok((op == Eq) == (a.compare(b, Eq)? && c.compare(d, Eq)?));
            }
            _ if self.is_pointer() && b.is_pointer() && matches!(op, Eq | Ne) => {
                return Ok((self.base_address() == b.base_address()) == (op == Eq));
            }
            _ => Some(self.distance(b)?.cmp(&0)),
        };
        Ok(match op {
            Eq => ord == Some(Ordering::Equal),
            Ne => ord != Some(Ordering::Equal),
            Lt => ord == Some(Ordering::Less),
            Gt => ord == Some(Ordering::Greater),
            Le => ord.is_some_and(Ordering::is_le),
            Ge => ord.is_some_and(Ordering::is_ge),
            _ => unreachable!(),
        })
    }
}

impl CirConstEval<'_> {
    pub(super) fn integer(&self, ty: Ty, raw: u128) -> Result<V> {
        match self.kind(ty) {
            CirType::Int {
                bits: bits @ 1..=128,
                signed,
            } => Ok(V::int(raw, bits, signed)),
            CirType::Bool => Ok(V::Bool(raw != 0)),
            CirType::Enum(e) => self.integer(self.types.enum_def(e).underlying_ty, raw),
            CirType::Ptr { .. } | CirType::NullPtr if raw == 0 => Ok(V::NullPtr),
            _ => Err(Error::NotConstant("invalid integer type")),
        }
    }
    pub(super) fn float(&self, ty: Ty, raw: u128) -> Result<V> {
        match self.types.non_ref_unqualified(ty) {
            Types::F32 => Ok(V::F32(f32::from_bits(raw as u32))),
            Types::F64 => Ok(V::F64(f64::from_bits(raw as u64))),
            Types::F128 => Ok(V::F128(raw)),
            Types::F80_X87 | Types::F16 | Types::BF16 => Ok(V::FloatBits(raw)),
            _ => Err(Error::NotConstant("invalid floating type")),
        }
    }
    pub(super) fn convert(&self, v: V, ty: Ty) -> Result<V> {
        let ty = self.types.non_ref_unqualified(ty);
        if self.types.is_bool(ty) {
            return Ok(V::Bool(v.truth()?));
        }
        if let Some(elem) = self.types.complex_element_ty(ty) {
            return Ok(match v {
                V::Complex { real, imag } => {
                    V::complex(self.convert(*real, elem)?, self.convert(*imag, elem)?)
                }
                other => V::complex(self.convert(other, elem)?, self.float(elem, 0)?),
            });
        }
        let v = if let V::Complex { real, .. } = v {
            *real
        } else {
            v
        };
        let invalid = Error::NotConstant("invalid constant conversion");
        match self.kind(ty) {
            CirType::Void => Ok(V::Void),
            CirType::Enum(e) => self.convert(v, self.types.enum_def(e).underlying_ty),
            CirType::Int { bits, signed } => {
                if v == V::NullPtr {
                    return self.integer(ty, 0);
                }
                if v.is_pointer()
                    && self.types.size_of(ty) == u64::from(self.types.layout_config().pointer_bytes)
                {
                    return Ok(v);
                }
                let (neg, mag) = v.magnitude()?;
                if matches!(v, V::F32(_) | V::F64(_) | V::F128(_)) {
                    let max = V::mask_for_bits(bits) >> u32::from(signed);
                    if (neg && !signed) || mag > max + u128::from(neg && signed) {
                        return Err(Error::SignedOverflow);
                    }
                }
                self.integer(ty, if neg { mag.wrapping_neg() } else { mag })
            }
            CirType::Float { .. } => {
                match (ty, &v) {
                    (Types::F32, V::F32(_))
                    | (Types::F64, V::F64(_))
                    | (Types::F128, V::F128(_))
                    | (Types::F80_X87 | Types::F16 | Types::BF16, V::FloatBits(_)) => return Ok(v),
                    (Types::F32, V::F64(x)) => return Ok(V::F32(*x as f32)),
                    (Types::F64, V::F32(x)) => return Ok(V::F64(*x as f64)),
                    _ => {}
                }
                let bits = match v {
                    V::F32(x) => quad::widen(x.to_bits().into(), 23, 127),
                    V::F64(x) => quad::widen(x.to_bits(), 52, 1023),
                    V::F128(x) => x,
                    _ => {
                        let (neg, n) = v.magnitude()?;
                        match ty {
                            Types::F32 => {
                                return Ok(V::F32(if neg { -(n as f32) } else { n as f32 }));
                            }
                            Types::F64 => {
                                return Ok(V::F64(if neg { -(n as f64) } else { n as f64 }));
                            }
                            _ => quad::from_int(neg, n),
                        }
                    }
                };
                match ty {
                    Types::F32 => Ok(V::F32(f32::from_bits(quad::narrow(bits, 23, 127) as u32))),
                    Types::F64 => Ok(V::F64(f64::from_bits(quad::narrow(bits, 52, 1023)))),
                    Types::F128 => Ok(V::F128(bits)),
                    _ => Err(invalid),
                }
            }
            CirType::Ptr { .. } | CirType::NullPtr if v.is_pointer() => Ok(v),
            CirType::Ptr { .. } if v.raw_bits() == Some(0) => Ok(V::NullPtr),
            CirType::Ptr { .. } if matches!(v, V::Int { .. }) => Ok(v),
            CirType::Array { .. } | CirType::Vector { .. } if matches!(v, V::Array(_)) => Ok(v),
            CirType::Record(r) if matches!(v, V::Record { record_id, .. } if r == record_id) => {
                Ok(v)
            }
            CirType::MemberDataPtr { .. } | CirType::MemberFuncPtr { .. } if v == V::NullPtr => {
                Ok(v)
            }
            _ => Err(invalid),
        }
    }
    pub(super) fn unary_value(&self, op: UnaryOp, v: V, ty: Ty) -> Result<V> {
        use UnaryOp::*;
        Ok(match (op, v) {
            (Plus, v) => v,
            (LogicalNot, v) => self.integer(ty, u128::from(!v.truth()?))?,
            (ComplexReal, V::Complex { real, .. }) => *real,
            (ComplexImag, V::Complex { imag, .. }) => *imag,
            (Neg | ComplexConj | BitNot, V::Complex { real, imag }) => {
                let elem = self
                    .types
                    .complex_element_ty(ty)
                    .ok_or(Error::NotConstant("invalid complex type"))?;
                V::complex(
                    if op == Neg {
                        self.unary_value(Neg, *real, elem)?
                    } else {
                        *real
                    },
                    self.unary_value(Neg, *imag, elem)?,
                )
            }
            (Neg, V::F32(x)) => V::F32(-x),
            (Neg, V::F64(x)) => V::F64(-x),
            (Neg, V::F128(x)) => V::F128(x ^ (1 << 127)),
            (Neg, V::FloatBits(x)) if self.types.unqualified(ty) == Types::F80_X87 => {
                V::FloatBits(x ^ (1 << 79))
            }
            (Neg, V::Int { raw, bits, signed }) => {
                if signed && raw == 1 << (bits - 1) {
                    return Err(Error::SignedOverflow);
                }
                V::int(raw.wrapping_neg(), bits, signed)
            }
            (BitNot, V::Int { raw, bits, signed }) => V::int(!raw, bits, signed),
            _ => return Err(Error::NotConstant("invalid unary expression")),
        })
    }
    pub(super) fn binary_value(&self, op: BinOp, a: V, b: V, ty: Ty) -> Result<V> {
        use BinOp::*;
        if op.is_comparison() {
            return self.integer(ty, u128::from(a.compare(&b, op)?));
        }
        if matches!(op, Div | Rem) && !b.truth()? {
            return Err(Error::DivisionByZero);
        }
        if let (V::Complex { real: a, imag: b }, V::Complex { real: c, imag: d }) = (&a, &b) {
            let elem = self
                .types
                .complex_element_ty(ty)
                .ok_or(Error::NotConstant("invalid complex type"))?;
            let bits = self.types.size_of(elem) * 8;
            let abs = |x: u128| x & !(1 << (bits - 1));
            let [a, b, c, d] = [a, b, c, d].map(|x| x.raw_bits().ok_or(Error::Uninitialized));
            let (a, b, c, d) = (a?, b?, c?, d?);
            let m = abs(c).max(abs(d));
            let (two, half_max) = match elem {
                Types::F32 => (2.0f32.to_bits() as u128, (f32::MAX / 2.).to_bits() as u128),
                Types::F64 => (2.0f64.to_bits() as u128, (f64::MAX / 2.).to_bits() as u128),
                Types::F128 => (0x4000 << 112, (0x7ffe << 112) - 1),
                _ => return Err(Error::NotConstant("unsupported complex precision")),
            };
            let calc = |op, x, y| {
                self.float(elem, x)
                    .ok()?
                    .float_binary(&self.float(elem, y).ok()?, op)
                    .ok()?
                    .raw_bits()
            };
            let headroom = abs(c) != 0
                && abs(d) != 0
                && m < two
                && calc(Mul, m, half_max).is_some_and(|max| max < abs(a).max(abs(b)));
            let h = self
                .convert(V::i32(if headroom { 4 } else { 1 }), elem)?
                .raw_bits()
                .unwrap();
            let [r, i] =
                crate::nanopass::complex_arithmetic(op, [a, b], [c, d], Some((m, h)), calc)
                    .ok_or(Error::NotConstant("invalid complex expression"))?;
            return Ok(V::complex(self.float(elem, r)?, self.float(elem, i)?));
        }
        if self.types.is_float(ty) {
            return a.float_binary(&b, op);
        }
        let (
            V::Int {
                raw: x,
                bits,
                signed,
            },
            V::Int {
                raw: y,
                bits: rb,
                signed: rs,
            },
        ) = (&a, &b)
        else {
            return Err(Error::NotConstant("expected integer operands"));
        };
        let (x, y, bits, signed) = (*x, *y, *bits, *signed);
        let mask = V::mask_for_bits(bits);
        let l = signed_int(x, bits);
        let raw = match op {
            Shl | Shr => {
                if y >= u128::from(bits) {
                    return Err(Error::InvalidShift);
                }
                if op == Shl {
                    if signed && x > ((mask >> 1) >> y) {
                        return Err(Error::SignedOverflow);
                    }
                    x << y
                } else if signed {
                    (l >> y) as u128
                } else {
                    x >> y
                }
            }
            _ if bits != *rb || signed != *rs => {
                return Err(Error::NotConstant("unconverted binary operands"));
            }
            BitAnd => x & y,
            BitOr => x | y,
            BitXor => x ^ y,
            _ if signed => {
                let r = signed_int(y, bits);
                let z = match op {
                    Add => l.checked_add(r),
                    Sub => l.checked_sub(r),
                    Mul => l.checked_mul(r),
                    Div => l.checked_div(r),
                    Rem if r == -1 && x == 1 << (bits - 1) => None,
                    Rem => l.checked_rem(r),
                    _ => return Err(Error::NotConstant("invalid integer operator")),
                }
                .ok_or(Error::SignedOverflow)?;
                if signed_int(z as u128, bits) != z {
                    return Err(Error::SignedOverflow);
                }
                z as u128
            }
            Add => x.wrapping_add(y),
            Sub => x.wrapping_sub(y),
            Mul => x.wrapping_mul(y),
            Div => x / y,
            Rem => x % y,
            _ => return Err(Error::NotConstant("invalid integer operator")),
        };
        Ok(V::int(raw, bits, signed))
    }
}

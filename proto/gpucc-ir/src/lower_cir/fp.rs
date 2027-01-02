//! Classify a single evaluated floating value through its representation.
//! In particular neither ordered nor unordered FP comparisons are suitable
//! for signaling NaNs. x87 has an explicit integer bit and six padding bytes.
use super::*;
use gpucc_cir::FpTest;

impl Builder<'_, '_> {
    pub(super) fn fp_test(&mut self, op: FpTest, bits: u16, arg: ExprId) -> Result<Reg> {
        use MirType::*;
        let value = self.expr(arg)?;
        let (expected, shift, frac, max) = match bits {
            32 => (F32, 31, 23, 255),
            64 => (F64, 63, 52, 2047),
            80 => (V128, 15, 0, 32767),
            128 => (V128, 63, 48, 32767),
            _ => return Err("unsupported floating predicate width".into()),
        };
        if self.ty(value) != expected {
            return Err("floating predicate representation mismatch".into());
        }
        let slot = self.stack(expected.byte_size(), expected.byte_size(), false)?;
        let ptr = self.addr(slot);
        self.store(ptr, value, expected);
        let high = self.offset(ptr, if bits > 64 { 8 } else { 0 });
        let raw = self.op(
            MirOp::Load,
            match bits {
                32 => U32,
                80 => U16,
                _ => U64,
            },
            high,
            0,
        );
        let raw = self.cast(raw, U64)?;
        let sign_shift = self.int(U64, shift);
        let sign = self.op(MirOp::LShr, U64, raw, sign_shift);
        let sign = self.cast(sign, I32)?;
        if op == FpTest::Sign {
            return Ok(sign);
        }
        let zero = self.zero(U64);
        let mask = self.int(U64, max);
        let shift = self.int(U64, frac);
        let exp = self.op(MirOp::LShr, U64, raw, shift);
        let exp = self.op(MirOp::And, U64, exp, mask);
        let fraction_mask = self.int(U64, (1 << frac) - 1);
        let mut fraction = self.op(MirOp::And, U64, raw, fraction_mask);
        if bits > 64 {
            let low = self.op(MirOp::Load, U64, ptr, 0);
            fraction = self.op(MirOp::Or, U64, fraction, low);
        }
        let mut finite = self.compare(MirCond::Ne, exp, mask);
        let leading = if bits == 80 {
            // As in FpTest::eval, the explicit integer bit determines
            // normality even with exponent zero. Reject unnormals as NaNs.
            let shift = self.int(U64, 63);
            let integer = self.op(MirOp::LShr, U64, fraction, shift);
            let integer = self.cast(integer, I32)?;
            let tiny = self.compare(MirCond::Eq, exp, zero);
            let valid = self.op(MirOp::Or, I32, integer, tiny);
            finite = self.op(MirOp::And, I32, finite, valid);
            integer
        } else {
            self.compare(MirCond::Ne, exp, zero)
        };
        if op == FpTest::Finite {
            return Ok(finite);
        }
        let normal = self.op(MirOp::And, I32, finite, leading);
        if op == FpTest::Normal {
            return Ok(normal);
        }
        let expected = self.int(U64, if bits == 80 { i64::MIN } else { 0 });
        let special = self.compare(MirCond::Eq, exp, mask);
        let no_payload = self.compare(MirCond::Eq, fraction, expected);
        let infinite = self.op(MirOp::And, I32, special, no_payload);
        Ok(match op {
            FpTest::Nan => {
                let number = self.op(MirOp::Or, I32, finite, infinite);
                let one = self.int(I32, 1);
                self.op(MirOp::Xor, I32, number, one)
            }
            FpTest::Infinite => infinite,
            FpTest::InfSign => {
                let neg = self.op(MirOp::And, I32, sign, infinite);
                let twice = self.op(MirOp::Add, I32, neg, neg);
                self.op(MirOp::Sub, I32, infinite, twice)
            }
            FpTest::Class => {
                // GCC argument order: NaN, infinite, normal, subnormal, zero.
                let tiny = self.op(MirOp::Sub, I32, finite, normal);
                let empty = self.compare(MirCond::Eq, fraction, zero);
                let is_zero = self.op(MirOp::And, I32, tiny, empty);
                let base = self.op(MirOp::Add, I32, finite, finite);
                let extra = self.op(MirOp::Or, I32, infinite, tiny);
                let base = self.op(MirOp::Add, I32, base, extra);
                self.op(MirOp::Add, I32, base, is_zero)
            }
            _ => unreachable!(),
        })
    }
}

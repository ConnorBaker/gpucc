//! IEEE binary128 arithmetic for stable Rust (no host `long double`, no
//! narrowing through f64). Finite values are unsigned significands times
//! powers of two. Keep guard/round/sticky bits until the single final round.
use crate::BinOp;
use std::cmp::Ordering;

const SIGN: u128 = 1 << 127;
const UNIT: u128 = 1 << 112;
const INF: u128 = 0x7fff << 112;
const NAN: u128 = INF | (UNIT >> 1);
const BIAS: i32 = 16383;

fn jam(x: u128, n: u32) -> u128 {
    if n == 0 {
        x
    } else if n >= 128 {
        u128::from(x != 0)
    } else {
        (x >> n) | u128::from(x << (128 - n) != 0)
    }
}

// Round sig * 2^scale into an IEEE interchange representation, including
// gradual underflow. A rounding carry naturally increments the exponent.
fn pack(neg: bool, sig: u128, scale: i32, frac: u32, bias: i32) -> u128 {
    let sign = if neg {
        (bias as u128 + 1) << (frac + 1)
    } else {
        0
    };
    if sig == 0 {
        return sign;
    }
    let exp = (127 - sig.leading_zeros() as i32 + scale + bias).max(1);
    let inf = ((2 * bias + 1) as u128) << frac;
    if exp > 2 * bias {
        return sign | inf;
    }
    let shift = exp - bias - frac as i32 - scale;
    let mant = if shift <= 0 {
        sig << (-shift)
    } else {
        let guard = jam(sig, shift.saturating_sub(2).max(0) as u32);
        if shift == 1 {
            (sig >> 1) + u128::from(sig & 3 == 3)
        } else {
            (guard >> 2) + u128::from(guard & 3 == 3 || guard & 7 == 6)
        }
    };
    sign | ((((exp - 1) as u128) << frac) + mant)
}

// (significand with explicit leading one, unbiased exponent of that one)
fn parts(x: u128) -> (u128, i32) {
    let exp = ((x & INF) >> 112) as i32;
    let sig = x & (UNIT - 1);
    if exp != 0 {
        (sig | UNIT, exp - BIAS)
    } else if sig == 0 {
        (0, 1 - BIAS)
    } else {
        let shift = sig.leading_zeros() - 15;
        (sig << shift, 1 - BIAS - shift as i32)
    }
}

pub(super) fn from_int(neg: bool, value: u128) -> u128 {
    pack(neg, value, 0, 112, BIAS)
}
pub(super) fn to_int(x: u128) -> Option<(bool, u128)> {
    let (sig, exp) = parts(x);
    let mag = match exp {
        ..0 => 0,
        0..=112 => sig >> (112 - exp),
        113..=127 => sig << (exp - 112),
        _ => return None,
    };
    Some((x & SIGN != 0 && mag != 0, mag))
}
pub(super) fn widen(raw: u64, frac: u32, bias: i32) -> u128 {
    let sign = raw & (((bias as u64) + 1) << (frac + 1)) != 0;
    let exp = ((raw >> frac) & (2 * bias + 1) as u64) as i32;
    let mut sig = u128::from(raw & ((1 << frac) - 1));
    if exp > 2 * bias {
        return (if sign { SIGN } else { 0 }) | INF | (sig << (112 - frac));
    }
    if exp != 0 {
        sig |= 1 << frac;
    }
    pack(sign, sig, exp.max(1) - bias - frac as i32, 112, BIAS)
}
pub(super) fn narrow(x: u128, frac: u32, bias: i32) -> u64 {
    let neg = x & SIGN != 0;
    if x & INF == INF {
        let mut v = ((2 * bias + 1) as u64) << frac;
        if neg {
            v |= (bias as u64 + 1) << (frac + 1);
        }
        if x & !SIGN > INF {
            v |= 1 << (frac - 1);
        }
        return v;
    }
    let (sig, exp) = parts(x);
    pack(neg, sig, exp - 112, frac, bias) as u64
}

pub(super) fn compare(x: u128, y: u128) -> Option<Ordering> {
    let (a, b) = (x & !SIGN, y & !SIGN);
    if a > INF || b > INF {
        None
    } else if a == 0 && b == 0 {
        Some(Ordering::Equal)
    } else if x & SIGN == y & SIGN {
        Some(if x & SIGN == 0 { a.cmp(&b) } else { b.cmp(&a) })
    } else {
        Some(y.cmp(&x))
    }
}

// Exact 113 × 113 product, then jam away the bottom 109 bits.
fn product(a: u128, b: u128) -> u128 {
    let (al, ah) = (a as u64 as u128, a >> 64);
    let (bl, bh) = (b as u64 as u128, b >> 64);
    let lo = al * bl;
    let mid = ah * bl + al * bh + (lo >> 64);
    let hi = ah * bh + (mid >> 64);
    (hi << 19)
        | ((mid as u64 >> 45) as u128)
        | u128::from(lo as u64 != 0 || (mid as u64) << 19 != 0)
}

pub(super) fn binary(op: BinOp, x: u128, y: u128) -> Option<u128> {
    use BinOp::*;
    let y = if op == Sub { y ^ SIGN } else { y };
    let (a, b) = (x & !SIGN, y & !SIGN);
    if a > INF || b > INF {
        return Some(NAN);
    }
    let neg = (x ^ y) & SIGN != 0;
    let sign = if neg { SIGN } else { 0 };
    let (l, le) = parts(a);
    let (r, re) = parts(b);
    Some(match op {
        Add | Sub => {
            if a < b {
                return binary(Add, y, x);
            }
            if a == INF {
                if neg && b == INF { NAN } else { x }
            } else if a == b && neg {
                0
            } else if b == 0 {
                x
            } else {
                let rhs = jam(r << 3, (le - re) as u32);
                let sum = if neg { (l << 3) - rhs } else { (l << 3) + rhs };
                pack(x & SIGN != 0, sum, le - 115, 112, BIAS)
            }
        }
        Mul => {
            if a == INF || b == INF {
                if a == 0 || b == 0 { NAN } else { sign | INF }
            } else {
                pack(neg, product(l, r), le + re - 115, 112, BIAS)
            }
        }
        Div => {
            if b == 0 {
                return None;
            }
            if a == INF {
                if b == INF { NAN } else { sign | INF }
            } else if b == INF || a == 0 {
                sign
            } else {
                let (mut q, mut rem) = (0, l);
                for _ in 0..116 {
                    q <<= 1;
                    if rem >= r {
                        rem -= r;
                        q |= 1;
                    }
                    rem <<= 1;
                }
                pack(neg, q | u128::from(rem != 0), le - re - 115, 112, BIAS)
            }
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use BinOp::*;
    #[test]
    fn round_to_even_and_gradual_underflow() {
        let one = 0x3fffu128 << 112;
        let half_ulp = one - 113 * UNIT;
        assert_eq!(binary(Add, one, half_ulp), Some(one));
        assert_eq!(binary(Add, one + 1, half_ulp), Some(one + 2));
        assert_eq!(binary(Sub, one + 1, one), Some(one - 112 * UNIT));
        assert_eq!(binary(Mul, UNIT, one - UNIT), Some(UNIT / 2));
        assert_eq!(binary(Div, 3, one + UNIT), Some(2));
        assert_eq!(binary(Mul, INF - 1, one + UNIT), Some(INF));
        assert_eq!(
            binary(Div, one, from_int(false, 3)),
            Some(0x3ffd_5555_5555_5555_5555_5555_5555_5555)
        );
        assert_eq!(binary(Add, SIGN, 0), Some(0));
        assert_eq!(binary(Add, SIGN, SIGN), Some(SIGN));
        for v in [
            0.0,
            -0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            f64::MAX,
            -7.5,
            f64::INFINITY,
        ] {
            assert_eq!(narrow(widen(v.to_bits(), 52, 1023), 52, 1023), v.to_bits());
        }
    }
}

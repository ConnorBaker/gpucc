//! `PolyHashEndo64`: 16-byte `#[repr(C, align(16))]` modular polynomial rolling-hash endomorphism
//! `(m1, h1) * (m2, h2) = (m1 * m2 mod 2^64, (h1 * m2 + h2) mod 2^64)` with $O(1)$ invertible
//! substring queries over $\mathbb{Z}_{2^{64}}$ (RFC-0001).

use crate::{CopyMonoid, Monoid};

/// 16-byte aligned associative affine rolling-hash endomorphism
/// $x \mapsto \text{mul} \cdot x + \text{hash} \pmod{2^{64}}$.
///
/// Exact SPIR-V 1.6 `PhysicalStorageBuffer64` ABI layout (`PolyHashEndo64Mem`):
/// - byte offset 0: `mul: u64`
/// - byte offset 8: `hash: u64`
///
/// Strictly associative over $\mathbb{Z}_{2^{64}}$ for ALL `(mul, hash)` pairs, enabling parallel
/// prefix scans over translation units and ELF `SHF_STRINGS` tables with $O(1)$ substring queries.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PolyHashEndo64 {
    pub mul: u64,
    pub hash: u64,
}

const _: () = assert!(core::mem::size_of::<PolyHashEndo64>() == 16);
const _: () = assert!(core::mem::align_of::<PolyHashEndo64>() == 16);
const _: () = assert!(core::mem::offset_of!(PolyHashEndo64, mul) == 0);
const _: () = assert!(core::mem::offset_of!(PolyHashEndo64, hash) == 8);

/// Compute the multiplicative inverse of `x` in $\mathbb{Z}_{2^{64}}^\times$ via 5 Newton-Raphson
/// steps, returning `None` if `x` is even (`(x & 1) == 0`, not an invertible unit mod $2^{64}$).
#[inline(always)]
pub const fn invert_odd_u64(x: u64) -> Option<u64> {
    if (x & 1) == 0 {
        return None;
    }
    // x^-1 == x (mod 8) gives 3 exact bits for every odd x; 5 Newton steps 3 -> 6 -> 12 -> 24 -> 48 -> 64 bits.
    let mut inv = x;
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    Some(inv)
}

impl PolyHashEndo64 {
    pub const IDENTITY: Self = Self { mul: 1, hash: 0 };

    /// Odd 64-bit golden-ratio multiplier (invertible unit in $\mathbb{Z}_{2^{64}}^\times$).
    pub const DEFAULT_BASE: u64 = 0x9E37_79B9_7F4A_7C15;

    #[inline(always)]
    pub const fn new(mul: u64, hash: u64) -> Self {
        Self { mul, hash }
    }

    /// Map a 64-bit token `x` to `(base, x)` (`acc -> acc * base + x mod 2^64`).
    #[inline(always)]
    pub const fn from_token_with_base(base: u64, token: u64) -> Self {
        Self {
            mul: base,
            hash: token,
        }
    }

    /// Map a 64-bit token `x` using `DEFAULT_BASE`.
    #[inline(always)]
    pub const fn from_token(token: u64) -> Self {
        Self::from_token_with_base(Self::DEFAULT_BASE, token)
    }

    /// Map a single byte `b` to `(DEFAULT_BASE, (b as u64) + 1)` (1-biased so `"\0"` != `"\0\0"`).
    #[inline(always)]
    pub const fn from_byte(b: u8) -> Self {
        Self::from_token((b as u64) + 1)
    }

    /// Evaluate the affine rolling-hash endomorphism `acc * self.mul + self.hash (mod 2^64)`.
    #[inline(always)]
    pub const fn apply(self, acc: u64) -> u64 {
        acc.wrapping_mul(self.mul).wrapping_add(self.hash)
    }

    /// Recover the exact subrange monoid composition `in[l] ⊗ ... ⊗ in[r - 1]` in $O(1)$ time
    /// from prefix values `prefix_l = in[0..l]` and `prefix_r = in[0..r]` (requires odd `prefix_l.mul`).
    #[inline(always)]
    pub const fn slice_from_prefixes(prefix_l: Self, prefix_r: Self) -> Option<Self> {
        let Some(inv_ml) = invert_odd_u64(prefix_l.mul) else {
            return None;
        };
        let mul_sub = prefix_r.mul.wrapping_mul(inv_ml);
        let hash_sub = prefix_r
            .hash
            .wrapping_sub(prefix_l.hash.wrapping_mul(mul_sub));
        Some(Self {
            mul: mul_sub,
            hash: hash_sub,
        })
    }

    /// Query the exact subrange composition `in[l] ⊗ ... ⊗ in[r - 1]` in $O(1)$ time from a
    /// `(N + 1)`-element prefix slice (`prefixes[0] == IDENTITY`, `prefixes[k] = in[0..k]`).
    #[inline(always)]
    pub const fn slice_range(prefixes: &[Self], l: usize, r: usize) -> Option<Self> {
        if l > r || r >= prefixes.len() {
            return None;
        }
        Self::slice_from_prefixes(prefixes[l], prefixes[r])
    }

    #[inline(always)]
    pub const fn combine_const(self, rhs: Self) -> Self {
        Self {
            mul: self.mul.wrapping_mul(rhs.mul),
            hash: self.hash.wrapping_mul(rhs.mul).wrapping_add(rhs.hash),
        }
    }
}

impl Monoid for PolyHashEndo64 {
    #[inline(always)]
    fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline(always)]
    fn combine(&self, other: &Self) -> Self {
        self.combine_const(*other)
    }

    #[inline(always)]
    fn as_poly_hash_slice(items: &[Self]) -> Option<&[PolyHashEndo64]> {
        Some(items)
    }
}

impl CopyMonoid for PolyHashEndo64 {
    const IDENTITY: Self = Self::IDENTITY;
}

//! `LivenessGenKill`, `VRegBitSet`, & `LivenessTransfer`:
//! 16-byte `#[repr(C, align(16))]` 64-slot `(Gen, Kill)` dataflow semiring monoid (RFC-0001 §3.5.1)
//! and arbitrary-width virtual-register liveness transfer monoid (`512` vregs inline + overflow).

use crate::{CopyMonoid, Monoid};

/// 16-byte `#[repr(C, align(16))]` 64-slot `(Gen, Kill)` backward dataflow semiring monoid:
/// `f(live_out) = gen_use | (live_out & !kill_def)` (RFC-0001 §3.5.1).
///
/// Forward program-order composition (`self` executes BEFORE `other`):
/// - `gen_use = self.gen_use | (other.gen_use & !self.kill_def)`
/// - `kill_def = self.kill_def | other.kill_def`
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct LivenessGenKill {
    pub gen_use: u64,
    pub kill_def: u64,
}

const _: () = assert!(core::mem::size_of::<LivenessGenKill>() == 16);
const _: () = assert!(core::mem::align_of::<LivenessGenKill>() == 16);
const _: () = assert!(core::mem::offset_of!(LivenessGenKill, gen_use) == 0);
const _: () = assert!(core::mem::offset_of!(LivenessGenKill, kill_def) == 8);

impl LivenessGenKill {
    pub const IDENTITY: Self = Self {
        gen_use: 0,
        kill_def: 0,
    };

    /// Additive $\oplus$-identity (kills all 64 slots, generates none):
    /// `ZERO.join(x) == x == x.join(ZERO)` and `ZERO.combine_const(x) == ZERO`.
    pub const ZERO: Self = Self {
        gen_use: 0,
        kill_def: u64::MAX,
    };

    /// Multiplicative $\otimes$-identity (`(0, 0)`).
    pub const ONE: Self = Self::IDENTITY;

    #[inline(always)]
    pub const fn new(gen_use: u64, kill_def: u64) -> Self {
        Self { gen_use, kill_def }
    }

    /// Evaluate `live_in = gen_use | (live_out & !kill_def)`.
    #[inline(always)]
    pub const fn apply(self, live_out: u64) -> u64 {
        self.gen_use | (live_out & !self.kill_def)
    }

    /// Forward program-order composition (`self` before `rhs`):
    /// `(self ⊗ rhs).apply(live_out) == self.apply(rhs.apply(live_out))`.
    #[inline(always)]
    pub const fn combine_const(self, rhs: Self) -> Self {
        Self {
            gen_use: self.gen_use | (rhs.gen_use & !self.kill_def),
            kill_def: self.kill_def | rhs.kill_def,
        }
    }

    /// Semiring additive branch-join `self ⊕ rhs = (g1 | g2, k1 & k2)` (RFC-0001 §3.5.1):
    /// `(self ⊕ rhs).apply(X) == self.apply(X) | rhs.apply(X)`.
    #[inline(always)]
    pub const fn join(self, rhs: Self) -> Self {
        Self {
            gen_use: self.gen_use | rhs.gen_use,
            kill_def: self.kill_def & rhs.kill_def,
        }
    }

    /// 0-trip `while` Kleene closure `L* = IDENTITY ⊕ L = (gen_use, 0)`.
    #[inline(always)]
    pub const fn kleene_star(self) -> Self {
        Self {
            gen_use: self.gen_use,
            kill_def: 0,
        }
    }

    /// 1+-trip `do-while` Kleene-plus closure `L+ = L` (by idempotence `L ⊗ L == L`).
    #[inline(always)]
    pub const fn kleene_plus(self) -> Self {
        self
    }
}

impl Monoid for LivenessGenKill {
    #[inline(always)]
    fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline(always)]
    fn combine(&self, other: &Self) -> Self {
        self.combine_const(*other)
    }
}

impl CopyMonoid for LivenessGenKill {
    const IDENTITY: Self = Self::IDENTITY;
}

pub const INLINE_WORDS: usize = 8; // 512 vregs inline with zero heap allocation!

/// Arbitrary-width canonical bitset for virtual register liveness (closed under finite and
/// co-finite set algebra via `tail_fill`: `0` for finite sets, `u64::MAX` for co-finite sets).
#[derive(Clone, Debug, Eq)]
pub struct VRegBitSet {
    pub inline: [u64; INLINE_WORDS],
    pub overflow: Vec<u64>,
    pub tail_fill: u64,
}

impl PartialEq for VRegBitSet {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.inline != other.inline || self.tail_fill != other.tail_fill {
            return false;
        }
        let max_o = self.overflow.len().max(other.overflow.len());
        for k in 0..max_o {
            let a = self.overflow.get(k).copied().unwrap_or(self.tail_fill);
            let b = other.overflow.get(k).copied().unwrap_or(other.tail_fill);
            if a != b {
                return false;
            }
        }
        true
    }
}

impl core::hash::Hash for VRegBitSet {
    #[inline]
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.inline.hash(state);
        self.tail_fill.hash(state);
        let eff_len = self
            .overflow
            .iter()
            .rposition(|&w| w != self.tail_fill)
            .map_or(0, |idx| idx + 1);
        self.overflow[..eff_len].hash(state);
    }
}

impl Default for VRegBitSet {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl VRegBitSet {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            inline: [0; INLINE_WORDS],
            overflow: Vec::new(),
            tail_fill: 0,
        }
    }

    /// Universal virtual-register set ($\mathbb{N}$: every bit `0..` set to `1`), serving as
    /// the exact identity element for arbitrary-width [`Self::bit_and`] intersection.
    #[inline]
    pub const fn universe() -> Self {
        Self {
            inline: [u64::MAX; INLINE_WORDS],
            overflow: Vec::new(),
            tail_fill: u64::MAX,
        }
    }

    #[inline]
    pub fn from_u64(lo: u64) -> Self {
        let mut s = Self::empty();
        s.inline[0] = lo;
        s
    }

    #[inline]
    pub fn low_u64(&self) -> u64 {
        self.inline[0]
    }

    /// Set a bit, extending the explicit prefix only if the implicit bit changes.
    #[inline]
    pub fn set_bit(&mut self, bit: usize) {
        let w = bit / 64;
        let mask = 1u64 << (bit % 64);
        if w < INLINE_WORDS {
            self.inline[w] |= mask;
        } else {
            let ow = w - INLINE_WORDS;
            if ow >= self.overflow.len() {
                if self.tail_fill & mask != 0 {
                    return;
                }
                self.overflow.resize(ow + 1, self.tail_fill);
            }
            self.overflow[ow] |= mask;
            self.trim_canonical();
        }
    }

    #[inline]
    pub fn set(&mut self, bit: usize) {
        self.set_bit(bit);
    }

    #[inline]
    pub fn clear_bit(&mut self, bit: usize) {
        let w = bit / 64;
        let mask = 1u64 << (bit % 64);
        if w < INLINE_WORDS {
            self.inline[w] &= !mask;
        } else {
            let ow = w - INLINE_WORDS;
            if ow >= self.overflow.len() {
                if self.tail_fill == 0 {
                    return;
                }
                self.overflow.resize(ow + 1, self.tail_fill);
            }
            self.overflow[ow] &= !mask;
            self.trim_canonical();
        }
    }

    #[inline]
    pub fn contains(&self, bit: usize) -> bool {
        let w = bit / 64;
        let mask = 1u64 << (bit % 64);
        if w < INLINE_WORDS {
            (self.inline[w] & mask) != 0
        } else {
            let ow = w - INLINE_WORDS;
            self.overflow.get(ow).copied().unwrap_or(self.tail_fill) & mask != 0
        }
    }

    fn trim_canonical(&mut self) {
        while self.overflow.last() == Some(&self.tail_fill) {
            self.overflow.pop();
        }
    }

    #[inline]
    pub fn bit_or(&self, other: &Self) -> Self {
        let mut inline = [0u64; INLINE_WORDS];
        let mut i = 0;
        while i < INLINE_WORDS {
            inline[i] = self.inline[i] | other.inline[i];
            i += 1;
        }
        let max_o = self.overflow.len().max(other.overflow.len());
        let mut overflow = Vec::new();
        if max_o > 0 {
            overflow.resize(max_o, 0);
            for (k, slot) in overflow.iter_mut().enumerate() {
                let a = self.overflow.get(k).copied().unwrap_or(self.tail_fill);
                let b = other.overflow.get(k).copied().unwrap_or(other.tail_fill);
                *slot = a | b;
            }
        }
        let mut res = Self {
            inline,
            overflow,
            tail_fill: self.tail_fill | other.tail_fill,
        };
        res.trim_canonical();
        res
    }

    #[inline]
    pub fn bit_and(&self, other: &Self) -> Self {
        let mut inline = [0u64; INLINE_WORDS];
        let mut i = 0;
        while i < INLINE_WORDS {
            inline[i] = self.inline[i] & other.inline[i];
            i += 1;
        }
        let max_o = self.overflow.len().max(other.overflow.len());
        let mut overflow = Vec::new();
        if max_o > 0 {
            overflow.resize(max_o, 0);
            for (k, slot) in overflow.iter_mut().enumerate() {
                let a = self.overflow.get(k).copied().unwrap_or(self.tail_fill);
                let b = other.overflow.get(k).copied().unwrap_or(other.tail_fill);
                *slot = a & b;
            }
        }
        let mut res = Self {
            inline,
            overflow,
            tail_fill: self.tail_fill & other.tail_fill,
        };
        res.trim_canonical();
        res
    }

    #[inline]
    pub fn bit_or_assign(&mut self, other: &Self) {
        for i in 0..INLINE_WORDS {
            self.inline[i] |= other.inline[i];
        }
        let max_o = self.overflow.len().max(other.overflow.len());
        if max_o > 0 {
            if self.overflow.len() < max_o {
                self.overflow.resize(max_o, self.tail_fill);
            }
            for (k, slot) in self.overflow.iter_mut().enumerate() {
                let b = other.overflow.get(k).copied().unwrap_or(other.tail_fill);
                *slot |= b;
            }
        }
        self.tail_fill |= other.tail_fill;
        self.trim_canonical();
    }

    /// Set difference, including when either operand is co-finite.
    #[inline]
    pub fn and_not(&self, other: &Self) -> Self {
        Self::empty().or_with_and_not(self, other)
    }

    /// Compute `self | (other & !not_mask)`.
    #[inline]
    pub fn or_with_and_not(&self, other: &Self, not_mask: &Self) -> Self {
        let mut inline = [0u64; INLINE_WORDS];
        let mut i = 0;
        while i < INLINE_WORDS {
            inline[i] = self.inline[i] | (other.inline[i] & !not_mask.inline[i]);
            i += 1;
        }
        let max_o = self
            .overflow
            .len()
            .max(other.overflow.len())
            .max(not_mask.overflow.len());
        let mut overflow = Vec::new();
        if max_o > 0 {
            overflow.resize(max_o, 0);
            for (k, slot) in overflow.iter_mut().enumerate() {
                let a = self.overflow.get(k).copied().unwrap_or(self.tail_fill);
                let b = other.overflow.get(k).copied().unwrap_or(other.tail_fill);
                let c = not_mask
                    .overflow
                    .get(k)
                    .copied()
                    .unwrap_or(not_mask.tail_fill);
                *slot = a | (b & !c);
            }
        }
        let mut res = Self {
            inline,
            overflow,
            tail_fill: self.tail_fill | (other.tail_fill & !not_mask.tail_fill),
        };
        res.trim_canonical();
        res
    }

    pub fn for_each_set_bit<F: FnMut(usize)>(&self, mut f: F) {
        for (w_idx, &word) in self.inline.iter().enumerate() {
            let mut m = word;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                f(w_idx * 64 + b);
                m &= m - 1;
            }
        }
        for (ow_idx, &word) in self.overflow.iter().enumerate() {
            let mut m = word;
            let base = (INLINE_WORDS + ow_idx) * 64;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                f(base + b);
                m &= m - 1;
            }
        }
    }
}

/// Backward dataflow transfer function `L -> gen_use | (L & !kill_def)` over arbitrary vregs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LivenessTransfer {
    pub gen_use: VRegBitSet,
    pub kill_def: VRegBitSet,
}

impl From<LivenessGenKill> for LivenessTransfer {
    #[inline]
    fn from(gk: LivenessGenKill) -> Self {
        Self::new(gk.gen_use, gk.kill_def)
    }
}

impl LivenessTransfer {
    #[inline]
    pub fn new(gen_use_lo: u64, kill_def_lo: u64) -> Self {
        Self {
            gen_use: VRegBitSet::from_u64(gen_use_lo),
            kill_def: VRegBitSet::from_u64(kill_def_lo),
        }
    }

    #[inline]
    pub fn from_bitsets(gen_use: VRegBitSet, kill_def: VRegBitSet) -> Self {
        Self { gen_use, kill_def }
    }

    #[inline]
    pub fn from_uses_defs(uses: &[u32], defs: &[u32]) -> Self {
        let mut gen_use = VRegBitSet::empty();
        for &u in uses {
            gen_use.set(u as usize);
        }
        let mut kill_def = VRegBitSet::empty();
        for &d in defs {
            kill_def.set(d as usize);
        }
        Self { gen_use, kill_def }
    }

    /// Extract a 16-byte [`LivenessGenKill`] when all set bits fit inside `0..64`.
    #[inline]
    pub fn as_gen_kill64(&self) -> Option<LivenessGenKill> {
        if self.gen_use.tail_fill == 0
            && self.kill_def.tail_fill == 0
            && self.gen_use.overflow.iter().all(|&w| w == 0)
            && self.kill_def.overflow.iter().all(|&w| w == 0)
            && self.gen_use.inline[1..].iter().all(|&w| w == 0)
            && self.kill_def.inline[1..].iter().all(|&w| w == 0)
        {
            Some(LivenessGenKill::new(
                self.gen_use.inline[0],
                self.kill_def.inline[0],
            ))
        } else {
            None
        }
    }

    /// Semiring additive branch-join `self ⊕ other = (g1 | g2, k1 & k2)`:
    /// `(self ⊕ other).apply(X) == self.apply(X) | other.apply(X)`.
    #[inline]
    pub fn join(&self, other: &Self) -> Self {
        Self {
            gen_use: self.gen_use.bit_or(&other.gen_use),
            kill_def: self.kill_def.bit_and(&other.kill_def),
        }
    }

    /// 0-trip `while` Kleene closure `L* = 1 ⊕ L = (gen_use, ∅)`.
    #[inline]
    pub fn kleene_star(&self) -> Self {
        Self {
            gen_use: self.gen_use.clone(),
            kill_def: VRegBitSet::empty(),
        }
    }

    /// 1+-trip `do-while` Kleene-plus closure `L+ = L ⊗ L* = L`.
    #[inline]
    pub fn kleene_plus(&self) -> Self {
        self.clone()
    }

    /// Evaluate `live_in = gen_use | (live_out & !kill_def)`.
    #[inline]
    pub fn apply(&self, live_out: &VRegBitSet) -> VRegBitSet {
        self.gen_use.or_with_and_not(live_out, &self.kill_def)
    }

    /// Convenience 64-bit evaluation on word 0.
    #[inline]
    pub fn apply_u64(&self, live_out_lo: u64) -> u64 {
        self.apply(&VRegBitSet::from_u64(live_out_lo)).low_u64()
    }
}

impl Monoid for LivenessTransfer {
    #[inline]
    fn identity() -> Self {
        Self {
            gen_use: VRegBitSet::empty(),
            kill_def: VRegBitSet::empty(),
        }
    }

    /// Forward program-order composition: `self` executes BEFORE `other`,
    /// so `(self * other).apply(live_out) == self.apply(other.apply(live_out))`.
    #[inline]
    fn combine(&self, other: &Self) -> Self {
        Self {
            gen_use: self
                .gen_use
                .or_with_and_not(&other.gen_use, &self.kill_def),
            kill_def: self.kill_def.bit_or(&other.kill_def),
        }
    }
}

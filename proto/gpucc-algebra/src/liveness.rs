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

/// Arbitrary-width canonical bitset for virtual register liveness.
#[derive(Clone, Debug, Eq)]
pub struct VRegBitSet {
    pub inline: [u64; INLINE_WORDS],
    pub overflow: Vec<u64>,
}

impl PartialEq for VRegBitSet {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.inline != other.inline {
            return false;
        }
        let max_o = self.overflow.len().max(other.overflow.len());
        for k in 0..max_o {
            let a = self.overflow.get(k).copied().unwrap_or(0);
            let b = other.overflow.get(k).copied().unwrap_or(0);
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
        let eff_len = self
            .overflow
            .iter()
            .rposition(|&w| w != 0)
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

    #[inline]
    pub fn set(&mut self, bit: usize) {
        let w = bit / 64;
        let mask = 1u64 << (bit % 64);
        if w < INLINE_WORDS {
            self.inline[w] |= mask;
        } else {
            let ow = w - INLINE_WORDS;
            if ow >= self.overflow.len() {
                self.overflow.resize(ow + 1, 0);
            }
            self.overflow[ow] |= mask;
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
            self.overflow.get(ow).copied().unwrap_or(0) & mask != 0
        }
    }

    fn trim_canonical(&mut self) {
        while self.overflow.last() == Some(&0) {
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
            for k in 0..max_o {
                let a = self.overflow.get(k).copied().unwrap_or(0);
                let b = other.overflow.get(k).copied().unwrap_or(0);
                overflow[k] = a | b;
            }
        }
        let mut res = Self { inline, overflow };
        res.trim_canonical();
        res
    }

    #[inline]
    pub fn bit_or_assign(&mut self, other: &Self) {
        for i in 0..INLINE_WORDS {
            self.inline[i] |= other.inline[i];
        }
        if !other.overflow.is_empty() {
            if self.overflow.len() < other.overflow.len() {
                self.overflow.resize(other.overflow.len(), 0);
            }
            for (k, &v) in other.overflow.iter().enumerate() {
                self.overflow[k] |= v;
            }
        }
        self.trim_canonical();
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
        let max_o = self.overflow.len().max(other.overflow.len());
        let mut overflow = Vec::new();
        if max_o > 0 {
            overflow.resize(max_o, 0);
            for k in 0..max_o {
                let a = self.overflow.get(k).copied().unwrap_or(0);
                let b = other.overflow.get(k).copied().unwrap_or(0);
                let c = not_mask.overflow.get(k).copied().unwrap_or(0);
                overflow[k] = a | (b & !c);
            }
        }
        let mut res = Self { inline, overflow };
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
        if self.gen_use.overflow.iter().all(|&w| w == 0)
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

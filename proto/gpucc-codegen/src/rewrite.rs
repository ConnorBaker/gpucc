//! Cranelift *ISLE*-inspired declarative, terminating algebraic term-rewriting peephole engine,
//! [`KnownBits`] abstract-domain simplifier, strength-reduction pass, copy-chain compressor, and
//! target-aware [`AddrMode`] addressing-mode combiner.
//!
//! ### Rewrite Soundness & Termination
//! Every algebraic rule preserves exact modular two's-complement semantics over $\mathbb{Z}_{2^W}$
//! (`W in {32, 64}`) for **all** boundary bit patterns (`0, 1, -1, i64::MIN, i64::MAX, u64::MAX`),
//! and strictly reduces a well-founded term-complexity measure in a single forward SSA DAG sweep.
//! See [`crate::dataflow::rewrite_cfg`] for path-merged facts at joins and loop headers.

use rustc_hash::FxHashMap;

use crate::isa::TargetIsa;

/// Integer bit-width of an SSA operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum IntWidth {
    I32,
    #[default]
    I64,
}

impl IntWidth {
    #[inline]
    pub const fn bits(self) -> u32 {
        match self {
            Self::I32 => 32,
            Self::I64 => 64,
        }
    }

    #[inline]
    pub const fn mask(self) -> u64 {
        match self {
            Self::I32 => 0xFFFF_FFFF,
            Self::I64 => u64::MAX,
        }
    }

    #[inline]
    pub const fn shift_mask(self) -> u64 {
        (self.bits() as u64) - 1
    }

    /// Canonicalize a raw `i64` constant to this width (sign-extending 32-bit values, identity on 64-bit).
    #[inline]
    pub const fn trunc_const(self, val: i64) -> i64 {
        match self {
            Self::I32 => (val as i32) as i64,
            Self::I64 => val,
        }
    }

    /// Extract unsigned masked value in `0..=self.mask()`.
    #[inline]
    pub const fn to_unsigned(self, val: i64) -> u64 {
        (val as u64) & self.mask()
    }
}

/// Abstract bit-level knowledge `(known_zeros, known_ones)` over a 64-bit word.
/// Invariant: `(self.known_zeros & self.known_ones) == 0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KnownBits {
    pub known_zeros: u64,
    pub known_ones: u64,
}

impl KnownBits {
    pub const UNKNOWN: Self = Self {
        known_zeros: 0,
        known_ones: 0,
    };

    #[inline]
    pub const fn from_const(val: u64, width: IntWidth) -> Self {
        let m = width.mask();
        let v = val & m;
        Self {
            known_zeros: (!v) & m | (!m),
            known_ones: v,
        }
    }

    #[inline]
    pub const fn unknown(width: IntWidth) -> Self {
        Self {
            known_zeros: !width.mask(),
            known_ones: 0,
        }
    }

    /// Mask/zero-extend known-bit information to `width` (clearing `known_ones` above `width` and
    /// marking all bits above `width` as `known_zeros`).
    #[inline]
    pub const fn truncate_to(self, width: IntWidth) -> Self {
        let m = width.mask();
        Self {
            known_zeros: (self.known_zeros & m) | (!m),
            known_ones: self.known_ones & m,
        }
    }

    /// Combine two independent proofs about the *same* value (not a path merge).
    pub(crate) fn refine(self, other: Self) -> Self {
        let bits = Self {
            known_zeros: self.known_zeros | other.known_zeros,
            known_ones: self.known_ones | other.known_ones,
        };
        debug_assert_eq!(bits.known_zeros & bits.known_ones, 0);
        bits
    }

    fn sext32(self, width: IntWidth) -> Self {
        let mut bits = self.truncate_to(IntWidth::I32);
        if width == IntWidth::I64 {
            let sign = 1 << 31;
            if self.known_zeros & sign == 0 {
                bits.known_zeros &= IntWidth::I32.mask();
            }
            if self.known_ones & sign != 0 {
                bits.known_ones |= !IntWidth::I32.mask();
            }
        }
        bits
    }

    /// Largest guaranteed power-of-two alignment exponent (64 for zero).
    pub const fn min_alignment_log2(self) -> u32 {
        self.known_zeros.trailing_ones()
    }

    /// Returns `Some(c)` when every bit within `width` is statically known.
    #[inline]
    pub const fn as_const(self, width: IntWidth) -> Option<i64> {
        let m = width.mask();
        if ((self.known_zeros | self.known_ones) & m) == m {
            Some(width.trunc_const(self.known_ones as i64))
        } else {
            None
        }
    }

    #[inline]
    pub const fn bit_and(self, rhs: Self) -> Self {
        Self {
            known_zeros: self.known_zeros | rhs.known_zeros,
            known_ones: self.known_ones & rhs.known_ones,
        }
    }

    #[inline]
    pub const fn bit_or(self, rhs: Self) -> Self {
        Self {
            known_zeros: self.known_zeros & rhs.known_zeros,
            known_ones: self.known_ones | rhs.known_ones,
        }
    }

    #[inline]
    pub const fn bit_xor(self, rhs: Self, width: IntWidth) -> Self {
        let m = width.mask();
        let kz = ((self.known_zeros & rhs.known_zeros) | (self.known_ones & rhs.known_ones)) & m;
        let ko = ((self.known_zeros & rhs.known_ones) | (self.known_ones & rhs.known_zeros)) & m;
        Self {
            known_zeros: kz | (!m),
            known_ones: ko,
        }
    }

    #[inline]
    pub const fn shl_const(self, shift: u32, width: IntWidth) -> Self {
        let s = shift & (width.bits() - 1);
        let m = width.mask();
        let low_zeros = if s == 0 { 0 } else { (1u64 << s) - 1 };
        let kz = (((self.known_zeros & m) << s) | low_zeros) & m;
        let ko = ((self.known_ones & m) << s) & m;
        Self {
            known_zeros: kz | (!m),
            known_ones: ko,
        }
    }

    #[inline]
    pub const fn lshr_const(self, shift: u32, width: IntWidth) -> Self {
        let b = width.bits();
        let s = shift & (b - 1);
        let m = width.mask();
        let high_zeros = if s == 0 {
            0
        } else {
            m & !((1u64 << (b - s)) - 1)
        };
        let kz = (((self.known_zeros & m) >> s) | high_zeros) & m;
        let ko = ((self.known_ones & m) >> s) & m;
        Self {
            known_zeros: kz | (!m),
            known_ones: ko,
        }
    }

    #[inline]
    pub const fn ashr_const(self, shift: u32, width: IntWidth) -> Self {
        let b = width.bits();
        let s = shift & (b - 1);
        let m = width.mask();
        let sign_bit = 1u64 << (b - 1);
        let high_fill = if s == 0 {
            0
        } else {
            m & !((1u64 << (b - s)) - 1)
        };
        let sign_is_zero = (self.known_zeros & sign_bit) != 0;
        let sign_is_one = (self.known_ones & sign_bit) != 0;
        let kz = (((self.known_zeros & m) >> s) | if sign_is_zero { high_fill } else { 0 }) & m;
        let ko = (((self.known_ones & m) >> s) | if sign_is_one { high_fill } else { 0 }) & m;
        Self {
            known_zeros: kz | (!m),
            known_ones: ko,
        }
    }

    /// Exact carry-bounds [`KnownBits`] transfer for modular `lhs + rhs` (LLVM/Hacker's Delight).
    #[inline]
    pub const fn add(self, rhs: Self, width: IntWidth) -> Self {
        let m = width.mask();
        let lhs = self.truncate_to(width);
        let rhs = rhs.truncate_to(width);
        // When no bit position can be 1 in both operands, carry is identically 0 (`a + b == a | b`).
        if ((lhs.known_zeros | rhs.known_zeros) & m) == m {
            return lhs.bit_or(rhs);
        }
        let possible_sum_max =
            ((!lhs.known_zeros) & m).wrapping_add((!rhs.known_zeros) & m);
        let possible_sum_min =
            (lhs.known_ones & m).wrapping_add(rhs.known_ones & m);
        let carries_max = possible_sum_max ^ ((!lhs.known_zeros) & m) ^ ((!rhs.known_zeros) & m);
        let carries_min = possible_sum_min ^ (lhs.known_ones & m) ^ (rhs.known_ones & m);
        let uncertain_carry = (carries_max ^ carries_min) & m;
        let uncertain_lhs = (!(lhs.known_zeros | lhs.known_ones)) & m;
        let uncertain_rhs = (!(rhs.known_zeros | rhs.known_ones)) & m;
        let uncertain = uncertain_carry | uncertain_lhs | uncertain_rhs;
        let sample = possible_sum_min & m;
        Self {
            known_zeros: ((!sample) & (!uncertain) & m) | (!m),
            known_ones: sample & (!uncertain) & m,
        }
    }
}

/// Target-combined memory addressing mode synthesized from pointer arithmetic SSA trees.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AddrMode {
    /// `[base + offset]` — AArch64 `[Xn, #imm]` / `ldur [Xn, #simm9]`, x86-64 `disp32(%base)`,
    /// RISC-V `imm12(rs1)`, NVPTX `[%rd + imm32]`.
    BaseOffset { base: u32, offset: i64 },
    /// `[base + (index << scale_shift) + offset]` — x86-64 SIB `disp32(%base, %index, 1|2|4|8)`
    /// and AArch64 `[Xn, Xm, lsl #shift]` (when `base.is_some()` and `offset == 0`).
    ScaledIndex {
        base: Option<u32>,
        index: u32,
        scale_shift: u8,
        offset: i64,
    },
}

/// Flat SSA instruction view consumed and produced by the algebraic term-rewriting engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RewriteOp {
    ConstInt(i64),
    Add(u32, u32),
    Sub(u32, u32),
    Mul(u32, u32),
    UDiv(u32, u32),
    URem(u32, u32),
    And(u32, u32),
    Or(u32, u32),
    Xor(u32, u32),
    Shl(u32, u32),
    LShr(u32, u32),
    AShr(u32, u32),
    Copy(u32),
    /// Zero-extend the low 32 bits to the destination width.
    ZExt32(u32),
    /// Sign-extend the low 32 bits to the destination width.
    SExt32(u32),
    Load {
        addr: AddrMode,
        access_bytes: u32,
    },
    Store {
        val: u32,
        addr: AddrMode,
        access_bytes: u32,
    },
}

impl RewriteOp {
    /// Convenience constructor for an uncombined `[ptr + 0]` load.
    #[inline]
    pub const fn load_ptr(ptr: u32, access_bytes: u32) -> Self {
        Self::Load {
            addr: AddrMode::BaseOffset {
                base: ptr,
                offset: 0,
            },
            access_bytes,
        }
    }

    /// Convenience constructor for an uncombined `[ptr + 0]` store.
    #[inline]
    pub const fn store_ptr(val: u32, ptr: u32, access_bytes: u32) -> Self {
        Self::Store {
            val,
            addr: AddrMode::BaseOffset {
                base: ptr,
                offset: 0,
            },
            access_bytes,
        }
    }
}

/// One SSA instruction in the rewrite stream (`dst = op` at integer width `width`).
/// For `RewriteOp::Store`, `dst` is unused (`None`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RewriteInst {
    pub dst: Option<u32>,
    pub width: IntWidth,
    pub op: RewriteOp,
}

impl RewriteInst {
    #[inline]
    pub const fn def(dst: u32, width: IntWidth, op: RewriteOp) -> Self {
        Self {
            dst: Some(dst),
            width,
            op,
        }
    }

    #[inline]
    pub const fn store(val: u32, ptr: u32, access_bytes: u32) -> Self {
        Self {
            dst: None,
            width: IntWidth::I64,
            op: RewriteOp::store_ptr(val, ptr, access_bytes),
        }
    }
}

/// Counters tracking algebraic rules fired during a [`rewrite_function`] pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RewriteStats {
    pub constant_folds: u32,
    pub identities_simplified: u32,
    pub strength_reductions: u32,
    pub reassociations: u32,
    pub copy_compressions: u32,
    pub known_bits_simplifications: u32,
    pub addr_modes_combined: u32,
}

/// Rewritten instruction stream, [`KnownBits`] map, and rule statistics.
#[derive(Clone, Debug)]
pub struct RewriteResult {
    pub insts: Vec<RewriteInst>,
    pub known_bits: Vec<KnownBits>,
    pub stats: RewriteStats,
}

#[derive(Clone, Copy, Debug)]
enum ExprDef {
    Unknown,
    Const(i64, IntWidth),
    Copy { src: u32, width: IntWidth },
    AddConst { base: u32, imm: i64, width: IntWidth },
    AddReg { lhs: u32, rhs: u32, width: IntWidth },
    SubReg { lhs: u32, rhs: u32, width: IntWidth },
    AndConst { base: u32, imm: i64, width: IntWidth },
    OrConst { base: u32, imm: i64, width: IntWidth },
    XorConst { base: u32, imm: i64, width: IntWidth },
    XorReg { lhs: u32, rhs: u32, width: IntWidth },
    ShlConst { base: u32, shift: u32, width: IntWidth },
    LShrConst { base: u32, shift: u32, width: IntWidth },
    AShrConst { base: u32, shift: u32, width: IntWidth },
}

#[inline]
fn can_chase_copy(
    src: u32,
    copy_width: IntWidth,
    consumer_width: IntWidth,
    kb_ref: &[KnownBits],
) -> bool {
    if copy_width == IntWidth::I64 || consumer_width == IntWidth::I32 {
        return true;
    }
    // `copy_width == IntWidth::I32` consumed at `IntWidth::I64`: an `I32` copy zero-extends
    // `src` (`src & 0xFFFF_FFFF`), so forwarding `src` to a 64-bit consumer is sound iff `src`'s
    // upper 32 bits are already provably zero!
    const HIGH_32: u64 = !0xFFFF_FFFFu64;
    kb_ref
        .get(src as usize)
        .is_some_and(|k| (k.known_zeros & HIGH_32) == HIGH_32)
}

/// Run the terminating ISLE-inspired algebraic peephole, strength-reduction, [`KnownBits`],
/// copy-chain compression, and target-aware [`AddrMode`] combination pass over `insts`.
///
/// Any newly synthesized constant (e.g. shift counts from `x * 2^k -> x << k`, masks from
/// `x % 2^k -> x & (2^k - 1)`, or re-accumulated `c1 + c2`) is deduplicated via an [`FxHashMap`]
/// constant pool and emitted immediately before its first consumer so SSA dominance holds.
pub fn rewrite_function(
    insts: &[RewriteInst],
    num_vregs: usize,
    isa: Option<&dyn TargetIsa>,
) -> RewriteResult {
    rewrite_with_facts(insts, count_vregs(insts, num_vregs), isa, &[], &[])
}

pub(crate) fn count_vregs(insts: &[RewriteInst], num_vregs: usize) -> usize {
    let mut max_vreg = num_vregs;
    for inst in insts {
        if let Some(d) = inst.dst {
            max_vreg = max_vreg.max((d as usize) + 1);
        }
        match inst.op {
            RewriteOp::Add(a, b)
            | RewriteOp::Sub(a, b)
            | RewriteOp::Mul(a, b)
            | RewriteOp::UDiv(a, b)
            | RewriteOp::URem(a, b)
            | RewriteOp::And(a, b)
            | RewriteOp::Or(a, b)
            | RewriteOp::Xor(a, b)
            | RewriteOp::Shl(a, b)
            | RewriteOp::LShr(a, b)
            | RewriteOp::AShr(a, b) => {
                max_vreg = max_vreg.max((a as usize).max(b as usize) + 1);
            }
            RewriteOp::Copy(a) | RewriteOp::ZExt32(a) | RewriteOp::SExt32(a) => {
                max_vreg = max_vreg.max((a as usize) + 1);
            }
            RewriteOp::Load { addr, .. } => max_vreg = max_vreg.max(max_addr_vreg(addr) + 1),
            RewriteOp::Store { val, addr, .. } => {
                max_vreg = max_vreg.max((val as usize).max(max_addr_vreg(addr)) + 1);
            }
            RewriteOp::ConstInt(_) => {}
        }
    }

    max_vreg
}

/// Import only value facts. Expression trees, copy links, and synthesized constants
/// are block-local: no definition in a different block is assumed to dominate.
pub(crate) fn rewrite_with_facts(
    insts: &[RewriteInst],
    max_vreg: usize,
    isa: Option<&dyn TargetIsa>,
    entry: &[KnownBits],
    outputs: &[Option<KnownBits>],
) -> RewriteResult {
    // Track remaining future definitions per vreg: a vreg `v` is immutable from the current
    // program point onward iff `remaining_defs[v] == 0`, making copy-propagation and tree
    // rewriting 100% sound on BOTH pure SSA and non-SSA mutable-register instruction streams!
    let mut remaining_defs = vec![0u32; max_vreg];
    for inst in insts {
        if let Some(d) = inst.dst {
            remaining_defs[d as usize] += 1;
        }
    }

    let mut defs = vec![ExprDef::Unknown; max_vreg];
    let mut kb = vec![KnownBits::UNKNOWN; max_vreg];
    kb[..entry.len()].copy_from_slice(entry);
    let mut const_pool: FxHashMap<(IntWidth, i64), u32> = FxHashMap::default();
    let mut next_fresh_vreg = max_vreg as u32;
    let mut out = Vec::with_capacity(insts.len() + 8);
    let mut stats = RewriteStats::default();

    let resolve_copy = |mut v: u32,
                        consumer_width: IntWidth,
                        defs_ref: &[ExprDef],
                        kb_ref: &[KnownBits],
                        stats_ref: &mut RewriteStats|
     -> u32 {
        let mut hops = 0usize;
        let limit = defs_ref.len();
        while (v as usize) < defs_ref.len() && hops < limit {
            if let ExprDef::Copy {
                src,
                width: copy_width,
            } = defs_ref[v as usize]
            {
                if src == v || !can_chase_copy(src, copy_width, consumer_width, kb_ref) {
                    break;
                }
                v = src;
                hops += 1;
            } else {
                break;
            }
        }
        if hops > 0 {
            stats_ref.copy_compressions += 1;
        }
        v
    };

    let mut materialize_const = |val: i64,
                                 width: IntWidth,
                                 out_ref: &mut Vec<RewriteInst>,
                                 defs_ref: &mut Vec<ExprDef>,
                                 kb_ref: &mut Vec<KnownBits>,
                                 pool: &mut FxHashMap<(IntWidth, i64), u32>|
     -> u32 {
        let c = width.trunc_const(val);
        if let Some(&existing) = pool.get(&(width, c)) {
            return existing;
        }
        let v = next_fresh_vreg;
        next_fresh_vreg += 1;
        defs_ref.push(ExprDef::Const(c, width));
        kb_ref.push(KnownBits::from_const(width.to_unsigned(c), width));
        pool.insert((width, c), v);
        out_ref.push(RewriteInst::def(v, width, RewriteOp::ConstInt(c)));
        v
    };

    for (index, &inst) in insts.iter().enumerate() {
        let width = inst.width;
        let all_ones = width.trunc_const(-1);

        // Handle stores (no destination vreg).
        if let RewriteOp::Store {
            val,
            addr,
            access_bytes,
        } = inst.op
        {
            let v = resolve_copy(val, width, &defs, &kb, &mut stats);
            let resolved_addr = resolve_addr_copies(addr, &defs, &kb, &mut stats);
            let combined = combine_addr_mode_internal(resolved_addr, access_bytes, &defs, &kb, isa);
            if combined != resolved_addr {
                stats.addr_modes_combined += 1;
            }
            out.push(RewriteInst {
                dst: None,
                width,
                op: RewriteOp::Store {
                    val: v,
                    addr: combined,
                    access_bytes,
                },
            });
            continue;
        }

        let Some(dst) = inst.dst else {
            out.push(inst);
            continue;
        };
        if (dst as usize) < remaining_defs.len() && remaining_defs[dst as usize] > 0 {
            remaining_defs[dst as usize] -= 1;
        }
        let is_immutable_after_def =
            (dst as usize) >= remaining_defs.len() || remaining_defs[dst as usize] == 0;

        let get_const = |v: u32, defs_ref: &[ExprDef], kb_ref: &[KnownBits]| -> Option<i64> {
            let idx = v as usize;
            if idx >= defs_ref.len() {
                return None;
            }
            if let ExprDef::Const(c, w) = defs_ref[idx] {
                if w == width {
                    return Some(width.trunc_const(c));
                }
            }
            if idx < kb_ref.len() {
                if let Some(c) = kb_ref[idx].as_const(width) {
                    return Some(c);
                }
            }
            None
        };

        let get_kb = |v: u32, kb_ref: &[KnownBits]| -> KnownBits {
            kb_ref
                .get(v as usize)
                .copied()
                .unwrap_or(KnownBits::UNKNOWN)
                .truncate_to(width)
        };

        let rewritten_op = match inst.op {
            RewriteOp::ConstInt(raw_c) => {
                let c = width.trunc_const(raw_c);
                if is_immutable_after_def {
                    const_pool.entry((width, c)).or_insert(dst);
                }
                RewriteOp::ConstInt(c)
            }
            RewriteOp::Copy(src0) => {
                let s = resolve_copy(src0, width, &defs, &kb, &mut stats);
                if let Some(c) = get_const(s, &defs, &kb) {
                    stats.constant_folds += 1;
                    RewriteOp::ConstInt(c)
                } else {
                    RewriteOp::Copy(s)
                }
            }
            RewriteOp::ZExt32(src) | RewriteOp::SExt32(src) => {
                // Forwarding through a narrow copy on the strength of the low word
                // alone would make a subsequent I64 identity replacement unsound.
                let s = resolve_copy(src, width, &defs, &kb, &mut stats);
                let bits = get_kb(s, &kb);
                let high = !IntWidth::I32.mask();
                let redundant = match inst.op {
                    RewriteOp::ZExt32(_) => bits.known_zeros & high == high,
                    _ => {
                        // For sign extension the sign bit must agree with *all*
                        // high bits. Zero high word alone is insufficient.
                        let mask = high | (1 << 31);
                        bits.known_zeros & mask == mask || bits.known_ones & mask == mask
                    }
                };
                if width == IntWidth::I32 || redundant {
                    stats.known_bits_simplifications += 1;
                    RewriteOp::Copy(s)
                } else if matches!(inst.op, RewriteOp::ZExt32(_)) {
                    RewriteOp::ZExt32(s)
                } else {
                    RewriteOp::SExt32(s)
                }
            }
            RewriteOp::Load { addr, access_bytes } => {
                let resolved_addr = resolve_addr_copies(addr, &defs, &kb, &mut stats);
                let combined =
                    combine_addr_mode_internal(resolved_addr, access_bytes, &defs, &kb, isa);
                if combined != resolved_addr {
                    stats.addr_modes_combined += 1;
                }
                RewriteOp::Load {
                    addr: combined,
                    access_bytes,
                }
            }
            RewriteOp::Add(raw_a, raw_b) => {
                let mut a = resolve_copy(raw_a, width, &defs, &kb, &mut stats);
                let mut b = resolve_copy(raw_b, width, &defs, &kb, &mut stats);
                // Canonicalize commutative constant to RHS (`0 + x -> x + 0`, `c + x -> x + c`).
                if get_const(a, &defs, &kb).is_some() && get_const(b, &defs, &kb).is_none() {
                    core::mem::swap(&mut a, &mut b);
                }
                match (get_const(a, &defs, &kb), get_const(b, &defs, &kb)) {
                    (Some(ca), Some(cb)) => {
                        stats.constant_folds += 1;
                        RewriteOp::ConstInt(width.trunc_const(ca.wrapping_add(cb)))
                    }
                    (_, Some(0)) => {
                        stats.identities_simplified += 1;
                        RewriteOp::Copy(a)
                    }
                    (None, Some(c2)) => {
                        if let ExprDef::AddConst {
                            base,
                            imm: c1,
                            width: w1,
                        } = defs[a as usize]
                        {
                            if w1 == width {
                                stats.reassociations += 1;
                                let sum = width.trunc_const(c1.wrapping_add(c2));
                                if sum == 0 {
                                    stats.identities_simplified += 1;
                                    RewriteOp::Copy(base)
                                } else {
                                    let cv = materialize_const(
                                        sum,
                                        width,
                                        &mut out,
                                        &mut defs,
                                        &mut kb,
                                        &mut const_pool,
                                    );
                                    RewriteOp::Add(base, cv)
                                }
                            } else {
                                RewriteOp::Add(a, b)
                            }
                        } else {
                            RewriteOp::Add(a, b)
                        }
                    }
                    (None, None) => {
                        // `(x - y) + y -> x`
                        if let ExprDef::SubReg {
                            lhs: x,
                            rhs: y,
                            width: w1,
                        } = defs[a as usize]
                        {
                            if w1 == width && y == b {
                                stats.identities_simplified += 1;
                                RewriteOp::Copy(x)
                            } else {
                                RewriteOp::Add(a, b)
                            }
                        } else if let ExprDef::SubReg {
                            lhs: x,
                            rhs: y,
                            width: w1,
                        } = defs[b as usize]
                        {
                            if w1 == width && y == a {
                                stats.identities_simplified += 1;
                                RewriteOp::Copy(x)
                            } else {
                                RewriteOp::Add(a, b)
                            }
                        } else {
                            RewriteOp::Add(a, b)
                        }
                    }
                    (Some(_), None) => RewriteOp::Add(a, b),
                }
            }
            RewriteOp::Sub(raw_a, raw_b) => {
                let a = resolve_copy(raw_a, width, &defs, &kb, &mut stats);
                let b = resolve_copy(raw_b, width, &defs, &kb, &mut stats);
                if a == b {
                    stats.identities_simplified += 1;
                    RewriteOp::ConstInt(0)
                } else {
                    match (get_const(a, &defs, &kb), get_const(b, &defs, &kb)) {
                        (Some(ca), Some(cb)) => {
                            stats.constant_folds += 1;
                            RewriteOp::ConstInt(width.trunc_const(ca.wrapping_sub(cb)))
                        }
                        (_, Some(0)) => {
                            stats.identities_simplified += 1;
                            RewriteOp::Copy(a)
                        }
                        (None, Some(c2)) => {
                            // Canonicalize `x - c2` into `x + (-c2)` and reassociate `(x + c1) - c2`!
                            let neg_c2 = width.trunc_const(c2.wrapping_neg());
                            if let ExprDef::AddConst {
                                base,
                                imm: c1,
                                width: w1,
                            } = defs[a as usize]
                            {
                                if w1 == width {
                                    stats.reassociations += 1;
                                    let sum = width.trunc_const(c1.wrapping_add(neg_c2));
                                    if sum == 0 {
                                        stats.identities_simplified += 1;
                                        RewriteOp::Copy(base)
                                    } else {
                                        let cv = materialize_const(
                                            sum,
                                            width,
                                            &mut out,
                                            &mut defs,
                                            &mut kb,
                                            &mut const_pool,
                                        );
                                        RewriteOp::Add(base, cv)
                                    }
                                } else {
                                    RewriteOp::Sub(a, b)
                                }
                            } else {
                                RewriteOp::Sub(a, b)
                            }
                        }
                        (_, None) => {
                            // `(x + y) - y -> x` and `(y + x) - y -> x`
                            if let ExprDef::AddReg {
                                lhs,
                                rhs,
                                width: w1,
                            } = defs[a as usize]
                            {
                                if w1 == width && rhs == b {
                                    stats.identities_simplified += 1;
                                    RewriteOp::Copy(lhs)
                                } else if w1 == width && lhs == b {
                                    stats.identities_simplified += 1;
                                    RewriteOp::Copy(rhs)
                                } else {
                                    RewriteOp::Sub(a, b)
                                }
                            } else {
                                RewriteOp::Sub(a, b)
                            }
                        }
                    }
                }
            }
            RewriteOp::Mul(raw_a, raw_b) => {
                let mut a = resolve_copy(raw_a, width, &defs, &kb, &mut stats);
                let mut b = resolve_copy(raw_b, width, &defs, &kb, &mut stats);
                if get_const(a, &defs, &kb).is_some() && get_const(b, &defs, &kb).is_none() {
                    core::mem::swap(&mut a, &mut b);
                }
                match (get_const(a, &defs, &kb), get_const(b, &defs, &kb)) {
                    (Some(ca), Some(cb)) => {
                        stats.constant_folds += 1;
                        RewriteOp::ConstInt(width.trunc_const(ca.wrapping_mul(cb)))
                    }
                    (_, Some(0)) => {
                        stats.identities_simplified += 1;
                        RewriteOp::ConstInt(0)
                    }
                    (_, Some(1)) => {
                        stats.identities_simplified += 1;
                        RewriteOp::Copy(a)
                    }
                    (None, Some(c)) => {
                        let u = width.to_unsigned(c);
                        if u.is_power_of_two() {
                            let k = u.trailing_zeros();
                            stats.strength_reductions += 1;
                            let sv = materialize_const(
                                i64::from(k),
                                width,
                                &mut out,
                                &mut defs,
                                &mut kb,
                                &mut const_pool,
                            );
                            RewriteOp::Shl(a, sv)
                        } else {
                            RewriteOp::Mul(a, b)
                        }
                    }
                    _ => RewriteOp::Mul(a, b),
                }
            }
            RewriteOp::UDiv(raw_a, raw_b) => {
                let a = resolve_copy(raw_a, width, &defs, &kb, &mut stats);
                let b = resolve_copy(raw_b, width, &defs, &kb, &mut stats);
                match (get_const(a, &defs, &kb), get_const(b, &defs, &kb)) {
                    (Some(ca), Some(cb)) if width.to_unsigned(cb) != 0 => {
                        stats.constant_folds += 1;
                        let q = width.to_unsigned(ca) / width.to_unsigned(cb);
                        RewriteOp::ConstInt(width.trunc_const(q as i64))
                    }
                    (_, Some(cb)) if width.to_unsigned(cb) == 1 => {
                        stats.identities_simplified += 1;
                        RewriteOp::Copy(a)
                    }
                    (Some(0), Some(cb)) if width.to_unsigned(cb) != 0 => {
                        stats.identities_simplified += 1;
                        RewriteOp::ConstInt(0)
                    }
                    (None, Some(cb)) if width.to_unsigned(cb).is_power_of_two() => {
                        let k = width.to_unsigned(cb).trailing_zeros();
                        stats.strength_reductions += 1;
                        let sv = materialize_const(
                            i64::from(k),
                            width,
                            &mut out,
                            &mut defs,
                            &mut kb,
                            &mut const_pool,
                        );
                        RewriteOp::LShr(a, sv)
                    }
                    _ => RewriteOp::UDiv(a, b),
                }
            }
            RewriteOp::URem(raw_a, raw_b) => {
                let a = resolve_copy(raw_a, width, &defs, &kb, &mut stats);
                let b = resolve_copy(raw_b, width, &defs, &kb, &mut stats);
                match (get_const(a, &defs, &kb), get_const(b, &defs, &kb)) {
                    (Some(ca), Some(cb)) if width.to_unsigned(cb) != 0 => {
                        stats.constant_folds += 1;
                        let r = width.to_unsigned(ca) % width.to_unsigned(cb);
                        RewriteOp::ConstInt(width.trunc_const(r as i64))
                    }
                    (_, Some(cb)) if width.to_unsigned(cb) == 1 => {
                        stats.identities_simplified += 1;
                        RewriteOp::ConstInt(0)
                    }
                    (Some(0), Some(cb)) if width.to_unsigned(cb) != 0 => {
                        stats.identities_simplified += 1;
                        RewriteOp::ConstInt(0)
                    }
                    (None, Some(cb)) if width.to_unsigned(cb).is_power_of_two() => {
                        let u = width.to_unsigned(cb);
                        let mask_val = width.trunc_const((u - 1) as i64);
                        // KnownBits fast path: if `a` already has all bits outside `u - 1` known-zero,
                        // `a % 2^k` reduces all the way to `Copy(a)`!
                        let kb_a = get_kb(a, &kb);
                        let clear_bits = (!width.to_unsigned(mask_val)) & width.mask();
                        if (clear_bits & !kb_a.known_zeros) == 0 {
                            stats.known_bits_simplifications += 1;
                            RewriteOp::Copy(a)
                        } else {
                            stats.strength_reductions += 1;
                            let mv = materialize_const(
                                mask_val,
                                width,
                                &mut out,
                                &mut defs,
                                &mut kb,
                                &mut const_pool,
                            );
                            RewriteOp::And(a, mv)
                        }
                    }
                    _ => RewriteOp::URem(a, b),
                }
            }
            RewriteOp::And(raw_a, raw_b) => {
                let mut a = resolve_copy(raw_a, width, &defs, &kb, &mut stats);
                let mut b = resolve_copy(raw_b, width, &defs, &kb, &mut stats);
                if a == b {
                    stats.identities_simplified += 1;
                    RewriteOp::Copy(a)
                } else {
                    if get_const(a, &defs, &kb).is_some() && get_const(b, &defs, &kb).is_none() {
                        core::mem::swap(&mut a, &mut b);
                    }
                    let kb_a = get_kb(a, &kb);
                    let kb_b = get_kb(b, &kb);
                    match (get_const(a, &defs, &kb), get_const(b, &defs, &kb)) {
                        (Some(ca), Some(cb)) => {
                            stats.constant_folds += 1;
                            RewriteOp::ConstInt(width.trunc_const(ca & cb))
                        }
                        (_, Some(0)) => {
                            stats.identities_simplified += 1;
                            RewriteOp::ConstInt(0)
                        }
                        (_, Some(c)) if c == all_ones => {
                            stats.identities_simplified += 1;
                            RewriteOp::Copy(a)
                        }
                        _ if ((kb_a.known_zeros | kb_b.known_zeros) & width.mask())
                            == width.mask() =>
                        {
                            stats.known_bits_simplifications += 1;
                            RewriteOp::ConstInt(0)
                        }
                        (None, Some(mask_c)) => {
                            let mask_u = width.to_unsigned(mask_c);
                            let cleared = (!mask_u) & width.mask();
                            if (cleared & !kb_a.known_zeros) == 0 {
                                // Every bit cleared by `mask_c` is ALREADY provably 0 in `a`!
                                stats.known_bits_simplifications += 1;
                                RewriteOp::Copy(a)
                            } else if let ExprDef::AndConst {
                                base,
                                imm: c1,
                                width: w1,
                            } = defs[a as usize]
                            {
                                if w1 == width {
                                    stats.reassociations += 1;
                                    let combined = width.trunc_const(c1 & mask_c);
                                    if combined == 0 {
                                        RewriteOp::ConstInt(0)
                                    } else {
                                        let cv = materialize_const(
                                            combined,
                                            width,
                                            &mut out,
                                            &mut defs,
                                            &mut kb,
                                            &mut const_pool,
                                        );
                                        RewriteOp::And(base, cv)
                                    }
                                } else {
                                    RewriteOp::And(a, b)
                                }
                            } else {
                                RewriteOp::And(a, b)
                            }
                        }
                        _ => RewriteOp::And(a, b),
                    }
                }
            }
            RewriteOp::Or(raw_a, raw_b) => {
                let mut a = resolve_copy(raw_a, width, &defs, &kb, &mut stats);
                let mut b = resolve_copy(raw_b, width, &defs, &kb, &mut stats);
                if a == b {
                    stats.identities_simplified += 1;
                    RewriteOp::Copy(a)
                } else {
                    if get_const(a, &defs, &kb).is_some() && get_const(b, &defs, &kb).is_none() {
                        core::mem::swap(&mut a, &mut b);
                    }
                    let kb_a = get_kb(a, &kb);
                    match (get_const(a, &defs, &kb), get_const(b, &defs, &kb)) {
                        (Some(ca), Some(cb)) => {
                            stats.constant_folds += 1;
                            RewriteOp::ConstInt(width.trunc_const(ca | cb))
                        }
                        (_, Some(0)) => {
                            stats.identities_simplified += 1;
                            RewriteOp::Copy(a)
                        }
                        (_, Some(c)) if c == all_ones => {
                            stats.identities_simplified += 1;
                            RewriteOp::ConstInt(all_ones)
                        }
                        (None, Some(mask_c)) => {
                            let mask_u = width.to_unsigned(mask_c);
                            if (mask_u & !kb_a.known_ones) == 0 {
                                stats.known_bits_simplifications += 1;
                                RewriteOp::Copy(a)
                            } else if let ExprDef::OrConst {
                                base,
                                imm: c1,
                                width: w1,
                            } = defs[a as usize]
                            {
                                if w1 == width {
                                    stats.reassociations += 1;
                                    let combined = width.trunc_const(c1 | mask_c);
                                    if combined == all_ones {
                                        RewriteOp::ConstInt(all_ones)
                                    } else {
                                        let cv = materialize_const(
                                            combined,
                                            width,
                                            &mut out,
                                            &mut defs,
                                            &mut kb,
                                            &mut const_pool,
                                        );
                                        RewriteOp::Or(base, cv)
                                    }
                                } else {
                                    RewriteOp::Or(a, b)
                                }
                            } else {
                                RewriteOp::Or(a, b)
                            }
                        }
                        _ => RewriteOp::Or(a, b),
                    }
                }
            }
            RewriteOp::Xor(raw_a, raw_b) => {
                let mut a = resolve_copy(raw_a, width, &defs, &kb, &mut stats);
                let mut b = resolve_copy(raw_b, width, &defs, &kb, &mut stats);
                if a == b {
                    stats.identities_simplified += 1;
                    RewriteOp::ConstInt(0)
                } else {
                    if get_const(a, &defs, &kb).is_some() && get_const(b, &defs, &kb).is_none() {
                        core::mem::swap(&mut a, &mut b);
                    }
                    match (get_const(a, &defs, &kb), get_const(b, &defs, &kb)) {
                        (Some(ca), Some(cb)) => {
                            stats.constant_folds += 1;
                            RewriteOp::ConstInt(width.trunc_const(ca ^ cb))
                        }
                        (_, Some(0)) => {
                            stats.identities_simplified += 1;
                            RewriteOp::Copy(a)
                        }
                        (None, Some(c2)) => {
                            if let ExprDef::XorConst {
                                base,
                                imm: c1,
                                width: w1,
                            } = defs[a as usize]
                            {
                                if w1 == width {
                                    stats.reassociations += 1;
                                    let combined = width.trunc_const(c1 ^ c2);
                                    if combined == 0 {
                                        stats.identities_simplified += 1;
                                        RewriteOp::Copy(base)
                                    } else {
                                        let cv = materialize_const(
                                            combined,
                                            width,
                                            &mut out,
                                            &mut defs,
                                            &mut kb,
                                            &mut const_pool,
                                        );
                                        RewriteOp::Xor(base, cv)
                                    }
                                } else {
                                    RewriteOp::Xor(a, b)
                                }
                            } else {
                                RewriteOp::Xor(a, b)
                            }
                        }
                        (None, None) => {
                            // `(x ^ y) ^ y -> x` and `(y ^ x) ^ y -> x`
                            if let ExprDef::XorReg {
                                lhs,
                                rhs,
                                width: w1,
                            } = defs[a as usize]
                            {
                                if w1 == width && rhs == b {
                                    stats.identities_simplified += 1;
                                    RewriteOp::Copy(lhs)
                                } else if w1 == width && lhs == b {
                                    stats.identities_simplified += 1;
                                    RewriteOp::Copy(rhs)
                                } else {
                                    RewriteOp::Xor(a, b)
                                }
                            } else {
                                RewriteOp::Xor(a, b)
                            }
                        }
                        (Some(_), None) => RewriteOp::Xor(a, b),
                    }
                }
            }
            RewriteOp::Shl(raw_a, raw_b) => {
                let a = resolve_copy(raw_a, width, &defs, &kb, &mut stats);
                let b = resolve_copy(raw_b, width, &defs, &kb, &mut stats);
                match (get_const(a, &defs, &kb), get_const(b, &defs, &kb)) {
                    (Some(ca), Some(cb)) => {
                        stats.constant_folds += 1;
                        let s = (cb as u64 & width.shift_mask()) as u32;
                        let res = width.to_unsigned(ca).wrapping_shl(s);
                        RewriteOp::ConstInt(width.trunc_const(res as i64))
                    }
                    (Some(0), _) => {
                        stats.identities_simplified += 1;
                        RewriteOp::ConstInt(0)
                    }
                    (_, Some(cb)) if (cb as u64 & width.shift_mask()) == 0 => {
                        stats.identities_simplified += 1;
                        RewriteOp::Copy(a)
                    }
                    (None, Some(cb)) => {
                        let s2 = (cb as u64 & width.shift_mask()) as u32;
                        if let ExprDef::ShlConst {
                            base,
                            shift: s1,
                            width: w1,
                        } = defs[a as usize]
                        {
                            if w1 == width {
                                stats.reassociations += 1;
                                let total = s1 + s2;
                                if total >= width.bits() {
                                    RewriteOp::ConstInt(0)
                                } else {
                                    let sv = materialize_const(
                                        i64::from(total),
                                        width,
                                        &mut out,
                                        &mut defs,
                                        &mut kb,
                                        &mut const_pool,
                                    );
                                    RewriteOp::Shl(base, sv)
                                }
                            } else {
                                RewriteOp::Shl(a, b)
                            }
                        } else {
                            RewriteOp::Shl(a, b)
                        }
                    }
                    _ => RewriteOp::Shl(a, b),
                }
            }
            RewriteOp::LShr(raw_a, raw_b) => {
                let a = resolve_copy(raw_a, width, &defs, &kb, &mut stats);
                let b = resolve_copy(raw_b, width, &defs, &kb, &mut stats);
                match (get_const(a, &defs, &kb), get_const(b, &defs, &kb)) {
                    (Some(ca), Some(cb)) => {
                        stats.constant_folds += 1;
                        let s = (cb as u64 & width.shift_mask()) as u32;
                        let res = width.to_unsigned(ca).wrapping_shr(s);
                        RewriteOp::ConstInt(width.trunc_const(res as i64))
                    }
                    (Some(0), _) => {
                        stats.identities_simplified += 1;
                        RewriteOp::ConstInt(0)
                    }
                    (_, Some(cb)) if (cb as u64 & width.shift_mask()) == 0 => {
                        stats.identities_simplified += 1;
                        RewriteOp::Copy(a)
                    }
                    (None, Some(cb)) => {
                        let s2 = (cb as u64 & width.shift_mask()) as u32;
                        if let ExprDef::LShrConst {
                            base,
                            shift: s1,
                            width: w1,
                        } = defs[a as usize]
                        {
                            if w1 == width {
                                stats.reassociations += 1;
                                let total = s1 + s2;
                                if total >= width.bits() {
                                    RewriteOp::ConstInt(0)
                                } else {
                                    let sv = materialize_const(
                                        i64::from(total),
                                        width,
                                        &mut out,
                                        &mut defs,
                                        &mut kb,
                                        &mut const_pool,
                                    );
                                    RewriteOp::LShr(base, sv)
                                }
                            } else {
                                RewriteOp::LShr(a, b)
                            }
                        } else {
                            RewriteOp::LShr(a, b)
                        }
                    }
                    _ => RewriteOp::LShr(a, b),
                }
            }
            RewriteOp::AShr(raw_a, raw_b) => {
                let a = resolve_copy(raw_a, width, &defs, &kb, &mut stats);
                let b = resolve_copy(raw_b, width, &defs, &kb, &mut stats);
                match (get_const(a, &defs, &kb), get_const(b, &defs, &kb)) {
                    (Some(ca), Some(cb)) => {
                        stats.constant_folds += 1;
                        let s = (cb as u64 & width.shift_mask()) as u32;
                        let signed = width.trunc_const(ca);
                        RewriteOp::ConstInt(width.trunc_const(signed.wrapping_shr(s)))
                    }
                    (Some(0), _) => {
                        stats.identities_simplified += 1;
                        RewriteOp::ConstInt(0)
                    }
                    (Some(c), _) if c == all_ones => {
                        stats.identities_simplified += 1;
                        RewriteOp::ConstInt(all_ones)
                    }
                    (_, Some(cb)) if (cb as u64 & width.shift_mask()) == 0 => {
                        stats.identities_simplified += 1;
                        RewriteOp::Copy(a)
                    }
                    (None, Some(cb)) => {
                        let s2 = (cb as u64 & width.shift_mask()) as u32;
                        if let ExprDef::AShrConst {
                            base,
                            shift: s1,
                            width: w1,
                        } = defs[a as usize]
                        {
                            if w1 == width {
                                stats.reassociations += 1;
                                let total = (s1 + s2).min(width.bits() - 1);
                                let sv = materialize_const(
                                    i64::from(total),
                                    width,
                                    &mut out,
                                    &mut defs,
                                    &mut kb,
                                    &mut const_pool,
                                );
                                RewriteOp::AShr(base, sv)
                            } else {
                                RewriteOp::AShr(a, b)
                            }
                        } else {
                            RewriteOp::AShr(a, b)
                        }
                    }
                    _ => RewriteOp::AShr(a, b),
                }
            }
            RewriteOp::Store { .. } => unreachable!("Store handled prior to dst extraction"),
        };

        // Record `ExprDef` and `KnownBits` for single-def SSA destinations; reset on non-SSA redef.
        let dst_idx = dst as usize;
        if dst_idx >= defs.len() {
            defs.resize(dst_idx + 1, ExprDef::Unknown);
            kb.resize(dst_idx + 1, KnownBits::UNKNOWN);
        }

        let (raw_def, mut new_kb) = classify_rewritten_def(rewritten_op, width, &defs, &kb);
        if let Some(&Some(proof)) = outputs.get(index) {
            new_kb = new_kb.refine(proof);
        }
        if is_immutable_after_def {
            let new_def = sanitize_def_operands(raw_def, dst, &remaining_defs);
            // If `KnownBits` proves the entire output word is constant, fold directly to `ConstInt`!
            let final_op = if !matches!(rewritten_op, RewriteOp::ConstInt(_)) {
                if let Some(c) = new_kb.as_const(width) {
                    stats.known_bits_simplifications += 1;
                    const_pool.entry((width, c)).or_insert(dst);
                    defs[dst_idx] = ExprDef::Const(c, width);
                    kb[dst_idx] = KnownBits::from_const(width.to_unsigned(c), width);
                    RewriteOp::ConstInt(c)
                } else {
                    defs[dst_idx] = new_def;
                    kb[dst_idx] = new_kb;
                    rewritten_op
                }
            } else {
                defs[dst_idx] = new_def;
                kb[dst_idx] = new_kb;
                rewritten_op
            };
            out.push(RewriteInst::def(dst, width, final_op));
        } else {
            defs[dst_idx] = ExprDef::Unknown;
            // Only the fact about this value survives; never save a link to
            // operands that could change before the next read.
            kb[dst_idx] = new_kb;
            out.push(RewriteInst::def(dst, width, rewritten_op));
        }
    }

    RewriteResult {
        insts: out,
        known_bits: kb,
        stats,
    }
}

fn sanitize_def_operands(def: ExprDef, dst: u32, remaining_defs: &[u32]) -> ExprDef {
    // Reject both future-redefined operands (`remaining_defs[v] > 0`) AND self-referential
    // in-place updates (`v == dst`, e.g. non-SSA `v0 = Add(v0, 5)` where `v0` just overwrote its
    // pre-instruction value so `base: v0` would falsely point to `v0_new`!).
    let is_imm = |v: u32| -> bool {
        v != dst && ((v as usize) >= remaining_defs.len() || remaining_defs[v as usize] == 0)
    };
    match def {
        ExprDef::Unknown | ExprDef::Const(_, _) => def,
        ExprDef::Copy { src, .. } => {
            if is_imm(src) {
                def
            } else {
                ExprDef::Unknown
            }
        }
        ExprDef::AddConst { base, .. }
        | ExprDef::AndConst { base, .. }
        | ExprDef::OrConst { base, .. }
        | ExprDef::XorConst { base, .. }
        | ExprDef::ShlConst { base, .. }
        | ExprDef::LShrConst { base, .. }
        | ExprDef::AShrConst { base, .. } => {
            if is_imm(base) {
                def
            } else {
                ExprDef::Unknown
            }
        }
        ExprDef::AddReg { lhs, rhs, .. }
        | ExprDef::SubReg { lhs, rhs, .. }
        | ExprDef::XorReg { lhs, rhs, .. } => {
            if is_imm(lhs) && is_imm(rhs) {
                def
            } else {
                ExprDef::Unknown
            }
        }
    }
}

/// The CFG driver uses the same width-aware scalar semantics as the local pass.
pub(crate) fn infer_known_bits(inst: RewriteInst, kb: &[KnownBits]) -> KnownBits {
    classify_rewritten_def(inst.op, inst.width, &[], kb).1
}

fn classify_rewritten_def(
    op: RewriteOp,
    width: IntWidth,
    defs: &[ExprDef],
    kb: &[KnownBits],
) -> (ExprDef, KnownBits) {
    let get_kb = |v: u32| -> KnownBits {
        kb.get(v as usize)
            .copied()
            .unwrap_or(KnownBits::UNKNOWN)
            .truncate_to(width)
    };
    let get_c = |v: u32| -> Option<i64> {
        if let Some(ExprDef::Const(c, w)) = defs.get(v as usize).copied() {
            if w == width {
                return Some(width.trunc_const(c));
            }
        }
        get_kb(v).as_const(width)
    };

    match op {
        RewriteOp::ConstInt(c) => {
            let tc = width.trunc_const(c);
            (
                ExprDef::Const(tc, width),
                KnownBits::from_const(width.to_unsigned(tc), width),
            )
        }
        RewriteOp::Copy(src) => (ExprDef::Copy { src, width }, get_kb(src)),
        RewriteOp::ZExt32(src) => (ExprDef::Unknown, get_kb(src).truncate_to(IntWidth::I32)),
        RewriteOp::SExt32(src) => (ExprDef::Unknown, get_kb(src).sext32(width)),
        RewriteOp::Add(a, b) => {
            let k = get_kb(a).add(get_kb(b), width);
            let d = if let Some(c) = get_c(b) {
                ExprDef::AddConst {
                    base: a,
                    imm: c,
                    width,
                }
            } else {
                ExprDef::AddReg { lhs: a, rhs: b, width }
            };
            (d, k)
        }
        RewriteOp::Sub(a, b) => {
            let d = if let Some(c) = get_c(b) {
                ExprDef::AddConst {
                    base: a,
                    imm: width.trunc_const(c.wrapping_neg()),
                    width,
                }
            } else {
                ExprDef::SubReg { lhs: a, rhs: b, width }
            };
            let bits = if a == b {
                KnownBits::from_const(0, width)
            } else if let Some(c) = get_c(b) {
                get_kb(a).add(KnownBits::from_const(c.wrapping_neg() as u64, width), width)
            } else {
                KnownBits::unknown(width)
            };
            (d, bits)
        }
        RewriteOp::And(a, b) => {
            let k = get_kb(a).bit_and(get_kb(b));
            let d = if let Some(c) = get_c(b) {
                ExprDef::AndConst {
                    base: a,
                    imm: c,
                    width,
                }
            } else {
                ExprDef::Unknown
            };
            (d, k)
        }
        RewriteOp::Or(a, b) => {
            let k = get_kb(a).bit_or(get_kb(b));
            let d = if let Some(c) = get_c(b) {
                ExprDef::OrConst {
                    base: a,
                    imm: c,
                    width,
                }
            } else {
                ExprDef::Unknown
            };
            (d, k)
        }
        RewriteOp::Xor(a, b) => {
            let k = if a == b {
                KnownBits::from_const(0, width)
            } else {
                get_kb(a).bit_xor(get_kb(b), width)
            };
            let d = if let Some(c) = get_c(b) {
                ExprDef::XorConst {
                    base: a,
                    imm: c,
                    width,
                }
            } else {
                ExprDef::XorReg { lhs: a, rhs: b, width }
            };
            (d, k)
        }
        RewriteOp::Shl(a, b) => {
            if let Some(cb) = get_c(b) {
                let s = (cb as u64 & width.shift_mask()) as u32;
                (
                    ExprDef::ShlConst {
                        base: a,
                        shift: s,
                        width,
                    },
                    get_kb(a).shl_const(s, width),
                )
            } else {
                (ExprDef::Unknown, KnownBits::unknown(width))
            }
        }
        RewriteOp::LShr(a, b) => {
            if let Some(cb) = get_c(b) {
                let s = (cb as u64 & width.shift_mask()) as u32;
                (
                    ExprDef::LShrConst {
                        base: a,
                        shift: s,
                        width,
                    },
                    get_kb(a).lshr_const(s, width),
                )
            } else {
                (ExprDef::Unknown, KnownBits::unknown(width))
            }
        }
        RewriteOp::AShr(a, b) => {
            if let Some(cb) = get_c(b) {
                let s = (cb as u64 & width.shift_mask()) as u32;
                (
                    ExprDef::AShrConst {
                        base: a,
                        shift: s,
                        width,
                    },
                    get_kb(a).ashr_const(s, width),
                )
            } else {
                (ExprDef::Unknown, KnownBits::unknown(width))
            }
        }
        RewriteOp::Mul(a, b) | RewriteOp::UDiv(a, b) | RewriteOp::URem(a, b) => {
            let x = get_c(a).map(|v| width.to_unsigned(v));
            let y = get_c(b).map(|v| width.to_unsigned(v));
            let result = match (op, x, y) {
                (RewriteOp::Mul(..), Some(x), Some(y)) => Some(x.wrapping_mul(y)),
                (RewriteOp::Mul(..), _, Some(0)) | (RewriteOp::Mul(..), Some(0), _) => Some(0),
                (RewriteOp::UDiv(..), Some(x), Some(y)) => x.checked_div(y),
                (RewriteOp::URem(..), Some(x), Some(y)) => x.checked_rem(y),
                _ => None,
            };
            let bits = result.map_or(KnownBits::unknown(width), |v| KnownBits::from_const(v, width));
            (ExprDef::Unknown, bits)
        }
        RewriteOp::Load { .. } | RewriteOp::Store { .. } => {
            (ExprDef::Unknown, KnownBits::unknown(width))
        }
    }
}

fn max_addr_vreg(addr: AddrMode) -> usize {
    match addr {
        AddrMode::BaseOffset { base, .. } => base as usize,
        AddrMode::ScaledIndex { base, index, .. } => {
            base.map_or(0, |b| b as usize).max(index as usize)
        }
    }
}

fn resolve_addr_copies(
    addr: AddrMode,
    defs: &[ExprDef],
    kb: &[KnownBits],
    stats: &mut RewriteStats,
) -> AddrMode {
    let chase = |mut v: u32, st: &mut RewriteStats| -> u32 {
        let mut hops = 0usize;
        while (v as usize) < defs.len() && hops < defs.len() {
            if let ExprDef::Copy {
                src,
                width: copy_width,
            } = defs[v as usize]
            {
                if src == v || !can_chase_copy(src, copy_width, IntWidth::I64, kb) {
                    break;
                }
                v = src;
                hops += 1;
            } else {
                break;
            }
        }
        if hops > 0 {
            st.copy_compressions += 1;
        }
        v
    };
    match addr {
        AddrMode::BaseOffset { base, offset } => AddrMode::BaseOffset {
            base: chase(base, stats),
            offset,
        },
        AddrMode::ScaledIndex {
            base,
            index,
            scale_shift,
            offset,
        } => AddrMode::ScaledIndex {
            base: base.map(|b| chase(b, stats)),
            index: chase(index, stats),
            scale_shift,
            offset,
        },
    }
}

fn combine_addr_mode_internal(
    initial: AddrMode,
    access_bytes: u32,
    defs: &[ExprDef],
    kb: &[KnownBits],
    isa: Option<&dyn TargetIsa>,
) -> AddrMode {
    let AddrMode::BaseOffset {
        mut base,
        mut offset,
    } = initial
    else {
        return initial;
    };

    // Step 1: Accumulate arbitrarily deep `(p + off1) + off2` constant-offset chains.
    let mut fuel = defs.len();
    while (base as usize) < defs.len() && fuel > 0 {
        fuel -= 1;
        match defs[base as usize] {
            ExprDef::Copy {
                src,
                width: copy_width,
            } if src != base && can_chase_copy(src, copy_width, IntWidth::I64, kb) => {
                base = src;
            }
            ExprDef::AddConst {
                base: inner,
                imm,
                width: IntWidth::I64,
            } => {
                let candidate_off = offset.wrapping_add(imm);
                let fits = isa.is_none_or(|t| t.valid_base_offset(candidate_off, access_bytes));
                if fits {
                    base = inner;
                    offset = candidate_off;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }

    // Step 2: Match scaled-index addressing `base_reg + (idx << k)` or `(idx << k) + offset`!
    if (base as usize) < defs.len() {
        match defs[base as usize] {
            ExprDef::AddReg {
                lhs,
                rhs,
                width: IntWidth::I64,
            } => {
                // Probe `lhs + (rhs << k)`, then `(lhs << k) + rhs`, then unscaled `lhs + rhs`
                // (`k = 0`) against `isa.supports_scaled_index`, so an unsupported scale (e.g.
                // `k = 4` on x86-64 or `k = 2` on an 8-byte AArch64 load) cleanly falls back to
                // the other operand's scale or unscaled `[base + reg]`!
                let mut candidates = [(0u32, 0u32, 0u8); 3];
                let mut n_cand = 0usize;
                if let Some(ExprDef::ShlConst {
                    base: idx,
                    shift,
                    width: IntWidth::I64,
                }) = defs.get(rhs as usize).copied()
                {
                    if shift <= 4 {
                        candidates[n_cand] = (lhs, idx, shift as u8);
                        n_cand += 1;
                    }
                }
                if let Some(ExprDef::ShlConst {
                    base: idx,
                    shift,
                    width: IntWidth::I64,
                }) = defs.get(lhs as usize).copied()
                {
                    if shift <= 4 {
                        candidates[n_cand] = (rhs, idx, shift as u8);
                        n_cand += 1;
                    }
                }
                candidates[n_cand] = (lhs, rhs, 0);
                n_cand += 1;

                for &(b_reg, idx_reg, shift) in &candidates[..n_cand] {
                    let ok = isa.is_none_or(|t| {
                        t.supports_scaled_index(shift, offset, true, access_bytes)
                    });
                    if ok {
                        return AddrMode::ScaledIndex {
                            base: Some(b_reg),
                            index: idx_reg,
                            scale_shift: shift,
                            offset,
                        };
                    }
                }
            }
            ExprDef::ShlConst {
                base: idx_reg,
                shift,
                width: IntWidth::I64,
            } if shift <= 3 => {
                let s = shift as u8;
                let ok =
                    isa.is_some_and(|t| t.supports_scaled_index(s, offset, false, access_bytes));
                if ok {
                    return AddrMode::ScaledIndex {
                        base: None,
                        index: idx_reg,
                        scale_shift: s,
                        offset,
                    };
                }
            }
            _ => {}
        }
    }

    AddrMode::BaseOffset { base, offset }
}

/// Standalone query combining an SSA pointer virtual register `ptr_vreg` into the richest valid
/// [`AddrMode`] supported by `isa` (or unconstrained when `isa` is `None`).
pub fn combine_addr_mode(
    insts: &[RewriteInst],
    num_vregs: usize,
    ptr_vreg: u32,
    access_bytes: u32,
    isa: Option<&dyn TargetIsa>,
) -> AddrMode {
    let mut probe = Vec::with_capacity(insts.len() + 1);
    probe.extend_from_slice(insts);
    let load_dst = (num_vregs as u32).max(ptr_vreg + 1);
    probe.push(RewriteInst::def(
        load_dst,
        IntWidth::I64,
        RewriteOp::load_ptr(ptr_vreg, access_bytes),
    ));
    let res = rewrite_function(&probe, (load_dst as usize) + 1, isa);
    match res.insts.last().map(|i| i.op) {
        Some(RewriteOp::Load { addr, .. }) => addr,
        _ => AddrMode::BaseOffset {
            base: ptr_vreg,
            offset: 0,
        },
    }
}

/// Evaluate an [`AddrMode`] to its exact 64-bit virtual address under a register valuation `reg_val`.
#[inline]
pub fn eval_addr_mode(addr: AddrMode, reg_val: &impl Fn(u32) -> u64) -> u64 {
    match addr {
        AddrMode::BaseOffset { base, offset } => reg_val(base).wrapping_add(offset as u64),
        AddrMode::ScaledIndex {
            base,
            index,
            scale_shift,
            offset,
        } => {
            let b = base.map_or(0u64, reg_val);
            let idx = reg_val(index).wrapping_shl(u32::from(scale_shift));
            b.wrapping_add(idx).wrapping_add(offset as u64)
        }
    }
}

/// Reference 64-bit / 32-bit interpreter for [`RewriteInst`] sequences (used for exhaustive
/// differential equivalence verification `eval_program(before) == eval_program(after)`).
///
/// For `UDiv(a, 0)` / `URem(a, 0)` (undefined division by zero in C/MIR), returns a deterministic
/// sentinel `0` on both sides.
pub fn eval_program(
    insts: &[RewriteInst],
    initial_vregs: &[(u32, u64)],
    memory: &mut FxHashMap<u64, u64>,
) -> Vec<u64> {
    let mut max_v = initial_vregs
        .iter()
        .map(|&(v, _)| (v as usize) + 1)
        .max()
        .unwrap_or(0);
    for inst in insts {
        if let Some(d) = inst.dst {
            max_v = max_v.max((d as usize) + 1);
        }
    }
    let mut regs = vec![0u64; max_v];
    for &(v, val) in initial_vregs {
        regs[v as usize] = val;
    }

    for &inst in insts {
        let w = inst.width;
        let get = |v: u32, r: &[u64]| -> u64 { r.get(v as usize).copied().unwrap_or(0) & w.mask() };

        match inst.op {
            RewriteOp::Store {
                val,
                addr,
                access_bytes: _,
            } => {
                let ea = eval_addr_mode(addr, &|v| regs.get(v as usize).copied().unwrap_or(0));
                let v = regs.get(val as usize).copied().unwrap_or(0) & w.mask();
                memory.insert(ea, v);
            }
            op => {
                let val_u64 = match op {
                    RewriteOp::ConstInt(c) => w.to_unsigned(c),
                    RewriteOp::Copy(s) => get(s, &regs),
                    RewriteOp::ZExt32(s) => get(s, &regs) & IntWidth::I32.mask(),
                    RewriteOp::SExt32(s) => w.to_unsigned(i64::from(get(s, &regs) as i32)),
                    RewriteOp::Add(a, b) => get(a, &regs).wrapping_add(get(b, &regs)) & w.mask(),
                    RewriteOp::Sub(a, b) => get(a, &regs).wrapping_sub(get(b, &regs)) & w.mask(),
                    RewriteOp::Mul(a, b) => get(a, &regs).wrapping_mul(get(b, &regs)) & w.mask(),
                    RewriteOp::UDiv(a, b) => {
                        let den = get(b, &regs);
                        if den == 0 { 0 } else { get(a, &regs) / den }
                    }
                    RewriteOp::URem(a, b) => {
                        let den = get(b, &regs);
                        if den == 0 { 0 } else { get(a, &regs) % den }
                    }
                    RewriteOp::And(a, b) => get(a, &regs) & get(b, &regs),
                    RewriteOp::Or(a, b) => get(a, &regs) | get(b, &regs),
                    RewriteOp::Xor(a, b) => (get(a, &regs) ^ get(b, &regs)) & w.mask(),
                    RewriteOp::Shl(a, b) => {
                        let s = (get(b, &regs) & w.shift_mask()) as u32;
                        get(a, &regs).wrapping_shl(s) & w.mask()
                    }
                    RewriteOp::LShr(a, b) => {
                        let s = (get(b, &regs) & w.shift_mask()) as u32;
                        get(a, &regs).wrapping_shr(s) & w.mask()
                    }
                    RewriteOp::AShr(a, b) => {
                        let s = (get(b, &regs) & w.shift_mask()) as u32;
                        let signed = match w {
                            IntWidth::I32 => i64::from(get(a, &regs) as u32 as i32),
                            IntWidth::I64 => get(a, &regs) as i64,
                        };
                        w.to_unsigned(signed.wrapping_shr(s))
                    }
                    RewriteOp::Load {
                        addr,
                        access_bytes: _,
                    } => {
                        let ea =
                            eval_addr_mode(addr, &|v| regs.get(v as usize).copied().unwrap_or(0));
                        memory.get(&ea).copied().unwrap_or(0) & w.mask()
                    }
                    RewriteOp::Store { .. } => unreachable!(),
                };
                if let Some(d) = inst.dst {
                    let idx = d as usize;
                    if idx >= regs.len() {
                        regs.resize(idx + 1, 0);
                    }
                    regs[idx] = val_u64;
                }
            }
        }
    }

    regs
}

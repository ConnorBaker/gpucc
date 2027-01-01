// SPDX-License-Identifier: MIT OR Apache-2.0
//! 128-Bit SIMD Vector IR (`V128`), GNU `vector_size(16)` Attribute Parser,
//! Vector Operator Typechecking, and Polymorphic NEON / SSE2 / SSE4.1 Builtin Lowering.
//!
//! Preserves the strict `size_of::<MirInst>() == 16` columnar invariant by packing
//! lane-element kinds (`SimdLaneKind`), sub-opcodes (`SimdUnaryOp`, `SimdBinOp`,
//! `SimdTernaryOp`), lane indices, and 4-lane shuffle masks into `MirInst::aux: u16`.

use rustc_hash::FxHashMap;

use crate::algebra::SequentialBackend;
use crate::c99_ext::eval_const_int_tokens;
use crate::dyck::{analyze_delimiters, DyckTree};
use crate::expr_ansv::{try_parse_type_slice, ParsedTypeSpec};
use crate::hir::{HirBinOp, HirOp, HirOpId, HirOpKind, HirType, HirTypeTable, HirUnaryOp, TypeId};
use crate::lexer::{TokKind, TokTable};

/// Default LP64 (`aarch64` / `x86_64`) ABI alignment for bare `__attribute__((aligned))`.
pub const DEFAULT_GNU_ALIGNED_BYTES: u32 = 16;

/// Maximum supported explicit alignment (`256 MiB`, preventing `u32` stack-padding overflow).
pub const MAX_SUPPORTED_ALIGNMENT: i128 = 1 << 28;

/// Validate an explicit `aligned(N)` / `_Alignas(N)` / `alignas(N)` constant integer value:
/// - `val == 0` is a no-op (`Ok(None)` per ISO C11 §6.7.5p6, ISO C++17 `[dcl.align]/4`, and GNU C);
/// - `val < 0`, non-power-of-two, or `> MAX_SUPPORTED_ALIGNMENT` is rejected cleanly;
/// - positive power-of-two `val` returns `Ok(Some(val as u32))`.
pub fn validate_alignment_value(val: i128) -> Result<Option<u32>, String> {
    if val < 0 {
        return Err(format!(
            "requested alignment `{val}` is negative (must be a power of two)"
        ));
    }
    if val == 0 {
        return Ok(None);
    }
    let u = val as u128;
    if !u.is_power_of_two() {
        return Err(format!(
            "requested alignment `{val}` is not a power of two"
        ));
    }
    if val > MAX_SUPPORTED_ALIGNMENT {
        return Err(format!(
            "requested alignment `{val}` exceeds maximum supported alignment ({MAX_SUPPORTED_ALIGNMENT})"
        ));
    }
    Ok(Some(val as u32))
}

/// Canonical 128-bit (16-byte) SIMD lane layout.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SimdLaneKind {
    I8x16 = 0,
    U8x16 = 1,
    I16x8 = 2,
    U16x8 = 3,
    I32x4 = 4,
    U32x4 = 5,
    I64x2 = 6,
    U64x2 = 7,
    F32x4 = 8,
    F64x2 = 9,
}

impl SimdLaneKind {
    #[inline]
    pub fn from_u16(v: u16) -> Self {
        match v & 0xF {
            0 => Self::I8x16,
            1 => Self::U8x16,
            2 => Self::I16x8,
            3 => Self::U16x8,
            4 => Self::I32x4,
            5 => Self::U32x4,
            6 => Self::I64x2,
            7 => Self::U64x2,
            8 => Self::F32x4,
            _ => Self::F64x2,
        }
    }

    pub fn from_elem_and_lanes(elem: TypeId, lanes: u8, types: &HirTypeTable) -> Option<Self> {
        match (types.get(elem), lanes) {
            (HirType::I8, 16) => Some(Self::I8x16),
            (HirType::U8 | HirType::Bool, 16) => Some(Self::U8x16),
            (HirType::I16, 8) => Some(Self::I16x8),
            (HirType::U16, 8) => Some(Self::U16x8),
            (HirType::I32, 4) => Some(Self::I32x4),
            (HirType::U32, 4) => Some(Self::U32x4),
            (HirType::I64, 2) => Some(Self::I64x2),
            (HirType::U64, 2) => Some(Self::U64x2),
            (HirType::F32, 4) => Some(Self::F32x4),
            (HirType::F64, 2) => Some(Self::F64x2),
            _ => None,
        }
    }

    pub fn from_hir_type(ty: TypeId, types: &HirTypeTable) -> Option<Self> {
        match *types.get(ty) {
            HirType::Vector { elem, lanes } => Self::from_elem_and_lanes(elem, lanes, types),
            _ => None,
        }
    }

    #[inline]
    pub const fn elem_type_id(self) -> TypeId {
        match self {
            Self::I8x16 => HirTypeTable::I8,
            Self::U8x16 => HirTypeTable::U8,
            Self::I16x8 => HirTypeTable::I16,
            Self::U16x8 => HirTypeTable::U16,
            Self::I32x4 => HirTypeTable::I32,
            Self::U32x4 => HirTypeTable::U32,
            Self::I64x2 => HirTypeTable::I64,
            Self::U64x2 => HirTypeTable::U64,
            Self::F32x4 => HirTypeTable::F32,
            Self::F64x2 => HirTypeTable::F64,
        }
    }

    /// GCC vector comparison result lane kind: signed integer of identical lane width & count.
    #[inline]
    pub const fn mask_lane_kind(self) -> Self {
        match self {
            Self::I8x16 | Self::U8x16 => Self::I8x16,
            Self::I16x8 | Self::U16x8 => Self::I16x8,
            Self::I32x4 | Self::U32x4 | Self::F32x4 => Self::I32x4,
            Self::I64x2 | Self::U64x2 | Self::F64x2 => Self::I64x2,
        }
    }

    #[inline]
    pub const fn lanes(self) -> u8 {
        match self {
            Self::I8x16 | Self::U8x16 => 16,
            Self::I16x8 | Self::U16x8 => 8,
            Self::I32x4 | Self::U32x4 | Self::F32x4 => 4,
            Self::I64x2 | Self::U64x2 | Self::F64x2 => 2,
        }
    }

    #[inline]
    pub const fn lane_bytes(self) -> u8 {
        16 / self.lanes()
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32x4 | Self::F64x2)
    }

    #[inline]
    pub const fn is_unsigned(self) -> bool {
        matches!(
            self,
            Self::U8x16 | Self::U16x8 | Self::U32x4 | Self::U64x2
        )
    }

    /// ARM64 NEON integer `size` field (`0 = 16b`, `1 = 8h`, `2 = 4s`, `3 = 2d`).
    #[inline]
    pub const fn neon_size_bits(self) -> u32 {
        match self {
            Self::I8x16 | Self::U8x16 => 0,
            Self::I16x8 | Self::U16x8 => 1,
            Self::I32x4 | Self::U32x4 | Self::F32x4 => 2,
            Self::I64x2 | Self::U64x2 | Self::F64x2 => 3,
        }
    }

    pub fn intern_hir_type(self, types: &mut HirTypeTable) -> TypeId {
        types.intern_vector(self.elem_type_id(), self.lanes())
    }
}

/// Sub-opcode for `MirOp::SimdUnary` (`aux = ((op as u16) << 4) | (kind as u16)`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdUnaryOp {
    Neg = 0,
    BitNot = 1,
    Abs = 2,
    Sqrt = 3,
    CvtS32ToF32 = 4,
    CvtU32ToF32 = 5,
    CvtF32ToS32 = 6,
    CvtF32ToU32 = 7,
    /// Horizontal sum across all lanes -> scalar `dst`.
    HAddAll = 8,
    /// 16-bit byte sign-bit mask (`_mm_movemask_epi8`) -> `I32` `dst`.
    MoveMask8 = 9,
    /// 4-bit 32-bit-lane sign-bit mask (`_mm_movemask_ps`) -> `I32` `dst`.
    MoveMaskPs = 10,
}

impl SimdUnaryOp {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Neg,
            1 => Self::BitNot,
            2 => Self::Abs,
            3 => Self::Sqrt,
            4 => Self::CvtS32ToF32,
            5 => Self::CvtU32ToF32,
            6 => Self::CvtF32ToS32,
            7 => Self::CvtF32ToU32,
            8 => Self::HAddAll,
            9 => Self::MoveMask8,
            _ => Self::MoveMaskPs,
        }
    }
}

/// Sub-opcode for `MirOp::SimdBinary` (`aux = ((op as u16) << 4) | (kind as u16)`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdBinOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    And = 4,
    Or = 5,
    Xor = 6,
    /// `src0 & (~src1)` (`bic.16b` on NEON; `pandn(src1, src0)` on SSE2).
    AndNot = 7,
    /// Per-lane vector left shift `src0 << src1`.
    Shl = 8,
    /// Per-lane vector right shift `src0 >> src1` (arithmetic if signed `kind`, logical if unsigned).
    Shr = 9,
    /// Uniform left shift `src0 (V128) << src1 (I32)`.
    ShlScalar = 10,
    /// Uniform right shift `src0 (V128) >> src1 (I32)` (arithmetic if signed `kind`, logical if unsigned).
    ShrScalar = 11,
    /// Lane-wise `==` yielding all-ones (`-1`) or `0` per lane.
    CmpEq = 12,
    /// Lane-wise `!=` yielding all-ones (`-1`) or `0` per lane.
    CmpNe = 13,
    /// Lane-wise `>` yielding all-ones (`-1`) or `0` per lane.
    CmpGt = 14,
    /// Lane-wise `>=` yielding all-ones (`-1`) or `0` per lane.
    CmpGe = 15,
    Min = 16,
    Max = 17,
    QAdd = 18,
    QSub = 19,
    PairwiseAdd = 20,
}

impl SimdBinOp {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Add,
            1 => Self::Sub,
            2 => Self::Mul,
            3 => Self::Div,
            4 => Self::And,
            5 => Self::Or,
            6 => Self::Xor,
            7 => Self::AndNot,
            8 => Self::Shl,
            9 => Self::Shr,
            10 => Self::ShlScalar,
            11 => Self::ShrScalar,
            12 => Self::CmpEq,
            13 => Self::CmpNe,
            14 => Self::CmpGt,
            15 => Self::CmpGe,
            16 => Self::Min,
            17 => Self::Max,
            18 => Self::QAdd,
            19 => Self::QSub,
            _ => Self::PairwiseAdd,
        }
    }
}

/// Sub-opcode for `MirOp::SimdTernaryAcc` (`aux = ((op as u16) << 4) | (kind as u16)`),
/// where `dst` is pre-initialized with the 3rd vector operand (`acc` or `mask`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdTernaryOp {
    /// `dst = dst + src0 * src1` (`fmla.4s` / `fmla.2d` on NEON; `mulps`+`addps` on SSE2).
    Fma = 0,
    /// `dst = dst - src0 * src1` (`fmls.4s` / `fmls.2d` on NEON; `mulps`+`subps` on SSE2).
    Fms = 1,
    /// `dst` starts as `mask`: `dst = (src0 & mask) | (src1 & ~mask)` (`bsl.16b` on NEON).
    BitSelect = 2,
    /// `dst` starts as `mask`: byte-MSB select `(mask_b & 0x80) ? src0_b : src1_b` (`pblendvb`).
    Blendv8 = 3,
    /// `dst` starts as `mask`: 32-bit-MSB select `(mask_w & 0x80000000) ? src0_w : src1_w` (`blendvps`).
    Blendv32 = 4,
    /// `dst` starts as `mask`: 64-bit-MSB select `(mask_q & 0x8000000000000000) ? src0_q : src1_q` (`blendvpd`).
    Blendv64 = 5,
}

impl SimdTernaryOp {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Fma,
            1 => Self::Fms,
            2 => Self::BitSelect,
            3 => Self::Blendv8,
            4 => Self::Blendv32,
            _ => Self::Blendv64,
        }
    }
}

#[inline]
pub const fn pack_simd_op(subop: u8, kind: SimdLaneKind) -> u16 {
    ((subop as u16) << 4) | (kind as u16)
}

#[inline]
pub fn unpack_simd_unary(aux: u16) -> (SimdUnaryOp, SimdLaneKind) {
    (
        SimdUnaryOp::from_u8((aux >> 4) as u8),
        SimdLaneKind::from_u16(aux),
    )
}

#[inline]
pub fn unpack_simd_bin(aux: u16) -> (SimdBinOp, SimdLaneKind) {
    (
        SimdBinOp::from_u8((aux >> 4) as u8),
        SimdLaneKind::from_u16(aux),
    )
}

#[inline]
pub fn unpack_simd_ternary(aux: u16) -> (SimdTernaryOp, SimdLaneKind) {
    (
        SimdTernaryOp::from_u8((aux >> 4) as u8),
        SimdLaneKind::from_u16(aux),
    )
}

#[inline]
pub const fn pack_simd_lane_idx(lane: u8, kind: SimdLaneKind) -> u16 {
    (((lane & 0xF) as u16) << 4) | (kind as u16)
}

#[inline]
pub fn unpack_simd_lane_idx(aux: u16) -> (u8, SimdLaneKind) {
    (((aux >> 4) & 0xF) as u8, SimdLaneKind::from_u16(aux))
}

#[inline]
pub const fn pack_shuffle32(lanes: [u8; 4]) -> u16 {
    ((lanes[0] as u16) & 7)
        | (((lanes[1] as u16) & 7) << 3)
        | (((lanes[2] as u16) & 7) << 6)
        | (((lanes[3] as u16) & 7) << 9)
}

#[inline]
pub const fn unpack_shuffle32(aux: u16) -> [u8; 4] {
    [
        (aux & 7) as u8,
        ((aux >> 3) & 7) as u8,
        ((aux >> 6) & 7) as u8,
        ((aux >> 9) & 7) as u8,
    ]
}

/// High-level SIMD HIR operation carried inside `HirOpKind::Simd`.
#[derive(Clone, Debug)]
pub enum HirSimdOp {
    Zero,
    Splat {
        scalar: HirOpId,
        kind: SimdLaneKind,
    },
    ExtractLane {
        vec: HirOpId,
        lane: u8,
        kind: SimdLaneKind,
    },
    ExtractLaneDyn {
        vec: HirOpId,
        index: HirOpId,
        elem_ty: TypeId,
    },
    InsertLane {
        vec: HirOpId,
        scalar: HirOpId,
        lane: u8,
        kind: SimdLaneKind,
    },
    Unary {
        op: SimdUnaryOp,
        arg: HirOpId,
        kind: SimdLaneKind,
    },
    Binary {
        op: SimdBinOp,
        lhs: HirOpId,
        rhs: HirOpId,
        kind: SimdLaneKind,
    },
    Shuffle32 {
        lhs: HirOpId,
        rhs: HirOpId,
        lanes: [u8; 4],
    },
    ExtBytes {
        lhs: HirOpId,
        rhs: HirOpId,
        byte_offset: u8,
    },
    Ternary {
        op: SimdTernaryOp,
        acc_or_mask: HirOpId,
        src0: HirOpId,
        src1: HirOpId,
        kind: SimdLaneKind,
    },
}

// ============================================================================
// GNU `__attribute__((vector_size(16)))` & `__extension__` Token Handling
// ============================================================================

/// If `tokens[idx]` begins `__attribute__((...))` or `__attribute((...))`, return the token index
/// immediately past the closing `)` in `O(1)` via `dyck.match_idx`.
pub fn is_gnu_attribute_at(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    idx: usize,
) -> Option<usize> {
    if idx + 1 < tokens.len()
        && tokens.kinds[idx] == TokKind::Ident
        && matches!(tokens.text(src, idx), "__attribute__" | "__attribute")
        && tokens.kinds[idx + 1] == TokKind::LParen
    {
        let close = dyck.match_idx[idx + 1] as usize;
        if close < tokens.len() {
            return Some(close + 1);
        }
    }
    None
}

/// If `tokens[idx]` begins a C23 / C++11 `[[ ... ]]` attribute block, return the token index
/// immediately past the closing `]]` in `O(1)` via `dyck.match_idx`.
pub fn is_bracket_attribute_at(tokens: &TokTable, dyck: &DyckTree, idx: usize) -> Option<usize> {
    if idx + 1 < tokens.len()
        && tokens.kinds[idx] == TokKind::LBracket
        && tokens.kinds[idx + 1] == TokKind::LBracket
        && tokens.offsets[idx + 1] == tokens.offsets[idx] + 1
    {
        let outer_close = dyck.match_idx[idx] as usize;
        let inner_close = dyck.match_idx[idx + 1] as usize;
        if outer_close < tokens.len() && inner_close + 1 == outer_close {
            return Some(outer_close + 1);
        }
    }
    None
}

/// If `tokens[idx]` begins a C11 `_Alignas(...)` / `alignas(...)` specifier, return the token
/// index immediately past the closing `)`.
pub fn is_c11_alignas_at(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    idx: usize,
) -> Option<usize> {
    if idx + 1 < tokens.len()
        && tokens.kinds[idx] == TokKind::Ident
        && matches!(tokens.text(src, idx), "_Alignas" | "alignas" | "__alignas")
        && tokens.kinds[idx + 1] == TokKind::LParen
    {
        let close = dyck.match_idx[idx + 1] as usize;
        if close < tokens.len() {
            return Some(close + 1);
        }
    }
    None
}

/// Parse one C11 `_Alignas(Type)` or `_Alignas(const_expr)` specifier at `alignas_idx`.
pub fn parse_c11_alignas_at(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    alignas_idx: usize,
    types: Option<&HirTypeTable>,
    out: &mut ParsedGnuDeclAttrs,
) -> Result<usize, String> {
    let lp = alignas_idx + 1;
    let rp = dyck.match_idx[lp] as usize;
    let (as_s, as_e) = (lp + 1, rp);
    if as_s >= as_e {
        return Err("expected type or constant expression inside `_Alignas(...)`".to_string());
    }
    if let Some(tbl) = types {
        let known = tbl.known_type_names();
        if let Some(spec) = try_parse_type_slice(src, tokens, as_s, as_e, &known) {
            let mut tmp = tbl.clone();
            let empty_subst = FxHashMap::default();
            if let Ok(tid) = tmp.resolve_parsed_type(&spec, &empty_subst) {
                let mut al = tmp.align_of(tid).max(1);
                if let ParsedTypeSpec::Named(ref nm) = spec
                    && let Some(&td_al) = tmp.typedef_alignments.get(nm)
                {
                    al = al.max(td_al);
                }
                out.aligned = Some(out.aligned.unwrap_or(1).max(al));
                return Ok(rp + 1);
            }
        }
        let raw_val = eval_const_int_tokens(src, tokens, dyck, as_s, as_e, tbl)?;
        if let Some(al) = validate_alignment_value(i128::from(raw_val))? {
            out.aligned = Some(out.aligned.unwrap_or(1).max(al));
        }
        return Ok(rp + 1);
    }

    // Fallback without a `HirTypeTable` (literal integer constant or simple negative literal).
    let mut s = as_s;
    let mut e = as_e;
    while s + 1 < e
        && tokens.kinds[s] == TokKind::LParen
        && dyck.match_idx[s] as usize == e - 1
    {
        s += 1;
        e -= 1;
    }
    if s + 2 == e && tokens.kinds[s] == TokKind::Minus && tokens.kinds[s + 1] == TokKind::IntLit {
        let v = crate::expr_ansv::parse_int_literal(tokens.text(src, s + 1))?.bits as i128;
        let _ = validate_alignment_value(-v)?;
        return Ok(rp + 1);
    }
    if s + 1 == e && tokens.kinds[s] == TokKind::IntLit {
        let v = crate::expr_ansv::parse_int_literal(tokens.text(src, s))?.bits as i128;
        if let Some(al) = validate_alignment_value(v)? {
            out.aligned = Some(out.aligned.unwrap_or(1).max(al));
        }
        return Ok(rp + 1);
    }
    let dummy_tbl = HirTypeTable::new();
    let raw_val = eval_const_int_tokens(src, tokens, dyck, s, e, &dummy_tbl)?;
    if let Some(al) = validate_alignment_value(i128::from(raw_val))? {
        out.aligned = Some(out.aligned.unwrap_or(1).max(al));
    }
    Ok(rp + 1)
}

/// Declaration-level GNU attributes extracted from `__attribute__((...))` blocks.
#[derive(Clone, Debug, Default)]
pub struct ParsedGnuDeclAttrs {
    pub is_weak: bool,
    pub is_gnu_inline: bool,
    pub is_packed: bool,
    pub aligned: Option<u32>,
    pub alias_target: Option<String>,
    pub symvers: Vec<String>,
    pub symver_pairs: Vec<(String, String)>,
    pub visibility: Option<crate::hir::SymVisibility>,
    pub ctors: Vec<Option<u16>>,
    pub dtors: Vec<Option<u16>>,
}

fn strip_gnu_attr_underscores(s: &str) -> &str {
    if s.len() > 4 && s.starts_with("__") && s.ends_with("__") {
        &s[2..s.len() - 2]
    } else {
        s
    }
}

fn parse_attr_string_arg(
    src: &str,
    tokens: &TokTable,
    start: usize,
    end: usize,
) -> Result<String, String> {
    if start >= end {
        return Err("expected string literal argument in GNU attribute".to_string());
    }
    let mut out = String::new();
    for k in start..end {
        if tokens.kinds[k] != TokKind::StringLit {
            return Err(format!(
                "expected string literal in GNU attribute, found `{}`",
                tokens.text(src, k)
            ));
        }
        out.push_str(&crate::expr_ansv::decode_string_literal(tokens.text(src, k)));
    }
    Ok(out)
}

/// Parse one `__attribute__((...))` block starting at `attr_idx` (`__attribute__` / `__attribute`)
/// and merge symbol/module attributes into `out`.
pub fn parse_gnu_decl_attr_at(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    attr_idx: usize,
    out: &mut ParsedGnuDeclAttrs,
) -> Result<usize, String> {
    parse_gnu_decl_attr_at_with_types(src, tokens, dyck, attr_idx, None, out)
}

/// Parse one `__attribute__((...))` block with optional `HirTypeTable` context for evaluating
/// `aligned(sizeof(...))` / `aligned(__alignof__(...))` / `aligned(1 << 6)` expressions.
pub fn parse_gnu_decl_attr_at_with_types(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    attr_idx: usize,
    types: Option<&HirTypeTable>,
    out: &mut ParsedGnuDeclAttrs,
) -> Result<usize, String> {
    let lp_outer = attr_idx + 1;
    let rp_outer = dyck.match_idx[lp_outer] as usize;
    let (mut s, mut e) = (lp_outer + 1, rp_outer);
    while s + 1 < e
        && tokens.kinds[s] == TokKind::LParen
        && dyck.match_idx[s] as usize == e - 1
    {
        s += 1;
        e -= 1;
    }
    parse_attr_item_range(src, tokens, dyck, s, e, types, out)?;
    Ok(rp_outer + 1)
}

/// Parse one C23 / C++11 `[[ ... ]]` attribute block starting at `bracket_idx`.
pub fn parse_bracket_decl_attr_at_with_types(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    bracket_idx: usize,
    types: Option<&HirTypeTable>,
    out: &mut ParsedGnuDeclAttrs,
) -> Result<usize, String> {
    let outer_close = dyck.match_idx[bracket_idx] as usize;
    let inner_close = dyck.match_idx[bracket_idx + 1] as usize;
    parse_attr_item_range(src, tokens, dyck, bracket_idx + 2, inner_close, types, out)?;
    Ok(outer_close + 1)
}

fn parse_attr_item_range(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    s: usize,
    e: usize,
    types: Option<&HirTypeTable>,
    out: &mut ParsedGnuDeclAttrs,
) -> Result<(), String> {
    let mut k = s;
    while k < e {
        if tokens.kinds[k] == TokKind::Comma {
            k += 1;
            continue;
        }
        // Skip C++17 `using gnu :` attribute namespace introducer.
        if tokens.text(src, k) == "using"
            && k + 2 < e
            && tokens.kinds[k + 2] == TokKind::Colon
        {
            k += 3;
            continue;
        }
        // Skip optional `gnu ::` / `__gnu__ ::` attribute namespace prefix.
        if k + 2 < e && tokens.kinds[k + 1] == TokKind::ColonColon {
            k += 2;
        }
        // Accept both identifiers AND keywords (`const`, `default`, ...) as attribute names.
        let raw_name = tokens.text(src, k);
        let canon = strip_gnu_attr_underscores(raw_name);
        let mut next_k = k + 1;
        let args_range = if next_k < e && tokens.kinds[next_k] == TokKind::LParen {
            let arg_rp = dyck.match_idx[next_k] as usize;
            let r = (next_k + 1, arg_rp);
            next_k = arg_rp + 1;
            Some(r)
        } else {
            None
        };

        match canon {
            "weak" => out.is_weak = true,
            "gnu_inline" => out.is_gnu_inline = true,
            "packed" => out.is_packed = true,
            "aligned" => {
                let maybe_al: Option<u32> = if let Some((mut as_s, mut as_e)) = args_range {
                    while as_s + 1 < as_e
                        && tokens.kinds[as_s] == TokKind::LParen
                        && dyck.match_idx[as_s] as usize == as_e - 1
                    {
                        as_s += 1;
                        as_e -= 1;
                    }
                    if as_s == as_e {
                        Some(DEFAULT_GNU_ALIGNED_BYTES)
                    } else if as_s + 1 == as_e && tokens.kinds[as_s] == TokKind::IntLit {
                        let bits =
                            crate::expr_ansv::parse_int_literal(tokens.text(src, as_s))?.bits;
                        validate_alignment_value(i128::from(bits))?
                    } else if let Some(tbl) = types {
                        let v = eval_const_int_tokens(src, tokens, dyck, as_s, as_e, tbl)?;
                        validate_alignment_value(i128::from(v))?
                    } else {
                        let dummy_tbl = HirTypeTable::new();
                        let v =
                            eval_const_int_tokens(src, tokens, dyck, as_s, as_e, &dummy_tbl)?;
                        validate_alignment_value(i128::from(v))?
                    }
                } else {
                    Some(DEFAULT_GNU_ALIGNED_BYTES)
                };
                if let Some(al) = maybe_al {
                    out.aligned = Some(out.aligned.unwrap_or(1).max(al));
                }
            }
            "alias" => {
                let (as_s, as_e) = args_range
                    .ok_or_else(|| "`alias` attribute requires a target symbol string".to_string())?;
                let target = parse_attr_string_arg(src, tokens, as_s, as_e)?;
                if target.is_empty() {
                    return Err("empty target symbol in `alias` attribute".to_string());
                }
                out.alias_target = Some(target);
            }
            "symver" => {
                let (as_s, as_e) = args_range
                    .ok_or_else(|| "`symver` attribute requires a `name@VER` string".to_string())?;
                let ver = parse_attr_string_arg(src, tokens, as_s, as_e)?;
                if !ver.contains('@') {
                    return Err(format!("invalid `symver(\"{ver}\")` (missing `@`)"));
                }
                out.symvers.push(ver);
            }
            "symver_pair" => {
                let (as_s, as_e) = args_range
                    .ok_or_else(|| "`__symver_pair__` expects two string arguments".to_string())?;
                let inner_d = dyck.depth[as_s - 1] + 1;
                let comma = (as_s..as_e)
                    .find(|&p| dyck.depth[p] == inner_d && tokens.kinds[p] == TokKind::Comma)
                    .ok_or_else(|| "`__symver_pair__` expects `(orig, ver)`".to_string())?;
                let orig = parse_attr_string_arg(src, tokens, as_s, comma)?;
                let ver = parse_attr_string_arg(src, tokens, comma + 1, as_e)?;
                out.symver_pairs.push((orig, ver));
            }
            "visibility" => {
                let (as_s, as_e) = args_range.ok_or_else(|| {
                    "`visibility` attribute requires a visibility string".to_string()
                })?;
                let vstr = parse_attr_string_arg(src, tokens, as_s, as_e)?;
                out.visibility = Some(match vstr.as_str() {
                    "default" => crate::hir::SymVisibility::Default,
                    "hidden" => crate::hir::SymVisibility::Hidden,
                    "protected" => crate::hir::SymVisibility::Protected,
                    "internal" => crate::hir::SymVisibility::Internal,
                    other => return Err(format!("unknown ELF visibility `{other}`")),
                });
            }
            "constructor" | "destructor" => {
                let prio = if let Some((mut ps, mut pe)) = args_range {
                    while ps + 1 < pe
                        && tokens.kinds[ps] == TokKind::LParen
                        && dyck.match_idx[ps] as usize == pe - 1
                    {
                        ps += 1;
                        pe -= 1;
                    }
                    if ps == pe {
                        None
                    } else if ps + 1 == pe && tokens.kinds[ps] == TokKind::IntLit {
                        let v = crate::expr_ansv::parse_int_literal(tokens.text(src, ps))?.bits;
                        if v > u16::MAX as u64 {
                            return Err(format!(
                                "`{canon}` priority {v} exceeds maximum 65535"
                            ));
                        }
                        Some(v as u16)
                    } else {
                        return Err(format!(
                            "`{canon}` priority must be an integer constant in 0..=65535"
                        ));
                    }
                } else {
                    None
                };
                if canon == "constructor" {
                    out.ctors.push(prio);
                } else {
                    out.dtors.push(prio);
                }
            }
            _ => {}
        }
        k = next_k;
    }
    Ok(())
}

/// Scan all top-level (`dyck.depth[idx] == base_depth`) `__attribute__((...))`, `[[...]]`, and
/// `_Alignas(...)` blocks within `tokens[start..end]` and accumulate their declaration attributes.
pub fn scan_gnu_decl_attrs_in_range(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    base_depth: u32,
) -> Result<ParsedGnuDeclAttrs, String> {
    scan_gnu_decl_attrs_in_range_with_types(src, tokens, dyck, start, end, base_depth, None)
}

/// Type-aware variant of [`scan_gnu_decl_attrs_in_range`] evaluating `_Alignas(Type)`,
/// `_Alignas(const_expr)`, and `aligned(const_expr)`.
pub fn scan_gnu_decl_attrs_in_range_with_types(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    base_depth: u32,
    types: Option<&HirTypeTable>,
) -> Result<ParsedGnuDeclAttrs, String> {
    let mut out = ParsedGnuDeclAttrs::default();
    let mut i = start;
    while i < end {
        if dyck.depth[i] == base_depth {
            if is_gnu_attribute_at(src, tokens, dyck, i).is_some() {
                i = parse_gnu_decl_attr_at_with_types(src, tokens, dyck, i, types, &mut out)?;
                continue;
            }
            if is_bracket_attribute_at(tokens, dyck, i).is_some() {
                i = parse_bracket_decl_attr_at_with_types(src, tokens, dyck, i, types, &mut out)?;
                continue;
            }
            if is_c11_alignas_at(src, tokens, dyck, i).is_some() {
                i = parse_c11_alignas_at(src, tokens, dyck, i, types, &mut out)?;
                continue;
            }
        }
        i += 1;
    }
    Ok(out)
}

/// Extract any `vector_size(N)` / `__vector_size__(N)` byte count inside `__attribute__((...))`
/// starting at `attr_idx` (`__attribute__`).
pub fn extract_vector_size_from_attr(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    attr_idx: usize,
    types: &HirTypeTable,
) -> Result<Option<u32>, String> {
    let lp_outer = attr_idx + 1;
    let rp_outer = dyck.match_idx[lp_outer] as usize;
    let mut vec_bytes = None;
    let mut k = lp_outer + 1;
    while k < rp_outer {
        if tokens.kinds[k] == TokKind::Ident
            && matches!(tokens.text(src, k), "vector_size" | "__vector_size__")
        {
            if k + 1 >= rp_outer || tokens.kinds[k + 1] != TokKind::LParen {
                return Err("expected `(` after `vector_size` attribute".to_string());
            }
            let arg_lp = k + 1;
            let arg_rp = dyck.match_idx[arg_lp] as usize;
            let bytes = eval_const_int_tokens(src, tokens, dyck, arg_lp + 1, arg_rp, types)?;
            if bytes != 16 {
                return Err(format!(
                    "unsupported `vector_size({bytes})` (only 128-bit `vector_size(16)` is supported)"
                ));
            }
            vec_bytes = Some(bytes as u32);
            k = arg_rp + 1;
        } else {
            k += 1;
        }
    }
    Ok(vec_bytes)
}

/// Scan `tokens[start..end]` for GNU `__attribute__((...))`, C23 `[[...]]`, C11 `_Alignas(...)`,
/// and `__extension__`.
/// Fast path (`O(N)`, zero allocations): returns `Ok((None, None))` when none appear.
/// When present, evaluates any `vector_size(16)` attribute and returns a stripped
/// `(TokTable, DyckTree)` over the remaining tokens.
pub fn scan_and_strip_gnu_attributes(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    types: &HirTypeTable,
) -> Result<(Option<u32>, Option<(TokTable, DyckTree)>), String> {
    let mut has_any = false;
    let mut probe = start;
    while probe < end {
        if tokens.kinds[probe] == TokKind::Ident {
            let txt = tokens.text(src, probe);
            if matches!(
                txt,
                "__attribute__" | "__attribute" | "__extension__" | "_Alignas" | "alignas" | "__alignas"
            ) {
                has_any = true;
                break;
            }
        } else if is_bracket_attribute_at(tokens, dyck, probe).is_some() {
            has_any = true;
            break;
        }
        probe += 1;
    }
    if !has_any {
        return Ok((None, None));
    }

    let mut vec_bytes: Option<u32> = None;
    let mut stripped = TokTable::default();
    let mut i = start;
    while i < end {
        if let Some(after_attr) = is_gnu_attribute_at(src, tokens, dyck, i) {
            if let Some(vb) = extract_vector_size_from_attr(src, tokens, dyck, i, types)? {
                vec_bytes = Some(vb);
            }
            i = after_attr.min(end);
            continue;
        }
        if let Some(after_br) = is_bracket_attribute_at(tokens, dyck, i) {
            i = after_br.min(end);
            continue;
        }
        if let Some(after_al) = is_c11_alignas_at(src, tokens, dyck, i) {
            i = after_al.min(end);
            continue;
        }
        if tokens.kinds[i] == TokKind::Ident && tokens.text(src, i) == "__extension__" {
            i += 1;
            continue;
        }
        stripped.push(
            tokens.kinds[i],
            tokens.offsets[i] as usize,
            tokens.lengths[i] as usize,
            tokens.flags[i],
        );
        i += 1;
    }
    let stripped_dyck = analyze_delimiters(&stripped, &SequentialBackend)
        .map_err(|e| format!("delimiter error after attribute stripping: {e:?}"))?;
    Ok((vec_bytes, Some((stripped, stripped_dyck))))
}

/// Apply `vector_size(vec_bytes)` to an element or array-of-element `TypeId`.
pub fn apply_vector_size_to_type(
    ty: TypeId,
    vec_bytes: u32,
    types: &mut HirTypeTable,
) -> Result<TypeId, String> {
    if vec_bytes != 16 {
        return Err(format!(
            "unsupported `vector_size({vec_bytes})` (expected 16 bytes)"
        ));
    }
    // Support `typedef float arr_of_vec[4] __attribute__((vector_size(16)))` or scalar `elem`:
    if let HirType::Array { elem, len } = *types.get(ty) {
        let vec_ty = apply_vector_size_to_type(elem, vec_bytes, types)?;
        return Ok(types.intern_array(vec_ty, len));
    }
    let elem_sz = types.size_of(ty);
    if elem_sz == 0 || vec_bytes % elem_sz != 0 {
        return Err(format!(
            "invalid `vector_size({vec_bytes})` for element type `{}` of size {elem_sz}",
            types.mangle_name(ty)
        ));
    }
    let lanes = (vec_bytes / elem_sz) as u8;
    if SimdLaneKind::from_elem_and_lanes(ty, lanes, types).is_none() {
        return Err(format!(
            "unsupported SIMD vector element type `{}` with {lanes} lanes",
            types.mangle_name(ty)
        ));
    }
    Ok(types.intern_vector(ty, lanes))
}

// ============================================================================
// Constant HIR Integer Folding & Polymorphic Builtin / Operator Lowering
// ============================================================================

/// Fold a compile-time integer constant expression already lowered into `ops`
/// (e.g. `_MM_SHUFFLE(3, 2, 1, 0)`, `(1) * 4`, `-1`, enum constants).
pub fn eval_const_hir_int(ops: &[HirOp], op_id: HirOpId) -> Option<i64> {
    match &ops[op_id.0 as usize].kind {
        HirOpKind::ConstInt(v) => Some(*v),
        HirOpKind::Cast { arg, .. } => eval_const_hir_int(ops, *arg),
        HirOpKind::Unary { op, arg } => {
            let v = eval_const_hir_int(ops, *arg)?;
            match op {
                HirUnaryOp::Neg => Some(v.wrapping_neg()),
                HirUnaryOp::BitNot => Some(!v),
                HirUnaryOp::LogNot => Some(i64::from(v == 0)),
                _ => None,
            }
        }
        HirOpKind::Binary { op, lhs, rhs } => {
            let a = eval_const_hir_int(ops, *lhs)?;
            let b = eval_const_hir_int(ops, *rhs)?;
            match op {
                HirBinOp::Add => Some(a.wrapping_add(b)),
                HirBinOp::Sub => Some(a.wrapping_sub(b)),
                HirBinOp::Mul => Some(a.wrapping_mul(b)),
                HirBinOp::Div if b != 0 => Some(a.wrapping_div(b)),
                HirBinOp::Rem if b != 0 => Some(a.wrapping_rem(b)),
                HirBinOp::BitAnd => Some(a & b),
                HirBinOp::BitOr => Some(a | b),
                HirBinOp::BitXor => Some(a ^ b),
                HirBinOp::Shl => Some(a.wrapping_shl((b & 63) as u32)),
                HirBinOp::Shr => Some(a.wrapping_shr((b & 63) as u32)),
                HirBinOp::Eq => Some(i64::from(a == b)),
                HirBinOp::Ne => Some(i64::from(a != b)),
                HirBinOp::Lt => Some(i64::from(a < b)),
                HirBinOp::Le => Some(i64::from(a <= b)),
                HirBinOp::Gt => Some(i64::from(a > b)),
                HirBinOp::Ge => Some(i64::from(a >= b)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Lower a GNU vector binary operation (`vec <op> vec`, `vec <op> scalar`, or `scalar <op> vec`).
pub fn lower_vector_binary_op(
    hir_op: HirBinOp,
    lhs_raw: HirOpId,
    rhs_raw: HirOpId,
    ops: &mut Vec<HirOp>,
    types: &mut HirTypeTable,
    mut coerce_fn: impl FnMut(&mut Vec<HirOp>, &mut HirTypeTable, HirOpId, TypeId) -> HirOpId,
) -> Result<(HirOpKind, TypeId), String> {
    let lty = ops[lhs_raw.0 as usize].ty;
    let rty = ops[rhs_raw.0 as usize].ty;
    let lkind = SimdLaneKind::from_hir_type(lty, types);
    let rkind = SimdLaneKind::from_hir_type(rty, types);

    let (vec_ty, kind) = match (lkind, rkind) {
        (Some(lk), Some(rk)) => {
            if types.size_of(lty) != types.size_of(rty) {
                return Err("SIMD binary operands must have equal vector size".to_string());
            }
            if matches!(hir_op, HirBinOp::Shl | HirBinOp::Shr)
                && (lk.is_float() || rk.is_float() || lk.lanes() != rk.lanes())
            {
                return Err(format!(
                    "incompatible vector types `{}` and `{}` in `{hir_op:?}`",
                    types.mangle_name(lty),
                    types.mangle_name(rty)
                ));
            }
            // Bitwise ops allow mixing signed/unsigned integer vectors of equal 16-byte width;
            // arithmetic/comparisons require identical lane count (or bitwise cast).
            if lk != rk
                && !matches!(
                    hir_op,
                    HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor | HirBinOp::Shl | HirBinOp::Shr
                )
                && lk.lanes() != rk.lanes()
            {
                return Err(format!(
                    "incompatible vector types `{}` and `{}` in `{hir_op:?}`",
                    types.mangle_name(lty),
                    types.mangle_name(rty)
                ));
            }
            (lty, lk)
        }
        (Some(lk), None) => (lty, lk),
        (None, Some(rk)) => (rty, rk),
        (None, None) => unreachable!("at least one operand is a vector"),
    };

    // Optimization & x86-64 SSE2 exactness: `vec << scalar` / `vec >> scalar` lowers directly to
    // `ShlScalar` / `ShrScalar`!
    if matches!(hir_op, HirBinOp::Shl | HirBinOp::Shr) && lkind.is_some() && rkind.is_none() {
        if kind.is_float() {
            return Err("cannot bit-shift floating-point SIMD vector".to_string());
        }
        let count_i32 = coerce_fn(ops, types, rhs_raw, HirTypeTable::I32);
        let sop = if hir_op == HirBinOp::Shl {
            SimdBinOp::ShlScalar
        } else {
            SimdBinOp::ShrScalar
        };
        return Ok((
            HirOpKind::Simd(HirSimdOp::Binary {
                op: sop,
                lhs: lhs_raw,
                rhs: count_i32,
                kind,
            }),
            vec_ty,
        ));
    }

    let elem_ty = kind.elem_type_id();
    let lhs = if lkind.is_some() {
        lhs_raw
    } else {
        let sc = coerce_fn(ops, types, lhs_raw, elem_ty);
        let id = HirOpId(ops.len() as u32);
        ops.push(HirOp {
            kind: HirOpKind::Simd(HirSimdOp::Splat { scalar: sc, kind }),
            ty: vec_ty,
        });
        id
    };
    let rhs = if rkind.is_some() {
        rhs_raw
    } else {
        let sc = coerce_fn(ops, types, rhs_raw, elem_ty);
        let id = HirOpId(ops.len() as u32);
        ops.push(HirOp {
            kind: HirOpKind::Simd(HirSimdOp::Splat { scalar: sc, kind }),
            ty: vec_ty,
        });
        id
    };

    match hir_op {
        HirBinOp::Add => Ok((
            HirOpKind::Simd(HirSimdOp::Binary {
                op: SimdBinOp::Add,
                lhs,
                rhs,
                kind,
            }),
            vec_ty,
        )),
        HirBinOp::Sub => Ok((
            HirOpKind::Simd(HirSimdOp::Binary {
                op: SimdBinOp::Sub,
                lhs,
                rhs,
                kind,
            }),
            vec_ty,
        )),
        HirBinOp::Mul => Ok((
            HirOpKind::Simd(HirSimdOp::Binary {
                op: SimdBinOp::Mul,
                lhs,
                rhs,
                kind,
            }),
            vec_ty,
        )),
        HirBinOp::Div => Ok((
            HirOpKind::Simd(HirSimdOp::Binary {
                op: SimdBinOp::Div,
                lhs,
                rhs,
                kind,
            }),
            vec_ty,
        )),
        HirBinOp::Rem => {
            if kind.is_float() {
                return Err("cannot apply `%` modulo to floating-point SIMD vector".to_string());
            }
            let div_id = HirOpId(ops.len() as u32);
            ops.push(HirOp {
                kind: HirOpKind::Simd(HirSimdOp::Binary {
                    op: SimdBinOp::Div,
                    lhs,
                    rhs,
                    kind,
                }),
                ty: vec_ty,
            });
            let mul_id = HirOpId(ops.len() as u32);
            ops.push(HirOp {
                kind: HirOpKind::Simd(HirSimdOp::Binary {
                    op: SimdBinOp::Mul,
                    lhs: div_id,
                    rhs,
                    kind,
                }),
                ty: vec_ty,
            });
            Ok((
                HirOpKind::Simd(HirSimdOp::Binary {
                    op: SimdBinOp::Sub,
                    lhs,
                    rhs: mul_id,
                    kind,
                }),
                vec_ty,
            ))
        }
        HirBinOp::BitAnd => Ok((
            HirOpKind::Simd(HirSimdOp::Binary {
                op: SimdBinOp::And,
                lhs,
                rhs,
                kind,
            }),
            vec_ty,
        )),
        HirBinOp::BitOr => Ok((
            HirOpKind::Simd(HirSimdOp::Binary {
                op: SimdBinOp::Or,
                lhs,
                rhs,
                kind,
            }),
            vec_ty,
        )),
        HirBinOp::BitXor => Ok((
            HirOpKind::Simd(HirSimdOp::Binary {
                op: SimdBinOp::Xor,
                lhs,
                rhs,
                kind,
            }),
            vec_ty,
        )),
        HirBinOp::Shl => {
            if kind.is_float() {
                return Err("cannot bit-shift floating-point SIMD vector".to_string());
            }
            Ok((
                HirOpKind::Simd(HirSimdOp::Binary {
                    op: SimdBinOp::Shl,
                    lhs,
                    rhs,
                    kind,
                }),
                vec_ty,
            ))
        }
        HirBinOp::Shr => {
            if kind.is_float() {
                return Err("cannot bit-shift floating-point SIMD vector".to_string());
            }
            Ok((
                HirOpKind::Simd(HirSimdOp::Binary {
                    op: SimdBinOp::Shr,
                    lhs,
                    rhs,
                    kind,
                }),
                vec_ty,
            ))
        }
        HirBinOp::Eq | HirBinOp::Ne | HirBinOp::Lt | HirBinOp::Le | HirBinOp::Gt | HirBinOp::Ge => {
            let mask_kind = kind.mask_lane_kind();
            let mask_ty = mask_kind.intern_hir_type(types);
            let (cmp_op, eff_lhs, eff_rhs) = match hir_op {
                HirBinOp::Eq => (SimdBinOp::CmpEq, lhs, rhs),
                HirBinOp::Ne => (SimdBinOp::CmpNe, lhs, rhs),
                HirBinOp::Gt => (SimdBinOp::CmpGt, lhs, rhs),
                HirBinOp::Ge => (SimdBinOp::CmpGe, lhs, rhs),
                // Swap operands so `<` is `rhs > lhs` and `<=` is `rhs >= lhs` (IEEE-754 exact!).
                HirBinOp::Lt => (SimdBinOp::CmpGt, rhs, lhs),
                HirBinOp::Le => (SimdBinOp::CmpGe, rhs, lhs),
                _ => unreachable!(),
            };
            Ok((
                HirOpKind::Simd(HirSimdOp::Binary {
                    op: cmp_op,
                    lhs: eff_lhs,
                    rhs: eff_rhs,
                    kind,
                }),
                mask_ty,
            ))
        }
        _ => Err(format!("unsupported SIMD vector operator `{hir_op:?}`")),
    }
}

/// Pack a list of scalar lane `HirOpId`s (`0..=lanes`) into a 128-bit `HirType::Vector` value,
/// zero-filling omitted trailing lanes per C99 / GCC vector initializer rules.
pub fn build_vector_from_elements(
    vec_ty: TypeId,
    elem_ops: &[HirOpId],
    ops: &mut Vec<HirOp>,
    types: &mut HirTypeTable,
    mut coerce_fn: impl FnMut(&mut Vec<HirOp>, &mut HirTypeTable, HirOpId, TypeId) -> HirOpId,
) -> Result<HirOpId, String> {
    let kind = SimdLaneKind::from_hir_type(vec_ty, types)
        .ok_or_else(|| "expected 128-bit vector type in vector initializer".to_string())?;
    let elem_ty = kind.elem_type_id();
    let lanes = kind.lanes() as usize;

    let push = |ops: &mut Vec<HirOp>, k: HirOpKind, t: TypeId| -> HirOpId {
        let id = HirOpId(ops.len() as u32);
        ops.push(HirOp { kind: k, ty: t });
        id
    };

    if elem_ops.is_empty() {
        return Ok(push(ops, HirOpKind::Simd(HirSimdOp::Zero), vec_ty));
    }

    // Coerce each provided element to `elem_ty`.
    let mut coerced = Vec::with_capacity(elem_ops.len().min(lanes));
    for &eop in elem_ops.iter().take(lanes) {
        coerced.push(coerce_fn(ops, types, eop, elem_ty));
    }

    // Fast path 1: `{ 0 }` -> `SimdZero`!
    if coerced.len() == 1 && is_zero_const_op(&ops[coerced[0].0 as usize]) {
        return Ok(push(ops, HirOpKind::Simd(HirSimdOp::Zero), vec_ty));
    }

    // Fast path 2: all `lanes` elements provided and equal to the same SSA op -> `SimdSplat`!
    if coerced.len() == lanes && coerced.iter().all(|&x| x == coerced[0]) {
        return Ok(push(
            ops,
            HirOpKind::Simd(HirSimdOp::Splat {
                scalar: coerced[0],
                kind,
            }),
            vec_ty,
        ));
    }

    let mut acc = push(ops, HirOpKind::Simd(HirSimdOp::Zero), vec_ty);
    for (idx, &val) in coerced.iter().enumerate() {
        if is_zero_const_op(&ops[val.0 as usize]) {
            continue;
        }
        acc = push(
            ops,
            HirOpKind::Simd(HirSimdOp::InsertLane {
                vec: acc,
                scalar: val,
                lane: idx as u8,
                kind,
            }),
            vec_ty,
        );
    }
    Ok(acc)
}

fn is_zero_const_op(op: &HirOp) -> bool {
    match op.kind {
        HirOpKind::ConstInt(0) => true,
        HirOpKind::ConstFloat(f) => f.to_bits() == 0,
        HirOpKind::ConstDouble(d) => d.to_bits() == 0,
        _ => false,
    }
}

/// Try to lower `__builtin_shufflevector`, `__builtin_convertvector`, or any `__gpucc_v128_*`
/// compiler SIMD intrinsic call.
pub fn try_lower_simd_builtin_call(
    name: &str,
    args: &[HirOpId],
    ops: &mut Vec<HirOp>,
    types: &mut HirTypeTable,
    mut coerce_fn: impl FnMut(&mut Vec<HirOp>, &mut HirTypeTable, HirOpId, TypeId) -> HirOpId,
) -> Result<Option<HirOpId>, String> {
    let push = |ops: &mut Vec<HirOp>, k: HirOpKind, t: TypeId| -> HirOpId {
        let id = HirOpId(ops.len() as u32);
        ops.push(HirOp { kind: k, ty: t });
        id
    };

    // 1. Clang/GCC `__builtin_shufflevector(v1, v2, idx0, idx1, ...)`
    if name == "__builtin_shufflevector" {
        if args.len() < 4 {
            return Err("__builtin_shufflevector requires at least 2 vectors and 2 indices".to_string());
        }
        let v1 = args[0];
        let v2 = args[1];
        let v1_ty = ops[v1.0 as usize].ty;
        let v2_ty = ops[v2.0 as usize].ty;
        let kind = SimdLaneKind::from_hir_type(v1_ty, types)
            .ok_or_else(|| "__builtin_shufflevector first argument must be a 128-bit vector".to_string())?;
        let kind2 = SimdLaneKind::from_hir_type(v2_ty, types)
            .ok_or_else(|| "__builtin_shufflevector second argument must be a 128-bit vector".to_string())?;
        if kind != kind2 {
            return Err(format!(
                "__builtin_shufflevector vector arguments must have identical type (`{kind:?}` vs `{kind2:?}`)"
            ));
        }
        let n_lanes = kind.lanes() as usize;
        if args.len() != 2 + n_lanes {
            return Err(format!(
                "__builtin_shufflevector on {n_lanes}-lane vector expects {n_lanes} mask indices, got {}",
                args.len() - 2
            ));
        }
        let mut indices = Vec::with_capacity(n_lanes);
        for &idx_op in &args[2..] {
            let raw = eval_const_hir_int(ops, idx_op)
                .ok_or_else(|| "__builtin_shufflevector mask indices must be integer constants".to_string())?;
            if raw < -1 || raw >= (2 * n_lanes) as i64 {
                return Err(format!(
                    "__builtin_shufflevector index {raw} out of range -1..{}",
                    2 * n_lanes
                ));
            }
            let norm = if raw < 0 { 0u8 } else { raw as u8 };
            indices.push(norm);
        }
        if n_lanes == 4 {
            return Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::Shuffle32 {
                    lhs: v1,
                    rhs: v2,
                    lanes: [indices[0], indices[1], indices[2], indices[3]],
                }),
                v1_ty,
            )));
        }
        if n_lanes == 2 {
            let m0 = indices[0] * 2;
            let m2 = indices[1] * 2;
            return Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::Shuffle32 {
                    lhs: v1,
                    rhs: v2,
                    lanes: [m0, m0 + 1, m2, m2 + 1],
                }),
                v1_ty,
            )));
        }
        // Contiguous sliding window `k, k+1, ..., k+n_lanes-1` -> single `ExtBytes` (`ext`/`palignr`)!
        let first = indices[0] as usize;
        let is_contiguous = first <= n_lanes
            && indices
                .iter()
                .enumerate()
                .all(|(pos, &m)| m as usize == first + pos);
        if is_contiguous {
            let byte_off = (first * (kind.lane_bytes() as usize)) as u8;
            return Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::ExtBytes {
                    lhs: v1,
                    rhs: v2,
                    byte_offset: byte_off,
                }),
                v1_ty,
            )));
        }
        // General 8-lane (`16b`x8) or 16-lane (`8b`x16) shuffle via lane extract + insert.
        let elem_ty = kind.elem_type_id();
        let mut acc = push(ops, HirOpKind::Simd(HirSimdOp::Zero), v1_ty);
        for (dst_lane, &src_idx) in indices.iter().enumerate() {
            let (src_vec, src_lane) = if (src_idx as usize) < n_lanes {
                (v1, src_idx)
            } else {
                (v2, src_idx - (n_lanes as u8))
            };
            let extracted = push(
                ops,
                HirOpKind::Simd(HirSimdOp::ExtractLane {
                    vec: src_vec,
                    lane: src_lane,
                    kind,
                }),
                elem_ty,
            );
            acc = push(
                ops,
                HirOpKind::Simd(HirSimdOp::InsertLane {
                    vec: acc,
                    scalar: extracted,
                    lane: dst_lane as u8,
                    kind,
                }),
                v1_ty,
            );
        }
        return Ok(Some(acc));
    }

    if !name.starts_with("__gpucc_v128_") {
        // Check ARM ACLE `<arm_neon.h>` zero-cost reinterprets, 64-bit D-vector helpers,
        // and immediate shift-insert / compare-zero / bit-test intrinsics (`zstd_lazy.c`, `zstd_compress.c`).
        return try_lower_neon_direct_builtin(name, args, ops, types, &mut coerce_fn);
    }

    let suffix = &name["__gpucc_v128_".len()..];

    // 2. Zero vectors: `__gpucc_v128_zero_{f32,f64,i64}`
    if let Some(z_suf) = suffix.strip_prefix("zero_") {
        let kind = parse_lane_suffix(z_suf)?;
        let vty = kind.intern_hir_type(types);
        return Ok(Some(push(ops, HirOpKind::Simd(HirSimdOp::Zero), vty)));
    }

    // 3. Splat: `__gpucc_v128_splat_<ty>(scalar)`
    if let Some(s_suf) = suffix.strip_prefix("splat_") {
        if args.len() != 1 {
            return Err(format!("{name} expects 1 argument"));
        }
        let kind = parse_lane_suffix(s_suf)?;
        let vty = kind.intern_hir_type(types);
        let sc = coerce_fn(ops, types, args[0], kind.elem_type_id());
        return Ok(Some(push(
            ops,
            HirOpKind::Simd(HirSimdOp::Splat { scalar: sc, kind }),
            vty,
        )));
    }

    // 4. Unaligned 128-bit load: `__gpucc_v128_loadu_<ty>(ptr)`
    if let Some(l_suf) = suffix.strip_prefix("loadu_") {
        if args.len() != 1 {
            return Err(format!("{name} expects 1 pointer argument"));
        }
        let kind = parse_lane_suffix(l_suf)?;
        let vty = kind.intern_hir_type(types);
        let ptr_vty = types.intern_ptr(vty);
        let cast_ptr = coerce_fn(ops, types, args[0], ptr_vty);
        return Ok(Some(push(
            ops,
            HirOpKind::Unary {
                op: HirUnaryOp::Deref,
                arg: cast_ptr,
            },
            vty,
        )));
    }

    match suffix {
        "storeu" => {
            if args.len() != 2 {
                return Err("__gpucc_v128_storeu expects (ptr, vec)".to_string());
            }
            let vec_op = args[1];
            let vty = ops[vec_op.0 as usize].ty;
            if SimdLaneKind::from_hir_type(vty, types).is_none() {
                return Err("__gpucc_v128_storeu second argument must be a 128-bit vector".to_string());
            }
            let ptr_vty = types.intern_ptr(vty);
            let cast_ptr = coerce_fn(ops, types, args[0], ptr_vty);
            Ok(Some(push(
                ops,
                HirOpKind::Assign {
                    target: crate::hir::HirLValue::Deref(cast_ptr),
                    value: vec_op,
                },
                HirTypeTable::VOID,
            )))
        }
        "get_lane" => {
            if args.len() != 2 {
                return Err("__gpucc_v128_get_lane expects (vec, imm_lane)".to_string());
            }
            let vty = ops[args[0].0 as usize].ty;
            let kind = expect_vec_kind(name, vty, types)?;
            let lane = expect_lane_imm(name, ops, args[1], kind.lanes())?;
            Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::ExtractLane {
                    vec: args[0],
                    lane,
                    kind,
                }),
                kind.elem_type_id(),
            )))
        }
        "set_lane" => {
            if args.len() != 3 {
                return Err("__gpucc_v128_set_lane expects (vec, scalar, imm_lane)".to_string());
            }
            let vty = ops[args[0].0 as usize].ty;
            let kind = expect_vec_kind(name, vty, types)?;
            let lane = expect_lane_imm(name, ops, args[2], kind.lanes())?;
            let sc = coerce_fn(ops, types, args[1], kind.elem_type_id());
            Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::InsertLane {
                    vec: args[0],
                    scalar: sc,
                    lane,
                    kind,
                }),
                vty,
            )))
        }
        "shuffle_ps" => {
            if args.len() != 3 {
                return Err("__gpucc_v128_shuffle_ps expects (a, b, imm8)".to_string());
            }
            let vty = ops[args[0].0 as usize].ty;
            let _ = expect_vec_kind(name, vty, types)?;
            let imm = (eval_const_hir_int(ops, args[2])
                .ok_or_else(|| "_mm_shuffle_ps mask must be an integer constant".to_string())?
                & 0xFF) as u8;
            let lanes = [
                imm & 3,
                (imm >> 2) & 3,
                4 + ((imm >> 4) & 3),
                4 + ((imm >> 6) & 3),
            ];
            Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::Shuffle32 {
                    lhs: args[0],
                    rhs: args[1],
                    lanes,
                }),
                vty,
            )))
        }
        "shuffle_epi32" => {
            if args.len() != 2 {
                return Err("__gpucc_v128_shuffle_epi32 expects (a, imm8)".to_string());
            }
            let vty = ops[args[0].0 as usize].ty;
            let _ = expect_vec_kind(name, vty, types)?;
            let imm = (eval_const_hir_int(ops, args[1])
                .ok_or_else(|| "_mm_shuffle_epi32 mask must be an integer constant".to_string())?
                & 0xFF) as u8;
            let lanes = [imm & 3, (imm >> 2) & 3, (imm >> 4) & 3, (imm >> 6) & 3];
            Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::Shuffle32 {
                    lhs: args[0],
                    rhs: args[0],
                    lanes,
                }),
                vty,
            )))
        }
        "ext_bytes" => {
            if args.len() != 3 {
                return Err("__gpucc_v128_ext_bytes expects (a, b, byte_imm)".to_string());
            }
            let vty = ops[args[0].0 as usize].ty;
            let _ = expect_vec_kind(name, vty, types)?;
            let boff = eval_const_hir_int(ops, args[2])
                .ok_or_else(|| "vextq immediate must be an integer constant".to_string())?;
            if !(0..=16).contains(&boff) {
                return Err(format!("vextq byte offset {boff} out of range 0..=16"));
            }
            Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::ExtBytes {
                    lhs: args[0],
                    rhs: args[1],
                    byte_offset: boff as u8,
                }),
                vty,
            )))
        }
        "fma" | "fms" => {
            if args.len() != 3 {
                return Err(format!("{name} expects (acc, a, b)"));
            }
            let vty = ops[args[0].0 as usize].ty;
            let kind = expect_vec_kind(name, vty, types)?;
            let top = if suffix == "fma" {
                SimdTernaryOp::Fma
            } else {
                SimdTernaryOp::Fms
            };
            Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::Ternary {
                    op: top,
                    acc_or_mask: args[0],
                    src0: args[1],
                    src1: args[2],
                    kind,
                }),
                vty,
            )))
        }
        "bsl" => {
            if args.len() != 3 {
                return Err("__gpucc_v128_bsl expects (mask, if_true, if_false)".to_string());
            }
            let vty = ops[args[1].0 as usize].ty;
            let kind = expect_vec_kind(name, vty, types)?;
            Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::Ternary {
                    op: SimdTernaryOp::BitSelect,
                    acc_or_mask: args[0],
                    src0: args[1],
                    src1: args[2],
                    kind,
                }),
                vty,
            )))
        }
        "blendv_ps" | "blendv_pd" | "blendv_epi8" => {
            if args.len() != 3 {
                return Err(format!("{name} expects (if_false, if_true, mask)"));
            }
            let vty = ops[args[0].0 as usize].ty;
            let kind = expect_vec_kind(name, vty, types)?;
            let top = match suffix {
                "blendv_ps" => SimdTernaryOp::Blendv32,
                "blendv_pd" => SimdTernaryOp::Blendv64,
                _ => SimdTernaryOp::Blendv8,
            };
            // `_mm_blendv_*(a, b, mask)` selects `b` (`args[1]`) when MSB=1 and `a` (`args[0]`) when MSB=0!
            Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::Ternary {
                    op: top,
                    acc_or_mask: args[2],
                    src0: args[1],
                    src1: args[0],
                    kind,
                }),
                vty,
            )))
        }
        "andnot" | "min" | "max" | "qadd" | "qsub" | "padd" => {
            if args.len() != 2 {
                return Err(format!("{name} expects 2 vector arguments"));
            }
            let vty = ops[args[0].0 as usize].ty;
            let kind = expect_vec_kind(name, vty, types)?;
            let bop = match suffix {
                "andnot" => SimdBinOp::AndNot,
                "min" => SimdBinOp::Min,
                "max" => SimdBinOp::Max,
                "qadd" => SimdBinOp::QAdd,
                "qsub" => SimdBinOp::QSub,
                _ => SimdBinOp::PairwiseAdd,
            };
            Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::Binary {
                    op: bop,
                    lhs: args[0],
                    rhs: args[1],
                    kind,
                }),
                vty,
            )))
        }
        "shl_scalar" | "shr_scalar" => {
            if args.len() != 2 {
                return Err(format!("{name} expects (vec, count)"));
            }
            let vty = ops[args[0].0 as usize].ty;
            let kind = expect_vec_kind(name, vty, types)?;
            let cnt = coerce_fn(ops, types, args[1], HirTypeTable::I32);
            let bop = if suffix == "shl_scalar" {
                SimdBinOp::ShlScalar
            } else {
                SimdBinOp::ShrScalar
            };
            Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::Binary {
                    op: bop,
                    lhs: args[0],
                    rhs: cnt,
                    kind,
                }),
                vty,
            )))
        }
        "abs" | "sqrt" => {
            if args.len() != 1 {
                return Err(format!("{name} expects 1 vector argument"));
            }
            let vty = ops[args[0].0 as usize].ty;
            let kind = expect_vec_kind(name, vty, types)?;
            let uop = if suffix == "abs" {
                SimdUnaryOp::Abs
            } else {
                SimdUnaryOp::Sqrt
            };
            Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::Unary {
                    op: uop,
                    arg: args[0],
                    kind,
                }),
                vty,
            )))
        }
        "cvt_s32_f32" | "cvt_u32_f32" | "cvt_f32_s32" | "cvt_f32_u32" => {
            if args.len() != 1 {
                return Err(format!("{name} expects 1 vector argument"));
            }
            let (uop, src_kind, dst_kind) = match suffix {
                "cvt_s32_f32" => (SimdUnaryOp::CvtS32ToF32, SimdLaneKind::I32x4, SimdLaneKind::F32x4),
                "cvt_u32_f32" => (SimdUnaryOp::CvtU32ToF32, SimdLaneKind::U32x4, SimdLaneKind::F32x4),
                "cvt_f32_s32" => (SimdUnaryOp::CvtF32ToS32, SimdLaneKind::F32x4, SimdLaneKind::I32x4),
                _ => (SimdUnaryOp::CvtF32ToU32, SimdLaneKind::F32x4, SimdLaneKind::U32x4),
            };
            let dst_ty = dst_kind.intern_hir_type(types);
            Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::Unary {
                    op: uop,
                    arg: args[0],
                    kind: src_kind,
                }),
                dst_ty,
            )))
        }
        "hadd_all" => {
            if args.len() != 1 {
                return Err("__gpucc_v128_hadd_all expects 1 vector argument".to_string());
            }
            let vty = ops[args[0].0 as usize].ty;
            let kind = expect_vec_kind(name, vty, types)?;
            Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::Unary {
                    op: SimdUnaryOp::HAddAll,
                    arg: args[0],
                    kind,
                }),
                kind.elem_type_id(),
            )))
        }
        "movemask_epi8" | "movemask_ps" => {
            if args.len() != 1 {
                return Err(format!("{name} expects 1 vector argument"));
            }
            let vty = ops[args[0].0 as usize].ty;
            let kind = expect_vec_kind(name, vty, types)?;
            let uop = if suffix == "movemask_epi8" {
                SimdUnaryOp::MoveMask8
            } else {
                SimdUnaryOp::MoveMaskPs
            };
            Ok(Some(push(
                ops,
                HirOpKind::Simd(HirSimdOp::Unary {
                    op: uop,
                    arg: args[0],
                    kind,
                }),
                HirTypeTable::I32,
            )))
        }
        _ => Err(format!("unknown SIMD builtin `{name}`")),
    }
}

fn parse_lane_suffix(s: &str) -> Result<SimdLaneKind, String> {
    match s {
        "i8" | "s8" => Ok(SimdLaneKind::I8x16),
        "u8" => Ok(SimdLaneKind::U8x16),
        "i16" | "s16" => Ok(SimdLaneKind::I16x8),
        "u16" => Ok(SimdLaneKind::U16x8),
        "i32" | "s32" => Ok(SimdLaneKind::I32x4),
        "u32" => Ok(SimdLaneKind::U32x4),
        "i64" | "s64" => Ok(SimdLaneKind::I64x2),
        "u64" => Ok(SimdLaneKind::U64x2),
        "f32" => Ok(SimdLaneKind::F32x4),
        "f64" => Ok(SimdLaneKind::F64x2),
        other => Err(format!("unknown SIMD lane suffix `{other}`")),
    }
}

fn expect_vec_kind(name: &str, ty: TypeId, types: &HirTypeTable) -> Result<SimdLaneKind, String> {
    SimdLaneKind::from_hir_type(ty, types)
        .ok_or_else(|| format!("`{name}` requires a 128-bit vector operand"))
}

fn expect_lane_imm(name: &str, ops: &[HirOp], op: HirOpId, max_lanes: u8) -> Result<u8, String> {
    let idx = eval_const_hir_int(ops, op)
        .ok_or_else(|| format!("`{name}` lane index must be an integer constant"))?;
    if idx < 0 || idx >= max_lanes as i64 {
        return Err(format!(
            "`{name}` lane index {idx} out of bounds 0..{max_lanes}"
        ));
    }
    Ok(idx as u8)
}

/// Register ARM ACLE `<arm_neon.h>` 64-bit D-vector typedefs (`uint8x8_t`, `uint16x4_t`, ...)
/// and multi-vector tuple structs (`uint8x16x2_t`, `uint8x16x4_t`, `uint16x8x2_t`, ...) so
/// standard NEON translation units (`zstd_compress.c`, `zstd_lazy.c`, ...) work seamlessly
/// alongside `gpucc-preproc`'s builtin `<arm_neon.h>`.
pub fn register_builtin_neon_types(types: &mut HirTypeTable) {
    // 128-bit Q-vector typedefs (if not yet registered by `<arm_neon.h>`):
    let q_specs: &[(&str, SimdLaneKind)] = &[
        ("int8x16_t", SimdLaneKind::I8x16),
        ("poly8x16_t", SimdLaneKind::U8x16),
        ("uint8x16_t", SimdLaneKind::U8x16),
        ("int16x8_t", SimdLaneKind::I16x8),
        ("poly16x8_t", SimdLaneKind::U16x8),
        ("uint16x8_t", SimdLaneKind::U16x8),
        ("int32x4_t", SimdLaneKind::I32x4),
        ("uint32x4_t", SimdLaneKind::U32x4),
        ("int64x2_t", SimdLaneKind::I64x2),
        ("poly64x2_t", SimdLaneKind::U64x2),
        ("uint64x2_t", SimdLaneKind::U64x2),
        ("float32x4_t", SimdLaneKind::F32x4),
        ("float64x2_t", SimdLaneKind::F64x2),
    ];
    let mut q_tids: FxHashMap<&str, TypeId> = FxHashMap::default();
    for &(tname, kind) in q_specs {
        let vty = kind.intern_hir_type(types);
        types.typedefs.entry(tname.to_string()).or_insert(vty);
        q_tids.insert(tname, vty);
    }

    // 64-bit D-vector typedefs (modeled as 64-bit `U64` SWAR register values: `sizeof == 8`, `alignof == 8`):
    for dname in [
        "int8x8_t",
        "poly8x8_t",
        "uint8x8_t",
        "int16x4_t",
        "poly16x4_t",
        "uint16x4_t",
        "int32x2_t",
        "uint32x2_t",
        "int64x1_t",
        "poly64x1_t",
        "uint64x1_t",
        "float32x2_t",
        "float64x1_t",
    ] {
        types
            .typedefs
            .entry(dname.to_string())
            .or_insert(HirTypeTable::U64);
    }

    // Multi-vector Q-tuple structs (`typedef struct { <vec> val[K]; } <vec>x<K>_t;`):
    let seq_be = crate::algebra::SequentialBackend;
    for &(base_name, base_q) in &[
        ("int8x16", "int8x16_t"),
        ("uint8x16", "uint8x16_t"),
        ("int16x8", "int16x8_t"),
        ("uint16x8", "uint16x8_t"),
        ("int32x4", "int32x4_t"),
        ("uint32x4", "uint32x4_t"),
        ("int64x2", "int64x2_t"),
        ("uint64x2", "uint64x2_t"),
        ("float32x4", "float32x4_t"),
        ("float64x2", "float64x2_t"),
    ] {
        let vty = q_tids[base_q];
        for count in [2u32, 3, 4] {
            let tuple_td = format!("{base_name}x{count}_t");
            if !types.typedefs.contains_key(&tuple_td) {
                let arr_ty = types.intern_array(vty, count);
                let struct_tag = format!("__neon_{tuple_td}");
                let sid_ty = types.register_struct_with_members(
                    struct_tag,
                    vec![crate::hir::HirAggMemberSpec::Regular(
                        "val".to_string(),
                        arr_ty,
                    )],
                    &seq_be,
                );
                types.typedefs.insert(tuple_td, sid_ty);
            }
        }
    }
}

fn neon_q_suffix_kind(suf: &str) -> Option<SimdLaneKind> {
    match suf {
        "s8" => Some(SimdLaneKind::I8x16),
        "u8" | "p8" => Some(SimdLaneKind::U8x16),
        "s16" => Some(SimdLaneKind::I16x8),
        "u16" | "p16" => Some(SimdLaneKind::U16x8),
        "s32" => Some(SimdLaneKind::I32x4),
        "u32" => Some(SimdLaneKind::U32x4),
        "s64" => Some(SimdLaneKind::I64x2),
        "u64" | "p64" => Some(SimdLaneKind::U64x2),
        "f32" => Some(SimdLaneKind::F32x4),
        "f64" => Some(SimdLaneKind::F64x2),
        _ => None,
    }
}

fn neon_d_suffix_elem(suf: &str) -> Option<(TypeId, u8, u8)> {
    // Returns `(scalar_TypeId, lane_bits, num_lanes)` for 64-bit D-vectors.
    match suf {
        "s8" => Some((HirTypeTable::I8, 8, 8)),
        "u8" | "p8" => Some((HirTypeTable::U8, 8, 8)),
        "s16" => Some((HirTypeTable::I16, 16, 4)),
        "u16" | "p16" => Some((HirTypeTable::U16, 16, 4)),
        "s32" => Some((HirTypeTable::I32, 32, 2)),
        "u32" => Some((HirTypeTable::U32, 32, 2)),
        "s64" => Some((HirTypeTable::I64, 64, 1)),
        "u64" | "p64" => Some((HirTypeTable::U64, 64, 1)),
        _ => None,
    }
}

fn try_lower_neon_direct_builtin(
    name: &str,
    args: &[HirOpId],
    ops: &mut Vec<HirOp>,
    types: &mut HirTypeTable,
    coerce_fn: &mut impl FnMut(&mut Vec<HirOp>, &mut HirTypeTable, HirOpId, TypeId) -> HirOpId,
) -> Result<Option<HirOpId>, String> {
    let push = |ops: &mut Vec<HirOp>, k: HirOpKind, t: TypeId| -> HirOpId {
        let id = HirOpId(ops.len() as u32);
        ops.push(HirOp { kind: k, ty: t });
        id
    };

    // 1. `vreinterpretq_<dst>_<src>(v)`: zero-cost 128-bit vector bitcast across all lane kinds!
    if let Some(rest) = name.strip_prefix("vreinterpretq_")
        && let Some((dst_s, src_s)) = rest.split_once('_')
        && let (Some(dst_k), Some(_src_k)) = (neon_q_suffix_kind(dst_s), neon_q_suffix_kind(src_s))
    {
        if args.len() != 1 {
            return Err(format!("`{name}` expects 1 argument"));
        }
        let dst_ty = dst_k.intern_hir_type(types);
        return Ok(Some(coerce_fn(ops, types, args[0], dst_ty)));
    }

    // 2. `vreinterpret_<dst>_<src>(dvec)`: zero-cost 64-bit D-vector bitcast (`U64`)!
    if let Some(rest) = name.strip_prefix("vreinterpret_")
        && let Some((dst_s, src_s)) = rest.split_once('_')
        && (neon_d_suffix_elem(dst_s).is_some() || matches!(dst_s, "f32" | "f64"))
        && (neon_d_suffix_elem(src_s).is_some() || matches!(src_s, "f32" | "f64"))
    {
        if args.len() != 1 {
            return Err(format!("`{name}` expects 1 argument"));
        }
        return Ok(Some(coerce_fn(ops, types, args[0], HirTypeTable::U64)));
    }

    // 3. `vget_lane_<ty>(dvec, imm_lane)`: extract lane from 64-bit D-vector!
    if let Some(suf) = name.strip_prefix("vget_lane_")
        && let Some((elem_ty, lane_bits, max_lanes)) = neon_d_suffix_elem(suf)
    {
        if args.len() != 2 {
            return Err(format!("`{name}` expects (vec64, imm_lane)"));
        }
        let lane = expect_lane_imm(name, ops, args[1], max_lanes)?;
        let v64 = coerce_fn(ops, types, args[0], HirTypeTable::U64);
        let shifted = if lane == 0 {
            v64
        } else {
            let sh = push(
                ops,
                HirOpKind::ConstInt(i64::from(lane) * i64::from(lane_bits)),
                HirTypeTable::U64,
            );
            push(
                ops,
                HirOpKind::Binary {
                    op: crate::hir::HirBinOp::Shr,
                    lhs: v64,
                    rhs: sh,
                },
                HirTypeTable::U64,
            )
        };
        return Ok(Some(coerce_fn(ops, types, shifted, elem_ty)));
    }

    // 4. `vsli_n_u8(uint8x8_t dst, uint8x8_t src, int n)` (`1 <= n <= 7`): 64-bit SWAR shift-left-and-insert!
    if name == "vsli_n_u8" || name == "vsli_n_s8" {
        if args.len() != 3 {
            return Err(format!("`{name}` expects (dst, src, imm_n)"));
        }
        let n = eval_const_hir_int(ops, args[2])
            .ok_or_else(|| format!("`{name}` shift count must be an integer constant"))?;
        if !(1..=7).contains(&n) {
            return Err(format!("`{name}` shift count {n} out of range 1..=7"));
        }
        let dst = coerce_fn(ops, types, args[0], HirTypeTable::U64);
        let src = coerce_fn(ops, types, args[1], HirTypeTable::U64);
        let keep_byte = ((1u64 << n) - 1) & 0xFF;
        let src_pre_mask_byte = (0xFFu64 >> n) & 0xFF;
        let keep_mask = (0x0101_0101_0101_0101u64.wrapping_mul(keep_byte)) as i64;
        let src_mask = (0x0101_0101_0101_0101u64.wrapping_mul(src_pre_mask_byte)) as i64;

        let km_op = push(ops, HirOpKind::ConstInt(keep_mask), HirTypeTable::U64);
        let sm_op = push(ops, HirOpKind::ConstInt(src_mask), HirTypeTable::U64);
        let sh_op = push(ops, HirOpKind::ConstInt(n), HirTypeTable::U64);

        let dst_kept = push(
            ops,
            HirOpKind::Binary {
                op: crate::hir::HirBinOp::BitAnd,
                lhs: dst,
                rhs: km_op,
            },
            HirTypeTable::U64,
        );
        let src_masked = push(
            ops,
            HirOpKind::Binary {
                op: crate::hir::HirBinOp::BitAnd,
                lhs: src,
                rhs: sm_op,
            },
            HirTypeTable::U64,
        );
        let src_shifted = push(
            ops,
            HirOpKind::Binary {
                op: crate::hir::HirBinOp::Shl,
                lhs: src_masked,
                rhs: sh_op,
            },
            HirTypeTable::U64,
        );
        return Ok(Some(push(
            ops,
            HirOpKind::Binary {
                op: crate::hir::HirBinOp::BitOr,
                lhs: dst_kept,
                rhs: src_shifted,
            },
            HirTypeTable::U64,
        )));
    }

    // 5. `vsriq_n_u8(uint8x16_t dst, uint8x16_t src, int n)` (`1 <= n <= 8`): 128-bit shift-right-and-insert!
    if name == "vsriq_n_u8" || name == "vsriq_n_s8" {
        if args.len() != 3 {
            return Err(format!("`{name}` expects (dst, src, imm_n)"));
        }
        let n = eval_const_hir_int(ops, args[2])
            .ok_or_else(|| format!("`{name}` shift count must be an integer constant"))?;
        if !(1..=8).contains(&n) {
            return Err(format!("`{name}` shift count {n} out of range 1..=8"));
        }
        let u8_vty = SimdLaneKind::U8x16.intern_hir_type(types);
        let dst = coerce_fn(ops, types, args[0], u8_vty);
        let src = coerce_fn(ops, types, args[1], u8_vty);
        if n == 8 {
            return Ok(Some(coerce_fn(ops, types, dst, ops[args[0].0 as usize].ty)));
        }
        let upper_keep = ((0xFFu32 << (8 - n)) & 0xFF) as i64;
        let ub_op = push(ops, HirOpKind::ConstInt(upper_keep), HirTypeTable::U8);
        let mask_v = push(
            ops,
            HirOpKind::Simd(HirSimdOp::Splat {
                scalar: ub_op,
                kind: SimdLaneKind::U8x16,
            }),
            u8_vty,
        );
        let cnt_op = push(ops, HirOpKind::ConstInt(n), HirTypeTable::I32);
        let shifted_src = push(
            ops,
            HirOpKind::Simd(HirSimdOp::Binary {
                op: SimdBinOp::ShrScalar,
                lhs: src,
                rhs: cnt_op,
                kind: SimdLaneKind::U8x16,
            }),
            u8_vty,
        );
        let bsl = push(
            ops,
            HirOpKind::Simd(HirSimdOp::Ternary {
                op: SimdTernaryOp::BitSelect,
                acc_or_mask: mask_v,
                src0: dst,
                src1: shifted_src,
                kind: SimdLaneKind::U8x16,
            }),
            u8_vty,
        );
        return Ok(Some(coerce_fn(ops, types, bsl, ops[args[0].0 as usize].ty)));
    }

    // 6. `vcgtzq_{s8,s16,s32,s64}(v)` -> `v > 0` mask (`uint*x*_t`)!
    if let Some(suf) = name.strip_prefix("vcgtzq_")
        && let Some(src_k) = neon_q_suffix_kind(suf)
    {
        if args.len() != 1 {
            return Err(format!("`{name}` expects 1 argument"));
        }
        let src_vty = src_k.intern_hir_type(types);
        let v = coerce_fn(ops, types, args[0], src_vty);
        let zero = push(ops, HirOpKind::Simd(HirSimdOp::Zero), src_vty);
        let (ckind, cty) =
            lower_vector_binary_op(crate::hir::HirBinOp::Gt, v, zero, ops, types, &mut *coerce_fn)?;
        let cmp_op = push(ops, ckind, cty);
        let u_kind = match src_k {
            SimdLaneKind::I8x16 | SimdLaneKind::U8x16 => SimdLaneKind::U8x16,
            SimdLaneKind::I16x8 | SimdLaneKind::U16x8 => SimdLaneKind::U16x8,
            SimdLaneKind::I32x4 | SimdLaneKind::U32x4 | SimdLaneKind::F32x4 => SimdLaneKind::U32x4,
            SimdLaneKind::I64x2 | SimdLaneKind::U64x2 | SimdLaneKind::F64x2 => SimdLaneKind::U64x2,
        };
        let dst_ty = u_kind.intern_hir_type(types);
        return Ok(Some(coerce_fn(ops, types, cmp_op, dst_ty)));
    }

    // 7. `vtstq_{u8,s8,u16,s16,u32,s32}(a, b)` -> `((a & b) != 0)` per-lane mask (`uint*x*_t`)!
    if let Some(suf) = name.strip_prefix("vtstq_")
        && let Some(src_k) = neon_q_suffix_kind(suf)
        && !src_k.is_float()
    {
        if args.len() != 2 {
            return Err(format!("`{name}` expects 2 arguments"));
        }
        let src_vty = src_k.intern_hir_type(types);
        let a = coerce_fn(ops, types, args[0], src_vty);
        let b = coerce_fn(ops, types, args[1], src_vty);
        let (and_k, and_ty) =
            lower_vector_binary_op(crate::hir::HirBinOp::BitAnd, a, b, ops, types, &mut *coerce_fn)?;
        let and_op = push(ops, and_k, and_ty);
        let zero = push(ops, HirOpKind::Simd(HirSimdOp::Zero), and_ty);
        let (ne_k, ne_ty) = lower_vector_binary_op(
            crate::hir::HirBinOp::Ne,
            and_op,
            zero,
            ops,
            types,
            &mut *coerce_fn,
        )?;
        let ne_op = push(ops, ne_k, ne_ty);
        let u_kind = match src_k {
            SimdLaneKind::I8x16 | SimdLaneKind::U8x16 => SimdLaneKind::U8x16,
            SimdLaneKind::I16x8 | SimdLaneKind::U16x8 => SimdLaneKind::U16x8,
            SimdLaneKind::I32x4 | SimdLaneKind::U32x4 => SimdLaneKind::U32x4,
            _ => SimdLaneKind::U64x2,
        };
        let dst_ty = u_kind.intern_hir_type(types);
        return Ok(Some(coerce_fn(ops, types, ne_op, dst_ty)));
    }

    Ok(None)
}

//! 128-bit SIMD lane kinds, opcodes and packed `MirInst::aux` descriptors.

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
        matches!(self, Self::U8x16 | Self::U16x8 | Self::U32x4 | Self::U64x2)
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
pub fn unpack_simd_op(aux: u16) -> (u8, SimdLaneKind) {
    ((aux >> 4) as u8, SimdLaneKind::from_u16(aux))
}

#[inline]
pub fn unpack_simd_unary(aux: u16) -> (SimdUnaryOp, SimdLaneKind) {
    let (op, lane) = unpack_simd_op(aux);
    (SimdUnaryOp::from_u8(op), lane)
}

#[inline]
pub fn unpack_simd_bin(aux: u16) -> (SimdBinOp, SimdLaneKind) {
    let (op, lane) = unpack_simd_op(aux);
    (SimdBinOp::from_u8(op), lane)
}

#[inline]
pub fn unpack_simd_ternary(aux: u16) -> (SimdTernaryOp, SimdLaneKind) {
    let (op, lane) = unpack_simd_op(aux);
    (SimdTernaryOp::from_u8(op), lane)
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

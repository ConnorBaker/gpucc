//! Columnar Mid-Level SSA IR (`mir` Dialect), `-O2`-Style Optimizer, Pass 5 Liveness,
//! and Host / GPU Device (`gpu.module`) Module Splitter.
//!
//! Every `MirInst` is a fixed-width **16-byte `#[repr(C)]`** columnar record.

use rustc_hash::FxHashMap;

use gpucc_algebra::{ComputeBackend, LivenessTransfer, Opposite, SequentialBackend, VRegBitSet};
use crate::c99_ext::{bitfield_mask_u64, BitIntrinsicKind};
use crate::hir::{
    AapcsSmallRet, ExecSpace, HirBinOp, HirBitfieldDef, HirFunc, HirGlobalVar, HirLValue,
    HirInitFiniEntry, HirModule, HirOpId, HirOpKind, HirStmt, HirStmtId, HirSymId,
    HirSymbolAlias, HirType, HirTypeTable, HirUnaryOp, HirVarStorage, SmallStructRetDesc,
    StructId, SymLinkage, SymVisibility, TypeId,
    BITFIELD_MEMBER_FLAG, CASE_IS_LABEL_FLAG,
};
use crate::layout_euler::align_up;
use crate::simd::{
    pack_shuffle32, pack_simd_lane_idx, pack_simd_op, HirSimdOp,
};

pub const NO_VREG: u32 = u32::MAX;

/// Reserved prefix for translation-unit-local host inline assembly helper symbols.
pub const HOST_INLINE_ASM_STUB_PREFIX: &str = "__gpucc_host_iasm_";

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MirType {
    Void = 0,
    I8 = 1,
    I32 = 2,
    I64 = 3,
    U64 = 4,
    F32 = 5,
    Ptr = 6,
    U8 = 7,
    I16 = 8,
    U16 = 9,
    U32 = 10,
    F64 = 11,
    /// 128-bit (16-byte, 16-byte aligned) SIMD vector register (`q0..q31` NEON / `xmm0..xmm15` SSE).
    V128 = 12,
}

impl MirType {
    pub fn from_hir(ty: TypeId, types: &HirTypeTable) -> Self {
        match types.get(ty) {
            HirType::Void => Self::Void,
            HirType::I8 => Self::I8,
            HirType::Bool | HirType::U8 => Self::U8,
            HirType::I16 => Self::I16,
            HirType::U16 => Self::U16,
            HirType::I32 => Self::I32,
            HirType::U32 => Self::U32,
            HirType::I64 => Self::I64,
            HirType::U64 => Self::U64,
            HirType::F32 => Self::F32,
            HirType::F64 => Self::F64,
            HirType::Vector { .. } => Self::V128,
            HirType::Ptr(_)
            | HirType::Struct(_)
            | HirType::Array { .. }
            | HirType::FnPtr(_) => Self::Ptr,
        }
    }

    #[inline]
    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    #[inline]
    pub fn is_v128(self) -> bool {
        self == Self::V128
    }

    #[inline]
    pub fn is_fp_or_simd(self) -> bool {
        matches!(self, Self::F32 | Self::F64 | Self::V128)
    }

    #[inline]
    pub fn is_64bit(self) -> bool {
        matches!(self, Self::I64 | Self::U64 | Self::Ptr)
    }

    #[inline]
    pub fn is_32bit_int(self) -> bool {
        matches!(self, Self::I32 | Self::U32)
    }

    #[inline]
    pub fn byte_size(self) -> u32 {
        match self {
            Self::Void => 0,
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 | Self::Ptr => 8,
            Self::V128 => 16,
        }
    }

    /// Encode the `<= 16`-byte host register-passing ABI of a by-value C/C++ struct parameter into
    /// `MirFunc::param_tys[i]` (paired with `MirFunc::param_struct_layouts[i] == Some((sz, al))`).
    /// Never produces `MirType::V128`; `Self::U8` marks SysV AMD64 class `MEMORY` (`desc == None`,
    /// e.g. `> 16`B or `<= 16`B with unaligned packed members).
    #[inline]
    pub fn encode_struct_param_abi(desc: Option<SmallStructRetDesc>) -> Self {
        let Some(d) = desc else {
            return Self::U8;
        };
        match (d.aapcs, d.sysv_eb0_sse, d.sysv_eb1_sse) {
            (AapcsSmallRet::HfaF32(_), _, false) => Self::F32,
            (AapcsSmallRet::HfaF32(_), _, true) => Self::U32,
            (AapcsSmallRet::HfaF64(_), _, false) => Self::F64,
            (AapcsSmallRet::HfaF64(_), _, true) => Self::U64,
            (AapcsSmallRet::Gprs(_), true, true) => Self::I64,
            (AapcsSmallRet::Gprs(_), true, false) => Self::I16,
            (AapcsSmallRet::Gprs(_), false, true) => Self::U16,
            (AapcsSmallRet::Gprs(_), false, false) => Self::Ptr,
        }
    }

    /// Decode the host register-passing ABI of a `byte_size`-byte by-value struct parameter from
    /// `MirFunc::param_tys[i]`.
    #[inline]
    pub fn decode_struct_param_abi(self, byte_size: u32) -> HostStructArgAbi {
        let gprs = AapcsSmallRet::Gprs(if byte_size <= 8 { 1 } else { 2 });
        if byte_size == 0 || byte_size > 16 || self == Self::U8 {
            return HostStructArgAbi {
                aapcs: gprs,
                sysv_memory: true,
                sysv_eb0_sse: false,
                sysv_eb1_sse: false,
            };
        }
        match self {
            Self::F32 => HostStructArgAbi {
                aapcs: AapcsSmallRet::HfaF32((byte_size / 4).max(1) as u8),
                sysv_memory: false,
                sysv_eb0_sse: true,
                sysv_eb1_sse: false,
            },
            Self::U32 => HostStructArgAbi {
                aapcs: AapcsSmallRet::HfaF32((byte_size / 4).max(1) as u8),
                sysv_memory: false,
                sysv_eb0_sse: true,
                sysv_eb1_sse: true,
            },
            Self::F64 => HostStructArgAbi {
                aapcs: AapcsSmallRet::HfaF64((byte_size / 8).max(1) as u8),
                sysv_memory: false,
                sysv_eb0_sse: true,
                sysv_eb1_sse: false,
            },
            Self::U64 => HostStructArgAbi {
                aapcs: AapcsSmallRet::HfaF64((byte_size / 8).max(1) as u8),
                sysv_memory: false,
                sysv_eb0_sse: true,
                sysv_eb1_sse: true,
            },
            Self::I64 => HostStructArgAbi {
                aapcs: gprs,
                sysv_memory: false,
                sysv_eb0_sse: true,
                sysv_eb1_sse: true,
            },
            Self::I16 => HostStructArgAbi {
                aapcs: gprs,
                sysv_memory: false,
                sysv_eb0_sse: true,
                sysv_eb1_sse: false,
            },
            Self::U16 => HostStructArgAbi {
                aapcs: gprs,
                sysv_memory: false,
                sysv_eb0_sse: false,
                sysv_eb1_sse: true,
            },
            _ => HostStructArgAbi {
                aapcs: gprs,
                sysv_memory: false,
                sysv_eb0_sse: false,
                sysv_eb1_sse: false,
            },
        }
    }
}

/// Host ABI register classification for a `1..=16`-byte by-value struct argument or parameter.
/// When `byte_size > 16`, AAPCS64 passes an indirect pointer and SysV AMD64 passes `MEMORY` stack words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostStructArgAbi {
    pub aapcs: AapcsSmallRet,
    pub sysv_memory: bool,
    pub sysv_eb0_sse: bool,
    pub sysv_eb1_sse: bool,
}

#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MirCond {
    Eq = 0,
    Ne = 1,
    SLt = 2,
    SLe = 3,
    SGt = 4,
    SGe = 5,
    ULt = 6,
    ULe = 7,
    UGt = 8,
    UGe = 9,
}

impl MirCond {
    pub fn from_u16(v: u16) -> Self {
        match v {
            0 => Self::Eq,
            1 => Self::Ne,
            2 => Self::SLt,
            3 => Self::SLe,
            4 => Self::SGt,
            5 => Self::SGe,
            6 => Self::ULt,
            7 => Self::ULe,
            8 => Self::UGt,
            _ => Self::UGe,
        }
    }
}

/// `MirInst::aux` sub-opcodes for [`MirOp::AtomicFetchAdd`] (`0` = `fetch_add`).
/// Only `0` (`ADD`) is emitted in GPU device code; host backends support the full GCC/C11 RMW family.
pub const ATOMIC_RMW_ADD: u16 = 0;
pub const ATOMIC_RMW_XCHG: u16 = 1;
pub const ATOMIC_RMW_SUB: u16 = 2;
pub const ATOMIC_RMW_AND: u16 = 3;
pub const ATOMIC_RMW_OR: u16 = 4;
pub const ATOMIC_RMW_XOR: u16 = 5;
pub const ATOMIC_RMW_NAND: u16 = 6;
/// `dst = atomic_cas(ptr = src0, expected = dst, desired = src1)` returning previous `*ptr`.
pub const ATOMIC_RMW_CAS: u16 = 7;

/// Host-only `StackAddr` selectors. Ordinary stack slots use `aux = 0`.
pub const STACK_FRAME_ADDRESS: u16 = 1;
pub const STACK_RETURN_ADDRESS: u16 = 2;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MirOp {
    Nop = 0,
    /// `dst = (src1 << 32) | src0` (inline 64-bit integer constant)
    ConstInt = 1,
    /// `dst = f32::from_bits(src0)`
    ConstF32 = 2,
    /// `dst = &rodata_strings[src0]` (string literal address)
    GlobalAddr = 3,
    /// `dst = incoming_param(src0)`
    Param = 4,
    /// `dst = stack_slot_addr(slot_id = src0)` or host frame record query (see `STACK_*`).
    StackAddr = 5,
    /// `dst = src0`
    Copy = 6,
    /// `dst = f64::from_bits((src1 << 32) | src0)` (inline 64-bit IEEE-754 double constant)
    ConstF64 = 7,
    /// `dst (Ptr) = &func.call_symbols[src0]` (address of function or global/bss data symbol)
    SymbolAddr = 8,

    // Binary arithmetic & bitwise
    Add = 10,
    Sub = 11,
    Mul = 12,
    SDiv = 13,
    UDiv = 14,
    SRem = 15,
    URem = 16,
    And = 17,
    Or = 18,
    Xor = 19,
    Shl = 20,
    AShr = 21,
    LShr = 22,

    // Narrow & floating-point extensions / casts
    ZExt8 = 23,
    SExt16 = 24,
    ZExt16 = 25,
    SIToF64 = 26,
    UIToF32 = 27,
    UIToF64 = 28,
    F64ToSI = 29,

    // Unary & casts
    Neg = 30,
    BitNot = 31,
    SExt32To64 = 32,
    ZExt32To64 = 33,
    Trunc64To32 = 34,
    SIToF32 = 35,
    F32ToSI = 36,
    /// Sign-extend low 8 bits (`char`) into 32-bit (`I8`/`I32`) or 64-bit (`I64`/`U64`/`Ptr`)!
    SExt8 = 37,
    /// Copy incoming by-value struct parameter (`dst = NO_VREG`, `src0 = dst_ptr`, `src1 = byte_size`, `aux = param_idx`).
    ParamStructCopy = 38,

    // Comparison: `dst (I32) = (src0 <MirCond(aux)> src1) ? 1 : 0`
    Cmp = 40,
    F32ToUI = 41,
    F64ToUI = 42,
    F32ToF64 = 43,
    F64ToF32 = 44,
    /// Bit manipulation intrinsic (`aux = BitIntrinsicKind as u16`, `src0 = operand`).
    BitIntrinsic = 45,

    // Memory & Atomics
    /// `dst = *(src0 + imm_byte_offset(src1))`
    Load = 50,
    /// `*(src0 + imm_byte_offset(aux)) = src1` (`dst = NO_VREG`)
    Store = 51,
    /// `dst (Ptr) = src0 (Ptr) + src1 (I64 byte offset)`
    PtrAdd = 52,
    /// `dst = atomic_load(src0)`
    AtomicLoad = 53,
    /// `atomic_store(src0, src1)` (`dst = NO_VREG`)
    AtomicStore = 54,
    /// `dst = atomic_fetch_add(src0, src1)`, or with `aux == ATOMIC_RMW_XCHG` the host-only
    /// `dst = atomic_exchange(src0, src1)`.
    AtomicFetchAdd = 55,
    /// Full memory barrier (`__sync_synchronize`)
    Fence = 56,

    // GPU Special Register (`aux = GpuBuiltin as u16`) & CUDA Memory Spaces
    GpuReadReg = 60,
    /// `dst (Ptr) = generic_ptr(func.shared_vars[src0])` (`cvta.shared.u64`)
    SharedAddr = 61,
    /// `dst (Ptr) = generic_ptr(const_var = func.call_symbols[src0])` (`cvta.const.u64`)
    ConstVarAddr = 62,

    // Function calls
    /// Stage call argument `aux` from `src0` immediately prior to `Call` / `CallIndirect`.
    /// `src1 == 1` marks the hidden indirect-result (`sret`) buffer pointer (always `aux == 0`):
    /// AAPCS64 stages it in `x8` without consuming `x0`; SysV AMD64 and PTX pass it as the
    /// ordinary first argument (`%rdi`).
    CallArg = 70,
    /// Stage by-value C `struct` call argument `aux`: `src0 (Ptr)` addresses a caller-owned,
    /// zero-padded temporary copy whose stack slot is rounded up to a multiple of 8 bytes, and
    /// `src1` packs `(log2(align) << 24) | byte_size` (see `MirInst::call_arg_struct`).
    CallArgStruct = 73,
    /// `dst = call symbols[src0](num_args = aux)`
    Call = 71,
    /// `dst = call_indirect (*src0)(num_args = aux)`
    CallIndirect = 72,

    // Control flow terminators
    /// Unconditional branch to `block[src0]`
    Br = 80,
    /// Conditional branch: if `src0 != 0` goto `block[src1]` else goto `block[aux]`
    BrCond = 81,
    /// Return `src0` (or `NO_VREG` for `void`)
    Ret = 82,

    // 128-bit SIMD Vector operations (`MirType::V128`)
    /// `dst (V128) = 0` (all 128 bits zeroed)
    SimdZero = 90,
    /// `dst (V128) = splat(src0 (scalar), lane_kind = aux)`
    SimdSplat = 91,
    /// `dst (scalar) = extract_lane(src0 (V128), aux = (lane << 4) | lane_kind)`
    SimdExtractLane = 92,
    /// `dst (V128 or scalar) = simd_unary(src0 (V128), aux = (SimdUnaryOp << 4) | lane_kind)`
    SimdUnary = 93,
    /// `dst (V128) = insert_lane(src0 (V128), src1 (scalar), aux = (lane << 4) | lane_kind)`
    SimdInsertLane = 94,
    /// `dst (V128) = simd_binary(src0 (V128), src1 (V128 or I32), aux = (SimdBinOp << 4) | lane_kind)`
    SimdBinary = 95,
    /// `dst (V128) = shuffle32(src0 (V128), src1 (V128), aux = m0 | (m1<<3) | (m2<<6) | (m3<<9))`
    SimdShuffle32 = 96,
    /// `dst (V128) = simd_ternary(dst_acc_or_mask, src0, src1, aux = (SimdTernaryOp << 4) | lane_kind)`
    SimdTernaryAcc = 97,
    /// `dst (V128) = ext_bytes(src0 (V128), src1 (V128), aux = byte_offset)` (`ext` / `palignr`)
    SimdExtBytes = 98,

    // C++ exception handling (host code only)
    /// First instruction of a landing pad block: store the exception object pointer (AArch64
    /// `x0` / x86-64 `rax`) into `stack_slots[src0]` and the selector (`x1` / `rdx`) into
    /// `stack_slots[src1]`. `aux != 0`: the pad also runs cleanups when no clause matches. Calls
    /// in a block that lists this block among its successors unwind to it.
    EhPad = 100,
    /// Follows `EhPad`: one clause of the pad's action chain, innermost first. `src0` indexes
    /// `call_symbols` (the `std::type_info` object) or is `NO_VREG` for `catch (...)`; `aux` is
    /// the selector value of the clause (its 1-based type-table index).
    EhFilter = 101,
}

/// Compact 16-byte `#[repr(C)]` flat SSA/columnar MIR instruction!
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MirInst {
    pub op: MirOp,
    pub ty: MirType,
    pub aux: u16,
    pub dst: u32,
    pub src0: u32,
    pub src1: u32,
}

const _: () = assert!(std::mem::size_of::<MirInst>() == 16);

impl MirInst {
    #[inline]
    pub fn const_int(dst: u32, ty: MirType, val: i64) -> Self {
        let bits = val as u64;
        Self {
            op: MirOp::ConstInt,
            ty,
            aux: 0,
            dst,
            src0: bits as u32,
            src1: (bits >> 32) as u32,
        }
    }

    /// Largest by-value `struct` size representable in a `CallArgStruct` (`src1` low 24 bits).
    pub const MAX_CALL_ARG_STRUCT_BYTES: u32 = (1 << 24) - 1;

    /// Build a `CallArgStruct` passing the `byte_size`/`align` struct at `*src_ptr` as argument `arg_idx`.
    #[inline]
    pub fn call_arg_struct(src_ptr: u32, arg_idx: u16, byte_size: u32, align: u32) -> Self {
        Self::call_arg_struct_with_abi(src_ptr, arg_idx, byte_size, align, None)
    }

    /// Build a `CallArgStruct` carrying both `(byte_size, align)` and the `<= 16`B host register
    /// classification (`AAPCS64` HFA vs GPR, `SysV AMD64` per-eightbyte `SSE` vs `INTEGER`).
    #[inline]
    pub fn call_arg_struct_with_abi(
        src_ptr: u32,
        arg_idx: u16,
        byte_size: u32,
        align: u32,
        desc: Option<SmallStructRetDesc>,
    ) -> Self {
        assert!(
            byte_size <= Self::MAX_CALL_ARG_STRUCT_BYTES,
            "by-value struct argument of {byte_size} bytes exceeds the 16 MiB `CallArgStruct` limit"
        );
        let align_log2 = align.max(1).next_power_of_two().trailing_zeros().min(15);
        let abi_bits: u32 = if let Some(d) = desc {
            let aapcs_kind: u32 = match d.aapcs {
                AapcsSmallRet::Gprs(_) => 0,
                AapcsSmallRet::HfaF32(_) => 1,
                AapcsSmallRet::HfaF64(_) => 2,
            };
            (aapcs_kind << 28)
                | (u32::from(d.sysv_eb0_sse) << 30)
                | (u32::from(d.sysv_eb1_sse) << 31)
        } else {
            3 << 28
        };
        Self {
            op: MirOp::CallArgStruct,
            ty: MirType::Ptr,
            aux: arg_idx,
            dst: NO_VREG,
            src0: src_ptr,
            src1: abi_bits | (align_log2 << 24) | byte_size,
        }
    }

    /// `(byte_size, align)` of the by-value struct staged by a `CallArgStruct`.
    #[inline]
    pub fn call_arg_struct_layout(&self) -> (u32, u32) {
        debug_assert_eq!(self.op, MirOp::CallArgStruct);
        (
            self.src1 & Self::MAX_CALL_ARG_STRUCT_BYTES,
            1u32 << ((self.src1 >> 24) & 0xF),
        )
    }

    /// `(byte_size, align, host_abi)` of the by-value struct staged by a `CallArgStruct`.
    #[inline]
    pub fn call_arg_struct_abi(&self) -> (u32, u32, HostStructArgAbi) {
        let (byte_size, align) = self.call_arg_struct_layout();
        let raw_kind = (self.src1 >> 28) & 0x3;
        let sysv_memory = raw_kind == 3 || byte_size == 0 || byte_size > 16;
        let aapcs = if byte_size == 0 || byte_size > 16 {
            AapcsSmallRet::Gprs(2)
        } else {
            match raw_kind {
                1 => AapcsSmallRet::HfaF32((byte_size / 4).max(1) as u8),
                2 => AapcsSmallRet::HfaF64((byte_size / 8).max(1) as u8),
                _ => AapcsSmallRet::Gprs(if byte_size <= 8 { 1 } else { 2 }),
            }
        };
        let sysv_eb0_sse = !sysv_memory && ((self.src1 >> 30) & 1) != 0;
        let sysv_eb1_sse = !sysv_memory && byte_size > 8 && ((self.src1 >> 31) & 1) != 0;
        (
            byte_size,
            align,
            HostStructArgAbi {
                aapcs,
                sysv_memory,
                sysv_eb0_sse,
                sysv_eb1_sse,
            },
        )
    }

    #[inline]
    pub fn const_int_val(&self) -> i64 {
        (((self.src1 as u64) << 32) | (self.src0 as u64)) as i64
    }

    #[inline]
    pub fn const_f64(dst: u32, val: f64) -> Self {
        let bits = val.to_bits();
        Self {
            op: MirOp::ConstF64,
            ty: MirType::F64,
            aux: 0,
            dst,
            src0: bits as u32,
            src1: (bits >> 32) as u32,
        }
    }

    #[inline]
    pub fn const_f64_bits(&self) -> u64 {
        ((self.src1 as u64) << 32) | (self.src0 as u64)
    }

    #[inline]
    pub fn const_f64_val(&self) -> f64 {
        f64::from_bits(self.const_f64_bits())
    }

    #[inline]
    pub fn is_terminator(&self) -> bool {
        matches!(self.op, MirOp::Br | MirOp::BrCond | MirOp::Ret)
    }

    #[inline]
    pub fn has_side_effects(&self) -> bool {
        matches!(
            self.op,
            MirOp::Store
                | MirOp::AtomicLoad
                | MirOp::AtomicStore
                | MirOp::AtomicFetchAdd
                | MirOp::Fence
                | MirOp::ParamStructCopy
                | MirOp::CallArg
                | MirOp::CallArgStruct
                | MirOp::Call
                | MirOp::CallIndirect
                | MirOp::Br
                | MirOp::BrCond
                | MirOp::Ret
                | MirOp::EhPad
                | MirOp::EhFilter
        )
    }

    /// Zero-allocation stack-resident operand use extraction `(uses[0..len], len)`.
    #[inline]
    pub fn inline_uses(&self) -> ([u32; 3], usize) {
        match self.op {
            MirOp::Nop
            | MirOp::ConstInt
            | MirOp::ConstF32
            | MirOp::ConstF64
            | MirOp::SimdZero
            | MirOp::GlobalAddr
            | MirOp::SymbolAddr
            | MirOp::Param
            | MirOp::StackAddr
            | MirOp::Fence
            | MirOp::GpuReadReg
            | MirOp::SharedAddr
            | MirOp::ConstVarAddr
            | MirOp::Br
            | MirOp::EhPad
            | MirOp::EhFilter
            | MirOp::Call => ([0, 0, 0], 0),
            MirOp::Copy
            | MirOp::Neg
            | MirOp::BitNot
            | MirOp::SExt32To64
            | MirOp::ZExt32To64
            | MirOp::Trunc64To32
            | MirOp::SIToF32
            | MirOp::F32ToSI
            | MirOp::SExt8
            | MirOp::ZExt8
            | MirOp::SExt16
            | MirOp::ZExt16
            | MirOp::SIToF64
            | MirOp::UIToF32
            | MirOp::UIToF64
            | MirOp::F64ToSI
            | MirOp::F32ToUI
            | MirOp::F64ToUI
            | MirOp::F32ToF64
            | MirOp::F64ToF32
            | MirOp::BitIntrinsic
            | MirOp::SimdSplat
            | MirOp::SimdExtractLane
            | MirOp::SimdUnary
            | MirOp::ParamStructCopy
            | MirOp::Load
            | MirOp::AtomicLoad
            | MirOp::CallArg
            | MirOp::CallArgStruct
            | MirOp::CallIndirect
            | MirOp::BrCond => ([self.src0, 0, 0], 1),
            MirOp::Ret => {
                if self.src0 != NO_VREG {
                    ([self.src0, 0, 0], 1)
                } else {
                    ([0, 0, 0], 0)
                }
            }
            MirOp::AtomicFetchAdd if self.aux == ATOMIC_RMW_CAS => {
                ([self.src0, self.src1, self.dst], 3)
            }
            MirOp::Add
            | MirOp::Sub
            | MirOp::Mul
            | MirOp::SDiv
            | MirOp::UDiv
            | MirOp::SRem
            | MirOp::URem
            | MirOp::And
            | MirOp::Or
            | MirOp::Xor
            | MirOp::Shl
            | MirOp::AShr
            | MirOp::LShr
            | MirOp::Cmp
            | MirOp::Store
            | MirOp::AtomicStore
            | MirOp::AtomicFetchAdd
            | MirOp::PtrAdd
            | MirOp::SimdInsertLane
            | MirOp::SimdBinary
            | MirOp::SimdShuffle32
            | MirOp::SimdExtBytes => ([self.src0, self.src1, 0], 2),
            MirOp::SimdTernaryAcc => ([self.src0, self.src1, self.dst], 3),
        }
    }

    pub fn uses_and_defs(&self) -> (Vec<u32>, Vec<u32>, bool) {
        let (u_arr, u_len) = self.inline_uses();
        let uses = u_arr[..u_len].to_vec();
        let defs = if self.dst != NO_VREG {
            vec![self.dst]
        } else {
            Vec::new()
        };
        (
            uses,
            defs,
            matches!(self.op, MirOp::Call | MirOp::CallIndirect),
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MirStackSlot {
    pub size: u32,
    pub align: u32,
}

#[derive(Clone, Debug)]
pub struct MirSharedVar {
    pub name: String,
    pub size: u32,
    pub align: u32,
    pub is_extern_dynamic: bool,
}

#[derive(Clone, Debug)]
pub struct MirInlineAsm {
    pub template: String,
    pub is_volatile: bool,
    pub num_outputs: u16,
    pub output_via_ptrs: bool,
    pub output_is_readwrite: Vec<bool>,
    pub output_tys: Vec<MirType>,
}

#[derive(Clone, Debug)]
pub struct MirConstVar {
    pub name: String,
    pub byte_size: u32,
    pub align: u32,
    pub linkage: SymLinkage,
    pub is_extern: bool,
    pub init_bytes: Option<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct MirBlock {
    pub start_inst: u32,
    pub inst_len: u32,
    pub succs: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct MirFunc {
    pub name: String,
    pub exec_space: ExecSpace,
    pub linkage: SymLinkage,
    pub ret_ty: MirType,
    pub param_tys: Vec<MirType>,
    /// `Some((size, align))` when parameter `i` is a by-value C `struct` parameter!
    pub param_struct_layouts: Vec<Option<(u32, u32)>>,
    pub vreg_types: Vec<MirType>,
    pub stack_slots: Vec<MirStackSlot>,
    pub shared_vars: Vec<MirSharedVar>,
    pub inline_asms: Vec<MirInlineAsm>,
    pub insts: Vec<MirInst>,
    pub blocks: Vec<MirBlock>,
    pub call_symbols: Vec<String>,
    /// Parameter `0` is the hidden indirect-result (`sret`) buffer pointer: incoming in AAPCS64
    /// `x8` (explicit parameters still start at `x0`) or SysV AMD64 `%rdi`; the function returns
    /// that pointer (`%rax`, as SysV AMD64 §3.2.3 requires).
    pub has_sret: bool,
    /// `Some(desc)` when this function returns a `1..=16`-byte struct directly in ABI registers.
    pub ret_struct_desc: Option<SmallStructRetDesc>,
    /// Optional CUDA `__launch_bounds__(max_threads[, min_blocks])` on `__global__` kernels.
    pub launch_bounds: Option<(u32, Option<u32>)>,
}

#[derive(Clone, Debug)]
pub struct MirExtern {
    pub name: String,
    pub exec_space: ExecSpace,
    pub ret_ty: MirType,
    pub param_tys: Vec<MirType>,
    /// `Some((size, align))` when parameter `i` is a by-value C `struct` parameter (may be shorter
    /// than `param_tys` for synthesized runtime externs, which take no struct parameters).
    pub param_struct_layouts: Vec<Option<(u32, u32)>>,
    pub variadic: bool,
    pub ret_struct_desc: Option<SmallStructRetDesc>,
}

/// CUDA device image and host registration metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedFatbin {
    pub fatbin_bytes: Vec<u8>,
    pub rdc: bool,
    pub module_id: Option<String>,
    pub wrapper_symbol: String,
    pub global_wrapper: bool,
}

#[derive(Clone, Debug)]
pub struct MirModule {
    pub funcs: Vec<MirFunc>,
    /// Object definitions and extern declarations. `section` carries TLS storage
    /// through the host/device split, including any host asm symbol renames.
    pub globals: Vec<HirGlobalVar>,
    /// Emit a separate `.tdata.<name>` / `.tbss.<name>` for each TLS definition.
    pub data_sections: bool,
    pub externs: Vec<MirExtern>,
    pub rodata_strings: Vec<String>,
    pub const_vars: Vec<MirConstVar>,
    pub init_array_funcs: Vec<String>,
    pub ctors: Vec<HirInitFiniEntry>,
    pub dtors: Vec<HirInitFiniEntry>,
    pub symbol_aliases: Vec<HirSymbolAlias>,
    pub sym_visibilities: std::collections::HashMap<String, SymVisibility>,
    pub weak_externs: std::collections::HashSet<String>,
    pub embedded_fatbin: Option<EmbeddedFatbin>,
    /// Host functions in this module require exception unwinding support.
    pub unwind_tables: bool,
}

impl MirModule {
    /// Deterministic 64-bit FNV-1a fingerprint of this module's code and `__constant__` data.
    ///
    /// Used to derive module-unique device symbols for `static __global__` kernels (see
    /// [`device_kernel_symbol`]). Two modules only share a fingerprint when their device code is
    /// identical, in which case their same-named static kernels are interchangeable.
    pub fn content_fingerprint(&self) -> u64 {
        fn mix(h: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
            // Length/terminator byte so adjacent fields cannot alias each other.
            *h ^= 0xff;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for f in &self.funcs {
            mix(&mut h, f.name.as_bytes());
            mix(&mut h, &[f.ret_ty as u8, f.linkage as u8, f.exec_space as u8]);
            for &pty in &f.param_tys {
                mix(&mut h, &[pty as u8]);
            }
            for slot in &f.stack_slots {
                mix(&mut h, &slot.size.to_le_bytes());
            }
            for inst in &f.insts {
                let mut raw = [0u8; 16];
                raw[0] = inst.op as u8;
                raw[1] = inst.ty as u8;
                raw[2..4].copy_from_slice(&inst.aux.to_le_bytes());
                raw[4..8].copy_from_slice(&inst.dst.to_le_bytes());
                raw[8..12].copy_from_slice(&inst.src0.to_le_bytes());
                raw[12..16].copy_from_slice(&inst.src1.to_le_bytes());
                mix(&mut h, &raw);
            }
            for sym in &f.call_symbols {
                mix(&mut h, sym.as_bytes());
            }
            for asm in &f.inline_asms {
                mix(&mut h, format!("{asm:?}").as_bytes());
            }
        }
        for cv in &self.const_vars {
            mix(&mut h, cv.name.as_bytes());
            mix(&mut h, &cv.byte_size.to_le_bytes());
            if let Some(init) = &cv.init_bytes {
                mix(&mut h, init);
            }
        }
        for s in &self.rodata_strings {
            mix(&mut h, s.as_bytes());
        }
        h
    }

    /// Device-side symbol names of this module's functions, index-aligned with `funcs`
    /// (see [`device_kernel_symbol`]).
    pub fn device_symbols(&self) -> Vec<String> {
        let has_static_kernel = self
            .funcs
            .iter()
            .any(|f| f.exec_space == ExecSpace::GlobalKernel && f.linkage == SymLinkage::Local);
        let fp = if has_static_kernel {
            self.content_fingerprint()
        } else {
            0
        };
        self.funcs.iter().map(|f| device_kernel_symbol(f, fp)).collect()
    }
}

/// Device-side (PTX / `__cudaRegisterFunction`) symbol of `func`.
///
/// `static __global__` kernels are module-local `.entry` symbols. After an `-fgpu-rdc` `nvlink`
/// several TUs' static kernels share ONE device image and the CUDA runtime looks kernels up by
/// name, so two `static __global__ void k(...)` in different TUs would both resolve to whichever
/// `k` comes first. They therefore get a module-unique name
/// `__gpucc_static_<module fingerprint>_<name>`; every other function keeps its source name.
pub fn device_kernel_symbol(func: &MirFunc, module_fingerprint: u64) -> String {
    if func.exec_space == ExecSpace::GlobalKernel && func.linkage == SymLinkage::Local {
        format!("__gpucc_static_{module_fingerprint:016x}_{}", func.name)
    } else {
        func.name.clone()
    }
}

/// Heterogeneous Host + GPU Device (`gpu.module`) split result.
#[derive(Clone, Debug)]
pub struct SplitMirModules {
    pub host: MirModule,
    pub device: MirModule,
}

/// Lower `HirModule` into optimized columnar `MirModule`.
pub fn lower_hir_to_mir<B: ComputeBackend>(hir: &HirModule, backend: &B) -> MirModule {
    let externs: Vec<MirExtern> = hir
        .extern_funcs
        .iter()
        .map(|ef| {
            let ef_is_device = matches!(ef.exec_space, ExecSpace::Device | ExecSpace::GlobalKernel);
            let ret_v128_wrap = !ef_is_device
                && matches!(*hir.types.get(ef.ret_ty), HirType::Struct(sid) if hir.types.struct_is_v128_abi_wrapper(sid));
            MirExtern {
                name: ef.name.clone(),
                exec_space: ef.exec_space,
                ret_ty: if ret_v128_wrap {
                    MirType::V128
                } else {
                    MirType::from_hir(ef.ret_ty, &hir.types)
                },
                param_tys: ef
                    .param_tys
                    .iter()
                    .map(|&t| hir.types.parameter_abi_type(t))
                    .map(|t| match *hir.types.get(t) {
                        HirType::Struct(sid) => {
                            if !ef_is_device && hir.types.struct_is_v128_abi_wrapper(sid) {
                                MirType::V128
                            } else {
                                MirType::encode_struct_param_abi(
                                    hir.types.classify_small_struct_ret(sid),
                                )
                            }
                        }
                        _ => MirType::from_hir(t, &hir.types),
                    })
                    .collect(),
                variadic: ef.variadic,
                param_struct_layouts: ef
                    .param_tys
                    .iter()
                    .map(|&t| hir.types.parameter_abi_type(t))
                    .map(|t| match *hir.types.get(t) {
                        HirType::Struct(sid) => {
                            if !ef_is_device && hir.types.struct_is_v128_abi_wrapper(sid) {
                                return None;
                            }
                            let layout = &hir.types.structs[sid.0 as usize].layout;
                            let sz = if ef_is_device {
                                layout.total_size
                            } else {
                                hir.types
                                    .classify_small_struct_ret(sid)
                                    .map_or(layout.total_size, |d| u32::from(d.byte_size))
                            };
                            Some((sz, layout.align))
                        }
                        _ => None,
                    })
                    .collect(),
                ret_struct_desc: if ret_v128_wrap {
                    None
                } else {
                    match *hir.types.get(ef.ret_ty) {
                        HirType::Struct(sid) => {
                            hir.types.classify_small_struct_ret(sid).map(|mut d| {
                                if ef_is_device
                                    && u32::from(d.byte_size) < d.align()
                                    && d.align() <= 16
                                {
                                    d.byte_size = align_up(u32::from(d.byte_size), d.align()) as u8;
                                }
                                d
                            })
                        }
                        _ => None,
                    }
                },
            }
        })
        .collect();

    let const_vars: Vec<MirConstVar> = hir
        .constant_vars
        .iter()
        .map(|cv| MirConstVar {
            name: cv.name.clone(),
            byte_size: cv.byte_size,
            align: cv.align,
            linkage: cv.linkage,
            is_extern: cv.is_extern,
            init_bytes: cv.init_bytes.clone(),
        })
        .collect();

    let funcs: Vec<MirFunc> = backend.parallel_compile_items(&hir.funcs, |_, hf| {
        let mut mf = lower_hir_func(hf, &hir.types, &hir.constant_vars);
        if hir.funcs.len() > 1 {
            optimize_and_analyze_mir_func(&mut mf, &SequentialBackend);
        } else {
            optimize_and_analyze_mir_func(&mut mf, backend);
        }
        mf
    });

    MirModule {
        funcs,
        globals: hir.globals.clone(),
        data_sections: false,
        externs,
        rodata_strings: hir.rodata_strings.clone(),
        const_vars,
        init_array_funcs: Vec::new(),
        ctors: hir.ctors.clone(),
        dtors: hir.dtors.clone(),
        symbol_aliases: hir.symbol_aliases.clone(),
        sym_visibilities: hir.sym_visibilities.clone(),
        weak_externs: hir.weak_externs.clone(),
        embedded_fatbin: None,
        unwind_tables: hir.unwind_tables,
    }
}

/// Split a `MirModule` into its **Host Module** and **GPU Device Module (`gpu.module`)**.
pub fn split_host_device(module: &MirModule) -> SplitMirModules {
    let mut host_funcs: Vec<MirFunc> = module
        .funcs
        .iter()
        .filter(|f| matches!(f.exec_space, ExecSpace::Host | ExecSpace::HostDevice))
        .cloned()
        .collect();
    for hf in &mut host_funcs {
        for inst in &mut hf.insts {
            if inst.op == MirOp::ConstVarAddr {
                inst.op = MirOp::SymbolAddr;
            }
        }
    }

    let mut device_funcs: Vec<MirFunc> = module
        .funcs
        .iter()
        .filter(|f| {
            matches!(
                f.exec_space,
                ExecSpace::GlobalKernel | ExecSpace::Device | ExecSpace::HostDevice
            )
        })
        .cloned()
        .collect();
    for df in &mut device_funcs {
        for slot in &mut df.param_struct_layouts {
            if let Some((sz, al)) = slot
                && *sz > 0
                && *sz < *al
                && *al <= 16
            {
                *sz = align_up(*sz, *al);
            }
        }
        if let Some(d) = &mut df.ret_struct_desc
            && u32::from(d.byte_size) < d.align()
            && d.align() <= 16
        {
            d.byte_size = align_up(u32::from(d.byte_size), d.align()) as u8;
        }
        for inst in &mut df.insts {
            match inst.op {
                MirOp::ParamStructCopy => {
                    if let Some(Some((sz, _))) = df.param_struct_layouts.get(inst.aux as usize) {
                        inst.src1 = *sz;
                    }
                }
                MirOp::CallArgStruct => {
                    let (sz, al) = inst.call_arg_struct_layout();
                    if sz > 0 && sz < al && al <= 16 {
                        let new_sz = align_up(sz, al);
                        inst.src1 = (inst.src1 & !MirInst::MAX_CALL_ARG_STRUCT_BYTES) | new_sz;
                    }
                }
                MirOp::Call | MirOp::CallIndirect | MirOp::Ret if inst.src1 != 0 => {
                    let mut d = SmallStructRetDesc::decode_u16(inst.src1 as u16);
                    if u32::from(d.byte_size) < d.align() && d.align() <= 16 {
                        d.byte_size = align_up(u32::from(d.byte_size), d.align()) as u8;
                        inst.src1 = (inst.src1 & 0xFFFF_0000) | u32::from(d.encode_u16());
                    }
                }
                _ => {}
            }
        }
    }

    let host_externs: Vec<MirExtern> = module
        .externs
        .iter()
        .filter(|e| {
            matches!(
                e.exec_space,
                ExecSpace::Host | ExecSpace::HostDevice | ExecSpace::GlobalKernel
            )
        })
        .cloned()
        .collect();

    let mut device_externs: Vec<MirExtern> = module
        .externs
        .iter()
        .filter(|e| matches!(e.exec_space, ExecSpace::Device | ExecSpace::HostDevice))
        .cloned()
        .collect();
    for de in &mut device_externs {
        for slot in &mut de.param_struct_layouts {
            if let Some((sz, al)) = slot
                && *sz > 0
                && *sz < *al
                && *al <= 16
            {
                *sz = align_up(*sz, *al);
            }
        }
        if let Some(d) = &mut de.ret_struct_desc
            && u32::from(d.byte_size) < d.align()
            && d.align() <= 16
        {
            d.byte_size = align_up(u32::from(d.byte_size), d.align()) as u8;
        }
    }

    SplitMirModules {
        host: MirModule {
            funcs: host_funcs,
            globals: module.globals.clone(),
            data_sections: module.data_sections,
            externs: host_externs,
            rodata_strings: module.rodata_strings.clone(),
            const_vars: Vec::new(),
            init_array_funcs: module.init_array_funcs.clone(),
            ctors: module.ctors.clone(),
            dtors: module.dtors.clone(),
            symbol_aliases: module.symbol_aliases.clone(),
            sym_visibilities: module.sym_visibilities.clone(),
            weak_externs: module.weak_externs.clone(),
            embedded_fatbin: module.embedded_fatbin.clone(),
            unwind_tables: module.unwind_tables,
        },
        device: MirModule {
            funcs: device_funcs,
            globals: Vec::new(),
            data_sections: false,
            externs: device_externs,
            rodata_strings: Vec::new(),
            const_vars: module.const_vars.clone(),
            init_array_funcs: Vec::new(),
            ctors: Vec::new(),
            dtors: Vec::new(),
            symbol_aliases: Vec::new(),
            sym_visibilities: std::collections::HashMap::new(),
            weak_externs: std::collections::HashSet::new(),
            embedded_fatbin: None,
            unwind_tables: false,
        },
    }
}

// --- HIR -> MIR Structured CFG Lowering ---

/// Where a function-local HIR symbol lives in MIR.
#[derive(Clone, Copy, Debug)]
enum MirSymLoc {
    /// Register-allocated scalar.
    Vreg(u32),
    /// Stack slot (aggregates and address-taken scalars with alignment `<= 16` on host, or any `.local` on pure GPU).
    StackSlot(u32),
    /// Over-aligned (`align > 16`) host stack slot padded by `align - 1` bytes whose runtime
    /// `align`-byte-aligned base address `(raw_stack_addr + (align - 1)) & !(align - 1)` is
    /// precomputed in entry block `bb0` into `ptr_vreg`.
    OverAlignedStack { ptr_vreg: u32 },
    /// CUDA `__shared__` block `shared_vars[idx]`. `is_block_addr` marks `extern __shared__ T v[]`,
    /// whose (pointer-typed) value IS the block's address rather than a value loaded from it.
    SharedSlot { idx: u32, is_block_addr: bool },
}

struct MirBuilder<'a> {
    hf: &'a HirFunc,
    types: &'a HirTypeTable,
    constant_vars: &'a [ crate::hir::HirConstantVar ],
    vreg_types: Vec<MirType>,
    stack_slots: Vec<MirStackSlot>,
    shared_vars: Vec<MirSharedVar>,
    inline_asms: Vec<MirInlineAsm>,
    sym_storage: Vec<MirSymLoc>,
    blocks_insts: Vec<Vec<MirInst>>,
    cur_bb: usize,
    call_symbols: Vec<String>,
    call_sym_map: FxHashMap<String, u32>,
    break_targets: Vec<usize>,
    continue_targets: Vec<usize>,
    /// `goto` label id -> basic block (created on first reference, forward or backward).
    label_blocks: FxHashMap<u32, usize>,
    /// Every `HirStmt::EhTry` region of the function, in the order they were entered.
    eh_regions: Vec<EhRegion>,
    /// Regions enclosing the code being lowered, outermost first.
    eh_stack: Vec<usize>,
    /// `(block, region)`: the call ending `block` unwinds to the landing pad of `region`.
    eh_edges: Vec<(usize, usize)>,
}

/// One C++ exception region (`HirStmt::EhTry`). Its landing pad is lowered after the function's
/// normal code, so the blocks of every pad sit behind the last block of the fall-through path.
struct EhRegion {
    parent: Option<usize>,
    pad_slice: (u32, u32),
    exc_sym: HirSymId,
    sel_sym: HirSymId,
    catches: Vec<(Option<String>, u32)>,
    is_cleanup: bool,
    /// Landing pad entry block: `EhPad`, the `EhFilter` chain, then a branch to `body_bb`.
    pad_bb: Option<usize>,
    /// First block of `pad_slice`; inner pads that keep unwinding branch here directly.
    body_bb: Option<usize>,
    /// Where the pad continues when it falls off its end (a `catch` handler that completes).
    cont_bb: Option<usize>,
    /// Some call unwinds to this pad, or an inner pad continues into it.
    used: bool,
    lowered: bool,
    break_targets: Vec<usize>,
    continue_targets: Vec<usize>,
}

impl<'a> MirBuilder<'a> {
    fn new_vreg(&mut self, ty: MirType) -> u32 {
        let id = self.vreg_types.len() as u32;
        self.vreg_types.push(ty);
        id
    }

    fn new_block(&mut self) -> usize {
        let id = self.blocks_insts.len();
        self.blocks_insts.push(Vec::new());
        id
    }

    fn is_cur_terminated(&self) -> bool {
        self.blocks_insts[self.cur_bb]
            .last()
            .map(|i| i.is_terminator())
            .unwrap_or(false)
    }

    fn emit(&mut self, inst: MirInst) {
        if self.is_cur_terminated() {
            return;
        }
        self.blocks_insts[self.cur_bb].push(inst);
        // Inside an exception region a call ends its block: the block gets the landing pad as
        // an extra successor (see `lower_hir_func`), so liveness keeps everything the pad reads
        // alive across exactly this call.
        if matches!(inst.op, MirOp::Call | MirOp::CallIndirect)
            && let Some(&region) = self.eh_stack.last()
        {
            self.eh_regions[region].used = true;
            let next = self.new_block();
            self.blocks_insts[self.cur_bb].push(MirInst {
                op: MirOp::Br,
                ty: MirType::Void,
                aux: 0,
                dst: NO_VREG,
                src0: next as u32,
                src1: 0,
            });
            self.eh_edges.push((self.cur_bb, region));
            self.cur_bb = next;
        }
    }

    fn eh_region_body_bb(&mut self, region: usize) -> usize {
        if let Some(bb) = self.eh_regions[region].body_bb {
            return bb;
        }
        let bb = self.new_block();
        self.eh_regions[region].body_bb = Some(bb);
        bb
    }

    fn eh_stack_slot(&self, sym: HirSymId) -> u32 {
        match self.sym_storage[sym.0 as usize] {
            MirSymLoc::StackSlot(slot) => slot,
            _ => panic!(
                "exception slot `{}` of `{}` must be an address-taken local",
                self.hf.symbols[sym.0 as usize].name, self.hf.name
            ),
        }
    }

    /// Lower the landing pads of every region something unwinds to. Lowering a pad can reach
    /// further regions (the regions of a `catch` handler, or an enclosing pad it continues
    /// into), so this runs to a fixed point.
    fn lower_eh_pads(&mut self) {
        while let Some(region) =
            (0..self.eh_regions.len()).find(|&r| self.eh_regions[r].used && !self.eh_regions[r].lowered)
        {
            self.eh_regions[region].lowered = true;
            let pad_bb = self.new_block();
            self.eh_regions[region].pad_bb = Some(pad_bb);
            let body_bb = self.eh_region_body_bb(region);

            // The pad runs in the context the region statement was in.
            let mut ancestors = Vec::new();
            let mut up = self.eh_regions[region].parent;
            while let Some(r) = up {
                ancestors.push(r);
                up = self.eh_regions[r].parent;
            }
            ancestors.reverse();
            let saved_stack = std::mem::replace(&mut self.eh_stack, ancestors);
            let saved_break =
                std::mem::replace(&mut self.break_targets, self.eh_regions[region].break_targets.clone());
            let saved_continue = std::mem::replace(
                &mut self.continue_targets,
                self.eh_regions[region].continue_targets.clone(),
            );

            // Action chain of a call in this region: its own clauses, then those of every
            // enclosing region. Nothing is tried after a `catch (...)`.
            let mut clauses: Vec<(Option<String>, u32)> = Vec::new();
            let mut cleanup = false;
            let mut saw_catch_all = false;
            let mut cur = Some(region);
            while let Some(r) = cur {
                let reg = &self.eh_regions[r];
                cleanup |= reg.is_cleanup;
                if !saw_catch_all {
                    for (ty, filter) in &reg.catches {
                        if !clauses.iter().any(|(t, _)| t == ty) {
                            clauses.push((ty.clone(), *filter));
                        }
                        if ty.is_none() {
                            saw_catch_all = true;
                            break;
                        }
                    }
                }
                cur = reg.parent;
            }

            let exc_slot = self.eh_stack_slot(self.eh_regions[region].exc_sym);
            let sel_slot = self.eh_stack_slot(self.eh_regions[region].sel_sym);
            self.cur_bb = pad_bb;
            self.emit(MirInst {
                op: MirOp::EhPad,
                ty: MirType::Void,
                aux: u16::from(cleanup),
                dst: NO_VREG,
                src0: exc_slot,
                src1: sel_slot,
            });
            for (ty, filter) in clauses {
                let sym = match ty {
                    Some(name) => self.intern_callee(&name),
                    None => NO_VREG,
                };
                self.emit(MirInst {
                    op: MirOp::EhFilter,
                    ty: MirType::Void,
                    aux: filter as u16,
                    dst: NO_VREG,
                    src0: sym,
                    src1: 0,
                });
            }
            self.emit(MirInst {
                op: MirOp::Br,
                ty: MirType::Void,
                aux: 0,
                dst: NO_VREG,
                src0: body_bb as u32,
                src1: 0,
            });
            self.cur_bb = body_bb;
            let pad_slice = self.eh_regions[region].pad_slice;
            self.lower_stmt_slice(pad_slice);
            if !self.is_cur_terminated() {
                // A handler that completes continues after the region. A cleanup pad always
                // ends in `EhResume`, so without a continuation this point is unreachable.
                let target = self.eh_regions[region].cont_bb.unwrap_or(self.cur_bb);
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: target as u32,
                    src1: 0,
                });
            }

            self.eh_stack = saved_stack;
            self.break_targets = saved_break;
            self.continue_targets = saved_continue;
        }
    }

    fn intern_callee(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.call_sym_map.get(name) {
            return id;
        }
        let id = self.call_symbols.len() as u32;
        self.call_symbols.push(name.to_string());
        self.call_sym_map.insert(name.to_string(), id);
        id
    }

    fn sym_addr(&mut self, sym: HirSymId) -> u32 {
        match self.sym_storage[sym.0 as usize] {
            MirSymLoc::StackSlot(slot) => {
                let ptr = self.new_vreg(MirType::Ptr);
                self.emit(MirInst {
                    op: MirOp::StackAddr,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst: ptr,
                    src0: slot,
                    src1: 0,
                });
                ptr
            }
            MirSymLoc::OverAlignedStack { ptr_vreg } => ptr_vreg,
            MirSymLoc::SharedSlot { idx, .. } => {
                let ptr = self.new_vreg(MirType::Ptr);
                self.emit(MirInst {
                    op: MirOp::SharedAddr,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst: ptr,
                    src0: idx,
                    src1: 0,
                });
                ptr
            }
            MirSymLoc::Vreg(_) => panic!("expected memory-backed symbol for `sym_addr`"),
        }
    }

    fn const_var_addr(&mut self, cvar_idx: u32) -> u32 {
        let cname = &self.constant_vars[cvar_idx as usize].name;
        let sid = self.intern_callee(cname);
        let ptr = self.new_vreg(MirType::Ptr);
        let op = if self.hf.exec_space == ExecSpace::Host {
            MirOp::SymbolAddr
        } else {
            MirOp::ConstVarAddr
        };
        self.emit(MirInst {
            op,
            ty: MirType::Ptr,
            aux: 0,
            dst: ptr,
            src0: sid,
            src1: 0,
        });
        ptr
    }

    /// Address of the global variable or function `name` (`MirOp::SymbolAddr`).
    fn global_addr(&mut self, name: &str) -> u32 {
        let sym_id = self.intern_callee(name);
        let ptr = self.new_vreg(MirType::Ptr);
        self.emit(MirInst {
            op: MirOp::SymbolAddr,
            ty: MirType::Ptr,
            aux: 0,
            dst: ptr,
            src0: sym_id,
            src1: 0,
        });
        ptr
    }

    /// Resolve an lvalue ONCE into either `Ok((vreg, hir_ty))` for register-allocated locals
    /// or `Err((addr_vreg, hir_ty))` for memory-backed lvalues (preventing double evaluation of `arr[i++] += 1`!).
    fn eval_lvalue_place(&mut self, target: &HirLValue) -> Result<(u32, TypeId), (u32, TypeId)> {
        match target {
            HirLValue::Var(sym) => {
                let hty = self.hf.symbols[sym.0 as usize].ty;
                match self.sym_storage[sym.0 as usize] {
                    MirSymLoc::Vreg(vreg) => Ok((vreg, hty)),
                    MirSymLoc::StackSlot(_)
                    | MirSymLoc::OverAlignedStack { .. }
                    | MirSymLoc::SharedSlot { .. } => Err((self.sym_addr(*sym), hty)),
                }
            }
            HirLValue::GlobalVar(gname) => {
                // Type isn't stored on `HirLValue::GlobalVar`, caller supplies expected type if needed;
                // return VOID sentinel when caller uses its own `hop.ty`.
                Err((self.global_addr(gname), HirTypeTable::VOID))
            }
            HirLValue::Deref(ptr_op) => {
                let ptr = self.lower_op(*ptr_op);
                let hty = self.elem_hir_type(self.hf.ops[ptr_op.0 as usize].ty);
                Err((ptr, hty))
            }
            HirLValue::Index { base, index } => {
                let elem_ty = self.elem_hir_type(self.hf.ops[base.0 as usize].ty);
                let ptr = self.lower_element_ptr(*base, *index, elem_ty);
                Err((ptr, elem_ty))
            }
            HirLValue::Field {
                base,
                struct_id,
                field_idx,
                ..
            } => {
                let base_ptr = self.lower_op(*base);
                let sdef = &self.types.structs[struct_id.0 as usize];
                let offset = sdef.layout.field_offsets[*field_idx as usize];
                let fty = sdef.fields[*field_idx as usize].1;
                Err((self.offset_ptr(base_ptr, offset), fty))
            }
        }
    }

    /// Store the scalar `val` into `target` (evaluating the lvalue exactly once).
    fn store_to_hir_lvalue(&mut self, target: &HirLValue, val: u32, val_ty: MirType) {
        match self.eval_lvalue_place(target) {
            Ok((vreg, _)) => {
                if vreg != val {
                    self.emit(MirInst {
                        op: MirOp::Copy,
                        ty: val_ty,
                        aux: 0,
                        dst: vreg,
                        src0: val,
                        src1: 0,
                    });
                }
            }
            Err((ptr, _)) => {
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: val_ty,
                    aux: 0,
                    dst: NO_VREG,
                    src0: ptr,
                    src1: val,
                });
            }
        }
    }

    /// Load the scalar value of `target` as a `ty` (evaluating the lvalue exactly once).
    fn load_from_hir_lvalue(&mut self, target: &HirLValue, ty: MirType) -> u32 {
        match self.eval_lvalue_place(target) {
            Ok((vreg, _)) => vreg,
            Err((ptr, _)) => {
                let d = self.new_vreg(ty);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty,
                    aux: 0,
                    dst: d,
                    src0: ptr,
                    src1: 0,
                });
                d
            }
        }
    }

    fn emit_zero_bytes(&mut self, base_ptr: u32, mut off: u32, len: u32) {
        let end = off + len;
        let z64 = if off + 8 <= end && (off % 8 == 0) {
            let v = self.new_vreg(MirType::I64);
            self.emit(MirInst::const_int(v, MirType::I64, 0));
            Some(v)
        } else {
            None
        };
        if let Some(zv) = z64 {
            while off + 8 <= end {
                let p = self.offset_ptr(base_ptr, off);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I64,
                    aux: 0,
                    dst: NO_VREG,
                    src0: p,
                    src1: zv,
                });
                off += 8;
            }
        }
        if off + 4 <= end && (off % 4 == 0) {
            let zv = self.new_vreg(MirType::I32);
            self.emit(MirInst::const_int(zv, MirType::I32, 0));
            while off + 4 <= end {
                let p = self.offset_ptr(base_ptr, off);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I32,
                    aux: 0,
                    dst: NO_VREG,
                    src0: p,
                    src1: zv,
                });
                off += 4;
            }
        }
        if off < end {
            let zv = self.new_vreg(MirType::U8);
            self.emit(MirInst::const_int(zv, MirType::U8, 0));
            while off < end {
                let p = self.offset_ptr(base_ptr, off);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::U8,
                    aux: 0,
                    dst: NO_VREG,
                    src0: p,
                    src1: zv,
                });
                off += 1;
            }
        }
    }

    fn lower_stmt_slice(&mut self, slice: (u32, u32)) {
        let start = slice.0 as usize;
        let end = start + slice.1 as usize;
        for idx in start..end {
            let sid = self.hf.block_items[idx];
            self.lower_stmt_reachable(sid);
        }
    }

    /// Lower `sid` unless it is dead code after `return` / `break` / `continue` / `goto`. Code after a
    /// terminator becomes reachable again at a `goto` label, so a statement that IS or CONTAINS a
    /// label is always lowered (into a fresh block when the current one is already closed).
    fn lower_stmt_reachable(&mut self, sid: HirStmtId) {
        if self.is_cur_terminated() {
            if !self.stmt_contains_label(sid) {
                return;
            }
            if !matches!(self.hf.stmts[sid.0 as usize], HirStmt::Label(_)) {
                // e.g. `return 0; if (c) { retry: ... }`: only the label is a live entry point; the
                // enclosing statement's own header lowers into an unreachable block.
                self.cur_bb = self.new_block();
            }
        }
        self.lower_stmt(sid);
    }

    fn stmt_contains_label(&self, sid: HirStmtId) -> bool {
        let slice_has = |this: &Self, slice: (u32, u32)| -> bool {
            let start = slice.0 as usize;
            (start..start + slice.1 as usize)
                .any(|idx| this.stmt_contains_label(this.hf.block_items[idx]))
        };
        match &self.hf.stmts[sid.0 as usize] {
            HirStmt::Label(_) => true,
            HirStmt::If {
                then_slice,
                else_slice,
                ..
            } => slice_has(self, *then_slice) || slice_has(self, *else_slice),
            HirStmt::While { body_slice, .. }
            | HirStmt::DoWhile { body_slice, .. }
            | HirStmt::Switch { body_slice, .. } => slice_has(self, *body_slice),
            HirStmt::For {
                body_slice,
                step_slice,
                ..
            } => slice_has(self, *body_slice) || slice_has(self, *step_slice),
            HirStmt::EhTry { body_slice, .. } => slice_has(self, *body_slice),
            _ => false,
        }
    }

    fn label_block(&mut self, label: u32) -> usize {
        if let Some(&bb) = self.label_blocks.get(&label) {
            return bb;
        }
        let bb = self.new_block();
        self.label_blocks.insert(label, bb);
        bb
    }

    fn lower_stmt(&mut self, sid: HirStmtId) {
        match &self.hf.stmts[sid.0 as usize] {
            HirStmt::VarDecl { sym, init } => {
                if let Some(init_op) = init {
                    let val = self.lower_op(*init_op);
                    let hir_ty = self.hf.symbols[sym.0 as usize].ty;
                    let sym_ty = MirType::from_hir(hir_ty, self.types);
                    if let HirType::Struct(struct_id) = *self.types.get(hir_ty) {
                        let dst_addr = self.sym_addr(*sym);
                        let layout = &self.types.structs[struct_id.0 as usize].layout;
                        self.emit_memcpy_fixed(dst_addr, val, layout.total_size, layout.align);
                    } else {
                        match self.sym_storage[sym.0 as usize] {
                            MirSymLoc::Vreg(vreg) => {
                                self.emit(MirInst {
                                    op: MirOp::Copy,
                                    ty: sym_ty,
                                    aux: 0,
                                    dst: vreg,
                                    src0: val,
                                    src1: 0,
                                });
                            }
                            MirSymLoc::StackSlot(_)
                            | MirSymLoc::OverAlignedStack { .. }
                            | MirSymLoc::SharedSlot { .. } => {
                                let addr = self.sym_addr(*sym);
                                self.emit(MirInst {
                                    op: MirOp::Store,
                                    ty: sym_ty,
                                    aux: 0,
                                    dst: NO_VREG,
                                    src0: addr,
                                    src1: val,
                                });
                            }
                        }
                    }
                }
            }
            HirStmt::ZeroBytes { sym, offset, len } => {
                if *len > 0 {
                    let base = self.sym_addr(*sym);
                    self.emit_zero_bytes(base, *offset, *len);
                }
            }
            HirStmt::Assign { target, value } => {
                let _ = self.emit_assign_lvalue(target, *value);
            }
            HirStmt::Expr(op) => {
                let _ = self.lower_op(*op);
            }
            HirStmt::If {
                cond,
                then_slice,
                else_slice,
            } => {
                let raw_cond = self.lower_op(*cond);
                let cond_v = self.ensure_bool_i32(raw_cond);
                let then_bb = self.new_block();
                let has_else = else_slice.1 > 0;
                let else_bb = if has_else { self.new_block() } else { 0 };
                let merge_bb = self.new_block();
                let false_target = if has_else { else_bb } else { merge_bb };

                self.emit(MirInst {
                    op: MirOp::BrCond,
                    ty: MirType::Void,
                    aux: false_target as u16,
                    dst: NO_VREG,
                    src0: cond_v,
                    src1: then_bb as u32,
                });

                self.cur_bb = then_bb;
                self.lower_stmt_slice(*then_slice);
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: merge_bb as u32,
                    src1: 0,
                });

                if has_else {
                    self.cur_bb = else_bb;
                    self.lower_stmt_slice(*else_slice);
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: merge_bb as u32,
                        src1: 0,
                    });
                }

                self.cur_bb = merge_bb;
            }
            HirStmt::While { cond, body_slice } => {
                let header_bb = self.new_block();
                let body_bb = self.new_block();
                let exit_bb = self.new_block();

                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: header_bb as u32,
                    src1: 0,
                });

                self.cur_bb = header_bb;
                let raw_cond = self.lower_op(*cond);
                let cond_v = self.ensure_bool_i32(raw_cond);
                self.emit(MirInst {
                    op: MirOp::BrCond,
                    ty: MirType::Void,
                    aux: exit_bb as u16,
                    dst: NO_VREG,
                    src0: cond_v,
                    src1: body_bb as u32,
                });

                self.break_targets.push(exit_bb);
                self.continue_targets.push(header_bb);
                self.cur_bb = body_bb;
                self.lower_stmt_slice(*body_slice);
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: header_bb as u32,
                    src1: 0,
                });
                self.break_targets.pop();
                self.continue_targets.pop();

                self.cur_bb = exit_bb;
            }
            HirStmt::For {
                cond,
                body_slice,
                step_slice,
            } => {
                let header_bb = self.new_block();
                let body_bb = self.new_block();
                let has_step = step_slice.1 > 0;
                let step_bb = if has_step { self.new_block() } else { header_bb };
                let exit_bb = self.new_block();

                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: header_bb as u32,
                    src1: 0,
                });

                self.cur_bb = header_bb;
                let raw_cond = self.lower_op(*cond);
                let cond_v = self.ensure_bool_i32(raw_cond);
                self.emit(MirInst {
                    op: MirOp::BrCond,
                    ty: MirType::Void,
                    aux: exit_bb as u16,
                    dst: NO_VREG,
                    src0: cond_v,
                    src1: body_bb as u32,
                });

                self.break_targets.push(exit_bb);
                self.continue_targets.push(step_bb);
                self.cur_bb = body_bb;
                self.lower_stmt_slice(*body_slice);
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: step_bb as u32,
                    src1: 0,
                });
                self.break_targets.pop();
                self.continue_targets.pop();

                if has_step {
                    self.cur_bb = step_bb;
                    self.lower_stmt_slice(*step_slice);
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: header_bb as u32,
                        src1: 0,
                    });
                }

                self.cur_bb = exit_bb;
            }
            HirStmt::DoWhile { body_slice, cond } => {
                let body_bb = self.new_block();
                let cond_bb = self.new_block();
                let exit_bb = self.new_block();

                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: body_bb as u32,
                    src1: 0,
                });

                self.break_targets.push(exit_bb);
                self.continue_targets.push(cond_bb);
                self.cur_bb = body_bb;
                self.lower_stmt_slice(*body_slice);
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: cond_bb as u32,
                    src1: 0,
                });
                self.break_targets.pop();
                self.continue_targets.pop();

                self.cur_bb = cond_bb;
                let raw_cond = self.lower_op(*cond);
                let cond_v = self.ensure_bool_i32(raw_cond);
                self.emit(MirInst {
                    op: MirOp::BrCond,
                    ty: MirType::Void,
                    aux: exit_bb as u16,
                    dst: NO_VREG,
                    src0: cond_v,
                    src1: body_bb as u32,
                });

                self.cur_bb = exit_bb;
            }
            HirStmt::Switch {
                cond,
                body_slice,
                cases,
                default_offset,
            } => {
                let disc_raw = self.lower_op(*cond);
                let disc_ty = self.vreg_types[disc_raw as usize];
                let cmp_ty = if disc_ty.is_64bit() {
                    disc_ty
                } else {
                    MirType::I32
                };
                let disc = if disc_ty == cmp_ty {
                    disc_raw
                } else {
                    self.emit_mir_cast(disc_raw, disc_ty, cmp_ty, false)
                };

                let total_stmts = body_slice.1;
                let exit_bb = self.new_block();

                // Map each unique statement offset (or nested `CASE_IS_LABEL_FLAG | lbl_id`) referenced
                // by `case` / `default` to a basic block.
                let mut offset_to_bb: FxHashMap<u32, usize> = FxHashMap::default();
                for &(_, off) in cases {
                    if (off & CASE_IS_LABEL_FLAG) != 0 {
                        let bb = self.label_block(off & !CASE_IS_LABEL_FLAG);
                        offset_to_bb.insert(off, bb);
                    } else if off >= total_stmts {
                        offset_to_bb.insert(off, exit_bb);
                    } else {
                        offset_to_bb.entry(off).or_insert_with(|| self.new_block());
                    }
                }
                if let Some(doff) = *default_offset {
                    if (doff & CASE_IS_LABEL_FLAG) != 0 {
                        let bb = self.label_block(doff & !CASE_IS_LABEL_FLAG);
                        offset_to_bb.insert(doff, bb);
                    } else if doff >= total_stmts {
                        offset_to_bb.insert(doff, exit_bb);
                    } else {
                        offset_to_bb.entry(doff).or_insert_with(|| self.new_block());
                    }
                }
                let default_bb = default_offset
                    .and_then(|doff| offset_to_bb.get(&doff).copied())
                    .unwrap_or(exit_bb);

                // Emit sequential dispatch comparisons across `cases`.
                for &(cval, coff) in cases {
                    let target_bb = offset_to_bb[&coff];
                    let next_test_bb = self.new_block();
                    let k_vreg = self.new_vreg(cmp_ty);
                    self.emit(MirInst::const_int(k_vreg, cmp_ty, cval));
                    let eq_vreg = self.new_vreg(MirType::I32);
                    self.emit(MirInst {
                        op: MirOp::Cmp,
                        ty: MirType::I32,
                        aux: MirCond::Eq as u16,
                        dst: eq_vreg,
                        src0: disc,
                        src1: k_vreg,
                    });
                    self.emit(MirInst {
                        op: MirOp::BrCond,
                        ty: MirType::Void,
                        aux: next_test_bb as u16,
                        dst: NO_VREG,
                        src0: eq_vreg,
                        src1: target_bb as u32,
                    });
                    self.cur_bb = next_test_bb;
                }
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: default_bb as u32,
                    src1: 0,
                });

                self.break_targets.push(exit_bb);
                let start = body_slice.0;
                for rel_idx in 0..total_stmts {
                    if let Some(&lbl_bb) = offset_to_bb.get(&rel_idx) {
                        if !self.is_cur_terminated() {
                            self.emit(MirInst {
                                op: MirOp::Br,
                                ty: MirType::Void,
                                aux: 0,
                                dst: NO_VREG,
                                src0: lbl_bb as u32,
                                src1: 0,
                            });
                        }
                        self.cur_bb = lbl_bb;
                    }
                    let sid = self.hf.block_items[(start + rel_idx) as usize];
                    self.lower_stmt_reachable(sid);
                }
                if !self.is_cur_terminated() {
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: exit_bb as u32,
                        src1: 0,
                    });
                }
                self.break_targets.pop();
                self.cur_bb = exit_bb;
            }
            HirStmt::Label(label) => {
                let bb = self.label_block(*label);
                // Fall through from the preceding statement into the labeled one.
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: bb as u32,
                    src1: 0,
                });
                self.cur_bb = bb;
            }
            HirStmt::EhTry {
                body_slice,
                pad_slice,
                exc_sym,
                sel_sym,
                catches,
                is_cleanup,
            } => {
                if self.hf.exec_space != ExecSpace::Host {
                    // Device code never unwinds.
                    self.lower_stmt_slice(*body_slice);
                    return;
                }
                let region = self.eh_regions.len();
                self.eh_regions.push(EhRegion {
                    parent: self.eh_stack.last().copied(),
                    pad_slice: *pad_slice,
                    exc_sym: *exc_sym,
                    sel_sym: *sel_sym,
                    catches: catches.clone(),
                    is_cleanup: *is_cleanup,
                    pad_bb: None,
                    body_bb: None,
                    cont_bb: None,
                    used: false,
                    lowered: false,
                    break_targets: self.break_targets.clone(),
                    continue_targets: self.continue_targets.clone(),
                });
                self.eh_stack.push(region);
                self.lower_stmt_slice(*body_slice);
                self.eh_stack.pop();
                // A `catch` handler can complete and continue after the region even when the
                // protected code itself always leaves (`try { return f(); } catch (...) {}`).
                if !self.is_cur_terminated() || !catches.is_empty() {
                    let cont = self.new_block();
                    self.eh_regions[region].cont_bb = Some(cont);
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: cont as u32,
                        src1: 0,
                    });
                    self.cur_bb = cont;
                }
            }
            HirStmt::EhResume { exc_sym } => {
                if self.hf.exec_space != ExecSpace::Host {
                    return;
                }
                if let Some(&outer) = self.eh_stack.last() {
                    self.eh_regions[outer].used = true;
                    let bb = self.eh_region_body_bb(outer);
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: bb as u32,
                        src1: 0,
                    });
                } else {
                    let addr = self.sym_addr(*exc_sym);
                    let exc = self.new_vreg(MirType::Ptr);
                    self.emit(MirInst {
                        op: MirOp::Load,
                        ty: MirType::Ptr,
                        aux: 0,
                        dst: exc,
                        src0: addr,
                        src1: 0,
                    });
                    self.emit(MirInst {
                        op: MirOp::CallArg,
                        ty: MirType::Ptr,
                        aux: 0,
                        dst: NO_VREG,
                        src0: exc,
                        src1: 0,
                    });
                    let callee = self.intern_callee("_Unwind_Resume");
                    self.emit(MirInst {
                        op: MirOp::Call,
                        ty: MirType::Void,
                        aux: 1,
                        dst: NO_VREG,
                        src0: callee,
                        src1: 0,
                    });
                    // `_Unwind_Resume` does not return.
                    let here = self.cur_bb;
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: here as u32,
                        src1: 0,
                    });
                }
            }
            HirStmt::Goto(label) => {
                let bb = self.label_block(*label);
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: bb as u32,
                    src1: 0,
                });
            }
            HirStmt::Break => {
                if let Some(&target_bb) = self.break_targets.last() {
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: target_bb as u32,
                        src1: 0,
                    });
                }
            }
            HirStmt::Continue => {
                if let Some(&target_bb) = self.continue_targets.last() {
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: target_bb as u32,
                        src1: 0,
                    });
                }
            }
            HirStmt::Return(val) => {
                let is_pure_device =
                    matches!(self.hf.exec_space, ExecSpace::Device | ExecSpace::GlobalKernel);
                if !is_pure_device
                    && !self.hf.has_sret
                    && let HirType::Struct(sid) = *self.types.get(self.hf.ret_ty)
                    && self.types.struct_is_v128_abi_wrapper(sid)
                {
                    let rv = if let Some(op) = *val {
                        let src_ptr = self.lower_op(op);
                        let v = self.new_vreg(MirType::V128);
                        self.emit(MirInst {
                            op: MirOp::Load,
                            ty: MirType::V128,
                            aux: 0,
                            dst: v,
                            src0: src_ptr,
                            src1: 0,
                        });
                        v
                    } else {
                        let v = self.new_vreg(MirType::V128);
                        self.emit(MirInst {
                            op: MirOp::SimdZero,
                            ty: MirType::V128,
                            aux: 0,
                            dst: v,
                            src0: 0,
                            src1: 0,
                        });
                        v
                    };
                    self.emit(MirInst {
                        op: MirOp::Ret,
                        ty: MirType::V128,
                        aux: 0,
                        dst: NO_VREG,
                        src0: rv,
                        src1: 0,
                    });
                    return;
                }
                if !self.hf.has_sret
                    && let HirType::Struct(sid) = *self.types.get(self.hf.ret_ty)
                    && let Some(desc) = self.types.classify_small_struct_ret(sid)
                {
                    let src_ptr = val.map(|op| self.lower_op(op)).unwrap_or_else(|| {
                        let padded = align_up(u32::from(desc.byte_size).max(1), 8);
                        let slot = self.stack_slots.len() as u32;
                        self.stack_slots.push(MirStackSlot {
                            size: padded,
                            align: desc.align().max(8),
                        });
                        let p = self.new_vreg(MirType::Ptr);
                        self.emit(MirInst {
                            op: MirOp::StackAddr,
                            ty: MirType::Ptr,
                            aux: 0,
                            dst: p,
                            src0: slot,
                            src1: 0,
                        });
                        p
                    });
                    let layout = &self.types.structs[sid.0 as usize].layout;
                    let pad_ptr = self.materialize_struct_arg_copy(
                        src_ptr,
                        layout.total_size,
                        layout.align,
                    );
                    self.emit(MirInst {
                        op: MirOp::Ret,
                        ty: MirType::Ptr,
                        aux: 0,
                        dst: NO_VREG,
                        src0: pad_ptr,
                        src1: u32::from(desc.encode_u16()),
                    });
                    return;
                }
                let rv = val.map(|op| self.lower_op(op)).unwrap_or(NO_VREG);
                self.emit(MirInst {
                    op: MirOp::Ret,
                    ty: MirType::from_hir(self.hf.ret_ty, self.types),
                    aux: 0,
                    dst: NO_VREG,
                    src0: rv,
                    src1: 0,
                });
            }
            HirStmt::InlineAsm(asm_idx) => {
                let hasm = &self.hf.inline_asms[*asm_idx as usize];
                let num_out = hasm.outputs.len();
                let mut out_tys = Vec::with_capacity(num_out);
                let mut out_rw = Vec::with_capacity(num_out);
                for (constr, _, o_hty) in &hasm.outputs {
                    out_tys.push(MirType::from_hir(*o_hty, self.types));
                    out_rw.push(constr.starts_with('+'));
                }
                let output_via_ptrs = num_out >= 2;

                let mut staged_args = Vec::new();
                let mut multi_out_slots = Vec::new();

                if num_out == 1 && out_rw[0] {
                    // Single `+` read-write output: pass initial value as `staged_args[0]`
                    let init_v = self.load_from_hir_lvalue(&hasm.outputs[0].1, out_tys[0]);
                    staged_args.push(init_v);
                } else if output_via_ptrs {
                    for j in 0..num_out {
                        let oty = out_tys[j];
                        let sz = oty.byte_size().max(4);
                        let slot = self.stack_slots.len() as u32;
                        self.stack_slots.push(MirStackSlot { size: sz, align: sz });
                        let s_ptr = self.new_vreg(MirType::Ptr);
                        self.emit(MirInst {
                            op: MirOp::StackAddr,
                            ty: MirType::Ptr,
                            aux: 0,
                            dst: s_ptr,
                            src0: slot,
                            src1: 0,
                        });
                        if out_rw[j] {
                            let iv = self.load_from_hir_lvalue(&hasm.outputs[j].1, oty);
                            self.emit(MirInst {
                                op: MirOp::Store,
                                ty: oty,
                                aux: 0,
                                dst: NO_VREG,
                                src0: s_ptr,
                                src1: iv,
                            });
                        }
                        multi_out_slots.push((s_ptr, oty));
                        staged_args.push(s_ptr);
                    }
                }

                for (_, in_op) in &hasm.inputs {
                    staged_args.push(self.lower_op(*in_op));
                }

                for (ai, &av) in staged_args.iter().enumerate() {
                    let aty = self.vreg_types[av as usize];
                    self.emit(MirInst {
                        op: MirOp::CallArg,
                        ty: aty,
                        aux: ai as u16,
                        dst: NO_VREG,
                        src0: av,
                        src1: 0,
                    });
                }

                let mir_asm_id = self.inline_asms.len();
                self.inline_asms.push(MirInlineAsm {
                    template: hasm.template.clone(),
                    is_volatile: hasm.is_volatile,
                    num_outputs: num_out as u16,
                    output_via_ptrs,
                    output_is_readwrite: out_rw,
                    output_tys: out_tys.clone(),
                });
                let sym_name = format!("{}{}", crate::cuda_abi::PTX_INLINE_ASM_PREFIX, mir_asm_id);
                let sym_id = self.intern_callee(&sym_name);

                if num_out == 1 {
                    let oty = out_tys[0];
                    let out_v = self.new_vreg(oty);
                    self.emit(MirInst {
                        op: MirOp::Call,
                        ty: oty,
                        aux: staged_args.len() as u16,
                        dst: out_v,
                        src0: sym_id,
                        src1: 0,
                    });
                    self.store_to_hir_lvalue(&hasm.outputs[0].1, out_v, oty);
                } else {
                    self.emit(MirInst {
                        op: MirOp::Call,
                        ty: MirType::Void,
                        aux: staged_args.len() as u16,
                        dst: NO_VREG,
                        src0: sym_id,
                        src1: 0,
                    });
                    for (j, (s_ptr, oty)) in multi_out_slots.into_iter().enumerate() {
                        let out_v = self.new_vreg(oty);
                        self.emit(MirInst {
                            op: MirOp::Load,
                            ty: oty,
                            aux: 0,
                            dst: out_v,
                            src0: s_ptr,
                            src1: 0,
                        });
                        self.store_to_hir_lvalue(&hasm.outputs[j].1, out_v, oty);
                    }
                }
            }
        }
    }

    fn bitfield_def_if_tagged(&self, target: &HirLValue) -> Option<(HirOpId, HirBitfieldDef)> {
        if let HirLValue::Field {
            base,
            struct_id,
            field_idx,
            ..
        } = target
            && (*field_idx & BITFIELD_MEMBER_FLAG) != 0
        {
            let bf_idx = (*field_idx & !BITFIELD_MEMBER_FLAG) as usize;
            return Some((
                *base,
                self.types.structs[struct_id.0 as usize].bitfields[bf_idx].clone(),
            ));
        }
        None
    }

    fn emit_bitfield_extract(
        &mut self,
        container_ptr: u32,
        bf: &HirBitfieldDef,
        dst_mty: MirType,
    ) -> u32 {
        if bf.packed_byte_span > 0 {
            let span = u32::from(bf.packed_byte_span);
            let mut acc = self.new_vreg(MirType::U64);
            self.emit(MirInst::const_int(acc, MirType::U64, 0));
            for k in 0..span.min(8) {
                let bp = self.offset_ptr(container_ptr, k);
                let b8 = self.new_vreg(MirType::U8);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::U8,
                    aux: 0,
                    dst: b8,
                    src0: bp,
                    src1: 0,
                });
                let b64 = self.emit_mir_cast(b8, MirType::U8, MirType::U64, true);
                let placed = if k == 0 {
                    b64
                } else {
                    let shv = self.new_vreg(MirType::U64);
                    self.emit(MirInst::const_int(shv, MirType::U64, i64::from(k * 8)));
                    let sh = self.new_vreg(MirType::U64);
                    self.emit(MirInst {
                        op: MirOp::Shl,
                        ty: MirType::U64,
                        aux: 0,
                        dst: sh,
                        src0: b64,
                        src1: shv,
                    });
                    sh
                };
                let next_acc = self.new_vreg(MirType::U64);
                self.emit(MirInst {
                    op: MirOp::Or,
                    ty: MirType::U64,
                    aux: 0,
                    dst: next_acc,
                    src0: acc,
                    src1: placed,
                });
                acc = next_acc;
            }
            if bf.bit_offset_in_container > 0 {
                let s = self.new_vreg(MirType::U64);
                self.emit(MirInst::const_int(
                    s,
                    MirType::U64,
                    i64::from(bf.bit_offset_in_container),
                ));
                let next = self.new_vreg(MirType::U64);
                self.emit(MirInst {
                    op: MirOp::LShr,
                    ty: MirType::U64,
                    aux: 0,
                    dst: next,
                    src0: acc,
                    src1: s,
                });
                acc = next;
            }
            if span == 9 {
                let bp = self.offset_ptr(container_ptr, 8);
                let b8 = self.new_vreg(MirType::U8);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::U8,
                    aux: 0,
                    dst: b8,
                    src0: bp,
                    src1: 0,
                });
                let b64 = self.emit_mir_cast(b8, MirType::U8, MirType::U64, true);
                let shv = self.new_vreg(MirType::U64);
                self.emit(MirInst::const_int(
                    shv,
                    MirType::U64,
                    64 - i64::from(bf.bit_offset_in_container),
                ));
                let hi = self.new_vreg(MirType::U64);
                self.emit(MirInst {
                    op: MirOp::Shl,
                    ty: MirType::U64,
                    aux: 0,
                    dst: hi,
                    src0: b64,
                    src1: shv,
                });
                let next_acc = self.new_vreg(MirType::U64);
                self.emit(MirInst {
                    op: MirOp::Or,
                    ty: MirType::U64,
                    aux: 0,
                    dst: next_acc,
                    src0: acc,
                    src1: hi,
                });
                acc = next_acc;
            }
            if bf.bit_width < 64 {
                let m = self.new_vreg(MirType::U64);
                self.emit(MirInst::const_int(
                    m,
                    MirType::U64,
                    bitfield_mask_u64(bf.bit_width) as i64,
                ));
                let next = self.new_vreg(MirType::U64);
                self.emit(MirInst {
                    op: MirOp::And,
                    ty: MirType::U64,
                    aux: 0,
                    dst: next,
                    src0: acc,
                    src1: m,
                });
                acc = next;
            }
            if bf.is_signed && !bf.is_bool && bf.bit_width < 64 {
                let amt = 64u32 - u32::from(bf.bit_width);
                let s64 = self.emit_mir_cast(acc, MirType::U64, MirType::I64, false);
                let sv = self.new_vreg(MirType::I64);
                self.emit(MirInst::const_int(sv, MirType::I64, i64::from(amt)));
                let shl = self.new_vreg(MirType::I64);
                self.emit(MirInst {
                    op: MirOp::Shl,
                    ty: MirType::I64,
                    aux: 0,
                    dst: shl,
                    src0: s64,
                    src1: sv,
                });
                let sext = self.new_vreg(MirType::I64);
                self.emit(MirInst {
                    op: MirOp::AShr,
                    ty: MirType::I64,
                    aux: 0,
                    dst: sext,
                    src0: shl,
                    src1: sv,
                });
                return self.emit_mir_cast(sext, MirType::I64, dst_mty, false);
            }
            return self.emit_mir_cast(acc, MirType::U64, dst_mty, !bf.is_signed || bf.is_bool);
        }

        let cmty = MirType::from_hir(bf.container_ty, self.types);
        let raw = self.new_vreg(cmty);
        self.emit(MirInst {
            op: MirOp::Load,
            ty: cmty,
            aux: 0,
            dst: raw,
            src0: container_ptr,
            src1: 0,
        });
        let u64_raw = self.emit_mir_cast(raw, cmty, MirType::U64, true);
        if bf.is_signed && !bf.is_bool {
            let mut cur = self.emit_mir_cast(u64_raw, MirType::U64, MirType::I64, false);
            let shl_amt =
                64u32.saturating_sub(u32::from(bf.bit_offset_in_container) + u32::from(bf.bit_width));
            let shr_amt = 64u32.saturating_sub(u32::from(bf.bit_width));
            if shl_amt > 0 {
                let s = self.new_vreg(MirType::I64);
                self.emit(MirInst::const_int(s, MirType::I64, i64::from(shl_amt)));
                let next = self.new_vreg(MirType::I64);
                self.emit(MirInst {
                    op: MirOp::Shl,
                    ty: MirType::I64,
                    aux: 0,
                    dst: next,
                    src0: cur,
                    src1: s,
                });
                cur = next;
            }
            if shr_amt > 0 {
                let s = self.new_vreg(MirType::I64);
                self.emit(MirInst::const_int(s, MirType::I64, i64::from(shr_amt)));
                let next = self.new_vreg(MirType::I64);
                self.emit(MirInst {
                    op: MirOp::AShr,
                    ty: MirType::I64,
                    aux: 0,
                    dst: next,
                    src0: cur,
                    src1: s,
                });
                cur = next;
            }
            self.emit_mir_cast(cur, MirType::I64, dst_mty, false)
        } else {
            let mut cur = u64_raw;
            if bf.bit_offset_in_container > 0 {
                let s = self.new_vreg(MirType::U64);
                self.emit(MirInst::const_int(
                    s,
                    MirType::U64,
                    i64::from(bf.bit_offset_in_container),
                ));
                let next = self.new_vreg(MirType::U64);
                self.emit(MirInst {
                    op: MirOp::LShr,
                    ty: MirType::U64,
                    aux: 0,
                    dst: next,
                    src0: cur,
                    src1: s,
                });
                cur = next;
            }
            if bf.bit_width < 64 {
                let m = self.new_vreg(MirType::U64);
                self.emit(MirInst::const_int(
                    m,
                    MirType::U64,
                    bitfield_mask_u64(bf.bit_width) as i64,
                ));
                let next = self.new_vreg(MirType::U64);
                self.emit(MirInst {
                    op: MirOp::And,
                    ty: MirType::U64,
                    aux: 0,
                    dst: next,
                    src0: cur,
                    src1: m,
                });
                cur = next;
            }
            self.emit_mir_cast(cur, MirType::U64, dst_mty, true)
        }
    }

    fn emit_bitfield_insert_and_result(
        &mut self,
        container_ptr: u32,
        bf: &HirBitfieldDef,
        val_vreg: u32,
        dst_mty: MirType,
    ) -> u32 {
        let val_mty = self.vreg_types[val_vreg as usize];
        let mask = bitfield_mask_u64(bf.bit_width);
        let bits_u64 = if bf.is_bool {
            let nz = self.emit_is_nonzero(val_vreg);
            self.emit_mir_cast(nz, MirType::I32, MirType::U64, true)
        } else {
            let v64 = self.emit_mir_cast(val_vreg, val_mty, MirType::U64, true);
            if bf.bit_width < 64 {
                let mv = self.new_vreg(MirType::U64);
                self.emit(MirInst::const_int(mv, MirType::U64, mask as i64));
                let masked = self.new_vreg(MirType::U64);
                self.emit(MirInst {
                    op: MirOp::And,
                    ty: MirType::U64,
                    aux: 0,
                    dst: masked,
                    src0: v64,
                    src1: mv,
                });
                masked
            } else {
                v64
            }
        };

        if bf.packed_byte_span > 0 {
            let span = u32::from(bf.packed_byte_span);
            let off = u32::from(bf.bit_offset_in_container);
            let end_bit = off + u32::from(bf.bit_width);
            for k in 0..span {
                let byte_lo = (k * 8).max(off) - (k * 8);
                let byte_hi = ((k + 1) * 8).min(end_bit) - (k * 8);
                let cnt = byte_hi - byte_lo;
                let src_shift = (k * 8).max(off) - off;
                let mut part = bits_u64;
                if src_shift > 0 {
                    let shv = self.new_vreg(MirType::U64);
                    self.emit(MirInst::const_int(shv, MirType::U64, i64::from(src_shift)));
                    let sh = self.new_vreg(MirType::U64);
                    self.emit(MirInst {
                        op: MirOp::LShr,
                        ty: MirType::U64,
                        aux: 0,
                        dst: sh,
                        src0: part,
                        src1: shv,
                    });
                    part = sh;
                }
                let bp = self.offset_ptr(container_ptr, k);
                if cnt == 8 {
                    let b8 = self.emit_mir_cast(part, MirType::U64, MirType::U8, true);
                    self.emit(MirInst {
                        op: MirOp::Store,
                        ty: MirType::U8,
                        aux: 0,
                        dst: NO_VREG,
                        src0: bp,
                        src1: b8,
                    });
                } else {
                    let pmask = ((1u64 << cnt) - 1) & 0xFF;
                    let mv = self.new_vreg(MirType::U64);
                    self.emit(MirInst::const_int(mv, MirType::U64, pmask as i64));
                    let masked_part = self.new_vreg(MirType::U64);
                    self.emit(MirInst {
                        op: MirOp::And,
                        ty: MirType::U64,
                        aux: 0,
                        dst: masked_part,
                        src0: part,
                        src1: mv,
                    });
                    let positioned = if byte_lo == 0 {
                        masked_part
                    } else {
                        let shv = self.new_vreg(MirType::U64);
                        self.emit(MirInst::const_int(shv, MirType::U64, i64::from(byte_lo)));
                        let sh = self.new_vreg(MirType::U64);
                        self.emit(MirInst {
                            op: MirOp::Shl,
                            ty: MirType::U64,
                            aux: 0,
                            dst: sh,
                            src0: masked_part,
                            src1: shv,
                        });
                        sh
                    };
                    let old_b8 = self.new_vreg(MirType::U8);
                    self.emit(MirInst {
                        op: MirOp::Load,
                        ty: MirType::U8,
                        aux: 0,
                        dst: old_b8,
                        src0: bp,
                        src1: 0,
                    });
                    let old_u64 = self.emit_mir_cast(old_b8, MirType::U8, MirType::U64, true);
                    let keep_mask = (!(pmask << byte_lo)) & 0xFF;
                    let kmv = self.new_vreg(MirType::U64);
                    self.emit(MirInst::const_int(kmv, MirType::U64, keep_mask as i64));
                    let kept = self.new_vreg(MirType::U64);
                    self.emit(MirInst {
                        op: MirOp::And,
                        ty: MirType::U64,
                        aux: 0,
                        dst: kept,
                        src0: old_u64,
                        src1: kmv,
                    });
                    let merged = self.new_vreg(MirType::U64);
                    self.emit(MirInst {
                        op: MirOp::Or,
                        ty: MirType::U64,
                        aux: 0,
                        dst: merged,
                        src0: kept,
                        src1: positioned,
                    });
                    let out_b8 = self.emit_mir_cast(merged, MirType::U64, MirType::U8, true);
                    self.emit(MirInst {
                        op: MirOp::Store,
                        ty: MirType::U8,
                        aux: 0,
                        dst: NO_VREG,
                        src0: bp,
                        src1: out_b8,
                    });
                }
            }
        } else {
            let cmty = MirType::from_hir(bf.container_ty, self.types);
            let container_bits = self.types.size_of(bf.container_ty) * 8;
            if bf.bit_offset_in_container == 0 && u32::from(bf.bit_width) == container_bits {
                let to_store = self.emit_mir_cast(bits_u64, MirType::U64, cmty, true);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: cmty,
                    aux: 0,
                    dst: NO_VREG,
                    src0: container_ptr,
                    src1: to_store,
                });
            } else {
                let old_c = self.new_vreg(cmty);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: cmty,
                    aux: 0,
                    dst: old_c,
                    src0: container_ptr,
                    src1: 0,
                });
                let old_u64 = self.emit_mir_cast(old_c, cmty, MirType::U64, true);
                let clear_mask = !(mask << u32::from(bf.bit_offset_in_container));
                let cmv = self.new_vreg(MirType::U64);
                self.emit(MirInst::const_int(cmv, MirType::U64, clear_mask as i64));
                let cleared = self.new_vreg(MirType::U64);
                self.emit(MirInst {
                    op: MirOp::And,
                    ty: MirType::U64,
                    aux: 0,
                    dst: cleared,
                    src0: old_u64,
                    src1: cmv,
                });
                let shifted = if bf.bit_offset_in_container > 0 {
                    let sv = self.new_vreg(MirType::U64);
                    self.emit(MirInst::const_int(
                        sv,
                        MirType::U64,
                        i64::from(bf.bit_offset_in_container),
                    ));
                    let sh = self.new_vreg(MirType::U64);
                    self.emit(MirInst {
                        op: MirOp::Shl,
                        ty: MirType::U64,
                        aux: 0,
                        dst: sh,
                        src0: bits_u64,
                        src1: sv,
                    });
                    sh
                } else {
                    bits_u64
                };
                let merged = self.new_vreg(MirType::U64);
                self.emit(MirInst {
                    op: MirOp::Or,
                    ty: MirType::U64,
                    aux: 0,
                    dst: merged,
                    src0: cleared,
                    src1: shifted,
                });
                let to_store = self.emit_mir_cast(merged, MirType::U64, cmty, true);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: cmty,
                    aux: 0,
                    dst: NO_VREG,
                    src0: container_ptr,
                    src1: to_store,
                });
            }
        }

        if bf.is_signed && !bf.is_bool && bf.bit_width < 64 {
            let amt = 64u32 - u32::from(bf.bit_width);
            let s64 = self.emit_mir_cast(bits_u64, MirType::U64, MirType::I64, false);
            let sv = self.new_vreg(MirType::I64);
            self.emit(MirInst::const_int(sv, MirType::I64, i64::from(amt)));
            let shl = self.new_vreg(MirType::I64);
            self.emit(MirInst {
                op: MirOp::Shl,
                ty: MirType::I64,
                aux: 0,
                dst: shl,
                src0: s64,
                src1: sv,
            });
            let sext = self.new_vreg(MirType::I64);
            self.emit(MirInst {
                op: MirOp::AShr,
                ty: MirType::I64,
                aux: 0,
                dst: sext,
                src0: shl,
                src1: sv,
            });
            self.emit_mir_cast(sext, MirType::I64, dst_mty, false)
        } else {
            self.emit_mir_cast(bits_u64, MirType::U64, dst_mty, !bf.is_signed || bf.is_bool)
        }
    }

    fn emit_assign_lvalue(&mut self, target: &HirLValue, value: HirOpId) -> u32 {
        if let Some((base_op, bf)) = self.bitfield_def_if_tagged(target) {
            let base_ptr = self.lower_op(base_op);
            let cptr = self.offset_ptr(base_ptr, bf.container_byte_off);
            let val = self.lower_op(value);
            let dst_mty = MirType::from_hir(self.hf.ops[value.0 as usize].ty, self.types);
            return self.emit_bitfield_insert_and_result(cptr, &bf, val, dst_mty);
        }
        let val = self.lower_op(value);
        let val_hir_ty = self.hf.ops[value.0 as usize].ty;
        if let HirType::Struct(struct_id) = *self.types.get(val_hir_ty) {
            let dst_ptr = match target {
                HirLValue::Var(sym) => self.sym_addr(*sym),
                HirLValue::GlobalVar(gname) => self.global_addr(gname),
                HirLValue::Deref(ptr_op) => self.lower_op(*ptr_op),
                HirLValue::Index { base, index } => {
                    let elem_ty = self.elem_hir_type(self.hf.ops[base.0 as usize].ty);
                    self.lower_element_ptr(*base, *index, elem_ty)
                }
                HirLValue::Field {
                    base,
                    struct_id: outer_sid,
                    field_idx,
                    ..
                } => {
                    let base_ptr = self.lower_op(*base);
                    let offset = self.types.structs[outer_sid.0 as usize]
                        .layout
                        .field_offsets[*field_idx as usize];
                    self.offset_ptr(base_ptr, offset)
                }
            };
            let layout = &self.types.structs[struct_id.0 as usize].layout;
            self.emit_memcpy_fixed(dst_ptr, val, layout.total_size, layout.align);
            return dst_ptr;
        }

        let val_ty = self.vreg_types[val as usize];
        match self.eval_lvalue_place(target) {
            Ok((vreg, _)) => {
                if vreg != val {
                    self.emit(MirInst {
                        op: MirOp::Copy,
                        ty: val_ty,
                        aux: 0,
                        dst: vreg,
                        src0: val,
                        src1: 0,
                    });
                }
            }
            Err((ptr, _)) => {
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: val_ty,
                    aux: 0,
                    dst: NO_VREG,
                    src0: ptr,
                    src1: val,
                });
            }
        }
        val
    }

    fn elem_hir_type(&self, ptr_ty: TypeId) -> TypeId {
        match *self.types.get(ptr_ty) {
            HirType::Ptr(inner) | HirType::Array { elem: inner, .. } => inner,
            _ => HirTypeTable::I8,
        }
    }

    /// Normalize any scalar/pointer/float/double value `val` to a 32-bit `0` or `1` (`val != 0`).
    fn emit_is_nonzero(&mut self, val: u32) -> u32 {
        let ty = self.vreg_types[val as usize];
        let zero = self.new_vreg(ty);
        if ty == MirType::F32 {
            self.emit(MirInst {
                op: MirOp::ConstF32,
                ty: MirType::F32,
                aux: 0,
                dst: zero,
                src0: 0.0f32.to_bits(),
                src1: 0,
            });
        } else if ty == MirType::F64 {
            self.emit(MirInst::const_f64(zero, 0.0));
        } else {
            self.emit(MirInst::const_int(zero, ty, 0));
        }
        let dst = self.new_vreg(MirType::I32);
        self.emit(MirInst {
            op: MirOp::Cmp,
            ty: MirType::I32,
            aux: MirCond::Ne as u16,
            dst,
            src0: val,
            src1: zero,
        });
        dst
    }

    fn ensure_bool_i32(&mut self, val: u32) -> u32 {
        if self.vreg_types[val as usize] == MirType::I32 {
            val
        } else {
            self.emit_is_nonzero(val)
        }
    }

    /// Chunked struct value copy `[dst_ptr + 0..size] = [src_ptr + 0..size]`.
    fn emit_memcpy_fixed(&mut self, dst_ptr: u32, src_ptr: u32, size: u32, align: u32) {
        let mut off = 0u32;
        if align >= 8 {
            while off + 8 <= size {
                let s_p = self.offset_ptr(src_ptr, off);
                let d_p = self.offset_ptr(dst_ptr, off);
                let tmp = self.new_vreg(MirType::I64);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::I64,
                    aux: 0,
                    dst: tmp,
                    src0: s_p,
                    src1: 0,
                });
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I64,
                    aux: 0,
                    dst: NO_VREG,
                    src0: d_p,
                    src1: tmp,
                });
                off += 8;
            }
        }
        if align >= 4 {
            while off + 4 <= size {
                let s_p = self.offset_ptr(src_ptr, off);
                let d_p = self.offset_ptr(dst_ptr, off);
                let tmp = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::I32,
                    aux: 0,
                    dst: tmp,
                    src0: s_p,
                    src1: 0,
                });
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I32,
                    aux: 0,
                    dst: NO_VREG,
                    src0: d_p,
                    src1: tmp,
                });
                off += 4;
            }
        }
        while off < size {
            let s_p = self.offset_ptr(src_ptr, off);
            let d_p = self.offset_ptr(dst_ptr, off);
            let tmp = self.new_vreg(MirType::I8);
            self.emit(MirInst {
                op: MirOp::Load,
                ty: MirType::I8,
                aux: 0,
                dst: tmp,
                src0: s_p,
                src1: 0,
            });
            self.emit(MirInst {
                op: MirOp::Store,
                ty: MirType::I8,
                aux: 0,
                dst: NO_VREG,
                src0: d_p,
                src1: tmp,
            });
            off += 1;
        }
    }

    /// Allocate a `size`-byte temporary stack slot (rounded up to a multiple of 8 bytes) with
    /// hardware-true alignment `align`, dynamically masking the base pointer in MIR when
    /// `align > 16` on host / `__host__ __device__` functions.
    fn alloc_aligned_stack_addr(&mut self, size: u32, align: u32) -> (u32, u32) {
        let padded = align_up(size.max(1), 8);
        let eff_align = align.max(8);
        if eff_align > 16 && matches!(self.hf.exec_space, ExecSpace::Host | ExecSpace::HostDevice)
        {
            let over_padded = padded
                .checked_add(eff_align - 1)
                .expect("over-aligned temporary stack slot size overflow");
            let slot = self.stack_slots.len() as u32;
            self.stack_slots.push(MirStackSlot {
                size: over_padded,
                align: 16,
            });
            let raw = self.new_vreg(MirType::Ptr);
            self.emit(MirInst {
                op: MirOp::StackAddr,
                ty: MirType::Ptr,
                aux: 0,
                dst: raw,
                src0: slot,
                src1: 0,
            });
            (self.emit_align_ptr_up(raw, eff_align), padded)
        } else {
            let slot = self.stack_slots.len() as u32;
            self.stack_slots.push(MirStackSlot {
                size: padded,
                align: eff_align,
            });
            let ptr = self.new_vreg(MirType::Ptr);
            self.emit(MirInst {
                op: MirOp::StackAddr,
                ty: MirType::Ptr,
                aux: 0,
                dst: ptr,
                src0: slot,
                src1: 0,
            });
            (ptr, padded)
        }
    }

    /// Copy the `size`-byte struct at `*src_ptr` into a fresh caller-owned stack temporary and
    /// return its address. The temporary's slot is rounded up to a whole number of 8-byte words
    /// with the trailing partial word zeroed, so backends can load full 64-bit chunks from it
    /// (zero-padded tail) and may hand its address to the callee as an indirect by-value copy.
    fn materialize_struct_arg_copy(&mut self, src_ptr: u32, size: u32, align: u32) -> u32 {
        let (tmp, padded) = self.alloc_aligned_stack_addr(size, align);
        if size % 8 != 0 {
            let zero = self.new_vreg(MirType::I64);
            self.emit(MirInst::const_int(zero, MirType::I64, 0));
            let tail = self.offset_ptr(tmp, padded - 8);
            self.emit(MirInst {
                op: MirOp::Store,
                ty: MirType::I64,
                aux: 0,
                dst: NO_VREG,
                src0: tail,
                src1: zero,
            });
        }
        self.emit_memcpy_fixed(tmp, src_ptr, size, align);
        tmp
    }

    /// Lower call arguments `hf.call_args[start..end]` and stage them for the following
    /// `Call` / `CallIndirect`.
    /// `sret_first`: argument `0` is the hidden indirect-result buffer pointer of a
    /// `HirOpKind::CallSret` and is staged with the `CallArg` `src1 == 1` marker.
    fn lower_and_stage_call_args(&mut self, start: usize, end: usize, sret_first: bool) {
        // Phase 1: evaluate EVERY argument (including the temporary copies of by-value
        // structs) before staging any of them, so no argument evaluation runs between two
        // `CallArg`s and clobbers already-loaded ABI argument registers.
        let mut staged: Vec<(u32, Option<(u32, u32, Option<SmallStructRetDesc>)>)> =
            Vec::with_capacity(end - start);
        let is_pure_device =
            matches!(self.hf.exec_space, ExecSpace::Device | ExecSpace::GlobalKernel);
        for idx in start..end {
            let arg_op = self.hf.call_args[idx];
            let av = self.lower_op(arg_op);
            if let HirType::Struct(sid) = *self.types.get(self.hf.ops[arg_op.0 as usize].ty) {
                if !is_pure_device && self.types.struct_is_v128_abi_wrapper(sid) {
                    let v = self.new_vreg(MirType::V128);
                    self.emit(MirInst {
                        op: MirOp::Load,
                        ty: MirType::V128,
                        aux: 0,
                        dst: v,
                        src0: av,
                        src1: 0,
                    });
                    staged.push((v, None));
                    continue;
                }
                let layout = &self.types.structs[sid.0 as usize].layout;
                let (size, align) = (layout.total_size, layout.align);
                let small_desc = self.types.classify_small_struct_ret(sid);
                let abi_size = if is_pure_device {
                    size
                } else {
                    small_desc.map_or(size, |d| u32::from(d.byte_size))
                };
                let copy = self.materialize_struct_arg_copy(av, size, align);
                staged.push((copy, Some((abi_size, align, small_desc))));
            } else {
                staged.push((av, None));
            }
        }
        // Phase 2: stage arguments in order. A by-value `struct` is passed by the target
        // ABI (GPRs / HFA / SSE eightbytes / stack words / indirect copy on hosts, `.param .b8[]`
        // in PTX), NOT as a pointer scalar.
        for (arg_i, (av, struct_layout)) in staged.into_iter().enumerate() {
            if let Some((size, align, small_desc)) = struct_layout {
                self.emit(MirInst::call_arg_struct_with_abi(
                    av,
                    arg_i as u16,
                    size,
                    align,
                    small_desc,
                ));
                continue;
            }
            let aty = self.vreg_types[av as usize];
            self.emit(MirInst {
                op: MirOp::CallArg,
                ty: aty,
                aux: arg_i as u16,
                dst: NO_VREG,
                src0: av,
                src1: u32::from(sret_first && arg_i == 0),
            });
        }
    }

    fn offset_ptr(&mut self, base_ptr: u32, byte_offset: u32) -> u32 {
        if byte_offset == 0 {
            return base_ptr;
        }
        let off_v = self.new_vreg(MirType::I64);
        self.emit(MirInst::const_int(off_v, MirType::I64, byte_offset as i64));
        let dst = self.new_vreg(MirType::Ptr);
        self.emit(MirInst {
            op: MirOp::PtrAdd,
            ty: MirType::Ptr,
            aux: 0,
            dst,
            src0: base_ptr,
            src1: off_v,
        });
        dst
    }

    fn lower_element_ptr(&mut self, base_op: HirOpId, idx_op: HirOpId, elem_ty: TypeId) -> u32 {
        let base_ptr = self.lower_op(base_op);
        let idx_raw = self.lower_op(idx_op);
        let idx_ty = self.vreg_types[idx_raw as usize];
        let idx64 = match idx_ty {
            MirType::I32 => {
                let ext = self.new_vreg(MirType::I64);
                self.emit(MirInst {
                    op: MirOp::SExt32To64,
                    ty: MirType::I64,
                    aux: 0,
                    dst: ext,
                    src0: idx_raw,
                    src1: 0,
                });
                ext
            }
            MirType::U32 => {
                let ext = self.new_vreg(MirType::U64);
                self.emit(MirInst {
                    op: MirOp::ZExt32To64,
                    ty: MirType::U64,
                    aux: 0,
                    dst: ext,
                    src0: idx_raw,
                    src1: 0,
                });
                ext
            }
            MirType::I8 | MirType::I16 => self.emit_mir_cast(idx_raw, idx_ty, MirType::I64, false),
            MirType::U8 | MirType::U16 => self.emit_mir_cast(idx_raw, idx_ty, MirType::U64, true),
            _ => idx_raw,
        };
        let stride = self.types.size_of(elem_ty).max(1) as u64;
        let byte_off = if stride == 1 {
            idx64
        } else if stride.is_power_of_two() {
            // Strength-reduce power-of-two array element stride (`4 -> << 2`, `8 -> << 3`) directly!
            let shift = stride.trailing_zeros() as i64;
            let s_v = self.new_vreg(MirType::I64);
            self.emit(MirInst::const_int(s_v, MirType::I64, shift));
            let scaled = self.new_vreg(MirType::I64);
            self.emit(MirInst {
                op: MirOp::Shl,
                ty: MirType::I64,
                aux: 0,
                dst: scaled,
                src0: idx64,
                src1: s_v,
            });
            scaled
        } else {
            let s_v = self.new_vreg(MirType::I64);
            self.emit(MirInst::const_int(s_v, MirType::I64, stride as i64));
            let scaled = self.new_vreg(MirType::I64);
            self.emit(MirInst {
                op: MirOp::Mul,
                ty: MirType::I64,
                aux: 0,
                dst: scaled,
                src0: idx64,
                src1: s_v,
            });
            scaled
        };
        let dst = self.new_vreg(MirType::Ptr);
        self.emit(MirInst {
            op: MirOp::PtrAdd,
            ty: MirType::Ptr,
            aux: 0,
            dst,
            src0: base_ptr,
            src1: byte_off,
        });
        dst
    }

    fn emit_mir_cast(
        &mut self,
        mut src: u32,
        mut src_mty: MirType,
        dst_mty: MirType,
        src_is_unsigned: bool,
    ) -> u32 {
        if src_mty == MirType::V128 && dst_mty == MirType::V128 {
            return src;
        }
        if src_mty == dst_mty
            && !matches!(
                dst_mty,
                MirType::I8 | MirType::U8 | MirType::I16 | MirType::U16
            )
        {
            return src;
        }

        // Step 1: If destination is narrow (`I8`/`U8`/`I16`/`U16`), convert float->int first if needed, then narrow-extend!
        if matches!(
            dst_mty,
            MirType::I8 | MirType::U8 | MirType::I16 | MirType::U16
        ) {
            if src_mty == MirType::F32 {
                let tmp = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::F32ToSI,
                    ty: MirType::I32,
                    aux: 0,
                    dst: tmp,
                    src0: src,
                    src1: 0,
                });
                src = tmp;
            } else if src_mty == MirType::F64 {
                let tmp = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::F64ToSI,
                    ty: MirType::I32,
                    aux: 0,
                    dst: tmp,
                    src0: src,
                    src1: 0,
                });
                src = tmp;
            }
            let nop = match dst_mty {
                MirType::I8 => MirOp::SExt8,
                MirType::U8 => MirOp::ZExt8,
                MirType::I16 => MirOp::SExt16,
                MirType::U16 => MirOp::ZExt16,
                _ => unreachable!(),
            };
            let dst = self.new_vreg(dst_mty);
            self.emit(MirInst {
                op: nop,
                ty: dst_mty,
                aux: 0,
                dst,
                src0: src,
                src1: 0,
            });
            return dst;
        }

        // Step 2: If source is narrow (`I8`/`U8`/`I16`/`U16`), widen to `I32` or `U32` (or direct to 64-bit int)!
        match src_mty {
            MirType::I8 => {
                let target_int = if dst_mty.is_64bit() {
                    dst_mty
                } else {
                    MirType::I32
                };
                let ext = self.new_vreg(target_int);
                self.emit(MirInst {
                    op: MirOp::SExt8,
                    ty: target_int,
                    aux: 0,
                    dst: ext,
                    src0: src,
                    src1: 0,
                });
                if target_int == dst_mty {
                    return ext;
                }
                src = ext;
                src_mty = target_int;
            }
            MirType::U8 => {
                let target_int = if dst_mty.is_64bit() {
                    dst_mty
                } else {
                    MirType::I32
                };
                let ext = self.new_vreg(target_int);
                self.emit(MirInst {
                    op: MirOp::ZExt8,
                    ty: target_int,
                    aux: 0,
                    dst: ext,
                    src0: src,
                    src1: 0,
                });
                if target_int == dst_mty {
                    return ext;
                }
                src = ext;
                src_mty = target_int;
            }
            MirType::I16 => {
                let target_int = if dst_mty.is_64bit() {
                    dst_mty
                } else {
                    MirType::I32
                };
                let ext = self.new_vreg(target_int);
                self.emit(MirInst {
                    op: MirOp::SExt16,
                    ty: target_int,
                    aux: 0,
                    dst: ext,
                    src0: src,
                    src1: 0,
                });
                if target_int == dst_mty {
                    return ext;
                }
                src = ext;
                src_mty = target_int;
            }
            MirType::U16 => {
                let target_int = if dst_mty.is_64bit() {
                    dst_mty
                } else {
                    MirType::I32
                };
                let ext = self.new_vreg(target_int);
                self.emit(MirInst {
                    op: MirOp::ZExt16,
                    ty: target_int,
                    aux: 0,
                    dst: ext,
                    src0: src,
                    src1: 0,
                });
                if target_int == dst_mty {
                    return ext;
                }
                src = ext;
                src_mty = target_int;
            }
            _ => {}
        }

        // Step 3: Full 32/64-bit integer <-> pointer <-> F32 <-> F64 cast matrix.
        // `unsigned int -> float/double`: zero-extend to 64 bits, then a (never-negative) 64-bit
        // signed convert. Only genuinely 64-bit unsigned sources need `UIToF32` / `UIToF64`.
        if src_mty == MirType::U32 && matches!(dst_mty, MirType::F32 | MirType::F64) {
            let wide = self.new_vreg(MirType::I64);
            self.emit(MirInst {
                op: MirOp::ZExt32To64,
                ty: MirType::I64,
                aux: 0,
                dst: wide,
                src0: src,
                src1: 0,
            });
            src = wide;
            src_mty = MirType::I64;
        }
        let cop = match (src_mty, dst_mty) {
            (MirType::F32, MirType::F64) => MirOp::F32ToF64,
            (MirType::F64, MirType::F32) => MirOp::F64ToF32,
            (MirType::I32 | MirType::I64, MirType::F32) => MirOp::SIToF32,
            (MirType::U64 | MirType::Ptr, MirType::F32) => MirOp::UIToF32,
            (MirType::I32 | MirType::I64, MirType::F64) => MirOp::SIToF64,
            (MirType::U64 | MirType::Ptr, MirType::F64) => MirOp::UIToF64,
            (MirType::F32, MirType::I32 | MirType::I64) => MirOp::F32ToSI,
            (MirType::F32, MirType::U32 | MirType::U64 | MirType::Ptr) => MirOp::F32ToUI,
            (MirType::F64, MirType::I32 | MirType::I64) => MirOp::F64ToSI,
            (MirType::F64, MirType::U32 | MirType::U64 | MirType::Ptr) => MirOp::F64ToUI,
            (MirType::I32, MirType::I64 | MirType::U64 | MirType::Ptr) => {
                if src_is_unsigned {
                    MirOp::ZExt32To64
                } else {
                    MirOp::SExt32To64
                }
            }
            (MirType::U32, MirType::I64 | MirType::U64 | MirType::Ptr) => MirOp::ZExt32To64,
            (MirType::I64 | MirType::U64 | MirType::Ptr, MirType::I32 | MirType::U32) => {
                MirOp::Trunc64To32
            }
            _ => MirOp::Copy,
        };
        let dst = self.new_vreg(dst_mty);
        self.emit(MirInst {
            op: cop,
            ty: dst_mty,
            aux: 0,
            dst,
            src0: src,
            src1: 0,
        });
        dst
    }

    fn lower_op(&mut self, op_id: HirOpId) -> u32 {
        let hop = &self.hf.ops[op_id.0 as usize];
        let mty = MirType::from_hir(hop.ty, self.types);
        match &hop.kind {
            HirOpKind::ConstInt(v) => {
                if mty == MirType::Void {
                    return NO_VREG;
                }
                let dst = self.new_vreg(mty);
                self.emit(MirInst::const_int(dst, mty, *v));
                dst
            }
            HirOpKind::ConstFloat(v) => {
                let dst = self.new_vreg(MirType::F32);
                self.emit(MirInst {
                    op: MirOp::ConstF32,
                    ty: MirType::F32,
                    aux: 0,
                    dst,
                    src0: v.to_bits(),
                    src1: 0,
                });
                dst
            }
            HirOpKind::ConstDouble(v) => {
                let dst = self.new_vreg(MirType::F64);
                self.emit(MirInst::const_f64(dst, *v));
                dst
            }
            HirOpKind::X87LongDoubleLit { .. } => unreachable!(
                "x87 `long double` literals are folded by `coerce_op` or rejected by HIR validation"
            ),
            HirOpKind::StringAddr(sidx) => {
                let dst = self.new_vreg(MirType::Ptr);
                self.emit(MirInst {
                    op: MirOp::GlobalAddr,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst,
                    src0: *sidx,
                    src1: 0,
                });
                dst
            }
            HirOpKind::GlobalVar(gname) => {
                let addr = self.global_addr(gname);
                if matches!(
                    self.types.get(hop.ty),
                    HirType::Struct(_) | HirType::Array { .. }
                ) {
                    addr
                } else {
                    let dst = self.new_vreg(mty);
                    self.emit(MirInst {
                        op: MirOp::Load,
                        ty: mty,
                        aux: 0,
                        dst,
                        src0: addr,
                        src1: 0,
                    });
                    dst
                }
            }
            HirOpKind::FuncAddr(fname) => self.global_addr(fname),
            HirOpKind::ConstantVar { idx, is_array } => {
                let addr = self.const_var_addr(*idx);
                if *is_array || matches!(self.types.get(hop.ty), HirType::Struct(_)) {
                    addr
                } else {
                    let dst = self.new_vreg(mty);
                    self.emit(MirInst {
                        op: MirOp::Load,
                        ty: mty,
                        aux: 0,
                        dst,
                        src0: addr,
                        src1: 0,
                    });
                    dst
                }
            }
            HirOpKind::Var(sym) => match self.sym_storage[sym.0 as usize] {
                // Return scalar `vreg` directly without redundant temporary `MirOp::Copy` spam!
                MirSymLoc::Vreg(vreg) => vreg,
                loc @ (MirSymLoc::StackSlot(_)
                | MirSymLoc::OverAlignedStack { .. }
                | MirSymLoc::SharedSlot { .. }) => {
                    let addr = self.sym_addr(*sym);
                    // Aggregates are carried as addresses, and an `extern __shared__ T v[]`
                    // symbol (typed `T*`) denotes the dynamic shared block's address itself.
                    let is_block_addr = matches!(
                        loc,
                        MirSymLoc::SharedSlot {
                            is_block_addr: true,
                            ..
                        }
                    );
                    if is_block_addr
                        || matches!(
                            self.types.get(hop.ty),
                            HirType::Struct(_) | HirType::Array { .. }
                        )
                    {
                        addr
                    } else {
                        let dst = self.new_vreg(mty);
                        self.emit(MirInst {
                            op: MirOp::Load,
                            ty: mty,
                            aux: 0,
                            dst,
                            src0: addr,
                            src1: 0,
                        });
                        dst
                    }
                }
            },
            HirOpKind::FrameAddress | HirOpKind::ReturnAddress => {
                let dst = self.new_vreg(MirType::Ptr);
                self.emit(MirInst {
                    op: MirOp::StackAddr,
                    ty: MirType::Ptr,
                    aux: if matches!(hop.kind, HirOpKind::FrameAddress) {
                        STACK_FRAME_ADDRESS
                    } else {
                        STACK_RETURN_ADDRESS
                    },
                    dst,
                    src0: 0,
                    src1: 0,
                });
                dst
            }
            HirOpKind::GpuBuiltin(b) => {
                let dst = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::GpuReadReg,
                    ty: MirType::I32,
                    aux: *b as u16,
                    dst,
                    src0: 0,
                    src1: 0,
                });
                dst
            }
            HirOpKind::BitIntrinsic { kind, arg } => {
                let src = self.lower_op(*arg);
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::BitIntrinsic,
                    ty: mty,
                    aux: *kind as u16,
                    dst,
                    src0: src,
                    src1: 0,
                });
                dst
            }
            HirOpKind::AtomicLoad { ptr } => {
                let p = self.lower_op(*ptr);
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::AtomicLoad,
                    ty: mty,
                    aux: 0,
                    dst,
                    src0: p,
                    src1: 0,
                });
                dst
            }
            HirOpKind::AtomicStore { ptr, val } => {
                let p = self.lower_op(*ptr);
                let v = self.lower_op(*val);
                let vty = self.vreg_types[v as usize];
                self.emit(MirInst {
                    op: MirOp::AtomicStore,
                    ty: vty,
                    aux: 0,
                    dst: NO_VREG,
                    src0: p,
                    src1: v,
                });
                NO_VREG
            }
            HirOpKind::AtomicFetchAdd { ptr, val } => {
                let p = self.lower_op(*ptr);
                let v = self.lower_op(*val);
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::AtomicFetchAdd,
                    ty: mty,
                    aux: ATOMIC_RMW_ADD,
                    dst,
                    src0: p,
                    src1: v,
                });
                dst
            }
            HirOpKind::AtomicRmw { rmw_op, ptr, val } => {
                let p = self.lower_op(*ptr);
                let v = self.lower_op(*val);
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::AtomicFetchAdd,
                    ty: mty,
                    aux: *rmw_op,
                    dst,
                    src0: p,
                    src1: v,
                });
                dst
            }
            HirOpKind::AtomicXchg { ptr, val } => {
                let p = self.lower_op(*ptr);
                let v = self.lower_op(*val);
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::AtomicFetchAdd,
                    ty: mty,
                    aux: ATOMIC_RMW_XCHG,
                    dst,
                    src0: p,
                    src1: v,
                });
                dst
            }
            HirOpKind::AtomicCas {
                ptr,
                expected,
                desired,
            } => {
                let p = self.lower_op(*ptr);
                let e = self.lower_op(*expected);
                let d = self.lower_op(*desired);
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::Copy,
                    ty: mty,
                    aux: 0,
                    dst,
                    src0: e,
                    src1: 0,
                });
                self.emit(MirInst {
                    op: MirOp::AtomicFetchAdd,
                    ty: mty,
                    aux: ATOMIC_RMW_CAS,
                    dst,
                    src0: p,
                    src1: d,
                });
                dst
            }
            HirOpKind::Fence => {
                self.emit(MirInst {
                    op: MirOp::Fence,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: 0,
                    src1: 0,
                });
                NO_VREG
            }
            HirOpKind::Unary { op, arg } => match op {
                HirUnaryOp::AddrOf => match &self.hf.ops[arg.0 as usize].kind {
                    HirOpKind::Var(sym) => self.sym_addr(*sym),
                    HirOpKind::ConstantVar { idx, .. } => self.const_var_addr(*idx),
                    HirOpKind::GlobalVar(gname) => self.global_addr(gname),
                    HirOpKind::FuncAddr(fname) => self.global_addr(fname),
                    HirOpKind::Index { base, index } => {
                        let elem_ty = self.hf.ops[arg.0 as usize].ty;
                        self.lower_element_ptr(*base, *index, elem_ty)
                    }
                    HirOpKind::Field {
                        base,
                        struct_id,
                        field_idx,
                        ..
                    } => {
                        let base_ptr = self.lower_op(*base);
                        let offset = self.types.structs[struct_id.0 as usize]
                            .layout
                            .field_offsets[*field_idx as usize];
                        self.offset_ptr(base_ptr, offset)
                    }
                    // `&*p` is `p` itself.
                    HirOpKind::Unary {
                        op: HirUnaryOp::Deref,
                        arg: inner,
                    } => self.lower_op(*inner),
                    _ => self.lower_op(*arg),
                },
                HirUnaryOp::Deref => {
                    let ptr = self.lower_op(*arg);
                    if matches!(
                        self.types.get(hop.ty),
                        HirType::Struct(_) | HirType::Array { .. }
                    ) {
                        return ptr;
                    }
                    let dst = self.new_vreg(mty);
                    self.emit(MirInst {
                        op: MirOp::Load,
                        ty: mty,
                        aux: 0,
                        dst,
                        src0: ptr,
                        src1: 0,
                    });
                    dst
                }
                HirUnaryOp::Neg => {
                    let src = self.lower_op(*arg);
                    let dst = self.new_vreg(mty);
                    self.emit(MirInst {
                        op: MirOp::Neg,
                        ty: mty,
                        aux: 0,
                        dst,
                        src0: src,
                        src1: 0,
                    });
                    dst
                }
                HirUnaryOp::BitNot => {
                    let src = self.lower_op(*arg);
                    let dst = self.new_vreg(mty);
                    self.emit(MirInst {
                        op: MirOp::BitNot,
                        ty: mty,
                        aux: 0,
                        dst,
                        src0: src,
                        src1: 0,
                    });
                    dst
                }
                HirUnaryOp::LogNot => {
                    let src = self.lower_op(*arg);
                    let src_ty = self.vreg_types[src as usize];
                    let zero = self.new_vreg(src_ty);
                    if src_ty == MirType::F32 {
                        self.emit(MirInst {
                            op: MirOp::ConstF32,
                            ty: MirType::F32,
                            aux: 0,
                            dst: zero,
                            src0: 0.0f32.to_bits(),
                            src1: 0,
                        });
                    } else if src_ty == MirType::F64 {
                        self.emit(MirInst::const_f64(zero, 0.0));
                    } else {
                        self.emit(MirInst::const_int(zero, src_ty, 0));
                    }
                    let dst = self.new_vreg(MirType::I32);
                    self.emit(MirInst {
                        op: MirOp::Cmp,
                        ty: MirType::I32,
                        aux: MirCond::Eq as u16,
                        dst,
                        src0: src,
                        src1: zero,
                    });
                    dst
                }
            },
            HirOpKind::Cast { arg, target_ty } => {
                let src = self.lower_op(*arg);
                if *target_ty == HirTypeTable::VOID || src == NO_VREG {
                    return NO_VREG;
                }
                let src_hir_ty = self.hf.ops[arg.0 as usize].ty;
                let src_mty = self.vreg_types[src as usize];
                // C99 6.3.1.2: converting ANY scalar/pointer/float to `_Bool` yields `(x != 0) ? 1 : 0`!
                if *target_ty == HirTypeTable::BOOL {
                    let nz = self.emit_is_nonzero(src);
                    return self.emit_mir_cast(nz, MirType::I32, MirType::U8, true);
                }
                let dst_mty = MirType::from_hir(*target_ty, self.types);
                let src_is_u = self.types.is_unsigned(src_hir_ty);
                self.emit_mir_cast(src, src_mty, dst_mty, src_is_u)
            }
            HirOpKind::Ternary {
                cond,
                then_op,
                else_op,
            } => {
                let raw_c = self.lower_op(*cond);
                let cond_v = self.ensure_bool_i32(raw_c);
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let join_bb = self.new_block();
                let res = if mty == MirType::Void {
                    NO_VREG
                } else {
                    self.new_vreg(mty)
                };

                self.emit(MirInst {
                    op: MirOp::BrCond,
                    ty: MirType::Void,
                    aux: else_bb as u16,
                    dst: NO_VREG,
                    src0: cond_v,
                    src1: then_bb as u32,
                });

                self.cur_bb = then_bb;
                let tv = self.lower_op(*then_op);
                if res != NO_VREG {
                    self.emit(MirInst {
                        op: MirOp::Copy,
                        ty: mty,
                        aux: 0,
                        dst: res,
                        src0: tv,
                        src1: 0,
                    });
                }
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: join_bb as u32,
                    src1: 0,
                });

                self.cur_bb = else_bb;
                let ev = self.lower_op(*else_op);
                if res != NO_VREG {
                    self.emit(MirInst {
                        op: MirOp::Copy,
                        ty: mty,
                        aux: 0,
                        dst: res,
                        src0: ev,
                        src1: 0,
                    });
                }
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: join_bb as u32,
                    src1: 0,
                });

                self.cur_bb = join_bb;
                res
            }
            HirOpKind::Assign { target, value } => self.emit_assign_lvalue(target, *value),
            HirOpKind::CompoundAssign {
                op,
                target,
                rhs,
                ptr_stride,
            } => {
                let bf_place = self.bitfield_def_if_tagged(target).map(|(base_op, bf)| {
                    let base_ptr = self.lower_op(base_op);
                    let cptr = self.offset_ptr(base_ptr, bf.container_byte_off);
                    (cptr, bf)
                });
                let place = if bf_place.is_none() {
                    Some(self.eval_lvalue_place(target))
                } else {
                    None
                };
                let rhs_v = self.lower_op(*rhs);
                let rhs_hir_ty = self.hf.ops[rhs.0 as usize].ty;
                let old_val = if let Some((cptr, ref bf)) = bf_place {
                    self.emit_bitfield_extract(cptr, bf, mty)
                } else {
                    match place.unwrap() {
                        Ok((vreg, _)) => vreg,
                        Err((ptr, _)) => {
                            let tmp = self.new_vreg(mty);
                            self.emit(MirInst {
                                op: MirOp::Load,
                                ty: mty,
                                aux: 0,
                                dst: tmp,
                                src0: ptr,
                                src1: 0,
                            });
                            tmp
                        }
                    }
                };

                let new_val = if let Some(stride) = *ptr_stride {
                    let scaled = if stride == 1 {
                        rhs_v
                    } else {
                        let sv = self.new_vreg(MirType::I64);
                        self.emit(MirInst::const_int(sv, MirType::I64, stride as i64));
                        let prod = self.new_vreg(MirType::I64);
                        self.emit(MirInst {
                            op: MirOp::Mul,
                            ty: MirType::I64,
                            aux: 0,
                            dst: prod,
                            src0: rhs_v,
                            src1: sv,
                        });
                        prod
                    };
                    let delta = if *op == HirBinOp::Sub {
                        let neg = self.new_vreg(MirType::I64);
                        self.emit(MirInst {
                            op: MirOp::Neg,
                            ty: MirType::I64,
                            aux: 0,
                            dst: neg,
                            src0: scaled,
                            src1: 0,
                        });
                        neg
                    } else {
                        scaled
                    };
                    let dst = self.new_vreg(MirType::Ptr);
                    self.emit(MirInst {
                        op: MirOp::PtrAdd,
                        ty: MirType::Ptr,
                        aux: 0,
                        dst,
                        src0: old_val,
                        src1: delta,
                    });
                    dst
                } else {
                    let common_hir = if matches!(op, HirBinOp::Shl | HirBinOp::Shr) {
                        crate::c99_ext::promote_c99_integer(hop.ty)
                    } else {
                        crate::c99_ext::usual_arithmetic_type(hop.ty, rhs_hir_ty)
                    };
                    let common_mty = MirType::from_hir(common_hir, self.types);
                    let lhs_c = self.emit_mir_cast(
                        old_val,
                        mty,
                        common_mty,
                        self.types.is_unsigned(hop.ty),
                    );
                    let rhs_c = self.emit_mir_cast(
                        rhs_v,
                        self.vreg_types[rhs_v as usize],
                        common_mty,
                        self.types.is_unsigned(rhs_hir_ty),
                    );
                    let is_u = self.types.is_unsigned(common_hir);
                    let mop = match (op, is_u) {
                        (HirBinOp::Add, _) => MirOp::Add,
                        (HirBinOp::Sub, _) => MirOp::Sub,
                        (HirBinOp::Mul, _) => MirOp::Mul,
                        (HirBinOp::Div, false) => MirOp::SDiv,
                        (HirBinOp::Div, true) => MirOp::UDiv,
                        (HirBinOp::Rem, false) => MirOp::SRem,
                        (HirBinOp::Rem, true) => MirOp::URem,
                        (HirBinOp::BitAnd, _) => MirOp::And,
                        (HirBinOp::BitOr, _) => MirOp::Or,
                        (HirBinOp::BitXor, _) => MirOp::Xor,
                        (HirBinOp::Shl, _) => MirOp::Shl,
                        (HirBinOp::Shr, false) => MirOp::AShr,
                        (HirBinOp::Shr, true) => MirOp::LShr,
                        _ => unreachable!(),
                    };
                    let res_c = self.new_vreg(common_mty);
                    self.emit(MirInst {
                        op: mop,
                        ty: common_mty,
                        aux: 0,
                        dst: res_c,
                        src0: lhs_c,
                        src1: rhs_c,
                    });
                    if hop.ty == HirTypeTable::BOOL {
                        let nz = self.emit_is_nonzero(res_c);
                        self.emit_mir_cast(nz, MirType::I32, MirType::U8, true)
                    } else {
                        self.emit_mir_cast(res_c, common_mty, mty, is_u)
                    }
                };

                if let Some((cptr, bf)) = bf_place {
                    return self.emit_bitfield_insert_and_result(cptr, &bf, new_val, mty);
                }

                match place.unwrap() {
                    Ok((vreg, _)) => {
                        self.emit(MirInst {
                            op: MirOp::Copy,
                            ty: mty,
                            aux: 0,
                            dst: vreg,
                            src0: new_val,
                            src1: 0,
                        });
                    }
                    Err((ptr, _)) => {
                        self.emit(MirInst {
                            op: MirOp::Store,
                            ty: mty,
                            aux: 0,
                            dst: NO_VREG,
                            src0: ptr,
                            src1: new_val,
                        });
                    }
                }
                new_val
            }
            HirOpKind::IncDec {
                target,
                is_inc,
                is_post,
                ptr_stride,
            } => {
                let bf_place = self.bitfield_def_if_tagged(target).map(|(base_op, bf)| {
                    let base_ptr = self.lower_op(base_op);
                    let cptr = self.offset_ptr(base_ptr, bf.container_byte_off);
                    (cptr, bf)
                });
                let place = if bf_place.is_none() {
                    Some(self.eval_lvalue_place(target))
                } else {
                    None
                };
                let old_val = if let Some((cptr, ref bf)) = bf_place {
                    self.emit_bitfield_extract(cptr, bf, mty)
                } else {
                    match place.unwrap() {
                        Ok((vreg, _)) => {
                            if *is_post {
                                let snap = self.new_vreg(mty);
                                self.emit(MirInst {
                                    op: MirOp::Copy,
                                    ty: mty,
                                    aux: 0,
                                    dst: snap,
                                    src0: vreg,
                                    src1: 0,
                                });
                                snap
                            } else {
                                vreg
                            }
                        }
                        Err((ptr, _)) => {
                            let tmp = self.new_vreg(mty);
                            self.emit(MirInst {
                                op: MirOp::Load,
                                ty: mty,
                                aux: 0,
                                dst: tmp,
                                src0: ptr,
                                src1: 0,
                            });
                            tmp
                        }
                    }
                };

                let new_val = if let Some(stride) = *ptr_stride {
                    let delta = if *is_inc {
                        stride as i64
                    } else {
                        -(stride as i64)
                    };
                    let dv = self.new_vreg(MirType::I64);
                    self.emit(MirInst::const_int(dv, MirType::I64, delta));
                    let dst = self.new_vreg(MirType::Ptr);
                    self.emit(MirInst {
                        op: MirOp::PtrAdd,
                        ty: MirType::Ptr,
                        aux: 0,
                        dst,
                        src0: old_val,
                        src1: dv,
                    });
                    dst
                } else if mty == MirType::F32 {
                    let one = self.new_vreg(MirType::F32);
                    self.emit(MirInst {
                        op: MirOp::ConstF32,
                        ty: MirType::F32,
                        aux: 0,
                        dst: one,
                        src0: 1.0f32.to_bits(),
                        src1: 0,
                    });
                    let dst = self.new_vreg(MirType::F32);
                    self.emit(MirInst {
                        op: if *is_inc { MirOp::Add } else { MirOp::Sub },
                        ty: MirType::F32,
                        aux: 0,
                        dst,
                        src0: old_val,
                        src1: one,
                    });
                    dst
                } else if mty == MirType::F64 {
                    let one = self.new_vreg(MirType::F64);
                    self.emit(MirInst::const_f64(one, 1.0));
                    let dst = self.new_vreg(MirType::F64);
                    self.emit(MirInst {
                        op: if *is_inc { MirOp::Add } else { MirOp::Sub },
                        ty: MirType::F64,
                        aux: 0,
                        dst,
                        src0: old_val,
                        src1: one,
                    });
                    dst
                } else {
                    let arith_ty = if mty.is_64bit() { mty } else { MirType::I32 };
                    let w_old = self.emit_mir_cast(
                        old_val,
                        mty,
                        arith_ty,
                        self.types.is_unsigned(hop.ty),
                    );
                    let one = self.new_vreg(arith_ty);
                    self.emit(MirInst::const_int(one, arith_ty, 1));
                    let sum = self.new_vreg(arith_ty);
                    self.emit(MirInst {
                        op: if *is_inc { MirOp::Add } else { MirOp::Sub },
                        ty: arith_ty,
                        aux: 0,
                        dst: sum,
                        src0: w_old,
                        src1: one,
                    });
                    if hop.ty == HirTypeTable::BOOL {
                        let nz = self.emit_is_nonzero(sum);
                        self.emit_mir_cast(nz, MirType::I32, MirType::U8, true)
                    } else {
                        self.emit_mir_cast(sum, arith_ty, mty, self.types.is_unsigned(hop.ty))
                    }
                };

                if let Some((cptr, bf)) = bf_place {
                    let stored = self.emit_bitfield_insert_and_result(cptr, &bf, new_val, mty);
                    return if *is_post { old_val } else { stored };
                }

                match place.unwrap() {
                    Ok((vreg, _)) => {
                        self.emit(MirInst {
                            op: MirOp::Copy,
                            ty: mty,
                            aux: 0,
                            dst: vreg,
                            src0: new_val,
                            src1: 0,
                        });
                    }
                    Err((ptr, _)) => {
                        self.emit(MirInst {
                            op: MirOp::Store,
                            ty: mty,
                            aux: 0,
                            dst: NO_VREG,
                            src0: ptr,
                            src1: new_val,
                        });
                    }
                }
                if *is_post { old_val } else { new_val }
            }
            HirOpKind::Comma { lhs, rhs } => {
                let _ = self.lower_op(*lhs);
                self.lower_op(*rhs)
            }
            HirOpKind::Binary { op, lhs, rhs } => {
                // True short-circuiting C `&&` and `||` via dedicated RHS & Join basic blocks!
                if matches!(op, HirBinOp::LogAnd | HirBinOp::LogOr) {
                    let res = self.new_vreg(MirType::I32);
                    let short_val = if *op == HirBinOp::LogAnd { 0 } else { 1 };
                    self.emit(MirInst::const_int(res, MirType::I32, short_val));

                    let l_raw = self.lower_op(*lhs);
                    let l_bool = self.emit_is_nonzero(l_raw);
                    let rhs_bb = self.new_block();
                    let join_bb = self.new_block();
                    let (true_bb, false_bb) = if *op == HirBinOp::LogAnd {
                        (rhs_bb, join_bb)
                    } else {
                        (join_bb, rhs_bb)
                    };
                    self.emit(MirInst {
                        op: MirOp::BrCond,
                        ty: MirType::Void,
                        aux: false_bb as u16,
                        dst: NO_VREG,
                        src0: l_bool,
                        src1: true_bb as u32,
                    });

                    self.cur_bb = rhs_bb;
                    let r_raw = self.lower_op(*rhs);
                    let r_bool = self.emit_is_nonzero(r_raw);
                    self.emit(MirInst {
                        op: MirOp::Copy,
                        ty: MirType::I32,
                        aux: 0,
                        dst: res,
                        src0: r_bool,
                        src1: 0,
                    });
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: join_bb as u32,
                        src1: 0,
                    });

                    self.cur_bb = join_bb;
                    return res;
                }

                let l = self.lower_op(*lhs);
                let r = self.lower_op(*rhs);
                let operand_hir_ty = self.hf.ops[lhs.0 as usize].ty;
                let rhs_hir_ty = self.hf.ops[rhs.0 as usize].ty;
                let is_unsigned =
                    self.types.is_unsigned(operand_hir_ty) || self.types.is_unsigned(rhs_hir_ty);

                if let Some(cond) = match (op, is_unsigned) {
                    (HirBinOp::Eq, _) => Some(MirCond::Eq),
                    (HirBinOp::Ne, _) => Some(MirCond::Ne),
                    (HirBinOp::Lt, false) => Some(MirCond::SLt),
                    (HirBinOp::Le, false) => Some(MirCond::SLe),
                    (HirBinOp::Gt, false) => Some(MirCond::SGt),
                    (HirBinOp::Ge, false) => Some(MirCond::SGe),
                    (HirBinOp::Lt, true) => Some(MirCond::ULt),
                    (HirBinOp::Le, true) => Some(MirCond::ULe),
                    (HirBinOp::Gt, true) => Some(MirCond::UGt),
                    (HirBinOp::Ge, true) => Some(MirCond::UGe),
                    _ => None,
                } {
                    let dst = self.new_vreg(MirType::I32);
                    self.emit(MirInst {
                        op: MirOp::Cmp,
                        ty: MirType::I32,
                        aux: cond as u16,
                        dst,
                        src0: l,
                        src1: r,
                    });
                    return dst;
                }

                let mop = match (op, is_unsigned) {
                    (HirBinOp::Add, _) => MirOp::Add,
                    (HirBinOp::Sub, _) => MirOp::Sub,
                    (HirBinOp::Mul, _) => MirOp::Mul,
                    (HirBinOp::Div, false) => MirOp::SDiv,
                    (HirBinOp::Div, true) => MirOp::UDiv,
                    (HirBinOp::Rem, false) => MirOp::SRem,
                    (HirBinOp::Rem, true) => MirOp::URem,
                    (HirBinOp::BitAnd, _) => MirOp::And,
                    (HirBinOp::BitOr, _) => MirOp::Or,
                    (HirBinOp::BitXor, _) => MirOp::Xor,
                    (HirBinOp::Shl, _) => MirOp::Shl,
                    (HirBinOp::Shr, false) => MirOp::AShr,
                    (HirBinOp::Shr, true) => MirOp::LShr,
                    _ => unreachable!(),
                };
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: mop,
                    ty: mty,
                    aux: 0,
                    dst,
                    src0: l,
                    src1: r,
                });
                dst
            }
            HirOpKind::Index { base, index } => {
                let ptr = self.lower_element_ptr(*base, *index, hop.ty);
                if matches!(
                    self.types.get(hop.ty),
                    HirType::Struct(_) | HirType::Array { .. }
                ) {
                    return ptr;
                }
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: mty,
                    aux: 0,
                    dst,
                    src0: ptr,
                    src1: 0,
                });
                dst
            }
            HirOpKind::Field {
                base,
                struct_id,
                field_idx,
                ..
            } => {
                let base_ptr = self.lower_op(*base);
                if (*field_idx & BITFIELD_MEMBER_FLAG) != 0 {
                    let bf_idx = (*field_idx & !BITFIELD_MEMBER_FLAG) as usize;
                    let bf = self.types.structs[struct_id.0 as usize].bitfields[bf_idx].clone();
                    let cptr = self.offset_ptr(base_ptr, bf.container_byte_off);
                    return self.emit_bitfield_extract(cptr, &bf, mty);
                }
                let offset =
                    self.types.structs[struct_id.0 as usize].layout.field_offsets[*field_idx as usize];
                let ptr = self.offset_ptr(base_ptr, offset);
                if matches!(
                    self.types.get(hop.ty),
                    HirType::Struct(_) | HirType::Array { .. }
                ) {
                    return ptr;
                }
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: mty,
                    aux: 0,
                    dst,
                    src0: ptr,
                    src1: 0,
                });
                dst
            }
            HirOpKind::Call {
                callee,
                args_start,
                args_len,
            }
            | HirOpKind::CallSret {
                callee,
                args_start,
                args_len,
            } => {
                let is_sret_call = matches!(hop.kind, HirOpKind::CallSret { .. });
                let s = *args_start as usize;
                let e = s + *args_len as usize;
                if !is_sret_call {
                    match callee.as_str() {
                        "__gpucc_va_copy" => {
                            let dst_ptr = self.lower_op(self.hf.call_args[s]);
                            let src_ptr = self.lower_op(self.hf.call_args[s + 1]);
                            let sz = match self.hf.ops[self.hf.call_args[s + 2].0 as usize].kind {
                                HirOpKind::ConstInt(n) => n as u32,
                                _ => 32,
                            };
                            self.emit_memcpy_fixed(dst_ptr, src_ptr, sz, 8);
                            return NO_VREG;
                        }
                        "__gpucc_va_arg_aarch64" => {
                            let ap_ptr = self.lower_op(self.hf.call_args[s]);
                            return self.emit_va_arg_aarch64(ap_ptr, hop.ty, mty);
                        }
                        "__gpucc_va_arg_x86_64" => {
                            let ap_ptr = self.lower_op(self.hf.call_args[s]);
                            return self.emit_va_arg_x86_64(ap_ptr, hop.ty, mty);
                        }
                        _ => {}
                    }
                }
                self.lower_and_stage_call_args(s, e, is_sret_call);
                let sym_id = self.intern_callee(callee);
                let is_pure_device =
                    matches!(self.hf.exec_space, ExecSpace::Device | ExecSpace::GlobalKernel);
                if !is_pure_device
                    && !is_sret_call
                    && let HirType::Struct(sid) = *self.types.get(hop.ty)
                    && self.types.struct_is_v128_abi_wrapper(sid)
                {
                    let v_dst = self.new_vreg(MirType::V128);
                    self.emit(MirInst {
                        op: MirOp::Call,
                        ty: MirType::V128,
                        aux: *args_len,
                        dst: v_dst,
                        src0: sym_id,
                        src1: 0,
                    });
                    let slot = self.stack_slots.len() as u32;
                    self.stack_slots.push(MirStackSlot {
                        size: 16,
                        align: 16,
                    });
                    let ptr_dst = self.new_vreg(MirType::Ptr);
                    self.emit(MirInst {
                        op: MirOp::StackAddr,
                        ty: MirType::Ptr,
                        aux: 0,
                        dst: ptr_dst,
                        src0: slot,
                        src1: 0,
                    });
                    self.emit(MirInst {
                        op: MirOp::Store,
                        ty: MirType::V128,
                        aux: 0,
                        dst: NO_VREG,
                        src0: ptr_dst,
                        src1: v_dst,
                    });
                    return ptr_dst;
                }
                let mut ret_pack_src1 = 0u32;
                if !is_sret_call
                    && let HirType::Struct(sid) = *self.types.get(hop.ty)
                    && let Some(desc) = self.types.classify_small_struct_ret(sid)
                {
                    let padded = align_up(u32::from(desc.byte_size).max(1), 8);
                    let slot = self.stack_slots.len() as u32;
                    assert!(
                        slot <= u32::from(u16::MAX),
                        "struct-return stack slot index exceeds u16 limit"
                    );
                    self.stack_slots.push(MirStackSlot {
                        size: padded,
                        align: desc.align().max(8),
                    });
                    ret_pack_src1 = (slot << 16) | u32::from(desc.encode_u16());
                }
                let dst = if mty == MirType::Void {
                    NO_VREG
                } else {
                    self.new_vreg(mty)
                };
                self.emit(MirInst {
                    op: MirOp::Call,
                    ty: mty,
                    aux: *args_len,
                    dst,
                    src0: sym_id,
                    src1: ret_pack_src1,
                });
                dst
            }
            HirOpKind::CallIndirect {
                callee,
                args_start,
                args_len,
            }
            | HirOpKind::CallIndirectSret {
                callee,
                args_start,
                args_len,
            } => {
                let is_sret_call = matches!(hop.kind, HirOpKind::CallIndirectSret { .. });
                let fn_ptr = self.lower_op(*callee);
                let s = *args_start as usize;
                let e = s + *args_len as usize;
                self.lower_and_stage_call_args(s, e, is_sret_call);
                let is_pure_device =
                    matches!(self.hf.exec_space, ExecSpace::Device | ExecSpace::GlobalKernel);
                if !is_pure_device
                    && !is_sret_call
                    && let HirType::Struct(sid) = *self.types.get(hop.ty)
                    && self.types.struct_is_v128_abi_wrapper(sid)
                {
                    let v_dst = self.new_vreg(MirType::V128);
                    self.emit(MirInst {
                        op: MirOp::CallIndirect,
                        ty: MirType::V128,
                        aux: *args_len,
                        dst: v_dst,
                        src0: fn_ptr,
                        src1: 0,
                    });
                    let slot = self.stack_slots.len() as u32;
                    self.stack_slots.push(MirStackSlot {
                        size: 16,
                        align: 16,
                    });
                    let ptr_dst = self.new_vreg(MirType::Ptr);
                    self.emit(MirInst {
                        op: MirOp::StackAddr,
                        ty: MirType::Ptr,
                        aux: 0,
                        dst: ptr_dst,
                        src0: slot,
                        src1: 0,
                    });
                    self.emit(MirInst {
                        op: MirOp::Store,
                        ty: MirType::V128,
                        aux: 0,
                        dst: NO_VREG,
                        src0: ptr_dst,
                        src1: v_dst,
                    });
                    return ptr_dst;
                }
                let mut ret_pack_src1 = 0u32;
                if !is_sret_call
                    && let HirType::Struct(sid) = *self.types.get(hop.ty)
                    && let Some(desc) = self.types.classify_small_struct_ret(sid)
                {
                    let padded = align_up(u32::from(desc.byte_size).max(1), 8);
                    let slot = self.stack_slots.len() as u32;
                    assert!(
                        slot <= u32::from(u16::MAX),
                        "struct-return stack slot index exceeds u16 limit"
                    );
                    self.stack_slots.push(MirStackSlot {
                        size: padded,
                        align: desc.align().max(8),
                    });
                    ret_pack_src1 = (slot << 16) | u32::from(desc.encode_u16());
                }
                let dst = if mty == MirType::Void {
                    NO_VREG
                } else {
                    self.new_vreg(mty)
                };
                self.emit(MirInst {
                    op: MirOp::CallIndirect,
                    ty: mty,
                    aux: *args_len,
                    dst,
                    src0: fn_ptr,
                    src1: ret_pack_src1,
                });
                dst
            }
            HirOpKind::Simd(sop) => match sop {
                HirSimdOp::Zero => {
                    let dst = self.new_vreg(MirType::V128);
                    self.emit(MirInst {
                        op: MirOp::SimdZero,
                        ty: MirType::V128,
                        aux: 0,
                        dst,
                        src0: 0,
                        src1: 0,
                    });
                    dst
                }
                HirSimdOp::Splat { scalar, kind } => {
                    let sc = self.lower_op(*scalar);
                    let dst = self.new_vreg(MirType::V128);
                    self.emit(MirInst {
                        op: MirOp::SimdSplat,
                        ty: MirType::V128,
                        aux: *kind as u16,
                        dst,
                        src0: sc,
                        src1: 0,
                    });
                    dst
                }
                HirSimdOp::ExtractLane { vec, lane, kind } => {
                    let v = self.lower_op(*vec);
                    let dst = self.new_vreg(mty);
                    self.emit(MirInst {
                        op: MirOp::SimdExtractLane,
                        ty: mty,
                        aux: pack_simd_lane_idx(*lane, *kind),
                        dst,
                        src0: v,
                        src1: 0,
                    });
                    dst
                }
                HirSimdOp::ExtractLaneDyn {
                    vec,
                    index,
                    elem_ty,
                } => {
                    let v = self.lower_op(*vec);
                    let slot = self.stack_slots.len() as u32;
                    self.stack_slots.push(MirStackSlot { size: 16, align: 16 });
                    let base_ptr = self.new_vreg(MirType::Ptr);
                    self.emit(MirInst {
                        op: MirOp::StackAddr,
                        ty: MirType::Ptr,
                        aux: 0,
                        dst: base_ptr,
                        src0: slot,
                        src1: 0,
                    });
                    self.emit(MirInst {
                        op: MirOp::Store,
                        ty: MirType::V128,
                        aux: 0,
                        dst: NO_VREG,
                        src0: base_ptr,
                        src1: v,
                    });
                    let idx_raw = self.lower_op(*index);
                    let idx_ty = self.vreg_types[idx_raw as usize];
                    let idx64 = match idx_ty {
                        MirType::I32 => {
                            let ext = self.new_vreg(MirType::I64);
                            self.emit(MirInst {
                                op: MirOp::SExt32To64,
                                ty: MirType::I64,
                                aux: 0,
                                dst: ext,
                                src0: idx_raw,
                                src1: 0,
                            });
                            ext
                        }
                        MirType::U32 => {
                            let ext = self.new_vreg(MirType::U64);
                            self.emit(MirInst {
                                op: MirOp::ZExt32To64,
                                ty: MirType::U64,
                                aux: 0,
                                dst: ext,
                                src0: idx_raw,
                                src1: 0,
                            });
                            ext
                        }
                        MirType::I8 | MirType::I16 => {
                            self.emit_mir_cast(idx_raw, idx_ty, MirType::I64, false)
                        }
                        MirType::U8 | MirType::U16 => {
                            self.emit_mir_cast(idx_raw, idx_ty, MirType::U64, true)
                        }
                        _ => idx_raw,
                    };
                    let stride = self.types.size_of(*elem_ty).max(1) as u64;
                    let byte_off = if stride == 1 {
                        idx64
                    } else {
                        let sh = stride.trailing_zeros() as i64;
                        let sv = self.new_vreg(MirType::I64);
                        self.emit(MirInst::const_int(sv, MirType::I64, sh));
                        let scaled = self.new_vreg(MirType::I64);
                        self.emit(MirInst {
                            op: MirOp::Shl,
                            ty: MirType::I64,
                            aux: 0,
                            dst: scaled,
                            src0: idx64,
                            src1: sv,
                        });
                        scaled
                    };
                    let elem_ptr = self.new_vreg(MirType::Ptr);
                    self.emit(MirInst {
                        op: MirOp::PtrAdd,
                        ty: MirType::Ptr,
                        aux: 0,
                        dst: elem_ptr,
                        src0: base_ptr,
                        src1: byte_off,
                    });
                    let dst = self.new_vreg(mty);
                    self.emit(MirInst {
                        op: MirOp::Load,
                        ty: mty,
                        aux: 0,
                        dst,
                        src0: elem_ptr,
                        src1: 0,
                    });
                    dst
                }
                HirSimdOp::InsertLane {
                    vec,
                    scalar,
                    lane,
                    kind,
                } => {
                    let v = self.lower_op(*vec);
                    let sc = self.lower_op(*scalar);
                    let dst = self.new_vreg(MirType::V128);
                    self.emit(MirInst {
                        op: MirOp::SimdInsertLane,
                        ty: MirType::V128,
                        aux: pack_simd_lane_idx(*lane, *kind),
                        dst,
                        src0: v,
                        src1: sc,
                    });
                    dst
                }
                HirSimdOp::Unary { op, arg, kind } => {
                    let a = self.lower_op(*arg);
                    let dst = self.new_vreg(mty);
                    self.emit(MirInst {
                        op: MirOp::SimdUnary,
                        ty: mty,
                        aux: pack_simd_op(*op as u8, *kind),
                        dst,
                        src0: a,
                        src1: 0,
                    });
                    dst
                }
                HirSimdOp::Binary { op, lhs, rhs, kind } => {
                    let l = self.lower_op(*lhs);
                    let r = self.lower_op(*rhs);
                    let dst = self.new_vreg(MirType::V128);
                    self.emit(MirInst {
                        op: MirOp::SimdBinary,
                        ty: MirType::V128,
                        aux: pack_simd_op(*op as u8, *kind),
                        dst,
                        src0: l,
                        src1: r,
                    });
                    dst
                }
                HirSimdOp::Shuffle32 { lhs, rhs, lanes } => {
                    let l = self.lower_op(*lhs);
                    let r = self.lower_op(*rhs);
                    let dst = self.new_vreg(MirType::V128);
                    self.emit(MirInst {
                        op: MirOp::SimdShuffle32,
                        ty: MirType::V128,
                        aux: pack_shuffle32(*lanes),
                        dst,
                        src0: l,
                        src1: r,
                    });
                    dst
                }
                HirSimdOp::ExtBytes {
                    lhs,
                    rhs,
                    byte_offset,
                } => {
                    let l = self.lower_op(*lhs);
                    let r = self.lower_op(*rhs);
                    let dst = self.new_vreg(MirType::V128);
                    self.emit(MirInst {
                        op: MirOp::SimdExtBytes,
                        ty: MirType::V128,
                        aux: *byte_offset as u16,
                        dst,
                        src0: l,
                        src1: r,
                    });
                    dst
                }
                HirSimdOp::Ternary {
                    op,
                    acc_or_mask,
                    src0,
                    src1,
                    kind,
                } => {
                    let third = self.lower_op(*acc_or_mask);
                    let s0 = self.lower_op(*src0);
                    let s1 = self.lower_op(*src1);
                    let dst = self.new_vreg(MirType::V128);
                    self.emit(MirInst {
                        op: MirOp::Copy,
                        ty: MirType::V128,
                        aux: 0,
                        dst,
                        src0: third,
                        src1: 0,
                    });
                    self.emit(MirInst {
                        op: MirOp::SimdTernaryAcc,
                        ty: MirType::V128,
                        aux: pack_simd_op(*op as u8, *kind),
                        dst,
                        src0: s0,
                        src1: s1,
                    });
                    dst
                }
            },
        }
    }

    fn emit_align_ptr_up(&mut self, ptr: u32, align: u32) -> u32 {
        if align <= 8 {
            return ptr;
        }
        let u = self.emit_mir_cast(ptr, MirType::Ptr, MirType::U64, true);
        let add_c = self.new_vreg(MirType::U64);
        self.emit(MirInst::const_int(add_c, MirType::U64, i64::from(align - 1)));
        let sum = self.new_vreg(MirType::U64);
        self.emit(MirInst {
            op: MirOp::Add,
            ty: MirType::U64,
            aux: 0,
            dst: sum,
            src0: u,
            src1: add_c,
        });
        let mask_c = self.new_vreg(MirType::U64);
        self.emit(MirInst::const_int(
            mask_c,
            MirType::U64,
            !(u64::from(align) - 1) as i64,
        ));
        let aligned = self.new_vreg(MirType::U64);
        self.emit(MirInst {
            op: MirOp::And,
            ty: MirType::U64,
            aux: 0,
            dst: aligned,
            src0: sum,
            src1: mask_c,
        });
        self.emit_mir_cast(aligned, MirType::U64, MirType::Ptr, true)
    }

    fn alloc_va_struct_result_ptr(&mut self, sid: StructId) -> (u32, u32, u32) {
        let layout = &self.types.structs[sid.0 as usize].layout;
        let sz = layout.total_size.max(1);
        let al = layout.align.max(1);
        let (dst_ptr, _) = self.alloc_aligned_stack_addr(sz, al);
        (dst_ptr, sz, al)
    }

    /// AAPCS64 §C.5 `va_arg(ap, T)` lowering over `struct __va_list` (`__stack` +0, `__gr_top` +8,
    /// `__vr_top` +16, `__gr_offs` +24, `__vr_offs` +28).
    fn emit_va_arg_aarch64(&mut self, ap_ptr: u32, val_hir_ty: TypeId, mty: MirType) -> u32 {
        // Composite `struct`/`union` argument:
        if let HirType::Struct(sid) = *self.types.get(val_hir_ty) {
            let (res_ptr, sz, al) = self.alloc_va_struct_result_ptr(sid);
            if sz > 16 {
                // AAPCS64 passes `> 16`B composites in `...` via an 8-byte indirect pointer!
                let ind_ptr = self.emit_va_arg_aarch64(ap_ptr, HirTypeTable::U64, MirType::Ptr);
                self.emit_memcpy_fixed(res_ptr, ind_ptr, sz, al.min(8));
                return res_ptr;
            }
            if let Some(desc) = self.types.classify_small_struct_ret(sid)
                && let Some((count, elem_mty, elem_bytes)) = match desc.aapcs {
                    AapcsSmallRet::HfaF32(c) => Some((u32::from(c), MirType::F32, 4u32)),
                    AapcsSmallRet::HfaF64(c) => Some((u32::from(c), MirType::F64, 8u32)),
                    AapcsSmallRet::Gprs(_) => None,
                }
            {
                // AAPCS64 §C.3 / §C.5: HFAs in `...` occupy `count` 16-byte slots in `__vr_top`
                // (`q0..q7` save area) or spill contiguously to `__stack` while saturating `__vr_offs = 0`!
                let need_vr_bytes = (count * 16) as i64;
                let vr_offs_ptr = self.offset_ptr(ap_ptr, 28);
                let vr_offs = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::I32,
                    aux: 0,
                    dst: vr_offs,
                    src0: vr_offs_ptr,
                    src1: 0,
                });
                let step_v = self.new_vreg(MirType::I32);
                self.emit(MirInst::const_int(step_v, MirType::I32, need_vr_bytes));
                let cand_next = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::Add,
                    ty: MirType::I32,
                    aux: 0,
                    dst: cand_next,
                    src0: vr_offs,
                    src1: step_v,
                });
                let zero = self.new_vreg(MirType::I32);
                self.emit(MirInst::const_int(zero, MirType::I32, 0));
                let fits_reg = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::Cmp,
                    ty: MirType::I32,
                    aux: MirCond::SLe as u16,
                    dst: fits_reg,
                    src0: cand_next,
                    src1: zero,
                });

                let reg_bb = self.new_block();
                let stack_bb = self.new_block();
                let join_bb = self.new_block();
                self.emit(MirInst {
                    op: MirOp::BrCond,
                    ty: MirType::Void,
                    aux: stack_bb as u16,
                    dst: NO_VREG,
                    src0: fits_reg,
                    src1: reg_bb as u32,
                });

                self.cur_bb = reg_bb;
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I32,
                    aux: 0,
                    dst: NO_VREG,
                    src0: vr_offs_ptr,
                    src1: cand_next,
                });
                let vr_top_ptr = self.offset_ptr(ap_ptr, 16);
                let vr_top = self.new_vreg(MirType::Ptr);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst: vr_top,
                    src0: vr_top_ptr,
                    src1: 0,
                });
                let sext_off = self.emit_mir_cast(vr_offs, MirType::I32, MirType::I64, false);
                let reg_src = self.new_vreg(MirType::Ptr);
                self.emit(MirInst {
                    op: MirOp::PtrAdd,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst: reg_src,
                    src0: vr_top,
                    src1: sext_off,
                });
                for k in 0..count {
                    let src_k = self.offset_ptr(reg_src, k * 16);
                    let dst_k = self.offset_ptr(res_ptr, k * elem_bytes);
                    let elem = self.new_vreg(elem_mty);
                    self.emit(MirInst {
                        op: MirOp::Load,
                        ty: elem_mty,
                        aux: 0,
                        dst: elem,
                        src0: src_k,
                        src1: 0,
                    });
                    self.emit(MirInst {
                        op: MirOp::Store,
                        ty: elem_mty,
                        aux: 0,
                        dst: NO_VREG,
                        src0: dst_k,
                        src1: elem,
                    });
                }
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: join_bb as u32,
                    src1: 0,
                });

                self.cur_bb = stack_bb;
                let z_sat = self.new_vreg(MirType::I32);
                self.emit(MirInst::const_int(z_sat, MirType::I32, 0));
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I32,
                    aux: 0,
                    dst: NO_VREG,
                    src0: vr_offs_ptr,
                    src1: z_sat,
                });
                let raw_stk = self.new_vreg(MirType::Ptr);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst: raw_stk,
                    src0: ap_ptr,
                    src1: 0,
                });
                let stk = self.emit_align_ptr_up(raw_stk, al);
                let stk_step = sz.div_ceil(8).max(1) * 8;
                let next_stk = self.offset_ptr(stk, stk_step);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst: NO_VREG,
                    src0: ap_ptr,
                    src1: next_stk,
                });
                self.emit_memcpy_fixed(res_ptr, stk, sz, al.min(8));
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: join_bb as u32,
                    src1: 0,
                });

                self.cur_bb = join_bb;
                return res_ptr;
            }
            let nregs = sz.div_ceil(8).max(1);
            let need_bytes = (nregs * 8) as i64;
            let gr_offs_ptr = self.offset_ptr(ap_ptr, 24);
            let gr_offs = self.new_vreg(MirType::I32);
            self.emit(MirInst {
                op: MirOp::Load,
                ty: MirType::I32,
                aux: 0,
                dst: gr_offs,
                src0: gr_offs_ptr,
                src1: 0,
            });
            let step_v = self.new_vreg(MirType::I32);
            self.emit(MirInst::const_int(step_v, MirType::I32, need_bytes));
            let cand_next = self.new_vreg(MirType::I32);
            self.emit(MirInst {
                op: MirOp::Add,
                ty: MirType::I32,
                aux: 0,
                dst: cand_next,
                src0: gr_offs,
                src1: step_v,
            });
            let zero = self.new_vreg(MirType::I32);
            self.emit(MirInst::const_int(zero, MirType::I32, 0));
            let fits_reg = self.new_vreg(MirType::I32);
            self.emit(MirInst {
                op: MirOp::Cmp,
                ty: MirType::I32,
                aux: MirCond::SLe as u16,
                dst: fits_reg,
                src0: cand_next,
                src1: zero,
            });

            let reg_bb = self.new_block();
            let stack_bb = self.new_block();
            let join_bb = self.new_block();
            self.emit(MirInst {
                op: MirOp::BrCond,
                ty: MirType::Void,
                aux: stack_bb as u16,
                dst: NO_VREG,
                src0: fits_reg,
                src1: reg_bb as u32,
            });

            self.cur_bb = reg_bb;
            self.emit(MirInst {
                op: MirOp::Store,
                ty: MirType::I32,
                aux: 0,
                dst: NO_VREG,
                src0: gr_offs_ptr,
                src1: cand_next,
            });
            let gr_top_ptr = self.offset_ptr(ap_ptr, 8);
            let gr_top = self.new_vreg(MirType::Ptr);
            self.emit(MirInst {
                op: MirOp::Load,
                ty: MirType::Ptr,
                aux: 0,
                dst: gr_top,
                src0: gr_top_ptr,
                src1: 0,
            });
            let sext_off = self.emit_mir_cast(gr_offs, MirType::I32, MirType::I64, false);
            let reg_src = self.new_vreg(MirType::Ptr);
            self.emit(MirInst {
                op: MirOp::PtrAdd,
                ty: MirType::Ptr,
                aux: 0,
                dst: reg_src,
                src0: gr_top,
                src1: sext_off,
            });
            self.emit_memcpy_fixed(res_ptr, reg_src, nregs * 8, 8);
            self.emit(MirInst {
                op: MirOp::Br,
                ty: MirType::Void,
                aux: 0,
                dst: NO_VREG,
                src0: join_bb as u32,
                src1: 0,
            });

            self.cur_bb = stack_bb;
            // Saturate `__gr_offs = 0` so no later 8-byte scalar uses a skipped trailing GPR!
            let z_sat = self.new_vreg(MirType::I32);
            self.emit(MirInst::const_int(z_sat, MirType::I32, 0));
            self.emit(MirInst {
                op: MirOp::Store,
                ty: MirType::I32,
                aux: 0,
                dst: NO_VREG,
                src0: gr_offs_ptr,
                src1: z_sat,
            });
            let raw_stk = self.new_vreg(MirType::Ptr);
            self.emit(MirInst {
                op: MirOp::Load,
                ty: MirType::Ptr,
                aux: 0,
                dst: raw_stk,
                src0: ap_ptr,
                src1: 0,
            });
            let stk = self.emit_align_ptr_up(raw_stk, al);
            let next_stk = self.offset_ptr(stk, nregs * 8);
            self.emit(MirInst {
                op: MirOp::Store,
                ty: MirType::Ptr,
                aux: 0,
                dst: NO_VREG,
                src0: ap_ptr,
                src1: next_stk,
            });
            self.emit_memcpy_fixed(res_ptr, stk, sz, al.min(8));
            self.emit(MirInst {
                op: MirOp::Br,
                ty: MirType::Void,
                aux: 0,
                dst: NO_VREG,
                src0: join_bb as u32,
                src1: 0,
            });

            self.cur_bb = join_bb;
            return res_ptr;
        }

        let is_fp = mty.is_fp_or_simd();
        let (offs_disp, top_disp, reg_step, stack_align, stack_step) = if is_fp {
            let al = self.types.align_of(val_hir_ty).max(8);
            let st = align_up(self.types.size_of(val_hir_ty).max(8), 8);
            (28u32, 16u32, 16i64, al, st)
        } else {
            (24u32, 8u32, 8i64, 8u32, 8u32)
        };

        let offs_ptr = self.offset_ptr(ap_ptr, offs_disp);
        let cur_offs = self.new_vreg(MirType::I32);
        self.emit(MirInst {
            op: MirOp::Load,
            ty: MirType::I32,
            aux: 0,
            dst: cur_offs,
            src0: offs_ptr,
            src1: 0,
        });
        let zero = self.new_vreg(MirType::I32);
        self.emit(MirInst::const_int(zero, MirType::I32, 0));
        let in_reg = self.new_vreg(MirType::I32);
        self.emit(MirInst {
            op: MirOp::Cmp,
            ty: MirType::I32,
            aux: MirCond::SLt as u16,
            dst: in_reg,
            src0: cur_offs,
            src1: zero,
        });

        let reg_bb = self.new_block();
        let stack_bb = self.new_block();
        let join_bb = self.new_block();
        let res = self.new_vreg(mty);
        self.emit(MirInst {
            op: MirOp::BrCond,
            ty: MirType::Void,
            aux: stack_bb as u16,
            dst: NO_VREG,
            src0: in_reg,
            src1: reg_bb as u32,
        });

        self.cur_bb = reg_bb;
        let step_v = self.new_vreg(MirType::I32);
        self.emit(MirInst::const_int(step_v, MirType::I32, reg_step));
        let next_offs = self.new_vreg(MirType::I32);
        self.emit(MirInst {
            op: MirOp::Add,
            ty: MirType::I32,
            aux: 0,
            dst: next_offs,
            src0: cur_offs,
            src1: step_v,
        });
        self.emit(MirInst {
            op: MirOp::Store,
            ty: MirType::I32,
            aux: 0,
            dst: NO_VREG,
            src0: offs_ptr,
            src1: next_offs,
        });
        let top_ptr = self.offset_ptr(ap_ptr, top_disp);
        let top = self.new_vreg(MirType::Ptr);
        self.emit(MirInst {
            op: MirOp::Load,
            ty: MirType::Ptr,
            aux: 0,
            dst: top,
            src0: top_ptr,
            src1: 0,
        });
        let sext_off = self.emit_mir_cast(cur_offs, MirType::I32, MirType::I64, false);
        let slot_ptr = self.new_vreg(MirType::Ptr);
        self.emit(MirInst {
            op: MirOp::PtrAdd,
            ty: MirType::Ptr,
            aux: 0,
            dst: slot_ptr,
            src0: top,
            src1: sext_off,
        });
        let reg_val = self.new_vreg(mty);
        self.emit(MirInst {
            op: MirOp::Load,
            ty: mty,
            aux: 0,
            dst: reg_val,
            src0: slot_ptr,
            src1: 0,
        });
        self.emit(MirInst {
            op: MirOp::Copy,
            ty: mty,
            aux: 0,
            dst: res,
            src0: reg_val,
            src1: 0,
        });
        self.emit(MirInst {
            op: MirOp::Br,
            ty: MirType::Void,
            aux: 0,
            dst: NO_VREG,
            src0: join_bb as u32,
            src1: 0,
        });

        self.cur_bb = stack_bb;
        let raw_stk = self.new_vreg(MirType::Ptr);
        self.emit(MirInst {
            op: MirOp::Load,
            ty: MirType::Ptr,
            aux: 0,
            dst: raw_stk,
            src0: ap_ptr,
            src1: 0,
        });
        let stk = self.emit_align_ptr_up(raw_stk, stack_align);
        let next_stk = self.offset_ptr(stk, stack_step);
        self.emit(MirInst {
            op: MirOp::Store,
            ty: MirType::Ptr,
            aux: 0,
            dst: NO_VREG,
            src0: ap_ptr,
            src1: next_stk,
        });
        let stk_val = self.new_vreg(mty);
        self.emit(MirInst {
            op: MirOp::Load,
            ty: mty,
            aux: 0,
            dst: stk_val,
            src0: stk,
            src1: 0,
        });
        self.emit(MirInst {
            op: MirOp::Copy,
            ty: mty,
            aux: 0,
            dst: res,
            src0: stk_val,
            src1: 0,
        });
        self.emit(MirInst {
            op: MirOp::Br,
            ty: MirType::Void,
            aux: 0,
            dst: NO_VREG,
            src0: join_bb as u32,
            src1: 0,
        });

        self.cur_bb = join_bb;
        res
    }

    /// System V AMD64 §3.5.7 `va_arg(ap, T)` lowering over `__va_list_tag` (`gp_offset` +0,
    /// `fp_offset` +4, `overflow_arg_area` +8, `reg_save_area` +16).
    fn emit_va_arg_x86_64(&mut self, ap_ptr: u32, val_hir_ty: TypeId, mty: MirType) -> u32 {
        let ovf_field = self.offset_ptr(ap_ptr, 8);
        let rsa_field = self.offset_ptr(ap_ptr, 16);

        if let HirType::Struct(sid) = *self.types.get(val_hir_ty) {
            let (res_ptr, sz, al) = self.alloc_va_struct_result_ptr(sid);
            let words = sz.div_ceil(8).max(1);
            let need_bytes = words * 8;
            if words > 2 {
                // SysV AMD64 `> 16`B struct (class `MEMORY`): always passed directly in `overflow_arg_area`!
                let raw_ovf = self.new_vreg(MirType::Ptr);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst: raw_ovf,
                    src0: ovf_field,
                    src1: 0,
                });
                let ovf = self.emit_align_ptr_up(raw_ovf, al);
                let next_ovf = self.offset_ptr(ovf, need_bytes);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst: NO_VREG,
                    src0: ovf_field,
                    src1: next_ovf,
                });
                self.emit_memcpy_fixed(res_ptr, ovf, sz, al.min(8));
                return res_ptr;
            }

            let (eb0_sse, eb1_sse) = self
                .types
                .classify_small_struct_ret(sid)
                .map(|d| (d.sysv_eb0_sse, d.sysv_eb1_sse))
                .unwrap_or((false, false));
            let need_gp = u32::from(!eb0_sse) * 8 + u32::from(words == 2 && !eb1_sse) * 8;
            let need_fp = u32::from(eb0_sse) * 16 + u32::from(words == 2 && eb1_sse) * 16;
            let fp_field = self.offset_ptr(ap_ptr, 4);

            let mut gp_off = NO_VREG;
            let mut gp_fits = NO_VREG;
            if need_gp > 0 {
                gp_off = self.new_vreg(MirType::U32);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::U32,
                    aux: 0,
                    dst: gp_off,
                    src0: ap_ptr,
                    src1: 0,
                });
                let lim_gp = self.new_vreg(MirType::U32);
                self.emit(MirInst::const_int(
                    lim_gp,
                    MirType::U32,
                    i64::from(48u32 - need_gp),
                ));
                gp_fits = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::Cmp,
                    ty: MirType::I32,
                    aux: MirCond::ULe as u16,
                    dst: gp_fits,
                    src0: gp_off,
                    src1: lim_gp,
                });
            }

            let mut fp_off = NO_VREG;
            let mut fp_fits = NO_VREG;
            if need_fp > 0 {
                fp_off = self.new_vreg(MirType::U32);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::U32,
                    aux: 0,
                    dst: fp_off,
                    src0: fp_field,
                    src1: 0,
                });
                let lim_fp = self.new_vreg(MirType::U32);
                self.emit(MirInst::const_int(
                    lim_fp,
                    MirType::U32,
                    i64::from(176u32 - need_fp),
                ));
                fp_fits = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::Cmp,
                    ty: MirType::I32,
                    aux: MirCond::ULe as u16,
                    dst: fp_fits,
                    src0: fp_off,
                    src1: lim_fp,
                });
            }

            let fits_reg = match (gp_fits != NO_VREG, fp_fits != NO_VREG) {
                (true, true) => {
                    let both = self.new_vreg(MirType::I32);
                    self.emit(MirInst {
                        op: MirOp::And,
                        ty: MirType::I32,
                        aux: 0,
                        dst: both,
                        src0: gp_fits,
                        src1: fp_fits,
                    });
                    both
                }
                (true, false) => gp_fits,
                (false, true) => fp_fits,
                (false, false) => unreachable!(),
            };

            let reg_bb = self.new_block();
            let stack_bb = self.new_block();
            let join_bb = self.new_block();
            self.emit(MirInst {
                op: MirOp::BrCond,
                ty: MirType::Void,
                aux: stack_bb as u16,
                dst: NO_VREG,
                src0: fits_reg,
                src1: reg_bb as u32,
            });

            self.cur_bb = reg_bb;
            let rsa = self.new_vreg(MirType::Ptr);
            self.emit(MirInst {
                op: MirOp::Load,
                ty: MirType::Ptr,
                aux: 0,
                dst: rsa,
                src0: rsa_field,
                src1: 0,
            });
            let mut cur_gp = gp_off;
            let mut cur_fp = fp_off;
            for eb_idx in 0..words {
                let is_sse = if eb_idx == 0 { eb0_sse } else { eb1_sse };
                let (cur_off, step) = if is_sse {
                    (cur_fp, 16i64)
                } else {
                    (cur_gp, 8i64)
                };
                let zext_off = self.emit_mir_cast(cur_off, MirType::U32, MirType::I64, true);
                let src_eb = self.new_vreg(MirType::Ptr);
                self.emit(MirInst {
                    op: MirOp::PtrAdd,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst: src_eb,
                    src0: rsa,
                    src1: zext_off,
                });
                let dst_eb = self.offset_ptr(res_ptr, eb_idx * 8);
                let word_v = self.new_vreg(MirType::I64);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::I64,
                    aux: 0,
                    dst: word_v,
                    src0: src_eb,
                    src1: 0,
                });
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I64,
                    aux: 0,
                    dst: NO_VREG,
                    src0: dst_eb,
                    src1: word_v,
                });
                let step_v = self.new_vreg(MirType::U32);
                self.emit(MirInst::const_int(step_v, MirType::U32, step));
                let next_off = self.new_vreg(MirType::U32);
                self.emit(MirInst {
                    op: MirOp::Add,
                    ty: MirType::U32,
                    aux: 0,
                    dst: next_off,
                    src0: cur_off,
                    src1: step_v,
                });
                if is_sse {
                    cur_fp = next_off;
                } else {
                    cur_gp = next_off;
                }
            }
            if need_gp > 0 {
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::U32,
                    aux: 0,
                    dst: NO_VREG,
                    src0: ap_ptr,
                    src1: cur_gp,
                });
            }
            if need_fp > 0 {
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::U32,
                    aux: 0,
                    dst: NO_VREG,
                    src0: fp_field,
                    src1: cur_fp,
                });
            }
            self.emit(MirInst {
                op: MirOp::Br,
                ty: MirType::Void,
                aux: 0,
                dst: NO_VREG,
                src0: join_bb as u32,
                src1: 0,
            });

            self.cur_bb = stack_bb;
            let raw_ovf = self.new_vreg(MirType::Ptr);
            self.emit(MirInst {
                op: MirOp::Load,
                ty: MirType::Ptr,
                aux: 0,
                dst: raw_ovf,
                src0: ovf_field,
                src1: 0,
            });
            let ovf = self.emit_align_ptr_up(raw_ovf, al);
            let next_ovf = self.offset_ptr(ovf, need_bytes);
            self.emit(MirInst {
                op: MirOp::Store,
                ty: MirType::Ptr,
                aux: 0,
                dst: NO_VREG,
                src0: ovf_field,
                src1: next_ovf,
            });
            self.emit_memcpy_fixed(res_ptr, ovf, sz, al.min(8));
            self.emit(MirInst {
                op: MirOp::Br,
                ty: MirType::Void,
                aux: 0,
                dst: NO_VREG,
                src0: join_bb as u32,
                src1: 0,
            });

            self.cur_bb = join_bb;
            return res_ptr;
        }

        let is_fp = mty.is_fp_or_simd();
        let (offs_disp, limit_val, reg_step, stack_align, stack_step) = if is_fp {
            let al = self.types.align_of(val_hir_ty).max(8);
            let st = align_up(self.types.size_of(val_hir_ty).max(8), 8);
            (4u32, 176i64, 16i64, al, st)
        } else {
            (0u32, 48i64, 8i64, 8u32, 8u32)
        };

        let offs_ptr = self.offset_ptr(ap_ptr, offs_disp);
        let cur_offs = self.new_vreg(MirType::U32);
        self.emit(MirInst {
            op: MirOp::Load,
            ty: MirType::U32,
            aux: 0,
            dst: cur_offs,
            src0: offs_ptr,
            src1: 0,
        });
        let lim_v = self.new_vreg(MirType::U32);
        self.emit(MirInst::const_int(lim_v, MirType::U32, limit_val));
        let in_reg = self.new_vreg(MirType::I32);
        self.emit(MirInst {
            op: MirOp::Cmp,
            ty: MirType::I32,
            aux: MirCond::ULt as u16,
            dst: in_reg,
            src0: cur_offs,
            src1: lim_v,
        });

        let reg_bb = self.new_block();
        let stack_bb = self.new_block();
        let join_bb = self.new_block();
        let res = self.new_vreg(mty);
        self.emit(MirInst {
            op: MirOp::BrCond,
            ty: MirType::Void,
            aux: stack_bb as u16,
            dst: NO_VREG,
            src0: in_reg,
            src1: reg_bb as u32,
        });

        self.cur_bb = reg_bb;
        let step_v = self.new_vreg(MirType::U32);
        self.emit(MirInst::const_int(step_v, MirType::U32, reg_step));
        let next_offs = self.new_vreg(MirType::U32);
        self.emit(MirInst {
            op: MirOp::Add,
            ty: MirType::U32,
            aux: 0,
            dst: next_offs,
            src0: cur_offs,
            src1: step_v,
        });
        self.emit(MirInst {
            op: MirOp::Store,
            ty: MirType::U32,
            aux: 0,
            dst: NO_VREG,
            src0: offs_ptr,
            src1: next_offs,
        });
        let rsa = self.new_vreg(MirType::Ptr);
        self.emit(MirInst {
            op: MirOp::Load,
            ty: MirType::Ptr,
            aux: 0,
            dst: rsa,
            src0: rsa_field,
            src1: 0,
        });
        let zext_off = self.emit_mir_cast(cur_offs, MirType::U32, MirType::I64, true);
        let slot_ptr = self.new_vreg(MirType::Ptr);
        self.emit(MirInst {
            op: MirOp::PtrAdd,
            ty: MirType::Ptr,
            aux: 0,
            dst: slot_ptr,
            src0: rsa,
            src1: zext_off,
        });
        let reg_val = self.new_vreg(mty);
        self.emit(MirInst {
            op: MirOp::Load,
            ty: mty,
            aux: 0,
            dst: reg_val,
            src0: slot_ptr,
            src1: 0,
        });
        self.emit(MirInst {
            op: MirOp::Copy,
            ty: mty,
            aux: 0,
            dst: res,
            src0: reg_val,
            src1: 0,
        });
        self.emit(MirInst {
            op: MirOp::Br,
            ty: MirType::Void,
            aux: 0,
            dst: NO_VREG,
            src0: join_bb as u32,
            src1: 0,
        });

        self.cur_bb = stack_bb;
        let raw_ovf = self.new_vreg(MirType::Ptr);
        self.emit(MirInst {
            op: MirOp::Load,
            ty: MirType::Ptr,
            aux: 0,
            dst: raw_ovf,
            src0: ovf_field,
            src1: 0,
        });
        let ovf = self.emit_align_ptr_up(raw_ovf, stack_align);
        let next_ovf = self.offset_ptr(ovf, stack_step);
        self.emit(MirInst {
            op: MirOp::Store,
            ty: MirType::Ptr,
            aux: 0,
            dst: NO_VREG,
            src0: ovf_field,
            src1: next_ovf,
        });
        let stk_val = self.new_vreg(mty);
        self.emit(MirInst {
            op: MirOp::Load,
            ty: mty,
            aux: 0,
            dst: stk_val,
            src0: ovf,
            src1: 0,
        });
        self.emit(MirInst {
            op: MirOp::Copy,
            ty: mty,
            aux: 0,
            dst: res,
            src0: stk_val,
            src1: 0,
        });
        self.emit(MirInst {
            op: MirOp::Br,
            ty: MirType::Void,
            aux: 0,
            dst: NO_VREG,
            src0: join_bb as u32,
            src1: 0,
        });

        self.cur_bb = join_bb;
        res
    }
}

fn lower_hir_func(
    hf: &HirFunc,
    types: &HirTypeTable,
    constant_vars: &[crate::hir::HirConstantVar],
) -> MirFunc {
    let mut builder = MirBuilder {
        hf,
        types,
        constant_vars,
        vreg_types: Vec::new(),
        stack_slots: Vec::new(),
        shared_vars: Vec::new(),
        inline_asms: Vec::new(),
        sym_storage: Vec::with_capacity(hf.symbols.len()),
        blocks_insts: vec![Vec::new()],
        cur_bb: 0,
        call_symbols: Vec::new(),
        call_sym_map: FxHashMap::default(),
        label_blocks: FxHashMap::default(),
        break_targets: Vec::new(),
        continue_targets: Vec::new(),
        eh_regions: Vec::new(),
        eh_stack: Vec::new(),
        eh_edges: Vec::new(),
    };

    let is_pure_device = matches!(hf.exec_space, ExecSpace::Device | ExecSpace::GlobalKernel);
    let mut deferred_overaligned_locals: Vec<(usize, u32, u32)> = Vec::new();

    // Allocate virtual registers, local stack slots, or CUDA `.shared` memory blocks for symbols.
    for (sym_idx, sym) in hf.symbols.iter().enumerate() {
        match sym.storage {
            HirVarStorage::SharedStatic { byte_size, align } => {
                let idx = builder.shared_vars.len() as u32;
                builder.shared_vars.push(MirSharedVar {
                    name: sym.name.clone(),
                    size: byte_size.max(4),
                    align: align.max(4),
                    is_extern_dynamic: false,
                });
                builder.sym_storage.push(MirSymLoc::SharedSlot {
                    idx,
                    is_block_addr: false,
                });
            }
            HirVarStorage::SharedExternDynamic { align } => {
                let idx = builder.shared_vars.len() as u32;
                builder.shared_vars.push(MirSharedVar {
                    name: sym.name.clone(),
                    size: 0,
                    align: align.max(16),
                    is_extern_dynamic: true,
                });
                builder.sym_storage.push(MirSymLoc::SharedSlot {
                    idx,
                    is_block_addr: true,
                });
            }
            HirVarStorage::Auto | HirVarStorage::AutoAligned { .. } => {
                let extra_align = match sym.storage {
                    HirVarStorage::AutoAligned { align } => align,
                    _ => 1,
                };
                let is_struct = matches!(types.get(sym.ty), HirType::Struct(_));
                let is_aggregate = is_struct || matches!(types.get(sym.ty), HirType::Array { .. });
                let eff_align = types.align_of(sym.ty).max(1).max(extra_align);
                if is_aggregate || sym.address_taken || extra_align > 1 {
                    let slot = builder.stack_slots.len() as u32;
                    let mut size = types.size_of(sym.ty).max(1);
                    if is_struct && sym.is_param {
                        // Host `ParamStructCopy` stores whole 64-bit ABI words: round the slot of
                        // a by-value struct parameter up so a 12-byte struct's second word cannot
                        // overwrite the neighbouring slot or the saved frame record.
                        size = align_up(size, 8);
                    }
                    if eff_align > 16 && !is_pure_device {
                        let padded_size = size
                            .checked_add(eff_align - 1)
                            .expect("over-aligned local stack slot size overflow");
                        builder.stack_slots.push(MirStackSlot {
                            size: padded_size,
                            align: 16,
                        });
                        if sym.is_param {
                            let raw = builder.new_vreg(MirType::Ptr);
                            builder.emit(MirInst {
                                op: MirOp::StackAddr,
                                ty: MirType::Ptr,
                                aux: 0,
                                dst: raw,
                                src0: slot,
                                src1: 0,
                            });
                            let aligned_ptr = builder.emit_align_ptr_up(raw, eff_align);
                            builder.sym_storage.push(MirSymLoc::OverAlignedStack {
                                ptr_vreg: aligned_ptr,
                            });
                        } else {
                            let placeholder = builder.new_vreg(MirType::Ptr);
                            builder.sym_storage.push(MirSymLoc::OverAlignedStack {
                                ptr_vreg: placeholder,
                            });
                            deferred_overaligned_locals.push((sym_idx, slot, eff_align));
                        }
                    } else {
                        builder.stack_slots.push(MirStackSlot {
                            size,
                            align: eff_align,
                        });
                        builder.sym_storage.push(MirSymLoc::StackSlot(slot));
                    }
                } else {
                    let v = builder.new_vreg(MirType::from_hir(sym.ty, types));
                    builder.sym_storage.push(MirSymLoc::Vreg(v));
                }
            }
        }
    }

    let mut param_tys = Vec::with_capacity(hf.params.len());
    let mut param_struct_layouts = Vec::with_capacity(hf.params.len());
    for (p_idx, &psym) in hf.params.iter().enumerate() {
        // Preserve the union-typed local storage, but capture a transparent
        // parameter exactly as its first member at offset zero.
        let hir_pty = types.parameter_abi_type(hf.symbols[psym.0 as usize].ty);
        if let HirType::Struct(sid) = *types.get(hir_pty) {
            if !is_pure_device && types.struct_is_v128_abi_wrapper(sid) {
                param_tys.push(MirType::V128);
                param_struct_layouts.push(None);
                let incoming = builder.new_vreg(MirType::V128);
                builder.emit(MirInst {
                    op: MirOp::Param,
                    ty: MirType::V128,
                    aux: 0,
                    dst: incoming,
                    src0: p_idx as u32,
                    src1: 0,
                });
                let addr = builder.sym_addr(psym);
                builder.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::V128,
                    aux: 0,
                    dst: NO_VREG,
                    src0: addr,
                    src1: incoming,
                });
                continue;
            }
            let layout = &types.structs[sid.0 as usize].layout;
            let small_desc = types.classify_small_struct_ret(sid);
            let pty = MirType::encode_struct_param_abi(small_desc);
            let abi_size = if is_pure_device {
                layout.total_size
            } else {
                small_desc.map_or(layout.total_size, |d| u32::from(d.byte_size))
            };
            param_tys.push(pty);
            param_struct_layouts.push(Some((abi_size, layout.align)));
            let addr = builder.sym_addr(psym);
            builder.emit(MirInst {
                op: MirOp::ParamStructCopy,
                ty: MirType::Ptr,
                aux: p_idx as u16,
                dst: NO_VREG,
                src0: addr,
                src1: abi_size,
            });
        } else {
            let pty = MirType::from_hir(hir_pty, types);
            param_tys.push(pty);
            param_struct_layouts.push(None);
            match builder.sym_storage[psym.0 as usize] {
                MirSymLoc::Vreg(vreg) => {
                    builder.emit(MirInst {
                        op: MirOp::Param,
                        ty: pty,
                        aux: 0,
                        dst: vreg,
                        src0: p_idx as u32,
                        src1: 0,
                    });
                }
                MirSymLoc::StackSlot(_)
                | MirSymLoc::OverAlignedStack { .. }
                | MirSymLoc::SharedSlot { .. } => {
                    let incoming = builder.new_vreg(pty);
                    builder.emit(MirInst {
                        op: MirOp::Param,
                        ty: pty,
                        aux: 0,
                        dst: incoming,
                        src0: p_idx as u32,
                        src1: 0,
                    });
                    let addr = builder.sym_addr(psym);
                    builder.emit(MirInst {
                        op: MirOp::Store,
                        ty: pty,
                        aux: 0,
                        dst: NO_VREG,
                        src0: addr,
                        src1: incoming,
                    });
                }
            }
        }
    }

    // Materialize runtime-aligned base pointers `(raw_stack_addr + (A - 1)) & !(A - 1)` in entry
    // block `bb0` immediately after parameter capture so they dominate every block & landing pad!
    for (_sym_idx, slot, eff_align) in deferred_overaligned_locals {
        let dst_ptr = match builder.sym_storage[_sym_idx] {
            MirSymLoc::OverAlignedStack { ptr_vreg } => ptr_vreg,
            _ => unreachable!(),
        };
        let raw = builder.new_vreg(MirType::Ptr);
        builder.emit(MirInst {
            op: MirOp::StackAddr,
            ty: MirType::Ptr,
            aux: 0,
            dst: raw,
            src0: slot,
            src1: 0,
        });
        let aligned = builder.emit_align_ptr_up(raw, eff_align);
        builder.emit(MirInst {
            op: MirOp::Copy,
            ty: MirType::Ptr,
            aux: 0,
            dst: dst_ptr,
            src0: aligned,
            src1: 0,
        });
    }

    builder.lower_stmt_slice(hf.body_slice);

    let returns_v128_struct = !is_pure_device
        && !hf.has_sret
        && matches!(*types.get(hf.ret_ty), HirType::Struct(sid) if types.struct_is_v128_abi_wrapper(sid));
    let ret_ty = if returns_v128_struct {
        MirType::V128
    } else {
        MirType::from_hir(hf.ret_ty, types)
    };
    let ret_struct_desc = if returns_v128_struct {
        None
    } else if !hf.has_sret
        && let HirType::Struct(sid) = *types.get(hf.ret_ty)
    {
        types.classify_small_struct_ret(sid).map(|mut d| {
            if is_pure_device && u32::from(d.byte_size) < d.align() && d.align() <= 16 {
                d.byte_size = align_up(u32::from(d.byte_size), d.align()) as u8;
            }
            d
        })
    } else {
        None
    };

    if !builder.is_cur_terminated() {
        if let Some(desc) = ret_struct_desc {
            let padded = align_up(u32::from(desc.byte_size).max(1), 8);
            let slot = builder.stack_slots.len() as u32;
            builder.stack_slots.push(MirStackSlot {
                size: padded,
                align: desc.align().max(8),
            });
            let p = builder.new_vreg(MirType::Ptr);
            builder.emit(MirInst {
                op: MirOp::StackAddr,
                ty: MirType::Ptr,
                aux: 0,
                dst: p,
                src0: slot,
                src1: 0,
            });
            builder.emit(MirInst {
                op: MirOp::Ret,
                ty: MirType::Ptr,
                aux: 0,
                dst: NO_VREG,
                src0: p,
                src1: u32::from(desc.encode_u16()),
            });
        } else {
            let rv = if ret_ty == MirType::Void {
                NO_VREG
            } else if ret_ty == MirType::F32 {
                let z = builder.new_vreg(MirType::F32);
                builder.emit(MirInst {
                    op: MirOp::ConstF32,
                    ty: MirType::F32,
                    aux: 0,
                    dst: z,
                    src0: 0.0f32.to_bits(),
                    src1: 0,
                });
                z
            } else if ret_ty == MirType::F64 {
                let z = builder.new_vreg(MirType::F64);
                builder.emit(MirInst::const_f64(z, 0.0));
                z
            } else if ret_ty == MirType::V128 {
                let z = builder.new_vreg(MirType::V128);
                builder.emit(MirInst {
                    op: MirOp::SimdZero,
                    ty: MirType::V128,
                    aux: 0,
                    dst: z,
                    src0: 0,
                    src1: 0,
                });
                z
            } else {
                let z = builder.new_vreg(ret_ty);
                builder.emit(MirInst::const_int(z, ret_ty, 0));
                z
            };
            builder.emit(MirInst {
                op: MirOp::Ret,
                ty: ret_ty,
                aux: 0,
                dst: NO_VREG,
                src0: rv,
                src1: 0,
            });
        }
    }

    builder.lower_eh_pads();
    let eh_edges: Vec<(usize, usize)> = builder
        .eh_edges
        .iter()
        .filter_map(|&(bb, region)| builder.eh_regions[region].pad_bb.map(|pad| (bb, pad)))
        .collect();

    let mut mf = flatten_blocks_into_mir_func(
        hf.name.clone(),
        hf.exec_space,
        hf.linkage,
        ret_ty,
        param_tys,
        param_struct_layouts,
        builder.vreg_types,
        builder.stack_slots,
        builder.shared_vars,
        builder.inline_asms,
        builder.blocks_insts,
        builder.call_symbols,
    );
    for (bb, pad) in eh_edges {
        mf.blocks[bb].succs.push(pad as u32);
    }
    mf.has_sret = hf.has_sret && !hf.params.is_empty();
    mf.ret_struct_desc = ret_struct_desc;
    mf.launch_bounds = hf.launch_bounds;
    mf
}

#[allow(clippy::too_many_arguments)]
fn flatten_blocks_into_mir_func(
    name: String,
    exec_space: ExecSpace,
    linkage: SymLinkage,
    ret_ty: MirType,
    param_tys: Vec<MirType>,
    param_struct_layouts: Vec<Option<(u32, u32)>>,
    vreg_types: Vec<MirType>,
    stack_slots: Vec<MirStackSlot>,
    shared_vars: Vec<MirSharedVar>,
    inline_asms: Vec<MirInlineAsm>,
    blocks_insts: Vec<Vec<MirInst>>,
    call_symbols: Vec<String>,
) -> MirFunc {
    let mut insts = Vec::new();
    let mut blocks = Vec::with_capacity(blocks_insts.len());
    for b_insts in blocks_insts {
        let start = insts.len() as u32;
        let len = b_insts.len() as u32;
        let mut succs = Vec::new();
        if let Some(last) = b_insts.last() {
            match last.op {
                MirOp::Br => succs.push(last.src0),
                MirOp::BrCond => {
                    succs.push(last.src1);
                    if last.aux as u32 != last.src1 {
                        succs.push(last.aux as u32);
                    }
                }
                _ => {}
            }
        }
        insts.extend(b_insts);
        blocks.push(MirBlock {
            start_inst: start,
            inst_len: len,
            succs,
        });
    }
    MirFunc {
        name,
        exec_space,
        linkage,
        ret_ty,
        param_tys,
        param_struct_layouts,
        vreg_types,
        stack_slots,
        shared_vars,
        inline_asms,
        insts,
        blocks,
        call_symbols,
        has_sret: false,
        ret_struct_desc: None,
        launch_bounds: None,
    }
}

// --- `-O2`-Style Algebraic Constant Folding, Strength Reduction & Pass 5 Dead-Code Pruning ---

#[derive(Clone, Copy)]
enum KnownVal {
    Int(i64),
    F32(f32),
    F64(f64),
}

pub fn optimize_and_analyze_mir_func<B: ComputeBackend>(func: &mut MirFunc, backend: &B) {
    // 1. Count definitions and uses per virtual register to identify pure single-assignment SSA vregs.
    let mut def_counts = vec![0u32; func.vreg_types.len()];
    let mut use_counts = vec![0u32; func.vreg_types.len()];
    let mut const_def_idx: Vec<Option<usize>> = vec![None; func.vreg_types.len()];
    for (idx, inst) in func.insts.iter().enumerate() {
        if inst.dst != NO_VREG {
            def_counts[inst.dst as usize] += 1;
            if inst.op == MirOp::ConstInt {
                const_def_idx[inst.dst as usize] = Some(idx);
            }
        }
        let (u_arr, u_len) = inst.inline_uses();
        for &u in &u_arr[..u_len] {
            if (u as usize) < use_counts.len() {
                use_counts[u as usize] += 1;
            }
        }
    }

    // 2. Algebraic constant folding, copy propagation, and power-of-two strength reduction.
    let mut global_consts: Vec<Option<KnownVal>> = vec![None; func.vreg_types.len()];
    let mut global_copies: Vec<Option<u32>> = vec![None; func.vreg_types.len()];

    for bb in &func.blocks {
        let start = bb.start_inst as usize;
        let end = start + bb.inst_len as usize;
        // Track local reaching constants even for multi-def variables inside a basic block!
        let mut local_consts: FxHashMap<u32, KnownVal> = FxHashMap::default();

        for idx in start..end {
            let mut inst = func.insts[idx];

            // Propagate single-def SSA copies on operands driven strictly by `inline_uses()`.
            let resolve_copy = |v: u32, copies: &[Option<u32>], defs: &[u32]| -> u32 {
                let mut cur = v;
                while (cur as usize) < copies.len() && defs[cur as usize] == 1 {
                    if let Some(src) = copies[cur as usize] {
                        if (src as usize) < defs.len() && defs[src as usize] == 1 {
                            cur = src;
                            continue;
                        }
                    }
                    break;
                }
                cur
            };

            let (_, u_len) = inst.inline_uses();
            if u_len >= 1 && inst.src0 != NO_VREG {
                inst.src0 = resolve_copy(inst.src0, &global_copies, &def_counts);
            }
            if u_len >= 2 && inst.src1 != NO_VREG {
                inst.src1 = resolve_copy(inst.src1, &global_copies, &def_counts);
            }
            if u_len >= 3 && inst.dst != NO_VREG {
                // `SimdTernaryAcc` reads & writes `inst.dst`; never rewrite `inst.dst`!
            }

            let lookup_const =
                |v: u32, g: &[Option<KnownVal>], l: &FxHashMap<u32, KnownVal>| -> Option<KnownVal> {
                    l.get(&v)
                        .copied()
                        .or_else(|| g.get(v as usize).and_then(|x| *x))
                };

            let c0 = lookup_const(inst.src0, &global_consts, &local_consts);
            let c1 = lookup_const(inst.src1, &global_consts, &local_consts);

            // Try algebraic folding / strength reduction.
            match inst.op {
                MirOp::Copy => {
                    if let Some(kv) = c0 {
                        inst = match kv {
                            KnownVal::Int(v) => MirInst::const_int(inst.dst, inst.ty, v),
                            KnownVal::F32(f) => MirInst {
                                op: MirOp::ConstF32,
                                ty: MirType::F32,
                                aux: 0,
                                dst: inst.dst,
                                src0: f.to_bits(),
                                src1: 0,
                            },
                            KnownVal::F64(d) => MirInst::const_f64(inst.dst, d),
                        };
                    }
                }
                MirOp::Neg => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, v.wrapping_neg());
                    } else if let Some(KnownVal::F32(f)) = c0 {
                        inst = MirInst {
                            op: MirOp::ConstF32,
                            ty: MirType::F32,
                            aux: 0,
                            dst: inst.dst,
                            src0: (-f).to_bits(),
                            src1: 0,
                        };
                    } else if let Some(KnownVal::F64(d)) = c0 {
                        inst = MirInst::const_f64(inst.dst, -d);
                    }
                }
                MirOp::SExt32To64 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, (v as i32) as i64);
                    }
                }
                MirOp::ZExt32To64 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, (v as u32) as i64);
                    }
                }
                MirOp::Trunc64To32 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        let out_v = if inst.ty == MirType::U32 {
                            (v as u32) as i64
                        } else {
                            (v as i32) as i64
                        };
                        inst = MirInst::const_int(inst.dst, inst.ty, out_v);
                    }
                }
                MirOp::SExt8 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, (v as i8) as i64);
                    }
                }
                MirOp::ZExt8 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, (v as u8) as i64);
                    }
                }
                MirOp::SExt16 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, (v as i16) as i64);
                    }
                }
                MirOp::ZExt16 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, (v as u16) as i64);
                    }
                }
                MirOp::F32ToF64 => {
                    if let Some(KnownVal::F32(f)) = c0 {
                        inst = MirInst::const_f64(inst.dst, f as f64);
                    }
                }
                MirOp::F64ToF32 => {
                    if let Some(KnownVal::F64(d)) = c0 {
                        inst = MirInst {
                            op: MirOp::ConstF32,
                            ty: MirType::F32,
                            aux: 0,
                            dst: inst.dst,
                            src0: (d as f32).to_bits(),
                            src1: 0,
                        };
                    }
                }
                MirOp::SIToF64 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        let d = if func.vreg_types[inst.src0 as usize].is_64bit() {
                            v as f64
                        } else {
                            (v as i32) as f64
                        };
                        inst = MirInst::const_f64(inst.dst, d);
                    }
                }
                MirOp::F64ToSI => {
                    if let Some(KnownVal::F64(d)) = c0 {
                        let v = if inst.ty.is_64bit() {
                            d as i64
                        } else {
                            (d as i32) as i64
                        };
                        inst = MirInst::const_int(inst.dst, inst.ty, v);
                    }
                }
                MirOp::BitIntrinsic => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        let kind = BitIntrinsicKind::from_u16(inst.aux);
                        inst = MirInst::const_int(inst.dst, inst.ty, kind.eval_const(v));
                    }
                }
                MirOp::Add
                | MirOp::Sub
                | MirOp::Mul
                | MirOp::SDiv
                | MirOp::UDiv
                | MirOp::SRem
                | MirOp::URem
                | MirOp::And
                | MirOp::Or
                | MirOp::Xor
                | MirOp::Shl
                | MirOp::AShr
                | MirOp::LShr => {
                    if let (Some(KnownVal::Int(a)), Some(KnownVal::Int(b))) = (c0, c1) {
                        let folded = fold_int_binop(inst.op, inst.ty, a, b);
                        if let Some(res) = folded {
                            inst = MirInst::const_int(inst.dst, inst.ty, res);
                        }
                    } else if let (Some(KnownVal::F32(a)), Some(KnownVal::F32(b))) = (c0, c1) {
                        let folded = match inst.op {
                            MirOp::Add => Some(a + b),
                            MirOp::Sub => Some(a - b),
                            MirOp::Mul => Some(a * b),
                            MirOp::SDiv | MirOp::UDiv => Some(a / b),
                            _ => None,
                        };
                        if let Some(res) = folded {
                            inst = MirInst {
                                op: MirOp::ConstF32,
                                ty: MirType::F32,
                                aux: 0,
                                dst: inst.dst,
                                src0: res.to_bits(),
                                src1: 0,
                            };
                        }
                    } else if let (Some(KnownVal::F64(a)), Some(KnownVal::F64(b))) = (c0, c1) {
                        let folded = match inst.op {
                            MirOp::Add => Some(a + b),
                            MirOp::Sub => Some(a - b),
                            MirOp::Mul => Some(a * b),
                            MirOp::SDiv | MirOp::UDiv => Some(a / b),
                            _ => None,
                        };
                        if let Some(res) = folded {
                            inst = MirInst::const_f64(inst.dst, res);
                        }
                    } else if !inst.ty.is_fp_or_simd() {
                        // Algebraic identities & power-of-two strength reduction (`Mul -> Shl`, `UDiv -> LShr`, `URem -> And`)!
                        match (inst.op, c0, c1) {
                            (MirOp::Add, _, Some(KnownVal::Int(0)))
                            | (MirOp::Sub, _, Some(KnownVal::Int(0)))
                            | (MirOp::Or, _, Some(KnownVal::Int(0)))
                            | (MirOp::Xor, _, Some(KnownVal::Int(0)))
                            | (MirOp::Shl, _, Some(KnownVal::Int(0)))
                            | (MirOp::AShr, _, Some(KnownVal::Int(0)))
                            | (MirOp::LShr, _, Some(KnownVal::Int(0)))
                            | (MirOp::Mul, _, Some(KnownVal::Int(1)))
                            | (MirOp::SDiv, _, Some(KnownVal::Int(1)))
                            | (MirOp::UDiv, _, Some(KnownVal::Int(1))) => {
                                inst = MirInst {
                                    op: MirOp::Copy,
                                    ty: inst.ty,
                                    aux: 0,
                                    dst: inst.dst,
                                    src0: inst.src0,
                                    src1: 0,
                                };
                            }
                            (MirOp::Add, Some(KnownVal::Int(0)), _)
                            | (MirOp::Or, Some(KnownVal::Int(0)), _)
                            | (MirOp::Xor, Some(KnownVal::Int(0)), _)
                            | (MirOp::Mul, Some(KnownVal::Int(1)), _) => {
                                inst = MirInst {
                                    op: MirOp::Copy,
                                    ty: inst.ty,
                                    aux: 0,
                                    dst: inst.dst,
                                    src0: inst.src1,
                                    src1: 0,
                                };
                            }
                            (MirOp::Mul, _, Some(KnownVal::Int(0)))
                            | (MirOp::Mul, Some(KnownVal::Int(0)), _)
                            | (MirOp::And, _, Some(KnownVal::Int(0)))
                            | (MirOp::And, Some(KnownVal::Int(0)), _)
                            | (MirOp::SRem, _, Some(KnownVal::Int(1)))
                            | (MirOp::URem, _, Some(KnownVal::Int(1))) => {
                                inst = MirInst::const_int(inst.dst, inst.ty, 0);
                            }
                            (MirOp::Sub, _, _) | (MirOp::Xor, _, _) if inst.src0 == inst.src1 => {
                                inst = MirInst::const_int(inst.dst, inst.ty, 0);
                            }
                            // Power-of-two `x * 2^k` -> `x << k`
                            (MirOp::Mul, _, Some(KnownVal::Int(p)))
                                if p > 1
                                    && (p as u64).is_power_of_two()
                                    && def_counts[inst.src1 as usize] == 1
                                    && use_counts[inst.src1 as usize] == 1 =>
                            {
                                if let Some(d_idx) = const_def_idx[inst.src1 as usize] {
                                    let shift = (p as u64).trailing_zeros() as i64;
                                    let cty = func.insts[d_idx].ty;
                                    func.insts[d_idx] = MirInst::const_int(inst.src1, cty, shift);
                                    global_consts[inst.src1 as usize] = Some(KnownVal::Int(shift));
                                    local_consts.insert(inst.src1, KnownVal::Int(shift));
                                    inst.op = MirOp::Shl;
                                }
                            }
                            // Power-of-two `2^k * x` -> `x << k`
                            (MirOp::Mul, Some(KnownVal::Int(p)), _)
                                if p > 1
                                    && (p as u64).is_power_of_two()
                                    && def_counts[inst.src0 as usize] == 1
                                    && use_counts[inst.src0 as usize] == 1 =>
                            {
                                if let Some(d_idx) = const_def_idx[inst.src0 as usize] {
                                    let shift = (p as u64).trailing_zeros() as i64;
                                    let c_vreg = inst.src0;
                                    let x_vreg = inst.src1;
                                    let cty = func.insts[d_idx].ty;
                                    func.insts[d_idx] = MirInst::const_int(c_vreg, cty, shift);
                                    global_consts[c_vreg as usize] = Some(KnownVal::Int(shift));
                                    local_consts.insert(c_vreg, KnownVal::Int(shift));
                                    inst.op = MirOp::Shl;
                                    inst.src0 = x_vreg;
                                    inst.src1 = c_vreg;
                                }
                            }
                            // Unsigned power-of-two `x / 2^k` -> `x >> k` (`LShr`)
                            (MirOp::UDiv, _, Some(KnownVal::Int(p)))
                                if p > 1
                                    && (p as u64).is_power_of_two()
                                    && def_counts[inst.src1 as usize] == 1
                                    && use_counts[inst.src1 as usize] == 1 =>
                            {
                                if let Some(d_idx) = const_def_idx[inst.src1 as usize] {
                                    let shift = (p as u64).trailing_zeros() as i64;
                                    let cty = func.insts[d_idx].ty;
                                    func.insts[d_idx] = MirInst::const_int(inst.src1, cty, shift);
                                    global_consts[inst.src1 as usize] = Some(KnownVal::Int(shift));
                                    local_consts.insert(inst.src1, KnownVal::Int(shift));
                                    inst.op = MirOp::LShr;
                                }
                            }
                            // Unsigned power-of-two `x % 2^k` -> `x & (2^k - 1)`
                            (MirOp::URem, _, Some(KnownVal::Int(p)))
                                if p > 1
                                    && (p as u64).is_power_of_two()
                                    && def_counts[inst.src1 as usize] == 1
                                    && use_counts[inst.src1 as usize] == 1 =>
                            {
                                if let Some(d_idx) = const_def_idx[inst.src1 as usize] {
                                    let mask = p - 1;
                                    let cty = func.insts[d_idx].ty;
                                    func.insts[d_idx] = MirInst::const_int(inst.src1, cty, mask);
                                    global_consts[inst.src1 as usize] = Some(KnownVal::Int(mask));
                                    local_consts.insert(inst.src1, KnownVal::Int(mask));
                                    inst.op = MirOp::And;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                MirOp::Cmp => {
                    let cond = MirCond::from_u16(inst.aux);
                    let lty = func.vreg_types[inst.src0 as usize];
                    if let (Some(KnownVal::Int(a)), Some(KnownVal::Int(b))) = (c0, c1) {
                        let res = eval_int_cmp(cond, lty.is_64bit(), a, b);
                        inst = MirInst::const_int(inst.dst, MirType::I32, i64::from(res));
                    } else if let (Some(KnownVal::F64(a)), Some(KnownVal::F64(b))) = (c0, c1) {
                        let res = match cond {
                            MirCond::Eq => a == b,
                            MirCond::Ne => a != b,
                            MirCond::SLt | MirCond::ULt => a < b,
                            MirCond::SLe | MirCond::ULe => a <= b,
                            MirCond::SGt | MirCond::UGt => a > b,
                            MirCond::SGe | MirCond::UGe => a >= b,
                        };
                        inst = MirInst::const_int(inst.dst, MirType::I32, i64::from(res));
                    }
                }
                _ => {}
            }

            // Record known constants / SSA copy definitions.
            if inst.dst != NO_VREG {
                local_consts.remove(&inst.dst);
                match inst.op {
                    MirOp::ConstInt => {
                        let kv = KnownVal::Int(inst.const_int_val());
                        local_consts.insert(inst.dst, kv);
                        if def_counts[inst.dst as usize] == 1 {
                            global_consts[inst.dst as usize] = Some(kv);
                        }
                    }
                    MirOp::ConstF32 => {
                        let kv = KnownVal::F32(f32::from_bits(inst.src0));
                        local_consts.insert(inst.dst, kv);
                        if def_counts[inst.dst as usize] == 1 {
                            global_consts[inst.dst as usize] = Some(kv);
                        }
                    }
                    MirOp::ConstF64 => {
                        let kv = KnownVal::F64(inst.const_f64_val());
                        local_consts.insert(inst.dst, kv);
                        if def_counts[inst.dst as usize] == 1 {
                            global_consts[inst.dst as usize] = Some(kv);
                        }
                    }
                    MirOp::Copy => {
                        if def_counts[inst.dst as usize] == 1 && def_counts[inst.src0 as usize] == 1
                        {
                            global_copies[inst.dst as usize] = Some(inst.src0);
                        }
                    }
                    _ => {}
                }
            }

            func.insts[idx] = inst;
        }
    }

    // 2b. Intra-block destination coalescing (`t = op(...); var = Copy(t)` -> `var = op(...)`)
    // when `t` is a single-def, single-use temporary of identical `MirType`!
    let mut coal_defs = vec![0u32; func.vreg_types.len()];
    let mut coal_uses = vec![0u32; func.vreg_types.len()];
    for inst in &func.insts {
        if inst.dst != NO_VREG {
            coal_defs[inst.dst as usize] += 1;
        }
        let (u_arr, u_len) = inst.inline_uses();
        for &u in &u_arr[..u_len] {
            coal_uses[u as usize] += 1;
        }
    }
    for bb in &func.blocks {
        let s = bb.start_inst as usize;
        let e = s + bb.inst_len as usize;
        let mut idx = s;
        while idx + 1 < e {
            let cur = func.insts[idx];
            let nxt = func.insts[idx + 1];
            if nxt.op == MirOp::Copy
                && cur.dst != NO_VREG
                && nxt.src0 == cur.dst
                && cur.ty == nxt.ty
                && func.vreg_types[cur.dst as usize] == func.vreg_types[nxt.dst as usize]
                && coal_defs[cur.dst as usize] == 1
                && coal_uses[cur.dst as usize] == 1
            {
                func.insts[idx].dst = nxt.dst;
                func.insts[idx + 1] = MirInst {
                    op: MirOp::Nop,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: 0,
                    src1: 0,
                };
                idx += 2;
                continue;
            }
            // Also prune trivial `v = Copy(v)` self-copies.
            if cur.op == MirOp::Copy && cur.dst == cur.src0 {
                func.insts[idx] = MirInst {
                    op: MirOp::Nop,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: 0,
                    src1: 0,
                };
            }
            idx += 1;
        }
    }

    // 3. Iterative Dead-Instruction Pruning driven by Pass 5 `(Gen, Kill)` Liveness Scan!
    for _round in 0..3 {
        let liveness = compute_mir_liveness(func, backend);
        let mut any_pruned = false;
        let mut new_blocks_insts: Vec<Vec<MirInst>> = Vec::with_capacity(func.blocks.len());

        for bb in &func.blocks {
            let s = bb.start_inst as usize;
            let e = s + bb.inst_len as usize;
            let mut kept = Vec::with_capacity(bb.inst_len as usize);
            for idx in s..e {
                let inst = func.insts[idx];
                if inst.op == MirOp::Nop {
                    any_pruned = true;
                    continue;
                }
                if !inst.has_side_effects() && inst.dst != NO_VREG {
                    let is_live_after = liveness.inst_live_out[idx].contains(inst.dst as usize);
                    if !is_live_after && inst.op != MirOp::Param {
                        any_pruned = true;
                        continue;
                    }
                }
                kept.push(inst);
            }
            new_blocks_insts.push(kept);
        }

        if !any_pruned {
            return;
        }

        // Rebuild compact instruction stream after pruning dead instructions.
        let mut flat = Vec::new();
        for (bb_idx, b_insts) in new_blocks_insts.into_iter().enumerate() {
            func.blocks[bb_idx].start_inst = flat.len() as u32;
            func.blocks[bb_idx].inst_len = b_insts.len() as u32;
            flat.extend(b_insts);
        }
        func.insts = flat;
    }
}

/// Target-independent sets for dead-instruction pruning. Kept only during the pass: a
/// later transformation (including host/device splitting) may change the instructions.
#[derive(Debug, PartialEq, Eq)]
pub struct MirLiveness {
    pub block_live_in: Vec<VRegBitSet>,
    pub block_live_out: Vec<VRegBitSet>,
    pub inst_live_out: Vec<VRegBitSet>,
}

/// Solve backward `(Gen, Kill)` dataflow over the MIR CFG, including loop backedges.
pub fn compute_mir_liveness<B: ComputeBackend>(func: &MirFunc, backend: &B) -> MirLiveness {
    let mut transfers = backend.parallel_map(func.insts.len(), |i| {
        let inst = &func.insts[i];
        let (uses, n) = inst.inline_uses();
        let defs = if inst.dst == NO_VREG {
            &[][..]
        } else {
            std::slice::from_ref(&inst.dst)
        };
        LivenessTransfer::from_uses_defs(&uses[..n], defs)
    });
    let range = |bb: &MirBlock| {
        let start = bb.start_inst as usize;
        start..start + bb.inst_len as usize
    };
    let is_pad: Vec<_> = func
        .blocks
        .iter()
        .map(|bb| bb.inst_len != 0 && func.insts[bb.start_inst as usize].op == MirOp::EhPad)
        .collect();
    let mut summaries: Vec<_> = func
        .blocks
        .iter()
        .map(|bb| backend.reduce(&transfers[range(bb)]))
        .collect();
    let mut block_live_in = vec![VRegBitSet::empty(); func.blocks.len()];
    let mut block_live_out = vec![VRegBitSet::empty(); func.blocks.len()];
    loop {
        let mut changed = false;
        for (b, bb) in func.blocks.iter().enumerate().rev() {
            let mut out = VRegBitSet::empty();
            let mut exceptional = VRegBitSet::empty();
            for &succ in &bb.succs {
                let s = succ as usize;
                out.bit_or_assign(&block_live_in[s]);
                if is_pad[s] {
                    exceptional.bit_or_assign(&block_live_in[s]);
                }
            }
            // A throwing call does not define its normal result. Generate the pad's live-in
            // at the call itself, so neither this definition nor a later one hides an older
            // value needed on unwind. Sets only grow during fixed-point iteration.
            if exceptional != VRegBitSet::empty() {
                for i in range(bb) {
                    if matches!(func.insts[i].op, MirOp::Call | MirOp::CallIndirect) {
                        transfers[i].gen_use.bit_or_assign(&exceptional);
                    }
                }
                summaries[b] = backend.reduce(&transfers[range(bb)]);
            }
            let input = summaries[b].apply(&out);
            if input != block_live_in[b] {
                block_live_in[b] = input;
                changed = true;
            }
            block_live_out[b] = out;
        }
        if !changed {
            break;
        }
    }

    // A reversed exclusive scan in the opposite monoid gives the transfer *after*
    // each instruction. Only live-out is needed to decide whether its result is dead.
    let mut inst_live_out = vec![VRegBitSet::empty(); func.insts.len()];
    for (b, bb) in func.blocks.iter().enumerate() {
        let rev: Vec<_> = transfers[range(bb)]
            .iter()
            .rev()
            .cloned()
            .map(Opposite)
            .collect();
        let suffixes = backend.exclusive_scan(&rev);
        for (i, suffix) in range(bb).rev().zip(suffixes) {
            inst_live_out[i] = suffix.0.apply(&block_live_out[b]);
        }
    }
    MirLiveness {
        block_live_in,
        block_live_out,
        inst_live_out,
    }
}

fn fold_int_binop(op: MirOp, ty: MirType, a: i64, b: i64) -> Option<i64> {
    let is32 = !ty.is_64bit();
    let wrap = |v: i64| -> i64 {
        if ty == MirType::U32 {
            (v as u32) as i64
        } else if is32 {
            (v as i32) as i64
        } else {
            v
        }
    };
    let res = match op {
        MirOp::Add => a.wrapping_add(b),
        MirOp::Sub => a.wrapping_sub(b),
        MirOp::Mul => a.wrapping_mul(b),
        MirOp::SDiv => {
            if b == 0 {
                return None;
            }
            if is32 {
                ((a as i32).wrapping_div(b as i32)) as i64
            } else {
                a.wrapping_div(b)
            }
        }
        MirOp::UDiv => {
            if b == 0 {
                return None;
            }
            if is32 {
                ((a as u32).wrapping_div(b as u32)) as i64
            } else {
                ((a as u64).wrapping_div(b as u64)) as i64
            }
        }
        MirOp::SRem => {
            if b == 0 {
                return None;
            }
            if is32 {
                ((a as i32).wrapping_rem(b as i32)) as i64
            } else {
                a.wrapping_rem(b)
            }
        }
        MirOp::URem => {
            if b == 0 {
                return None;
            }
            if is32 {
                ((a as u32).wrapping_rem(b as u32)) as i64
            } else {
                ((a as u64).wrapping_rem(b as u64)) as i64
            }
        }
        MirOp::And => a & b,
        MirOp::Or => a | b,
        MirOp::Xor => a ^ b,
        MirOp::Shl => {
            if is32 {
                a.wrapping_shl((b & 31) as u32)
            } else {
                a.wrapping_shl((b & 63) as u32)
            }
        }
        MirOp::AShr => {
            if is32 {
                ((a as i32).wrapping_shr((b & 31) as u32)) as i64
            } else {
                a.wrapping_shr((b & 63) as u32)
            }
        }
        MirOp::LShr => {
            if is32 {
                ((a as u32).wrapping_shr((b & 31) as u32)) as i64
            } else {
                ((a as u64).wrapping_shr((b & 63) as u32)) as i64
            }
        }
        _ => return None,
    };
    Some(wrap(res))
}

fn eval_int_cmp(cond: MirCond, is64: bool, a: i64, b: i64) -> bool {
    if is64 {
        match cond {
            MirCond::Eq => a == b,
            MirCond::Ne => a != b,
            MirCond::SLt => a < b,
            MirCond::SLe => a <= b,
            MirCond::SGt => a > b,
            MirCond::SGe => a >= b,
            MirCond::ULt => (a as u64) < (b as u64),
            MirCond::ULe => (a as u64) <= (b as u64),
            MirCond::UGt => (a as u64) > (b as u64),
            MirCond::UGe => (a as u64) >= (b as u64),
        }
    } else {
        match cond {
            MirCond::Eq => (a as u32) == (b as u32),
            MirCond::Ne => (a as u32) != (b as u32),
            MirCond::SLt => (a as i32) < (b as i32),
            MirCond::SLe => (a as i32) <= (b as i32),
            MirCond::SGt => (a as i32) > (b as i32),
            MirCond::SGe => (a as i32) >= (b as i32),
            MirCond::ULt => (a as u32) < (b as u32),
            MirCond::ULe => (a as u32) <= (b as u32),
            MirCond::UGt => (a as u32) > (b as u32),
            MirCond::UGe => (a as u32) >= (b as u32),
        }
    }
}

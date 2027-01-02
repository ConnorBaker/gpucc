//! Columnar Mid-Level SSA IR (`mir` Dialect), `-O2`-Style Optimizer, Pass 5 Liveness,
//! and Host / GPU Device (`gpu.module`) Module Splitter.
//!
//! Every `MirInst` is a fixed-width **16-byte `#[repr(C)]`** columnar record.

pub mod simd;

use gpucc_algebra::{ComputeBackend, INLINE_WORDS, LivenessTransfer, Opposite, VRegBitSet, align_up};
use rustc_hash::FxHashMap;

/// Execution space qualifiers supporting both host C/C++ and CUDA (`Goal 6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecSpace {
    Host,
    Device,
    HostDevice,
    GlobalKernel,
}

/// ELF symbol binding / linkage semantics for multi-TU linking (`static` vs normal vs C++ template).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SymLinkage {
    /// `static` internal linkage (`STB_LOCAL`)
    Local,
    /// External strong definition (`STB_GLOBAL`)
    Global,
    /// C++ template instantiation / `__attribute__((weak))` vague linkage (`STB_WEAK`)
    Weak,
}

/// ELF64 symbol visibility (`STV_*` stored in the low 2 bits of `Elf64_Sym::st_other`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SymVisibility {
    #[default]
    Default = 0,
    Internal = 1,
    Hidden = 2,
    Protected = 3,
}

/// GNU `__attribute__((alias("target")))` or `.symver` / `__attribute__((symver("name@VER")))`
/// symbol alias emitted into the translation unit's ELF `.symtab`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolAlias {
    pub alias_name: String,
    pub target_name: String,
    pub linkage: Option<SymLinkage>,
    pub visibility: SymVisibility,
    pub is_symver: bool,
}

/// Module-level `__attribute__((constructor[(prio)]))` or `__attribute__((destructor[(prio)]))`
/// registration emitted into `.init_array[.<prio:05>]` / `.fini_array[.<prio:05>]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InitFiniEntry {
    pub func_name: String,
    pub priority: Option<u16>,
}

/// AAPCS64 register return placement of a trivially-copyable struct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AapcsSmallRet {
    /// General `1..=16`-byte composite returned in `x0` (`1`) or `x0`+`x1` (`2`).
    Gprs(u8),
    /// Homogeneous Floating-Point Aggregate of `1..=4` `float`s returned in `s0..s[n-1]`.
    HfaF32(u8),
    /// Homogeneous Floating-Point Aggregate of `1..=4` `double`s returned in `d0..d[n-1]`.
    HfaF64(u8),
}

/// Register struct return descriptor, also used for PTX `.param` returns.
/// Larger PTX values and AAPCS64 double HFAs use the extended encoding below.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmallStructRetDesc {
    pub byte_size: u8,
    pub align_log2: u8,
    pub aapcs: AapcsSmallRet,
    pub sysv_eb0_sse: bool,
    pub sysv_eb1_sse: bool,
}

impl SmallStructRetDesc {
    #[inline]
    pub fn align(self) -> u32 {
        1u32 << self.align_log2
    }

    #[inline]
    pub fn encode_u16(self) -> u16 {
        // Bit 15 selects extended size, bit 14 distinguishes a 3/4-double
        // AAPCS64 HFA from PTX .param. Keep the high (slot) u16 intact.
        if self.byte_size > 16 {
            let hfa = matches!(self.aapcs, AapcsSmallRet::HfaF64(3 | 4));
            return 0x8000
                | (u16::from(hfa) << 14)
                | (u16::from(self.align_log2) << 8)
                | u16::from(self.byte_size);
        }
        debug_assert!(self.byte_size != 0);
        let aapcs_code: u16 = match self.aapcs {
            AapcsSmallRet::Gprs(_) => 0,
            AapcsSmallRet::HfaF32(n) => n as u16,       // 1..=4
            AapcsSmallRet::HfaF64(n) => 4 + (n as u16), // 5..=6
        };
        (self.byte_size as u16)
            | ((self.align_log2 as u16 & 0x7) << 5)
            | ((aapcs_code & 0x7) << 8)
            | (u16::from(self.sysv_eb0_sse) << 11)
            | (u16::from(self.sysv_eb1_sse) << 12)
    }

    #[inline]
    pub fn decode_u16(bits: u16) -> Self {
        if bits & 0x8000 != 0 {
            return Self {
                byte_size: bits as u8,
                align_log2: ((bits >> 8) & 0x1f) as u8,
                aapcs: if bits & 0x4000 != 0 {
                    AapcsSmallRet::HfaF64((bits as u8) / 8)
                } else {
                    AapcsSmallRet::Gprs(0)
                },
                sysv_eb0_sse: false,
                sysv_eb1_sse: false,
            };
        }
        let byte_size = (bits & 0x1F) as u8;
        let align_log2 = ((bits >> 5) & 0x7) as u8;
        let aapcs_code = (bits >> 8) & 0x7;
        let aapcs = match aapcs_code {
            1..=4 => AapcsSmallRet::HfaF32(aapcs_code as u8),
            5..=6 => AapcsSmallRet::HfaF64((aapcs_code - 4) as u8),
            _ => AapcsSmallRet::Gprs(if byte_size <= 8 { 1 } else { 2 }),
        };
        Self {
            byte_size,
            align_log2,
            aapcs,
            sysv_eb0_sse: ((bits >> 11) & 1) != 0,
            sysv_eb1_sse: ((bits >> 12) & 1) != 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlobalSectionKind {
    Data,
    Bss,
    Rodata,
    Extern,
    Tdata,
    Tbss,
    TlsExtern,
}

impl GlobalSectionKind {
    pub fn is_tls(self) -> bool {
        matches!(self, Self::Tdata | Self::Tbss | Self::TlsExtern)
    }

    pub fn is_extern(self) -> bool {
        matches!(self, Self::Extern | Self::TlsExtern)
    }
}

#[derive(Clone, Debug)]
pub struct DataReloc {
    pub offset: u64,
    pub symbol: String,
    pub addend: i64,
}

/// A laid-out object: all sizes, alignment and relocations are resolved before codegen.
#[derive(Clone, Debug)]
pub struct MirGlobalVar {
    pub name: String,
    pub linkage: SymLinkage,
    pub section: GlobalSectionKind,
    pub size: u32,
    pub align: u32,
    pub init_bytes: Vec<u8>,
    pub relocs: Vec<DataReloc>,
}

/// ELF TLS addressing model selected by codegen for a global object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlsModel {
    LocalExec,
    InitialExec,
    Descriptor,
}

/// Recover raw execution-charset bytes from a MIR string (one byte per scalar value).
pub fn string_literal_bytes(s: &str) -> Vec<u8> {
    s.chars().map(|c| c as u32 as u8).collect()
}

/// Bit-manipulation intrinsic sub-opcode packed into `MirInst::aux` for `MirOp::BitIntrinsic`.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitIntrinsicKind {
    Clz32 = 0,
    Clz64 = 1,
    Ctz32 = 2,
    Ctz64 = 3,
    Popcnt32 = 4,
    Popcnt64 = 5,
    Bswap32 = 6,
    Bswap64 = 7,
}

impl BitIntrinsicKind {
    pub fn from_u16(v: u16) -> Self {
        match v {
            0 => Self::Clz32,
            1 => Self::Clz64,
            2 => Self::Ctz32,
            3 => Self::Ctz64,
            4 => Self::Popcnt32,
            5 => Self::Popcnt64,
            6 => Self::Bswap32,
            _ => Self::Bswap64,
        }
    }

    pub fn eval_const(self, val: i64) -> i64 {
        match self {
            Self::Clz32 => (val as u32).leading_zeros() as i64,
            Self::Clz64 => (val as u64).leading_zeros() as i64,
            Self::Ctz32 => (val as u32).trailing_zeros() as i64,
            Self::Ctz64 => (val as u64).trailing_zeros() as i64,
            Self::Popcnt32 => (val as u32).count_ones() as i64,
            Self::Popcnt64 => (val as u64).count_ones() as i64,
            Self::Bswap32 => ((val as u32).swap_bytes()) as i64,
            Self::Bswap64 => ((val as u64).swap_bytes()) as i64,
        }
    }
}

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
    /// `dst = *(src0 + imm_byte_offset(src1))`; nonzero `aux` marks a volatile load.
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
        if self.op == MirOp::Load && self.aux != 0 {
            return true;
        }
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

    #[inline]
    pub fn is_call(&self) -> bool {
        matches!(self.op, MirOp::Call | MirOp::CallIndirect)
    }

    pub fn uses_and_defs(&self) -> (Vec<u32>, Vec<u32>, bool) {
        let (u_arr, u_len) = self.inline_uses();
        let uses = u_arr[..u_len].to_vec();
        let defs = if self.dst != NO_VREG {
            vec![self.dst]
        } else {
            Vec::new()
        };
        (uses, defs, self.is_call())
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
    /// Source operand constraints and explicit clobbers, in template order.
    pub output_constraints: Vec<String>,
    pub input_constraints: Vec<String>,
    pub clobbers: Vec<String>,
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
    /// `Some(desc)` for a struct returned in ABI registers or PTX `.param` memory.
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

#[derive(Clone, Debug, Default)]
pub struct MirModule {
    pub funcs: Vec<MirFunc>,
    /// Object definitions and extern declarations. `section` carries TLS storage
    /// through the host/device split, including any host asm symbol renames.
    pub globals: Vec<MirGlobalVar>,
    /// Emit a separate `.tdata.<name>` / `.tbss.<name>` for each TLS definition.
    pub data_sections: bool,
    pub externs: Vec<MirExtern>,
    pub rodata_strings: Vec<String>,
    pub const_vars: Vec<MirConstVar>,
    /// Whether host code launches kernels and therefore needs CUDA runtime stubs.
    pub has_cuda_launches: bool,
    pub init_array_funcs: Vec<String>,
    pub ctors: Vec<InitFiniEntry>,
    pub dtors: Vec<InitFiniEntry>,
    pub symbol_aliases: Vec<SymbolAlias>,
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
            has_cuda_launches: module.has_cuda_launches,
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
            has_cuda_launches: false,
            init_array_funcs: Vec::new(),
            ctors: Vec::new(),
            dtors: Vec::new(),
            symbol_aliases: Vec::new(),
            sym_visibilities: Default::default(),
            weak_externs: Default::default(),
            embedded_fatbin: None,
            unwind_tables: false,
        },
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
                        // A same-width cast can change signedness (notably for PTX comparisons).
                        if def_counts[inst.dst as usize] == 1
                            && def_counts[inst.src0 as usize] == 1
                            && func.vreg_types[inst.dst as usize]
                                == func.vreg_types[inst.src0 as usize]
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

    // 3. Prune a whole dead chain in a block in one sweep. A deletion can also
    // shrink the live-out of a predecessor (including a loop backedge), so keep
    // the three-round budget for propagation across blocks.
    let mut live = MirLiveSet::default();
    for _ in 0..3 {
        let blocks = compute_mir_block_liveness(func, backend);
        let mut kept = 0;
        for (b, bb) in func.blocks.iter_mut().enumerate() {
            live.reset(&blocks.block_live_out[b]);
            let exceptional = blocks.exceptional_live_in(b);
            let start = bb.start_inst as usize;
            let end = start + bb.inst_len as usize;
            bb.start_inst = kept;
            for inst in func.insts[start..end].iter_mut().rev() {
                if inst.op == MirOp::Nop
                    || (inst.dst != NO_VREG
                        && inst.op != MirOp::Param
                        && !inst.has_side_effects()
                        && !live.bits.contains(inst.dst as usize))
                {
                    inst.op = MirOp::Nop;
                    bb.inst_len -= 1;
                    // In particular, do not generate the uses of a dead instruction.
                    continue;
                }
                live.kill_def(inst, exceptional);
                let (uses, n) = inst.inline_uses();
                for &v in &uses[..n] {
                    live.generate(v);
                }
            }
            kept += bb.inst_len;
        }
        if kept as usize == func.insts.len() {
            break;
        }
        // Blocks partition the flat instruction stream in declaration order.
        func.insts.retain(|inst| inst.op != MirOp::Nop);
    }
}

/// Mutable finite liveness set for a backward MIR sweep. Keep trailing zero
/// words until a block boundary: `VRegBitSet::clear_bit` and `set` normally
/// canonicalize after each update. Alternating a high-numbered temporary and
/// a low-numbered one would otherwise repeatedly trim and zero-fill the entire
/// overflow buffer. Neither membership nor enumeration depends on trimming.
#[derive(Default)]
pub struct MirLiveSet {
    bits: VRegBitSet,
}

impl MirLiveSet {
    #[inline]
    pub fn bits(&self) -> &VRegBitSet {
        &self.bits
    }

    /// Reuse the scratch allocation across blocks, including after an empty one.
    #[inline]
    pub fn reset(&mut self, out: &VRegBitSet) {
        debug_assert_eq!(out.tail_fill, 0);
        self.bits.inline = out.inline;
        self.bits.overflow.clone_from(&out.overflow);
    }

    #[inline]
    pub fn generate(&mut self, v: u32) {
        let word = v as usize / 64;
        if word >= INLINE_WORDS
            && let Some(w) = self.bits.overflow.get_mut(word - INLINE_WORDS)
        {
            *w |= 1 << (v % 64);
        } else {
            // Inline, or growing to a new high word (so no trimming).
            self.bits.set(v as usize);
        }
    }

    /// First half of a backward transfer. At a call the resulting set is
    /// exactly the values requiring preservation, before adding operand uses.
    #[inline]
    pub fn kill_def(&mut self, inst: &MirInst, exceptional: Option<&VRegBitSet>) {
        let v = inst.dst;
        if v != NO_VREG {
            let word = v as usize / 64;
            if word < INLINE_WORDS {
                self.bits.clear_bit(v as usize);
            } else if let Some(w) = self.bits.overflow.get_mut(word - INLINE_WORDS) {
                *w &= !(1 << (v % 64));
            }
        }
        if inst.is_call()
            && let Some(pad) = exceptional
        {
            // A throwing call does not define its normal result.
            self.bits.bit_or_assign(pad);
        }
    }
}

/// Block-only dataflow for clients that can consume instruction liveness in
/// reverse order. Unlike [`MirLiveness`], no instruction-sized bitset arrays.
pub struct MirBlockLiveness {
    pub block_summaries: Vec<LivenessTransfer>,
    pub block_is_eh_pad: Vec<bool>,
    pub block_live_in: Vec<VRegBitSet>,
    pub block_live_out: Vec<VRegBitSet>,
    // Empty for functions without landing pads.
    throwing: Vec<Option<ThrowingBlock>>,
}

struct ThrowingBlock {
    before_first_call: VRegBitSet,
    exceptional: VRegBitSet,
}

impl MirBlockLiveness {
    /// Union of landing-pad live-ins to inject *after* killing the normal
    /// call result in a backward sweep. None for non-throwing blocks.
    #[inline]
    pub fn exceptional_live_in(&self, b: usize) -> Option<&VRegBitSet> {
        Some(&self.throwing.get(b)?.as_ref()?.exceptional)
    }
}

/// Solve the same backward equations as [`compute_mir_liveness`], using one
/// (gen, kill) pair per block, shared by dead-code elimination and host codegen.
pub fn compute_mir_block_liveness<B: ComputeBackend>(
    func: &MirFunc,
    backend: &B,
) -> MirBlockLiveness {
    let n = func.blocks.len();
    let instructions = |bb: &MirBlock| {
        let start = bb.start_inst as usize;
        &func.insts[start..start + bb.inst_len as usize]
    };
    let block_is_eh_pad: Vec<_> = func
        .blocks
        .iter()
        .map(|bb| bb.inst_len != 0 && func.insts[bb.start_inst as usize].op == MirOp::EhPad)
        .collect();
    let block_summaries = backend.parallel_map(n, |b| {
        let mut gen_use = MirLiveSet::default();
        let mut kill_def = VRegBitSet::empty();
        for inst in instructions(&func.blocks[b]).iter().rev() {
            if inst.dst != NO_VREG {
                kill_def.set(inst.dst as usize);
                gen_use.kill_def(inst, None);
            }
            let (uses, count) = inst.inline_uses();
            for &v in &uses[..count] {
                gen_use.generate(v);
            }
        }
        while gen_use.bits.overflow.last() == Some(&0) {
            gen_use.bits.overflow.pop();
        }
        LivenessTransfer::from_bitsets(gen_use.bits, kill_def)
    });

    // Every call in a block unwinds to the same set E of pad inputs. Each
    // exclusive call prefix contributes gen_prefix | (E - kill_prefix). The
    // full block gen already contains every prefix gen, and prefix kills only
    // grow. Thus only the kills strictly before the FIRST call are needed to
    // solve block entry, even when a call itself redefines a pad-live vreg.
    let mut throwing = Vec::new();
    if block_is_eh_pad.contains(&true) {
        throwing.resize_with(n, || None);
        for (b, bb) in func.blocks.iter().enumerate() {
            if !bb
                .succs
                .iter()
                .any(|&s| block_is_eh_pad.get(s as usize) == Some(&true))
            {
                continue;
            }
            let mut before_first_call = VRegBitSet::empty();
            for inst in instructions(bb) {
                if inst.is_call() {
                    throwing[b] = Some(ThrowingBlock {
                        before_first_call,
                        exceptional: VRegBitSet::empty(),
                    });
                    break;
                }
                if inst.dst != NO_VREG {
                    before_first_call.set(inst.dst as usize);
                }
            }
        }
    }

    let mut block_live_in = vec![VRegBitSet::empty(); n];
    let mut block_live_out = vec![VRegBitSet::empty(); n];
    loop {
        let mut changed = false;
        for (b, bb) in func.blocks.iter().enumerate().rev() {
            // Inputs grow monotonically, so these unions can accumulate in place.
            let out = &mut block_live_out[b];
            let mut calls = throwing.get_mut(b).and_then(Option::as_mut);
            for &succ in &bb.succs {
                let s = succ as usize;
                let Some(input) = block_live_in.get(s) else {
                    continue;
                };
                out.bit_or_assign(input);
                if block_is_eh_pad[s]
                    && let Some(eh) = &mut calls
                {
                    eh.exceptional.bit_or_assign(input);
                }
            }
            let mut input = block_summaries[b].apply(out);
            if let Some(eh) = calls {
                input = input.or_with_and_not(&eh.exceptional, &eh.before_first_call);
            }
            if block_live_in[b] != input {
                block_live_in[b] = input;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    MirBlockLiveness {
        block_summaries,
        block_is_eh_pad,
        block_live_in,
        block_live_out,
        throwing,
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

//! Unified C11/C23, C++17/20, GNU & CUDA Columnar Type & Record-Layout Algebra ([`CirTypeTable`]).
//!
//! Combines `O(1)` hash-consed type interning (`FxHashMap<CirType, CirTypeId>`) with a single
//! authoritative record-layout engine powered by [`gpucc_algebra::AffineAlign`] covering:
//! - C `struct` / `union` and Itanium C++ `class` / `struct` (primary & secondary base
//!   subobjects, `vptr` at offset `0`, Empty-Base Optimization with duplicate-subobject conflict
//!   resolution, and non-POD base tail-padding reuse),
//! - Normal storage-unit bitfields and `packed` bit-granular bitfields
//!   (`(byte_offset, bit_offset_in_byte, bit_width, packed_byte_span)`),
//! - C99/C11 flexible array members (`T tail[]`),
//! - GNU `__attribute__((aligned(N)))` (including under-aligned scalar typedefs such as
//!   `typedef uint16_t u16_unaligned __attribute__((aligned(1)))`) vs ISO C11/C++11 `alignas(N)`
//!   (which rejects weakening natural alignment), and
//! - Combined `packed` + `aligned(N)` records (`struct __attribute__((packed, aligned(8)))`).

use gpucc_algebra::{AffineAlign, ComputeBackend, SequentialBackend, align_up_u64};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Interned `O(1)`-comparable type handle inside a [`CirTypeTable`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CirTypeId(pub u32);

impl CirTypeId {
    /// Sentinel value for untyped syntax nodes prior to bidirectional type synthesis.
    pub const UNKNOWN: Self = Self(u32::MAX);

    #[inline]
    pub const fn is_known(self) -> bool {
        self.0 != u32::MAX
    }
}

/// Interned record (`struct`, `class`, or `union`) identifier inside [`CirTypeTable`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RecordId(pub u32);

/// Interned `enum` / `enum class` identifier inside [`CirTypeTable`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EnumId(pub u32);

/// Hash-consed function signature identifier inside [`CirTypeTable`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FuncSigId(pub u32);

/// Target memory / execution address space for pointers and variables (C / CUDA / SPIR-V / PTX).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AddrSpace {
    #[default]
    Default,
    /// CUDA `__device__` / PTX `.global` memory.
    Global,
    /// CUDA `__shared__` / PTX `.shared` CTA memory.
    Shared,
    /// CUDA `__constant__` / PTX `.const` memory.
    Constant,
    /// Thread-private local memory (PTX `.local`).
    Local,
    /// Kernel parameter buffer space (PTX `.param`).
    Param,
}

/// Bitmask of C/C++ `const`, `volatile`, `restrict`, and `_Atomic` qualifiers.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TypeQuals(pub u8);

impl TypeQuals {
    pub const NONE: Self = Self(0);
    pub const CONST: Self = Self(1 << 0);
    pub const VOLATILE: Self = Self(1 << 1);
    pub const RESTRICT: Self = Self(1 << 2);
    pub const ATOMIC: Self = Self(1 << 3);

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn is_const(self) -> bool {
        (self.0 & Self::CONST.0) != 0
    }

    #[inline]
    pub const fn is_volatile(self) -> bool {
        (self.0 & Self::VOLATILE.0) != 0
    }

    #[inline]
    pub const fn is_restrict(self) -> bool {
        (self.0 & Self::RESTRICT.0) != 0
    }

    #[inline]
    pub const fn is_atomic(self) -> bool {
        (self.0 & Self::ATOMIC.0) != 0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }
}

/// Floating-point representation format disambiguating equal bit-widths (e.g. `fp16` vs `bf16`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FloatFormat {
    /// IEEE 754 binary formats: `16` (`fp16`), `32` (`binary32`), `64` (`binary64`), `128` (`binary128`).
    #[default]
    Ieee,
    /// Brain floating-point 16-bit (`__bf16` / `__nv_bfloat16`, `bits == 16`).
    BFloat16,
    /// x86-64 System V 80-bit x87 extended precision (`bits == 80`, stored in 16 bytes aligned to 16).
    X87Extended,
}

/// Explicit alignment specifier distinguishing GNU `__attribute__((aligned(N)))` from ISO `alignas(N)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AlignSpec {
    /// GNU `__attribute__((aligned(N)))`:
    /// - On a `typedef`, overrides alignment upward OR downward (`aligned(1)` on `uint16_t`).
    /// - On a `struct`/`union` or field without `packed`, only increases alignment (`max(nat, N)`).
    /// - Combined with `packed`, sets alignment to `N`.
    GnuAligned(u32),
    /// ISO C11 `_Alignas(N)` / C++11 `alignas(N)`: strictly forbids weakening natural alignment (`N < nat` is an error).
    IsoAlignas(u32),
}

impl AlignSpec {
    #[inline]
    pub const fn bytes(self) -> u32 {
        match self {
            Self::GnuAligned(n) | Self::IsoAlignas(n) => n,
        }
    }
}

/// Target data-model parameters governing fundamental layout details.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetLayoutConfig {
    /// Pointer width in bytes (`8` for LP64 targets).
    pub pointer_bytes: u32,
    /// Whether plain `char` is unsigned (`true` on AArch64 AAPCS64, `false` on x86-64 SysV & NVPTX).
    pub char_is_unsigned: bool,
    /// Bit-width and format of `long double` (`(128, Ieee)` on AAPCS64, `(80, X87Extended)` on SysV, `(64, Ieee)` on NVPTX).
    pub long_double: (u16, FloatFormat),
    /// Whether unnamed non-zero-width bitfields contribute their storage-unit alignment to the enclosing record
    /// (`true` per AAPCS64 §8.1.8.2; `false` per SysV AMD64 §3.1.2).
    pub unnamed_bitfield_affects_align: bool,
    /// Whether zero-width bitfields (`int : 0;`) contribute their storage-unit alignment to the enclosing record
    /// (`true` per AAPCS64 §8.1.8.2; `false` per SysV AMD64 §3.1.2).
    pub zero_width_bitfield_affects_align: bool,
    /// Largest integer alignment used for an oversized C++ bitfield (Itanium §2.4).
    pub max_wide_bitfield_align: u32,
}

impl TargetLayoutConfig {
    /// AArch64 Linux AAPCS64 LP64 layout configuration.
    #[inline]
    pub const fn aapcs64() -> Self {
        Self {
            pointer_bytes: 8,
            char_is_unsigned: true,
            long_double: (128, FloatFormat::Ieee),
            unnamed_bitfield_affects_align: true,
            zero_width_bitfield_affects_align: true,
            max_wide_bitfield_align: 16,
        }
    }

    /// x86-64 Linux System V AMD64 LP64 layout configuration.
    #[inline]
    pub const fn sysv_amd64() -> Self {
        Self {
            pointer_bytes: 8,
            char_is_unsigned: false,
            long_double: (80, FloatFormat::X87Extended),
            unnamed_bitfield_affects_align: false,
            zero_width_bitfield_affects_align: false,
            max_wide_bitfield_align: 8,
        }
    }

    /// NVIDIA 64-bit NVPTX device layout configuration.
    #[inline]
    pub const fn nvptx64() -> Self {
        Self {
            pointer_bytes: 8,
            char_is_unsigned: false,
            long_double: (64, FloatFormat::Ieee),
            unnamed_bitfield_affects_align: false,
            zero_width_bitfield_affects_align: false,
            max_wide_bitfield_align: 8,
        }
    }
}

impl Default for TargetLayoutConfig {
    fn default() -> Self {
        Self::sysv_amd64()
    }
}

/// Errors diagnosed by the type & record-layout engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutError {
    InvalidAlignmentPowerOfTwo(u32),
    IsoAlignasWeakensNaturalAlign {
        requested: u32,
        natural: u32,
    },
    InvalidComplexFormat {
        elem_bits: u16,
        format: FloatFormat,
    },
    IncompleteMemberType(CirTypeId),
    IncompleteBaseRecord(RecordId),
    DuplicateBaseRecord(RecordId),
    UnionCannotHaveBases,
    UnionCannotBePolymorphic,
    TransparentUnionRequiresNonEmptyUnion,
    TransparentUnionSizeMismatch {
        member_index: u32,
        expected: u64,
        actual: u64,
    },
    FlexibleArrayNotLastMember,
    FlexibleArrayInUnion,
    FlexibleArrayInAggregate(CirTypeId),
    NamedZeroWidthBitfield,
    BitfieldInvalidWidth { bit_width: u16, storage_bits: u16 },
    BitfieldNonIntegralType(CirTypeId),
    OverAlignedArrayElement {
        elem_size: u64,
        elem_align: u32,
    },
}

impl core::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidAlignmentPowerOfTwo(n) => {
                write!(f, "requested alignment `{n}` is not a positive power of two")
            }
            Self::IsoAlignasWeakensNaturalAlign { requested, natural } => write!(
                f,
                "ISO `alignas({requested})` cannot weaken natural alignment `{natural}`"
            ),
            Self::InvalidComplexFormat { elem_bits, format } => {
                write!(
                    f,
                    "unsupported `_Complex` element: {elem_bits}-bit {format:?}"
                )
            }
            Self::IncompleteMemberType(ty) => {
                write!(f, "record member has incomplete type `{ty:?}`")
            }
            Self::IncompleteBaseRecord(rid) => {
                write!(f, "base class `{rid:?}` is incomplete")
            }
            Self::DuplicateBaseRecord(rid) => write!(f, "duplicate direct base class `{rid:?}`"),
            Self::UnionCannotHaveBases => write!(f, "a `union` cannot inherit from base classes"),
            Self::UnionCannotBePolymorphic => {
                write!(f, "a `union` cannot declare virtual functions")
            }
            Self::TransparentUnionRequiresNonEmptyUnion => {
                write!(f, "`transparent_union` requires a non-empty union")
            }
            Self::TransparentUnionSizeMismatch {
                member_index,
                expected,
                actual,
            } => write!(
                f,
                "`transparent_union` member {member_index} has size {actual}, expected {expected} bytes"
            ),
            Self::FlexibleArrayNotLastMember => {
                write!(f, "flexible array member must be the final field of a non-empty struct")
            }
            Self::FlexibleArrayInUnion => {
                write!(f, "flexible array member is not permitted directly inside a union")
            }
            Self::FlexibleArrayInAggregate(ty) => write!(
                f,
                "type `{ty:?}` contains a flexible array and cannot be an array element or structure member"
            ),
            Self::NamedZeroWidthBitfield => write!(f, "a zero-width bitfield must be unnamed"),
            Self::BitfieldInvalidWidth {
                bit_width,
                storage_bits,
            } => write!(
                f,
                "bitfield width `{bit_width}` exceeds storage type width `{storage_bits}`"
            ),
            Self::BitfieldNonIntegralType(ty) => {
                write!(f, "bitfield storage type `{ty:?}` is not an integral or enum type")
            }
            Self::OverAlignedArrayElement {
                elem_size,
                elem_align,
            } => write!(
                f,
                "size of array element (`{elem_size}` bytes) is not a multiple of its alignment (`{elem_align}` bytes)"
            ),
        }
    }
}

impl std::error::Error for LayoutError {}

/// Canonical hash-consed C / C++ / CUDA `CIR` type representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CirType {
    Void,
    Bool,
    /// Fixed-width signed or unsigned integer (`8`, `16`, `32`, `64`, `128`).
    Int {
        bits: u16,
        signed: bool,
    },
    /// Floating-point scalar (`16` `fp16`/`bf16`, `32` `f32`, `64` `f64`, `80` `x87`, `128` `binary128`).
    Float {
        bits: u16,
        format: FloatFormat,
    },
    /// C99 `_Complex`: two consecutive objects of the corresponding real type,
    /// real part first (C11 §6.2.5p13). `elem_bits` is precision, not storage size.
    Complex {
        elem_bits: u16,
        format: FloatFormat,
    },
    /// C++11 `std::nullptr_t` / C23 `nullptr_t`.
    NullPtr,
    /// Typed pointer with CUDA/SPIR-V address space and pointer-level cvr/atomic qualifiers.
    Ptr {
        pointee: CirTypeId,
        addr_space: AddrSpace,
        quals: TypeQuals,
    },
    /// C++ lvalue (`T&`, `is_rvalue == false`) or rvalue (`T&&`, `is_rvalue == true`) reference.
    Ref {
        referent: CirTypeId,
        is_rvalue: bool,
    },
    /// Fixed-size (`Some(N)`, including `Some(0)` GNU zero-length) or incomplete/flexible (`None`) array.
    Array {
        elem: CirTypeId,
        len: Option<u64>,
    },
    /// GNU `vector_size` / Clang `ext_vector_type` / CUDA SIMD short vector (`64`-bit, `128`-bit, etc.).
    Vector {
        elem: CirTypeId,
        lanes: u16,
    },
    /// `struct`, `class`, or `union`.
    Record(RecordId),
    /// C or C++ `enum` / `enum class`.
    Enum(EnumId),
    /// Function signature `R(Args..., ...)`.
    Func(FuncSigId),
    /// Itanium C++ pointer-to-data-member `T Class::*` (`ptrdiff_t`, 8 bytes on LP64).
    MemberDataPtr {
        class: RecordId,
        member: CirTypeId,
    },
    /// Itanium C++ pointer-to-member-function `R (Class::*)(Args...)` (`{ ptr, adj }`, 16 bytes on LP64).
    MemberFuncPtr {
        class: RecordId,
        sig: FuncSigId,
    },
    /// Canonical cvr-qualified and/or alignment-overridden type (e.g. `const T` or GCC
    /// `typedef uint16_t u16_unaligned __attribute__((aligned(1)))`).
    ///
    /// Canonicalization invariant: `base` is never another `Qualified`, and at least one of
    /// `!quals.is_empty()` or `align_override.is_some()` holds.
    Qualified {
        base: CirTypeId,
        quals: TypeQuals,
        align_override: Option<u32>,
    },
}

/// Hash-consed function type signature.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FuncSig {
    pub ret_ty: CirTypeId,
    pub params: Vec<CirTypeId>,
    pub is_variadic: bool,
}

/// C / C++ enumeration definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnumDef {
    pub name: Option<String>,
    pub underlying_ty: CirTypeId,
    pub is_scoped: bool,
    pub enumerators: Vec<(String, i128)>,
}

/// Record flavor distinguishing C `struct`/`union` from C++ `class`/`struct` and `union`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RecordKind {
    /// C `struct` (empty struct has GNU size `0`).
    CStruct,
    /// C `union`.
    CUnion,
    /// C++ `struct` or `class` (empty class has size `1`, eligible for EBO and SysV `NO_CLASS`).
    CxxClass,
    /// C++ `union`.
    CxxUnion,
}

impl RecordKind {
    #[inline]
    pub const fn is_union(self) -> bool {
        matches!(self, Self::CUnion | Self::CxxUnion)
    }

    #[inline]
    pub const fn is_cxx(self) -> bool {
        matches!(self, Self::CxxClass | Self::CxxUnion)
    }
}

/// C++ special-member properties relevant to Itanium record layout and calling-convention ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RecordSpecialMembers {
    pub has_nontrivial_copy_ctor: bool,
    pub has_nontrivial_move_ctor: bool,
    pub has_nontrivial_dtor: bool,
    /// Whether this record is "POD for the purpose of layout" under Itanium C++ ABI §2.2
    /// (`true` reserves `total_size`; otherwise a derived class uses `non_virtual_size`,
    /// which excludes tail padding and virtual bases). Set this to `false` for
    /// non-POD properties not represented in `RecordSpec`, e.g. a user-provided
    /// default constructor. Dynamic classes are recognized automatically.
    pub is_pod_for_layout: bool,
}

impl Default for RecordSpecialMembers {
    fn default() -> Self {
        Self::trivial_pod()
    }
}

impl RecordSpecialMembers {
    #[inline]
    pub const fn trivial_pod() -> Self {
        Self {
            has_nontrivial_copy_ctor: false,
            has_nontrivial_move_ctor: false,
            has_nontrivial_dtor: false,
            is_pod_for_layout: true,
        }
    }

    #[inline]
    pub const fn trivial_non_pod() -> Self {
        Self {
            has_nontrivial_copy_ctor: false,
            has_nontrivial_move_ctor: false,
            has_nontrivial_dtor: false,
            is_pod_for_layout: false,
        }
    }

    #[inline]
    pub const fn nontrivial_copy_or_dtor() -> Self {
        Self {
            has_nontrivial_copy_ctor: true,
            has_nontrivial_move_ctor: false,
            has_nontrivial_dtor: true,
            is_pod_for_layout: false,
        }
    }

    /// True iff Itanium C++ ABI §3.1.1 / §3.1.3 requires passing and returning this record via
    /// invisible reference (`IndirectByRef` / `IndirectSret`).
    #[inline]
    pub const fn is_nontrivial_for_calls(self) -> bool {
        self.has_nontrivial_copy_ctor || self.has_nontrivial_move_ctor || self.has_nontrivial_dtor
    }
}

/// Base class specification for C++ `RecordKind::CxxClass`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseSpec {
    pub record: RecordId,
    pub is_virtual: bool,
}

/// Declarative input member specification for the unified record-layout engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordMemberSpec {
    Field {
        name: Option<String>,
        ty: CirTypeId,
        packed: bool,
        align: Option<AlignSpec>,
    },
    Bitfield {
        name: Option<String>,
        storage_ty: CirTypeId,
        bit_width: u16,
        packed: bool,
        align: Option<AlignSpec>,
    },
}

impl RecordMemberSpec {
    #[inline]
    pub fn field(name: impl Into<String>, ty: CirTypeId) -> Self {
        Self::Field {
            name: Some(name.into()),
            ty,
            packed: false,
            align: None,
        }
    }

    #[inline]
    pub fn bitfield(name: Option<&str>, storage_ty: CirTypeId, bit_width: u16) -> Self {
        Self::Bitfield {
            name: name.map(str::to_owned),
            storage_ty,
            bit_width,
            packed: false,
            align: None,
        }
    }
}

/// Complete declarative specification for completing or registering a `RecordDef`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordSpec {
    pub name: Option<String>,
    pub kind: RecordKind,
    /// GNU `transparent_union`: ordinary union layout and return, first-member parameter ABI.
    pub is_transparent_union: bool,
    pub bases: Vec<BaseSpec>,
    pub members: Vec<RecordMemberSpec>,
    pub packed: bool,
    pub align: Option<AlignSpec>,
    pub declares_virtual: bool,
    pub special_members: RecordSpecialMembers,
}

impl RecordSpec {
    pub fn c_struct(name: Option<&str>, members: Vec<RecordMemberSpec>) -> Self {
        Self {
            name: name.map(str::to_owned),
            kind: RecordKind::CStruct,
            is_transparent_union: false,
            bases: Vec::new(),
            members,
            packed: false,
            align: None,
            declares_virtual: false,
            special_members: RecordSpecialMembers::trivial_pod(),
        }
    }

    pub fn c_union(name: Option<&str>, members: Vec<RecordMemberSpec>) -> Self {
        Self {
            name: name.map(str::to_owned),
            kind: RecordKind::CUnion,
            is_transparent_union: false,
            bases: Vec::new(),
            members,
            packed: false,
            align: None,
            declares_virtual: false,
            special_members: RecordSpecialMembers::trivial_pod(),
        }
    }

    pub fn cxx_class(
        name: Option<&str>,
        bases: Vec<BaseSpec>,
        members: Vec<RecordMemberSpec>,
    ) -> Self {
        let is_pod = bases.is_empty();
        Self {
            name: name.map(str::to_owned),
            kind: RecordKind::CxxClass,
            is_transparent_union: false,
            bases,
            members,
            packed: false,
            align: None,
            declares_virtual: false,
            special_members: if is_pod {
                RecordSpecialMembers::trivial_pod()
            } else {
                RecordSpecialMembers::trivial_non_pod()
            },
        }
    }
}

/// Source-order member reference indexing into `RecordLayout::fields` or `RecordLayout::bitfields`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordMemberIndex {
    Field(u32),
    Bitfield(u32),
}

/// Computed byte-aligned field (or flexible array member) layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldLayout {
    pub name: Option<String>,
    pub ty: CirTypeId,
    pub byte_offset: u64,
    pub size: u64,
    pub effective_align: u32,
    pub is_flexible_array: bool,
    /// True if `byte_offset` is not divisible by `ty`'s natural leaf alignment, or `ty` itself contains unaligned fields.
    pub is_unaligned: bool,
}

/// Computed bitfield layout covering both standard storage-unit and `packed` bit-granular bitfields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitfieldLayout {
    pub name: Option<String>,
    pub storage_ty: CirTypeId,
    /// Storage-unit byte offset (for normal bitfields) or starting LSB byte offset (for `packed` bitfields).
    pub byte_offset: u64,
    /// Bit offset within the storage unit starting at `byte_offset`.
    pub bit_offset_in_unit: u16,
    /// Exact byte offset containing the least-significant bit of this bitfield (`byte_offset + bit_offset_in_unit / 8`).
    pub lsb_byte_offset: u64,
    /// Bit offset (`0..8`) within `lsb_byte_offset`.
    pub bit_offset_in_byte: u8,
    pub bit_width: u16,
    /// Exact byte span touched from `lsb_byte_offset` (`(bit_offset_in_byte + bit_width).div_ceil(8)`) for `packed` bitfields,
    /// or storage-unit byte width (`1 | 2 | 4 | 8 | 16`) for normal bitfields.
    pub packed_byte_span: u8,
    pub is_packed: bool,
    /// Whether the full allocation unit stays within this bitfield run and its
    /// padding, without touching another C11 memory location.
    pub storage_unit_isolated: bool,
    pub is_signed: bool,
    pub is_bool: bool,
}

/// Computed C++ base subobject placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseSubobjectLayout {
    pub record: RecordId,
    pub byte_offset: u64,
    pub is_primary: bool,
    pub is_empty_optimized: bool,
    pub is_virtual: bool,
}

/// Authoritative computed layout for a complete `struct`, `class`, or `union`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordLayout {
    /// Occupied bytes before final tail padding (`0` for empty C++ classes). For a POD
    /// base, Itanium §2.2 reserves the full `total_size` even if this value is smaller.
    pub data_size: u64,
    /// Itanium §2.4 `nvsize` and `nvalign`: extent and alignment when embedded as a
    /// non-empty base, excluding virtual bases allocated by the most-derived class.
    pub non_virtual_size: u64,
    pub non_virtual_align: u32,
    /// `sizeof(T)`: aligned total byte size (at least `1` for C++ classes, `0` for empty GNU C structs).
    pub total_size: u64,
    /// `_Alignof(T)` (power of two `>= 1`).
    pub align: u32,
    /// Maximum top-level member alignment before a record-wide alignment override
    /// (AAPCS64 §5.9 natural alignment of a composite).
    pub member_align: u32,
    /// Maximum natural alignment across all non-bitfield scalar leaves inside this record.
    pub max_natural_leaf_align: u32,
    /// Closed-form [`AffineAlign`] monoid transfer function `x -> align_up(x, align) + total_size`.
    pub affine_monoid: AffineAlign,
    /// `Some(0)` for dynamic classes (own `vptr` or shared primary base `vptr`).
    pub vptr_offset: Option<u64>,
    pub introduces_own_vptr: bool,
    /// Direct bases, indexed in declaration order.
    pub bases: Vec<BaseSubobjectLayout>,
    /// All virtual bases in inheritance graph order, each at its complete-object offset.
    pub virtual_bases: Vec<BaseSubobjectLayout>,
    pub fields: Vec<FieldLayout>,
    pub bitfields: Vec<BitfieldLayout>,
    pub member_order: Vec<RecordMemberIndex>,
    /// Direct flexible array member, or a union containing such a record.
    pub has_flexible_array: bool,
    /// True iff at least one non-bitfield member (directly or transitively) resides at a non-naturally-aligned offset.
    pub has_unaligned_fields: bool,
    /// C++ class with no nonempty bases, data members, vptr, or nonzero bitfields.
    /// Its size can exceed one byte due to alignment or empty-base conflicts.
    pub is_empty_cxx_record: bool,
    /// Placed empty C++ subobjects `(RecordId, byte_offset)` used for Itanium EBO conflict detection.
    pub empty_subobject_offsets: Vec<(RecordId, u64)>,
    /// Prefix of `empty_subobject_offsets` belonging to the non-virtual part.
    pub non_virtual_empty_count: usize,
}

impl RecordLayout {
    /// Type at a source-order index into `member_order`, including bitfields.
    pub fn member_type(&self, index: usize) -> Option<CirTypeId> {
        Some(match *self.member_order.get(index)? {
            RecordMemberIndex::Field(i) => self.fields[i as usize].ty,
            RecordMemberIndex::Bitfield(i) => self.bitfields[i as usize].storage_ty,
        })
    }
}

/// The location of an indirect primary is relative to its first owner in graph
/// order, not necessarily the first base allocated. A virtual owner may even
/// follow its primary in the list of bases.
#[derive(Clone, Copy)]
enum BaseRoot {
    Direct(usize),
    Virtual(RecordId),
}

#[derive(Default)]
struct VirtualBaseGraph {
    order: Vec<RecordId>,
    owners: FxHashMap<RecordId, (BaseRoot, u64)>,
}

impl VirtualBaseGraph {
    fn visit(&mut self, types: &CirTypeTable, id: RecordId, root: BaseRoot, rel: u64) {
        let l = types.record_layout(id).unwrap();
        if l.virtual_bases.is_empty() {
            return;
        }
        if let Some(primary) = l.virtual_bases.iter().find(|v| v.is_primary) {
            self.owners.entry(primary.record).or_insert((root, rel));
        }
        for b in &l.bases {
            if b.is_virtual {
                self.visit_virtual(types, b.record);
            } else {
                self.visit(types, b.record, root, rel + b.byte_offset);
            }
        }
    }

    fn visit_virtual(&mut self, types: &CirTypeTable, id: RecordId) {
        if !self.order.contains(&id) {
            self.order.push(id);
            self.visit(types, id, BaseRoot::Virtual(id), 0);
        }
    }

    fn offset(
        &self,
        mut id: RecordId,
        direct: &[Option<BaseSubobjectLayout>],
        offsets: &FxHashMap<RecordId, u64>,
    ) -> u64 {
        let mut off = 0;
        loop {
            if let Some(&absolute) = offsets.get(&id) {
                return off + absolute;
            }
            let (owner, rel) = self.owners[&id];
            off += rel;
            match owner {
                BaseRoot::Direct(index) => return off + direct[index].unwrap().byte_offset,
                BaseRoot::Virtual(parent) => id = parent,
            }
        }
    }
}

/// Placement state shared by the non-virtual and virtual base allocation phases.
#[derive(Default)]
struct Placement {
    bit_cursor: u64,
    align: u32,
    leaf_align: u32,
    unaligned: bool,
    empty: Vec<(RecordId, u64)>,
    empty_extent: u64,
}

impl Placement {
    fn conflicts(&self, offset: u64, components: &[(RecordId, u64)]) -> bool {
        components
            .iter()
            .any(|&(r, rel)| self.empty.contains(&(r, offset + rel)))
    }

    fn place(
        &mut self,
        record: RecordId,
        layout: &RecordLayout,
        is_primary: bool,
        is_virtual: bool,
    ) -> BaseSubobjectLayout {
        let align = layout.non_virtual_align;
        let empty = layout.is_empty_cxx_record;
        let components = &layout.empty_subobject_offsets[..layout.non_virtual_empty_count];
        let conflicts = |offset| {
            (empty && self.empty.contains(&(record, offset))) || self.conflicts(offset, components)
        };
        let mut offset = 0;
        if !empty || conflicts(0) {
            offset = align_up_u64(self.bit_cursor.div_ceil(8), u64::from(align));
            while conflicts(offset) {
                offset += u64::from(align);
            }
        }
        self.align = self.align.max(align);
        self.leaf_align = self.leaf_align.max(layout.max_natural_leaf_align);
        if empty {
            // An empty base contributes to sizeof but *never* advances dsize,
            // including when a same-type conflict forced a nonzero address.
            self.empty.push((record, offset));
            self.empty_extent = self.empty_extent.max(offset + layout.non_virtual_size);
        } else {
            self.unaligned |= layout.has_unaligned_fields
                || !offset.is_multiple_of(u64::from(layout.max_natural_leaf_align));
            self.bit_cursor = (offset + layout.non_virtual_size) * 8;
        }
        self.empty
            .extend(components.iter().map(|&(r, rel)| (r, offset + rel)));
        BaseSubobjectLayout {
            record,
            byte_offset: offset,
            is_primary,
            is_empty_optimized: empty,
            is_virtual,
        }
    }
}

/// Stored record definition (either forward-declared incomplete or completed with [`RecordLayout`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordDef {
    pub name: Option<String>,
    pub kind: RecordKind,
    /// GNU `transparent_union`: ordinary union layout and return, first-member parameter ABI.
    pub is_transparent_union: bool,
    pub special_members: RecordSpecialMembers,
    /// True if this record or any base/field transitively has non-trivial copy/move/dtor for ABI calls.
    pub has_nontrivial_copy_or_dtor: bool,
    pub layout: Option<RecordLayout>,
}

impl RecordDef {
    #[inline]
    pub const fn is_complete(&self) -> bool {
        self.layout.is_some()
    }

    #[inline]
    pub fn is_polymorphic(&self) -> bool {
        self.layout
            .as_ref()
            .is_some_and(|l| l.vptr_offset.is_some())
    }
}

/// Columnar hash-consed C/C++/CUDA type & record-layout table.
/// Clones share the immutable columns until an insertion or record definition.
/// Thus isolated nanopasses can use the regular interning API without copying
/// every layout and function signature into every worker.
#[derive(Clone, Debug)]
pub struct CirTypeTable {
    config: TargetLayoutConfig,
    data: Arc<TypeData>,
}

#[derive(Clone, Debug, Default)]
struct TypeData {
    types: Vec<CirType>,
    intern_map: FxHashMap<CirType, CirTypeId>,
    // A variable extent has no static byte size but is not a GNU [0]
    // array. Keep its canonical ID distinct, keyed by element type only.
    variable_arrays: FxHashMap<CirTypeId, CirTypeId>,
    func_sigs: Vec<FuncSig>,
    func_sig_map: FxHashMap<FuncSig, FuncSigId>,
    records: Vec<RecordDef>,
    record_type_ids: Vec<CirTypeId>,
    enums: Vec<EnumDef>,
    enum_type_ids: Vec<CirTypeId>,
}

impl Default for CirTypeTable {
    fn default() -> Self {
        Self::new(TargetLayoutConfig::default())
    }
}

impl CirTypeTable {
    pub const VOID: CirTypeId = CirTypeId(0);
    pub const BOOL: CirTypeId = CirTypeId(1);
    pub const I8: CirTypeId = CirTypeId(2);
    pub const U8: CirTypeId = CirTypeId(3);
    pub const I16: CirTypeId = CirTypeId(4);
    pub const U16: CirTypeId = CirTypeId(5);
    pub const I32: CirTypeId = CirTypeId(6);
    pub const U32: CirTypeId = CirTypeId(7);
    pub const I64: CirTypeId = CirTypeId(8);
    pub const U64: CirTypeId = CirTypeId(9);
    pub const I128: CirTypeId = CirTypeId(10);
    pub const U128: CirTypeId = CirTypeId(11);
    pub const F16: CirTypeId = CirTypeId(12);
    pub const BF16: CirTypeId = CirTypeId(13);
    pub const F32: CirTypeId = CirTypeId(14);
    pub const F64: CirTypeId = CirTypeId(15);
    pub const F128: CirTypeId = CirTypeId(16);
    pub const F80_X87: CirTypeId = CirTypeId(17);
    pub const NULLPTR: CirTypeId = CirTypeId(18);

    /// Construct a new [`CirTypeTable`] pre-populated with canonical primitive scalar types.
    pub fn new(config: TargetLayoutConfig) -> Self {
        let mut tbl = Self {
            config,
            data: Arc::new(TypeData {
                types: Vec::with_capacity(64),
                ..TypeData::default()
            }),
        };

        let builtins = [
            (Self::VOID, CirType::Void),
            (Self::BOOL, CirType::Bool),
            (Self::I8, CirType::Int { bits: 8, signed: true }),
            (Self::U8, CirType::Int { bits: 8, signed: false }),
            (Self::I16, CirType::Int { bits: 16, signed: true }),
            (Self::U16, CirType::Int { bits: 16, signed: false }),
            (Self::I32, CirType::Int { bits: 32, signed: true }),
            (Self::U32, CirType::Int { bits: 32, signed: false }),
            (Self::I64, CirType::Int { bits: 64, signed: true }),
            (Self::U64, CirType::Int { bits: 64, signed: false }),
            (Self::I128, CirType::Int { bits: 128, signed: true }),
            (Self::U128, CirType::Int { bits: 128, signed: false }),
            (
                Self::F16,
                CirType::Float {
                    bits: 16,
                    format: FloatFormat::Ieee,
                },
            ),
            (
                Self::BF16,
                CirType::Float {
                    bits: 16,
                    format: FloatFormat::BFloat16,
                },
            ),
            (
                Self::F32,
                CirType::Float {
                    bits: 32,
                    format: FloatFormat::Ieee,
                },
            ),
            (
                Self::F64,
                CirType::Float {
                    bits: 64,
                    format: FloatFormat::Ieee,
                },
            ),
            (
                Self::F128,
                CirType::Float {
                    bits: 128,
                    format: FloatFormat::Ieee,
                },
            ),
            (
                Self::F80_X87,
                CirType::Float {
                    bits: 80,
                    format: FloatFormat::X87Extended,
                },
            ),
            (Self::NULLPTR, CirType::NullPtr),
        ];

        for (expected_id, ty) in builtins {
            let actual = tbl.intern_raw(ty);
            debug_assert_eq!(actual, expected_id);
        }
        tbl
    }

    #[inline]
    pub const fn layout_config(&self) -> &TargetLayoutConfig {
        &self.config
    }

    /// Plain `char` type for the configured target (`U8` on AAPCS64, `I8` on SysV AMD64 / NVPTX).
    #[inline]
    pub const fn plain_char_ty(&self) -> CirTypeId {
        if self.config.char_is_unsigned {
            Self::U8
        } else {
            Self::I8
        }
    }

    /// Target `long double` type (`F128` `binary128` on AAPCS64, `F80_X87` on SysV AMD64, `F64` on NVPTX).
    #[inline]
    pub fn long_double_ty(&mut self) -> CirTypeId {
        let (bits, format) = self.config.long_double;
        self.intern_float_with_format(bits, format)
    }

    /// An isolated run cannot export worker-private type IDs or definitions.
    pub(crate) fn shares_types_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.data, &other.data) && self.config == other.config
    }

    /// Number of interned distinct [`CirType`] entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.types.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.types.is_empty()
    }

    fn intern_raw(&mut self, ty: CirType) -> CirTypeId {
        if let Some(&existing) = self.data.intern_map.get(&ty) {
            return existing;
        }
        let id = CirTypeId(self.data.types.len() as u32);
        let data = Arc::make_mut(&mut self.data);
        data.types.push(ty);
        data.intern_map.insert(ty, id);
        id
    }

    /// Intern any [`CirType`], enforcing canonical `Qualified` flattening for `O(1)` equality.
    pub fn intern(&mut self, ty: CirType) -> CirTypeId {
        match ty {
            CirType::Qualified {
                base,
                quals,
                align_override,
            } => self.intern_qualified_with_align(base, quals, align_override),
            CirType::Complex { elem_bits, format } => self.intern_complex(elem_bits, format),
            other => self.intern_raw(other),
        }
    }

    #[inline]
    pub fn get(&self, id: CirTypeId) -> &CirType {
        &self.data.types[id.0 as usize]
    }

    #[inline]
    pub fn intern_int(&mut self, bits: u16, signed: bool) -> CirTypeId {
        self.intern_raw(CirType::Int { bits, signed })
    }

    #[inline]
    pub fn intern_float(&mut self, bits: u16) -> CirTypeId {
        self.intern_float_with_format(bits, FloatFormat::Ieee)
    }

    #[inline]
    pub fn intern_float_with_format(&mut self, bits: u16, format: FloatFormat) -> CirTypeId {
        self.intern_raw(CirType::Float { bits, format })
    }

    /// Intern a known-valid complex type. Panics on invalid format/width pairs;
    /// for source-derived types use [`Self::try_intern_complex`].
    pub fn intern_complex(&mut self, elem_bits: u16, format: FloatFormat) -> CirTypeId {
        self.try_intern_complex(elem_bits, format)
            .expect("invalid `_Complex` element type")
    }

    /// Validate the *pair*, not just the width. `_Float16 _Complex` is a GNU
    /// extension; `__bf16` is a real scalar but not a supported complex element.
    /// All corresponding real types are pre-interned by [`Self::new`].
    pub fn try_intern_complex(
        &mut self,
        elem_bits: u16,
        format: FloatFormat,
    ) -> Result<CirTypeId, LayoutError> {
        match (elem_bits, format) {
            (16 | 32 | 64 | 128, FloatFormat::Ieee) | (80, FloatFormat::X87Extended) => {
                Ok(self.intern_raw(CirType::Complex { elem_bits, format }))
            }
            _ => Err(LayoutError::InvalidComplexFormat { elem_bits, format }),
        }
    }

    /// Unqualified corresponding real type (C11 §6.2.5p12).
    pub fn complex_element_ty(&self, ty: CirTypeId) -> Option<CirTypeId> {
        let CirType::Complex { elem_bits, format } = *self.get(self.non_ref_unqualified(ty)) else {
            return None;
        };
        Some(
            self.data.intern_map[&CirType::Float {
                bits: elem_bits,
                format,
            }],
        )
    }

    #[inline]
    pub fn intern_ptr(&mut self, pointee: CirTypeId) -> CirTypeId {
        self.intern_ptr_ext(pointee, AddrSpace::Default, TypeQuals::NONE)
    }

    #[inline]
    pub fn intern_ptr_ext(
        &mut self,
        pointee: CirTypeId,
        addr_space: AddrSpace,
        quals: TypeQuals,
    ) -> CirTypeId {
        self.intern_raw(CirType::Ptr {
            pointee,
            addr_space,
            quals,
        })
    }

    #[inline]
    pub fn intern_ref(&mut self, referent: CirTypeId, is_rvalue: bool) -> CirTypeId {
        // Reference collapsing (`T& & -> T&`, `T&& & -> T&`, `T& && -> T&`, `T&& && -> T&&`).
        if let CirType::Ref {
            referent: inner,
            is_rvalue: inner_rv,
        } = *self.get(referent)
        {
            return self.intern_raw(CirType::Ref {
                referent: inner,
                is_rvalue: inner_rv && is_rvalue,
            });
        }
        self.intern_raw(CirType::Ref {
            referent,
            is_rvalue,
        })
    }

    /// Intern an array type `elem[len]` without validation (see [`Self::try_intern_array`]).
    pub fn intern_array(&mut self, elem: CirTypeId, len: Option<u64>) -> CirTypeId {
        self.intern_raw(CirType::Array { elem, len })
    }

    /// Complete C variable-length array; its bounds live in lexical CIR
    /// declarations, not the shared type table. Retain zero static size so a
    /// missed runtime stride is rejected rather than treated as sizeof(T).
    pub fn intern_variable_array(&mut self, elem: CirTypeId) -> CirTypeId {
        if let Some(&id) = self.data.variable_arrays.get(&elem) {
            return id;
        }
        let id = CirTypeId(self.data.types.len() as u32);
        let data = Arc::make_mut(&mut self.data);
        data.types.push(CirType::Array { elem, len: Some(0) });
        data.variable_arrays.insert(elem, id);
        id
    }

    fn variable_extent(&self, ty: CirTypeId, elem: CirTypeId) -> bool {
        self.data.variable_arrays.get(&elem) == Some(&ty)
    }

    /// C 6.7.6.2: only two *constant* array bounds must match at
    /// translation time. Pointer qualification is checked by the caller.
    pub fn compatible_c_arrays(&self, mut a: CirTypeId, mut b: CirTypeId) -> bool {
        let mut array = false;
        loop {
            a = self.unqualified(a);
            b = self.unqualified(b);
            let (CirType::Array { elem: x, len: m }, CirType::Array { elem: y, len: n }) =
                (*self.get(a), *self.get(b))
            else {
                return array && a == b;
            };
            if m != n
                && m.is_some()
                && n.is_some()
                && !self.variable_extent(a, x)
                && !self.variable_extent(b, y)
            {
                return false;
            }
            array = true;
            (a, b) = (x, y);
        }
    }

    /// Checked array formation rejecting over-aligned scalar typedef elements (`sizeof(E) % alignof(E) != 0`).
    pub fn try_intern_array(
        &mut self,
        elem: CirTypeId,
        len: Option<u64>,
    ) -> Result<CirTypeId, LayoutError> {
        if !self.is_complete(elem) {
            return Err(LayoutError::IncompleteMemberType(elem));
        }
        if self.contains_flexible_array(elem) {
            return Err(LayoutError::FlexibleArrayInAggregate(elem));
        }
        let elem_size = self.size_of(elem);
        let elem_align = self.align_of(elem);
        if elem_size > 0 && !elem_size.is_multiple_of(u64::from(elem_align)) {
            return Err(LayoutError::OverAlignedArrayElement {
                elem_size,
                elem_align,
            });
        }
        Ok(self.intern_array(elem, len))
    }

    #[inline]
    pub fn intern_vector(&mut self, elem: CirTypeId, lanes: u16) -> CirTypeId {
        let base_elem = self.unqualified(elem);
        self.intern_raw(CirType::Vector {
            elem: base_elem,
            lanes,
        })
    }

    #[inline]
    pub fn intern_func_sig(&mut self, sig: FuncSig) -> FuncSigId {
        if let Some(&id) = self.data.func_sig_map.get(&sig) {
            return id;
        }
        let id = FuncSigId(self.data.func_sigs.len() as u32);
        let data = Arc::make_mut(&mut self.data);
        data.func_sigs.push(sig.clone());
        data.func_sig_map.insert(sig, id);
        id
    }

    #[inline]
    pub fn intern_func(&mut self, sig: FuncSig) -> (FuncSigId, CirTypeId) {
        let sid = self.intern_func_sig(sig);
        let tid = self.intern_raw(CirType::Func(sid));
        (sid, tid)
    }

    #[inline]
    pub fn func_sig(&self, id: FuncSigId) -> &FuncSig {
        &self.data.func_sigs[id.0 as usize]
    }

    #[inline]
    pub fn intern_member_data_ptr(&mut self, class: RecordId, member: CirTypeId) -> CirTypeId {
        self.intern_raw(CirType::MemberDataPtr { class, member })
    }

    #[inline]
    pub fn intern_member_func_ptr(&mut self, class: RecordId, sig: FuncSigId) -> CirTypeId {
        self.intern_raw(CirType::MemberFuncPtr { class, sig })
    }

    /// Apply top-level cvr/atomic qualifiers in canonical flattened form:
    /// - Ignored on `Ref` (`[dcl.ref]/1`) and `Func` (`[dcl.fct]/7`).
    /// - Propagated into `Array` element type (`[dcl.array]/5`).
    pub fn intern_qualified(&mut self, ty: CirTypeId, quals: TypeQuals) -> CirTypeId {
        self.intern_qualified_with_align(ty, quals, None)
    }

    fn intern_qualified_with_align(
        &mut self,
        ty: CirTypeId,
        quals: TypeQuals,
        align_override: Option<u32>,
    ) -> CirTypeId {
        match *self.get(ty) {
            CirType::Qualified {
                base,
                quals: prev_q,
                align_override: prev_align,
            } => {
                let merged_q = prev_q.union(quals);
                let merged_align = align_override.or(prev_align);
                self.intern_qualified_with_align(base, merged_q, merged_align)
            }
            CirType::Ref { .. } | CirType::Func(_) => ty,
            CirType::Array { elem, len } if !quals.is_empty() => {
                let q_elem = self.intern_qualified(elem, quals);
                let arr_ty = if self.variable_extent(ty, elem) {
                    self.intern_variable_array(q_elem)
                } else {
                    self.intern_array(q_elem, len)
                };
                if let Some(a) = align_override {
                    let nat = self.natural_align_of(arr_ty);
                    if a == nat {
                        arr_ty
                    } else {
                        self.intern_raw(CirType::Qualified {
                            base: arr_ty,
                            quals: TypeQuals::NONE,
                            align_override: Some(a),
                        })
                    }
                } else {
                    arr_ty
                }
            }
            _ => {
                let eff_align = align_override.filter(|&a| a != self.natural_align_of(ty));
                if quals.is_empty() && eff_align.is_none() {
                    ty
                } else {
                    self.intern_raw(CirType::Qualified {
                        base: ty,
                        quals,
                        align_override: eff_align,
                    })
                }
            }
        }
    }

    /// Apply GNU `__attribute__((aligned(N)))` to a `typedef` alias, allowing **both** over-alignment
    /// and GCC under-aligned scalar typedefs (e.g. `typedef uint16_t u16_unaligned __attribute__((aligned(1)))`).
    pub fn apply_gnu_typedef_align(
        &mut self,
        base_ty: CirTypeId,
        align_bytes: u32,
    ) -> Result<CirTypeId, LayoutError> {
        if align_bytes == 0 || !align_bytes.is_power_of_two() {
            return Err(LayoutError::InvalidAlignmentPowerOfTwo(align_bytes));
        }
        let quals = self.top_quals(base_ty);
        let stripped = self.unqualified(base_ty);
        Ok(self.intern_qualified_with_align(stripped, quals, Some(align_bytes)))
    }

    /// Apply ISO C11 `_Alignas(N)` / C++11 `alignas(N)` to a type, rejecting `N < natural_align`.
    pub fn apply_iso_alignas(
        &mut self,
        base_ty: CirTypeId,
        align_bytes: u32,
    ) -> Result<CirTypeId, LayoutError> {
        if align_bytes == 0 {
            return Ok(base_ty); // C11 §6.7.5p6 / [dcl.align]: no effect.
        }
        if !align_bytes.is_power_of_two() {
            return Err(LayoutError::InvalidAlignmentPowerOfTwo(align_bytes));
        }
        let natural = self.natural_align_of(base_ty);
        if align_bytes < natural {
            return Err(LayoutError::IsoAlignasWeakensNaturalAlign {
                requested: align_bytes,
                natural,
            });
        }
        let quals = self.top_quals(base_ty);
        let stripped = self.unqualified(base_ty);
        Ok(self.intern_qualified_with_align(stripped, quals, Some(align_bytes)))
    }

    /// Strip top-level `Qualified` wrapper (both cvr-qualifiers and typedef alignment overrides).
    #[inline]
    pub fn unqualified(&self, mut ty: CirTypeId) -> CirTypeId {
        while let CirType::Qualified { base, .. } = *self.get(ty) {
            ty = base;
        }
        ty
    }

    /// Strip reference (`T&` / `T&&` -> `T`) and top-level qualifiers.
    #[inline]
    pub fn non_ref_unqualified(&self, ty: CirTypeId) -> CirTypeId {
        let u = self.unqualified(ty);
        match *self.get(u) {
            CirType::Ref { referent, .. } => self.unqualified(referent),
            _ => u,
        }
    }

    /// Extract top-level cvr/atomic qualifiers on `ty` (propagating from `Array` elements per C/C++).
    #[inline]
    pub fn top_quals(&self, ty: CirTypeId) -> TypeQuals {
        match *self.get(ty) {
            CirType::Qualified { base, quals, .. } => quals.union(self.top_quals(base)),
            CirType::Array { elem, .. } => self.top_quals(elem),
            CirType::Ptr { quals, .. } => quals,
            _ => TypeQuals::NONE,
        }
    }

    /// Register a C or C++ `enum` / `enum class` definition.
    pub fn register_enum(&mut self, def: EnumDef) -> (EnumId, CirTypeId) {
        let eid = EnumId(self.data.enums.len() as u32);
        Arc::make_mut(&mut self.data).enums.push(def);
        let tid = self.intern_raw(CirType::Enum(eid));
        Arc::make_mut(&mut self.data).enum_type_ids.push(tid);
        (eid, tid)
    }

    #[inline]
    pub fn enum_def(&self, id: EnumId) -> &EnumDef {
        &self.data.enums[id.0 as usize]
    }

    #[inline]
    pub fn enum_type_id(&self, id: EnumId) -> CirTypeId {
        self.data.enum_type_ids[id.0 as usize]
    }

    /// Forward-declare an incomplete `struct`, `class`, or `union` (enabling self-referential pointers).
    pub fn declare_record(
        &mut self,
        name: Option<String>,
        kind: RecordKind,
    ) -> (RecordId, CirTypeId) {
        let rid = RecordId(self.data.records.len() as u32);
        Arc::make_mut(&mut self.data).records.push(RecordDef {
            name,
            kind,
            is_transparent_union: false,
            special_members: RecordSpecialMembers::default(),
            has_nontrivial_copy_or_dtor: false,
            layout: None,
        });
        let tid = self.intern_raw(CirType::Record(rid));
        Arc::make_mut(&mut self.data).record_type_ids.push(tid);
        (rid, tid)
    }

    /// Register and complete a `struct`, `class`, or `union` in a single step using [`SequentialBackend`].
    pub fn register_record(
        &mut self,
        spec: RecordSpec,
    ) -> Result<(RecordId, CirTypeId), LayoutError> {
        self.register_record_with_backend(spec, &SequentialBackend)
    }

    /// Register and complete a `struct`, `class`, or `union` using a caller-supplied [`ComputeBackend`].
    pub fn register_record_with_backend<B: ComputeBackend>(
        &mut self,
        spec: RecordSpec,
        backend: &B,
    ) -> Result<(RecordId, CirTypeId), LayoutError> {
        let (rid, tid) = self.declare_record(spec.name.clone(), spec.kind);
        self.complete_record_with_backend(rid, spec, backend)?;
        Ok((rid, tid))
    }

    /// Complete a previously forward-declared [`RecordId`] using [`SequentialBackend`].
    pub fn complete_record(
        &mut self,
        rid: RecordId,
        spec: RecordSpec,
    ) -> Result<&RecordLayout, LayoutError> {
        self.complete_record_with_backend(rid, spec, &SequentialBackend)
    }

    /// Unified Algebraic Record Layout Engine powered by [`gpucc_algebra::AffineAlign`].
    pub fn complete_record_with_backend<B: ComputeBackend>(
        &mut self,
        rid: RecordId,
        spec: RecordSpec,
        backend: &B,
    ) -> Result<&RecordLayout, LayoutError> {
        if let Some(a) = spec.align
            && a != AlignSpec::IsoAlignas(0)
            && !a.bytes().is_power_of_two()
        {
            return Err(LayoutError::InvalidAlignmentPowerOfTwo(a.bytes()));
        }
        if spec.is_transparent_union && !spec.kind.is_union() {
            return Err(LayoutError::TransparentUnionRequiresNonEmptyUnion);
        }
        if spec.kind.is_union() {
            if !spec.bases.is_empty() {
                return Err(LayoutError::UnionCannotHaveBases);
            }
            if spec.declares_virtual {
                return Err(LayoutError::UnionCannotBePolymorphic);
            }
        }
        for (i, b) in spec.bases.iter().enumerate() {
            if spec.bases[..i].iter().any(|prev| prev.record == b.record) {
                return Err(LayoutError::DuplicateBaseRecord(b.record));
            }
            if !self.data.records[b.record.0 as usize].is_complete() {
                return Err(LayoutError::IncompleteBaseRecord(b.record));
            }
        }

        // A dynamic class cannot have a trivial copy constructor. Do not depend on the
        // caller manually overriding the default POD flag after adding virtual functions.
        let mut nontrivial_for_calls = spec.special_members.is_nontrivial_for_calls()
            || spec.declares_virtual
            || spec.bases.iter().any(|b| b.is_virtual);
        for b in &spec.bases {
            nontrivial_for_calls |=
                self.data.records[b.record.0 as usize].has_nontrivial_copy_or_dtor;
        }
        let mut special_members = spec.special_members;
        let mut has_named_member = false;
        let mut contains_fam = false;
        for (i, m) in spec.members.iter().enumerate() {
            match m {
                RecordMemberSpec::Field { name, ty, .. } => {
                    if let CirType::Array { elem, len: None } = *self.get(self.unqualified(*ty)) {
                        if spec.kind.is_union() {
                            return Err(LayoutError::FlexibleArrayInUnion);
                        }
                        if !has_named_member || name.is_none() || i + 1 != spec.members.len() {
                            return Err(LayoutError::FlexibleArrayNotLastMember);
                        }
                        if !self.is_complete(elem) {
                            return Err(LayoutError::IncompleteMemberType(elem));
                        }
                    }
                    nontrivial_for_calls |= self.type_has_nontrivial_copy_or_dtor(*ty);
                    // Members of anonymous structures/unions count as members of the
                    // enclosing record (C11 §6.7.2.1). Unnamed padding does not.
                    has_named_member |= name.is_some()
                        || self.as_record_id(*ty).is_some_and(|r| {
                            self.record_layout(r).is_some_and(|l| {
                                l.fields.iter().any(|f| f.name.is_some())
                                    || l.bitfields.iter().any(|b| b.name.is_some())
                            })
                        });
                    let mut elem = self.unqualified(*ty);
                    while let CirType::Array { elem: inner, .. } = *self.get(elem) {
                        elem = self.unqualified(inner);
                    }
                    if self.contains_flexible_array(elem) {
                        // C11 §6.7.2.1p3: a union may contain this type directly,
                        // but neither that union nor the structure can be array
                        // elements or members of another structure.
                        if !spec.kind.is_union() || elem != self.unqualified(*ty) {
                            return Err(LayoutError::FlexibleArrayInAggregate(elem));
                        }
                        contains_fam = true;
                    }
                    if matches!(self.get(elem), CirType::Ref { .. }) {
                        special_members.is_pod_for_layout = false;
                    }
                    if let Some(id) = self.as_record_id(elem) {
                        special_members.is_pod_for_layout &=
                            self.record_def(id).special_members.is_pod_for_layout;
                    }
                }
                RecordMemberSpec::Bitfield {
                    name,
                    bit_width,
                    storage_ty,
                    ..
                } => {
                    // Itanium §2.2 excludes classes with oversized bitfields
                    // from the set of PODs for layout.
                    special_members.is_pod_for_layout &=
                        u64::from(*bit_width) <= self.size_of(*storage_ty) * 8;
                    if *bit_width == 0 && name.is_some() {
                        return Err(LayoutError::NamedZeroWidthBitfield);
                    }
                    has_named_member |= name.is_some();
                }
            }
        }
        special_members.is_pod_for_layout &= !nontrivial_for_calls && spec.bases.is_empty();

        let mut layout = if spec.kind.is_union() {
            self.compute_union_layout(&spec)?
        } else {
            self.compute_struct_or_class_layout(&spec, backend)?
        };

        // Validate *member* sizes, not the padded union size. Keep ordinary
        // maximum-member alignment even when the first member is under-aligned.
        if spec.is_transparent_union {
            let first = layout
                .member_type(0)
                .ok_or(LayoutError::TransparentUnionRequiresNonEmptyUnion)?;
            let expected = self.size_of(first);
            for i in 1..layout.member_order.len() {
                let actual = self.size_of(layout.member_type(i).unwrap());
                if actual != expected {
                    return Err(LayoutError::TransparentUnionSizeMismatch {
                        member_index: i as u32,
                        expected,
                        actual,
                    });
                }
            }
        }

        layout.has_flexible_array |= contains_fam;
        if layout.vptr_offset.is_some() {
            special_members.has_nontrivial_copy_ctor = true;
        }
        if special_members.is_pod_for_layout || layout.is_empty_cxx_record {
            layout.non_virtual_size = layout.total_size;
        }
        let rec = &mut Arc::make_mut(&mut self.data).records[rid.0 as usize];
        rec.name = spec.name;
        rec.kind = spec.kind;
        rec.is_transparent_union = spec.is_transparent_union;
        rec.special_members = special_members;
        rec.has_nontrivial_copy_or_dtor = nontrivial_for_calls;
        rec.layout = Some(layout);
        Ok(rec.layout.as_ref().unwrap())
    }

    fn resolve_member_align(
        natural_align: u32,
        type_align: u32,
        member_packed: bool,
        record_packed: bool,
        member_align: Option<AlignSpec>,
    ) -> Result<u32, LayoutError> {
        let packed = member_packed || record_packed;
        match member_align {
            Some(AlignSpec::IsoAlignas(0)) => Ok(if packed { 1 } else { type_align }),
            Some(AlignSpec::IsoAlignas(n)) => {
                if n == 0 || !n.is_power_of_two() {
                    return Err(LayoutError::InvalidAlignmentPowerOfTwo(n));
                }
                if n < natural_align {
                    return Err(LayoutError::IsoAlignasWeakensNaturalAlign {
                        requested: n,
                        natural: natural_align,
                    });
                }
                Ok(n)
            }
            Some(AlignSpec::GnuAligned(n)) => {
                if n == 0 || !n.is_power_of_two() {
                    return Err(LayoutError::InvalidAlignmentPowerOfTwo(n));
                }
                if packed {
                    Ok(n)
                } else {
                    Ok(type_align.max(n))
                }
            }
            None => {
                if packed {
                    Ok(1)
                } else {
                    Ok(type_align)
                }
            }
        }
    }

    fn resolve_record_final_align(
        computed_align: u32,
        record_packed: bool,
        record_align: Option<AlignSpec>,
    ) -> Result<u32, LayoutError> {
        match record_align {
            Some(AlignSpec::IsoAlignas(0)) => Ok(computed_align),
            Some(AlignSpec::IsoAlignas(n)) => {
                if n == 0 || !n.is_power_of_two() {
                    return Err(LayoutError::InvalidAlignmentPowerOfTwo(n));
                }
                if !record_packed && n < computed_align {
                    return Err(LayoutError::IsoAlignasWeakensNaturalAlign {
                        requested: n,
                        natural: computed_align,
                    });
                }
                Ok(computed_align.max(n))
            }
            Some(AlignSpec::GnuAligned(n)) => {
                if n == 0 || !n.is_power_of_two() {
                    return Err(LayoutError::InvalidAlignmentPowerOfTwo(n));
                }
                Ok(computed_align.max(n))
            }
            None => Ok(computed_align),
        }
    }

    /// Shared by structures (running cursor) and unions (fresh cursor at zero).
    fn place_bitfield(
        &self,
        spec: &RecordSpec,
        member: &RecordMemberSpec,
        cursor: &mut u64,
        max_align: &mut u32,
    ) -> Result<Option<BitfieldLayout>, LayoutError> {
        let RecordMemberSpec::Bitfield {
            ref name,
            storage_ty,
            bit_width,
            packed,
            align,
        } = *member
        else {
            unreachable!("bitfield member")
        };
        let u = self.unqualified(storage_ty);
        let (bits, is_signed, is_bool) = match *self.get(u) {
            CirType::Bool => (8u16, false, true),
            CirType::Int { bits, signed } => (bits, signed, false),
            CirType::Enum(eid) => {
                let under = self.unqualified(self.data.enums[eid.0 as usize].underlying_ty);
                match *self.get(under) {
                    CirType::Bool => (8u16, false, true),
                    CirType::Int { bits, signed } => (bits, signed, false),
                    _ => return Err(LayoutError::BitfieldNonIntegralType(storage_ty)),
                }
            }
            _ => return Err(LayoutError::BitfieldNonIntegralType(storage_ty)),
        };
        let max_logical_bits = if is_bool { 1 } else { bits };
        if !spec.kind.is_cxx() && bit_width > max_logical_bits {
            return Err(LayoutError::BitfieldInvalidWidth {
                bit_width,
                storage_bits: max_logical_bits,
            });
        }
        let unit_align = self.align_of(storage_ty);
        let wide = bit_width > bits;
        let is_packed = (packed || spec.packed) && bit_width != 0 && !wide;
        let mut eff_align = Self::resolve_member_align(
            self.natural_align_of(storage_ty),
            unit_align,
            is_packed,
            false,
            align,
        )?;
        if wide {
            // C++ permits excess padding bits. Itanium §2.4: start on a fresh
            // boundary for the largest standard integral type that fits.
            eff_align = 1
                << (u32::from(bit_width) / 8)
                    .min(self.config.max_wide_bitfield_align)
                    .max(1)
                    .ilog2();
        }
        let affects_align = if bit_width == 0 {
            self.config.zero_width_bitfield_affects_align
        } else {
            name.is_some() || self.config.unnamed_bitfield_affects_align || wide
        };
        if affects_align {
            *max_align = (*max_align).max(eff_align);
        }
        // Even in a packed aggregate, `: 0` forces the next natural unit boundary.
        if bit_width == 0 || wide || align.is_some_and(|a| a.bytes() != 0) {
            *cursor = align_up_u64(*cursor, u64::from(eff_align) * 8);
        }
        if bit_width == 0 {
            return Ok(None);
        }
        let width = u64::from(bit_width);
        let boundary = u64::from(unit_align) * 8;
        if !is_packed && !wide && *cursor % boundary + width > u64::from(bits) {
            *cursor = align_up_u64(*cursor, boundary);
        }
        let lsb_byte_offset = *cursor / 8;
        let bit_offset_in_byte = (*cursor % 8) as u8;
        let byte_offset = if is_packed || wide {
            lsb_byte_offset
        } else {
            (*cursor / boundary) * u64::from(unit_align)
        };
        let bit_offset_in_unit = (*cursor - 8 * byte_offset) as u16;
        let packed_byte_span = if is_packed {
            (u64::from(bit_offset_in_byte) + width).div_ceil(8) as u8
        } else {
            bits.div_ceil(8) as u8
        };
        *cursor += width;
        Ok(Some(BitfieldLayout {
            name: name.clone(),
            storage_ty,
            byte_offset,
            bit_offset_in_unit,
            lsb_byte_offset,
            bit_offset_in_byte,
            bit_width,
            packed_byte_span,
            is_packed,
            storage_unit_isolated: true, // union alternatives overlap by design
            is_signed,
            is_bool,
        }))
    }

    /// Fields, unlike bases, are complete objects. Propagate their nested empty
    /// subobjects even on a field-only layout path. Arrays repeat at sizeof stride.
    fn empty_field_elements(&self, mut ty: CirTypeId) -> Option<(RecordId, &RecordLayout, u64)> {
        let mut count = 1u64;
        while let CirType::Array { elem, len } = *self.get(self.unqualified(ty)) {
            count = count.checked_mul(len?)?;
            ty = elem;
        }
        let id = self.as_record_id(ty)?;
        let l = self.record_layout(id)?;
        (count != 0 && (l.is_empty_cxx_record || !l.empty_subobject_offsets.is_empty()))
            .then_some((id, l, count))
    }

    fn place_field_empties(
        &self,
        state: &mut Placement,
        ty: CirTypeId,
        mut off: u64,
        align: u32,
        union: bool,
    ) -> u64 {
        if let Some((id, l, count)) = self.empty_field_elements(ty) {
            let offsets = |start| (0..count).map(move |i| start + i * l.total_size);
            while !union
                && !state.empty.is_empty()
                && offsets(off).any(|offset| {
                    (l.is_empty_cxx_record && state.empty.contains(&(id, offset)))
                        || state.conflicts(offset, &l.empty_subobject_offsets)
                })
            {
                off += u64::from(align);
            }
            for offset in offsets(off) {
                if l.is_empty_cxx_record {
                    state.empty.push((id, offset));
                }
                state.empty.extend(
                    l.empty_subobject_offsets
                        .iter()
                        .map(|&(r, rel)| (r, offset + rel)),
                );
            }
        }
        off
    }

    fn compute_union_layout(&self, spec: &RecordSpec) -> Result<RecordLayout, LayoutError> {
        let mut fields = Vec::new();
        let mut bitfields = Vec::new();
        let mut member_order = Vec::with_capacity(spec.members.len());
        let mut max_align: u32 = 1;
        let mut max_natural_leaf_align: u32 = 1;
        let mut max_size: u64 = 0;
        let mut has_unaligned_fields = false;
        let mut saw_real_data = false;
        let mut state = Placement::default();

        for m in &spec.members {
            match m {
                RecordMemberSpec::Field {
                    name,
                    ty,
                    packed,
                    align,
                } => {
                    if !self.is_complete(*ty) {
                        return Err(LayoutError::IncompleteMemberType(*ty));
                    }
                    let nat_align = self.natural_align_of(*ty);
                    let leaf_nat_align = self.max_natural_leaf_align_of(*ty);
                    let ty_align = self.align_of(*ty);
                    let eff_align = Self::resolve_member_align(
                        nat_align,
                        ty_align,
                        *packed,
                        spec.packed,
                        *align,
                    )?;
                    let f_size = self.size_of(*ty);
                    // Alternatives can overlap one another, but an enclosing
                    // class still needs every potential empty-member address.
                    self.place_field_empties(&mut state, *ty, 0, eff_align, true);
                    let f_unaligned = self.type_has_unaligned_fields(*ty);
                    has_unaligned_fields |= f_unaligned;
                    max_align = max_align.max(eff_align);
                    max_natural_leaf_align = max_natural_leaf_align.max(leaf_nat_align);
                    max_size = max_size.max(f_size);
                    if !self.is_empty_cxx_record_type(*ty) && f_size > 0 {
                        saw_real_data = true;
                    }
                    let idx = fields.len() as u32;
                    fields.push(FieldLayout {
                        name: name.clone(),
                        ty: *ty,
                        byte_offset: 0,
                        size: f_size,
                        effective_align: eff_align,
                        is_flexible_array: false,
                        is_unaligned: f_unaligned,
                    });
                    member_order.push(RecordMemberIndex::Field(idx));
                }
                RecordMemberSpec::Bitfield { .. } => {
                    let mut cursor = 0;
                    if let Some(bf) = self.place_bitfield(spec, m, &mut cursor, &mut max_align)? {
                        saw_real_data = true;
                        // The used bits determine the extent. Final rounding supplies the
                        // storage-unit padding only if that unit contributes alignment.
                        max_size = max_size.max(cursor.div_ceil(8));
                        member_order.push(RecordMemberIndex::Bitfield(bitfields.len() as u32));
                        bitfields.push(bf);
                    }
                }
            }
        }

        let final_align = Self::resolve_record_final_align(max_align, spec.packed, spec.align)?;
        let is_empty_cxx = spec.kind.is_cxx() && !saw_real_data && max_size == 0;
        let data_size = max_size;
        let raw_for_total = if is_empty_cxx { 1 } else { max_size };
        let total_size = align_up_u64(raw_for_total, u64::from(final_align));
        let affine_monoid = AffineAlign::field_u64(final_align, total_size);

        Ok(RecordLayout {
            data_size,
            total_size,
            align: final_align,
            member_align: max_align,
            max_natural_leaf_align,
            affine_monoid,
            vptr_offset: None,
            introduces_own_vptr: false,
            non_virtual_size: data_size,
            non_virtual_align: final_align,
            virtual_bases: Vec::new(),
            non_virtual_empty_count: state.empty.len(),
            bases: Vec::new(),
            fields,
            bitfields,
            member_order,
            has_flexible_array: false,
            has_unaligned_fields,
            is_empty_cxx_record: is_empty_cxx,
            empty_subobject_offsets: state.empty,
        })
    }

    fn compute_struct_or_class_layout<B: ComputeBackend>(
        &self,
        spec: &RecordSpec,
        backend: &B,
    ) -> Result<RecordLayout, LayoutError> {
        // Fast pure-AffineAlign parallel prefix-scan path for standard regular-field structs
        // (no bases, no virtual table, no bitfields, no empty C++ fields requiring conflict maps).
        let can_use_direct_affine_scan = spec.bases.is_empty()
            && !spec.declares_virtual
            && spec.members.iter().all(|m| match m {
                RecordMemberSpec::Field { ty, .. } => self.empty_field_elements(*ty).is_none(),
                RecordMemberSpec::Bitfield { .. } => false,
            });

        if can_use_direct_affine_scan {
            return self.compute_pure_affine_struct_layout(spec, backend);
        }

        let mut fields = Vec::new();
        let mut bitfields = Vec::new();
        let mut member_order = Vec::with_capacity(spec.members.len());
        let mut state = Placement {
            align: 1,
            leaf_align: 1,
            ..Placement::default()
        };
        let mut has_flexible_array = false;
        let mut saw_nonempty_data = false;

        // Itanium §2.4: graph preorder with each virtual base allocated once, even
        // when reached via several paths. Keep direct bases in declaration order.
        let mut graph = VirtualBaseGraph::default();
        for (index, b) in spec.bases.iter().enumerate() {
            if b.is_virtual {
                graph.visit_virtual(self, b.record);
            } else {
                graph.visit(self, b.record, BaseRoot::Direct(index), 0);
            }
        }
        let primary = spec
            .bases
            .iter()
            .position(|b| !b.is_virtual && self.record_def(b.record).is_polymorphic());
        let dynamic = spec.declares_virtual || primary.is_some() || !graph.order.is_empty();
        let virtual_primary = if primary.is_none() {
            // Prefer a nearly empty virtual base that isn't an indirect primary.
            graph
                .order
                .iter()
                .copied()
                .filter(|&r| {
                    let l = self.record_layout(r).unwrap();
                    l.vptr_offset.is_some()
                        && l.non_virtual_size == u64::from(self.config.pointer_bytes)
                })
                .min_by_key(|r| graph.owners.contains_key(r))
        } else {
            None
        };
        let introduces_own_vptr = dynamic && primary.is_none() && virtual_primary.is_none();
        let mut virtual_offsets = FxHashMap::default();
        if introduces_own_vptr {
            state.align = if spec.packed {
                1
            } else {
                self.config.pointer_bytes
            };
            state.leaf_align = self.config.pointer_bytes;
            state.bit_cursor = 8 * u64::from(self.config.pointer_bytes);
        } else if let Some(r) = virtual_primary {
            state.place(r, self.record_layout(r).unwrap(), true, true);
            virtual_offsets.insert(r, 0);
        }

        // Allocate the primary first, followed by other direct non-virtual bases.
        let mut ordered_bases = vec![None; spec.bases.len()];
        for index in primary
            .into_iter()
            .chain((0..spec.bases.len()).filter(|&i| Some(i) != primary))
        {
            let b = spec.bases[index];
            if b.is_virtual {
                continue;
            }
            let placed = state.place(
                b.record,
                self.record_layout(b.record).unwrap(),
                Some(index) == primary,
                false,
            );
            saw_nonempty_data |= !placed.is_empty_optimized;
            ordered_bases[index] = Some(placed);
        }

        // C11 3.14: adjacent nonzero-width bitfields form a memory location.
        // A masked store spanning an ordinary member or a `:0` barrier could
        // lose a concurrent write. Record the boundaries while `:0` is visible;
        // it deliberately has no slot in the resulting layout.
        let mut run_start = 0;
        let finish_run = |run: &mut [BitfieldLayout], end: u64| {
            if let Some(first) = run.first() {
                let start = first.lsb_byte_offset;
                for bf in run {
                    bf.storage_unit_isolated = bf.byte_offset >= start
                        && bf.byte_offset + self.size_of(bf.storage_ty) <= end;
                }
            }
        };

        // 3. Data fields, bitfields, and flexible array members.
        for m in &spec.members {
            match m {
                RecordMemberSpec::Field {
                    name,
                    ty,
                    packed,
                    align,
                } => {
                    let is_fam = self.is_flexible_array(*ty);
                    if is_fam {
                        has_flexible_array = true;
                    } else if !self.is_complete(*ty) {
                        return Err(LayoutError::IncompleteMemberType(*ty));
                    }

                    let nat_align = self.natural_align_of(*ty);
                    let leaf_nat = self.max_natural_leaf_align_of(*ty);
                    let ty_align = self.align_of(*ty);
                    let eff_align = Self::resolve_member_align(
                        nat_align,
                        ty_align,
                        *packed,
                        spec.packed,
                        *align,
                    )?;
                    let f_size = if is_fam { 0 } else { self.size_of(*ty) };

                    let off = AffineAlign::field_u64(eff_align, 0)
                        .apply_u64(state.bit_cursor.div_ceil(8));
                    let off = self.place_field_empties(&mut state, *ty, off, eff_align, false);
                    finish_run(&mut bitfields[run_start..], off);
                    run_start = bitfields.len();
                    let f_unaligned = !off.is_multiple_of(u64::from(leaf_nat))
                        || self.type_has_unaligned_fields(*ty);
                    state.unaligned |= f_unaligned;
                    state.align = state.align.max(eff_align);
                    state.leaf_align = state.leaf_align.max(leaf_nat);
                    if f_size > 0 || is_fam {
                        saw_nonempty_data = true;
                    }
                    state.bit_cursor = (off + f_size) * 8;

                    let idx = fields.len() as u32;
                    fields.push(FieldLayout {
                        name: name.clone(),
                        ty: *ty,
                        byte_offset: off,
                        size: f_size,
                        effective_align: eff_align,
                        is_flexible_array: is_fam,
                        is_unaligned: f_unaligned,
                    });
                    member_order.push(RecordMemberIndex::Field(idx));
                }
                RecordMemberSpec::Bitfield { .. } => {
                    if let Some(bf) =
                        self.place_bitfield(spec, m, &mut state.bit_cursor, &mut state.align)?
                    {
                        saw_nonempty_data = true;
                        member_order.push(RecordMemberIndex::Bitfield(bitfields.len() as u32));
                        bitfields.push(bf);
                    } else {
                        finish_run(&mut bitfields[run_start..], state.bit_cursor.div_ceil(8));
                        run_start = bitfields.len();
                    }
                }
            }
        }

        let is_empty_cxx = spec.kind.is_cxx() && !dynamic && !saw_nonempty_data;
        let non_virtual_size = state
            .bit_cursor
            .div_ceil(8)
            .max(state.empty_extent)
            .max(u64::from(is_empty_cxx));
        let non_virtual_align =
            Self::resolve_record_final_align(state.align, spec.packed, spec.align)?;
        let non_virtual_empty_count = state.empty.len();

        // Virtual bases follow all fields. A base's own virtual offsets are relative
        // to that *complete* object and must not be copied into a derived class.
        for &id in &graph.order {
            if Some(id) != virtual_primary && !graph.owners.contains_key(&id) {
                let v = state.place(id, self.record_layout(id).unwrap(), false, true);
                virtual_offsets.insert(id, v.byte_offset);
            }
        }
        let mut virtual_bases = Vec::with_capacity(graph.order.len());
        for &record in &graph.order {
            let v = BaseSubobjectLayout {
                record,
                byte_offset: graph.offset(record, &ordered_bases, &virtual_offsets),
                is_primary: Some(record) == virtual_primary,
                is_empty_optimized: self.record_layout(record).unwrap().is_empty_cxx_record,
                is_virtual: true,
            };
            if let Some(i) = spec
                .bases
                .iter()
                .position(|b| b.is_virtual && b.record == record)
            {
                ordered_bases[i] = Some(v);
            }
            virtual_bases.push(v);
        }
        let final_align = Self::resolve_record_final_align(state.align, spec.packed, spec.align)?;
        let data_size = state.bit_cursor.div_ceil(8);
        let total_size = align_up_u64(
            data_size.max(state.empty_extent).max(non_virtual_size),
            u64::from(final_align),
        );
        // C++ bases can reuse tail padding. In C the last run may use it.
        let end = if spec.kind.is_cxx() {
            non_virtual_size
        } else {
            total_size
        };
        finish_run(&mut bitfields[run_start..], end);
        Ok(RecordLayout {
            data_size,
            non_virtual_size,
            non_virtual_align,
            non_virtual_empty_count,
            total_size,
            align: final_align,
            member_align: state.align,
            max_natural_leaf_align: state.leaf_align,
            affine_monoid: AffineAlign::field_u64(final_align, total_size),
            vptr_offset: dynamic.then_some(0),
            introduces_own_vptr,
            bases: ordered_bases.into_iter().map(Option::unwrap).collect(),
            virtual_bases,
            fields,
            bitfields,
            member_order,
            has_flexible_array,
            has_unaligned_fields: state.unaligned,
            is_empty_cxx_record: is_empty_cxx,
            empty_subobject_offsets: state.empty,
        })
    }

    /// Pure [`AffineAlign`] prefix-scan layout for regular-field records (supporting parallel
    /// `ComputeBackend::exclusive_scan_with_total`, flexible array members, `packed`, and `aligned(N)`).
    fn compute_pure_affine_struct_layout<B: ComputeBackend>(
        &self,
        spec: &RecordSpec,
        backend: &B,
    ) -> Result<RecordLayout, LayoutError> {
        let n = spec.members.len();
        let mut prepared = Vec::with_capacity(n);
        let mut has_flexible_array = false;
        let mut max_align: u32 = 1;
        let mut max_natural_leaf_align: u32 = 1;

        for m in &spec.members {
            let RecordMemberSpec::Field {
                name,
                ty,
                packed,
                align,
            } = m
            else {
                unreachable!("checked by caller");
            };
            let is_fam = self.is_flexible_array(*ty);
            if is_fam {
                has_flexible_array = true;
            } else if !self.is_complete(*ty) {
                return Err(LayoutError::IncompleteMemberType(*ty));
            }
            let nat_align = self.natural_align_of(*ty);
            let leaf_nat = self.max_natural_leaf_align_of(*ty);
            let ty_align = self.align_of(*ty);
            let eff_align =
                Self::resolve_member_align(nat_align, ty_align, *packed, spec.packed, *align)?;
            let f_size = if is_fam { 0 } else { self.size_of(*ty) };
            max_align = max_align.max(eff_align);
            max_natural_leaf_align = max_natural_leaf_align.max(leaf_nat);
            prepared.push((name.clone(), *ty, eff_align, leaf_nat, f_size, is_fam));
        }

        let monoids: Vec<AffineAlign> =
            backend.parallel_map(n, |i| AffineAlign::field_u64(prepared[i].2, prepared[i].4));
        let (prefixes, total_monoid) = backend.exclusive_scan_with_total(&monoids);

        let mut fields = Vec::with_capacity(n);
        let mut member_order = Vec::with_capacity(n);
        let mut has_unaligned_fields = false;

        for (i, (name, ty, eff_align, leaf_nat, f_size, is_fam)) in
            prepared.into_iter().enumerate()
        {
            let byte_offset = AffineAlign::offset_after_prefix(prefixes[i], eff_align);
            let is_unaligned = !byte_offset.is_multiple_of(u64::from(leaf_nat))
                || self.type_has_unaligned_fields(ty);
            has_unaligned_fields |= is_unaligned;
            fields.push(FieldLayout {
                name,
                ty,
                byte_offset,
                size: f_size,
                effective_align: eff_align,
                is_flexible_array: is_fam,
                is_unaligned,
            });
            member_order.push(RecordMemberIndex::Field(i as u32));
        }

        let final_align = Self::resolve_record_final_align(max_align, spec.packed, spec.align)?;
        let raw_bytes = total_monoid.apply_u64(0);
        let is_empty_cxx = spec.kind.is_cxx() && n == 0;
        let data_size = if is_empty_cxx { 0 } else { raw_bytes };
        let sized_raw = if is_empty_cxx { 1 } else { raw_bytes };
        let total_size = align_up_u64(sized_raw, u64::from(final_align));
        let affine_monoid = AffineAlign::field_u64(final_align, total_size);

        Ok(RecordLayout {
            data_size,
            total_size,
            align: final_align,
            member_align: max_align,
            max_natural_leaf_align,
            affine_monoid,
            vptr_offset: None,
            introduces_own_vptr: false,
            non_virtual_size: data_size,
            non_virtual_align: final_align,
            virtual_bases: Vec::new(),
            non_virtual_empty_count: 0,
            bases: Vec::new(),
            fields,
            bitfields: Vec::new(),
            member_order,
            has_flexible_array,
            has_unaligned_fields,
            is_empty_cxx_record: is_empty_cxx,
            empty_subobject_offsets: Vec::new(),
        })
    }

    #[inline]
    pub fn record_def(&self, id: RecordId) -> &RecordDef {
        &self.data.records[id.0 as usize]
    }

    #[inline]
    pub fn record_layout(&self, id: RecordId) -> Option<&RecordLayout> {
        self.data.records[id.0 as usize].layout.as_ref()
    }

    #[inline]
    pub fn record_type_id(&self, id: RecordId) -> CirTypeId {
        self.data.record_type_ids[id.0 as usize]
    }

    #[inline]
    pub fn as_record_id(&self, ty: CirTypeId) -> Option<RecordId> {
        match *self.get(self.unqualified(ty)) {
            CirType::Record(rid) => Some(rid),
            _ => None,
        }
    }

    /// Choose a safe backing unit and reserve its pointer type while the
    /// type table is still mutable. Checking and lowering must agree on this
    /// choice: an isolated pipeline cannot export worker-private pointer IDs.
    pub(crate) fn bitfield_storage_pointer(
        &mut self,
        record: RecordId,
        index: u32,
        base_ptr: CirTypeId,
    ) -> CirTypeId {
        let CirType::Ptr {
            pointee,
            addr_space,
            ..
        } = *self.get(self.non_ref_unqualified(base_ptr))
        else {
            unreachable!("expected pointer to containing object")
        };
        let layout = self.record_layout(record).unwrap();
        let bf = &layout.bitfields[index as usize];
        let bytes = self.size_of(bf.storage_ty);
        // Aligned non-packed records can access the full allocation unit.
        // Packed, under-aligned and tail fields must use exact byte accesses.
        let whole = !bf.is_packed
            && bf.storage_unit_isolated
            && bytes.is_power_of_two()
            && u64::from(self.align_of(pointee)) >= bytes
            && bf.byte_offset.is_multiple_of(bytes)
            && bf.byte_offset + bytes <= layout.total_size
            && u64::from(bf.bit_offset_in_unit) + u64::from(bf.bit_width) <= bytes * 8;
        let quals = self.top_quals(pointee).union(self.top_quals(bf.storage_ty));
        let unit = if whole {
            self.intern_int((bytes * 8) as u16, false)
        } else {
            Self::U8
        };
        let storage = self.intern_qualified(unit, quals);
        self.intern_ptr_ext(storage, addr_space, TypeQuals::NONE)
    }

    /// Member selection for GNU transparent-union call arguments. A reference
    /// or pointer to such a union is *not* itself a transparent union.
    pub fn transparent_union_layout(&self, ty: CirTypeId) -> Option<&RecordLayout> {
        let def = self.record_def(self.as_record_id(ty)?);
        if def.is_transparent_union {
            def.layout.as_ref()
        } else {
            None
        }
    }

    /// Find an unambiguous base subobject. Visit each virtual root once at the
    /// most-derived offset, not at its placement in a standalone intermediate base.
    pub fn derived_to_base_offset(&self, derived: RecordId, target_base: RecordId) -> Option<u64> {
        fn visit(
            types: &CirTypeTable,
            id: RecordId,
            target: RecordId,
            off: u64,
            found: &mut Option<u64>,
        ) -> Option<()> {
            if id == target {
                if found.replace(off).is_some() {
                    return None; // ambiguous
                }
            } else {
                for b in &types.record_layout(id)?.bases {
                    if !b.is_virtual {
                        visit(types, b.record, target, off + b.byte_offset, found)?;
                    }
                }
            }
            Some(())
        }
        if derived == target_base {
            return Some(0);
        }
        let mut found = None;
        visit(self, derived, target_base, 0, &mut found)?;
        for v in &self.record_layout(derived)?.virtual_bases {
            visit(self, v.record, target_base, v.byte_offset, &mut found)?;
        }
        found
    }

    #[inline]
    pub fn field_offset(&self, record: RecordId, field_idx: u32) -> Option<u64> {
        self.record_layout(record)
            .and_then(|l| l.fields.get(field_idx as usize))
            .map(|f| f.byte_offset)
    }

    fn contains_flexible_array(&self, ty: CirTypeId) -> bool {
        match *self.get(self.unqualified(ty)) {
            CirType::Record(r) => self.record_layout(r).is_some_and(|l| l.has_flexible_array),
            CirType::Array { elem, .. } => self.contains_flexible_array(elem),
            _ => false,
        }
    }

    #[inline]
    pub fn is_flexible_array(&self, ty: CirTypeId) -> bool {
        matches!(*self.get(self.unqualified(ty)), CirType::Array { len: None, .. })
    }

    /// True if `ty` is a complete object type (can have its `sizeof` taken in C/C++).
    pub fn is_complete(&self, ty: CirTypeId) -> bool {
        match *self.get(ty) {
            CirType::Void | CirType::Func(_) => false,
            CirType::Array { elem, len } => len.is_some() && self.is_complete(elem),
            CirType::Record(rid) => self.data.records[rid.0 as usize].is_complete(),
            CirType::Qualified { base, .. } => self.is_complete(base),
            _ => true,
        }
    }

    #[inline]
    pub fn is_empty_cxx_record_type(&self, ty: CirTypeId) -> bool {
        match *self.get(self.unqualified(ty)) {
            CirType::Record(rid) => self.data.records[rid.0 as usize]
                .layout
                .as_ref()
                .is_some_and(|l| l.is_empty_cxx_record),
            _ => false,
        }
    }

    pub fn type_has_nontrivial_copy_or_dtor(&self, ty: CirTypeId) -> bool {
        match *self.get(self.unqualified(ty)) {
            CirType::Record(rid) => self.data.records[rid.0 as usize].has_nontrivial_copy_or_dtor,
            CirType::Array { elem, .. } => self.type_has_nontrivial_copy_or_dtor(elem),
            _ => false,
        }
    }

    pub fn type_has_unaligned_fields(&self, ty: CirTypeId) -> bool {
        match *self.get(self.unqualified(ty)) {
            CirType::Record(rid) => self.data.records[rid.0 as usize]
                .layout
                .as_ref()
                .is_some_and(|l| l.has_unaligned_fields),
            CirType::Array { elem, len } => {
                len != Some(0) && self.type_has_unaligned_fields(elem)
            }
            _ => false,
        }
    }

    /// `sizeof(ty)` in bytes (`0` for `Void` / incomplete array).
    pub fn size_of(&self, ty: CirTypeId) -> u64 {
        match *self.get(ty) {
            CirType::Void | CirType::Func(_) => 0,
            CirType::Bool => 1,
            CirType::Int { bits, .. } => u64::from(bits / 8).max(1),
            CirType::Float { bits, format } => match format {
                FloatFormat::X87Extended => 16,
                FloatFormat::Ieee | FloatFormat::BFloat16 => u64::from(bits / 8).max(1),
            },
            CirType::Complex { .. } => 2 * self.size_of(self.complex_element_ty(ty).unwrap()),
            CirType::NullPtr
            | CirType::Ptr { .. }
            | CirType::Ref { .. }
            | CirType::MemberDataPtr { .. } => u64::from(self.config.pointer_bytes),
            CirType::MemberFuncPtr { .. } => u64::from(self.config.pointer_bytes) * 2,
            CirType::Array { elem, len } => match len {
                Some(n) => self.size_of(elem) * n,
                None => 0,
            },
            CirType::Vector { elem, lanes } => {
                let raw = self.size_of(elem) * u64::from(lanes);
                if raw == 0 { 0 } else { raw.next_power_of_two() }
            }
            CirType::Record(rid) => self.data.records[rid.0 as usize]
                .layout
                .as_ref()
                .map_or(0, |l| l.total_size),
            CirType::Enum(eid) => self.size_of(self.data.enums[eid.0 as usize].underlying_ty),
            CirType::Qualified { base, .. } => self.size_of(base),
        }
    }

    /// Effective `_Alignof(ty)` in bytes (honoring GNU typedef `align_override` if present).
    pub fn align_of(&self, ty: CirTypeId) -> u32 {
        match *self.get(ty) {
            CirType::Qualified {
                base,
                align_override,
                ..
            } => align_override.unwrap_or_else(|| self.align_of(base)),
            _ => self.natural_align_of(ty),
        }
    }

    /// Natural hardware alignment of `ty` ignoring top-level typedef `align_override` attributes.
    pub fn natural_align_of(&self, ty: CirTypeId) -> u32 {
        match *self.get(ty) {
            CirType::Void | CirType::Bool | CirType::Func(_) => 1,
            CirType::Int { bits, .. } => u32::from(bits / 8).clamp(1, 16),
            CirType::Float { bits, format }
            | CirType::Complex {
                elem_bits: bits,
                format,
            } => match format {
                FloatFormat::X87Extended => 16,
                FloatFormat::Ieee | FloatFormat::BFloat16 => u32::from(bits / 8).clamp(1, 16),
            },
            CirType::NullPtr
            | CirType::Ptr { .. }
            | CirType::Ref { .. }
            | CirType::MemberDataPtr { .. }
            | CirType::MemberFuncPtr { .. } => self.config.pointer_bytes,
            CirType::Array { elem, .. } => self.align_of(elem),
            CirType::Vector { elem, lanes } => {
                let sz = self.size_of(elem) * u64::from(lanes);
                if sz == 0 {
                    1
                } else {
                    sz.next_power_of_two().min(64) as u32
                }
            }
            CirType::Record(rid) => self.data.records[rid.0 as usize]
                .layout
                .as_ref()
                .map_or(1, |l| l.align),
            CirType::Enum(eid) => {
                self.natural_align_of(self.data.enums[eid.0 as usize].underlying_ty)
            }
            CirType::Qualified { base, .. } => self.natural_align_of(base),
        }
    }

    /// Maximum natural scalar leaf alignment inside `ty` (used for $O(1)$ transitive SysV unaligned-field detection).
    pub fn max_natural_leaf_align_of(&self, ty: CirTypeId) -> u32 {
        match *self.get(self.unqualified(ty)) {
            CirType::Record(rid) => self.data.records[rid.0 as usize]
                .layout
                .as_ref()
                .map_or(1, |l| l.max_natural_leaf_align),
            CirType::Array { elem, len } => {
                if len == Some(0) {
                    1
                } else {
                    self.max_natural_leaf_align_of(elem)
                }
            }
            other_id_ty => {
                let _ = other_id_ty;
                self.natural_align_of(ty)
            }
        }
    }

    #[inline]
    pub fn is_void(&self, ty: CirTypeId) -> bool {
        matches!(*self.get(self.unqualified(ty)), CirType::Void)
    }

    #[inline]
    pub fn is_bool(&self, ty: CirTypeId) -> bool {
        matches!(*self.get(self.non_ref_unqualified(ty)), CirType::Bool)
    }

    #[inline]
    pub fn is_integer(&self, ty: CirTypeId) -> bool {
        matches!(
            *self.get(self.non_ref_unqualified(ty)),
            CirType::Bool | CirType::Int { .. }
        )
    }

    #[inline]
    pub fn is_integral_or_unscoped_enum(&self, ty: CirTypeId) -> bool {
        match *self.get(self.non_ref_unqualified(ty)) {
            CirType::Bool | CirType::Int { .. } => true,
            CirType::Enum(eid) => !self.data.enums[eid.0 as usize].is_scoped,
            _ => false,
        }
    }

    /// C11 §6.3.1.1 / C++ [conv.prom], for the fixed-width LP64 integer model.
    pub(crate) fn integer_promotion(&self, ty: CirTypeId) -> CirTypeId {
        let u = self.non_ref_unqualified(ty);
        match *self.get(u) {
            CirType::Bool | CirType::Int { bits: 1..32, .. } => Self::I32,
            CirType::Enum(eid) if !self.enum_def(eid).is_scoped => {
                self.integer_promotion(self.enum_def(eid).underlying_ty)
            }
            _ => u,
        }
    }

    /// Default promotions after lvalue conversion and decay. Only `float` promotes
    /// to `double`; `_Float16` and `__bf16` are distinct extended types.
    pub(crate) fn default_argument_promotion(&self, ty: CirTypeId) -> CirTypeId {
        let u = self.non_ref_unqualified(ty);
        if u == Self::F32 {
            Self::F64
        } else {
            self.integer_promotion(u)
        }
    }

    #[inline]
    pub fn is_float(&self, ty: CirTypeId) -> bool {
        matches!(
            *self.get(self.non_ref_unqualified(ty)),
            CirType::Float { .. }
        )
    }

    #[inline]
    pub fn is_complex(&self, ty: CirTypeId) -> bool {
        matches!(
            *self.get(self.non_ref_unqualified(ty)),
            CirType::Complex { .. }
        )
    }

    #[inline]
    pub fn is_real(&self, ty: CirTypeId) -> bool {
        self.is_integral_or_unscoped_enum(ty) || self.is_float(ty)
    }

    #[inline]
    pub fn is_arithmetic(&self, ty: CirTypeId) -> bool {
        self.is_real(ty) || self.is_complex(ty)
    }

    #[inline]
    pub fn is_pointer(&self, ty: CirTypeId) -> bool {
        matches!(
            *self.get(self.non_ref_unqualified(ty)),
            CirType::Ptr { .. }
        )
    }

    #[inline]
    pub fn is_vector(&self, ty: CirTypeId) -> bool {
        matches!(
            *self.get(self.non_ref_unqualified(ty)),
            CirType::Vector { .. }
        )
    }

    #[inline]
    pub fn is_scalar(&self, ty: CirTypeId) -> bool {
        matches!(
            *self.get(self.non_ref_unqualified(ty)),
            CirType::Bool
                | CirType::Int { .. }
                | CirType::Float { .. }
                | CirType::Complex { .. }
                | CirType::NullPtr
                | CirType::Ptr { .. }
                | CirType::Enum(_)
                | CirType::MemberDataPtr { .. }
                | CirType::MemberFuncPtr { .. }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpucc_algebra::ParallelCpuBackend;

    #[test]
    fn hash_consing_o1_equality_and_canonical_qualifiers() {
        let mut tbl = CirTypeTable::default();
        let p1 = tbl.intern_ptr_ext(CirTypeTable::I32, AddrSpace::Global, TypeQuals::CONST);
        let p2 = tbl.intern_ptr_ext(CirTypeTable::I32, AddrSpace::Global, TypeQuals::CONST);
        let p_shared = tbl.intern_ptr_ext(CirTypeTable::I32, AddrSpace::Shared, TypeQuals::CONST);
        assert_eq!(p1, p2);
        assert_ne!(p1, p_shared);

        // Nested cv-qualifiers flatten to identical `CirTypeId`.
        let c1 = tbl.intern_qualified(CirTypeTable::F32, TypeQuals::CONST);
        let cv1 = tbl.intern_qualified(c1, TypeQuals::VOLATILE);
        let v1 = tbl.intern_qualified(CirTypeTable::F32, TypeQuals::VOLATILE);
        let cv2 = tbl.intern_qualified(v1, TypeQuals::CONST);
        assert_eq!(cv1, cv2);

        // Array cv propagation: `const (int[4])` === `(const int)[4]`.
        let arr_i32 = tbl.intern_array(CirTypeTable::I32, Some(4));
        let const_arr = tbl.intern_qualified(arr_i32, TypeQuals::CONST);
        let const_i32 = tbl.intern_qualified(CirTypeTable::I32, TypeQuals::CONST);
        let arr_const_i32 = tbl.intern_array(const_i32, Some(4));
        assert_eq!(const_arr, arr_const_i32);

        // Distinct `fp16` vs `bf16` vs `f128` (`binary128`).
        assert_ne!(CirTypeTable::F16, CirTypeTable::BF16);
        assert_eq!(tbl.size_of(CirTypeTable::F16), 2);
        assert_eq!(tbl.size_of(CirTypeTable::BF16), 2);
        assert_eq!(tbl.size_of(CirTypeTable::F128), 16);
        assert_eq!(tbl.align_of(CirTypeTable::F128), 16);
        assert_eq!(tbl.size_of(CirTypeTable::I128), 16);
        assert_eq!(tbl.align_of(CirTypeTable::U128), 16);
    }

    #[test]
    fn simd_vectors_and_member_pointers() {
        let mut tbl = CirTypeTable::default();
        let v64 = tbl.intern_vector(CirTypeTable::F32, 2);
        let v128 = tbl.intern_vector(CirTypeTable::F32, 4);
        assert_eq!(tbl.size_of(v64), 8);
        assert_eq!(tbl.align_of(v64), 8);
        assert_eq!(tbl.size_of(v128), 16);
        assert_eq!(tbl.align_of(v128), 16);

        let (cls_id, _) = tbl.declare_record(Some("Widget".into()), RecordKind::CxxClass);
        let mdp = tbl.intern_member_data_ptr(cls_id, CirTypeTable::I32);
        let sig = tbl.intern_func_sig(FuncSig {
            ret_ty: CirTypeTable::VOID,
            params: vec![CirTypeTable::I32],
            is_variadic: false,
        });
        let mfp = tbl.intern_member_func_ptr(cls_id, sig);
        assert_eq!(tbl.size_of(mdp), 8);
        assert_eq!(tbl.align_of(mdp), 8);
        assert_eq!(tbl.size_of(mfp), 16);
        assert_eq!(tbl.align_of(mfp), 8);
    }

    #[test]
    fn gcc_under_aligned_typedef_vs_iso_alignas() {
        let mut tbl = CirTypeTable::default();

        // GCC `typedef uint16_t u16_unaligned __attribute__((aligned(1)));`
        let u16_unaligned = tbl.apply_gnu_typedef_align(CirTypeTable::U16, 1).unwrap();
        assert_eq!(tbl.size_of(u16_unaligned), 2);
        assert_eq!(tbl.align_of(u16_unaligned), 1);
        assert_eq!(tbl.natural_align_of(u16_unaligned), 2);

        // ISO `alignas(1)` on `uint16_t` MUST fail because `1 < natural_align(2)`.
        let iso_err = tbl.apply_iso_alignas(CirTypeTable::U16, 1).unwrap_err();
        assert_eq!(
            iso_err,
            LayoutError::IsoAlignasWeakensNaturalAlign {
                requested: 1,
                natural: 2
            }
        );

        // Struct containing `char` + `u16_unaligned` places `u16_unaligned` at offset 1 and
        // detects that the underlying `uint16_t` scalar sits at an unaligned offset (`1 % 2 != 0`).
        let (rid, _) = tbl
            .register_record(RecordSpec::c_struct(
                Some("WithUnalignedTypedef"),
                vec![
                    RecordMemberSpec::field("tag", CirTypeTable::U8),
                    RecordMemberSpec::field("val", u16_unaligned),
                ],
            ))
            .unwrap();
        let lay = tbl.record_layout(rid).unwrap();
        assert_eq!(lay.fields[0].byte_offset, 0);
        assert_eq!(lay.fields[1].byte_offset, 1);
        assert_eq!(lay.total_size, 3);
        assert_eq!(lay.align, 1);
        assert!(lay.has_unaligned_fields);

        // Over-aligned scalar typedef `typedef int i32_a16 __attribute__((aligned(16)));`
        // cannot form an array `i32_a16 arr[2]` because `4 % 16 != 0`.
        let i32_a16 = tbl.apply_gnu_typedef_align(CirTypeTable::I32, 16).unwrap();
        assert_eq!(tbl.size_of(i32_a16), 4);
        assert_eq!(tbl.align_of(i32_a16), 16);
        assert_eq!(
            tbl.try_intern_array(i32_a16, Some(2)),
            Err(LayoutError::OverAlignedArrayElement {
                elem_size: 4,
                elem_align: 16
            })
        );
    }

    #[test]
    fn packed_plus_aligned_and_nested_packed_detection() {
        let mut tbl = CirTypeTable::default();

        // `struct __attribute__((packed, aligned(8))) Header { uint8_t tag; uint32_t len; };`
        let mut spec = RecordSpec::c_struct(
            Some("Header"),
            vec![
                RecordMemberSpec::field("tag", CirTypeTable::U8),
                RecordMemberSpec::field("len", CirTypeTable::U32),
            ],
        );
        spec.packed = true;
        spec.align = Some(AlignSpec::GnuAligned(8));
        let (rid, _) = tbl.register_record(spec).unwrap();
        let lay = tbl.record_layout(rid).unwrap();
        assert_eq!(lay.fields[0].byte_offset, 0);
        assert_eq!(lay.fields[1].byte_offset, 1);
        assert_eq!(lay.data_size, 5);
        assert_eq!(lay.total_size, 8);
        assert_eq!(lay.align, 8);
        assert!(lay.has_unaligned_fields);

        // `struct __attribute__((packed)) P1 { int a; };` -> `a` at 0 IS aligned inside `P1`,
        // BUT `struct Outer { char c; struct P1 p; };` places `p` at offset 1 -> `Outer` IS unaligned!
        let mut p1_spec = RecordSpec::c_struct(
            Some("P1"),
            vec![RecordMemberSpec::field("a", CirTypeTable::I32)],
        );
        p1_spec.packed = true;
        let (p1_rid, p1_ty) = tbl.register_record(p1_spec).unwrap();
        let p1_lay = tbl.record_layout(p1_rid).unwrap();
        assert!(!p1_lay.has_unaligned_fields);
        assert_eq!(p1_lay.align, 1);
        assert_eq!(p1_lay.max_natural_leaf_align, 4);

        let (outer_rid, _) = tbl
            .register_record(RecordSpec::c_struct(
                Some("Outer"),
                vec![
                    RecordMemberSpec::field("c", CirTypeTable::U8),
                    RecordMemberSpec::field("p", p1_ty),
                ],
            ))
            .unwrap();
        let outer_lay = tbl.record_layout(outer_rid).unwrap();
        assert_eq!(outer_lay.fields[1].byte_offset, 1);
        assert!(outer_lay.has_unaligned_fields);
    }

    #[test]
    fn normal_and_packed_bitfields_and_target_unnamed_rules() {
        // 1. Packed bitfields straddling byte boundaries: `(byte_offset, bit_offset_in_byte, bit_width, packed_byte_span)`
        let mut tbl = CirTypeTable::new(TargetLayoutConfig::sysv_amd64());
        let mut pbf_spec = RecordSpec::c_struct(
            Some("PackedBf"),
            vec![
                RecordMemberSpec::bitfield(Some("a"), CirTypeTable::U32, 5),
                RecordMemberSpec::bitfield(Some("b"), CirTypeTable::U32, 14),
                RecordMemberSpec::bitfield(Some("c"), CirTypeTable::U32, 5),
            ],
        );
        pbf_spec.packed = true;
        let (pbf_rid, _) = tbl.register_record(pbf_spec).unwrap();
        let pbf_lay = tbl.record_layout(pbf_rid).unwrap();
        assert_eq!(pbf_lay.total_size, 3);
        assert_eq!(pbf_lay.align, 1);
        assert_eq!(pbf_lay.bitfields[0].lsb_byte_offset, 0);
        assert_eq!(pbf_lay.bitfields[0].bit_offset_in_byte, 0);
        assert_eq!(pbf_lay.bitfields[0].packed_byte_span, 1);
        // `b` starts at bit 5 (byte 0, bit 5) and spans bits 5..19 -> bytes 0, 1, 2 (`packed_byte_span == 3`)!
        assert_eq!(pbf_lay.bitfields[1].lsb_byte_offset, 0);
        assert_eq!(pbf_lay.bitfields[1].bit_offset_in_byte, 5);
        assert_eq!(pbf_lay.bitfields[1].bit_width, 14);
        assert_eq!(pbf_lay.bitfields[1].packed_byte_span, 3);

        // 2. Normal storage-unit bitfield straddling `u32` boundary + AAPCS64 vs SysV unnamed bitfield alignment.
        let unnamed_spec = RecordSpec::c_struct(
            Some("UnnamedBfAlign"),
            vec![
                RecordMemberSpec::field("ch", CirTypeTable::U8),
                RecordMemberSpec::bitfield(None, CirTypeTable::U32, 4),
            ],
        );
        let (sysv_rid, _) = tbl.register_record(unnamed_spec.clone()).unwrap();
        assert_eq!(tbl.record_layout(sysv_rid).unwrap().align, 1);
        assert_eq!(tbl.record_layout(sysv_rid).unwrap().total_size, 2);

        let mut aapcs_tbl = CirTypeTable::new(TargetLayoutConfig::aapcs64());
        let (arm_rid, _) = aapcs_tbl.register_record(unnamed_spec).unwrap();
        assert_eq!(aapcs_tbl.record_layout(arm_rid).unwrap().align, 4);
        assert_eq!(aapcs_tbl.record_layout(arm_rid).unwrap().total_size, 4);
    }

    #[test]
    fn flexible_array_member_and_parallel_affine_scan() {
        let mut tbl = CirTypeTable::default();
        let fam_f64 = tbl.intern_array(CirTypeTable::F64, None);
        let backend = ParallelCpuBackend::with_threads_and_grain(4, 1);
        let (rid, _) = tbl
            .register_record_with_backend(
                RecordSpec::c_struct(
                    Some("Packet"),
                    vec![
                        RecordMemberSpec::field("tag", CirTypeTable::U8),
                        RecordMemberSpec::field("len", CirTypeTable::U16),
                        RecordMemberSpec::field("payload", fam_f64),
                    ],
                ),
                &backend,
            )
            .unwrap();
        let lay = tbl.record_layout(rid).unwrap();
        assert!(lay.has_flexible_array);
        assert_eq!(lay.fields[0].byte_offset, 0);
        assert_eq!(lay.fields[1].byte_offset, 2);
        assert_eq!(lay.fields[2].byte_offset, 8);
        assert!(lay.fields[2].is_flexible_array);
        assert_eq!(lay.align, 8);
        assert_eq!(lay.total_size, 8);
    }

    #[test]
    fn itanium_cxx_ebo_duplicate_empty_bases_vptr_and_tail_padding() {
        let mut tbl = CirTypeTable::default();

        // `struct Empty {};` -> `sizeof == 1`, `data_size == 0`, `is_empty_cxx_record == true`.
        let (empty_rid, _) = tbl
            .register_record(RecordSpec::cxx_class(Some("Empty"), vec![], vec![]))
            .unwrap();
        let empty_lay = tbl.record_layout(empty_rid).unwrap();
        assert_eq!(empty_lay.total_size, 1);
        assert_eq!(empty_lay.data_size, 0);
        assert!(empty_lay.is_empty_cxx_record);

        // EBO: `struct SingleEbo : Empty { int x; };` -> `sizeof == 4`, `Empty` at 0, `x` at 0!
        let (ebo_rid, _) = tbl
            .register_record(RecordSpec::cxx_class(
                Some("SingleEbo"),
                vec![BaseSpec {
                    record: empty_rid,
                    is_virtual: false,
                }],
                vec![RecordMemberSpec::field("x", CirTypeTable::I32)],
            ))
            .unwrap();
        let ebo_lay = tbl.record_layout(ebo_rid).unwrap();
        assert_eq!(ebo_lay.bases[0].byte_offset, 0);
        assert!(ebo_lay.bases[0].is_empty_optimized);
        assert_eq!(ebo_lay.fields[0].byte_offset, 0);
        assert_eq!(ebo_lay.total_size, 4);

        // Duplicate empty base conflict:
        // `struct A : Empty {}; struct B : Empty {}; struct C : A, B {};` -> `A` at 0, `B` at 1, `sizeof(C) == 2`!
        let (a_rid, _) = tbl
            .register_record(RecordSpec::cxx_class(
                Some("A"),
                vec![BaseSpec {
                    record: empty_rid,
                    is_virtual: false,
                }],
                vec![],
            ))
            .unwrap();
        let (b_rid, _) = tbl
            .register_record(RecordSpec::cxx_class(
                Some("B"),
                vec![BaseSpec {
                    record: empty_rid,
                    is_virtual: false,
                }],
                vec![],
            ))
            .unwrap();
        let (c_rid, _) = tbl
            .register_record(RecordSpec::cxx_class(
                Some("C"),
                vec![
                    BaseSpec {
                        record: a_rid,
                        is_virtual: false,
                    },
                    BaseSpec {
                        record: b_rid,
                        is_virtual: false,
                    },
                ],
                vec![],
            ))
            .unwrap();
        let c_lay = tbl.record_layout(c_rid).unwrap();
        assert_eq!(c_lay.bases[0].byte_offset, 0);
        assert_eq!(c_lay.bases[1].byte_offset, 1);
        assert_eq!(c_lay.total_size, 2);

        // Polymorphic primary base selection + non-POD tail-padding reuse:
        // `struct NonPoly { int a; };` (4B)
        // `struct PolyBase { virtual ~PolyBase(); double d; char tag; };` (`vptr` 8B + `d` 8B + `tag` 1B -> `data_size = 17`, `total_size = 24`)
        // `struct Derived : NonPoly, PolyBase { char extra; };`
        // -> `PolyBase` chosen as primary base at offset 0 (sharing `vptr` at 0!),
        //    `NonPoly` placed at `align_up(17, 4) = 20`..`24`, `extra` at `24`, `total_size = 32`!
        let (nonpoly_rid, _) = tbl
            .register_record(RecordSpec::cxx_class(
                Some("NonPoly"),
                vec![],
                vec![RecordMemberSpec::field("a", CirTypeTable::I32)],
            ))
            .unwrap();

        let mut poly_spec = RecordSpec::cxx_class(
            Some("PolyBase"),
            vec![],
            vec![
                RecordMemberSpec::field("d", CirTypeTable::F64),
                RecordMemberSpec::field("tag", CirTypeTable::I8),
            ],
        );
        poly_spec.declares_virtual = true;
        poly_spec.special_members = RecordSpecialMembers::nontrivial_copy_or_dtor();
        let (poly_rid, _) = tbl.register_record(poly_spec).unwrap();
        let poly_lay = tbl.record_layout(poly_rid).unwrap();
        assert_eq!(poly_lay.vptr_offset, Some(0));
        assert!(poly_lay.introduces_own_vptr);
        assert_eq!(poly_lay.data_size, 17);
        assert_eq!(poly_lay.total_size, 24);

        let mut derived_spec = RecordSpec::cxx_class(
            Some("Derived"),
            vec![
                BaseSpec {
                    record: nonpoly_rid,
                    is_virtual: false,
                },
                BaseSpec {
                    record: poly_rid,
                    is_virtual: false,
                },
            ],
            vec![RecordMemberSpec::field("extra", CirTypeTable::I8)],
        );
        derived_spec.declares_virtual = true;
        let (derived_rid, _) = tbl.register_record(derived_spec).unwrap();
        let d_lay = tbl.record_layout(derived_rid).unwrap();
        assert_eq!(d_lay.vptr_offset, Some(0));
        assert!(!d_lay.introduces_own_vptr);
        // `bases[1]` (`PolyBase`) is primary at offset 0; `bases[0]` (`NonPoly`) packs at offset 20!
        assert_eq!(d_lay.bases[1].byte_offset, 0);
        assert!(d_lay.bases[1].is_primary);
        assert_eq!(d_lay.bases[0].byte_offset, 20);
        assert_eq!(d_lay.fields[0].byte_offset, 24);
        assert_eq!(d_lay.total_size, 32);
        assert_eq!(tbl.derived_to_base_offset(derived_rid, nonpoly_rid), Some(20));
        assert_eq!(tbl.derived_to_base_offset(derived_rid, poly_rid), Some(0));
        assert!(tbl.record_def(derived_rid).has_nontrivial_copy_or_dtor);
    }
}

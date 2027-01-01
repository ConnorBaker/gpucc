//! Declarative, Self-Contained Multi-Target Calling-Convention & `va_list` ABI Classifier
//! ([`TargetAbi`], [`Aapcs64Abi`], [`SysvAmd64Abi`], [`NvptxAbi`]).
//!
//! Decouples 100% of target calling-convention details from C/C++/CUDA frontends and high-level
//! `CIR`, mapping any [`FuncSig`] + [`CirTypeTable`] into an explicit [`AbiFunctionPlan`]:
//! - **AArch64 Linux (`Aapcs64Abi`)**: Arm AAPCS64 (`IHI0055`) + Arm Itanium C++64 ABI (`IHI0059`),
//!   including `x8` indirect result (`IndirectSret { via_x8: true }`), HFA (`1..=4` `fp16`/`f32`/`f64`/`binary128`
//!   in `h0..h3` / `s0..s3` / `d0..d3` / `q0..q3`), HVA (`1..=4` 64-bit / 128-bit SIMD vectors such
//!   as OpenCV `cv::v_float32x4`), even-register GPR-pair alignment for naturally 16B-aligned composites,
//!   1-byte GPR passing of trivially copyable empty C++ classes, caller-copied `IndirectByRef` for
//!   `> 16`B non-HFA/non-HVA aggregates, and 32-byte `struct __va_list` ([`VaListLayout::Aapcs64VaList`]).
//! - **x86-64 Linux (`SysvAmd64Abi`)**: System V AMD64 psABI 1.0 §3.2.3 + Itanium C++ ABI,
//!   order-sensitive field classification with a conservative [`EightbyteClass::merge`] join,
//!   hidden `%rdi` indirect return (`IndirectSret { via_x8: false }`), `[NoClass, NoClass]` zero-register
//!   passing of trivial empty C++ structs, `[Sse, SseUp]` single-XMM passing of 128-bit SIMD vector
//!   wrappers (`cv::v_float32x4`) vs `[Sse, Sse]` dual-XMM passing of `alignas(16) Float4`,
//!   `MEMORY` stack passing of unaligned `packed` / GCC under-aligned typedef structs, x87 `long double`,
//!   and 24-byte `__va_list_tag[1]` ([`VaListLayout::SysvAmd64VaList`]).
//! - **NVIDIA 64-bit PTX (`NvptxAbi`)**: PTX 8.x `.param` state-space ABI for scalars, aggregates,
//!   and `__device__` non-trivial C++ references, plus 8-byte pointer `va_list`
//!   ([`VaListLayout::NvptxPtrVaList`]).

use gpucc_algebra::align_up_u64;

use crate::types::{
    CirType, CirTypeId, CirTypeTable, FloatFormat, FuncSig, RecordId, RecordMemberIndex,
    RecordMemberSpec, RecordSpec,
};

/// System V AMD64 ABI §3.2.3 eightbyte register-class join-semilattice ($\bot = \text{NoClass}$,
/// $\top = \text{Memory}$).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EightbyteClass {
    NoClass,
    Integer,
    Sse,
    SseUp,
    X87,
    X87Up,
    Memory,
}

impl EightbyteClass {
    /// Conservative, associative class join for parallel reductions. The exact
    /// psABI field merger is order-sensitive for `INTEGER`/`X87`/`SSE` triples;
    /// `SysvAmd64Abi` uses the exact rule when classifying the members of a real object.
    #[inline]
    pub const fn merge(self, other: Self) -> Self {
        use EightbyteClass::*;
        match (self, other) {
            (a, b) if a as u8 == b as u8 => a,
            (NoClass, x) | (x, NoClass) => x,
            (Memory, _) | (_, Memory) => Memory,
            (X87 | X87Up, _) | (_, X87 | X87Up) => Memory,
            (Integer, _) | (_, Integer) => Integer,
            (_, _) => Sse,
        }
    }

    /// §3.2.3(4): INTEGER takes precedence over X87 and X87UP. An integer
    /// array in a union can cover both halves of a `long double`, in which
    /// case there is no orphan X87UP left for post-merger cleanup.
    fn merge_field(self, other: Self) -> Self {
        use EightbyteClass::*;
        match (self, other) {
            (Memory, _) | (_, Memory) => Memory,
            (Integer, _) | (_, Integer) => Integer,
            _ => self.merge(other),
        }
    }
}

/// Abstract hardware register class assigned to a direct-register argument or return value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AbiRegClass {
    /// Single general-purpose register (`x0..x7` on AAPCS64, `%rdi..%r9` / `%rax` on SysV, `.param` scalar on NVPTX).
    Gpr,
    /// Consecutive/paired general-purpose registers (`(xN, xN+1)` on AAPCS64, `(%rax, %rdx)` on SysV).
    GprPair,
    /// Scalar floating-point register (`16` H-reg, `32` S/XMM, `64` D/XMM, `128` `binary128` Q/XMM).
    FpScalar {
        bits: u16,
    },
    /// 64-bit SIMD short vector (`d0..d7`).
    SimdV64,
    /// 128-bit SIMD short vector (`q0..q7` on AAPCS64, `%xmm0..%xmm7` on SysV).
    SimdV128,
    /// AAPCS64 Homogeneous Floating-Point Aggregate (`1..=4` identical FP scalars of `16`, `32`, `64`, or `128` bits).
    Hfa {
        elem_bits: u16,
        count: u8,
    },
    /// AAPCS64 Homogeneous Short-Vector Aggregate (`1..=4` identical `64`-bit or `128`-bit SIMD vectors).
    Hva { elem_bits: u16, count: u8 },
    /// SysV AMD64 §3.2.3, Returning of Values rule 8: `COMPLEX_X87`
    /// returns real in `%st(0)` and imaginary in `%st(1)`. Passing rule 5
    /// puts the corresponding argument in stack memory, not a GPR pointer.
    ComplexX87,
    /// System V AMD64 1-to-2 eightbyte classification tuple (`[eb0, eb1]`).
    SysvEightbytes([EightbyteClass; 2]),
}

/// Target-lowered return-value passing plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AbiReturnPlan {
    Void,
    DirectReg(AbiRegClass),
    /// Caller allocates result storage and passes its pointer:
    /// - `via_x8: true` on AAPCS64 (`x8` indirect result register `XR`, leaving `x0` untouched!),
    /// - `via_x8: false` on SysV AMD64 (`%rdi` hidden parameter #0, returned in `%rax`) & NVPTX device.
    IndirectSret {
        via_x8: bool,
    },
    /// NVPTX `.func (.param .align A .b8 retval[size])` by-value parameter-space aggregate return.
    ParamMemory {
        size: u64,
        align: u32,
    },
}

/// Target-lowered per-parameter passing plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AbiArgPlan {
    DirectReg(AbiRegClass),
    /// Passed as a 64-bit pointer to an object in memory:
    /// - `caller_copy: true` for AAPCS64 `> 16`B non-HFA/non-HVA aggregates AND Itanium C++
    ///   classes with non-trivial copy/move constructor or destructor!
    IndirectByRef {
        caller_copy: bool,
    },
    /// Passed by value in outgoing stack / `.param` memory (`size` bytes, aligned to `align`).
    StackMemory {
        size: u64,
        align: u32,
    },
}

/// Target-specific `va_list` representation descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VaListLayout {
    /// AAPCS64 `struct __va_list` (`32` bytes, `8`-byte aligned; passed by value as `> 16`B struct -> `IndirectByRef`).
    Aapcs64VaList,
    /// System V AMD64 `struct __va_list_tag[1]` (`24` bytes, `8`-byte aligned; decays to `__va_list_tag*` in parameter position).
    SysvAmd64VaList,
    /// NVPTX 64-bit variadic argument buffer pointer (`void*`, `8` bytes, `8`-byte aligned).
    NvptxPtrVaList,
}

impl VaListLayout {
    #[inline]
    pub const fn size_bytes(self) -> u64 {
        match self {
            Self::Aapcs64VaList => 32,
            Self::SysvAmd64VaList => 24,
            Self::NvptxPtrVaList => 8,
        }
    }

    #[inline]
    pub const fn align_bytes(self) -> u32 {
        8
    }
}

/// Complete lowered calling-convention plan for a [`FuncSig`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbiFunctionPlan {
    pub ret: AbiReturnPlan,
    pub args: Vec<AbiArgPlan>,
    /// Starting hardware register index (`0..8`) for each argument carried in register(s)
    /// (including `IndirectByRef` pointers when a GPR is available), or `None` when on stack / `NoClass`.
    pub arg_reg_indices: Vec<Option<u8>>,
    /// On SysV AMD64, the register of each aggregate eightbyte in its own bank.
    /// `SseUp` shares the previous XMM. Both entries are `None` for a spill,
    /// scalars and invisible references. Empty on other targets.
    pub sysv_eightbyte_reg_indices: Vec<[Option<u8>; 2]>,
    /// SysV `%al` for a variadic call (XMMs consumed, including fixed arguments).
    /// A declaration-only plan counts just the named arguments.
    pub sysv_variadic_xmm_count: Option<u8>,
    /// Outgoing stack / `.param` byte offset for each stack-resident argument (including spilled `IndirectByRef` pointers).
    pub stack_arg_offsets: Vec<Option<u64>>,
    /// Total 16-byte-aligned outgoing stack frame bytes required for stack parameters.
    pub total_stack_arg_bytes: u64,
    pub is_variadic: bool,
    pub va_list_layout: VaListLayout,
}

/// Declarative calling-convention classifier for a target architecture.
pub trait TargetAbi {
    fn target_name(&self) -> &'static str;
    fn va_list_layout(&self) -> VaListLayout;
    /// Classify the declaration's named parameters. `is_variadic` does not
    /// imply that any of the declared `params` undergo default promotions.
    fn classify_function(&self, types: &CirTypeTable, sig: &FuncSig) -> AbiFunctionPlan;

    /// Classify a call with `unnamed` additional argument types after the fixed
    /// parameters. The caller should supply checked rvalue types (in particular
    /// for bitfields); default scalar promotions are idempotent. Linux AAPCS64
    /// and SysV allocate both parts in one pass, with no register-bank reset.
    /// `None` indicates extra arguments to a non-variadic declaration.
    fn classify_call(
        &self,
        types: &CirTypeTable,
        sig: &FuncSig,
        unnamed: &[CirTypeId],
    ) -> Option<AbiFunctionPlan> {
        if unnamed.is_empty() {
            return Some(self.classify_function(types, sig));
        }
        if !sig.is_variadic {
            return None;
        }
        let mut call = sig.clone();
        call.params.extend(
            unnamed
                .iter()
                .map(|&ty| types.default_argument_promotion(ty)),
        );
        Some(self.classify_function(types, &call))
    }

    /// Construct and intern the exact C/C++ `va_list` [`CirTypeId`] for this target inside `types`.
    fn register_va_list_type(&self, types: &mut CirTypeTable) -> CirTypeId {
        let void_ptr = types.intern_ptr(CirTypeTable::VOID);
        match self.va_list_layout() {
            VaListLayout::Aapcs64VaList => {
                let (_, tid) = types
                    .register_record(RecordSpec::c_struct(
                        Some("__va_list"),
                        vec![
                            RecordMemberSpec::field("__stack", void_ptr),
                            RecordMemberSpec::field("__gr_top", void_ptr),
                            RecordMemberSpec::field("__vr_top", void_ptr),
                            RecordMemberSpec::field("__gr_offs", CirTypeTable::I32),
                            RecordMemberSpec::field("__vr_offs", CirTypeTable::I32),
                        ],
                    ))
                    .expect("valid AAPCS64 __va_list struct");
                tid
            }
            VaListLayout::SysvAmd64VaList => {
                let (_, tag_ty) = types
                    .register_record(RecordSpec::c_struct(
                        Some("__va_list_tag"),
                        vec![
                            RecordMemberSpec::field("gp_offset", CirTypeTable::U32),
                            RecordMemberSpec::field("fp_offset", CirTypeTable::U32),
                            RecordMemberSpec::field("overflow_arg_area", void_ptr),
                            RecordMemberSpec::field("reg_save_area", void_ptr),
                        ],
                    ))
                    .expect("valid SysV __va_list_tag struct");
                types.intern_array(tag_ty, Some(1))
            }
            VaListLayout::NvptxPtrVaList => void_ptr,
        }
    }
}

/// A GNU transparent union uses the first member's calling convention, even
/// when another member determines the union's alignment. Apply only at a call
/// boundary: an embedded union is still a union for layout and classification.
fn call_abi_type(types: &CirTypeTable, mut ty: CirTypeId) -> CirTypeId {
    while let Some(layout) = types.transparent_union_layout(ty) {
        ty = layout
            .member_type(0)
            .expect("validated non-empty transparent union");
    }
    ty
}

/// Normalize a parameter type per C/C++ parameter adjustment rules (`T[N] -> T*`, `R(A) -> R(*)(A)`).
fn normalize_param_abi_type(types: &CirTypeTable, ty: CirTypeId) -> (CirTypeId, bool) {
    let u = types.unqualified(ty);
    match *types.get(u) {
        CirType::Ref { .. } | CirType::Array { .. } | CirType::Func(_) => (u, true),
        _ => (u, false),
    }
}

// ================================================================================================
// 1. AArch64 Linux AAPCS64 + Arm Itanium C++64 ABI (`Aapcs64Abi`)
// ================================================================================================

#[derive(Clone, Copy, Debug, Default)]
pub struct Aapcs64Abi;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AapcsHomogeneousKind {
    Fp { elem_bits: u16 },
    Vec { vec_bits: u16 },
}

impl Aapcs64Abi {
    /// AAPCS64 §5.9.5 Homogeneous Floating-Point / Short-Vector Aggregate check:
    /// `1..=4` identical FP fundamental types (half formats count as one type) or `64`/`128`-bit
    /// short vectors with **zero padding** (`total_size == count * elem_bytes`), supporting nested
    /// structs, arrays, and homogeneous unions while rejecting bitfields and empty structs.
    fn classify_homogeneous_aggregate(
        types: &CirTypeTable,
        rid: RecordId,
    ) -> Option<(AapcsHomogeneousKind, u8)> {
        let rec = types.record_def(rid);
        let lay = rec.layout.as_ref()?;
        if lay.is_empty_cxx_record
            || lay.total_size == 0
            || !lay.bitfields.is_empty()
            || lay.vptr_offset.is_some()
            || lay.has_flexible_array
            || lay.has_unaligned_fields
        {
            return None;
        }

        let mut common_kind: Option<AapcsHomogeneousKind> = None;
        let mut total_count: u32 = 0;

        if rec.kind.is_union() {
            if lay.fields.is_empty() {
                return None;
            }
            for f in &lay.fields {
                let (k, cnt) = Self::classify_homogeneous_member_type(types, f.ty)?;
                if let Some(prev) = common_kind {
                    if prev != k {
                        return None;
                    }
                } else {
                    common_kind = Some(k);
                }
                total_count = total_count.max(cnt);
            }
        } else {
            for b in &lay.bases {
                let b_lay = types.record_layout(b.record)?;
                if b_lay.is_empty_cxx_record {
                    continue;
                }
                let (k, cnt) = Self::classify_homogeneous_aggregate(types, b.record)?;
                if let Some(prev) = common_kind {
                    if prev != k {
                        return None;
                    }
                } else {
                    common_kind = Some(k);
                }
                total_count = total_count.checked_add(u32::from(cnt))?;
            }
            for f in &lay.fields {
                if types.is_empty_cxx_record_type(f.ty) {
                    continue;
                }
                let (k, cnt) = Self::classify_homogeneous_member_type(types, f.ty)?;
                if let Some(prev) = common_kind {
                    if prev != k {
                        return None;
                    }
                } else {
                    common_kind = Some(k);
                }
                total_count = total_count.checked_add(cnt)?;
            }
        }

        let kind = common_kind?;
        if total_count == 0 || total_count > 4 {
            return None;
        }
        let elem_bytes = match kind {
            AapcsHomogeneousKind::Fp { elem_bits } => u64::from(elem_bits / 8),
            AapcsHomogeneousKind::Vec { vec_bits } => u64::from(vec_bits / 8),
        };
        if lay.total_size != u64::from(total_count) * elem_bytes {
            return None;
        }
        Some((kind, total_count as u8))
    }

    fn classify_homogeneous_member_type(
        types: &CirTypeTable,
        ty: CirTypeId,
    ) -> Option<(AapcsHomogeneousKind, u32)> {
        match *types.get(types.unqualified(ty)) {
            CirType::Float { bits, format }
                if matches!(bits, 16 | 32 | 64 | 128) && format != FloatFormat::X87Extended =>
            {
                Some((AapcsHomogeneousKind::Fp { elem_bits: bits }, 1))
            }
            // C11 §6.2.5: a complex object is represented as two reals. Count
            // both leaves inside a containing struct, union or array as well.
            CirType::Complex {
                elem_bits: bits @ (16 | 32 | 64 | 128),
                format: FloatFormat::Ieee,
            } => Some((AapcsHomogeneousKind::Fp { elem_bits: bits }, 2)),
            CirType::Vector { .. } => {
                let sz = types.size_of(ty);
                if sz == 8 || sz == 16 {
                    Some((
                        AapcsHomogeneousKind::Vec {
                            vec_bits: (sz * 8) as u16,
                        },
                        1,
                    ))
                } else {
                    None
                }
            }
            CirType::Record(sub_rid) => {
                let (k, c) = Self::classify_homogeneous_aggregate(types, sub_rid)?;
                Some((k, u32::from(c)))
            }
            CirType::Array {
                elem,
                len: Some(len),
            } => {
                if len == 0 || len > 4 {
                    return None;
                }
                let (k, c) = Self::classify_homogeneous_member_type(types, elem)?;
                let prod = c.checked_mul(len as u32)?;
                (prod <= 4).then_some((k, prod))
            }
            _ => None,
        }
    }

    fn classify_return_type(types: &CirTypeTable, ret_ty: CirTypeId) -> AbiReturnPlan {
        let u = types.unqualified(call_abi_type(types, ret_ty));
        match *types.get(u) {
            CirType::Void => AbiReturnPlan::Void,
            CirType::Ref { .. }
            | CirType::Ptr { .. }
            | CirType::NullPtr
            | CirType::Bool
            | CirType::MemberDataPtr { .. } => AbiReturnPlan::DirectReg(AbiRegClass::Gpr),
            CirType::MemberFuncPtr { .. } => AbiReturnPlan::DirectReg(AbiRegClass::GprPair),
            CirType::Enum(eid) => {
                Self::classify_return_type(types, types.enum_def(eid).underlying_ty)
            }
            CirType::Int { bits, .. } => {
                if bits <= 64 {
                    AbiReturnPlan::DirectReg(AbiRegClass::Gpr)
                } else {
                    AbiReturnPlan::DirectReg(AbiRegClass::GprPair)
                }
            }
            CirType::Float { bits, .. } => {
                AbiReturnPlan::DirectReg(AbiRegClass::FpScalar { bits })
            }
            CirType::Vector { .. } => {
                let sz = types.size_of(u);
                if sz <= 8 {
                    AbiReturnPlan::DirectReg(AbiRegClass::SimdV64)
                } else if sz == 16 {
                    AbiReturnPlan::DirectReg(AbiRegClass::SimdV128)
                } else {
                    AbiReturnPlan::IndirectSret { via_x8: true }
                }
            }
            CirType::Record(_) | CirType::Complex { .. } => {
                if types.type_has_nontrivial_copy_or_dtor(u) {
                    return AbiReturnPlan::IndirectSret { via_x8: true };
                }
                if let Some((hkind, count)) = Self::classify_homogeneous_member_type(types, u) {
                    let count = count as u8;
                    return match hkind {
                        AapcsHomogeneousKind::Fp { elem_bits } => {
                            AbiReturnPlan::DirectReg(AbiRegClass::Hfa { elem_bits, count })
                        }
                        AapcsHomogeneousKind::Vec { vec_bits } => {
                            AbiReturnPlan::DirectReg(AbiRegClass::Hva {
                                elem_bits: vec_bits,
                                count,
                            })
                        }
                    };
                }
                let sz = types.size_of(u);
                if sz == 0 {
                    AbiReturnPlan::Void
                } else if sz <= 8 {
                    AbiReturnPlan::DirectReg(AbiRegClass::Gpr)
                } else if sz <= 16 {
                    AbiReturnPlan::DirectReg(AbiRegClass::GprPair)
                } else {
                    AbiReturnPlan::IndirectSret { via_x8: true }
                }
            }
            CirType::Array { .. } | CirType::Func(_) | CirType::Qualified { .. } => {
                AbiReturnPlan::DirectReg(AbiRegClass::Gpr)
            }
        }
    }
}

impl TargetAbi for Aapcs64Abi {
    fn target_name(&self) -> &'static str {
        "aarch64-unknown-linux-gnu"
    }

    fn va_list_layout(&self) -> VaListLayout {
        VaListLayout::Aapcs64VaList
    }

    fn classify_function(&self, types: &CirTypeTable, sig: &FuncSig) -> AbiFunctionPlan {
        let ret = Self::classify_return_type(types, sig.ret_ty);
        // AAPCS64 §6.9: `x8` carries the indirect result location without consuming `x0`!
        let mut ngrn: u8 = 0;
        let mut nsrn: u8 = 0;
        let mut nsaa: u64 = 0;

        let mut args = Vec::with_capacity(sig.params.len());
        let mut arg_reg_indices = Vec::with_capacity(sig.params.len());
        let mut stack_arg_offsets = Vec::with_capacity(sig.params.len());

        let alloc_stack = |nsaa_cursor: &mut u64, size: u64, align: u32| -> u64 {
            let slot_align = u64::from(align.max(8));
            let off = align_up_u64(*nsaa_cursor, slot_align);
            *nsaa_cursor = off + align_up_u64(size.max(1), 8);
            off
        };

        for &raw_pty in &sig.params {
            let raw_pty = call_abi_type(types, raw_pty);
            let (pty, decayed_to_ptr) = normalize_param_abi_type(types, raw_pty);
            if decayed_to_ptr {
                if ngrn < 8 {
                    let r = ngrn;
                    ngrn += 1;
                    args.push(AbiArgPlan::DirectReg(AbiRegClass::Gpr));
                    arg_reg_indices.push(Some(r));
                    stack_arg_offsets.push(None);
                } else {
                    let off = alloc_stack(&mut nsaa, 8, 8);
                    args.push(AbiArgPlan::StackMemory { size: 8, align: 8 });
                    arg_reg_indices.push(None);
                    stack_arg_offsets.push(Some(off));
                }
                continue;
            }

            let resolved_ty = match *types.get(pty) {
                CirType::Enum(eid) => types.unqualified(types.enum_def(eid).underlying_ty),
                _ => pty,
            };

            match *types.get(resolved_ty) {
                CirType::Bool
                | CirType::NullPtr
                | CirType::Ptr { .. }
                | CirType::MemberDataPtr { .. } => {
                    if ngrn < 8 {
                        let r = ngrn;
                        ngrn += 1;
                        args.push(AbiArgPlan::DirectReg(AbiRegClass::Gpr));
                        arg_reg_indices.push(Some(r));
                        stack_arg_offsets.push(None);
                    } else {
                        let off = alloc_stack(&mut nsaa, 8, 8);
                        args.push(AbiArgPlan::StackMemory { size: 8, align: 8 });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(Some(off));
                    }
                }
                CirType::Int { bits, .. } if bits <= 64 => {
                    if ngrn < 8 {
                        let r = ngrn;
                        ngrn += 1;
                        args.push(AbiArgPlan::DirectReg(AbiRegClass::Gpr));
                        arg_reg_indices.push(Some(r));
                        stack_arg_offsets.push(None);
                    } else {
                        let off = alloc_stack(&mut nsaa, 8, 8);
                        args.push(AbiArgPlan::StackMemory { size: 8, align: 8 });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(Some(off));
                    }
                }
                CirType::Int { .. } => {
                    // 128-bit integer (`__int128`): 16-byte aligned -> even GPR pair (`Stage C.8`).
                    let even_ngrn = (ngrn + 1) & !1;
                    if even_ngrn + 2 <= 8 {
                        ngrn = even_ngrn + 2;
                        args.push(AbiArgPlan::DirectReg(AbiRegClass::GprPair));
                        arg_reg_indices.push(Some(even_ngrn));
                        stack_arg_offsets.push(None);
                    } else {
                        ngrn = 8;
                        let off = alloc_stack(&mut nsaa, 16, 16);
                        args.push(AbiArgPlan::StackMemory {
                            size: 16,
                            align: 16,
                        });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(Some(off));
                    }
                }
                CirType::MemberFuncPtr { .. } => {
                    // 16 bytes, 8-byte aligned -> 2 GPRs (not 16B-aligned, so odd NGRN is valid).
                    if ngrn + 2 <= 8 {
                        let r = ngrn;
                        ngrn += 2;
                        args.push(AbiArgPlan::DirectReg(AbiRegClass::GprPair));
                        arg_reg_indices.push(Some(r));
                        stack_arg_offsets.push(None);
                    } else {
                        ngrn = 8;
                        let off = alloc_stack(&mut nsaa, 16, 8);
                        args.push(AbiArgPlan::StackMemory { size: 16, align: 8 });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(Some(off));
                    }
                }
                CirType::Float { bits, .. } => {
                    if nsrn < 8 {
                        let r = nsrn;
                        nsrn += 1;
                        args.push(AbiArgPlan::DirectReg(AbiRegClass::FpScalar { bits }));
                        arg_reg_indices.push(Some(r));
                        stack_arg_offsets.push(None);
                    } else {
                        let sz = u64::from(bits / 8).max(8);
                        let al = types.natural_align_of(resolved_ty).max(8);
                        let off = alloc_stack(&mut nsaa, sz, al);
                        args.push(AbiArgPlan::StackMemory {
                            size: sz,
                            align: al,
                        });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(Some(off));
                    }
                }
                CirType::Vector { .. } => {
                    let sz = types.size_of(resolved_ty);
                    let al = types.natural_align_of(resolved_ty);
                    if sz <= 16 {
                        if nsrn < 8 {
                            let r = nsrn;
                            nsrn += 1;
                            let cls = if sz <= 8 {
                                AbiRegClass::SimdV64
                            } else {
                                AbiRegClass::SimdV128
                            };
                            args.push(AbiArgPlan::DirectReg(cls));
                            arg_reg_indices.push(Some(r));
                            stack_arg_offsets.push(None);
                        } else {
                            let off = alloc_stack(&mut nsaa, sz, al.max(8));
                            args.push(AbiArgPlan::StackMemory {
                                size: sz,
                                align: al.max(8),
                            });
                            arg_reg_indices.push(None);
                            stack_arg_offsets.push(Some(off));
                        }
                    } else {
                        // Vectors > 16B passed via caller-copied pointer in GPR (`Stage B.4`).
                        args.push(AbiArgPlan::IndirectByRef { caller_copy: true });
                        if ngrn < 8 {
                            let r = ngrn;
                            ngrn += 1;
                            arg_reg_indices.push(Some(r));
                            stack_arg_offsets.push(None);
                        } else {
                            let off = alloc_stack(&mut nsaa, 8, 8);
                            arg_reg_indices.push(None);
                            stack_arg_offsets.push(Some(off));
                        }
                    }
                }
                CirType::Record(_) | CirType::Complex { .. } => {
                    // Stage B.1 / Itanium C++ ABI §3.1.1: non-trivial copy/move/dtor -> invisible reference!
                    if types.type_has_nontrivial_copy_or_dtor(resolved_ty) {
                        args.push(AbiArgPlan::IndirectByRef { caller_copy: true });
                        if ngrn < 8 {
                            let r = ngrn;
                            ngrn += 1;
                            arg_reg_indices.push(Some(r));
                            stack_arg_offsets.push(None);
                        } else {
                            let off = alloc_stack(&mut nsaa, 8, 8);
                            arg_reg_indices.push(None);
                            stack_arg_offsets.push(Some(off));
                        }
                        continue;
                    }

                    // Stage B.6: use the top-level member alignment *before*
                    // any record-wide alignas, not the alignment of the original.
                    let al = types
                        .as_record_id(resolved_ty)
                        .and_then(|rid| types.record_layout(rid))
                        .map_or_else(|| types.natural_align_of(resolved_ty), |l| l.member_align)
                        .clamp(8, 16);
                    // Stage B.2 / C.1–C.3: HFA / HVA check BEFORE `> 16`B check!
                    if let Some((hkind, count)) =
                        Self::classify_homogeneous_member_type(types, resolved_ty)
                    {
                        let count = count as u8;
                        let sz = align_up_u64(types.size_of(resolved_ty), 8);
                        if nsrn + count <= 8 {
                            let r = nsrn;
                            nsrn += count;
                            let reg_cls = match hkind {
                                AapcsHomogeneousKind::Fp { elem_bits } => {
                                    AbiRegClass::Hfa { elem_bits, count }
                                }
                                AapcsHomogeneousKind::Vec { vec_bits } => AbiRegClass::Hva {
                                    elem_bits: vec_bits,
                                    count,
                                },
                            };
                            args.push(AbiArgPlan::DirectReg(reg_cls));
                            arg_reg_indices.push(Some(r));
                            stack_arg_offsets.push(None);
                        } else {
                            // AAPCS64 Stage C.3: set `NSRN = 8` permanently on HFA/HVA spill!
                            nsrn = 8;
                            let off = alloc_stack(&mut nsaa, sz, al);
                            args.push(AbiArgPlan::StackMemory {
                                size: sz,
                                align: al,
                            });
                            arg_reg_indices.push(None);
                            stack_arg_offsets.push(Some(off));
                        }
                        continue;
                    }

                    let sz = types.size_of(resolved_ty);

                    // Stage B.4: non-HFA/non-HVA composite > 16 bytes -> caller-allocated copy by reference!
                    if sz > 16 {
                        args.push(AbiArgPlan::IndirectByRef { caller_copy: true });
                        if ngrn < 8 {
                            let r = ngrn;
                            ngrn += 1;
                            arg_reg_indices.push(Some(r));
                            stack_arg_offsets.push(None);
                        } else {
                            let off = alloc_stack(&mut nsaa, 8, 8);
                            arg_reg_indices.push(None);
                            stack_arg_offsets.push(Some(off));
                        }
                        continue;
                    }

                    // GNU C 0-byte empty struct consumes 0 registers; C++ empty struct has `sz == 1` -> 1 GPR!
                    if sz == 0 {
                        args.push(AbiArgPlan::StackMemory { size: 0, align: 1 });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(None);
                        continue;
                    }

                    let needed_gprs = sz.div_ceil(8) as u8;
                    let start_ngrn = if al >= 16 { (ngrn + 1) & !1 } else { ngrn };
                    if start_ngrn + needed_gprs <= 8 {
                        ngrn = start_ngrn + needed_gprs;
                        let reg_cls = if needed_gprs == 1 {
                            AbiRegClass::Gpr
                        } else {
                            AbiRegClass::GprPair
                        };
                        args.push(AbiArgPlan::DirectReg(reg_cls));
                        arg_reg_indices.push(Some(start_ngrn));
                        stack_arg_offsets.push(None);
                    } else {
                        ngrn = 8;
                        let stack_align = al.max(8);
                        let off = alloc_stack(&mut nsaa, sz, stack_align);
                        args.push(AbiArgPlan::StackMemory {
                            size: align_up_u64(sz, 8),
                            align: stack_align,
                        });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(Some(off));
                    }
                }
                _ => {
                    args.push(AbiArgPlan::DirectReg(AbiRegClass::Gpr));
                    arg_reg_indices.push(None);
                    stack_arg_offsets.push(None);
                }
            }
        }

        AbiFunctionPlan {
            ret,
            args,
            arg_reg_indices,
            sysv_eightbyte_reg_indices: Vec::new(),
            sysv_variadic_xmm_count: None,
            stack_arg_offsets,
            total_stack_arg_bytes: align_up_u64(nsaa, 16),
            is_variadic: sig.is_variadic,
            va_list_layout: self.va_list_layout(),
        }
    }
}

// ================================================================================================
// 2. x86-64 Linux System V AMD64 psABI + Itanium C++ ABI (`SysvAmd64Abi`)
// ================================================================================================

#[derive(Clone, Copy, Debug, Default)]
pub struct SysvAmd64Abi;

impl SysvAmd64Abi {
    /// Recursively classify all leaf fields/bitfields of `ty` placed at `base_off` (within `0..16`)
    /// into the two System V AMD64 eightbytes `eb = [eb0, eb1]`.
    fn classify_type_into_eightbytes(
        types: &CirTypeTable,
        ty: CirTypeId,
        base_off: u64,
        eb: &mut [EightbyteClass; 2],
    ) {
        let u = types.unqualified(ty);
        match *types.get(u) {
            CirType::Void => {}
            CirType::Bool
            | CirType::NullPtr
            | CirType::Ptr { .. }
            | CirType::Ref { .. }
            | CirType::MemberDataPtr { .. } => {
                let nat = u64::from(types.natural_align_of(u));
                let cls = if !base_off.is_multiple_of(nat) {
                    EightbyteClass::Memory
                } else {
                    EightbyteClass::Integer
                };
                eb[(base_off / 8) as usize] = eb[(base_off / 8) as usize].merge_field(cls);
            }
            CirType::MemberFuncPtr { .. } => {
                if !base_off.is_multiple_of(8) {
                    eb[0] = EightbyteClass::Memory;
                    eb[1] = EightbyteClass::Memory;
                } else {
                    eb[0] = eb[0].merge_field(EightbyteClass::Integer);
                    eb[1] = eb[1].merge_field(EightbyteClass::Integer);
                }
            }
            CirType::Enum(eid) => {
                Self::classify_type_into_eightbytes(
                    types,
                    types.enum_def(eid).underlying_ty,
                    base_off,
                    eb,
                );
            }
            CirType::Int { bits, .. } => {
                let nat = u64::from(bits / 8).clamp(1, 16);
                if !base_off.is_multiple_of(nat) {
                    eb[0] = EightbyteClass::Memory;
                    return;
                }
                if bits <= 64 {
                    eb[(base_off / 8) as usize] =
                        eb[(base_off / 8) as usize].merge_field(EightbyteClass::Integer);
                } else {
                    // `__int128`: two `INTEGER` eightbytes when 16-byte aligned at offset 0.
                    eb[0] = eb[0].merge_field(EightbyteClass::Integer);
                    eb[1] = eb[1].merge_field(EightbyteClass::Integer);
                }
            }
            CirType::Float { bits, format } => match format {
                FloatFormat::X87Extended => {
                    if !base_off.is_multiple_of(16) {
                        eb[0] = EightbyteClass::Memory;
                    } else {
                        eb[0] = eb[0].merge_field(EightbyteClass::X87);
                        eb[1] = eb[1].merge_field(EightbyteClass::X87Up);
                    }
                }
                FloatFormat::Ieee | FloatFormat::BFloat16 => {
                    let nat = u64::from(bits / 8).clamp(2, 16);
                    if !base_off.is_multiple_of(nat) {
                        eb[0] = EightbyteClass::Memory;
                    } else if bits <= 64 {
                        eb[(base_off / 8) as usize] =
                            eb[(base_off / 8) as usize].merge_field(EightbyteClass::Sse);
                    } else {
                        // `__float128` / `_Float128`: `[Sse, SseUp]`.
                        eb[0] = eb[0].merge_field(EightbyteClass::Sse);
                        eb[1] = eb[1].merge_field(EightbyteClass::SseUp);
                    }
                }
            },
            CirType::Complex { .. } => {
                // Two adjacent floats merge into one SSE eightbyte; two doubles
                // occupy separate SSE eightbytes (not SSEUP). Honor field offsets.
                let elem = types.complex_element_ty(u).unwrap();
                if base_off + types.size_of(u) > 16 {
                    eb[0] = EightbyteClass::Memory;
                    return;
                }
                Self::classify_type_into_eightbytes(types, elem, base_off, eb);
                Self::classify_type_into_eightbytes(
                    types,
                    elem,
                    base_off + types.size_of(elem),
                    eb,
                );
            }
            CirType::Vector { .. } => {
                let sz = types.size_of(u);
                if !base_off.is_multiple_of(sz.max(1)) || sz > 16 {
                    eb[0] = EightbyteClass::Memory;
                } else if sz <= 8 {
                    eb[(base_off / 8) as usize] =
                        eb[(base_off / 8) as usize].merge_field(EightbyteClass::Sse);
                } else {
                    // 128-bit SIMD vector (`__m128` / `cv::v_float32x4`): `[Sse, SseUp]` (single XMM)!
                    eb[0] = eb[0].merge_field(EightbyteClass::Sse);
                    eb[1] = eb[1].merge_field(EightbyteClass::SseUp);
                }
            }
            CirType::Array {
                elem,
                len: Some(len),
            } => {
                let stride = types.size_of(elem);
                for i in 0..len {
                    let off = base_off + i * stride;
                    if off >= 16 {
                        eb[0] = EightbyteClass::Memory;
                        return;
                    }
                    Self::classify_type_into_eightbytes(types, elem, off, eb);
                }
            }
            CirType::Record(rid) => {
                Self::classify_record_into_eightbytes(types, rid, base_off, eb);
            }
            _ => {
                eb[0] = EightbyteClass::Memory;
            }
        }
    }

    fn classify_record_into_eightbytes(
        types: &CirTypeTable,
        rid: RecordId,
        base_off: u64,
        eb: &mut [EightbyteClass; 2],
    ) {
        let rec = types.record_def(rid);
        let Some(lay) = rec.layout.as_ref() else {
            eb[0] = EightbyteClass::Memory;
            return;
        };

        // Empty C++ structs (`sizeof == 1`, zero real fields/vptr/bitfields) contribute `NO_CLASS`!
        if lay.is_empty_cxx_record || lay.total_size == 0 {
            return;
        }
        if lay.total_size > 16 || lay.has_flexible_array || lay.has_unaligned_fields {
            eb[0] = EightbyteClass::Memory;
            return;
        }

        if let Some(vptr_off) = lay.vptr_offset {
            let abs_vptr = base_off + vptr_off;
            if !abs_vptr.is_multiple_of(8) || abs_vptr >= 16 {
                eb[0] = EightbyteClass::Memory;
                return;
            }
            eb[(abs_vptr / 8) as usize] =
                eb[(abs_vptr / 8) as usize].merge_field(EightbyteClass::Integer);
        }

        for b in &lay.bases {
            Self::classify_record_into_eightbytes(types, b.record, base_off + b.byte_offset, eb);
        }

        // The psABI merge is order-sensitive. In particular, do not move all
        // bitfields to the end of a union containing both X87 and SSE members.
        for member in &lay.member_order {
            let bf = match *member {
                RecordMemberIndex::Field(index) => {
                    let f = &lay.fields[index as usize];
                    if f.size != 0 && !types.is_empty_cxx_record_type(f.ty) {
                        Self::classify_type_into_eightbytes(
                            types,
                            f.ty,
                            base_off + f.byte_offset,
                            eb,
                        );
                    }
                    continue;
                }
                RecordMemberIndex::Bitfield(index) => &lay.bitfields[index as usize],
            };
            // Unnamed bitfields are padding (NO_CLASS). Named fields contribute
            // INTEGER to every eightbyte containing value bits, including packed ones.
            if bf.name.is_none() || bf.bit_width == 0 {
                continue;
            }
            let first_bit = (base_off + bf.lsb_byte_offset) * 8 + u64::from(bf.bit_offset_in_byte);
            let value_bits = u64::from(bf.bit_width).min(8 * types.size_of(bf.storage_ty));
            let last_bit = first_bit + value_bits - 1;
            let first_eb = (first_bit / 64) as usize;
            let last_eb = (last_bit / 64) as usize;
            if last_eb >= 2 {
                eb[0] = EightbyteClass::Memory;
                return;
            }
            for slot in &mut eb[first_eb..=last_eb] {
                *slot = slot.merge_field(EightbyteClass::Integer);
            }
        }
    }

    /// System V AMD64 §3.2.3 aggregate classification including post-merger cleanup!
    pub fn classify_aggregate_eightbytes(
        types: &CirTypeTable,
        rid: RecordId,
    ) -> [EightbyteClass; 2] {
        Self::classify_value_eightbytes(types, call_abi_type(types, types.record_type_id(rid)))
    }

    fn classify_value_eightbytes(types: &CirTypeTable, ty: CirTypeId) -> [EightbyteClass; 2] {
        if types.size_of(ty) > 16 {
            return [EightbyteClass::Memory, EightbyteClass::NoClass];
        }
        let mut eb = [EightbyteClass::NoClass, EightbyteClass::NoClass];
        Self::classify_type_into_eightbytes(types, ty, 0, &mut eb);

        // Post-merger cleanup rules (§3.2.3(5)):
        // (a) If one of the classes is `MEMORY`, the whole argument is passed in memory.
        if eb[0] == EightbyteClass::Memory || eb[1] == EightbyteClass::Memory {
            return [EightbyteClass::Memory, EightbyteClass::NoClass];
        }
        // (b) If `X87UP` is not preceded by `X87`, the whole argument is passed in memory.
        if eb[0] == EightbyteClass::X87Up
            || (eb[1] == EightbyteClass::X87Up && eb[0] != EightbyteClass::X87)
        {
            return [EightbyteClass::Memory, EightbyteClass::NoClass];
        }
        // (c) If `SSEUP` is not preceded by `SSE` or `SSEUP`, convert it to `SSE`.
        if eb[1] == EightbyteClass::SseUp && eb[0] != EightbyteClass::Sse {
            eb[1] = EightbyteClass::Sse;
        }
        eb
    }

    fn classify_return_type(types: &CirTypeTable, ret_ty: CirTypeId) -> (AbiReturnPlan, bool) {
        let u = types.unqualified(call_abi_type(types, ret_ty));
        match *types.get(u) {
            CirType::Void => (AbiReturnPlan::Void, false),
            CirType::Ref { .. }
            | CirType::Ptr { .. }
            | CirType::NullPtr
            | CirType::Bool
            | CirType::MemberDataPtr { .. } => (AbiReturnPlan::DirectReg(AbiRegClass::Gpr), false),
            CirType::MemberFuncPtr { .. } => {
                (AbiReturnPlan::DirectReg(AbiRegClass::GprPair), false)
            }
            CirType::Enum(eid) => {
                Self::classify_return_type(types, types.enum_def(eid).underlying_ty)
            }
            CirType::Int { bits, .. } => {
                if bits <= 64 {
                    (AbiReturnPlan::DirectReg(AbiRegClass::Gpr), false)
                } else {
                    (AbiReturnPlan::DirectReg(AbiRegClass::GprPair), false)
                }
            }
            CirType::Float { bits, format } => match format {
                FloatFormat::X87Extended => (
                    AbiReturnPlan::DirectReg(AbiRegClass::SysvEightbytes([
                        EightbyteClass::X87,
                        EightbyteClass::X87Up,
                    ])),
                    false,
                ),
                FloatFormat::Ieee | FloatFormat::BFloat16 => (
                    AbiReturnPlan::DirectReg(AbiRegClass::FpScalar { bits }),
                    false,
                ),
            },
            CirType::Vector { .. } => {
                let sz = types.size_of(u);
                if sz <= 8 {
                    (AbiReturnPlan::DirectReg(AbiRegClass::SimdV64), false)
                } else if sz == 16 {
                    (AbiReturnPlan::DirectReg(AbiRegClass::SimdV128), false)
                } else {
                    (AbiReturnPlan::IndirectSret { via_x8: false }, true)
                }
            }
            // §3.2.3: COMPLEX_X87 has a special *return* rule despite its
            // 32-byte object representation. There is no hidden %rdi argument.
            CirType::Complex {
                format: FloatFormat::X87Extended,
                ..
            } => (AbiReturnPlan::DirectReg(AbiRegClass::ComplexX87), false),
            CirType::Record(_) | CirType::Complex { .. } => {
                if types.type_has_nontrivial_copy_or_dtor(u) {
                    return (AbiReturnPlan::IndirectSret { via_x8: false }, true);
                }
                let eb = Self::classify_value_eightbytes(types, u);
                if eb[0] == EightbyteClass::Memory {
                    (AbiReturnPlan::IndirectSret { via_x8: false }, true)
                } else {
                    (
                        AbiReturnPlan::DirectReg(AbiRegClass::SysvEightbytes(eb)),
                        false,
                    )
                }
            }
            _ => (AbiReturnPlan::DirectReg(AbiRegClass::Gpr), false),
        }
    }
}

impl TargetAbi for SysvAmd64Abi {
    fn target_name(&self) -> &'static str {
        "x86_64-unknown-linux-gnu"
    }

    fn va_list_layout(&self) -> VaListLayout {
        VaListLayout::SysvAmd64VaList
    }

    fn classify_function(&self, types: &CirTypeTable, sig: &FuncSig) -> AbiFunctionPlan {
        let (ret, sret_consumes_rdi) = Self::classify_return_type(types, sig.ret_ty);
        // SysV AMD64 has 6 integer GPRs (`%rdi, %rsi, %rdx, %rcx, %r8, %r9`) and 8 SSE regs (`%xmm0..%xmm7`).
        let mut gpr_used: u8 = u8::from(sret_consumes_rdi);
        let mut xmm_used: u8 = 0;
        let mut sysv_eightbyte_reg_indices = vec![[None; 2]; sig.params.len()];
        let mut stack_cursor: u64 = 0;

        let mut args = Vec::with_capacity(sig.params.len());
        let mut arg_reg_indices = Vec::with_capacity(sig.params.len());
        let mut stack_arg_offsets = Vec::with_capacity(sig.params.len());

        let alloc_stack = |cursor: &mut u64, size: u64, align: u32| -> u64 {
            let slot_align = u64::from(align.max(8));
            let off = align_up_u64(*cursor, slot_align);
            *cursor = off + align_up_u64(size.max(1), 8);
            off
        };

        for (index, &raw_pty) in sig.params.iter().enumerate() {
            let raw_pty = call_abi_type(types, raw_pty);
            let (pty, decayed_to_ptr) = normalize_param_abi_type(types, raw_pty);
            if decayed_to_ptr {
                if gpr_used < 6 {
                    let r = gpr_used;
                    gpr_used += 1;
                    args.push(AbiArgPlan::DirectReg(AbiRegClass::Gpr));
                    arg_reg_indices.push(Some(r));
                    stack_arg_offsets.push(None);
                } else {
                    let off = alloc_stack(&mut stack_cursor, 8, 8);
                    args.push(AbiArgPlan::StackMemory { size: 8, align: 8 });
                    arg_reg_indices.push(None);
                    stack_arg_offsets.push(Some(off));
                }
                continue;
            }

            let resolved_ty = match *types.get(pty) {
                CirType::Enum(eid) => types.unqualified(types.enum_def(eid).underlying_ty),
                _ => pty,
            };

            match *types.get(resolved_ty) {
                CirType::Bool
                | CirType::NullPtr
                | CirType::Ptr { .. }
                | CirType::MemberDataPtr { .. } => {
                    if gpr_used < 6 {
                        let r = gpr_used;
                        gpr_used += 1;
                        args.push(AbiArgPlan::DirectReg(AbiRegClass::Gpr));
                        arg_reg_indices.push(Some(r));
                        stack_arg_offsets.push(None);
                    } else {
                        let off = alloc_stack(&mut stack_cursor, 8, 8);
                        args.push(AbiArgPlan::StackMemory { size: 8, align: 8 });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(Some(off));
                    }
                }
                CirType::Int { bits, .. } if bits <= 64 => {
                    if gpr_used < 6 {
                        let r = gpr_used;
                        gpr_used += 1;
                        args.push(AbiArgPlan::DirectReg(AbiRegClass::Gpr));
                        arg_reg_indices.push(Some(r));
                        stack_arg_offsets.push(None);
                    } else {
                        let off = alloc_stack(&mut stack_cursor, 8, 8);
                        args.push(AbiArgPlan::StackMemory { size: 8, align: 8 });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(Some(off));
                    }
                }
                CirType::Int { .. } => {
                    // `__int128`: requires 2 GPRs atomically; otherwise spills to 16B-aligned stack!
                    let al = types.align_of(raw_pty).max(16);
                    if gpr_used + 2 <= 6 {
                        let r = gpr_used;
                        gpr_used += 2;
                        args.push(AbiArgPlan::DirectReg(AbiRegClass::GprPair));
                        arg_reg_indices.push(Some(r));
                        stack_arg_offsets.push(None);
                    } else {
                        let off = alloc_stack(&mut stack_cursor, 16, al);
                        args.push(AbiArgPlan::StackMemory {
                            size: 16,
                            align: al,
                        });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(Some(off));
                    }
                }
                CirType::MemberFuncPtr { .. } => {
                    if gpr_used + 2 <= 6 {
                        let r = gpr_used;
                        gpr_used += 2;
                        args.push(AbiArgPlan::DirectReg(AbiRegClass::GprPair));
                        arg_reg_indices.push(Some(r));
                        stack_arg_offsets.push(None);
                    } else {
                        let off = alloc_stack(&mut stack_cursor, 16, 8);
                        args.push(AbiArgPlan::StackMemory { size: 16, align: 8 });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(Some(off));
                    }
                }
                CirType::Float { bits, format } => match format {
                    FloatFormat::X87Extended => {
                        // SysV AMD64 §3.2.3: `[X87, X87Up]` parameters are passed in `MEMORY` (16B aligned)!
                        let al = types.align_of(raw_pty).max(16);
                        let off = alloc_stack(&mut stack_cursor, 16, al);
                        args.push(AbiArgPlan::StackMemory {
                            size: 16,
                            align: al,
                        });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(Some(off));
                    }
                    FloatFormat::Ieee | FloatFormat::BFloat16 => {
                        if xmm_used < 8 {
                            let r = xmm_used;
                            xmm_used += 1;
                            args.push(AbiArgPlan::DirectReg(AbiRegClass::FpScalar { bits }));
                            arg_reg_indices.push(Some(r));
                            stack_arg_offsets.push(None);
                        } else {
                            let sz = u64::from(bits / 8).max(8);
                            let al = types.align_of(raw_pty).max(8);
                            let off = alloc_stack(&mut stack_cursor, sz, al);
                            args.push(AbiArgPlan::StackMemory {
                                size: sz,
                                align: al,
                            });
                            arg_reg_indices.push(None);
                            stack_arg_offsets.push(Some(off));
                        }
                    }
                },
                CirType::Vector { .. } => {
                    let sz = types.size_of(resolved_ty);
                    let al = types.align_of(raw_pty).max(8);
                    if sz <= 16 && xmm_used < 8 {
                        let r = xmm_used;
                        xmm_used += 1;
                        let cls = if sz <= 8 {
                            AbiRegClass::SimdV64
                        } else {
                            AbiRegClass::SimdV128
                        };
                        args.push(AbiArgPlan::DirectReg(cls));
                        arg_reg_indices.push(Some(r));
                        stack_arg_offsets.push(None);
                    } else {
                        let off = alloc_stack(&mut stack_cursor, sz, al);
                        args.push(AbiArgPlan::StackMemory {
                            size: sz,
                            align: al,
                        });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(Some(off));
                    }
                }
                CirType::Record(_) | CirType::Complex { .. } => {
                    // Itanium C++ ABI §3.1.1: non-trivial copy/move/dtor -> caller copy by invisible reference!
                    if types.type_has_nontrivial_copy_or_dtor(resolved_ty) {
                        args.push(AbiArgPlan::IndirectByRef { caller_copy: true });
                        if gpr_used < 6 {
                            let r = gpr_used;
                            gpr_used += 1;
                            arg_reg_indices.push(Some(r));
                            stack_arg_offsets.push(None);
                        } else {
                            let off = alloc_stack(&mut stack_cursor, 8, 8);
                            arg_reg_indices.push(None);
                            stack_arg_offsets.push(Some(off));
                        }
                        continue;
                    }

                    let eb = Self::classify_value_eightbytes(types, resolved_ty);
                    let sz = types.size_of(resolved_ty);
                    let al = types.align_of(raw_pty).max(8);

                    // Trivial empty C++ struct (`[NoClass, NoClass]`): 0 GPRs, 0 XMMs, 0 stack bytes!
                    if eb == [EightbyteClass::NoClass, EightbyteClass::NoClass] {
                        args.push(AbiArgPlan::DirectReg(AbiRegClass::SysvEightbytes(eb)));
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(None);
                        continue;
                    }

                    if eb[0] == EightbyteClass::Memory
                        || matches!(eb[0], EightbyteClass::X87 | EightbyteClass::X87Up)
                        || matches!(eb[1], EightbyteClass::X87 | EightbyteClass::X87Up)
                    {
                        let off = alloc_stack(&mut stack_cursor, sz, al);
                        args.push(AbiArgPlan::StackMemory {
                            size: sz,
                            align: al,
                        });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(Some(off));
                        continue;
                    }

                    // Tentatively allocate both eightbytes. Commit neither bank
                    // unless *both* fit; a later argument may use the remaining slot.
                    let (mut gp, mut fp) = (gpr_used, xmm_used);
                    let regs = eb.map(|class| match class {
                        EightbyteClass::Integer => {
                            gp += 1;
                            Some(gp - 1)
                        }
                        EightbyteClass::Sse => {
                            fp += 1;
                            Some(fp - 1)
                        }
                        EightbyteClass::SseUp => Some(fp - 1),
                        EightbyteClass::NoClass => None,
                        _ => unreachable!(),
                    });
                    if gp <= 6 && fp <= 8 {
                        gpr_used = gp;
                        xmm_used = fp;
                        sysv_eightbyte_reg_indices[index] = regs;
                        args.push(AbiArgPlan::DirectReg(AbiRegClass::SysvEightbytes(eb)));
                        arg_reg_indices.push(regs[0].or(regs[1]));
                        stack_arg_offsets.push(None);
                    } else {
                        let off = alloc_stack(&mut stack_cursor, sz, al);
                        args.push(AbiArgPlan::StackMemory {
                            size: sz,
                            align: al,
                        });
                        arg_reg_indices.push(None);
                        stack_arg_offsets.push(Some(off));
                    }
                }
                _ => {
                    args.push(AbiArgPlan::DirectReg(AbiRegClass::Gpr));
                    arg_reg_indices.push(None);
                    stack_arg_offsets.push(None);
                }
            }
        }

        AbiFunctionPlan {
            ret,
            args,
            arg_reg_indices,
            sysv_eightbyte_reg_indices,
            sysv_variadic_xmm_count: sig.is_variadic.then_some(xmm_used),
            stack_arg_offsets,
            total_stack_arg_bytes: align_up_u64(stack_cursor, 16),
            is_variadic: sig.is_variadic,
            va_list_layout: self.va_list_layout(),
        }
    }
}

// ================================================================================================
// 3. NVIDIA 64-bit PTX Device & Kernel ABI (`NvptxAbi`)
// ================================================================================================

#[derive(Clone, Copy, Debug, Default)]
pub struct NvptxAbi;

impl TargetAbi for NvptxAbi {
    fn target_name(&self) -> &'static str {
        "nvptx64-nvidia-cuda"
    }

    fn va_list_layout(&self) -> VaListLayout {
        VaListLayout::NvptxPtrVaList
    }

    fn classify_function(&self, types: &CirTypeTable, sig: &FuncSig) -> AbiFunctionPlan {
        let ret_ty = call_abi_type(types, sig.ret_ty);
        let ret_u = types.unqualified(ret_ty);
        let ret = match *types.get(ret_u) {
            CirType::Void => AbiReturnPlan::Void,
            CirType::Ref { .. }
            | CirType::Ptr { .. }
            | CirType::NullPtr
            | CirType::Bool
            | CirType::MemberDataPtr { .. } => AbiReturnPlan::DirectReg(AbiRegClass::Gpr),
            CirType::Enum(eid) => {
                let under = types.unqualified(types.enum_def(eid).underlying_ty);
                if types.size_of(under) <= 8 {
                    AbiReturnPlan::DirectReg(AbiRegClass::Gpr)
                } else {
                    AbiReturnPlan::DirectReg(AbiRegClass::GprPair)
                }
            }
            CirType::Int { bits, .. } => {
                if bits <= 64 {
                    AbiReturnPlan::DirectReg(AbiRegClass::Gpr)
                } else {
                    AbiReturnPlan::DirectReg(AbiRegClass::GprPair)
                }
            }
            CirType::Float { bits, .. } => AbiReturnPlan::DirectReg(AbiRegClass::FpScalar { bits }),
            CirType::Complex { .. } | CirType::Vector { .. } | CirType::MemberFuncPtr { .. } => {
                let sz = types.size_of(ret_u).max(1);
                let al = types.align_of(ret_ty).max(1);
                AbiReturnPlan::ParamMemory {
                    size: sz,
                    align: al,
                }
            }
            CirType::Record(rid) => {
                if types.record_def(rid).has_nontrivial_copy_or_dtor {
                    AbiReturnPlan::IndirectSret { via_x8: false }
                } else {
                    let sz = types.size_of(ret_u).max(1);
                    let al = types.align_of(ret_ty).max(1);
                    AbiReturnPlan::ParamMemory {
                        size: sz,
                        align: al,
                    }
                }
            }
            _ => AbiReturnPlan::DirectReg(AbiRegClass::Gpr),
        };

        let mut param_cursor: u64 = 0;
        let mut args = Vec::with_capacity(sig.params.len());
        let mut arg_reg_indices = Vec::with_capacity(sig.params.len());
        let mut stack_arg_offsets = Vec::with_capacity(sig.params.len());

        if matches!(ret, AbiReturnPlan::IndirectSret { .. }) {
            param_cursor = 8;
        }

        for (idx, &raw_pty) in sig.params.iter().enumerate() {
            let raw_pty = call_abi_type(types, raw_pty);
            let (pty, decayed_to_ptr) = normalize_param_abi_type(types, raw_pty);
            if decayed_to_ptr {
                let off = align_up_u64(param_cursor, 8);
                param_cursor = off + 8;
                args.push(AbiArgPlan::DirectReg(AbiRegClass::Gpr));
                arg_reg_indices.push(Some(idx.min(255) as u8));
                stack_arg_offsets.push(Some(off));
                continue;
            }

            let resolved_ty = match *types.get(pty) {
                CirType::Enum(eid) => types.unqualified(types.enum_def(eid).underlying_ty),
                _ => pty,
            };

            match *types.get(resolved_ty) {
                CirType::Bool
                | CirType::NullPtr
                | CirType::Ptr { .. }
                | CirType::MemberDataPtr { .. } => {
                    let al = types.align_of(raw_pty).max(4);
                    let off = align_up_u64(param_cursor, u64::from(al));
                    param_cursor = off + u64::from(al).max(4);
                    args.push(AbiArgPlan::DirectReg(AbiRegClass::Gpr));
                    arg_reg_indices.push(Some(idx.min(255) as u8));
                    stack_arg_offsets.push(Some(off));
                }
                CirType::Int { bits, .. } => {
                    let sz = u64::from(bits / 8).max(4);
                    let al = types.align_of(raw_pty).max(4);
                    let off = align_up_u64(param_cursor, u64::from(al));
                    param_cursor = off + sz;
                    let cls = if bits <= 64 {
                        AbiRegClass::Gpr
                    } else {
                        AbiRegClass::GprPair
                    };
                    args.push(AbiArgPlan::DirectReg(cls));
                    arg_reg_indices.push(Some(idx.min(255) as u8));
                    stack_arg_offsets.push(Some(off));
                }
                CirType::Float { bits, .. } => {
                    let sz = u64::from(bits / 8).max(2);
                    let al = types.align_of(raw_pty).max(2);
                    let off = align_up_u64(param_cursor, u64::from(al));
                    param_cursor = off + sz;
                    args.push(AbiArgPlan::DirectReg(AbiRegClass::FpScalar { bits }));
                    arg_reg_indices.push(Some(idx.min(255) as u8));
                    stack_arg_offsets.push(Some(off));
                }
                CirType::Record(rid) if types.record_def(rid).has_nontrivial_copy_or_dtor => {
                    let off = align_up_u64(param_cursor, 8);
                    param_cursor = off + 8;
                    args.push(AbiArgPlan::IndirectByRef { caller_copy: true });
                    arg_reg_indices.push(Some(idx.min(255) as u8));
                    stack_arg_offsets.push(Some(off));
                }
                // Complex values, like vectors and trivial records, travel in
                // `.param .align A .b8 name[size]` storage (not scalar registers).
                _ => {
                    let sz = types.size_of(resolved_ty).max(1);
                    let al = types.align_of(raw_pty).max(1);
                    let off = align_up_u64(param_cursor, u64::from(al));
                    param_cursor = off + sz;
                    args.push(AbiArgPlan::StackMemory {
                        size: sz,
                        align: al,
                    });
                    arg_reg_indices.push(None);
                    stack_arg_offsets.push(Some(off));
                }
            }
        }

        AbiFunctionPlan {
            ret,
            args,
            arg_reg_indices,
            sysv_eightbyte_reg_indices: Vec::new(),
            sysv_variadic_xmm_count: None,
            stack_arg_offsets,
            total_stack_arg_bytes: align_up_u64(param_cursor, 16),
            is_variadic: sig.is_variadic,
            va_list_layout: self.va_list_layout(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AlignSpec, RecordSpecialMembers, TargetLayoutConfig};

    #[test]
    fn red_team_1_empty_cxx_structs_noclass_vs_1b_gpr() {
        let mut types = CirTypeTable::default();
        let (_, empty_ty) = types
            .register_record(RecordSpec::cxx_class(Some("Empty"), vec![], vec![]))
            .unwrap();

        // `Empty f(Empty e, int x)`
        let sig = FuncSig {
            ret_ty: empty_ty,
            params: vec![empty_ty, CirTypeTable::I32],
            is_variadic: false,
        };

        // SysV AMD64: `[NoClass, NoClass]` consumes 0 registers -> `x` gets GPR #0 (`%rdi`)!
        let sysv_plan = SysvAmd64Abi.classify_function(&types, &sig);
        assert_eq!(
            sysv_plan.ret,
            AbiReturnPlan::DirectReg(AbiRegClass::SysvEightbytes([
                EightbyteClass::NoClass,
                EightbyteClass::NoClass
            ]))
        );
        assert_eq!(
            sysv_plan.args[0],
            AbiArgPlan::DirectReg(AbiRegClass::SysvEightbytes([
                EightbyteClass::NoClass,
                EightbyteClass::NoClass
            ]))
        );
        assert_eq!(sysv_plan.arg_reg_indices[0], None);
        assert_eq!(sysv_plan.args[1], AbiArgPlan::DirectReg(AbiRegClass::Gpr));
        assert_eq!(sysv_plan.arg_reg_indices[1], Some(0));

        // AAPCS64: 1-byte non-HFA composite consumes `x0` -> `x` gets GPR #1 (`x1`)!
        let aapcs_plan = Aapcs64Abi.classify_function(&types, &sig);
        assert_eq!(aapcs_plan.ret, AbiReturnPlan::DirectReg(AbiRegClass::Gpr));
        assert_eq!(
            aapcs_plan.args[0],
            AbiArgPlan::DirectReg(AbiRegClass::Gpr)
        );
        assert_eq!(aapcs_plan.arg_reg_indices[0], Some(0));
        assert_eq!(aapcs_plan.arg_reg_indices[1], Some(1));

        // `struct EmptyPlusFloat { Empty e; float f; };` -> `e` contributes `NoClass`, so `[Sse, NoClass]`!
        let (_, epf_ty) = types
            .register_record(RecordSpec::cxx_class(
                Some("EmptyPlusFloat"),
                vec![],
                vec![
                    RecordMemberSpec::field("e", empty_ty),
                    RecordMemberSpec::field("f", CirTypeTable::F32),
                ],
            ))
            .unwrap();
        let epf_plan = SysvAmd64Abi.classify_function(
            &types,
            &FuncSig {
                ret_ty: epf_ty,
                params: vec![epf_ty],
                is_variadic: false,
            },
        );
        assert_eq!(
            epf_plan.ret,
            AbiReturnPlan::DirectReg(AbiRegClass::SysvEightbytes([
                EightbyteClass::Sse,
                EightbyteClass::NoClass
            ]))
        );
    }

    #[test]
    fn red_team_2_alignas16_float4_vs_padded_float2() {
        let mut types = CirTypeTable::default();

        // `struct alignas(16) Float4 { float x, y, z, w; };` (16B, no padding!)
        let mut f4_spec = RecordSpec::cxx_class(
            Some("Float4"),
            vec![],
            vec![
                RecordMemberSpec::field("x", CirTypeTable::F32),
                RecordMemberSpec::field("y", CirTypeTable::F32),
                RecordMemberSpec::field("z", CirTypeTable::F32),
                RecordMemberSpec::field("w", CirTypeTable::F32),
            ],
        );
        f4_spec.align = Some(AlignSpec::IsoAlignas(16));
        let (_, f4_ty) = types.register_record(f4_spec).unwrap();

        let sig = FuncSig {
            ret_ty: f4_ty,
            params: vec![f4_ty],
            is_variadic: false,
        };

        // AAPCS64: 4 x `f32` HFA (`s0..s3`)!
        let aapcs = Aapcs64Abi.classify_function(&types, &sig);
        assert_eq!(
            aapcs.ret,
            AbiReturnPlan::DirectReg(AbiRegClass::Hfa {
                elem_bits: 32,
                count: 4
            })
        );
        assert_eq!(
            aapcs.args[0],
            AbiArgPlan::DirectReg(AbiRegClass::Hfa {
                elem_bits: 32,
                count: 4
            })
        );

        // SysV AMD64: `[Sse, Sse]` (consumes TWO XMM registers `%xmm0, %xmm1`)!
        let sysv = SysvAmd64Abi.classify_function(&types, &sig);
        assert_eq!(
            sysv.ret,
            AbiReturnPlan::DirectReg(AbiRegClass::SysvEightbytes([
                EightbyteClass::Sse,
                EightbyteClass::Sse
            ]))
        );

        // `struct alignas(16) PaddedFloat2 { float x, y; };` (8B data padded to 16B -> NOT an HFA on AAPCS64,
        // natural member alignment is 4, so B.6 permits `(x1, x2)` when `x0` is taken).
        let mut f2_spec = RecordSpec::cxx_class(
            Some("PaddedFloat2"),
            vec![],
            vec![
                RecordMemberSpec::field("x", CirTypeTable::F32),
                RecordMemberSpec::field("y", CirTypeTable::F32),
            ],
        );
        f2_spec.align = Some(AlignSpec::IsoAlignas(16));
        let (_, f2_ty) = types.register_record(f2_spec).unwrap();

        let aapcs_padded = Aapcs64Abi.classify_function(
            &types,
            &FuncSig {
                ret_ty: f2_ty,
                params: vec![CirTypeTable::I32, f2_ty],
                is_variadic: false,
            },
        );
        assert_eq!(
            aapcs_padded.ret,
            AbiReturnPlan::DirectReg(AbiRegClass::GprPair)
        );
        assert_eq!(aapcs_padded.arg_reg_indices[0], Some(0)); // `x0`
        assert_eq!(
            aapcs_padded.args[1],
            AbiArgPlan::DirectReg(AbiRegClass::GprPair)
        );
        assert_eq!(aapcs_padded.arg_reg_indices[1], Some(1)); // `(x1, x2)`

        // In contrast, an alignment on a member *does* change natural alignment.
        let (_, member_aligned) = types
            .register_record(RecordSpec::cxx_class(
                None,
                vec![],
                vec![
                    RecordMemberSpec::Field {
                        name: Some("x".into()),
                        ty: CirTypeTable::F32,
                        packed: false,
                        align: Some(AlignSpec::IsoAlignas(16)),
                    },
                    RecordMemberSpec::field("y", CirTypeTable::F32),
                ],
            ))
            .unwrap();
        let aligned = Aapcs64Abi.classify_function(
            &types,
            &FuncSig {
                ret_ty: CirTypeTable::VOID,
                params: vec![CirTypeTable::I32, member_aligned],
                is_variadic: false,
            },
        );
        assert_eq!(aligned.args[1], AbiArgPlan::DirectReg(AbiRegClass::GprPair));
        assert_eq!(aligned.arg_reg_indices[1], Some(2)); // skips `x1` -> `(x2, x3)`
    }

    #[test]
    fn red_team_3_opencv_v_float32x4_hva_sse_vs_nontrivial_copy_wrapper() {
        let mut types = CirTypeTable::default();
        let v4sf = types.intern_vector(CirTypeTable::F32, 4);

        // 1. Trivial OpenCV `struct v_float32x4 { v4sf val; };`
        let (_, trivial_vec_ty) = types
            .register_record(RecordSpec::cxx_class(
                Some("v_float32x4"),
                vec![],
                vec![RecordMemberSpec::field("val", v4sf)],
            ))
            .unwrap();

        let trivial_sig = FuncSig {
            ret_ty: trivial_vec_ty,
            params: vec![trivial_vec_ty, CirTypeTable::F32],
            is_variadic: false,
        };

        // AAPCS64: 1-element 128-bit HVA in `q0`, so trailing `float` takes `s1` (`reg_idx == 1`)!
        let aapcs_triv = Aapcs64Abi.classify_function(&types, &trivial_sig);
        assert_eq!(
            aapcs_triv.ret,
            AbiReturnPlan::DirectReg(AbiRegClass::Hva {
                elem_bits: 128,
                count: 1
            })
        );
        assert_eq!(aapcs_triv.arg_reg_indices[0], Some(0));
        assert_eq!(aapcs_triv.arg_reg_indices[1], Some(1));

        // SysV AMD64: `[Sse, SseUp]` consumes ONLY 1 XMM (`%xmm0`), so trailing `float` gets `%xmm1` (`reg_idx == 1`, NOT `2`)!
        let sysv_triv = SysvAmd64Abi.classify_function(&types, &trivial_sig);
        assert_eq!(
            sysv_triv.ret,
            AbiReturnPlan::DirectReg(AbiRegClass::SysvEightbytes([
                EightbyteClass::Sse,
                EightbyteClass::SseUp
            ]))
        );
        assert_eq!(sysv_triv.arg_reg_indices[0], Some(0));
        assert_eq!(sysv_triv.arg_reg_indices[1], Some(1));

        // 2. Non-trivial copy-ctor / dtor wrapper `struct NonTrivialVec { v4sf val; NonTrivialVec(const NonTrivialVec&); };`
        let mut nt_spec = RecordSpec::cxx_class(
            Some("NonTrivialVec"),
            vec![],
            vec![RecordMemberSpec::field("val", v4sf)],
        );
        nt_spec.special_members = RecordSpecialMembers::nontrivial_copy_or_dtor();
        let (_, nt_vec_ty) = types.register_record(nt_spec).unwrap();

        let nt_sig = FuncSig {
            ret_ty: nt_vec_ty,
            params: vec![nt_vec_ty, CirTypeTable::I32],
            is_variadic: false,
        };

        // AAPCS64: `IndirectSret { via_x8: true }` does NOT consume `x0` -> `nt_vec` ptr in `x0`, `int` in `x1`!
        let aapcs_nt = Aapcs64Abi.classify_function(&types, &nt_sig);
        assert_eq!(aapcs_nt.ret, AbiReturnPlan::IndirectSret { via_x8: true });
        assert_eq!(
            aapcs_nt.args[0],
            AbiArgPlan::IndirectByRef { caller_copy: true }
        );
        assert_eq!(aapcs_nt.arg_reg_indices[0], Some(0));
        assert_eq!(aapcs_nt.arg_reg_indices[1], Some(1));

        // SysV AMD64: `IndirectSret { via_x8: false }` consumes `%rdi` (`GPR #0`) -> `nt_vec` ptr in `%rsi` (`GPR #1`), `int` in `%rdx` (`GPR #2`)!
        let sysv_nt = SysvAmd64Abi.classify_function(&types, &nt_sig);
        assert_eq!(sysv_nt.ret, AbiReturnPlan::IndirectSret { via_x8: false });
        assert_eq!(
            sysv_nt.args[0],
            AbiArgPlan::IndirectByRef { caller_copy: true }
        );
        assert_eq!(sysv_nt.arg_reg_indices[0], Some(1));
        assert_eq!(sysv_nt.arg_reg_indices[1], Some(2));
    }

    #[test]
    fn red_team_4_unaligned_packed_struct_sysv_memory_vs_aapcs64_gpr() {
        let mut types = CirTypeTable::default();

        // `struct __attribute__((packed)) Packed5 { uint8_t tag; uint32_t val; };` (`5` bytes, `val` at offset 1 -> unaligned!)
        let mut p_spec = RecordSpec::c_struct(
            Some("Packed5"),
            vec![
                RecordMemberSpec::field("tag", CirTypeTable::U8),
                RecordMemberSpec::field("val", CirTypeTable::U32),
            ],
        );
        p_spec.packed = true;
        let (_, packed5_ty) = types.register_record(p_spec).unwrap();

        let sig = FuncSig {
            ret_ty: packed5_ty,
            params: vec![packed5_ty],
            is_variadic: false,
        };

        // SysV AMD64 §3.2.3 rule 2: unaligned member -> `MEMORY` (`StackMemory` param + `IndirectSret` return)!
        let sysv = SysvAmd64Abi.classify_function(&types, &sig);
        assert_eq!(sysv.ret, AbiReturnPlan::IndirectSret { via_x8: false });
        assert_eq!(
            sysv.args[0],
            AbiArgPlan::StackMemory { size: 5, align: 8 }
        );

        // AAPCS64: 5-byte composite <= 8B -> `DirectReg(Gpr)` in `x0`!
        let aapcs = Aapcs64Abi.classify_function(&types, &sig);
        assert_eq!(aapcs.ret, AbiReturnPlan::DirectReg(AbiRegClass::Gpr));
        assert_eq!(aapcs.args[0], AbiArgPlan::DirectReg(AbiRegClass::Gpr));
    }

    #[test]
    fn red_team_5_long_double_binary128_qreg_and_va_list_layouts() {
        // 1. AAPCS64 `long double` (`binary128` 16B) in Q-reg + 32B `struct { long double re, im; }` HFA in `(q0, q1)`!
        let mut arm_types = CirTypeTable::new(TargetLayoutConfig::aapcs64());
        let ld_arm = arm_types.long_double_ty();
        let (_, complex_ld_arm) = arm_types
            .register_record(RecordSpec::c_struct(
                Some("ComplexLD"),
                vec![
                    RecordMemberSpec::field("re", ld_arm),
                    RecordMemberSpec::field("im", ld_arm),
                ],
            ))
            .unwrap();
        assert_eq!(arm_types.size_of(complex_ld_arm), 32);

        let arm_ld_plan = Aapcs64Abi.classify_function(
            &arm_types,
            &FuncSig {
                ret_ty: ld_arm,
                params: vec![ld_arm, complex_ld_arm],
                is_variadic: false,
            },
        );
        assert_eq!(
            arm_ld_plan.ret,
            AbiReturnPlan::DirectReg(AbiRegClass::FpScalar { bits: 128 })
        );
        assert_eq!(
            arm_ld_plan.args[0],
            AbiArgPlan::DirectReg(AbiRegClass::FpScalar { bits: 128 })
        );
        assert_eq!(
            arm_ld_plan.args[1],
            AbiArgPlan::DirectReg(AbiRegClass::Hfa {
                elem_bits: 128,
                count: 2
            })
        );
        assert_eq!(arm_ld_plan.arg_reg_indices[1], Some(1)); // `q1, q2`

        // 2. SysV AMD64 `long double` (`x87` 80-bit in 16B): passed on 16B-aligned stack, returned in `[X87, X87Up]` (`%st(0)`)!
        let mut x86_types = CirTypeTable::new(TargetLayoutConfig::sysv_amd64());
        let ld_x86 = x86_types.long_double_ty();
        let x86_ld_plan = SysvAmd64Abi.classify_function(
            &x86_types,
            &FuncSig {
                ret_ty: ld_x86,
                params: vec![ld_x86],
                is_variadic: false,
            },
        );
        assert_eq!(
            x86_ld_plan.ret,
            AbiReturnPlan::DirectReg(AbiRegClass::SysvEightbytes([
                EightbyteClass::X87,
                EightbyteClass::X87Up
            ]))
        );
        assert_eq!(
            x86_ld_plan.args[0],
            AbiArgPlan::StackMemory {
                size: 16,
                align: 16
            }
        );

        // 3. `va_list` layouts & parameter passing:
        //    - AAPCS64 `va_list` is 32B struct -> passed by `IndirectByRef { caller_copy: true }`!
        //    - SysV `va_list` is 24B `__va_list_tag[1]` -> decays to pointer `DirectReg(Gpr)`!
        //    - NVPTX `va_list` is 8B `void*` -> `DirectReg(Gpr)`!
        let arm_va = Aapcs64Abi.register_va_list_type(&mut arm_types);
        assert_eq!(arm_types.size_of(arm_va), 32);
        assert_eq!(arm_types.align_of(arm_va), 8);
        let arm_vprintf = Aapcs64Abi.classify_function(
            &arm_types,
            &FuncSig {
                ret_ty: CirTypeTable::I32,
                params: vec![arm_va],
                is_variadic: false,
            },
        );
        assert_eq!(
            arm_vprintf.args[0],
            AbiArgPlan::IndirectByRef { caller_copy: true }
        );

        let x86_va = SysvAmd64Abi.register_va_list_type(&mut x86_types);
        assert_eq!(x86_types.size_of(x86_va), 24);
        assert_eq!(x86_types.align_of(x86_va), 8);
        let x86_vprintf = SysvAmd64Abi.classify_function(
            &x86_types,
            &FuncSig {
                ret_ty: CirTypeTable::I32,
                params: vec![x86_va],
                is_variadic: false,
            },
        );
        assert_eq!(
            x86_vprintf.args[0],
            AbiArgPlan::DirectReg(AbiRegClass::Gpr)
        );

        let mut ptx_types = CirTypeTable::new(TargetLayoutConfig::nvptx64());
        let ptx_va = NvptxAbi.register_va_list_type(&mut ptx_types);
        assert_eq!(ptx_types.size_of(ptx_va), 8);
        let (_, dim3_ty) = ptx_types
            .register_record(RecordSpec::c_struct(
                Some("dim3"),
                vec![
                    RecordMemberSpec::field("x", CirTypeTable::U32),
                    RecordMemberSpec::field("y", CirTypeTable::U32),
                    RecordMemberSpec::field("z", CirTypeTable::U32),
                ],
            ))
            .unwrap();
        let ptx_plan = NvptxAbi.classify_function(
            &ptx_types,
            &FuncSig {
                ret_ty: dim3_ty,
                params: vec![dim3_ty, ptx_va],
                is_variadic: false,
            },
        );
        assert_eq!(
            ptx_plan.ret,
            AbiReturnPlan::ParamMemory { size: 12, align: 4 }
        );
        assert_eq!(
            ptx_plan.args[0],
            AbiArgPlan::StackMemory { size: 12, align: 4 }
        );
        assert_eq!(ptx_plan.args[1], AbiArgPlan::DirectReg(AbiRegClass::Gpr));
    }
}

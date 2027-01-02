//! Columnar High-Level IR (`hir` Dialect — "Flat-MLIR") & Algebraic C/CUDA Frontend.
//!
//! Zero `Box<Expr>` pointer trees: all types, symbols, operations (`HirOp`), statements
//! (`HirStmt`), and lexical scopes are stored in flat `Vec` tables indexed by `u32` IDs.
//! Integrates:
//! - Pass 1 (`lexer`): Parallel DFA Endomorphism Monoid scan + SoA `TokTable`.
//! - Pass 2 (`dyck`): Parallel Polycyclic Dyck Monoid scan + stackless `match_idx` jumps.
//! - Pass 3 (`expr_ansv`): Stackless depth-weighted ANSV Min-Cartesian expression parsing.
//! - Pass 4 (`layout_euler`): Closed-form `AffineAlign` struct layout + Tarjan-Vishkin Euler-tour
//!   lexical scope indexing.
//! - Cross-Module Radix-Deduplicated C++ Template Monomorphization (`template<typename T>`).

use crate::c99_ext::{
    GlobalStorage, apply_transparent_union, decode_concatenated_string_tokens,
    deduce_unsized_array_bound, default_variadic_arg_type, enum_head_has_inline_body,
    eval_const_int_tokens, eval_offsetof_designator, global_base_spec, import_type_from_table,
    infer_typeof_expr_src, is_tls_specifier, lookup_leading_typedef_alignment,
    parse_aggregate_members, parse_c99_declarator, parse_c99_param_declarator, parse_enum_def,
    parse_globals_with_base, parse_local_static_global, parse_sub_declarator_with_base,
    parse_top_level_global, parse_typedef_decl, prepend_agg_layout_attrs, promote_c99_integer,
    resolve_builtin_c99_type, split_brace_init_items, split_item_designator_eq,
    try_match_agg_inline_def, usual_arithmetic_type,
};
use crate::cuda_abi::{
    lookup_builtin_cuda_constant, parse_inline_ptx_asm_spans, resolve_builtin_cudart_host_func,
    resolve_cuda_device_intrinsic, try_split_triple_chevron,
};
use crate::dyck::{DyckTree, analyze_delimiters};
use crate::expr_ansv::{
    BinExprOp, ExprCartesianTree, ExprNodeKind, IntLitVal, NO_EXPR, ParsedTypeSpec, UnaryExprOp,
    parse_expr_ansv, try_parse_type_slice,
};
use crate::layout_euler::{EulerTree, NO_NODE, StructLayout, build_euler_tour, layout_struct};
use crate::lexer::{TokKind, TokTable, lex_source};
use gpucc_algebra::{ComputeBackend, SequentialBackend, align_up};
use gpucc_ir::FrontendOptions;
use gpucc_ir::mir::{
    AapcsSmallRet, BitIntrinsicKind, DataReloc, ExecSpace, GlobalSectionKind, InitFiniEntry,
    SmallStructRetDesc, SymLinkage, SymVisibility, SymbolAlias, string_literal_bytes,
};
use rustc_hash::{FxHashMap, FxHashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TypeId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StructId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HirSymId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HirOpId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HirStmtId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HirScopeId(pub u32);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HirFnSig {
    pub ret: TypeId,
    pub params: Vec<TypeId>,
    pub variadic: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HirType {
    Void,
    I8,
    I32,
    I64,
    U64,
    F32,
    Bool,
    U8,
    I16,
    U16,
    U32,
    F64,
    Ptr(TypeId),
    Struct(StructId),
    Array { elem: TypeId, len: u32 },
    FnPtr(u32),
    Vector { elem: TypeId, lanes: u8 },
}

/// High-bit tag on `HirOpKind::Field::field_idx` / `HirLValue::Field::field_idx` marking an access
/// to `HirStructDef::bitfields[(field_idx & 0x7FFF) as usize]` instead of `HirStructDef::fields`.
pub const BITFIELD_MEMBER_FLAG: u16 = 0x8000;

/// High-bit tag on `HirStmt::Switch` case/default target offsets indicating the low 31 bits carry
/// a `HirStmt::Label(lbl_id)` ID rather than a flat top-level `body_slice` statement index.
pub const CASE_IS_LABEL_FLAG: u32 = 1 << 31;

/// Declaration-order member reference inside a `struct` or `union` (preserving positional & next-after-designator C99 initializer order across interleaved regular fields and bitfields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HirAggMemberRef {
    RegularField(u16),
    Bitfield(u16),
}

/// Layout-altering GNU attribute marker inside a C aggregate body. `gpucc-ng`'s GNU normalizer
/// rewrites `__attribute__((packed))` / `__attribute__((aligned(N)))` into the pseudo-member
/// statements `__gpucc_struct_packed__;`, `__gpucc_struct_aligned__(N);` (whole aggregate) and
/// `__gpucc_field_packed__;`, `__gpucc_field_aligned__(N);` (the member declared next).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HirAggLayoutAttr {
    StructPacked,
    StructAlign(u32),
    FieldPacked,
    FieldAlign(u32),
}

/// Parsed aggregate member specification produced by `c99_ext::parse_aggregate_members`.
#[derive(Clone, Debug)]
pub enum HirAggMemberSpec {
    Regular(String, TypeId),
    LayoutAttr(HirAggLayoutAttr),
    Bitfield {
        name: Option<String>,
        base_ty: TypeId,
        bit_width: u8,
        is_signed: bool,
        is_bool: bool,
    },
}

/// Exact LP64 ABI bit-field storage & extraction descriptor on a `HirStructDef`.
#[derive(Clone, Debug)]
pub struct HirBitfieldDef {
    pub name: String,
    pub base_ty: TypeId,
    /// Naturally-aligned byte offset of the load/store container within the enclosing `struct`/`union`.
    pub container_byte_off: u32,
    /// Unsigned container integer type (`U8`, `U16`, `U32`, or `U64`) whose width completely covers the bit-field without reading past `layout.total_size`.
    pub container_ty: TypeId,
    /// Little-endian bit offset (`0..64`) of the LSB within the container word.
    pub bit_offset_in_container: u8,
    /// Width in bits (`1..=64`).
    pub bit_width: u8,
    pub is_signed: bool,
    pub is_bool: bool,
    /// `0` for naturally-aligned LP64 storage-unit bit-fields; `1..=9` for `__attribute__((packed))`
    /// bit-fields accessed byte-by-byte across `[container_byte_off .. container_byte_off + packed_byte_span)`.
    pub packed_byte_span: u8,
}

impl HirBitfieldDef {
    #[inline]
    pub(crate) fn expr_type(&self) -> TypeId {
        if self.is_bool {
            HirTypeTable::BOOL
        } else if self.bit_width < 32 {
            HirTypeTable::I32
        } else if self.bit_width == 32 {
            if self.is_signed {
                HirTypeTable::I32
            } else {
                HirTypeTable::U32
            }
        } else if self.is_signed {
            HirTypeTable::I64
        } else {
            HirTypeTable::U64
        }
    }
}

#[derive(Clone, Debug)]
pub struct HirStructDef {
    pub name: String,
    pub fields: Vec<(String, TypeId)>,
    pub layout: StructLayout,
    /// Maximum member alignment before an alignment attribute on the
    /// aggregate itself. AAPCS64 uses this for a by-value copy.
    pub member_align: u32,
    pub is_union: bool,
    pub is_complete: bool,
    pub bitfields: Vec<HirBitfieldDef>,
    pub unnamed_bf_byte_offs: Vec<u32>,
    pub member_order: Vec<HirAggMemberRef>,
}

/// Object properties needed for unevaluated TLS expressions. An incomplete
/// extern array is distinct from a GNU zero-length array.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TlsLayout {
    pub ty: TypeId,
    pub align: u32,
    pub incomplete: bool,
    pub has_linkage: bool,
}

/// Interned flat type table across a `HirModule`.
#[derive(Clone, Debug)]
pub struct HirTypeTable {
    pub types: Vec<HirType>,
    pub structs: Vec<HirStructDef>,
    pub fn_sigs: Vec<HirFnSig>,
    pub typedefs: FxHashMap<String, TypeId>,
    /// Explicit over-alignment `N` attached to non-aggregate typedef aliases
    /// (`typedef T Alias __attribute__((aligned(N)))`).
    pub typedef_alignments: FxHashMap<String, u32>,
    pub enum_consts: FxHashMap<String, i64>,
    pub enum_const_types: FxHashMap<String, TypeId>,
    pub enum_underlying: FxHashMap<String, TypeId>,
    enum_tags: FxHashSet<String>,
    struct_by_name: FxHashMap<String, StructId>,
    union_by_name: FxHashMap<String, StructId>,
    struct_type_ids: FxHashMap<StructId, TypeId>,
    /// A GNU transparent_union typedef may share a StructId with an ordinary
    /// union tag. Only named parameters with the attributed TypeId are special.
    transparent_unions: FxHashSet<TypeId>,
    ptr_cache: FxHashMap<TypeId, TypeId>,
    array_cache: FxHashMap<(TypeId, u32), TypeId>,
    vector_cache: FxHashMap<(TypeId, u8), TypeId>,
    fn_ptr_cache: FxHashMap<HirFnSig, TypeId>,
    /// Declared value symbols (globals / in-scope locals) mapped to their `TypeId` for unevaluated `sizeof(expr)` inside compile-time constant expressions.
    pub value_sym_types: FxHashMap<String, TypeId>,
    tls_layouts: FxHashMap<String, TlsLayout>,
    /// Only bindings introducing or hiding TLS need undo records. Each
    /// function gets its own type table for constant-expression evaluation.
    tls_shadows: Vec<(String, Option<TypeId>, Option<TlsLayout>)>,
    /// Declared function return types for unevaluated `sizeof(fn(...))` inside constant expressions.
    pub func_ret_types: FxHashMap<String, TypeId>,
    /// AAPCS64 32-byte `struct __va_list` (`void *__stack, *__gr_top, *__vr_top; int __gr_offs, __vr_offs;`).
    pub va_list_aarch64_ty: TypeId,
    /// System V AMD64 24-byte `__va_list_tag[1]` (`HirType::Array { elem: Struct(__va_list_tag), len: 1 }`).
    pub va_list_x86_64_ty: TypeId,
    /// Signedness of plain `char` (C99 §6.2.5p15 leaves it to the ABI): `false` on x86-64 SysV,
    /// `true` on AArch64 AAPCS64 (matching `gcc`/`clang` on `aarch64-linux`).
    pub char_is_unsigned: bool,
    /// AArch64 AAPCS64 `long double`: IEEE 754 binary128, 16 bytes / 16-byte aligned, passed and
    /// returned in `v0..v7` like a 128-bit vector. A dedicated (never interned) `Vector` type so
    /// storage / calls reuse the `V128` plumbing while arithmetic and conversions are lowered to
    /// the `libgcc` soft-float routines (`__addtf3`, `__extenddftf2`, ...).
    /// `VOID` unless the AAPCS64 ABI is active.
    pub long_double_binary128_ty: TypeId,
    /// SysV x87 extended precision in 16 bytes. Supported as the corresponding
    /// real type of complex expressions; standalone scalar arithmetic is rejected.
    pub long_double_x87_ty: TypeId,
    /// Distinct scalar types backed by two-field storage records. Their IDs,
    /// not their layouts, distinguish C complex from ordinary aggregates.
    complex: [TypeId; 4],
    /// Aggregates containing `long double` or SIMD. Check for a supported homogeneous
    /// shape at the ABI boundary, *not* while constructing a potentially mixed parent.
    pub abi_irregular_structs: FxHashSet<StructId>,
    /// Aggregates with `align > 8` (over-aligned structs/unions) whose variadic `va_arg` extraction
    /// convention is rejected cleanly.
    pub va_arg_irregular_structs: FxHashSet<StructId>,
    /// Packed structs that place at least one regular member at a non-naturally-aligned byte offset
    /// (SysV AMD64 §3.2.3 class `MEMORY`; rejected inside GPU device kernels).
    pub unaligned_packed_structs: FxHashSet<StructId>,
    /// Packed structs/unions containing at least one `__attribute__((packed))` bit-field
    /// (SysV AMD64 §3.2.3 class `INTEGER`; rejected inside GPU device kernels).
    pub packed_bitfield_structs: FxHashSet<StructId>,
    /// `typedef T Name __attribute__((aligned(N)))` aliases of non-aggregate types whose alignment
    /// is under-aligned below `T`'s natural alignment.
    pub poisoned_typedefs: FxHashMap<String, String>,
    /// Aggregate definitions whose requested layout `gpucc-fe` refuses to emit.
    pub layout_errors: Vec<String>,
}

impl Default for HirTypeTable {
    fn default() -> Self {
        Self::new()
    }
}

impl HirTypeTable {
    pub const VOID: TypeId = TypeId(0);
    pub const I8: TypeId = TypeId(1);
    pub const I32: TypeId = TypeId(2);
    pub const I64: TypeId = TypeId(3);
    pub const U64: TypeId = TypeId(4);
    pub const F32: TypeId = TypeId(5);
    pub const BOOL: TypeId = TypeId(6);
    pub const U8: TypeId = TypeId(7);
    pub const I16: TypeId = TypeId(8);
    pub const U16: TypeId = TypeId(9);
    pub const U32: TypeId = TypeId(10);
    pub const F64: TypeId = TypeId(11);

    pub fn new() -> Self {
        let mut tbl = Self {
            types: vec![
                HirType::Void,
                HirType::I8,
                HirType::I32,
                HirType::I64,
                HirType::U64,
                HirType::F32,
                HirType::Bool,
                HirType::U8,
                HirType::I16,
                HirType::U16,
                HirType::U32,
                HirType::F64,
            ],
            structs: Vec::new(),
            fn_sigs: Vec::new(),
            typedefs: FxHashMap::default(),
            typedef_alignments: FxHashMap::default(),
            enum_consts: FxHashMap::default(),
            enum_const_types: FxHashMap::default(),
            enum_underlying: FxHashMap::default(),
            enum_tags: FxHashSet::default(),
            struct_by_name: FxHashMap::default(),
            union_by_name: FxHashMap::default(),
            struct_type_ids: FxHashMap::default(),
            transparent_unions: FxHashSet::default(),
            ptr_cache: FxHashMap::default(),
            array_cache: FxHashMap::default(),
            vector_cache: FxHashMap::default(),
            fn_ptr_cache: FxHashMap::default(),
            value_sym_types: FxHashMap::default(),
            tls_layouts: FxHashMap::default(),
            tls_shadows: Vec::new(),
            func_ret_types: FxHashMap::default(),
            va_list_aarch64_ty: Self::VOID,
            va_list_x86_64_ty: Self::VOID,
            char_is_unsigned: false,
            long_double_binary128_ty: Self::VOID,
            complex: [Self::VOID; 4],
            long_double_x87_ty: Self::VOID,
            abi_irregular_structs: FxHashSet::default(),
            va_arg_irregular_structs: FxHashSet::default(),
            unaligned_packed_structs: FxHashSet::default(),
            packed_bitfield_structs: FxHashSet::default(),
            poisoned_typedefs: FxHashMap::default(),
            layout_errors: Vec::new(),
        };
        // Pre-register standard 12-byte CUDA `dim3 { uint32_t x, y, z; }` struct.
        tbl.register_struct(
            "dim3".to_string(),
            vec![
                ("x".to_string(), Self::U32),
                ("y".to_string(), Self::U32),
                ("z".to_string(), Self::U32),
            ],
            &SequentialBackend,
        );
        // Pre-register AAPCS64 `struct __va_list` (32 bytes, 8-byte aligned) and
        // System V AMD64 `__va_list_tag[1]` (24 bytes, 8-byte aligned).
        let void_ptr = tbl.intern_ptr(Self::VOID);
        tbl.va_list_aarch64_ty = tbl.register_struct(
            "__gpucc_va_list_arm64".to_string(),
            vec![
                ("__stack".to_string(), void_ptr),
                ("__gr_top".to_string(), void_ptr),
                ("__vr_top".to_string(), void_ptr),
                ("__gr_offs".to_string(), Self::I32),
                ("__vr_offs".to_string(), Self::I32),
            ],
            &SequentialBackend,
        );
        let x86_tag_ty = tbl.register_struct(
            "__gpucc_va_list_x86_tag".to_string(),
            vec![
                ("gp_offset".to_string(), Self::U32),
                ("fp_offset".to_string(), Self::U32),
                ("overflow_arg_area".to_string(), void_ptr),
                ("reg_save_area".to_string(), void_ptr),
            ],
            &SequentialBackend,
        );
        tbl.va_list_x86_64_ty = tbl.intern_array(x86_tag_ty, 1);
        // Two distinct 16-byte `long double` types, deliberately NOT entered in `vector_cache` so
        // no GNU `vector_size(16)` type can ever alias them.
        for is_binary128 in [true, false] {
            let tid = TypeId(tbl.types.len() as u32);
            tbl.types.push(HirType::Vector {
                elem: Self::U64,
                lanes: 2,
            });
            if is_binary128 {
                tbl.long_double_binary128_ty = tid;
            } else {
                tbl.long_double_x87_ty = tid;
            }
        }
        // C99 6.2.5: identical storage/alignment to T[2]. Reuse the small
        // struct ABI classifier for the float/double HFAs and SSE eightbytes.
        // The internal names cannot be spelled as struct tags or field names.
        for (idx, (name, elem)) in [
            ("float _Complex", Self::F32),
            ("double _Complex", Self::F64),
            ("binary128 _Complex", tbl.long_double_binary128_ty),
            ("x87 _Complex", tbl.long_double_x87_ty),
        ]
        .into_iter()
        .enumerate()
        {
            tbl.complex[idx] = tbl.register_struct(
                name.to_owned(),
                vec![(".real".into(), elem), (".imag".into(), elem)],
                &SequentialBackend,
            );
        }
        // The default table, like FrontendOptions::default(), is SysV.
        // Keep the private complex storage type interned for stable IDs.
        tbl.long_double_binary128_ty = Self::VOID;
        tbl
    }

    pub(crate) fn select_aapcs64(&mut self) {
        self.long_double_binary128_ty = self.complex_elem(self.complex[2]).unwrap();
    }

    /// The C frontend activates the binary128 ABI once, at target selection. Do not
    /// use the signedness of plain char to classify aggregates during lowering.
    #[inline]
    pub(crate) fn is_aapcs64(&self) -> bool {
        self.long_double_binary128_ty != Self::VOID
    }

    /// `long double` of the current target.
    #[inline]
    pub fn long_double_ty(&self) -> TypeId {
        if self.is_aapcs64() {
            self.long_double_binary128_ty
        } else {
            self.long_double_x87_ty
        }
    }

    /// `true` for either target's `long double` type.
    #[inline]
    pub fn is_long_double(&self, tid: TypeId) -> bool {
        tid != Self::VOID
            && (tid == self.long_double_binary128_ty || tid == self.long_double_x87_ty)
    }

    pub(crate) fn complex_of(&self, elem: TypeId) -> Option<TypeId> {
        Some(
            self.complex[match elem {
                Self::F32 => 0,
                Self::F64 => 1,
                t if t != Self::VOID && t == self.long_double_binary128_ty => 2,
                t if t == self.long_double_x87_ty => 3,
                _ => return None,
            }],
        )
    }

    pub(crate) fn complex_elem(&self, ty: TypeId) -> Option<TypeId> {
        if !self.complex.contains(&ty) {
            return None;
        }
        let HirType::Struct(sid) = *self.get(ty) else {
            unreachable!()
        };
        Some(self.structs[sid.0 as usize].fields[0].1)
    }

    pub(crate) fn is_long_complex(&self, ty: TypeId) -> bool {
        ty == self.complex[2] || ty == self.complex[3]
    }

    /// C99 6.3.1.8: find the common corresponding real type without
    /// converting a real operand to complex (important for infinities).
    pub(crate) fn complex_common(&self, a: TypeId, b: TypeId) -> Result<TypeId, String> {
        let a = self.complex_elem(a).unwrap_or(a);
        let b = self.complex_elem(b).unwrap_or(b);
        if [a, b]
            .iter()
            .any(|&t| !self.is_integer(t) && self.complex_of(t).is_none())
        {
            return Err("non-arithmetic operand in _Complex expression".into());
        }
        let elem = if self.is_long_double(a) || self.is_long_double(b) {
            self.long_double_ty()
        } else {
            usual_arithmetic_type(a, b)
        };
        self.complex_of(elem)
            .ok_or_else(|| "expected _Complex operand".into())
    }

    pub(crate) fn transparent_union(&mut self, ty: TypeId, alias: bool) -> TypeId {
        if self.transparent_unions.contains(&ty) {
            return ty;
        }
        // A trailing typedef attribute must not change earlier declarations
        // using the unqualified tag or other typedefs of it.
        let tid = if alias {
            let tid = TypeId(self.types.len() as u32);
            self.types.push(self.get(ty).clone());
            tid
        } else {
            ty
        };
        self.transparent_unions.insert(tid);
        tid
    }

    /// A transparent typedef changes how a parameter is passed, not the
    /// identity of the union in assignments, initializers or type queries.
    pub(crate) fn same_c_type(&self, a: TypeId, b: TypeId) -> bool {
        a == b || (matches!(self.get(a), HirType::Struct(_)) && self.get(a) == self.get(b))
    }

    pub(crate) fn parameter_abi_type(&self, tid: TypeId) -> TypeId {
        if let HirType::Struct(sid) = *self.get(tid)
            && self.transparent_unions.contains(&tid)
        {
            return self.structs[sid.0 as usize].fields[0].1;
        }
        tid
    }

    pub fn dim3_struct_and_type(&self) -> Option<(StructId, TypeId)> {
        let sid = *self.struct_by_name.get("dim3")?;
        let tid = *self.struct_type_ids.get(&sid)?;
        Some((sid, tid))
    }

    #[inline]
    pub fn type_id_for_struct(&self, sid: StructId) -> TypeId {
        if let Some(&tid) = self.struct_type_ids.get(&sid) {
            return tid;
        }
        self.types
            .iter()
            .position(|t| *t == HirType::Struct(sid))
            .map(|i| TypeId(i as u32))
            .expect("missing HirType::Struct entry for StructId")
    }

    #[inline]
    pub fn register_imported_struct_type_id(&mut self, sid: StructId, tid: TypeId) {
        self.struct_type_ids.insert(sid, tid);
    }

    /// `true` if `tid` is (an array of) an aggregate holding `long double` or a SIMD vector.
    pub fn type_is_abi_irregular(&self, tid: TypeId) -> bool {
        match *self.get(tid) {
            HirType::Struct(sid) => self.abi_irregular_structs.contains(&sid),
            HirType::Array { elem, .. } => self.type_is_abi_irregular(elem),
            HirType::Vector { .. } => true,
            _ => self.is_long_double(tid),
        }
    }

    /// `true` if `tid` is (an array of) an over-aligned (`align > 8`) aggregate unsuitable for `va_arg`.
    pub fn type_is_va_arg_irregular(&self, tid: TypeId) -> bool {
        match *self.get(tid) {
            HirType::Struct(sid) => {
                self.va_arg_irregular_structs.contains(&sid)
                    || self.structs[sid.0 as usize].layout.align > 8
            }
            HirType::Array { elem, .. } => self.type_is_va_arg_irregular(elem),
            _ => false,
        }
    }

    /// Error unless `tid` can be passed / returned BY VALUE with the implemented C ABI.
    pub fn check_by_value_abi(&self, tid: TypeId, what: &str) -> Result<(), String> {
        if tid == self.long_double_x87_ty {
            return Err(format!(
                "unsupported: {what} of type `long double` (x87 80-bit extended precision is not \
                 implemented by `gpucc-fe` on x86-64)"
            ));
        }
        if !self.is_long_complex(tid)
            && let HirType::Struct(sid) = *self.get(tid)
            && self.abi_irregular_structs.contains(&sid)
            && self.struct_hva(sid).is_none()
        {
            return Err(format!(
                "unsupported: {what} of SIMD-vector / `long double`-carrying aggregate \
                 type `{}` by value (its calling convention is not implemented by `gpucc-fe`)",
                self.structs[sid.0 as usize].name
            ));
        }
        Ok(())
    }

    /// Error unless `tid` can be extracted from a variadic `va_list` via `va_arg`.
    pub fn check_va_arg_abi(&self, tid: TypeId) -> Result<(), String> {
        self.check_by_value_abi(tid, "`va_arg`")?;
        if !self.is_long_complex(tid)
            && let HirType::Struct(sid) = *self.get(tid)
            && self.struct_hva(sid).is_none()
            && (self.va_arg_irregular_structs.contains(&sid)
                || self.structs[sid.0 as usize].layout.align > 8)
        {
            return Err(format!(
                "unsupported: `va_arg` of over-aligned aggregate type `{}` (align {})",
                self.structs[sid.0 as usize].name, self.structs[sid.0 as usize].layout.align
            ));
        }
        Ok(())
    }

    /// Apply `typedef T alias __attribute__((aligned(n)))`: returns the type `alias` must name.
    /// An alignment equal to `T`'s is a no-op; a larger power-of-two alignment on a complete
    /// aggregate yields a distinct re-aligned copy of unchanged size; a larger power-of-two
    /// alignment on a non-aggregate records `typedef_alignments[alias] = n` (propagated to
    /// `_Alignof(alias)` and variables/fields declared with `alias`).
    pub fn apply_typedef_alignment(&mut self, alias: &str, base: TypeId, n: u32) -> TypeId {
        if n == 0 {
            return base;
        }
        let nat = self.align_of(base).max(1);
        if n == nat {
            return base;
        }
        // Non-aggregate scalar & SIMD vector typedefs (`typedef uint16_t unalign16 __attribute__((aligned(1)));`,
        // `typedef float v4sf_u __attribute__((vector_size(16), aligned(1)));`, `typedef int a64 __attribute__((aligned(64)));`)
        // lower to unaligned-safe host loads/stores and record `typedef_alignments[alias] = n`
        // so `_Alignof(alias)` and struct fields declared with `alias` match GCC byte-for-byte.
        if n.is_power_of_two()
            && (!matches!(self.get(base), HirType::Struct(_)) || self.complex_elem(base).is_some())
            && !self.is_long_double(base)
        {
            self.typedef_alignments.insert(alias.to_string(), n);
            return base;
        }
        if let HirType::Struct(sid) = *self.get(base)
            && self.structs[sid.0 as usize].is_complete
            && n > nat
            && n.is_power_of_two()
        {
            let mut def = self.structs[sid.0 as usize].clone();
            def.name = format!("__gpucc_aligned_{alias}");
            // GCC raises the alias's alignment but keeps `sizeof` (so it need not be a multiple).
            def.layout.align = n;
            let new_sid = StructId(self.structs.len() as u32);
            let by_name = if def.is_union {
                &mut self.union_by_name
            } else {
                &mut self.struct_by_name
            };
            by_name.insert(def.name.clone(), new_sid);
            self.structs.push(def);
            if self.abi_irregular_structs.contains(&sid) {
                self.abi_irregular_structs.insert(new_sid);
            }
            if n > 8 || self.va_arg_irregular_structs.contains(&sid) {
                self.va_arg_irregular_structs.insert(new_sid);
            }
            if self.unaligned_packed_structs.contains(&sid) {
                self.unaligned_packed_structs.insert(new_sid);
            }
            if self.packed_bitfield_structs.contains(&sid) {
                self.packed_bitfield_structs.insert(new_sid);
            }
            let tid = TypeId(self.types.len() as u32);
            self.types.push(HirType::Struct(new_sid));
            self.struct_type_ids.insert(new_sid, tid);
            return tid;
        }
        self.poisoned_typedefs.insert(
            alias.to_string(),
            format!(
                "unsupported layout-altering attribute `aligned({n})` on a typedef of a type with \
                 alignment {nat}"
            ),
        );
        base
    }

    /// Whether C uses a hidden indirect result (excluding AAPCS64 HVAs and complex).
    #[inline]
    pub fn needs_sret(&self, ret_ty: TypeId) -> bool {
        match *self.get(ret_ty) {
            HirType::Struct(sid) => {
                !self.is_long_complex(ret_ty)
                    && self.classify_small_struct_ret(sid).is_none()
                    && !(self.is_aapcs64() && self.struct_hva(sid).is_some())
            }
            _ => false,
        }
    }

    /// The type id of plain `char` for the configured target ABI.
    #[inline]
    pub fn plain_char(&self) -> TypeId {
        if self.char_is_unsigned {
            Self::U8
        } else {
            Self::I8
        }
    }

    pub fn get(&self, id: TypeId) -> &HirType {
        &self.types[id.0 as usize]
    }

    /// Pre-intern up to 3 levels of pointer indirection (`T*`, `T**`, `T***`) for all known base
    /// and struct types so parallel per-function HIR lowering shares deterministic `TypeId`s!
    pub fn pre_intern_common_pointers(&mut self) {
        let base_count = self.types.len();
        let mut cur_ids: Vec<TypeId> = (0..base_count as u32).map(TypeId).collect();
        for _level in 0..3 {
            let mut next_ids = Vec::with_capacity(cur_ids.len());
            for tid in cur_ids {
                next_ids.push(self.intern_ptr(tid));
            }
            cur_ids = next_ids;
        }
    }

    pub fn intern_ptr(&mut self, inner: TypeId) -> TypeId {
        if let Some(&id) = self.ptr_cache.get(&inner) {
            return id;
        }
        let id = TypeId(self.types.len() as u32);
        self.types.push(HirType::Ptr(inner));
        self.ptr_cache.insert(inner, id);
        id
    }

    pub fn intern_array(&mut self, elem: TypeId, len: u32) -> TypeId {
        if let Some(&id) = self.array_cache.get(&(elem, len)) {
            return id;
        }
        let id = TypeId(self.types.len() as u32);
        self.types.push(HirType::Array { elem, len });
        self.array_cache.insert((elem, len), id);
        id
    }

    pub fn intern_vector(&mut self, elem: TypeId, lanes: u8) -> TypeId {
        if let Some(&id) = self.vector_cache.get(&(elem, lanes)) {
            return id;
        }
        let id = TypeId(self.types.len() as u32);
        self.types.push(HirType::Vector { elem, lanes });
        self.vector_cache.insert((elem, lanes), id);
        id
    }

    pub fn intern_fn_ptr(&mut self, sig: HirFnSig) -> TypeId {
        if let Some(&id) = self.fn_ptr_cache.get(&sig) {
            return id;
        }
        let sig_idx = self.fn_sigs.len() as u32;
        self.fn_sigs.push(sig.clone());
        let id = TypeId(self.types.len() as u32);
        self.types.push(HirType::FnPtr(sig_idx));
        self.fn_ptr_cache.insert(sig, id);
        id
    }

    pub fn register_typedef(&mut self, name: String, ty: TypeId) {
        self.typedefs.insert(name, ty);
    }

    pub fn register_enum_tag(&mut self, name: String) {
        self.enum_tags.insert(name);
    }

    pub fn set_enum_underlying(&mut self, name: String, ty: TypeId) {
        self.enum_tags.insert(name.clone());
        self.enum_underlying.insert(name, ty);
    }

    pub fn register_enum_const(&mut self, name: String, val: i64) {
        self.register_enum_const_typed(name, val, Self::I32);
    }

    pub fn register_enum_const_typed(&mut self, name: String, val: i64, ty: TypeId) {
        self.enum_consts.insert(name.clone(), val);
        self.enum_const_types.insert(name, ty);
    }

    /// Allocate a stable `(StructId, TypeId)` for a forward-declared incomplete `struct Tag;`
    /// (or return the existing `TypeId` if `struct Tag` was already forward-declared or defined).
    pub fn ensure_incomplete_struct(&mut self, name: String) -> TypeId {
        if let Some(&sid) = self.struct_by_name.get(&name) {
            return self.type_id_for_struct(sid);
        }
        let sid = StructId(self.structs.len() as u32);
        self.structs.push(HirStructDef {
            name: name.clone(),
            fields: Vec::new(),
            layout: StructLayout {
                field_offsets: Vec::new(),
                raw_size: 0,
                total_size: 0,
                align: 1,
            },
            member_align: 1,
            is_union: false,
            is_complete: false,
            bitfields: Vec::new(),
            unnamed_bf_byte_offs: Vec::new(),
            member_order: Vec::new(),
        });
        self.struct_by_name.insert(name, sid);
        let tid = TypeId(self.types.len() as u32);
        self.types.push(HirType::Struct(sid));
        self.struct_type_ids.insert(sid, tid);
        tid
    }

    /// Allocate a stable `(StructId, TypeId)` for a forward-declared incomplete `union Tag;`.
    pub fn ensure_incomplete_union(&mut self, name: String) -> TypeId {
        if let Some(&sid) = self.union_by_name.get(&name) {
            return self.type_id_for_struct(sid);
        }
        let sid = StructId(self.structs.len() as u32);
        self.structs.push(HirStructDef {
            name: name.clone(),
            fields: Vec::new(),
            layout: StructLayout {
                field_offsets: Vec::new(),
                raw_size: 0,
                total_size: 0,
                align: 1,
            },
            member_align: 1,
            is_union: true,
            is_complete: false,
            bitfields: Vec::new(),
            unnamed_bf_byte_offs: Vec::new(),
            member_order: Vec::new(),
        });
        self.union_by_name.insert(name, sid);
        let tid = TypeId(self.types.len() as u32);
        self.types.push(HirType::Struct(sid));
        self.struct_type_ids.insert(sid, tid);
        tid
    }

    #[inline]
    fn unsigned_container_for_bytes(unit_bytes: u32) -> TypeId {
        match unit_bytes {
            1 => Self::U8,
            2 => Self::U16,
            4 => Self::U32,
            _ => Self::U64,
        }
    }

    /// Register a `struct` with regular fields only (convenience wrapper around `register_struct_with_members`).
    pub fn register_struct<B: ComputeBackend>(
        &mut self,
        name: String,
        fields: Vec<(String, TypeId)>,
        backend: &B,
    ) -> TypeId {
        let members = fields
            .into_iter()
            .map(|(n, t)| HirAggMemberSpec::Regular(n, t))
            .collect();
        self.register_struct_with_members(name, members, backend)
    }

    /// Register or complete in place a `struct` supporting both regular fields and LP64 C bitfields!
    pub fn register_struct_with_members<B: ComputeBackend>(
        &mut self,
        name: String,
        members: Vec<HirAggMemberSpec>,
        backend: &B,
    ) -> TypeId {
        if let Some(&sid) = self.struct_by_name.get(&name)
            && self.structs[sid.0 as usize].is_complete
        {
            return self.type_id_for_struct(sid);
        }

        let has_any_bitfield = members
            .iter()
            .any(|m| matches!(m, HirAggMemberSpec::Bitfield { .. }));
        let has_layout_attr = members
            .iter()
            .any(|m| matches!(m, HirAggMemberSpec::LayoutAttr(_)));
        let mut irregular = false;
        let mut va_arg_irregular = false;
        let mut saw_unaligned_member = false;
        let mut saw_packed_bitfield = false;

        let (fields, bitfields, unnamed_bf_byte_offs, member_order, member_align, layout) =
            if !has_any_bitfield && !has_layout_attr {
                let mut fields = Vec::with_capacity(members.len());
                let mut member_order = Vec::with_capacity(members.len());
                for (idx, m) in members.into_iter().enumerate() {
                    if let HirAggMemberSpec::Regular(n, t) = m {
                        irregular |= self.type_is_abi_irregular(t);
                        va_arg_irregular |= self.type_is_va_arg_irregular(t);
                        fields.push((n, t));
                        member_order.push(HirAggMemberRef::RegularField(idx as u16));
                    }
                }
                let field_align_sizes: Vec<(u32, u32)> = fields
                    .iter()
                    .map(|&(_, tid)| (self.align_of(tid), self.size_of(tid)))
                    .collect();
                let layout = layout_struct(&field_align_sizes, backend);
                va_arg_irregular |= layout.align > 8;
                (
                    fields, Vec::new(), Vec::new(), member_order, layout.align, layout,
                )
            } else {
                let struct_packed = members.iter().any(|m| {
                    matches!(m, HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::StructPacked))
                });
                let mut struct_min_align: u32 = 1;
                let mut pend_packed = false;
                let mut pend_align: Option<u32> = None;
                let mut fields: Vec<(String, TypeId)> = Vec::new();
                let mut field_offsets: Vec<u32> = Vec::new();
                let mut bitfields: Vec<HirBitfieldDef> = Vec::new();
                let mut unnamed_bf_byte_offs: Vec<u32> = Vec::new();
                let mut member_order: Vec<HirAggMemberRef> = Vec::new();
                let mut bit_cursor: u32 = 0;
                let mut max_align: u32 = 1;

                for m in members {
                    match m {
                        HirAggMemberSpec::LayoutAttr(attr) => match attr {
                            HirAggLayoutAttr::StructPacked => {}
                            HirAggLayoutAttr::StructAlign(n) => {
                                struct_min_align = struct_min_align.max(n.max(1));
                            }
                            HirAggLayoutAttr::FieldPacked => pend_packed = true,
                            HirAggLayoutAttr::FieldAlign(n) => {
                                pend_align = Some(pend_align.unwrap_or(1).max(n.max(1)));
                            }
                        },
                        HirAggMemberSpec::Regular(fname, ftid) => {
                            let nat_align = self.align_of(ftid).max(1);
                            let packed = std::mem::take(&mut pend_packed) || struct_packed;
                            let f_align = match (pend_align.take(), packed) {
                                (Some(n), true) => n,
                                (Some(n), false) => nat_align.max(n),
                                (None, true) => 1,
                                (None, false) => nat_align,
                            };
                            irregular |= self.type_is_abi_irregular(ftid);
                            va_arg_irregular |=
                                (f_align > 8) || self.type_is_va_arg_irregular(ftid);
                            let f_size = self.size_of(ftid);
                            let byte_cursor = bit_cursor.div_ceil(8);
                            let foff = align_up(byte_cursor, f_align);
                            if foff % nat_align != 0 || self.type_has_unaligned_regular_field(ftid) {
                                saw_unaligned_member = true;
                            }
                            if self.type_has_packed_bitfield(ftid) {
                                saw_packed_bitfield = true;
                            }
                            max_align = max_align.max(f_align);
                            let fidx = fields.len() as u16;
                            fields.push((fname, ftid));
                            field_offsets.push(foff);
                            member_order.push(HirAggMemberRef::RegularField(fidx));
                            bit_cursor = (foff + f_size) * 8;
                        }
                        HirAggMemberSpec::Bitfield {
                            name: bf_name,
                            base_ty,
                            bit_width,
                            is_signed,
                            is_bool,
                        } => {
                            let unit_bytes = self.size_of(base_ty).clamp(1, 8);
                            let unit_bits = unit_bytes * 8;
                            let unit_align = self.align_of(base_ty).clamp(1, 8);
                            let packed = std::mem::take(&mut pend_packed) || struct_packed;
                            if packed {
                                saw_packed_bitfield = true;
                                max_align = max_align.max(1);
                                if bit_width == 0 {
                                    bit_cursor = align_up(bit_cursor, unit_bits);
                                    continue;
                                }
                                let w = u32::from(bit_width);
                                let container_byte_off = bit_cursor / 8;
                                let bit_offset_in_container = (bit_cursor % 8) as u8;
                                let span_bytes =
                                    (u32::from(bit_offset_in_container) + w).div_ceil(8) as u8;
                                bit_cursor += w;
                                if let Some(fname) = bf_name {
                                    let bidx = bitfields.len() as u16;
                                    bitfields.push(HirBitfieldDef {
                                        name: fname,
                                        base_ty,
                                        container_byte_off,
                                        container_ty: HirTypeTable::U8,
                                        bit_offset_in_container,
                                        bit_width,
                                        is_signed,
                                        is_bool,
                                        packed_byte_span: span_bytes,
                                    });
                                    member_order.push(HirAggMemberRef::Bitfield(bidx));
                                } else {
                                    unnamed_bf_byte_offs.push(container_byte_off);
                                }
                                continue;
                            }
                            // AAPCS64 aligns structs to unnamed/zero-width
                            // bitfield types too (§8.1.8.2), while SysV AMD64 (§3.1.2) only aligns to named bitfields!
                            if bf_name.is_some() || self.is_aapcs64() {
                                max_align = max_align.max(unit_align);
                            }
                            if bit_width == 0 {
                                bit_cursor = align_up(bit_cursor, unit_bits);
                                continue;
                            }
                            let w = u32::from(bit_width);
                            if (bit_cursor / unit_bits) != ((bit_cursor + w - 1) / unit_bits) {
                                bit_cursor = align_up(bit_cursor, unit_bits);
                            }
                            let start_byte_off = bit_cursor / 8;
                            let container_byte_off = (bit_cursor / unit_bits) * unit_bytes;
                            let bit_offset_in_container =
                                (bit_cursor - container_byte_off * 8) as u8;
                            let container_ty = Self::unsigned_container_for_bytes(unit_bytes);
                            bit_cursor += w;
                            if let Some(fname) = bf_name {
                                let bidx = bitfields.len() as u16;
                                bitfields.push(HirBitfieldDef {
                                    name: fname,
                                    base_ty,
                                    container_byte_off,
                                    container_ty,
                                    bit_offset_in_container,
                                    bit_width,
                                    is_signed,
                                    is_bool,
                                    packed_byte_span: 0,
                                });
                                member_order.push(HirAggMemberRef::Bitfield(bidx));
                            } else {
                                unnamed_bf_byte_offs.push(start_byte_off);
                            }
                        }
                    }
                }
                let align = max_align.max(struct_min_align);
                va_arg_irregular |= align > 8;
                let raw_size = bit_cursor.div_ceil(8);
                let total_size = align_up(raw_size, align);
                let layout = StructLayout {
                    field_offsets,
                    raw_size,
                    total_size,
                    align,
                };
                (
                    fields, bitfields, unnamed_bf_byte_offs, member_order, max_align, layout,
                )
            };

        if let Some(&sid) = self.struct_by_name.get(&name) {
            if irregular {
                self.abi_irregular_structs.insert(sid);
            }
            if va_arg_irregular {
                self.va_arg_irregular_structs.insert(sid);
            }
            if saw_unaligned_member {
                self.unaligned_packed_structs.insert(sid);
            }
            if saw_packed_bitfield {
                self.packed_bitfield_structs.insert(sid);
            }
            self.structs[sid.0 as usize] = HirStructDef {
                name,
                fields,
                layout,
                member_align,
                is_union: false,
                is_complete: true,
                bitfields,
                unnamed_bf_byte_offs,
                member_order,
            };
            return self.type_id_for_struct(sid);
        }

        let sid = StructId(self.structs.len() as u32);
        if irregular {
            self.abi_irregular_structs.insert(sid);
        }
        if va_arg_irregular {
            self.va_arg_irregular_structs.insert(sid);
        }
        if saw_unaligned_member {
            self.unaligned_packed_structs.insert(sid);
        }
        if saw_packed_bitfield {
            self.packed_bitfield_structs.insert(sid);
        }
        self.structs.push(HirStructDef {
            name: name.clone(),
            fields,
            layout,
            member_align,
            is_union: false,
            is_complete: true,
            bitfields,
            unnamed_bf_byte_offs,
            member_order,
        });
        self.struct_by_name.insert(name, sid);
        let tid = TypeId(self.types.len() as u32);
        self.types.push(HirType::Struct(sid));
        self.struct_type_ids.insert(sid, tid);
        tid
    }

    /// Register a `union` with regular fields only (convenience wrapper around `register_union_with_members`).
    pub fn register_union(&mut self, name: String, fields: Vec<(String, TypeId)>) -> TypeId {
        let members = fields
            .into_iter()
            .map(|(n, t)| HirAggMemberSpec::Regular(n, t))
            .collect();
        self.register_union_with_members(name, members)
    }

    /// Register or complete in place a `union` where all regular fields and bitfields reside at offset `0`.
    pub fn register_union_with_members(
        &mut self,
        name: String,
        members: Vec<HirAggMemberSpec>,
    ) -> TypeId {
        if let Some(&sid) = self.union_by_name.get(&name)
            && self.structs[sid.0 as usize].is_complete
        {
            return self.type_id_for_struct(sid);
        }

        let mut fields: Vec<(String, TypeId)> = Vec::new();
        let mut bitfields: Vec<HirBitfieldDef> = Vec::new();
        let mut unnamed_bf_byte_offs: Vec<u32> = Vec::new();
        let mut member_order: Vec<HirAggMemberRef> = Vec::new();
        let mut max_align: u32 = 1;
        let mut max_size: u32 = 0;
        let union_packed = members
            .iter()
            .any(|m| matches!(m, HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::StructPacked)));
        let mut union_min_align: u32 = 1;
        let mut pend_packed = false;
        let mut pend_align: Option<u32> = None;
        let mut irregular = false;
        let mut va_arg_irregular = false;
        let mut saw_unaligned_member = false;
        let mut saw_packed_bitfield = false;

        for m in members {
            match m {
                HirAggMemberSpec::LayoutAttr(attr) => match attr {
                    HirAggLayoutAttr::StructPacked => {}
                    HirAggLayoutAttr::StructAlign(n) => {
                        union_min_align = union_min_align.max(n.max(1));
                    }
                    HirAggLayoutAttr::FieldPacked => pend_packed = true,
                    HirAggLayoutAttr::FieldAlign(n) => {
                        pend_align = Some(pend_align.unwrap_or(1).max(n.max(1)));
                    }
                },
                HirAggMemberSpec::Regular(fname, ftid) => {
                    let nat_align = self.align_of(ftid).max(1);
                    let packed = std::mem::take(&mut pend_packed) || union_packed;
                    let f_align = match (pend_align.take(), packed) {
                        (Some(n), true) => n,
                        (Some(n), false) => nat_align.max(n),
                        (None, true) => 1,
                        (None, false) => nat_align,
                    };
                    irregular |= self.type_is_abi_irregular(ftid);
                    va_arg_irregular |= (f_align > 8) || self.type_is_va_arg_irregular(ftid);
                    if self.type_has_unaligned_regular_field(ftid) {
                        saw_unaligned_member = true;
                    }
                    if self.type_has_packed_bitfield(ftid) {
                        saw_packed_bitfield = true;
                    }
                    max_align = max_align.max(f_align);
                    max_size = max_size.max(self.size_of(ftid));
                    let fidx = fields.len() as u16;
                    fields.push((fname, ftid));
                    member_order.push(HirAggMemberRef::RegularField(fidx));
                }
                HirAggMemberSpec::Bitfield {
                    name: bf_name,
                    base_ty,
                    bit_width,
                    is_signed,
                    is_bool,
                } => {
                    let packed = std::mem::take(&mut pend_packed) || union_packed;
                    if bf_name.is_none() {
                        unnamed_bf_byte_offs.push(0);
                    }
                    if bit_width == 0 {
                        continue;
                    }
                    let unit_bytes = self.size_of(base_ty).clamp(1, 8);
                    let unit_align = self.align_of(base_ty).clamp(1, 8);
                    if packed {
                        saw_packed_bitfield = true;
                        max_align = max_align.max(1);
                        let span_bytes = u32::from(bit_width).div_ceil(8);
                        max_size = max_size.max(span_bytes);
                        if let Some(fname) = bf_name {
                            let bidx = bitfields.len() as u16;
                            bitfields.push(HirBitfieldDef {
                                name: fname,
                                base_ty,
                                container_byte_off: 0,
                                container_ty: HirTypeTable::U8,
                                bit_offset_in_container: 0,
                                bit_width,
                                is_signed,
                                is_bool,
                                packed_byte_span: span_bytes as u8,
                            });
                            member_order.push(HirAggMemberRef::Bitfield(bidx));
                        }
                        continue;
                    }
                    if bf_name.is_some() || self.is_aapcs64() {
                        max_align = max_align.max(unit_align);
                    }
                    max_size = max_size.max(unit_bytes);
                    if let Some(fname) = bf_name {
                        let bidx = bitfields.len() as u16;
                        bitfields.push(HirBitfieldDef {
                            name: fname,
                            base_ty,
                            container_byte_off: 0,
                            container_ty: Self::unsigned_container_for_bytes(unit_bytes),
                            bit_offset_in_container: 0,
                            bit_width,
                            is_signed,
                            is_bool,
                            packed_byte_span: 0,
                        });
                        member_order.push(HirAggMemberRef::Bitfield(bidx));
                    }
                }
            }
        }

        let member_align = max_align;
        let max_align = max_align.max(union_min_align);
        va_arg_irregular |= max_align > 8;
        let total_size = align_up(max_size, max_align);
        let layout = StructLayout {
            field_offsets: vec![0; fields.len()],
            raw_size: max_size,
            total_size,
            align: max_align,
        };

        if let Some(&sid) = self.union_by_name.get(&name) {
            if irregular {
                self.abi_irregular_structs.insert(sid);
            }
            if va_arg_irregular {
                self.va_arg_irregular_structs.insert(sid);
            }
            if saw_unaligned_member {
                self.unaligned_packed_structs.insert(sid);
            }
            if saw_packed_bitfield {
                self.packed_bitfield_structs.insert(sid);
            }
            self.structs[sid.0 as usize] = HirStructDef {
                name,
                fields,
                layout,
                member_align,
                is_union: true,
                is_complete: true,
                bitfields,
                unnamed_bf_byte_offs,
                member_order,
            };
            return self.type_id_for_struct(sid);
        }

        let sid = StructId(self.structs.len() as u32);
        if irregular {
            self.abi_irregular_structs.insert(sid);
        }
        if va_arg_irregular {
            self.va_arg_irregular_structs.insert(sid);
        }
        if saw_unaligned_member {
            self.unaligned_packed_structs.insert(sid);
        }
        if saw_packed_bitfield {
            self.packed_bitfield_structs.insert(sid);
        }
        self.structs.push(HirStructDef {
            name: name.clone(),
            fields,
            layout,
            member_align,
            is_union: true,
            is_complete: true,
            bitfields,
            unnamed_bf_byte_offs,
            member_order,
        });
        self.union_by_name.insert(name, sid);
        let tid = TypeId(self.types.len() as u32);
        self.types.push(HirType::Struct(sid));
        self.struct_type_ids.insert(sid, tid);
        tid
    }

    pub fn struct_has_unaligned_regular_field(&self, sid: StructId) -> bool {
        self.unaligned_packed_structs.contains(&sid)
            || self.structs[sid.0 as usize]
                .fields
                .iter()
                .any(|&(_, ftid)| self.type_has_unaligned_regular_field(ftid))
    }

    pub fn type_has_unaligned_regular_field(&self, tid: TypeId) -> bool {
        match *self.get(tid) {
            HirType::Struct(sid) => self.struct_has_unaligned_regular_field(sid),
            HirType::Array { elem, len } => len > 0 && self.type_has_unaligned_regular_field(elem),
            _ => false,
        }
    }

    pub fn struct_has_packed_bitfield(&self, sid: StructId) -> bool {
        self.packed_bitfield_structs.contains(&sid)
            || self.structs[sid.0 as usize]
                .fields
                .iter()
                .any(|&(_, ftid)| self.type_has_packed_bitfield(ftid))
    }

    pub fn type_has_packed_bitfield(&self, tid: TypeId) -> bool {
        match *self.get(tid) {
            HirType::Struct(sid) => self.struct_has_packed_bitfield(sid),
            HirType::Array { elem, len } => len > 0 && self.type_has_packed_bitfield(elem),
            _ => false,
        }
    }

    /// AAPCS64 homogeneous short-vector aggregate: (member bytes, member count).
    /// A short vector's base type is determined by its size, not its lane kind.
    /// Flatten arrays algebraically (including nested arrays) so a rejected large
    /// array never allocates one entry per lane. Keep the type IDs until the leaf:
    /// internal long-double types have the same storage as a 2xU64 vector.
    pub(crate) fn struct_hva(&self, sid: StructId) -> Option<(u32, u32)> {
        let s = &self.structs[sid.0 as usize];
        // Raising the record's alignment does not widen its leaves. A D
        // pair aligned to 16 still fits two D registers; a lone D in the
        // same layout has tail padding and fails the final size check.
        let bytes = s.member_align;
        if !matches!(bytes, 8 | 16)
            || s.layout.align < bytes
            || s.layout.align > s.layout.total_size
            // The SysV outgoing stack area has only 16-byte alignment.
            || (!self.is_aapcs64() && s.layout.align > 16)
            || !(bytes..=4 * bytes).contains(&s.layout.total_size)
            || !s.bitfields.is_empty()
            || !s.unnamed_bf_byte_offs.is_empty()
        {
            return None;
        }
        let mut count = 0u32;
        for (i, &(_, mut ty)) in s.fields.iter().enumerate() {
            let mut n = 1u32;
            while let HirType::Array { elem, len } = *self.get(ty) {
                n = n.checked_mul(len)?;
                ty = elem;
            }
            let (width, members) = match *self.get(ty) {
                HirType::Vector { .. } if !self.is_long_double(ty) => (self.size_of(ty), 1),
                HirType::Struct(inner) => self.struct_hva(inner)?,
                _ => return None,
            };
            n = n.checked_mul(members)?;
            if width != bytes || !(1..=4).contains(&n) {
                return None;
            }
            if s.is_union {
                count = count.max(n);
            } else {
                if s.layout.field_offsets[i] != count * bytes {
                    return None;
                }
                count += n;
            }
            if count > 4 {
                return None;
            }
        }
        (s.layout.total_size == count * bytes).then_some((bytes, count))
    }

    /// One Q register on AAPCS64 and one (SSE, SSEUP) pair on SysV AMD64.
    pub fn struct_is_v128_abi_wrapper(&self, sid: StructId) -> bool {
        self.struct_hva(sid) == Some((16, 1))
    }

    /// Classify a `1..=16`-byte trivially-copyable struct for direct register return across
    /// AAPCS64 (`x0`+`x1` or HFA `s0..s3` / `d0..d1`), SysV AMD64 (`%rax`+`%rdx` / `%xmm0`+`%xmm1`),
    /// and PTX (`.param .align A .b8 retval[SZ]`).
    pub fn classify_small_struct_ret(&self, sid: StructId) -> Option<SmallStructRetDesc> {
        let sdef = &self.structs[sid.0 as usize];
        let size = sdef.layout.total_size;
        if size == 0 || size > 16 {
            return None;
        }
        // System V AMD64 ABI §3.2.3 rule 2: if an aggregate contains any unaligned non-bitfield
        // member (`x86_64`), it has class `MEMORY` (passed on the stack
        // and returned via hidden `sret` pointer in `%rdi` -> `%rax`).
        if !self.is_aapcs64() && self.struct_has_unaligned_regular_field(sid) {
            return None;
        }
        // D vectors occupy one SSE eightbyte each, and have exactly the
        // register/stack behavior of doubles on both host ABIs.
        if let Some((8, n)) = self.struct_hva(sid) {
            return Some(SmallStructRetDesc {
                byte_size: size as u8,
                align_log2: sdef.layout.align.trailing_zeros() as u8,
                aapcs: AapcsSmallRet::HfaF64(n as u8),
                sysv_eb0_sse: true,
                sysv_eb1_sse: n == 2,
            });
        }
        let align = sdef.layout.align.max(1);
        let aapcs = self
            .classify_aapcs64_hfa_struct(sid)
            .map(|(fp, cnt)| {
                if fp == HirType::F32 {
                    AapcsSmallRet::HfaF32(cnt as u8)
                } else {
                    AapcsSmallRet::HfaF64(cnt as u8)
                }
            })
            .unwrap_or(AapcsSmallRet::Gprs(if size <= 8 { 1 } else { 2 }));

        let mut leaves = Vec::new();
        self.collect_struct_leaves(sid, 0, &mut leaves);

        let is_aligned_fp = |off: u32, ty: &HirType| -> bool {
            (*ty == HirType::F32 && off % 4 == 0)
                || (*ty == HirType::F64 && off % 8 == 0)
                || (matches!(ty, HirType::Vector { .. }) && off == 0)
        };
        let mut saw_eb0 = false;
        let mut eb0_all_fp = true;
        let mut saw_eb1 = false;
        let mut saw_nonvec_eb1 = false;
        let mut eb1_all_fp = true;
        for &(off, ref ty) in &leaves {
            if off < 8 {
                saw_eb0 = true;
                if !is_aligned_fp(off, ty) {
                    eb0_all_fp = false;
                }
                if matches!(ty, HirType::Vector { .. }) {
                    saw_eb1 = true;
                }
            } else {
                saw_eb1 = true;
                saw_nonvec_eb1 = true;
                if !is_aligned_fp(off, ty) {
                    eb1_all_fp = false;
                }
            }
        }
        // System V AMD64 §3.2.3: a 128-bit `Vector` contributes `(SSE, SSEUP)`; when merged with
        // aligned `F32`/`F64` leaves in eightbyte 1 (e.g. `union { __m128 v; float f[4]; }` or
        // `union { __m128i v; double d[2]; }`), `SSEUP + SSE = SSE` (`(%xmm0, %xmm1)`).
        if saw_eb1 && !saw_nonvec_eb1 {
            eb1_all_fp = false;
        }
        let sysv_eb0_sse = saw_eb0 && eb0_all_fp;
        let sysv_eb1_sse = size > 8 && saw_eb1 && eb1_all_fp;
        // System V AMD64 ABI §3.2.3: if an over-aligned 16-byte struct has fields only in the
        // first eightbyte (`[0..8)`) and purely alignment tail-padding in `[8..16)`, the second
        // eightbyte retains `NO_CLASS`, so only ONE register (`%rax` / `%rdi`) is allocated!
        let eff_size = if !self.is_aapcs64() && size > 8 && saw_eb0 && !saw_eb1 {
            8
        } else {
            size
        };

        Some(SmallStructRetDesc {
            byte_size: eff_size as u8,
            align_log2: align.next_power_of_two().trailing_zeros().min(4) as u8,
            aapcs,
            sysv_eb0_sse,
            sysv_eb1_sse,
        })
    }

    /// AAPCS64 §5.9.5 Homogeneous Floating-Point Aggregate (HFA) check on `sid`, returning
    /// `(base_fp_ty, member_count)` (`1..=4` `F32`s or `1..=2` `F64`s within 16 bytes, supporting
    /// nested structs, arrays, and homogeneous floating-point unions while rejecting empty structs
    /// and padded aggregates).
    fn classify_aapcs64_hfa_struct(&self, sid: StructId) -> Option<(HirType, u32)> {
        let sdef = &self.structs[sid.0 as usize];
        if !sdef.bitfields.is_empty()
            || !sdef.unnamed_bf_byte_offs.is_empty()
            || sdef.fields.is_empty()
            || sdef.fields.iter().any(|(nm, _)| nm == "__empty_pad")
        {
            return None;
        }
        let mut common_fp: Option<HirType> = None;
        let mut agg_cnt = 0u32;
        for &(_, ftid) in &sdef.fields {
            let (fp, cnt) = self.classify_aapcs64_hfa_type(ftid)?;
            if let Some(ref prev) = common_fp {
                if *prev != fp {
                    return None;
                }
            } else {
                common_fp = Some(fp);
            }
            if sdef.is_union {
                agg_cnt = agg_cnt.max(cnt);
            } else {
                agg_cnt = agg_cnt.checked_add(cnt)?;
            }
        }
        let fp = common_fp?;
        let elem_bytes = if fp == HirType::F32 { 4 } else { 8 };
        if agg_cnt == 0 || agg_cnt > 4 || sdef.layout.total_size != agg_cnt * elem_bytes {
            return None;
        }
        Some((fp, agg_cnt))
    }

    fn classify_aapcs64_hfa_type(&self, tid: TypeId) -> Option<(HirType, u32)> {
        match *self.get(tid) {
            HirType::F32 => Some((HirType::F32, 1)),
            HirType::F64 => Some((HirType::F64, 1)),
            HirType::Struct(sub_sid) => self.classify_aapcs64_hfa_struct(sub_sid),
            HirType::Array { elem, len } => {
                if len == 0 {
                    return None;
                }
                let (fp, cnt) = self.classify_aapcs64_hfa_type(elem)?;
                let total = cnt.checked_mul(len)?;
                (total <= 4).then_some((fp, total))
            }
            _ => None,
        }
    }

    fn collect_struct_leaves(&self, sid: StructId, base_off: u32, out: &mut Vec<(u32, HirType)>) {
        let sdef = &self.structs[sid.0 as usize];
        for (i, &(ref fname, ftid)) in sdef.fields.iter().enumerate() {
            // Synthetic 1-byte placeholder on empty C++ structs contributes `NO_CLASS` (no leaves)
            // per System V AMD64 ABI §3.2.3!
            if fname == "__empty_pad" {
                continue;
            }
            let foff = base_off + sdef.layout.field_offsets[i];
            self.collect_type_leaves(ftid, foff, out);
        }
        for bf in &sdef.bitfields {
            out.push((base_off + bf.container_byte_off, HirType::U32));
        }
        for &uoff in &sdef.unnamed_bf_byte_offs {
            out.push((base_off + uoff, HirType::U32));
        }
    }

    fn collect_type_leaves(&self, tid: TypeId, base_off: u32, out: &mut Vec<(u32, HirType)>) {
        match *self.get(tid) {
            HirType::Struct(sub_sid) => self.collect_struct_leaves(sub_sid, base_off, out),
            HirType::Array { elem, len } => {
                let stride = self.size_of(elem);
                for k in 0..len {
                    self.collect_type_leaves(elem, base_off + k * stride, out);
                }
            }
            ref scalar => out.push((base_off, scalar.clone())),
        }
    }

    pub fn size_of(&self, id: TypeId) -> u32 {
        match self.get(id) {
            HirType::Void => 0,
            HirType::Bool | HirType::I8 | HirType::U8 => 1,
            HirType::I16 | HirType::U16 => 2,
            HirType::I32 | HirType::U32 | HirType::F32 => 4,
            HirType::I64 | HirType::U64 | HirType::F64 | HirType::Ptr(_) | HirType::FnPtr(_) => 8,
            HirType::Struct(sid) => self.structs[sid.0 as usize].layout.total_size,
            HirType::Array { elem, len } => self.size_of(*elem) * (*len),
            HirType::Vector { elem, lanes } => self.size_of(*elem) * (*lanes as u32),
        }
    }

    pub fn align_of(&self, id: TypeId) -> u32 {
        match self.get(id) {
            HirType::Void | HirType::Bool | HirType::I8 | HirType::U8 => 1,
            HirType::I16 | HirType::U16 => 2,
            HirType::I32 | HirType::U32 | HirType::F32 => 4,
            HirType::I64 | HirType::U64 | HirType::F64 | HirType::Ptr(_) | HirType::FnPtr(_) => 8,
            HirType::Struct(sid) => self.structs[sid.0 as usize].layout.align,
            HirType::Array { elem, .. } => self.align_of(*elem),
            HirType::Vector { .. } => self.size_of(id),
        }
    }

    /// A block `extern` may refer back to an object hidden by an automatic
    /// variable or block static. Never inherit a bound from a shadowing array.
    pub(crate) fn linked_tls_layout(&self, name: &str) -> Option<TlsLayout> {
        self.tls_layouts
            .get(name)
            .copied()
            .filter(|layout| layout.has_linkage)
            .or_else(|| {
                self.tls_shadows.iter().rev().find_map(|(id, _, old)| {
                    old.filter(|layout| layout.has_linkage && id == name)
                })
            })
    }

    /// Keep object alignment separate from type alignment. Bind before
    /// evaluating an initializer, where the declared name is already visible.
    pub(crate) fn bind_tls_layout(&mut self, name: &str, layout: Option<TlsLayout>, local: bool) {
        if layout.is_none() && self.tls_layouts.is_empty() {
            return;
        }
        let prev = match layout {
            Some(info) => self.tls_layouts.insert(name.to_owned(), info),
            None => self.tls_layouts.remove(name),
        };
        if local && (layout.is_some() || prev.is_some()) {
            self.tls_shadows.push((name.to_owned(), self.value_sym_types.get(name).copied(), prev));
        }
    }

    fn restore_tls_layouts(&mut self, mark: usize) {
        for (name, ty, layout) in self.tls_shadows.drain(mark..).rev() {
            if let Some(info) = layout {
                self.tls_layouts.insert(name.clone(), info);
            } else {
                self.tls_layouts.remove(&name);
            }
            if let Some(ty) = ty {
                self.value_sym_types.insert(name, ty);
            } else {
                self.value_sym_types.remove(&name);
            }
        }
    }

    /// Both constant folding and function lowering use the declaration's
    /// alignment for GNU `__alignof__(object)`, not the alignment of its type.
    pub(crate) fn expr_layout(
        &self,
        expr: &ExprNodeKind,
        ty: TypeId,
        align: bool,
    ) -> Result<u32, String> {
        // GNU C gives a function designator size one. Do not confuse it with
        // the function pointer produced by decay in a value context.
        if !align
            && let ExprNodeKind::Ident(name) = expr
            && !self.value_sym_types.contains_key(name)
            && self.func_ret_types.contains_key(name)
        {
            return Ok(1);
        }
        if let ExprNodeKind::Ident(name) = expr
            && let Some(info) = self.tls_layouts.get(name)
        {
            if align {
                return Ok(info.align);
            }
            if info.incomplete {
                return Err(format!("incomplete thread-local array `{name}`"));
            }
        }
        Ok(if align {
            self.align_of(ty)
        } else if ty == Self::VOID {
            1
        } else {
            self.size_of(ty)
        })
    }

    fn is_integer(&self, id: TypeId) -> bool {
        matches!(
            self.get(id),
            HirType::Bool
                | HirType::I8
                | HirType::U8
                | HirType::I16
                | HirType::U16
                | HirType::I32
                | HirType::U32
                | HirType::I64
                | HirType::U64
        )
    }

    pub fn is_float(&self, id: TypeId) -> bool {
        matches!(self.get(id), HirType::F32 | HirType::F64)
    }

    pub fn is_unsigned(&self, id: TypeId) -> bool {
        matches!(
            self.get(id),
            HirType::Bool
                | HirType::U8
                | HirType::U16
                | HirType::U32
                | HirType::U64
                | HirType::Ptr(_)
                | HirType::FnPtr(_)
        )
    }

    pub fn mangle_name(&self, id: TypeId) -> String {
        match self.get(id) {
            HirType::Void => "void".to_string(),
            HirType::Bool => "bool".to_string(),
            HirType::I8 => "i8".to_string(),
            HirType::U8 => "u8".to_string(),
            HirType::I16 => "i16".to_string(),
            HirType::U16 => "u16".to_string(),
            HirType::I32 => "i32".to_string(),
            HirType::U32 => "u32".to_string(),
            HirType::I64 => "i64".to_string(),
            HirType::U64 => "u64".to_string(),
            HirType::F32 => "f32".to_string(),
            HirType::F64 => "f64".to_string(),
            HirType::Ptr(inner) => format!("p_{}", self.mangle_name(*inner)),
            HirType::Struct(sid) => {
                let s = &self.structs[sid.0 as usize];
                if s.is_union {
                    format!("u_{}", s.name)
                } else {
                    format!("s_{}", s.name)
                }
            }
            HirType::Array { elem, len } => format!("a{}_{}", len, self.mangle_name(*elem)),
            HirType::FnPtr(sig_id) => format!("fn_{sig_id}"),
            HirType::Vector { elem, lanes } => format!("v{}_{}", lanes, self.mangle_name(*elem)),
        }
    }

    pub fn known_type_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .structs
            .iter()
            .filter_map(|s| {
                if s.name.contains(' ') {
                    return None;
                } // internal complex storage
                // Exclude bare C `struct`/`union` tags that are NOT `typedef`s when a file-scope
                // function, global variable, or enumerator shares the exact same identifier
                // (e.g. POSIX `struct stat` + `int stat(...)`, `struct sigaction` + `int sigaction(...)`).
                let is_td = self.typedefs.contains_key(&s.name) || s.name == "dim3";
                if !is_td
                    && (self.value_sym_types.contains_key(&s.name)
                        || self.func_ret_types.contains_key(&s.name)
                        || self.enum_consts.contains_key(&s.name))
                {
                    None
                } else {
                    Some(s.name.clone())
                }
            })
            .chain(self.typedefs.keys().cloned())
            .chain(self.enum_tags.iter().filter_map(|e| {
                if !self.typedefs.contains_key(e)
                    && (self.value_sym_types.contains_key(e)
                        || self.func_ret_types.contains_key(e)
                        || self.enum_consts.contains_key(e))
                {
                    None
                } else {
                    Some(e.clone())
                }
            }))
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    pub fn known_struct_names(&self) -> Vec<String> {
        self.known_type_names()
    }

    pub fn resolve_parsed_type(
        &mut self,
        spec: &ParsedTypeSpec,
        type_subst: &FxHashMap<String, TypeId>,
    ) -> Result<TypeId, String> {
        match spec {
            ParsedTypeSpec::Named(n) => {
                if let Some(&tid) = type_subst.get(n) {
                    return Ok(tid);
                }
                if let Some(reason) = self.poisoned_typedefs.get(n) {
                    return Err(format!("cannot use `{n}`: {reason}"));
                }
                if let Some(&tid) = self.typedefs.get(n) {
                    return Ok(tid);
                }
                if n == "__gpucc_aarch64_va_list" {
                    return Ok(self.va_list_aarch64_ty);
                }
                if n == "__gpucc_x86_64_va_list" {
                    return Ok(self.va_list_x86_64_ty);
                }
                match n.as_str() {
                    "float _Complex" => return Ok(self.complex[0]),
                    "double _Complex" => return Ok(self.complex[1]),
                    "long double _Complex" => {
                        return Ok(self.complex_of(self.long_double_ty()).unwrap());
                    }
                    _ => {}
                }
                if n == "long double" {
                    return Ok(self.long_double_ty());
                }
                if n == "__gpucc_aarch64_long_double" {
                    return self
                        .is_aapcs64()
                        .then_some(self.long_double_binary128_ty)
                        .ok_or_else(|| {
                            "AArch64 long double is not available on this target".to_string()
                        });
                }
                if n == "__gpucc_x86_64_long_double" {
                    return Ok(self.long_double_x87_ty);
                }
                if n == "__builtin_va_list" {
                    return Ok(if self.is_aapcs64() {
                        self.va_list_aarch64_ty
                    } else {
                        self.va_list_x86_64_ty
                    });
                }
                if n == "char" {
                    return Ok(self.plain_char());
                }
                if let Some(tid) = resolve_builtin_c99_type(n) {
                    return Ok(tid);
                }
                if let Some(ename) = n.strip_prefix("enum ") {
                    if !ename.is_empty() {
                        self.register_enum_tag(ename.to_string());
                        return Ok(self.enum_underlying.get(ename).copied().unwrap_or(Self::U32));
                    }
                    return Ok(Self::U32);
                }
                if let Some(uname) = n.strip_prefix("union ") {
                    if let Some(&sid) = self.union_by_name.get(uname) {
                        return Ok(self.type_id_for_struct(sid));
                    }
                    // C99 §6.7.2.3: forward reference `union Tag` declares an incomplete union!
                    return Ok(self.ensure_incomplete_union(uname.to_string()));
                }
                if let Some(sname) = n.strip_prefix("struct ") {
                    if let Some(&sid) = self.struct_by_name.get(sname) {
                        return Ok(self.type_id_for_struct(sid));
                    }
                    // C99 §6.7.2.3: forward reference `struct Tag` (e.g. `typedef struct Tag Alias;`
                    // or `int f(struct Tag *p);`) declares an incomplete struct completed in place later!
                    return Ok(self.ensure_incomplete_struct(sname.to_string()));
                }
                if let Some(&sid) = self
                    .struct_by_name
                    .get(n.as_str())
                    .or_else(|| self.union_by_name.get(n.as_str()))
                {
                    return Ok(self.type_id_for_struct(sid));
                }
                if self.enum_tags.contains(n.as_str()) {
                    return Ok(self
                        .enum_underlying
                        .get(n.as_str())
                        .copied()
                        .unwrap_or(Self::U32));
                }
                Err(format!("unknown type `{n}`"))
            }
            ParsedTypeSpec::Ptr(inner) => {
                let inner_id = self.resolve_parsed_type(inner, type_subst)?;
                Ok(self.intern_ptr(inner_id))
            }
            ParsedTypeSpec::Array(inner, len) => {
                let inner_id = self.resolve_parsed_type(inner, type_subst)?;
                Ok(self.intern_array(inner_id, *len))
            }
            ParsedTypeSpec::ArrayExpr { elem, bound_src } => {
                let elem_id = self.resolve_parsed_type(elem, type_subst)?;
                let mut eval_tbl = self.clone();
                for (k, &v) in type_subst {
                    eval_tbl.typedefs.insert(k.clone(), v);
                }
                let seq = SequentialBackend;
                let mut btoks = lex_source(bound_src, &seq);
                crate::c99_ext::prepare_type_queries(bound_src, &mut btoks);
                let bdyck = analyze_delimiters(&btoks, &seq).map_err(|e| {
                    format!("delimiter error in array bound `[{bound_src}]`: {e:?}")
                })?;
                crate::lexer::demote_non_template_cxx_keywords(&mut btoks, &bdyck);
                let len_val = eval_const_int_tokens(
                    bound_src,
                    &btoks,
                    &bdyck,
                    0,
                    btoks.len(),
                    &eval_tbl,
                )?;
                if len_val < 0 {
                    return Err(format!("size of array is negative ({len_val})"));
                }
                if len_val > i64::from(i32::MAX) {
                    return Err(format!("size of array is too large ({len_val})"));
                }
                let elem_sz = u64::from(self.size_of(elem_id).max(1));
                if elem_sz.saturating_mul(len_val as u64) > u64::from(i32::MAX as u32) {
                    return Err(format!("size of array is too large ({len_val})"));
                }
                Ok(self.intern_array(elem_id, len_val as u32))
            }
            ParsedTypeSpec::TypeofExpr(expr_src) => {
                let mut eval_tbl = self.clone();
                for (k, &v) in type_subst {
                    eval_tbl.typedefs.insert(k.clone(), v);
                }
                let tid = infer_typeof_expr_src(expr_src, &mut eval_tbl)?;
                import_type_from_table(self, &eval_tbl, tid)
            }
            ParsedTypeSpec::VectorBytes(inner, vec_bytes) => {
                let inner_id = self.resolve_parsed_type(inner, type_subst)?;
                crate::simd::apply_vector_size_to_type(inner_id, *vec_bytes, self)
            }
            ParsedTypeSpec::FnPtr {
                ret,
                params,
                variadic,
            } => {
                let ret_ty = self.resolve_parsed_type(ret, type_subst)?;
                let mut param_tys = Vec::with_capacity(params.len());
                for p in params {
                    let mut pty = self.resolve_parsed_type(p, type_subst)?;
                    // C99 §6.7.5.3p7: array parameters (including typedef'd array types such as
                    // SysV AMD64 `va_list` = `__va_list_tag[1]` or `jmp_buf`) decay to pointers!
                    if let HirType::Array { elem, .. } = *self.get(pty) {
                        pty = self.intern_ptr(elem);
                    }
                    param_tys.push(pty);
                }
                Ok(self.intern_fn_ptr(HirFnSig {
                    ret: ret_ty,
                    params: param_tys,
                    variadic: *variadic,
                }))
            }
        }
    }
}

/// GPU thread/grid coordinate intrinsics (`threadIdx.{x,y,z}`, `blockIdx.{x,y,z}`, `blockDim.{x,y,z}`, `gridDim.{x,y,z}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuBuiltin {
    ThreadIdxX = 0,
    ThreadIdxY = 1,
    ThreadIdxZ = 2,
    BlockIdxX = 3,
    BlockIdxY = 4,
    BlockIdxZ = 5,
    BlockDimX = 6,
    BlockDimY = 7,
    BlockDimZ = 8,
    GridDimX = 9,
    GridDimY = 10,
    GridDimZ = 11,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HirUnaryOp {
    Neg,
    LogNot,
    BitNot,
    Deref,
    AddrOf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HirBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    LogAnd,
    LogOr,
}

/// Flat columnar operation node in `HirFunc::ops` (zero `Box` pointers).
#[derive(Clone, Debug)]
pub enum HirOpKind {
    ConstInt(i64),
    ConstFloat(f32),
    ConstDouble(f64),
    /// An x87 literal. Fold when converted to a narrower scalar, otherwise
    /// materialize all 80 bits for a long complex calculation.
    X87LongDoubleLit {
        negative: bool,
        value: crate::expr_ansv::X87Const,
    },
    /// `__builtin_complex` and imaginary literals. Both operands are of the
    /// corresponding real type. Materialization must not perform arithmetic.
    ComplexPair {
        re: HirOpId,
        im: HirOpId,
    },
    StringAddr(u32), // index into `HirModule::rodata_strings`
    GlobalVar(String),
    FuncAddr(String),
    Var(HirSymId),
    /// Reference to a top-level CUDA `__constant__` variable (`HirModule::constant_vars[idx]`).
    ConstantVar {
        idx: u32,
        is_array: bool,
    },
    GpuBuiltin(GpuBuiltin),
    /// Host frame record of the current function, or the saved return PC in it.
    FrameAddress,
    ReturnAddress,
    BitIntrinsic {
        kind: BitIntrinsicKind,
        arg: HirOpId,
    },
    AtomicLoad {
        ptr: HirOpId,
    },
    AtomicStore {
        ptr: HirOpId,
        val: HirOpId,
    },
    AtomicFetchAdd {
        ptr: HirOpId,
        val: HirOpId,
    },
    AtomicRmw {
        rmw_op: u16,
        ptr: HirOpId,
        val: HirOpId,
    },
    /// `old = atomic_exchange(ptr, val)` (`__sync_lock_test_and_set`, `__atomic_exchange_n`).
    AtomicXchg {
        ptr: HirOpId,
        val: HirOpId,
    },
    /// `old = atomic_cas(ptr, expected, desired)` (`__sync_val_compare_and_swap`, `__atomic_compare_exchange_n`).
    AtomicCas {
        ptr: HirOpId,
        expected: HirOpId,
        desired: HirOpId,
    },
    Fence,
    Unary {
        op: HirUnaryOp,
        arg: HirOpId,
    },
    Cast {
        arg: HirOpId,
        target_ty: TypeId,
    },
    Binary {
        op: HirBinOp,
        lhs: HirOpId,
        rhs: HirOpId,
    },
    Ternary {
        cond: HirOpId,
        then_op: HirOpId,
        else_op: HirOpId,
    },
    Assign {
        target: HirLValue,
        value: HirOpId,
    },
    CompoundAssign {
        op: HirBinOp,
        target: HirLValue,
        rhs: HirOpId,
        /// `Some(elem_byte_size)` when `target` is a pointer (`p += k`, `p -= k`).
        ptr_stride: Option<u32>,
    },
    IncDec {
        target: HirLValue,
        is_inc: bool,
        is_post: bool,
        /// `Some(elem_byte_size)` when `target` is a pointer (`p++`, `++p`, `p--`, `--p`).
        ptr_stride: Option<u32>,
    },
    Index {
        base: HirOpId,
        index: HirOpId,
    },
    Field {
        base: HirOpId,
        struct_id: StructId,
        field_idx: u16,
        is_arrow: bool,
    },
    Call {
        callee: String,
        args_start: u32,
        args_len: u16,
    },
    CallIndirect {
        callee: HirOpId,
        args_start: u32,
        args_len: u16,
    },
    /// Parenthesized C comma operator `(lhs, rhs)`: evaluates `lhs` then yields `rhs`.
    Comma {
        lhs: HirOpId,
        rhs: HirOpId,
    },
    /// Call to a function that returns a class/struct in memory (`HirFunc::has_sret`): the first
    /// staged argument is the caller-allocated result buffer and travels in the ABI's
    /// indirect-result location (AAPCS64 `x8`, SysV AMD64 `%rdi`), not in the first argument
    /// register. The op's value is the callee-returned buffer pointer (`%rax` on SysV; not
    /// guaranteed by AAPCS64, so callers must not rely on it).
    CallSret {
        callee: String,
        args_start: u32,
        args_len: u16,
    },
    /// 64/128-bit SIMD vector operation (NEON / SSE2 / SSE4.1 / GNU vector extensions).
    Simd(crate::simd::HirSimdOp),
    /// Indirect (e.g. vtable) call returning a class/struct in memory via hidden `sret`
    /// (`x8` on AAPCS64, `%rdi`+`%rax` on SysV AMD64).
    CallIndirectSret {
        callee: HirOpId,
        args_start: u32,
        args_len: u16,
    },
}

#[derive(Clone, Debug)]
pub struct HirOp {
    pub kind: HirOpKind,
    pub ty: TypeId,
}

#[derive(Clone, Debug)]
pub enum HirLValue {
    Var(HirSymId),
    GlobalVar(String),
    Deref(HirOpId),
    Index {
        base: HirOpId,
        index: HirOpId,
    },
    Field {
        base: HirOpId,
        struct_id: StructId,
        field_idx: u16,
        is_arrow: bool,
    },
}

/// Flat columnar statement node in `HirFunc::stmts` (child statement blocks are index slices
/// `(start, len)` into `HirFunc::block_items`, never nested `Vec` trees!).
#[derive(Clone, Debug)]
pub enum HirStmt {
    VarDecl {
        sym: HirSymId,
        init: Option<HirOpId>,
    },
    ZeroBytes {
        sym: HirSymId,
        offset: u32,
        len: u32,
    },
    Assign {
        target: HirLValue,
        value: HirOpId,
    },
    Expr(HirOpId),
    If {
        cond: HirOpId,
        then_slice: (u32, u32),
        else_slice: (u32, u32),
    },
    While {
        cond: HirOpId,
        body_slice: (u32, u32),
    },
    For {
        cond: HirOpId,
        body_slice: (u32, u32),
        step_slice: (u32, u32),
    },
    DoWhile {
        body_slice: (u32, u32),
        cond: HirOpId,
    },
    Switch {
        cond: HirOpId,
        body_slice: (u32, u32),
        cases: Vec<(i64, u32)>,
        default_offset: Option<u32>,
    },
    Break,
    Continue,
    Return(Option<HirOpId>),
    /// C99 §6.8.1 labeled statement `name:` (function-scope label id); the labeled statement itself
    /// is the next item of the enclosing statement list.
    Label(u32),
    /// C99 §6.8.6.1 `goto name;` (function-scope label id).
    Goto(u32),
    /// Inline PTX `asm` / `asm volatile(...)` statement (`HirFunc::inline_asms[idx]`).
    InlineAsm(u32),
    /// C++ exception region (host functions only; other execution spaces lower `body_slice`
    /// alone). A call in `body_slice` that unwinds enters the region's landing pad, which stores
    /// the exception object pointer in `exc_sym` and the selector in `sel_sym` (both
    /// address-taken 8-byte locals shared by every region of the function) and then runs
    /// `pad_slice`. Calls inside `pad_slice` belong to the enclosing region. `pad_slice` either
    /// ends in [`HirStmt::EhResume`] or falls through to the statement after the region.
    EhTry {
        body_slice: (u32, u32),
        pad_slice: (u32, u32),
        exc_sym: HirSymId,
        sel_sym: HirSymId,
        /// `catch` clauses in source order: the `std::type_info` symbol (`None` = `catch (...)`)
        /// and the selector value the personality reports for it. A type has the same selector
        /// value in every region of a function.
        catches: Vec<(Option<String>, u32)>,
        /// The pad must also run when no clause matches (destructors, `__cxa_end_catch`).
        is_cleanup: bool,
    },
    /// Leave a landing pad with the exception still in flight: continue in the enclosing
    /// region's pad, or call `_Unwind_Resume(exc_sym)` when there is none.
    EhResume {
        exc_sym: HirSymId,
    },
}

/// Storage class of a function-local symbol. Plain locals (scalars, structs and C99 fixed-size
/// arrays, whose type is `HirType::Array`) are `Auto`; CUDA `__shared__` variables live in the
/// kernel's `.shared` address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HirVarStorage {
    Auto,
    AutoAligned {
        align: u32,
    },
    /// `__shared__ T v;` / `__shared__ T v[N];` (the symbol's type is `T` / `T[N]`).
    SharedStatic {
        byte_size: u32,
        align: u32,
    },
    /// `extern __shared__ T v[];`: launch-time-sized dynamic shared memory (the symbol's type is
    /// `T*`, and its value is the address of the block itself).
    SharedExternDynamic {
        align: u32,
    },
}

#[derive(Clone, Debug)]
pub struct HirInlineAsm {
    pub template: String,
    pub is_volatile: bool,
    pub outputs: Vec<(String, HirLValue, TypeId)>,
    pub inputs: Vec<(String, HirOpId)>,
    pub clobbers: Vec<String>,
}

fn skip_c_string_encoding_prefix(bytes: &[u8], i: usize) -> usize {
    let rem = &bytes[i..];
    if rem.starts_with(b"u8\"") || rem.starts_with(b"u8R\"(") {
        i + 2
    } else if matches!(rem.first(), Some(b'L' | b'u' | b'U'))
        && (rem.get(1) == Some(&b'"') || rem.get(1..4) == Some(b"R\"("))
    {
        i + 1
    } else {
        i
    }
}

/// Decode asm templates while the original token boundaries are available, before HIR
/// construction. This avoids re-lexing and matching already-decoded templates by function name.
/// Unescape one or more C Phase-5/6 concatenated string literal segments (`"seg1" /*...*/ "seg2"`
/// or `R"delim(...)delim"`) in a single state-machine pass: `\"` inside a literal unescapes to `"`,
/// while an unescaped `"` closes the current literal and scans whitespace/comments to the next `"`.
pub(crate) fn repair_hir_c_inline_asm_templates(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut buf: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;

    while i < bytes.len() {
        i = skip_c_string_encoding_prefix(bytes, i);
        if i >= bytes.len() {
            break;
        }
        // C++11 / GNU raw string literal `R"delim(...)delim"`
        if bytes[i] == b'R'
            && bytes.get(i + 1) == Some(&b'"')
            && let Some(rel_lp) = bytes[i + 2..].iter().position(|&b| b == b'(')
        {
            let delim = &bytes[i + 2..i + 2 + rel_lp];
            let body_start = i + 2 + rel_lp + 1;
            let mut end_pat = Vec::with_capacity(delim.len() + 2);
            end_pat.push(b')');
            end_pat.extend_from_slice(delim);
            end_pat.push(b'"');
            if let Some(rel_end) = bytes[body_start..]
                .windows(end_pat.len())
                .position(|w| w == end_pat.as_slice())
            {
                buf.extend_from_slice(&bytes[body_start..body_start + rel_end]);
                i = body_start + rel_end + end_pat.len();
                continue;
            }
        }
        if bytes[i] != b'"' {
            if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
            } else if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            } else {
                i += 1;
            }
            continue;
        }

        i += 1; // opening `"`
        while i < bytes.len() && bytes[i] != b'"' {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                if bytes[i + 1] == b'\n' {
                    i += 2;
                    continue;
                }
                if bytes[i + 1] == b'\r' && bytes.get(i + 2) == Some(&b'\n') {
                    i += 3;
                    continue;
                }
                i += 1;
                match bytes[i] {
                    b'n' => {
                        buf.push(b'\n');
                        i += 1;
                    }
                    b't' => {
                        buf.push(b'\t');
                        i += 1;
                    }
                    b'r' => {
                        buf.push(b'\r');
                        i += 1;
                    }
                    b'a' => {
                        buf.push(0x07);
                        i += 1;
                    }
                    b'b' => {
                        buf.push(0x08);
                        i += 1;
                    }
                    b'f' => {
                        buf.push(0x0c);
                        i += 1;
                    }
                    b'v' => {
                        buf.push(0x0b);
                        i += 1;
                    }
                    b'e' | b'E' => {
                        buf.push(0x1b);
                        i += 1;
                    }
                    b'\\' => {
                        buf.push(b'\\');
                        i += 1;
                    }
                    b'"' => {
                        buf.push(b'"');
                        i += 1;
                    }
                    b'\'' => {
                        buf.push(b'\'');
                        i += 1;
                    }
                    b'?' => {
                        buf.push(b'?');
                        i += 1;
                    }
                    b'0'..=b'7' => {
                        let mut val = (bytes[i] - b'0') as u32;
                        i += 1;
                        for _ in 0..2 {
                            if i < bytes.len() && (b'0'..=b'7').contains(&bytes[i]) {
                                val = (val << 3) | ((bytes[i] - b'0') as u32);
                                i += 1;
                            } else {
                                break;
                            }
                        }
                        buf.push((val & 0xff) as u8);
                    }
                    b'x' => {
                        i += 1;
                        let mut val = 0u32;
                        let mut saw = false;
                        while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                            let d = (bytes[i] as char).to_digit(16).unwrap_or(0);
                            val = (val << 4) | d;
                            saw = true;
                            i += 1;
                        }
                        if saw {
                            buf.push((val & 0xff) as u8);
                        } else {
                            buf.push(b'x');
                        }
                    }
                    b'u' | b'U' => {
                        let digits = if bytes[i] == b'U' { 8 } else { 4 };
                        if i + digits < bytes.len()
                            && bytes[i + 1..=i + digits].iter().all(|c| c.is_ascii_hexdigit())
                        {
                            let hex_s = std::str::from_utf8(&bytes[i + 1..=i + digits]).unwrap_or("0");
                            if let Ok(cp) = u32::from_str_radix(hex_s, 16)
                                && let Some(ch) = char::from_u32(cp)
                            {
                                let mut tmp = [0u8; 4];
                                buf.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                                i += 1 + digits;
                                continue;
                            }
                        }
                        buf.push(bytes[i]);
                        i += 1;
                    }
                    other => {
                        buf.push(other);
                        i += 1;
                    }
                }
            } else {
                buf.push(bytes[i]);
                i += 1;
            }
        }
        if i < bytes.len() && bytes[i] == b'"' {
            i += 1; // closing `"`
        }
    }

    match String::from_utf8(buf) {
        Ok(s) => s,
        Err(e) => e.into_bytes().into_iter().map(|b| b as char).collect(),
    }
}

/// Top-level CUDA `__constant__` variable declaration.
#[derive(Clone, Debug)]
pub struct HirConstantVar {
    pub name: String,
    pub elem_ty: TypeId,
    pub var_ty: TypeId,
    pub is_array: bool,
    pub byte_size: u32,
    pub align: u32,
    pub linkage: SymLinkage,
    pub is_extern: bool,
    pub init_bytes: Option<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct HirSymbol {
    pub name: String,
    pub ty: TypeId,
    pub scope: HirScopeId,
    pub is_param: bool,
    pub address_taken: bool,
    pub storage: HirVarStorage,
}

/// Concrete `HirFunc` (either directly parsed or monomorphized from a `template<typename T>`).
#[derive(Clone, Debug)]
pub struct HirFunc {
    pub name: String,
    pub exec_space: ExecSpace,
    pub linkage: SymLinkage,
    pub ret_ty: TypeId,
    pub params: Vec<HirSymId>,
    pub symbols: Vec<HirSymbol>,
    pub ops: Vec<HirOp>,
    pub call_args: Vec<HirOpId>,
    pub stmts: Vec<HirStmt>,
    pub block_items: Vec<HirStmtId>,
    pub body_slice: (u32, u32),
    pub inline_asms: Vec<HirInlineAsm>,
    /// Pass 4 Tarjan-Vishkin Euler-tour tree over the function's lexical scopes & declarations!
    pub scope_euler: EulerTree,
    /// `params[0]` is the hidden indirect-result (`sret`) buffer pointer: it arrives in AAPCS64
    /// `x8` / SysV `%rdi`, and the function returns that same pointer (SysV AMD64 `%rax`).
    pub has_sret: bool,
    /// Optional CUDA `__launch_bounds__(max_threads[, min_blocks])` on `__global__` kernels.
    pub launch_bounds: Option<(u32, Option<u32>)>,
}

#[derive(Clone, Debug)]
pub struct HirGlobalVar {
    pub name: String,
    pub ty: TypeId,
    pub linkage: SymLinkage,
    pub section: GlobalSectionKind,
    pub size: u32,
    pub align: u32,
    pub init_bytes: Vec<u8>,
    pub relocs: Vec<DataReloc>,
}

#[derive(Clone, Debug)]
pub struct HirExternFunc {
    pub name: String,
    pub exec_space: ExecSpace,
    pub ret_ty: TypeId,
    pub param_tys: Vec<TypeId>,
    pub variadic: bool,
}

/// Cross-TU template monomorphization statistics.
#[derive(Clone, Debug, Default)]
pub struct MonomorphStats {
    pub total_call_sites: usize,
    pub unique_instantiations: usize,
    pub instantiated_names: Vec<String>,
}

/// Complete multi-TU columnar `hir` module.
#[derive(Clone, Debug)]
pub struct HirModule {
    pub types: HirTypeTable,
    pub globals: Vec<HirGlobalVar>,
    pub extern_funcs: Vec<HirExternFunc>,
    pub funcs: Vec<HirFunc>,
    pub rodata_strings: Vec<String>,
    pub constant_vars: Vec<HirConstantVar>,
    pub has_cuda_launches: bool,
    pub monomorph_stats: MonomorphStats,
    /// Host functions must permit exceptions to unwind through every frame.
    pub unwind_tables: bool,
    pub symbol_aliases: Vec<SymbolAlias>,
    pub sym_visibilities: std::collections::HashMap<String, SymVisibility>,
    pub weak_externs: std::collections::HashSet<String>,
    pub ctors: Vec<InitFiniEntry>,
    pub dtors: Vec<InitFiniEntry>,
}

/// Blueprint for an uninstantiated `template<typename T, ...>` function definition.
#[derive(Clone, Debug)]
struct TemplateBlueprint {
    name: String,
    type_params: Vec<String>,
    exec_space: ExecSpace,
    is_static: bool,
    tu_idx: usize,
    ret_tok_range: (usize, usize),
    params_paren_tok: usize,
    body_brace_tok: usize,
}

/// Canonical radix-sortable instantiation key `(template_id, concrete_type_arg_ids)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct InstantiationKey {
    template_id: u32,
    type_args: Vec<TypeId>,
}

struct RawFuncSpan {
    tu_idx: usize,
    name: String,
    exec_space: ExecSpace,
    linkage: SymLinkage,
    is_gnu_inline: bool,
    decl_tok_start: usize,
    decl_tok_end: usize,
    ret_tok_range: (usize, usize),
    params_paren_tok: usize,
    body_brace_tok: Option<usize>, // None for `extern` prototype
}

#[derive(Default)]
struct TopLevelSymAttrBook {
    inline_locals: FxHashSet<String>,
    used: FxHashSet<String>,
    weak_syms: FxHashSet<String>,
    sym_visibilities: std::collections::HashMap<String, SymVisibility>,
    symbol_aliases: Vec<SymbolAlias>,
    ctors: Vec<InitFiniEntry>,
    dtors: Vec<InitFiniEntry>,
}

struct ParsedTu<'a> {
    src: &'a str,
    tokens: TokTable,
    dyck: DyckTree,
}

/// Assembly can name a local C symbol without an operand expression. Treat
/// complete identifier spellings in the decoded template conservatively as
/// references, not arbitrary string literals elsewhere in the function.
fn asm_identifiers(template: &str) -> impl Iterator<Item = &str> {
    template
        .split([';', '\n'])
        .flat_map(|line| {
            // Skip labels and mnemonic: `nop` alone is not a reference
            // to a C function called nop. The remainder includes operands
            // such as `name@PLT`, `name(%%rip)` and AArch64 `:lo12:name`.
            line.split_whitespace()
                .skip_while(|word| word.ends_with(':'))
                .skip(1)
        })
        .flat_map(|word| word.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '$'))
        .filter(|word| !word.is_empty())
        // `$` can be an x86 immediate prefix or part of a GNU C name.
        .flat_map(|word| std::iter::once(word).chain(word.strip_prefix('$')))
}

/// Parse a batch of C/CUDA translation units `(filename, source)` in parallel through Passes 1–4
/// and perform **Cross-Module Radix-Deduplicated Template Monomorphization**.
pub fn lower_sources_to_hir<B: ComputeBackend>(
    sources: &[(&str, &str)],
    backend: &B,
) -> Result<HirModule, String> {
    lower_sources_to_hir_with_options(sources, backend, &FrontendOptions::default())
}

/// [`lower_sources_to_hir`] with explicit target-ABI language options.
pub fn lower_sources_to_hir_with_options<B: ComputeBackend>(
    sources: &[(&str, &str)],
    backend: &B,
    options: &FrontendOptions,
) -> Result<HirModule, String> {
    lower_sources_to_hir_prelexed(sources, None, backend, options)
}

/// [`lower_sources_to_hir_with_options`] reusing optional pre-lexed Pass 1 token tables so `.cu`
/// dialect classification never runs Pass 1 twice.
pub(crate) fn lower_sources_to_hir_prelexed<B: ComputeBackend>(
    sources: &[(&str, &str)],
    prelexed: Option<&[TokTable]>,
    backend: &B,
    options: &FrontendOptions,
) -> Result<HirModule, String> {
    // Phase 1: Parallel multi-TU Pass 1 (DFA Monoid Lexer) + Pass 2 (Dyck Monoid Delimiter Tree).
    let tus: Vec<ParsedTu<'_>> = backend
        .parallel_compile_items(sources, |tu_idx, &(fname, src)| {
            // For large single TUs (>= 2 * min_grain), `backend` parallelizes inner byte scans;
            // for multi-TU batches, outer TU parallelism fans across cores with zero inner oversubscription!
            if sources.len() > 1 {
                let seq = SequentialBackend;
                let mut tokens = match prelexed {
                    Some(pre) => pre[tu_idx].clone(),
                    None => lex_source(src, &seq),
                };
                crate::c99_ext::prepare_type_queries(src, &mut tokens);
                let dyck = analyze_delimiters(&tokens, &seq)
                    .map_err(|e| format!("{fname}: delimiter error: {e:?}"))?;
                crate::lexer::demote_non_template_cxx_keywords(&mut tokens, &dyck);
                Ok(ParsedTu { src, tokens, dyck })
            } else {
                let mut tokens = match prelexed {
                    Some(pre) => pre[tu_idx].clone(),
                    None => lex_source(src, backend),
                };
                crate::c99_ext::prepare_type_queries(src, &mut tokens);
                let dyck = analyze_delimiters(&tokens, backend)
                    .map_err(|e| format!("{fname}: delimiter error: {e:?}"))?;
                crate::lexer::demote_non_template_cxx_keywords(&mut tokens, &dyck);
                Ok(ParsedTu { src, tokens, dyck })
            }
        })
        .into_iter()
        .collect::<Result<Vec<_>, String>>()?;

    let mut types = HirTypeTable::new();
    types.char_is_unsigned = options.char_is_unsigned;
    // The only target discriminator exposed by FrontendOptions in this
    // revision. Freeze the ABI at initialization, not at each call site.
    if options.char_is_unsigned {
        types.select_aapcs64();
    }
    crate::simd::register_neon_types(&mut types);
    let mut templates: Vec<TemplateBlueprint> = Vec::new();
    let mut template_by_name: FxHashMap<String, u32> = FxHashMap::default();
    let mut raw_funcs: Vec<RawFuncSpan> = Vec::new();
    let mut globals: Vec<HirGlobalVar> = Vec::new();
    let mut anon_counter = 0u32;
    let mut constant_vars: Vec<HirConstantVar> = Vec::new();
    let mut constant_var_by_name: FxHashMap<String, u32> = FxHashMap::default();
    let mut attr_book = TopLevelSymAttrBook::default();

    // Scan top-level declarations using `O(1)` Pass 2 `dyck.match_idx` brace jumps!
    for (tu_idx, tu) in tus.iter().enumerate() {
        scan_top_level_items(
            tu_idx,
            tu,
            &mut types,
            &mut templates,
            &mut template_by_name,
            &mut raw_funcs,
            &mut globals,
            &mut anon_counter,
            &mut constant_vars,
            &mut constant_var_by_name,
            &mut attr_book,
            backend,
        )?;
    }

    // Apply `__attribute__((weak))` across prototypes and definitions of functions, globals, and aliases.
    for g in &mut globals {
        if !g.section.is_extern()
            && g.linkage != SymLinkage::Local
            && attr_book.weak_syms.contains(&g.name)
        {
            g.linkage = SymLinkage::Weak;
        }
    }
    for rf in &mut raw_funcs {
        if rf.is_gnu_inline {
            rf.linkage = SymLinkage::Local;
        } else if rf.linkage != SymLinkage::Local && attr_book.weak_syms.contains(&rf.name) {
            rf.linkage = SymLinkage::Weak;
        }
    }
    for al in &mut attr_book.symbol_aliases {
        if !al.is_symver && attr_book.weak_syms.contains(&al.alias_name) {
            al.linkage = Some(SymLinkage::Weak);
        }
        if al.visibility == SymVisibility::Default
            && let Some(&v) = attr_book.sym_visibilities.get(&al.alias_name)
        {
            al.visibility = v;
        }
    }

    // Collect global types before dropping externs, including declarations of aliases.
    let aliased_names: FxHashSet<String> = attr_book
        .symbol_aliases
        .iter()
        .filter(|a| !a.is_symver)
        .map(|a| a.alias_name.clone())
        .collect();
    let defined_globals: FxHashSet<String> = globals
        .iter()
        .filter(|g| !g.section.is_extern())
        .map(|g| g.name.clone())
        .collect();
    let mut global_tys: FxHashMap<String, TypeId> = FxHashMap::default();
    for g in &globals {
        global_tys.insert(g.name.clone(), g.ty);
    }

    // A concrete definition takes precedence over a GNU inline fallback.
    let non_gnu_inline_defined: FxHashSet<String> = raw_funcs
        .iter()
        .filter(|f| f.body_brace_tok.is_some() && !f.is_gnu_inline)
        .map(|f| f.name.clone())
        .collect();

    // Avoid building per-function type tables for whole headers of unreachable
    // helpers. Conservative token reachability first (including all prototypes,
    // expressions and initializers); the HIR pass below resolves actual symbols.
    // As before, GNU extern-inline bodies are local fallbacks, not definitions.
    let optional = |f: &RawFuncSpan| {
        f.linkage == SymLinkage::Local && attr_book.inline_locals.contains(&f.name)
    };
    let mut mentioned: FxHashSet<&str> = FxHashSet::default();
    if raw_funcs.iter().any(&optional) {
        let mut pending = Vec::new();
        let mut wrappers = FxHashMap::default();
        for f in raw_funcs
            .iter()
            .filter(|f| f.body_brace_tok.is_some() && optional(f))
        {
            wrappers
                .entry(f.name.as_str())
                .or_insert_with(Vec::new)
                .push(f);
        }
        let mut mark = |name: &str, pending: &mut Vec<_>| {
            if let Some((&name, _)) = wrappers.get_key_value(name)
                && mentioned.insert(name)
            {
                pending.push(name);
            }
        };
        for name in &attr_book.used {
            mark(name, &mut pending);
        }
        for entry in attr_book.ctors.iter().chain(&attr_book.dtors) {
            mark(&entry.func_name, &mut pending);
        }
        for alias in &attr_book.symbol_aliases {
            mark(&alias.target_name, &mut pending);
        }
        for reloc in globals.iter().flat_map(|g| &g.relocs) {
            mark(&reloc.symbol, &mut pending);
        }
        let mut scan = |tu: &ParsedTu, range: std::ops::Range<usize>, pending: &mut Vec<_>| {
            for i in range {
                match tu.tokens.kinds[i] {
                    TokKind::Ident => mark(tu.tokens.text(tu.src, i), pending),
                    TokKind::KwAsm => {
                        if let Ok(asm) = parse_inline_ptx_asm_spans(
                            tu.src,
                            &tu.tokens,
                            &tu.dyck,
                            i,
                            tu.tokens.len(),
                        ) {
                            for name in asm_identifiers(&asm.template) {
                                mark(name, pending);
                            }
                        }
                    }
                    _ => {}
                }
            }
        };
        for (ti, tu) in tus.iter().enumerate() {
            let mut start = 0;
            for f in raw_funcs
                .iter()
                .filter(|f| f.tu_idx == ti && f.body_brace_tok.is_some() && optional(f))
            {
                scan(tu, start..f.decl_tok_start, &mut pending);
                start = f.decl_tok_end;
            }
            scan(tu, start..tu.tokens.len(), &mut pending);
        }
        while let Some(name) = pending.pop() {
            for f in &wrappers[name] {
                scan(
                    &tus[f.tu_idx],
                    f.body_brace_tok.unwrap()..f.decl_tok_end,
                    &mut pending,
                );
            }
        }
    }

    // Collect function signature map (both extern prototypes and concrete functions) for type checking.
    let mut func_sigs: FxHashMap<String, (TypeId, Vec<TypeId>, ExecSpace, bool)> =
        FxHashMap::default();
    let mut extern_funcs: Vec<HirExternFunc> = Vec::new();
    let mut seen_extern: FxHashMap<String, usize> = FxHashMap::default();

    let empty_subst = FxHashMap::default();
    for rf in &raw_funcs {
        if rf.body_brace_tok.is_some() && optional(rf) && !mentioned.contains(rf.name.as_str()) {
            continue;
        }
        let tu = &tus[rf.tu_idx];
        let known_structs = types.known_struct_names();
        let ret_spec = global_base_spec(
            tu.src,
            &tu.tokens,
            &tu.dyck,
            rf.ret_tok_range.0,
            rf.ret_tok_range.1,
            &known_structs,
        )
        .ok_or_else(|| format!("invalid return type on `{}`", rf.name))?;
        let ret_ty = types.resolve_parsed_type(&ret_spec, &empty_subst)?;
        types.func_ret_types.insert(rf.name.clone(), ret_ty);
        let (params, variadic) = parse_param_list(
            &tu.src,
            &tu.tokens,
            &tu.dyck,
            rf.params_paren_tok,
            &mut types,
            &empty_subst,
        )?;
        let param_tys: Vec<TypeId> = params.iter().map(|(_, ty)| *ty).collect();
        func_sigs.insert(
            rf.name.clone(),
            (ret_ty, param_tys.clone(), rf.exec_space, variadic),
        );

        if rf.body_brace_tok.is_none() && !seen_extern.contains_key(&rf.name) {
            seen_extern.insert(rf.name.clone(), extern_funcs.len());
            extern_funcs.push(HirExternFunc {
                name: rf.name.clone(),
                exec_space: rf.exec_space,
                ret_ty,
                param_tys,
                variadic,
            });
        }
    }

    // Pre-intern common pointer types (`T*`, `T**`, `T***`) so parallel function lowering
    // operates on deterministic `TypeId`s without lock contention!
    types.pre_intern_common_pointers();
    let base_types_len = types.types.len();
    let base_structs_len = types.structs.len();
    let base_fn_sigs_len = types.fn_sigs.len();

    let concrete_spans: Vec<&RawFuncSpan> = raw_funcs
        .iter()
        .filter(|f| {
            f.body_brace_tok.is_some()
                && !(f.is_gnu_inline && non_gnu_inline_defined.contains(&f.name))
                && (!optional(f) || mentioned.contains(f.name.as_str()))
        })
        .collect();

    let defined_names: FxHashSet<String> = concrete_spans
        .iter()
        .map(|f| f.name.clone())
        .chain(aliased_names.iter().cloned())
        .collect();
    extern_funcs.retain(|ef| !defined_names.contains(&ef.name));

    // Validate all non-`.symver` `__attribute__((alias("target")))` declarations resolve to a
    // symbol defined in this module (matching GCC's compile-time error on undefined alias targets).
    {
        let alias_lookup: FxHashMap<&str, &str> = attr_book
            .symbol_aliases
            .iter()
            .filter(|a| !a.is_symver)
            .map(|a| (a.alias_name.as_str(), a.target_name.as_str()))
            .collect();
        let max_hops = alias_lookup.len() + 1;
        for al in &attr_book.symbol_aliases {
            if al.is_symver {
                continue;
            }
            let mut cur = al.target_name.as_str();
            let mut ok = false;
            for _ in 0..max_hops {
                if non_gnu_inline_defined.contains(cur)
                    || concrete_spans.iter().any(|f| f.name == cur)
                    || defined_globals.contains(cur)
                {
                    ok = true;
                    break;
                }
                if let Some(&next) = alias_lookup.get(cur) {
                    cur = next;
                } else {
                    break;
                }
            }
            if !ok {
                return Err(format!(
                    "`{}` aliased to undefined symbol `{}`",
                    al.alias_name, al.target_name
                ));
            }
        }
    }

    let known_template_names: Vec<String> = templates.iter().map(|t| t.name.clone()).collect();

    // Phase 2: Parallel multi-function Pass 3 (ANSV Expression Parser) + Pass 4 (Euler-Tour Scope Tree)!
    // Note: `func_sigs` and `known_template_names` are shared read-only across all threads (ZERO
    // O(F^2) HashMap cloning!); only newly resolved template signatures go into `extra_sigs`.
    struct PerFuncLowered {
        func: HirFunc,
        local_types: HirTypeTable,
        local_strings: Vec<String>,
        local_static_globals: Vec<HirGlobalVar>,
        local_insts: Vec<InstantiationKey>,
        local_tmpl_calls: usize,
        local_has_cuda_launches: bool,
        local_auto_externs: Vec<HirExternFunc>,
        extra_sigs: FxHashMap<String, (TypeId, Vec<TypeId>, ExecSpace, bool)>,
    }

    let lowered_concrete: Vec<PerFuncLowered> = backend
        .parallel_compile_items(&concrete_spans, |_, rf| {
            let tu = &tus[rf.tu_idx];
            let mut local_types = types.clone();
            let mut extra_sigs = FxHashMap::default();
            let mut local_strings = Vec::new();
            let mut local_static_globals = Vec::new();
            let mut local_insts = Vec::new();
            let mut local_tmpl_calls = 0usize;
            let mut local_has_cuda_launches = false;
            let mut local_auto_externs = Vec::new();
            let seq = SequentialBackend;
            let func = if concrete_spans.len() > 1 {
                let mut ctx = LoweringCtx {
                    fn_name: &rf.name,
                    types: &mut local_types,
                    tus: &tus,
                    templates: &templates,
                    template_by_name: &template_by_name,
                    known_template_names: &known_template_names,
                    global_tys: &global_tys,
                    constant_vars: &constant_vars,
                    constant_var_by_name: &constant_var_by_name,
                    base_func_sigs: &func_sigs,
                    extra_func_sigs: &mut extra_sigs,
                    rodata_strings: &mut local_strings,
                    local_static_globals: &mut local_static_globals,
                    instantiation_requests: &mut local_insts,
                    total_template_calls: &mut local_tmpl_calls,
                    has_cuda_launches: &mut local_has_cuda_launches,
                    auto_externs: &mut local_auto_externs,
                    backend: &seq,
                };
                lower_function_body(
                    &rf.name,
                    rf.exec_space,
                    rf.linkage,
                    tu.src,
                    &tu.tokens,
                    &tu.dyck,
                    rf.ret_tok_range,
                    rf.params_paren_tok,
                    rf.body_brace_tok.unwrap(),
                    &empty_subst,
                    &mut ctx,
                )?
            } else {
                let mut ctx = LoweringCtx {
                    fn_name: &rf.name,
                    types: &mut local_types,
                    tus: &tus,
                    templates: &templates,
                    template_by_name: &template_by_name,
                    known_template_names: &known_template_names,
                    global_tys: &global_tys,
                    constant_vars: &constant_vars,
                    constant_var_by_name: &constant_var_by_name,
                    base_func_sigs: &func_sigs,
                    extra_func_sigs: &mut extra_sigs,
                    rodata_strings: &mut local_strings,
                    local_static_globals: &mut local_static_globals,
                    instantiation_requests: &mut local_insts,
                    total_template_calls: &mut local_tmpl_calls,
                    has_cuda_launches: &mut local_has_cuda_launches,
                    auto_externs: &mut local_auto_externs,
                    backend,
                };
                lower_function_body(
                    &rf.name,
                    rf.exec_space,
                    rf.linkage,
                    tu.src,
                    &tu.tokens,
                    &tu.dyck,
                    rf.ret_tok_range,
                    rf.params_paren_tok,
                    rf.body_brace_tok.unwrap(),
                    &empty_subst,
                    &mut ctx,
                )?
            };
            Ok::<PerFuncLowered, String>(PerFuncLowered {
                func,
                local_types,
                local_strings,
                local_static_globals,
                local_insts,
                local_tmpl_calls,
                local_has_cuda_launches,
                local_auto_externs,
                extra_sigs,
            })
        })
        .into_iter()
        .collect::<Result<Vec<_>, String>>()?;

    let mut rodata_strings: Vec<String> = Vec::new();
    let mut funcs: Vec<HirFunc> = Vec::with_capacity(lowered_concrete.len());
    let mut pending_instantiations: Vec<InstantiationKey> = Vec::new();
    let mut total_template_call_sites = 0usize;
    let mut has_cuda_launches = false;

    for mut item in lowered_concrete {
        if item.local_types.types.len() > base_types_len
            || item.local_types.structs.len() > base_structs_len
            || item.local_types.fn_sigs.len() > base_fn_sigs_len
        {
            merge_func_local_types(
                &mut types,
                base_types_len,
                base_structs_len,
                base_fn_sigs_len,
                &item.local_types,
                &mut item.func,
                &mut item.local_insts,
                &mut item.local_auto_externs,
                &mut item.local_static_globals,
            );
        }
        for g in item.local_static_globals {
            if !g.section.is_extern() {
                global_tys.insert(g.name.clone(), g.ty);
            }
            globals.push(g);
        }
        if !item.local_strings.is_empty() {
            let str_base = rodata_strings.len() as u32;
            if str_base > 0 {
                for op in &mut item.func.ops {
                    if let HirOpKind::StringAddr(ref mut idx) = op.kind {
                        *idx += str_base;
                    }
                }
            }
            rodata_strings.extend(item.local_strings);
        }
        pending_instantiations.extend(item.local_insts);
        total_template_call_sites += item.local_tmpl_calls;
        has_cuda_launches |= item.local_has_cuda_launches;
        for ae in item.local_auto_externs {
            if !defined_names.contains(&ae.name) && !seen_extern.contains_key(&ae.name) {
                seen_extern.insert(ae.name.clone(), extern_funcs.len());
                extern_funcs.push(ae);
            }
        }
        for (k, v) in item.extra_sigs {
            func_sigs.entry(k).or_insert(v);
        }
        funcs.push(item.func);
    }

    // Cross-Module Radix-Deduplicated Monomorphization Loop (supports transitive templates & parallel instantiation!):
    let mut completed_keys: FxHashMap<InstantiationKey, String> = FxHashMap::default();
    let mut instantiated_names: Vec<String> = Vec::new();

    while !pending_instantiations.is_empty() {
        let cur_base_types_len = types.types.len();
        let cur_base_structs_len = types.structs.len();
        let cur_base_fn_sigs_len = types.fn_sigs.len();
        let batch = std::mem::take(&mut pending_instantiations);
        // Radix-sort & deduplicate `(template_id, type_args)` keys across all TUs!
        let unique_batch = radix_sort_dedup_instantiations(batch, templates.len(), types.types.len());
        let mut to_instantiate: Vec<(InstantiationKey, String)> = Vec::new();
        for key in unique_batch {
            if completed_keys.contains_key(&key) {
                continue;
            }
            let bp = &templates[key.template_id as usize];
            let mangled = mangle_template_instance(&bp.name, &key.type_args, &types);
            completed_keys.insert(key.clone(), mangled.clone());
            instantiated_names.push(mangled.clone());
            to_instantiate.push((key, mangled));
        }
        if to_instantiate.is_empty() {
            continue;
        }

        let lowered_mono: Vec<PerFuncLowered> = backend
            .parallel_compile_items(&to_instantiate, |_, (key, mangled)| {
                let bp = &templates[key.template_id as usize];
                let bp_tu = &tus[bp.tu_idx];
                let mut subst = FxHashMap::default();
                for (pname, &tid) in bp.type_params.iter().zip(key.type_args.iter()) {
                    subst.insert(pname.clone(), tid);
                }
                let tmpl_linkage = if bp.is_static {
                    SymLinkage::Local
                } else {
                    SymLinkage::Weak
                };
                let mut local_types = types.clone();
                let mut extra_sigs = FxHashMap::default();
                let mut local_strings = Vec::new();
                let mut local_static_globals = Vec::new();
                let mut local_insts = Vec::new();
                let mut local_tmpl_calls = 0usize;
                let mut local_has_cuda_launches = false;
                let mut local_auto_externs = Vec::new();
                let seq = SequentialBackend;
                let func = if to_instantiate.len() > 1 {
                    let mut ctx = LoweringCtx {
                        fn_name: mangled,
                        types: &mut local_types,
                        tus: &tus,
                        templates: &templates,
                        template_by_name: &template_by_name,
                        known_template_names: &known_template_names,
                        global_tys: &global_tys,
                        constant_vars: &constant_vars,
                        constant_var_by_name: &constant_var_by_name,
                        base_func_sigs: &func_sigs,
                        extra_func_sigs: &mut extra_sigs,
                        rodata_strings: &mut local_strings,
                        local_static_globals: &mut local_static_globals,
                        instantiation_requests: &mut local_insts,
                        total_template_calls: &mut local_tmpl_calls,
                        has_cuda_launches: &mut local_has_cuda_launches,
                        auto_externs: &mut local_auto_externs,
                        backend: &seq,
                    };
                    lower_function_body(
                        mangled,
                        bp.exec_space,
                        tmpl_linkage,
                        bp_tu.src,
                        &bp_tu.tokens,
                        &bp_tu.dyck,
                        bp.ret_tok_range,
                        bp.params_paren_tok,
                        bp.body_brace_tok,
                        &subst,
                        &mut ctx,
                    )?
                } else {
                    let mut ctx = LoweringCtx {
                        fn_name: mangled,
                        types: &mut local_types,
                        tus: &tus,
                        templates: &templates,
                        template_by_name: &template_by_name,
                        known_template_names: &known_template_names,
                        global_tys: &global_tys,
                        constant_vars: &constant_vars,
                        constant_var_by_name: &constant_var_by_name,
                        base_func_sigs: &func_sigs,
                        extra_func_sigs: &mut extra_sigs,
                        rodata_strings: &mut local_strings,
                        local_static_globals: &mut local_static_globals,
                        instantiation_requests: &mut local_insts,
                        total_template_calls: &mut local_tmpl_calls,
                        has_cuda_launches: &mut local_has_cuda_launches,
                        auto_externs: &mut local_auto_externs,
                        backend,
                    };
                    lower_function_body(
                        mangled,
                        bp.exec_space,
                        tmpl_linkage,
                        bp_tu.src,
                        &bp_tu.tokens,
                        &bp_tu.dyck,
                        bp.ret_tok_range,
                        bp.params_paren_tok,
                        bp.body_brace_tok,
                        &subst,
                        &mut ctx,
                    )?
                };
                Ok::<PerFuncLowered, String>(PerFuncLowered {
                    func,
                    local_types,
                    local_strings,
                    local_static_globals,
                    local_insts,
                    local_tmpl_calls,
                    local_has_cuda_launches,
                    local_auto_externs,
                    extra_sigs,
                })
            })
            .into_iter()
            .collect::<Result<Vec<_>, String>>()?;

        for mut item in lowered_mono {
            if item.local_types.types.len() > cur_base_types_len
                || item.local_types.structs.len() > cur_base_structs_len
                || item.local_types.fn_sigs.len() > cur_base_fn_sigs_len
            {
                merge_func_local_types(
                    &mut types,
                    cur_base_types_len,
                    cur_base_structs_len,
                    cur_base_fn_sigs_len,
                    &item.local_types,
                    &mut item.func,
                    &mut item.local_insts,
                    &mut item.local_auto_externs,
                    &mut item.local_static_globals,
                );
            }
            for g in item.local_static_globals {
                if !g.section.is_extern() {
                    global_tys.insert(g.name.clone(), g.ty);
                }
                globals.push(g);
            }
            if !item.local_strings.is_empty() {
                let str_base = rodata_strings.len() as u32;
                if str_base > 0 {
                    for op in &mut item.func.ops {
                        if let HirOpKind::StringAddr(ref mut idx) = op.kind {
                            *idx += str_base;
                        }
                    }
                }
                rodata_strings.extend(item.local_strings);
            }
            pending_instantiations.extend(item.local_insts);
            total_template_call_sites += item.local_tmpl_calls;
            has_cuda_launches |= item.local_has_cuda_launches;
            for ae in item.local_auto_externs {
                if !defined_names.contains(&ae.name) && !seen_extern.contains_key(&ae.name) {
                    seen_extern.insert(ae.name.clone(), extern_funcs.len());
                    extern_funcs.push(ae);
                }
            }
            for (k, v) in item.extra_sigs {
                func_sigs.entry(k).or_insert(v);
            }
            funcs.push(item.func);
        }
    }

    // Block-scope extern declarations join the module during function lowering.
    // Validate them before removing redundant extern declarations, including aliases.
    if globals.iter().any(|g| g.section.is_tls()) {
        validate_tls_declarations(&mut globals, &types, &attr_book.symbol_aliases)?;
    }
    let mut seen_ext_globals = FxHashSet::default();
    globals.retain(|g| {
        if g.section.is_extern() {
            !defined_globals.contains(&g.name)
                && !aliased_names.contains(&g.name)
                && seen_ext_globals.insert(g.name.clone())
        } else {
            true
        }
    });

    let monomorph_stats = MonomorphStats {
        total_call_sites: total_template_call_sites,
        unique_instantiations: instantiated_names.len(),
        instantiated_names,
    };

    if let Some(err) = types.layout_errors.first() {
        return Err(err.clone());
    }

    let mut weak_externs = std::collections::HashSet::new();
    for w in &attr_book.weak_syms {
        if !defined_names.contains(w) && !defined_globals.contains(w) {
            weak_externs.insert(w.clone());
        }
    }

    let mut module = HirModule {
        types,
        globals,
        extern_funcs,
        funcs,
        rodata_strings,
        constant_vars,
        has_cuda_launches,
        monomorph_stats,
        unwind_tables: false,
        symbol_aliases: attr_book.symbol_aliases,
        sym_visibilities: attr_book.sym_visibilities,
        weak_externs,
        ctors: attr_book.ctors,
        dtors: attr_book.dtors,
    };
    module.prune_static_inline(&attr_book.inline_locals, &attr_book.used);
    Ok(module)
}

impl HirModule {
    /// Keep all externally visible functions, non-inline locals and functions with
    /// non-call roots. Walk actual HIR references so shadowed names, unevaluated
    /// operands and mutually recursive dead helpers don't keep bodies alive.
    fn prune_static_inline(&mut self, candidates: &FxHashSet<String>, used: &FxHashSet<String>) {
        if candidates.is_empty() {
            return;
        }
        let mut bodies = FxHashMap::default();
        let mut work = Vec::new();
        for (idx, f) in self.funcs.iter().enumerate() {
            if f.linkage != SymLinkage::Local
                || !candidates.contains(&f.name)
                || used.contains(&f.name)
            {
                work.push(idx);
            }
            bodies
                .entry(f.name.as_str())
                .or_insert_with(Vec::new)
                .push(idx);
        }
        let mut live = vec![false; self.funcs.len()];
        let enqueue = |name: &str, work: &mut Vec<usize>| {
            if let Some(indices) = bodies.get(name) {
                work.extend(indices);
            }
        };
        for entry in self.ctors.iter().chain(&self.dtors) {
            enqueue(&entry.func_name, &mut work);
        }
        for alias in &self.symbol_aliases {
            enqueue(&alias.target_name, &mut work);
        }
        for reloc in self.globals.iter().flat_map(|g| &g.relocs) {
            enqueue(&reloc.symbol, &mut work);
        }
        while let Some(idx) = work.pop() {
            if std::mem::replace(&mut live[idx], true) {
                continue;
            }
            for asm in &self.funcs[idx].inline_asms {
                for name in asm_identifiers(&asm.template) {
                    enqueue(name, &mut work);
                }
            }
            for op in &self.funcs[idx].ops {
                if let HirOpKind::Call { callee, .. }
                | HirOpKind::CallSret { callee, .. }
                | HirOpKind::FuncAddr(callee)
                | HirOpKind::GlobalVar(callee) = &op.kind
                {
                    enqueue(callee, &mut work);
                }
            }
        }
        let mut keep = live.into_iter();
        self.funcs.retain(|_| keep.next().unwrap());
    }
}

/// All declarations of a TLS object must agree on storage duration (C11
/// 6.7.1p3). As for ordinary objects, a file-scope tentative definition may be
/// repeated or superseded by a single initialized definition (6.9.2p2).
fn validate_tls_declarations(
    globals: &mut Vec<HirGlobalVar>,
    types: &HirTypeTable,
    aliases: &[SymbolAlias],
) -> Result<(), String> {
    let mut tls = FxHashMap::<&str, usize>::default();
    let mut redundant = FxHashSet::default();
    for (i, g) in globals.iter().enumerate().filter(|(_, g)| g.section.is_tls()) {
        if types.func_ret_types.contains_key(&g.name) {
            return Err(format!("thread-local `{}` also declared as a function", g.name));
        }
        let prev = tls.entry(&g.name).or_insert(i);
        if *prev == i {
            continue;
        }
        let old = &globals[*prev];
        // An incomplete extern array accepts a later bound, but all complete
        // declarations (including block externs) must agree.
        let compatible = g.ty == old.ty || matches!(
            (types.get(old.ty), types.get(g.ty)),
            (HirType::Array { elem: a, len: x }, HirType::Array { elem: b, len: y })
                if a == b && (*x == 0 || *y == 0)
        );
        if !compatible || (g.linkage == SymLinkage::Local && old.linkage != SymLinkage::Local) {
            return Err(format!("conflicting declarations of thread-local `{}`", g.name));
        }
        if old.section.is_extern() {
            if !matches!(types.get(g.ty), HirType::Array { len: 0, .. }) {
                *prev = i;
            }
        } else if !g.section.is_extern() {
            if g.linkage != old.linkage {
                return Err(format!("conflicting definitions of thread-local `{}`", g.name));
            }
            if g.init_bytes.is_empty() {
                redundant.insert(i);
            } else if old.init_bytes.is_empty() {
                redundant.insert(*prev);
                *prev = i;
            } else {
                return Err(format!("redefinition of thread-local `{}`", g.name));
            }
        }
    }
    for alias in aliases {
        if !alias.is_symver
            && tls.contains_key(alias.alias_name.as_str())
            && !tls.contains_key(alias.target_name.as_str())
        {
            return Err(format!("thread-local alias `{}` requires a TLS target", alias.alias_name));
        }
    }
    for g in &*globals {
        if !g.section.is_tls() && tls.contains_key(g.name.as_str()) {
            return Err(format!("conflicting thread-local declarations for `{}`", g.name));
        }
        // A TLS address is a runtime value, not an ELF absolute address constant.
        for rel in &g.relocs {
            if tls.contains_key(rel.symbol.as_str()) {
                return Err(format!("address of thread-local `{}` is not constant", rel.symbol));
            }
        }
    }
    let mut idx = 0;
    globals.retain_mut(|g| {
        if g.section == GlobalSectionKind::Tbss {
            g.init_bytes = Vec::new();
        }
        // Retain the strongest alignment even if the declaration carrying it
        // was a tentative definition or an extern that will be dropped.
        if let Some(info) = types.tls_layouts.get(&g.name) {
            g.align = g.align.max(info.align);
        }
        let keep = !redundant.contains(&idx);
        idx += 1;
        keep
    });
    Ok(())
}

/// Merge function-local types (`Array`, `FnPtr`, local `struct`/`union`) created during parallel
/// function lowering back into the module-level `HirTypeTable` with deterministic ID remapping.
#[allow(clippy::too_many_arguments)]
fn merge_func_local_types(
    dst_types: &mut HirTypeTable,
    base_types_len: usize,
    base_structs_len: usize,
    base_fn_sigs_len: usize,
    local_types: &HirTypeTable,
    func: &mut HirFunc,
    local_insts: &mut [InstantiationKey],
    local_auto_externs: &mut [HirExternFunc],
    local_static_globals: &mut [HirGlobalVar],
) {
    let mut struct_remap: Vec<StructId> = (0..base_structs_len as u32).map(StructId).collect();
    for sdef in &local_types.structs[base_structs_len..] {
        let new_sid = StructId(dst_types.structs.len() as u32);
        dst_types.structs.push(sdef.clone());
        struct_remap.push(new_sid);
    }

    let mut fn_sig_remap: Vec<u32> = (0..base_fn_sigs_len as u32).collect();
    for sig in &local_types.fn_sigs[base_fn_sigs_len..] {
        let new_id = dst_types.fn_sigs.len() as u32;
        dst_types.fn_sigs.push(sig.clone());
        fn_sig_remap.push(new_id);
    }

    let mut type_remap: Vec<TypeId> = (0..base_types_len as u32).map(TypeId).collect();
    for idx in base_types_len..local_types.types.len() {
        let mapped = match local_types.types[idx] {
            HirType::Ptr(inner) => {
                let m_inner = type_remap[inner.0 as usize];
                dst_types.intern_ptr(m_inner)
            }
            HirType::Array { elem, len } => {
                let m_elem = type_remap[elem.0 as usize];
                dst_types.intern_array(m_elem, len)
            }
            HirType::Vector { elem, lanes } => {
                let m_elem = type_remap[elem.0 as usize];
                dst_types.intern_vector(m_elem, lanes)
            }
            HirType::Struct(sid) => {
                let m_sid = struct_remap[sid.0 as usize];
                let tid = TypeId(dst_types.types.len() as u32);
                dst_types.types.push(HirType::Struct(m_sid));
                dst_types.struct_type_ids.entry(m_sid).or_insert(tid);
                if local_types.transparent_unions.contains(&TypeId(idx as u32)) {
                    dst_types.transparent_unions.insert(tid);
                }
                tid
            }
            HirType::FnPtr(sig_idx) => {
                let m_sig_idx = fn_sig_remap[sig_idx as usize];
                let mut sig = dst_types.fn_sigs[m_sig_idx as usize].clone();
                if (sig.ret.0 as usize) < type_remap.len() {
                    sig.ret = type_remap[sig.ret.0 as usize];
                }
                for p in &mut sig.params {
                    if (p.0 as usize) < type_remap.len() {
                        *p = type_remap[p.0 as usize];
                    }
                }
                dst_types.fn_sigs[m_sig_idx as usize] = sig.clone();
                dst_types.intern_fn_ptr(sig)
            }
            ref other => {
                let tid = TypeId(dst_types.types.len() as u32);
                dst_types.types.push(other.clone());
                tid
            }
        };
        type_remap.push(mapped);
    }

    // Remap fields and bitfields inside newly added local struct/union definitions.
    for s_idx in base_structs_len..local_types.structs.len() {
        let dst_sid = struct_remap[s_idx].0 as usize;
        for (_, fty) in &mut dst_types.structs[dst_sid].fields {
            if (fty.0 as usize) < type_remap.len() {
                *fty = type_remap[fty.0 as usize];
            }
        }
        for bf in &mut dst_types.structs[dst_sid].bitfields {
            if (bf.base_ty.0 as usize) < type_remap.len() {
                bf.base_ty = type_remap[bf.base_ty.0 as usize];
            }
            if (bf.container_ty.0 as usize) < type_remap.len() {
                bf.container_ty = type_remap[bf.container_ty.0 as usize];
            }
        }
    }

    let map_ty = |t: &mut TypeId| {
        if (t.0 as usize) < type_remap.len() {
            *t = type_remap[t.0 as usize];
        }
    };
    let map_sid = |s: &mut StructId| {
        if (s.0 as usize) < struct_remap.len() {
            *s = struct_remap[s.0 as usize];
        }
    };
    let map_lval = |lv: &mut HirLValue| {
        if let HirLValue::Field { struct_id, .. } = lv {
            map_sid(struct_id);
        }
    };

    map_ty(&mut func.ret_ty);
    for sym in &mut func.symbols {
        map_ty(&mut sym.ty);
    }
    for op in &mut func.ops {
        map_ty(&mut op.ty);
        match &mut op.kind {
            HirOpKind::Cast { target_ty, .. } => map_ty(target_ty),
            HirOpKind::Field { struct_id, .. } => map_sid(struct_id),
            HirOpKind::Assign { target, .. }
            | HirOpKind::CompoundAssign { target, .. }
            | HirOpKind::IncDec { target, .. } => map_lval(target),
            HirOpKind::Simd(crate::simd::HirSimdOp::ExtractLaneDyn { elem_ty, .. }) => {
                map_ty(elem_ty);
            }
            _ => {}
        }
    }
    for stmt in &mut func.stmts {
        if let HirStmt::Assign { target, .. } = stmt {
            map_lval(target);
        }
    }
    for asm in &mut func.inline_asms {
        for (_, target, out_ty) in &mut asm.outputs {
            map_lval(target);
            map_ty(out_ty);
        }
    }
    for ae in local_auto_externs {
        map_ty(&mut ae.ret_ty);
        for pty in &mut ae.param_tys {
            map_ty(pty);
        }
    }
    for ik in local_insts {
        for ta in &mut ik.type_args {
            map_ty(ta);
        }
    }
    for g in local_static_globals {
        map_ty(&mut g.ty);
    }
}

/// Multi-pass counting/radix sort + deduplication over `(template_id, [TypeId...])` keys.
fn radix_sort_dedup_instantiations(
    mut keys: Vec<InstantiationKey>,
    num_templates: usize,
    num_types: usize,
) -> Vec<InstantiationKey> {
    if keys.is_empty() {
        return keys;
    }
    let max_arity = keys.iter().map(|k| k.type_args.len()).max().unwrap_or(0);
    let type_buckets = (num_types + 1).max(2);

    // LSD radix passes from rightmost type parameter to leftmost type parameter.
    for pos in (0..max_arity).rev() {
        let mut counts = vec![0usize; type_buckets];
        for k in &keys {
            let bucket = k.type_args.get(pos).map(|t| t.0 as usize + 1).unwrap_or(0);
            counts[bucket] += 1;
        }
        let mut offsets = vec![0usize; type_buckets];
        let mut sum = 0usize;
        for b in 0..type_buckets {
            offsets[b] = sum;
            sum += counts[b];
        }
        let mut next = vec![
            InstantiationKey {
                template_id: 0,
                type_args: Vec::new()
            };
            keys.len()
        ];
        for k in keys {
            let bucket = k.type_args.get(pos).map(|t| t.0 as usize + 1).unwrap_or(0);
            let out_idx = offsets[bucket];
            offsets[bucket] += 1;
            next[out_idx] = k;
        }
        keys = next;
    }

    // Final radix pass by `template_id`.
    let tmpl_buckets = num_templates.max(1);
    let mut counts = vec![0usize; tmpl_buckets];
    for k in &keys {
        counts[k.template_id as usize] += 1;
    }
    let mut offsets = vec![0usize; tmpl_buckets];
    let mut sum = 0usize;
    for b in 0..tmpl_buckets {
        offsets[b] = sum;
        sum += counts[b];
    }
    let mut sorted = vec![
        InstantiationKey {
            template_id: 0,
            type_args: Vec::new()
        };
        keys.len()
    ];
    for k in keys {
        let b = k.template_id as usize;
        let out_idx = offsets[b];
        offsets[b] += 1;
        sorted[out_idx] = k;
    }

    // Adjacent linear deduplication on radix-sorted keys.
    sorted.dedup();
    sorted
}

fn mangle_template_instance(base: &str, args: &[TypeId], types: &HirTypeTable) -> String {
    let mut out = base.to_string();
    for &a in args {
        out.push_str("__");
        out.push_str(&types.mangle_name(a));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn scan_top_level_items<B: ComputeBackend>(
    tu_idx: usize,
    tu: &ParsedTu<'_>,
    types: &mut HirTypeTable,
    templates: &mut Vec<TemplateBlueprint>,
    template_by_name: &mut FxHashMap<String, u32>,
    raw_funcs: &mut Vec<RawFuncSpan>,
    globals: &mut Vec<HirGlobalVar>,
    anon_counter: &mut u32,
    constant_vars: &mut Vec<HirConstantVar>,
    constant_var_by_name: &mut FxHashMap<String, u32>,
    attr_book: &mut TopLevelSymAttrBook,
    backend: &B,
) -> Result<(), String> {
    let n = tu.tokens.len();
    let mut i = 0usize;
    let empty_subst = FxHashMap::default();

    let mut internal_functions = FxHashSet::default();
    let record_decl_attrs = |sym_name: &str,
                             decl_linkage: SymLinkage,
                             da: &crate::simd::ParsedGnuDeclAttrs,
                             book: &mut TopLevelSymAttrBook| {
        if da.is_weak {
            book.weak_syms.insert(sym_name.to_string());
        }
        if let Some(vis) = da.visibility {
            book.sym_visibilities.insert(sym_name.to_string(), vis);
        }
        if let Some(ref target) = da.alias_target {
            if !book
                .symbol_aliases
                .iter()
                .any(|a| !a.is_symver && a.alias_name == sym_name)
            {
                book.symbol_aliases.push(SymbolAlias {
                    alias_name: sym_name.to_string(),
                    target_name: target.clone(),
                    linkage: if da.is_weak {
                        Some(SymLinkage::Weak)
                    } else if decl_linkage == SymLinkage::Local {
                        Some(SymLinkage::Local)
                    } else {
                        None
                    },
                    visibility: da.visibility.unwrap_or_default(),
                    is_symver: false,
                });
            }
        }
        for sv in &da.symvers {
            if !book
                .symbol_aliases
                .iter()
                .any(|a| a.is_symver && a.alias_name == *sv && a.target_name == sym_name)
            {
                book.symbol_aliases.push(SymbolAlias {
                    alias_name: sv.clone(),
                    target_name: sym_name.to_string(),
                    linkage: None,
                    visibility: SymVisibility::Default,
                    is_symver: true,
                });
            }
        }
        for &prio in &da.ctors {
            let entry = InitFiniEntry {
                func_name: sym_name.to_string(),
                priority: prio,
            };
            if !book.ctors.contains(&entry) {
                book.ctors.push(entry);
            }
        }
        for &prio in &da.dtors {
            let entry = InitFiniEntry {
                func_name: sym_name.to_string(),
                priority: prio,
            };
            if !book.dtors.contains(&entry) {
                book.dtors.push(entry);
            }
        }
    };

    while i < n {
        let tk = tu.tokens.kinds[i];
        if tk == TokKind::Semi {
            i += 1;
            continue;
        }

        // Standalone top-level `__attribute__((__symver_pair__("orig", "ver")));` emitted by `gnu_norm`
        // for top-level `asm(".symver orig, ver");`.
        if let Some(after_attr) = crate::simd::is_gnu_attribute_at(tu.src, &tu.tokens, &tu.dyck, i)
            && after_attr < n
            && tu.tokens.kinds[after_attr] == TokKind::Semi
        {
            let da = crate::simd::scan_gnu_decl_attrs_in_range(
                tu.src,
                &tu.tokens,
                &tu.dyck,
                i,
                after_attr,
                0,
            )?;
            for (orig, ver) in da.symver_pairs {
                if !attr_book
                    .symbol_aliases
                    .iter()
                    .any(|a| a.is_symver && a.alias_name == ver && a.target_name == orig)
                {
                    attr_book.symbol_aliases.push(SymbolAlias {
                        alias_name: ver,
                        target_name: orig,
                        linkage: None,
                        visibility: SymVisibility::Default,
                        is_symver: true,
                    });
                }
            }
            i = after_attr + 1;
            continue;
        }

        // 00. Top-level C11/C23 `_Static_assert(cond[, "msg"]);` / `static_assert(cond[, "msg"]);`
        if tk == TokKind::Ident
            && matches!(tu.tokens.text(tu.src, i), "_Static_assert" | "static_assert")
        {
            i = crate::c99_ext::eval_c_static_assert_at(
                tu.src,
                &tu.tokens,
                &tu.dyck,
                i,
                n,
                types,
            )?;
            continue;
        }

        // 0. `typedef ...;`
        if tk == TokKind::KwTypedef {
            i = parse_typedef_decl(
                tu.src,
                &tu.tokens,
                &tu.dyck,
                i,
                n,
                types,
                &empty_subst,
                anon_counter,
                backend,
            )?;
            continue;
        }

        // 1a. Bare forward tag declaration: `struct Tag;`, `union Tag;`, or `enum Tag;`
        if matches!(tk, TokKind::KwStruct | TokKind::KwUnion | TokKind::KwEnum)
            && i + 2 < n
            && tu.tokens.kinds[i + 1] == TokKind::Ident
            && tu.tokens.kinds[i + 2] == TokKind::Semi
        {
            let tag = tu.tokens.text(tu.src, i + 1).to_string();
            match tk {
                TokKind::KwStruct => {
                    types.ensure_incomplete_struct(tag);
                }
                TokKind::KwUnion => {
                    types.ensure_incomplete_union(tag);
                }
                TokKind::KwEnum => {
                    types.register_enum_tag(tag);
                }
                _ => {}
            }
            i += 3;
            continue;
        }

        // 1b. `enum [attrs] [Name] [attrs] { ... } [attrs] [var [= init], ...];`
        if tk == TokKind::KwEnum && enum_head_has_inline_body(tu.src, &tu.tokens, &tu.dyck, i, n) {
            let (ety, after_brace) =
                parse_enum_def(tu.src, &tu.tokens, &tu.dyck, i, types)?;
            i = after_brace;
            if i < n && tu.tokens.kinds[i] == TokKind::Semi {
                i += 1;
                continue;
            }
            let mut semi = i;
            while semi < n && !(tu.tokens.kinds[semi] == TokKind::Semi && tu.dyck.depth[semi] == 0)
            {
                semi += 1;
            }
            if semi < n && semi > i {
                parse_globals_with_base(
                    tu.src,
                    &tu.tokens,
                    &tu.dyck,
                    i,
                    semi,
                    ety,
                    false,
                    GlobalStorage::parse(tu.src, &tu.tokens, &tu.dyck, i, semi, false)?,
                    None,
                    types,
                    globals,
                )?;
                i = semi + 1;
                continue;
            }
        }

        // 1c. `struct [attrs] [Name] [attrs] { ... } [attrs] [var [= init], ...];` or `union ...`
        if matches!(tk, TokKind::KwStruct | TokKind::KwUnion)
            && let Some((tag_opt, open_brace, agg_attrs, after_agg)) =
                try_match_agg_inline_def(tu.src, &tu.tokens, &tu.dyck, i, n, Some(types))?
        {
            let is_union = tk == TokKind::KwUnion;
            let sname = tag_opt.unwrap_or_else(|| {
                let id = *anon_counter;
                *anon_counter += 1;
                format!("__anon_top_{id}")
            });
            if is_union {
                types.ensure_incomplete_union(sname.clone());
            } else {
                types.ensure_incomplete_struct(sname.clone());
            }
            let mut members = parse_aggregate_members(
                tu.src,
                &tu.tokens,
                &tu.dyck,
                open_brace,
                types,
                &empty_subst,
                anon_counter,
                backend,
            )?;
            prepend_agg_layout_attrs(&agg_attrs, &mut members);
            let agg_tid = if is_union {
                types.register_union_with_members(sname, members)
            } else {
                types.register_struct_with_members(sname, members, backend)
            };
            apply_transparent_union(
                tu.src, &tu.tokens, &tu.dyck, i, after_agg, agg_tid, false, types,
            )?;
            i = after_agg;
            if i < n && tu.tokens.kinds[i] == TokKind::Semi {
                i += 1;
                continue;
            }
            let mut semi = i;
            while semi < n && !(tu.tokens.kinds[semi] == TokKind::Semi && tu.dyck.depth[semi] == 0)
            {
                semi += 1;
            }
            if semi < n && semi > i {
                parse_globals_with_base(
                    tu.src,
                    &tu.tokens,
                    &tu.dyck,
                    i,
                    semi,
                    agg_tid,
                    false,
                    GlobalStorage::parse(tu.src, &tu.tokens, &tu.dyck, i, semi, false)?,
                    None,
                    types,
                    globals,
                )?;
                i = semi + 1;
            }
            continue;
        }

        // 2. `template < typename T, ... > ...`
        if tk == TokKind::KwTemplate {
            i += 1;
            if i >= n || tu.tokens.kinds[i] != TokKind::Lt {
                return Err("expected `<` after `template`".to_string());
            }
            i += 1;
            let mut type_params = Vec::new();
            while i < n && tu.tokens.kinds[i] != TokKind::Gt {
                if matches!(tu.tokens.kinds[i], TokKind::KwTypename | TokKind::KwClass) {
                    i += 1;
                    if i < n && tu.tokens.kinds[i] == TokKind::Ident {
                        type_params.push(tu.tokens.text(&tu.src, i).to_string());
                        i += 1;
                    }
                } else if tu.tokens.kinds[i] == TokKind::Comma {
                    i += 1;
                } else {
                    return Err("unexpected token in template parameter list".to_string());
                }
            }
            if i >= n || tu.tokens.kinds[i] != TokKind::Gt {
                return Err("unclosed template `<...>` parameter list".to_string());
            }
            i += 1; // past `>`

            let (exec_space, is_static, _has_extern, _has_inline, _is_constant, after_quals) =
                parse_qualifiers(tu.src, &tu.tokens, &tu.dyck, i);
            i = after_quals;

            // Find function name + `(`
            let mut lparen = i;
            while lparen < n && tu.tokens.kinds[lparen] != TokKind::LParen {
                lparen += 1;
            }
            if lparen >= n || lparen == i {
                return Err("malformed template function header".to_string());
            }
            let name_tok = lparen - 1;
            let name = tu.tokens.text(&tu.src, name_tok).to_string();
            let ret_range = (i, name_tok);
            let rparen = tu.dyck.match_idx[lparen] as usize;
            let body_brace = rparen + 1;
            if body_brace >= n || tu.tokens.kinds[body_brace] != TokKind::LBrace {
                return Err(format!("template `{name}` must have a `{{...}}` body"));
            }
            let end_brace = tu.dyck.match_idx[body_brace] as usize;

            if !template_by_name.contains_key(&name) {
                let id = templates.len() as u32;
                template_by_name.insert(name.clone(), id);
                templates.push(TemplateBlueprint {
                    name,
                    type_params,
                    exec_space,
                    is_static,
                    tu_idx,
                    ret_tok_range: ret_range,
                    params_paren_tok: lparen,
                    body_brace_tok: body_brace,
                });
            }
            // Jump past the entire template body in O(1) via Pass 2 `match_idx`!
            i = end_brace + 1;
            continue;
        }

        // 3. Top-level CUDA `__constant__` variable, concrete function, `extern` prototype, OR
        //    top-level global variable!
        let decl_full_start = i;
        let (exec_space, is_static, has_extern, has_inline, is_constant, after_quals) =
            parse_qualifiers(tu.src, &tu.tokens, &tu.dyck, i);
        let linkage = if is_static {
            SymLinkage::Local
        } else {
            SymLinkage::Global
        };
        let lead_decl_attrs = crate::simd::scan_gnu_decl_attrs_in_range_with_types(
            tu.src,
            &tu.tokens,
            &tu.dyck,
            decl_full_start,
            after_quals,
            0,
            Some(types),
        )?;
        i = after_quals;
        if i >= n {
            break;
        }

        if is_constant {
            let mut semi = i;
            let base_d = tu.dyck.depth[i];
            while semi < n && !(tu.tokens.kinds[semi] == TokKind::Semi && tu.dyck.depth[semi] == base_d) {
                semi += 1;
            }
            if semi >= n {
                return Err("expected `;` after `__constant__` declaration".to_string());
            }
            let cvar = parse_top_level_constant_var(
                tu.src,
                &tu.tokens,
                &tu.dyck,
                i,
                semi,
                linkage,
                has_extern,
                lead_decl_attrs.aligned,
                types,
            )?;
            if let Some(&existing_idx) = constant_var_by_name.get(&cvar.name) {
                if constant_vars[existing_idx as usize].is_extern && !cvar.is_extern {
                    constant_vars[existing_idx as usize] = cvar;
                }
            } else {
                let id = constant_vars.len() as u32;
                constant_var_by_name.insert(cvar.name.clone(), id);
                constant_vars.push(cvar);
            }
            i = semi + 1;
            continue;
        }

        // Also support `[static|extern] [const|volatile] struct/union/enum [Tag] { ... } g_var [= ...], ...;` at top level!
        let mut agg_kw = i;
        let mut base_is_const = false;
        while agg_kw < n
            && (matches!(tu.tokens.kinds[agg_kw], TokKind::KwConst | TokKind::KwVolatile
                | TokKind::KwStatic | TokKind::KwExtern)
                || is_tls_specifier(tu.src, &tu.tokens, agg_kw))
        {
            if tu.tokens.kinds[agg_kw] == TokKind::KwConst {
                base_is_const = true;
            }
            agg_kw += 1;
        }
        if agg_kw < n
            && tu.tokens.kinds[agg_kw] == TokKind::KwEnum
            && enum_head_has_inline_body(tu.src, &tu.tokens, &tu.dyck, agg_kw, n)
        {
            let (ety, after_brace) =
                parse_enum_def(tu.src, &tu.tokens, &tu.dyck, agg_kw, types)?;
            let mut semi = after_brace;
            while semi < n && !(tu.tokens.kinds[semi] == TokKind::Semi && tu.dyck.depth[semi] == 0)
            {
                semi += 1;
            }
            if semi > after_brace && semi < n {
                parse_globals_with_base(
                    tu.src,
                    &tu.tokens,
                    &tu.dyck,
                    after_brace,
                    semi,
                    ety,
                    base_is_const,
                    GlobalStorage::parse(tu.src, &tu.tokens, &tu.dyck, decl_full_start, semi, false)?,
                    lead_decl_attrs.aligned,
                    types,
                    globals,
                )?;
            }
            i = (semi + 1).min(n);
            continue;
        }
        if agg_kw < n
            && matches!(tu.tokens.kinds[agg_kw], TokKind::KwStruct | TokKind::KwUnion)
            && let Some((tag_opt, open_brace, mut agg_attrs, after_agg)) =
                try_match_agg_inline_def(tu.src, &tu.tokens, &tu.dyck, agg_kw, n, Some(types))?
        {
            let is_union = tu.tokens.kinds[agg_kw] == TokKind::KwUnion;
            let tag_name = tag_opt.unwrap_or_else(|| {
                let id = *anon_counter;
                *anon_counter += 1;
                format!("__anon_top_{id}")
            });
            let mut semi = after_agg;
            while semi < n && !(tu.tokens.kinds[semi] == TokKind::Semi && tu.dyck.depth[semi] == 0)
            {
                semi += 1;
            }
            if after_agg == semi {
                agg_attrs.is_packed |= lead_decl_attrs.is_packed;
                if let Some(la) = lead_decl_attrs.aligned {
                    agg_attrs.aligned = Some(agg_attrs.aligned.unwrap_or(1).max(la));
                }
            }
            if is_union {
                types.ensure_incomplete_union(tag_name.clone());
            } else {
                types.ensure_incomplete_struct(tag_name.clone());
            }
            let mut members = parse_aggregate_members(
                tu.src,
                &tu.tokens,
                &tu.dyck,
                open_brace,
                types,
                &empty_subst,
                anon_counter,
                backend,
            )?;
            prepend_agg_layout_attrs(&agg_attrs, &mut members);
            let agg_tid = if is_union {
                types.register_union_with_members(tag_name, members)
            } else {
                types.register_struct_with_members(tag_name, members, backend)
            };
            apply_transparent_union(
                tu.src,
                &tu.tokens,
                &tu.dyck,
                decl_full_start,
                after_agg,
                agg_tid,
                false,
                types,
            )?;
            if semi > after_agg && semi < n {
                parse_globals_with_base(
                    tu.src,
                    &tu.tokens,
                    &tu.dyck,
                    after_agg,
                    semi,
                    agg_tid,
                    base_is_const,
                    GlobalStorage::parse(tu.src, &tu.tokens, &tu.dyck, decl_full_start, semi, false)?,
                    lead_decl_attrs.aligned,
                    types,
                    globals,
                )?;
            }
            i = (semi + 1).min(n);
            continue;
        }

        // Check for GNU `extern __typeof(fn_name) alias_name __attribute__((alias("fn_name"), ...));`
        // (e.g. `numactl`'s `make_internal_alias(numa_pagesize)` where `typeof(fn)` is a function
        // type without a trailing `(params)` list!).
        if tu.tokens.kinds[i] == TokKind::Ident
            && matches!(tu.tokens.text(tu.src, i), "typeof" | "__typeof" | "__typeof__")
            && i + 4 < n
            && tu.tokens.kinds[i + 1] == TokKind::LParen
        {
            let typeof_rp = tu.dyck.match_idx[i + 1] as usize;
            if i + 3 == typeof_rp && tu.tokens.kinds[i + 2] == TokKind::Ident {
                let target_ident = tu.tokens.text(tu.src, i + 2);
                if let Some(target_rf_idx) = raw_funcs.iter().position(|rf| rf.name == target_ident)
                {
                    let mut cur_t = typeof_rp + 1;
                    while cur_t < n
                        && let Some(after_a) =
                            crate::simd::is_gnu_attribute_at(tu.src, &tu.tokens, &tu.dyck, cur_t)
                    {
                        cur_t = after_a;
                    }
                    if cur_t < n && tu.tokens.kinds[cur_t] == TokKind::Ident {
                        let new_fn_name = tu.tokens.text(tu.src, cur_t).to_string();
                        let mut semi = cur_t + 1;
                        while semi < n
                            && let Some(after_a) =
                                crate::simd::is_gnu_attribute_at(tu.src, &tu.tokens, &tu.dyck, semi)
                        {
                            semi = after_a;
                        }
                        if semi < n && tu.tokens.kinds[semi] == TokKind::Semi {
                            let da = crate::simd::scan_gnu_decl_attrs_in_range(
                                tu.src,
                                &tu.tokens,
                                &tu.dyck,
                                decl_full_start,
                                semi,
                                0,
                            )?;
                            record_decl_attrs(&new_fn_name, linkage, &da, attr_book);
                            if let Some(&rty) = types.func_ret_types.get(target_ident) {
                                types.func_ret_types.insert(new_fn_name.clone(), rty);
                            }
                            let trf = &raw_funcs[target_rf_idx];
                            let cloned_span = RawFuncSpan {
                                tu_idx: trf.tu_idx,
                                name: new_fn_name,
                                exec_space: trf.exec_space,
                                linkage,
                                is_gnu_inline: false,
                                decl_tok_start: decl_full_start,
                                decl_tok_end: semi + 1,
                                ret_tok_range: trf.ret_tok_range,
                                params_paren_tok: trf.params_paren_tok,
                                body_brace_tok: None,
                            };
                            raw_funcs.push(cloned_span);
                            i = semi + 1;
                            continue;
                        }
                    }
                }
            }
        }

        // Scan forward at top-level depth (`depth == 0`) to distinguish a function from a global variable!
        let mut first_top_lparen = None;
        let mut has_top_assign = false;
        let mut top_end = i;
        while top_end < n {
            if tu.dyck.depth[top_end] == 0 {
                // Skip GNU `__attribute__((...))`, `[[...]]`, and `_Alignas(...)` so their `(` is
                // never mistaken for a function parameter list!
                if let Some(after_attr) =
                    crate::simd::is_gnu_attribute_at(tu.src, &tu.tokens, &tu.dyck, top_end)
                        .or_else(|| crate::simd::is_bracket_attribute_at(&tu.tokens, &tu.dyck, top_end))
                        .or_else(|| crate::simd::is_c11_alignas_at(tu.src, &tu.tokens, &tu.dyck, top_end))
                {
                    top_end = after_attr;
                    continue;
                }
                // Skip `typeof(...)` / `__typeof__(...)` / `__typeof(...)` type-specifier parentheses!
                if tu.tokens.kinds[top_end] == TokKind::Ident
                    && matches!(
                        tu.tokens.text(tu.src, top_end),
                        "typeof" | "__typeof" | "__typeof__"
                    )
                    && top_end + 1 < n
                    && tu.tokens.kinds[top_end + 1] == TokKind::LParen
                {
                    let rp = tu.dyck.match_idx[top_end + 1] as usize;
                    top_end = rp + 1;
                    continue;
                }
                match tu.tokens.kinds[top_end] {
                    TokKind::LParen if first_top_lparen.is_none() => {
                        first_top_lparen = Some(top_end);
                    }
                    TokKind::Assign => {
                        has_top_assign = true;
                    }
                    TokKind::Semi => break,
                    TokKind::LBrace if !has_top_assign => break,
                    _ => {}
                }
            }
            top_end += 1;
        }
        if top_end >= n {
            break;
        }

        let is_fn_ptr_var = first_top_lparen
            .map(|lp| lp + 1 < n && tu.tokens.kinds[lp + 1] == TokKind::Star)
            .unwrap_or(false);
        let is_global_var = has_top_assign
            || first_top_lparen.is_none()
            || is_fn_ptr_var;

        let storage = GlobalStorage::parse(
            tu.src, &tu.tokens, &tu.dyck, decl_full_start, top_end, false,
        )?;
        if is_global_var {
            if tu.tokens.kinds[top_end] != TokKind::Semi {
                return Err("expected `;` after global variable declaration".to_string());
            }
            let prev_g_len = globals.len();
            let da = crate::simd::scan_gnu_decl_attrs_in_range_with_types(
                tu.src,
                &tu.tokens,
                &tu.dyck,
                decl_full_start,
                top_end,
                0,
                Some(types),
            )?;
            parse_top_level_global(
                tu.src,
                &tu.tokens,
                &tu.dyck,
                i,
                top_end,
                storage,
                da.aligned,
                types,
                globals,
            )?;
            for g in &globals[prev_g_len..] {
                record_decl_attrs(&g.name, g.linkage, &da, attr_book);
            }
            i = top_end + 1;
            continue;
        }

        if storage.is_tls {
            return Err("thread-local storage is only valid on objects, not functions".into());
        }
        let first_lp = first_top_lparen.unwrap();
        // Support both `RetType fn_name(Params...)` AND macro-guarded parenthesized
        // function declarator names `RetType (fn_name)(Params...)`!
        let (name_tok, ret_range, lparen) = if first_lp + 3 < n
            && tu.tokens.kinds[first_lp + 1] == TokKind::Ident
            && tu.dyck.match_idx[first_lp] as usize == first_lp + 2
            && tu.tokens.kinds[first_lp + 3] == TokKind::LParen
        {
            (first_lp + 1, (i, first_lp), first_lp + 3)
        } else {
            (first_lp - 1, (i, first_lp - 1), first_lp)
        };
        let name = tu.tokens.text(&tu.src, name_tok).to_string();
        if let Some(rspec) = global_base_spec(
            tu.src,
            &tu.tokens,
            &tu.dyck,
            ret_range.0,
            ret_range.1,
            &types.known_struct_names(),
        ) && let Ok(rty) = types.resolve_parsed_type(&rspec, &empty_subst)
        {
            types.func_ret_types.insert(name.clone(), rty);
        }
        let rparen = tu.dyck.match_idx[lparen] as usize;
        let mut after_params = rparen + 1;
        while let Some(after_attr) =
            crate::simd::is_gnu_attribute_at(tu.src, &tu.tokens, &tu.dyck, after_params)
        {
            after_params = after_attr;
        }
        let da = crate::simd::scan_gnu_decl_attrs_in_range(
            tu.src,
            &tu.tokens,
            &tu.dyck,
            decl_full_start,
            after_params,
            0,
        )?;
        // Storage and function specifiers can follow the type (`T static inline f`).
        // C11 6.2.2p4-5: `extern` and declarations without a storage
        // class both inherit a visible earlier `static` declaration.
        if storage.linkage == SymLinkage::Local {
            internal_functions.insert(tu.tokens.text(tu.src, name_tok));
        }
        let linkage = if internal_functions.contains(name.as_str()) {
            SymLinkage::Local
        } else {
            SymLinkage::Global
        };
        record_decl_attrs(&name, linkage, &da, attr_book);
        let inline = has_inline
            || (i..ret_range.1).any(|k| {
                tu.dyck.depth[k] == 0
                    && matches!(
                        tu.tokens.text(tu.src, k),
                        "inline" | "__inline" | "__inline__"
                    )
            });
        let is_gnu_inline =
            da.is_gnu_inline && storage.has_extern && linkage != SymLinkage::Local && inline;
        // GNU inline fallbacks, like static inline definitions, must survive
        // the HIR reference check (a shadowing parameter is not a use).
        if is_gnu_inline
            || (inline && linkage == SymLinkage::Local && exec_space == ExecSpace::Host)
        {
            attr_book.inline_locals.insert(name.clone());
        }
        // `used` can be on an earlier prototype. Only look inside declaration
        // attributes, not parameter names or other identifiers called `used`.
        for k in decl_full_start..after_params {
            if tu.dyck.depth[k] == 0
                && let Some(end) = crate::simd::is_gnu_attribute_at(tu.src, &tu.tokens, &tu.dyck, k)
                    .or_else(|| crate::simd::is_bracket_attribute_at(&tu.tokens, &tu.dyck, k))
                && (k..end).any(|j| matches!(tu.tokens.text(tu.src, j), "used" | "__used__"))
            {
                attr_book.used.insert(name.clone());
            }
        }
        if after_params < n && tu.tokens.kinds[after_params] == TokKind::LBrace {
            let lbrace = after_params;
            let rbrace = tu.dyck.match_idx[lbrace] as usize;
            raw_funcs.push(RawFuncSpan {
                tu_idx,
                name,
                exec_space,
                linkage,
                is_gnu_inline,
                decl_tok_start: decl_full_start,
                decl_tok_end: rbrace + 1,
                ret_tok_range: ret_range,
                params_paren_tok: lparen,
                body_brace_tok: Some(lbrace),
            });
            // O(1) jump over function body!
            i = rbrace + 1;
        } else if after_params < n && tu.tokens.kinds[after_params] == TokKind::Semi {
            raw_funcs.push(RawFuncSpan {
                tu_idx,
                name,
                exec_space,
                linkage,
                is_gnu_inline: false,
                decl_tok_start: decl_full_start,
                decl_tok_end: after_params + 1,
                ret_tok_range: ret_range,
                params_paren_tok: lparen,
                body_brace_tok: None,
            });
            i = after_params + 1;
        } else {
            return Err(format!("expected `{{` or `;` after `{name}(...)`"));
        }
    }

    Ok(())
}

/// Parse leading storage / execution-space qualifiers, returning
/// `(exec_space, is_static, has_extern, has_inline, is_constant, next_token)`.
fn parse_qualifiers(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    mut i: usize,
) -> (ExecSpace, bool, bool, bool, bool, usize) {
    let n = tokens.len();
    let mut has_host = false;
    let mut has_device = false;
    let mut has_global = false;
    let mut is_static = false;
    let mut has_extern = false;
    let mut has_inline = false;
    let mut is_constant = false;
    let mut first_kept_const: Option<usize> = None;
    while i < n {
        if let Some(after_attr) = crate::simd::is_gnu_attribute_at(src, tokens, dyck, i)
            .or_else(|| crate::simd::is_bracket_attribute_at(tokens, dyck, i))
            .or_else(|| crate::simd::is_c11_alignas_at(src, tokens, dyck, i))
        {
            i = after_attr;
            continue;
        }
        match tokens.kinds[i] {
            TokKind::Ident if tokens.text(src, i) == "__extension__" => {
                i += 1;
            }
            TokKind::Ident if is_tls_specifier(src, tokens, i) => i += 1,
            TokKind::KwConst => {
                if first_kept_const.is_none() {
                    first_kept_const = Some(i);
                }
                i += 1;
            }
            TokKind::KwExtern => {
                has_extern = true;
                i += 1;
                // Skip optional `"C"` in `extern "C" ...`
                if i < n && tokens.kinds[i] == TokKind::StringLit {
                    i += 1;
                }
            }
            TokKind::KwStatic => {
                is_static = true;
                i += 1;
            }
            TokKind::KwVolatile => {
                // `inline` / `volatile` / `restrict`
                if matches!(tokens.text(src, i), "inline" | "__inline" | "__inline__") {
                    has_inline = true;
                }
                i += 1;
            }
            TokKind::KwHost => {
                has_host = true;
                i += 1;
            }
            TokKind::KwDevice => {
                has_device = true;
                i += 1;
            }
            TokKind::KwGlobal => {
                has_global = true;
                i += 1;
            }
            TokKind::KwConstant => {
                is_constant = true;
                i += 1;
            }
            _ => break,
        }
    }
    let next_tok = first_kept_const.unwrap_or(i);
    let space = if has_global {
        ExecSpace::GlobalKernel
    } else if has_host && has_device {
        ExecSpace::HostDevice
    } else if has_device {
        ExecSpace::Device
    } else {
        ExecSpace::Host
    };
    (space, is_static, has_extern, has_inline, is_constant, next_tok)
}

#[allow(clippy::too_many_arguments)]
fn parse_top_level_constant_var(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    semi: usize,
    linkage: SymLinkage,
    is_extern: bool,
    lead_align: Option<u32>,
    types: &mut HirTypeTable,
) -> Result<HirConstantVar, String> {
    let base_d = dyck.depth[start];
    let cvar_attrs = crate::simd::scan_gnu_decl_attrs_in_range_with_types(
        src,
        tokens,
        dyck,
        start,
        semi,
        base_d,
        Some(types),
    )?;
    let mut eq_pos = None;
    for k in start..semi {
        if dyck.depth[k] == base_d && tokens.kinds[k] == TokKind::Assign {
            eq_pos = Some(k);
            break;
        }
    }
    let decl_end = eq_pos.unwrap_or(semi);
    let known = types.known_struct_names();
    let empty_subst = FxHashMap::default();

    let (name, elem_ty, is_array, count) = if decl_end >= start + 3
        && tokens.kinds[decl_end - 1] == TokKind::RBracket
    {
        let open_br = dyck.match_idx[decl_end - 1] as usize;
        if open_br <= start + 1 || tokens.kinds[open_br - 1] != TokKind::Ident {
            return Err("malformed `__constant__` array declarator".to_string());
        }
        let name_tok = open_br - 1;
        let vname = tokens.text(src, name_tok).to_string();
        let tspec = try_parse_type_slice(src, tokens, start, name_tok, &known)
            .ok_or_else(|| format!("invalid type on `__constant__` variable `{vname}`"))?;
        let ety = types.resolve_parsed_type(&tspec, &empty_subst)?;
        let cnt = if open_br + 1 == decl_end - 1 {
            // Unsized `__constant__ T arr[] = { ... };` deduced from initializer count
            0u32
        } else {
            if open_br + 2 != decl_end - 1 || tokens.kinds[open_br + 1] != TokKind::IntLit {
                return Err(format!(
                    "expected integer constant array bound on `__constant__` `{vname}`"
                ));
            }
            crate::expr_ansv::parse_int_literal(tokens.text(src, open_br + 1))?.bits as u32
        };
        (vname, ety, true, cnt)
    } else {
        if decl_end <= start + 1 || tokens.kinds[decl_end - 1] != TokKind::Ident {
            return Err("malformed `__constant__` variable declarator".to_string());
        }
        let name_tok = decl_end - 1;
        let vname = tokens.text(src, name_tok).to_string();
        let tspec = try_parse_type_slice(src, tokens, start, name_tok, &known)
            .ok_or_else(|| format!("invalid type on `__constant__` variable `{vname}`"))?;
        let ety = types.resolve_parsed_type(&tspec, &empty_subst)?;
        (vname, ety, false, 1)
    };

    let elem_sz = types.size_of(elem_ty).max(1);
    let align = types
        .align_of(elem_ty)
        .max(4)
        .max(lead_align.unwrap_or(1))
        .max(cvar_attrs.aligned.unwrap_or(1));
    let mut final_count = count;
    let init_bytes = if let Some(eq) = eq_pos {
        let mut bytes = Vec::new();
        let (is, ie) = if eq + 1 < semi && tokens.kinds[eq + 1] == TokKind::LBrace {
            let close_b = dyck.match_idx[eq + 1] as usize;
            (eq + 2, close_b)
        } else {
            (eq + 1, semi)
        };
        let mut cur = is;
        let mut elems_seen = 0u32;
        while cur < ie {
            let mut neg = false;
            if tokens.kinds[cur] == TokKind::Minus {
                neg = true;
                cur += 1;
            } else if tokens.kinds[cur] == TokKind::Plus {
                cur += 1;
            }
            if cur >= ie {
                break;
            }
            match (elem_ty, tokens.kinds[cur]) {
                (HirTypeTable::F32, TokKind::FloatLit) => {
                    let raw = tokens.text(src, cur).trim_end_matches(['f', 'F']);
                    let mut fv: f32 = raw
                        .parse()
                        .map_err(|e| format!("invalid float in `__constant__` init: {e}"))?;
                    if neg {
                        fv = -fv;
                    }
                    bytes.extend_from_slice(&fv.to_le_bytes());
                }
                (HirTypeTable::F32, TokKind::IntLit) => {
                    let iv = crate::expr_ansv::parse_int_literal(tokens.text(src, cur))?.bits as i64;
                    let fv = if neg { -(iv as f32) } else { iv as f32 };
                    bytes.extend_from_slice(&fv.to_le_bytes());
                }
                (HirTypeTable::F64, TokKind::FloatLit) => {
                    let raw = tokens.text(src, cur).trim_end_matches(['f', 'F', 'l', 'L']);
                    let mut dv: f64 = raw
                        .parse()
                        .map_err(|e| format!("invalid double in `__constant__` init: {e}"))?;
                    if neg {
                        dv = -dv;
                    }
                    bytes.extend_from_slice(&dv.to_le_bytes());
                }
                (HirTypeTable::F64, TokKind::IntLit) => {
                    let iv = crate::expr_ansv::parse_int_literal(tokens.text(src, cur))?.bits as i64;
                    let dv = if neg { -(iv as f64) } else { iv as f64 };
                    bytes.extend_from_slice(&dv.to_le_bytes());
                }
                (_, TokKind::IntLit) => {
                    let raw_bits = crate::expr_ansv::parse_int_literal(tokens.text(src, cur))?.bits as i64;
                    let iv = if neg { raw_bits.wrapping_neg() } else { raw_bits };
                    match elem_sz {
                        1 => bytes.push(iv as u8),
                        2 => bytes.extend_from_slice(&(iv as i16).to_le_bytes()),
                        4 => bytes.extend_from_slice(&(iv as i32).to_le_bytes()),
                        8 => bytes.extend_from_slice(&iv.to_le_bytes()),
                        _ => return Err("unsupported `__constant__` initializer element width".to_string()),
                    }
                }
                _ => {
                    return Err(format!(
                        "unsupported token {:?} in `__constant__` initializer for `{name}`",
                        tokens.kinds[cur]
                    ))
                }
            }
            elems_seen += 1;
            cur += 1;
            if cur < ie && tokens.kinds[cur] == TokKind::Comma {
                cur += 1;
            }
        }
        if final_count == 0 {
            final_count = elems_seen.max(1);
        }
        let target_bytes = (final_count * elem_sz) as usize;
        if bytes.len() < target_bytes {
            bytes.resize(target_bytes, 0);
        }
        Some(bytes)
    } else {
        if final_count == 0 {
            final_count = 1;
        }
        None
    };

    let byte_size = (final_count.max(1)) * elem_sz;
    let var_ty = if is_array {
        types.intern_ptr(elem_ty)
    } else {
        elem_ty
    };

    Ok(HirConstantVar {
        name,
        elem_ty,
        var_ty,
        is_array,
        byte_size,
        align,
        linkage,
        is_extern,
        init_bytes,
    })
}

pub(crate) fn parse_param_list(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    lparen: usize,
    types: &mut HirTypeTable,
    type_subst: &FxHashMap<String, TypeId>,
) -> Result<(Vec<(String, TypeId)>, bool), String> {
    let rparen = dyck.match_idx[lparen] as usize;
    if lparen + 1 == rparen
        || (lparen + 2 == rparen && tokens.kinds[lparen + 1] == TokKind::KwVoid)
    {
        return Ok((Vec::new(), false));
    }

    let mut params = Vec::new();
    let mut variadic = false;
    let mut seg_start = lparen + 1;
    let d_inner = dyck.depth[lparen] + 1;
    let mut i = seg_start;
    while i <= rparen {
        let is_sep = i == rparen || (tokens.kinds[i] == TokKind::Comma && dyck.depth[i] == d_inner);
        if is_sep {
            if i <= seg_start {
                return Err("empty parameter in parameter list".to_string());
            }
            if seg_start + 1 == i && tokens.kinds[seg_start] == TokKind::Ellipsis {
                variadic = true;
            } else if let Some((pname, pty)) = parse_c99_param_declarator(
                src,
                tokens,
                dyck,
                seg_start,
                i,
                params.len(),
                types,
                type_subst,
            )? {
                params.push((pname, pty));
            } else {
                let pname = tokens.text(src, i - 1);
                return Err(format!("invalid type for parameter `{pname}`"));
            }
            seg_start = i + 1;
        }
        i += 1;
    }
    Ok((params, variadic))
}

struct LoweringCtx<'a, B: ComputeBackend> {
    fn_name: &'a str,
    types: &'a mut HirTypeTable,
    tus: &'a [ParsedTu<'a>],
    templates: &'a [TemplateBlueprint],
    template_by_name: &'a FxHashMap<String, u32>,
    known_template_names: &'a [String],
    global_tys: &'a FxHashMap<String, TypeId>,
    constant_vars: &'a [HirConstantVar],
    constant_var_by_name: &'a FxHashMap<String, u32>,
    base_func_sigs: &'a FxHashMap<String, (TypeId, Vec<TypeId>, ExecSpace, bool)>,
    extra_func_sigs: &'a mut FxHashMap<String, (TypeId, Vec<TypeId>, ExecSpace, bool)>,
    rodata_strings: &'a mut Vec<String>,
    local_static_globals: &'a mut Vec<HirGlobalVar>,
    instantiation_requests: &'a mut Vec<InstantiationKey>,
    total_template_calls: &'a mut usize,
    has_cuda_launches: &'a mut bool,
    auto_externs: &'a mut Vec<HirExternFunc>,
    backend: &'a B,
}

impl<'a, B: ComputeBackend> LoweringCtx<'a, B> {
    #[inline]
    fn get_func_sig(&self, name: &str) -> Option<&(TypeId, Vec<TypeId>, ExecSpace, bool)> {
        self.base_func_sigs
            .get(name)
            .or_else(|| self.extra_func_sigs.get(name))
    }
}

/// First ordinal of function-local anonymous aggregate names (file scope counts up from 0).
const LOCAL_ANON_COUNTER_BASE: u32 = 0x4000_0000;

struct ActiveSwitch {
    cases: Vec<(i64, u32)>,
    default_offset: Option<u32>,
}

#[derive(Clone, Copy)]
enum RuntimeInitPlace {
    Typed { ty: TypeId, byte_off: u32 },
    Bitfield {
        sid: StructId,
        bf_idx: u16,
        struct_byte_off: u32,
    },
}

struct FuncBuilder<'a, 'b, B: ComputeBackend> {
    src: &'a str,
    tokens: &'a TokTable,
    dyck: &'a DyckTree,
    type_subst: &'a FxHashMap<String, TypeId>,
    known_types: Vec<String>,
    ctx: &'a mut LoweringCtx<'b, B>,
    exec_space: ExecSpace,
    ret_ty: TypeId,
    sret_sym: Option<HirSymId>,
    symbols: Vec<HirSymbol>,
    ops: Vec<HirOp>,
    call_args: Vec<HirOpId>,
    stmts: Vec<HirStmt>,
    block_items: Vec<HirStmtId>,
    /// Function-scope `goto` labels: name -> (label id, defined by a `name:` statement yet?).
    labels: FxHashMap<String, (u32, bool)>,
    synth_label_counter: u32,
    active_switches: Vec<ActiveSwitch>,
    inline_asms: Vec<HirInlineAsm>,
    pending_pre_stmts: Vec<HirStmtId>,
    /// Flat scope + AST node parent forest fed into Pass 4 Tarjan-Vishkin Euler-tour scan!
    ast_parents: Vec<u32>,
    ast_is_scope: Vec<bool>,
    scope_decls: Vec<FxHashMap<String, HirSymId>>,
    local_static_scopes: Vec<FxHashMap<String, (String, TypeId)>>,
    /// Function-entry heap pointer slots (`void *`) allocated for local 1-D C99 VLAs (`> 1024 B` fallback).
    vla_entry_heap_syms: Vec<HirSymId>,
    /// Function-scoped `__builtin_alloca` state: `(head_ptr_sym, inline_arena_sym, arena_offset_sym)`.
    alloca_state_syms: Option<(HirSymId, HirSymId, HirSymId)>,
    /// Maps a VLA's local pointer symbol `HirSymId` (`T *`) to its runtime byte-size symbol (`size_t`) for `sizeof(vla)` and `&vla`.
    vla_byte_sizes: FxHashMap<HirSymId, HirSymId>,
    local_anon_counter: u32,
    local_static_counter: u32,
}

impl<'a, 'b, B: ComputeBackend> FuncBuilder<'a, 'b, B> {

    fn push_scope(&mut self, parent_scope: Option<HirScopeId>) -> HirScopeId {
        let id = HirScopeId(self.ast_parents.len() as u32);
        self.ast_parents
            .push(parent_scope.map(|s| s.0).unwrap_or(NO_NODE));
        self.ast_is_scope.push(true);
        self.scope_decls.push(FxHashMap::default());
        self.local_static_scopes.push(FxHashMap::default());
        id
    }

    fn push_ast_leaf(&mut self, enclosing_scope: HirScopeId) -> u32 {
        let id = self.ast_parents.len() as u32;
        self.ast_parents.push(enclosing_scope.0);
        self.ast_is_scope.push(false);
        self.scope_decls.push(FxHashMap::default());
        self.local_static_scopes.push(FxHashMap::default());
        id
    }

    fn alloc_synth_label(&mut self) -> u32 {
        // Reserve IDs starting at `1 << 20` so synthetic `case`/`default` labels never collide
        // with user `goto` label IDs `0, 1, 2, ...` allocated via `self.labels.len()`.
        let id = (1u32 << 20) + self.synth_label_counter;
        self.synth_label_counter += 1;
        id
    }

    fn declare_sym(
        &mut self,
        name: String,
        ty: TypeId,
        scope: HirScopeId,
        is_param: bool,
    ) -> HirSymId {
        self.declare_sym_with_storage(name, ty, scope, is_param, HirVarStorage::Auto)
    }

    fn declare_sym_with_storage(
        &mut self,
        name: String,
        ty: TypeId,
        scope: HirScopeId,
        is_param: bool,
        storage: HirVarStorage,
    ) -> HirSymId {
        let sym = HirSymId(self.symbols.len() as u32);
        self.symbols.push(HirSymbol {
            name: name.clone(),
            ty,
            scope,
            is_param,
            address_taken: false,
            storage,
        });
        if !name.is_empty() {
            self.ctx.types.bind_tls_layout(&name, None, true);
            self.ctx.types.value_sym_types.insert(name.clone(), ty);
            self.scope_decls[scope.0 as usize].insert(name, sym);
        }
        sym
    }

    fn register_local_static_var(
        &mut self,
        orig_name: String,
        mangled_name: String,
        ty: TypeId,
        scope: HirScopeId,
    ) {
        self.ctx.types.value_sym_types.insert(orig_name.clone(), ty);
        self.ctx
            .types
            .value_sym_types
            .insert(mangled_name.clone(), ty);
        self.local_static_scopes[scope.0 as usize].insert(orig_name, (mangled_name, ty));
    }

    fn collect_visible_local_statics(
        &self,
        mut scope: HirScopeId,
    ) -> FxHashMap<String, (String, TypeId)> {
        let mut out = FxHashMap::default();
        loop {
            for (orig, pair) in &self.local_static_scopes[scope.0 as usize] {
                out.entry(orig.clone()).or_insert_with(|| pair.clone());
            }
            let p = self.ast_parents[scope.0 as usize];
            if p == NO_NODE {
                break;
            }
            scope = HirScopeId(p);
        }
        out
    }

    fn ensure_host_libc_alloc_externs(&mut self) {
        let void_pty = self.ctx.types.intern_ptr(HirTypeTable::VOID);
        if !self.ctx.base_func_sigs.contains_key("malloc")
            && !self.ctx.extra_func_sigs.contains_key("malloc")
        {
            self.ctx.extra_func_sigs.insert(
                "malloc".to_string(),
                (void_pty, vec![HirTypeTable::U64], ExecSpace::Host, false),
            );
            self.ctx.auto_externs.push(HirExternFunc {
                name: "malloc".to_string(),
                exec_space: ExecSpace::Host,
                ret_ty: void_pty,
                param_tys: vec![HirTypeTable::U64],
                variadic: false,
            });
        }
        if !self.ctx.base_func_sigs.contains_key("free")
            && !self.ctx.extra_func_sigs.contains_key("free")
        {
            self.ctx.extra_func_sigs.insert(
                "free".to_string(),
                (HirTypeTable::VOID, vec![void_pty], ExecSpace::Host, false),
            );
            self.ctx.auto_externs.push(HirExternFunc {
                name: "free".to_string(),
                exec_space: ExecSpace::Host,
                ret_ty: HirTypeTable::VOID,
                param_tys: vec![void_pty],
                variadic: false,
            });
        }
    }

    fn emit_free_if_nonnull_stmt(&mut self, heap_sym: HirSymId, scope: HirScopeId) -> HirStmtId {
        let void_pty = self.ctx.types.intern_ptr(HirTypeTable::VOID);
        let hp_val = self.push_op(HirOpKind::Var(heap_sym), void_pty);
        let null_op = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::U64);
        let null_ptr = self.push_op(
            HirOpKind::Cast {
                arg: null_op,
                target_ty: void_pty,
            },
            void_pty,
        );
        let cond = self.push_op(
            HirOpKind::Binary {
                op: HirBinOp::Ne,
                lhs: hp_val,
                rhs: null_ptr,
            },
            HirTypeTable::I32,
        );
        let hp_arg = self.push_op(HirOpKind::Var(heap_sym), void_pty);
        let args_start = self.call_args.len() as u32;
        self.call_args.push(hp_arg);
        let free_call = self.push_op(
            HirOpKind::Call {
                callee: "free".to_string(),
                args_start,
                args_len: 1,
            },
            HirTypeTable::VOID,
        );
        let free_sid = self.push_stmt(HirStmt::Expr(free_call), scope);
        let z0 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::U64);
        let z_ptr = self.push_op(
            HirOpKind::Cast {
                arg: z0,
                target_ty: void_pty,
            },
            void_pty,
        );
        let clr_sid = self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Var(heap_sym),
                value: z_ptr,
            },
            scope,
        );
        let then_slice = self.pack_slice(&[free_sid, clr_sid]);
        self.push_stmt(
            HirStmt::If {
                cond,
                then_slice,
                else_slice: (0, 0),
            },
            scope,
        )
    }

    fn push_bin(&mut self, op: HirBinOp, lhs: HirOpId, rhs: HirOpId, ty: TypeId) -> HirOpId {
        self.push_op(HirOpKind::Binary { op, lhs, rhs }, ty)
    }

    fn push_cast(&mut self, arg: HirOpId, target_ty: TypeId) -> HirOpId {
        self.push_op(HirOpKind::Cast { arg, target_ty }, target_ty)
    }

    fn push_ternary(
        &mut self,
        cond: HirOpId,
        then_op: HirOpId,
        else_op: HirOpId,
        ty: TypeId,
    ) -> HirOpId {
        self.push_op(
            HirOpKind::Ternary {
                cond,
                then_op,
                else_op,
            },
            ty,
        )
    }

    fn emit_free_alloca_list_stmt(&mut self, head_sym: HirSymId, scope: HirScopeId) -> HirStmtId {
        let void_pty = self.ctx.types.intern_ptr(HirTypeTable::VOID);
        let void_ppty = self.ctx.types.intern_ptr(void_pty);
        let hd_val = self.push_op(HirOpKind::Var(head_sym), void_pty);
        let z0 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::U64);
        let null_ptr = self.push_cast(z0, void_pty);
        let cond = self.push_bin(HirBinOp::Ne, hd_val, null_ptr, HirTypeTable::I32);
        let next_sym = self.declare_sym(String::new(), void_pty, scope, false);
        let hd_v2 = self.push_op(HirOpKind::Var(head_sym), void_pty);
        let hd_as_pp = self.push_cast(hd_v2, void_ppty);
        let loaded_next = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::Deref,
                arg: hd_as_pp,
            },
            void_pty,
        );
        let save_next = self.push_stmt(
            HirStmt::VarDecl {
                sym: next_sym,
                init: Some(loaded_next),
            },
            scope,
        );
        let hd_free_arg = self.push_op(HirOpKind::Var(head_sym), void_pty);
        let args_start = self.call_args.len() as u32;
        self.call_args.push(hd_free_arg);
        let free_call = self.push_op(
            HirOpKind::Call {
                callee: "free".to_string(),
                args_start,
                args_len: 1,
            },
            HirTypeTable::VOID,
        );
        let free_sid = self.push_stmt(HirStmt::Expr(free_call), scope);
        let next_v = self.push_op(HirOpKind::Var(next_sym), void_pty);
        let adv_sid = self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Var(head_sym),
                value: next_v,
            },
            scope,
        );
        let body_slice = self.pack_slice(&[save_next, free_sid, adv_sid]);
        self.push_stmt(HirStmt::While { cond, body_slice }, scope)
    }

    /// Lower an IEEE-754 float argument (`F32`, `F64`, or `long double` coerced to `F64`) into its
    /// unsigned integer bit representation (`(bits_op, is_f64)`) while evaluating `arg` ONCE.
    fn lower_float_raw_bits(
        &mut self,
        arg: HirOpId,
        scope: HirScopeId,
    ) -> (HirOpId, bool) {
        let raw_ty = self.ops[arg.0 as usize].ty;
        let is_f32 = raw_ty == HirTypeTable::F32;
        let f_ty = if is_f32 {
            HirTypeTable::F32
        } else {
            HirTypeTable::F64
        };
        let u_ty = if is_f32 {
            HirTypeTable::U32
        } else {
            HirTypeTable::U64
        };
        let f_val = self.coerce_op(arg, f_ty);
        let slot_sym = self.declare_sym(String::new(), f_ty, scope, false);
        self.symbols[slot_sym.0 as usize].address_taken = true;
        let decl_sid = self.push_stmt(
            HirStmt::VarDecl {
                sym: slot_sym,
                init: Some(f_val),
            },
            scope,
        );
        self.pending_pre_stmts.push(decl_sid);
        let u_ptr = self.ptr_to_sym_byte_offset(slot_sym, f_ty, 0, u_ty);
        let bits = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::Deref,
                arg: u_ptr,
            },
            u_ty,
        );
        (bits, !is_f32)
    }

    fn emit_local_vla_decl(
        &mut self,
        var_name: String,
        elem_ty: TypeId,
        bound_range: (usize, usize),
        has_init: bool,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        if has_init {
            return Err(format!(
                "variable-sized object `{var_name}` may not be initialized"
            ));
        }
        self.ensure_host_libc_alloc_externs();

        let pre_mark = self.pending_pre_stmts.len();
        let len_raw = self.lower_expr_span(bound_range.0, bound_range.1, scope)?;
        let mut stmts = self.pending_pre_stmts.split_off(pre_mark);

        let len_u64 = self.coerce_op(len_raw, HirTypeTable::U64);
        let elem_sz = self.ctx.types.size_of(elem_ty).max(1) as i64;
        let elem_sz_op = self.push_op(HirOpKind::ConstInt(elem_sz), HirTypeTable::U64);
        let bytes_op = self.push_op(
            HirOpKind::Binary {
                op: HirBinOp::Mul,
                lhs: len_u64,
                rhs: elem_sz_op,
            },
            HirTypeTable::U64,
        );
        let byte_size_sym = self.declare_sym(String::new(), HirTypeTable::U64, scope, false);
        stmts.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: byte_size_sym,
                init: Some(bytes_op),
            },
            scope,
        ));

        // 1024-byte 16-byte-aligned inline stack SBO buffer (`<= 1024` bytes avoids heap completely!).
        let inline_arr_ty = self.ctx.types.intern_array(HirTypeTable::U64, 128);
        let inline_sym = self.declare_sym_with_storage(
            String::new(),
            inline_arr_ty,
            scope,
            false,
            HirVarStorage::AutoAligned { align: 16 },
        );
        self.symbols[inline_sym.0 as usize].address_taken = true;
        stmts.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: inline_sym,
                init: None,
            },
            scope,
        ));

        let void_pty = self.ctx.types.intern_ptr(HirTypeTable::VOID);
        let root_sc = HirScopeId(0);
        let heap_sym = self.declare_sym(String::new(), void_pty, root_sc, false);
        self.vla_entry_heap_syms.push(heap_sym);

        // Free any prior iteration's heap buffer if this VLA declaration is inside a loop:
        stmts.push(self.emit_free_if_nonnull_stmt(heap_sym, scope));

        let elem_pty = self.ctx.types.intern_ptr(elem_ty);
        let ptr_sym = self.declare_sym(var_name, elem_pty, scope, false);
        self.vla_byte_sizes.insert(ptr_sym, byte_size_sym);
        stmts.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: ptr_sym,
                init: None,
            },
            scope,
        ));

        let bs_check = self.push_op(HirOpKind::Var(byte_size_sym), HirTypeTable::U64);
        let cap_op = self.push_op(HirOpKind::ConstInt(1024), HirTypeTable::U64);
        let fits_inline = self.push_op(
            HirOpKind::Binary {
                op: HirBinOp::Le,
                lhs: bs_check,
                rhs: cap_op,
            },
            HirTypeTable::I32,
        );

        let inline_ptr = self.ptr_to_sym_byte_offset(inline_sym, inline_arr_ty, 0, elem_ty);
        let then_assign = self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Var(ptr_sym),
                value: inline_ptr,
            },
            scope,
        );
        let then_slice = self.pack_slice(&[then_assign]);

        let bs_arg = self.push_op(HirOpKind::Var(byte_size_sym), HirTypeTable::U64);
        let m_start = self.call_args.len() as u32;
        self.call_args.push(bs_arg);
        let malloc_call = self.push_op(
            HirOpKind::Call {
                callee: "malloc".to_string(),
                args_start: m_start,
                args_len: 1,
            },
            void_pty,
        );
        let save_heap = self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Var(heap_sym),
                value: malloc_call,
            },
            scope,
        );
        let hp_read = self.push_op(HirOpKind::Var(heap_sym), void_pty);
        let hp_typed = self.push_op(
            HirOpKind::Cast {
                arg: hp_read,
                target_ty: elem_pty,
            },
            elem_pty,
        );
        let else_assign = self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Var(ptr_sym),
                value: hp_typed,
            },
            scope,
        );
        let else_slice = self.pack_slice(&[save_heap, else_assign]);

        stmts.push(self.push_stmt(
            HirStmt::If {
                cond: fits_inline,
                then_slice,
                else_slice,
            },
            scope,
        ));
        Ok(stmts)
    }

    /// Resolve an identifier to an auto/param `Ok(HirSymId)` or block-scoped `static`/`extern` `Err((elf_name, ty))`
    /// by walking lexical parent pointers so inner scopes properly shadow outer scopes!
    fn lookup_local_binding(
        &self,
        name: &str,
        mut scope: HirScopeId,
    ) -> Option<Result<HirSymId, (String, TypeId)>> {
        loop {
            if let Some(&sym) = self.scope_decls[scope.0 as usize].get(name) {
                return Some(Ok(sym));
            }
            if let Some((mangled, ty)) = self.local_static_scopes[scope.0 as usize].get(name) {
                return Some(Err((mangled.clone(), *ty)));
            }
            let p = self.ast_parents[scope.0 as usize];
            if p == NO_NODE {
                return None;
            }
            scope = HirScopeId(p);
        }
    }

    fn lookup_global_or_extern(&self, name: &str) -> Option<TypeId> {
        self.ctx.global_tys.get(name).copied()
    }

    fn push_op(&mut self, kind: HirOpKind, ty: TypeId) -> HirOpId {
        let id = HirOpId(self.ops.len() as u32);
        self.ops.push(HirOp { kind, ty });
        id
    }

    fn push_stmt(&mut self, stmt: HirStmt, scope: HirScopeId) -> HirStmtId {
        self.push_ast_leaf(scope);
        let id = HirStmtId(self.stmts.len() as u32);
        self.stmts.push(stmt);
        id
    }

    fn pack_slice(&mut self, ids: &[HirStmtId]) -> (u32, u32) {
        let start = self.block_items.len() as u32;
        self.block_items.extend_from_slice(ids);
        (start, ids.len() as u32)
    }

    fn refresh_known_types(&mut self) {
        self.known_types = self.ctx.types.known_type_names();
        for k in self.type_subst.keys() {
            self.known_types.push(k.clone());
        }
        self.known_types.sort_unstable();
        self.known_types.dedup();
    }

    /// Scope-filtered `known_types` for expression parsing: excludes any identifier shadowed by an
    /// in-scope local variable/parameter, and excludes bare non-`typedef` struct/enum tags that
    /// collide with declared functions or globals (e.g. `(stat)(path, &st)` vs `struct stat`).
    fn expr_known_types(&self, scope: HirScopeId) -> Vec<String> {
        self.known_types
            .iter()
            .filter(|name| {
                if self.lookup_local_binding(name, scope).is_some() {
                    return false;
                }
                let is_real_typedef = self.ctx.types.typedefs.contains_key(name.as_str())
                    || self.type_subst.contains_key(name.as_str())
                    || name.as_str() == "dim3";
                if !is_real_typedef
                    && (self.lookup_global_or_extern(name).is_some()
                        || self.ctx.get_func_sig(name).is_some()
                        || self.ctx.types.enum_consts.contains_key(name.as_str()))
                {
                    return false;
                }
                true
            })
            .cloned()
            .collect()
    }

    /// Decay an expression of `HirType::Array { elem, .. }` to `HirType::Ptr(elem)` per C99 6.3.2.1p3.
    fn decay_op(&mut self, op: HirOpId) -> HirOpId {
        let ty = self.ops[op.0 as usize].ty;
        if let HirType::Array { elem, .. } = *self.ctx.types.get(ty) {
            let ptr_ty = self.ctx.types.intern_ptr(elem);
            return self.push_op(
                HirOpKind::Cast {
                    arg: op,
                    target_ty: ptr_ty,
                },
                ptr_ty,
            );
        }
        op
    }

    /// Parse `{ stmt1; stmt2; ... }` block starting at `lbrace`.
    fn parse_brace_block(
        &mut self,
        lbrace: usize,
        parent_scope: HirScopeId,
    ) -> Result<(u32, u32), String> {
        let rbrace = self.dyck.match_idx[lbrace] as usize;
        let block_scope = self.push_scope(Some(parent_scope));
        let mut stmt_ids = Vec::new();
        let mut cursor = lbrace + 1;
        while cursor < rbrace {
            if self.tokens.kinds[cursor] == TokKind::Semi {
                cursor += 1;
                continue;
            }
            let (sids, next_cursor) = self.parse_stmt(cursor, rbrace, block_scope)?;
            stmt_ids.extend(sids);
            cursor = next_cursor;
        }
        Ok(self.pack_slice(&stmt_ids))
    }

    /// Parse a single statement (braced or unbraced) within `cursor..limit`.
    ///
    /// Temporaries hoisted while lowering the statement's own expressions (`dim3(...)` constructor
    /// temporaries in e.g. a `while` / `switch` header) are emitted immediately before it; pending
    /// temporaries of an enclosing statement's header are set aside while a nested statement is
    /// parsed so they are never captured by (and executed inside) that nested statement.
    fn parse_stmt(
        &mut self,
        cursor: usize,
        limit: usize,
        scope: HirScopeId,
    ) -> Result<(Vec<HirStmtId>, usize), String> {
        let outer_pending = std::mem::take(&mut self.pending_pre_stmts);
        let result = self.parse_stmt_inner(cursor, limit, scope);
        let mut own_pending = std::mem::replace(&mut self.pending_pre_stmts, outer_pending);
        let (mut ids, next) = result?;
        if !own_pending.is_empty() {
            own_pending.append(&mut ids);
            ids = own_pending;
        }
        Ok((ids, next))
    }

    fn parse_stmt_inner(
        &mut self,
        cursor: usize,
        limit: usize,
        scope: HirScopeId,
    ) -> Result<(Vec<HirStmtId>, usize), String> {
        let tk = self.tokens.kinds[cursor];

        // C99 §6.8.3 null statement `;` (e.g. the body of `while (*p++) ;` or `if (c) ; else f();`)
        if tk == TokKind::Semi {
            return Ok((Vec::new(), cursor + 1));
        }

        if tk == TokKind::Ident {
            // Block-scope C11/C23 `_Static_assert(cond[, "msg"]);` / `static_assert(cond[, "msg"]);`
            if matches!(
                self.tokens.text(self.src, cursor),
                "_Static_assert" | "static_assert"
            ) {
                let next_pos = crate::c99_ext::eval_c_static_assert_at(
                    self.src,
                    self.tokens,
                    self.dyck,
                    cursor,
                    limit,
                    self.ctx.types,
                )?;
                return Ok((Vec::new(), next_pos));
            }
            // `goto label;`
            if self.tokens.text(self.src, cursor) == "goto"
                && cursor + 2 < limit
                && self.tokens.kinds[cursor + 1] == TokKind::Ident
                && self.tokens.kinds[cursor + 2] == TokKind::Semi
            {
                let label = self.tokens.text(self.src, cursor + 1).to_string();
                let next_id = self.labels.len() as u32;
                let id = self.labels.entry(label).or_insert((next_id, false)).0;
                let sid = self.push_stmt(HirStmt::Goto(id), scope);
                return Ok((vec![sid], cursor + 3));
            }
            // Labeled statement `label: stmt` (an identifier directly followed by `:` can be nothing
            // else in statement position; `case`/`default` are keywords and `?:` needs a `?` first).
            if cursor + 1 < limit && self.tokens.kinds[cursor + 1] == TokKind::Colon {
                let label = self.tokens.text(self.src, cursor).to_string();
                let next_id = self.labels.len() as u32;
                let entry = self.labels.entry(label.clone()).or_insert((next_id, false));
                if entry.1 {
                    return Err(format!("redefinition of label `{label}`"));
                }
                entry.1 = true;
                let id = entry.0;
                let mut ids = vec![self.push_stmt(HirStmt::Label(id), scope)];
                let after_colon = cursor + 2;
                // `label: }` (label at the end of a compound statement) has no following statement.
                if after_colon >= limit {
                    return Ok((ids, after_colon));
                }
                let (sub, next) = self.parse_stmt(after_colon, limit, scope)?;
                ids.extend(sub);
                return Ok((ids, next));
            }
        }

        // Nested `{ ... }` compound statement
        if tk == TokKind::LBrace {
            let rbrace = self.dyck.match_idx[cursor] as usize;
            let inner_scope = self.push_scope(Some(scope));
            let mark = self.ctx.types.tls_shadows.len();
            let mut ids = Vec::new();
            let mut c = cursor + 1;
            while c < rbrace {
                if self.tokens.kinds[c] == TokKind::Semi {
                    c += 1;
                    continue;
                }
                let (sub, next_c) = self.parse_stmt(c, rbrace, inner_scope)?;
                ids.extend(sub);
                c = next_c;
            }
            self.ctx.types.restore_tls_layouts(mark);
            return Ok((ids, rbrace + 1));
        }

        // Function-local `typedef ...;`
        if tk == TokKind::KwTypedef {
            let next_pos = parse_typedef_decl(
                self.src,
                self.tokens,
                self.dyck,
                cursor,
                limit,
                self.ctx.types,
                self.type_subst,
                &mut self.local_anon_counter,
                self.ctx.backend,
            )?;
            self.refresh_known_types();
            return Ok((Vec::new(), next_pos));
        }

        // `case CONST_EXPR: [stmt]` anywhere inside an active `switch` (including nested `{...}` / loops per Duff's device / `bzip2/decompress.c`)!
        if tk == TokKind::KwCase {
            if self.active_switches.is_empty() {
                return Err("`case` label not within a `switch` statement".to_string());
            }
            let case_d = self.dyck.depth[cursor];
            let mut colon = cursor + 1;
            while colon < limit
                && !(self.tokens.kinds[colon] == TokKind::Colon && self.dyck.depth[colon] == case_d)
            {
                if self.tokens.kinds[colon] == TokKind::Question && self.dyck.depth[colon] == case_d
                {
                    let mut qd = 1i32;
                    colon += 1;
                    while colon < limit && qd > 0 {
                        if self.dyck.depth[colon] == case_d {
                            if self.tokens.kinds[colon] == TokKind::Question {
                                qd += 1;
                            } else if self.tokens.kinds[colon] == TokKind::Colon {
                                qd -= 1;
                                if qd == 0 {
                                    break;
                                }
                            }
                        }
                        colon += 1;
                    }
                }
                colon += 1;
            }
            if colon >= limit {
                return Err("expected `:` after `case` value".to_string());
            }
            let case_val = eval_const_int_tokens(
                self.src,
                self.tokens,
                self.dyck,
                cursor + 1,
                colon,
                self.ctx.types,
            )?;
            let lbl_id = self.alloc_synth_label();
            self.active_switches
                .last_mut()
                .unwrap()
                .cases
                .push((case_val, CASE_IS_LABEL_FLAG | lbl_id));
            let mut ids = vec![self.push_stmt(HirStmt::Label(lbl_id), scope)];
            let after_colon = colon + 1;
            if after_colon >= limit {
                return Ok((ids, after_colon));
            }
            let (sub, next) = self.parse_stmt(after_colon, limit, scope)?;
            ids.extend(sub);
            return Ok((ids, next));
        }

        // `default: [stmt]` anywhere inside an active `switch`!
        if tk == TokKind::KwDefault {
            if self.active_switches.is_empty() {
                return Err("`default` label not within a `switch` statement".to_string());
            }
            if cursor + 1 >= limit || self.tokens.kinds[cursor + 1] != TokKind::Colon {
                return Err("expected `:` after `default`".to_string());
            }
            let lbl_id = self.alloc_synth_label();
            self.active_switches.last_mut().unwrap().default_offset =
                Some(CASE_IS_LABEL_FLAG | lbl_id);
            let mut ids = vec![self.push_stmt(HirStmt::Label(lbl_id), scope)];
            let after_colon = cursor + 2;
            if after_colon >= limit {
                return Ok((ids, after_colon));
            }
            let (sub, next) = self.parse_stmt(after_colon, limit, scope)?;
            ids.extend(sub);
            return Ok((ids, next));
        }

        // Function-local `[static] [const|volatile] struct/union/enum ...` (including bare forward `struct Tag;`)!
        {
            let mut q = cursor;
            let mut is_local_static = false;
            let mut is_local_const = false;
            while q < limit {
                if let Some(after_a) =
                    crate::simd::is_gnu_attribute_at(self.src, self.tokens, self.dyck, q)
                        .or_else(|| crate::simd::is_bracket_attribute_at(self.tokens, self.dyck, q))
                        .or_else(|| crate::simd::is_c11_alignas_at(self.src, self.tokens, self.dyck, q))
                {
                    q = after_a;
                    continue;
                }
                match self.tokens.kinds[q] {
                    TokKind::Ident if self.tokens.text(self.src, q) == "__extension__" => q += 1,
                    TokKind::Ident if is_tls_specifier(self.src, self.tokens, q) => q += 1,
                    TokKind::KwExtern => q += 1,
                    TokKind::KwStatic => {
                        is_local_static = true;
                        q += 1;
                    }
                    TokKind::KwConst => {
                        is_local_const = true;
                        q += 1;
                    }
                    TokKind::KwVolatile => q += 1,
                    _ => break,
                }
            }
            let lead_local_agg_attrs = crate::simd::scan_gnu_decl_attrs_in_range_with_types(
                self.src,
                self.tokens,
                self.dyck,
                cursor,
                q,
                self.dyck.depth[cursor],
                Some(self.ctx.types),
            )?;
            if q < limit {
                let qtk = self.tokens.kinds[q];
                // Bare local forward tag declaration: `struct Tag;`, `union Tag;`, `enum Tag;`
                if !is_local_static
                    && !is_local_const
                    && !lead_local_agg_attrs.is_packed
                    && lead_local_agg_attrs.aligned.is_none()
                    && matches!(qtk, TokKind::KwStruct | TokKind::KwUnion | TokKind::KwEnum)
                    && q + 2 < limit
                    && self.tokens.kinds[q + 1] == TokKind::Ident
                    && self.tokens.kinds[q + 2] == TokKind::Semi
                {
                    let tag = self.tokens.text(self.src, q + 1).to_string();
                    match qtk {
                        TokKind::KwStruct => {
                            self.ctx.types.ensure_incomplete_struct(tag);
                        }
                        TokKind::KwUnion => {
                            self.ctx.types.ensure_incomplete_union(tag);
                        }
                        TokKind::KwEnum => {
                            self.ctx.types.register_enum_tag(tag);
                        }
                        _ => {}
                    }
                    self.refresh_known_types();
                    return Ok((Vec::new(), q + 3));
                }

                // Function-local `[static] [const] enum [attrs] [Tag] [attrs] { ... } [attrs] [var [= expr], ...];`
                if qtk == TokKind::KwEnum
                    && enum_head_has_inline_body(self.src, self.tokens, self.dyck, q, limit)
                {
                    let (ety, after_brace) =
                        parse_enum_def(self.src, self.tokens, self.dyck, q, self.ctx.types)?;
                    self.refresh_known_types();
                    let semi = self.find_semi(after_brace, limit)?;
                    if after_brace == semi {
                        return Ok((Vec::new(), semi + 1));
                    }
                    let stmts = self.parse_inline_agg_var_decls(
                        ety,
                        GlobalStorage::parse(self.src, self.tokens, self.dyck, cursor, semi, true)?,
                        is_local_const,
                        lead_local_agg_attrs.aligned,
                        after_brace,
                        semi,
                        scope,
                    )?;
                    return Ok((stmts, semi + 1));
                }

                // Function-local `[static] [const] struct/union [attrs] [Tag] [attrs] { ... } [attrs] [var [= init], ...];`
                if matches!(qtk, TokKind::KwStruct | TokKind::KwUnion)
                    && let Some((tag_opt, open_brace, mut agg_attrs, after_agg)) =
                        try_match_agg_inline_def(
                            self.src,
                            self.tokens,
                            self.dyck,
                            q,
                            limit,
                            Some(self.ctx.types),
                        )?
                {
                    let is_union = qtk == TokKind::KwUnion;
                    let tag_name = tag_opt.unwrap_or_else(|| {
                        let id = self.local_anon_counter;
                        self.local_anon_counter += 1;
                        format!("__local_anon_{id}")
                    });
                    let semi = self.find_semi(after_agg, limit)?;
                    if after_agg == semi {
                        agg_attrs.is_packed |= lead_local_agg_attrs.is_packed;
                        if let Some(la) = lead_local_agg_attrs.aligned {
                            agg_attrs.aligned = Some(agg_attrs.aligned.unwrap_or(1).max(la));
                        }
                    }
                    if is_union {
                        self.ctx.types.ensure_incomplete_union(tag_name.clone());
                    } else {
                        self.ctx.types.ensure_incomplete_struct(tag_name.clone());
                    }
                    let mut members = parse_aggregate_members(
                        self.src,
                        self.tokens,
                        self.dyck,
                        open_brace,
                        self.ctx.types,
                        self.type_subst,
                        &mut self.local_anon_counter,
                        self.ctx.backend,
                    )?;
                    prepend_agg_layout_attrs(&agg_attrs, &mut members);
                    let agg_tid = if is_union {
                        self.ctx.types.register_union_with_members(tag_name, members)
                    } else {
                        self.ctx.types.register_struct_with_members(
                            tag_name,
                            members,
                            self.ctx.backend,
                        )
                    };
                    apply_transparent_union(
                        self.src,
                        self.tokens,
                        self.dyck,
                        cursor,
                        after_agg,
                        agg_tid,
                        false,
                        self.ctx.types,
                    )?;
                    self.refresh_known_types();
                    if after_agg == semi {
                        return Ok((Vec::new(), semi + 1));
                    }
                    let stmts = self.parse_inline_agg_var_decls(
                        agg_tid,
                        GlobalStorage::parse(self.src, self.tokens, self.dyck, cursor, semi, true)?,
                        is_local_const,
                        lead_local_agg_attrs.aligned,
                        after_agg,
                        semi,
                        scope,
                    )?;
                    return Ok((stmts, semi + 1));
                }
            }
        }

        // `break;`
        if tk == TokKind::KwBreak {
            let semi = self.find_semi(cursor + 1, limit)?;
            let sid = self.push_stmt(HirStmt::Break, scope);
            return Ok((vec![sid], semi + 1));
        }

        // `continue;`
        if tk == TokKind::KwContinue {
            let semi = self.find_semi(cursor + 1, limit)?;
            let sid = self.push_stmt(HirStmt::Continue, scope);
            return Ok((vec![sid], semi + 1));
        }

        // Inline PTX `asm` / `asm volatile("..." [: outputs [: inputs [: clobbers]]]);`
        if tk == TokKind::KwAsm {
            let parsed_asm =
                parse_inline_ptx_asm_spans(self.src, self.tokens, self.dyck, cursor, limit)?;
            let mut outputs = Vec::with_capacity(parsed_asm.outputs.len());
            let expr_known = self.expr_known_types(scope);
            for (constr, (os, oe)) in parsed_asm.outputs {
                let otree = parse_expr_ansv(
                    self.src,
                    self.tokens,
                    self.dyck,
                    os,
                    oe,
                    &expr_known,
                    self.ctx.known_template_names,
                    self.ctx.backend,
                )?;
                let (lval, lty) = self.lower_lvalue(&otree, otree.root, scope)?;
                outputs.push((constr, lval, lty));
            }
            let mut inputs = Vec::with_capacity(parsed_asm.inputs.len());
            for (constr, (is, ie)) in parsed_asm.inputs {
                let iop = self.lower_expr_span(is, ie, scope)?;
                inputs.push((constr, iop));
            }
            let mut ids = std::mem::take(&mut self.pending_pre_stmts);
            let asm_id = self.inline_asms.len() as u32;
            self.inline_asms.push(HirInlineAsm {
                template: parsed_asm.template,
                is_volatile: parsed_asm.is_volatile,
                outputs,
                inputs,
                clobbers: parsed_asm.clobbers,
            });
            ids.push(self.push_stmt(HirStmt::InlineAsm(asm_id), scope));
            return Ok((ids, parsed_asm.next_cursor));
        }

        // `return [expr];`
        if tk == TokKind::KwReturn {
            let semi = self.find_semi(cursor + 1, limit)?;
            let val = if cursor + 1 == semi {
                None
            } else {
                let mut op = self.lower_expr_span(cursor + 1, semi, scope)?;
                op = self.coerce_op(op, self.ret_ty);
                Some(op)
            };
            let mut ids = std::mem::take(&mut self.pending_pre_stmts);
            if let Some(sret) = self.sret_sym {
                let val_op = val.ok_or_else(|| {
                    "missing return value in struct-returning function".to_string()
                })?;
                let sret_pty = self.symbols[sret.0 as usize].ty;
                let sret_ptr = self.push_op(HirOpKind::Var(sret), sret_pty);
                ids.push(self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Deref(sret_ptr),
                        value: val_op,
                    },
                    scope,
                ));
                let ret_ptr = self.push_op(HirOpKind::Var(sret), sret_pty);
                ids.push(self.push_stmt(HirStmt::Return(Some(ret_ptr)), scope));
                return Ok((ids, semi + 1));
            }
            ids.push(self.push_stmt(HirStmt::Return(val), scope));
            return Ok((ids, semi + 1));
        }

        // `if (cond) then_stmt [else else_stmt]`
        if tk == TokKind::KwIf {
            let lparen = cursor + 1;
            let rparen = self.dyck.match_idx[lparen] as usize;
            let cond = self.lower_expr_span(lparen + 1, rparen, scope)?;
            let cond = self.scalar_condition(cond)?;
            let mut ids = std::mem::take(&mut self.pending_pre_stmts);
            let (then_ids, after_then) = self.parse_sub_block_or_stmt(rparen + 1, limit, scope)?;
            let then_slice = self.pack_slice(&then_ids);
            let (else_slice, next_pos) =
                if after_then < limit && self.tokens.kinds[after_then] == TokKind::KwElse {
                    let (else_ids, after_else) =
                        self.parse_sub_block_or_stmt(after_then + 1, limit, scope)?;
                    (self.pack_slice(&else_ids), after_else)
                } else {
                    ((0, 0), after_then)
                };
            ids.push(self.push_stmt(
                HirStmt::If {
                    cond,
                    then_slice,
                    else_slice,
                },
                scope,
            ));
            return Ok((ids, next_pos));
        }

        // `while (cond) body`
        if tk == TokKind::KwWhile {
            let lparen = cursor + 1;
            let rparen = self.dyck.match_idx[lparen] as usize;
            let cond = self.lower_expr_span(lparen + 1, rparen, scope)?;
            let cond = self.scalar_condition(cond)?;
            let (body_ids, after_body) = self.parse_sub_block_or_stmt(rparen + 1, limit, scope)?;
            let body_slice = self.pack_slice(&body_ids);
            let sid = self.push_stmt(HirStmt::While { cond, body_slice }, scope);
            return Ok((vec![sid], after_body));
        }

        // `do body while (cond);`
        if tk == TokKind::KwDo {
            let (body_ids, after_body) = self.parse_sub_block_or_stmt(cursor + 1, limit, scope)?;
            if after_body >= limit || self.tokens.kinds[after_body] != TokKind::KwWhile {
                return Err("expected `while` after `do` body".to_string());
            }
            let lparen = after_body + 1;
            if lparen >= limit || self.tokens.kinds[lparen] != TokKind::LParen {
                return Err("expected `(` after `do ... while`".to_string());
            }
            let rparen = self.dyck.match_idx[lparen] as usize;
            let cond = self.lower_expr_span(lparen + 1, rparen, scope)?;
            let cond = self.scalar_condition(cond)?;
            let semi = self.find_semi(rparen + 1, limit)?;
            let body_slice = self.pack_slice(&body_ids);
            let sid = self.push_stmt(HirStmt::DoWhile { body_slice, cond }, scope);
            return Ok((vec![sid], semi + 1));
        }

        // `for (init; cond; step) body` -> dedicated `HirStmt::For` so `continue;` executes `step`!
        if tk == TokKind::KwFor {
            let lparen = cursor + 1;
            let rparen = self.dyck.match_idx[lparen] as usize;
            let for_scope = self.push_scope(Some(scope));
            let mark = self.ctx.types.tls_shadows.len();

            let semi1 = self.find_semi(lparen + 1, rparen)?;
            let semi2 = self.find_semi(semi1 + 1, rparen)?;

            let mut out_stmts = Vec::new();
            if lparen + 1 < semi1 {
                // C11 6.8.5p3: a for-init declaration may only have automatic storage.
                if (lparen + 1..semi1).any(|k| {
                    self.dyck.depth[k] == self.dyck.depth[lparen] + 1
                        && is_tls_specifier(self.src, self.tokens, k)
                }) {
                    return Err("thread-local declaration in a for initializer".into());
                }
                let (init_ids, _) = self.parse_simple_decl_or_expr(lparen + 1, semi1, for_scope)?;
                out_stmts.extend(init_ids);
            }
            let cond = if semi1 + 1 < semi2 {
                let c = self.lower_expr_span(semi1 + 1, semi2, for_scope)?;
                self.scalar_condition(c)?
            } else {
                self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I32)
            };

            let (body_ids, after_body) =
                self.parse_sub_block_or_stmt(rparen + 1, limit, for_scope)?;
            let step_ids = if semi2 + 1 < rparen {
                let (s_ids, _) = self.parse_simple_decl_or_expr(semi2 + 1, rparen, for_scope)?;
                s_ids
            } else {
                Vec::new()
            };
            let body_slice = self.pack_slice(&body_ids);
            let step_slice = self.pack_slice(&step_ids);
            let f_id = self.push_stmt(
                HirStmt::For {
                    cond,
                    body_slice,
                    step_slice,
                },
                for_scope,
            );
            out_stmts.push(f_id);
            self.ctx.types.restore_tls_layouts(mark);
            return Ok((out_stmts, after_body));
        }

        // `switch (expr) body_stmt` (supports `case` / `default` at any nested block or loop depth!)
        if tk == TokKind::KwSwitch {
            let lparen = cursor + 1;
            if lparen >= limit || self.tokens.kinds[lparen] != TokKind::LParen {
                return Err("expected `(` after `switch`".to_string());
            }
            let rparen = self.dyck.match_idx[lparen] as usize;
            let cond = self.lower_expr_span(lparen + 1, rparen, scope)?;
            if self
                .ctx
                .types
                .complex_elem(self.ops[cond.0 as usize].ty)
                .is_some()
            {
                return Err("switch condition cannot have _Complex type".into());
            }
            let mut ids = std::mem::take(&mut self.pending_pre_stmts);
            self.active_switches.push(ActiveSwitch {
                cases: Vec::new(),
                default_offset: None,
            });
            let (body_ids, after_body) = self.parse_sub_block_or_stmt(rparen + 1, limit, scope)?;
            let sw = self.active_switches.pop().unwrap();
            let body_slice = self.pack_slice(&body_ids);
            let sid = self.push_stmt(
                HirStmt::Switch {
                    cond,
                    body_slice,
                    cases: sw.cases,
                    default_offset: sw.default_offset,
                },
                scope,
            );
            ids.push(sid);
            return Ok((ids, after_body));
        }

        // Variable declaration or expression/assignment statement ending in `;`
        let semi = self.find_semi(cursor, limit)?;
        let (ids, _) = self.parse_simple_decl_or_expr(cursor, semi, scope)?;
        Ok((ids, semi + 1))
    }

    // Mangle only distinct block objects: redeclaring a no-linkage object in
    // the same scope is not shadowing. Two compatible externs are still legal.
    fn check_block_tls_binding(
        &self,
        name: &str,
        scope: HirScopeId,
        is_tls: bool,
        is_extern: bool,
    ) -> Result<(), String> {
        let idx = scope.0 as usize;
        if let Some((symbol, _)) = self.local_static_scopes[idx].get(name) {
            let was_extern = symbol == name;
            if is_extern && was_extern {
                return Ok(()); // Checked by validate_tls_declarations after type remapping.
            }
            if is_tls || self.ctx.local_static_globals.iter().any(|g| {
                g.name == *symbol && g.section.is_tls()
            }) {
                return Err(format!("conflicting block declarations of `{name}`"));
            }
        }
        // The function-body block shares C scope with its parameters, which
        // the HIR represents in the root scope immediately above it.
        let parent = self.ast_parents[idx];
        if is_tls && (self.scope_decls[idx].contains_key(name)
            || (parent != NO_NODE && self.ast_parents[parent as usize] == NO_NODE
                && self.scope_decls[parent as usize].contains_key(name)))
        {
            return Err(format!("conflicting block declarations of `{name}`"));
        }
        Ok(())
    }

    /// Both block extern and static objects use lexical lookup with a global
    /// symbol. Only statics get a unique internal name.
    fn parse_block_global(
        &mut self,
        start: usize,
        end: usize,
        base: Option<(TypeId, bool)>,
        align: Option<u32>,
        storage: GlobalStorage,
        scope: HirScopeId,
    ) -> Result<(), String> {
        let prefix = if storage.has_extern {
            String::new()
        } else {
            let id = self.local_static_counter;
            self.local_static_counter += 1;
            format!("__gpucc_lstat_{}_{id}_", self.ctx.fn_name)
        };
        let visible = self.collect_visible_local_statics(scope);
        let (name, symbol, ty) = parse_local_static_global(
            self.src,
            self.tokens,
            self.dyck,
            start,
            end,
            base,
            align,
            storage,
            &prefix,
            &visible,
            self.ctx.types,
            self.ctx.local_static_globals,
        )?;
        self.check_block_tls_binding(&name, scope, storage.is_tls, storage.has_extern)?;
        self.register_local_static_var(name, symbol, ty, scope);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn parse_inline_agg_var_decls(
        &mut self,
        base_ty: TypeId,
        storage: GlobalStorage,
        is_local_const: bool,
        lead_align: Option<u32>,
        start: usize,
        end: usize,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        let base_d = self.dyck.depth[start];
        let mut out = Vec::new();
        let mut seg_s = start;
        let mut i = start;
        while i <= end {
            let is_sep = i == end
                || (self.tokens.kinds[i] == TokKind::Comma && self.dyck.depth[i] == base_d);
            if is_sep {
                if i > seg_s {
                    if storage.linkage == SymLinkage::Local || storage.has_extern {
                        self.parse_block_global(
                            seg_s, i, Some((base_ty, is_local_const)), lead_align, storage, scope,
                        )?;
                    } else {
                        let seg_attrs = crate::simd::scan_gnu_decl_attrs_in_range_with_types(
                            self.src,
                            self.tokens,
                            self.dyck,
                            seg_s,
                            i,
                            base_d,
                            Some(self.ctx.types),
                        )?;
                        let eff_al = match (lead_align, seg_attrs.aligned) {
                            (Some(a), Some(b)) => Some(a.max(b)),
                            (Some(a), None) => Some(a),
                            (None, Some(b)) => Some(b),
                            (None, None) => None,
                        };
                        let mut eq_pos = None;
                        for k in seg_s..i {
                            if self.dyck.depth[k] == base_d
                                && self.tokens.kinds[k] == TokKind::Assign
                            {
                                eq_pos = Some(k);
                                break;
                            }
                        }
                        let lhs_e = eq_pos.unwrap_or(i);
                        let (vname, vty, unsized_elem) = self.parse_local_sub_declarator(
                            seg_s,
                            lhs_e,
                            base_ty,
                        )?;
                        let init_range = eq_pos.map(|eq| (eq + 1, i));
                        let prev_syms_len = self.symbols.len();
                        let sids = self.emit_local_var_decl_with_init(
                            vname,
                            vty,
                            unsized_elem,
                            init_range,
                            scope,
                        )?;
                        if let Some(al) = eff_al
                            && al > 1
                            && self.symbols.len() > prev_syms_len
                        {
                            self.symbols[prev_syms_len].storage =
                                HirVarStorage::AutoAligned { align: al };
                        }
                        out.extend(sids);
                    }
                }
                seg_s = i + 1;
            }
            i += 1;
        }
        Ok(out)
    }

    fn parse_local_sub_declarator(
        &mut self,
        start: usize,
        end: usize,
        base_ty: TypeId,
    ) -> Result<(String, TypeId, Option<TypeId>), String> {
        if end >= start + 2 && self.tokens.kinds[end - 1] == TokKind::RBracket {
            let lbr = self.dyck.match_idx[end - 1] as usize;
            if lbr + 1 == end - 1 && lbr > start {
                let (vname, elem_ty) = parse_sub_declarator_with_base(
                    self.src,
                    self.tokens,
                    self.dyck,
                    start,
                    lbr,
                    base_ty,
                    self.ctx.types,
                )?;
                return Ok((vname, elem_ty, Some(elem_ty)));
            }
        }
        let (vname, vty) = parse_sub_declarator_with_base(
            self.src,
            self.tokens,
            self.dyck,
            start,
            end,
            base_ty,
            self.ctx.types,
        )?;
        Ok((vname, vty, None))
    }

    fn parse_sub_block_or_stmt(
        &mut self,
        cursor: usize,
        limit: usize,
        scope: HirScopeId,
    ) -> Result<(Vec<HirStmtId>, usize), String> {
        self.parse_stmt(cursor, limit, scope)
    }

    fn find_semi(&self, mut i: usize, limit: usize) -> Result<usize, String> {
        let base_d = self.dyck.depth[i];
        while i < limit {
            if self.tokens.kinds[i] == TokKind::Semi && self.dyck.depth[i] == base_d {
                return Ok(i);
            }
            i += 1;
        }
        Err("expected `;`".to_string())
    }

    /// Lower one declaration / expression statement spanning `start..end`. Temporaries hoisted
    /// while lowering its expressions (`dim3(...)` constructor temporaries) are emitted first.
    fn parse_simple_decl_or_expr(
        &mut self,
        start: usize,
        end: usize,
        scope: HirScopeId,
    ) -> Result<(Vec<HirStmtId>, usize), String> {
        let (stmts, next) = self.parse_simple_decl_or_expr_inner(start, end, scope)?;
        let mut ids = std::mem::take(&mut self.pending_pre_stmts);
        ids.extend(stmts);
        Ok((ids, next))
    }

    fn parse_simple_decl_or_expr_inner(
        &mut self,
        start: usize,
        end: usize,
        scope: HirScopeId,
    ) -> Result<(Vec<HirStmtId>, usize), String> {
        // 1. Check if `start..end` is a C99 variable declaration (single or comma-separated
        //    `int a = 1, b = 2`), a CUDA `__shared__` declaration, or a `dim3 v(x, y, z);` constructor.
        if let Some(decl_stmts) = self.try_parse_local_var_decls(start, end, scope)? {
            return Ok((decl_stmts, end));
        }

        // 2. Check for CUDA triple-chevron kernel launch `kernel<<<grid, block[, smem[, stream]]>>>(args...)`!
        if let Some(launch) = try_split_triple_chevron(self.tokens, self.dyck, start, end)? {
            return self.lower_cuda_triple_chevron_launch(launch, end, scope);
        }

        // 3. Otherwise parse `start..end` via Pass 3 ANSV Cartesian Tree!
        let expr_known = self.expr_known_types(scope);
        let tree = parse_expr_ansv(
            self.src,
            self.tokens,
            self.dyck,
            start,
            end,
            &expr_known,
            self.ctx.known_template_names,
            self.ctx.backend,
        )?;
        let root = tree.root;

        // Preserve direct `HirStmt::Assign` for top-level `lhs = rhs` (including struct copy `c = b;`).
        if let ExprNodeKind::Binary(BinExprOp::Assign) = &tree.kinds[root as usize] {
            let lhs_node = tree.left[root as usize];
            let rhs_node = tree.right[root as usize];
            let (lval, lval_ty) = self.lower_lvalue(&tree, lhs_node, scope)?;
            let rhs_op = self.lower_cartesian_node(&tree, rhs_node, scope)?;
            let final_val = self.coerce_op(rhs_op, lval_ty);
            let sid = self.push_stmt(
                HirStmt::Assign {
                    target: lval,
                    value: final_val,
                },
                scope,
            );
            return Ok((vec![sid], end));
        }

        let op = self.lower_cartesian_node(&tree, root, scope)?;
        let sid = self.push_stmt(HirStmt::Expr(op), scope);
        Ok((vec![sid], end))
    }

    fn try_parse_local_var_decls(
        &mut self,
        start: usize,
        end: usize,
        scope: HirScopeId,
    ) -> Result<Option<Vec<HirStmtId>>, String> {
        // Storage may precede or follow the type. Preserve `const` for the declarator parser.
        let storage = GlobalStorage::parse(self.src, self.tokens, self.dyck, start, end, true)?;
        let has_static = storage.linkage == SymLinkage::Local;
        let has_extern = storage.has_extern;
        let mut cur_start = start;
        let mut has_shared = false;
        let mut saw_lead_align_or_attr = false;
        let mut first_kept_const: Option<usize> = None;
        while cur_start < end {
            if let Some(after_a) =
                crate::simd::is_gnu_attribute_at(self.src, self.tokens, self.dyck, cur_start)
                    .or_else(|| crate::simd::is_bracket_attribute_at(self.tokens, self.dyck, cur_start))
                    .or_else(|| crate::simd::is_c11_alignas_at(self.src, self.tokens, self.dyck, cur_start))
            {
                saw_lead_align_or_attr = true;
                cur_start = after_a;
                continue;
            }
            match self.tokens.kinds[cur_start] {
                TokKind::Ident
                    if matches!(
                        self.tokens.text(self.src, cur_start),
                        "__extension__" | "register" | "auto"
                    ) => {}
                TokKind::KwConst => {
                    if first_kept_const.is_none() {
                        first_kept_const = Some(cur_start);
                    }
                }
                TokKind::KwExtern | TokKind::KwStatic => {}
                TokKind::Ident if is_tls_specifier(self.src, self.tokens, cur_start) => {}
                TokKind::KwShared => has_shared = true,
                TokKind::KwVolatile => {}
                _ => break,
            }
            cur_start += 1;
        }
        if let Some(kc) = first_kept_const {
            cur_start = kc;
        }
        if end <= cur_start + 1 {
            return Ok(None);
        }
        let base_d = self.dyck.depth[start];
        let lead_local_attrs = if saw_lead_align_or_attr {
            crate::simd::scan_gnu_decl_attrs_in_range_with_types(
                self.src,
                self.tokens,
                self.dyck,
                start,
                cur_start,
                base_d,
                Some(self.ctx.types),
            )?
        } else {
            crate::simd::ParsedGnuDeclAttrs::default()
        };
        if has_shared {
            return self
                .parse_shared_var_decl(cur_start, end, has_extern, scope)
                .map(Some);
        }

        // Block-scope `[extern] Ret fn(Params...);` function prototype declaration!
        if !storage.is_tls
            && (has_extern || !has_static)
            && self.tokens.kinds[end - 1] == TokKind::RParen
        {
            let open_p = self.dyck.match_idx[end - 1] as usize;
            if open_p >= cur_start + 2 && self.tokens.kinds[open_p - 1] == TokKind::Ident {
                let name_tok = open_p - 1;
                if let Some(rspec) = try_parse_type_slice(
                    self.src,
                    self.tokens,
                    cur_start,
                    name_tok,
                    &self.known_types,
                ) {
                    let rty = self.ctx.types.resolve_parsed_type(&rspec, self.type_subst)?;
                    let is_dim3_ctor = !has_extern
                        && self
                            .ctx
                            .types
                            .dim3_struct_and_type()
                            .is_some_and(|(_, dt)| rty == dt)
                        && !(open_p + 2 == end - 1
                            && self.tokens.kinds[open_p + 1] == TokKind::KwVoid);
                    if !is_dim3_ctor
                        && let Ok((params, variadic)) = parse_param_list(
                            self.src,
                            self.tokens,
                            self.dyck,
                            open_p,
                            self.ctx.types,
                            self.type_subst,
                        )
                    {
                        let fn_name = self.tokens.text(self.src, name_tok).to_string();
                        let ptys: Vec<TypeId> = params.into_iter().map(|(_, t)| t).collect();
                        self.ctx.types.func_ret_types.insert(fn_name.clone(), rty);
                        self.ctx.extra_func_sigs.insert(
                            fn_name.clone(),
                            (rty, ptys.clone(), ExecSpace::Host, variadic),
                        );
                        self.ctx.auto_externs.push(HirExternFunc {
                            name: fn_name,
                            exec_space: ExecSpace::Host,
                            ret_ty: rty,
                            param_tys: ptys,
                            variadic,
                        });
                        return Ok(Some(Vec::new()));
                    }
                }
            }
        }

        // Split top-level commas (`int a = 1, b = 2`) if any.
        let mut commas = Vec::new();
        for k in cur_start..end {
            if self.dyck.depth[k] == base_d && self.tokens.kinds[k] == TokKind::Comma {
                commas.push(k);
            }
        }

        let first_seg_end = commas.first().copied().unwrap_or(end);
        let mut first_eq = None;
        for k in cur_start..first_seg_end {
            if self.dyck.depth[k] == base_d && self.tokens.kinds[k] == TokKind::Assign {
                first_eq = Some(k);
                break;
            }
        }
        let first_lhs_end = first_eq.unwrap_or(first_seg_end);

        // C++-style `dim3 grid(4, 1, 1);` constructor variable declaration
        if !has_static
            && !has_extern
            && first_eq.is_none()
            && commas.is_empty()
            && self.tokens.kinds[end - 1] == TokKind::RParen
        {
            let open_p = self.dyck.match_idx[end - 1] as usize;
            if open_p > cur_start + 1 && self.tokens.kinds[open_p - 1] == TokKind::Ident {
                let name_tok = open_p - 1;
                if let Some(spec) = try_parse_type_slice(
                    self.src,
                    self.tokens,
                    cur_start,
                    name_tok,
                    &self.known_types,
                ) {
                    let ty = self.ctx.types.resolve_parsed_type(&spec, self.type_subst)?;
                    if let Some((_, dim3_tid)) = self.ctx.types.dim3_struct_and_type()
                        && ty == dim3_tid
                    {
                        let var_name = self.tokens.text(self.src, name_tok).to_string();
                        let sym = self.declare_sym(var_name, ty, scope, false);
                        let init = self.lower_dim3_ctor_paren(open_p, end - 1, scope)?;
                        let sid = self.push_stmt(
                            HirStmt::VarDecl {
                                sym,
                                init: Some(init),
                            },
                            scope,
                        );
                        return Ok(Some(vec![sid]));
                    }
                }
            }
        }

        // Guard against misclassifying a binary multiplication `TypeOrShadowedVar * expr` as a pointer declaration
        // when `first_lhs_end` begins with a bare non-typedef struct/enum tag that is shadowed by an in-scope variable/global!
        if !has_static
            && !has_extern
            && self.tokens.kinds[cur_start] == TokKind::Ident
        {
            let lead_ident = self.tokens.text(self.src, cur_start);
            let is_real_td = self.ctx.types.typedefs.contains_key(lead_ident)
                || self.type_subst.contains_key(lead_ident)
                || crate::c99_ext::is_builtin_c99_typedef(lead_ident)
                || lead_ident == "dim3";
            if !is_real_td
                && (self.lookup_local_binding(lead_ident, scope).is_some()
                    || self.lookup_global_or_extern(lead_ident).is_some()
                    || self.ctx.types.enum_consts.contains_key(lead_ident))
            {
                return Ok(None);
            }
            if is_real_td && self.lookup_local_binding(lead_ident, scope).is_some() {
                return Ok(None);
            }
        }

        // Block-scope `static`/`extern` objects (with or without thread storage).
        if has_static || has_extern {
            self.parse_block_global(
                cur_start, first_seg_end, None, lead_local_attrs.aligned, storage, scope,
            )?;

            if !commas.is_empty() {
                let mut base_end = first_lhs_end;
                while base_end > cur_start && self.tokens.kinds[base_end - 1] == TokKind::RBracket {
                    base_end = self.dyck.match_idx[base_end - 1] as usize;
                }
                if base_end > cur_start && self.tokens.kinds[base_end - 1] == TokKind::Ident {
                    base_end -= 1;
                }
                while base_end > cur_start
                    && matches!(
                        self.tokens.kinds[base_end - 1],
                        TokKind::Star | TokKind::KwConst | TokKind::KwVolatile
                    )
                {
                    base_end -= 1;
                }
                while base_end < first_lhs_end
                    && matches!(
                        self.tokens.kinds[base_end],
                        TokKind::KwConst | TokKind::KwVolatile
                    )
                {
                    base_end += 1;
                }
                let base_spec = global_base_spec(
                    self.src,
                    self.tokens,
                    self.dyck,
                    cur_start,
                    base_end,
                    &self.known_types,
                )
                .ok_or_else(|| "invalid base type in multi-variable static declaration".to_string())?;
                let base_ty = self
                    .ctx
                    .types
                    .resolve_parsed_type(&base_spec, self.type_subst)?;
                let base_is_const =
                    (cur_start..base_end).any(|k| self.tokens.kinds[k] == TokKind::KwConst);
                for (ci, &cpos) in commas.iter().enumerate() {
                    let seg_s = cpos + 1;
                    let seg_e = commas.get(ci + 1).copied().unwrap_or(end);
                    self.parse_block_global(
                        seg_s,
                        seg_e,
                        Some((base_ty, base_is_const)),
                        lead_local_attrs.aligned,
                        storage,
                        scope,
                    )?;
                }
            }
            return Ok(Some(Vec::new()));
        }

        let local_decl_attrs = if saw_lead_align_or_attr
            || (cur_start..end).any(|k| {
                self.dyck.depth[k] == base_d
                    && (crate::simd::is_gnu_attribute_at(self.src, self.tokens, self.dyck, k)
                        .is_some()
                        || crate::simd::is_bracket_attribute_at(self.tokens, self.dyck, k)
                            .is_some()
                        || crate::simd::is_c11_alignas_at(self.src, self.tokens, self.dyck, k)
                            .is_some())
            })
        {
            crate::simd::scan_gnu_decl_attrs_in_range_with_types(
                self.src,
                self.tokens,
                self.dyck,
                start,
                end,
                base_d,
                Some(self.ctx.types),
            )?
        } else {
            crate::simd::ParsedGnuDeclAttrs::default()
        };
        let td_local_align = lookup_leading_typedef_alignment(
            self.src,
            self.tokens,
            self.dyck,
            cur_start,
            first_lhs_end,
            self.ctx.types,
        );
        let local_extra_align = match (local_decl_attrs.aligned, td_local_align) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        // Check for host 1-D C99 Variable-Length Array (`T vla[runtime_expr];`) when constant bound evaluation fails!
        let mut first_vla: Option<(String, TypeId, (usize, usize))> = None;
        let first_decl_res = parse_c99_declarator(
            self.src,
            self.tokens,
            self.dyck,
            cur_start,
            first_lhs_end,
            self.ctx.types,
            self.type_subst,
        );
        let first_decl_opt = match first_decl_res {
            Ok(opt) => opt,
            Err(e) => {
                if self.exec_space == ExecSpace::Host
                    && !has_extern
                    && first_lhs_end >= cur_start + 3
                    && self.tokens.kinds[first_lhs_end - 1] == TokKind::RBracket
                {
                    let rbr = first_lhs_end - 1;
                    let lbr = self.dyck.match_idx[rbr] as usize;
                    if lbr > cur_start
                        && lbr + 1 < rbr
                        && self.dyck.depth[lbr] == base_d
                        && eval_const_int_tokens(
                            self.src,
                            self.tokens,
                            self.dyck,
                            lbr + 1,
                            rbr,
                            self.ctx.types,
                        )
                        .is_err()
                        && let Ok(Some(elem_decl)) = parse_c99_declarator(
                            self.src,
                            self.tokens,
                            self.dyck,
                            cur_start,
                            lbr,
                            self.ctx.types,
                            self.type_subst,
                        )
                        && elem_decl.unsized_array_elem.is_none()
                    {
                        first_vla = Some((elem_decl.name, elem_decl.ty, (lbr + 1, rbr)));
                        None
                    } else {
                        return Err(e);
                    }
                } else {
                    return Err(e);
                }
            }
        };

        let mut out_stmts = if let Some((vla_name, vla_elem_ty, vla_bound)) = first_vla {
            self.emit_local_vla_decl(
                vla_name,
                vla_elem_ty,
                vla_bound,
                first_eq.is_some(),
                scope,
            )?
        } else {
            let Some(first_decl) = first_decl_opt else {
                return Ok(None);
            };
            let prev_syms_len = self.symbols.len();
            let sids = self.emit_local_var_decl_with_init(
                first_decl.name,
                first_decl.ty,
                first_decl.unsized_array_elem,
                first_eq.map(|eq| (eq + 1, first_seg_end)),
                scope,
            )?;
            if let Some(al) = local_extra_align
                && al > 1
                && self.symbols.len() > prev_syms_len
            {
                self.symbols[prev_syms_len].storage = HirVarStorage::AutoAligned { align: al };
            }
            sids
        };

        if !commas.is_empty() {
            // Extract shared base type before first declarator's pointer stars / identifier.
            let mut base_end = first_lhs_end;
            while base_end > cur_start
                && (self.tokens.kinds[base_end - 1] == TokKind::RBracket
                    || (start..base_end).any(|a| {
                        crate::simd::is_gnu_attribute_at(self.src, self.tokens, self.dyck, a)
                            .or_else(|| crate::simd::is_bracket_attribute_at(self.tokens, self.dyck, a))
                            .or_else(|| crate::simd::is_c11_alignas_at(self.src, self.tokens, self.dyck, a))
                            == Some(base_end)
                    }))
            {
                if self.tokens.kinds[base_end - 1] == TokKind::RBracket {
                    base_end = self.dyck.match_idx[base_end - 1] as usize;
                } else {
                    let attr_s = (cur_start..base_end)
                        .find(|&a| {
                            crate::simd::is_gnu_attribute_at(self.src, self.tokens, self.dyck, a)
                                .or_else(|| crate::simd::is_bracket_attribute_at(self.tokens, self.dyck, a))
                                .or_else(|| crate::simd::is_c11_alignas_at(self.src, self.tokens, self.dyck, a))
                                == Some(base_end)
                        })
                        .unwrap();
                    base_end = attr_s;
                }
            }
            if base_end > cur_start && self.tokens.kinds[base_end - 1] == TokKind::Ident {
                base_end -= 1;
            }
            while base_end > cur_start
                && matches!(
                    self.tokens.kinds[base_end - 1],
                    TokKind::Star | TokKind::KwConst | TokKind::KwVolatile
                )
            {
                base_end -= 1;
            }
            while base_end < first_lhs_end
                && matches!(
                    self.tokens.kinds[base_end],
                    TokKind::KwConst | TokKind::KwVolatile
                )
            {
                base_end += 1;
            }
            let base_spec =
                try_parse_type_slice(self.src, self.tokens, cur_start, base_end, &self.known_types)
                    .ok_or_else(|| "invalid base type in multi-variable declaration".to_string())?;
            let base_ty = self
                .ctx
                .types
                .resolve_parsed_type(&base_spec, self.type_subst)?;

            for (ci, &cpos) in commas.iter().enumerate() {
                let seg_s = cpos + 1;
                let seg_e = commas.get(ci + 1).copied().unwrap_or(end);
                let mut eq_pos = None;
                for k in seg_s..seg_e {
                    if self.dyck.depth[k] == base_d && self.tokens.kinds[k] == TokKind::Assign {
                        eq_pos = Some(k);
                        break;
                    }
                }
                let lhs_e = eq_pos.unwrap_or(seg_e);
                match self.parse_local_sub_declarator(seg_s, lhs_e, base_ty) {
                    Ok((vname, vty, unsized_elem)) => {
                        let prev_syms_len = self.symbols.len();
                        let sub = self.emit_local_var_decl_with_init(
                            vname,
                            vty,
                            unsized_elem,
                            eq_pos.map(|eq| (eq + 1, seg_e)),
                            scope,
                        )?;
                        if let Some(al) = local_extra_align
                            && al > 1
                            && self.symbols.len() > prev_syms_len
                        {
                            self.symbols[prev_syms_len].storage =
                                HirVarStorage::AutoAligned { align: al };
                        }
                        out_stmts.extend(sub);
                    }
                    Err(sub_err) => {
                        if self.exec_space == ExecSpace::Host
                            && lhs_e >= seg_s + 2
                            && self.tokens.kinds[lhs_e - 1] == TokKind::RBracket
                        {
                            let rbr = lhs_e - 1;
                            let lbr = self.dyck.match_idx[rbr] as usize;
                            if lbr > seg_s
                                && lbr + 1 < rbr
                                && self.dyck.depth[lbr] == base_d
                                && eval_const_int_tokens(
                                    self.src,
                                    self.tokens,
                                    self.dyck,
                                    lbr + 1,
                                    rbr,
                                    self.ctx.types,
                                )
                                .is_err()
                                && let Ok((vname, elem_ty)) = parse_sub_declarator_with_base(
                                    self.src,
                                    self.tokens,
                                    self.dyck,
                                    seg_s,
                                    lbr,
                                    base_ty,
                                    self.ctx.types,
                                )
                            {
                                let sub = self.emit_local_vla_decl(
                                    vname,
                                    elem_ty,
                                    (lbr + 1, rbr),
                                    eq_pos.is_some(),
                                    scope,
                                )?;
                                out_stmts.extend(sub);
                                continue;
                            }
                        }
                        return Err(sub_err);
                    }
                }
            }
        }

        Ok(Some(out_stmts))
    }

    /// Lower a CUDA `__shared__` declaration (qualifiers already stripped, `start..end` is the
    /// declarator and optional scalar initializer):
    /// - `__shared__ T v;` / `__shared__ T v[N];`: statically sized `.shared` storage, and
    /// - `extern __shared__ T v[];`: the launch-time-sized dynamic shared memory block.
    fn parse_shared_var_decl(
        &mut self,
        start: usize,
        end: usize,
        has_extern: bool,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        let base_d = self.dyck.depth[start];
        let eq_pos = (start..end)
            .find(|&k| self.dyck.depth[k] == base_d && self.tokens.kinds[k] == TokKind::Assign);
        let decl_end = eq_pos.unwrap_or(end);
        let Some(decl) = parse_c99_declarator(
            self.src,
            self.tokens,
            self.dyck,
            start,
            decl_end,
            self.ctx.types,
            self.type_subst,
        )?
        else {
            return Err("malformed `__shared__` variable declaration".to_string());
        };
        let var_name = decl.name;

        if let Some(elem_ty) = decl.unsized_array_elem {
            if !has_extern {
                return Err(format!(
                    "unsized array `{var_name}[]` requires `extern __shared__`"
                ));
            }
            let ptr_ty = self.ctx.types.intern_ptr(elem_ty);
            let sym = self.declare_sym_with_storage(
                var_name,
                ptr_ty,
                scope,
                false,
                HirVarStorage::SharedExternDynamic { align: 16 },
            );
            return Ok(vec![self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope)]);
        }

        let var_ty = decl.ty;
        let is_array = matches!(self.ctx.types.get(var_ty), HirType::Array { .. });
        if is_array && eq_pos.is_some() {
            return Err(format!(
                "`__shared__` array `{var_name}` cannot have an initializer"
            ));
        }
        let storage = HirVarStorage::SharedStatic {
            byte_size: self.ctx.types.size_of(var_ty).max(4),
            align: self.ctx.types.align_of(var_ty).max(4),
        };
        let sym = self.declare_sym_with_storage(var_name, var_ty, scope, false, storage);
        let init = match eq_pos {
            Some(eq) => {
                let raw = self.lower_expr_span(eq + 1, end, scope)?;
                Some(self.coerce_op(raw, var_ty))
            }
            None => None,
        };
        Ok(vec![self.push_stmt(HirStmt::VarDecl { sym, init }, scope)])
    }

    fn ptr_to_sym_byte_offset(
        &mut self,
        sym: HirSymId,
        root_ty: TypeId,
        byte_off: u32,
        target_ty: TypeId,
    ) -> HirOpId {
        let root_pty = self.ctx.types.intern_ptr(root_ty);
        let dst_pty = self.ctx.types.intern_ptr(target_ty);
        let var_op = self.push_op(HirOpKind::Var(sym), root_ty);
        let base_ptr = if matches!(self.ctx.types.get(root_ty), HirType::Array { .. }) {
            self.push_op(
                HirOpKind::Cast {
                    arg: var_op,
                    target_ty: root_pty,
                },
                root_pty,
            )
        } else {
            self.push_op(
                HirOpKind::Unary {
                    op: HirUnaryOp::AddrOf,
                    arg: var_op,
                },
                root_pty,
            )
        };
        if byte_off == 0 {
            if root_pty == dst_pty {
                base_ptr
            } else {
                self.push_op(
                    HirOpKind::Cast {
                        arg: base_ptr,
                        target_ty: dst_pty,
                    },
                    dst_pty,
                )
            }
        } else {
            let u8_pty = self.ctx.types.intern_ptr(HirTypeTable::U8);
            let byte_ptr = self.push_op(
                HirOpKind::Cast {
                    arg: base_ptr,
                    target_ty: u8_pty,
                },
                u8_pty,
            );
            let off_op = self.push_op(HirOpKind::ConstInt(i64::from(byte_off)), HirTypeTable::I64);
            let elem_op = self.push_op(
                HirOpKind::Index {
                    base: byte_ptr,
                    index: off_op,
                },
                HirTypeTable::U8,
            );
            let shifted_ptr = self.push_op(
                HirOpKind::Unary {
                    op: HirUnaryOp::AddrOf,
                    arg: elem_op,
                },
                u8_pty,
            );
            self.push_op(
                HirOpKind::Cast {
                    arg: shifted_ptr,
                    target_ty: dst_pty,
                },
                dst_pty,
            )
        }
    }

    fn resolve_runtime_struct_designator_step(
        types: &HirTypeTable,
        sid: StructId,
        struct_byte_off: u32,
        fname: &str,
    ) -> Result<(usize, RuntimeInitPlace), String> {
        let sdef = &types.structs[sid.0 as usize];
        for (ord_idx, &mref) in sdef.member_order.iter().enumerate() {
            match mref {
                HirAggMemberRef::RegularField(fidx) => {
                    let (ref n, fty) = sdef.fields[fidx as usize];
                    let foff = struct_byte_off + sdef.layout.field_offsets[fidx as usize];
                    if n == fname {
                        return Ok((
                            ord_idx,
                            RuntimeInitPlace::Typed {
                                ty: fty,
                                byte_off: foff,
                            },
                        ));
                    }
                    if n.starts_with("__gpucc_anon_f_")
                        && let HirType::Struct(sub_sid) = *types.get(fty)
                        && let Ok((_, sub_place)) = Self::resolve_runtime_struct_designator_step(
                            types, sub_sid, foff, fname,
                        )
                    {
                        return Ok((ord_idx, sub_place));
                    }
                }
                HirAggMemberRef::Bitfield(bidx) => {
                    if sdef.bitfields[bidx as usize].name == fname {
                        return Ok((
                            ord_idx,
                            RuntimeInitPlace::Bitfield {
                                sid,
                                bf_idx: bidx,
                                struct_byte_off,
                            },
                        ));
                    }
                }
            }
        }
        Err(format!(
            "unknown field `{fname}` in designated initializer for `{}`",
            sdef.name
        ))
    }

    fn resolve_runtime_designator_chain(
        &self,
        root_ty: TypeId,
        root_byte_off: u32,
        desig_s: usize,
        desig_e: usize,
    ) -> Result<(usize, RuntimeInitPlace), String> {
        let mut i = desig_s;
        let mut first_ord: Option<usize> = None;
        let mut place = RuntimeInitPlace::Typed {
            ty: root_ty,
            byte_off: root_byte_off,
        };
        while i < desig_e {
            let RuntimeInitPlace::Typed { ty, byte_off } = place else {
                return Err("cannot nest designator inside a bit-field".to_string());
            };
            match self.tokens.kinds[i] {
                TokKind::Dot => {
                    i += 1;
                    if i >= desig_e || self.tokens.kinds[i] != TokKind::Ident {
                        return Err("expected field name after `.` in designator".to_string());
                    }
                    let fname = self.tokens.text(self.src, i);
                    let HirType::Struct(sid) = *self.ctx.types.get(ty) else {
                        return Err("`.field` designator used on non-struct/union".to_string());
                    };
                    let (ord, next_p) = Self::resolve_runtime_struct_designator_step(
                        self.ctx.types,
                        sid,
                        byte_off,
                        fname,
                    )?;
                    if first_ord.is_none() {
                        first_ord = Some(ord);
                    }
                    place = next_p;
                    i += 1;
                }
                TokKind::LBracket => {
                    let rbr = self.dyck.match_idx[i] as usize;
                    if rbr >= desig_e {
                        return Err("unclosed `[` in array designator".to_string());
                    }
                    let idx_val = eval_const_int_tokens(
                        self.src,
                        self.tokens,
                        self.dyck,
                        i + 1,
                        rbr,
                        self.ctx.types,
                    )?;
                    let HirType::Array { elem, len } = *self.ctx.types.get(ty) else {
                        return Err("`[idx]` designator used on non-array".to_string());
                    };
                    if idx_val < 0 || idx_val as u32 >= len {
                        return Err(format!(
                            "array designator index {idx_val} out of bounds 0..{len}"
                        ));
                    }
                    let idx = idx_val as u32;
                    if first_ord.is_none() {
                        first_ord = Some(idx as usize);
                    }
                    let elem_sz = self.ctx.types.size_of(elem);
                    place = RuntimeInitPlace::Typed {
                        ty: elem,
                        byte_off: byte_off + idx * elem_sz,
                    };
                    i = rbr + 1;
                }
                _ => {
                    return Err(format!(
                        "unexpected token `{}` in designator",
                        self.tokens.text(self.src, i)
                    ));
                }
            }
        }
        Ok((first_ord.unwrap_or(0), place))
    }

    fn collect_runtime_leaf_places(
        types: &HirTypeTable,
        ty: TypeId,
        byte_off: u32,
        out: &mut Vec<RuntimeInitPlace>,
    ) {
        match *types.get(ty) {
            HirType::Array { elem, len } => {
                let elem_sz = types.size_of(elem);
                for k in 0..len {
                    Self::collect_runtime_leaf_places(types, elem, byte_off + k * elem_sz, out);
                }
            }
            HirType::Struct(sid) if types.complex_elem(ty).is_none() => {
                let sdef = &types.structs[sid.0 as usize];
                let limit = if sdef.is_union {
                    sdef.member_order.len().min(1)
                } else {
                    sdef.member_order.len()
                };
                for &mref in &sdef.member_order[..limit] {
                    match mref {
                        HirAggMemberRef::RegularField(fidx) => {
                            let fty = sdef.fields[fidx as usize].1;
                            let foff = byte_off + sdef.layout.field_offsets[fidx as usize];
                            Self::collect_runtime_leaf_places(types, fty, foff, out);
                        }
                        HirAggMemberRef::Bitfield(bidx) => {
                            out.push(RuntimeInitPlace::Bitfield {
                                sid,
                                bf_idx: bidx,
                                struct_byte_off: byte_off,
                            });
                        }
                    }
                }
            }
            _ => out.push(RuntimeInitPlace::Typed { ty, byte_off }),
        }
    }

    fn try_lower_direct_sub_struct_expr(
        &mut self,
        start: usize,
        end: usize,
        expected_ty: TypeId,
        scope: HirScopeId,
    ) -> Option<(Vec<HirStmtId>, HirOpId)> {
        if !matches!(self.ctx.types.get(expected_ty), HirType::Struct(_)) {
            return None;
        }
        let snap_ops = self.ops.len();
        let snap_args = self.call_args.len();
        let snap_stmts = self.stmts.len();
        let snap_blocks = self.block_items.len();
        let snap_pre = self.pending_pre_stmts.len();
        let snap_syms = self.symbols.len();
        let snap_ast_p = self.ast_parents.len();
        let snap_strs = self.ctx.rodata_strings.len();
        let snap_insts = self.ctx.instantiation_requests.len();
        let snap_auto_ext = self.ctx.auto_externs.len();
        let snap_extra_sigs = self.ctx.extra_func_sigs.clone();
        let snap_fn_rets = self.ctx.types.func_ret_types.clone();
        let snap_tcalls = *self.ctx.total_template_calls;

        if let Ok(op) = self.lower_expr_span(start, end, scope)
            && self.ops[op.0 as usize].ty == expected_ty
        {
            let hoisted = self.pending_pre_stmts.split_off(snap_pre);
            return Some((hoisted, op));
        }

        self.ops.truncate(snap_ops);
        self.call_args.truncate(snap_args);
        self.stmts.truncate(snap_stmts);
        self.block_items.truncate(snap_blocks);
        self.pending_pre_stmts.truncate(snap_pre);
        self.symbols.truncate(snap_syms);
        self.ast_parents.truncate(snap_ast_p);
        self.ast_is_scope.truncate(snap_ast_p);
        self.scope_decls.truncate(snap_ast_p);
        self.local_static_scopes.truncate(snap_ast_p);
        self.ctx.rodata_strings.truncate(snap_strs);
        self.ctx.instantiation_requests.truncate(snap_insts);
        self.ctx.auto_externs.truncate(snap_auto_ext);
        *self.ctx.extra_func_sigs = snap_extra_sigs;
        self.ctx.types.func_ret_types = snap_fn_rets;
        *self.ctx.total_template_calls = snap_tcalls;
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_runtime_place_init(
        &mut self,
        sym: HirSymId,
        root_ty: TypeId,
        place: RuntimeInitPlace,
        start: usize,
        end: usize,
        scope: HirScopeId,
        stmts: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        match place {
            RuntimeInitPlace::Typed { ty, byte_off } => {
                self.emit_runtime_agg_or_scalar_init(sym, root_ty, ty, byte_off, start, end, scope, stmts)
            }
            RuntimeInitPlace::Bitfield {
                sid,
                bf_idx,
                struct_byte_off,
            } => {
                let (s, e) = if start < end && self.tokens.kinds[start] == TokKind::LBrace {
                    let items = split_brace_init_items(self.tokens, self.dyck, start);
                    if items.is_empty() {
                        return Ok(());
                    }
                    items[0]
                } else {
                    (start, end)
                };
                let pre_mark = self.pending_pre_stmts.len();
                let raw_val = self.lower_expr_span(s, e, scope)?;
                let hoisted = self.pending_pre_stmts.split_off(pre_mark);
                stmts.extend(hoisted);
                let bf_ty =
                    self.ctx.types.structs[sid.0 as usize].bitfields[bf_idx as usize].expr_type();
                let coerced = self.coerce_op(raw_val, bf_ty);
                let struct_ty = self.ctx.types.type_id_for_struct(sid);
                let sptr = self.ptr_to_sym_byte_offset(sym, root_ty, struct_byte_off, struct_ty);
                stmts.push(self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Field {
                            base: sptr,
                            struct_id: sid,
                            field_idx: BITFIELD_MEMBER_FLAG | bf_idx,
                            is_arrow: true,
                        },
                        value: coerced,
                    },
                    scope,
                ));
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_runtime_agg_or_scalar_init(
        &mut self,
        sym: HirSymId,
        root_ty: TypeId,
        ty: TypeId,
        byte_off: u32,
        start: usize,
        end: usize,
        scope: HirScopeId,
        stmts: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        if start >= end {
            return Ok(());
        }
        match self.ctx.types.get(ty).clone() {
            HirType::Array { elem, len } => {
                if len == 0
                    && !crate::c99_ext::is_empty_brace_initializer(self.tokens, self.dyck, start, end)
                {
                    return Err(crate::c99_ext::FLEXIBLE_ARRAY_INIT_ERR.to_string());
                }
                let is_char_elem = matches!(self.ctx.types.get(elem), HirType::I8 | HirType::U8);
                let str_opt = if is_char_elem {
                    decode_concatenated_string_tokens(self.src, self.tokens, start, end).or_else(
                        || {
                            if self.tokens.kinds[start] == TokKind::LBrace {
                                let items = split_brace_init_items(self.tokens, self.dyck, start);
                                if items.len() == 1 {
                                    return decode_concatenated_string_tokens(
                                        self.src,
                                        self.tokens,
                                        items[0].0,
                                        items[0].1,
                                    );
                                }
                            }
                            None
                        },
                    )
                } else {
                    None
                };
                if let Some(s) = str_opt {
                    let bytes = string_literal_bytes(&s);
                    let written = bytes.len().min(len as usize);
                    for (idx, &b) in bytes.iter().take(written).enumerate() {
                        if b == 0 {
                            continue;
                        }
                        let elem_ptr = self.ptr_to_sym_byte_offset(
                            sym,
                            root_ty,
                            byte_off + (idx as u32),
                            elem,
                        );
                        let val_op = self.push_op(HirOpKind::ConstInt(i64::from(b)), elem);
                        stmts.push(self.push_stmt(
                            HirStmt::Assign {
                                target: HirLValue::Deref(elem_ptr),
                                value: val_op,
                            },
                            scope,
                        ));
                    }
                    return Ok(());
                }

                if self.tokens.kinds[start] != TokKind::LBrace {
                    return Err(
                        "local array initializer must be `{...}` or string literal".to_string()
                    );
                }
                let items = split_brace_init_items(self.tokens, self.dyck, start);
                let elem_sz = self.ctx.types.size_of(elem);
                let elem_is_sub_agg = self.ctx.types.complex_elem(elem).is_none()
                    && matches!(
                        self.ctx.types.get(elem),
                        HirType::Array { .. } | HirType::Struct(_)
                    );
                let elem_is_char_arr = matches!(
                    self.ctx.types.get(elem),
                    HirType::Array { elem: ce, .. } if matches!(self.ctx.types.get(*ce), HirType::I8 | HirType::U8)
                );

                let mut cur_idx = 0usize;
                let mut item_i = 0usize;
                while item_i < items.len() {
                    let (is, ie) = items[item_i];
                    if let Some(eq_tok) = split_item_designator_eq(self.tokens, self.dyck, is, ie) {
                        let (first_ord, place) =
                            self.resolve_runtime_designator_chain(ty, byte_off, is, eq_tok)?;
                        self.emit_runtime_place_init(
                            sym,
                            root_ty,
                            place,
                            eq_tok + 1,
                            ie,
                            scope,
                            stmts,
                        )?;
                        cur_idx = first_ord + 1;
                        item_i += 1;
                        continue;
                    }
                    if cur_idx >= len as usize {
                        break;
                    }
                    let elem_off = byte_off + (cur_idx as u32) * elem_sz;
                    let is_str_for_char_arr = elem_is_char_arr
                        && decode_concatenated_string_tokens(self.src, self.tokens, is, ie)
                            .is_some();
                    if elem_is_sub_agg
                        && self.tokens.kinds[is] != TokKind::LBrace
                        && !is_str_for_char_arr
                    {
                        if let Some((hoisted, sub_op)) =
                            self.try_lower_direct_sub_struct_expr(is, ie, elem, scope)
                        {
                            stmts.extend(hoisted);
                            let dst_ptr = self.ptr_to_sym_byte_offset(sym, root_ty, elem_off, elem);
                            stmts.push(self.push_stmt(
                                HirStmt::Assign {
                                    target: HirLValue::Deref(dst_ptr),
                                    value: sub_op,
                                },
                                scope,
                            ));
                            cur_idx += 1;
                            item_i += 1;
                            continue;
                        }
                        let mut leaves = Vec::new();
                        Self::collect_runtime_leaf_places(
                            self.ctx.types,
                            elem,
                            elem_off,
                            &mut leaves,
                        );
                        if leaves.is_empty() {
                            item_i += 1;
                        } else {
                            for leaf in leaves {
                                if item_i >= items.len() {
                                    break;
                                }
                                let (ls, le) = items[item_i];
                                if split_item_designator_eq(self.tokens, self.dyck, ls, le)
                                    .is_some()
                                    || self.tokens.kinds[ls] == TokKind::LBrace
                                {
                                    break;
                                }
                                self.emit_runtime_place_init(
                                    sym, root_ty, leaf, ls, le, scope, stmts,
                                )?;
                                item_i += 1;
                            }
                        }
                        cur_idx += 1;
                        continue;
                    }
                    self.emit_runtime_agg_or_scalar_init(
                        sym, root_ty, elem, elem_off, is, ie, scope, stmts,
                    )?;
                    cur_idx += 1;
                    item_i += 1;
                }
                Ok(())
            }
            HirType::Struct(sid) if self.ctx.types.complex_elem(ty).is_none() => {
                if self.tokens.kinds[start] != TokKind::LBrace {
                    let pre_mark = self.pending_pre_stmts.len();
                    let raw_val = self.lower_expr_span(start, end, scope)?;
                    let hoisted = self.pending_pre_stmts.split_off(pre_mark);
                    stmts.extend(hoisted);
                    let coerced = self.coerce_op(raw_val, ty);
                    let dst_ptr = self.ptr_to_sym_byte_offset(sym, root_ty, byte_off, ty);
                    stmts.push(self.push_stmt(
                        HirStmt::Assign {
                            target: HirLValue::Deref(dst_ptr),
                            value: coerced,
                        },
                        scope,
                    ));
                    return Ok(());
                }

                let items = split_brace_init_items(self.tokens, self.dyck, start);
                let sdef = self.ctx.types.structs[sid.0 as usize].clone();
                let max_members = if sdef.is_union {
                    sdef.member_order.len().min(1)
                } else {
                    sdef.member_order.len()
                };

                let mut cur_ord = 0usize;
                let mut item_i = 0usize;
                while item_i < items.len() {
                    let (is, ie) = items[item_i];
                    if let Some(eq_tok) = split_item_designator_eq(self.tokens, self.dyck, is, ie) {
                        let (first_ord, place) =
                            self.resolve_runtime_designator_chain(ty, byte_off, is, eq_tok)?;
                        self.emit_runtime_place_init(
                            sym,
                            root_ty,
                            place,
                            eq_tok + 1,
                            ie,
                            scope,
                            stmts,
                        )?;
                        cur_ord = first_ord + 1;
                        item_i += 1;
                        continue;
                    }
                    if cur_ord >= max_members {
                        break;
                    }
                    match sdef.member_order[cur_ord] {
                        HirAggMemberRef::RegularField(fidx) => {
                            let fty = sdef.fields[fidx as usize].1;
                            let foff = byte_off + sdef.layout.field_offsets[fidx as usize];
                            let f_is_sub_agg = self.ctx.types.complex_elem(fty).is_none()
                                && matches!(
                                    self.ctx.types.get(fty),
                                    HirType::Array { .. } | HirType::Struct(_)
                                );
                            let f_is_char_arr = matches!(
                                self.ctx.types.get(fty),
                                HirType::Array { elem: ce, .. } if matches!(self.ctx.types.get(*ce), HirType::I8 | HirType::U8)
                            );
                            let is_str_for_char_arr = f_is_char_arr
                                && decode_concatenated_string_tokens(
                                    self.src,
                                    self.tokens,
                                    is,
                                    ie,
                                )
                                .is_some();
                            if f_is_sub_agg
                                && self.tokens.kinds[is] != TokKind::LBrace
                                && !is_str_for_char_arr
                            {
                                if let Some((hoisted, sub_op)) =
                                    self.try_lower_direct_sub_struct_expr(is, ie, fty, scope)
                                {
                                    stmts.extend(hoisted);
                                    let dst_ptr =
                                        self.ptr_to_sym_byte_offset(sym, root_ty, foff, fty);
                                    stmts.push(self.push_stmt(
                                        HirStmt::Assign {
                                            target: HirLValue::Deref(dst_ptr),
                                            value: sub_op,
                                        },
                                        scope,
                                    ));
                                    item_i += 1;
                                } else {
                                    let mut leaves = Vec::new();
                                    Self::collect_runtime_leaf_places(
                                        self.ctx.types,
                                        fty,
                                        foff,
                                        &mut leaves,
                                    );
                                    if leaves.is_empty() {
                                        item_i += 1;
                                    } else {
                                        for leaf in leaves {
                                            if item_i >= items.len() {
                                                break;
                                            }
                                            let (ls, le) = items[item_i];
                                            if split_item_designator_eq(
                                                self.tokens,
                                                self.dyck,
                                                ls,
                                                le,
                                            )
                                            .is_some()
                                                || self.tokens.kinds[ls] == TokKind::LBrace
                                            {
                                                break;
                                            }
                                            self.emit_runtime_place_init(
                                                sym, root_ty, leaf, ls, le, scope, stmts,
                                            )?;
                                            item_i += 1;
                                        }
                                    }
                                }
                            } else {
                                self.emit_runtime_agg_or_scalar_init(
                                    sym, root_ty, fty, foff, is, ie, scope, stmts,
                                )?;
                                item_i += 1;
                            }
                        }
                        HirAggMemberRef::Bitfield(bidx) => {
                            self.emit_runtime_place_init(
                                sym,
                                root_ty,
                                RuntimeInitPlace::Bitfield {
                                    sid,
                                    bf_idx: bidx,
                                    struct_byte_off: byte_off,
                                },
                                is,
                                ie,
                                scope,
                                stmts,
                            )?;
                            item_i += 1;
                        }
                    }
                    cur_ord += 1;
                }
                Ok(())
            }
            HirType::Vector { .. } => {
                // Brace-elided `{0}` for a tuple/array reaches the first
                // vector as a scalar zero, not a scalar-to-vector cast.
                if end == start + 1 && self.tokens.text(self.src, start) == "0" {
                    let len = self.ctx.types.size_of(ty);
                    stmts.push(self.push_stmt(
                        HirStmt::ZeroBytes {
                            sym,
                            offset: byte_off,
                            len,
                        },
                        scope,
                    ));
                    return Ok(());
                }
                let pre_mark = self.pending_pre_stmts.len();
                let vec_val = if self.tokens.kinds[start] == TokKind::LBrace {
                    let items = split_brace_init_items(self.tokens, self.dyck, start);
                    let mut elem_ops = Vec::with_capacity(items.len());
                    for (es, ee) in items {
                        elem_ops.push(self.lower_expr_span(es, ee, scope)?);
                    }
                    crate::simd::build_vector_from_elements(
                        ty,
                        &elem_ops,
                        &mut self.ops,
                        self.ctx.types,
                        |ops, _types, op, dst_ty| {
                            let cur_ty = ops[op.0 as usize].ty;
                            if cur_ty == dst_ty || dst_ty == HirTypeTable::VOID {
                                op
                            } else {
                                let id = HirOpId(ops.len() as u32);
                                ops.push(HirOp {
                                    kind: HirOpKind::Cast {
                                        arg: op,
                                        target_ty: dst_ty,
                                    },
                                    ty: dst_ty,
                                });
                                id
                            }
                        },
                    )?
                } else {
                    let raw = self.lower_expr_span(start, end, scope)?;
                    self.coerce_op(raw, ty)
                };
                let hoisted = self.pending_pre_stmts.split_off(pre_mark);
                stmts.extend(hoisted);
                let dst_ptr = self.ptr_to_sym_byte_offset(sym, root_ty, byte_off, ty);
                stmts.push(self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Deref(dst_ptr),
                        value: vec_val,
                    },
                    scope,
                ));
                Ok(())
            }
            _ => {
                let (s, e) = if self.tokens.kinds[start] == TokKind::LBrace {
                    let items = split_brace_init_items(self.tokens, self.dyck, start);
                    if items.is_empty() {
                        return Ok(());
                    }
                    items[0]
                } else {
                    (start, end)
                };
                if s + 1 == e
                    && self.tokens.kinds[s] == TokKind::IntLit
                    && self.tokens.text(self.src, s) == "0"
                {
                    // `ZeroBytes` up front already zeroed the entire aggregate!
                    return Ok(());
                }
                let pre_mark = self.pending_pre_stmts.len();
                let raw = self.lower_expr_span(s, e, scope)?;
                let hoisted = self.pending_pre_stmts.split_off(pre_mark);
                stmts.extend(hoisted);
                let coerced = self.coerce_op(raw, ty);
                let dst_ptr = self.ptr_to_sym_byte_offset(sym, root_ty, byte_off, ty);
                stmts.push(self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Deref(dst_ptr),
                        value: coerced,
                    },
                    scope,
                ));
                Ok(())
            }
        }
    }

    fn emit_local_var_decl_with_init(
        &mut self,
        var_name: String,
        mut var_ty: TypeId,
        unsized_elem: Option<TypeId>,
        init_range: Option<(usize, usize)>,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        self.check_block_tls_binding(&var_name, scope, false, false)?;
        if let Some(elem_ty) = unsized_elem {
            let Some((is, ie)) = init_range else {
                return Err(format!("unsized local array `{var_name}` requires an initializer"));
            };
            let len = deduce_unsized_array_bound(
                self.src,
                self.tokens,
                self.dyck,
                is,
                ie,
                elem_ty,
                self.ctx.types,
            )?;
            var_ty = self.ctx.types.intern_array(elem_ty, len);
        }

        // Array declaration & initializer (`int arr[8] = { [2] = x, 5 };`, `char buf[] = "hi";`, nested arrays/structs)
        if matches!(self.ctx.types.get(var_ty), HirType::Array { .. }) {
            let sym = self.declare_sym(var_name, var_ty, scope, false);
            self.symbols[sym.0 as usize].address_taken = true;
            let mut stmts = vec![self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope)];
            if let Some((is, ie)) = init_range {
                let total_bytes = self.ctx.types.size_of(var_ty);
                stmts.push(self.push_stmt(
                    HirStmt::ZeroBytes {
                        sym,
                        offset: 0,
                        len: total_bytes,
                    },
                    scope,
                ));
                self.emit_runtime_agg_or_scalar_init(
                    sym, var_ty, var_ty, 0, is, ie, scope, &mut stmts,
                )?;
            }
            return Ok(stmts);
        }

        // Brace-enclosed SIMD vector initializer (`float32x4_t v = { a, b, c, d };`)
        if matches!(self.ctx.types.get(var_ty), HirType::Vector { .. }) {
            if let Some((is, _ie)) = init_range
                && self.tokens.kinds[is] == TokKind::LBrace
            {
                let items = split_brace_init_items(self.tokens, self.dyck, is);
                let mut elem_ops = Vec::with_capacity(items.len());
                for (es, ee) in items {
                    elem_ops.push(self.lower_expr_span(es, ee, scope)?);
                }
                let vec_init = crate::simd::build_vector_from_elements(
                    var_ty,
                    &elem_ops,
                    &mut self.ops,
                    self.ctx.types,
                    |ops, _types, op, target_ty| {
                        let cur_ty = ops[op.0 as usize].ty;
                        if cur_ty == target_ty || target_ty == HirTypeTable::VOID {
                            op
                        } else {
                            let id = HirOpId(ops.len() as u32);
                            ops.push(HirOp {
                                kind: HirOpKind::Cast { arg: op, target_ty },
                                ty: target_ty,
                            });
                            id
                        }
                    },
                )?;
                let sym = self.declare_sym(var_name, var_ty, scope, false);
                let sid = self.push_stmt(
                    HirStmt::VarDecl {
                        sym,
                        init: Some(vec_init),
                    },
                    scope,
                );
                return Ok(vec![sid]);
            }
        }

        // Brace-enclosed struct/union initializer (supporting designated `.field = ...`, bitfields, `{ 0 }`, and nested aggregates!)
        if let HirType::Struct(sid) = *self.ctx.types.get(var_ty) {
            if !self.ctx.types.structs[sid.0 as usize].is_complete {
                return Err(format!(
                    "variable `{var_name}` has incomplete type `{}`",
                    self.ctx.types.structs[sid.0 as usize].name
                ));
            }
            if let Some((is, ie)) = init_range
                && self.tokens.kinds[is] == TokKind::LBrace
            {
                let sym = self.declare_sym(var_name, var_ty, scope, false);
                self.symbols[sym.0 as usize].address_taken = true;
                let total_bytes = self.ctx.types.structs[sid.0 as usize].layout.total_size;
                let mut stmts = vec![
                    self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope),
                    self.push_stmt(
                        HirStmt::ZeroBytes {
                            sym,
                            offset: 0,
                            len: total_bytes,
                        },
                        scope,
                    ),
                ];
                self.emit_runtime_agg_or_scalar_init(
                    sym, var_ty, var_ty, 0, is, ie, scope, &mut stmts,
                )?;
                return Ok(stmts);
            }
        }

        // Standard scalar / pointer / struct-copy variable declaration
        let sym = self.declare_sym(var_name, var_ty, scope, false);
        let init = if let Some((is, ie)) = init_range {
            let raw = if self.tokens.kinds[is] == TokKind::LBrace {
                let items = split_brace_init_items(self.tokens, self.dyck, is);
                if items.is_empty() {
                    self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32)
                } else {
                    self.lower_expr_span(items[0].0, items[0].1, scope)?
                }
            } else {
                self.lower_expr_span(is, ie, scope)?
            };
            Some(self.coerce_op(raw, var_ty))
        } else {
            None
        };
        let sid = self.push_stmt(HirStmt::VarDecl { sym, init }, scope);
        Ok(vec![sid])
    }

    fn lower_cuda_triple_chevron_launch(
        &mut self,
        launch: crate::cuda_abi::TripleChevronSpans,
        end: usize,
        scope: HirScopeId,
    ) -> Result<(Vec<HirStmtId>, usize), String> {
        *self.ctx.has_cuda_launches = true;

        // 1. Evaluate kernel call arguments first so template argument deduction works too!
        let mut lowered_args = Vec::with_capacity(launch.call_arg_ranges.len());
        for (as_idx, ae_idx) in launch.call_arg_ranges {
            lowered_args.push(self.lower_expr_span(as_idx, ae_idx, scope)?);
        }

        // 2. Resolve kernel callee (`my_kernel` or `my_kernel<T1, T2>`)
        let (cs, ce) = launch.callee_range;
        let (callee_sym, expected_param_tys) = if cs + 1 == ce && self.tokens.kinds[cs] == TokKind::Ident {
            let kname = self.tokens.text(self.src, cs);
            if let Some((_, ptys, _, _)) = self.ctx.get_func_sig(kname).cloned() {
                (kname.to_string(), ptys)
            } else if let Some(&tmpl_id) = self.ctx.template_by_name.get(kname) {
                let arg_tys: Vec<TypeId> = lowered_args
                    .iter()
                    .map(|&op| self.ops[op.0 as usize].ty)
                    .collect();
                let deduced = self.deduce_template_args(tmpl_id, &arg_tys)?;
                let (mangled, _, ptys) = self.resolve_template_call(kname, deduced)?;
                (mangled, ptys)
            } else {
                return Err(format!("launch of undeclared `__global__` kernel `{kname}`"));
            }
        } else if self.tokens.kinds[cs] == TokKind::Ident
            && cs + 2 < ce
            && self.tokens.kinds[cs + 1] == TokKind::Lt
            && self.tokens.kinds[ce - 1] == TokKind::Gt
        {
            let kname = self.tokens.text(self.src, cs);
            let inner_d = self.dyck.depth[cs + 1];
            let mut type_args = Vec::new();
            let mut seg_s = cs + 2;
            let mut ti = seg_s;
            while ti < ce {
                if ti == ce - 1 || (self.dyck.depth[ti] == inner_d && self.tokens.kinds[ti] == TokKind::Comma) {
                    let tspec = try_parse_type_slice(self.src, self.tokens, seg_s, ti, &self.known_types)
                        .ok_or_else(|| format!("invalid template argument in `{kname}<...><<<...>>>`"))?;
                    type_args.push(self.ctx.types.resolve_parsed_type(&tspec, self.type_subst)?);
                    seg_s = ti + 1;
                }
                ti += 1;
            }
            let (mangled, _, ptys) = self.resolve_template_call(kname, type_args)?;
            (mangled, ptys)
        } else {
            return Err("unsupported kernel callee expression before `<<<`".to_string());
        };

        if lowered_args.len() != expected_param_tys.len() {
            return Err(format!(
                "kernel `{callee_sym}` expects {} args, got {}",
                expected_param_tys.len(),
                lowered_args.len()
            ));
        }

        // 3. Lower `grid`, `block`, optional `smem` (default 0), and optional `stream` (default NULL)
        //    into the exact two-64b-GPR 12-byte `dim3` ABI expected by `__cudaPushCallConfiguration`!
        let (g_s, g_e) = launch.config_ranges[0];
        let grid_raw = self.lower_expr_span(g_s, g_e, scope)?;
        let (grid_lo, grid_hi) = self.pack_dim3_to_two_u64_gprs(grid_raw)?;

        let (b_s, b_e) = launch.config_ranges[1];
        let block_raw = self.lower_expr_span(b_s, b_e, scope)?;
        let (block_lo, block_hi) = self.pack_dim3_to_two_u64_gprs(block_raw)?;

        let smem_op = if let Some(&(s_s, s_e)) = launch.config_ranges.get(2) {
            let raw = self.lower_expr_span(s_s, s_e, scope)?;
            self.coerce_op(raw, HirTypeTable::U64)
        } else {
            self.push_op(HirOpKind::ConstInt(0), HirTypeTable::U64)
        };

        let void_ptr_ty = self.ctx.types.intern_ptr(HirTypeTable::VOID);
        let stream_op = if let Some(&(st_s, st_e)) = launch.config_ranges.get(3) {
            let raw = self.lower_expr_span(st_s, st_e, scope)?;
            self.coerce_op(raw, void_ptr_ty)
        } else {
            self.push_op(HirOpKind::ConstInt(0), void_ptr_ty)
        };

        let mut ids = std::mem::take(&mut self.pending_pre_stmts);

        // 4. Emit `if (__cudaPushCallConfiguration(grid_lo, grid_hi, block_lo, block_hi, smem, stream) == 0) { kernel_stub(args...); }`
        let push_args_start = self.call_args.len() as u32;
        self.call_args
            .extend_from_slice(&[grid_lo, grid_hi, block_lo, block_hi, smem_op, stream_op]);
        let push_call = self.push_op(
            HirOpKind::Call {
                callee: "__cudaPushCallConfiguration".to_string(),
                args_start: push_args_start,
                args_len: 6,
            },
            HirTypeTable::I32,
        );
        let zero_i32 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32);
        let cond_eq = self.push_op(
            HirOpKind::Binary {
                op: HirBinOp::Eq,
                lhs: push_call,
                rhs: zero_i32,
            },
            HirTypeTable::I32,
        );

        let k_args_start = self.call_args.len() as u32;
        let k_args_len = lowered_args.len() as u16;
        for (arg_op, pty) in lowered_args.into_iter().zip(expected_param_tys) {
            let coerced = self.coerce_op(arg_op, pty);
            self.call_args.push(coerced);
        }
        let k_call = self.push_op(
            HirOpKind::Call {
                callee: callee_sym,
                args_start: k_args_start,
                args_len: k_args_len,
            },
            HirTypeTable::VOID,
        );
        let k_stmt = self.push_stmt(HirStmt::Expr(k_call), scope);
        let then_slice = self.pack_slice(&[k_stmt]);
        let if_stmt = self.push_stmt(
            HirStmt::If {
                cond: cond_eq,
                then_slice,
                else_slice: (0, 0),
            },
            scope,
        );
        ids.push(if_stmt);
        Ok((ids, end))
    }

    /// Pack either a 12-byte `dim3` struct value OR a scalar integer expression `N` (`dim3(N, 1, 1)`)
    /// into the two 64-bit GPRs `(reg_lo = x | (y << 32), reg_hi = z)` required by AAPCS64 & SysV!
    fn pack_dim3_to_two_u64_gprs(&mut self, op: HirOpId) -> Result<(HirOpId, HirOpId), String> {
        let op_ty = self.ops[op.0 as usize].ty;
        let mask32 = self.push_op(HirOpKind::ConstInt(0xFFFF_FFFF), HirTypeTable::U64);
        let shift32 = self.push_op(HirOpKind::ConstInt(32), HirTypeTable::U64);

        if let Some((dim3_sid, dim3_tid)) = self.ctx.types.dim3_struct_and_type()
            && op_ty == dim3_tid
        {
            let fx = self.push_op(
                HirOpKind::Field {
                    base: op,
                    struct_id: dim3_sid,
                    field_idx: 0,
                    is_arrow: true,
                },
                HirTypeTable::U32,
            );
            let fy = self.push_op(
                HirOpKind::Field {
                    base: op,
                    struct_id: dim3_sid,
                    field_idx: 1,
                    is_arrow: true,
                },
                HirTypeTable::U32,
            );
            let fz = self.push_op(
                HirOpKind::Field {
                    base: op,
                    struct_id: dim3_sid,
                    field_idx: 2,
                    is_arrow: true,
                },
                HirTypeTable::U32,
            );
            let x64 = self.coerce_op(fx, HirTypeTable::U64);
            let y64 = self.coerce_op(fy, HirTypeTable::U64);
            let z64 = self.coerce_op(fz, HirTypeTable::U64);
            let x_masked = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::BitAnd,
                    lhs: x64,
                    rhs: mask32,
                },
                HirTypeTable::U64,
            );
            let y_shifted = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Shl,
                    lhs: y64,
                    rhs: shift32,
                },
                HirTypeTable::U64,
            );
            let reg_lo = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::BitOr,
                    lhs: x_masked,
                    rhs: y_shifted,
                },
                HirTypeTable::U64,
            );
            let reg_hi = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::BitAnd,
                    lhs: z64,
                    rhs: mask32,
                },
                HirTypeTable::U64,
            );
            return Ok((reg_lo, reg_hi));
        }

        // Scalar integer `N` -> `dim3(N, 1, 1)` => `reg_lo = (N & 0xFFFFFFFF) | (1ULL << 32)`, `reg_hi = 1ULL`
        let n64 = self.coerce_op(op, HirTypeTable::U64);
        let n_low32 = self.push_op(
            HirOpKind::Binary {
                op: HirBinOp::BitAnd,
                lhs: n64,
                rhs: mask32,
            },
            HirTypeTable::U64,
        );
        let y_one_hi = self.push_op(HirOpKind::ConstInt(1i64 << 32), HirTypeTable::U64);
        let reg_lo = self.push_op(
            HirOpKind::Binary {
                op: HirBinOp::BitOr,
                lhs: n_low32,
                rhs: y_one_hi,
            },
            HirTypeTable::U64,
        );
        let reg_hi = self.push_op(HirOpKind::ConstInt(1), HirTypeTable::U64);
        Ok((reg_lo, reg_hi))
    }

    fn construct_dim3_temp(
        &mut self,
        args: &[HirOpId],
        scope: HirScopeId,
    ) -> Result<HirOpId, String> {
        if args.is_empty() || args.len() > 3 {
            return Err(format!("`dim3(...)` expects 1 to 3 arguments, got {}", args.len()));
        }
        let (dim3_sid, dim3_tid) = self
            .ctx
            .types
            .dim3_struct_and_type()
            .ok_or_else(|| "builtin `dim3` struct missing".to_string())?;
        let vx = self.coerce_op(args[0], HirTypeTable::U32);
        let vy = if let Some(&a1) = args.get(1) {
            self.coerce_op(a1, HirTypeTable::U32)
        } else {
            self.push_op(HirOpKind::ConstInt(1), HirTypeTable::U32)
        };
        let vz = if let Some(&a2) = args.get(2) {
            self.coerce_op(a2, HirTypeTable::U32)
        } else {
            self.push_op(HirOpKind::ConstInt(1), HirTypeTable::U32)
        };

        let tmp_sym = self.declare_sym(String::new(), dim3_tid, scope, false);
        self.symbols[tmp_sym.0 as usize].address_taken = true;
        let decl_sid = self.push_stmt(
            HirStmt::VarDecl {
                sym: tmp_sym,
                init: None,
            },
            scope,
        );
        self.pending_pre_stmts.push(decl_sid);

        for (fidx, fval) in [(0u16, vx), (1u16, vy), (2u16, vz)] {
            let base_op = self.push_op(HirOpKind::Var(tmp_sym), dim3_tid);
            let assign_sid = self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Field {
                        base: base_op,
                        struct_id: dim3_sid,
                        field_idx: fidx,
                        is_arrow: true,
                    },
                    value: fval,
                },
                scope,
            );
            self.pending_pre_stmts.push(assign_sid);
        }

        Ok(self.push_op(HirOpKind::Var(tmp_sym), dim3_tid))
    }

    fn lower_dim3_ctor_paren(
        &mut self,
        lparen: usize,
        rparen: usize,
        scope: HirScopeId,
    ) -> Result<HirOpId, String> {
        let inner_d = self.dyck.depth[lparen] + 1;
        let mut args = Vec::new();
        let mut seg_s = lparen + 1;
        let mut i = seg_s;
        while i <= rparen {
            if i == rparen || (self.dyck.depth[i] == inner_d && self.tokens.kinds[i] == TokKind::Comma) {
                if i > seg_s {
                    args.push(self.lower_expr_span(seg_s, i, scope)?);
                }
                seg_s = i + 1;
            }
            i += 1;
        }
        self.construct_dim3_temp(&args, scope)
    }

    fn lower_expr_span(
        &mut self,
        start: usize,
        end: usize,
        scope: HirScopeId,
    ) -> Result<HirOpId, String> {
        let expr_known = self.expr_known_types(scope);
        let tree = parse_expr_ansv(
            self.src,
            self.tokens,
            self.dyck,
            start,
            end,
            &expr_known,
            self.ctx.known_template_names,
            self.ctx.backend,
        )?;
        let raw = self.lower_cartesian_node_raw(&tree, tree.root, scope)?;
        Ok(self.decay_op(raw))
    }

    fn struct_has_member(types: &HirTypeTable, sid: StructId, field_name: &str) -> bool {
        let sdef = &types.structs[sid.0 as usize];
        if sdef.fields.iter().any(|(n, _)| n == field_name)
            || sdef.bitfields.iter().any(|bf| bf.name == field_name)
        {
            return true;
        }
        for (n, fty) in &sdef.fields {
            if n.starts_with("__gpucc_anon_f_")
                && let HirType::Struct(sub_sid) = *types.get(*fty)
                && Self::struct_has_member(types, sub_sid, field_name)
            {
                return true;
            }
        }
        false
    }

    /// Resolve a direct or C11-anonymous-nested regular field or bit-field access on `(base_ptr, sid)`.
    fn resolve_member_access(
        &mut self,
        base_ptr: HirOpId,
        sid: StructId,
        field_name: &str,
    ) -> Result<(HirOpId, StructId, u16, TypeId), String> {
        if !self.ctx.types.structs[sid.0 as usize].is_complete {
            return Err(format!(
                "dereferencing pointer to incomplete type `{}`",
                self.ctx.types.structs[sid.0 as usize].name
            ));
        }
        if let Some((fidx, &(_, fty))) = self.ctx.types.structs[sid.0 as usize]
            .fields
            .iter()
            .enumerate()
            .find(|(_, (n, _))| n == field_name)
        {
            return Ok((base_ptr, sid, fidx as u16, fty));
        }
        if let Some((bidx, bf)) = self.ctx.types.structs[sid.0 as usize]
            .bitfields
            .iter()
            .enumerate()
            .find(|(_, bf)| bf.name == field_name)
        {
            let bty = bf.expr_type();
            return Ok((base_ptr, sid, BITFIELD_MEMBER_FLAG | (bidx as u16), bty));
        }
        let anon_hit = self.ctx.types.structs[sid.0 as usize]
            .fields
            .iter()
            .enumerate()
            .find_map(|(fidx, (n, fty))| {
                if n.starts_with("__gpucc_anon_f_")
                    && let HirType::Struct(sub_sid) = *self.ctx.types.get(*fty)
                    && Self::struct_has_member(self.ctx.types, sub_sid, field_name)
                {
                    Some((fidx as u16, *fty, sub_sid))
                } else {
                    None
                }
            });
        if let Some((fidx, sub_ty, sub_sid)) = anon_hit {
            let sub_fld = self.push_op(
                HirOpKind::Field {
                    base: base_ptr,
                    struct_id: sid,
                    field_idx: fidx,
                    is_arrow: true,
                },
                sub_ty,
            );
            let sub_pty = self.ctx.types.intern_ptr(sub_ty);
            let sub_ptr = self.push_op(
                HirOpKind::Unary {
                    op: HirUnaryOp::AddrOf,
                    arg: sub_fld,
                },
                sub_pty,
            );
            return self.resolve_member_access(sub_ptr, sub_sid, field_name);
        }
        Err(format!(
            "unknown field `{field_name}` on `{}`",
            self.ctx.types.structs[sid.0 as usize].name
        ))
    }

    fn lower_lvalue(
        &mut self,
        tree: &ExprCartesianTree,
        node: u32,
        scope: HirScopeId,
    ) -> Result<(HirLValue, TypeId), String> {
        match &tree.kinds[node as usize] {
            ExprNodeKind::Ident(name) => {
                match self.lookup_local_binding(name, scope) {
                    Some(Ok(sym)) => {
                        let ty = self.symbols[sym.0 as usize].ty;
                        return Ok((HirLValue::Var(sym), ty));
                    }
                    Some(Err((mangled, ty))) => {
                        return Ok((HirLValue::GlobalVar(mangled), ty));
                    }
                    None => {}
                }
                if let Some(gty) = self.lookup_global_or_extern(name) {
                    return Ok((HirLValue::GlobalVar(name.clone()), gty));
                }
                Err(format!("undefined variable `{name}`"))
            }
            ExprNodeKind::Unary(UnaryExprOp::Real | UnaryExprOp::Imag) => {
                let ptr = self.lower_address_of_lvalue(tree, node, scope)?;
                let HirType::Ptr(elem) = *self.ctx.types.get(self.ops[ptr.0 as usize].ty) else {
                    return Err("expected arithmetic lvalue for component access".into());
                };
                Ok((HirLValue::Deref(ptr), elem))
            }
            ExprNodeKind::Unary(UnaryExprOp::Deref) => {
                let ptr_op = self.lower_cartesian_node(tree, tree.right[node as usize], scope)?;
                let ptr_ty = self.ops[ptr_op.0 as usize].ty;
                let HirType::Ptr(elem_ty) = *self.ctx.types.get(ptr_ty) else {
                    return Err("cannot dereference non-pointer expression".to_string());
                };
                Ok((HirLValue::Deref(ptr_op), elem_ty))
            }
            ExprNodeKind::Index => {
                let lhs_node = tree.left[node as usize];
                let idx_op = self.lower_cartesian_node(tree, tree.right[node as usize], scope)?;
                let base_op = self.lower_cartesian_node(tree, lhs_node, scope)?;
                let base_ty = self.ops[base_op.0 as usize].ty;
                if let HirType::Vector { elem, .. } = *self.ctx.types.get(base_ty) {
                    let vec_addr = self.lower_address_of_lvalue(tree, lhs_node, scope)?;
                    let elem_ptr_ty = self.ctx.types.intern_ptr(elem);
                    let elem_ptr = self.coerce_op(vec_addr, elem_ptr_ty);
                    return Ok((
                        HirLValue::Index {
                            base: elem_ptr,
                            index: idx_op,
                        },
                        elem,
                    ));
                }
                if let HirType::Ptr(elem_ty) = *self.ctx.types.get(base_ty) {
                    return Ok((
                        HirLValue::Index {
                            base: base_op,
                            index: idx_op,
                        },
                        elem_ty,
                    ));
                }
                // C99 reversed subscript `idx[ptr]` (`3[arr]`)!
                let idx_ty = self.ops[idx_op.0 as usize].ty;
                if let HirType::Ptr(elem_ty) = *self.ctx.types.get(idx_ty) {
                    return Ok((
                        HirLValue::Index {
                            base: idx_op,
                            index: base_op,
                        },
                        elem_ty,
                    ));
                }
                Err("subscripted value is not a pointer".to_string())
            }
            ExprNodeKind::Binary(op @ (BinExprOp::Dot | BinExprOp::Arrow)) => {
                let is_arrow = *op == BinExprOp::Arrow;
                let base_node = tree.left[node as usize];
                let field_node = tree.right[node as usize];
                let ExprNodeKind::Ident(field_name) = &tree.kinds[field_node as usize] else {
                    return Err("expected field identifier after `.` / `->`".to_string());
                };
                let base_op = if is_arrow {
                    self.lower_cartesian_node(tree, base_node, scope)?
                } else {
                    self.lower_member_base(tree, base_node, scope)?
                };
                let base_ty = self.ops[base_op.0 as usize].ty;
                let sid = match *self.ctx.types.get(base_ty) {
                    HirType::Ptr(inner) => match *self.ctx.types.get(inner) {
                        HirType::Struct(s) => s,
                        _ => return Err("member access base is not a struct/union".to_string()),
                    },
                    HirType::Struct(s) => s,
                    _ => return Err("member access base is not a struct/union".to_string()),
                };
                let (resolved_base, resolved_sid, resolved_fidx, fty) =
                    self.resolve_member_access(base_op, sid, field_name)?;
                Ok((
                    HirLValue::Field {
                        base: resolved_base,
                        struct_id: resolved_sid,
                        field_idx: resolved_fidx,
                        is_arrow: true,
                    },
                    fty,
                ))
            }
            other => Err(format!("invalid assignment target: {other:?}")),
        }
    }

    fn lower_address_of_lvalue(
        &mut self,
        tree: &ExprCartesianTree,
        node: u32,
        scope: HirScopeId,
    ) -> Result<HirOpId, String> {
        match &tree.kinds[node as usize] {
            ExprNodeKind::StringLit(_) | ExprNodeKind::WideStringLit { .. } => {
                let arr_op = self.lower_cartesian_node_raw(tree, node, scope)?;
                let arr_ty = self.ops[arr_op.0 as usize].ty;
                let pty = self.ctx.types.intern_ptr(arr_ty);
                Ok(self.push_op(
                    HirOpKind::Cast {
                        arg: arr_op,
                        target_ty: pty,
                    },
                    pty,
                ))
            }
            ExprNodeKind::CompoundLit { .. } => {
                let val_op = self.lower_cartesian_node_raw(tree, node, scope)?;
                let vty = self.ops[val_op.0 as usize].ty;
                let pty = self.ctx.types.intern_ptr(vty);
                if let HirOpKind::Var(sym) = self.ops[val_op.0 as usize].kind {
                    self.symbols[sym.0 as usize].address_taken = true;
                    return Ok(self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::AddrOf,
                            arg: val_op,
                        },
                        pty,
                    ));
                }
                let tmp_sym = self.declare_sym(String::new(), vty, scope, false);
                self.symbols[tmp_sym.0 as usize].address_taken = true;
                let decl_sid = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: tmp_sym,
                        init: Some(val_op),
                    },
                    scope,
                );
                self.pending_pre_stmts.push(decl_sid);
                let vop = self.push_op(HirOpKind::Var(tmp_sym), vty);
                Ok(self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: vop,
                    },
                    pty,
                ))
            }
            ExprNodeKind::Ident(name) => {
                match self.lookup_local_binding(name, scope) {
                    Some(Ok(sym)) => {
                        if self.vla_byte_sizes.contains_key(&sym) {
                            let vty = self.symbols[sym.0 as usize].ty;
                            return Ok(self.push_op(HirOpKind::Var(sym), vty));
                        }
                        self.symbols[sym.0 as usize].address_taken = true;
                        let vty = self.symbols[sym.0 as usize].ty;
                        // `extern __shared__ T v[];` is typed `T*` and already denotes the block's address.
                        if matches!(
                            self.symbols[sym.0 as usize].storage,
                            HirVarStorage::SharedExternDynamic { .. }
                        ) {
                            return Ok(self.push_op(HirOpKind::Var(sym), vty));
                        }
                        let pty = self.ctx.types.intern_ptr(vty);
                        let var_op = self.push_op(HirOpKind::Var(sym), vty);
                        return Ok(self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::AddrOf,
                                arg: var_op,
                            },
                            pty,
                        ));
                    }
                    Some(Err((mangled, gty))) => {
                        let pty = self.ctx.types.intern_ptr(gty);
                        let g_op = self.push_op(HirOpKind::GlobalVar(mangled), gty);
                        return Ok(self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::AddrOf,
                                arg: g_op,
                            },
                            pty,
                        ));
                    }
                    None => {}
                }
                if let Some(gty) = self.lookup_global_or_extern(name) {
                    let pty = self.ctx.types.intern_ptr(gty);
                    let g_op = self.push_op(HirOpKind::GlobalVar(name.clone()), gty);
                    return Ok(self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::AddrOf,
                            arg: g_op,
                        },
                        pty,
                    ));
                }
                if matches!(
                    name.as_str(),
                    "__func__" | "__FUNCTION__" | "__PRETTY_FUNCTION__"
                ) {
                    let arr_op = self.lower_cartesian_node_raw(tree, node, scope)?;
                    let arr_ty = self.ops[arr_op.0 as usize].ty;
                    let pty = self.ctx.types.intern_ptr(arr_ty);
                    return Ok(self.push_op(
                        HirOpKind::Cast {
                            arg: arr_op,
                            target_ty: pty,
                        },
                        pty,
                    ));
                }
                if let Some(&cidx) = self.ctx.constant_var_by_name.get(name) {
                    let cv = &self.ctx.constant_vars[cidx as usize];
                    let (cv_is_array, cv_var_ty, cv_elem_ty) = (cv.is_array, cv.var_ty, cv.elem_ty);
                    let pty = self.ctx.types.intern_ptr(cv_elem_ty);
                    let cv_op = self.push_op(
                        HirOpKind::ConstantVar {
                            idx: cidx,
                            is_array: cv_is_array,
                        },
                        cv_var_ty,
                    );
                    return if cv_is_array {
                        Ok(cv_op)
                    } else {
                        Ok(self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::AddrOf,
                                arg: cv_op,
                            },
                            pty,
                        ))
                    };
                }
                // `&fn_name`: function-to-pointer decay of a declared function / `__global__` kernel.
                if let Some(fn_addr) = self.try_push_func_addr(name) {
                    return Ok(fn_addr);
                }
                Err(format!("undefined identifier `{name}`"))
            }
            ExprNodeKind::Unary(op @ (UnaryExprOp::Real | UnaryExprOp::Imag)) => {
                // `.` inherits the value category of its base. MIR has an
                // address even for a temporary returned by value, but that
                // must not make `__imag__ make_struct().z` assignable.
                let operand = tree.right[node as usize];
                let mut root = operand;
                while let Some(ExprNodeKind::Binary(BinExprOp::Dot)) = tree.kinds.get(root as usize)
                {
                    root = tree.left[root as usize];
                }
                if !matches!(
                    tree.kinds.get(root as usize),
                    Some(
                        ExprNodeKind::Ident(_)
                            | ExprNodeKind::Index
                            | ExprNodeKind::CompoundLit { .. }
                            | ExprNodeKind::Unary(
                                UnaryExprOp::Deref | UnaryExprOp::Real | UnaryExprOp::Imag
                            )
                            | ExprNodeKind::Binary(BinExprOp::Arrow)
                    )
                ) {
                    return Err("expected an lvalue for component access".into());
                }
                let base = self.lower_address_of_lvalue(tree, operand, scope)?;
                let HirType::Ptr(ty) = *self.ctx.types.get(self.ops[base.0 as usize].ty) else {
                    return Err("expected arithmetic lvalue for component access".into());
                };
                if self.ctx.types.complex_elem(ty).is_none() {
                    return if *op == UnaryExprOp::Real
                        && (self.ctx.types.is_integer(ty)
                            || self.ctx.types.complex_of(ty).is_some())
                    {
                        Ok(base)
                    } else {
                        Err("expected _Complex lvalue for component access".into())
                    };
                }
                let field = self.complex_field(base, ty, *op == UnaryExprOp::Imag);
                let ptr = self.ctx.types.intern_ptr(self.ops[field.0 as usize].ty);
                Ok(self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: field,
                    },
                    ptr,
                ))
            }
            ExprNodeKind::Unary(UnaryExprOp::Deref) => {
                // `&(*p)` is `p`!
                self.lower_cartesian_node(tree, tree.right[node as usize], scope)
            }
            // `&base[index]`: the element's address `base + index * sizeof(T)` typed `T*`.
            ExprNodeKind::Index => {
                let elem_op = self.lower_cartesian_node_raw(tree, node, scope)?;
                let elem_ty = self.ops[elem_op.0 as usize].ty;
                let pty = self.ctx.types.intern_ptr(elem_ty);
                Ok(self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: elem_op,
                    },
                    pty,
                ))
            }
            // `&s.field` / `&p->field`: the field's address `base + offsetof(field)` typed `F*`.
            ExprNodeKind::Binary(BinExprOp::Dot | BinExprOp::Arrow) => {
                let fld_op = self.lower_cartesian_node_raw(tree, node, scope)?;
                match self.ops[fld_op.0 as usize].kind {
                    HirOpKind::Field { field_idx, .. } => {
                        if (field_idx & BITFIELD_MEMBER_FLAG) != 0 {
                            return Err("cannot take address of bit-field".to_string());
                        }
                    }
                    _ => {
                        return Err(
                            "cannot take the address of a CUDA builtin coordinate (`threadIdx.x`, ...)"
                                .to_string(),
                        );
                    }
                }
                let fld_ty = self.ops[fld_op.0 as usize].ty;
                let pty = self.ctx.types.intern_ptr(fld_ty);
                Ok(self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: fld_op,
                    },
                    pty,
                ))
            }
            other => Err(format!(
                "cannot take the address of a non-lvalue expression `{other:?}`"
            )),
        }
    }

    /// Lower the object operand of `base.field`: the address of an lvalue base, or the value of
    /// a struct-typed rvalue (struct values are carried as addresses in MIR).
    fn lower_member_base(
        &mut self,
        tree: &ExprCartesianTree,
        node: u32,
        scope: HirScopeId,
    ) -> Result<HirOpId, String> {
        match &tree.kinds[node as usize] {
            ExprNodeKind::Ident(_)
            | ExprNodeKind::Index
            | ExprNodeKind::Unary(UnaryExprOp::Deref)
            | ExprNodeKind::Binary(BinExprOp::Dot | BinExprOp::Arrow) => {
                self.lower_address_of_lvalue(tree, node, scope)
            }
            _ => self.lower_cartesian_node(tree, node, scope),
        }
    }

    /// Function-to-pointer decay (`&fn_name` or bare `fn_name`) of a declared function or
    /// `__global__` kernel: its address typed as a pointer to the function's signature.
    fn try_push_func_addr(&mut self, name: &str) -> Option<HirOpId> {
        let (ret_ty, param_tys, _, variadic) = self.ctx.get_func_sig(name).cloned()?;
        let fn_ty = self.ctx.types.intern_fn_ptr(HirFnSig {
            ret: ret_ty,
            params: param_tys,
            variadic,
        });
        Some(self.push_op(HirOpKind::FuncAddr(name.to_string()), fn_ty))
    }

    /// Lower an UNEVALUATED operand (`sizeof expr`, `_Alignof expr`, the controlling expression of
    /// `_Generic`) only to learn its type, then roll every side table back so that no runtime code,
    /// symbol, string literal or template instantiation survives. Returns `(type, is_bit_field)`.
    fn lower_unevaluated<F>(&mut self, lower: F) -> Result<(TypeId, bool), String>
    where
        F: FnOnce(&mut Self) -> Result<HirOpId, String>,
    {
        let snap_ops = self.ops.len();
        let snap_args = self.call_args.len();
        let snap_stmts = self.stmts.len();
        let snap_blocks = self.block_items.len();
        let snap_pre = self.pending_pre_stmts.len();
        let snap_syms = self.symbols.len();
        let snap_ast_p = self.ast_parents.len();
        let snap_strs = self.ctx.rodata_strings.len();
        let snap_lstats = self.ctx.local_static_globals.len();
        let snap_insts = self.ctx.instantiation_requests.len();
        let snap_auto_ext = self.ctx.auto_externs.len();
        let snap_extra_sigs = self.ctx.extra_func_sigs.clone();
        let snap_fn_rets = self.ctx.types.func_ret_types.clone();
        let snap_tcalls = *self.ctx.total_template_calls;
        let snap_labels = self.labels.clone();
        let snap_inline_asms = self.inline_asms.len();
        let snap_vla_heap = self.vla_entry_heap_syms.len();
        let snap_addr_taken: Vec<bool> = self.symbols.iter().map(|s| s.address_taken).collect();

        let tmp_op = lower(self)?;
        let is_bitfield = matches!(
            self.ops[tmp_op.0 as usize].kind,
            HirOpKind::Field { field_idx, .. } if (field_idx & BITFIELD_MEMBER_FLAG) != 0
        );
        let expr_ty = self.ops[tmp_op.0 as usize].ty;

        self.ops.truncate(snap_ops);
        self.call_args.truncate(snap_args);
        self.stmts.truncate(snap_stmts);
        self.block_items.truncate(snap_blocks);
        self.pending_pre_stmts.truncate(snap_pre);
        self.symbols.truncate(snap_syms);
        self.ast_parents.truncate(snap_ast_p);
        self.ast_is_scope.truncate(snap_ast_p);
        self.scope_decls.truncate(snap_ast_p);
        self.local_static_scopes.truncate(snap_ast_p);
        self.ctx.rodata_strings.truncate(snap_strs);
        self.ctx.local_static_globals.truncate(snap_lstats);
        self.ctx.instantiation_requests.truncate(snap_insts);
        self.ctx.auto_externs.truncate(snap_auto_ext);
        *self.ctx.extra_func_sigs = snap_extra_sigs;
        self.ctx.types.func_ret_types = snap_fn_rets;
        *self.ctx.total_template_calls = snap_tcalls;
        self.labels = snap_labels;
        self.inline_asms.truncate(snap_inline_asms);
        self.vla_entry_heap_syms.truncate(snap_vla_heap);
        for (sym, was_taken) in self.symbols.iter_mut().zip(snap_addr_taken) {
            sym.address_taken = was_taken;
        }
        Ok((expr_ty, is_bitfield))
    }

    /// Token range of `start..end` with every redundant enclosing `( ... )` pair removed.
    fn strip_outer_parens(&self, mut start: usize, mut end: usize) -> (usize, usize) {
        while end > start + 1
            && self.tokens.kinds[start] == TokKind::LParen
            && self.dyck.match_idx[start] as usize == end - 1
        {
            start += 1;
            end -= 1;
        }
        (start, end)
    }

    /// Lower C11 §6.5.1.1 `_Generic(ctrl, type-name: expr, ..., default: expr)`.
    ///
    /// `gpucc-fe` types erase qualifiers (`const char *` == `char *`), `long` vs `long long`, and
    /// `double` vs `long double`, so a selection is only made when it provably cannot depend on an
    /// erased distinction; anything else is a hard error (never a silent wrong arm):
    /// 1. every arm is the same expression, optionally wrapped in a pointer cast to one common type
    ///    that is also the expression's own type (glibc 2.43+ `__glibc_const_generic`, i.e. the C23
    ///    const-preserving `memchr` / `strchr` / `strstr` / `bsearch` macros): the arms are
    ///    indistinguishable after qualifier erasure, so the shared expression is lowered once;
    /// 2. otherwise the controlling expression's type must select exactly one arm unambiguously.
    fn lower_generic_selection(
        &mut self,
        ctrl_range: (usize, usize),
        assocs: &[crate::expr_ansv::GenericAssoc],
        scope: HirScopeId,
    ) -> Result<HirOpId, String> {
        // --- 1. Arms that are all one expression modulo a qualifier-only pointer cast ---
        let expr_known = self.expr_known_types(scope);
        let mut cores: Vec<(usize, usize)> = Vec::with_capacity(assocs.len());
        let mut cast_tys: Vec<TypeId> = Vec::new();
        let mut casts_ok = true;
        for a in assocs {
            let (s, e) = self.strip_outer_parens(a.expr_range.0, a.expr_range.1);
            let mut core = (s, e);
            if self.tokens.kinds[s] == TokKind::LParen {
                let close = self.dyck.match_idx[s] as usize;
                if close + 1 < e
                    && let Some(spec) =
                        try_parse_type_slice(self.src, self.tokens, s + 1, close, &expr_known)
                {
                    match self.ctx.types.resolve_parsed_type(&spec, self.type_subst) {
                        Ok(t) => cast_tys.push(t),
                        Err(_) => casts_ok = false,
                    }
                    core = self.strip_outer_parens(close + 1, e);
                }
            }
            cores.push(core);
        }
        let same_tokens = |x: (usize, usize), y: (usize, usize)| -> bool {
            x.1 - x.0 == y.1 - y.0
                && (0..(x.1 - x.0)).all(|k| {
                    self.tokens.kinds[x.0 + k] == self.tokens.kinds[y.0 + k]
                        && self.tokens.text(self.src, x.0 + k) == self.tokens.text(self.src, y.0 + k)
                })
        };
        if casts_ok
            && cores.iter().all(|&c| same_tokens(c, cores[0]))
            && cast_tys.iter().all(|&t| {
                t == cast_tys[0] && matches!(self.ctx.types.get(t), HirType::Ptr(_))
            })
        {
            let op = self.lower_expr_span(cores[0].0, cores[0].1, scope)?;
            let op_ty = self.ops[op.0 as usize].ty;
            if cast_tys.first().is_none_or(|&t| t == op_ty) {
                return Ok(op);
            }
            return Err(
                    "unsupported `_Generic`: its arms differ only by a pointer cast that changes the expression's type, which `gpucc-fe` cannot select between"
                    .to_string(),
            );
        }

        // --- 2. Selection by the controlling expression's type ---
        let (ctrl_ty, _) = self
            .lower_unevaluated(|fb| fb.lower_expr_span(ctrl_range.0, ctrl_range.1, scope))?;
        let family = |t: TypeId, types: &HirTypeTable| -> u32 {
            match types.get(t) {
                HirType::I8 | HirType::U8 => u32::MAX,
                HirType::I32 | HirType::U32 => u32::MAX - 1,
                HirType::Ptr(_) | HirType::FnPtr(_) => u32::MAX - 2,
                _ => t.0,
            }
        };
        let mut default_idx: Option<usize> = None;
        let mut matches: Vec<usize> = Vec::new();
        let mut family_hit = false;
        for (ai, a) in assocs.iter().enumerate() {
            match &a.ty {
                None => default_idx = Some(ai),
                Some(spec) => {
                    let t = self.ctx.types.resolve_parsed_type(spec, self.type_subst)?;
                    if t == ctrl_ty {
                        matches.push(ai);
                    }
                    if family(t, self.ctx.types) == family(ctrl_ty, self.ctx.types) {
                        family_hit = true;
                    }
                }
            }
        }
        // Types whose C identity survives `gpucc-fe` type erasure.
        let exact = matches!(
            self.ctx.types.get(ctrl_ty),
            HirType::I16 | HirType::U16 | HirType::F32 | HirType::Bool | HirType::Struct(_)
        );
        let has_quals = |a: &crate::expr_ansv::GenericAssoc| {
            (a.ty_range.0..a.ty_range.1)
                .any(|k| matches!(self.tokens.kinds[k], TokKind::KwConst | TokKind::KwVolatile))
        };
        // An `int`-typed controlling expression may really be of an enumerated type, which C
        // compilers make compatible with `unsigned int` when it has no negative enumerator;
        // `gpucc-fe` erases that, so `int` vs `unsigned int` arms cannot be told apart for it.
        let mut int_vs_unsigned = false;
        if ctrl_ty == HirTypeTable::I32 {
            for a in assocs.iter() {
                if let Some(spec) = &a.ty
                    && self.ctx.types.resolve_parsed_type(spec, self.type_subst)? == HirTypeTable::U32
                {
                    int_vs_unsigned = true;
                }
            }
        }
        let chosen = match (matches.as_slice(), default_idx) {
            ([m], None) if !int_vs_unsigned => *m,
            ([m], Some(_)) if exact && !has_quals(&assocs[*m]) => *m,
            ([], Some(d)) if !family_hit => d,
            ([], None) => {
                return Err(
                    "`_Generic` controlling expression matches no association and there is no `default`"
                        .to_string(),
                );
            }
            _ => {
                return Err(
                    "unsupported `_Generic`: the selection depends on a type distinction (qualifiers, `long` vs `long long`, `char` signedness, `long double`, enum underlying type) that `gpucc-fe` does not track"
                        .to_string(),
                );
            }
        };
        let (es, ee) = assocs[chosen].expr_range;
        self.lower_expr_span(es, ee, scope)
    }

    fn lower_cartesian_node(
        &mut self,
        tree: &ExprCartesianTree,
        node: u32,
        scope: HirScopeId,
    ) -> Result<HirOpId, String> {
        let raw = self.lower_cartesian_node_raw(tree, node, scope)?;
        Ok(self.decay_op(raw))
    }

    /// Lower expression node preserving `HirType::Array` (before array-to-pointer decay) so
    /// `sizeof(arr)` and `&arr` observe the true array type!
    fn lower_cartesian_node_raw(
        &mut self,
        tree: &ExprCartesianTree,
        node: u32,
        scope: HirScopeId,
    ) -> Result<HirOpId, String> {
        if node == NO_EXPR {
            return Err("missing operand in expression".to_string());
        }
        match &tree.kinds[node as usize] {
            ExprNodeKind::IntLit(IntLitVal {
                bits,
                is_unsigned,
                is_long,
                is_char,
            }) => {
                if *is_char {
                    // `'\xff'` is `(int)(char)0xff`: -1 with signed plain `char`, 255 with unsigned.
                    let v = if self.ctx.types.char_is_unsigned {
                        (*bits as u8) as i64
                    } else {
                        *bits as i64
                    };
                    return Ok(self.push_op(HirOpKind::ConstInt(v), HirTypeTable::I32));
                }
                let ty = if *is_unsigned && *is_long {
                    HirTypeTable::U64
                } else if *is_unsigned {
                    if *bits > u32::MAX as u64 {
                        HirTypeTable::U64
                    } else {
                        HirTypeTable::U32
                    }
                } else if *is_long {
                    HirTypeTable::I64
                } else {
                    HirTypeTable::I32
                };
                Ok(self.push_op(HirOpKind::ConstInt(*bits as i64), ty))
            }
            ExprNodeKind::Comma => {
                let lhs = self.lower_cartesian_node(tree, tree.left[node as usize], scope)?;
                let rhs = self.lower_cartesian_node(tree, tree.right[node as usize], scope)?;
                let rty = self.ops[rhs.0 as usize].ty;
                Ok(self.push_op(HirOpKind::Comma { lhs, rhs }, rty))
            }
            ExprNodeKind::FloatLit(v) => {
                Ok(self.push_op(HirOpKind::ConstFloat(*v), HirTypeTable::F32))
            }
            ExprNodeKind::DoubleLit(v) => {
                Ok(self.push_op(HirOpKind::ConstDouble(*v), HirTypeTable::F64))
            }
            ExprNodeKind::LongDoubleLit(lit) => {
                let ld = self.ctx.types.long_double_ty();
                if ld == self.ctx.types.long_double_x87_ty {
                    return Ok(self.push_op(
                        HirOpKind::X87LongDoubleLit {
                            negative: false,
                            value: lit.x87,
                        },
                        ld,
                    ));
                }
                self.require_binary128(ld, "a `long double` literal")?;
                self.const_binary128(lit.binary128)
            }
            ExprNodeKind::Imaginary(lit) => {
                use crate::expr_ansv::ImaginaryLit;
                let im = match *lit {
                    ImaginaryLit::Float(v) => {
                        self.push_op(HirOpKind::ConstFloat(v), HirTypeTable::F32)
                    }
                    ImaginaryLit::Double(v) => {
                        self.push_op(HirOpKind::ConstDouble(v), HirTypeTable::F64)
                    }
                    ImaginaryLit::Long(v) if self.ctx.types.is_aapcs64() => {
                        self.const_binary128(v.binary128)?
                    }
                    ImaginaryLit::Long(v) => self.push_op(
                        HirOpKind::X87LongDoubleLit {
                            negative: false,
                            value: v.x87,
                        },
                        self.ctx.types.long_double_x87_ty,
                    ),
                };
                let elem = self.ops[im.0 as usize].ty;
                let re = self.zero_real(elem);
                Ok(self.push_op(
                    HirOpKind::ComplexPair { re, im },
                    self.ctx.types.complex_of(elem).unwrap(),
                ))
            }
            ExprNodeKind::StringLit(s) => {
                let str_idx = self.ctx.rodata_strings.len() as u32;
                let byte_len = (string_literal_bytes(s).len() + 1) as u32;
                self.ctx.rodata_strings.push(s.clone());
                let char_ty = self.ctx.types.plain_char();
                let arr_ty = self.ctx.types.intern_array(char_ty, byte_len);
                Ok(self.push_op(HirOpKind::StringAddr(str_idx), arr_ty))
            }
            ExprNodeKind::WideStringLit { unit_bytes, bytes } => {
                let elem_ty = if *unit_bytes == 4 {
                    HirTypeTable::I32
                } else {
                    HirTypeTable::U16
                };
                let mut init_bytes = bytes.clone();
                init_bytes.resize(init_bytes.len() + (*unit_bytes as usize), 0);
                let n_units = (init_bytes.len() / (*unit_bytes as usize)) as u32;
                let arr_ty = self.ctx.types.intern_array(elem_ty, n_units);
                let wid = self.local_static_counter;
                self.local_static_counter += 1;
                let gname = format!(".Lgpucc.wstr.{}.{wid}", self.ctx.fn_name);
                self.ctx.local_static_globals.push(HirGlobalVar {
                    name: gname.clone(),
                    ty: arr_ty,
                    linkage: SymLinkage::Local,
                    section: GlobalSectionKind::Rodata,
                    size: init_bytes.len() as u32,
                    align: u32::from(*unit_bytes),
                    init_bytes,
                    relocs: Vec::new(),
                });
                Ok(self.push_op(HirOpKind::GlobalVar(gname), arr_ty))
            }
            ExprNodeKind::Ident(name) => {
                if let Some(mo) = match name.as_str() {
                    "__ATOMIC_RELAXED" => Some(0),
                    "__ATOMIC_CONSUME" => Some(1),
                    "__ATOMIC_ACQUIRE" => Some(2),
                    "__ATOMIC_RELEASE" => Some(3),
                    "__ATOMIC_ACQ_REL" => Some(4),
                    "__ATOMIC_SEQ_CST" => Some(5),
                    _ => None,
                } {
                    return Ok(self.push_op(HirOpKind::ConstInt(mo), HirTypeTable::I32));
                }
                match self.lookup_local_binding(name, scope) {
                    Some(Ok(sym)) => {
                        let ty = self.symbols[sym.0 as usize].ty;
                        return Ok(self.push_op(HirOpKind::Var(sym), ty));
                    }
                    Some(Err((mangled, ty))) => {
                        return Ok(self.push_op(HirOpKind::GlobalVar(mangled), ty));
                    }
                    None => {}
                }
                if let Some(&eval_val) = self.ctx.types.enum_consts.get(name) {
                    let ety = self
                        .ctx
                        .types
                        .enum_const_types
                        .get(name)
                        .copied()
                        .unwrap_or(HirTypeTable::I32);
                    return Ok(self.push_op(HirOpKind::ConstInt(eval_val), ety));
                }
                if let Some(gty) = self.lookup_global_or_extern(name) {
                    return Ok(self.push_op(HirOpKind::GlobalVar(name.clone()), gty));
                }
                if matches!(
                    name.as_str(),
                    "__func__" | "__FUNCTION__" | "__PRETTY_FUNCTION__"
                ) {
                    let fname = self.ctx.fn_name.to_string();
                    let byte_len = (fname.len() + 1) as u32;
                    let str_idx = self.ctx.rodata_strings.len() as u32;
                    self.ctx.rodata_strings.push(fname);
                    let char_ty = self.ctx.types.plain_char();
                    let arr_ty = self.ctx.types.intern_array(char_ty, byte_len);
                    return Ok(self.push_op(HirOpKind::StringAddr(str_idx), arr_ty));
                }
                if let Some(&cidx) = self.ctx.constant_var_by_name.get(name) {
                    let cv = &self.ctx.constant_vars[cidx as usize];
                    return Ok(self.push_op(
                        HirOpKind::ConstantVar {
                            idx: cidx,
                            is_array: cv.is_array,
                        },
                        cv.var_ty,
                    ));
                }
                if name == "true" {
                    return Ok(self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I32));
                }
                if name == "false" || name == "NULL" {
                    return Ok(self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32));
                }
                if let Some((cval, cty)) = lookup_builtin_cuda_constant(name) {
                    return Ok(self.push_op(HirOpKind::ConstInt(cval), cty));
                }
                // Bare `fn_name` in an expression decays to the function's address.
                if let Some(fn_addr) = self.try_push_func_addr(name) {
                    return Ok(fn_addr);
                }
                Err(format!("undefined identifier `{name}`"))
            }
            ExprNodeKind::TemplateIdent { name, .. } => {
                Err(format!("template `{name}` referenced without call `(...)`"))
            }
            ExprNodeKind::SizeofType(spec) => {
                let target_ty = self.ctx.types.resolve_parsed_type(spec, self.type_subst)?;
                if let HirType::Struct(sid) = *self.ctx.types.get(target_ty)
                    && !self.ctx.types.structs[sid.0 as usize].is_complete
                {
                    return Err(format!(
                        "invalid application of `sizeof` to incomplete type `{}`",
                        self.ctx.types.structs[sid.0 as usize].name
                    ));
                }
                let sz = if target_ty == HirTypeTable::VOID {
                    1
                } else {
                    self.ctx.types.size_of(target_ty) as i64
                };
                Ok(self.push_op(HirOpKind::ConstInt(sz), HirTypeTable::U64))
            }
            ExprNodeKind::AlignofType(spec) => {
                let target_ty = self.ctx.types.resolve_parsed_type(spec, self.type_subst)?;
                let mut al = self.ctx.types.align_of(target_ty);
                if let ParsedTypeSpec::Named(nm) = spec
                    && let Some(&td_al) = self.ctx.types.typedef_alignments.get(nm)
                {
                    al = td_al;
                }
                Ok(self.push_op(HirOpKind::ConstInt(al as i64), HirTypeTable::U64))
            }
            ExprNodeKind::Offsetof {
                ty,
                designator_range,
            } => {
                let root_ty = self.ctx.types.resolve_parsed_type(ty, self.type_subst)?;
                let off = eval_offsetof_designator(
                    self.src,
                    self.tokens,
                    self.dyck,
                    root_ty,
                    designator_range.0,
                    designator_range.1,
                    self.ctx.types,
                )?;
                Ok(self.push_op(HirOpKind::ConstInt(off as i64), HirTypeTable::U64))
            }
            ExprNodeKind::VaArg { ap_range, ty } => {
                let expr_known = self.expr_known_types(scope);
                let ap_tree = parse_expr_ansv(
                    self.src,
                    self.tokens,
                    self.dyck,
                    ap_range.0,
                    ap_range.1,
                    &expr_known,
                    self.ctx.known_template_names,
                    self.ctx.backend,
                )?;
                let (ap_ptr, is_x86) = self.lower_va_list_ptr(&ap_tree, ap_tree.root, scope)?;
                let val_ty = self.ctx.types.resolve_parsed_type(ty, self.type_subst)?;
                if self.ctx.types.is_long_double(val_ty) {
                    return Err(
                        "unsupported: `va_arg` of type `long double` is not implemented by `gpucc-fe`"
                            .to_string(),
                    );
                }
                self.ctx.types.check_va_arg_abi(val_ty)?;
                let callee = if is_x86 {
                    "__gpucc_va_arg_x86_64"
                } else {
                    "__gpucc_va_arg_aarch64"
                };
                let args_start = self.call_args.len() as u32;
                self.call_args.push(ap_ptr);
                Ok(self.push_op(
                    HirOpKind::Call {
                        callee: callee.to_string(),
                        args_start,
                        args_len: 1,
                    },
                    val_ty,
                ))
            }
            ExprNodeKind::StmtExpr { lbrace_tok } => self.lower_stmt_expr(*lbrace_tok, scope),
            ExprNodeKind::Generic { ctrl_range, assocs } => {
                self.check_unevaluated_ordering(tree, scope)?;
                self.lower_generic_selection(*ctrl_range, assocs, scope)
            }
            ExprNodeKind::Cast(spec) => {
                let target_ty = self.ctx.types.resolve_parsed_type(spec, self.type_subst)?;
                let arg = self.lower_cartesian_node(tree, tree.right[node as usize], scope)?;
                if target_ty == HirTypeTable::VOID {
                    return Ok(self.push_op(
                        HirOpKind::Cast { arg, target_ty },
                        HirTypeTable::VOID,
                    ));
                }
                Ok(self.coerce_op(arg, target_ty))
            }
            ExprNodeKind::CompoundLit { ty, lbrace_tok } => {
                let target_ty = self.ctx.types.resolve_parsed_type(ty, self.type_subst)?;
                let rbrace_tok = self.dyck.match_idx[*lbrace_tok] as usize;
                let items = split_brace_init_items(self.tokens, self.dyck, *lbrace_tok);
                if matches!(self.ctx.types.get(target_ty), HirType::Vector { .. }) {
                    let mut elem_ops = Vec::with_capacity(items.len());
                    for (es, ee) in items {
                        elem_ops.push(self.lower_expr_span(es, ee, scope)?);
                    }
                    return crate::simd::build_vector_from_elements(
                        target_ty,
                        &elem_ops,
                        &mut self.ops,
                        self.ctx.types,
                        |ops, _types, op, dst_ty| {
                            let cur_ty = ops[op.0 as usize].ty;
                            if cur_ty == dst_ty || dst_ty == HirTypeTable::VOID {
                                op
                            } else {
                                let id = HirOpId(ops.len() as u32);
                                ops.push(HirOp {
                                    kind: HirOpKind::Cast {
                                        arg: op,
                                        target_ty: dst_ty,
                                    },
                                    ty: dst_ty,
                                });
                                id
                            }
                        },
                    );
                }
                if matches!(
                    self.ctx.types.get(target_ty),
                    HirType::Struct(_) | HirType::Array { .. }
                ) {
                    let tmp_sym = self.declare_sym(String::new(), target_ty, scope, false);
                    self.symbols[tmp_sym.0 as usize].address_taken = true;
                    let total_bytes = self.ctx.types.size_of(target_ty);
                    let mut stmts = vec![
                        self.push_stmt(
                            HirStmt::VarDecl {
                                sym: tmp_sym,
                                init: None,
                            },
                            scope,
                        ),
                        self.push_stmt(
                            HirStmt::ZeroBytes {
                                sym: tmp_sym,
                                offset: 0,
                                len: total_bytes,
                            },
                            scope,
                        ),
                    ];
                    self.emit_runtime_agg_or_scalar_init(
                        tmp_sym,
                        target_ty,
                        target_ty,
                        0,
                        *lbrace_tok,
                        rbrace_tok + 1,
                        scope,
                        &mut stmts,
                    )?;
                    self.pending_pre_stmts.extend(stmts);
                    return Ok(self.push_op(HirOpKind::Var(tmp_sym), target_ty));
                }
                if items.is_empty() {
                    let z = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32);
                    return Ok(self.coerce_op(z, target_ty));
                }
                let first = self.lower_expr_span(items[0].0, items[0].1, scope)?;
                Ok(self.coerce_op(first, target_ty))
            }
            ExprNodeKind::PostfixIncDec { is_inc } => {
                let lhs_node = tree.left[node as usize];
                let (lval, lval_ty) = self.lower_lvalue(tree, lhs_node, scope)?;
                if self.ctx.types.is_long_double(lval_ty) {
                    return Err(Self::long_double_incdec_err());
                }
                let ptr_stride = match *self.ctx.types.get(lval_ty) {
                    HirType::Ptr(inner) => Some(self.ctx.types.size_of(inner).max(1)),
                    _ => None,
                };
                Ok(self.push_op(
                    HirOpKind::IncDec {
                        target: lval,
                        is_inc: *is_inc,
                        is_post: true,
                        ptr_stride,
                    },
                    lval_ty,
                ))
            }
            ExprNodeKind::Unary(uop) => {
                let rhs_node = tree.right[node as usize];
                match uop {
                    UnaryExprOp::Real | UnaryExprOp::Imag => {
                        let base = self.lower_cartesian_node(tree, rhs_node, scope)?;
                        let ty = self.ops[base.0 as usize].ty;
                        if self.ctx.types.complex_elem(ty).is_some() {
                            return Ok(self.complex_field(base, ty, *uop == UnaryExprOp::Imag));
                        }
                        if !self.ctx.types.is_integer(ty) && self.ctx.types.complex_of(ty).is_none()
                        {
                            return Err(
                                "expected arithmetic operand to __real__ or __imag__".into()
                            );
                        }
                        if *uop == UnaryExprOp::Real {
                            return Ok(base);
                        }
                        // Even the zero-valued projection evaluates its operand.
                        let zero = self.zero_real(ty);
                        Ok(self.push_op(
                            HirOpKind::Comma {
                                lhs: base,
                                rhs: zero,
                            },
                            ty,
                        ))
                    }
                    UnaryExprOp::SizeofExpr | UnaryExprOp::AlignofExpr => {
                        let is_align = *uop == UnaryExprOp::AlignofExpr;
                        if let ExprNodeKind::Ident(ref vname) = tree.kinds[rhs_node as usize]
                            && let Some(Ok(sym)) = self.lookup_local_binding(vname, scope)
                            && let Some(&bs_sym) = self.vla_byte_sizes.get(&sym)
                        {
                            if is_align {
                                let HirType::Ptr(elem_ty) =
                                    *self.ctx.types.get(self.symbols[sym.0 as usize].ty)
                                else {
                                    return Err("invalid VLA pointer type".to_string());
                                };
                                let al = self.ctx.types.align_of(elem_ty) as i64;
                                return Ok(self.push_op(HirOpKind::ConstInt(al), HirTypeTable::U64));
                            } else {
                                return Ok(self.push_op(HirOpKind::Var(bs_sym), HirTypeTable::U64));
                            }
                        }
                        // Unevaluated operand: `sizeof(i++)` / `sizeof(*p)` emits zero runtime code!
                        let (expr_ty, is_bitfield) = self.lower_unevaluated(|fb| {
                            fb.lower_cartesian_node_raw(tree, rhs_node, scope)
                        })?;
                        let val = self.ctx.types.expr_layout(
                            &tree.kinds[rhs_node as usize], expr_ty, is_align,
                        )?;
                        if is_bitfield {
                            return Err("cannot apply `sizeof` or `_Alignof` to a bit-field".to_string());
                        }
                        Ok(self.push_op(HirOpKind::ConstInt(i64::from(val)), HirTypeTable::U64))
                    }
                    UnaryExprOp::PreInc | UnaryExprOp::PreDec => {
                        let is_inc = *uop == UnaryExprOp::PreInc;
                        let (lval, lval_ty) = self.lower_lvalue(tree, rhs_node, scope)?;
                        if self.ctx.types.is_long_double(lval_ty) {
                            return Err(Self::long_double_incdec_err());
                        }
                        let ptr_stride = match *self.ctx.types.get(lval_ty) {
                            HirType::Ptr(inner) => Some(self.ctx.types.size_of(inner).max(1)),
                            _ => None,
                        };
                        Ok(self.push_op(
                            HirOpKind::IncDec {
                                target: lval,
                                is_inc,
                                is_post: false,
                                ptr_stride,
                            },
                            lval_ty,
                        ))
                    }
                    UnaryExprOp::AddrOf => self.lower_address_of_lvalue(tree, rhs_node, scope),
                    UnaryExprOp::Deref => {
                        let ptr = self.lower_cartesian_node(tree, rhs_node, scope)?;
                        let ptr_ty = self.ops[ptr.0 as usize].ty;
                        match *self.ctx.types.get(ptr_ty) {
                            HirType::Ptr(elem_ty) => Ok(self.push_op(
                                HirOpKind::Unary {
                                    op: HirUnaryOp::Deref,
                                    arg: ptr,
                                },
                                elem_ty,
                            )),
                            // Per C99, dereferencing a function pointer `(*fn)` yields `fn` itself!
                            HirType::FnPtr(_) => Ok(ptr),
                            _ => Err("dereference of non-pointer".to_string()),
                        }
                    }
                    UnaryExprOp::Plus => {
                        let arg = self.lower_cartesian_node(tree, rhs_node, scope)?;
                        let ty = self.ops[arg.0 as usize].ty;
                        Ok(self.coerce_op(arg, promote_c99_integer(ty)))
                    }
                    UnaryExprOp::Neg => {
                        let arg_raw = self.lower_cartesian_node(tree, rhs_node, scope)?;
                        let arg_ty = self.ops[arg_raw.0 as usize].ty;
                        if let HirOpKind::X87LongDoubleLit { negative, value } =
                            self.ops[arg_raw.0 as usize].kind
                        {
                            self.ops[arg_raw.0 as usize].kind = HirOpKind::X87LongDoubleLit {
                                negative: !negative,
                                value,
                            };
                            return Ok(arg_raw);
                        }
                        if arg_ty == self.ctx.types.long_double_x87_ty {
                            return Ok(self.push_op(
                                HirOpKind::Unary {
                                    op: HirUnaryOp::Neg,
                                    arg: arg_raw,
                                },
                                arg_ty,
                            ));
                        }
                        if self.ctx.types.is_long_double(arg_ty) {
                            self.require_binary128(arg_ty, "unary `-` on a `long double`")?;
                            return Ok(self.emit_tf_call("__negtf2", arg_ty, &[arg_ty], &[arg_raw]));
                        }
                        if let Some(kind) =
                            crate::simd::simd_lane_kind(arg_ty, self.ctx.types)
                        {
                            return Ok(self.push_op(
                                HirOpKind::Simd(crate::simd::HirSimdOp::Unary {
                                    op: gpucc_ir::mir::simd::SimdUnaryOp::Neg,
                                    arg: arg_raw,
                                    kind,
                                }),
                                arg_ty,
                            ));
                        }
                        let prom_ty = promote_c99_integer(arg_ty);
                        let arg = self.coerce_op(arg_raw, prom_ty);
                        Ok(self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::Neg,
                                arg,
                            },
                            prom_ty,
                        ))
                    }
                    UnaryExprOp::BitNot => {
                        let arg_raw = self.lower_cartesian_node(tree, rhs_node, scope)?;
                        let arg_ty = self.ops[arg_raw.0 as usize].ty;
                        if self.ctx.types.is_long_double(arg_ty) {
                            return Err("invalid operand to `~` (have `long double`)".to_string());
                        }
                        if let Some(kind) =
                            crate::simd::simd_lane_kind(arg_ty, self.ctx.types)
                        {
                            if kind.is_float() {
                                return Err("invalid operand to `~` (floating-point vector)".to_string());
                            }
                            return Ok(self.push_op(
                                HirOpKind::Simd(crate::simd::HirSimdOp::Unary {
                                    op: gpucc_ir::mir::simd::SimdUnaryOp::BitNot,
                                    arg: arg_raw,
                                    kind,
                                }),
                                arg_ty,
                            ));
                        }
                        let prom_ty = promote_c99_integer(arg_ty);
                        let arg = self.coerce_op(arg_raw, prom_ty);
                        Ok(self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::BitNot,
                                arg,
                            },
                            prom_ty,
                        ))
                    }
                    UnaryExprOp::LogNot => {
                        let arg = self.lower_cartesian_node(tree, rhs_node, scope)?;
                        let arg = self.scalar_condition(arg)?;
                        Ok(self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::LogNot,
                                arg,
                            },
                            HirTypeTable::I32,
                        ))
                    }
                }
            }
            ExprNodeKind::TernaryCond => {
                let cond = self.lower_cartesian_node(tree, tree.left[node as usize], scope)?;
                let cond = self.scalar_condition(cond)?;
                let colon = tree.right[node as usize];
                if colon == NO_EXPR
                    || !matches!(tree.kinds[colon as usize], ExprNodeKind::TernaryColon)
                {
                    return Err("malformed ternary expression".to_string());
                }
                let then_raw = self.lower_cartesian_node(tree, tree.left[colon as usize], scope)?;
                let else_raw = self.lower_cartesian_node(tree, tree.right[colon as usize], scope)?;
                let tty = self.ops[then_raw.0 as usize].ty;
                let ety = self.ops[else_raw.0 as usize].ty;

                let res_ty = if tty == ety {
                    tty
                } else if tty == HirTypeTable::VOID || ety == HirTypeTable::VOID {
                    HirTypeTable::VOID
                } else if matches!(self.ctx.types.get(tty), HirType::Ptr(_) | HirType::FnPtr(_)) {
                    tty
                } else if matches!(self.ctx.types.get(ety), HirType::Ptr(_) | HirType::FnPtr(_)) {
                    ety
                } else if self.ctx.types.complex_elem(tty).is_some()
                    || self.ctx.types.complex_elem(ety).is_some()
                {
                    self.ctx.types.complex_common(tty, ety)?
                } else if self.ctx.types.is_long_double(tty) {
                    tty
                } else if self.ctx.types.is_long_double(ety) {
                    ety
                } else {
                    usual_arithmetic_type(tty, ety)
                };
                let then_op = self.coerce_op(then_raw, res_ty);
                let else_op = self.coerce_op(else_raw, res_ty);
                Ok(self.push_op(
                    HirOpKind::Ternary {
                        cond,
                        then_op,
                        else_op,
                    },
                    res_ty,
                ))
            }
            ExprNodeKind::TernaryColon => {
                Err("unexpected `:` outside ternary `?`".to_string())
            }
            ExprNodeKind::Index => {
                let base = self.lower_cartesian_node(tree, tree.left[node as usize], scope)?;
                let index = self.lower_cartesian_node(tree, tree.right[node as usize], scope)?;
                let base_ty = self.ops[base.0 as usize].ty;
                if let HirType::Vector { elem, lanes } = *self.ctx.types.get(base_ty) {
                    let kind = crate::simd::simd_lane_kind(base_ty, self.ctx.types)
                        .ok_or_else(|| "invalid SIMD vector type".to_string())?;
                    if let Some(const_idx) = crate::simd::eval_const_hir_int(&self.ops, index) {
                        if const_idx < 0 || const_idx >= lanes as i64 {
                            return Err(format!(
                                "SIMD vector lane index {const_idx} out of bounds 0..{lanes}"
                            ));
                        }
                        return Ok(self.push_op(
                            HirOpKind::Simd(crate::simd::HirSimdOp::ExtractLane {
                                vec: base,
                                lane: const_idx as u8,
                                kind,
                            }),
                            elem,
                        ));
                    }
                    return Ok(self.push_op(
                        HirOpKind::Simd(crate::simd::HirSimdOp::ExtractLaneDyn {
                            vec: base,
                            index,
                            elem_ty: elem,
                        }),
                        elem,
                    ));
                }
                if let HirType::Ptr(elem_ty) = *self.ctx.types.get(base_ty) {
                    return Ok(self.push_op(HirOpKind::Index { base, index }, elem_ty));
                }
                let idx_ty = self.ops[index.0 as usize].ty;
                if let HirType::Ptr(elem_ty) = *self.ctx.types.get(idx_ty) {
                    return Ok(self.push_op(
                        HirOpKind::Index {
                            base: index,
                            index: base,
                        },
                        elem_ty,
                    ));
                }
                Err("indexed value is not a pointer".to_string())
            }
            ExprNodeKind::Binary(op @ (BinExprOp::Dot | BinExprOp::Arrow)) => {
                let lhs_node = tree.left[node as usize];
                let rhs_node = tree.right[node as usize];

                // Recognize CUDA built-in coordinate intrinsics (`threadIdx.x`, `blockIdx.x`, `blockDim.x`, `gridDim.x`)!
                if *op == BinExprOp::Dot {
                    if let (ExprNodeKind::Ident(obj), ExprNodeKind::Ident(axis)) = (
                        &tree.kinds[lhs_node as usize],
                        &tree.kinds[rhs_node as usize],
                    ) {
                        if let Some(builtin) = match (obj.as_str(), axis.as_str()) {
                            ("threadIdx", "x") => Some(GpuBuiltin::ThreadIdxX),
                            ("threadIdx", "y") => Some(GpuBuiltin::ThreadIdxY),
                            ("threadIdx", "z") => Some(GpuBuiltin::ThreadIdxZ),
                            ("blockIdx", "x") => Some(GpuBuiltin::BlockIdxX),
                            ("blockIdx", "y") => Some(GpuBuiltin::BlockIdxY),
                            ("blockIdx", "z") => Some(GpuBuiltin::BlockIdxZ),
                            ("blockDim", "x") => Some(GpuBuiltin::BlockDimX),
                            ("blockDim", "y") => Some(GpuBuiltin::BlockDimY),
                            ("blockDim", "z") => Some(GpuBuiltin::BlockDimZ),
                            ("gridDim", "x") => Some(GpuBuiltin::GridDimX),
                            ("gridDim", "y") => Some(GpuBuiltin::GridDimY),
                            ("gridDim", "z") => Some(GpuBuiltin::GridDimZ),
                            _ => None,
                        } {
                            return Ok(
                                self.push_op(HirOpKind::GpuBuiltin(builtin), HirTypeTable::I32)
                            );
                        }
                    }
                }

                let ExprNodeKind::Ident(field_name) = &tree.kinds[rhs_node as usize] else {
                    return Err("expected field identifier".to_string());
                };
                let is_arrow = *op == BinExprOp::Arrow;
                let base = if is_arrow {
                    self.lower_cartesian_node(tree, lhs_node, scope)?
                } else {
                    self.lower_member_base(tree, lhs_node, scope)?
                };
                let base_ty = self.ops[base.0 as usize].ty;
                let sid = match *self.ctx.types.get(base_ty) {
                    HirType::Ptr(inner) => match *self.ctx.types.get(inner) {
                        HirType::Struct(s) => s,
                        _ => return Err("member access base is not a struct/union".to_string()),
                    },
                    HirType::Struct(s) => s,
                    _ => return Err("member access base is not a struct/union".to_string()),
                };
                let (resolved_base, resolved_sid, resolved_fidx, fty) =
                    self.resolve_member_access(base, sid, field_name)?;
                Ok(self.push_op(
                    HirOpKind::Field {
                        base: resolved_base,
                        struct_id: resolved_sid,
                        field_idx: resolved_fidx,
                        is_arrow: true,
                    },
                    fty,
                ))
            }
            ExprNodeKind::Binary(
                op @ (BinExprOp::Assign
                | BinExprOp::AddAssign
                | BinExprOp::SubAssign
                | BinExprOp::MulAssign
                | BinExprOp::DivAssign
                | BinExprOp::RemAssign
                | BinExprOp::BitAndAssign
                | BinExprOp::BitOrAssign
                | BinExprOp::BitXorAssign
                | BinExprOp::ShlAssign
                | BinExprOp::ShrAssign),
            ) => {
                let lhs_node = tree.left[node as usize];
                let rhs_node = tree.right[node as usize];
                let (lval, lval_ty) = self.lower_lvalue(tree, lhs_node, scope)?;
                let rhs_raw = self.lower_cartesian_node(tree, rhs_node, scope)?;
                if *op == BinExprOp::Assign {
                    let val = self.coerce_op(rhs_raw, lval_ty);
                    return Ok(self.push_op(
                        HirOpKind::Assign {
                            target: lval,
                            value: val,
                        },
                        lval_ty,
                    ));
                }
                let bop = match op {
                    BinExprOp::AddAssign => HirBinOp::Add,
                    BinExprOp::SubAssign => HirBinOp::Sub,
                    BinExprOp::MulAssign => HirBinOp::Mul,
                    BinExprOp::DivAssign => HirBinOp::Div,
                    BinExprOp::RemAssign => HirBinOp::Rem,
                    BinExprOp::BitAndAssign => HirBinOp::BitAnd,
                    BinExprOp::BitOrAssign => HirBinOp::BitOr,
                    BinExprOp::BitXorAssign => HirBinOp::BitXor,
                    BinExprOp::ShlAssign => HirBinOp::Shl,
                    BinExprOp::ShrAssign => HirBinOp::Shr,
                    _ => unreachable!(),
                };
                let rhs_raw_ty = self.ops[rhs_raw.0 as usize].ty;
                if self.ctx.types.complex_elem(lval_ty).is_some()
                    || self.ctx.types.complex_elem(rhs_raw_ty).is_some()
                {
                    if !matches!(
                        bop,
                        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div
                    ) {
                        return Err(format!("invalid compound assignment `{bop:?}` on _Complex"));
                    }
                    self.ctx.types.complex_common(lval_ty, rhs_raw_ty)?;
                    return Ok(self.push_op(
                        HirOpKind::CompoundAssign {
                            op: bop,
                            target: lval,
                            rhs: rhs_raw,
                            ptr_stride: None,
                        },
                        lval_ty,
                    ));
                }
                if let HirType::Ptr(inner) = *self.ctx.types.get(lval_ty) {
                    if matches!(bop, HirBinOp::Add | HirBinOp::Sub) {
                        let stride = self.ctx.types.size_of(inner).max(1);
                        let rhs_i64 = self.coerce_op(rhs_raw, HirTypeTable::I64);
                        return Ok(self.push_op(
                            HirOpKind::CompoundAssign {
                                op: bop,
                                target: lval,
                                rhs: rhs_i64,
                                ptr_stride: Some(stride),
                            },
                            lval_ty,
                        ));
                    }
                }
                if self.ctx.types.is_long_double(lval_ty) || self.ctx.types.is_long_double(rhs_raw_ty)
                {
                    // Projections such as `__imag__ z[i++] *= x` are real
                    // lvalues; retain their single place until MIR lowering.
                    if !matches!(
                        bop,
                        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div
                    ) || [lval_ty, rhs_raw_ty].iter().any(|&t| {
                        !self.ctx.types.is_integer(t) && self.ctx.types.complex_of(t).is_none()
                    }) || self.exec_space != ExecSpace::Host
                    {
                        return Err(format!("invalid assignment `{bop:?}` on long double"));
                    }
                    return Ok(self.push_op(
                        HirOpKind::CompoundAssign {
                            op: bop,
                            target: lval,
                            rhs: rhs_raw,
                            ptr_stride: None,
                        },
                        lval_ty,
                    ));
                }
                if matches!(self.ctx.types.get(lval_ty), HirType::Vector { .. }) {
                    // Lower vector compound assignment (`v += rhs`, `v <<= 2`, ...) via `v = v <op> rhs`.
                    let cur_val = self.lower_cartesian_node(tree, lhs_node, scope)?;
                    let (vkind, vty) = crate::simd::lower_vector_binary_op(
                        bop,
                        cur_val,
                        rhs_raw,
                        &mut self.ops,
                        self.ctx.types,
                        |ops, _types, op_id, dst_ty| {
                            let cty = ops[op_id.0 as usize].ty;
                            if cty == dst_ty || dst_ty == HirTypeTable::VOID {
                                op_id
                            } else {
                                let id = HirOpId(ops.len() as u32);
                                ops.push(HirOp {
                                    kind: HirOpKind::Cast {
                                        arg: op_id,
                                        target_ty: dst_ty,
                                    },
                                    ty: dst_ty,
                                });
                                id
                            }
                        },
                    )?;
                    let computed = self.push_op(vkind, vty);
                    let final_v = self.coerce_op(computed, lval_ty);
                    return Ok(self.push_op(
                        HirOpKind::Assign {
                            target: lval,
                            value: final_v,
                        },
                        lval_ty,
                    ));
                }
                Ok(self.push_op(
                    HirOpKind::CompoundAssign {
                        op: bop,
                        target: lval,
                        rhs: rhs_raw,
                        ptr_stride: None,
                    },
                    lval_ty,
                ))
            }
            ExprNodeKind::Binary(bop) => {
                let lhs_raw = self.lower_cartesian_node(tree, tree.left[node as usize], scope)?;
                let rhs_raw = self.lower_cartesian_node(tree, tree.right[node as usize], scope)?;
                let lty = self.ops[lhs_raw.0 as usize].ty;
                let rty = self.ops[rhs_raw.0 as usize].ty;

                let (hir_op, is_cmp) = match bop {
                    BinExprOp::Add => (HirBinOp::Add, false),
                    BinExprOp::Sub => (HirBinOp::Sub, false),
                    BinExprOp::Mul => (HirBinOp::Mul, false),
                    BinExprOp::Div => (HirBinOp::Div, false),
                    BinExprOp::Rem => (HirBinOp::Rem, false),
                    BinExprOp::BitAnd => (HirBinOp::BitAnd, false),
                    BinExprOp::BitOr => (HirBinOp::BitOr, false),
                    BinExprOp::BitXor => (HirBinOp::BitXor, false),
                    BinExprOp::Shl => (HirBinOp::Shl, false),
                    BinExprOp::Shr => (HirBinOp::Shr, false),
                    BinExprOp::Eq => (HirBinOp::Eq, true),
                    BinExprOp::Ne => (HirBinOp::Ne, true),
                    BinExprOp::Lt => (HirBinOp::Lt, true),
                    BinExprOp::Le => (HirBinOp::Le, true),
                    BinExprOp::Gt => (HirBinOp::Gt, true),
                    BinExprOp::Ge => (HirBinOp::Ge, true),
                    BinExprOp::LogAnd => (HirBinOp::LogAnd, true),
                    BinExprOp::LogOr => (HirBinOp::LogOr, true),
                    _ => return Err(format!("unexpected binary operator `{bop:?}`")),
                };

                if self.ctx.types.complex_elem(lty).is_some()
                    || self.ctx.types.complex_elem(rty).is_some()
                {
                    if matches!(hir_op, HirBinOp::LogAnd | HirBinOp::LogOr) {
                        let lhs = self.scalar_condition(lhs_raw)?;
                        let rhs = self.scalar_condition(rhs_raw)?;
                        return Ok(self.push_bin(hir_op, lhs, rhs, HirTypeTable::I32));
                    }
                    if !matches!(
                        hir_op,
                        HirBinOp::Add
                            | HirBinOp::Sub
                            | HirBinOp::Mul
                            | HirBinOp::Div
                            | HirBinOp::Eq
                            | HirBinOp::Ne
                    ) {
                        return Err(format!(
                            "invalid operator `{hir_op:?}` on _Complex operands"
                        ));
                    }
                    let common = self.ctx.types.complex_common(lty, rty)?;
                    let ty = if is_cmp { HirTypeTable::I32 } else { common };
                    return Ok(self.push_bin(hir_op, lhs_raw, rhs_raw, ty));
                }
                if self.ctx.types.is_long_double(lty) || self.ctx.types.is_long_double(rty) {
                    return self.lower_long_double_binary(hir_op, lhs_raw, rhs_raw);
                }

                // Short-circuit `&&` / `||`: keep each operand in its own native type (int/ptr/float)!
                if matches!(hir_op, HirBinOp::LogAnd | HirBinOp::LogOr) {
                    return Ok(self.push_op(
                        HirOpKind::Binary {
                            op: hir_op,
                            lhs: lhs_raw,
                            rhs: rhs_raw,
                        },
                        HirTypeTable::I32,
                    ));
                }

                // GNU / Clang SIMD vector binary operators (`+`, `-`, `*`, `/`, `&`, `|`, `^`, `<<`, `>>`, `==`, `!=`, `<`, `<=`, `>`, `>=`):
                if matches!(self.ctx.types.get(lty), HirType::Vector { .. })
                    || matches!(self.ctx.types.get(rty), HirType::Vector { .. })
                {
                    let (vkind, vty) = crate::simd::lower_vector_binary_op(
                        hir_op,
                        lhs_raw,
                        rhs_raw,
                        &mut self.ops,
                        self.ctx.types,
                        |ops, _types, op_id, dst_ty| {
                            let cty = ops[op_id.0 as usize].ty;
                            if cty == dst_ty || dst_ty == HirTypeTable::VOID {
                                op_id
                            } else {
                                let id = HirOpId(ops.len() as u32);
                                ops.push(HirOp {
                                    kind: HirOpKind::Cast {
                                        arg: op_id,
                                        target_ty: dst_ty,
                                    },
                                    ty: dst_ty,
                                });
                                id
                            }
                        },
                    )?;
                    return Ok(self.push_op(vkind, vty));
                }

                let lhs_ptr = match *self.ctx.types.get(lty) {
                    HirType::Ptr(inner) => Some(inner),
                    _ => None,
                };
                let rhs_ptr = match *self.ctx.types.get(rty) {
                    HirType::Ptr(inner) => Some(inner),
                    _ => None,
                };
                let lhs_is_any_ptr =
                    lhs_ptr.is_some() || matches!(self.ctx.types.get(lty), HirType::FnPtr(_));
                let rhs_is_any_ptr =
                    rhs_ptr.is_some() || matches!(self.ctx.types.get(rty), HirType::FnPtr(_));

                // Pointer arithmetic (`ptr + k`, `k + ptr`, `ptr - k`, `ptr - ptr`):
                match (hir_op, lhs_ptr, rhs_ptr) {
                    (HirBinOp::Add, Some(inner), None) => {
                        let idx_op = self.coerce_op(rhs_raw, HirTypeTable::I64);
                        let elem_op = self.push_op(
                            HirOpKind::Index {
                                base: lhs_raw,
                                index: idx_op,
                            },
                            inner,
                        );
                        return Ok(self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::AddrOf,
                                arg: elem_op,
                            },
                            lty,
                        ));
                    }
                    (HirBinOp::Add, None, Some(inner)) => {
                        let idx_op = self.coerce_op(lhs_raw, HirTypeTable::I64);
                        let elem_op = self.push_op(
                            HirOpKind::Index {
                                base: rhs_raw,
                                index: idx_op,
                            },
                            inner,
                        );
                        return Ok(self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::AddrOf,
                                arg: elem_op,
                            },
                            rty,
                        ));
                    }
                    (HirBinOp::Sub, Some(inner), None) => {
                        let idx_op = self.coerce_op(rhs_raw, HirTypeTable::I64);
                        let neg_idx = self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::Neg,
                                arg: idx_op,
                            },
                            HirTypeTable::I64,
                        );
                        let elem_op = self.push_op(
                            HirOpKind::Index {
                                base: lhs_raw,
                                index: neg_idx,
                            },
                            inner,
                        );
                        return Ok(self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::AddrOf,
                                arg: elem_op,
                            },
                            lty,
                        ));
                    }
                    (HirBinOp::Sub, Some(inner), Some(_)) => {
                        let l64 = self.coerce_op(lhs_raw, HirTypeTable::I64);
                        let r64 = self.coerce_op(rhs_raw, HirTypeTable::I64);
                        let byte_diff = self.push_op(
                            HirOpKind::Binary {
                                op: HirBinOp::Sub,
                                lhs: l64,
                                rhs: r64,
                            },
                            HirTypeTable::I64,
                        );
                        let stride = self.ctx.types.size_of(inner).max(1) as i64;
                        if stride == 1 {
                            return Ok(byte_diff);
                        }
                        let stride_op =
                            self.push_op(HirOpKind::ConstInt(stride), HirTypeTable::I64);
                        return Ok(self.push_op(
                            HirOpKind::Binary {
                                op: HirBinOp::Div,
                                lhs: byte_diff,
                                rhs: stride_op,
                            },
                            HirTypeTable::I64,
                        ));
                    }
                    _ => {}
                }

                // Pointer comparisons (`p != 0`, `p == 0`, `fn != 0`, `p < q`) MUST promote to 64-bit `U64`!
                let common_ty = if is_cmp && (lhs_is_any_ptr || rhs_is_any_ptr) {
                    HirTypeTable::U64
                } else if matches!(hir_op, HirBinOp::Shl | HirBinOp::Shr) {
                    promote_c99_integer(lty)
                } else {
                    promote_numeric_type(lty, rty)
                };
                let lhs = self.coerce_op(lhs_raw, common_ty);
                let rhs = if matches!(hir_op, HirBinOp::Shl | HirBinOp::Shr) {
                    let pr = promote_c99_integer(rty);
                    let r_prom = self.coerce_op(rhs_raw, pr);
                    self.coerce_op(r_prom, common_ty)
                } else {
                    self.coerce_op(rhs_raw, common_ty)
                };
                let res_ty = if is_cmp { HirTypeTable::I32 } else { common_ty };
                Ok(self.push_op(
                    HirOpKind::Binary {
                        op: hir_op,
                        lhs,
                        rhs,
                    },
                    res_ty,
                ))
            }
            ExprNodeKind::Call => {
                let callee_node = tree.left[node as usize];
                let arg_nodes = tree.collect_call_args(node);

                // 0. Intercept unevaluated & `va_list`-by-reference builtins BEFORE argument decay!
                if let ExprNodeKind::Ident(bname) = &tree.kinds[callee_node as usize] {
                    match bname.as_str() {
                        "__builtin_tgmath"
                            if let Some((name, arg)) =
                                crate::c99_ext::complex_tgmath(tree, &arg_nodes) =>
                        {
                            let value = self.lower_cartesian_node(tree, arg, scope)?;
                            let ty = crate::c99_ext::complex_tgmath_type(
                                self.ctx.types,
                                self.ops[value.0 as usize].ty,
                            );
                            return Ok(self.complex_math(name, value, ty));
                        }
                        "__builtin_types_compatible_p" => {
                            let value = self.eval_scoped_constant(tree, node, scope)?.as_i64()?;
                            return Ok(self.push_op(HirOpKind::ConstInt(value), HirTypeTable::I32));
                        }
                        "__builtin_frame_address" | "__builtin_return_address" => {
                            if self.exec_space != ExecSpace::Host || arg_nodes.len() != 1 {
                                return Err(format!("{bname} expects one argument in host code"));
                            }
                            let level = self.eval_scoped_constant(tree, arg_nodes[0], scope);
                            let invalid = || format!("{bname} requires a constant integer level");
                            let Ok(crate::c99_ext::ConstVal::Int { bits, .. }) = level else {
                                return Err(invalid());
                            };
                            // Absolute pointer constants also use ConstVal::Int.
                            let ty = crate::c99_ext::infer_const_sizeof_expr_type(
                                self.src,
                                self.tokens,
                                self.dyck,
                                tree,
                                arg_nodes[0],
                                self.ctx.types,
                                &|name| self.ctx.global_tys.get(name).copied(),
                            )
                            .map_err(|_| invalid())?;
                            if !self.ctx.types.is_integer(ty) {
                                return Err(invalid());
                            }
                            // Higher frames may have been elided (including in foreign code).
                            // Never dereference a caller's potentially absent frame chain.
                            let kind = if bits != 0 {
                                HirOpKind::ConstInt(0)
                            } else if bname == "__builtin_frame_address" {
                                HirOpKind::FrameAddress
                            } else {
                                HirOpKind::ReturnAddress
                            };
                            let vp = self.ctx.types.intern_ptr(HirTypeTable::VOID);
                            return Ok(self.push_op(kind, vp));
                        }
                        "__builtin_constant_p" => {
                            if arg_nodes.len() != 1 {
                                return Err("__builtin_constant_p expects 1 argument".to_string());
                            }
                            self.check_unevaluated_ordering(tree, scope)?;
                            let is_c = Self::is_syntactic_const_expr(tree, arg_nodes[0])
                                || self
                                    .eval_scoped_constant(tree, arg_nodes[0], scope)
                                    .ok()
                                    .is_some_and(|cv| {
                                        !matches!(cv, crate::c99_ext::ConstVal::SymAddr { .. })
                                    });
                            return Ok(self.push_op(
                                HirOpKind::ConstInt(i64::from(is_c)),
                                HirTypeTable::I32,
                            ));
                        }
                        "__builtin_choose_expr" => {
                            if arg_nodes.len() != 3 {
                                return Err(
                                    "__builtin_choose_expr expects 3 arguments".to_string()
                                );
                            }
                            self.check_unevaluated_ordering(tree, scope)?;
                            let cond_val = self
                                .eval_scoped_constant(tree, arg_nodes[0], scope)?
                                .truthy();
                            let chosen = if cond_val { arg_nodes[1] } else { arg_nodes[2] };
                            return self.lower_cartesian_node(tree, chosen, scope);
                        }
                        "__builtin_va_start" | "__builtin_c23_va_start" => {
                            if arg_nodes.is_empty() {
                                return Err(format!("{bname} expects at least 1 argument"));
                            }
                            let (ap_ptr, _) =
                                self.lower_va_list_ptr(tree, arg_nodes[0], scope)?;
                            let args_start = self.call_args.len() as u32;
                            self.call_args.push(ap_ptr);
                            return Ok(self.push_op(
                                HirOpKind::Call {
                                    callee: "__gpucc_va_start".to_string(),
                                    args_start,
                                    args_len: 1,
                                },
                                HirTypeTable::VOID,
                            ));
                        }
                        "__builtin_va_end" => {
                            if arg_nodes.len() != 1 {
                                return Err("__builtin_va_end expects 1 argument".to_string());
                            }
                            let (ap_ptr, _) =
                                self.lower_va_list_ptr(tree, arg_nodes[0], scope)?;
                            let z = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::VOID);
                            return Ok(self.push_op(
                                HirOpKind::Comma {
                                    lhs: ap_ptr,
                                    rhs: z,
                                },
                                HirTypeTable::VOID,
                            ));
                        }
                        "__builtin_va_copy" => {
                            if arg_nodes.len() != 2 {
                                return Err("__builtin_va_copy expects 2 arguments".to_string());
                            }
                            let (dst_ptr, is_x86) =
                                self.lower_va_list_ptr(tree, arg_nodes[0], scope)?;
                            let (src_ptr, _) =
                                self.lower_va_list_ptr(tree, arg_nodes[1], scope)?;
                            let sz = if is_x86 { 24 } else { 32 };
                            let sz_op =
                                self.push_op(HirOpKind::ConstInt(sz), HirTypeTable::U64);
                            let args_start = self.call_args.len() as u32;
                            self.call_args.extend_from_slice(&[dst_ptr, src_ptr, sz_op]);
                            return Ok(self.push_op(
                                HirOpKind::Call {
                                    callee: "__gpucc_va_copy".to_string(),
                                    args_start,
                                    args_len: 3,
                                },
                                HirTypeTable::VOID,
                            ));
                        }
                        "__builtin_assume" => {
                            if arg_nodes.len() != 1 {
                                return Err("__builtin_assume expects 1 argument".to_string());
                            }
                            let snap_ops = self.ops.len();
                            let snap_args = self.call_args.len();
                            let snap_stmts = self.stmts.len();
                            let snap_blocks = self.block_items.len();
                            let snap_pre = self.pending_pre_stmts.len();
                            let snap_syms = self.symbols.len();
                            let snap_ast_p = self.ast_parents.len();
                            let snap_strs = self.ctx.rodata_strings.len();
                            let snap_insts = self.ctx.instantiation_requests.len();
                            let snap_auto_ext = self.ctx.auto_externs.len();
                            let _ = self.lower_cartesian_node(tree, arg_nodes[0], scope)?;
                            self.ops.truncate(snap_ops);
                            self.call_args.truncate(snap_args);
                            self.stmts.truncate(snap_stmts);
                            self.block_items.truncate(snap_blocks);
                            self.pending_pre_stmts.truncate(snap_pre);
                            self.symbols.truncate(snap_syms);
                            self.ast_parents.truncate(snap_ast_p);
                            self.ast_is_scope.truncate(snap_ast_p);
                            self.scope_decls.truncate(snap_ast_p);
                            self.local_static_scopes.truncate(snap_ast_p);
                            self.ctx.rodata_strings.truncate(snap_strs);
                            self.ctx.instantiation_requests.truncate(snap_insts);
                            self.ctx.auto_externs.truncate(snap_auto_ext);
                            return Ok(self.push_op(HirOpKind::ConstInt(0), HirTypeTable::VOID));
                        }
                        _ => {}
                    }
                }

                let mut lowered_args = Vec::with_capacity(arg_nodes.len());
                for &an in &arg_nodes {
                    lowered_args.push(self.lower_cartesian_node(tree, an, scope)?);
                }

                // 1. Check GCC / Clang C99 builtins (`__builtin_*`, `__atomic_*`, `__sync_*`)!
                if let ExprNodeKind::Ident(bname) = &tree.kinds[callee_node as usize] {
                    if let Some(bop) = self.try_lower_builtin_call(bname, &lowered_args, scope)? {
                        return Ok(bop);
                    }
                }

                // Builtin `dim3(x[, y[, z]])` struct constructor call
                if let ExprNodeKind::Ident(name) = &tree.kinds[callee_node as usize]
                    && name == "dim3"
                {
                    return self.construct_dim3_temp(&lowered_args, scope);
                }

                // 2. Check indirect function-pointer call via local/global variable (`fn(2, 3)`)
                //    or arbitrary function-pointer expression (`(*fn)(2, 3)`, `ops->cb(x)`).
                let indirect_callee: Option<(HirOpId, HirFnSig)> = match &tree.kinds
                    [callee_node as usize]
                {
                    ExprNodeKind::Ident(name) => {
                        let var_op_opt = match self.lookup_local_binding(name, scope) {
                            Some(Ok(sym)) => {
                                let ty = self.symbols[sym.0 as usize].ty;
                                Some(self.push_op(HirOpKind::Var(sym), ty))
                            }
                            Some(Err((mangled, ty))) => {
                                Some(self.push_op(HirOpKind::GlobalVar(mangled), ty))
                            }
                            None => self
                                .lookup_global_or_extern(name)
                                .map(|gty| self.push_op(HirOpKind::GlobalVar(name.clone()), gty)),
                        };
                        if let Some(vop) = var_op_opt {
                            let vty = self.ops[vop.0 as usize].ty;
                            match *self.ctx.types.get(vty) {
                                HirType::FnPtr(sig_id) => Some((
                                    vop,
                                    self.ctx.types.fn_sigs[sig_id as usize].clone(),
                                )),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    }
                    ExprNodeKind::TemplateIdent { .. } => None,
                    _ => {
                        let cop = self.lower_cartesian_node(tree, callee_node, scope)?;
                        let cty = self.ops[cop.0 as usize].ty;
                        match *self.ctx.types.get(cty) {
                            HirType::FnPtr(sig_id) => {
                                Some((cop, self.ctx.types.fn_sigs[sig_id as usize].clone()))
                            }
                            _ => {
                                return Err("called object is not a function or function pointer"
                                    .to_string())
                            }
                        }
                    }
                };

                if let Some((callee_op, sig)) = indirect_callee {
                    if (!sig.variadic && lowered_args.len() != sig.params.len())
                        || (sig.variadic && lowered_args.len() < sig.params.len())
                    {
                        return Err(format!(
                            "indirect call expects {} args, got {}",
                            sig.params.len(),
                            lowered_args.len()
                        ));
                    }
                    let is_sret = self.ctx.types.needs_sret(sig.ret);
                    let mut sret_tmp = None;
                    // Coercing real arguments may itself emit conversion calls.
                    let mut coerced_args =
                        Vec::with_capacity(lowered_args.len() + usize::from(is_sret));
                    if is_sret {
                        let tmp_sym = self.declare_sym(String::new(), sig.ret, scope, false);
                        self.symbols[tmp_sym.0 as usize].address_taken = true;
                        let decl_sid = self.push_stmt(
                            HirStmt::VarDecl {
                                sym: tmp_sym,
                                init: None,
                            },
                            scope,
                        );
                        self.pending_pre_stmts.push(decl_sid);
                        let pty = self.ctx.types.intern_ptr(sig.ret);
                        let vop = self.push_op(HirOpKind::Var(tmp_sym), sig.ret);
                        let tmp_ptr = self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::AddrOf,
                                arg: vop,
                            },
                            pty,
                        );
                        coerced_args.push(tmp_ptr);
                        sret_tmp = Some((tmp_sym, pty));
                    }
                    let args_len = (lowered_args.len() + usize::from(is_sret)) as u16;
                    for (idx, arg_op) in lowered_args.into_iter().enumerate() {
                        let target_pty = if idx < sig.params.len() {
                            sig.params[idx]
                        } else {
                            default_variadic_arg_type(self.ops[arg_op.0 as usize].ty)
                        };
                        let coerced = if idx < sig.params.len() {
                            self.coerce_call_arg(arg_op, target_pty, tree, arg_nodes[idx], scope)?
                        } else {
                            self.coerce_op(arg_op, target_pty)
                        };
                        coerced_args.push(coerced);
                    }
                    let args_start = self.call_args.len() as u32;
                    self.call_args.extend(coerced_args);
                    if let Some((tmp_sym, sret_pty)) = sret_tmp {
                        let call_op = self.push_op(
                            HirOpKind::CallIndirectSret {
                                callee: callee_op,
                                args_start,
                                args_len,
                            },
                            sret_pty,
                        );
                        let res_var = self.push_op(HirOpKind::Var(tmp_sym), sig.ret);
                        return Ok(self.push_op(
                            HirOpKind::Comma {
                                lhs: call_op,
                                rhs: res_var,
                            },
                            sig.ret,
                        ));
                    }
                    return Ok(self.push_op(
                        HirOpKind::CallIndirect {
                            callee: callee_op,
                            args_start,
                            args_len,
                        },
                        sig.ret,
                    ));
                }

                // 3. Direct function or template call (including variadic `extern` functions like `snprintf`)!
                let (callee_sym, ret_ty, expected_param_tys, is_variadic) =
                    match &tree.kinds[callee_node as usize] {
                        ExprNodeKind::TemplateIdent { name, type_args } => {
                            let mut concrete_args = Vec::with_capacity(type_args.len());
                            for spec in type_args {
                                concrete_args.push(
                                    self.ctx
                                        .types
                                        .resolve_parsed_type(spec, self.type_subst)?,
                                );
                            }
                            let (m, r, p) = self.resolve_template_call(name, concrete_args)?;
                            (m, r, p, false)
                        }
                        ExprNodeKind::Ident(name) => {
                            let arg_tys: Vec<TypeId> = lowered_args
                                .iter()
                                .map(|&op| self.ops[op.0 as usize].ty)
                                .collect();
                            if matches!(
                                self.exec_space,
                                ExecSpace::GlobalKernel | ExecSpace::Device | ExecSpace::HostDevice
                            ) && let Some((m, r, p)) =
                                resolve_cuda_device_intrinsic(name, &arg_tys, self.ctx.types)?
                            {
                                (m, r, p, false)
                            } else if let Some((rty, ptys, _, var_flag)) =
                                self.ctx.get_func_sig(name).cloned()
                            {
                                (name.clone(), rty, ptys, var_flag)
                            } else if let Some(&tmpl_id) = self.ctx.template_by_name.get(name) {
                                // Deduce template type parameters directly from call argument types!
                                let deduced = self.deduce_template_args(tmpl_id, &arg_tys)?;
                                let (m, r, p) = self.resolve_template_call(name, deduced)?;
                                (m, r, p, false)
                            } else if let Some((rty, ptys)) = resolve_builtin_cudart_host_func(
                                name,
                                lowered_args.len(),
                                self.ctx.types,
                            ) {
                                self.ctx.auto_externs.push(HirExternFunc {
                                    name: name.clone(),
                                    exec_space: ExecSpace::Host,
                                    ret_ty: rty,
                                    param_tys: ptys.clone(),
                                    variadic: false,
                                });
                                (name.clone(), rty, ptys, false)
                            } else {
                                return Err(format!("call to undeclared function `{name}`"));
                            }
                        }
                        _ => unreachable!(),
                    };

                if (!is_variadic && lowered_args.len() != expected_param_tys.len())
                    || (is_variadic && lowered_args.len() < expected_param_tys.len())
                {
                    return Err(format!(
                        "function `{callee_sym}` expects {} args, got {}",
                        expected_param_tys.len(),
                        lowered_args.len()
                    ));
                }

                let is_sret = matches!(self.exec_space, ExecSpace::Host | ExecSpace::HostDevice)
                    && self.ctx.types.needs_sret(ret_ty);
                let mut sret_tmp = None;

                // A scalar passed for a by-value `dim3` parameter converts via `dim3(n, 1, 1)`
                // (e.g. `cudaLaunchKernel(fn, 4, 64, ...)`), never by reinterpreting the scalar.
                let dim3_tid = self.ctx.types.dim3_struct_and_type().map(|(_, tid)| tid);
                let mut coerced_args =
                    Vec::with_capacity(lowered_args.len() + usize::from(is_sret));
                if is_sret {
                    let tmp_sym = self.declare_sym(String::new(), ret_ty, scope, false);
                    self.symbols[tmp_sym.0 as usize].address_taken = true;
                    let decl_sid = self.push_stmt(
                        HirStmt::VarDecl {
                            sym: tmp_sym,
                            init: None,
                        },
                        scope,
                    );
                    self.pending_pre_stmts.push(decl_sid);
                    let pty = self.ctx.types.intern_ptr(ret_ty);
                    let vop = self.push_op(HirOpKind::Var(tmp_sym), ret_ty);
                    let tmp_ptr = self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::AddrOf,
                            arg: vop,
                        },
                        pty,
                    );
                    coerced_args.push(tmp_ptr);
                    sret_tmp = Some((tmp_sym, pty));
                }
                for (idx, arg_op) in lowered_args.into_iter().enumerate() {
                    let arg_ty = self.ops[arg_op.0 as usize].ty;
                    let target_pty = if idx < expected_param_tys.len() {
                        expected_param_tys[idx]
                    } else {
                        default_variadic_arg_type(arg_ty)
                    };
                    if Some(target_pty) == dim3_tid && self.ctx.types.is_integer(arg_ty) {
                        coerced_args.push(self.construct_dim3_temp(&[arg_op], scope)?);
                    } else if idx < expected_param_tys.len() {
                        coerced_args.push(self.coerce_call_arg(
                            arg_op,
                            target_pty,
                            tree,
                            arg_nodes[idx],
                            scope,
                        )?);
                    } else {
                        coerced_args.push(self.coerce_op(arg_op, target_pty));
                    }
                }
                let args_start = self.call_args.len() as u32;
                let args_len = coerced_args.len() as u16;
                self.call_args.extend(coerced_args);

                if let Some((tmp_sym, sret_pty)) = sret_tmp {
                    let call_op = self.push_op(
                        HirOpKind::CallSret {
                            callee: callee_sym,
                            args_start,
                            args_len,
                        },
                        sret_pty,
                    );
                    let res_var = self.push_op(HirOpKind::Var(tmp_sym), ret_ty);
                    return Ok(self.push_op(
                        HirOpKind::Comma {
                            lhs: call_op,
                            rhs: res_var,
                        },
                        ret_ty,
                    ));
                }

                Ok(self.push_op(
                    HirOpKind::Call {
                        callee: callee_sym,
                        args_start,
                        args_len,
                    },
                    ret_ty,
                ))
            }
        }
    }

    // Resolve objects in lexical scope: otherwise the constant evaluator treats an
    // unbound name as a function address and can fold e.g. `!n` to integer zero.
    fn scoped_symbol_type(&self, name: &str, scope: HirScopeId) -> Option<TypeId> {
        self.lookup_local_binding(name, scope)
            .map(|r| match r {
                Ok(s) => self.symbols[s.0 as usize].ty,
                Err((_, ty)) => ty,
            })
            .or_else(|| self.lookup_global_or_extern(name))
    }

    fn check_unevaluated_ordering(
        &self,
        tree: &ExprCartesianTree,
        scope: HirScopeId,
    ) -> Result<(), String> {
        crate::c99_ext::check_complex_ordering(
            self.src,
            self.tokens,
            self.dyck,
            tree,
            self.ctx.types,
            &|name| self.scoped_symbol_type(name, scope),
        )
    }

    fn eval_scoped_constant(
        &self,
        tree: &ExprCartesianTree,
        node: u32,
        scope: HirScopeId,
    ) -> Result<crate::c99_ext::ConstVal, String> {
        crate::c99_ext::eval_const_node(
            self.src,
            self.tokens,
            self.dyck,
            tree,
            node,
            self.ctx.types,
            &|name| self.scoped_symbol_type(name, scope),
        )
    }

    fn is_syntactic_const_expr(tree: &ExprCartesianTree, node: u32) -> bool {
        if node == NO_EXPR {
            return false;
        }
        match &tree.kinds[node as usize] {
            ExprNodeKind::IntLit(_)
            | ExprNodeKind::FloatLit(_)
            | ExprNodeKind::DoubleLit(_)
            | ExprNodeKind::Imaginary(_)
            | ExprNodeKind::LongDoubleLit(_)
            | ExprNodeKind::StringLit(_)
            | ExprNodeKind::WideStringLit { .. }
            | ExprNodeKind::SizeofType(_)
            | ExprNodeKind::AlignofType(_)
            | ExprNodeKind::Offsetof { .. } => true,
            ExprNodeKind::Unary(UnaryExprOp::SizeofExpr | UnaryExprOp::AlignofExpr) => true,
            ExprNodeKind::Unary(
                UnaryExprOp::Plus | UnaryExprOp::Neg | UnaryExprOp::BitNot | UnaryExprOp::LogNot,
            ) => Self::is_syntactic_const_expr(tree, tree.right[node as usize]),
            ExprNodeKind::Cast(_) => {
                Self::is_syntactic_const_expr(tree, tree.right[node as usize])
            }
            ExprNodeKind::Binary(bop) => {
                !matches!(
                    bop,
                    BinExprOp::Assign
                        | BinExprOp::AddAssign
                        | BinExprOp::SubAssign
                        | BinExprOp::MulAssign
                        | BinExprOp::DivAssign
                        | BinExprOp::RemAssign
                        | BinExprOp::BitAndAssign
                        | BinExprOp::BitOrAssign
                        | BinExprOp::BitXorAssign
                        | BinExprOp::ShlAssign
                        | BinExprOp::ShrAssign
                        | BinExprOp::Dot
                        | BinExprOp::Arrow
                ) && Self::is_syntactic_const_expr(tree, tree.left[node as usize])
                    && Self::is_syntactic_const_expr(tree, tree.right[node as usize])
            }
            ExprNodeKind::TernaryCond => {
                let col = tree.right[node as usize];
                col != NO_EXPR
                    && Self::is_syntactic_const_expr(tree, tree.left[node as usize])
                    && Self::is_syntactic_const_expr(tree, tree.left[col as usize])
                    && Self::is_syntactic_const_expr(tree, tree.right[col as usize])
            }
            _ => false,
        }
    }

    /// Lower a `va_list` operand (`va_start`, `va_arg`, `va_end`, `va_copy`) to `(va_list_ptr_op, is_x86_64)`:
    /// - On AArch64 (`struct __va_list` 32B): takes `&ap`, returning `Ptr(Struct(__va_list))` and `is_x86_64 = false`.
    /// - On x86-64 (`__va_list_tag[1]` 24B local array OR decayed `__va_list_tag *` parameter): returns `Ptr(Struct(__va_list_tag))` and `is_x86_64 = true`.
    fn lower_va_list_ptr(
        &mut self,
        tree: &ExprCartesianTree,
        node: u32,
        scope: HirScopeId,
    ) -> Result<(HirOpId, bool), String> {
        let raw = self.lower_cartesian_node_raw(tree, node, scope)?;
        let raw_ty = self.ops[raw.0 as usize].ty;
        let x86_arr_ty = self.ctx.types.va_list_x86_64_ty;
        let HirType::Array {
            elem: x86_tag_ty, ..
        } = *self.ctx.types.get(x86_arr_ty)
        else {
            unreachable!()
        };
        let x86_ptr_ty = self.ctx.types.intern_ptr(x86_tag_ty);
        let arm_ty = self.ctx.types.va_list_aarch64_ty;
        let arm_ptr_ty = self.ctx.types.intern_ptr(arm_ty);

        if raw_ty == x86_arr_ty {
            if let HirOpKind::Var(sym) = self.ops[raw.0 as usize].kind {
                self.symbols[sym.0 as usize].address_taken = true;
            }
            return Ok((self.decay_op(raw), true));
        }
        if raw_ty == x86_ptr_ty {
            return Ok((raw, true));
        }
        if raw_ty == arm_ty {
            let ptr = self.lower_address_of_lvalue(tree, node, scope)?;
            return Ok((ptr, false));
        }
        if raw_ty == arm_ptr_ty {
            return Ok((raw, false));
        }
        // User or header struct typedef with identical 24B[1] or 32B layout:
        let is_x86 = !self.ctx.types.is_aapcs64();
        if matches!(self.ctx.types.get(raw_ty), HirType::Array { .. }) {
            if let HirOpKind::Var(sym) = self.ops[raw.0 as usize].kind {
                self.symbols[sym.0 as usize].address_taken = true;
            }
            return Ok((self.decay_op(raw), is_x86));
        }
        if matches!(self.ctx.types.get(raw_ty), HirType::Ptr(_)) {
            return Ok((raw, is_x86));
        }
        let ptr = self.lower_address_of_lvalue(tree, node, scope)?;
        Ok((ptr, is_x86))
    }

    /// Lower a GNU C statement expression `({ stmt1; stmt2; ... })` (`<assert.h>`, `MAX`/`MIN` macros, etc.).
    fn lower_stmt_expr(
        &mut self,
        lbrace: usize,
        enclosing_scope: HirScopeId,
    ) -> Result<HirOpId, String> {
        let rbrace = self.dyck.match_idx[lbrace] as usize;
        let se_scope = self.push_scope(Some(enclosing_scope));
        let mark = self.ctx.types.tls_shadows.len();
        let saved_pending = std::mem::take(&mut self.pending_pre_stmts);
        let mut se_stmts = Vec::new();
        let mut cursor = lbrace + 1;
        while cursor < rbrace {
            if self.tokens.kinds[cursor] == TokKind::Semi {
                cursor += 1;
                continue;
            }
            let (sids, next_c) = self.parse_stmt(cursor, rbrace, se_scope)?;
            se_stmts.extend(sids);
            cursor = next_c;
        }
        self.ctx.types.restore_tls_layouts(mark);
        self.pending_pre_stmts = saved_pending;

        if let Some(&last_sid) = se_stmts.last()
            && let HirStmt::Expr(raw_expr_op) = self.stmts[last_sid.0 as usize]
        {
            let raw_ty = self.ops[raw_expr_op.0 as usize].ty;
            if raw_ty != HirTypeTable::VOID {
                se_stmts.pop();
                let expr_op = self.decay_op(raw_expr_op);
                let val_ty = self.ops[expr_op.0 as usize].ty;
                let tmp_sym = self.declare_sym(String::new(), val_ty, enclosing_scope, false);
                if matches!(
                    self.ctx.types.get(val_ty),
                    HirType::Struct(_) | HirType::Array { .. }
                ) {
                    self.symbols[tmp_sym.0 as usize].address_taken = true;
                }
                let decl_sid = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: tmp_sym,
                        init: Some(expr_op),
                    },
                    se_scope,
                );
                se_stmts.push(decl_sid);
                self.pending_pre_stmts.extend(se_stmts);
                return Ok(self.push_op(HirOpKind::Var(tmp_sym), val_ty));
            }
        }
        self.pending_pre_stmts.extend(se_stmts);
        Ok(self.push_op(HirOpKind::ConstInt(0), HirTypeTable::VOID))
    }

    fn emit_libc_builtin_forward(
        &mut self,
        libc_name: &str,
        ret_ty: TypeId,
        param_tys: Vec<TypeId>,
        args: &[HirOpId],
    ) -> Result<HirOpId, String> {
        if args.len() != param_tys.len() {
            return Err(format!(
                "`__builtin_{libc_name}` expects {} arguments, got {}",
                param_tys.len(),
                args.len()
            ));
        }
        if self.ctx.get_func_sig(libc_name).is_none() {
            self.ctx.auto_externs.push(HirExternFunc {
                name: libc_name.to_string(),
                exec_space: ExecSpace::Host,
                ret_ty,
                param_tys: param_tys.clone(),
                variadic: false,
            });
        }
        let args_start = self.call_args.len() as u32;
        let args_len = param_tys.len() as u16;
        for (&arg, &pty) in args.iter().zip(param_tys.iter()) {
            let c = self.coerce_op(arg, pty);
            self.call_args.push(c);
        }
        Ok(self.push_op(
            HirOpKind::Call {
                callee: libc_name.to_string(),
                args_start,
                args_len,
            },
            ret_ty,
        ))
    }

    fn try_lower_builtin_call(
        &mut self,
        name: &str,
        args: &[HirOpId],
        scope: HirScopeId,
    ) -> Result<Option<HirOpId>, String> {
        // Installed ACLE definitions have real vector signatures. Retain the
        // headerless compatibility builtins only when no declaration exists.
        if name.starts_with('v') && self.ctx.get_func_sig(name).is_some() {
            return Ok(None);
        }
        if name == "__builtin_complex" {
            let &[re, im] = args else {
                return Err("__builtin_complex expects two arguments".into());
            };
            let elem = self.ops[re.0 as usize].ty;
            let Some(ty) = self
                .ctx
                .types
                .complex_of(elem)
                .filter(|_| self.ops[im.0 as usize].ty == elem)
            else {
                return Err(
                    "__builtin_complex requires matching real floating-point arguments".into(),
                );
            };
            return Ok(Some(self.push_op(HirOpKind::ComplexPair { re, im }, ty)));
        }
        if let Some((fun, ty)) = crate::c99_ext::complex_builtin(name, self.ctx.types)
            && self.lookup_local_binding(name, scope).is_none()
        {
            let &[arg] = args else {
                return Err(format!("{name} expects one argument"));
            };
            return Ok(Some(self.complex_math(fun, arg, ty)));
        }
        match name {
            "__builtin_assume_aligned" => {
                if args.len() != 2 && args.len() != 3 {
                    return Err("__builtin_assume_aligned expects 2 or 3 arguments".to_string());
                }
                let p_raw = self.decay_op(args[0]);
                let p_ty = self.ops[p_raw.0 as usize].ty;
                if !matches!(self.ctx.types.get(p_ty), HirType::Ptr(_)) {
                    return Err(
                        "__builtin_assume_aligned first argument must be a pointer".to_string(),
                    );
                }
                let vp = self.ctx.types.intern_ptr(HirTypeTable::VOID);
                let p = self.coerce_op(p_raw, vp);
                let al = self.coerce_op(args[1], HirTypeTable::U64);
                let mut seq = al;
                if args.len() == 3 {
                    let mis = self.coerce_op(args[2], HirTypeTable::U64);
                    seq = self.push_op(
                        HirOpKind::Comma { lhs: seq, rhs: mis },
                        HirTypeTable::U64,
                    );
                }
                if matches!(self.ops[seq.0 as usize].kind, HirOpKind::ConstInt(_)) {
                    Ok(Some(p))
                } else {
                    let tmp_sym = self.declare_sym(String::new(), vp, scope, false);
                    let decl_sid = self.push_stmt(
                        HirStmt::VarDecl {
                            sym: tmp_sym,
                            init: Some(p),
                        },
                        scope,
                    );
                    self.pending_pre_stmts.push(decl_sid);
                    let rd = self.push_op(HirOpKind::Var(tmp_sym), vp);
                    Ok(Some(self.push_op(HirOpKind::Comma { lhs: seq, rhs: rd }, vp)))
                }
            }
            "__builtin_assume" => {
                if args.len() != 1 {
                    return Err("__builtin_assume expects 1 argument".to_string());
                }
                Ok(Some(self.push_op(HirOpKind::ConstInt(0), HirTypeTable::VOID)))
            }
            "__builtin_aarch64_crc32b"
            | "__builtin_aarch64_crc32h"
            | "__builtin_aarch64_crc32w"
            | "__builtin_aarch64_crc32x"
            | "__builtin_aarch64_crc32cb"
            | "__builtin_aarch64_crc32ch"
            | "__builtin_aarch64_crc32cw"
            | "__builtin_aarch64_crc32cx" => {
                if args.len() != 2 {
                    return Err(format!("{name} expects 2 arguments"));
                }
                let is_castagnoli = name.starts_with("__builtin_aarch64_crc32c");
                let poly: i64 = if is_castagnoli {
                    0x82F6_3B78
                } else {
                    0xEDB8_8320
                };
                let (bits, val_ty) = match name.as_bytes().last().copied().unwrap() {
                    b'b' => (8usize, HirTypeTable::U8),
                    b'h' => (16usize, HirTypeTable::U16),
                    b'w' => (32usize, HirTypeTable::U32),
                    _ => (64usize, HirTypeTable::U64),
                };
                let crc_in = self.coerce_op(args[0], HirTypeTable::U32);
                let val_coerced = self.coerce_op(args[1], val_ty);
                let val_in = self.coerce_op(val_coerced, HirTypeTable::U64);

                let crc_sym = self.declare_sym(String::new(), HirTypeTable::U32, scope, false);
                let val_sym = self.declare_sym(String::new(), HirTypeTable::U64, scope, false);
                let s1 = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: crc_sym,
                        init: Some(crc_in),
                    },
                    scope,
                );
                let s2 = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: val_sym,
                        init: Some(val_in),
                    },
                    scope,
                );
                self.pending_pre_stmts.push(s1);
                self.pending_pre_stmts.push(s2);

                // Linear O(bits) statements (never exponential DAG sharing in `mir::lower_op`!).
                for step in 0..bits {
                    let c_rd1 = self.push_op(HirOpKind::Var(crc_sym), HirTypeTable::U32);
                    let v_rd1 = self.push_op(HirOpKind::Var(val_sym), HirTypeTable::U64);
                    let v32 = self.coerce_op(v_rd1, HirTypeTable::U32);
                    let x = self.push_op(
                        HirOpKind::Binary {
                            op: HirBinOp::BitXor,
                            lhs: c_rd1,
                            rhs: v32,
                        },
                        HirTypeTable::U32,
                    );
                    let one1 = self.push_op(HirOpKind::ConstInt(1), HirTypeTable::U32);
                    let lsb = self.push_op(
                        HirOpKind::Binary {
                            op: HirBinOp::BitAnd,
                            lhs: x,
                            rhs: one1,
                        },
                        HirTypeTable::U32,
                    );
                    let z0 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::U32);
                    let mask = self.push_op(
                        HirOpKind::Binary {
                            op: HirBinOp::Sub,
                            lhs: z0,
                            rhs: lsb,
                        },
                        HirTypeTable::U32,
                    );
                    let poly_op = self.push_op(HirOpKind::ConstInt(poly), HirTypeTable::U32);
                    let masked_poly = self.push_op(
                        HirOpKind::Binary {
                            op: HirBinOp::BitAnd,
                            lhs: poly_op,
                            rhs: mask,
                        },
                        HirTypeTable::U32,
                    );
                    let c_rd2 = self.push_op(HirOpKind::Var(crc_sym), HirTypeTable::U32);
                    let one2 = self.push_op(HirOpKind::ConstInt(1), HirTypeTable::U32);
                    let shifted = self.push_op(
                        HirOpKind::Binary {
                            op: HirBinOp::Shr,
                            lhs: c_rd2,
                            rhs: one2,
                        },
                        HirTypeTable::U32,
                    );
                    let next_crc = self.push_op(
                        HirOpKind::Binary {
                            op: HirBinOp::BitXor,
                            lhs: shifted,
                            rhs: masked_poly,
                        },
                        HirTypeTable::U32,
                    );
                    let sc = self.push_stmt(
                        HirStmt::Assign {
                            target: HirLValue::Var(crc_sym),
                            value: next_crc,
                        },
                        scope,
                    );
                    self.pending_pre_stmts.push(sc);
                    if step + 1 < bits {
                        let v_rd2 = self.push_op(HirOpKind::Var(val_sym), HirTypeTable::U64);
                        let one64 = self.push_op(HirOpKind::ConstInt(1), HirTypeTable::U64);
                        let next_val = self.push_op(
                            HirOpKind::Binary {
                                op: HirBinOp::Shr,
                                lhs: v_rd2,
                                rhs: one64,
                            },
                            HirTypeTable::U64,
                        );
                        let sv = self.push_stmt(
                            HirStmt::Assign {
                                target: HirLValue::Var(val_sym),
                                value: next_val,
                            },
                            scope,
                        );
                        self.pending_pre_stmts.push(sv);
                    }
                }
                Ok(Some(self.push_op(HirOpKind::Var(crc_sym), HirTypeTable::U32)))
            }
            "__builtin_expect" => {
                if args.len() != 2 {
                    return Err("__builtin_expect expects 2 arguments".to_string());
                }
                let x = self.coerce_op(args[0], HirTypeTable::I64);
                let c = self.coerce_op(args[1], HirTypeTable::I64);
                Ok(Some(self.push_op(
                    HirOpKind::Comma { lhs: c, rhs: x },
                    HirTypeTable::I64,
                )))
            }
            "__builtin_expect_with_probability" => {
                if args.len() != 3 {
                    return Err("__builtin_expect_with_probability expects 3 arguments".to_string());
                }
                let x = self.coerce_op(args[0], HirTypeTable::I64);
                let c = self.coerce_op(args[1], HirTypeTable::I64);
                let seq1 = self.push_op(
                    HirOpKind::Comma {
                        lhs: c,
                        rhs: args[2],
                    },
                    self.ops[args[2].0 as usize].ty,
                );
                Ok(Some(self.push_op(
                    HirOpKind::Comma { lhs: seq1, rhs: x },
                    HirTypeTable::I64,
                )))
            }
            "__builtin_prefetch" => {
                if args.is_empty() || args.len() > 3 {
                    return Err("__builtin_prefetch expects 1 to 3 arguments".to_string());
                }
                let mut acc = args[0];
                for &extra in &args[1..] {
                    let ety = self.ops[extra.0 as usize].ty;
                    acc = self.push_op(
                        HirOpKind::Comma {
                            lhs: acc,
                            rhs: extra,
                        },
                        ety,
                    );
                }
                let z = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::VOID);
                Ok(Some(self.push_op(
                    HirOpKind::Comma { lhs: acc, rhs: z },
                    HirTypeTable::VOID,
                )))
            }
            "__builtin_unreachable" | "__builtin_trap" | "__builtin_abort" => {
                let call = self.emit_libc_builtin_forward(
                    "abort",
                    HirTypeTable::VOID,
                    Vec::new(),
                    &[],
                )?;
                Ok(Some(call))
            }
            "__builtin_alloca" | "__builtin_alloca_with_align" => {
                if self.exec_space != ExecSpace::Host {
                    return Err(format!("{name} is only supported in host code"));
                }
                let expected = if name == "__builtin_alloca" { 1 } else { 2 };
                if args.len() != expected {
                    return Err(format!("{name} expects {expected} argument(s)"));
                }
                self.ensure_host_libc_alloc_externs();
                let void_pty = self.ctx.types.intern_ptr(HirTypeTable::VOID);
                let u8_pty = self.ctx.types.intern_ptr(HirTypeTable::U8);
                let root_sc = HirScopeId(0);
                let (head_sym, arena_sym, off_sym) = match self.alloca_state_syms {
                    Some(t) => t,
                    None => {
                        let hs = self.declare_sym(String::new(), void_pty, root_sc, false);
                        let arr_ty = self.ctx.types.intern_array(HirTypeTable::U64, 128);
                        let asy = self.declare_sym_with_storage(
                            String::new(),
                            arr_ty,
                            root_sc,
                            false,
                            HirVarStorage::AutoAligned { align: 16 },
                        );
                        self.symbols[asy.0 as usize].address_taken = true;
                        let os = self.declare_sym(String::new(), HirTypeTable::U64, root_sc, false);
                        self.alloca_state_syms = Some((hs, asy, os));
                        (hs, asy, os)
                    }
                };
                let raw_sz = self.coerce_op(args[0], HirTypeTable::U64);
                let c0 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::U64);
                let c1 = self.push_op(HirOpKind::ConstInt(1), HirTypeTable::U64);
                let is_z = self.push_bin(HirBinOp::Eq, raw_sz, c0, HirTypeTable::I32);
                let nz_sz = self.push_ternary(is_z, c1, raw_sz, HirTypeTable::U64);
                let c15 = self.push_op(HirOpKind::ConstInt(15), HirTypeTable::U64);
                let plus15 = self.push_bin(HirBinOp::Add, nz_sz, c15, HirTypeTable::U64);
                let cm16 = self.push_op(HirOpKind::ConstInt(-16), HirTypeTable::U64);
                let aligned_sz = self.push_bin(HirBinOp::BitAnd, plus15, cm16, HirTypeTable::U64);
                let sz_sym = self.declare_sym(String::new(), HirTypeTable::U64, scope, false);
                let sz_decl = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: sz_sym,
                        init: Some(aligned_sz),
                    },
                    scope,
                );
                self.pending_pre_stmts.push(sz_decl);

                let res_sym = self.declare_sym(String::new(), void_pty, scope, false);
                let res_decl = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: res_sym,
                        init: None,
                    },
                    scope,
                );
                self.pending_pre_stmts.push(res_decl);

                let cur_off = self.push_op(HirOpKind::Var(off_sym), HirTypeTable::U64);
                let sz_v1 = self.push_op(HirOpKind::Var(sz_sym), HirTypeTable::U64);
                let new_off_val = self.push_bin(HirBinOp::Add, cur_off, sz_v1, HirTypeTable::U64);
                let new_off_sym = self.declare_sym(String::new(), HirTypeTable::U64, scope, false);
                let new_off_decl = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: new_off_sym,
                        init: Some(new_off_val),
                    },
                    scope,
                );
                self.pending_pre_stmts.push(new_off_decl);

                let sz_v2 = self.push_op(HirOpKind::Var(sz_sym), HirTypeTable::U64);
                let cap1 = self.push_op(HirOpKind::ConstInt(1024), HirTypeTable::U64);
                let c_sz = self.push_bin(HirBinOp::Le, sz_v2, cap1, HirTypeTable::I32);
                let noff_v1 = self.push_op(HirOpKind::Var(new_off_sym), HirTypeTable::U64);
                let cap2 = self.push_op(HirOpKind::ConstInt(1024), HirTypeTable::U64);
                let c_off = self.push_bin(HirBinOp::Le, noff_v1, cap2, HirTypeTable::I32);
                let fits = self.push_bin(HirBinOp::LogAnd, c_sz, c_off, HirTypeTable::I32);

                let arr_ty = self.symbols[arena_sym.0 as usize].ty;
                let arena_base = self.ptr_to_sym_byte_offset(arena_sym, arr_ty, 0, HirTypeTable::U8);
                let off_v2 = self.push_op(HirOpKind::Var(off_sym), HirTypeTable::U64);
                let arena_slot = self.push_bin(HirBinOp::Add, arena_base, off_v2, u8_pty);
                let arena_vp = self.push_cast(arena_slot, void_pty);
                let t_set_res = self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Var(res_sym),
                        value: arena_vp,
                    },
                    scope,
                );
                let noff_v2 = self.push_op(HirOpKind::Var(new_off_sym), HirTypeTable::U64);
                let t_bump = self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Var(off_sym),
                        value: noff_v2,
                    },
                    scope,
                );
                let then_slice = self.pack_slice(&[t_set_res, t_bump]);

                let sz_v3 = self.push_op(HirOpKind::Var(sz_sym), HirTypeTable::U64);
                let c16 = self.push_op(HirOpKind::ConstInt(16), HirTypeTable::U64);
                let alloc_bytes = self.push_bin(HirBinOp::Add, sz_v3, c16, HirTypeTable::U64);
                let m_start = self.call_args.len() as u32;
                self.call_args.push(alloc_bytes);
                let m_call = self.push_op(
                    HirOpKind::Call {
                        callee: "malloc".to_string(),
                        args_start: m_start,
                        args_len: 1,
                    },
                    void_pty,
                );
                let node_sym = self.declare_sym(String::new(), void_pty, scope, false);
                let e_node = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: node_sym,
                        init: Some(m_call),
                    },
                    scope,
                );
                let void_ppty = self.ctx.types.intern_ptr(void_pty);
                let node_v1 = self.push_op(HirOpKind::Var(node_sym), void_pty);
                let node_pp = self.push_cast(node_v1, void_ppty);
                let head_v1 = self.push_op(HirOpKind::Var(head_sym), void_pty);
                let e_link = self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Deref(node_pp),
                        value: head_v1,
                    },
                    scope,
                );
                let node_v2 = self.push_op(HirOpKind::Var(node_sym), void_pty);
                let e_head = self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Var(head_sym),
                        value: node_v2,
                    },
                    scope,
                );
                let node_v3 = self.push_op(HirOpKind::Var(node_sym), void_pty);
                let node_u8 = self.push_cast(node_v3, u8_pty);
                let c16_b = self.push_op(HirOpKind::ConstInt(16), HirTypeTable::U64);
                let payload_u8 = self.push_bin(HirBinOp::Add, node_u8, c16_b, u8_pty);
                let payload_vp = self.push_cast(payload_u8, void_pty);
                let e_res = self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Var(res_sym),
                        value: payload_vp,
                    },
                    scope,
                );
                let else_slice = self.pack_slice(&[e_node, e_link, e_head, e_res]);

                let if_sid = self.push_stmt(
                    HirStmt::If {
                        cond: fits,
                        then_slice,
                        else_slice,
                    },
                    scope,
                );
                self.pending_pre_stmts.push(if_sid);

                let out_op = self.push_op(HirOpKind::Var(res_sym), void_pty);
                if args.len() == 2 {
                    Ok(Some(self.push_op(
                        HirOpKind::Comma {
                            lhs: args[1],
                            rhs: out_op,
                        },
                        void_pty,
                    )))
                } else {
                    Ok(Some(out_op))
                }
            }
            "__builtin_inf" | "__builtin_infl" | "__builtin_inff128" | "__builtin_huge_val" | "__builtin_huge_vall" => {
                if !args.is_empty() {
                    return Err(format!("{name} expects 0 arguments"));
                }
                Ok(Some(self.push_op(
                    HirOpKind::ConstDouble(f64::INFINITY),
                    HirTypeTable::F64,
                )))
            }
            "__builtin_inff" | "__builtin_huge_valf" => {
                if !args.is_empty() {
                    return Err(format!("{name} expects 0 arguments"));
                }
                Ok(Some(self.push_op(
                    HirOpKind::ConstFloat(f32::INFINITY),
                    HirTypeTable::F32,
                )))
            }
            "__builtin_nan" | "__builtin_nanl" | "__builtin_nans" | "__builtin_nansl" => {
                if args.len() != 1 {
                    return Err(format!("{name} expects 1 argument"));
                }
                let nan_op = self.push_op(HirOpKind::ConstDouble(f64::NAN), HirTypeTable::F64);
                Ok(Some(self.push_op(
                    HirOpKind::Comma {
                        lhs: args[0],
                        rhs: nan_op,
                    },
                    HirTypeTable::F64,
                )))
            }
            "__builtin_nanf" | "__builtin_nansf" => {
                if args.len() != 1 {
                    return Err(format!("{name} expects 1 argument"));
                }
                let nan_op = self.push_op(HirOpKind::ConstFloat(f32::NAN), HirTypeTable::F32);
                Ok(Some(self.push_op(
                    HirOpKind::Comma {
                        lhs: args[0],
                        rhs: nan_op,
                    },
                    HirTypeTable::F32,
                )))
            }
            "__builtin_fabs" | "__builtin_fabsf" | "__builtin_fabsl" => {
                if args.len() != 1 {
                    return Err(format!("{name} expects 1 argument"));
                }
                let is_f32 = name == "__builtin_fabsf";
                let f_ty = if is_f32 {
                    HirTypeTable::F32
                } else {
                    HirTypeTable::F64
                };
                let u_ty = if is_f32 {
                    HirTypeTable::U32
                } else {
                    HirTypeTable::U64
                };
                let mask_val = if is_f32 {
                    0x7FFF_FFFFi64
                } else {
                    0x7FFF_FFFF_FFFF_FFFFi64
                };
                let (bits, _) = self.lower_float_raw_bits(args[0], scope);
                let mask_op = self.push_op(HirOpKind::ConstInt(mask_val), u_ty);
                let masked = self.push_bin(HirBinOp::BitAnd, bits, mask_op, u_ty);
                let out_slot = self.declare_sym(String::new(), u_ty, scope, false);
                self.symbols[out_slot.0 as usize].address_taken = true;
                let decl_sid = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: out_slot,
                        init: Some(masked),
                    },
                    scope,
                );
                self.pending_pre_stmts.push(decl_sid);
                let f_ptr = self.ptr_to_sym_byte_offset(out_slot, u_ty, 0, f_ty);
                Ok(Some(self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::Deref,
                        arg: f_ptr,
                    },
                    f_ty,
                )))
            }
            "__builtin_isnan"
            | "__builtin_isnanf"
            | "__builtin_isnanl"
            | "__builtin_isinf"
            | "__builtin_isinff"
            | "__builtin_isinfl"
            | "__builtin_isinf_sign"
            | "__builtin_isfinite"
            | "__builtin_isfinitef"
            | "__builtin_isfinitel"
            | "__builtin_finite"
            | "__builtin_finitef"
            | "__builtin_finitel"
            | "__builtin_isnormal"
            | "__builtin_signbit"
            | "__builtin_signbitf"
            | "__builtin_signbitl" => {
                if args.len() != 1 {
                    return Err(format!("{name} expects 1 argument"));
                }
                let coerced_in = if matches!(
                    name,
                    "__builtin_isnanf" | "__builtin_isinff" | "__builtin_isfinitef" | "__builtin_finitef" | "__builtin_signbitf"
                ) {
                    self.coerce_op(args[0], HirTypeTable::F32)
                } else if matches!(
                    name,
                    "__builtin_isnanl" | "__builtin_isinfl" | "__builtin_isfinitel" | "__builtin_finitel" | "__builtin_signbitl"
                ) {
                    self.coerce_op(args[0], HirTypeTable::F64)
                } else {
                    args[0]
                };
                let (bits, is_f64) = self.lower_float_raw_bits(coerced_in, scope);
                let u_ty = if is_f64 {
                    HirTypeTable::U64
                } else {
                    HirTypeTable::U32
                };
                let abs_mask = if is_f64 {
                    0x7FFF_FFFF_FFFF_FFFFi64
                } else {
                    0x7FFF_FFFFi64
                };
                let exp_inf = if is_f64 {
                    0x7FF0_0000_0000_0000i64
                } else {
                    0x7F80_0000i64
                };
                let min_norm = if is_f64 {
                    0x0010_0000_0000_0000i64
                } else {
                    0x0080_0000i64
                };
                if matches!(name, "__builtin_signbit" | "__builtin_signbitf" | "__builtin_signbitl")
                {
                    let sh = if is_f64 { 63 } else { 31 };
                    let sh_op = self.push_op(HirOpKind::ConstInt(sh), u_ty);
                    let shifted = self.push_bin(HirBinOp::Shr, bits, sh_op, u_ty);
                    return Ok(Some(self.coerce_op(shifted, HirTypeTable::I32)));
                }
                let mask_op = self.push_op(HirOpKind::ConstInt(abs_mask), u_ty);
                let abs_bits = self.push_bin(HirBinOp::BitAnd, bits, mask_op, u_ty);
                let inf_op = self.push_op(HirOpKind::ConstInt(exp_inf), u_ty);
                let res = match name {
                    "__builtin_isnan" | "__builtin_isnanf" | "__builtin_isnanl" => {
                        self.push_bin(HirBinOp::Gt, abs_bits, inf_op, HirTypeTable::I32)
                    }
                    "__builtin_isinf" | "__builtin_isinff" | "__builtin_isinfl" => {
                        self.push_bin(HirBinOp::Eq, abs_bits, inf_op, HirTypeTable::I32)
                    }
                    "__builtin_isinf_sign" => {
                        let is_i = self.push_bin(HirBinOp::Eq, abs_bits, inf_op, HirTypeTable::I32);
                        let sh = if is_f64 { 63 } else { 31 };
                        let sh_op = self.push_op(HirOpKind::ConstInt(sh), u_ty);
                        let sign_b = self.push_bin(HirBinOp::Shr, bits, sh_op, u_ty);
                        let sign_i32 = self.coerce_op(sign_b, HirTypeTable::I32);
                        let cm1 = self.push_op(HirOpKind::ConstInt(-1), HirTypeTable::I32);
                        let cp1 = self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I32);
                        let neg_or_pos =
                            self.push_ternary(sign_i32, cm1, cp1, HirTypeTable::I32);
                        let cz = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32);
                        self.push_ternary(is_i, neg_or_pos, cz, HirTypeTable::I32)
                    }
                    "__builtin_isfinite"
                    | "__builtin_isfinitef"
                    | "__builtin_isfinitel"
                    | "__builtin_finite"
                    | "__builtin_finitef"
                    | "__builtin_finitel" => {
                        self.push_bin(HirBinOp::Lt, abs_bits, inf_op, HirTypeTable::I32)
                    }
                    "__builtin_isnormal" => {
                        let mn_op = self.push_op(HirOpKind::ConstInt(min_norm), u_ty);
                        let ge_min =
                            self.push_bin(HirBinOp::Ge, abs_bits, mn_op, HirTypeTable::I32);
                        let lt_inf =
                            self.push_bin(HirBinOp::Lt, abs_bits, inf_op, HirTypeTable::I32);
                        self.push_bin(HirBinOp::LogAnd, ge_min, lt_inf, HirTypeTable::I32)
                    }
                    _ => unreachable!(),
                };
                Ok(Some(res))
            }
            "__builtin_fpclassify" => {
                if args.len() != 6 {
                    return Err("__builtin_fpclassify expects 6 arguments".to_string());
                }
                let c_nan = self.coerce_op(args[0], HirTypeTable::I32);
                let c_inf = self.coerce_op(args[1], HirTypeTable::I32);
                let c_norm = self.coerce_op(args[2], HirTypeTable::I32);
                let c_sub = self.coerce_op(args[3], HirTypeTable::I32);
                let c_zero = self.coerce_op(args[4], HirTypeTable::I32);
                let (bits, is_f64) = self.lower_float_raw_bits(args[5], scope);
                let u_ty = if is_f64 {
                    HirTypeTable::U64
                } else {
                    HirTypeTable::U32
                };
                let abs_mask = if is_f64 {
                    0x7FFF_FFFF_FFFF_FFFFi64
                } else {
                    0x7FFF_FFFFi64
                };
                let exp_inf = if is_f64 {
                    0x7FF0_0000_0000_0000i64
                } else {
                    0x7F80_0000i64
                };
                let min_norm = if is_f64 {
                    0x0010_0000_0000_0000i64
                } else {
                    0x0080_0000i64
                };
                let abs_sym = self.declare_sym(String::new(), u_ty, scope, false);
                let mask_op = self.push_op(HirOpKind::ConstInt(abs_mask), u_ty);
                let abs_init = self.push_bin(HirBinOp::BitAnd, bits, mask_op, u_ty);
                let decl_sid = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: abs_sym,
                        init: Some(abs_init),
                    },
                    scope,
                );
                self.pending_pre_stmts.push(decl_sid);
                let a1 = self.push_op(HirOpKind::Var(abs_sym), u_ty);
                let inf1 = self.push_op(HirOpKind::ConstInt(exp_inf), u_ty);
                let is_eq_inf = self.push_bin(HirBinOp::Eq, a1, inf1, HirTypeTable::I32);
                let t_inf_nan = self.push_ternary(is_eq_inf, c_inf, c_nan, HirTypeTable::I32);
                let a2 = self.push_op(HirOpKind::Var(abs_sym), u_ty);
                let inf2 = self.push_op(HirOpKind::ConstInt(exp_inf), u_ty);
                let is_lt_inf = self.push_bin(HirBinOp::Lt, a2, inf2, HirTypeTable::I32);
                let t_norm = self.push_ternary(is_lt_inf, c_norm, t_inf_nan, HirTypeTable::I32);
                let a3 = self.push_op(HirOpKind::Var(abs_sym), u_ty);
                let mn1 = self.push_op(HirOpKind::ConstInt(min_norm), u_ty);
                let is_lt_min = self.push_bin(HirBinOp::Lt, a3, mn1, HirTypeTable::I32);
                let t_sub = self.push_ternary(is_lt_min, c_sub, t_norm, HirTypeTable::I32);
                let a4 = self.push_op(HirOpKind::Var(abs_sym), u_ty);
                let z_u = self.push_op(HirOpKind::ConstInt(0), u_ty);
                let is_z = self.push_bin(HirBinOp::Eq, a4, z_u, HirTypeTable::I32);
                Ok(Some(self.push_ternary(is_z, c_zero, t_sub, HirTypeTable::I32)))
            }
            "__builtin_ffs" | "__builtin_ffsl" | "__builtin_ffsll" => {
                if args.len() != 1 {
                    return Err(format!("{name} expects 1 argument"));
                }
                let is64 = name != "__builtin_ffs";
                let uty = if is64 {
                    HirTypeTable::U64
                } else {
                    HirTypeTable::U32
                };
                let kind = if is64 {
                    BitIntrinsicKind::Ctz64
                } else {
                    BitIntrinsicKind::Ctz32
                };
                let a = self.coerce_op(args[0], uty);
                let z = self.push_op(HirOpKind::ConstInt(0), uty);
                let is_nz = self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::Ne,
                        lhs: a,
                        rhs: z,
                    },
                    HirTypeTable::I32,
                );
                let ctz = self.push_op(HirOpKind::BitIntrinsic { kind, arg: a }, HirTypeTable::I32);
                let one = self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I32);
                let plus1 = self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::Add,
                        lhs: ctz,
                        rhs: one,
                    },
                    HirTypeTable::I32,
                );
                let zero_i32 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32);
                Ok(Some(self.push_op(
                    HirOpKind::Ternary {
                        cond: is_nz,
                        then_op: plus1,
                        else_op: zero_i32,
                    },
                    HirTypeTable::I32,
                )))
            }
            "__builtin_memcpy" | "__builtin_memmove" => {
                let fn_name = &name["__builtin_".len()..];
                let vp = self.ctx.types.intern_ptr(HirTypeTable::VOID);
                Ok(Some(self.emit_libc_builtin_forward(
                    fn_name,
                    vp,
                    vec![vp, vp, HirTypeTable::U64],
                    args,
                )?))
            }
            "__builtin_memset" => {
                let vp = self.ctx.types.intern_ptr(HirTypeTable::VOID);
                Ok(Some(self.emit_libc_builtin_forward(
                    "memset",
                    vp,
                    vec![vp, HirTypeTable::I32, HirTypeTable::U64],
                    args,
                )?))
            }
            "__builtin_memcmp" => {
                let vp = self.ctx.types.intern_ptr(HirTypeTable::VOID);
                Ok(Some(self.emit_libc_builtin_forward(
                    "memcmp",
                    HirTypeTable::I32,
                    vec![vp, vp, HirTypeTable::U64],
                    args,
                )?))
            }
            "__builtin_strlen" => {
                let cp = self.ctx.types.intern_ptr(self.ctx.types.plain_char());
                Ok(Some(self.emit_libc_builtin_forward(
                    "strlen",
                    HirTypeTable::U64,
                    vec![cp],
                    args,
                )?))
            }
            "__builtin_strcmp" => {
                let cp = self.ctx.types.intern_ptr(self.ctx.types.plain_char());
                Ok(Some(self.emit_libc_builtin_forward(
                    "strcmp",
                    HirTypeTable::I32,
                    vec![cp, cp],
                    args,
                )?))
            }
            "__builtin_strncmp" => {
                let cp = self.ctx.types.intern_ptr(self.ctx.types.plain_char());
                Ok(Some(self.emit_libc_builtin_forward(
                    "strncmp",
                    HirTypeTable::I32,
                    vec![cp, cp, HirTypeTable::U64],
                    args,
                )?))
            }
            "__builtin_strcpy" => {
                let cp = self.ctx.types.intern_ptr(self.ctx.types.plain_char());
                Ok(Some(self.emit_libc_builtin_forward(
                    "strcpy",
                    cp,
                    vec![cp, cp],
                    args,
                )?))
            }
            "__builtin_strncpy" => {
                let cp = self.ctx.types.intern_ptr(self.ctx.types.plain_char());
                Ok(Some(self.emit_libc_builtin_forward(
                    "strncpy",
                    cp,
                    vec![cp, cp, HirTypeTable::U64],
                    args,
                )?))
            }
            "__builtin_strchr" | "__builtin_strrchr" => {
                let fn_name = &name["__builtin_".len()..];
                let cp = self.ctx.types.intern_ptr(self.ctx.types.plain_char());
                Ok(Some(self.emit_libc_builtin_forward(
                    fn_name,
                    cp,
                    vec![cp, HirTypeTable::I32],
                    args,
                )?))
            }
            "__builtin_malloc" => {
                let vp = self.ctx.types.intern_ptr(HirTypeTable::VOID);
                Ok(Some(self.emit_libc_builtin_forward(
                    "malloc",
                    vp,
                    vec![HirTypeTable::U64],
                    args,
                )?))
            }
            "__builtin_calloc" => {
                let vp = self.ctx.types.intern_ptr(HirTypeTable::VOID);
                Ok(Some(self.emit_libc_builtin_forward(
                    "calloc",
                    vp,
                    vec![HirTypeTable::U64, HirTypeTable::U64],
                    args,
                )?))
            }
            "__builtin_realloc" => {
                let vp = self.ctx.types.intern_ptr(HirTypeTable::VOID);
                Ok(Some(self.emit_libc_builtin_forward(
                    "realloc",
                    vp,
                    vec![vp, HirTypeTable::U64],
                    args,
                )?))
            }
            "__builtin_free" => {
                let vp = self.ctx.types.intern_ptr(HirTypeTable::VOID);
                Ok(Some(self.emit_libc_builtin_forward(
                    "free",
                    HirTypeTable::VOID,
                    vec![vp],
                    args,
                )?))
            }
            "__builtin_exit" => Ok(Some(self.emit_libc_builtin_forward(
                "exit",
                HirTypeTable::VOID,
                vec![HirTypeTable::I32],
                args,
            )?)),
            "__builtin_clz" => {
                if args.len() != 1 {
                    return Err("__builtin_clz expects 1 argument".to_string());
                }
                let a = self.coerce_op(args[0], HirTypeTable::U32);
                Ok(Some(self.push_op(
                    HirOpKind::BitIntrinsic {
                        kind: BitIntrinsicKind::Clz32,
                        arg: a,
                    },
                    HirTypeTable::I32,
                )))
            }
            "__builtin_clzl" | "__builtin_clzll" => {
                if args.len() != 1 {
                    return Err(format!("{name} expects 1 argument"));
                }
                let a = self.coerce_op(args[0], HirTypeTable::U64);
                Ok(Some(self.push_op(
                    HirOpKind::BitIntrinsic {
                        kind: BitIntrinsicKind::Clz64,
                        arg: a,
                    },
                    HirTypeTable::I32,
                )))
            }
            "__builtin_ctz" => {
                if args.len() != 1 {
                    return Err("__builtin_ctz expects 1 argument".to_string());
                }
                let a = self.coerce_op(args[0], HirTypeTable::U32);
                Ok(Some(self.push_op(
                    HirOpKind::BitIntrinsic {
                        kind: BitIntrinsicKind::Ctz32,
                        arg: a,
                    },
                    HirTypeTable::I32,
                )))
            }
            "__builtin_ctzl" | "__builtin_ctzll" => {
                if args.len() != 1 {
                    return Err(format!("{name} expects 1 argument"));
                }
                let a = self.coerce_op(args[0], HirTypeTable::U64);
                Ok(Some(self.push_op(
                    HirOpKind::BitIntrinsic {
                        kind: BitIntrinsicKind::Ctz64,
                        arg: a,
                    },
                    HirTypeTable::I32,
                )))
            }
            "__builtin_popcount" => {
                if args.len() != 1 {
                    return Err("__builtin_popcount expects 1 argument".to_string());
                }
                let a = self.coerce_op(args[0], HirTypeTable::U32);
                Ok(Some(self.push_op(
                    HirOpKind::BitIntrinsic {
                        kind: BitIntrinsicKind::Popcnt32,
                        arg: a,
                    },
                    HirTypeTable::I32,
                )))
            }
            "__builtin_popcountl" | "__builtin_popcountll" => {
                if args.len() != 1 {
                    return Err(format!("{name} expects 1 argument"));
                }
                let a = self.coerce_op(args[0], HirTypeTable::U64);
                Ok(Some(self.push_op(
                    HirOpKind::BitIntrinsic {
                        kind: BitIntrinsicKind::Popcnt64,
                        arg: a,
                    },
                    HirTypeTable::I32,
                )))
            }
            "__builtin_bswap16" => {
                if args.len() != 1 {
                    return Err("__builtin_bswap16 expects 1 argument".to_string());
                }
                let u16_arg = self.coerce_op(args[0], HirTypeTable::U16);
                let u32_arg = self.coerce_op(u16_arg, HirTypeTable::U32);
                let swapped32 = self.push_op(
                    HirOpKind::BitIntrinsic {
                        kind: BitIntrinsicKind::Bswap32,
                        arg: u32_arg,
                    },
                    HirTypeTable::U32,
                );
                let shift16 = self.push_op(HirOpKind::ConstInt(16), HirTypeTable::U32);
                let shifted = self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::Shr,
                        lhs: swapped32,
                        rhs: shift16,
                    },
                    HirTypeTable::U32,
                );
                Ok(Some(self.coerce_op(shifted, HirTypeTable::U16)))
            }
            "__builtin_bswap32" => {
                if args.len() != 1 {
                    return Err("__builtin_bswap32 expects 1 argument".to_string());
                }
                let a = self.coerce_op(args[0], HirTypeTable::U32);
                Ok(Some(self.push_op(
                    HirOpKind::BitIntrinsic {
                        kind: BitIntrinsicKind::Bswap32,
                        arg: a,
                    },
                    HirTypeTable::U32,
                )))
            }
            "__builtin_bswap64" => {
                if args.len() != 1 {
                    return Err("__builtin_bswap64 expects 1 argument".to_string());
                }
                let a = self.coerce_op(args[0], HirTypeTable::U64);
                Ok(Some(self.push_op(
                    HirOpKind::BitIntrinsic {
                        kind: BitIntrinsicKind::Bswap64,
                        arg: a,
                    },
                    HirTypeTable::U64,
                )))
            }
            "__atomic_load_n" => {
                if args.len() != 2 {
                    return Err("__atomic_load_n expects (ptr, memorder)".to_string());
                }
                let ptr = args[0];
                let memorder = args[1];
                let HirType::Ptr(elem_ty) = *self.ctx.types.get(self.ops[ptr.0 as usize].ty) else {
                    return Err("__atomic_load_n first argument must be a pointer".to_string());
                };
                let load_op = self.push_op(HirOpKind::AtomicLoad { ptr }, elem_ty);
                Ok(Some(self.push_op(
                    HirOpKind::Comma {
                        lhs: memorder,
                        rhs: load_op,
                    },
                    elem_ty,
                )))
            }
            "__atomic_store_n" => {
                if args.len() != 3 {
                    return Err("__atomic_store_n expects (ptr, val, memorder)".to_string());
                }
                let ptr = args[0];
                let HirType::Ptr(elem_ty) = *self.ctx.types.get(self.ops[ptr.0 as usize].ty) else {
                    return Err("__atomic_store_n first argument must be a pointer".to_string());
                };
                let val = self.coerce_op(args[1], elem_ty);
                let memorder = args[2];
                let store_op =
                    self.push_op(HirOpKind::AtomicStore { ptr, val }, HirTypeTable::VOID);
                Ok(Some(self.push_op(
                    HirOpKind::Comma {
                        lhs: memorder,
                        rhs: store_op,
                    },
                    HirTypeTable::VOID,
                )))
            }
            "__atomic_fetch_add"
            | "__atomic_fetch_sub"
            | "__atomic_fetch_and"
            | "__atomic_fetch_or"
            | "__atomic_fetch_xor"
            | "__atomic_fetch_nand"
            | "__atomic_add_fetch"
            | "__atomic_sub_fetch"
            | "__atomic_and_fetch"
            | "__atomic_or_fetch"
            | "__atomic_xor_fetch"
            | "__atomic_nand_fetch"
            | "__sync_fetch_and_add"
            | "__sync_fetch_and_sub"
            | "__sync_fetch_and_and"
            | "__sync_fetch_and_or"
            | "__sync_fetch_and_xor"
            | "__sync_fetch_and_nand"
            | "__sync_add_and_fetch"
            | "__sync_sub_and_fetch"
            | "__sync_and_and_fetch"
            | "__sync_or_and_fetch"
            | "__sync_xor_and_fetch"
            | "__sync_nand_and_fetch" => {
                let is_sync = name.starts_with("__sync_");
                let expected_args = if is_sync { 2 } else { 3 };
                if args.len() != expected_args {
                    return Err(format!("{name} expects {expected_args} arguments"));
                }
                let (rmw_op, returns_new) = match name {
                    "__atomic_fetch_add" | "__sync_fetch_and_add" => {
                        (gpucc_ir::mir::ATOMIC_RMW_ADD, false)
                    }
                    "__atomic_add_fetch" | "__sync_add_and_fetch" => {
                        (gpucc_ir::mir::ATOMIC_RMW_ADD, true)
                    }
                    "__atomic_fetch_sub" | "__sync_fetch_and_sub" => {
                        (gpucc_ir::mir::ATOMIC_RMW_SUB, false)
                    }
                    "__atomic_sub_fetch" | "__sync_sub_and_fetch" => {
                        (gpucc_ir::mir::ATOMIC_RMW_SUB, true)
                    }
                    "__atomic_fetch_and" | "__sync_fetch_and_and" => {
                        (gpucc_ir::mir::ATOMIC_RMW_AND, false)
                    }
                    "__atomic_and_fetch" | "__sync_and_and_fetch" => {
                        (gpucc_ir::mir::ATOMIC_RMW_AND, true)
                    }
                    "__atomic_fetch_or" | "__sync_fetch_and_or" => {
                        (gpucc_ir::mir::ATOMIC_RMW_OR, false)
                    }
                    "__atomic_or_fetch" | "__sync_or_and_fetch" => {
                        (gpucc_ir::mir::ATOMIC_RMW_OR, true)
                    }
                    "__atomic_fetch_xor" | "__sync_fetch_and_xor" => {
                        (gpucc_ir::mir::ATOMIC_RMW_XOR, false)
                    }
                    "__atomic_xor_fetch" | "__sync_xor_and_fetch" => {
                        (gpucc_ir::mir::ATOMIC_RMW_XOR, true)
                    }
                    "__atomic_fetch_nand" | "__sync_fetch_and_nand" => {
                        (gpucc_ir::mir::ATOMIC_RMW_NAND, false)
                    }
                    "__atomic_nand_fetch" | "__sync_nand_and_fetch" => {
                        (gpucc_ir::mir::ATOMIC_RMW_NAND, true)
                    }
                    _ => unreachable!(),
                };
                if rmw_op != gpucc_ir::mir::ATOMIC_RMW_ADD && self.exec_space != ExecSpace::Host {
                    return Err(format!("{name} is only supported in host code"));
                }
                let ptr = args[0];
                let HirType::Ptr(elem_ty) = *self.ctx.types.get(self.ops[ptr.0 as usize].ty) else {
                    return Err(format!("{name} first argument must be a pointer"));
                };
                let scaled_val = if let HirType::Ptr(inner) = *self.ctx.types.get(elem_ty) {
                    let stride = self.ctx.types.size_of(inner).max(1) as i64;
                    let v64 = self.coerce_op(args[1], HirTypeTable::U64);
                    let s64 = self.push_op(HirOpKind::ConstInt(stride), HirTypeTable::U64);
                    self.push_op(
                        HirOpKind::Binary {
                            op: HirBinOp::Mul,
                            lhs: v64,
                            rhs: s64,
                        },
                        HirTypeTable::U64,
                    )
                } else {
                    self.coerce_op(args[1], elem_ty)
                };
                let val_ty = self.ops[scaled_val.0 as usize].ty;
                let val_for_rmw = if returns_new {
                    let v_sym = self.declare_sym(String::new(), val_ty, scope, false);
                    let decl_s = self.push_stmt(
                        HirStmt::VarDecl {
                            sym: v_sym,
                            init: Some(scaled_val),
                        },
                        scope,
                    );
                    self.pending_pre_stmts.push(decl_s);
                    self.push_op(HirOpKind::Var(v_sym), val_ty)
                } else {
                    scaled_val
                };
                let old_op = if rmw_op == gpucc_ir::mir::ATOMIC_RMW_ADD {
                    self.push_op(
                        HirOpKind::AtomicFetchAdd {
                            ptr,
                            val: val_for_rmw,
                        },
                        elem_ty,
                    )
                } else {
                    self.push_op(
                        HirOpKind::AtomicRmw {
                            rmw_op,
                            ptr,
                            val: val_for_rmw,
                        },
                        elem_ty,
                    )
                };
                let res_op = if returns_new {
                    let old_c = self.coerce_op(old_op, val_ty);
                    let v_again = match self.ops[val_for_rmw.0 as usize].kind {
                        HirOpKind::Var(vs) => self.push_op(HirOpKind::Var(vs), val_ty),
                        _ => val_for_rmw,
                    };
                    let computed = match rmw_op {
                        gpucc_ir::mir::ATOMIC_RMW_ADD => self.push_op(
                            HirOpKind::Binary {
                                op: HirBinOp::Add,
                                lhs: old_c,
                                rhs: v_again,
                            },
                            val_ty,
                        ),
                        gpucc_ir::mir::ATOMIC_RMW_SUB => self.push_op(
                            HirOpKind::Binary {
                                op: HirBinOp::Sub,
                                lhs: old_c,
                                rhs: v_again,
                            },
                            val_ty,
                        ),
                        gpucc_ir::mir::ATOMIC_RMW_AND => self.push_op(
                            HirOpKind::Binary {
                                op: HirBinOp::BitAnd,
                                lhs: old_c,
                                rhs: v_again,
                            },
                            val_ty,
                        ),
                        gpucc_ir::mir::ATOMIC_RMW_OR => self.push_op(
                            HirOpKind::Binary {
                                op: HirBinOp::BitOr,
                                lhs: old_c,
                                rhs: v_again,
                            },
                            val_ty,
                        ),
                        gpucc_ir::mir::ATOMIC_RMW_XOR => self.push_op(
                            HirOpKind::Binary {
                                op: HirBinOp::BitXor,
                                lhs: old_c,
                                rhs: v_again,
                            },
                            val_ty,
                        ),
                        gpucc_ir::mir::ATOMIC_RMW_NAND => {
                            let anded = self.push_op(
                                HirOpKind::Binary {
                                    op: HirBinOp::BitAnd,
                                    lhs: old_c,
                                    rhs: v_again,
                                },
                                val_ty,
                            );
                            self.push_op(
                                HirOpKind::Unary {
                                    op: HirUnaryOp::BitNot,
                                    arg: anded,
                                },
                                val_ty,
                            )
                        }
                        _ => unreachable!(),
                    };
                    self.coerce_op(computed, elem_ty)
                } else {
                    old_op
                };
                if is_sync {
                    Ok(Some(res_op))
                } else {
                    Ok(Some(self.push_op(
                        HirOpKind::Comma {
                            lhs: args[2],
                            rhs: res_op,
                        },
                        elem_ty,
                    )))
                }
            }
            "vshrn_n_u16" | "vshrn_n_s16" => {
                if args.len() != 2 {
                    return Err(format!("`{name}` expects (vec, imm_shift)"));
                }
                let shift = crate::simd::eval_const_hir_int(&self.ops, args[1])
                    .ok_or_else(|| format!("`{name}` shift count must be an integer constant"))?;
                if !(1..=8).contains(&shift) {
                    return Err(format!("`{name}` shift count {shift} out of range 1..=8"));
                }
                let u16_vty = crate::simd::intern_hir_type(gpucc_ir::mir::simd::SimdLaneKind::U16x8, self.ctx.types);
                let src_v = self.coerce_op(args[0], u16_vty);
                let v_sym = self.declare_sym(String::new(), u16_vty, scope, false);
                let s0 = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: v_sym,
                        init: Some(src_v),
                    },
                    scope,
                );
                self.pending_pre_stmts.push(s0);

                // Headerless C compatibility: keep the result in the same D
                // representation as the ACLE wrapper, not in a GP integer.
                let elem = if name == "vshrn_n_s16" {
                    HirTypeTable::I8
                } else {
                    HirTypeTable::U8
                };
                let dst_ty = self.ctx.types.intern_vector(elem, 8);
                let mut elements = Vec::with_capacity(8);
                for lane in 0..8u8 {
                    let vec = self.push_op(HirOpKind::Var(v_sym), u16_vty);
                    let value = self.push_op(
                        HirOpKind::Simd(crate::simd::HirSimdOp::ExtractLane {
                            vec,
                            lane,
                            kind: gpucc_ir::mir::simd::SimdLaneKind::U16x8,
                        }),
                        HirTypeTable::U16,
                    );
                    let value = self.coerce_op(value, HirTypeTable::I32);
                    let count = self.push_op(HirOpKind::ConstInt(shift), HirTypeTable::I32);
                    let shifted = self.push_bin(HirBinOp::Shr, value, count, HirTypeTable::I32);
                    elements.push(self.coerce_op(shifted, elem));
                }
                crate::simd::build_vector_from_elements(
                    dst_ty,
                    &elements,
                    &mut self.ops,
                    self.ctx.types,
                    |_, _, id, _| id,
                )
                .map(Some)
            }
            "vuzp2q_u16" | "vuzp2q_s16" => {
                if args.len() != 2 {
                    return Err(format!("`{name}` expects (a, b)"));
                }
                let kind = if name == "vuzp2q_s16" {
                    gpucc_ir::mir::simd::SimdLaneKind::I16x8
                } else {
                    gpucc_ir::mir::simd::SimdLaneKind::U16x8
                };
                let vty = crate::simd::intern_hir_type(kind, self.ctx.types);
                let elem_ty = crate::simd::elem_type_id(kind);
                let a_v = self.coerce_op(args[0], vty);
                let b_v = self.coerce_op(args[1], vty);
                let a_sym = self.declare_sym(String::new(), vty, scope, false);
                let b_sym = self.declare_sym(String::new(), vty, scope, false);
                let out_sym = self.declare_sym(String::new(), vty, scope, false);
                let sa = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: a_sym,
                        init: Some(a_v),
                    },
                    scope,
                );
                let sb = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: b_sym,
                        init: Some(b_v),
                    },
                    scope,
                );
                let z = self.push_op(HirOpKind::Simd(crate::simd::HirSimdOp::Zero), vty);
                let so = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: out_sym,
                        init: Some(z),
                    },
                    scope,
                );
                self.pending_pre_stmts.extend([sa, sb, so]);

                for dst_lane in 0..8u8 {
                    let (src_sym, src_lane) = if dst_lane < 4 {
                        (a_sym, dst_lane * 2 + 1)
                    } else {
                        (b_sym, (dst_lane - 4) * 2 + 1)
                    };
                    let sv = self.push_op(HirOpKind::Var(src_sym), vty);
                    let lane_val = self.push_op(
                        HirOpKind::Simd(crate::simd::HirSimdOp::ExtractLane {
                            vec: sv,
                            lane: src_lane,
                            kind,
                        }),
                        elem_ty,
                    );
                    let cur_o = self.push_op(HirOpKind::Var(out_sym), vty);
                    let next_o = self.push_op(
                        HirOpKind::Simd(crate::simd::HirSimdOp::InsertLane {
                            vec: cur_o,
                            scalar: lane_val,
                            lane: dst_lane,
                            kind,
                        }),
                        vty,
                    );
                    let su = self.push_stmt(
                        HirStmt::Assign {
                            target: HirLValue::Var(out_sym),
                            value: next_o,
                        },
                        scope,
                    );
                    self.pending_pre_stmts.push(su);
                }
                Ok(Some(self.push_op(HirOpKind::Var(out_sym), vty)))
            }
            "vqtbl2q_u8" | "vqtbl2q_s8" => {
                if args.len() != 2 {
                    return Err(format!("`{name}` expects (tbl2, idx)"));
                }
                let tbl_ty = self.ops[args[0].0 as usize].ty;
                let u8_vty = crate::simd::intern_hir_type(gpucc_ir::mir::simd::SimdLaneKind::U8x16, self.ctx.types);
                let tbl_sym = self.declare_sym(String::new(), tbl_ty, scope, false);
                self.symbols[tbl_sym.0 as usize].address_taken = true;
                let idx_v = self.coerce_op(args[1], u8_vty);
                let idx_sym = self.declare_sym(String::new(), u8_vty, scope, false);
                let out_sym = self.declare_sym(String::new(), u8_vty, scope, false);

                let st = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: tbl_sym,
                        init: Some(args[0]),
                    },
                    scope,
                );
                let si = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: idx_sym,
                        init: Some(idx_v),
                    },
                    scope,
                );
                let z = self.push_op(HirOpKind::Simd(crate::simd::HirSimdOp::Zero), u8_vty);
                let so = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: out_sym,
                        init: Some(z),
                    },
                    scope,
                );
                self.pending_pre_stmts.extend([st, si, so]);

                for lane in 0..16u8 {
                    let iv = self.push_op(HirOpKind::Var(idx_sym), u8_vty);
                    let k_u8 = self.push_op(
                        HirOpKind::Simd(crate::simd::HirSimdOp::ExtractLane {
                            vec: iv,
                            lane,
                            kind: gpucc_ir::mir::simd::SimdLaneKind::U8x16,
                        }),
                        HirTypeTable::U8,
                    );
                    let k_i64 = self.coerce_op(k_u8, HirTypeTable::I64);
                    let c32 = self.push_op(HirOpKind::ConstInt(32), HirTypeTable::I64);
                    let in_range = self.push_op(
                        HirOpKind::Binary {
                            op: HirBinOp::Lt,
                            lhs: k_i64,
                            rhs: c32,
                        },
                        HirTypeTable::I32,
                    );
                    let tbl_bytes_ptr =
                        self.ptr_to_sym_byte_offset(tbl_sym, tbl_ty, 0, HirTypeTable::U8);
                    let iv2 = self.push_op(HirOpKind::Var(idx_sym), u8_vty);
                    let k2_u8 = self.push_op(
                        HirOpKind::Simd(crate::simd::HirSimdOp::ExtractLane {
                            vec: iv2,
                            lane,
                            kind: gpucc_ir::mir::simd::SimdLaneKind::U8x16,
                        }),
                        HirTypeTable::U8,
                    );
                    let k2_i64 = self.coerce_op(k2_u8, HirTypeTable::I64);
                    let loaded_b = self.push_op(
                        HirOpKind::Index {
                            base: tbl_bytes_ptr,
                            index: k2_i64,
                        },
                        HirTypeTable::U8,
                    );
                    let z_u8 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::U8);
                    let picked = self.push_op(
                        HirOpKind::Ternary {
                            cond: in_range,
                            then_op: loaded_b,
                            else_op: z_u8,
                        },
                        HirTypeTable::U8,
                    );
                    let cur_o = self.push_op(HirOpKind::Var(out_sym), u8_vty);
                    let next_o = self.push_op(
                        HirOpKind::Simd(crate::simd::HirSimdOp::InsertLane {
                            vec: cur_o,
                            scalar: picked,
                            lane,
                            kind: gpucc_ir::mir::simd::SimdLaneKind::U8x16,
                        }),
                        u8_vty,
                    );
                    let su = self.push_stmt(
                        HirStmt::Assign {
                            target: HirLValue::Var(out_sym),
                            value: next_o,
                        },
                        scope,
                    );
                    self.pending_pre_stmts.push(su);
                }
                let res_ty = if name == "vqtbl2q_s8" {
                    crate::simd::intern_hir_type(gpucc_ir::mir::simd::SimdLaneKind::I8x16, self.ctx.types)
                } else {
                    u8_vty
                };
                let final_v = self.push_op(HirOpKind::Var(out_sym), u8_vty);
                Ok(Some(self.coerce_op(final_v, res_ty)))
            }
            "vld2q_u16" | "vld2q_s16" | "vld4q_u8" | "vld4q_s8" => {
                if args.len() != 1 {
                    return Err(format!("`{name}` expects (ptr)"));
                }
                let (tuple_td, kind, ways): (&str, gpucc_ir::mir::simd::SimdLaneKind, u8) = match name {
                    "vld2q_u16" => ("uint16x8x2_t", gpucc_ir::mir::simd::SimdLaneKind::U16x8, 2),
                    "vld2q_s16" => ("int16x8x2_t", gpucc_ir::mir::simd::SimdLaneKind::I16x8, 2),
                    "vld4q_u8" => ("uint8x16x4_t", gpucc_ir::mir::simd::SimdLaneKind::U8x16, 4),
                    _ => ("int8x16x4_t", gpucc_ir::mir::simd::SimdLaneKind::I8x16, 4),
                };
                let tuple_ty = *self
                    .ctx
                    .types
                    .typedefs
                    .get(tuple_td)
                    .ok_or_else(|| format!("missing NEON tuple typedef `{tuple_td}`"))?;
                let vty = crate::simd::intern_hir_type(kind, self.ctx.types);
                let elem_ty = crate::simd::elem_type_id(kind);
                let elem_pty = self.ctx.types.intern_ptr(elem_ty);
                let n_lanes = kind.lanes();

                let p_cast = self.coerce_op(args[0], elem_pty);
                let p_sym = self.declare_sym(String::new(), elem_pty, scope, false);
                let sp = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: p_sym,
                        init: Some(p_cast),
                    },
                    scope,
                );
                let out_sym = self.declare_sym(String::new(), tuple_ty, scope, false);
                self.symbols[out_sym.0 as usize].address_taken = true;
                let so = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: out_sym,
                        init: None,
                    },
                    scope,
                );
                self.pending_pre_stmts.extend([sp, so]);

                for w in 0..ways {
                    let v_sym = self.declare_sym(String::new(), vty, scope, false);
                    let z = self.push_op(HirOpKind::Simd(crate::simd::HirSimdOp::Zero), vty);
                    let sv = self.push_stmt(
                        HirStmt::VarDecl {
                            sym: v_sym,
                            init: Some(z),
                        },
                        scope,
                    );
                    self.pending_pre_stmts.push(sv);
                    for lane in 0..n_lanes {
                        let pr = self.push_op(HirOpKind::Var(p_sym), elem_pty);
                        let idx_op = self.push_op(
                            HirOpKind::ConstInt(i64::from(lane) * i64::from(ways) + i64::from(w)),
                            HirTypeTable::I64,
                        );
                        let val_op = self.push_op(
                            HirOpKind::Index {
                                base: pr,
                                index: idx_op,
                            },
                            elem_ty,
                        );
                        let cv = self.push_op(HirOpKind::Var(v_sym), vty);
                        let nv = self.push_op(
                            HirOpKind::Simd(crate::simd::HirSimdOp::InsertLane {
                                vec: cv,
                                scalar: val_op,
                                lane,
                                kind,
                            }),
                            vty,
                        );
                        let su = self.push_stmt(
                            HirStmt::Assign {
                                target: HirLValue::Var(v_sym),
                                value: nv,
                            },
                            scope,
                        );
                        self.pending_pre_stmts.push(su);
                    }
                    let dst_v_ptr =
                        self.ptr_to_sym_byte_offset(out_sym, tuple_ty, u32::from(w) * 16, vty);
                    let final_v = self.push_op(HirOpKind::Var(v_sym), vty);
                    let sw = self.push_stmt(
                        HirStmt::Assign {
                            target: HirLValue::Deref(dst_v_ptr),
                            value: final_v,
                        },
                        scope,
                    );
                    self.pending_pre_stmts.push(sw);
                }
                Ok(Some(self.push_op(HirOpKind::Var(out_sym), tuple_ty)))
            }
            "__sync_val_compare_and_swap"
            | "__sync_bool_compare_and_swap"
            | "__atomic_compare_exchange_n"
            | "__atomic_compare_exchange" => {
                if self.exec_space != ExecSpace::Host {
                    return Err(format!("{name} is only supported in host code"));
                }
                let is_sync = name.starts_with("__sync_");
                let expected_args = if is_sync { 3 } else { 6 };
                if args.len() != expected_args {
                    return Err(format!("{name} expects {expected_args} arguments"));
                }
                let ptr = args[0];
                let HirType::Ptr(elem_ty) = *self.ctx.types.get(self.ops[ptr.0 as usize].ty) else {
                    return Err(format!("{name} first argument must be a pointer"));
                };
                if !matches!(
                    self.ctx.types.get(elem_ty),
                    HirType::I8
                        | HirType::U8
                        | HirType::Bool
                        | HirType::I16
                        | HirType::U16
                        | HirType::I32
                        | HirType::U32
                        | HirType::I64
                        | HirType::U64
                        | HirType::Ptr(_)
                ) {
                    return Err(format!(
                        "{name} requires a pointer to an integer or pointer object"
                    ));
                }
                if is_sync {
                    let exp_coerced = self.coerce_op(args[1], elem_ty);
                    let des_coerced = self.coerce_op(args[2], elem_ty);
                    if name == "__sync_val_compare_and_swap" {
                        return Ok(Some(self.push_op(
                            HirOpKind::AtomicCas {
                                ptr,
                                expected: exp_coerced,
                                desired: des_coerced,
                            },
                            elem_ty,
                        )));
                    }
                    let exp_sym = self.declare_sym(String::new(), elem_ty, scope, false);
                    let exp_decl = self.push_stmt(
                        HirStmt::VarDecl {
                            sym: exp_sym,
                            init: Some(exp_coerced),
                        },
                        scope,
                    );
                    self.pending_pre_stmts.push(exp_decl);
                    let exp_v1 = self.push_op(HirOpKind::Var(exp_sym), elem_ty);
                    let prev = self.push_op(
                        HirOpKind::AtomicCas {
                            ptr,
                            expected: exp_v1,
                            desired: des_coerced,
                        },
                        elem_ty,
                    );
                    let exp_v2 = self.push_op(HirOpKind::Var(exp_sym), elem_ty);
                    let eq = self.push_bin(HirBinOp::Eq, prev, exp_v2, HirTypeTable::I32);
                    return Ok(Some(self.coerce_op(eq, HirTypeTable::BOOL)));
                }

                // `__atomic_compare_exchange[_n](ptr, expected_ptr, desired[_ptr], weak, succ_mo, fail_mo)`
                let ep_ty = self.ops[args[1].0 as usize].ty;
                let HirType::Ptr(_) = *self.ctx.types.get(ep_ty) else {
                    return Err(format!("{name} second argument must be a pointer"));
                };
                let elem_pty = self.ctx.types.intern_ptr(elem_ty);
                let ep_coerced = self.coerce_op(args[1], elem_pty);
                let ep_sym = self.declare_sym(String::new(), elem_pty, scope, false);
                let ep_decl = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: ep_sym,
                        init: Some(ep_coerced),
                    },
                    scope,
                );
                self.pending_pre_stmts.push(ep_decl);

                let ep_v1 = self.push_op(HirOpKind::Var(ep_sym), elem_pty);
                let exp_loaded = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::Deref,
                        arg: ep_v1,
                    },
                    elem_ty,
                );
                let exp_sym = self.declare_sym(String::new(), elem_ty, scope, false);
                let exp_decl = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: exp_sym,
                        init: Some(exp_loaded),
                    },
                    scope,
                );
                self.pending_pre_stmts.push(exp_decl);

                let des_coerced = if name == "__atomic_compare_exchange" {
                    let dp_ty = self.ops[args[2].0 as usize].ty;
                    let HirType::Ptr(_) = *self.ctx.types.get(dp_ty) else {
                        return Err(format!("{name} third argument must be a pointer"));
                    };
                    let dp = self.coerce_op(args[2], elem_pty);
                    self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::Deref,
                            arg: dp,
                        },
                        elem_ty,
                    )
                } else {
                    self.coerce_op(args[2], elem_ty)
                };

                let exp_v_cas = self.push_op(HirOpKind::Var(exp_sym), elem_ty);
                let prev_op = self.push_op(
                    HirOpKind::AtomicCas {
                        ptr,
                        expected: exp_v_cas,
                        desired: des_coerced,
                    },
                    elem_ty,
                );
                let prev_sym = self.declare_sym(String::new(), elem_ty, scope, false);
                let prev_decl = self.push_stmt(
                    HirStmt::VarDecl {
                        sym: prev_sym,
                        init: Some(prev_op),
                    },
                    scope,
                );
                self.pending_pre_stmts.push(prev_decl);

                let prev_v1 = self.push_op(HirOpKind::Var(prev_sym), elem_ty);
                let exp_v_ne = self.push_op(HirOpKind::Var(exp_sym), elem_ty);
                let mismatch = self.push_bin(HirBinOp::Ne, prev_v1, exp_v_ne, HirTypeTable::I32);
                let ep_v2 = self.push_op(HirOpKind::Var(ep_sym), elem_pty);
                let prev_v2 = self.push_op(HirOpKind::Var(prev_sym), elem_ty);
                let store_back = self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Deref(ep_v2),
                        value: prev_v2,
                    },
                    scope,
                );
                let sb_slice = self.pack_slice(&[store_back]);
                let if_mismatch = self.push_stmt(
                    HirStmt::If {
                        cond: mismatch,
                        then_slice: sb_slice,
                        else_slice: (0, 0),
                    },
                    scope,
                );
                self.pending_pre_stmts.push(if_mismatch);

                let prev_v3 = self.push_op(HirOpKind::Var(prev_sym), elem_ty);
                let exp_v_eq = self.push_op(HirOpKind::Var(exp_sym), elem_ty);
                let matched = self.push_bin(HirBinOp::Eq, prev_v3, exp_v_eq, HirTypeTable::I32);
                let mut res = self.coerce_op(matched, HirTypeTable::BOOL);
                for &extra in &args[3..6] {
                    res = self.push_op(
                        HirOpKind::Comma {
                            lhs: extra,
                            rhs: res,
                        },
                        HirTypeTable::BOOL,
                    );
                }
                Ok(Some(res))
            }
            "__sync_lock_test_and_set" | "__atomic_exchange_n" => {
                let is_sync = name == "__sync_lock_test_and_set";
                if self.exec_space != ExecSpace::Host {
                    return Err(format!("{name} is only supported in host code"));
                }
                if args.len() != if is_sync { 2 } else { 3 } {
                    return Err(format!(
                        "{name} expects {}",
                        if is_sync { "(ptr, val)" } else { "(ptr, val, memorder)" }
                    ));
                }
                let ptr = args[0];
                let HirType::Ptr(elem_ty) = *self.ctx.types.get(self.ops[ptr.0 as usize].ty) else {
                    return Err(format!("{name} first argument must be a pointer"));
                };
                if !matches!(
                    self.ctx.types.get(elem_ty),
                    HirType::I8
                        | HirType::U8
                        | HirType::Bool
                        | HirType::I16
                        | HirType::U16
                        | HirType::I32
                        | HirType::U32
                        | HirType::I64
                        | HirType::U64
                        | HirType::Ptr(_)
                ) {
                    return Err(format!("{name} requires a pointer to an integer or pointer object"));
                }
                let val = self.coerce_op(args[1], elem_ty);
                let xchg = self.push_op(HirOpKind::AtomicXchg { ptr, val }, elem_ty);
                if is_sync {
                    Ok(Some(xchg))
                } else {
                    Ok(Some(self.push_op(
                        HirOpKind::Comma {
                            lhs: args[2],
                            rhs: xchg,
                        },
                        elem_ty,
                    )))
                }
            }
            "__sync_lock_release" => {
                if args.len() != 1 {
                    return Err("__sync_lock_release expects (ptr)".to_string());
                }
                let ptr = args[0];
                let HirType::Ptr(elem_ty) = *self.ctx.types.get(self.ops[ptr.0 as usize].ty) else {
                    return Err("__sync_lock_release first argument must be a pointer".to_string());
                };
                let zero = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32);
                let val = self.coerce_op(zero, elem_ty);
                Ok(Some(self.push_op(
                    HirOpKind::AtomicStore { ptr, val },
                    HirTypeTable::VOID,
                )))
            }
            "__sync_synchronize" | "__atomic_thread_fence" => {
                let fence = self.push_op(HirOpKind::Fence, HirTypeTable::VOID);
                if let Some(&mo) = args.first() {
                    Ok(Some(self.push_op(
                        HirOpKind::Comma {
                            lhs: mo,
                            rhs: fence,
                        },
                        HirTypeTable::VOID,
                    )))
                } else {
                    Ok(Some(fence))
                }
            }
            _ => crate::simd::try_lower_simd_builtin_call(
                name,
                args,
                &mut self.ops,
                self.ctx.types,
                |ops, _types, op_id, dst_ty| {
                    let cty = ops[op_id.0 as usize].ty;
                    if cty == dst_ty || dst_ty == HirTypeTable::VOID {
                        op_id
                    } else {
                        let id = HirOpId(ops.len() as u32);
                        ops.push(HirOp {
                            kind: HirOpKind::Cast {
                                arg: op_id,
                                target_ty: dst_ty,
                            },
                            ty: dst_ty,
                        });
                        id
                    }
                },
            ),
        }
    }

    fn resolve_template_call(
        &mut self,
        name: &str,
        type_args: Vec<TypeId>,
    ) -> Result<(String, TypeId, Vec<TypeId>), String> {
        let &tmpl_id = self
            .ctx
            .template_by_name
            .get(name)
            .ok_or_else(|| format!("unknown template `{name}`"))?;
        let bp = &self.ctx.templates[tmpl_id as usize];
        if bp.type_params.len() != type_args.len() {
            return Err(format!(
                "template `{name}` expects {} type args, got {}",
                bp.type_params.len(),
                type_args.len()
            ));
        }

        *self.ctx.total_template_calls += 1;
        self.ctx.instantiation_requests.push(InstantiationKey {
            template_id: tmpl_id,
            type_args: type_args.clone(),
        });

        let mangled = mangle_template_instance(&bp.name, &type_args, self.ctx.types);
        if let Some((rty, ptys, _, _)) = self.ctx.get_func_sig(&mangled).cloned() {
            return Ok((mangled, rty, ptys));
        }

        let bp_tu = &self.ctx.tus[bp.tu_idx];
        let mut subst = FxHashMap::default();
        for (pname, &tid) in bp.type_params.iter().zip(type_args.iter()) {
            subst.insert(pname.clone(), tid);
        }
        let mut known = self.ctx.types.known_struct_names();
        for k in subst.keys() {
            known.push(k.clone());
        }
        let rspec = try_parse_type_slice(
            bp_tu.src,
            &bp_tu.tokens,
            bp.ret_tok_range.0,
            bp.ret_tok_range.1,
            &known,
        )
        .ok_or_else(|| format!("invalid return type in template `{name}`"))?;
        let ret_ty = self.ctx.types.resolve_parsed_type(&rspec, &subst)?;
        let (params, variadic) = parse_param_list(
            bp_tu.src,
            &bp_tu.tokens,
            &bp_tu.dyck,
            bp.params_paren_tok,
            self.ctx.types,
            &subst,
        )?;
        let param_tys: Vec<TypeId> = params.into_iter().map(|(_, t)| t).collect();
        self.ctx.extra_func_sigs.insert(
            mangled.clone(),
            (ret_ty, param_tys.clone(), bp.exec_space, variadic),
        );
        Ok((mangled, ret_ty, param_tys))
    }

    fn deduce_template_args(
        &mut self,
        tmpl_id: u32,
        call_arg_tys: &[TypeId],
    ) -> Result<Vec<TypeId>, String> {
        let bp = &self.ctx.templates[tmpl_id as usize];
        let bp_tu = &self.ctx.tus[bp.tu_idx];
        // Parse raw parameter specs with template param names treated as named types.
        let mut known = self.ctx.types.known_struct_names();
        for tp in &bp.type_params {
            known.push(tp.clone());
        }
        let rparen = bp_tu.dyck.match_idx[bp.params_paren_tok] as usize;
        let d_inner = bp_tu.dyck.depth[bp.params_paren_tok] + 1;
        let mut param_specs = Vec::new();
        let mut seg_start = bp.params_paren_tok + 1;
        let mut i = seg_start;
        while i <= rparen {
            if i == rparen
                || (bp_tu.tokens.kinds[i] == TokKind::Comma && bp_tu.dyck.depth[i] == d_inner)
            {
                if i > seg_start {
                    let pname_tok = i - 1;
                    if let Some(spec) = try_parse_type_slice(
                        bp_tu.src,
                        &bp_tu.tokens,
                        seg_start,
                        pname_tok,
                        &known,
                    ) {
                        param_specs.push(spec);
                    }
                }
                seg_start = i + 1;
            }
            i += 1;
        }

        let mut deduced: FxHashMap<String, TypeId> = FxHashMap::default();
        for (spec, &arg_ty) in param_specs.iter().zip(call_arg_tys.iter()) {
            unify_template_param(spec, arg_ty, &bp.type_params, self.ctx.types, &mut deduced);
        }

        let mut out = Vec::with_capacity(bp.type_params.len());
        for tp in &bp.type_params {
            let &tid = deduced
                .get(tp)
                .ok_or_else(|| format!("could not deduce template parameter `{tp}`"))?;
            out.push(tid);
        }
        Ok(out)
    }

    /// GNU transparent unions are a *parameter* conversion, not a general
    /// permission to cast scalars to aggregates. Pass the first member's bits
    /// even for an explicit union argument, and leave variadic arguments alone.
    fn coerce_call_arg(
        &mut self,
        op: HirOpId,
        param: TypeId,
        tree: &ExprCartesianTree,
        node: u32,
        scope: HirScopeId,
    ) -> Result<HirOpId, String> {
        let first = self.ctx.types.parameter_abi_type(param);
        if first == param {
            return Ok(self.coerce_op(op, param));
        }
        let HirType::Struct(sid) = *self.ctx.types.get(param) else {
            unreachable!()
        };
        let op = self.decay_op(op);
        let arg = self.ops[op.0 as usize].ty;
        let base = if self.ctx.types.same_c_type(arg, param) {
            op
        } else {
            let types = &self.ctx.types;
            let fields = &types.structs[sid.0 as usize].fields;
            let exact = fields
                .iter()
                .position(|&(_, ty)| types.same_c_type(ty, arg));
            let member_index = exact.or_else(|| match *types.get(arg) {
                HirType::Ptr(a) => fields.iter().position(|&(_, ty)| {
                    matches!(*types.get(ty), HirType::Ptr(b)
                        if a == HirTypeTable::VOID || b == HirTypeTable::VOID)
                }),
                // Only integer constant zero is a null pointer constant.
                _ if types.is_integer(arg)
                    && matches!(
                        self.eval_scoped_constant(tree, node, scope),
                        Ok(crate::c99_ext::ConstVal::Int { bits: 0, .. })
                    ) =>
                {
                    fields.iter().position(|&(_, ty)| {
                        matches!(types.get(ty), HirType::Ptr(_) | HirType::FnPtr(_))
                    })
                }
                _ => None,
            });
            let Some(idx) = member_index else {
                return Err(format!(
                    "no compatible transparent_union member for `{}`",
                    types.mangle_name(arg)
                ));
            };
            let member = fields[idx].1;
            // All pointers have the same representation on both host ABIs.
            if member == first
                || matches!(
                    (types.get(member), types.get(first)),
                    (HirType::Ptr(_), HirType::Ptr(_))
                )
            {
                return Ok(self.coerce_op(op, first));
            }
            // Different register classes: store through the selected member,
            // then read the first one. A numeric cast would change the bits.
            let value = self.coerce_op(op, member);
            let tmp = self.declare_sym(String::new(), param, scope, false);
            let slot = self.push_op(HirOpKind::Var(tmp), param);
            let store = self.push_op(
                HirOpKind::Assign {
                    target: HirLValue::Field {
                        base: slot,
                        struct_id: sid,
                        field_idx: idx as u16,
                        is_arrow: false,
                    },
                    value,
                },
                member,
            );
            self.push_op(
                HirOpKind::Comma {
                    lhs: store,
                    rhs: slot,
                },
                param,
            )
        };
        Ok(self.push_op(
            HirOpKind::Field {
                base,
                struct_id: sid,
                field_idx: 0,
                is_arrow: false,
            },
            first,
        ))
    }

    fn complex_math(&mut self, fun: &str, op: HirOpId, ty: TypeId) -> HirOpId {
        let arg = self.coerce_op(op, ty);
        if fun == "conj" {
            self.push_op(
                HirOpKind::Unary {
                    op: HirUnaryOp::BitNot,
                    arg,
                },
                ty,
            )
        } else {
            self.complex_field(arg, ty, fun == "cimag")
        }
    }

    fn complex_field(&mut self, base: HirOpId, ty: TypeId, imag: bool) -> HirOpId {
        let HirType::Struct(struct_id) = *self.ctx.types.get(ty) else {
            unreachable!()
        };
        let elem = self.ctx.types.complex_elem(ty).unwrap();
        self.push_op(
            HirOpKind::Field {
                base,
                struct_id,
                field_idx: u16::from(imag),
                is_arrow: false,
            },
            elem,
        )
    }

    fn zero_real(&mut self, ty: TypeId) -> HirOpId {
        let zero = match ty {
            HirTypeTable::F32 => HirOpKind::ConstFloat(0.0),
            HirTypeTable::F64 => HirOpKind::ConstDouble(0.0),
            _ if self.ctx.types.is_long_double(ty) => HirOpKind::Simd(crate::simd::HirSimdOp::Zero),
            _ => HirOpKind::ConstInt(0),
        };
        self.push_op(zero, ty)
    }

    fn coerce_op(&mut self, op: HirOpId, target_ty: TypeId) -> HirOpId {
        let op = self.decay_op(op);
        let cur_ty = self.ops[op.0 as usize].ty;
        if target_ty == HirTypeTable::VOID || self.ctx.types.same_c_type(cur_ty, target_ty) {
            return op;
        }
        if self.ctx.types.complex_elem(cur_ty).is_some()
            || self.ctx.types.complex_elem(target_ty).is_some()
        {
            return self.push_cast(op, target_ty);
        }
        if let HirOpKind::X87LongDoubleLit { negative, value } = self.ops[op.0 as usize].kind
            && let Some(folded) = self.fold_x87_literal(op, negative, value, target_ty)
        {
            return folded;
        }
        let ld = self.ctx.types.long_double_binary128_ty;
        if ld != HirTypeTable::VOID
            && (cur_ty == ld || target_ty == ld)
            && self.exec_space == ExecSpace::Host
        {
            let conv = if target_ty == ld {
                self.to_binary128(op)
            } else {
                self.from_binary128(op, target_ty)
            };
            if let Some(c) = conv {
                return c;
            }
            // Anything else (pointers, aggregates, vectors) stays a `Cast` that the function-level
            // validation rejects.
        }
        self.push_op(HirOpKind::Cast { arg: op, target_ty }, target_ty)
    }

    /// Fold the x87 `long double` literal `op` into a constant of the arithmetic type `target`
    /// (C99 §6.3.1.4 / §6.3.1.5): the literal op is rewritten in place, so no x87 value remains.
    /// `None` when `target` is not arithmetic or the integer conversion would be out of range.
    fn fold_x87_literal(
        &mut self,
        op: HirOpId,
        negative: bool,
        value: crate::expr_ansv::X87Const,
        target: TypeId,
    ) -> Option<HirOpId> {
        let (kind, ty) = match target {
            HirTypeTable::F64 => {
                let v = value.to_f64();
                (HirOpKind::ConstDouble(if negative { -v } else { v }), HirTypeTable::F64)
            }
            HirTypeTable::F32 => {
                let v = value.to_f32();
                (HirOpKind::ConstFloat(if negative { -v } else { v }), HirTypeTable::F32)
            }
            HirTypeTable::BOOL => (
                HirOpKind::ConstInt(i64::from(value.is_inf || value.mant != 0)),
                HirTypeTable::BOOL,
            ),
            HirTypeTable::I8
            | HirTypeTable::U8
            | HirTypeTable::I16
            | HirTypeTable::U16
            | HirTypeTable::I32
            | HirTypeTable::U32
            | HirTypeTable::I64
            | HirTypeTable::U64 => {
                let mag = value.to_u64_trunc()?;
                let is_unsigned = matches!(
                    target,
                    HirTypeTable::U8 | HirTypeTable::U16 | HirTypeTable::U32 | HirTypeTable::U64
                );
                // The truncated value must be representable in the target type (else UB in C:
                // leave it unfolded so it is diagnosed instead of guessed).
                let bits = self.ctx.types.size_of(target) * 8;
                let v: i64 = if is_unsigned {
                    if negative && mag != 0 {
                        return None;
                    }
                    if bits < 64 && mag >> bits != 0 {
                        return None;
                    }
                    mag as i64
                } else {
                    let limit = 1u64 << (bits - 1);
                    if (!negative && mag >= limit) || (negative && mag > limit) {
                        return None;
                    }
                    if negative { (mag as i64).wrapping_neg() } else { mag as i64 }
                };
                (HirOpKind::ConstInt(v), target)
            }
            _ => return None,
        };
        self.ops[op.0 as usize] = HirOp { kind, ty };
        Some(op)
    }

    fn long_double_incdec_err() -> String {
        "unsupported: `++` / `--` on a `long double` is not implemented by `gpucc-fe`".to_string()
    }

    /// Check that the binary128 libgcc lowering applies to this value.
    fn require_binary128(&self, ty: TypeId, what: &str) -> Result<(), String> {
        if ty == self.ctx.types.long_double_x87_ty {
            return Err(format!(
                "unsupported: {what} (x87 80-bit extended precision `long double` is not \
                 implemented by `gpucc-fe` on x86-64)"
            ));
        }
        if self.exec_space != ExecSpace::Host {
            return Err(format!("unsupported: {what} in device code"));
        }
        Ok(())
    }

    /// Call the `libgcc` binary128 soft-float routine `name` (declaring it on first use).
    fn emit_tf_call(
        &mut self,
        name: &str,
        ret_ty: TypeId,
        param_tys: &[TypeId],
        args: &[HirOpId],
    ) -> HirOpId {
        if self.ctx.get_func_sig(name).is_none()
            && !self.ctx.auto_externs.iter().any(|e| e.name == name)
        {
            self.ctx.auto_externs.push(HirExternFunc {
                name: name.to_string(),
                exec_space: ExecSpace::Host,
                ret_ty,
                param_tys: param_tys.to_vec(),
                variadic: false,
            });
        }
        let args_start = self.call_args.len() as u32;
        self.call_args.extend_from_slice(args);
        self.push_op(
            HirOpKind::Call {
                callee: name.to_string(),
                args_start,
                args_len: args.len() as u16,
            },
            ret_ty,
        )
    }

    /// Materialize a binary128 constant from its bit pattern.
    fn const_binary128(&mut self, bits: u128) -> Result<HirOpId, String> {
        let ld = self.ctx.types.long_double_binary128_ty;
        let lo = self.push_op(HirOpKind::ConstInt(bits as u64 as i64), HirTypeTable::U64);
        let hi = self.push_op(
            HirOpKind::ConstInt((bits >> 64) as u64 as i64),
            HirTypeTable::U64,
        );
        crate::simd::build_vector_from_elements(
            ld,
            &[lo, hi],
            &mut self.ops,
            self.ctx.types,
            |_ops, _types, op_id, _dst_ty| op_id,
        )
    }

    /// Exact conversion of an arithmetic value to binary128 (`None` for non-arithmetic types).
    fn to_binary128(&mut self, op: HirOpId) -> Option<HirOpId> {
        let ld = self.ctx.types.long_double_binary128_ty;
        let ty = self.ops[op.0 as usize].ty;
        if ty == ld {
            return Some(op);
        }
        let (name, via) = to_tf_helper(ty)?;
        let arg = if ty == via {
            op
        } else {
            self.push_op(HirOpKind::Cast { arg: op, target_ty: via }, via)
        };
        Some(self.emit_tf_call(name, ld, &[via], &[arg]))
    }

    /// Conversion of a binary128 value to the arithmetic type `target` (C99 §6.3.1.4 truncation
    /// toward zero for integers, round-to-nearest for `double` / `float`).
    fn from_binary128(&mut self, op: HirOpId, target: TypeId) -> Option<HirOpId> {
        if target == HirTypeTable::BOOL {
            let truth = self.scalar_condition(op).ok()?;
            return Some(self.push_cast(truth, target));
        }
        let (name, via) = from_tf_helper(target)?;
        let ld = self.ctx.types.long_double_binary128_ty;
        let res = self.emit_tf_call(name, via, &[ld], &[op]);
        Some(if via == target {
            res
        } else {
            self.push_op(HirOpKind::Cast { arg: res, target_ty: target }, target)
        })
    }

    /// Test both parts of a complex expression; compare binary128 via libgcc.
    fn scalar_condition(&mut self, op: HirOpId) -> Result<HirOpId, String> {
        let ty = self.ops[op.0 as usize].ty;
        if self.ctx.types.complex_elem(ty).is_some() || ty == self.ctx.types.long_double_x87_ty {
            return Ok(self.push_cast(op, HirTypeTable::BOOL));
        }
        if !self.ctx.types.is_long_double(ty) {
            return Ok(op);
        }
        self.require_binary128(ty, "a `long double` controlling expression")?;
        let zero = self.const_binary128(0)?;
        let r = self.emit_tf_call("__netf2", HirTypeTable::I32, &[ty, ty], &[op, zero]);
        let z = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32);
        Ok(self.push_op(
            HirOpKind::Binary {
                op: HirBinOp::Ne,
                lhs: r,
                rhs: z,
            },
            HirTypeTable::I32,
        ))
    }

    /// Binary operator with at least one `long double` operand: C99 §6.3.1.8 converts the other
    /// operand to `long double`, then the operation is a `libgcc` binary128 call.
    fn lower_long_double_binary(
        &mut self,
        op: HirBinOp,
        lhs: HirOpId,
        rhs: HirOpId,
    ) -> Result<HirOpId, String> {
        if !self.ctx.types.is_aapcs64() {
            // Only enabled in a complex calculation (checked at function validation).
            use HirBinOp::*;
            let ty = match op {
                LogAnd | LogOr => {
                    let lhs = self.scalar_condition(lhs)?;
                    let rhs = self.scalar_condition(rhs)?;
                    return Ok(self.push_bin(op, lhs, rhs, HirTypeTable::I32));
                }
                Add | Sub | Mul | Div => self.ctx.types.long_double_ty(),
                Eq | Ne | Lt | Le | Gt | Ge => HirTypeTable::I32,
                _ => return Err(format!("invalid `{op:?}` with long double")),
            };
            let lhs = self.coerce_op(lhs, self.ctx.types.long_double_ty());
            let rhs = self.coerce_op(rhs, self.ctx.types.long_double_ty());
            return Ok(self.push_bin(op, lhs, rhs, ty));
        }
        let ld = self.ctx.types.long_double_binary128_ty;
        for side in [lhs, rhs] {
            let t = self.ops[side.0 as usize].ty;
            if self.ctx.types.is_long_double(t) {
                self.require_binary128(t, "`long double` arithmetic")?;
            }
        }
        if matches!(op, HirBinOp::LogAnd | HirBinOp::LogOr) {
            let l = self.scalar_condition(lhs)?;
            let r = self.scalar_condition(rhs)?;
            return Ok(self.push_op(HirOpKind::Binary { op, lhs: l, rhs: r }, HirTypeTable::I32));
        }
        let (name, cmp) = match op {
            HirBinOp::Add => ("__addtf3", None),
            HirBinOp::Sub => ("__subtf3", None),
            HirBinOp::Mul => ("__multf3", None),
            HirBinOp::Div => ("__divtf3", None),
            // Each comparison routine returns an `int` that relates to zero exactly as the
            // operands relate to each other, and fails the test when either operand is a NaN.
            HirBinOp::Eq => ("__eqtf2", Some(HirBinOp::Eq)),
            HirBinOp::Ne => ("__netf2", Some(HirBinOp::Ne)),
            HirBinOp::Lt => ("__lttf2", Some(HirBinOp::Lt)),
            HirBinOp::Le => ("__letf2", Some(HirBinOp::Le)),
            HirBinOp::Gt => ("__gttf2", Some(HirBinOp::Gt)),
            HirBinOp::Ge => ("__getf2", Some(HirBinOp::Ge)),
            _ => {
                return Err(format!(
                    "invalid operands to binary `{op:?}` (have `long double`)"
                ));
            }
        };
        let bad = || "invalid non-arithmetic operand in `long double` expression".to_string();
        let l = self.to_binary128(lhs).ok_or_else(bad)?;
        let r = self.to_binary128(rhs).ok_or_else(bad)?;
        match cmp {
            None => Ok(self.emit_tf_call(name, ld, &[ld, ld], &[l, r])),
            Some(rel) => {
                let res = self.emit_tf_call(name, HirTypeTable::I32, &[ld, ld], &[l, r]);
                let z = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32);
                Ok(self.push_op(
                    HirOpKind::Binary {
                        op: rel,
                        lhs: res,
                        rhs: z,
                    },
                    HirTypeTable::I32,
                ))
            }
        }
    }
}

/// libgcc binary128 conversions shared by scalar HIR and pair MIR lowering.
pub(crate) fn to_tf_helper(ty: TypeId) -> Option<(&'static str, TypeId)> {
    Some(match ty {
        HirTypeTable::F64 => ("__extenddftf2", HirTypeTable::F64),
        HirTypeTable::F32 => ("__extendsftf2", HirTypeTable::F32),
        HirTypeTable::BOOL
        | HirTypeTable::I8
        | HirTypeTable::U8
        | HirTypeTable::I16
        | HirTypeTable::U16
        | HirTypeTable::I32 => ("__floatsitf", HirTypeTable::I32),
        HirTypeTable::U32 => ("__floatunsitf", HirTypeTable::U32),
        HirTypeTable::I64 => ("__floatditf", HirTypeTable::I64),
        HirTypeTable::U64 => ("__floatunditf", HirTypeTable::U64),
        _ => return None,
    })
}

pub(crate) fn from_tf_helper(ty: TypeId) -> Option<(&'static str, TypeId)> {
    Some(match ty {
        HirTypeTable::F64 => ("__trunctfdf2", HirTypeTable::F64),
        HirTypeTable::F32 => ("__trunctfsf2", HirTypeTable::F32),
        HirTypeTable::I8
        | HirTypeTable::U8
        | HirTypeTable::I16
        | HirTypeTable::U16
        | HirTypeTable::I32 => ("__fixtfsi", HirTypeTable::I32),
        HirTypeTable::U32 => ("__fixunstfsi", HirTypeTable::U32),
        HirTypeTable::I64 => ("__fixtfdi", HirTypeTable::I64),
        HirTypeTable::U64 => ("__fixunstfdi", HirTypeTable::U64),
        _ => return None,
    })
}

fn unify_template_param(
    spec: &ParsedTypeSpec,
    actual: TypeId,
    type_params: &[String],
    types: &HirTypeTable,
    deduced: &mut FxHashMap<String, TypeId>,
) {
    match spec {
        ParsedTypeSpec::Named(n) => {
            if type_params.iter().any(|tp| tp == n) {
                deduced.entry(n.clone()).or_insert(actual);
            }
        }
        ParsedTypeSpec::Ptr(inner) => {
            if let HirType::Ptr(actual_inner) = *types.get(actual) {
                unify_template_param(inner, actual_inner, type_params, types, deduced);
            }
        }
        ParsedTypeSpec::Array(inner, _)
        | ParsedTypeSpec::ArrayExpr { elem: inner, .. }
        | ParsedTypeSpec::VectorBytes(inner, _) => {
            if let HirType::Array { elem, .. }
            | HirType::Vector { elem, .. }
            | HirType::Ptr(elem) = *types.get(actual)
            {
                unify_template_param(inner, elem, type_params, types, deduced);
            }
        }
        ParsedTypeSpec::TypeofExpr(_) => {}
        ParsedTypeSpec::FnPtr { ret, params, .. } => {
            if let HirType::FnPtr(sig_id) = *types.get(actual) {
                let sig = &types.fn_sigs[sig_id as usize];
                unify_template_param(ret, sig.ret, type_params, types, deduced);
                for (ps, &pa) in params.iter().zip(sig.params.iter()) {
                    unify_template_param(ps, pa, type_params, types, deduced);
                }
            }
        }
    }
}

fn promote_numeric_type(a: TypeId, b: TypeId) -> TypeId {
    usual_arithmetic_type(a, b)
}

#[allow(clippy::too_many_arguments)]
fn lower_function_body<B: ComputeBackend>(
    name: &str,
    exec_space: ExecSpace,
    linkage: SymLinkage,
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    ret_tok_range: (usize, usize),
    params_paren_tok: usize,
    body_brace_tok: usize,
    type_subst: &FxHashMap<String, TypeId>,
    ctx: &mut LoweringCtx<'_, B>,
) -> Result<HirFunc, String> {
    let mut known_types = ctx.types.known_struct_names();
    for k in type_subst.keys() {
        known_types.push(k.clone());
    }
    let ret_spec = global_base_spec(src, tokens, dyck, ret_tok_range.0, ret_tok_range.1, &known_types)
        .ok_or_else(|| format!("invalid return type on `{name}`"))?;
    let ret_ty = ctx.types.resolve_parsed_type(&ret_spec, type_subst)?;
    let (param_defs, _variadic) =
        parse_param_list(src, tokens, dyck, params_paren_tok, ctx.types, type_subst)?;

    let needs_sret = matches!(exec_space, ExecSpace::Host | ExecSpace::HostDevice)
        && ctx.types.needs_sret(ret_ty);
    let hir_ret_ty = if needs_sret {
        ctx.types.intern_ptr(ret_ty)
    } else {
        ret_ty
    };

    let mut builder = FuncBuilder {
        src,
        tokens,
        dyck,
        type_subst,
        known_types,
        ctx,
        exec_space,
        ret_ty,
        sret_sym: None,
        symbols: Vec::new(),
        ops: Vec::new(),
        call_args: Vec::new(),
        stmts: Vec::new(),
        block_items: Vec::new(),
        labels: FxHashMap::default(),
        synth_label_counter: 0,
        active_switches: Vec::new(),
        inline_asms: Vec::new(),
        pending_pre_stmts: Vec::new(),
        ast_parents: Vec::new(),
        ast_is_scope: Vec::new(),
        scope_decls: Vec::new(),
        local_static_scopes: Vec::new(),
        vla_entry_heap_syms: Vec::new(),
        alloca_state_syms: None,
        vla_byte_sizes: FxHashMap::default(),
        // Function-local anonymous aggregates (`__anon_agg_N`, `__anon_nested_N`, `__local_anon_N`)
        // are numbered from a base the file-scope counter never reaches: a local
        // `typedef struct { ... } t;` must not resolve to a file-scope anonymous struct that
        // happens to carry the same ordinal.
        local_anon_counter: LOCAL_ANON_COUNTER_BASE,
        local_static_counter: 0,
    };

    let root_scope = builder.push_scope(None);
    let mut param_syms = Vec::with_capacity(param_defs.len() + usize::from(needs_sret));
    if needs_sret {
        let sret = builder.declare_sym("__gpucc_sret".to_string(), hir_ret_ty, root_scope, true);
        param_syms.push(sret);
        builder.sret_sym = Some(sret);
    }
    for (pname, pty) in param_defs {
        param_syms.push(builder.declare_sym(pname, pty, root_scope, true));
    }

    let mut body_slice = builder.parse_brace_block(body_brace_tok, root_scope)?;
    if !builder.vla_entry_heap_syms.is_empty() || builder.alloca_state_syms.is_some() {
        let heap_syms = builder.vla_entry_heap_syms.clone();
        let alloca_syms = builder.alloca_state_syms;
        let void_pty = builder.ctx.types.intern_ptr(HirTypeTable::VOID);
        // 1. Rewrite every `HirStmt::Return(opt_val)` to evaluate `opt_val` into a scratch symbol FIRST,
        //    free any active VLA / `__builtin_alloca` heap buffers, and then return the saved value!
        let orig_stmt_count = builder.stmts.len();
        for si in 0..orig_stmt_count {
            if let HirStmt::Return(opt_val) = builder.stmts[si].clone() {
                let mut seq: Vec<HirStmtId> = Vec::with_capacity(heap_syms.len() + 3);
                let final_ret_val = if let Some(vop) = opt_val {
                    let vty = builder.ops[vop.0 as usize].ty;
                    let rsym = builder.declare_sym(String::new(), vty, root_scope, false);
                    seq.push(builder.push_stmt(
                        HirStmt::VarDecl {
                            sym: rsym,
                            init: Some(vop),
                        },
                        root_scope,
                    ));
                    Some(builder.push_op(HirOpKind::Var(rsym), vty))
                } else {
                    None
                };
                for &hs in &heap_syms {
                    seq.push(builder.emit_free_if_nonnull_stmt(hs, root_scope));
                }
                if let Some((head_sym, _, _)) = alloca_syms {
                    seq.push(builder.emit_free_alloca_list_stmt(head_sym, root_scope));
                }
                seq.push(builder.push_stmt(HirStmt::Return(final_ret_val), root_scope));
                let seq_slice = builder.pack_slice(&seq);
                let one = builder.push_op(HirOpKind::ConstInt(1), HirTypeTable::I32);
                builder.stmts[si] = HirStmt::If {
                    cond: one,
                    then_slice: seq_slice,
                    else_slice: (0, 0),
                };
            }
        }
        // 2. Prepend `heap_sym = NULL` / `alloca` state initializers at function entry and append fallthrough cleanup!
        let mut wrapped_body: Vec<HirStmtId> =
            Vec::with_capacity(heap_syms.len() * 2 + 4 + body_slice.1 as usize);
        for &hs in &heap_syms {
            let z0 = builder.push_op(HirOpKind::ConstInt(0), HirTypeTable::U64);
            let null_p = builder.push_op(
                HirOpKind::Cast {
                    arg: z0,
                    target_ty: void_pty,
                },
                void_pty,
            );
            wrapped_body.push(builder.push_stmt(
                HirStmt::VarDecl {
                    sym: hs,
                    init: Some(null_p),
                },
                root_scope,
            ));
        }
        if let Some((head_sym, arena_sym, off_sym)) = alloca_syms {
            let z0 = builder.push_op(HirOpKind::ConstInt(0), HirTypeTable::U64);
            let null_p = builder.push_op(
                HirOpKind::Cast {
                    arg: z0,
                    target_ty: void_pty,
                },
                void_pty,
            );
            wrapped_body.push(builder.push_stmt(
                HirStmt::VarDecl {
                    sym: head_sym,
                    init: Some(null_p),
                },
                root_scope,
            ));
            wrapped_body.push(builder.push_stmt(
                HirStmt::VarDecl {
                    sym: arena_sym,
                    init: None,
                },
                root_scope,
            ));
            let z_off = builder.push_op(HirOpKind::ConstInt(0), HirTypeTable::U64);
            wrapped_body.push(builder.push_stmt(
                HirStmt::VarDecl {
                    sym: off_sym,
                    init: Some(z_off),
                },
                root_scope,
            ));
        }
        let b_start = body_slice.0 as usize;
        let b_end = b_start + body_slice.1 as usize;
        wrapped_body.extend_from_slice(&builder.block_items[b_start..b_end].to_vec());
        for &hs in &heap_syms {
            wrapped_body.push(builder.emit_free_if_nonnull_stmt(hs, root_scope));
        }
        if let Some((head_sym, _, _)) = alloca_syms {
            wrapped_body.push(builder.emit_free_alloca_list_stmt(head_sym, root_scope));
        }
        body_slice = builder.pack_slice(&wrapped_body);
    }

    // C99 §6.8.6.1p1: every `goto` must name a label defined somewhere in the enclosing function.
    let mut undefined: Vec<&str> = builder
        .labels
        .iter()
        .filter(|(_, (_, defined))| !defined)
        .map(|(label, _)| label.as_str())
        .collect();
    undefined.sort_unstable();
    if let Some(label) = undefined.first() {
        return Err(format!("use of undeclared label `{label}` in function `{name}`"));
    }

    // Support the x87 corresponding real type (e.g. CMPLXL parameters,
    // creall results and accesses through a pointer to a complex object).
    // Preserve the existing diagnostics on standalone scalar x87 code.
    let types = &*builder.ctx.types;
    let x87 = types.long_double_x87_ty;
    let involves_complex = |t| {
        types.complex_elem(t).is_some()
            || matches!(*types.get(t), HirType::Ptr(elem) if types.complex_elem(elem).is_some())
    };
    let has_complex = involves_complex(ret_ty)
        || builder.symbols.iter().any(|s| involves_complex(s.ty))
        || builder.ops.iter().any(|op| involves_complex(op.ty));
    if has_complex && exec_space != ExecSpace::Host {
        return Err("_Complex arithmetic is only supported in host code".into());
    }
    let check_abi = |t, what: &str| {
        if t == x87 && has_complex {
            Ok(())
        } else {
            types.check_by_value_abi(t, what)
        }
    };
    check_abi(ret_ty, &format!("return from `{name}`"))?;
    for &sym in &param_syms {
        let param = &builder.symbols[sym.0 as usize];
        check_abi(param.ty, &format!("parameter `{}` of `{name}`", param.name))?;
    }

    // Validate SIMD vector type-safety: reject `scalar <-> Vector` casts and boolean/branch conditions on vectors
    // cleanly at compile time rather than allowing GPR <-> V128 `MirOp::Copy` / `ConstInt` mismatches in codegen.
    let is_vec_ty = |t: TypeId, tbl: &HirTypeTable| matches!(tbl.get(t), HirType::Vector { .. });
    // `packed` / over-aligned aggregates have exact memory layout but no by-value calling convention.
    for op in &builder.ops {
        if let HirOpKind::Call { args_start, args_len, .. }
        | HirOpKind::CallSret { args_start, args_len, .. }
        | HirOpKind::CallIndirect { args_start, args_len, .. }
        | HirOpKind::CallIndirectSret { args_start, args_len, .. } = &op.kind
        {
            // An sret op carries the hidden pointer, not the result type.
            let result = match (&op.kind, types.get(op.ty)) {
                (
                    HirOpKind::CallSret { .. } | HirOpKind::CallIndirectSret { .. },
                    HirType::Ptr(t),
                ) => *t,
                _ => op.ty,
            };
            check_abi(result, &format!("call result in `{name}`"))?;
            let a0 = *args_start as usize;
            for arg in &builder.call_args[a0..a0 + *args_len as usize] {
                check_abi(
                    builder.ops[arg.0 as usize].ty,
                    &format!("call argument in `{name}`"),
                )?;
            }
        }
    }
    if exec_space != ExecSpace::Host
        && (!builder.ctx.types.unaligned_packed_structs.is_empty()
            || !builder.ctx.types.packed_bitfield_structs.is_empty())
    {
        if builder.ctx.types.type_has_unaligned_regular_field(ret_ty)
            || builder.ctx.types.type_has_packed_bitfield(ret_ty)
        {
            return Err(format!(
                "unsupported: unaligned `packed` aggregate return type in GPU device function `{name}`"
            ));
        }
        for &psym in &param_syms {
            let pty = builder.symbols[psym.0 as usize].ty;
            if builder.ctx.types.type_has_unaligned_regular_field(pty)
                || builder.ctx.types.type_has_packed_bitfield(pty)
            {
                return Err(format!(
                    "unsupported: unaligned `packed` aggregate parameter in GPU device function `{name}`"
                ));
            }
        }
        for op in &builder.ops {
            if let HirOpKind::Field { struct_id, .. } = &op.kind
                && (builder.ctx.types.struct_has_unaligned_regular_field(*struct_id)
                    || builder.ctx.types.struct_has_packed_bitfield(*struct_id))
            {
                return Err(format!(
                    "unsupported: access to unaligned `packed` struct `{}` inside GPU device function `{name}`",
                    builder.ctx.types.structs[struct_id.0 as usize].name
                ));
            }
        }
    }
    if !has_complex
        && builder.ops.iter().any(|op| match op.kind {
            HirOpKind::CompoundAssign { rhs, .. } => {
                op.ty == x87 || builder.ops[rhs.0 as usize].ty == x87
            }
            HirOpKind::X87LongDoubleLit { .. } => true,
            HirOpKind::Binary { lhs, .. }
            | HirOpKind::Unary {
                op: HirUnaryOp::Neg,
                arg: lhs,
            } => builder.ops[lhs.0 as usize].ty == x87,
            _ => false,
        })
    {
        return Err(format!(
            "unsupported: standalone x87 `long double` arithmetic in function `{name}`"
        ));
    }
    // A struct / union value is never a scalar operand (C99 §6.5.3.3, §6.5.5-§6.5.15). Valid C
    // cannot contain one, except through the opaque 128-bit integer record that `__int128`
    // is normalized to, whose arithmetic must be a hard error rather than an operation on
    // the record's address.
    {
        let types = &*builder.ctx.types;
        let ty_is_agg = |t: TypeId| {
            matches!(types.get(t), HirType::Struct(_)) && types.complex_elem(t).is_none()
        };
        let is_agg = |id: &HirOpId| ty_is_agg(builder.ops[id.0 as usize].ty);
        let mut bad = builder.ops.iter().any(|op| match &op.kind {
            HirOpKind::Binary { lhs, rhs, .. } => is_agg(lhs) || is_agg(rhs),
            HirOpKind::Unary {
                op: HirUnaryOp::Neg | HirUnaryOp::LogNot | HirUnaryOp::BitNot,
                arg,
            } => is_agg(arg),
            HirOpKind::Ternary { cond, .. } => is_agg(cond),
            HirOpKind::CompoundAssign { rhs, .. } => ty_is_agg(op.ty) || is_agg(rhs),
            HirOpKind::IncDec { .. } => ty_is_agg(op.ty),
            _ => false,
        });
        bad |= builder.stmts.iter().any(|stmt| match stmt {
            HirStmt::If { cond, .. }
            | HirStmt::While { cond, .. }
            | HirStmt::DoWhile { cond, .. }
            | HirStmt::For { cond, .. }
            | HirStmt::Switch { cond, .. } => is_agg(cond),
            _ => false,
        });
        if bad {
            return Err(format!(
                "invalid use of a struct / union value as a scalar operand in function `{name}` \
                 (128-bit integer arithmetic is not implemented by `gpucc-fe`)"
            ));
        }
    }
    for op in &builder.ops {
        match &op.kind {
            HirOpKind::Cast { arg, target_ty } if *target_ty != HirTypeTable::VOID => {
                let src_ty = builder.ops[arg.0 as usize].ty;
                if types.complex_elem(src_ty).is_some()
                    || types.complex_elem(*target_ty).is_some()
                    || (has_complex && (src_ty == x87 || *target_ty == x87))
                {
                    if [src_ty, *target_ty].into_iter().all(|t| {
                        types.is_integer(t)
                            || types.complex_of(t).is_some()
                            || types.complex_elem(t).is_some()
                    }) {
                        continue;
                    }
                    return Err(
                        "invalid conversion between _Complex and non-arithmetic type".into(),
                    );
                }
                if builder.ctx.types.is_long_double(src_ty)
                    || builder.ctx.types.is_long_double(*target_ty)
                {
                    return Err(format!(
                        "unsupported conversion involving `long double` in function `{name}` \
                         (x87 80-bit `long double` on x86-64, device code, and non-arithmetic \
                         conversions are not implemented by `gpucc-fe`)"
                    ));
                }
                // C has no conversion to or from a struct / union type (C99 §6.5.4p2, §6.5.16.1).
                // This also keeps the opaque 128-bit integer record (`__int128`) from being
                // assigned a 64-bit scalar.
                let src_is_agg = matches!(builder.ctx.types.get(src_ty), HirType::Struct(_));
                let dst_is_agg = matches!(builder.ctx.types.get(*target_ty), HirType::Struct(_));
                if (src_is_agg || dst_is_agg) && src_ty != *target_ty {
                    return Err(format!(
                        "cannot convert between `{}` and `{}` in function `{name}` (no conversion \
                         to or from a struct / union type; 128-bit integer arithmetic is not \
                         implemented by `gpucc-fe`)",
                        builder.ctx.types.mangle_name(src_ty),
                        builder.ctx.types.mangle_name(*target_ty)
                    ));
                }
                if is_vec_ty(src_ty, builder.ctx.types) != is_vec_ty(*target_ty, builder.ctx.types)
                    || (is_vec_ty(src_ty, types)
                        && types.size_of(src_ty) != types.size_of(*target_ty))
                {
                    return Err(format!(
                        "cannot convert between `{}` and SIMD vector type `{}` in function `{name}`",
                        builder.ctx.types.mangle_name(src_ty),
                        builder.ctx.types.mangle_name(*target_ty)
                    ));
                }
            }
            HirOpKind::Unary {
                op: HirUnaryOp::LogNot,
                arg,
            } => {
                if is_vec_ty(builder.ops[arg.0 as usize].ty, builder.ctx.types) {
                    return Err(format!(
                        "SIMD vector value cannot be used as scalar operand to `!` in function `{name}`"
                    ));
                }
            }
            HirOpKind::Ternary { cond, .. } => {
                if is_vec_ty(builder.ops[cond.0 as usize].ty, builder.ctx.types) {
                    return Err(format!(
                        "SIMD vector value cannot be used as scalar `?:` condition in function `{name}`"
                    ));
                }
            }
            HirOpKind::Binary {
                op: HirBinOp::LogAnd | HirBinOp::LogOr,
                lhs,
                rhs,
            } => {
                if is_vec_ty(builder.ops[lhs.0 as usize].ty, builder.ctx.types)
                    || is_vec_ty(builder.ops[rhs.0 as usize].ty, builder.ctx.types)
                {
                    return Err(format!(
                        "SIMD vector value cannot be used in logical `&&` / `||` in function `{name}`"
                    ));
                }
            }
            _ => {}
        }
    }
    for stmt in &builder.stmts {
        let cond_opt = match stmt {
            HirStmt::If { cond, .. }
            | HirStmt::While { cond, .. }
            | HirStmt::DoWhile { cond, .. }
            | HirStmt::For { cond, .. }
            | HirStmt::Switch { cond, .. } => Some(*cond),
            _ => None,
        };
        if let Some(c) = cond_opt
            && is_vec_ty(builder.ops[c.0 as usize].ty, builder.ctx.types)
        {
            return Err(format!(
                "SIMD vector value cannot be used as scalar branch/switch condition in function `{name}`"
            ));
        }
    }

    // Run Pass 4 Tarjan-Vishkin / Wyllie Stackless Euler-Tour Scan over the function's scopes & AST!
    let scope_euler = build_euler_tour(
        &builder.ast_parents,
        &builder.ast_is_scope,
        builder.ctx.backend,
    );

    Ok(HirFunc {
        name: name.to_string(),
        exec_space,
        linkage,
        ret_ty: hir_ret_ty,
        params: param_syms,
        symbols: builder.symbols,
        ops: builder.ops,
        call_args: builder.call_args,
        stmts: builder.stmts,
        block_items: builder.block_items,
        body_slice,
        inline_asms: builder.inline_asms,
        scope_euler,
        has_sret: needs_sret,
        launch_bounds: None,
    })
}

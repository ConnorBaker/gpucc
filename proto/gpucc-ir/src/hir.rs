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

use std::collections::HashMap;

use crate::algebra::{ComputeBackend, SequentialBackend};
use crate::c99_ext::{
    default_variadic_arg_type, eval_const_int_tokens, parse_aggregate_fields,
    parse_c99_declarator, parse_enum_def, parse_sub_declarator_with_base, parse_top_level_global,
    parse_typedef_decl, promote_c99_integer, resolve_builtin_c99_type, split_brace_init_items,
    usual_arithmetic_type, BitIntrinsicKind,
};
use crate::cuda_abi::{
    lookup_builtin_cuda_constant, parse_inline_ptx_asm_spans, resolve_builtin_cudart_host_func,
    resolve_cuda_device_intrinsic, try_split_triple_chevron,
};
use crate::dyck::{analyze_delimiters, DyckTree};
use crate::expr_ansv::{
    decode_string_literal, parse_expr_ansv, string_literal_bytes, try_parse_type_slice, BinExprOp,
    ExprCartesianTree, ExprNodeKind, IntLitVal, ParsedTypeSpec, UnaryExprOp, NO_EXPR,
};
use crate::layout_euler::{align_up, build_euler_tour, layout_struct, EulerTree, StructLayout, NO_NODE};
use crate::lexer::{lex_source, TokKind, TokTable};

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
    /// C++ template instantiation vague linkage (`STB_WEAK`)
    Weak,
}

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

pub type HirTypeKind = HirType;

#[derive(Clone, Debug)]
pub struct HirStructDef {
    pub name: String,
    pub fields: Vec<(String, TypeId)>,
    pub layout: StructLayout,
    pub is_union: bool,
}

/// Interned flat type table across a `HirModule`.
#[derive(Clone, Debug)]
pub struct HirTypeTable {
    pub types: Vec<HirType>,
    pub structs: Vec<HirStructDef>,
    pub fn_sigs: Vec<HirFnSig>,
    pub typedefs: HashMap<String, TypeId>,
    pub enum_consts: HashMap<String, i64>,
    enum_tags: std::collections::HashSet<String>,
    struct_by_name: HashMap<String, StructId>,
    union_by_name: HashMap<String, StructId>,
    ptr_cache: HashMap<TypeId, TypeId>,
    array_cache: HashMap<(TypeId, u32), TypeId>,
    vector_cache: HashMap<(TypeId, u8), TypeId>,
    fn_ptr_cache: HashMap<HirFnSig, TypeId>,
    /// Signedness of plain `char` (C99 §6.2.5p15 leaves it to the ABI): `false` on x86-64 SysV,
    /// `true` on AArch64 AAPCS64 (matching `gcc`/`clang` on `aarch64-linux`).
    pub char_is_unsigned: bool,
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
            typedefs: HashMap::new(),
            enum_consts: HashMap::new(),
            enum_tags: std::collections::HashSet::new(),
            struct_by_name: HashMap::new(),
            union_by_name: HashMap::new(),
            ptr_cache: HashMap::new(),
            array_cache: HashMap::new(),
            vector_cache: HashMap::new(),
            fn_ptr_cache: HashMap::new(),
            char_is_unsigned: false,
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
        tbl
    }

    pub fn dim3_struct_and_type(&self) -> Option<(StructId, TypeId)> {
        let sid = *self.struct_by_name.get("dim3")?;
        let tid = self
            .types
            .iter()
            .position(|t| *t == HirType::Struct(sid))
            .map(|i| TypeId(i as u32))?;
        Some((sid, tid))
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

    pub fn register_enum_const(&mut self, name: String, val: i64) {
        self.enum_consts.insert(name, val);
    }

    /// Register a `struct` and compute its exact ABI layout via Pass 4 `AffineAlign` exclusive scan!
    pub fn register_struct<B: ComputeBackend>(
        &mut self,
        name: String,
        fields: Vec<(String, TypeId)>,
        backend: &B,
    ) -> TypeId {
        if let Some(&sid) = self.struct_by_name.get(&name) {
            for (idx, t) in self.types.iter().enumerate() {
                if *t == HirType::Struct(sid) {
                    return TypeId(idx as u32);
                }
            }
        }
        let field_align_sizes: Vec<(u32, u32)> = fields
            .iter()
            .map(|&(_, tid)| (self.align_of(tid), self.size_of(tid)))
            .collect();
        let layout = layout_struct(&field_align_sizes, backend);
        let sid = StructId(self.structs.len() as u32);
        self.structs.push(HirStructDef {
            name: name.clone(),
            fields,
            layout,
            is_union: false,
        });
        self.struct_by_name.insert(name, sid);
        let tid = TypeId(self.types.len() as u32);
        self.types.push(HirType::Struct(sid));
        tid
    }

    /// Register a `union` where all fields reside at byte offset `0` and
    /// `total_size = align_up(max_field_size, max_field_align)`.
    pub fn register_union(&mut self, name: String, fields: Vec<(String, TypeId)>) -> TypeId {
        if let Some(&sid) = self.union_by_name.get(&name) {
            for (idx, t) in self.types.iter().enumerate() {
                if *t == HirType::Struct(sid) {
                    return TypeId(idx as u32);
                }
            }
        }
        let max_align = fields
            .iter()
            .map(|&(_, tid)| self.align_of(tid))
            .max()
            .unwrap_or(1)
            .max(1);
        let max_size = fields
            .iter()
            .map(|&(_, tid)| self.size_of(tid))
            .max()
            .unwrap_or(0);
        let total_size = align_up(max_size, max_align);
        let layout = StructLayout {
            field_offsets: vec![0; fields.len()],
            raw_size: max_size,
            total_size,
            align: max_align,
        };
        let sid = StructId(self.structs.len() as u32);
        self.structs.push(HirStructDef {
            name: name.clone(),
            fields,
            layout,
            is_union: true,
        });
        self.union_by_name.insert(name, sid);
        let tid = TypeId(self.types.len() as u32);
        self.types.push(HirType::Struct(sid));
        tid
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
            (*ty == HirType::F32 && off % 4 == 0) || (*ty == HirType::F64 && off % 8 == 0)
        };
        let mut saw_eb0 = false;
        let mut eb0_all_fp = true;
        let mut saw_eb1 = false;
        let mut eb1_all_fp = true;
        for &(off, ref ty) in &leaves {
            if off < 8 {
                saw_eb0 = true;
                if !is_aligned_fp(off, ty) {
                    eb0_all_fp = false;
                }
            } else {
                saw_eb1 = true;
                if !is_aligned_fp(off, ty) {
                    eb1_all_fp = false;
                }
            }
        }
        let sysv_eb0_sse = saw_eb0 && eb0_all_fp;
        let sysv_eb1_sse = size > 8 && saw_eb1 && eb1_all_fp;

        Some(SmallStructRetDesc {
            byte_size: size as u8,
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
        if sdef.fields.is_empty() || sdef.fields.iter().any(|(nm, _)| nm == "__empty_pad") {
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
            HirType::Vector { elem, lanes } => (self.size_of(*elem) * (*lanes as u32)).max(16),
        }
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
            .map(|s| s.name.clone())
            .chain(self.typedefs.keys().cloned())
            .chain(self.enum_tags.iter().cloned())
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
        type_subst: &HashMap<String, TypeId>,
    ) -> Result<TypeId, String> {
        match spec {
            ParsedTypeSpec::Named(n) => {
                if let Some(&tid) = type_subst.get(n) {
                    return Ok(tid);
                }
                if let Some(&tid) = self.typedefs.get(n) {
                    return Ok(tid);
                }
                if n == "char" {
                    return Ok(self.plain_char());
                }
                if let Some(tid) = resolve_builtin_c99_type(n) {
                    return Ok(tid);
                }
                if n.starts_with("enum ") {
                    return Ok(Self::I32);
                }
                if let Some(uname) = n.strip_prefix("union ") {
                    if let Some(&sid) = self.union_by_name.get(uname) {
                        for (idx, t) in self.types.iter().enumerate() {
                            if *t == HirType::Struct(sid) {
                                return Ok(TypeId(idx as u32));
                            }
                        }
                    }
                    return Err(format!("unknown union `{uname}`"));
                }
                let clean = n.strip_prefix("struct ").unwrap_or(n);
                if let Some(&sid) = self
                    .struct_by_name
                    .get(clean)
                    .or_else(|| self.union_by_name.get(clean))
                {
                    for (idx, t) in self.types.iter().enumerate() {
                        if *t == HirType::Struct(sid) {
                            return Ok(TypeId(idx as u32));
                        }
                    }
                }
                if self.enum_tags.contains(clean) {
                    return Ok(Self::I32);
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
                    param_tys.push(self.resolve_parsed_type(p, type_subst)?);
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

/// AAPCS64 register return placement of a `1..=16`-byte trivially-copyable struct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AapcsSmallRet {
    /// General `1..=16`-byte composite returned in `x0` (`1`) or `x0`+`x1` (`2`).
    Gprs(u8),
    /// Homogeneous Floating-Point Aggregate of `1..=4` `float`s returned in `s0..s[n-1]`.
    HfaF32(u8),
    /// Homogeneous Floating-Point Aggregate of `1..=2` `double`s returned in `d0..d[n-1]`.
    HfaF64(u8),
}

/// Target-neutral `1..=16`-byte register struct return descriptor (fits in a non-zero `u16`).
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
        debug_assert!((1..=16).contains(&self.byte_size));
        let aapcs_code: u16 = match self.aapcs {
            AapcsSmallRet::Gprs(_) => 0,
            AapcsSmallRet::HfaF32(n) => n as u16, // 1..=4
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
    /// 128-bit SIMD vector operation (`V128`: NEON / SSE2 / SSE4.1 / GNU vector extensions).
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlobalSectionKind {
    Data,
    Bss,
    Rodata,
    Extern,
}

#[derive(Clone, Debug)]
pub struct DataReloc {
    pub offset: u64,
    pub symbol: String,
    pub addend: i64,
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
    /// Emit `.eh_frame` unwind tables for host functions (C++ translation units: an exception
    /// thrown by a callee must be able to unwind through every frame).
    pub unwind_tables: bool,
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
    ret_tok_range: (usize, usize),
    params_paren_tok: usize,
    body_brace_tok: Option<usize>, // None for `extern` prototype
}

struct ParsedTu<'a> {
    src: &'a str,
    tokens: TokTable,
    dyck: DyckTree,
}

/// Parse a batch of C/CUDA translation units `(filename, source)` in parallel through Passes 1–4
/// and perform **Cross-Module Radix-Deduplicated Template Monomorphization**.
pub fn lower_sources_to_hir<B: ComputeBackend>(
    sources: &[(&str, &str)],
    backend: &B,
) -> Result<HirModule, String> {
    lower_sources_to_hir_with_options(sources, backend, &FrontendOptions::default())
}

/// Target-ABI-dependent C language options that must be fixed before type resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrontendOptions {
    /// Plain `char` is unsigned (AArch64 AAPCS64); `false` gives the x86-64 SysV signed `char`.
    pub char_is_unsigned: bool,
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
                let tokens = match prelexed {
                    Some(pre) => pre[tu_idx].clone(),
                    None => lex_source(src, &seq),
                };
                let dyck = analyze_delimiters(&tokens, &seq)
                    .map_err(|e| format!("{fname}: delimiter error: {e:?}"))?;
                Ok(ParsedTu { src, tokens, dyck })
            } else {
                let tokens = match prelexed {
                    Some(pre) => pre[tu_idx].clone(),
                    None => lex_source(src, backend),
                };
                let dyck = analyze_delimiters(&tokens, backend)
                    .map_err(|e| format!("{fname}: delimiter error: {e:?}"))?;
                Ok(ParsedTu { src, tokens, dyck })
            }
        })
        .into_iter()
        .collect::<Result<Vec<_>, String>>()?;

    let mut types = HirTypeTable::new();
    types.char_is_unsigned = options.char_is_unsigned;
    let mut templates: Vec<TemplateBlueprint> = Vec::new();
    let mut template_by_name: HashMap<String, u32> = HashMap::new();
    let mut raw_funcs: Vec<RawFuncSpan> = Vec::new();
    let mut globals: Vec<HirGlobalVar> = Vec::new();
    let mut anon_counter = 0u32;
    let mut constant_vars: Vec<HirConstantVar> = Vec::new();
    let mut constant_var_by_name: HashMap<String, u32> = HashMap::new();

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
            backend,
        )?;
    }

    // Deduplicate `extern` global declarations that also have a concrete definition in the batch.
    let defined_globals: std::collections::HashSet<String> = globals
        .iter()
        .filter(|g| g.section != GlobalSectionKind::Extern)
        .map(|g| g.name.clone())
        .collect();
    let mut seen_ext_globals = std::collections::HashSet::new();
    globals.retain(|g| {
        if g.section == GlobalSectionKind::Extern {
            !defined_globals.contains(&g.name) && seen_ext_globals.insert(g.name.clone())
        } else {
            true
        }
    });

    let mut global_tys: HashMap<String, TypeId> = HashMap::with_capacity(globals.len());
    for g in &globals {
        global_tys.insert(g.name.clone(), g.ty);
    }

    // Collect function signature map (both extern prototypes and concrete functions) for type checking.
    let mut func_sigs: HashMap<String, (TypeId, Vec<TypeId>, ExecSpace, bool)> = HashMap::new();
    let mut extern_funcs: Vec<HirExternFunc> = Vec::new();
    let mut seen_extern: HashMap<String, usize> = HashMap::new();

    let empty_subst = HashMap::new();
    for rf in &raw_funcs {
        let tu = &tus[rf.tu_idx];
        let known_structs = types.known_struct_names();
        let ret_spec = try_parse_type_slice(
            &tu.src,
            &tu.tokens,
            rf.ret_tok_range.0,
            rf.ret_tok_range.1,
            &known_structs,
        )
        .ok_or_else(|| format!("invalid return type on `{}`", rf.name))?;
        let ret_ty = types.resolve_parsed_type(&ret_spec, &empty_subst)?;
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

    // Remove extern prototypes that also have a concrete definition in another TU of the same batch.
    let defined_names: std::collections::HashSet<String> = raw_funcs
        .iter()
        .filter(|f| f.body_brace_tok.is_some())
        .map(|f| f.name.clone())
        .collect();
    extern_funcs.retain(|ef| !defined_names.contains(&ef.name));

    let concrete_spans: Vec<&RawFuncSpan> = raw_funcs
        .iter()
        .filter(|f| f.body_brace_tok.is_some())
        .collect();

    let known_template_names: Vec<String> = templates.iter().map(|t| t.name.clone()).collect();

    // Phase 2: Parallel multi-function Pass 3 (ANSV Expression Parser) + Pass 4 (Euler-Tour Scope Tree)!
    // Note: `func_sigs` and `known_template_names` are shared read-only across all threads (ZERO
    // O(F^2) HashMap cloning!); only newly resolved template signatures go into `extra_sigs`.
    struct PerFuncLowered {
        func: HirFunc,
        local_types: HirTypeTable,
        local_strings: Vec<String>,
        local_insts: Vec<InstantiationKey>,
        local_tmpl_calls: usize,
        local_has_cuda_launches: bool,
        local_auto_externs: Vec<HirExternFunc>,
        extra_sigs: HashMap<String, (TypeId, Vec<TypeId>, ExecSpace, bool)>,
    }

    let lowered_concrete: Vec<PerFuncLowered> = backend
        .parallel_compile_items(&concrete_spans, |_, rf| {
            let tu = &tus[rf.tu_idx];
            let mut local_types = types.clone();
            let mut extra_sigs = HashMap::new();
            let mut local_strings = Vec::new();
            let mut local_insts = Vec::new();
            let mut local_tmpl_calls = 0usize;
            let mut local_has_cuda_launches = false;
            let mut local_auto_externs = Vec::new();
            let seq = SequentialBackend;
            let func = if concrete_spans.len() > 1 {
                let mut ctx = LoweringCtx {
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
            );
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
    let mut completed_keys: HashMap<InstantiationKey, String> = HashMap::new();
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
                let mut subst = HashMap::with_capacity(bp.type_params.len());
                for (pname, &tid) in bp.type_params.iter().zip(key.type_args.iter()) {
                    subst.insert(pname.clone(), tid);
                }
                let tmpl_linkage = if bp.is_static {
                    SymLinkage::Local
                } else {
                    SymLinkage::Weak
                };
                let mut local_types = types.clone();
                let mut extra_sigs = HashMap::new();
                let mut local_strings = Vec::new();
                let mut local_insts = Vec::new();
                let mut local_tmpl_calls = 0usize;
                let mut local_has_cuda_launches = false;
                let mut local_auto_externs = Vec::new();
                let seq = SequentialBackend;
                let func = if to_instantiate.len() > 1 {
                    let mut ctx = LoweringCtx {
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
                );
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

    let monomorph_stats = MonomorphStats {
        total_call_sites: total_template_call_sites,
        unique_instantiations: instantiated_names.len(),
        instantiated_names,
    };

    Ok(HirModule {
        types,
        globals,
        extern_funcs,
        funcs,
        rodata_strings,
        constant_vars,
        has_cuda_launches,
        monomorph_stats,
        unwind_tables: false,
    })
}

/// Merge function-local types (`Array`, `FnPtr`, local `struct`/`union`) created during parallel
/// function lowering back into the module-level `HirTypeTable` with deterministic ID remapping.
fn merge_func_local_types(
    dst_types: &mut HirTypeTable,
    base_types_len: usize,
    base_structs_len: usize,
    base_fn_sigs_len: usize,
    local_types: &HirTypeTable,
    func: &mut HirFunc,
    local_insts: &mut [InstantiationKey],
    local_auto_externs: &mut [HirExternFunc],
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

    // Remap fields inside newly added local struct/union definitions.
    for s_idx in base_structs_len..local_types.structs.len() {
        let dst_sid = struct_remap[s_idx].0 as usize;
        for (_, fty) in &mut dst_types.structs[dst_sid].fields {
            if (fty.0 as usize) < type_remap.len() {
                *fty = type_remap[fty.0 as usize];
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
    template_by_name: &mut HashMap<String, u32>,
    raw_funcs: &mut Vec<RawFuncSpan>,
    globals: &mut Vec<HirGlobalVar>,
    anon_counter: &mut u32,
    constant_vars: &mut Vec<HirConstantVar>,
    constant_var_by_name: &mut HashMap<String, u32>,
    backend: &B,
) -> Result<(), String> {
    let n = tu.tokens.len();
    let mut i = 0usize;
    let empty_subst = HashMap::new();

    while i < n {
        let tk = tu.tokens.kinds[i];
        if tk == TokKind::Semi {
            i += 1;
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

        // 1a. `enum [Name] { ... } [var [= init]];`
        if tk == TokKind::KwEnum
            && ((i + 1 < n && tu.tokens.kinds[i + 1] == TokKind::LBrace)
                || (i + 2 < n
                    && tu.tokens.kinds[i + 1] == TokKind::Ident
                    && tu.tokens.kinds[i + 2] == TokKind::LBrace))
        {
            let (_ety, after_brace) =
                parse_enum_def(tu.src, &tu.tokens, &tu.dyck, i, types)?;
            i = after_brace;
            if i < n && tu.tokens.kinds[i] == TokKind::Semi {
                i += 1;
                continue;
            }
            // Inline global variable of enum type: `enum { A = 1 } g_mode = A;`
            let mut semi = i;
            while semi < n && !(tu.tokens.kinds[semi] == TokKind::Semi && tu.dyck.depth[semi] == 0)
            {
                semi += 1;
            }
            if semi < n {
                let mut eq_pos = None;
                for k in i..semi {
                    if tu.dyck.depth[k] == 0 && tu.tokens.kinds[k] == TokKind::Assign {
                        eq_pos = Some(k);
                        break;
                    }
                }
                let lhs_end = eq_pos.unwrap_or(semi);
                let (gname, gty) = parse_sub_declarator_with_base(
                    tu.src,
                    &tu.tokens,
                    &tu.dyck,
                    i,
                    lhs_end,
                    HirTypeTable::I32,
                    types,
                )?;
                let mut init_bytes = vec![0u8; types.size_of(gty).max(1) as usize];
                if let Some(eq) = eq_pos {
                    let v = eval_const_int_tokens(tu.src, &tu.tokens, &tu.dyck, eq + 1, semi, types)?;
                    if init_bytes.len() == 4 {
                        init_bytes.copy_from_slice(&(v as i32).to_le_bytes());
                    }
                }
                let all_z = init_bytes.iter().all(|&b| b == 0);
                globals.push(HirGlobalVar {
                    name: gname,
                    ty: gty,
                    linkage: SymLinkage::Global,
                    section: if all_z {
                        GlobalSectionKind::Bss
                    } else {
                        GlobalSectionKind::Data
                    },
                    size: types.size_of(gty).max(1),
                    align: types.align_of(gty).max(1),
                    init_bytes,
                    relocs: Vec::new(),
                });
                i = semi + 1;
                continue;
            }
        }

        // 1b. `struct Name { ... };` or `union Name { ... };`
        if matches!(tk, TokKind::KwStruct | TokKind::KwUnion)
            && i + 2 < n
            && tu.tokens.kinds[i + 1] == TokKind::Ident
            && tu.tokens.kinds[i + 2] == TokKind::LBrace
        {
            let is_union = tk == TokKind::KwUnion;
            let sname = tu.tokens.text(&tu.src, i + 1).to_string();
            let open_brace = i + 2;
            let close_brace = tu.dyck.match_idx[open_brace] as usize;
            let fields =
                parse_aggregate_fields(tu.src, &tu.tokens, &tu.dyck, open_brace, types, &empty_subst)?;
            let agg_tid = if is_union {
                types.register_union(sname, fields)
            } else {
                types.register_struct(sname, fields, backend)
            };
            i = close_brace + 1;
            if i < n && tu.tokens.kinds[i] == TokKind::Semi {
                i += 1;
                continue;
            }
            // Optional trailing global variable declaration `struct S { ... } g_s;`
            let mut semi = i;
            while semi < n && !(tu.tokens.kinds[semi] == TokKind::Semi && tu.dyck.depth[semi] == 0)
            {
                semi += 1;
            }
            if semi < n && semi > i {
                let (gname, gty) = parse_sub_declarator_with_base(
                    tu.src, &tu.tokens, &tu.dyck, i, semi, agg_tid, types,
                )?;
                let sz = types.size_of(gty).max(1);
                let al = types.align_of(gty).max(1);
                globals.push(HirGlobalVar {
                    name: gname,
                    ty: gty,
                    linkage: SymLinkage::Global,
                    section: GlobalSectionKind::Bss,
                    size: sz,
                    align: al,
                    init_bytes: vec![0u8; sz as usize],
                    relocs: Vec::new(),
                });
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

            let (exec_space, is_static, _has_extern, _is_constant, after_quals) =
                parse_qualifiers(tu.src, &tu.tokens, i);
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
        let (exec_space, is_static, has_extern, is_constant, after_quals) =
            parse_qualifiers(tu.src, &tu.tokens, i);
        let linkage = if is_static {
            SymLinkage::Local
        } else {
            SymLinkage::Global
        };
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

        // Also support `static struct/union { ... } g_var [= ...];` at top level!
        if matches!(tu.tokens.kinds[i], TokKind::KwStruct | TokKind::KwUnion)
            && ((i + 1 < n && tu.tokens.kinds[i + 1] == TokKind::LBrace)
                || (i + 2 < n
                    && tu.tokens.kinds[i + 1] == TokKind::Ident
                    && tu.tokens.kinds[i + 2] == TokKind::LBrace))
        {
            let is_union = tu.tokens.kinds[i] == TokKind::KwUnion;
            let (tag_name, open_brace) = if tu.tokens.kinds[i + 1] == TokKind::Ident {
                (tu.tokens.text(tu.src, i + 1).to_string(), i + 2)
            } else {
                let id = *anon_counter;
                *anon_counter += 1;
                (format!("__anon_top_{id}"), i + 1)
            };
            let close_brace = tu.dyck.match_idx[open_brace] as usize;
            let fields =
                parse_aggregate_fields(tu.src, &tu.tokens, &tu.dyck, open_brace, types, &empty_subst)?;
            let agg_tid = if is_union {
                types.register_union(tag_name, fields)
            } else {
                types.register_struct(tag_name, fields, backend)
            };
            let mut semi = close_brace + 1;
            while semi < n && !(tu.tokens.kinds[semi] == TokKind::Semi && tu.dyck.depth[semi] == 0)
            {
                semi += 1;
            }
            if semi > close_brace + 1 && semi < n {
                let (gname, gty) = parse_sub_declarator_with_base(
                    tu.src,
                    &tu.tokens,
                    &tu.dyck,
                    close_brace + 1,
                    semi,
                    agg_tid,
                    types,
                )?;
                let sz = types.size_of(gty).max(1);
                let al = types.align_of(gty).max(1);
                globals.push(HirGlobalVar {
                    name: gname,
                    ty: gty,
                    linkage,
                    section: GlobalSectionKind::Bss,
                    size: sz,
                    align: al,
                    init_bytes: vec![0u8; sz as usize],
                    relocs: Vec::new(),
                });
            }
            i = (semi + 1).min(n);
            continue;
        }

        // Scan forward at top-level depth (`depth == 0`) to distinguish a function from a global variable!
        let mut first_top_lparen = None;
        let mut has_top_assign = false;
        let mut top_end = i;
        while top_end < n {
            if tu.dyck.depth[top_end] == 0 {
                // Skip GNU `__attribute__((...))` so its `(` is never mistaken for a function parameter list!
                if let Some(after_attr) =
                    crate::simd::is_gnu_attribute_at(tu.src, &tu.tokens, &tu.dyck, top_end)
                {
                    top_end = after_attr;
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

        if is_global_var {
            if tu.tokens.kinds[top_end] != TokKind::Semi {
                return Err("expected `;` after global variable declaration".to_string());
            }
            parse_top_level_global(
                tu.src,
                &tu.tokens,
                &tu.dyck,
                i,
                top_end,
                has_extern,
                linkage,
                types,
                globals,
            )?;
            i = top_end + 1;
            continue;
        }

        let lparen = first_top_lparen.unwrap();
        let name_tok = lparen - 1;
        let name = tu.tokens.text(&tu.src, name_tok).to_string();
        let ret_range = (i, name_tok);
        let rparen = tu.dyck.match_idx[lparen] as usize;
        let mut after_params = rparen + 1;
        while let Some(after_attr) =
            crate::simd::is_gnu_attribute_at(tu.src, &tu.tokens, &tu.dyck, after_params)
        {
            after_params = after_attr;
        }
        if after_params < n && tu.tokens.kinds[after_params] == TokKind::LBrace {
            let lbrace = after_params;
            let rbrace = tu.dyck.match_idx[lbrace] as usize;
            raw_funcs.push(RawFuncSpan {
                tu_idx,
                name,
                exec_space,
                linkage,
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
/// `(exec_space, is_static, has_extern, is_constant, next_token)`.
fn parse_qualifiers(src: &str, tokens: &TokTable, mut i: usize) -> (ExecSpace, bool, bool, bool, usize) {
    let n = tokens.len();
    let mut has_host = false;
    let mut has_device = false;
    let mut has_global = false;
    let mut is_static = false;
    let mut has_extern = false;
    let mut is_constant = false;
    while i < n {
        match tokens.kinds[i] {
            TokKind::Ident if tokens.text(src, i) == "__extension__" => {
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
    let space = if has_global {
        ExecSpace::GlobalKernel
    } else if has_host && has_device {
        ExecSpace::HostDevice
    } else if has_device {
        ExecSpace::Device
    } else {
        ExecSpace::Host
    };
    (space, is_static, has_extern, is_constant, i)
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
    types: &mut HirTypeTable,
) -> Result<HirConstantVar, String> {
    let base_d = dyck.depth[start];
    let mut eq_pos = None;
    for k in start..semi {
        if dyck.depth[k] == base_d && tokens.kinds[k] == TokKind::Assign {
            eq_pos = Some(k);
            break;
        }
    }
    let decl_end = eq_pos.unwrap_or(semi);
    let known = types.known_struct_names();
    let empty_subst = HashMap::new();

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
    let align = types.align_of(elem_ty).max(4);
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

fn parse_param_list(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    lparen: usize,
    types: &mut HirTypeTable,
    type_subst: &HashMap<String, TypeId>,
) -> Result<(Vec<(String, TypeId)>, bool), String> {
    let rparen = dyck.match_idx[lparen] as usize;
    if lparen + 1 == rparen
        || (lparen + 2 == rparen && tokens.kinds[lparen + 1] == TokKind::KwVoid)
    {
        return Ok((Vec::new(), false));
    }

    let mut known_types = types.known_struct_names();
    for k in type_subst.keys() {
        known_types.push(k.clone());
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
            } else if let Some(decl) =
                parse_c99_declarator(src, tokens, dyck, seg_start, i, types, type_subst)?
            {
                // C99 6.7.5.3p7: array parameter `T arr[N]` or `T arr[]` decays to `T*`!
                let final_ty = if let Some(elem) = decl.unsized_array_elem {
                    types.intern_ptr(elem)
                } else if let HirType::Array { elem, .. } = *types.get(decl.ty) {
                    types.intern_ptr(elem)
                } else {
                    decl.ty
                };
                params.push((decl.name, final_ty));
            } else if let Some(pspec) =
                try_parse_type_slice(src, tokens, seg_start, i, &known_types)
            {
                // Unnamed parameter in extern prototype e.g. `extern int foo(int, double);`
                let pty = types.resolve_parsed_type(&pspec, type_subst)?;
                let final_ty = if let HirType::Array { elem, .. } = *types.get(pty) {
                    types.intern_ptr(elem)
                } else {
                    pty
                };
                params.push((format!("__param_{}", params.len()), final_ty));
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
    types: &'a mut HirTypeTable,
    tus: &'a [ParsedTu<'a>],
    templates: &'a [TemplateBlueprint],
    template_by_name: &'a HashMap<String, u32>,
    known_template_names: &'a [String],
    global_tys: &'a HashMap<String, TypeId>,
    constant_vars: &'a [HirConstantVar],
    constant_var_by_name: &'a HashMap<String, u32>,
    base_func_sigs: &'a HashMap<String, (TypeId, Vec<TypeId>, ExecSpace, bool)>,
    extra_func_sigs: &'a mut HashMap<String, (TypeId, Vec<TypeId>, ExecSpace, bool)>,
    rodata_strings: &'a mut Vec<String>,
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

struct FuncBuilder<'a, 'b, B: ComputeBackend> {
    src: &'a str,
    tokens: &'a TokTable,
    dyck: &'a DyckTree,
    type_subst: &'a HashMap<String, TypeId>,
    known_types: Vec<String>,
    ctx: &'a mut LoweringCtx<'b, B>,
    exec_space: ExecSpace,
    ret_ty: TypeId,
    symbols: Vec<HirSymbol>,
    ops: Vec<HirOp>,
    call_args: Vec<HirOpId>,
    stmts: Vec<HirStmt>,
    block_items: Vec<HirStmtId>,
    /// Function-scope `goto` labels: name -> (label id, defined by a `name:` statement yet?).
    labels: HashMap<String, (u32, bool)>,
    inline_asms: Vec<HirInlineAsm>,
    pending_pre_stmts: Vec<HirStmtId>,
    /// Flat scope + AST node parent forest fed into Pass 4 Tarjan-Vishkin Euler-tour scan!
    ast_parents: Vec<u32>,
    ast_is_scope: Vec<bool>,
    scope_decls: Vec<HashMap<String, HirSymId>>,
    local_anon_counter: u32,
}

impl<'a, 'b, B: ComputeBackend> FuncBuilder<'a, 'b, B> {

    fn push_scope(&mut self, parent_scope: Option<HirScopeId>) -> HirScopeId {
        let id = HirScopeId(self.ast_parents.len() as u32);
        self.ast_parents
            .push(parent_scope.map(|s| s.0).unwrap_or(NO_NODE));
        self.ast_is_scope.push(true);
        self.scope_decls.push(HashMap::new());
        id
    }

    fn push_ast_leaf(&mut self, enclosing_scope: HirScopeId) -> u32 {
        let id = self.ast_parents.len() as u32;
        self.ast_parents.push(enclosing_scope.0);
        self.ast_is_scope.push(false);
        self.scope_decls.push(HashMap::new());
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
            self.scope_decls[scope.0 as usize].insert(name, sym);
        }
        sym
    }

    /// Resolve identifier by walking parent pointers of the lexical scope forest.
    fn lookup_sym(&self, name: &str, mut scope: HirScopeId) -> Option<HirSymId> {
        loop {
            if let Some(&sym) = self.scope_decls[scope.0 as usize].get(name) {
                return Some(sym);
            }
            let p = self.ast_parents[scope.0 as usize];
            if p == NO_NODE {
                return None;
            }
            scope = HirScopeId(p);
        }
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

        // Function-local `enum [Tag] { ... } [var [= expr]];`
        if tk == TokKind::KwEnum
            && ((cursor + 1 < limit && self.tokens.kinds[cursor + 1] == TokKind::LBrace)
                || (cursor + 2 < limit
                    && self.tokens.kinds[cursor + 1] == TokKind::Ident
                    && self.tokens.kinds[cursor + 2] == TokKind::LBrace))
        {
            let (ety, after_brace) = parse_enum_def(
                self.src,
                self.tokens,
                self.dyck,
                cursor,
                self.ctx.types,
            )?;
            self.refresh_known_types();
            let semi = self.find_semi(after_brace, limit)?;
            if after_brace == semi {
                return Ok((Vec::new(), semi + 1));
            }
            let stmts = self.parse_inline_agg_var_decls(ety, after_brace, semi, scope)?;
            return Ok((stmts, semi + 1));
        }

        // Function-local `struct/union [Tag] { ... } [var [= init]];` (supports anonymous `union { double d; unsigned long u; } u;`)
        if matches!(tk, TokKind::KwStruct | TokKind::KwUnion)
            && ((cursor + 1 < limit && self.tokens.kinds[cursor + 1] == TokKind::LBrace)
                || (cursor + 2 < limit
                    && self.tokens.kinds[cursor + 1] == TokKind::Ident
                    && self.tokens.kinds[cursor + 2] == TokKind::LBrace))
        {
            let is_union = tk == TokKind::KwUnion;
            let (tag_name, open_brace) = if self.tokens.kinds[cursor + 1] == TokKind::Ident {
                (self.tokens.text(self.src, cursor + 1).to_string(), cursor + 2)
            } else {
                let id = self.local_anon_counter;
                self.local_anon_counter += 1;
                (format!("__local_anon_{id}"), cursor + 1)
            };
            let close_brace = self.dyck.match_idx[open_brace] as usize;
            let fields = parse_aggregate_fields(
                self.src,
                self.tokens,
                self.dyck,
                open_brace,
                self.ctx.types,
                self.type_subst,
            )?;
            let agg_tid = if is_union {
                self.ctx.types.register_union(tag_name, fields)
            } else {
                self.ctx
                    .types
                    .register_struct(tag_name, fields, self.ctx.backend)
            };
            self.refresh_known_types();
            let semi = self.find_semi(close_brace + 1, limit)?;
            if close_brace + 1 == semi {
                return Ok((Vec::new(), semi + 1));
            }
            let stmts = self.parse_inline_agg_var_decls(agg_tid, close_brace + 1, semi, scope)?;
            return Ok((stmts, semi + 1));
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
            for (constr, (os, oe)) in parsed_asm.outputs {
                let otree = parse_expr_ansv(
                    self.src,
                    self.tokens,
                    self.dyck,
                    os,
                    oe,
                    &self.known_types,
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
            ids.push(self.push_stmt(HirStmt::Return(val), scope));
            return Ok((ids, semi + 1));
        }

        // `if (cond) then_stmt [else else_stmt]`
        if tk == TokKind::KwIf {
            let lparen = cursor + 1;
            let rparen = self.dyck.match_idx[lparen] as usize;
            let cond = self.lower_expr_span(lparen + 1, rparen, scope)?;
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

            let semi1 = self.find_semi(lparen + 1, rparen)?;
            let semi2 = self.find_semi(semi1 + 1, rparen)?;

            let mut out_stmts = Vec::new();
            if lparen + 1 < semi1 {
                let (init_ids, _) = self.parse_simple_decl_or_expr(lparen + 1, semi1, for_scope)?;
                out_stmts.extend(init_ids);
            }
            let cond = if semi1 + 1 < semi2 {
                self.lower_expr_span(semi1 + 1, semi2, for_scope)?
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
            return Ok((out_stmts, after_body));
        }

        // `switch (expr) { case K: ... default: ... }`
        if tk == TokKind::KwSwitch {
            let lparen = cursor + 1;
            if lparen >= limit || self.tokens.kinds[lparen] != TokKind::LParen {
                return Err("expected `(` after `switch`".to_string());
            }
            let rparen = self.dyck.match_idx[lparen] as usize;
            let cond = self.lower_expr_span(lparen + 1, rparen, scope)?;
            let lbrace = rparen + 1;
            if lbrace >= limit || self.tokens.kinds[lbrace] != TokKind::LBrace {
                return Err("expected `{` after `switch (...)`".to_string());
            }
            let rbrace = self.dyck.match_idx[lbrace] as usize;
            let sw_scope = self.push_scope(Some(scope));
            let sw_depth = self.dyck.depth[lbrace] + 1;

            let mut body_ids: Vec<HirStmtId> = Vec::new();
            let mut cases: Vec<(i64, u32)> = Vec::new();
            let mut default_offset: Option<u32> = None;

            let mut c = lbrace + 1;
            while c < rbrace {
                match self.tokens.kinds[c] {
                    TokKind::Semi => {
                        c += 1;
                    }
                    TokKind::KwCase => {
                        let mut colon = c + 1;
                        while colon < rbrace
                            && !(self.tokens.kinds[colon] == TokKind::Colon
                                && self.dyck.depth[colon] == sw_depth)
                        {
                            // Skip ternary `? ... :` inside a parenthesized case constant expression
                            if self.tokens.kinds[colon] == TokKind::Question
                                && self.dyck.depth[colon] == sw_depth
                            {
                                let mut qd = 1i32;
                                colon += 1;
                                while colon < rbrace && qd > 0 {
                                    if self.dyck.depth[colon] == sw_depth {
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
                        if colon >= rbrace {
                            return Err("expected `:` after `case` value".to_string());
                        }
                        let case_val = eval_const_int_tokens(
                            self.src,
                            self.tokens,
                            self.dyck,
                            c + 1,
                            colon,
                            self.ctx.types,
                        )?;
                        cases.push((case_val, body_ids.len() as u32));
                        c = colon + 1;
                    }
                    TokKind::KwDefault => {
                        if c + 1 >= rbrace || self.tokens.kinds[c + 1] != TokKind::Colon {
                            return Err("expected `:` after `default`".to_string());
                        }
                        default_offset = Some(body_ids.len() as u32);
                        c += 2;
                    }
                    _ => {
                        let (sub_ids, next_c) = self.parse_stmt(c, rbrace, sw_scope)?;
                        body_ids.extend(sub_ids);
                        c = next_c;
                    }
                }
            }
            let body_slice = self.pack_slice(&body_ids);
            let sid = self.push_stmt(
                HirStmt::Switch {
                    cond,
                    body_slice,
                    cases,
                    default_offset,
                },
                scope,
            );
            return Ok((vec![sid], rbrace + 1));
        }

        // Variable declaration or expression/assignment statement ending in `;`
        let semi = self.find_semi(cursor, limit)?;
        let (ids, _) = self.parse_simple_decl_or_expr(cursor, semi, scope)?;
        Ok((ids, semi + 1))
    }

    fn parse_inline_agg_var_decls(
        &mut self,
        base_ty: TypeId,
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
                    let mut eq_pos = None;
                    for k in seg_s..i {
                        if self.dyck.depth[k] == base_d && self.tokens.kinds[k] == TokKind::Assign {
                            eq_pos = Some(k);
                            break;
                        }
                    }
                    let lhs_e = eq_pos.unwrap_or(i);
                    let (vname, vty) = parse_sub_declarator_with_base(
                        self.src,
                        self.tokens,
                        self.dyck,
                        seg_s,
                        lhs_e,
                        base_ty,
                        self.ctx.types,
                    )?;
                    let init_range = eq_pos.map(|eq| (eq + 1, i));
                    let sids = self.emit_local_var_decl_with_init(vname, vty, None, init_range, scope)?;
                    out.extend(sids);
                }
                seg_s = i + 1;
            }
            i += 1;
        }
        Ok(out)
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
        let tree = parse_expr_ansv(
            self.src,
            self.tokens,
            self.dyck,
            start,
            end,
            &self.known_types,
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
        // Strip leading `extern`, `static`, `volatile`, `__shared__` qualifiers on local declarations.
        let mut cur_start = start;
        let mut has_extern = false;
        let mut has_shared = false;
        while cur_start < end {
            match self.tokens.kinds[cur_start] {
                TokKind::KwExtern => has_extern = true,
                TokKind::KwShared => has_shared = true,
                TokKind::KwStatic | TokKind::KwVolatile => {}
                _ => break,
            }
            cur_start += 1;
        }
        if end <= cur_start + 1 {
            return Ok(None);
        }
        if has_shared {
            return self
                .parse_shared_var_decl(cur_start, end, has_extern, scope)
                .map(Some);
        }
        let base_d = self.dyck.depth[cur_start];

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
        if first_eq.is_none()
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

        let Some(first_decl) = parse_c99_declarator(
            self.src,
            self.tokens,
            self.dyck,
            cur_start,
            first_lhs_end,
            self.ctx.types,
            self.type_subst,
        )?
        else {
            return Ok(None);
        };

        let mut out_stmts = self.emit_local_var_decl_with_init(
            first_decl.name,
            first_decl.ty,
            first_decl.unsized_array_elem,
            first_eq.map(|eq| (eq + 1, first_seg_end)),
            scope,
        )?;

        if !commas.is_empty() {
            // Extract shared base type before first declarator's pointer stars / identifier.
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
                let (vname, vty) = parse_sub_declarator_with_base(
                    self.src,
                    self.tokens,
                    self.dyck,
                    seg_s,
                    lhs_e,
                    base_ty,
                    self.ctx.types,
                )?;
                let sub = self.emit_local_var_decl_with_init(
                    vname,
                    vty,
                    None,
                    eq_pos.map(|eq| (eq + 1, seg_e)),
                    scope,
                )?;
                out_stmts.extend(sub);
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

    fn emit_local_var_decl_with_init(
        &mut self,
        var_name: String,
        mut var_ty: TypeId,
        unsized_elem: Option<TypeId>,
        init_range: Option<(usize, usize)>,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        if let Some(elem_ty) = unsized_elem {
            let Some((is, ie)) = init_range else {
                return Err(format!("unsized local array `{var_name}` requires an initializer"));
            };
            if is < ie && self.tokens.kinds[is] == TokKind::LBrace {
                let items = split_brace_init_items(self.tokens, self.dyck, is);
                var_ty = self.ctx.types.intern_array(elem_ty, items.len().max(1) as u32);
            } else if is < ie && self.tokens.kinds[is] == TokKind::StringLit {
                let s = decode_string_literal(self.tokens.text(self.src, is));
                var_ty = self
                    .ctx
                    .types
                    .intern_array(elem_ty, (s.chars().count() + 1) as u32);
            } else {
                return Err(format!("invalid initializer for unsized array `{var_name}`"));
            }
        }

        // Array initializer (`int arr[8] = {1, 2, 3};` or `char buf[8] = "hi";`)
        if let HirType::Array { elem, len } = *self.ctx.types.get(var_ty) {
            let sym = self.declare_sym(var_name, var_ty, scope, false);
            self.symbols[sym.0 as usize].address_taken = true;
            let mut stmts = vec![self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope)];
            if let Some((is, ie)) = init_range {
                let elem_sz = self.ctx.types.size_of(elem);
                let total_bytes = elem_sz * len;
                if self.tokens.kinds[is] == TokKind::StringLit
                    && matches!(self.ctx.types.get(elem), HirType::I8 | HirType::U8)
                {
                    let s = decode_string_literal(self.tokens.text(self.src, is));
                    let bytes = string_literal_bytes(&s);
                    let bytes = bytes.as_slice();
                    let ptr_ty = self.ctx.types.intern_ptr(elem);
                    let written = bytes.len().min(len as usize);
                    for (idx, &b) in bytes.iter().take(written).enumerate() {
                        let arr_var = self.push_op(HirOpKind::Var(sym), var_ty);
                        let base_ptr = self.push_op(
                            HirOpKind::Cast {
                                arg: arr_var,
                                target_ty: ptr_ty,
                            },
                            ptr_ty,
                        );
                        let idx_op = self.push_op(HirOpKind::ConstInt(idx as i64), HirTypeTable::I64);
                        let val_op = self.push_op(HirOpKind::ConstInt(b as i64), elem);
                        stmts.push(self.push_stmt(
                            HirStmt::Assign {
                                target: HirLValue::Index {
                                    base: base_ptr,
                                    index: idx_op,
                                },
                                value: val_op,
                            },
                            scope,
                        ));
                    }
                    let rem_off = (written as u32) * elem_sz;
                    if rem_off < total_bytes {
                        stmts.push(self.push_stmt(
                            HirStmt::ZeroBytes {
                                sym,
                                offset: rem_off,
                                len: total_bytes - rem_off,
                            },
                            scope,
                        ));
                    }
                } else if self.tokens.kinds[is] == TokKind::LBrace {
                    let items = split_brace_init_items(self.tokens, self.dyck, is);
                    let ptr_ty = self.ctx.types.intern_ptr(elem);
                    let init_count = items.len().min(len as usize);
                    for (idx, &(es, ee)) in items.iter().take(init_count).enumerate() {
                        let raw_val = self.lower_expr_span(es, ee, scope)?;
                        let coerced = self.coerce_op(raw_val, elem);
                        let arr_var = self.push_op(HirOpKind::Var(sym), var_ty);
                        let base_ptr = self.push_op(
                            HirOpKind::Cast {
                                arg: arr_var,
                                target_ty: ptr_ty,
                            },
                            ptr_ty,
                        );
                        let idx_op = self.push_op(HirOpKind::ConstInt(idx as i64), HirTypeTable::I64);
                        stmts.push(self.push_stmt(
                            HirStmt::Assign {
                                target: HirLValue::Index {
                                    base: base_ptr,
                                    index: idx_op,
                                },
                                value: coerced,
                            },
                            scope,
                        ));
                    }
                    let rem_off = (init_count as u32) * elem_sz;
                    if rem_off < total_bytes {
                        stmts.push(self.push_stmt(
                            HirStmt::ZeroBytes {
                                sym,
                                offset: rem_off,
                                len: total_bytes - rem_off,
                            },
                            scope,
                        ));
                    }
                } else {
                    let _ = ie;
                    return Err("local array initializer must be `{...}` or string literal".to_string());
                }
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

        // Brace-enclosed struct/union initializer (`struct Pair p = {a, b};` or `union Bits u = {3.14};`)
        if let HirType::Struct(sid) = *self.ctx.types.get(var_ty) {
            if let Some((is, _ie)) = init_range {
                if self.tokens.kinds[is] == TokKind::LBrace {
                    let sym = self.declare_sym(var_name, var_ty, scope, false);
                    self.symbols[sym.0 as usize].address_taken = true;
                    let sdef = self.ctx.types.structs[sid.0 as usize].clone();
                    let mut stmts = vec![
                        self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope),
                        self.push_stmt(
                            HirStmt::ZeroBytes {
                                sym,
                                offset: 0,
                                len: sdef.layout.total_size,
                            },
                            scope,
                        ),
                    ];
                    let items = split_brace_init_items(self.tokens, self.dyck, is);
                    let max_items = if sdef.is_union { 1 } else { sdef.fields.len() };
                    let pty = self.ctx.types.intern_ptr(var_ty);
                    for (fidx, &(es, ee)) in items.iter().take(max_items).enumerate() {
                        let fty = sdef.fields[fidx].1;
                        let raw_val = self.lower_expr_span(es, ee, scope)?;
                        let coerced = self.coerce_op(raw_val, fty);
                        let var_op = self.push_op(HirOpKind::Var(sym), var_ty);
                        let addr_op = self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::AddrOf,
                                arg: var_op,
                            },
                            pty,
                        );
                        stmts.push(self.push_stmt(
                            HirStmt::Assign {
                                target: HirLValue::Field {
                                    base: addr_op,
                                    struct_id: sid,
                                    field_idx: fidx as u16,
                                    is_arrow: true,
                                },
                                value: coerced,
                            },
                            scope,
                        ));
                    }
                    return Ok(stmts);
                }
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
        let tree = parse_expr_ansv(
            self.src,
            self.tokens,
            self.dyck,
            start,
            end,
            &self.known_types,
            self.ctx.known_template_names,
            self.ctx.backend,
        )?;
        let raw = self.lower_cartesian_node_raw(&tree, tree.root, scope)?;
        Ok(self.decay_op(raw))
    }

    fn lower_lvalue(
        &mut self,
        tree: &ExprCartesianTree,
        node: u32,
        scope: HirScopeId,
    ) -> Result<(HirLValue, TypeId), String> {
        match &tree.kinds[node as usize] {
            ExprNodeKind::Ident(name) => {
                if let Some(sym) = self.lookup_sym(name, scope) {
                    let ty = self.symbols[sym.0 as usize].ty;
                    return Ok((HirLValue::Var(sym), ty));
                }
                if let Some(&gty) = self.ctx.global_tys.get(name) {
                    return Ok((HirLValue::GlobalVar(name.clone()), gty));
                }
                Err(format!("undefined variable `{name}`"))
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
                let HirType::Ptr(elem_ty) = *self.ctx.types.get(base_ty) else {
                    return Err("subscripted value is not a pointer".to_string());
                };
                Ok((
                    HirLValue::Index {
                        base: base_op,
                        index: idx_op,
                    },
                    elem_ty,
                ))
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
                let sdef = &self.ctx.types.structs[sid.0 as usize];
                let (fidx, &(_, fty)) = sdef
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _))| n == field_name)
                    .ok_or_else(|| format!("unknown field `{field_name}` on `{}`", sdef.name))?;
                Ok((
                    HirLValue::Field {
                        base: base_op,
                        struct_id: sid,
                        field_idx: fidx as u16,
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
            ExprNodeKind::Ident(name) => {
                if let Some(sym) = self.lookup_sym(name, scope) {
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
                if let Some(&gty) = self.ctx.global_tys.get(name) {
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
                if !matches!(self.ops[fld_op.0 as usize].kind, HirOpKind::Field { .. }) {
                    return Err(
                        "cannot take the address of a CUDA builtin coordinate (`threadIdx.x`, ...)"
                            .to_string(),
                    );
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
            ExprNodeKind::StringLit(s) => {
                let str_idx = self.ctx.rodata_strings.len() as u32;
                self.ctx.rodata_strings.push(s.clone());
                let char_ty = self.ctx.types.plain_char();
                let pty = self.ctx.types.intern_ptr(char_ty);
                Ok(self.push_op(HirOpKind::StringAddr(str_idx), pty))
            }
            ExprNodeKind::Ident(name) => {
                if let Some(sym) = self.lookup_sym(name, scope) {
                    let ty = self.symbols[sym.0 as usize].ty;
                    return Ok(self.push_op(HirOpKind::Var(sym), ty));
                }
                if let Some(&eval_val) = self.ctx.types.enum_consts.get(name) {
                    return Ok(self.push_op(HirOpKind::ConstInt(eval_val), HirTypeTable::I32));
                }
                if let Some(&gty) = self.ctx.global_tys.get(name) {
                    return Ok(self.push_op(HirOpKind::GlobalVar(name.clone()), gty));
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
                let sz = self.ctx.types.size_of(target_ty) as i64;
                Ok(self.push_op(HirOpKind::ConstInt(sz), HirTypeTable::U64))
            }
            ExprNodeKind::Cast(spec) => {
                let target_ty = self.ctx.types.resolve_parsed_type(spec, self.type_subst)?;
                let arg = self.lower_cartesian_node(tree, tree.right[node as usize], scope)?;
                Ok(self.coerce_op(arg, target_ty))
            }
            ExprNodeKind::CompoundLit { ty, lbrace_tok } => {
                let target_ty = self.ctx.types.resolve_parsed_type(ty, self.type_subst)?;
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
                    UnaryExprOp::SizeofExpr => {
                        if rhs_node != NO_EXPR {
                            if let ExprNodeKind::StringLit(s) = &tree.kinds[rhs_node as usize] {
                                return Ok(self.push_op(
                                    HirOpKind::ConstInt((s.chars().count() + 1) as i64),
                                    HirTypeTable::U64,
                                ));
                            }
                        }
                        // Unevaluated operand: snapshot state so `sizeof(i++)` / `sizeof(*p)` emits zero runtime code!
                        let snap_ops = self.ops.len();
                        let snap_args = self.call_args.len();
                        let snap_strs = self.ctx.rodata_strings.len();
                        let snap_insts = self.ctx.instantiation_requests.len();
                        let snap_tcalls = *self.ctx.total_template_calls;
                        let snap_addr_taken: Vec<bool> =
                            self.symbols.iter().map(|s| s.address_taken).collect();

                        let tmp_op = self.lower_cartesian_node_raw(tree, rhs_node, scope)?;
                        let expr_ty = self.ops[tmp_op.0 as usize].ty;
                        let sz = self.ctx.types.size_of(expr_ty) as i64;

                        self.ops.truncate(snap_ops);
                        self.call_args.truncate(snap_args);
                        self.ctx.rodata_strings.truncate(snap_strs);
                        self.ctx.instantiation_requests.truncate(snap_insts);
                        *self.ctx.total_template_calls = snap_tcalls;
                        for (sym, was_taken) in self.symbols.iter_mut().zip(snap_addr_taken) {
                            sym.address_taken = was_taken;
                        }
                        Ok(self.push_op(HirOpKind::ConstInt(sz), HirTypeTable::U64))
                    }
                    UnaryExprOp::PreInc | UnaryExprOp::PreDec => {
                        let is_inc = *uop == UnaryExprOp::PreInc;
                        let (lval, lval_ty) = self.lower_lvalue(tree, rhs_node, scope)?;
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
                    UnaryExprOp::Neg => {
                        let arg_raw = self.lower_cartesian_node(tree, rhs_node, scope)?;
                        let arg_ty = self.ops[arg_raw.0 as usize].ty;
                        if let Some(kind) =
                            crate::simd::SimdLaneKind::from_hir_type(arg_ty, self.ctx.types)
                        {
                            return Ok(self.push_op(
                                HirOpKind::Simd(crate::simd::HirSimdOp::Unary {
                                    op: crate::simd::SimdUnaryOp::Neg,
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
                        if let Some(kind) =
                            crate::simd::SimdLaneKind::from_hir_type(arg_ty, self.ctx.types)
                        {
                            if kind.is_float() {
                                return Err("invalid operand to `~` (floating-point vector)".to_string());
                            }
                            return Ok(self.push_op(
                                HirOpKind::Simd(crate::simd::HirSimdOp::Unary {
                                    op: crate::simd::SimdUnaryOp::BitNot,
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
                    let kind = crate::simd::SimdLaneKind::from_hir_type(base_ty, self.ctx.types)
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
                let HirType::Ptr(elem_ty) = *self.ctx.types.get(base_ty) else {
                    return Err("indexed value is not a pointer".to_string());
                };
                Ok(self.push_op(HirOpKind::Index { base, index }, elem_ty))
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
                let sdef = &self.ctx.types.structs[sid.0 as usize];
                let (fidx, &(_, fty)) = sdef
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _))| n == field_name)
                    .ok_or_else(|| format!("unknown field `{field_name}`"))?;
                Ok(self.push_op(
                    HirOpKind::Field {
                        base,
                        struct_id: sid,
                        field_idx: fidx as u16,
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

                // GNU / Clang 128-bit SIMD vector binary operators (`+`, `-`, `*`, `/`, `&`, `|`, `^`, `<<`, `>>`, `==`, `!=`, `<`, `<=`, `>`, `>=`):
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
                let mut lowered_args = Vec::with_capacity(arg_nodes.len());
                for an in arg_nodes {
                    lowered_args.push(self.lower_cartesian_node(tree, an, scope)?);
                }

                // 1. Check GCC / Clang C99 builtins (`__builtin_*`, `__atomic_*`, `__sync_*`)!
                if let ExprNodeKind::Ident(bname) = &tree.kinds[callee_node as usize] {
                    if let Some(bop) = self.try_lower_builtin_call(bname, &lowered_args)? {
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
                        let var_op_opt = if let Some(sym) = self.lookup_sym(name, scope) {
                            let ty = self.symbols[sym.0 as usize].ty;
                            Some(self.push_op(HirOpKind::Var(sym), ty))
                        } else if let Some(&gty) = self.ctx.global_tys.get(name) {
                            Some(self.push_op(HirOpKind::GlobalVar(name.clone()), gty))
                        } else {
                            None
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
                    let args_start = self.call_args.len() as u32;
                    let args_len = lowered_args.len() as u16;
                    for (idx, arg_op) in lowered_args.into_iter().enumerate() {
                        let target_pty = if idx < sig.params.len() {
                            sig.params[idx]
                        } else {
                            default_variadic_arg_type(self.ops[arg_op.0 as usize].ty)
                        };
                        let coerced = self.coerce_op(arg_op, target_pty);
                        self.call_args.push(coerced);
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

                // A scalar passed for a by-value `dim3` parameter converts via `dim3(n, 1, 1)`
                // (e.g. `cudaLaunchKernel(fn, 4, 64, ...)`), never by reinterpreting the scalar.
                let dim3_tid = self.ctx.types.dim3_struct_and_type().map(|(_, tid)| tid);
                let mut coerced_args = Vec::with_capacity(lowered_args.len());
                for (idx, arg_op) in lowered_args.into_iter().enumerate() {
                    let arg_ty = self.ops[arg_op.0 as usize].ty;
                    let target_pty = if idx < expected_param_tys.len() {
                        expected_param_tys[idx]
                    } else {
                        default_variadic_arg_type(arg_ty)
                    };
                    let is_scalar_int = matches!(
                        self.ctx.types.get(arg_ty),
                        HirType::Bool
                            | HirType::I8
                            | HirType::U8
                            | HirType::I16
                            | HirType::U16
                            | HirType::I32
                            | HirType::U32
                            | HirType::I64
                            | HirType::U64
                    );
                    if Some(target_pty) == dim3_tid && is_scalar_int {
                        coerced_args.push(self.construct_dim3_temp(&[arg_op], scope)?);
                    } else {
                        coerced_args.push(self.coerce_op(arg_op, target_pty));
                    }
                }
                let args_start = self.call_args.len() as u32;
                let args_len = coerced_args.len() as u16;
                self.call_args.extend(coerced_args);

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

    fn try_lower_builtin_call(
        &mut self,
        name: &str,
        args: &[HirOpId],
    ) -> Result<Option<HirOpId>, String> {
        match name {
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
            "__atomic_fetch_add" => {
                if args.len() != 3 {
                    return Err("__atomic_fetch_add expects (ptr, val, memorder)".to_string());
                }
                let ptr = args[0];
                let HirType::Ptr(elem_ty) = *self.ctx.types.get(self.ops[ptr.0 as usize].ty) else {
                    return Err("__atomic_fetch_add first argument must be a pointer".to_string());
                };
                let val = if let HirType::Ptr(inner) = *self.ctx.types.get(elem_ty) {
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
                let memorder = args[2];
                let fa_op = self.push_op(HirOpKind::AtomicFetchAdd { ptr, val }, elem_ty);
                Ok(Some(self.push_op(
                    HirOpKind::Comma {
                        lhs: memorder,
                        rhs: fa_op,
                    },
                    elem_ty,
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
        let mut subst = HashMap::new();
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

        let mut deduced: HashMap<String, TypeId> = HashMap::new();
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

    fn coerce_op(&mut self, op: HirOpId, target_ty: TypeId) -> HirOpId {
        let op = self.decay_op(op);
        let cur_ty = self.ops[op.0 as usize].ty;
        if cur_ty == target_ty || target_ty == HirTypeTable::VOID {
            return op;
        }
        self.push_op(HirOpKind::Cast { arg: op, target_ty }, target_ty)
    }
}

fn unify_template_param(
    spec: &ParsedTypeSpec,
    actual: TypeId,
    type_params: &[String],
    types: &HirTypeTable,
    deduced: &mut HashMap<String, TypeId>,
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
        ParsedTypeSpec::Array(inner, _) | ParsedTypeSpec::VectorBytes(inner, _) => {
            if let HirType::Array { elem, .. }
            | HirType::Vector { elem, .. }
            | HirType::Ptr(elem) = *types.get(actual)
            {
                unify_template_param(inner, elem, type_params, types, deduced);
            }
        }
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
    type_subst: &HashMap<String, TypeId>,
    ctx: &mut LoweringCtx<'_, B>,
) -> Result<HirFunc, String> {
    let mut known_types = ctx.types.known_struct_names();
    for k in type_subst.keys() {
        known_types.push(k.clone());
    }
    let ret_spec = try_parse_type_slice(src, tokens, ret_tok_range.0, ret_tok_range.1, &known_types)
        .ok_or_else(|| format!("invalid return type on `{name}`"))?;
    let ret_ty = ctx.types.resolve_parsed_type(&ret_spec, type_subst)?;
    let (param_defs, _variadic) =
        parse_param_list(src, tokens, dyck, params_paren_tok, ctx.types, type_subst)?;

    let mut builder = FuncBuilder {
        src,
        tokens,
        dyck,
        type_subst,
        known_types,
        ctx,
        exec_space,
        ret_ty,
        symbols: Vec::new(),
        ops: Vec::new(),
        call_args: Vec::new(),
        stmts: Vec::new(),
        block_items: Vec::new(),
        labels: HashMap::new(),
        inline_asms: Vec::new(),
        pending_pre_stmts: Vec::new(),
        ast_parents: Vec::new(),
        ast_is_scope: Vec::new(),
        scope_decls: Vec::new(),
        local_anon_counter: 0,
    };

    let root_scope = builder.push_scope(None);
    let mut param_syms = Vec::with_capacity(param_defs.len());
    for (pname, pty) in param_defs {
        param_syms.push(builder.declare_sym(pname, pty, root_scope, true));
    }

    let body_slice = builder.parse_brace_block(body_brace_tok, root_scope)?;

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

    // Validate SIMD vector type-safety: reject `scalar <-> Vector` casts and boolean/branch conditions on vectors
    // cleanly at compile time rather than allowing GPR <-> V128 `MirOp::Copy` / `ConstInt` mismatches in codegen.
    let is_vec_ty = |t: TypeId, tbl: &HirTypeTable| matches!(tbl.get(t), HirType::Vector { .. });
    for op in &builder.ops {
        match &op.kind {
            HirOpKind::Cast { arg, target_ty } if *target_ty != HirTypeTable::VOID => {
                let src_ty = builder.ops[arg.0 as usize].ty;
                if is_vec_ty(src_ty, builder.ctx.types) != is_vec_ty(*target_ty, builder.ctx.types) {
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
        ret_ty,
        params: param_syms,
        symbols: builder.symbols,
        ops: builder.ops,
        call_args: builder.call_args,
        stmts: builder.stmts,
        block_items: builder.block_items,
        body_slice,
        inline_asms: builder.inline_asms,
        scope_euler,
        has_sret: false,
        launch_bounds: None,
    })
}

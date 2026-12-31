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
use crate::cuda_abi::{
    lookup_builtin_cuda_constant, parse_inline_ptx_asm_spans, resolve_builtin_cudart_host_func,
    resolve_cuda_device_intrinsic, try_split_triple_chevron,
};
use crate::dyck::{analyze_delimiters, DyckTree};
use crate::expr_ansv::{
    parse_expr_ansv, try_parse_type_slice, BinExprOp, ExprCartesianTree, ExprNodeKind,
    IntLitVal, ParsedTypeSpec, UnaryExprOp, NO_EXPR,
};
use crate::layout_euler::{build_euler_tour, layout_struct, EulerTree, StructLayout, NO_NODE};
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HirType {
    Void,
    I8,
    I32,
    U32,
    I64,
    U64,
    F32,
    Ptr(TypeId),
    Struct(StructId),
}

#[derive(Clone, Debug)]
pub struct HirStructDef {
    pub name: String,
    pub fields: Vec<(String, TypeId)>,
    pub layout: StructLayout,
}

/// Interned flat type table across a `HirModule`.
#[derive(Clone, Debug)]
pub struct HirTypeTable {
    pub types: Vec<HirType>,
    pub structs: Vec<HirStructDef>,
    struct_by_name: HashMap<String, StructId>,
    ptr_cache: HashMap<TypeId, TypeId>,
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
    pub const U32: TypeId = TypeId(6);

    pub fn new() -> Self {
        let mut tbl = Self {
            types: vec![
                HirType::Void,
                HirType::I8,
                HirType::I32,
                HirType::I64,
                HirType::U64,
                HirType::F32,
                HirType::U32,
            ],
            structs: Vec::new(),
            struct_by_name: HashMap::new(),
            ptr_cache: HashMap::new(),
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
        });
        self.struct_by_name.insert(name, sid);
        let tid = TypeId(self.types.len() as u32);
        self.types.push(HirType::Struct(sid));
        tid
    }

    pub fn size_of(&self, id: TypeId) -> u32 {
        match self.get(id) {
            HirType::Void => 0,
            HirType::I8 => 1,
            HirType::I32 | HirType::U32 | HirType::F32 => 4,
            HirType::I64 | HirType::U64 | HirType::Ptr(_) => 8,
            HirType::Struct(sid) => self.structs[sid.0 as usize].layout.total_size,
        }
    }

    pub fn align_of(&self, id: TypeId) -> u32 {
        match self.get(id) {
            HirType::Void | HirType::I8 => 1,
            HirType::I32 | HirType::U32 | HirType::F32 => 4,
            HirType::I64 | HirType::U64 | HirType::Ptr(_) => 8,
            HirType::Struct(sid) => self.structs[sid.0 as usize].layout.align,
        }
    }

    pub fn is_float(&self, id: TypeId) -> bool {
        matches!(self.get(id), HirType::F32)
    }

    pub fn is_unsigned(&self, id: TypeId) -> bool {
        matches!(self.get(id), HirType::U32 | HirType::U64 | HirType::Ptr(_))
    }

    pub fn mangle_name(&self, id: TypeId) -> String {
        match self.get(id) {
            HirType::Void => "void".to_string(),
            HirType::I8 => "i8".to_string(),
            HirType::I32 => "i32".to_string(),
            HirType::U32 => "u32".to_string(),
            HirType::I64 => "i64".to_string(),
            HirType::U64 => "u64".to_string(),
            HirType::F32 => "f32".to_string(),
            HirType::Ptr(inner) => format!("p_{}", self.mangle_name(*inner)),
            HirType::Struct(sid) => format!("s_{}", self.structs[sid.0 as usize].name),
        }
    }

    pub fn known_struct_names(&self) -> Vec<String> {
        self.structs.iter().map(|s| s.name.clone()).collect()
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
                match n.as_str() {
                    "void" => Ok(Self::VOID),
                    "char" => Ok(Self::I8),
                    "int" => Ok(Self::I32),
                    "uint" => Ok(Self::U32),
                    "long" => Ok(Self::I64),
                    "ulong" => Ok(Self::U64),
                    "float" => Ok(Self::F32),
                    _ => {
                        let clean = n.strip_prefix("struct ").unwrap_or(n);
                        if let Some(&sid) = self.struct_by_name.get(clean) {
                            for (idx, t) in self.types.iter().enumerate() {
                                if *t == HirType::Struct(sid) {
                                    return Ok(TypeId(idx as u32));
                                }
                            }
                        }
                        Err(format!("unknown type `{n}`"))
                    }
                }
            }
            ParsedTypeSpec::Ptr(inner) => {
                let inner_id = self.resolve_parsed_type(inner, type_subst)?;
                Ok(self.intern_ptr(inner_id))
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
    StringAddr(u32), // index into `HirModule::rodata_strings`
    Var(HirSymId),
    /// Reference to a top-level CUDA `__constant__` variable (`HirModule::constant_vars[idx]`).
    ConstantVar {
        idx: u32,
        is_array: bool,
    },
    GpuBuiltin(GpuBuiltin),
    /// Function-to-pointer decay (`&fn_name` or bare `fn_name`): the address of a declared
    /// function or `__global__` kernel host launch stub (lowers to `MirOp::SymbolAddr`).
    FuncAddr(String),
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
    /// Parenthesized C comma operator `(lhs, rhs)`: evaluates `lhs` then yields `rhs`.
    Comma {
        lhs: HirOpId,
        rhs: HirOpId,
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
    Return(Option<HirOpId>),
    /// Inline PTX `asm` / `asm volatile(...)` statement (`HirFunc::inline_asms[idx]`).
    InlineAsm(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HirVarStorage {
    Auto,
    LocalArray {
        byte_size: u32,
        elem_align: u32,
    },
    SharedStatic {
        byte_size: u32,
        align: u32,
        is_array: bool,
    },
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
}

#[derive(Clone, Debug)]
pub struct HirExternFunc {
    pub name: String,
    pub exec_space: ExecSpace,
    pub ret_ty: TypeId,
    pub param_tys: Vec<TypeId>,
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
    pub extern_funcs: Vec<HirExternFunc>,
    pub funcs: Vec<HirFunc>,
    pub rodata_strings: Vec<String>,
    pub constant_vars: Vec<HirConstantVar>,
    pub has_cuda_launches: bool,
    pub monomorph_stats: MonomorphStats,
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
    // Phase 1: Parallel multi-TU Pass 1 (DFA Monoid Lexer) + Pass 2 (Dyck Monoid Delimiter Tree).
    let tus: Vec<ParsedTu<'_>> = backend
        .parallel_compile_items(sources, |_, &(fname, src)| {
            // For large single TUs (>= 2 * min_grain), `backend` parallelizes inner byte scans;
            // for multi-TU batches, outer TU parallelism fans across cores with zero inner oversubscription!
            if sources.len() > 1 {
                let seq = SequentialBackend;
                let tokens = lex_source(src, &seq);
                let dyck = analyze_delimiters(&tokens, &seq)
                    .map_err(|e| format!("{fname}: delimiter error: {e:?}"))?;
                Ok(ParsedTu { src, tokens, dyck })
            } else {
                let tokens = lex_source(src, backend);
                let dyck = analyze_delimiters(&tokens, backend)
                    .map_err(|e| format!("{fname}: delimiter error: {e:?}"))?;
                Ok(ParsedTu { src, tokens, dyck })
            }
        })
        .into_iter()
        .collect::<Result<Vec<_>, String>>()?;

    let mut types = HirTypeTable::new();
    let mut templates: Vec<TemplateBlueprint> = Vec::new();
    let mut template_by_name: HashMap<String, u32> = HashMap::new();
    let mut raw_funcs: Vec<RawFuncSpan> = Vec::new();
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
            &mut constant_vars,
            &mut constant_var_by_name,
            backend,
        )?;
    }

    // Collect function signature map (both extern prototypes and concrete functions) for type checking.
    let mut func_sigs: HashMap<String, (TypeId, Vec<TypeId>, ExecSpace)> = HashMap::new();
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
        let params = parse_param_list(
            &tu.src,
            &tu.tokens,
            &tu.dyck,
            rf.params_paren_tok,
            &mut types,
            &empty_subst,
        )?;
        let param_tys: Vec<TypeId> = params.iter().map(|(_, ty)| *ty).collect();
        func_sigs.insert(rf.name.clone(), (ret_ty, param_tys.clone(), rf.exec_space));

        if rf.body_brace_tok.is_none() && !seen_extern.contains_key(&rf.name) {
            seen_extern.insert(rf.name.clone(), extern_funcs.len());
            extern_funcs.push(HirExternFunc {
                name: rf.name.clone(),
                exec_space: rf.exec_space,
                ret_ty,
                param_tys,
            });
        }
    }

    // Pre-intern common pointer types (`T*`, `T**`, `T***`) so parallel function lowering
    // operates on deterministic `TypeId`s without lock contention!
    types.pre_intern_common_pointers();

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
        local_strings: Vec<String>,
        local_insts: Vec<InstantiationKey>,
        local_tmpl_calls: usize,
        local_has_cuda_launches: bool,
        local_auto_externs: Vec<HirExternFunc>,
        extra_sigs: HashMap<String, (TypeId, Vec<TypeId>, ExecSpace)>,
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
        extern_funcs,
        funcs,
        rodata_strings,
        constant_vars,
        has_cuda_launches,
        monomorph_stats,
    })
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

        // 1. `struct Name { ... };`
        if tk == TokKind::KwStruct
            && i + 2 < n
            && tu.tokens.kinds[i + 1] == TokKind::Ident
            && tu.tokens.kinds[i + 2] == TokKind::LBrace
        {
            let sname = tu.tokens.text(&tu.src, i + 1).to_string();
            let open_brace = i + 2;
            let close_brace = tu.dyck.match_idx[open_brace] as usize;
            let mut f_idx = open_brace + 1;
            let mut fields = Vec::new();
            while f_idx < close_brace {
                let mut semi = f_idx;
                while semi < close_brace && tu.tokens.kinds[semi] != TokKind::Semi {
                    semi += 1;
                }
                if semi > f_idx {
                    let fname_tok = semi - 1;
                    let fname = tu.tokens.text(&tu.src, fname_tok).to_string();
                    let known = types.known_struct_names();
                    let fspec = try_parse_type_slice(&tu.src, &tu.tokens, f_idx, fname_tok, &known)
                        .ok_or_else(|| format!("invalid field type in struct `{sname}`"))?;
                    let ftid = types.resolve_parsed_type(&fspec, &empty_subst)?;
                    fields.push((fname, ftid));
                }
                f_idx = semi + 1;
            }
            types.register_struct(sname, fields, backend);
            i = close_brace + 1;
            if i < n && tu.tokens.kinds[i] == TokKind::Semi {
                i += 1;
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

            let (exec_space, is_static, _, _, after_quals) = parse_qualifiers(&tu.tokens, i);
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

        // 3. Top-level CUDA `__constant__` variable OR concrete function / `extern` prototype
        let (exec_space, is_static, is_extern, is_constant, after_quals) =
            parse_qualifiers(&tu.tokens, i);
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
                is_extern,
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

        let mut lparen = i;
        while lparen < n
            && tu.tokens.kinds[lparen] != TokKind::LParen
            && tu.tokens.kinds[lparen] != TokKind::Semi
        {
            lparen += 1;
        }
        if lparen >= n || tu.tokens.kinds[lparen] == TokKind::Semi {
            i = lparen + 1;
            continue;
        }
        let name_tok = lparen - 1;
        let name = tu.tokens.text(&tu.src, name_tok).to_string();
        let ret_range = (i, name_tok);
        let rparen = tu.dyck.match_idx[lparen] as usize;
        if rparen + 1 < n && tu.tokens.kinds[rparen + 1] == TokKind::LBrace {
            let lbrace = rparen + 1;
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
        } else if rparen + 1 < n && tu.tokens.kinds[rparen + 1] == TokKind::Semi {
            raw_funcs.push(RawFuncSpan {
                tu_idx,
                name,
                exec_space,
                linkage,
                ret_tok_range: ret_range,
                params_paren_tok: lparen,
                body_brace_tok: None,
            });
            i = rparen + 2;
        } else {
            return Err(format!("expected `{{` or `;` after `{name}(...)`"));
        }
    }

    Ok(())
}

fn parse_qualifiers(tokens: &TokTable, mut i: usize) -> (ExecSpace, bool, bool, bool, usize) {
    let n = tokens.len();
    let mut has_host = false;
    let mut has_device = false;
    let mut has_global = false;
    let mut is_static = false;
    let mut is_extern = false;
    let mut is_constant = false;
    while i < n {
        match tokens.kinds[i] {
            TokKind::KwExtern => {
                is_extern = true;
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
    (space, is_static, is_extern, is_constant, i)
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
                (_, TokKind::IntLit) => {
                    let raw_bits = crate::expr_ansv::parse_int_literal(tokens.text(src, cur))?.bits as i64;
                    let iv = if neg { raw_bits.wrapping_neg() } else { raw_bits };
                    match elem_sz {
                        1 => bytes.push(iv as u8),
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
) -> Result<Vec<(String, TypeId)>, String> {
    let rparen = dyck.match_idx[lparen] as usize;
    if lparen + 1 == rparen
        || (lparen + 2 == rparen && tokens.kinds[lparen + 1] == TokKind::KwVoid)
    {
        return Ok(Vec::new());
    }

    let mut known_types = types.known_struct_names();
    for k in type_subst.keys() {
        known_types.push(k.clone());
    }

    let mut params = Vec::new();
    let mut seg_start = lparen + 1;
    let d_inner = dyck.depth[lparen] + 1;
    let mut i = seg_start;
    while i <= rparen {
        let is_sep = i == rparen || (tokens.kinds[i] == TokKind::Comma && dyck.depth[i] == d_inner);
        if is_sep {
            if i <= seg_start {
                return Err("empty parameter in parameter list".to_string());
            }
            let pname_tok = i - 1;
            let pname = tokens.text(src, pname_tok).to_string();
            let pspec = try_parse_type_slice(src, tokens, seg_start, pname_tok, &known_types)
                .ok_or_else(|| format!("invalid type for parameter `{pname}`"))?;
            let pty = types.resolve_parsed_type(&pspec, type_subst)?;
            params.push((pname, pty));
            seg_start = i + 1;
        }
        i += 1;
    }
    Ok(params)
}

struct LoweringCtx<'a, B: ComputeBackend> {
    types: &'a mut HirTypeTable,
    tus: &'a [ParsedTu<'a>],
    templates: &'a [TemplateBlueprint],
    template_by_name: &'a HashMap<String, u32>,
    known_template_names: &'a [String],
    constant_vars: &'a [HirConstantVar],
    constant_var_by_name: &'a HashMap<String, u32>,
    base_func_sigs: &'a HashMap<String, (TypeId, Vec<TypeId>, ExecSpace)>,
    extra_func_sigs: &'a mut HashMap<String, (TypeId, Vec<TypeId>, ExecSpace)>,
    rodata_strings: &'a mut Vec<String>,
    instantiation_requests: &'a mut Vec<InstantiationKey>,
    total_template_calls: &'a mut usize,
    has_cuda_launches: &'a mut bool,
    auto_externs: &'a mut Vec<HirExternFunc>,
    backend: &'a B,
}

impl<'a, B: ComputeBackend> LoweringCtx<'a, B> {
    #[inline]
    fn get_func_sig(&self, name: &str) -> Option<&(TypeId, Vec<TypeId>, ExecSpace)> {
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
    inline_asms: Vec<HirInlineAsm>,
    pending_pre_stmts: Vec<HirStmtId>,
    /// Flat scope + AST node parent forest fed into Pass 4 Tarjan-Vishkin Euler-tour scan!
    ast_parents: Vec<u32>,
    ast_is_scope: Vec<bool>,
    scope_decls: Vec<HashMap<String, HirSymId>>,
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
    fn parse_stmt(
        &mut self,
        cursor: usize,
        limit: usize,
        scope: HirScopeId,
    ) -> Result<(Vec<HirStmtId>, usize), String> {
        let tk = self.tokens.kinds[cursor];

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

        // `for (init; cond; step) body` -> lowered into dedicated lexical scope `{ init; while (cond) { body; step; } }`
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

            let (mut body_ids, after_body) =
                self.parse_sub_block_or_stmt(rparen + 1, limit, for_scope)?;
            if semi2 + 1 < rparen {
                let (step_ids, _) = self.parse_simple_decl_or_expr(semi2 + 1, rparen, for_scope)?;
                body_ids.extend(step_ids);
            }
            let body_slice = self.pack_slice(&body_ids);
            let w_id = self.push_stmt(HirStmt::While { cond, body_slice }, for_scope);
            out_stmts.push(w_id);
            return Ok((out_stmts, after_body));
        }

        // Variable declaration or expression/assignment statement ending in `;`
        let semi = self.find_semi(cursor, limit)?;
        let (ids, _) = self.parse_simple_decl_or_expr(cursor, semi, scope)?;
        Ok((ids, semi + 1))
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

    fn parse_simple_decl_or_expr(
        &mut self,
        start: usize,
        end: usize,
        scope: HirScopeId,
    ) -> Result<(Vec<HirStmtId>, usize), String> {
        // 1. Check if `start..end` is a variable, array, or `__shared__` declaration
        if let Some((var_ty, var_name, storage, init_kind)) = self.try_match_var_decl(start, end)? {
            let sym = self.declare_sym_with_storage(var_name, var_ty, scope, false, storage);
            let init = match init_kind {
                VarDeclInit::None => None,
                VarDeclInit::Expr(is, ie) => {
                    let raw = self.lower_expr_span(is, ie, scope)?;
                    Some(self.coerce_op(raw, var_ty))
                }
                VarDeclInit::Dim3Ctor(lparen, rparen) => {
                    Some(self.lower_dim3_ctor_paren(lparen, rparen, scope)?)
                }
            };
            let mut ids = std::mem::take(&mut self.pending_pre_stmts);
            ids.push(self.push_stmt(HirStmt::VarDecl { sym, init }, scope));
            return Ok((ids, end));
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

        // Top-level assignment `lhs = rhs` or compound assignment `lhs += rhs` or `lhs++`
        match &tree.kinds[root as usize] {
            ExprNodeKind::Binary(
                op @ (BinExprOp::Assign
                | BinExprOp::AddAssign
                | BinExprOp::SubAssign
                | BinExprOp::MulAssign
                | BinExprOp::DivAssign),
            ) => {
                let lhs_node = tree.left[root as usize];
                let rhs_node = tree.right[root as usize];
                let (lval, lval_ty) = self.lower_lvalue(&tree, lhs_node, scope)?;
                let rhs_op = self.lower_cartesian_node(&tree, rhs_node, scope)?;
                let final_val = if *op == BinExprOp::Assign {
                    self.coerce_op(rhs_op, lval_ty)
                } else {
                    let cur_val = self.lower_cartesian_node(&tree, lhs_node, scope)?;
                    let bop = match op {
                        BinExprOp::AddAssign => HirBinOp::Add,
                        BinExprOp::SubAssign => HirBinOp::Sub,
                        BinExprOp::MulAssign => HirBinOp::Mul,
                        BinExprOp::DivAssign => HirBinOp::Div,
                        _ => unreachable!(),
                    };
                    let coerced_rhs = self.coerce_op(rhs_op, lval_ty);
                    self.push_op(
                        HirOpKind::Binary {
                            op: bop,
                            lhs: cur_val,
                            rhs: coerced_rhs,
                        },
                        lval_ty,
                    )
                };
                let mut ids = std::mem::take(&mut self.pending_pre_stmts);
                ids.push(self.push_stmt(
                    HirStmt::Assign {
                        target: lval,
                        value: final_val,
                    },
                    scope,
                ));
                Ok((ids, end))
            }
            ExprNodeKind::PostfixIncDec { is_inc } => {
                let lhs_node = tree.left[root as usize];
                let (lval, lval_ty) = self.lower_lvalue(&tree, lhs_node, scope)?;
                let cur_val = self.lower_cartesian_node(&tree, lhs_node, scope)?;
                let one = self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I32);
                let one_coerced = self.coerce_op(one, lval_ty);
                let bop = if *is_inc {
                    HirBinOp::Add
                } else {
                    HirBinOp::Sub
                };
                let updated = self.push_op(
                    HirOpKind::Binary {
                        op: bop,
                        lhs: cur_val,
                        rhs: one_coerced,
                    },
                    lval_ty,
                );
                let mut ids = std::mem::take(&mut self.pending_pre_stmts);
                ids.push(self.push_stmt(
                    HirStmt::Assign {
                        target: lval,
                        value: updated,
                    },
                    scope,
                ));
                Ok((ids, end))
            }
            _ => {
                let op = self.lower_cartesian_node(&tree, root, scope)?;
                let mut ids = std::mem::take(&mut self.pending_pre_stmts);
                ids.push(self.push_stmt(HirStmt::Expr(op), scope));
                Ok((ids, end))
            }
        }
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
            if let Some((_, ptys, _)) = self.ctx.get_func_sig(kname).cloned() {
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

    fn try_match_var_decl(
        &mut self,
        start: usize,
        end: usize,
    ) -> Result<Option<(TypeId, String, HirVarStorage, VarDeclInit)>, String> {
        if end <= start + 1 {
            return Ok(None);
        }
        // Strip leading `extern`, `static`, `__shared__` storage qualifiers on local declarations.
        let mut s = start;
        let mut has_extern = false;
        let mut has_shared = false;
        while s < end {
            match self.tokens.kinds[s] {
                TokKind::KwExtern => {
                    has_extern = true;
                    s += 1;
                }
                TokKind::KwStatic => {
                    s += 1;
                }
                TokKind::KwShared => {
                    has_shared = true;
                    s += 1;
                }
                _ => break,
            }
        }
        if end <= s + 1 {
            return Ok(None);
        }

        let base_d = self.dyck.depth[start];
        let mut eq_pos = None;
        for i in s..end {
            if self.dyck.depth[i] == base_d && self.tokens.kinds[i] == TokKind::Assign {
                eq_pos = Some(i);
                break;
            }
        }
        let decl_end = eq_pos.unwrap_or(end);
        if decl_end <= s + 1 {
            return Ok(None);
        }

        // Case A: Array declarator `<Type> <name> [ <N>? ]` (`float h_in[64];`, `__shared__ float tile[64];`, `extern __shared__ float dyn_smem[];`)
        if eq_pos.is_none() && self.tokens.kinds[decl_end - 1] == TokKind::RBracket {
            let open_br = self.dyck.match_idx[decl_end - 1] as usize;
            if open_br > s + 1 && self.tokens.kinds[open_br - 1] == TokKind::Ident {
                let name_tok = open_br - 1;
                if let Some(spec) =
                    try_parse_type_slice(self.src, self.tokens, s, name_tok, &self.known_types)
                {
                    let elem_ty = self.ctx.types.resolve_parsed_type(&spec, self.type_subst)?;
                    let ptr_ty = self.ctx.types.intern_ptr(elem_ty);
                    let var_name = self.tokens.text(self.src, name_tok).to_string();
                    let elem_sz = self.ctx.types.size_of(elem_ty).max(1);
                    let elem_al = self.ctx.types.align_of(elem_ty).max(4);

                    if open_br + 1 == decl_end - 1 {
                        if !(has_extern && has_shared) {
                            return Err(format!(
                                "unsized array `{var_name}[]` requires `extern __shared__`"
                            ));
                        }
                        return Ok(Some((
                            ptr_ty,
                            var_name,
                            HirVarStorage::SharedExternDynamic { align: 16 },
                            VarDeclInit::None,
                        )));
                    }

                    if open_br + 2 != decl_end - 1
                        || self.tokens.kinds[open_br + 1] != TokKind::IntLit
                    {
                        return Err(format!(
                            "array `{var_name}[...]` bound must be an integer literal"
                        ));
                    }
                    let count = crate::expr_ansv::parse_int_literal(
                        self.tokens.text(self.src, open_br + 1),
                    )?
                    .bits as u32;
                    let byte_size = (count.max(1)) * elem_sz;
                    let storage = if has_shared {
                        HirVarStorage::SharedStatic {
                            byte_size,
                            align: elem_al,
                            is_array: true,
                        }
                    } else {
                        HirVarStorage::LocalArray {
                            byte_size,
                            elem_align: elem_al,
                        }
                    };
                    return Ok(Some((ptr_ty, var_name, storage, VarDeclInit::None)));
                }
            }
        }

        // Case B: C++-style `dim3 grid(4, 1, 1);` constructor variable declaration
        if eq_pos.is_none() && self.tokens.kinds[decl_end - 1] == TokKind::RParen {
            let open_p = self.dyck.match_idx[decl_end - 1] as usize;
            if open_p > s + 1 && self.tokens.kinds[open_p - 1] == TokKind::Ident {
                let name_tok = open_p - 1;
                if let Some(spec) =
                    try_parse_type_slice(self.src, self.tokens, s, name_tok, &self.known_types)
                {
                    let ty = self.ctx.types.resolve_parsed_type(&spec, self.type_subst)?;
                    if let Some((_, dim3_tid)) = self.ctx.types.dim3_struct_and_type()
                        && ty == dim3_tid
                    {
                        let var_name = self.tokens.text(self.src, name_tok).to_string();
                        return Ok(Some((
                            ty,
                            var_name,
                            HirVarStorage::Auto,
                            VarDeclInit::Dim3Ctor(open_p, decl_end - 1),
                        )));
                    }
                }
            }
        }

        let name_tok = decl_end - 1;
        if self.tokens.kinds[name_tok] != TokKind::Ident {
            return Ok(None);
        }
        let Some(spec) =
            try_parse_type_slice(self.src, self.tokens, s, name_tok, &self.known_types)
        else {
            return Ok(None);
        };
        let ty = self.ctx.types.resolve_parsed_type(&spec, self.type_subst)?;
        let var_name = self.tokens.text(self.src, name_tok).to_string();
        let storage = if has_shared {
            HirVarStorage::SharedStatic {
                byte_size: self.ctx.types.size_of(ty).max(4),
                align: self.ctx.types.align_of(ty).max(4),
                is_array: false,
            }
        } else {
            HirVarStorage::Auto
        };
        let init_kind = match eq_pos {
            Some(eq) => VarDeclInit::Expr(eq + 1, end),
            None => VarDeclInit::None,
        };
        Ok(Some((ty, var_name, storage, init_kind)))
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
        self.lower_cartesian_node(&tree, tree.root, scope)
    }

    fn lower_lvalue(
        &mut self,
        tree: &ExprCartesianTree,
        node: u32,
        scope: HirScopeId,
    ) -> Result<(HirLValue, TypeId), String> {
        match &tree.kinds[node as usize] {
            ExprNodeKind::Ident(name) => {
                let sym = self
                    .lookup_sym(name, scope)
                    .ok_or_else(|| format!("undefined variable `{name}`"))?;
                let ty = self.symbols[sym.0 as usize].ty;
                Ok((HirLValue::Var(sym), ty))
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
                let base_op = self.lower_cartesian_node(tree, tree.left[node as usize], scope)?;
                let idx_op = self.lower_cartesian_node(tree, tree.right[node as usize], scope)?;
                let base_ty = self.ops[base_op.0 as usize].ty;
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
                        _ => return Err("member access base is not a struct".to_string()),
                    },
                    HirType::Struct(s) => s,
                    _ => return Err("member access base is not a struct".to_string()),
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
                    if matches!(
                        self.symbols[sym.0 as usize].storage,
                        HirVarStorage::LocalArray { .. }
                            | HirVarStorage::SharedStatic { is_array: true, .. }
                            | HirVarStorage::SharedExternDynamic { .. }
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
                if let Some(&cidx) = self.ctx.constant_var_by_name.get(name) {
                    let cv = &self.ctx.constant_vars[cidx as usize];
                    let pty = self.ctx.types.intern_ptr(cv.elem_ty);
                    let cv_op = self.push_op(
                        HirOpKind::ConstantVar {
                            idx: cidx,
                            is_array: cv.is_array,
                        },
                        cv.var_ty,
                    );
                    return if cv.is_array {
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
                if self.ctx.get_func_sig(name).is_some() {
                    return Ok(self.push_func_addr(name));
                }
                Err(format!("undefined variable `{name}`"))
            }
            // `&base[index]`: the element's address `base + index * sizeof(T)` typed `T*`.
            ExprNodeKind::Index => {
                let base = self.lower_cartesian_node(tree, tree.left[node as usize], scope)?;
                let index = self.lower_cartesian_node(tree, tree.right[node as usize], scope)?;
                let base_ty = self.ops[base.0 as usize].ty;
                let HirType::Ptr(elem_ty) = *self.ctx.types.get(base_ty) else {
                    return Err("indexed value is not a pointer".to_string());
                };
                let elem_op = self.push_op(HirOpKind::Index { base, index }, elem_ty);
                let pty = self.ctx.types.intern_ptr(elem_ty);
                Ok(self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: elem_op,
                    },
                    pty,
                ))
            }
            // `&*p` is `p` itself.
            ExprNodeKind::Unary(UnaryExprOp::Deref) => {
                let ptr = self.lower_cartesian_node(tree, tree.right[node as usize], scope)?;
                let ptr_ty = self.ops[ptr.0 as usize].ty;
                if !matches!(self.ctx.types.get(ptr_ty), HirType::Ptr(_)) {
                    return Err("dereference of non-pointer".to_string());
                }
                Ok(ptr)
            }
            // `&s.field` / `&p->field`: the field's address `base + offsetof(field)` typed `F*`.
            ExprNodeKind::Binary(BinExprOp::Dot | BinExprOp::Arrow) => {
                let field_op = self.lower_cartesian_node(tree, node, scope)?;
                if !matches!(self.ops[field_op.0 as usize].kind, HirOpKind::Field { .. }) {
                    return Err(
                        "cannot take the address of a CUDA builtin coordinate (`threadIdx.x`, ...)"
                            .to_string(),
                    );
                }
                let fty = self.ops[field_op.0 as usize].ty;
                let pty = self.ctx.types.intern_ptr(fty);
                Ok(self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: field_op,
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

    fn push_func_addr(&mut self, name: &str) -> HirOpId {
        let void_ptr = self.ctx.types.intern_ptr(HirTypeTable::VOID);
        self.push_op(HirOpKind::FuncAddr(name.to_string()), void_ptr)
    }

    fn lower_cartesian_node(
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
            }) => {
                let ty = if *is_unsigned {
                    if *is_long || *bits > (u32::MAX as u64) {
                        HirTypeTable::U64
                    } else {
                        HirTypeTable::U32
                    }
                } else if *is_long || *bits > (i32::MAX as u64) {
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
            ExprNodeKind::StringLit(s) => {
                let str_idx = self.ctx.rodata_strings.len() as u32;
                self.ctx.rodata_strings.push(s.clone());
                let pty = self.ctx.types.intern_ptr(HirTypeTable::I8);
                Ok(self.push_op(HirOpKind::StringAddr(str_idx), pty))
            }
            ExprNodeKind::Ident(name) => {
                if let Some(sym) = self.lookup_sym(name, scope) {
                    let ty = self.symbols[sym.0 as usize].ty;
                    return Ok(self.push_op(HirOpKind::Var(sym), ty));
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
                if let Some((cval, cty)) = lookup_builtin_cuda_constant(name) {
                    return Ok(self.push_op(HirOpKind::ConstInt(cval), cty));
                }
                // Bare `fn_name` in an expression decays to the function's address.
                if self.ctx.get_func_sig(name).is_some() {
                    return Ok(self.push_func_addr(name));
                }
                Err(format!("undefined identifier `{name}`"))
            }
            ExprNodeKind::TemplateIdent { name, .. } => {
                Err(format!("template `{name}` referenced without call `(...)`"))
            }
            ExprNodeKind::Cast(spec) => {
                let target_ty = self.ctx.types.resolve_parsed_type(spec, self.type_subst)?;
                let arg = self.lower_cartesian_node(tree, tree.right[node as usize], scope)?;
                Ok(self.coerce_op(arg, target_ty))
            }
            ExprNodeKind::Unary(uop) => {
                let rhs_node = tree.right[node as usize];
                match uop {
                    UnaryExprOp::AddrOf => self.lower_address_of_lvalue(tree, rhs_node, scope),
                    UnaryExprOp::Deref => {
                        let ptr = self.lower_cartesian_node(tree, rhs_node, scope)?;
                        let ptr_ty = self.ops[ptr.0 as usize].ty;
                        let HirType::Ptr(elem_ty) = *self.ctx.types.get(ptr_ty) else {
                            return Err("dereference of non-pointer".to_string());
                        };
                        Ok(self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::Deref,
                                arg: ptr,
                            },
                            elem_ty,
                        ))
                    }
                    UnaryExprOp::Neg => {
                        let arg = self.lower_cartesian_node(tree, rhs_node, scope)?;
                        let ty = self.ops[arg.0 as usize].ty;
                        Ok(self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::Neg,
                                arg,
                            },
                            ty,
                        ))
                    }
                    UnaryExprOp::BitNot => {
                        let arg = self.lower_cartesian_node(tree, rhs_node, scope)?;
                        let ty = self.ops[arg.0 as usize].ty;
                        Ok(self.push_op(
                            HirOpKind::Unary {
                                op: HirUnaryOp::BitNot,
                                arg,
                            },
                            ty,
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
            ExprNodeKind::Index => {
                let base = self.lower_cartesian_node(tree, tree.left[node as usize], scope)?;
                let index = self.lower_cartesian_node(tree, tree.right[node as usize], scope)?;
                let base_ty = self.ops[base.0 as usize].ty;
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
                        _ => return Err("member access base is not a struct".to_string()),
                    },
                    HirType::Struct(s) => s,
                    _ => return Err("member access base is not a struct".to_string()),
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
                    _ => return Err(format!("unexpected nested assignment `{bop:?}`")),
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

                let lhs_ptr = match *self.ctx.types.get(lty) {
                    HirType::Ptr(inner) => Some(inner),
                    _ => None,
                };
                let rhs_ptr = match *self.ctx.types.get(rty) {
                    HirType::Ptr(inner) => Some(inner),
                    _ => None,
                };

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

                // Pointer comparisons (`p != 0`, `p == 0`, `p < q`, etc.) MUST promote to 64-bit `U64`!
                let common_ty = if is_cmp && (lhs_ptr.is_some() || rhs_ptr.is_some()) {
                    HirTypeTable::U64
                } else if matches!(hir_op, HirBinOp::Shl | HirBinOp::Shr) {
                    lty
                } else {
                    promote_numeric_type(lty, rty)
                };
                let lhs = self.coerce_op(lhs_raw, common_ty);
                let rhs = self.coerce_op(rhs_raw, common_ty);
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

                // Builtin `dim3(x[, y[, z]])` struct constructor call
                if let ExprNodeKind::Ident(name) = &tree.kinds[callee_node as usize]
                    && name == "dim3"
                {
                    return self.construct_dim3_temp(&lowered_args, scope);
                }

                let (callee_sym, ret_ty, expected_param_tys) = match &tree.kinds[callee_node as usize]
                {
                    ExprNodeKind::TemplateIdent { name, type_args } => {
                        let mut concrete_args = Vec::with_capacity(type_args.len());
                        for spec in type_args {
                            concrete_args
                                .push(self.ctx.types.resolve_parsed_type(spec, self.type_subst)?);
                        }
                        self.resolve_template_call(name, concrete_args)?
                    }
                    ExprNodeKind::Ident(name) => {
                        let arg_tys: Vec<TypeId> = lowered_args
                            .iter()
                            .map(|&op| self.ops[op.0 as usize].ty)
                            .collect();
                        if matches!(
                            self.exec_space,
                            ExecSpace::GlobalKernel | ExecSpace::Device | ExecSpace::HostDevice
                        ) && let Some(intrin) =
                            resolve_cuda_device_intrinsic(name, &arg_tys, self.ctx.types)?
                        {
                            intrin
                        } else if let Some((rty, ptys, _)) = self.ctx.get_func_sig(name).cloned() {
                            (name.clone(), rty, ptys)
                        } else if let Some(&tmpl_id) = self.ctx.template_by_name.get(name) {
                            // Deduce template type parameters directly from call argument types!
                            let deduced = self.deduce_template_args(tmpl_id, &arg_tys)?;
                            self.resolve_template_call(name, deduced)?
                        } else if let Some((rty, ptys)) =
                            resolve_builtin_cudart_host_func(name, lowered_args.len(), self.ctx.types)
                        {
                            self.ctx.auto_externs.push(HirExternFunc {
                                name: name.clone(),
                                exec_space: ExecSpace::Host,
                                ret_ty: rty,
                                param_tys: ptys.clone(),
                            });
                            (name.clone(), rty, ptys)
                        } else {
                            return Err(format!("call to undeclared function `{name}`"));
                        }
                    }
                    _ => return Err("indirect function calls not supported in subset".to_string()),
                };

                if lowered_args.len() != expected_param_tys.len() {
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
                for (arg_op, pty) in lowered_args.into_iter().zip(expected_param_tys) {
                    let arg_ty = self.ops[arg_op.0 as usize].ty;
                    let is_scalar_int = matches!(
                        self.ctx.types.get(arg_ty),
                        HirType::I8 | HirType::I32 | HirType::U32 | HirType::I64 | HirType::U64
                    );
                    if Some(pty) == dim3_tid && is_scalar_int {
                        coerced_args.push(self.construct_dim3_temp(&[arg_op], scope)?);
                    } else {
                        coerced_args.push(self.coerce_op(arg_op, pty));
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
            other => Err(format!("unexpected expression node `{other:?}`")),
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
        if let Some((rty, ptys, _)) = self.ctx.get_func_sig(&mangled).cloned() {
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
        let params = parse_param_list(
            bp_tu.src,
            &bp_tu.tokens,
            &bp_tu.dyck,
            bp.params_paren_tok,
            self.ctx.types,
            &subst,
        )?;
        let param_tys: Vec<TypeId> = params.into_iter().map(|(_, t)| t).collect();
        self.ctx
            .extra_func_sigs
            .insert(mangled.clone(), (ret_ty, param_tys.clone(), bp.exec_space));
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
    }
}

enum VarDeclInit {
    None,
    Expr(usize, usize),
    Dim3Ctor(usize, usize),
}

fn promote_numeric_type(a: TypeId, b: TypeId) -> TypeId {
    if a == b {
        return a;
    }
    if a == HirTypeTable::F32 || b == HirTypeTable::F32 {
        return HirTypeTable::F32;
    }
    if a == HirTypeTable::U64 || b == HirTypeTable::U64 {
        return HirTypeTable::U64;
    }
    if a == HirTypeTable::I64 || b == HirTypeTable::I64 {
        return HirTypeTable::I64;
    }
    if a == HirTypeTable::U32 || b == HirTypeTable::U32 {
        return HirTypeTable::U32;
    }
    HirTypeTable::I32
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
    let param_defs = parse_param_list(src, tokens, dyck, params_paren_tok, ctx.types, type_subst)?;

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
        inline_asms: Vec::new(),
        pending_pre_stmts: Vec::new(),
        ast_parents: Vec::new(),
        ast_is_scope: Vec::new(),
        scope_decls: Vec::new(),
    };

    let root_scope = builder.push_scope(None);
    let mut param_syms = Vec::with_capacity(param_defs.len());
    for (pname, pty) in param_defs {
        param_syms.push(builder.declare_sym(pname, pty, root_scope, true));
    }

    let body_slice = builder.parse_brace_block(body_brace_tok, root_scope)?;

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
    })
}

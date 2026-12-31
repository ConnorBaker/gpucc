//! Clang C11/C++20/CUDA Typed AST -> `gpucc_ir::mir::MirModule` Lowerer & Cross-TU Deduplicator.
//!
//! Bypasses `gpucc-ir` HIR to lower Clang's overload-resolved, type-checked, template-instantiated
//! AST directly into 16-byte columnar `MirInst` records, immediately supporting:
//! - Full C++20 variadic templates, partial class template specialization (`Layout<Shape<...>, Stride<...>>`),
//!   `if constexpr` (with discarded-branch skipping), `constexpr` folding (`ConstantExpr`), `auto`,
//!   namespaces, classes/structs, constructors (`CXXConstructorDecl` + `CXXCtorInitializer`),
//!   instance & static methods (`CXXThisExpr`, `CXXMemberCallExpr`), operator overloading
//!   (`CXXOperatorCallExpr`), lvalue/rvalue references (`T&`, `T&&`), lambdas (`LambdaExpr`),
//!   and single-source CUDA `__global__` / `__device__` kernels (`GpuReadReg`).
//! - **Cross-TU `STB_WEAK` Template Deduplication**: invokes `clang++ -ast-dump=json` in parallel
//!   (`std::thread::scope`) across all TUs in a batch and deduplicates identical `SymLinkage::Weak`
//!   mangled template specializations across TUs so `gpucc-ir`'s MIR optimizer, Pass 5 liveness,
//!   register allocator, and `EM_AARCH64` / `EM_X86_64` / `PTX 8.0` backends compile each unique
//!   template specialization **only once**.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use gpucc_ir::algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_ir::codegen_aarch64::emit_aarch64_elf_parallel;
use gpucc_ir::codegen_ptx::emit_ptx_module_with_arch;
use gpucc_ir::codegen_x86_64::emit_x86_64_elf_parallel;
use gpucc_ir::hir::{ExecSpace, SymLinkage};
use gpucc_ir::layout_euler::{StructLayout, layout_struct};
use gpucc_ir::mir::{
    MirBlock, MirCond, MirExtern, MirFunc, MirInst, MirModule, MirOp, MirStackSlot, MirType,
    NO_VREG, optimize_and_analyze_mir_func,
};
use gpucc_ir::TargetArch;

use crate::clang_invoke::{
    ClangAstConfig, SourceDialect, invoke_clang_ast_json, is_system_or_synthetic_header,
};
use crate::json_arena::{JsonArena, JsonNode, JsonNodeId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RecordId(pub u32);

/// Rich Clang semantic type preserving signedness, references, pointees, arrays, and structs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClangType {
    Void,
    Bool,
    Int { bits: u8, signed: bool },
    Float32,
    /// 64-bit `double`. `MirType` has no `F64`, so this exists for exact `sizeof` / record layout
    /// only: any function whose code would compute with it is rejected before lowering
    /// (`reject_unlowerable_wide_float_uses`).
    Float64,
    /// `long double` / `__float128` (16 bytes on LP64 Linux). Layout only, same as `Float64`.
    LongDouble,
    Ptr(Box<ClangType>),
    Ref(Box<ClangType>),
    Array { elem: Box<ClangType>, len: u32 },
    Record(RecordId),
}

impl ClangType {
    pub fn to_mir_type(&self) -> MirType {
        match self {
            Self::Void => MirType::Void,
            Self::Bool => MirType::I8,
            Self::Int { bits: 8, .. } => MirType::I8,
            Self::Int { bits: 16 | 32, .. } => MirType::I32,
            Self::Int {
                bits: 64,
                signed: true,
            } => MirType::I64,
            Self::Int {
                bits: 64,
                signed: false,
            } => MirType::U64,
            Self::Int { signed: true, .. } => MirType::I32,
            Self::Int { signed: false, .. } => MirType::U64,
            // `Float64` / `LongDouble` never reach codegen (see `reject_unlowerable_wide_float_uses`).
            Self::Float32 | Self::Float64 | Self::LongDouble => MirType::F32,
            Self::Ptr(_) | Self::Ref(_) | Self::Array { .. } | Self::Record(_) => MirType::Ptr,
        }
    }

    pub fn is_unsigned(&self) -> bool {
        match self {
            Self::Bool => true,
            Self::Int { signed, .. } => !*signed,
            Self::Ptr(_) | Self::Ref(_) => true,
            _ => false,
        }
    }

    pub fn is_unsigned_8bit(&self) -> bool {
        matches!(self, Self::Bool | Self::Int { bits: 8, signed: false })
    }

    pub fn is_reference(&self) -> bool {
        matches!(self, Self::Ref(_))
    }

    /// `double` / `long double` (possibly behind a reference): not representable in `MirType`.
    pub fn is_wide_float(&self) -> bool {
        match self {
            Self::Float64 | Self::LongDouble => true,
            Self::Ref(inner) => matches!(**inner, Self::Float64 | Self::LongDouble),
            _ => false,
        }
    }

    /// `short` / `unsigned short` / `[u]int16_t`: held in an `I32` vreg, but 2 bytes in memory.
    pub fn is_16bit_int(&self) -> bool {
        matches!(self, Self::Int { bits: 16, .. })
    }

    pub fn deref_inner(&self) -> ClangType {
        match self {
            Self::Ptr(inner) | Self::Ref(inner) | Self::Array { elem: inner, .. } => {
                (**inner).clone()
            }
            other => other.clone(),
        }
    }

    pub fn byte_size(&self, records: &[RecordInfo]) -> u32 {
        match self {
            Self::Void => 0,
            Self::Bool | Self::Int { bits: 8, .. } => 1,
            Self::Int { bits: 16, .. } => 2,
            Self::Int { bits: 32, .. } | Self::Float32 => 4,
            Self::Int { bits: 64, .. } | Self::Float64 | Self::Ptr(_) | Self::Ref(_) => 8,
            Self::LongDouble => 16,
            Self::Int { .. } => 4,
            Self::Array { elem, len } => elem.byte_size(records).saturating_mul(*len).max(1),
            Self::Record(rid) => records[rid.0 as usize].layout.total_size.max(1),
        }
    }

    pub fn byte_align(&self, records: &[RecordInfo]) -> u32 {
        match self {
            Self::Void | Self::Bool | Self::Int { bits: 8, .. } => 1,
            Self::Int { bits: 16, .. } => 2,
            Self::Int { bits: 32, .. } | Self::Float32 => 4,
            Self::Int { bits: 64, .. } | Self::Float64 | Self::Ptr(_) | Self::Ref(_) => 8,
            Self::LongDouble => 16,
            Self::Int { .. } => 4,
            Self::Array { elem, .. } => elem.byte_align(records).max(1),
            Self::Record(rid) => records[rid.0 as usize].layout.align.max(1),
        }
    }
}

#[derive(Clone, Debug)]
pub struct FieldInfo {
    pub decl_id: String,
    pub name: String,
    pub ty: ClangType,
    pub byte_offset: u32,
}

#[derive(Clone, Debug)]
pub struct CtorInfo {
    pub decl_id: String,
    pub mangled_name: String,
    pub ctor_qual_type: String,
    pub param_count: usize,
    pub is_implicit: bool,
    pub is_copy_or_move: bool,
}

#[derive(Clone, Debug)]
pub struct RecordInfo {
    pub decl_id: String,
    pub name: String,
    pub fields: Vec<FieldInfo>,
    pub layout: StructLayout,
    pub ctors: Vec<CtorInfo>,
    pub is_lambda: bool,
}

#[derive(Clone, Copy, Debug)]
enum ConstVal {
    Int(i64),
    Float(f32),
}

#[derive(Clone, Debug)]
enum LambdaCapture {
    ByRef { field_offset: u32 },
    ByVal { field_offset: u32 },
}

#[derive(Clone, Debug)]
struct FuncSig {
    symbol_name: String,
    ret_ty: ClangType,
    param_tys: Vec<ClangType>,
    is_instance_method: bool,
}

#[derive(Clone, Debug)]
struct FuncCandidate {
    decl_id: String,
    node_id: JsonNodeId,
    symbol_name: String,
    exec_space: ExecSpace,
    linkage: SymLinkage,
    from_system_header: bool,
    is_instance_method: bool,
    is_ctor: bool,
    lambda_captures: HashMap<String, LambdaCapture>,
}

/// Cross-TU `STB_WEAK` template specialization deduplication report across a multi-TU batch.
#[derive(Clone, Debug, Default)]
pub struct BatchDeduplicationStats {
    pub tu_count: usize,
    pub total_weak_instances_seen: usize,
    pub unique_weak_instances_compiled: usize,
    pub deduplicated_weak_instances_skipped: usize,
    pub deduplicated_symbols: Vec<String>,
}

/// Per-TU lowered MIR + deduplication report for multi-TU object compilation.
#[derive(Clone, Debug)]
pub struct BatchMirResult {
    pub per_tu_modules: Vec<(PathBuf, MirModule)>,
    pub stats: BatchDeduplicationStats,
}

struct TuAstIndex {
    source_path: PathBuf,
    dialect: SourceDialect,
    arena: JsonArena,
    records: Vec<RecordInfo>,
    record_by_decl_id: HashMap<String, RecordId>,
    record_by_type_name: HashMap<String, RecordId>,
    typedefs: TypedefIndex,
    field_by_decl_id: HashMap<String, (RecordId, usize)>,
    const_vars_by_id: HashMap<String, ConstVal>,
    func_sigs_by_id: HashMap<String, FuncSig>,
    func_sigs_by_symbol: HashMap<String, FuncSig>,
    candidates: Vec<FuncCandidate>,
}

impl TuAstIndex {
    fn type_env(&self) -> TypeEnv<'_> {
        TypeEnv {
            records: &self.record_by_type_name,
            typedefs: Some(&self.typedefs),
        }
    }

    fn parse_type(&self, qual_type: &str) -> ClangType {
        parse_qual_type_env(qual_type, self.type_env(), 0)
    }
}

#[derive(Clone)]
struct RawRecordDraft {
    decl_id: String,
    qualified_name: String,
    short_name: String,
    node_id: JsonNodeId,
    is_lambda: bool,
}

/// `build_tu_ast_index` walk flag: inside an unnamed `namespace { ... }`.
const SCOPE_ANON_NAMESPACE: u8 = 1;
/// `build_tu_ast_index` walk flag: inside a record or function body (not namespace scope).
const SCOPE_NESTED: u8 = 2;

/// Parse & index a single TU's Clang JSON AST into a `TuAstIndex`.
fn build_tu_ast_index(
    source_path: PathBuf,
    dialect: SourceDialect,
    arena: JsonArena,
) -> Result<TuAstIndex, String> {
    let root = arena.root();
    let mut raw_records: Vec<RawRecordDraft> = Vec::new();
    let mut raw_rec_idx_by_id: HashMap<String, RecordId> = HashMap::new();
    let mut record_type_aliases: Vec<(String, String)> = Vec::new(); // (type_str, decl_id)
    // (func_node, enclosing_rec_decl_id, from_sys, lambda_var_to_field_id, in_anonymous_namespace)
    let mut raw_func_nodes: Vec<(JsonNodeId, Option<String>, bool, HashMap<String, String>, bool)> =
        Vec::new();
    let mut typedefs = TypedefIndex::default();
    let mut constexpr_var_nodes: Vec<JsonNodeId> = Vec::new();
    let mut constexpr_func_bodies: HashMap<String, JsonNodeId> = HashMap::new();

    // Pass 1a: Explicit-stack walk over the entire AST to discover concrete records (including
    // `ClassTemplateSpecializationDecl` and `LambdaExpr` inner `CXXRecordDecl`), `RecordType`
    // canonical `qualType -> decl.id` bindings, `constexpr` globals, and concrete functions/methods!
    // Stack frame: (node_id, namespace_prefix, enclosing_record_decl_id, inherited_is_system, scope_flags)
    let mut last_seen_file = String::new();
    let mut stack: Vec<(JsonNodeId, String, Option<String>, bool, u8)> = Vec::new();
    for &child in arena.inner(root).iter().rev() {
        stack.push((child, String::new(), None, false, 0));
    }

    while let Some((nid, ns_prefix, enc_rec_id, parent_sys, scope_flags)) = stack.pop() {
        if arena.obj_is_empty(nid) {
            continue;
        }
        let kind = arena.kind(nid);

        // Update Clang's stateful `loc.file` / `includedFrom.file` tracker.
        if let Some(f) = extract_node_file(&arena, nid) {
            last_seen_file = f.to_string();
        }
        let is_sys = parent_sys
            || is_system_or_synthetic_header(&last_seen_file)
            || extract_included_from_is_sys(&arena, nid);

        // Harvest `RecordType` `qualType -> decl.id` anywhere in the AST!
        if kind == "RecordType"
            && let Some(qt) = arena.raw_qual_type(nid)
            && let Some(decl_obj) = arena.obj_get(nid, "decl")
            && let Some(did) = arena.obj_str(decl_obj, "id")
        {
            record_type_aliases.push((clean_type_key(qt), did.to_string()));
        }

        // Harvest `CXXThisExpr` `const Foo<...> *` -> enclosing `enc_rec_id`!
        if kind == "CXXThisExpr"
            && let Some(ref r_did) = enc_rec_id
            && let Some(qt) = arena.raw_qual_type(nid)
            && let Some(pointee) = strip_outer_ptr_or_ref(qt)
        {
            record_type_aliases.push((clean_type_key(pointee), r_did.clone()));
        }

        match kind {
            "NamespaceDecl" => {
                let name = arena.obj_str(nid, "name").unwrap_or("");
                let next_ns = if name.is_empty() {
                    ns_prefix.clone()
                } else if ns_prefix.is_empty() {
                    name.to_string()
                } else {
                    format!("{ns_prefix}::{name}")
                };
                // Unnamed `namespace { ... }`: everything inside has internal linkage.
                let next_flags = if name.is_empty() {
                    scope_flags | SCOPE_ANON_NAMESPACE
                } else {
                    scope_flags
                };
                for &ch in arena.inner(nid).iter().rev() {
                    stack.push((ch, next_ns.clone(), None, is_sys, next_flags));
                }
            }
            "TypedefDecl" | "TypeAliasDecl" => {
                if let Some(name) = arena.obj_str(nid, "name")
                    && let Some(underlying) = arena.canonical_qual_type(nid)
                {
                    typedefs.insert(
                        &ns_prefix,
                        name,
                        underlying,
                        scope_flags & SCOPE_NESTED != 0,
                    );
                }
            }
            "LinkageSpecDecl" | "ExportDecl" => {
                for &ch in arena.inner(nid).iter().rev() {
                    stack.push((ch, ns_prefix.clone(), enc_rec_id.clone(), is_sys, scope_flags));
                }
            }
            "ClassTemplatePartialSpecializationDecl" => {
                // Always a dependent pattern; concrete instantiations appear as
                // `ClassTemplateSpecializationDecl` under `ClassTemplateDecl`!
                continue;
            }
            "ClassTemplateDecl" => {
                // Only visit instantiated `ClassTemplateSpecializationDecl` children (skip the dependent pattern `CXXRecordDecl`).
                for &ch in arena.inner(nid).iter().rev() {
                    if arena.kind(ch) == "ClassTemplateSpecializationDecl" {
                        stack.push((ch, ns_prefix.clone(), None, is_sys, scope_flags));
                    }
                }
            }
            "RecordDecl" | "CXXRecordDecl" | "ClassTemplateSpecializationDecl" => {
                // Skip injected class-name `isImplicit: true` self-declarations unless it's a lambda class!
                let is_complete = arena.obj_bool(nid, "completeDefinition").unwrap_or(false);
                let is_implicit = arena.obj_bool(nid, "isImplicit").unwrap_or(false);
                let is_lambda = arena
                    .obj_get(nid, "definitionData")
                    .and_then(|d| arena.obj_bool(d, "isLambda"))
                    .unwrap_or(false);
                if !is_complete || (is_implicit && !is_lambda) {
                    continue;
                }
                let Some(did) = arena.obj_str(nid, "id") else {
                    continue;
                };
                let base_name = arena.obj_str(nid, "name").unwrap_or("");
                let tpl_suffix = format_template_args_suffix(&arena, nid);
                let short_name = if base_name.is_empty() {
                    format!("__anon_record_{did}")
                } else {
                    format!("{base_name}{tpl_suffix}")
                };
                let qualified_name = if ns_prefix.is_empty() || base_name.is_empty() {
                    short_name.clone()
                } else {
                    format!("{ns_prefix}::{short_name}")
                };

                if !raw_rec_idx_by_id.contains_key(did) {
                    let rid = RecordId(raw_records.len() as u32);
                    raw_rec_idx_by_id.insert(did.to_string(), rid);
                    raw_records.push(RawRecordDraft {
                        decl_id: did.to_string(),
                        qualified_name,
                        short_name,
                        node_id: nid,
                        is_lambda,
                    });
                }

                // Also harvest implicit copy/move constructor param type `const MySpec<...> &` -> `did`!
                for &ch in arena.inner(nid) {
                    if arena.kind(ch) == "CXXConstructorDecl"
                        && arena.obj_bool(ch, "isImplicit").unwrap_or(false)
                    {
                        for &pch in arena.inner(ch) {
                            if arena.kind(pch) == "ParmVarDecl"
                                && let Some(pqt) = arena.raw_qual_type(pch)
                                && let Some(inner_t) = strip_outer_ptr_or_ref(pqt)
                            {
                                record_type_aliases.push((clean_type_key(inner_t), did.to_string()));
                            }
                        }
                    }
                }

                for &ch in arena.inner(nid).iter().rev() {
                    let ck = arena.kind(ch);
                    if matches!(
                        ck,
                        "CXXMethodDecl"
                            | "CXXConstructorDecl"
                            | "CXXConversionDecl"
                            | "FunctionTemplateDecl"
                            | "RecordDecl"
                            | "CXXRecordDecl"
                            | "TypedefDecl"
                            | "TypeAliasDecl"
                    ) {
                        stack.push((
                            ch,
                            ns_prefix.clone(),
                            Some(did.to_string()),
                            is_sys,
                            scope_flags | SCOPE_NESTED,
                        ));
                    }
                }
            }
            "FunctionTemplateDecl" => {
                // First `FunctionDecl`/`CXXMethodDecl` without `TemplateInstantiationPattern` is the
                // uninstantiated template pattern; subsequent children WITH `TemplateInstantiationPattern`
                // are Clang's concrete monomorphized specializations!
                for &ch in arena.inner(nid).iter().rev() {
                    let ck = arena.kind(ch);
                    if matches!(ck, "FunctionDecl" | "CXXMethodDecl" | "CXXConstructorDecl")
                        && arena.obj_str(ch, "TemplateInstantiationPattern").is_some()
                    {
                        stack.push((ch, ns_prefix.clone(), enc_rec_id.clone(), is_sys, scope_flags));
                    }
                }
            }
            "FunctionDecl" | "CXXMethodDecl" | "CXXConstructorDecl" | "CXXConversionDecl" => {
                if arena.obj_bool(nid, "isDeleted").unwrap_or(false) {
                    continue;
                }
                if let Some(qt) = arena.raw_qual_type(nid)
                    && qt.contains("<dependent type>")
                {
                    continue;
                }
                if arena.obj_bool(nid, "constexpr").unwrap_or(false)
                    && let Some(did) = arena.obj_str(nid, "id")
                {
                    constexpr_func_bodies.insert(did.to_string(), nid);
                }
                raw_func_nodes.push((
                    nid,
                    enc_rec_id.clone(),
                    is_sys,
                    HashMap::new(),
                    scope_flags & SCOPE_ANON_NAMESPACE != 0,
                ));

                // Scan inside function body for `LambdaExpr`s and nested `RecordType`s!
                for &ch in arena.inner(nid).iter().rev() {
                    stack.push((
                        ch,
                        ns_prefix.clone(),
                        enc_rec_id.clone(),
                        is_sys,
                        scope_flags | SCOPE_NESTED,
                    ));
                }
            }
            "LambdaExpr" => {
                // `LambdaExpr.inner`:
                //   [0]: implicit `CXXRecordDecl` (`isLambda: true`) containing `operator()` + capture `FieldDecl`s
                //   [1..1+K]: capture init expressions (`DeclRefExpr` or `ImplicitCastExpr(LValueToRValue -> DeclRefExpr)`)
                //   [last]: `CompoundStmt`
                let inner = arena.inner(nid);
                if let Some(&rec_node) = inner.first()
                    && arena.kind(rec_node) == "CXXRecordDecl"
                    && let Some(rec_did) = arena.obj_str(rec_node, "id")
                {
                    if let Some(lqt) = arena.raw_qual_type(nid) {
                        record_type_aliases.push((clean_type_key(lqt), rec_did.to_string()));
                    }
                    if !raw_rec_idx_by_id.contains_key(rec_did) {
                        let rid = RecordId(raw_records.len() as u32);
                        raw_rec_idx_by_id.insert(rec_did.to_string(), rid);
                        raw_records.push(RawRecordDraft {
                            decl_id: rec_did.to_string(),
                            qualified_name: format!("__lambda_{rec_did}"),
                            short_name: format!("__lambda_{rec_did}"),
                            node_id: rec_node,
                            is_lambda: true,
                        });
                    }

                    let capture_fields: Vec<JsonNodeId> = arena
                        .inner(rec_node)
                        .iter()
                        .copied()
                        .filter(|&c| arena.kind(c) == "FieldDecl")
                        .collect();
                    let capture_inits: Vec<JsonNodeId> = inner[1..]
                        .iter()
                        .copied()
                        .filter(|&c| arena.kind(c) != "CompoundStmt")
                        .collect();

                    let mut var_to_field_id: HashMap<String, String> = HashMap::new();
                    for (f_node, init_node) in capture_fields.iter().zip(capture_inits.iter()) {
                        if let Some(fid) = arena.obj_str(*f_node, "id")
                            && let Some(outer_vid) = extract_captured_var_decl_id(&arena, *init_node)
                        {
                            var_to_field_id.insert(outer_vid, fid.to_string());
                        }
                    }

                    for &rch in arena.inner(rec_node) {
                        if arena.kind(rch) == "CXXMethodDecl"
                            && arena.obj_str(rch, "name") == Some("operator()")
                        {
                            raw_func_nodes.push((
                                rch,
                                Some(rec_did.to_string()),
                                is_sys,
                                var_to_field_id.clone(),
                                scope_flags & SCOPE_ANON_NAMESPACE != 0,
                            ));
                        }
                    }
                }
                for &ch in inner.iter().skip(1).rev() {
                    stack.push((ch, ns_prefix.clone(), enc_rec_id.clone(), is_sys, scope_flags));
                }
            }
            "VarDecl" => {
                if enc_rec_id.is_none()
                    && (arena.obj_bool(nid, "constexpr").unwrap_or(false)
                        || arena
                            .raw_qual_type(nid)
                            .map(|q| q.starts_with("const "))
                            .unwrap_or(false))
                {
                    constexpr_var_nodes.push(nid);
                }
                for &ch in arena.inner(nid).iter().rev() {
                    stack.push((ch, ns_prefix.clone(), enc_rec_id.clone(), is_sys, scope_flags));
                }
            }
            _ => {
                for &ch in arena.inner(nid).iter().rev() {
                    stack.push((ch, ns_prefix.clone(), enc_rec_id.clone(), is_sys, scope_flags));
                }
            }
        }
    }

    // Build `record_by_type_name` lookup table from both formatted names and AST `RecordType` aliases.
    let mut record_by_type_name: HashMap<String, RecordId> = HashMap::new();
    for (idx, draft) in raw_records.iter().enumerate() {
        let rid = RecordId(idx as u32);
        record_by_type_name.insert(clean_type_key(&draft.qualified_name), rid);
        record_by_type_name
            .entry(clean_type_key(&draft.short_name))
            .or_insert(rid);
    }
    for (alias_key, did) in record_type_aliases {
        if let Some(&rid) = raw_rec_idx_by_id.get(&did) {
            record_by_type_name.insert(alias_key, rid);
        }
    }

    macro_rules! type_env {
        () => {
            TypeEnv {
                records: &record_by_type_name,
                typedefs: Some(&typedefs),
            }
        };
    }

    // Pass 1b: Resolve struct/class field types & compute exact `StructLayout` iteratively
    // (supporting nested struct fields regardless of declaration order).
    let num_recs = raw_records.len();
    let mut records: Vec<RecordInfo> = raw_records
        .iter()
        .map(|d| RecordInfo {
            decl_id: d.decl_id.clone(),
            name: d.qualified_name.clone(),
            fields: Vec::new(),
            layout: StructLayout {
                field_offsets: Vec::new(),
                raw_size: 1,
                total_size: 1,
                align: 1,
            },
            ctors: Vec::new(),
            is_lambda: d.is_lambda,
        })
        .collect();

    // Parse field types for every record first.
    let mut raw_field_lists: Vec<Vec<(String, String, ClangType)>> = Vec::with_capacity(num_recs);
    for draft in &raw_records {
        let mut f_list = Vec::new();
        for &ch in arena.inner(draft.node_id) {
            if arena.kind(ch) == "FieldDecl" {
                let fid = arena.obj_str(ch, "id").unwrap_or("").to_string();
                let fname = arena.obj_str(ch, "name").unwrap_or("").to_string();
                let qt = arena
                    .canonical_qual_type(ch)
                    .or_else(|| arena.raw_qual_type(ch))
                    .unwrap_or("int");
                let fty = parse_qual_type_env(qt, type_env!(), 0);
                f_list.push((fid, fname, fty));
            }
        }
        raw_field_lists.push(f_list);
    }

    // Multi-round layout convergence (handles nested value structs A containing B).
    for _round in 0..4 {
        for r_idx in 0..num_recs {
            let f_list = &raw_field_lists[r_idx];
            if f_list.is_empty() {
                // Standard C++ empty struct/class/lambda has `sizeof == 1, alignof == 1`.
                records[r_idx].layout = StructLayout {
                    field_offsets: Vec::new(),
                    raw_size: 1,
                    total_size: 1,
                    align: 1,
                };
            } else {
                let align_sizes: Vec<(u32, u32)> = f_list
                    .iter()
                    .map(|(_, _, ty)| (ty.byte_align(&records), ty.byte_size(&records)))
                    .collect();
                records[r_idx].layout = layout_struct(&align_sizes, &SequentialBackend);
            }
        }
    }

    let mut field_by_decl_id: HashMap<String, (RecordId, usize)> = HashMap::new();
    for (r_idx, f_list) in raw_field_lists.into_iter().enumerate() {
        let rid = RecordId(r_idx as u32);
        let offsets = records[r_idx].layout.field_offsets.clone();
        let mut fields = Vec::with_capacity(f_list.len());
        for (f_idx, (fid, fname, fty)) in f_list.into_iter().enumerate() {
            let byte_offset = offsets.get(f_idx).copied().unwrap_or(0);
            if !fid.is_empty() {
                field_by_decl_id.insert(fid.clone(), (rid, f_idx));
            }
            fields.push(FieldInfo {
                decl_id: fid,
                name: fname,
                ty: fty,
                byte_offset,
            });
        }
        records[r_idx].fields = fields;

        // Collect constructors on this record.
        let r_node = raw_records[r_idx].node_id;
        for &ch in arena.inner(r_node) {
            if arena.kind(ch) == "CXXConstructorDecl"
                && !arena.obj_bool(ch, "isDeleted").unwrap_or(false)
            {
                let cid = arena.obj_str(ch, "id").unwrap_or("").to_string();
                let mangled = arena.obj_str(ch, "mangledName").unwrap_or("").to_string();
                let cqt = arena.raw_qual_type(ch).unwrap_or("").to_string();
                let is_implicit = arena.obj_bool(ch, "isImplicit").unwrap_or(false)
                    || (arena.obj_str(ch, "explicitlyDefaulted").is_some()
                        && !node_has_child_kind(&arena, ch, "CompoundStmt"));
                let params: Vec<JsonNodeId> = arena
                    .inner(ch)
                    .iter()
                    .copied()
                    .filter(|&p| arena.kind(p) == "ParmVarDecl")
                    .collect();
                let is_copy_or_move = params.len() == 1
                    && arena
                        .raw_qual_type(params[0])
                        .and_then(strip_outer_ptr_or_ref)
                        .map(|inner| record_by_type_name.get(&clean_type_key(inner)) == Some(&rid))
                        .unwrap_or(false);
                records[r_idx].ctors.push(CtorInfo {
                    decl_id: cid,
                    mangled_name: mangled,
                    ctor_qual_type: cqt,
                    param_count: params.len(),
                    is_implicit,
                    is_copy_or_move,
                });
            }
        }
    }

    // Pass 1c: Evaluate `constexpr` / `const` global constants (`constexpr int kTile = ...`).
    let mut const_vars_by_id: HashMap<String, ConstVal> = HashMap::new();
    for vnode in constexpr_var_nodes {
        if let Some(vid) = arena.obj_str(vnode, "id")
            && let Some(&init_expr) = arena.inner(vnode).last()
            && let Some(cv) = eval_constexpr_ast(
                &arena,
                init_expr,
                &const_vars_by_id,
                &constexpr_func_bodies,
                &HashMap::new(),
                0,
            )
        {
            let cv = match cv {
                ConstVal::Int(i) => {
                    ConstVal::Int(wrap_const_int(i, const_node_type(&arena, vnode).as_ref()))
                }
                other => other,
            };
            const_vars_by_id.insert(vid.to_string(), cv);
        }
    }

    // Pass 1d: Register function signatures and lowerable function definition candidates.
    let mut func_sigs_by_id: HashMap<String, FuncSig> = HashMap::new();
    let mut func_sigs_by_symbol: HashMap<String, FuncSig> = HashMap::new();
    let mut all_def_candidates: Vec<FuncCandidate> = Vec::new();
    let mut seen_def_ids: HashSet<String> = HashSet::new();

    for (fnode, enc_rec_did, is_sys, lambda_var_to_fid, in_anon_ns) in raw_func_nodes {
        let fkind = arena.kind(fnode);
        let fid = arena.obj_str(fnode, "id").unwrap_or("").to_string();
        let raw_name = arena.obj_str(fnode, "name").unwrap_or("");
        let symbol_name = arena
            .obj_str(fnode, "mangledName")
            .unwrap_or(raw_name)
            .to_string();
        if symbol_name.is_empty() {
            continue;
        }

        let enclosing_record = enc_rec_did
            .as_ref()
            .and_then(|did| raw_rec_idx_by_id.get(did).copied());
        let is_ctor = fkind == "CXXConstructorDecl";
        let is_static_method = arena.obj_str(fnode, "storageClass") == Some("static");
        let is_instance_method =
            enclosing_record.is_some() && (is_ctor || fkind != "FunctionDecl") && !is_static_method;

        let ret_ty = if is_ctor {
            ClangType::Void
        } else {
            extract_function_return_type(&arena, fnode, type_env!())
        };

        let mut param_tys = Vec::new();
        if let Some(rid) = enclosing_record
            && is_instance_method
        {
            param_tys.push(ClangType::Ptr(Box::new(ClangType::Record(rid))));
        }
        for &ch in arena.inner(fnode) {
            if arena.kind(ch) == "ParmVarDecl" {
                let pqt = arena
                    .canonical_qual_type(ch)
                    .or_else(|| arena.raw_qual_type(ch))
                    .unwrap_or("int");
                param_tys.push(parse_qual_type_env(pqt, type_env!(), 0));
            }
        }

        let sig = FuncSig {
            symbol_name: symbol_name.clone(),
            ret_ty,
            param_tys,
            is_instance_method,
        };
        if !fid.is_empty() {
            func_sigs_by_id.insert(fid.clone(), sig.clone());
        }
        func_sigs_by_symbol
            .entry(symbol_name.clone())
            .or_insert(sig);

        let has_body = node_has_child_kind(&arena, fnode, "CompoundStmt");
        let is_implicit_ctor = is_ctor && arena.obj_bool(fnode, "isImplicit").unwrap_or(false);
        if is_implicit_ctor || !has_body || (!fid.is_empty() && !seen_def_ids.insert(fid.clone())) {
            continue;
        }

        let exec_space = detect_cuda_exec_space(&arena, fnode);
        // Filter by Host vs CUDA Device compilation pass!
        match dialect {
            SourceDialect::CudaDevice => {
                if !matches!(
                    exec_space,
                    ExecSpace::GlobalKernel | ExecSpace::Device | ExecSpace::HostDevice
                ) {
                    continue;
                }
            }
            SourceDialect::CudaHost => {
                if !matches!(exec_space, ExecSpace::Host | ExecSpace::HostDevice) {
                    continue;
                }
            }
            SourceDialect::C11 | SourceDialect::Cpp20 => {}
        }

        let linkage = classify_symbol_linkage(
            &arena,
            fnode,
            enclosing_record,
            &records,
            dialect,
            in_anon_ns,
        );

        let mut lambda_captures = HashMap::new();
        if let Some(rid) = enclosing_record
            && records[rid.0 as usize].is_lambda
        {
            for (outer_vid, field_did) in lambda_var_to_fid {
                if let Some(&(_, f_idx)) = field_by_decl_id.get(&field_did) {
                    let finfo = &records[rid.0 as usize].fields[f_idx];
                    let cap = if finfo.ty.is_reference() {
                        LambdaCapture::ByRef {
                            field_offset: finfo.byte_offset,
                        }
                    } else {
                        LambdaCapture::ByVal {
                            field_offset: finfo.byte_offset,
                        }
                    };
                    lambda_captures.insert(outer_vid, cap);
                }
            }
        }

        all_def_candidates.push(FuncCandidate {
            decl_id: fid,
            node_id: fnode,
            symbol_name,
            exec_space,
            linkage,
            from_system_header: is_sys,
            is_instance_method,
            is_ctor,
            lambda_captures,
        });
    }

    // Pass 1e: Transitive reachability filter for system-header & CUDA device functions:
    // - Keep ALL user-file definitions (in host/C/C++ mode, or `__global__`/`__device__` in CUDA device mode).
    // - Keep any system-header / `__host__ __device__` helper ONLY if transitively referenced from a root!
    let cand_by_id: HashMap<String, usize> = all_def_candidates
        .iter()
        .enumerate()
        .filter_map(|(i, c)| (!c.decl_id.is_empty()).then(|| (c.decl_id.clone(), i)))
        .collect();
    let cand_by_sym: HashMap<String, usize> = all_def_candidates
        .iter()
        .enumerate()
        .map(|(i, c)| (c.symbol_name.clone(), i))
        .collect();

    let mut kept_indices: HashSet<usize> = HashSet::new();
    let mut worklist: Vec<usize> = Vec::new();
    for (idx, c) in all_def_candidates.iter().enumerate() {
        let is_root = if dialect == SourceDialect::CudaDevice {
            !c.from_system_header
                && matches!(c.exec_space, ExecSpace::GlobalKernel | ExecSpace::Device)
        } else {
            !c.from_system_header
        };
        if is_root {
            kept_indices.insert(idx);
            worklist.push(idx);
        }
    }

    while let Some(c_idx) = worklist.pop() {
        let (ref_ids, ref_syms) = collect_referenced_callees(
            &arena,
            all_def_candidates[c_idx].node_id,
            type_env!(),
            &records,
        );
        for rid in ref_ids {
            if let Some(&target_idx) = cand_by_id.get(&rid)
                && kept_indices.insert(target_idx)
            {
                worklist.push(target_idx);
            }
        }
        for rsym in ref_syms {
            if let Some(&target_idx) = cand_by_sym.get(&rsym)
                && kept_indices.insert(target_idx)
            {
                worklist.push(target_idx);
            }
        }
    }

    let candidates: Vec<FuncCandidate> = all_def_candidates
        .into_iter()
        .enumerate()
        .filter_map(|(i, c)| kept_indices.contains(&i).then_some(c))
        .collect();

    Ok(TuAstIndex {
        source_path,
        dialect,
        arena,
        records,
        record_by_decl_id: raw_rec_idx_by_id,
        record_by_type_name,
        typedefs,
        field_by_decl_id,
        const_vars_by_id,
        func_sigs_by_id,
        func_sigs_by_symbol,
        candidates,
    })
}

/// Lower a single translation unit via unwrapped Clang `-ast-dump=json` directly into `MirModule`.
pub fn lower_file_to_mir(
    source_path: &std::path::Path,
    dialect: SourceDialect,
    cfg: &ClangAstConfig,
) -> Result<MirModule, String> {
    let batch = lower_batch_to_per_tu_mir(&[source_path.to_path_buf()], Some(dialect), cfg)?;
    Ok(batch
        .per_tu_modules
        .into_iter()
        .next()
        .map(|(_, m)| m)
        .unwrap_or(MirModule {
            funcs: Vec::new(),
            externs: Vec::new(),
            rodata_strings: Vec::new(),
            globals: Vec::new(),
            const_vars: Vec::new(),
            init_array_funcs: Vec::new(),
            embedded_fatbin: None,
        }))
}

/// Parallel multi-TU Clang AST -> MIR lowerer with **Cross-TU `STB_WEAK` Template Deduplication**.
///
/// 1. Invokes unwrapped `clang++ -Xclang -ast-dump=json` + `JsonArena::parse` + AST indexing in
///    parallel across all TUs (`std::thread::scope`).
/// 2. Deduplicates identical `SymLinkage::Weak` mangled symbols (instantiated C++20 function
///    templates, partial class template specialization methods/constructors, inline/`constexpr`
///    functions) across the batch so each unique specialization is lowered, optimized, liveness-analyzed,
///    and codegen'd **at most once**.
pub fn lower_batch_to_per_tu_mir(
    sources: &[PathBuf],
    explicit_dialect: Option<SourceDialect>,
    cfg: &ClangAstConfig,
) -> Result<BatchMirResult, String> {
    if sources.is_empty() {
        return Ok(BatchMirResult {
            per_tu_modules: Vec::new(),
            stats: BatchDeduplicationStats::default(),
        });
    }

    // Phase 1: Parallel Clang AST frontend + zero-copy `JsonArena` parse + AST indexing per TU!
    let indexed_tus: Vec<TuAstIndex> = std::thread::scope(|s| {
        let handles: Vec<_> = sources
            .iter()
            .map(|sp| {
                let path_cl = sp.clone();
                let dialect = explicit_dialect
                    .or(cfg.forced_dialect)
                    .unwrap_or_else(|| SourceDialect::detect_for_path(&path_cl, false));
                s.spawn(move || {
                    let arena = invoke_clang_ast_json(&path_cl, dialect, cfg)?;
                    build_tu_ast_index(path_cl, dialect, arena)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("Clang AST worker thread panicked"))
            .collect::<Result<Vec<_>, String>>()
    })?;

    // Phase 2: Deterministic Cross-TU `STB_WEAK` Template & Inline Specialization Deduplication!
    let mut stats = BatchDeduplicationStats {
        tu_count: indexed_tus.len(),
        ..BatchDeduplicationStats::default()
    };
    // Keyed on `(mangled symbol, AST body fingerprint)`: only definitions Clang parsed to the same
    // tree are collapsed. An ODR- or flag-divergent body under the same name stays in its own TU's
    // object as `STB_WEAK`, exactly as it would with separately compiled `.o` files.
    let mut claimed_weak_symbols: HashSet<(String, u64)> = HashSet::new();
    let mut dedup_sym_set: HashSet<String> = HashSet::new();
    let mut per_tu_active_candidates: Vec<Vec<FuncCandidate>> =
        Vec::with_capacity(indexed_tus.len());

    for tu in &indexed_tus {
        let mut kept = Vec::with_capacity(tu.candidates.len());
        // Deduplicate within the TU as well as across earlier TUs in the batch.
        let mut tu_local_strong: HashSet<String> = HashSet::new();
        let mut tu_local_weak: HashSet<String> = HashSet::new();
        for cand in &tu.candidates {
            if cand.linkage == SymLinkage::Weak {
                stats.total_weak_instances_seen += 1;
                // One definition per symbol within a TU's object, always.
                let first_in_tu = tu_local_weak.insert(cand.symbol_name.clone());
                // Across TUs only in whole-program mode: with `cross_tu_weak_dedup` off (`-c`),
                // every relocatable object keeps its own copy and stays self-contained.
                let keep = first_in_tu
                    && (!cfg.cross_tu_weak_dedup
                        || claimed_weak_symbols.insert((
                            cand.symbol_name.clone(),
                            ast_body_fingerprint(&tu.arena, cand.node_id),
                        )));
                if keep {
                    stats.unique_weak_instances_compiled += 1;
                    kept.push(cand.clone());
                } else {
                    stats.deduplicated_weak_instances_skipped += 1;
                    if dedup_sym_set.insert(cand.symbol_name.clone()) {
                        stats.deduplicated_symbols.push(cand.symbol_name.clone());
                    }
                }
            } else if tu_local_strong.insert(cand.symbol_name.clone()) {
                kept.push(cand.clone());
            }
        }
        per_tu_active_candidates.push(kept);
    }

    // Phase 3: Parallel per-TU MIR lowering + `-O2` MIR constant/copy/strength optimizer + Pass 5 liveness!
    let per_tu_modules: Vec<(PathBuf, MirModule)> = std::thread::scope(|s| {
        let handles: Vec<_> = indexed_tus
            .iter()
            .zip(per_tu_active_candidates.iter())
            .map(|(tu, active_cands)| {
                s.spawn(move || {
                    let mir = lower_tu_candidates_to_mir(tu, active_cands)?;
                    Ok((tu.source_path.clone(), mir))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("MIR lowering worker thread panicked"))
            .collect::<Result<Vec<_>, String>>()
    })?;

    Ok(BatchMirResult {
        per_tu_modules,
        stats,
    })
}

/// Compile a multi-TU batch in parallel to per-TU target ELF64 `.o` artifacts (`EM_AARCH64` or `EM_X86_64`)
/// or `PTX 8.0` assembly (`TargetArch::Ptx`).
pub fn compile_batch_to_artifacts(
    sources: &[PathBuf],
    target: TargetArch,
    freestanding: bool,
    cfg: &ClangAstConfig,
) -> Result<(Vec<(PathBuf, Vec<u8>)>, BatchDeduplicationStats), String> {
    let explicit_dialect = if target == TargetArch::Ptx {
        Some(SourceDialect::CudaDevice)
    } else {
        None
    };
    let batch = lower_batch_to_per_tu_mir(sources, explicit_dialect, cfg)?;
    let gpu_arch = if cfg.cuda_gpu_arch.is_empty() {
        "sm_90".to_string()
    } else {
        cfg.cuda_gpu_arch.clone()
    };

    let artifacts: Vec<(PathBuf, Vec<u8>)> = std::thread::scope(|s| {
        let handles: Vec<_> = batch
            .per_tu_modules
            .iter()
            .map(|(path, mir)| {
                let arch_str = gpu_arch.clone();
                s.spawn(move || {
                    let be = ParallelCpuBackend::default();
                    let has_main = mir.funcs.iter().any(|f| f.name == "main");
                    let bytes = emit_mir_for_target(
                        mir,
                        target,
                        freestanding && has_main,
                        &arch_str,
                        &be,
                    )?;
                    Ok((path.clone(), bytes))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("codegen worker thread panicked"))
            .collect::<Result<Vec<_>, String>>()
    })?;

    Ok((artifacts, batch.stats))
}

/// Emit target bytes (`EM_AARCH64` ELF `.o`, `EM_X86_64` ELF `.o`, or `PTX 8.0`) from a `MirModule`.
pub fn emit_mir_for_target(
    module: &MirModule,
    target: TargetArch,
    freestanding: bool,
    gpu_arch: &str,
    backend: &ParallelCpuBackend,
) -> Result<Vec<u8>, String> {
    match target {
        TargetArch::AArch64 => emit_aarch64_elf_parallel(module, freestanding, backend),
        TargetArch::X86_64 => emit_x86_64_elf_parallel(module, freestanding, backend),
        TargetArch::Ptx => emit_ptx_module_with_arch(module, gpu_arch).map(String::into_bytes),
    }
}

fn lower_tu_candidates_to_mir(
    tu: &TuAstIndex,
    active_cands: &[FuncCandidate],
) -> Result<MirModule, String> {
    let mut rodata_strings: Vec<String> = Vec::new();
    let mut rodata_map: HashMap<String, u32> = HashMap::new();
    let mut funcs: Vec<MirFunc> = Vec::with_capacity(active_cands.len());
    let mut defined_names: HashSet<String> =
        active_cands.iter().map(|c| c.symbol_name.clone()).collect();
    let mut referenced_callees: Vec<String> = Vec::new();

    for cand in active_cands {
        let mut mf = lower_single_func_candidate(
            tu,
            cand,
            &mut rodata_strings,
            &mut rodata_map,
        )?;
        optimize_and_analyze_mir_func(&mut mf, &SequentialBackend);
        for callee in &mf.call_symbols {
            referenced_callees.push(callee.clone());
        }
        defined_names.insert(mf.name.clone());
        funcs.push(mf);
    }

    let mut externs: Vec<MirExtern> = Vec::new();
    let mut seen_ext: HashSet<String> = HashSet::new();
    if tu.dialect != SourceDialect::CudaDevice {
        for callee in referenced_callees {
            if !defined_names.contains(&callee) && seen_ext.insert(callee.clone()) {
                let (ret_ty, param_tys) = if let Some(sig) = tu.func_sigs_by_symbol.get(&callee) {
                    let r = abi_return_mir_type(&sig.ret_ty, &tu.records);
                    let mut ps = Vec::new();
                    for p in &sig.param_tys {
                        append_abi_param_mir_types(p, &tu.records, &mut ps);
                    }
                    (r, ps)
                } else {
                    (MirType::I64, Vec::new())
                };
                externs.push(MirExtern {
                    name: callee,
                    exec_space: ExecSpace::Host,
                    ret_ty,
                    param_tys,
                    param_struct_layouts: Vec::new(),
                    variadic: false,
                });
            }
        }
    }

    Ok(MirModule {
        funcs,
        externs,
        rodata_strings,
        globals: Vec::new(),
        const_vars: Vec::new(),
        init_array_funcs: Vec::new(),
        embedded_fatbin: None,
    })
}

// ============================================================================
// Per-Function Clang AST -> Columnar `MirFunc` Structured CFG Builder
// ============================================================================

#[derive(Clone, Debug)]
enum VarStorage {
    /// Pure register scalar or pointer (or reference pointer `Ptr` when `ty.is_reference()`).
    VReg { vreg: u32, ty: ClangType },
    /// Stack-allocated local (`StackSlot` index): structs, arrays, and address-taken scalars.
    Slot { slot: u32, ty: ClangType },
}

#[derive(Clone, Copy)]
struct LoopTargets {
    continue_bb: usize,
    break_bb: usize,
}

struct AstFuncBuilder<'a> {
    tu: &'a TuAstIndex,
    cand: &'a FuncCandidate,
    rodata_strings: &'a mut Vec<String>,
    rodata_map: &'a mut HashMap<String, u32>,
    ret_clang_ty: ClangType,
    ret_mir_ty: MirType,
    this_vreg: Option<u32>,
    vreg_types: Vec<MirType>,
    stack_slots: Vec<MirStackSlot>,
    vars_by_id: HashMap<String, VarStorage>,
    address_taken_ids: HashSet<String>,
    blocks_insts: Vec<Vec<MirInst>>,
    cur_bb: usize,
    loop_stack: Vec<LoopTargets>,
    call_symbols: Vec<String>,
    call_sym_map: HashMap<String, u32>,
}

fn lower_single_func_candidate(
    tu: &TuAstIndex,
    cand: &FuncCandidate,
    rodata_strings: &mut Vec<String>,
    rodata_map: &mut HashMap<String, u32>,
) -> Result<MirFunc, String> {
    let arena = &tu.arena;
    let fnode = cand.node_id;

    let ret_clang_ty = if cand.is_ctor {
        ClangType::Void
    } else {
        extract_function_return_type(arena, fnode, tu.type_env())
    };
    reject_unlowerable_wide_float_uses(tu, cand, &ret_clang_ty)?;
    let abi_context = format!("defining `{}`", cand.symbol_name);
    check_by_value_record_abi(tu, &ret_clang_ty, true, &abi_context)?;
    let ret_mir_ty = abi_return_mir_type(&ret_clang_ty, &tu.records);

    let address_taken_ids = prescan_address_taken_locals(arena, fnode);

    let mut b = AstFuncBuilder {
        tu,
        cand,
        rodata_strings,
        rodata_map,
        ret_clang_ty: ret_clang_ty.clone(),
        ret_mir_ty,
        this_vreg: None,
        vreg_types: Vec::new(),
        stack_slots: Vec::new(),
        vars_by_id: HashMap::new(),
        address_taken_ids,
        blocks_insts: vec![Vec::new()],
        cur_bb: 0,
        loop_stack: Vec::new(),
        call_symbols: Vec::new(),
        call_sym_map: HashMap::new(),
    };

    let mut param_tys: Vec<MirType> = Vec::new();
    let mut param_struct_layouts: Vec<Option<(u32, u32)>> = Vec::new();
    // Register-held 16-bit parameters: (vreg, signed). AAPCS64 leaves bits 16..31 of a `short`
    // argument unspecified, so they are brought into register form once all `Param`s are read.
    let mut narrow16_params: Vec<(u32, bool)> = Vec::new();

    // 1. Implicit `this` pointer parameter 0 for non-static C++ methods & constructors!
    if cand.is_instance_method {
        let tv = b.new_vreg(MirType::Ptr);
        let p_idx = param_tys.len() as u32;
        param_tys.push(MirType::Ptr);
        param_struct_layouts.push(None);
        b.emit(MirInst {
            op: MirOp::Param,
            ty: MirType::Ptr,
            aux: 0,
            dst: tv,
            src0: p_idx,
            src1: 0,
        });
        b.this_vreg = Some(tv);
    }

    // 2. Explicit `ParmVarDecl` parameters!
    for &ch in arena.inner(fnode) {
        if arena.kind(ch) != "ParmVarDecl" {
            continue;
        }
        let pid = arena.obj_str(ch, "id").unwrap_or("").to_string();
        let pqt = arena
            .canonical_qual_type(ch)
            .or_else(|| arena.raw_qual_type(ch))
            .unwrap_or("int");
        let p_cty = tu.parse_type(pqt);
        let p_idx = param_tys.len();

        if let ClangType::Record(rid) = &p_cty {
            check_by_value_record_abi(tu, &p_cty, false, &abi_context)?;
            let sz = tu.records[rid.0 as usize].layout.total_size.max(1);
            let al = tu.records[rid.0 as usize].layout.align.max(1);
            param_tys.push(MirType::Ptr);
            param_struct_layouts.push(Some((sz, al)));
            let slot = b.alloc_stack_slot(sz, al);
            let dst_addr = b.emit_stack_addr(slot);
            b.emit(MirInst {
                op: MirOp::ParamStructCopy,
                ty: MirType::Ptr,
                aux: p_idx as u16,
                dst: NO_VREG,
                src0: dst_addr,
                src1: sz,
            });
            if !pid.is_empty() {
                b.vars_by_id.insert(
                    pid,
                    VarStorage::Slot {
                        slot,
                        ty: p_cty.clone(),
                    },
                );
            }
        } else {
            let mty = p_cty.to_mir_type();
            param_tys.push(mty);
            param_struct_layouts.push(None);
            let incoming = b.new_vreg(mty);
            b.emit(MirInst {
                op: MirOp::Param,
                ty: mty,
                aux: 0,
                dst: incoming,
                src0: p_idx as u32,
                src1: 0,
            });
            if !pid.is_empty() {
                if !p_cty.is_reference() && b.address_taken_ids.contains(&pid) {
                    let slot =
                        b.alloc_stack_slot(p_cty.byte_size(&tu.records), p_cty.byte_align(&tu.records));
                    let addr = b.emit_stack_addr(slot);
                    b.emit_scalar_store(addr, &p_cty, incoming);
                    b.vars_by_id
                        .insert(pid, VarStorage::Slot { slot, ty: p_cty });
                } else {
                    if let ClangType::Int { bits: 16, signed } = &p_cty {
                        narrow16_params.push((incoming, *signed));
                    }
                    b.vars_by_id.insert(
                        pid,
                        VarStorage::VReg {
                            vreg: incoming,
                            ty: p_cty,
                        },
                    );
                }
            }
        }
    }
    for (vreg, signed) in narrow16_params {
        let normalized = b.emit_normalize_16(vreg, signed);
        b.emit(MirInst {
            op: MirOp::Copy,
            ty: MirType::I32,
            aux: 0,
            dst: vreg,
            src0: normalized,
            src1: 0,
        });
    }

    // 3. Lower `CXXCtorInitializer`s (for `CXXConstructorDecl`) before the `CompoundStmt` body!
    if cand.is_ctor
        && let Some(this_ptr) = b.this_vreg
    {
        for &ch in arena.inner(fnode) {
            if arena.kind(ch) == "CXXCtorInitializer" {
                b.lower_ctor_initializer(this_ptr, ch)?;
            }
        }
    }

    // 4. Lower function body (`CompoundStmt`)!
    for &ch in arena.inner(fnode) {
        if arena.kind(ch) == "CompoundStmt" {
            b.lower_stmt(ch)?;
        }
    }

    // 5. Ensure final block is cleanly terminated (`main` implicitly returns `0` in C99/C++!).
    if !b.is_cur_terminated() {
        let rv = if ret_mir_ty == MirType::Void {
            NO_VREG
        } else if ret_mir_ty == MirType::F32 {
            let z = b.new_vreg(MirType::F32);
            b.emit(MirInst {
                op: MirOp::ConstF32,
                ty: MirType::F32,
                aux: 0,
                dst: z,
                src0: 0.0f32.to_bits(),
                src1: 0,
            });
            z
        } else {
            let z = b.new_vreg(ret_mir_ty);
            b.emit(MirInst::const_int(z, ret_mir_ty, 0));
            z
        };
        b.emit(MirInst {
            op: MirOp::Ret,
            ty: ret_mir_ty,
            aux: 0,
            dst: NO_VREG,
            src0: rv,
            src1: 0,
        });
    }

    // Also terminate any unreachable dead basic blocks that might have been created after an early return.
    for bb_idx in 0..b.blocks_insts.len() {
        let terminated = b.blocks_insts[bb_idx]
            .last()
            .map(|i| i.is_terminator())
            .unwrap_or(false);
        if !terminated {
            let rv = if ret_mir_ty == MirType::Void {
                NO_VREG
            } else {
                let z = b.vreg_types.len() as u32;
                b.vreg_types.push(ret_mir_ty);
                b.blocks_insts[bb_idx].push(MirInst::const_int(z, ret_mir_ty, 0));
                z
            };
            b.blocks_insts[bb_idx].push(MirInst {
                op: MirOp::Ret,
                ty: ret_mir_ty,
                aux: 0,
                dst: NO_VREG,
                src0: rv,
                src1: 0,
            });
        }
    }

    Ok(flatten_mir_func(
        cand.symbol_name.clone(),
        cand.exec_space,
        cand.linkage,
        ret_mir_ty,
        param_tys,
        param_struct_layouts,
        b.vreg_types,
        b.stack_slots,
        b.blocks_insts,
        b.call_symbols,
    ))
}

impl<'a> AstFuncBuilder<'a> {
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

    fn alloc_stack_slot(&mut self, size: u32, align: u32) -> u32 {
        let id = self.stack_slots.len() as u32;
        self.stack_slots.push(MirStackSlot {
            size: size.max(1),
            align: align.max(1),
        });
        id
    }

    fn emit_stack_addr(&mut self, slot: u32) -> u32 {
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

    fn is_cur_terminated(&self) -> bool {
        self.blocks_insts[self.cur_bb]
            .last()
            .map(|i| i.is_terminator())
            .unwrap_or(false)
    }

    fn emit(&mut self, mut inst: MirInst) {
        if self.is_cur_terminated() {
            return;
        }
        // Every `I32` constant is kept in the one canonical form `mir.rs` itself produces when it
        // folds 32-bit arithmetic: the 32-bit pattern sign-extended to `i64`. `0xFFFFFFFFU`
        // arrives from Clang as `4294967295`; left like that, the optimizer's 64-bit constant
        // comparisons would rank it *below* a folded `0U - 2U` (`-2`), and `(int32_t)0xFFFFFFFFU`
        // would compare as positive.
        if inst.op == MirOp::ConstInt && inst.ty == MirType::I32 {
            let canonical = i64::from(inst.const_int_val() as i32);
            inst = MirInst::const_int(inst.dst, MirType::I32, canonical);
        }
        self.blocks_insts[self.cur_bb].push(inst);
    }

    fn intern_callee(&mut self, sym: &str) -> u32 {
        if let Some(&id) = self.call_sym_map.get(sym) {
            return id;
        }
        let id = self.call_symbols.len() as u32;
        self.call_symbols.push(sym.to_string());
        self.call_sym_map.insert(sym.to_string(), id);
        id
    }

    fn intern_rodata_string(&mut self, content: &str) -> u32 {
        if let Some(&id) = self.rodata_map.get(content) {
            return id;
        }
        let id = self.rodata_strings.len() as u32;
        self.rodata_strings.push(content.to_string());
        self.rodata_map.insert(content.to_string(), id);
        id
    }

    fn expr_clang_type(&self, nid: JsonNodeId) -> ClangType {
        let qt = self
            .tu
            .arena
            .canonical_qual_type(nid)
            .or_else(|| self.tu.arena.raw_qual_type(nid))
            .unwrap_or("int");
        self.tu.parse_type(qt)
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

    fn emit_zero_fill(&mut self, dst_ptr: u32, size: u32, align: u32) {
        let mut off = 0u32;
        if align >= 8 {
            let z64 = self.new_vreg(MirType::I64);
            self.emit(MirInst::const_int(z64, MirType::I64, 0));
            while off + 8 <= size {
                let p = self.offset_ptr(dst_ptr, off);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I64,
                    aux: 0,
                    dst: NO_VREG,
                    src0: p,
                    src1: z64,
                });
                off += 8;
            }
        }
        if align >= 4 && off + 4 <= size {
            let z32 = self.new_vreg(MirType::I32);
            self.emit(MirInst::const_int(z32, MirType::I32, 0));
            while off + 4 <= size {
                let p = self.offset_ptr(dst_ptr, off);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I32,
                    aux: 0,
                    dst: NO_VREG,
                    src0: p,
                    src1: z32,
                });
                off += 4;
            }
        }
        if off < size {
            let z8 = self.new_vreg(MirType::I8);
            self.emit(MirInst::const_int(z8, MirType::I8, 0));
            while off < size {
                let p = self.offset_ptr(dst_ptr, off);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I8,
                    aux: 0,
                    dst: NO_VREG,
                    src0: p,
                    src1: z8,
                });
                off += 1;
            }
        }
    }

    fn emit_memcpy_fixed(&mut self, dst_ptr: u32, src_ptr: u32, size: u32, align: u32) {
        if dst_ptr == src_ptr || size == 0 {
            return;
        }
        let mut off = 0u32;
        if align >= 8 {
            while off + 8 <= size {
                let sp = self.offset_ptr(src_ptr, off);
                let dp = self.offset_ptr(dst_ptr, off);
                let tmp = self.new_vreg(MirType::I64);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::I64,
                    aux: 0,
                    dst: tmp,
                    src0: sp,
                    src1: 0,
                });
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I64,
                    aux: 0,
                    dst: NO_VREG,
                    src0: dp,
                    src1: tmp,
                });
                off += 8;
            }
        }
        if align >= 4 {
            while off + 4 <= size {
                let sp = self.offset_ptr(src_ptr, off);
                let dp = self.offset_ptr(dst_ptr, off);
                let tmp = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::I32,
                    aux: 0,
                    dst: tmp,
                    src0: sp,
                    src1: 0,
                });
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I32,
                    aux: 0,
                    dst: NO_VREG,
                    src0: dp,
                    src1: tmp,
                });
                off += 4;
            }
        }
        while off < size {
            let sp = self.offset_ptr(src_ptr, off);
            let dp = self.offset_ptr(dst_ptr, off);
            let tmp = self.new_vreg(MirType::I8);
            self.emit(MirInst {
                op: MirOp::Load,
                ty: MirType::I8,
                aux: 0,
                dst: tmp,
                src0: sp,
                src1: 0,
            });
            self.emit(MirInst {
                op: MirOp::Store,
                ty: MirType::I8,
                aux: 0,
                dst: NO_VREG,
                src0: dp,
                src1: tmp,
            });
            off += 1;
        }
    }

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
        let ty = self.vreg_types[val as usize];
        if ty == MirType::I32 {
            val
        } else {
            self.emit_is_nonzero(val)
        }
    }

    fn cast_scalar_vreg(&mut self, src: u32, src_cty: &ClangType, dst_cty: &ClangType) -> u32 {
        let src_mty = self.vreg_types[src as usize];
        let dst_mty = dst_cty.to_mir_type();
        if dst_mty == MirType::Void {
            return src;
        }
        if dst_cty == &ClangType::Bool {
            let b32 = self.emit_is_nonzero(src);
            let dst = self.new_vreg(MirType::I8);
            self.emit(MirInst {
                op: MirOp::Copy,
                ty: MirType::I8,
                aux: 0,
                dst,
                src0: b32,
                src1: 0,
            });
            return dst;
        }
        if let ClangType::Int { bits: 16, signed } = dst_cty {
            // A 16-bit integer lives in an `I32` vreg, zero-/sign-extended from bit 15.
            if src_cty == dst_cty && src_mty == MirType::I32 {
                return src;
            }
            let wide = if src_mty == MirType::I32 {
                src
            } else {
                self.cast_scalar_vreg(
                    src,
                    src_cty,
                    &ClangType::Int {
                        bits: 32,
                        signed: !src_cty.is_unsigned(),
                    },
                )
            };
            let already_in_range = match src_cty {
                ClangType::Bool => true,
                ClangType::Int { bits: 8, signed: false } => src_mty == MirType::I8,
                ClangType::Int { bits: 8, signed: true } => src_mty == MirType::I8 && *signed,
                _ => false,
            };
            return if already_in_range {
                wide
            } else {
                self.emit_normalize_16(wide, *signed)
            };
        }
        if src_mty == dst_mty && src_mty != MirType::I8 {
            return src;
        }
        if dst_mty == MirType::I8 {
            let int_src = if src_mty == MirType::F32 {
                let tmp = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::F32ToSI,
                    ty: MirType::I32,
                    aux: 0,
                    dst: tmp,
                    src0: src,
                    src1: 0,
                });
                tmp
            } else {
                src
            };
            if dst_cty.is_unsigned_8bit() {
                let mask_ty = if self.vreg_types[int_src as usize].is_64bit() {
                    MirType::I64
                } else {
                    MirType::I32
                };
                let m = self.new_vreg(mask_ty);
                self.emit(MirInst::const_int(m, mask_ty, 0xFF));
                let masked = self.new_vreg(mask_ty);
                self.emit(MirInst {
                    op: MirOp::And,
                    ty: mask_ty,
                    aux: 0,
                    dst: masked,
                    src0: int_src,
                    src1: m,
                });
                let dst = self.new_vreg(MirType::I8);
                self.emit(MirInst {
                    op: MirOp::Copy,
                    ty: MirType::I8,
                    aux: 0,
                    dst,
                    src0: masked,
                    src1: 0,
                });
                return dst;
            }
            let dst = self.new_vreg(MirType::I8);
            self.emit(MirInst {
                op: MirOp::SExt8,
                ty: MirType::I8,
                aux: 0,
                dst,
                src0: int_src,
                src1: 0,
            });
            return dst;
        }
        if src_mty == MirType::I8 {
            let widened32 = if src_cty.is_unsigned_8bit() {
                let m = self.new_vreg(MirType::I32);
                self.emit(MirInst::const_int(m, MirType::I32, 0xFF));
                let w = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::And,
                    ty: MirType::I32,
                    aux: 0,
                    dst: w,
                    src0: src,
                    src1: m,
                });
                w
            } else {
                let w = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::SExt8,
                    ty: MirType::I32,
                    aux: 0,
                    dst: w,
                    src0: src,
                    src1: 0,
                });
                w
            };
            if dst_mty == MirType::I32 {
                return widened32;
            }
            if dst_mty == MirType::F32 {
                let f = self.new_vreg(MirType::F32);
                self.emit(MirInst {
                    op: MirOp::SIToF32,
                    ty: MirType::F32,
                    aux: 0,
                    dst: f,
                    src0: widened32,
                    src1: 0,
                });
                return f;
            }
            let ext_op = if src_cty.is_unsigned() {
                MirOp::ZExt32To64
            } else {
                MirOp::SExt32To64
            };
            let dst = self.new_vreg(dst_mty);
            self.emit(MirInst {
                op: ext_op,
                ty: dst_mty,
                aux: 0,
                dst,
                src0: widened32,
                src1: 0,
            });
            return dst;
        }

        let op = match (src_mty, dst_mty) {
            (MirType::I32, MirType::I64 | MirType::U64 | MirType::Ptr) => {
                if src_cty.is_unsigned() {
                    MirOp::ZExt32To64
                } else {
                    MirOp::SExt32To64
                }
            }
            (MirType::I64 | MirType::U64 | MirType::Ptr, MirType::I32) => MirOp::Trunc64To32,
            (MirType::I32 | MirType::I64 | MirType::U64, MirType::F32) => MirOp::SIToF32,
            (MirType::F32, MirType::I32 | MirType::I64 | MirType::U64) => MirOp::F32ToSI,
            _ => MirOp::Copy,
        };
        let dst = self.new_vreg(dst_mty);
        self.emit(MirInst {
            op,
            ty: dst_mty,
            aux: 0,
            dst,
            src0: src,
            src1: 0,
        });
        dst
    }


    fn emit_i32_binop(&mut self, op: MirOp, lhs: u32, rhs_const: i64) -> u32 {
        let k = self.new_vreg(MirType::I32);
        self.emit(MirInst::const_int(k, MirType::I32, rhs_const));
        let dst = self.new_vreg(MirType::I32);
        self.emit(MirInst {
            op,
            ty: MirType::I32,
            aux: 0,
            dst,
            src0: lhs,
            src1: k,
        });
        dst
    }

    /// Bring an `I32` vreg into the register form of a 16-bit C integer: zero-extended from bit 15
    /// for `unsigned short`, sign-extended for `short`.
    fn emit_normalize_16(&mut self, val: u32, signed: bool) -> u32 {
        if signed {
            let shifted = self.emit_i32_binop(MirOp::Shl, val, 16);
            self.emit_i32_binop(MirOp::AShr, shifted, 16)
        } else {
            self.emit_i32_binop(MirOp::And, val, 0xFFFF)
        }
    }

    /// 16-bit load as two byte loads. `MirType` has no 16-bit memory type, and a 4-byte `I32`
    /// load would read the two bytes after the object as well.
    fn emit_load_16(&mut self, ptr: u32, signed: bool) -> u32 {
        let mut halves = [0u32; 2];
        for (i, half) in halves.iter_mut().enumerate() {
            let byte_ptr = self.offset_ptr(ptr, i as u32);
            let raw = self.new_vreg(MirType::I8);
            self.emit(MirInst {
                op: MirOp::Load,
                ty: MirType::I8,
                aux: 0,
                dst: raw,
                src0: byte_ptr,
                src1: 0,
            });
            *half = self.emit_i32_binop(MirOp::And, raw, 0xFF);
        }
        let hi_shifted = self.emit_i32_binop(MirOp::Shl, halves[1], 8);
        let combined = self.new_vreg(MirType::I32);
        self.emit(MirInst {
            op: MirOp::Or,
            ty: MirType::I32,
            aux: 0,
            dst: combined,
            src0: halves[0],
            src1: hi_shifted,
        });
        if signed {
            self.emit_normalize_16(combined, true)
        } else {
            combined
        }
    }

    /// Store a scalar of C type `cty` (already converted to it) at `addr`. 16-bit integers are
    /// written as two byte stores: a 4-byte `I32` store would clobber the next two bytes, i.e.
    /// the neighbouring `uint16_t` array element or struct field.
    fn emit_scalar_store(&mut self, addr: u32, cty: &ClangType, val: u32) {
        if cty.is_16bit_int() {
            let lo = self.emit_i32_binop(MirOp::And, val, 0xFF);
            let hi_bits = self.emit_i32_binop(MirOp::LShr, val, 8);
            let hi = self.emit_i32_binop(MirOp::And, hi_bits, 0xFF);
            for (i, half) in [lo, hi].into_iter().enumerate() {
                let byte = self.new_vreg(MirType::I8);
                self.emit(MirInst {
                    op: MirOp::Copy,
                    ty: MirType::I8,
                    aux: 0,
                    dst: byte,
                    src0: half,
                    src1: 0,
                });
                let byte_ptr = self.offset_ptr(addr, i as u32);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I8,
                    aux: 0,
                    dst: NO_VREG,
                    src0: byte_ptr,
                    src1: byte,
                });
            }
            return;
        }
        self.emit(MirInst {
            op: MirOp::Store,
            ty: cty.to_mir_type(),
            aux: 0,
            dst: NO_VREG,
            src0: addr,
            src1: val,
        });
    }

    /// Write `bytes` verbatim at `dst_ptr` (8 bytes at a time, then byte by byte: never past the end).
    fn emit_store_bytes(&mut self, dst_ptr: u32, bytes: &[u8]) {
        let mut off = 0usize;
        while off + 8 <= bytes.len() {
            let mut word = [0u8; 8];
            word.copy_from_slice(&bytes[off..off + 8]);
            let k = self.new_vreg(MirType::I64);
            self.emit(MirInst::const_int(k, MirType::I64, i64::from_le_bytes(word)));
            let p = self.offset_ptr(dst_ptr, off as u32);
            self.emit(MirInst {
                op: MirOp::Store,
                ty: MirType::I64,
                aux: 0,
                dst: NO_VREG,
                src0: p,
                src1: k,
            });
            off += 8;
        }
        while off < bytes.len() {
            let k = self.new_vreg(MirType::I8);
            self.emit(MirInst::const_int(k, MirType::I8, i64::from(bytes[off] as i8)));
            let p = self.offset_ptr(dst_ptr, off as u32);
            self.emit(MirInst {
                op: MirOp::Store,
                ty: MirType::I8,
                aux: 0,
                dst: NO_VREG,
                src0: p,
                src1: k,
            });
            off += 1;
        }
    }

    /// Lower a narrow string literal to a pointer to its exact bytes plus the terminating NUL.
    ///
    /// Any literal without an interior NUL goes to `MirModule::rodata_strings` as a Latin-1
    /// `String` (`.rodata.str1.1`, `SHF_MERGE | SHF_STRINGS`). Interior-NUL literals do not: a
    /// linker is free to split and re-merge a `SHF_STRINGS` section at every NUL,
    /// so `"ab\0cd"` would not stay contiguous. Those literals are written out into a stack slot of
    /// the current frame instead - exact bytes, but frame lifetime (see `lower_return_stmt`).
    fn lower_string_literal(&mut self, expr: JsonNodeId) -> Result<u32, String> {
        let raw_tok = self.tu.arena.obj_str(expr, "value").unwrap_or("\"\"");
        let bytes = decode_clang_string_literal_token(raw_tok)?;
        match rodata_representable_string(bytes) {
            Ok(text) => {
                let sidx = self.intern_rodata_string(&text);
                let dst = self.new_vreg(MirType::Ptr);
                self.emit(MirInst {
                    op: MirOp::GlobalAddr,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst,
                    src0: sidx,
                    src1: 0,
                });
                Ok(dst)
            }
            Err(mut bytes) => {
                bytes.push(0);
                let slot = self.alloc_stack_slot(bytes.len() as u32, 1);
                let addr = self.emit_stack_addr(slot);
                self.emit_store_bytes(addr, &bytes);
                Ok(addr)
            }
        }
    }

    /// `ParenExpr` / cast wrappers peeled down to a `StringLiteral`, if that is what `expr` is.
    fn peel_to_string_literal(&self, expr: JsonNodeId) -> Option<JsonNodeId> {
        let arena = &self.tu.arena;
        let mut cur = expr;
        loop {
            match arena.kind(cur) {
                "StringLiteral" => return Some(cur),
                "ParenExpr" | "ImplicitCastExpr" | "CStyleCastExpr" | "CXXStaticCastExpr"
                | "CXXConstCastExpr" | "CXXReinterpretCastExpr" | "ExprWithCleanups"
                | "ConstantExpr" => cur = *arena.inner(cur).last()?,
                _ => return None,
            }
        }
    }

    fn lower_ctor_initializer(&mut self, this_ptr: u32, init_node: JsonNodeId) -> Result<(), String> {
        let arena = &self.tu.arena;
        let inner = arena.inner(init_node);
        let Some(&init_expr) = inner.first() else {
            return Ok(());
        };
        if let Some(any_init) = arena.obj_get(init_node, "anyInit")
            && let Some(fid) = arena.obj_str(any_init, "id")
            && let Some(&(rid, f_idx)) = self.tu.field_by_decl_id.get(fid)
        {
            let finfo = self.tu.records[rid.0 as usize].fields[f_idx].clone();
            let field_ptr = self.offset_ptr(this_ptr, finfo.byte_offset);
            self.store_init_into_address(field_ptr, &finfo.ty, init_expr)?;
        } else if let Some(base_init) = arena.obj_get(init_node, "baseInit")
            && let Some(bqt) = arena.obj_str(base_init, "qualType")
        {
            let b_ty = self.tu.parse_type(bqt);
            self.store_init_into_address(this_ptr, &b_ty, init_expr)?;
        }
        Ok(())
    }

    fn store_init_into_address(
        &mut self,
        dst_ptr: u32,
        dst_ty: &ClangType,
        init_expr: JsonNodeId,
    ) -> Result<(), String> {
        if dst_ty.is_reference() {
            let ref_ptr = self.lower_lvalue(init_expr)?;
            self.emit(MirInst {
                op: MirOp::Store,
                ty: MirType::Ptr,
                aux: 0,
                dst: NO_VREG,
                src0: dst_ptr,
                src1: ref_ptr,
            });
            return Ok(());
        }
        match dst_ty {
            ClangType::Record(rid) => {
                let sz = self.tu.records[rid.0 as usize].layout.total_size;
                let al = self.tu.records[rid.0 as usize].layout.align;
                self.construct_or_copy_record_into(dst_ptr, *rid, init_expr, sz, al)?;
            }
            ClangType::Array { elem, len } => {
                let total_sz = dst_ty.byte_size(&self.tu.records);
                let al = dst_ty.byte_align(&self.tu.records);
                self.emit_zero_fill(dst_ptr, total_sz, al);
                let unwrapped = unwrap_transparent_expr(&self.tu.arena, init_expr);
                // `char buf[N] = "...";` (optionally braced): copy the literal's exact bytes,
                // embedded NULs included. The zero-fill above supplies the terminator / padding.
                if matches!(**elem, ClangType::Int { bits: 8, .. }) {
                    let arena = &self.tu.arena;
                    let direct = match arena.inner(unwrapped) {
                        [only] if arena.kind(unwrapped) == "InitListExpr" => {
                            unwrap_transparent_expr(arena, *only)
                        }
                        _ => unwrapped,
                    };
                    if arena.kind(direct) == "StringLiteral" {
                        let raw_tok = arena.obj_str(direct, "value").unwrap_or("\"\"");
                        let bytes = decode_clang_string_literal_token(raw_tok)?;
                        let n = bytes.len().min(*len as usize);
                        self.emit_store_bytes(dst_ptr, &bytes[..n]);
                        return Ok(());
                    }
                }
                if self.tu.arena.kind(unwrapped) == "InitListExpr" {
                    let elem_sz = elem.byte_size(&self.tu.records);
                    for (i, &e_node) in self.tu.arena.inner(unwrapped).iter().take(*len as usize).enumerate() {
                        let ep = self.offset_ptr(dst_ptr, (i as u32) * elem_sz);
                        self.store_init_into_address(ep, elem, e_node)?;
                    }
                }
            }
            _ => {
                let raw = self.lower_rvalue(init_expr, None)?;
                let expr_ty = self.expr_clang_type(init_expr);
                let casted = self.cast_scalar_vreg(raw, &expr_ty, dst_ty);
                self.emit_scalar_store(dst_ptr, dst_ty, casted);
            }
        }
        Ok(())
    }

    fn construct_or_copy_record_into(
        &mut self,
        dst_ptr: u32,
        rid: RecordId,
        init_expr: JsonNodeId,
        sz: u32,
        al: u32,
    ) -> Result<(), String> {
        let arena = &self.tu.arena;
        let expr = unwrap_transparent_expr(arena, init_expr);
        match arena.kind(expr) {
            "CXXConstructExpr" | "CXXTemporaryObjectExpr" => {
                self.lower_cxx_construct_into_ptr(dst_ptr, rid, expr)?;
            }
            "InitListExpr" => {
                self.emit_zero_fill(dst_ptr, sz, al);
                let fields = self.tu.records[rid.0 as usize].fields.clone();
                for (finfo, &val_node) in fields.iter().zip(arena.inner(expr).iter()) {
                    let fp = self.offset_ptr(dst_ptr, finfo.byte_offset);
                    self.store_init_into_address(fp, &finfo.ty, val_node)?;
                }
            }
            "LambdaExpr" => {
                self.lower_lambda_into_ptr(dst_ptr, rid, expr)?;
            }
            "ImplicitValueInitExpr" | "CXXScalarValueInitExpr" => {
                self.emit_zero_fill(dst_ptr, sz, al);
            }
            _ => {
                let src_ptr = self.lower_rvalue(expr, None)?;
                self.emit_memcpy_fixed(dst_ptr, src_ptr, sz, al);
            }
        }
        Ok(())
    }

    // --- Statement Lowering ---

    fn lower_stmt(&mut self, stmt: JsonNodeId) -> Result<(), String> {
        if self.is_cur_terminated() || self.tu.arena.obj_is_empty(stmt) {
            return Ok(());
        }
        let arena = &self.tu.arena;
        match arena.kind(stmt) {
            "NullStmt" | "AttributedStmt" => {
                for &ch in arena.inner(stmt) {
                    self.lower_stmt(ch)?;
                }
                Ok(())
            }
            "CompoundStmt" => {
                for &ch in arena.inner(stmt) {
                    if self.is_cur_terminated() {
                        break;
                    }
                    self.lower_stmt(ch)?;
                }
                Ok(())
            }
            "DeclStmt" => {
                for &decl in arena.inner(stmt) {
                    if arena.kind(decl) == "VarDecl" {
                        self.lower_local_var_decl(decl)?;
                    }
                }
                Ok(())
            }
            "IfStmt" => self.lower_if_stmt(stmt),
            "WhileStmt" => self.lower_while_stmt(stmt),
            "ForStmt" => self.lower_for_stmt(stmt),
            "DoStmt" => self.lower_do_stmt(stmt),
            "SwitchStmt" => self.lower_switch_stmt(stmt),
            "BreakStmt" => {
                let Some(lt) = self.loop_stack.last().copied() else {
                    return Err("`break` outside loop/switch".to_string());
                };
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: lt.break_bb as u32,
                    src1: 0,
                });
                Ok(())
            }
            "ContinueStmt" => {
                let Some(lt) = self.loop_stack.last().copied() else {
                    return Err("`continue` outside loop".to_string());
                };
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: lt.continue_bb as u32,
                    src1: 0,
                });
                Ok(())
            }
            "ReturnStmt" => self.lower_return_stmt(stmt),
            _ => {
                let _ = self.lower_rvalue(stmt, None)?;
                Ok(())
            }
        }
    }

    fn lower_local_var_decl(&mut self, vnode: JsonNodeId) -> Result<(), String> {
        let arena = &self.tu.arena;
        let vid = arena.obj_str(vnode, "id").unwrap_or("").to_string();
        if arena.obj_str(vnode, "storageClass") == Some("extern") {
            return Ok(());
        }
        let qt = arena
            .canonical_qual_type(vnode)
            .or_else(|| arena.raw_qual_type(vnode))
            .unwrap_or("int");
        let v_ty = self.tu.parse_type(qt);
        let init_opt = arena
            .inner(vnode)
            .iter()
            .copied()
            .rfind(|&c| !arena.kind(c).ends_with("Attr"));

        // Reference local (`T& r = expr;`): binds directly to lvalue pointer `MirType::Ptr`!
        if v_ty.is_reference() {
            let vreg = self.new_vreg(MirType::Ptr);
            if let Some(init_expr) = init_opt {
                let ptr = self.lower_lvalue(init_expr)?;
                self.emit(MirInst {
                    op: MirOp::Copy,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst: vreg,
                    src0: ptr,
                    src1: 0,
                });
            }
            if !vid.is_empty() {
                self.vars_by_id
                    .insert(vid, VarStorage::VReg { vreg, ty: v_ty });
            }
            return Ok(());
        }

        // Struct / Class / Lambda / Fixed-Size Array local: stack-slot backed!
        if matches!(v_ty, ClangType::Record(_) | ClangType::Array { .. })
            || self.address_taken_ids.contains(&vid)
        {
            let sz = v_ty.byte_size(&self.tu.records);
            let al = v_ty.byte_align(&self.tu.records);
            let slot = self.alloc_stack_slot(sz, al);
            if !vid.is_empty() {
                self.vars_by_id.insert(
                    vid,
                    VarStorage::Slot {
                        slot,
                        ty: v_ty.clone(),
                    },
                );
            }
            let addr = self.emit_stack_addr(slot);
            if let Some(init_expr) = init_opt {
                self.store_init_into_address(addr, &v_ty, init_expr)?;
            } else if matches!(v_ty, ClangType::Record(_) | ClangType::Array { .. }) {
                self.emit_zero_fill(addr, sz, al);
            }
            return Ok(());
        }

        // Pure register scalar / pointer local!
        let mty = v_ty.to_mir_type();
        let vreg = self.new_vreg(mty);
        if let Some(init_expr) = init_opt {
            let raw = self.lower_rvalue(init_expr, None)?;
            let ety = self.expr_clang_type(init_expr);
            let casted = self.cast_scalar_vreg(raw, &ety, &v_ty);
            self.emit(MirInst {
                op: MirOp::Copy,
                ty: mty,
                aux: 0,
                dst: vreg,
                src0: casted,
                src1: 0,
            });
        } else if mty == MirType::F32 {
            self.emit(MirInst {
                op: MirOp::ConstF32,
                ty: MirType::F32,
                aux: 0,
                dst: vreg,
                src0: 0.0f32.to_bits(),
                src1: 0,
            });
        } else {
            self.emit(MirInst::const_int(vreg, mty, 0));
        }

        if !vid.is_empty() {
            self.vars_by_id
                .insert(vid, VarStorage::VReg { vreg, ty: v_ty });
        }
        Ok(())
    }

    fn lower_if_stmt(&mut self, node: JsonNodeId) -> Result<(), String> {
        let arena = &self.tu.arena;
        let inner = arena.inner(node);
        let has_init = arena.obj_bool(node, "hasInit").unwrap_or(false);
        let has_var = arena.obj_bool(node, "hasVar").unwrap_or(false);
        let has_else = arena.obj_bool(node, "hasElse").unwrap_or(false);
        let is_constexpr = arena.obj_bool(node, "isConstexpr").unwrap_or(false);

        let mut cursor = 0usize;
        if has_init && cursor < inner.len() {
            self.lower_stmt(inner[cursor])?;
            cursor += 1;
        }
        if has_var && cursor < inner.len() {
            self.lower_stmt(inner[cursor])?;
            cursor += 1;
        }
        if cursor >= inner.len() {
            return Ok(());
        }
        let cond_node = inner[cursor];
        cursor += 1;
        let then_node = inner.get(cursor).copied();
        cursor += 1;
        let else_node = if has_else {
            inner.get(cursor).copied()
        } else {
            None
        };

        // C++17/20 `if constexpr (...)`: evaluate condition from Clang's `ConstantExpr` and
        // completely skip lowering the discarded branch!
        if is_constexpr
            && let Some(cval) = eval_constexpr_bool(arena, cond_node, &self.tu.const_vars_by_id)
        {
            if cval {
                if let Some(tn) = then_node {
                    self.lower_stmt(tn)?;
                }
            } else if let Some(en) = else_node {
                self.lower_stmt(en)?;
            }
            return Ok(());
        }

        let raw_cond = self.lower_rvalue(cond_node, None)?;
        let cond_bool = self.ensure_bool_i32(raw_cond);

        let then_bb = self.new_block();
        let else_bb = else_node.map(|_| self.new_block());
        let merge_bb = self.new_block();
        let false_bb = else_bb.unwrap_or(merge_bb);

        self.emit(MirInst {
            op: MirOp::BrCond,
            ty: MirType::Void,
            aux: false_bb as u16,
            dst: NO_VREG,
            src0: cond_bool,
            src1: then_bb as u32,
        });

        self.cur_bb = then_bb;
        if let Some(tn) = then_node {
            self.lower_stmt(tn)?;
        }
        self.emit(MirInst {
            op: MirOp::Br,
            ty: MirType::Void,
            aux: 0,
            dst: NO_VREG,
            src0: merge_bb as u32,
            src1: 0,
        });

        if let (Some(ebb), Some(en)) = (else_bb, else_node) {
            self.cur_bb = ebb;
            self.lower_stmt(en)?;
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
        Ok(())
    }

    fn lower_while_stmt(&mut self, node: JsonNodeId) -> Result<(), String> {
        let arena = &self.tu.arena;
        let inner = arena.inner(node);
        let has_var = arena.obj_bool(node, "hasVar").unwrap_or(false);
        let mut cursor = 0usize;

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
        if has_var && cursor < inner.len() {
            self.lower_stmt(inner[cursor])?;
            cursor += 1;
        }
        let cond_node = inner[cursor];
        let body_node = inner[cursor + 1];
        let raw_cond = self.lower_rvalue(cond_node, None)?;
        let cond_bool = self.ensure_bool_i32(raw_cond);
        self.emit(MirInst {
            op: MirOp::BrCond,
            ty: MirType::Void,
            aux: exit_bb as u16,
            dst: NO_VREG,
            src0: cond_bool,
            src1: body_bb as u32,
        });

        self.cur_bb = body_bb;
        self.loop_stack.push(LoopTargets {
            continue_bb: header_bb,
            break_bb: exit_bb,
        });
        self.lower_stmt(body_node)?;
        self.loop_stack.pop();
        self.emit(MirInst {
            op: MirOp::Br,
            ty: MirType::Void,
            aux: 0,
            dst: NO_VREG,
            src0: header_bb as u32,
            src1: 0,
        });

        self.cur_bb = exit_bb;
        Ok(())
    }

    fn lower_for_stmt(&mut self, node: JsonNodeId) -> Result<(), String> {
        let arena = &self.tu.arena;
        let inner = arena.inner(node);
        // Clang JSONNodeDumper always emits 5 slots for `ForStmt`: `[init, condVar, cond, inc, body]`
        // with empty `{}` objects for omitted clauses.
        if inner.len() < 5 {
            return Err("malformed Clang ForStmt (expected 5 inner slots)".to_string());
        }
        let init_node = inner[0];
        let cond_var_node = inner[1];
        let cond_node = inner[2];
        let inc_node = inner[3];
        let body_node = inner[4];

        if !arena.obj_is_empty(init_node) {
            self.lower_stmt(init_node)?;
        }

        let header_bb = self.new_block();
        let body_bb = self.new_block();
        let inc_bb = self.new_block();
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
        if !arena.obj_is_empty(cond_var_node) {
            self.lower_stmt(cond_var_node)?;
        }
        if !arena.obj_is_empty(cond_node) {
            let raw_cond = self.lower_rvalue(cond_node, None)?;
            let cond_bool = self.ensure_bool_i32(raw_cond);
            self.emit(MirInst {
                op: MirOp::BrCond,
                ty: MirType::Void,
                aux: exit_bb as u16,
                dst: NO_VREG,
                src0: cond_bool,
                src1: body_bb as u32,
            });
        } else {
            self.emit(MirInst {
                op: MirOp::Br,
                ty: MirType::Void,
                aux: 0,
                dst: NO_VREG,
                src0: body_bb as u32,
                src1: 0,
            });
        }

        self.cur_bb = body_bb;
        self.loop_stack.push(LoopTargets {
            continue_bb: inc_bb,
            break_bb: exit_bb,
        });
        self.lower_stmt(body_node)?;
        self.loop_stack.pop();
        self.emit(MirInst {
            op: MirOp::Br,
            ty: MirType::Void,
            aux: 0,
            dst: NO_VREG,
            src0: inc_bb as u32,
            src1: 0,
        });

        self.cur_bb = inc_bb;
        if !arena.obj_is_empty(inc_node) {
            let _ = self.lower_rvalue(inc_node, None)?;
        }
        self.emit(MirInst {
            op: MirOp::Br,
            ty: MirType::Void,
            aux: 0,
            dst: NO_VREG,
            src0: header_bb as u32,
            src1: 0,
        });

        self.cur_bb = exit_bb;
        Ok(())
    }

    fn lower_do_stmt(&mut self, node: JsonNodeId) -> Result<(), String> {
        let inner = self.tu.arena.inner(node);
        if inner.len() < 2 {
            return Err("malformed Clang DoStmt".to_string());
        }
        let body_node = inner[0];
        let cond_node = inner[1];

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

        self.cur_bb = body_bb;
        self.loop_stack.push(LoopTargets {
            continue_bb: cond_bb,
            break_bb: exit_bb,
        });
        self.lower_stmt(body_node)?;
        self.loop_stack.pop();
        self.emit(MirInst {
            op: MirOp::Br,
            ty: MirType::Void,
            aux: 0,
            dst: NO_VREG,
            src0: cond_bb as u32,
            src1: 0,
        });

        self.cur_bb = cond_bb;
        let raw_cond = self.lower_rvalue(cond_node, None)?;
        let cond_bool = self.ensure_bool_i32(raw_cond);
        self.emit(MirInst {
            op: MirOp::BrCond,
            ty: MirType::Void,
            aux: exit_bb as u16,
            dst: NO_VREG,
            src0: cond_bool,
            src1: body_bb as u32,
        });

        self.cur_bb = exit_bb;
        Ok(())
    }

    fn lower_switch_stmt(&mut self, node: JsonNodeId) -> Result<(), String> {
        let arena = &self.tu.arena;
        let inner = arena.inner(node);
        let has_init = arena.obj_bool(node, "hasInit").unwrap_or(false);
        let has_var = arena.obj_bool(node, "hasVar").unwrap_or(false);
        let mut cursor = 0usize;
        if has_init && cursor < inner.len() {
            self.lower_stmt(inner[cursor])?;
            cursor += 1;
        }
        if has_var && cursor < inner.len() {
            self.lower_stmt(inner[cursor])?;
            cursor += 1;
        }
        if cursor + 1 >= inner.len() {
            return Ok(());
        }
        let discr_node = inner[cursor];
        let body_node = inner[cursor + 1];
        let discr_v = self.lower_rvalue(discr_node, None)?;
        let discr_ty = self.vreg_types[discr_v as usize];

        let exit_bb = self.new_block();
        let prev_continue = self
            .loop_stack
            .last()
            .map(|l| l.continue_bb)
            .unwrap_or(exit_bb);

        // Partition `CompoundStmt` items under `SwitchStmt` into case/default arms.
        let items = if arena.kind(body_node) == "CompoundStmt" {
            arena.inner(body_node)
        } else {
            &inner[cursor + 1..cursor + 2]
        };

        let mut arms: Vec<(Option<i64>, usize, Vec<JsonNodeId>)> = Vec::new();
        for &it in items {
            match arena.kind(it) {
                "CaseStmt" => {
                    let c_inner = arena.inner(it);
                    let cval = c_inner
                        .first()
                        .and_then(|&ce| {
                            eval_constexpr_ast(
                                arena,
                                ce,
                                &self.tu.const_vars_by_id,
                                &HashMap::new(),
                                &HashMap::new(),
                                0,
                            )
                        })
                        .map(|cv| match cv {
                            ConstVal::Int(v) => v,
                            ConstVal::Float(f) => f as i64,
                        })
                        .unwrap_or(0);
                    let bb = self.new_block();
                    let mut stmts = Vec::new();
                    if let Some(&sub) = c_inner.last() && c_inner.len() >= 2 {
                        stmts.push(sub);
                    }
                    arms.push((Some(cval), bb, stmts));
                }
                "DefaultStmt" => {
                    let bb = self.new_block();
                    let stmts: Vec<JsonNodeId> = arena.inner(it).to_vec();
                    arms.push((None, bb, stmts));
                }
                _ => {
                    if let Some(last) = arms.last_mut() {
                        last.2.push(it);
                    }
                }
            }
        }

        let default_bb = arms
            .iter()
            .find_map(|(v, bb, _)| v.is_none().then_some(*bb))
            .unwrap_or(exit_bb);

        for &(cval_opt, arm_bb, _) in &arms {
            if let Some(cval) = cval_opt {
                let next_check_bb = self.new_block();
                let cv = self.new_vreg(discr_ty);
                self.emit(MirInst::const_int(cv, discr_ty, cval));
                let cmp = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::Cmp,
                    ty: MirType::I32,
                    aux: MirCond::Eq as u16,
                    dst: cmp,
                    src0: discr_v,
                    src1: cv,
                });
                self.emit(MirInst {
                    op: MirOp::BrCond,
                    ty: MirType::Void,
                    aux: next_check_bb as u16,
                    dst: NO_VREG,
                    src0: cmp,
                    src1: arm_bb as u32,
                });
                self.cur_bb = next_check_bb;
            }
        }
        self.emit(MirInst {
            op: MirOp::Br,
            ty: MirType::Void,
            aux: 0,
            dst: NO_VREG,
            src0: default_bb as u32,
            src1: 0,
        });

        self.loop_stack.push(LoopTargets {
            continue_bb: prev_continue,
            break_bb: exit_bb,
        });
        for idx in 0..arms.len() {
            let arm_bb = arms[idx].1;
            let fallthrough_bb = arms.get(idx + 1).map(|a| a.1).unwrap_or(exit_bb);
            let stmts = arms[idx].2.clone();
            self.cur_bb = arm_bb;
            for s in stmts {
                self.lower_stmt(s)?;
            }
            self.emit(MirInst {
                op: MirOp::Br,
                ty: MirType::Void,
                aux: 0,
                dst: NO_VREG,
                src0: fallthrough_bb as u32,
                src1: 0,
            });
        }
        self.loop_stack.pop();
        self.cur_bb = exit_bb;
        Ok(())
    }

    fn lower_return_stmt(&mut self, node: JsonNodeId) -> Result<(), String> {
        let inner = self.tu.arena.inner(node);
        if inner.is_empty() || self.ret_clang_ty == ClangType::Void {
            if let Some(&expr) = inner.first() {
                let _ = self.lower_rvalue(expr, None)?;
            }
            self.emit(MirInst {
                op: MirOp::Ret,
                ty: MirType::Void,
                aux: 0,
                dst: NO_VREG,
                src0: NO_VREG,
                src1: 0,
            });
            return Ok(());
        }

        let expr = inner[0];
        if self.ret_clang_ty.is_reference() {
            let ptr = self.lower_lvalue(expr)?;
            self.emit(MirInst {
                op: MirOp::Ret,
                ty: MirType::Ptr,
                aux: 0,
                dst: NO_VREG,
                src0: ptr,
                src1: 0,
            });
            return Ok(());
        }

        if let ClangType::Record(rid) = self.ret_clang_ty {
            let sz = self.tu.records[rid.0 as usize].layout.total_size;
            if sz > 8 {
                return Err(format!(
                    "returning >8-byte struct `{}` ({sz} B) by value requires sret; pass by reference/pointer",
                    self.tu.records[rid.0 as usize].name
                ));
            }
            // Pack <= 8-byte trivially copyable struct into an 8-byte aligned stack slot and return in x0/rax!
            let pack_slot = self.alloc_stack_slot(8, 8);
            let pack_ptr = self.emit_stack_addr(pack_slot);
            self.emit_zero_fill(pack_ptr, 8, 8);
            self.construct_or_copy_record_into(pack_ptr, rid, expr, sz, 4)?;
            let word = self.new_vreg(MirType::I64);
            self.emit(MirInst {
                op: MirOp::Load,
                ty: MirType::I64,
                aux: 0,
                dst: word,
                src0: pack_ptr,
                src1: 0,
            });
            self.emit(MirInst {
                op: MirOp::Ret,
                ty: MirType::I64,
                aux: 0,
                dst: NO_VREG,
                src0: word,
                src1: 0,
            });
            return Ok(());
        }

        if matches!(self.ret_clang_ty, ClangType::Ptr(_))
            && let Some(lit) = self.peel_to_string_literal(expr)
        {
            let raw_tok = self.tu.arena.obj_str(lit, "value").unwrap_or("\"\"");
            if rodata_representable_string(decode_clang_string_literal_token(raw_tok)?).is_err() {
                return Err(format!(
                    "`{}` returns a pointer to a string literal with an embedded NUL or non-UTF-8 bytes; \
                     such literals are materialized in the stack frame (`MirModule` has no \
                     non-`SHF_STRINGS` read-only data), so the returned pointer would dangle",
                    self.cand.symbol_name
                ));
            }
        }

        let raw = self.lower_rvalue(expr, None)?;
        let ety = self.expr_clang_type(expr);
        let ret_ty = self.ret_clang_ty.clone();
        let casted = self.cast_scalar_vreg(raw, &ety, &ret_ty);
        self.emit(MirInst {
            op: MirOp::Ret,
            ty: self.ret_mir_ty,
            aux: 0,
            dst: NO_VREG,
            src0: casted,
            src1: 0,
        });
        Ok(())
    }

    // --- LValue Address Lowering (`MirType::Ptr`) ---

    fn lower_lvalue(&mut self, expr: JsonNodeId) -> Result<u32, String> {
        let arena = &self.tu.arena;
        let kind = arena.kind(expr);
        match kind {
            "ParenExpr"
            | "ExprWithCleanups"
            | "CXXBindTemporaryExpr"
            | "ConstantExpr"
            | "CXXDefaultArgExpr"
            | "CXXDefaultInitExpr" => {
                let inner = arena.inner(expr);
                let Some(&sub) = inner.last() else {
                    return Err(format!("empty `{kind}` in lvalue context"));
                };
                self.lower_lvalue(sub)
            }
            "MaterializeTemporaryExpr" => {
                let Some(&sub) = arena.inner(expr).last() else {
                    return Err("empty MaterializeTemporaryExpr".to_string());
                };
                let cty = self.expr_clang_type(expr);
                if matches!(cty, ClangType::Record(_)) {
                    return self.lower_rvalue(sub, None);
                }
                let slot = self.alloc_stack_slot(
                    cty.byte_size(&self.tu.records),
                    cty.byte_align(&self.tu.records),
                );
                let addr = self.emit_stack_addr(slot);
                let val = self.lower_rvalue(sub, None)?;
                let sub_ty = self.expr_clang_type(sub);
                let casted = self.cast_scalar_vreg(val, &sub_ty, &cty);
                self.emit_scalar_store(addr, &cty, casted);
                Ok(addr)
            }
            "ImplicitCastExpr"
            | "CStyleCastExpr"
            | "CXXStaticCastExpr"
            | "CXXReinterpretCastExpr"
            | "CXXConstCastExpr" => {
                let Some(&sub) = arena.inner(expr).last() else {
                    return Err(format!("empty cast `{kind}` in lvalue"));
                };
                self.lower_lvalue(sub)
            }
            "DeclRefExpr" => {
                let Some(ref_decl) = arena.obj_get(expr, "referencedDecl") else {
                    return Err("DeclRefExpr missing referencedDecl".to_string());
                };
                let did = arena.obj_str(ref_decl, "id").unwrap_or("");

                // Check lambda captures first!
                if let Some(cap) = self.cand.lambda_captures.get(did) {
                    let this_ptr = self
                        .this_vreg
                        .ok_or_else(|| "lambda capture without `this`".to_string())?;
                    return match cap {
                        LambdaCapture::ByRef { field_offset } => {
                            let fp = self.offset_ptr(this_ptr, *field_offset);
                            let target_ptr = self.new_vreg(MirType::Ptr);
                            self.emit(MirInst {
                                op: MirOp::Load,
                                ty: MirType::Ptr,
                                aux: 0,
                                dst: target_ptr,
                                src0: fp,
                                src1: 0,
                            });
                            Ok(target_ptr)
                        }
                        LambdaCapture::ByVal { field_offset, .. } => {
                            Ok(self.offset_ptr(this_ptr, *field_offset))
                        }
                    };
                }

                if let Some(storage) = self.vars_by_id.get(did).cloned() {
                    return match storage {
                        VarStorage::Slot { slot, .. } => Ok(self.emit_stack_addr(slot)),
                        VarStorage::VReg { vreg, ty } => {
                            if ty.is_reference() {
                                // Reference variable already holds the target lvalue pointer!
                                Ok(vreg)
                            } else {
                                Err(format!(
                                    "internal error: address required for vreg-backed scalar `{did}` (missed in prescan)"
                                ))
                            }
                        }
                    };
                }
                let name = arena.obj_str(ref_decl, "name").unwrap_or("<anon>");
                Err(format!(
                    "unresolved lvalue DeclRefExpr `{name}` (`{did}`) in `{}`",
                    self.cand.symbol_name
                ))
            }
            "UnaryOperator" => {
                let op = arena.obj_str(expr, "opcode").unwrap_or("");
                let sub = arena.inner(expr)[0];
                match op {
                    "*" => self.lower_rvalue(sub, None),
                    "++" | "--" => {
                        let _ = self.lower_inc_dec(expr, op == "++", false)?;
                        self.lower_lvalue(sub)
                    }
                    _ => Err(format!("unsupported UnaryOperator `{op}` as lvalue")),
                }
            }
            "MemberExpr" => {
                let is_arrow = arena.obj_bool(expr, "isArrow").unwrap_or(false);
                let base_expr = arena.inner(expr)[0];
                let base_ptr = if is_arrow {
                    self.lower_rvalue(base_expr, None)?
                } else {
                    self.lower_lvalue_or_temp_record(base_expr)?
                };
                let (byte_offset, field_ty) = self.resolve_member_field(expr, base_expr, is_arrow)?;
                let field_ptr = self.offset_ptr(base_ptr, byte_offset);
                if field_ty.is_reference() {
                    let target_ptr = self.new_vreg(MirType::Ptr);
                    self.emit(MirInst {
                        op: MirOp::Load,
                        ty: MirType::Ptr,
                        aux: 0,
                        dst: target_ptr,
                        src0: field_ptr,
                        src1: 0,
                    });
                    Ok(target_ptr)
                } else {
                    Ok(field_ptr)
                }
            }
            "ArraySubscriptExpr" => {
                let inner = arena.inner(expr);
                let lhs = inner[0];
                let rhs = inner[1];
                let lhs_ty = self.expr_clang_type(lhs);
                let (base_node, idx_node) =
                    if matches!(lhs_ty, ClangType::Ptr(_) | ClangType::Array { .. }) {
                        (lhs, rhs)
                    } else {
                        (rhs, lhs)
                    };
                let base_ptr = self.lower_pointer_operand(base_node)?;
                let elem_ty = self.expr_clang_type(expr);
                let elem_sz = elem_ty.byte_size(&self.tu.records).max(1);
                let idx_v = self.lower_rvalue(idx_node, None)?;
                let idx_cty = self.expr_clang_type(idx_node);
                self.emit_scaled_ptr_offset(base_ptr, idx_v, &idx_cty, elem_sz, false)
            }
            "StringLiteral" => self.lower_rvalue(expr, None),
            "BinaryOperator" => {
                let op = arena.obj_str(expr, "opcode").unwrap_or("");
                let inner = arena.inner(expr);
                match op {
                    "," => {
                        let _ = self.lower_rvalue(inner[0], None)?;
                        self.lower_lvalue(inner[1])
                    }
                    "=" => {
                        let _ = self.lower_rvalue(expr, None)?;
                        self.lower_lvalue(inner[0])
                    }
                    _ => Err(format!("BinaryOperator `{op}` is not an lvalue")),
                }
            }
            "CompoundAssignOperator" => {
                let _ = self.lower_rvalue(expr, None)?;
                self.lower_lvalue(arena.inner(expr)[0])
            }
            "ConditionalOperator" => {
                let inner = arena.inner(expr);
                let cond_v = self.lower_rvalue(inner[0], None)?;
                let cond_b = self.ensure_bool_i32(cond_v);
                let res_ptr = self.new_vreg(MirType::Ptr);
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let join_bb = self.new_block();
                self.emit(MirInst {
                    op: MirOp::BrCond,
                    ty: MirType::Void,
                    aux: else_bb as u16,
                    dst: NO_VREG,
                    src0: cond_b,
                    src1: then_bb as u32,
                });
                self.cur_bb = then_bb;
                let tp = self.lower_lvalue(inner[1])?;
                self.emit(MirInst {
                    op: MirOp::Copy,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst: res_ptr,
                    src0: tp,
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
                self.cur_bb = else_bb;
                let ep = self.lower_lvalue(inner[2])?;
                self.emit(MirInst {
                    op: MirOp::Copy,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst: res_ptr,
                    src0: ep,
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
                Ok(res_ptr)
            }
            "CallExpr" | "CXXMemberCallExpr" | "CXXOperatorCallExpr" => {
                // Calls returning a C++ reference (`T&`) return the `MirType::Ptr` address directly!
                self.lower_rvalue(expr, None)
            }
            _ => Err(format!(
                "unsupported lvalue AST node `{kind}` in `{}`",
                self.cand.symbol_name
            )),
        }
    }

    fn lower_lvalue_or_temp_record(&mut self, expr: JsonNodeId) -> Result<u32, String> {
        let vc = self.tu.arena.obj_str(expr, "valueCategory").unwrap_or("prvalue");
        if vc == "lvalue" || vc == "xvalue" {
            self.lower_lvalue(expr)
        } else {
            self.lower_rvalue(expr, None)
        }
    }

    fn lower_pointer_operand(&mut self, expr: JsonNodeId) -> Result<u32, String> {
        let cty = self.expr_clang_type(expr);
        if matches!(cty, ClangType::Array { .. }) {
            self.lower_lvalue(expr)
        } else {
            self.lower_rvalue(expr, None)
        }
    }

    // --- RValue Expression Lowering ---

    fn lower_rvalue(&mut self, expr: JsonNodeId, dst_slot_hint: Option<u32>) -> Result<u32, String> {
        let arena = &self.tu.arena;
        let kind = arena.kind(expr);

        match kind {
            "ParenExpr"
            | "ExprWithCleanups"
            | "CXXBindTemporaryExpr"
            | "CXXDefaultArgExpr"
            | "CXXDefaultInitExpr"
            | "MaterializeTemporaryExpr"
            | "SubstNonTypeTemplateParmExpr" => {
                let inner = arena.inner(expr);
                let Some(&sub) = inner.last() else {
                    return Err(format!("empty wrapper `{kind}`"));
                };
                self.lower_rvalue(sub, dst_slot_hint)
            }
            "ConstantExpr" => {
                let cty = self.expr_clang_type(expr);
                let mty = cty.to_mir_type();
                if let Some(val_str) = arena.obj_str(expr, "value") {
                    if val_str == "true" {
                        let dst = self.new_vreg(mty);
                        self.emit(MirInst::const_int(dst, mty, 1));
                        return Ok(dst);
                    }
                    if val_str == "false" {
                        let dst = self.new_vreg(mty);
                        self.emit(MirInst::const_int(dst, mty, 0));
                        return Ok(dst);
                    }
                    if mty == MirType::F32
                        && let Ok(fv) = val_str.parse::<f32>()
                    {
                        let dst = self.new_vreg(MirType::F32);
                        self.emit(MirInst {
                            op: MirOp::ConstF32,
                            ty: MirType::F32,
                            aux: 0,
                            dst,
                            src0: fv.to_bits(),
                            src1: 0,
                        });
                        return Ok(dst);
                    }
                    if let Some(iv) = parse_int_str(val_str) {
                        let dst = self.new_vreg(mty);
                        self.emit(MirInst::const_int(dst, mty, iv));
                        return Ok(dst);
                    }
                }
                if let Some(&sub) = arena.inner(expr).last() {
                    return self.lower_rvalue(sub, dst_slot_hint);
                }
                Err("ConstantExpr without value or inner child".to_string())
            }
            "IntegerLiteral" => {
                let mty = self.expr_clang_type(expr).to_mir_type();
                let val = arena
                    .obj_str(expr, "value")
                    .and_then(parse_int_str)
                    .or_else(|| arena.obj_i64(expr, "value"))
                    .unwrap_or(0);
                let dst = self.new_vreg(mty);
                self.emit(MirInst::const_int(dst, mty, val));
                Ok(dst)
            }
            "CXXBoolLiteralExpr" => {
                let b = arena.obj_bool(expr, "value").unwrap_or(false);
                let dst = self.new_vreg(MirType::I8);
                self.emit(MirInst::const_int(dst, MirType::I8, i64::from(b)));
                Ok(dst)
            }
            "CharacterLiteral" => {
                let mty = self.expr_clang_type(expr).to_mir_type();
                let val = arena.obj_i64(expr, "value").unwrap_or(0);
                let dst = self.new_vreg(mty);
                self.emit(MirInst::const_int(dst, mty, val));
                Ok(dst)
            }
            "FloatingLiteral" => {
                let val_f = arena
                    .obj_str(expr, "value")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0) as f32;
                let dst = self.new_vreg(MirType::F32);
                self.emit(MirInst {
                    op: MirOp::ConstF32,
                    ty: MirType::F32,
                    aux: 0,
                    dst,
                    src0: val_f.to_bits(),
                    src1: 0,
                });
                Ok(dst)
            }
            "CXXNullPtrLiteralExpr" | "GNUNullExpr" => {
                let dst = self.new_vreg(MirType::Ptr);
                self.emit(MirInst::const_int(dst, MirType::Ptr, 0));
                Ok(dst)
            }
            "StringLiteral" => self.lower_string_literal(expr),
            "UnaryExprOrTypeTraitExpr" => {
                let trait_name = arena.obj_str(expr, "name").unwrap_or("sizeof");
                let target_ty = if let Some(arg_ty_obj) = arena.obj_get(expr, "argType") {
                    let qt = arena
                        .obj_str(arg_ty_obj, "desugaredQualType")
                        .or_else(|| arena.obj_str(arg_ty_obj, "qualType"))
                        .unwrap_or("char");
                    self.tu.parse_type(qt)
                } else if let Some(&sub) = arena.inner(expr).first() {
                    self.expr_clang_type(sub)
                } else {
                    ClangType::Int {
                        bits: 8,
                        signed: true,
                    }
                };
                let bytes = if trait_name == "alignof" || trait_name == "_Alignof" {
                    target_ty.byte_align(&self.tu.records)
                } else {
                    target_ty.byte_size(&self.tu.records)
                };
                let dst = self.new_vreg(MirType::U64);
                self.emit(MirInst::const_int(dst, MirType::U64, bytes as i64));
                Ok(dst)
            }
            "CXXThisExpr" => self
                .this_vreg
                .ok_or_else(|| "CXXThisExpr encountered outside instance method".to_string()),
            "DeclRefExpr" => self.lower_decl_ref_rvalue(expr),
            "ImplicitCastExpr"
            | "CStyleCastExpr"
            | "CXXStaticCastExpr"
            | "CXXReinterpretCastExpr"
            | "CXXConstCastExpr"
            | "CXXFunctionalCastExpr" => self.lower_cast_expr(expr, dst_slot_hint),
            "MemberExpr" => {
                if let Some(sreg_code) = try_match_cuda_builtin_member(arena, expr) {
                    let dst = self.new_vreg(MirType::I32);
                    self.emit(MirInst {
                        op: MirOp::GpuReadReg,
                        ty: MirType::I32,
                        aux: sreg_code,
                        dst,
                        src0: 0,
                        src1: 0,
                    });
                    return Ok(dst);
                }
                let ptr = self.lower_lvalue(expr)?;
                let cty = self.expr_clang_type(expr);
                if matches!(cty, ClangType::Record(_)) {
                    return Ok(ptr);
                }
                self.emit_scalar_load(ptr, &cty)
            }
            "PseudoObjectExpr" | "OpaqueValueExpr" => {
                if let Some(sreg_code) = try_match_cuda_pseudo_object(arena, expr) {
                    let dst = self.new_vreg(MirType::I32);
                    self.emit(MirInst {
                        op: MirOp::GpuReadReg,
                        ty: MirType::I32,
                        aux: sreg_code,
                        dst,
                        src0: 0,
                        src1: 0,
                    });
                    return Ok(dst);
                }
                if let Some(&last) = arena.inner(expr).last() {
                    return self.lower_rvalue(last, dst_slot_hint);
                }
                Err(format!("unsupported `{kind}`"))
            }
            "ArraySubscriptExpr" => {
                let ptr = self.lower_lvalue(expr)?;
                let cty = self.expr_clang_type(expr);
                if matches!(cty, ClangType::Record(_) | ClangType::Array { .. }) {
                    return Ok(ptr);
                }
                self.emit_scalar_load(ptr, &cty)
            }
            "UnaryOperator" => self.lower_unary_op(expr),
            "BinaryOperator" => self.lower_binary_op(expr),
            "CompoundAssignOperator" => self.lower_compound_assign(expr),
            "ConditionalOperator" => self.lower_conditional_op(expr),
            "CallExpr" => self.lower_call_expr(expr, dst_slot_hint),
            "CXXMemberCallExpr" => self.lower_cxx_member_call(expr, dst_slot_hint),
            "CXXOperatorCallExpr" => self.lower_cxx_operator_call(expr, dst_slot_hint),
            "CXXConstructExpr" | "CXXTemporaryObjectExpr" => {
                let cty = self.expr_clang_type(expr);
                let ClangType::Record(rid) = cty else {
                    if let Some(&arg0) = arena.inner(expr).first() {
                        return self.lower_rvalue(arg0, None);
                    }
                    let mty = cty.to_mir_type();
                    let z = self.new_vreg(mty);
                    self.emit(MirInst::const_int(z, mty, 0));
                    return Ok(z);
                };
                let sz = self.tu.records[rid.0 as usize].layout.total_size;
                let al = self.tu.records[rid.0 as usize].layout.align;
                let slot = dst_slot_hint.unwrap_or_else(|| self.alloc_stack_slot(sz, al));
                let ptr = self.emit_stack_addr(slot);
                self.lower_cxx_construct_into_ptr(ptr, rid, expr)?;
                Ok(ptr)
            }
            "LambdaExpr" => {
                let cty = self.expr_clang_type(expr);
                let ClangType::Record(rid) = cty else {
                    return Err("LambdaExpr did not resolve to lambda RecordId".to_string());
                };
                let sz = self.tu.records[rid.0 as usize].layout.total_size;
                let al = self.tu.records[rid.0 as usize].layout.align;
                let slot = dst_slot_hint.unwrap_or_else(|| self.alloc_stack_slot(sz, al));
                let ptr = self.emit_stack_addr(slot);
                self.lower_lambda_into_ptr(ptr, rid, expr)?;
                Ok(ptr)
            }
            "InitListExpr" => {
                let cty = self.expr_clang_type(expr);
                if let ClangType::Record(rid) = cty {
                    let sz = self.tu.records[rid.0 as usize].layout.total_size;
                    let al = self.tu.records[rid.0 as usize].layout.align;
                    let slot = dst_slot_hint.unwrap_or_else(|| self.alloc_stack_slot(sz, al));
                    let ptr = self.emit_stack_addr(slot);
                    self.construct_or_copy_record_into(ptr, rid, expr, sz, al)?;
                    return Ok(ptr);
                }
                if let Some(&first) = arena.inner(expr).first() {
                    return self.lower_rvalue(first, None);
                }
                let mty = cty.to_mir_type();
                let z = self.new_vreg(mty);
                self.emit(MirInst::const_int(z, mty, 0));
                Ok(z)
            }
            "CXXScalarValueInitExpr" | "ImplicitValueInitExpr" => {
                let cty = self.expr_clang_type(expr);
                let mty = cty.to_mir_type();
                let z = self.new_vreg(mty);
                if mty == MirType::F32 {
                    self.emit(MirInst {
                        op: MirOp::ConstF32,
                        ty: MirType::F32,
                        aux: 0,
                        dst: z,
                        src0: 0.0f32.to_bits(),
                        src1: 0,
                    });
                } else {
                    self.emit(MirInst::const_int(z, mty, 0));
                }
                Ok(z)
            }
            "CUDAKernelCallExpr" => {
                // In `--cuda-host-only` builds without cudart launch glue, evaluate argument
                // expressions for side effects and return `cudaSuccess` (`0`).
                for &arg in arena.inner(expr).iter().skip(2) {
                    let _ = self.lower_rvalue(arg, None)?;
                }
                let z = self.new_vreg(MirType::I32);
                self.emit(MirInst::const_int(z, MirType::I32, 0));
                Ok(z)
            }
            _ => Err(format!(
                "unsupported rvalue AST node `{kind}` in `{}`",
                self.cand.symbol_name
            )),
        }
    }

    fn emit_scalar_load(&mut self, ptr: u32, cty: &ClangType) -> Result<u32, String> {
        if let ClangType::Int { bits: 16, signed } = cty {
            return Ok(self.emit_load_16(ptr, *signed));
        }
        let mty = cty.to_mir_type();
        let raw = self.new_vreg(mty);
        self.emit(MirInst {
            op: MirOp::Load,
            ty: mty,
            aux: 0,
            dst: raw,
            src0: ptr,
            src1: 0,
        });
        if cty.is_unsigned_8bit() {
            let m = self.new_vreg(MirType::I32);
            self.emit(MirInst::const_int(m, MirType::I32, 0xFF));
            let masked = self.new_vreg(MirType::I32);
            self.emit(MirInst {
                op: MirOp::And,
                ty: MirType::I32,
                aux: 0,
                dst: masked,
                src0: raw,
                src1: m,
            });
            let dst = self.new_vreg(MirType::I8);
            self.emit(MirInst {
                op: MirOp::Copy,
                ty: MirType::I8,
                aux: 0,
                dst,
                src0: masked,
                src1: 0,
            });
            return Ok(dst);
        }
        Ok(raw)
    }

    fn lower_decl_ref_rvalue(&mut self, expr: JsonNodeId) -> Result<u32, String> {
        let arena = &self.tu.arena;
        let Some(ref_decl) = arena.obj_get(expr, "referencedDecl") else {
            return Err("DeclRefExpr missing referencedDecl".to_string());
        };
        let did = arena.obj_str(ref_decl, "id").unwrap_or("");
        let rkind = arena.obj_str(ref_decl, "kind").unwrap_or("");
        let rname = arena.obj_str(ref_decl, "name").unwrap_or("");

        if rname == "warpSize" {
            let dst = self.new_vreg(MirType::I32);
            self.emit(MirInst::const_int(dst, MirType::I32, 32));
            return Ok(dst);
        }
        if rkind == "EnumConstantDecl" {
            // Enum constant value is folded by parent ConstantExpr / IntegralCast, or we scan AST if needed.
            let val = arena.obj_i64(ref_decl, "value").unwrap_or(0);
            let dst = self.new_vreg(MirType::I32);
            self.emit(MirInst::const_int(dst, MirType::I32, val));
            return Ok(dst);
        }
        if let Some(&cv) = self.tu.const_vars_by_id.get(did) {
            let mty = self.expr_clang_type(expr).to_mir_type();
            return match cv {
                ConstVal::Int(v) => {
                    let dst = self.new_vreg(mty);
                    self.emit(MirInst::const_int(dst, mty, v));
                    Ok(dst)
                }
                ConstVal::Float(fv) => {
                    let dst = self.new_vreg(MirType::F32);
                    self.emit(MirInst {
                        op: MirOp::ConstF32,
                        ty: MirType::F32,
                        aux: 0,
                        dst,
                        src0: fv.to_bits(),
                        src1: 0,
                    });
                    Ok(dst)
                }
            };
        }

        // Lambda capture read!
        if self.cand.lambda_captures.contains_key(did) {
            let ptr = self.lower_lvalue(expr)?;
            let cty = self.expr_clang_type(expr);
            if matches!(cty, ClangType::Record(_)) {
                return Ok(ptr);
            }
            return self.emit_scalar_load(ptr, &cty);
        }

        if let Some(storage) = self.vars_by_id.get(did).cloned() {
            return match storage {
                VarStorage::VReg { vreg, ty } => {
                    if ty.is_reference() {
                        let inner_ty = ty.deref_inner();
                        if matches!(inner_ty, ClangType::Record(_)) {
                            Ok(vreg)
                        } else {
                            self.emit_scalar_load(vreg, &inner_ty)
                        }
                    } else {
                        Ok(vreg)
                    }
                }
                VarStorage::Slot { slot, ty } => {
                    let addr = self.emit_stack_addr(slot);
                    if matches!(ty, ClangType::Record(_) | ClangType::Array { .. }) {
                        Ok(addr)
                    } else {
                        self.emit_scalar_load(addr, &ty)
                    }
                }
            };
        }

        Err(format!(
            "unresolved rvalue DeclRefExpr `{rname}` (`{did}`) in `{}`",
            self.cand.symbol_name
        ))
    }

    fn lower_cast_expr(
        &mut self,
        expr: JsonNodeId,
        dst_slot_hint: Option<u32>,
    ) -> Result<u32, String> {
        let arena = &self.tu.arena;
        let Some(&sub) = arena.inner(expr).last() else {
            return Err("empty CastExpr".to_string());
        };
        let cast_kind = arena.obj_str(expr, "castKind").unwrap_or("NoOp");
        let dst_cty = self.expr_clang_type(expr);

        match cast_kind {
            "LValueToRValue" => {
                if matches!(dst_cty, ClangType::Record(_)) {
                    return self.lower_lvalue(sub);
                }
                // Check CUDA `threadIdx.x` wrapped directly in `LValueToRValue`!
                let sub_u = unwrap_transparent_expr(arena, sub);
                // C++ `return ++x;`, `*(++p)`, `return (a += 2);`, `y = (a = b);`: the operand of
                // this load is an lvalue-yielding operator. Its lowering already produces the
                // stored value, so there is nothing to take the address of and re-load - which
                // also keeps a register-held `x` in its register.
                if is_value_yielding_lvalue_op(arena, sub_u) {
                    return self.lower_rvalue(sub_u, None);
                }
                if arena.kind(sub_u) == "MemberExpr"
                    && let Some(sreg_code) = try_match_cuda_builtin_member(arena, sub_u)
                {
                    let dst = self.new_vreg(MirType::I32);
                    self.emit(MirInst {
                        op: MirOp::GpuReadReg,
                        ty: MirType::I32,
                        aux: sreg_code,
                        dst,
                        src0: 0,
                        src1: 0,
                    });
                    return Ok(dst);
                }
                // Fast path: direct vreg-backed non-reference scalar local!
                if arena.kind(sub_u) == "DeclRefExpr"
                    && let Some(rd) = arena.obj_get(sub_u, "referencedDecl")
                    && let Some(did) = arena.obj_str(rd, "id")
                {
                    if let Some(&cv) = self.tu.const_vars_by_id.get(did) {
                        let mty = dst_cty.to_mir_type();
                        return match cv {
                            ConstVal::Int(v) => {
                                let dst = self.new_vreg(mty);
                                self.emit(MirInst::const_int(dst, mty, v));
                                Ok(dst)
                            }
                            ConstVal::Float(fv) => {
                                let dst = self.new_vreg(MirType::F32);
                                self.emit(MirInst {
                                    op: MirOp::ConstF32,
                                    ty: MirType::F32,
                                    aux: 0,
                                    dst,
                                    src0: fv.to_bits(),
                                    src1: 0,
                                });
                                Ok(dst)
                            }
                        };
                    }
                    if !self.cand.lambda_captures.contains_key(did)
                        && let Some(VarStorage::VReg { vreg, ty }) = self.vars_by_id.get(did).cloned()
                        && !ty.is_reference()
                    {
                        return Ok(vreg);
                    }
                }
                let ptr = self.lower_lvalue(sub)?;
                self.emit_scalar_load(ptr, &dst_cty)
            }
            "ArrayToPointerDecay" => self.lower_lvalue(sub),
            "FunctionToPointerDecay" => self.lower_rvalue(sub, None),
            "NoOp" | "ConstructorConversion" | "UserDefinedConversion" => {
                let vc = arena.obj_str(expr, "valueCategory").unwrap_or("prvalue");
                if vc == "lvalue" || vc == "xvalue" {
                    self.lower_lvalue(sub)
                } else {
                    self.lower_rvalue(sub, dst_slot_hint)
                }
            }
            "NullToPointer" => {
                let dst = self.new_vreg(MirType::Ptr);
                self.emit(MirInst::const_int(dst, MirType::Ptr, 0));
                Ok(dst)
            }
            "ToVoid" => {
                let _ = self.lower_rvalue(sub, None)?;
                Ok(NO_VREG)
            }
            "IntegralToBoolean" | "PointerToBoolean" | "FloatingToBoolean" => {
                let v = self.lower_rvalue(sub, None)?;
                let b32 = self.emit_is_nonzero(v);
                let dst = self.new_vreg(MirType::I8);
                self.emit(MirInst {
                    op: MirOp::Copy,
                    ty: MirType::I8,
                    aux: 0,
                    dst,
                    src0: b32,
                    src1: 0,
                });
                Ok(dst)
            }
            _ => {
                let src = self.lower_rvalue(sub, dst_slot_hint)?;
                let src_cty = self.expr_clang_type(sub);
                Ok(self.cast_scalar_vreg(src, &src_cty, &dst_cty))
            }
        }
    }

    fn lower_unary_op(&mut self, expr: JsonNodeId) -> Result<u32, String> {
        let arena = &self.tu.arena;
        let op = arena.obj_str(expr, "opcode").unwrap_or("");
        let is_postfix = arena.obj_bool(expr, "isPostfix").unwrap_or(false);
        let sub = arena.inner(expr)[0];
        let res_cty = self.expr_clang_type(expr);
        let mty = res_cty.to_mir_type();

        match op {
            "+" => self.lower_rvalue(sub, None),
            "-" => {
                let src = self.lower_rvalue(sub, None)?;
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::Neg,
                    ty: mty,
                    aux: 0,
                    dst,
                    src0: src,
                    src1: 0,
                });
                Ok(dst)
            }
            "~" => {
                let src = self.lower_rvalue(sub, None)?;
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::BitNot,
                    ty: mty,
                    aux: 0,
                    dst,
                    src0: src,
                    src1: 0,
                });
                Ok(dst)
            }
            "!" => {
                let src = self.lower_rvalue(sub, None)?;
                let sty = self.vreg_types[src as usize];
                let zero = self.new_vreg(sty);
                if sty == MirType::F32 {
                    self.emit(MirInst {
                        op: MirOp::ConstF32,
                        ty: MirType::F32,
                        aux: 0,
                        dst: zero,
                        src0: 0.0f32.to_bits(),
                        src1: 0,
                    });
                } else {
                    self.emit(MirInst::const_int(zero, sty, 0));
                }
                let cmp = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::Cmp,
                    ty: MirType::I32,
                    aux: MirCond::Eq as u16,
                    dst: cmp,
                    src0: src,
                    src1: zero,
                });
                Ok(cmp)
            }
            "&" => self.lower_lvalue(sub),
            "*" => {
                let ptr = self.lower_rvalue(sub, None)?;
                if matches!(res_cty, ClangType::Record(_)) {
                    Ok(ptr)
                } else {
                    self.emit_scalar_load(ptr, &res_cty)
                }
            }
            "++" | "--" => self.lower_inc_dec(expr, op == "++", is_postfix),
            _ => Err(format!("unsupported UnaryOperator `{op}`")),
        }
    }

    fn lower_inc_dec(
        &mut self,
        expr: JsonNodeId,
        is_inc: bool,
        is_postfix: bool,
    ) -> Result<u32, String> {
        let sub = self.tu.arena.inner(expr)[0];
        let cty = self.expr_clang_type(sub);
        let mty = cty.to_mir_type();

        let direct_vreg = self.lower_lvalue_to_direct_vreg(sub)?;
        let (old_val, addr_opt) = if let Some(vreg) = direct_vreg {
            let saved = self.new_vreg(mty);
            self.emit(MirInst {
                op: MirOp::Copy,
                ty: mty,
                aux: 0,
                dst: saved,
                src0: vreg,
                src1: 0,
            });
            (saved, None)
        } else {
            let addr = self.lower_lvalue(sub)?;
            let loaded = self.emit_scalar_load(addr, &cty)?;
            (loaded, Some(addr))
        };

        let new_val = if let ClangType::Ptr(pointee) = &cty {
            let step = pointee.byte_size(&self.tu.records).max(1) as i64;
            let signed_step = if is_inc { step } else { -step };
            let step_v = self.new_vreg(MirType::I64);
            self.emit(MirInst::const_int(step_v, MirType::I64, signed_step));
            let dst = self.new_vreg(MirType::Ptr);
            self.emit(MirInst {
                op: MirOp::PtrAdd,
                ty: MirType::Ptr,
                aux: 0,
                dst,
                src0: old_val,
                src1: step_v,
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
                op: if is_inc { MirOp::Add } else { MirOp::Sub },
                ty: MirType::F32,
                aux: 0,
                dst,
                src0: old_val,
                src1: one,
            });
            dst
        } else {
            let arith_ty = if mty == MirType::I8 { MirType::I32 } else { mty };
            let one = self.new_vreg(arith_ty);
            self.emit(MirInst::const_int(one, arith_ty, 1));
            let sum = self.new_vreg(arith_ty);
            self.emit(MirInst {
                op: if is_inc { MirOp::Add } else { MirOp::Sub },
                ty: arith_ty,
                aux: 0,
                dst: sum,
                src0: old_val,
                src1: one,
            });
            self.cast_scalar_vreg(
                sum,
                &ClangType::Int {
                    bits: if arith_ty.is_64bit() { 64 } else { 32 },
                    signed: !cty.is_unsigned(),
                },
                &cty,
            )
        };

        if let Some(vreg) = direct_vreg {
            self.emit(MirInst {
                op: MirOp::Copy,
                ty: mty,
                aux: 0,
                dst: vreg,
                src0: new_val,
                src1: 0,
            });
        } else if let Some(addr) = addr_opt {
            self.emit_scalar_store(addr, &cty, new_val);
        }

        Ok(if is_postfix { old_val } else { new_val })
    }

    /// The register of the scalar local that `expr` ultimately designates, looking through the
    /// C++ lvalue-yielding operators: `++x`, `x = e`, `x += e`, `(e, x)`.
    fn lvalue_root_vreg(&self, expr: JsonNodeId) -> Option<u32> {
        let arena = &self.tu.arena;
        let mut cur = unwrap_transparent_expr(arena, expr);
        for _ in 0..64 {
            let next = match arena.kind(cur) {
                "DeclRefExpr" => return self.try_direct_scalar_vreg(cur),
                "BinaryOperator" if arena.obj_str(cur, "opcode") == Some(",") => {
                    *arena.inner(cur).get(1)?
                }
                _ if is_value_yielding_lvalue_op(arena, cur) => *arena.inner(cur).first()?,
                _ => return None,
            };
            cur = unwrap_transparent_expr(arena, next);
        }
        None
    }

    /// `try_direct_scalar_vreg` for an assignment / increment target that may itself be an
    /// lvalue-yielding operator (`++(++x)`, `(a = b) += 1`): the nested operator is performed
    /// first, then the register it wrote is the target.
    fn lower_lvalue_to_direct_vreg(&mut self, expr: JsonNodeId) -> Result<Option<u32>, String> {
        let Some(vreg) = self.lvalue_root_vreg(expr) else {
            return Ok(None);
        };
        let unwrapped = unwrap_transparent_expr(&self.tu.arena, expr);
        if self.tu.arena.kind(unwrapped) != "DeclRefExpr" {
            let _ = self.lower_rvalue(unwrapped, None)?;
        }
        Ok(Some(vreg))
    }

    fn try_direct_scalar_vreg(&self, expr: JsonNodeId) -> Option<u32> {
        let arena = &self.tu.arena;
        let u = unwrap_transparent_expr(arena, expr);
        if arena.kind(u) == "DeclRefExpr"
            && let Some(rd) = arena.obj_get(u, "referencedDecl")
            && let Some(did) = arena.obj_str(rd, "id")
            && !self.cand.lambda_captures.contains_key(did)
            && let Some(VarStorage::VReg { vreg, ty }) = self.vars_by_id.get(did)
            && !ty.is_reference()
        {
            return Some(*vreg);
        }
        None
    }

    fn lower_binary_op(&mut self, expr: JsonNodeId) -> Result<u32, String> {
        let arena = &self.tu.arena;
        let op = arena.obj_str(expr, "opcode").unwrap_or("");
        let inner = arena.inner(expr);
        let lhs = inner[0];
        let rhs = inner[1];

        // 1. Short-circuit logical `&&` and `||`!
        if op == "&&" || op == "||" {
            let is_and = op == "&&";
            let res = self.new_vreg(MirType::I32);
            self.emit(MirInst::const_int(res, MirType::I32, if is_and { 0 } else { 1 }));

            let l_raw = self.lower_rvalue(lhs, None)?;
            let l_bool = self.emit_is_nonzero(l_raw);
            let rhs_bb = self.new_block();
            let join_bb = self.new_block();
            let (true_bb, false_bb) = if is_and {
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
            let r_raw = self.lower_rvalue(rhs, None)?;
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
            return Ok(res);
        }

        // 2. Comma operator `(lhs, rhs)`!
        if op == "," {
            let _ = self.lower_rvalue(lhs, None)?;
            return self.lower_rvalue(rhs, None);
        }

        // 3. Direct assignment `lhs = rhs`!
        if op == "=" {
            let lhs_ty = self.expr_clang_type(lhs);
            if let ClangType::Record(rid) = lhs_ty {
                let dst_ptr = self.lower_lvalue(lhs)?;
                let sz = self.tu.records[rid.0 as usize].layout.total_size;
                let al = self.tu.records[rid.0 as usize].layout.align;
                self.construct_or_copy_record_into(dst_ptr, rid, rhs, sz, al)?;
                return Ok(dst_ptr);
            }
            let r_raw = self.lower_rvalue(rhs, None)?;
            let rhs_ty = self.expr_clang_type(rhs);
            let r_val = self.cast_scalar_vreg(r_raw, &rhs_ty, &lhs_ty);
            if let Some(vreg) = self.lower_lvalue_to_direct_vreg(lhs)? {
                self.emit(MirInst {
                    op: MirOp::Copy,
                    ty: lhs_ty.to_mir_type(),
                    aux: 0,
                    dst: vreg,
                    src0: r_val,
                    src1: 0,
                });
            } else {
                let addr = self.lower_lvalue(lhs)?;
                self.emit_scalar_store(addr, &lhs_ty, r_val);
            }
            return Ok(r_val);
        }

        let lhs_ty = self.expr_clang_type(lhs);
        let rhs_ty = self.expr_clang_type(rhs);
        let res_ty = self.expr_clang_type(expr);

        // 4. Pointer arithmetic (`ptr + idx`, `idx + ptr`, `ptr - idx`, `ptr1 - ptr2`)!
        if op == "+" {
            if let ClangType::Ptr(pointee) = &lhs_ty {
                let p = self.lower_rvalue(lhs, None)?;
                let idx = self.lower_rvalue(rhs, None)?;
                let stride = pointee.byte_size(&self.tu.records).max(1);
                return self.emit_scaled_ptr_offset(p, idx, &rhs_ty, stride, false);
            }
            if let ClangType::Ptr(pointee) = &rhs_ty {
                let idx = self.lower_rvalue(lhs, None)?;
                let p = self.lower_rvalue(rhs, None)?;
                let stride = pointee.byte_size(&self.tu.records).max(1);
                return self.emit_scaled_ptr_offset(p, idx, &lhs_ty, stride, false);
            }
        }
        if op == "-" {
            if let (ClangType::Ptr(pointee), ClangType::Ptr(_)) = (&lhs_ty, &rhs_ty) {
                let p1 = self.lower_rvalue(lhs, None)?;
                let p2 = self.lower_rvalue(rhs, None)?;
                let diff = self.new_vreg(MirType::I64);
                self.emit(MirInst {
                    op: MirOp::Sub,
                    ty: MirType::I64,
                    aux: 0,
                    dst: diff,
                    src0: p1,
                    src1: p2,
                });
                let stride = pointee.byte_size(&self.tu.records).max(1) as i64;
                if stride <= 1 {
                    return Ok(diff);
                }
                let s_v = self.new_vreg(MirType::I64);
                self.emit(MirInst::const_int(s_v, MirType::I64, stride));
                let elems = self.new_vreg(MirType::I64);
                self.emit(MirInst {
                    op: MirOp::SDiv,
                    ty: MirType::I64,
                    aux: 0,
                    dst: elems,
                    src0: diff,
                    src1: s_v,
                });
                return Ok(elems);
            }
            if let ClangType::Ptr(pointee) = &lhs_ty {
                let p = self.lower_rvalue(lhs, None)?;
                let idx = self.lower_rvalue(rhs, None)?;
                let stride = pointee.byte_size(&self.tu.records).max(1);
                return self.emit_scaled_ptr_offset(p, idx, &rhs_ty, stride, true);
            }
        }

        // 5. Standard scalar comparisons & binary ALU ops!
        let l = self.lower_rvalue(lhs, None)?;
        let r = self.lower_rvalue(rhs, None)?;
        self.emit_binary_alu_or_cmp(op, l, &lhs_ty, r, &rhs_ty, &res_ty)
    }

    fn emit_scaled_ptr_offset(
        &mut self,
        base_ptr: u32,
        idx_raw: u32,
        idx_cty: &ClangType,
        stride: u32,
        negate_offset: bool,
    ) -> Result<u32, String> {
        let idx64 = self.cast_scalar_vreg(
            idx_raw,
            idx_cty,
            &ClangType::Int {
                bits: 64,
                signed: !idx_cty.is_unsigned(),
            },
        );
        let scaled = if stride <= 1 {
            idx64
        } else if stride.is_power_of_two() {
            let sh = self.new_vreg(MirType::I64);
            self.emit(MirInst::const_int(
                sh,
                MirType::I64,
                stride.trailing_zeros() as i64,
            ));
            let s = self.new_vreg(MirType::I64);
            self.emit(MirInst {
                op: MirOp::Shl,
                ty: MirType::I64,
                aux: 0,
                dst: s,
                src0: idx64,
                src1: sh,
            });
            s
        } else {
            let st = self.new_vreg(MirType::I64);
            self.emit(MirInst::const_int(st, MirType::I64, stride as i64));
            let s = self.new_vreg(MirType::I64);
            self.emit(MirInst {
                op: MirOp::Mul,
                ty: MirType::I64,
                aux: 0,
                dst: s,
                src0: idx64,
                src1: st,
            });
            s
        };

        let byte_off = if negate_offset {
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
            src0: base_ptr,
            src1: byte_off,
        });
        Ok(dst)
    }

    fn emit_binary_alu_or_cmp(
        &mut self,
        op: &str,
        mut l: u32,
        lhs_ty: &ClangType,
        mut r: u32,
        rhs_ty: &ClangType,
        res_ty: &ClangType,
    ) -> Result<u32, String> {
        let is_unsigned = lhs_ty.is_unsigned() || rhs_ty.is_unsigned();

        if let Some(cond) = match (op, is_unsigned) {
            ("==", _) => Some(MirCond::Eq),
            ("!=", _) => Some(MirCond::Ne),
            ("<", false) => Some(MirCond::SLt),
            ("<=", false) => Some(MirCond::SLe),
            (">", false) => Some(MirCond::SGt),
            (">=", false) => Some(MirCond::SGe),
            ("<", true) => Some(MirCond::ULt),
            ("<=", true) => Some(MirCond::ULe),
            (">", true) => Some(MirCond::UGt),
            (">=", true) => Some(MirCond::UGe),
            _ => None,
        } {
            // Ensure matching width if comparing e.g. I8 with I32.
            let lty = self.vreg_types[l as usize];
            let rty = self.vreg_types[r as usize];
            if lty != rty && !lty.is_float() && !rty.is_float() {
                let common = if lty.is_64bit() || rty.is_64bit() {
                    ClangType::Int {
                        bits: 64,
                        signed: !is_unsigned,
                    }
                } else {
                    ClangType::Int {
                        bits: 32,
                        signed: !is_unsigned,
                    }
                };
                l = self.cast_scalar_vreg(l, lhs_ty, &common);
                r = self.cast_scalar_vreg(r, rhs_ty, &common);
            }
            let dst = self.new_vreg(MirType::I32);
            self.emit(MirInst {
                op: MirOp::Cmp,
                ty: MirType::I32,
                aux: cond as u16,
                dst,
                src0: l,
                src1: r,
            });
            return Ok(dst);
        }

        let mty = if res_ty.to_mir_type() == MirType::I8 {
            MirType::I32
        } else {
            res_ty.to_mir_type()
        };
        if !mty.is_float() {
            let target_cty = ClangType::Int {
                bits: if mty.is_64bit() { 64 } else { 32 },
                signed: !res_ty.is_unsigned(),
            };
            if self.vreg_types[l as usize] != mty {
                l = self.cast_scalar_vreg(l, lhs_ty, &target_cty);
            }
            if matches!(op, "<<" | ">>") {
                // Normalize shift amount register width to match shifted value width for AArch64 `lslv`/`lsrv`/`asrv`.
                let amt_cty = ClangType::Int {
                    bits: if mty.is_64bit() { 64 } else { 32 },
                    signed: false,
                };
                if self.vreg_types[r as usize] != mty {
                    r = self.cast_scalar_vreg(r, rhs_ty, &amt_cty);
                }
            } else if self.vreg_types[r as usize] != mty {
                r = self.cast_scalar_vreg(r, rhs_ty, &target_cty);
            }
        }

        let mop = match (op, lhs_ty.is_unsigned(), is_unsigned) {
            ("+", _, _) => MirOp::Add,
            ("-", _, _) => MirOp::Sub,
            ("*", _, _) => MirOp::Mul,
            ("/", _, false) => MirOp::SDiv,
            ("/", _, true) => MirOp::UDiv,
            ("%", _, false) => MirOp::SRem,
            ("%", _, true) => MirOp::URem,
            ("&", _, _) => MirOp::And,
            ("|", _, _) => MirOp::Or,
            ("^", _, _) => MirOp::Xor,
            ("<<", _, _) => MirOp::Shl,
            (">>", false, _) => MirOp::AShr,
            (">>", true, _) => MirOp::LShr,
            _ => return Err(format!("unsupported BinaryOperator `{op}`")),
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
        if res_ty.to_mir_type() == MirType::I8 {
            return Ok(self.cast_scalar_vreg(
                dst,
                &ClangType::Int {
                    bits: 32,
                    signed: true,
                },
                res_ty,
            ));
        }
        Ok(dst)
    }

    fn lower_compound_assign(&mut self, expr: JsonNodeId) -> Result<u32, String> {
        let arena = &self.tu.arena;
        let op = arena.obj_str(expr, "opcode").unwrap_or("+=");
        let base_op = op.strip_suffix('=').unwrap_or("+");
        let inner = arena.inner(expr);
        let lhs = inner[0];
        let rhs = inner[1];

        let lhs_ty = self.expr_clang_type(lhs);
        let rhs_ty = self.expr_clang_type(rhs);
        let comp_ty = arena
            .obj_get(expr, "computeResultType")
            .and_then(|o| {
                arena
                    .obj_str(o, "desugaredQualType")
                    .or_else(|| arena.obj_str(o, "qualType"))
            })
            .map(|q| self.tu.parse_type(q))
            .unwrap_or_else(|| lhs_ty.clone());

        let direct_vreg = self.lower_lvalue_to_direct_vreg(lhs)?;
        let (old_val, addr_opt) = if let Some(vreg) = direct_vreg {
            (vreg, None)
        } else {
            let addr = self.lower_lvalue(lhs)?;
            let loaded = self.emit_scalar_load(addr, &lhs_ty)?;
            (loaded, Some(addr))
        };

        let rhs_val = self.lower_rvalue(rhs, None)?;

        let new_val = if let ClangType::Ptr(pointee) = &lhs_ty
            && (base_op == "+" || base_op == "-")
        {
            let stride = pointee.byte_size(&self.tu.records).max(1);
            self.emit_scaled_ptr_offset(old_val, rhs_val, &rhs_ty, stride, base_op == "-")?
        } else {
            let promoted_l = self.cast_scalar_vreg(old_val, &lhs_ty, &comp_ty);
            let computed =
                self.emit_binary_alu_or_cmp(base_op, promoted_l, &comp_ty, rhs_val, &rhs_ty, &comp_ty)?;
            self.cast_scalar_vreg(computed, &comp_ty, &lhs_ty)
        };

        let mty = lhs_ty.to_mir_type();
        if let Some(vreg) = direct_vreg {
            self.emit(MirInst {
                op: MirOp::Copy,
                ty: mty,
                aux: 0,
                dst: vreg,
                src0: new_val,
                src1: 0,
            });
        } else if let Some(addr) = addr_opt {
            self.emit_scalar_store(addr, &lhs_ty, new_val);
        }
        Ok(new_val)
    }

    fn lower_conditional_op(&mut self, expr: JsonNodeId) -> Result<u32, String> {
        let inner = self.tu.arena.inner(expr);
        let cond_node = inner[0];
        let true_node = inner[1];
        let false_node = inner[2];
        let res_cty = self.expr_clang_type(expr);

        let raw_cond = self.lower_rvalue(cond_node, None)?;
        let cond_b = self.ensure_bool_i32(raw_cond);

        let then_bb = self.new_block();
        let else_bb = self.new_block();
        let join_bb = self.new_block();

        if let ClangType::Record(rid) = res_cty {
            let sz = self.tu.records[rid.0 as usize].layout.total_size;
            let al = self.tu.records[rid.0 as usize].layout.align;
            let slot = self.alloc_stack_slot(sz, al);
            let dst_ptr = self.emit_stack_addr(slot);

            self.emit(MirInst {
                op: MirOp::BrCond,
                ty: MirType::Void,
                aux: else_bb as u16,
                dst: NO_VREG,
                src0: cond_b,
                src1: then_bb as u32,
            });

            self.cur_bb = then_bb;
            self.construct_or_copy_record_into(dst_ptr, rid, true_node, sz, al)?;
            self.emit(MirInst {
                op: MirOp::Br,
                ty: MirType::Void,
                aux: 0,
                dst: NO_VREG,
                src0: join_bb as u32,
                src1: 0,
            });

            self.cur_bb = else_bb;
            self.construct_or_copy_record_into(dst_ptr, rid, false_node, sz, al)?;
            self.emit(MirInst {
                op: MirOp::Br,
                ty: MirType::Void,
                aux: 0,
                dst: NO_VREG,
                src0: join_bb as u32,
                src1: 0,
            });

            self.cur_bb = join_bb;
            return Ok(dst_ptr);
        }

        let mty = res_cty.to_mir_type();
        let res_vreg = if mty == MirType::Void {
            NO_VREG
        } else {
            self.new_vreg(mty)
        };

        self.emit(MirInst {
            op: MirOp::BrCond,
            ty: MirType::Void,
            aux: else_bb as u16,
            dst: NO_VREG,
            src0: cond_b,
            src1: then_bb as u32,
        });

        self.cur_bb = then_bb;
        let tv = self.lower_rvalue(true_node, None)?;
        if res_vreg != NO_VREG {
            let t_cty = self.expr_clang_type(true_node);
            let tc = self.cast_scalar_vreg(tv, &t_cty, &res_cty);
            self.emit(MirInst {
                op: MirOp::Copy,
                ty: mty,
                aux: 0,
                dst: res_vreg,
                src0: tc,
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
        let fv = self.lower_rvalue(false_node, None)?;
        if res_vreg != NO_VREG {
            let f_cty = self.expr_clang_type(false_node);
            let fc = self.cast_scalar_vreg(fv, &f_cty, &res_cty);
            self.emit(MirInst {
                op: MirOp::Copy,
                ty: mty,
                aux: 0,
                dst: res_vreg,
                src0: fc,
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
        Ok(res_vreg)
    }

    // --- Function, Method, Operator & Constructor Call Lowering ---

    fn lower_call_expr(
        &mut self,
        expr: JsonNodeId,
        dst_slot_hint: Option<u32>,
    ) -> Result<u32, String> {
        let arena = &self.tu.arena;
        let inner = arena.inner(expr);
        if inner.is_empty() {
            return Err("empty CallExpr".to_string());
        }
        let callee_expr = unwrap_transparent_expr(arena, inner[0]);
        let (callee_sym, sig_opt) = self.resolve_callee_from_expr(callee_expr)?;
        let ret_cty = self.resolve_call_return_type(expr, sig_opt.as_ref());

        self.emit_call_with_args(
            &callee_sym,
            None,
            &inner[1..],
            sig_opt.as_ref(),
            &ret_cty,
            dst_slot_hint,
        )
    }

    fn lower_cxx_member_call(
        &mut self,
        expr: JsonNodeId,
        dst_slot_hint: Option<u32>,
    ) -> Result<u32, String> {
        let arena = &self.tu.arena;
        let inner = arena.inner(expr);
        if inner.is_empty() {
            return Err("empty CXXMemberCallExpr".to_string());
        }
        let member_node = unwrap_transparent_expr(arena, inner[0]);
        let method_did = arena
            .obj_str(member_node, "referencedMemberDecl")
            .unwrap_or("");
        let sig_opt = self.tu.func_sigs_by_id.get(method_did).cloned();
        let callee_sym = sig_opt
            .as_ref()
            .map(|s| s.symbol_name.clone())
            .or_else(|| arena.obj_str(member_node, "name").map(ToString::to_string))
            .ok_or_else(|| "CXXMemberCallExpr missing callee symbol".to_string())?;

        let is_instance = sig_opt.as_ref().map(|s| s.is_instance_method).unwrap_or(true);
        let is_arrow = arena.obj_bool(member_node, "isArrow").unwrap_or(false);
        let obj_expr = arena.inner(member_node)[0];
        let this_arg = if is_instance {
            Some(if is_arrow {
                self.lower_rvalue(obj_expr, None)?
            } else {
                self.lower_lvalue_or_temp_record(obj_expr)?
            })
        } else {
            let _ = self.lower_lvalue_or_temp_record(obj_expr)?;
            None
        };

        let ret_cty = self.resolve_call_return_type(expr, sig_opt.as_ref());
        self.emit_call_with_args(
            &callee_sym,
            this_arg,
            &inner[1..],
            sig_opt.as_ref(),
            &ret_cty,
            dst_slot_hint,
        )
    }

    fn lower_cxx_operator_call(
        &mut self,
        expr: JsonNodeId,
        dst_slot_hint: Option<u32>,
    ) -> Result<u32, String> {
        let arena = &self.tu.arena;
        let inner = arena.inner(expr);
        if inner.is_empty() {
            return Err("empty CXXOperatorCallExpr".to_string());
        }
        let callee_expr = unwrap_transparent_expr(arena, inner[0]);
        let (callee_sym, sig_opt) = self.resolve_callee_from_expr(callee_expr)?;
        let is_instance_method = sig_opt
            .as_ref()
            .map(|s| s.is_instance_method)
            .unwrap_or_else(|| {
                arena
                    .obj_get(callee_expr, "referencedDecl")
                    .and_then(|rd| arena.obj_str(rd, "kind"))
                    == Some("CXXMethodDecl")
            });

        let (this_arg, rest_args) = if is_instance_method && inner.len() >= 2 {
            let obj_ptr = self.lower_lvalue_or_temp_record(inner[1])?;
            (Some(obj_ptr), &inner[2..])
        } else {
            (None, &inner[1..])
        };

        let ret_cty = self.resolve_call_return_type(expr, sig_opt.as_ref());
        self.emit_call_with_args(
            &callee_sym,
            this_arg,
            rest_args,
            sig_opt.as_ref(),
            &ret_cty,
            dst_slot_hint,
        )
    }

    fn lower_cxx_construct_into_ptr(
        &mut self,
        dst_ptr: u32,
        rid: RecordId,
        expr: JsonNodeId,
    ) -> Result<(), String> {
        let arena = &self.tu.arena;
        let args = arena.inner(expr);
        let ctor_qt = arena
            .obj_get(expr, "ctorType")
            .and_then(|o| arena.obj_str(o, "qualType"))
            .unwrap_or("");
        let rec_size = self.tu.records[rid.0 as usize].layout.total_size;
        let rec_align = self.tu.records[rid.0 as usize].layout.align;

        let matched_ctor = self.tu.records[rid.0 as usize]
            .ctors
            .iter()
            .find(|c| !ctor_qt.is_empty() && c.ctor_qual_type == ctor_qt)
            .or_else(|| {
                self.tu.records[rid.0 as usize]
                    .ctors
                    .iter()
                    .find(|c| c.param_count == args.len())
            })
            .cloned();

        if let Some(ctor) = matched_ctor {
            if ctor.is_implicit || ctor.mangled_name.is_empty() {
                if ctor.is_copy_or_move && !args.is_empty() {
                    let src_ptr = self.lower_lvalue_or_temp_record(args[0])?;
                    self.emit_memcpy_fixed(dst_ptr, src_ptr, rec_size, rec_align);
                } else if args.is_empty() {
                    self.emit_zero_fill(dst_ptr, rec_size, rec_align);
                } else {
                    self.emit_zero_fill(dst_ptr, rec_size, rec_align);
                    let fields = self.tu.records[rid.0 as usize].fields.clone();
                    for (finfo, &arg_node) in fields.iter().zip(args.iter()) {
                        let fp = self.offset_ptr(dst_ptr, finfo.byte_offset);
                        self.store_init_into_address(fp, &finfo.ty, arg_node)?;
                    }
                }
                return Ok(());
            }

            let sig_opt = self.tu.func_sigs_by_id.get(&ctor.decl_id).cloned();
            let _ = self.emit_call_with_args(
                &ctor.mangled_name,
                Some(dst_ptr),
                args,
                sig_opt.as_ref(),
                &ClangType::Void,
                None,
            )?;
            return Ok(());
        }

        // Aggregate / trivial fallback
        self.emit_zero_fill(dst_ptr, rec_size, rec_align);
        let fields = self.tu.records[rid.0 as usize].fields.clone();
        for (finfo, &arg_node) in fields.iter().zip(args.iter()) {
            let fp = self.offset_ptr(dst_ptr, finfo.byte_offset);
            self.store_init_into_address(fp, &finfo.ty, arg_node)?;
        }
        Ok(())
    }

    fn lower_lambda_into_ptr(
        &mut self,
        dst_ptr: u32,
        rid: RecordId,
        lambda_expr: JsonNodeId,
    ) -> Result<(), String> {
        let arena = &self.tu.arena;
        let inner = arena.inner(lambda_expr);
        let rec_size = self.tu.records[rid.0 as usize].layout.total_size;
        let rec_align = self.tu.records[rid.0 as usize].layout.align;
        let fields = self.tu.records[rid.0 as usize].fields.clone();
        if fields.is_empty() {
            self.emit_zero_fill(dst_ptr, rec_size, rec_align);
            return Ok(());
        }
        let capture_inits: Vec<JsonNodeId> = inner
            .iter()
            .copied()
            .skip(1)
            .filter(|&c| arena.kind(c) != "CompoundStmt")
            .collect();
        for (finfo, &init_node) in fields.iter().zip(capture_inits.iter()) {
            let fp = self.offset_ptr(dst_ptr, finfo.byte_offset);
            self.store_init_into_address(fp, &finfo.ty, init_node)?;
        }
        Ok(())
    }

    fn emit_call_with_args(
        &mut self,
        callee_sym: &str,
        this_arg: Option<u32>,
        arg_nodes: &[JsonNodeId],
        sig_opt: Option<&FuncSig>,
        ret_cty: &ClangType,
        dst_slot_hint: Option<u32>,
    ) -> Result<u32, String> {
        // A by-value struct result wider than one register comes back through a caller-provided
        // buffer (AAPCS64 `x8`, SysV hidden first argument) and an HFA in `v0`-`v3`; neither is
        // lowered. Lowering the call anyway would read an indeterminate `x0` as the result.
        let abi_context = format!("calling `{callee_sym}` from `{}`", self.cand.symbol_name);
        if ret_cty.is_wide_float()
            || sig_opt.is_some_and(|s| s.param_tys.iter().any(ClangType::is_wide_float))
        {
            return Err(format!(
                "{WIDE_FLOAT_UNSUPPORTED}: {abi_context} has a `double` / `long double` parameter or result"
            ));
        }
        if !ret_cty.is_reference() {
            check_by_value_record_abi(self.tu, ret_cty, true, &abi_context)?;
        }

        let mut staged_vregs: Vec<(u32, MirType)> = Vec::with_capacity(arg_nodes.len() + 2);
        let param_offset = if let Some(tp) = this_arg {
            staged_vregs.push((tp, MirType::Ptr));
            1usize
        } else {
            0usize
        };

        for (i, &arg_node) in arg_nodes.iter().enumerate() {
            let expected_pty = sig_opt
                .and_then(|s| s.param_tys.get(param_offset + i))
                .cloned();
            if let Some(pty) = &expected_pty
                && pty.is_reference()
            {
                let ref_ptr = self.lower_lvalue(arg_node)?;
                staged_vregs.push((ref_ptr, MirType::Ptr));
                continue;
            }

            let arg_cty = expected_pty
                .clone()
                .unwrap_or_else(|| self.expr_clang_type(arg_node));
            if let ClangType::Record(rid) = arg_cty {
                check_by_value_record_abi(self.tu, &arg_cty, false, &abi_context)?;
                let sz = self.tu.records[rid.0 as usize].layout.total_size.max(1);
                let al = self.tu.records[rid.0 as usize].layout.align.max(1);
                if sz <= 16 {
                    // AAPCS64 & SysV x86_64: pack <= 16-byte struct into 1 or 2 8-byte GPRs!
                    let num_words = sz.div_ceil(8);
                    let pack_slot = self.alloc_stack_slot(num_words * 8, 8);
                    let pack_ptr = self.emit_stack_addr(pack_slot);
                    self.emit_zero_fill(pack_ptr, num_words * 8, 8);
                    self.construct_or_copy_record_into(pack_ptr, rid, arg_node, sz, al)?;
                    for w in 0..num_words {
                        let wp = self.offset_ptr(pack_ptr, w * 8);
                        let word = self.new_vreg(MirType::I64);
                        self.emit(MirInst {
                            op: MirOp::Load,
                            ty: MirType::I64,
                            aux: 0,
                            dst: word,
                            src0: wp,
                            src1: 0,
                        });
                        staged_vregs.push((word, MirType::I64));
                    }
                } else {
                    // > 16-byte struct passed by value on AAPCS64: pass pointer to caller stack copy!
                    let copy_slot = self.alloc_stack_slot(sz, al.max(8));
                    let copy_ptr = self.emit_stack_addr(copy_slot);
                    self.construct_or_copy_record_into(copy_ptr, rid, arg_node, sz, al)?;
                    staged_vregs.push((copy_ptr, MirType::Ptr));
                }
            } else {
                let raw = self.lower_rvalue(arg_node, None)?;
                let actual_ty = self.expr_clang_type(arg_node);
                let val = if let Some(pty) = &expected_pty {
                    self.cast_scalar_vreg(raw, &actual_ty, pty)
                } else {
                    raw
                };
                let mty = self.vreg_types[val as usize];
                // Variadic / narrower C integer promotion: keep `I8` valid in 32-bit GPR arg slot.
                let call_mty = if mty == MirType::I8 {
                    MirType::I32
                } else {
                    mty
                };
                staged_vregs.push((val, call_mty));
            }
        }

        // Emit `CallArg` sequence immediately prior to `Call`!
        for (arg_idx, &(av, aty)) in staged_vregs.iter().enumerate() {
            self.emit(MirInst {
                op: MirOp::CallArg,
                ty: aty,
                aux: arg_idx as u16,
                dst: NO_VREG,
                src0: av,
                src1: 0,
            });
        }

        let sym_id = self.intern_callee(callee_sym);
        let call_ret_mty = abi_return_mir_type(ret_cty, &self.tu.records);
        let dst = if call_ret_mty == MirType::Void {
            NO_VREG
        } else {
            self.new_vreg(call_ret_mty)
        };
        self.emit(MirInst {
            op: MirOp::Call,
            ty: call_ret_mty,
            aux: staged_vregs.len() as u16,
            dst,
            src0: sym_id,
            src1: 0,
        });

        // If returning a <= 8-byte struct by value in `x0`/`rax`, unpack into stack slot and return `Ptr`!
        if !ret_cty.is_reference()
            && let ClangType::Record(rid) = ret_cty
        {
            let sz = self.tu.records[rid.0 as usize].layout.total_size;
            let al = self.tu.records[rid.0 as usize].layout.align;
            let slot = dst_slot_hint.unwrap_or_else(|| self.alloc_stack_slot(sz.max(8), al.max(8)));
            let slot_ptr = self.emit_stack_addr(slot);
            if sz == 8 && al >= 8 {
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I64,
                    aux: 0,
                    dst: NO_VREG,
                    src0: slot_ptr,
                    src1: dst,
                });
            } else {
                let tmp_slot = self.alloc_stack_slot(8, 8);
                let tmp_ptr = self.emit_stack_addr(tmp_slot);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I64,
                    aux: 0,
                    dst: NO_VREG,
                    src0: tmp_ptr,
                    src1: dst,
                });
                self.emit_memcpy_fixed(slot_ptr, tmp_ptr, sz, al);
            }
            return Ok(slot_ptr);
        }

        // The callee may leave bits 16..31 of a `short` result unspecified (AAPCS64).
        if let ClangType::Int { bits: 16, signed } = ret_cty
            && dst != NO_VREG
        {
            return Ok(self.emit_normalize_16(dst, *signed));
        }
        Ok(dst)
    }

    fn resolve_callee_from_expr(
        &self,
        callee_expr: JsonNodeId,
    ) -> Result<(String, Option<FuncSig>), String> {
        let arena = &self.tu.arena;
        if arena.kind(callee_expr) == "DeclRefExpr"
            && let Some(rd) = arena.obj_get(callee_expr, "referencedDecl")
        {
            let did = arena.obj_str(rd, "id").unwrap_or("");
            if let Some(sig) = self.tu.func_sigs_by_id.get(did) {
                return Ok((sig.symbol_name.clone(), Some(sig.clone())));
            }
            let sym = arena
                .obj_str(rd, "mangledName")
                .or_else(|| arena.obj_str(rd, "name"))
                .unwrap_or("");
            if !sym.is_empty() {
                let sig = self.tu.func_sigs_by_symbol.get(sym).cloned();
                return Ok((sym.to_string(), sig));
            }
        }
        Err(format!(
            "unsupported indirect or unresolved callee `{}` in `{}`",
            arena.kind(callee_expr),
            self.cand.symbol_name
        ))
    }

    fn resolve_call_return_type(&self, expr: JsonNodeId, sig_opt: Option<&FuncSig>) -> ClangType {
        if let Some(sig) = sig_opt {
            return sig.ret_ty.clone();
        }
        let vc = self.tu.arena.obj_str(expr, "valueCategory").unwrap_or("prvalue");
        let base = self.expr_clang_type(expr);
        if vc == "lvalue" || vc == "xvalue" {
            ClangType::Ref(Box::new(base))
        } else {
            base
        }
    }

    fn resolve_member_field(
        &self,
        member_expr: JsonNodeId,
        base_expr: JsonNodeId,
        is_arrow: bool,
    ) -> Result<(u32, ClangType), String> {
        let arena = &self.tu.arena;
        if let Some(fid) = arena.obj_str(member_expr, "referencedMemberDecl")
            && let Some(&(rid, f_idx)) = self.tu.field_by_decl_id.get(fid)
        {
            let finfo = &self.tu.records[rid.0 as usize].fields[f_idx];
            return Ok((finfo.byte_offset, finfo.ty.clone()));
        }

        let base_ty = self.expr_clang_type(base_expr);
        let rec_ty = if is_arrow { base_ty.deref_inner() } else { base_ty };
        let fname = arena.obj_str(member_expr, "name").unwrap_or("");
        if let ClangType::Record(rid) = rec_ty {
            for finfo in &self.tu.records[rid.0 as usize].fields {
                if finfo.name == fname {
                    return Ok((finfo.byte_offset, finfo.ty.clone()));
                }
            }
        }
        let _ = &self.tu.record_by_decl_id;
        Err(format!(
            "unknown struct/class field `{fname}` in `{}`",
            self.cand.symbol_name
        ))
    }
}

// ============================================================================
// Helper Utilities: ABI Mapping, Type Parsing, CUDA Builtins & Constexpr Eval
// ============================================================================

const WIDE_FLOAT_UNSUPPORTED: &str = "64-bit double is not yet lowered in MirType without F64";

/// Refuse to lower a function whose code computes with `double` / `long double`.
///
/// `MirType` only has `F32`. Mapping `double` onto it gave `sizeof(double) == 4`, 4-byte loads
/// and stores of 8-byte objects, and `s0` where the ABI says `d0`. Until MIR grows an `F64`, every
/// expression, variable or parameter of such a type inside the function is a compile error.
///
/// The one exception is a `double` literal that is immediately converted to `float`
/// (`float f = 1.5;`, `-0.25` likewise): Clang's own constant conversion is exact there, and the
/// literal is emitted directly as the rounded `f32`.
fn reject_unlowerable_wide_float_uses(
    tu: &TuAstIndex,
    cand: &FuncCandidate,
    ret_ty: &ClangType,
) -> Result<(), String> {
    let arena = &tu.arena;
    let fail = |what: &str, qual_type: &str| {
        Err(format!(
            "{WIDE_FLOAT_UNSUPPORTED}: `{}` has a {what} of type `{qual_type}`",
            cand.symbol_name
        ))
    };
    if ret_ty.is_wide_float() {
        return fail("return value", "double");
    }

    // One parse per distinct type spelling (the keys borrow from the JSON arena).
    let mut parsed: HashMap<&str, ClangType> = HashMap::new();

    let mut stack: Vec<JsonNodeId> = arena.inner(cand.node_id).to_vec();
    while let Some(nid) = stack.pop() {
        if arena.obj_is_empty(nid) {
            continue;
        }
        let kind = arena.kind(nid);
        // Not code of this function: type-only nodes, nested declarations (their bodies are
        // separate candidates), and unevaluated `sizeof` / `alignof` operands.
        if kind.ends_with("Type")
            || matches!(
                kind,
                "TemplateArgument"
                    | "TypedefDecl"
                    | "TypeAliasDecl"
                    | "RecordDecl"
                    | "CXXRecordDecl"
                    | "ClassTemplateSpecializationDecl"
                    | "FunctionDecl"
                    | "CXXMethodDecl"
                    | "UnaryExprOrTypeTraitExpr"
            )
        {
            continue;
        }

        let node_qt = arena
            .canonical_qual_type(nid)
            .or_else(|| arena.raw_qual_type(nid));
        let node_ty = node_qt.map(|qt| &*parsed.entry(qt).or_insert_with(|| tu.parse_type(qt)));
        if let (Some(qt), Some(ty)) = (node_qt, node_ty)
            && ty.is_wide_float()
        {
            return fail(kind, qt);
        }

        // `(float)<double literal>`: folded exactly, see above.
        if kind.ends_with("CastExpr")
            && arena.obj_str(nid, "castKind") == Some("FloatingCast")
            && node_ty == Some(&ClangType::Float32)
            && let Some(&operand) = arena.inner(nid).last()
        {
            let mut cur = operand;
            loop {
                let ck = arena.kind(cur);
                let transparent = ck == "ParenExpr"
                    || (ck == "UnaryOperator"
                        && matches!(arena.obj_str(cur, "opcode"), Some("+" | "-")));
                match arena.inner(cur).last() {
                    Some(&next) if transparent => cur = next,
                    _ => break,
                }
            }
            if arena.kind(cur) == "FloatingLiteral" {
                continue;
            }
        }

        stack.extend_from_slice(arena.inner(nid));
    }
    Ok(())
}

/// `Some((member_count, element_type))` if `ty` is an AAPCS64 homogeneous floating-point
/// aggregate: one to four members, all of the same floating-point type, at any nesting depth.
fn homogeneous_fp_aggregate(
    ty: &ClangType,
    records: &[RecordInfo],
) -> Option<(usize, &'static str)> {
    fn collect(ty: &ClangType, records: &[RecordInfo], out: &mut Vec<&'static str>) -> bool {
        match ty {
            ClangType::Float32 => out.push("float"),
            ClangType::Float64 => out.push("double"),
            ClangType::LongDouble => out.push("long double"),
            ClangType::Record(rid) => {
                for field in &records[rid.0 as usize].fields {
                    if !collect(&field.ty, records, out) {
                        return false;
                    }
                }
            }
            ClangType::Array { elem, len } => {
                if *len > 4 {
                    return false;
                }
                for _ in 0..*len {
                    if !collect(elem, records, out) {
                        return false;
                    }
                }
            }
            _ => return false,
        }
        out.len() <= 4
    }

    if !matches!(ty, ClangType::Record(_)) {
        return None;
    }
    let mut members = Vec::new();
    if !collect(ty, records, &mut members) {
        return None;
    }
    let first = *members.first()?;
    members
        .iter()
        .all(|&m| m == first)
        .then_some((members.len(), first))
}

/// Reject by-value struct traffic that the integer-register lowering would silently get wrong:
/// - results wider than 8 bytes, which need `sret` (AAPCS64 `x8` / SysV hidden pointer);
/// - AAPCS64 HFAs (`struct { float x, y; }`), which travel in `v0`-`v3` rather than `x0`/`x1`.
fn check_by_value_record_abi(
    tu: &TuAstIndex,
    ty: &ClangType,
    is_return: bool,
    context: &str,
) -> Result<(), String> {
    let ClangType::Record(rid) = ty else {
        return Ok(());
    };
    let rec = &tu.records[rid.0 as usize];
    if tu.dialect != SourceDialect::CudaDevice
        && let Some((count, elem)) = homogeneous_fp_aggregate(ty, &tu.records)
    {
        let (verb, role) = if is_return {
            ("returns", "returned")
        } else {
            ("passes", "passed")
        };
        return Err(format!(
            "{context}: struct `{}` is a homogeneous floating-point aggregate (HFA: {count} x `{elem}`); \
             AAPCS64 {verb} it in v0-v{}, which is not lowered, so it cannot be {role} by value \
             (use a pointer/reference)",
            rec.name,
            count - 1
        ));
    }
    let sz = rec.layout.total_size;
    if is_return && sz > 8 {
        return Err(format!(
            "{context}: returning >8-byte struct `{}` ({sz} B) by value requires sret \
             (AAPCS64 `x8` / SysV hidden pointer), which is not lowered; \
             return it through a pointer/reference parameter",
            rec.name
        ));
    }
    Ok(())
}

fn abi_return_mir_type(ret_ty: &ClangType, records: &[RecordInfo]) -> MirType {
    if ret_ty.is_reference() {
        return MirType::Ptr;
    }
    match ret_ty {
        ClangType::Record(rid) => {
            if records[rid.0 as usize].layout.total_size <= 8 {
                MirType::I64
            } else {
                MirType::Ptr
            }
        }
        other => other.to_mir_type(),
    }
}

fn append_abi_param_mir_types(pty: &ClangType, records: &[RecordInfo], out: &mut Vec<MirType>) {
    if pty.is_reference() {
        out.push(MirType::Ptr);
        return;
    }
    if let ClangType::Record(rid) = pty {
        let sz = records[rid.0 as usize].layout.total_size.max(1);
        if sz <= 8 {
            out.push(MirType::I64);
        } else if sz <= 16 {
            out.push(MirType::I64);
            out.push(MirType::I64);
        } else {
            out.push(MirType::Ptr);
        }
    } else {
        out.push(pty.to_mir_type());
    }
}

#[allow(clippy::too_many_arguments)]
fn flatten_mir_func(
    name: String,
    exec_space: ExecSpace,
    linkage: SymLinkage,
    ret_ty: MirType,
    param_tys: Vec<MirType>,
    param_struct_layouts: Vec<Option<(u32, u32)>>,
    vreg_types: Vec<MirType>,
    stack_slots: Vec<MirStackSlot>,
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
                    if (last.aux as u32) != last.src1 {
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
        insts,
        blocks,
        call_symbols,
        shared_vars: Vec::new(),
        inline_asms: Vec::new(),
        liveness: None,
        has_sret: false,
    }
}

fn unwrap_transparent_expr(arena: &JsonArena, mut id: JsonNodeId) -> JsonNodeId {
    loop {
        let k = arena.kind(id);
        if matches!(
            k,
            "ParenExpr"
                | "ExprWithCleanups"
                | "CXXBindTemporaryExpr"
                | "CXXDefaultArgExpr"
                | "CXXDefaultInitExpr"
                | "MaterializeTemporaryExpr"
        ) && let Some(&last) = arena.inner(id).last()
        {
            id = last;
            continue;
        }
        if matches!(
            k,
            "ImplicitCastExpr" | "CXXConstCastExpr" | "CStyleCastExpr"
        ) && matches!(
            arena.obj_str(id, "castKind"),
            Some("NoOp" | "FunctionToPointerDecay")
        ) && let Some(&last) = arena.inner(id).last()
        {
            id = last;
            continue;
        }
        return id;
    }
}

/// Pre-scan function body with an explicit stack to find local `VarDecl`s whose memory address
/// is genuinely taken (`&x`, bound to `T&` reference, or captured by `[&]` lambda).
fn prescan_address_taken_locals(arena: &JsonArena, fnode: JsonNodeId) -> HashSet<String> {
    /// How the value of the expression being visited is consumed by its parent.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Use {
        /// Anything that may need the object's address (`&x`, `T& r = x`, `f_ref(x)`, `[&]`, or
        /// simply a context this scan does not understand).
        Address,
        /// Only the value is read (`LValueToRValue`) or the object is assigned/stepped in place.
        Value,
        /// The result is thrown away (expression statement, comma LHS, `(void)e`).
        Discarded,
    }

    let mut taken = HashSet::new();
    let mut stack: Vec<(JsonNodeId, Use)> = Vec::new();
    for &ch in arena.inner(fnode) {
        if arena.kind(ch) == "CompoundStmt" || arena.kind(ch) == "CXXCtorInitializer" {
            stack.push((ch, Use::Address));
        }
    }

    // In C++, prefix `++x` / `--x`, `x = e` and `x op= e` are themselves lvalues. Their operand
    // needs a real address exactly when the operator's own result does (`int& r = ++x;`,
    // `&(x = 1)`); when the result is merely read (`return ++x;`) or dropped (`++x;`), the
    // operand can stay in a register.
    let operand_use = |node: JsonNodeId, usage: Use| -> Use {
        if usage == Use::Address && arena.obj_str(node, "valueCategory") == Some("lvalue") {
            Use::Address
        } else {
            Use::Value
        }
    };

    while let Some((nid, usage)) = stack.pop() {
        if arena.obj_is_empty(nid) {
            continue;
        }
        let kind = arena.kind(nid);
        match kind {
            "DeclRefExpr" => {
                if usage == Use::Address
                    && let Some(rd) = arena.obj_get(nid, "referencedDecl")
                    && matches!(arena.obj_str(rd, "kind"), Some("VarDecl" | "ParmVarDecl"))
                    && let Some(did) = arena.obj_str(rd, "id")
                {
                    taken.insert(did.to_string());
                }
            }
            "ImplicitCastExpr" | "CStyleCastExpr" | "CXXStaticCastExpr" | "CXXFunctionalCastExpr" => {
                let ck = arena.obj_str(nid, "castKind").unwrap_or("");
                let next = match ck {
                    "LValueToRValue" | "FunctionToPointerDecay" => Use::Value,
                    "ToVoid" => Use::Discarded,
                    "NoOp" if kind == "ImplicitCastExpr" => usage,
                    _ => Use::Address,
                };
                for &ch in arena.inner(nid) {
                    stack.push((ch, next));
                }
            }
            "ParenExpr" | "ExprWithCleanups" | "CXXBindTemporaryExpr" => {
                for &ch in arena.inner(nid) {
                    stack.push((ch, usage));
                }
            }
            // An expression directly under one of these is an expression statement (or a
            // condition, which Clang always wraps in a value cast): its result is not used.
            "CompoundStmt" | "IfStmt" | "WhileStmt" | "DoStmt" | "ForStmt" | "SwitchStmt"
            | "CaseStmt" | "DefaultStmt" | "LabelStmt" | "AttributedStmt" => {
                for &ch in arena.inner(nid) {
                    stack.push((ch, Use::Discarded));
                }
            }
            "BinaryOperator" => {
                let op = arena.obj_str(nid, "opcode").unwrap_or("");
                let inner = arena.inner(nid);
                if op == "=" && inner.len() == 2 {
                    stack.push((inner[0], operand_use(nid, usage)));
                    stack.push((inner[1], Use::Address));
                } else if op == "," && inner.len() == 2 {
                    stack.push((inner[0], Use::Discarded));
                    stack.push((inner[1], usage));
                } else {
                    for &ch in inner {
                        stack.push((ch, Use::Address));
                    }
                }
            }
            "CompoundAssignOperator" => {
                let inner = arena.inner(nid);
                if inner.len() == 2 {
                    stack.push((inner[0], operand_use(nid, usage)));
                    stack.push((inner[1], Use::Address));
                } else {
                    for &ch in inner {
                        stack.push((ch, Use::Address));
                    }
                }
            }
            "UnaryOperator" => {
                let op = arena.obj_str(nid, "opcode").unwrap_or("");
                let child_use = if matches!(op, "++" | "--") {
                    operand_use(nid, usage)
                } else {
                    Use::Address
                };
                for &ch in arena.inner(nid) {
                    stack.push((ch, child_use));
                }
            }
            _ => {
                for &ch in arena.inner(nid) {
                    stack.push((ch, Use::Address));
                }
            }
        }
    }

    taken
}

/// Prefix `++e` / `--e`, `a = b`, `a op= b`: operators whose lowering already yields the value
/// that was just stored, and which are lvalues in C++.
fn is_value_yielding_lvalue_op(arena: &JsonArena, node: JsonNodeId) -> bool {
    match arena.kind(node) {
        "UnaryOperator" => {
            matches!(arena.obj_str(node, "opcode"), Some("++" | "--"))
                && !arena.obj_bool(node, "isPostfix").unwrap_or(false)
        }
        "BinaryOperator" => arena.obj_str(node, "opcode") == Some("="),
        "CompoundAssignOperator" => true,
        _ => false,
    }
}

fn try_match_cuda_builtin_member(arena: &JsonArena, member_expr: JsonNodeId) -> Option<u16> {
    let field = arena.obj_str(member_expr, "name")?;
    let base = unwrap_transparent_expr(arena, *arena.inner(member_expr).first()?);
    let base_name = if arena.kind(base) == "DeclRefExpr" {
        arena
            .obj_get(base, "referencedDecl")
            .and_then(|rd| arena.obj_str(rd, "name"))?
    } else if arena.kind(base) == "OpaqueValueExpr" {
        let sub = unwrap_transparent_expr(arena, *arena.inner(base).first()?);
        arena
            .obj_get(sub, "referencedDecl")
            .and_then(|rd| arena.obj_str(rd, "name"))?
    } else {
        return None;
    };

    match (base_name, field) {
        ("threadIdx", "x" | "__fetch_builtin_x") => Some(0),
        ("threadIdx", "y" | "__fetch_builtin_y") => Some(1),
        ("threadIdx", "z" | "__fetch_builtin_z") => Some(2),
        ("blockIdx", "x" | "__fetch_builtin_x") => Some(3),
        ("blockIdx", "y" | "__fetch_builtin_y") => Some(4),
        ("blockIdx", "z" | "__fetch_builtin_z") => Some(5),
        ("blockDim", "x" | "__fetch_builtin_x") => Some(6),
        ("blockDim", "y" | "__fetch_builtin_y") => Some(7),
        ("blockDim", "z" | "__fetch_builtin_z") => Some(8),
        ("gridDim", "x" | "__fetch_builtin_x") => Some(9),
        _ => None,
    }
}

fn try_match_cuda_pseudo_object(arena: &JsonArena, node: JsonNodeId) -> Option<u16> {
    let mut stack = vec![node];
    let mut reg_obj: Option<&str> = None;
    let mut axis: Option<&str> = None;
    while let Some(cur) = stack.pop() {
        let k = arena.kind(cur);
        if k == "MemberExpr" {
            if let Some(code) = try_match_cuda_builtin_member(arena, cur) {
                return Some(code);
            }
            if let Some(mname) = arena.obj_str(cur, "name") {
                if mname.ends_with("_x") || mname == "x" {
                    axis = Some("x");
                } else if mname.ends_with("_y") || mname == "y" {
                    axis = Some("y");
                } else if mname.ends_with("_z") || mname == "z" {
                    axis = Some("z");
                }
            }
        } else if k == "DeclRefExpr"
            && let Some(rd) = arena.obj_get(cur, "referencedDecl")
            && let Some(rn) = arena.obj_str(rd, "name")
        {
            if matches!(rn, "threadIdx" | "blockIdx" | "blockDim" | "gridDim") {
                reg_obj = Some(rn);
            } else if rn.contains("__fetch_builtin_x") {
                axis = Some("x");
            } else if rn.contains("__fetch_builtin_y") {
                axis = Some("y");
            } else if rn.contains("__fetch_builtin_z") {
                axis = Some("z");
            }
        }
        for &ch in arena.inner(cur) {
            stack.push(ch);
        }
    }
    match (reg_obj?, axis?) {
        ("threadIdx", "x") => Some(0),
        ("threadIdx", "y") => Some(1),
        ("threadIdx", "z") => Some(2),
        ("blockIdx", "x") => Some(3),
        ("blockIdx", "y") => Some(4),
        ("blockIdx", "z") => Some(5),
        ("blockDim", "x") => Some(6),
        ("blockDim", "y") => Some(7),
        ("blockDim", "z") => Some(8),
        ("gridDim", "x") => Some(9),
        _ => None,
    }
}

fn detect_cuda_exec_space(arena: &JsonArena, fnode: JsonNodeId) -> ExecSpace {
    let mut is_global = false;
    let mut is_device = false;
    let mut is_host = false;
    for &ch in arena.inner(fnode) {
        match arena.kind(ch) {
            "CUDAGlobalAttr" => is_global = true,
            "CUDADeviceAttr" => is_device = true,
            "CUDAHostAttr" => is_host = true,
            _ => {}
        }
    }
    if is_global {
        ExecSpace::GlobalKernel
    } else if is_device && is_host {
        ExecSpace::HostDevice
    } else if is_device {
        ExecSpace::Device
    } else {
        ExecSpace::Host
    }
}

fn classify_symbol_linkage(
    arena: &JsonArena,
    fnode: JsonNodeId,
    enclosing_record: Option<RecordId>,
    records: &[RecordInfo],
    dialect: SourceDialect,
    in_anonymous_namespace: bool,
) -> SymLinkage {
    if dialect == SourceDialect::CudaDevice {
        return SymLinkage::Global;
    }
    let kind = arena.kind(fnode);
    // Anything declared inside an unnamed `namespace { ... }` has internal linkage: free functions,
    // `inline` functions, classes and their methods, and template instantiations alike. This must
    // win over the vague-linkage (`STB_WEAK`) rules below, or two TUs' unrelated private helpers
    // that happen to share a mangled name would be deduplicated into one body.
    if in_anonymous_namespace
        || arena
            .obj_str(fnode, "mangledName")
            .is_some_and(|m| m.contains("12_GLOBAL__N_1"))
    {
        return SymLinkage::Local;
    }
    // Lambda `operator()` has internal linkage (`_ZZ...`).
    if let Some(rid) = enclosing_record
        && records[rid.0 as usize].is_lambda
    {
        return SymLinkage::Local;
    }
    // File-scope `static` free function (`STB_LOCAL`). (Note: `static` on a `CXXMethodDecl`
    // means a static class member method, NOT internal TU linkage!)
    if kind == "FunctionDecl" && arena.obj_str(fnode, "storageClass") == Some("static") {
        return SymLinkage::Local;
    }
    // Template instantiations, methods/constructors of class templates, inline functions,
    // `constexpr` functions, and in-class C++ method/constructor definitions have vague linkage (`STB_WEAK`)!
    if arena.obj_str(fnode, "TemplateInstantiationPattern").is_some()
        || arena.obj_str(fnode, "templateSpecializationKind").is_some()
        || arena.obj_bool(fnode, "inline").unwrap_or(false)
        || arena.obj_bool(fnode, "constexpr").unwrap_or(false)
        || (enclosing_record.is_some()
            && matches!(kind, "CXXMethodDecl" | "CXXConstructorDecl" | "CXXConversionDecl"))
    {
        return SymLinkage::Weak;
    }
    SymLinkage::Global
}

/// 64-bit FNV-1a fingerprint of a function definition's Clang AST subtree.
///
/// Everything that is specific to one frontend invocation rather than to the code is left out:
/// node addresses (`"id"`, `"previousDecl"`, `"referencedMemberDecl"`, ... - any `0x...` string),
/// source positions (`"loc"`, `"range"`), and the per-TU `isUsed` / `isReferenced` bits. What is
/// left - node kinds, opcodes, literal values, names, types, cast kinds, child order - is the
/// same in two TUs exactly when Clang saw the same definition in both.
fn ast_body_fingerprint(arena: &JsonArena, fnode: JsonNodeId) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    fn mix(h: &mut u64, bytes: &[u8]) {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(FNV_PRIME);
        }
    }
    fn is_node_address(s: &str) -> bool {
        s.len() > 2
            && s.starts_with("0x")
            && s.as_bytes()[2..].iter().all(u8::is_ascii_hexdigit)
    }
    enum Item {
        Value(JsonNodeId),
        CloseObject,
        CloseArray,
    }

    let mut h = FNV_OFFSET;
    let mut stack = vec![Item::Value(fnode)];
    while let Some(item) = stack.pop() {
        let id = match item {
            Item::Value(id) => id,
            Item::CloseObject => {
                mix(&mut h, b"}");
                continue;
            }
            Item::CloseArray => {
                mix(&mut h, b"]");
                continue;
            }
        };
        match arena.node(id) {
            JsonNode::Null => mix(&mut h, b"n"),
            JsonNode::Bool(b) => mix(&mut h, &[b'b', u8::from(b)]),
            JsonNode::Int(i) => {
                mix(&mut h, b"i");
                mix(&mut h, &i.to_le_bytes());
            }
            JsonNode::Uint(u) => {
                mix(&mut h, b"u");
                mix(&mut h, &u.to_le_bytes());
            }
            JsonNode::Float(f) => {
                mix(&mut h, b"f");
                mix(&mut h, &f.to_bits().to_le_bytes());
            }
            JsonNode::Str(sref) => {
                mix(&mut h, b"s");
                mix(&mut h, arena.str_slice(sref).as_bytes());
                mix(&mut h, &[0xff]);
            }
            JsonNode::Array { .. } => {
                mix(&mut h, b"[");
                stack.push(Item::CloseArray);
                for &elem in arena.array_slice(id).iter().rev() {
                    stack.push(Item::Value(elem));
                }
            }
            JsonNode::Object { .. } => {
                mix(&mut h, b"{");
                stack.push(Item::CloseObject);
                // Children are pushed in reverse so they pop in document order; keys are mixed
                // here, in reverse too, which is just as deterministic.
                for &(key_ref, val) in arena.obj_fields(id).iter().rev() {
                    let key = arena.str_slice(key_ref);
                    if matches!(key, "id" | "loc" | "range" | "isUsed" | "isReferenced") {
                        continue;
                    }
                    if arena.as_str(val).is_some_and(is_node_address) {
                        continue;
                    }
                    mix(&mut h, b"k");
                    mix(&mut h, key.as_bytes());
                    mix(&mut h, &[0xff]);
                    stack.push(Item::Value(val));
                }
            }
        }
    }
    h
}

fn collect_referenced_callees(
    arena: &JsonArena,
    fnode: JsonNodeId,
    env: TypeEnv<'_>,
    records: &[RecordInfo],
) -> (Vec<String>, Vec<String>) {
    let mut ids = Vec::new();
    let mut syms = Vec::new();
    let mut stack = vec![fnode];
    while let Some(cur) = stack.pop() {
        if arena.obj_is_empty(cur) {
            continue;
        }
        match arena.kind(cur) {
            "DeclRefExpr" => {
                if let Some(rd) = arena.obj_get(cur, "referencedDecl") {
                    if let Some(did) = arena.obj_str(rd, "id") {
                        ids.push(did.to_string());
                    }
                    if let Some(m) = arena.obj_str(rd, "mangledName") {
                        syms.push(m.to_string());
                    }
                }
            }
            "MemberExpr" => {
                if let Some(md) = arena.obj_str(cur, "referencedMemberDecl") {
                    ids.push(md.to_string());
                }
            }
            "CXXConstructExpr" | "CXXTemporaryObjectExpr" => {
                if let Some(qt) = arena.canonical_qual_type(cur).or_else(|| arena.raw_qual_type(cur))
                    && let ClangType::Record(rid) = parse_qual_type_env(qt, env, 0)
                {
                    for ctor in &records[rid.0 as usize].ctors {
                        if !ctor.decl_id.is_empty() {
                            ids.push(ctor.decl_id.clone());
                        }
                        if !ctor.mangled_name.is_empty() {
                            syms.push(ctor.mangled_name.clone());
                        }
                    }
                }
            }
            "LambdaExpr" => {
                if let Some(&rec) = arena.inner(cur).first() {
                    for &ch in arena.inner(rec) {
                        if arena.kind(ch) == "CXXMethodDecl"
                            && let Some(did) = arena.obj_str(ch, "id")
                        {
                            ids.push(did.to_string());
                        }
                    }
                }
            }
            _ => {}
        }
        for &ch in arena.inner(cur) {
            stack.push(ch);
        }
    }
    (ids, syms)
}

fn extract_node_file<'a>(arena: &'a JsonArena, nid: JsonNodeId) -> Option<&'a str> {
    if let Some(loc) = arena.obj_get(nid, "loc") {
        if let Some(f) = arena.obj_str(loc, "file") {
            return Some(f);
        }
        if let Some(exp) = arena.obj_get(loc, "expansionLoc")
            && let Some(f) = arena.obj_str(exp, "file")
        {
            return Some(f);
        }
    }
    if let Some(rng) = arena.obj_get(nid, "range")
        && let Some(beg) = arena.obj_get(rng, "begin")
    {
        if let Some(f) = arena.obj_str(beg, "file") {
            return Some(f);
        }
        if let Some(exp) = arena.obj_get(beg, "expansionLoc")
            && let Some(f) = arena.obj_str(exp, "file")
        {
            return Some(f);
        }
    }
    None
}

fn extract_included_from_is_sys(arena: &JsonArena, nid: JsonNodeId) -> bool {
    let check_loc = |loc_id: JsonNodeId| -> bool {
        if let Some(inc) = arena.obj_get(loc_id, "includedFrom")
            && let Some(f) = arena.obj_str(inc, "file")
            && is_system_or_synthetic_header(f)
        {
            return true;
        }
        false
    };
    if let Some(loc) = arena.obj_get(nid, "loc") && check_loc(loc) {
        return true;
    }
    false
}

fn node_has_child_kind(arena: &JsonArena, nid: JsonNodeId, target_kind: &str) -> bool {
    arena.inner(nid).iter().any(|&c| arena.kind(c) == target_kind)
}

fn extract_captured_var_decl_id(arena: &JsonArena, init_node: JsonNodeId) -> Option<String> {
    let mut cur = init_node;
    for _ in 0..8 {
        if arena.kind(cur) == "DeclRefExpr" {
            return arena
                .obj_get(cur, "referencedDecl")
                .and_then(|rd| arena.obj_str(rd, "id"))
                .map(ToString::to_string);
        }
        let inner = arena.inner(cur);
        cur = *inner.last()?;
    }
    None
}

fn format_template_args_suffix(arena: &JsonArena, spec_node: JsonNodeId) -> String {
    let mut parts = Vec::new();
    for &ch in arena.inner(spec_node) {
        if arena.kind(ch) == "TemplateArgument" {
            append_template_arg_text(arena, ch, &mut parts);
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("<{}>", parts.join(", "))
    }
}

fn append_template_arg_text(arena: &JsonArena, arg_node: JsonNodeId, out: &mut Vec<String>) {
    if arena.obj_bool(arg_node, "isPack").unwrap_or(false) {
        for &sub in arena.inner(arg_node) {
            append_template_arg_text(arena, sub, out);
        }
        return;
    }
    if let Some(qt) = arena.canonical_qual_type(arg_node).or_else(|| arena.raw_qual_type(arg_node)) {
        out.push(qt.to_string());
    } else if let Some(vs) = arena.obj_str(arg_node, "value") {
        out.push(vs.to_string());
    } else if let Some(vi) = arena.obj_i64(arg_node, "value") {
        out.push(vi.to_string());
    }
}

fn extract_function_return_type(
    arena: &JsonArena,
    fnode: JsonNodeId,
    env: TypeEnv<'_>,
) -> ClangType {
    let fqt = arena
        .canonical_qual_type(fnode)
        .or_else(|| arena.raw_qual_type(fnode))
        .unwrap_or("void ()");
    // Function qualType has the form `<return_type> (<param_types...>) [const] [noexcept]`.
    // Find the top-level parameter list `(` outside `<...>`.
    let bytes = fqt.as_bytes();
    let mut angle_depth = 0i32;
    let mut paren_start = None;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'<' => angle_depth += 1,
            b'>' => angle_depth = (angle_depth - 1).max(0),
            b'(' if angle_depth == 0 => {
                // Skip function-pointer return syntax `(*`
                let rest = fqt[i + 1..].trim_start();
                if !rest.starts_with('*') && !rest.starts_with('&') {
                    paren_start = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let ret_slice = match paren_start {
        Some(idx) => fqt[..idx].trim(),
        None => fqt.trim(),
    };
    parse_qual_type_env(ret_slice, env, 0)
}

fn strip_outer_ptr_or_ref(qt: &str) -> Option<&str> {
    let t = qt.trim();
    if let Some(s) = t.strip_suffix("&&") {
        return Some(s.trim());
    }
    if let Some(s) = t.strip_suffix('&') {
        return Some(s.trim());
    }
    if let Some(s) = t.strip_suffix('*') {
        return Some(s.trim());
    }
    None
}

fn clean_type_key(qt: &str) -> String {
    let mut s = qt.trim();
    loop {
        if let Some(rest) = s.strip_prefix("const ") {
            s = rest.trim();
        } else if let Some(rest) = s.strip_prefix("volatile ") {
            s = rest.trim();
        } else if let Some(rest) = s.strip_prefix("struct ") {
            s = rest.trim();
        } else if let Some(rest) = s.strip_prefix("class ") {
            s = rest.trim();
        } else if let Some(rest) = s.strip_prefix("union ") {
            s = rest.trim();
        } else if let Some(rest) = s.strip_suffix(" const") {
            s = rest.trim();
        } else if let Some(rest) = s.strip_suffix(" volatile") {
            s = rest.trim();
        } else {
            break;
        }
    }
    s.to_string()
}

/// Index of `TypedefDecl` / `TypeAliasDecl` names -> underlying (desugared) Clang type strings.
///
/// Clang's JSON dumper only emits `desugaredQualType` when the *top-level* type node is sugar, so
/// `std::uint64_t ()` (`FunctionProtoType`), `std::uint16_t *` (`PointerType`) and
/// `my_alias [4]` (`ConstantArrayType`) all arrive with nothing but the sugared spelling. The
/// leaf of every such type string is resolved against this index.
#[derive(Clone, Debug, Default)]
struct TypedefIndex {
    /// Namespace-scope aliases keyed by their qualified name (`ns::name`, or `name` at global scope).
    by_qualified: HashMap<String, String>,
    /// Every alias keyed by its unqualified name; `None` once two scopes disagree on the type.
    by_short: HashMap<String, Option<String>>,
}

impl TypedefIndex {
    fn insert(&mut self, ns_prefix: &str, name: &str, underlying: &str, nested_scope: bool) {
        if name.is_empty() || underlying.is_empty() || underlying == name {
            return;
        }
        if !nested_scope {
            let qualified = if ns_prefix.is_empty() {
                name.to_string()
            } else {
                format!("{ns_prefix}::{name}")
            };
            self.by_qualified
                .entry(qualified)
                .or_insert_with(|| underlying.to_string());
        }
        match self.by_short.get_mut(name) {
            None => {
                self.by_short
                    .insert(name.to_string(), Some(underlying.to_string()));
            }
            Some(slot) => {
                if slot.as_deref() != Some(underlying) {
                    *slot = None;
                }
            }
        }
    }

    fn lookup(&self, cleaned: &str) -> Option<&str> {
        let key = cleaned.trim_start_matches("::");
        if let Some(u) = self.by_qualified.get(key) {
            return Some(u.as_str());
        }
        if let Some(rest) = key.strip_prefix("std::")
            && let Some(u) = self.by_qualified.get(rest)
        {
            return Some(u.as_str());
        }
        let short = match key.rfind("::") {
            Some(pos) if !key.contains('<') => &key[pos + 2..],
            Some(_) => return None,
            None => key,
        };
        if short != key
            && let Some(u) = self.by_qualified.get(short)
        {
            return Some(u.as_str());
        }
        self.by_short.get(short).and_then(|u| u.as_deref())
    }
}

/// Name-resolution environment for `parse_qual_type_env`.
#[derive(Clone, Copy)]
struct TypeEnv<'a> {
    records: &'a HashMap<String, RecordId>,
    typedefs: Option<&'a TypedefIndex>,
}

/// Parse Clang's `qualType` / `desugaredQualType` string into a `ClangType`.
///
/// Without a TU typedef index this still resolves the `<cstdint>` / `<cstddef>` fixed-width names
/// (with or without a `std::` / `::` prefix) for the LP64 targets the bridge supports.
pub fn parse_clang_qual_type(
    raw_qt: &str,
    record_by_type_name: &HashMap<String, RecordId>,
) -> ClangType {
    parse_qual_type_env(
        raw_qt,
        TypeEnv {
            records: record_by_type_name,
            typedefs: None,
        },
        0,
    )
}

fn parse_qual_type_env(raw_qt: &str, env: TypeEnv<'_>, depth: u32) -> ClangType {
    let mut s = raw_qt.trim();
    // Strip trailing CVR qualifiers (`* __restrict`, `* const`, etc.)
    loop {
        if let Some(r) = s.strip_suffix("__restrict") {
            s = r.trim();
        } else if let Some(r) = s.strip_suffix("__restrict__") {
            s = r.trim();
        } else if let Some(r) = s.strip_suffix("restrict")
            && r.ends_with(['*', ' '])
        {
            s = r.trim();
        } else {
            break;
        }
    }

    // Function pointer / reference to array `(*)` / `(&)` at top level
    if !has_top_level_suffix(s, b'&') && !has_top_level_suffix(s, b'*') {
        if s.contains("(*)") || s.contains("(*const)") {
            return ClangType::Ptr(Box::new(ClangType::Void));
        }
        if s.contains("(&)") {
            return ClangType::Ref(Box::new(ClangType::Void));
        }
    }

    // Fixed-size or incomplete array `T [N]` / `T []`
    if s.ends_with(']')
        && let Some(open_br) = find_matching_open_bracket(s)
    {
        let elem_str = s[..open_br].trim();
        let len_str = s[open_br + 1..s.len() - 1].trim();
        let elem = parse_qual_type_env(elem_str, env, depth);
        if len_str.is_empty() {
            return ClangType::Ptr(Box::new(elem));
        }
        let len = len_str.parse::<u32>().unwrap_or(1);
        return ClangType::Array {
            elem: Box::new(elem),
            len,
        };
    }

    // Top-level rvalue/lvalue reference (`T &&` or `T &`)
    if has_top_level_suffix(s, b'&') {
        let inner_s = if let Some(r) = s.strip_suffix("&&") {
            r.trim()
        } else {
            s.strip_suffix('&').unwrap_or(s).trim()
        };
        return ClangType::Ref(Box::new(parse_qual_type_env(inner_s, env, depth)));
    }

    // Strip trailing `const` / `volatile` after `*` (e.g. `float *const`)
    let mut ptr_check = s;
    loop {
        if let Some(r) = ptr_check.strip_suffix("const")
            && r.trim_end().ends_with('*')
        {
            ptr_check = r.trim();
        } else if let Some(r) = ptr_check.strip_suffix("volatile")
            && r.trim_end().ends_with('*')
        {
            ptr_check = r.trim();
        } else {
            break;
        }
    }
    if has_top_level_suffix(ptr_check, b'*') {
        let inner_s = ptr_check.strip_suffix('*').unwrap_or(ptr_check).trim();
        return ClangType::Ptr(Box::new(parse_qual_type_env(inner_s, env, depth)));
    }

    let cleaned = clean_type_key(s);
    if let Some(&rid) = env.records.get(&cleaned) {
        return ClangType::Record(rid);
    }
    if let Some(builtin) = builtin_keyword_type(&cleaned) {
        return builtin;
    }
    // `TypedefDecl` / `TypeAliasDecl` indexed from this TU's AST (`std::uint64_t`, `my_u64`, ...).
    if depth < 8
        && let Some(typedefs) = env.typedefs
        && let Some(underlying) = typedefs.lookup(&cleaned)
    {
        return parse_qual_type_env(underlying, env, depth + 1);
    }
    // No index (or a miss): the `<cstdint>` / `<cstddef>` names have one meaning on LP64.
    let unqualified = cleaned.trim_start_matches("::");
    let unqualified = unqualified.strip_prefix("std::").unwrap_or(unqualified);
    if let Some(fixed) = std_fixed_width_type(unqualified) {
        return fixed;
    }

    match cleaned.as_str() {
        "std::nullptr_t" | "nullptr_t" | "decltype(nullptr)" => {
            ClangType::Ptr(Box::new(ClangType::Void))
        }
        _ => ClangType::Int {
            bits: 32,
            signed: true,
        },
    }
}

/// Types spelled with language keywords: these can never be typedef names.
fn builtin_keyword_type(cleaned: &str) -> Option<ClangType> {
    let int = |bits: u8, signed: bool| Some(ClangType::Int { bits, signed });
    match cleaned {
        "void" => Some(ClangType::Void),
        "bool" | "_Bool" => Some(ClangType::Bool),
        "char" | "signed char" => int(8, true),
        "unsigned char" | "char8_t" => int(8, false),
        "short" | "short int" | "signed short" | "signed short int" => int(16, true),
        "unsigned short" | "unsigned short int" | "char16_t" => int(16, false),
        "int" | "signed" | "signed int" | "wchar_t" => int(32, true),
        "unsigned" | "unsigned int" | "char32_t" => int(32, false),
        "long"
        | "long int"
        | "signed long"
        | "signed long int"
        | "long long"
        | "long long int"
        | "signed long long"
        | "signed long long int" => int(64, true),
        "unsigned long"
        | "unsigned long int"
        | "unsigned long long"
        | "unsigned long long int" => int(64, false),
        "float" => Some(ClangType::Float32),
        "double" => Some(ClangType::Float64),
        "long double" | "__float128" | "_Float128" => Some(ClangType::LongDouble),
        _ => None,
    }
}

/// `<cstdint>` / `<cstddef>` / `<sys/types.h>` names on the LP64 targets (`aarch64`, `x86_64` Linux).
fn std_fixed_width_type(name: &str) -> Option<ClangType> {
    let int = |bits: u8, signed: bool| Some(ClangType::Int { bits, signed });
    match name {
        "int8_t" | "__int8_t" => int(8, true),
        "uint8_t" | "__uint8_t" => int(8, false),
        "int16_t" | "__int16_t" => int(16, true),
        "uint16_t" | "__uint16_t" => int(16, false),
        "int32_t" | "__int32_t" => int(32, true),
        "uint32_t" | "__uint32_t" => int(32, false),
        "int64_t" | "__int64_t" | "ssize_t" | "ptrdiff_t" | "intptr_t" | "intmax_t" => {
            int(64, true)
        }
        "uint64_t" | "__uint64_t" | "size_t" | "uintptr_t" | "uintmax_t" => int(64, false),
        _ => None,
    }
}

fn has_top_level_suffix(s: &str, ch: u8) -> bool {
    let bytes = s.as_bytes();
    if bytes.last().copied() != Some(ch) {
        return false;
    }
    let mut angle = 0i32;
    let mut paren = 0i32;
    for &b in &bytes[..bytes.len() - 1] {
        match b {
            b'<' => angle += 1,
            b'>' => angle = (angle - 1).max(0),
            b'(' => paren += 1,
            b')' => paren = (paren - 1).max(0),
            _ => {}
        }
    }
    angle == 0 && paren == 0
}

fn find_matching_open_bracket(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    for (idx, &b) in bytes.iter().enumerate().rev() {
        if b == b']' {
            depth += 1;
        } else if b == b'[' {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

fn parse_int_str(s: &str) -> Option<i64> {
    let t = s.trim();
    if let Ok(v) = t.parse::<i64>() {
        return Some(v);
    }
    if let Ok(u) = t.parse::<u64>() {
        return Some(u as i64);
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X"))
        && let Ok(u) = u64::from_str_radix(hex, 16)
    {
        return Some(u as i64);
    }
    None
}

fn eval_constexpr_bool(
    arena: &JsonArena,
    node: JsonNodeId,
    const_vars: &HashMap<String, ConstVal>,
) -> Option<bool> {
    let cv = eval_constexpr_ast(
        arena,
        node,
        const_vars,
        &HashMap::new(),
        &HashMap::new(),
        0,
    )?;
    Some(match cv {
        ConstVal::Int(v) => v != 0,
        ConstVal::Float(f) => f != 0.0,
    })
}

/// The C type of a constant-expression node, if it carries one.
fn const_node_type(arena: &JsonArena, node: JsonNodeId) -> Option<ClangType> {
    arena
        .canonical_qual_type(node)
        .or_else(|| arena.raw_qual_type(node))
        .map(|qt| parse_clang_qual_type(qt, &HashMap::new()))
}

/// Reduce `v` to the value an object of integer type `ty` holds: truncated to the type's width
/// and re-extended by its signedness (`uint32_t` 2^32-2 stays `4294967294`, `int32_t` wraps to
/// `-2`). 64-bit and non-integer types are left alone; `uint64_t` keeps its bit pattern.
fn wrap_const_int(v: i64, ty: Option<&ClangType>) -> i64 {
    match ty {
        Some(ClangType::Bool) => i64::from(v != 0),
        Some(ClangType::Int { bits: 8, signed: true }) => i64::from(v as i8),
        Some(ClangType::Int { bits: 8, signed: false }) => i64::from(v as u8),
        Some(ClangType::Int { bits: 16, signed: true }) => i64::from(v as i16),
        Some(ClangType::Int { bits: 16, signed: false }) => i64::from(v as u16),
        Some(ClangType::Int { bits: 32, signed: true }) => i64::from(v as i32),
        Some(ClangType::Int { bits: 32, signed: false }) => i64::from(v as u32),
        _ => v,
    }
}

fn eval_constexpr_ast(
    arena: &JsonArena,
    node: JsonNodeId,
    const_vars: &HashMap<String, ConstVal>,
    constexpr_funcs: &HashMap<String, JsonNodeId>,
    local_env: &HashMap<String, ConstVal>,
    depth: usize,
) -> Option<ConstVal> {
    if depth > 32 || arena.obj_is_empty(node) {
        return None;
    }
    match arena.kind(node) {
        "ConstantExpr" => {
            if let Some(vs) = arena.obj_str(node, "value") {
                if vs == "true" {
                    return Some(ConstVal::Int(1));
                }
                if vs == "false" {
                    return Some(ConstVal::Int(0));
                }
                if let Some(iv) = parse_int_str(vs) {
                    return Some(ConstVal::Int(wrap_const_int(
                        iv,
                        const_node_type(arena, node).as_ref(),
                    )));
                }
                if let Ok(fv) = vs.parse::<f32>() {
                    return Some(ConstVal::Float(fv));
                }
            }
            arena
                .inner(node)
                .last()
                .and_then(|&s| eval_constexpr_ast(arena, s, const_vars, constexpr_funcs, local_env, depth + 1))
        }
        "IntegerLiteral" => arena
            .obj_str(node, "value")
            .and_then(parse_int_str)
            .or_else(|| arena.obj_i64(node, "value"))
            .map(|v| ConstVal::Int(wrap_const_int(v, const_node_type(arena, node).as_ref()))),
        "CXXBoolLiteralExpr" => arena
            .obj_bool(node, "value")
            .map(|b| ConstVal::Int(i64::from(b))),
        "CharacterLiteral" => arena.obj_i64(node, "value").map(ConstVal::Int),
        "FloatingLiteral" => arena
            .obj_str(node, "value")
            .and_then(|s| s.parse::<f32>().ok())
            .map(ConstVal::Float),
        "ParenExpr" | "ExprWithCleanups" | "SubstNonTypeTemplateParmExpr" | "CXXDefaultArgExpr" => arena
            .inner(node)
            .last()
            .and_then(|&s| eval_constexpr_ast(arena, s, const_vars, constexpr_funcs, local_env, depth + 1)),
        "ImplicitCastExpr" | "CStyleCastExpr" | "CXXStaticCastExpr" | "CXXFunctionalCastExpr" => {
            let &sub = arena.inner(node).last()?;
            let v = eval_constexpr_ast(arena, sub, const_vars, constexpr_funcs, local_env, depth + 1)?;
            let dst_ty = const_node_type(arena, node);
            // A conversion changes the value: `(uint32_t)-2` is 4294967294, `(int)3.7f` is 3.
            Some(match (arena.obj_str(node, "castKind").unwrap_or(""), v) {
                ("IntegralToFloating", ConstVal::Int(i)) => {
                    if const_node_type(arena, sub).is_some_and(|t| t.is_unsigned()) {
                        ConstVal::Float(i as u64 as f32)
                    } else {
                        ConstVal::Float(i as f32)
                    }
                }
                ("FloatingToIntegral", ConstVal::Float(f)) => {
                    ConstVal::Int(wrap_const_int(f as i64, dst_ty.as_ref()))
                }
                ("IntegralToBoolean" | "PointerToBoolean", ConstVal::Int(i)) => {
                    ConstVal::Int(i64::from(i != 0))
                }
                ("FloatingToBoolean", ConstVal::Float(f)) => ConstVal::Int(i64::from(f != 0.0)),
                (_, ConstVal::Int(i)) => ConstVal::Int(wrap_const_int(i, dst_ty.as_ref())),
                (_, float_val) => float_val,
            })
        }
        "DeclRefExpr" => {
            let rd = arena.obj_get(node, "referencedDecl")?;
            let did = arena.obj_str(rd, "id")?;
            local_env
                .get(did)
                .copied()
                .or_else(|| const_vars.get(did).copied())
        }
        "UnaryOperator" => {
            let op = arena.obj_str(node, "opcode")?;
            let sub = *arena.inner(node).first()?;
            let v = eval_constexpr_ast(arena, sub, const_vars, constexpr_funcs, local_env, depth + 1)?;
            let res_ty = const_node_type(arena, node);
            match (op, v) {
                ("+", x) => Some(x),
                ("-", ConstVal::Int(i)) => Some(ConstVal::Int(wrap_const_int(
                    i.wrapping_neg(),
                    res_ty.as_ref(),
                ))),
                ("-", ConstVal::Float(f)) => Some(ConstVal::Float(-f)),
                ("~", ConstVal::Int(i)) => Some(ConstVal::Int(wrap_const_int(!i, res_ty.as_ref()))),
                ("!", ConstVal::Int(i)) => Some(ConstVal::Int(i64::from(i == 0))),
                _ => None,
            }
        }
        "BinaryOperator" => {
            let op = arena.obj_str(node, "opcode")?;
            let inner = arena.inner(node);
            if inner.len() < 2 {
                return None;
            }
            let a = eval_constexpr_ast(arena, inner[0], const_vars, constexpr_funcs, local_env, depth + 1)?;
            let b = eval_constexpr_ast(arena, inner[1], const_vars, constexpr_funcs, local_env, depth + 1)?;
            match (a, b) {
                (ConstVal::Int(x), ConstVal::Int(y)) => {
                    // Clang has already applied the usual arithmetic conversions, so both operands
                    // of `/ % < <= > >=` share one type; for `>>` only the left operand's
                    // signedness matters. Operand values are normalized to their types (see
                    // `wrap_const_int`), so a 32-bit unsigned value is zero-extended here and
                    // 64-bit unsigned arithmetic on it is exact.
                    let lhs_ty = const_node_type(arena, inner[0]);
                    let rhs_ty = const_node_type(arena, inner[1]);
                    let lhs_unsigned = lhs_ty.as_ref().is_some_and(ClangType::is_unsigned);
                    let any_unsigned =
                        lhs_unsigned || rhs_ty.as_ref().is_some_and(ClangType::is_unsigned);
                    let (ux, uy) = (x as u64, y as u64);
                    let cmp = |signed: bool, unsigned: bool| {
                        i64::from(if any_unsigned { unsigned } else { signed })
                    };
                    let r = match op {
                        "+" => x.wrapping_add(y),
                        "-" => x.wrapping_sub(y),
                        "*" => x.wrapping_mul(y),
                        "/" if y != 0 && any_unsigned => (ux / uy) as i64,
                        "%" if y != 0 && any_unsigned => (ux % uy) as i64,
                        "/" if y != 0 => x.wrapping_div(y),
                        "%" if y != 0 => x.wrapping_rem(y),
                        "&" => x & y,
                        "|" => x | y,
                        "^" => x ^ y,
                        "<<" => x.wrapping_shl((y & 63) as u32),
                        // Logical shift for an unsigned left operand, arithmetic otherwise.
                        ">>" if lhs_unsigned => ux.wrapping_shr((y & 63) as u32) as i64,
                        ">>" => x.wrapping_shr((y & 63) as u32),
                        "==" => i64::from(x == y),
                        "!=" => i64::from(x != y),
                        "<" => cmp(x < y, ux < uy),
                        "<=" => cmp(x <= y, ux <= uy),
                        ">" => cmp(x > y, ux > uy),
                        ">=" => cmp(x >= y, ux >= uy),
                        "&&" => i64::from(x != 0 && y != 0),
                        "||" => i64::from(x != 0 || y != 0),
                        _ => return None,
                    };
                    Some(ConstVal::Int(wrap_const_int(
                        r,
                        const_node_type(arena, node).as_ref(),
                    )))
                }
                (ConstVal::Float(x), ConstVal::Float(y)) => match op {
                    "+" => Some(ConstVal::Float(x + y)),
                    "-" => Some(ConstVal::Float(x - y)),
                    "*" => Some(ConstVal::Float(x * y)),
                    "/" => Some(ConstVal::Float(x / y)),
                    _ => None,
                },
                _ => None,
            }
        }
        "ConditionalOperator" => {
            let inner = arena.inner(node);
            if inner.len() < 3 {
                return None;
            }
            let c = eval_constexpr_ast(arena, inner[0], const_vars, constexpr_funcs, local_env, depth + 1)?;
            let take_true = match c {
                ConstVal::Int(v) => v != 0,
                ConstVal::Float(f) => f != 0.0,
            };
            let branch = if take_true { inner[1] } else { inner[2] };
            eval_constexpr_ast(arena, branch, const_vars, constexpr_funcs, local_env, depth + 1)
        }
        "CallExpr" => {
            let inner = arena.inner(node);
            let callee = unwrap_transparent_expr(arena, *inner.first()?);
            let rd = arena.obj_get(callee, "referencedDecl")?;
            let f_did = arena.obj_str(rd, "id")?;
            let &fnode = constexpr_funcs.get(f_did)?;
            let params: Vec<JsonNodeId> = arena
                .inner(fnode)
                .iter()
                .copied()
                .filter(|&c| arena.kind(c) == "ParmVarDecl")
                .collect();
            if params.len() != inner.len() - 1 {
                return None;
            }
            let mut next_env = HashMap::new();
            for (&pnode, &anode) in params.iter().zip(inner[1..].iter()) {
                let pid = arena.obj_str(pnode, "id")?;
                let av = eval_constexpr_ast(arena, anode, const_vars, constexpr_funcs, local_env, depth + 1)?;
                next_env.insert(pid.to_string(), av);
            }
            let body = arena
                .inner(fnode)
                .iter()
                .copied()
                .find(|&c| arena.kind(c) == "CompoundStmt")?;
            let ret = eval_constexpr_stmt_block(
                arena,
                body,
                const_vars,
                constexpr_funcs,
                &mut next_env,
                depth + 1,
            )?;
            Some(match ret {
                ConstVal::Int(i) => {
                    ConstVal::Int(wrap_const_int(i, const_node_type(arena, node).as_ref()))
                }
                other => other,
            })
        }
        _ => None,
    }
}

fn eval_constexpr_stmt_block(
    arena: &JsonArena,
    block: JsonNodeId,
    const_vars: &HashMap<String, ConstVal>,
    constexpr_funcs: &HashMap<String, JsonNodeId>,
    env: &mut HashMap<String, ConstVal>,
    depth: usize,
) -> Option<ConstVal> {
    for &st in arena.inner(block) {
        match arena.kind(st) {
            "ReturnStmt" => {
                let expr = *arena.inner(st).first()?;
                return eval_constexpr_ast(arena, expr, const_vars, constexpr_funcs, env, depth + 1);
            }
            "DeclStmt" => {
                for &d in arena.inner(st) {
                    if arena.kind(d) == "VarDecl"
                        && let Some(vid) = arena.obj_str(d, "id")
                        && let Some(&init) = arena.inner(d).last()
                        && let Some(val) =
                            eval_constexpr_ast(arena, init, const_vars, constexpr_funcs, env, depth + 1)
                    {
                        env.insert(vid.to_string(), val);
                    }
                }
            }
            "IfStmt" => {
                let inner = arena.inner(st);
                let has_else = arena.obj_bool(st, "hasElse").unwrap_or(false);
                if inner.len() >= 2
                    && let Some(cv) =
                        eval_constexpr_ast(arena, inner[0], const_vars, constexpr_funcs, env, depth + 1)
                {
                    let cond = match cv {
                        ConstVal::Int(v) => v != 0,
                        ConstVal::Float(f) => f != 0.0,
                    };
                    if cond {
                        if let Some(r) = eval_constexpr_stmt_block_or_single(
                            arena,
                            inner[1],
                            const_vars,
                            constexpr_funcs,
                            env,
                            depth + 1,
                        ) {
                            return Some(r);
                        }
                    } else if has_else
                        && inner.len() >= 3
                        && let Some(r) = eval_constexpr_stmt_block_or_single(
                            arena,
                            inner[2],
                            const_vars,
                            constexpr_funcs,
                            env,
                            depth + 1,
                        )
                    {
                        return Some(r);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn eval_constexpr_stmt_block_or_single(
    arena: &JsonArena,
    node: JsonNodeId,
    const_vars: &HashMap<String, ConstVal>,
    constexpr_funcs: &HashMap<String, JsonNodeId>,
    env: &mut HashMap<String, ConstVal>,
    depth: usize,
) -> Option<ConstVal> {
    if arena.kind(node) == "CompoundStmt" {
        eval_constexpr_stmt_block(arena, node, const_vars, constexpr_funcs, env, depth)
    } else if arena.kind(node) == "ReturnStmt" {
        let expr = *arena.inner(node).first()?;
        eval_constexpr_ast(arena, expr, const_vars, constexpr_funcs, env, depth + 1)
    } else {
        None
    }
}

/// Decode Clang's `StringLiteral` JSON token (e.g. `"\"hello\\n\""` or `"u8\"abc\""`) into the
/// literal's exact bytes, without the implicit terminating NUL.
///
/// Clang prints every byte outside printable ASCII as a 3-digit octal escape, so `"λ"` arrives as
/// `\316\273` (its two UTF-8 bytes) and an embedded NUL as `\000`. Each escape is therefore one
/// *byte*, never a code point.
fn decode_clang_string_literal_token(raw: &str) -> Result<Vec<u8>, String> {
    let Some(open) = raw.find('"') else {
        return Ok(raw.as_bytes().to_vec());
    };
    let prefix = &raw[..open];
    if !matches!(prefix, "" | "u8") {
        return Err(format!(
            "`{prefix}\"...\"` wide / UTF-16 / UTF-32 string literals are not lowered (only narrow `char` literals)"
        ));
    }
    let close = raw.rfind('"').filter(|&c| c > open).unwrap_or(raw.len());
    let body = &raw.as_bytes()[open + 1..close];

    let mut out = Vec::with_capacity(body.len());
    let mut i = 0usize;
    while i < body.len() {
        let c = body[i];
        i += 1;
        if c != b'\\' {
            out.push(c);
            continue;
        }
        let Some(&esc) = body.get(i) else {
            break;
        };
        i += 1;
        match esc {
            b'n' => out.push(b'\n'),
            b'r' => out.push(b'\r'),
            b't' => out.push(b'\t'),
            b'a' => out.push(0x07),
            b'b' => out.push(0x08),
            b'f' => out.push(0x0C),
            b'v' => out.push(0x0B),
            b'0'..=b'7' => {
                let mut val = u32::from(esc - b'0');
                let mut digits = 1;
                while digits < 3
                    && let Some(&d @ b'0'..=b'7') = body.get(i)
                {
                    val = (val << 3) | u32::from(d - b'0');
                    i += 1;
                    digits += 1;
                }
                out.push(val as u8);
            }
            b'x' => {
                let mut val = 0u32;
                let mut digits = 0;
                while digits < 2
                    && let Some(hv) = body.get(i).and_then(|&d| (d as char).to_digit(16))
                {
                    val = (val << 4) | hv;
                    i += 1;
                    digits += 1;
                }
                out.push(val as u8);
            }
            b'u' | b'U' => {
                let want = if esc == b'u' { 4 } else { 8 };
                let mut val = 0u32;
                let mut digits = 0;
                while digits < want
                    && let Some(hv) = body.get(i).and_then(|&d| (d as char).to_digit(16))
                {
                    val = (val << 4) | hv;
                    i += 1;
                    digits += 1;
                }
                let ch = char::from_u32(val).unwrap_or(char::REPLACEMENT_CHARACTER);
                out.extend_from_slice(ch.encode_utf8(&mut [0u8; 4]).as_bytes());
            }
            other => out.push(other),
        }
    }
    Ok(out)
}

/// `Ok(text)` if `bytes` can live in `MirModule::rodata_strings` (`.rodata.str1.1`): any byte
/// sequence without an interior NUL. `gpucc-ir` carries string literals as Latin-1 `String`s
/// (one `char` per byte, decoded by `gpucc_ir::expr_ansv::string_literal_bytes`), so each byte is
/// widened to the `char` with the same code point. Literals with an interior NUL are handed back.
fn rodata_representable_string(bytes: Vec<u8>) -> Result<String, Vec<u8>> {
    if bytes.contains(&0) {
        return Err(bytes);
    }
    Ok(bytes.into_iter().map(char::from).collect())
}

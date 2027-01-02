//! Clean-Room Algebraic C++17/20 & Single-Source CUDA Frontend (`cxx_frontend`).
//!
//! Modular architecture (`src/cxx/`):
//! - `cursor`: Pass 1/2 C++17/CUDA token dialect & attribute cursor
//! - `ast`: Syntactic AST (templates, inheritance, virtuals, type traits, CUDA launches & `__shared__`)
//! - `parser_decl` / `parser_expr`: Recursive-descent declaration & expression parsers
//! - `types`: Semantic type table, concrete classes/enums/vtables & template substitution environment
//! - `templates`: Class template monomorphizer, `[temp.class.order]`, `_ZTV` vtables & `constexpr` bridge
//! - `overload`: Overload resolution, template deduction, `libstdc++` type traits & Itanium mangling
//! - `lower_stmt`: Function/statement lowering, NRVO, full-expression RAII & ctor/dtor chaining
//! - `lower_expr`: Expression lowering (members, operators, folds, type traits)
//! - `lower_call`: Direct/virtual calls, CUDA `<<<...>>>` launches, device intrinsics & lambda closures

mod ast;
mod constexpr_bridge;
mod cursor;
mod lower_call;
mod lower_class;
mod lower_expr;
mod lower_stmt;
mod overload;
mod parser_decl;
mod parser_expr;
mod parser_type;
mod substitution;
mod templates;
mod traits;
mod types;

use std::collections::HashMap as StdHashMap;

use crate::dyck::{DyckTree, analyze_delimiters};
use crate::hir::{
    HirConstantVar, HirFunc, HirModule, HirOpKind, HirType, HirTypeTable, MonomorphStats, TypeId,
};
use crate::itanium_mangle::{AbiLinkage, NameSegment, mangle_global_var};
use crate::lexer::{TokTable, lex_source};
use gpucc_algebra::{ComputeBackend, SequentialBackend};
use gpucc_ir::FrontendOptions;
use gpucc_ir::constexpr_eval::ConstVal;
use gpucc_ir::mir::{ExecSpace, GlobalSectionKind, SymLinkage};
use rustc_hash::{FxHashMap, FxHashSet};

use self::ast::{
    BinOp, CxxConstantVarAst, CxxExpr, CxxFuncAst, CxxGlobalVarAst, CxxParsedUnit, CxxQualName,
    CxxStmt, CxxTypeExpr, FuncSpecialKind, UnaryOp,
};
use self::cursor::{TokCursor, cxx_token_dialect, has_cxx17_tokens, join_ns_name, lex_cxx_source};
use self::parser_decl::CxxParser;
use self::types::{CxxCompiler, CxxType, FuncInstanceId, TemplateSubstEnv};

pub fn should_use_cxx_frontend<B: ComputeBackend>(sources: &[(&str, &str)], backend: &B) -> bool {
    classify_and_prelex(sources, backend).0
}

/// Classify `sources` for C++17/20 vs C/CUDA-C lowering while preserving any Pass 1 token tables
/// lexed during `.cu` inspection so the chosen frontend never re-runs Pass 1.
pub(crate) fn classify_and_prelex<B: ComputeBackend>(
    sources: &[(&str, &str)],
    backend: &B,
) -> (bool, Option<Vec<TokTable>>) {
    for &(fname, _) in sources {
        let lower = fname.to_ascii_lowercase();
        if lower.ends_with(".cpp")
            || lower.ends_with(".cc")
            || lower.ends_with(".cxx")
            || lower.ends_with(".hpp")
            || lower.ends_with(".hh")
            || lower.ends_with(".hxx")
            || lower.ends_with(".cuh")
            || fname.ends_with(".C")
        {
            return (true, None);
        }
    }
    if sources
        .iter()
        .all(|&(fname, _)| fname.to_ascii_lowercase().ends_with(".c"))
    {
        return (false, None);
    }

    // For `.cu` (or mixed `.c` + `.cu`) batches, lex every TU once and dispatch single-source
    // C++17/20 CUDA `.cu` TUs to `cxx_frontend` while pure CUDA-C `.cu` TUs stay on `hir.rs`.
    let prelexed: Vec<TokTable> = if sources.len() > 1 {
        let seq = SequentialBackend;
        backend.parallel_compile_items(sources, |_, &(_, src)| lex_source(src, &seq))
    } else {
        sources
            .iter()
            .map(|&(_, src)| lex_source(src, backend))
            .collect()
    };

    let mut uses_cxx17 = false;
    for ((fname, src), raw) in sources.iter().zip(prelexed.iter()) {
        if fname.to_ascii_lowercase().ends_with(".c") {
            continue;
        }
        uses_cxx17 = uses_cxx17 || has_cxx17_tokens(src, raw);
    }
    (uses_cxx17, Some(prelexed))
}

const CXX_FRONTEND_STACK_BYTES: usize = 256 << 20;

/// Compile one or more C++17/20 or CUDA C++17 `(filename, source)` translation units into `HirModule`.
pub fn lower_cxx_sources_to_hir<B: ComputeBackend>(
    sources: &[(&str, &str)],
    backend: &B,
) -> Result<HirModule, String> {
    lower_cxx_sources_to_hir_prelexed(sources, None, backend)
}

pub(crate) fn lower_cxx_sources_to_hir_prelexed<B: ComputeBackend>(
    sources: &[(&str, &str)],
    prelexed: Option<&[TokTable]>,
    backend: &B,
) -> Result<HirModule, String> {
    let default_opts = FrontendOptions {
        char_is_unsigned: cfg!(target_arch = "aarch64"),
    };
    lower_cxx_sources_to_hir_prelexed_with_options(sources, prelexed, backend, &default_opts)
}

pub(crate) fn lower_cxx_sources_to_hir_prelexed_with_options<B: ComputeBackend>(
    sources: &[(&str, &str)],
    prelexed: Option<&[TokTable]>,
    backend: &B,
    options: &FrontendOptions,
) -> Result<HirModule, String> {
    let is_aarch64 = options.char_is_unsigned;
    std::thread::scope(|scope| {
        let spawned = std::thread::Builder::new()
            .name("gpucc-cxx-frontend".to_string())
            .stack_size(CXX_FRONTEND_STACK_BYTES)
            .spawn_scoped(scope, || {
                lower_cxx_sources_to_hir_on_this_thread(sources, prelexed, backend, is_aarch64)
            });
        match spawned {
            Ok(handle) => handle
                .join()
                .unwrap_or_else(|payload| std::panic::resume_unwind(payload)),
            Err(_) => {
                lower_cxx_sources_to_hir_on_this_thread(sources, prelexed, backend, is_aarch64)
            }
        }
    })
}

fn lower_cxx_sources_to_hir_on_this_thread<B: ComputeBackend>(
    sources: &[(&str, &str)],
    prelexed: Option<&[TokTable]>,
    backend: &B,
    is_aarch64: bool,
) -> Result<HirModule, String> {
    struct RawTu<'a> {
        src: &'a str,
        tokens: TokTable,
        dyck: DyckTree,
    }

    // Phase 1: Parallel Pass 1 (`LexEndo16` Lexer) + Pass 2 (`DyckMonoid` Delimiter Tree)!
    let raw_tus: Vec<RawTu<'_>> = backend
        .parallel_compile_items(sources, |tu_idx, &(fname, src)| {
            let seq = SequentialBackend;
            if sources.len() > 1 {
                let tokens = match prelexed {
                    Some(pre) => cxx_token_dialect(src, &pre[tu_idx]),
                    None => lex_cxx_source(src, &seq),
                };
                let dyck = analyze_delimiters(&tokens, &seq)
                    .map_err(|e| format!("{fname}: delimiter error: {e:?}"))?;
                Ok(RawTu { src, tokens, dyck })
            } else {
                let tokens = match prelexed {
                    Some(pre) => cxx_token_dialect(src, &pre[tu_idx]),
                    None => lex_cxx_source(src, backend),
                };
                let dyck = analyze_delimiters(&tokens, backend)
                    .map_err(|e| format!("{fname}: delimiter error: {e:?}"))?;
                Ok(RawTu { src, tokens, dyck })
            }
        })
        .into_iter()
        .collect::<Result<Vec<_>, String>>()?;

    let mut compiler = CxxCompiler::new_with_target(SequentialBackend, is_aarch64);

    // Phase 2: Parse all C++17 / CUDA C++17 translation units into `CxxParsedUnit`.
    let mut all_global_vars: Vec<CxxGlobalVarAst> = Vec::new();
    let mut all_fn_ctor_dtor_attrs = Vec::new();
    let mut all_constant_vars: Vec<CxxConstantVarAst> = Vec::new();
    let mut all_enums = Vec::new();
    let mut all_static_asserts = Vec::new();
    let mut all_explicit_insts = Vec::new();
    let mut specializations = Vec::new();
    let mut parser = CxxParser::new(0);

    for (tu_idx, tu) in raw_tus.iter().enumerate() {
        parser.tu_idx = tu_idx;
        let mut unit = CxxParsedUnit::default();
        let mut cur = TokCursor::new(tu.src, &tu.tokens, &tu.dyck, 0, tu.tokens.len());
        parser.parse_unit(&mut cur, &mut unit)?;

        for alias in unit.aliases {
            let fq = join_ns_name(&alias.ns_path, &alias.name);
            compiler.resolved_aliases.remove(&fq);
            compiler.alias_alignments.remove(&fq);
            compiler.alias_asts.insert(fq, alias);
        }
        for concept in unit.concepts {
            let fq = join_ns_name(&concept.ns_path, &concept.name);
            compiler.concept_asts.insert(fq, concept);
        }
        for vt in unit.var_templates {
            let fq = join_ns_name(&vt.ns_path, &vt.name);
            let idx = compiler.var_template_asts.len();
            compiler.var_template_asts.push(vt);
            compiler.var_template_groups.entry(fq).or_default().push(idx);
        }
        for (ns, target_ns) in unit.using_namespaces {
            compiler
                .using_namespaces
                .entry(ns.join("::"))
                .or_default()
                .push(target_ns);
        }
        for cls in unit.classes {
            let fq = join_ns_name(&cls.ns_path, &cls.name);
            let idx = compiler.class_asts.len();
            compiler.class_asts.push(cls);
            compiler.class_groups.entry(fq).or_default().push(idx);
        }
        for mut fn_ast in unit.funcs {
            // [dcl.fct.default] A definition can follow a prototype spelling
            // the default. Keep those defaults on the defining AST as well:
            // get_or_queue_func_instance may already have queued its body.
            if fn_ast.enclosing_class.is_none()
                && let Some(previous) = compiler.func_by_short_name.get(&fn_ast.name)
            {
                for &id in previous {
                    let other = &mut compiler.func_asts[id];
                    if other.tu_idx == fn_ast.tu_idx && other.ns_path == fn_ast.ns_path
                        && other.enclosing_class.is_none() && other.tparams == fn_ast.tparams
                        && other.is_c_variadic == fn_ast.is_c_variadic
                        && other.requires_clause == fn_ast.requires_clause
                        && other.params.len() == fn_ast.params.len()
                        && other.params.iter().zip(&fn_ast.params).all(|(a, b)| {
                            a.ty == b.ty && a.is_pack == b.is_pack
                        })
                    {
                        for (a, b) in other.params.iter_mut().zip(&mut fn_ast.params) {
                            if a.default.is_none() {
                                a.default = b.default.clone();
                            } else if b.default.is_none() {
                                b.default = a.default.clone();
                            }
                        }
                    }
                }
            }
            let idx = compiler.func_asts.len();
            compiler
                .func_by_short_name
                .entry(fn_ast.name.clone())
                .or_default()
                .push(idx);
            compiler.func_asts.push(fn_ast);
        }
        all_enums.extend(unit.enums);
        all_global_vars.extend(unit.global_vars);
        all_fn_ctor_dtor_attrs.extend(unit.fn_ctor_dtor_attrs);
        all_constant_vars.extend(unit.constant_vars);
        all_static_asserts.extend(unit.static_asserts);
        specializations.extend(unit.func_specializations);
        all_explicit_insts.extend(unit.explicit_insts);
        compiler.extern_classes.extend(unit.extern_classes);
        for decl in unit.extern_functions {
            let short = decl.qual_name.segments.last().unwrap().0.clone();
            compiler.extern_functions.entry(short).or_default().push(decl);
        }
    }

    for (cur_ns, target_ns, fn_name) in parser.using_funcs {
        compiler
            .using_funcs
            .entry(cur_ns.join("::"))
            .or_default()
            .push((target_ns, fn_name));
    }

    // Phase 3: Instantiate enums, global `constexpr` constants, concrete structs/classes,
    // CUDA `__constant__` variables, and top-level/namespace `static_assert`s!
    let empty_env = TemplateSubstEnv::default();

    for en_ast in &all_enums {
        let _ = compiler.instantiate_enum(en_ast, None, &empty_env)?;
    }

    // Keep ordinary initialized integral constants and constexpr declarations
    // in source order (`static const int x = 7; constexpr int y = x;`). The
    // former also get addressable storage in the globals pass below.
    for var in &all_global_vars {
        let ns = &var.ns_path;
        let cname = &var.name;
        let cty_e = &var.ty;
        if !var.is_constexpr && !(matches!(cty_e, CxxTypeExpr::Const(_)) && var.init.is_some()) {
            continue;
        }
        let empty_init = CxxExpr::InitList(Vec::new());
        let cinit = var.init.as_ref().unwrap_or(&empty_init);
        let cty = compiler.resolve_type_expr(cty_e, ns, None, &empty_env)
            .map_err(|e| format!("in constexpr `{cname}`: {e}"))?;
        if !var.is_constexpr {
            register_integral_constant(&mut compiler, var, &cty, &empty_env);
            continue;
        }
        let fq_name = join_ns_name(ns, cname);
        if let CxxType::Class(cid) = *cty.unqualified() {
            // A constexpr aggregate has both a constant value (for e.g.
            // `static_assert(k.n)`) and an addressable const object.
            if compiler.is_static_aggregate(cid) {
                let value = compiler.eval_const_initializer(
                    Some(&cty),
                    cinit,
                    ns,
                    None,
                    &empty_env,
                    &StdHashMap::new(),
                )?;
                let align = compiler.eval_align_specs(&var.align_specs, ns, None, &empty_env)?;
                compiler.register_const_aggregate(
                    fq_name.clone(),
                    var.symbol(),
                    cty,
                    &value,
                    var.symbol_linkage(true),
                    align,
                )?;
                compiler.const_env.insert_const(fq_name, value);
                continue;
            }
            // Other class constants (`inline constexpr in_place_t in_place{};`)
            // still use the constructor at each materialization.
            compiler
                .global_class_consts
                .insert(fq_name, (cty.clone(), cinit.clone()));
            continue;
        }
        let mut val = compiler.eval_const_initializer(
            Some(&cty),
            cinit,
            ns,
            None,
            &empty_env,
            &StdHashMap::new(),
        )?;
        if let Some(ik) = cty.const_int_kind_for_target(&compiler.enums, compiler.is_aarch64) {
            val = val.cast_to_int(ik)?;
        }
        compiler.const_env.insert_const(fq_name, val);
    }

    let top_level_func_count = compiler.func_asts.len();
    // Specializations don't participate in overload resolution. Once a
    // primary template wins, use the specialization's body but mangle its
    // name using the primary's dependent signature.
    let mut member_definitions = Vec::new();
    for (spec, args) in specializations {
        let idx = compiler.func_asts.len();
        if spec.enclosing_class.is_some() && spec.body.is_some() && !spec.is_inline {
            member_definitions.push((idx, args.clone()));
        }
        compiler.func_specializations.entry(spec.name.clone()).or_default().push((idx, args));
        compiler.func_asts.push(spec);
    }

    let mut concrete_class_entries: Vec<(usize, String)> = compiler
        .class_groups
        .iter()
        .filter_map(|(fq, indices)| {
            let is_non_tmpl = indices.iter().any(|&i| {
                let c = &compiler.class_asts[i];
                // A block-scope record can depend on parameters of the
                // enclosing function template. Instantiate it when lowering
                // that block, with the function's substitution environment.
                c.tparams.is_empty() && c.spec_pattern.is_none() && c.has_body
                    && !c.is_local()
                    && !compiler.class_groups.contains_key(&c.ns_path.join("::"))
            });
            let first_idx = indices.iter().copied().min().unwrap_or(usize::MAX);
            is_non_tmpl.then(|| (first_idx, fq.clone()))
        })
        .collect();
    concrete_class_entries.sort_by_key(|(idx, _)| *idx);
    let concrete_class_fqs: Vec<String> = concrete_class_entries
        .into_iter()
        .map(|(_, fq)| fq)
        .collect();

    let mut concrete_cids = Vec::with_capacity(concrete_class_fqs.len());
    for fq in &concrete_class_fqs {
        concrete_cids.push(compiler.instantiate_or_get_class(fq, None, &[], None, &empty_env)
            .map_err(|e| format!("in class `{fq}`: {e}"))?);
    }

    for cvar in &all_constant_vars {
        register_cxx_constant_var(&mut compiler, cvar, &empty_env)?;
    }

    let mut pending_dyn_init_stmts: Vec<(Vec<String>, CxxStmt)> = Vec::new();
    let mut anon_str_counter = 0u32;
    for gvar in &all_global_vars {
        if gvar.is_constexpr {
            continue;
        }
        // An extern declaration doesn't require a complete object type.
        // Resolve the type and create the HIR import only on first use.
        if gvar.is_extern && gvar.init.is_none() {
            compiler.pending_extern_vars.insert(
                join_ns_name(&gvar.ns_path, &gvar.name), gvar.clone(),
            );
            continue;
        }
        register_cxx_global_var(
            &mut compiler,
            gvar,
            &empty_env,
            &mut anon_str_counter,
            &mut pending_dyn_init_stmts,
        ).map_err(|e| format!("in global `{}`: {e}", gvar.name))?;
    }
    if !pending_dyn_init_stmts.is_empty() {
        for (k, (ns_path, init_stmt)) in pending_dyn_init_stmts.into_iter().enumerate() {
            let init_fn_name = format!("__cxx_global_var_init_{k}");
            let idx = compiler.func_asts.len();
            compiler
                .func_by_short_name
                .entry(init_fn_name.clone())
                .or_default()
                .push(idx);
            compiler.func_asts.push(CxxFuncAst {
                tu_idx: 0,
                ns_path: ns_path.clone(),
                enclosing_class: None,
                tparams: Vec::new(),
                requires_clause: None,
                linkage: crate::itanium_mangle::AbiLinkage::ExternC,
                is_static: true,
                is_constexpr: false,
                is_const_method: false,
                ref_qual: crate::itanium_mangle::FnRefQual::None,
                is_c_variadic: false,
                is_inline: false,
                in_class: false,
                is_explicit: false,
                is_virtual: false,
                is_pure_virtual: false,
                is_override: false,
                is_final: false,
                is_deleted: false,
                is_defaulted: false,
                is_noexcept: true,
                noexcept_expr: None,
                exec_space: gpucc_ir::mir::ExecSpace::Host,
                has_explicit_exec_space: false,
                launch_bounds: None,
                name: init_fn_name.clone(),
                special: FuncSpecialKind::Normal,
                ret_ty: CxxTypeExpr::Builtin(crate::itanium_mangle::BuiltinType::Void),
                params: Vec::new(),
                body: Some(vec![init_stmt]),
            });
            let _ = compiler.get_or_queue_func_instance(idx, None, &[])?;
            compiler.ctors.push(gpucc_ir::mir::InitFiniEntry {
                func_name: init_fn_name,
                priority: None,
            });
        }
    }

    for (ns, sa_cond, sa_msg) in &all_static_asserts {
        let val = compiler.eval_cxx_constexpr(sa_cond, ns, None, &empty_env, &StdHashMap::new())?;
        if !compiler.const_val_as_bool(val)? {
            return Err(if sa_msg.is_empty() {
                "static_assert failed".to_string()
            } else {
                format!("static_assert failed: {sa_msg}")
            });
        }
    }

    // Inline functions are instantiated by the call worklist. Preserve
    // the frontend's library-TU convention of exporting inline constructors
    // for separate callers, but never eagerly emit constructors from the
    // implementation namespaces of included standard headers.
    let library_tu = !compiler.func_asts.iter().any(|f| {
        f.ns_path.is_empty() && f.name == "main" && f.body.is_some()
    });
    for &cid in &concrete_cids {
        let mids = compiler.classes[cid.0 as usize].method_ast_ids.clone();
        for mid in mids {
            let m = &compiler.func_asts[mid];
            if m.tparams.is_empty() && m.body.is_some() && !m.is_deleted
                && (m.is_virtual || (!m.in_class && !m.is_inline)
                    || (library_tu && m.in_class && !m.is_defaulted
                        && !m.ns_path.first().is_some_and(|p| p == "std" || p.starts_with("__"))
                        && matches!(m.special, FuncSpecialKind::Constructor { .. })))
            {
                let method = m.name.clone();
                let _ = compiler.get_or_queue_func_instance(mid, Some(cid), &[])
                    .map_err(|e| format!("in method `{method}`: {e}"))?;
            }
        }
    }

    // Queue all concrete top-level non-template functions AND out-of-line methods!
    for idx in 0..top_level_func_count {
        let ast = compiler.func_asts[idx].clone();
        if !ast.tparams.is_empty() || ast.body.is_none() || ast.is_deleted
            || (ast.is_inline && !ast.has_explicit_exec_space
                && !all_fn_ctor_dtor_attrs.iter().any(|(ns, name, _, _)| {
                    *name == ast.name && *ns == ast.ns_path
                }))
        {
            continue;
        }
        if let Some(ref enc_qn) = ast.enclosing_class {
            if let Some(fq_cls) =
                compiler.resolve_class_group_fq(&ast.ns_path, enc_qn, enc_qn.segments.len())
            {
                let raw_targs = enc_qn.segments.last().unwrap().1.as_deref();
                if let Ok(cid) = compiler.instantiate_or_get_class(
                    &fq_cls,
                    raw_targs,
                    &ast.ns_path,
                    None,
                    &empty_env,
                ) {
                    let already_on_cls = compiler.classes[cid.0 as usize]
                        .method_ast_ids
                        .iter()
                        .any(|&mid| {
                            let m = &compiler.func_asts[mid];
                            m.name == ast.name
                                && m.params.len() == ast.params.len()
                                && m.is_const_method == ast.is_const_method
                        });
                    if !already_on_cls {
                        compiler.classes[cid.0 as usize].method_ast_ids.push(idx);
                        let _ = compiler.get_or_queue_func_instance(idx, Some(cid), &[])?;
                    }
                }
            }
        } else {
            let _ = compiler.get_or_queue_func_instance(idx, None, &[])
                .map_err(|e| format!("in function `{}`: {e}", ast.name))?;
        }
    }

    // A non-inline explicit specialization defines a strong symbol even if
    // there are no calls in this TU. Resolve the primary to retain its ABI.
    for (idx, args) in member_definitions {
        let spec = compiler.func_asts[idx].clone();
        let owner = spec.enclosing_class.as_ref().unwrap();
        let fq = compiler
            .resolve_class_group_fq(&spec.ns_path, owner, owner.segments.len())
            .ok_or_else(|| format!("unknown class in specialization of `{}`", spec.name))?;
        let raw = owner.segments.last().unwrap().1.as_deref();
        let cid = compiler.instantiate_or_get_class(&fq, raw, &spec.ns_path, None, &empty_env)?;
        let mut params = Vec::new();
        for p in &spec.params {
            params.push(
                compiler
                    .resolve_type_expr(&p.ty, &spec.ns_path, Some(cid), &empty_env)?
                    .non_ref()
                    .clone(),
            );
        }
        compiler.resolve_method_call(
            cid,
            &spec.name,
            args.as_deref(),
            &params,
            !spec.is_const_method,
            &spec.ns_path,
            Some(cid),
            &empty_env,
        )?;
    }

    // Queue any explicit function template instantiations (`template Ret fn<Args...>(params);`)!
    for exp_inst in &all_explicit_insts {
        let mut p_tys = Vec::with_capacity(exp_inst.params.len());
        for p in &exp_inst.params {
            p_tys.push(compiler.resolve_type_expr(&p.ty, &exp_inst.ns_path, None, &empty_env)?);
        }
        let lvals = vec![true; p_tys.len()];
        let _ = compiler.resolve_free_or_static_call(
            &exp_inst.qual_name,
            &p_tys,
            &lvals,
            &exp_inst.ns_path,
            None,
            &empty_env,
        )?;
    }

    // Phase 4: Worklist monomorphization & HIR body lowering loop!
    let mut processed: FxHashSet<FuncInstanceId> = FxHashSet::default();
    while !compiler.pending_func_queue.is_empty() {
        let batch = std::mem::take(&mut compiler.pending_func_queue);
        for fid in batch {
            if processed.insert(fid) {
                compiler.lowering_inst_depth =
                    Some(compiler.func_instances[fid.0 as usize].inst_depth);
                compiler.lower_single_func_instance(fid).map_err(|e| {
                    format!("in `{}`: {e}", compiler.func_instances[fid.0 as usize].mangled_name)
                })?;
            }
        }
    }

    // Remove any `extern` prototype that was also concretely defined in the module!
    let defined_syms: FxHashSet<String> = compiler
        .lowered_funcs
        .iter()
        .map(|f| f.name.clone())
        .collect();
    compiler
        .extern_funcs
        .retain(|ef| !defined_syms.contains(&ef.name));

    let defined_global_syms: FxHashSet<String> = compiler
        .globals
        .iter()
        .filter(|g| !g.section.is_extern())
        .map(|g| g.name.clone())
        .collect();
    let mut seen_ext_g = FxHashSet::default();
    compiler.globals.retain(|g| {
        if g.section.is_extern() {
            !defined_global_syms.contains(&g.name) && seen_ext_g.insert(g.name.clone())
        } else {
            true
        }
    });

    // Resolve `__attribute__((constructor[(prio)]))` / `__attribute__((destructor[(prio)]))`
    // on concrete C++ free functions to their lowered ELF symbol names.
    for (ns_path, short_name, ctors, dtors) in all_fn_ctor_dtor_attrs {
        if let Some(inst) = compiler.func_instances.iter().find(|fi| {
            let ast = &compiler.func_asts[fi.ast_idx];
            ast.enclosing_class.is_none()
                && ast.ns_path == ns_path
                && ast.name == short_name
                && defined_syms.contains(&fi.mangled_name)
        }) {
            let sym = inst.mangled_name.clone();
            for prio in ctors {
                let entry = gpucc_ir::mir::InitFiniEntry {
                    func_name: sym.clone(),
                    priority: prio,
                };
                if !compiler.ctors.contains(&entry) {
                    compiler.ctors.push(entry);
                }
            }
            for prio in dtors {
                let entry = gpucc_ir::mir::InitFiniEntry {
                    func_name: sym.clone(),
                    priority: prio,
                };
                if !compiler.dtors.contains(&entry) {
                    compiler.dtors.push(entry);
                }
            }
        }
    }

    // Phase 5: Propagate GPU device reachability & topologically order `HirModule::funcs`!
    propagate_device_exec_space(&mut compiler.lowered_funcs);
    let ordered_funcs = topo_sort_hir_funcs(compiler.lowered_funcs);

    let monomorph_stats = MonomorphStats {
        total_call_sites: compiler.total_template_calls,
        unique_instantiations: compiler.unique_template_insts.len(),
        instantiated_names: compiler.unique_template_insts,
    };

    Ok(HirModule {
        types: compiler.types,
        globals: compiler.globals,
        extern_funcs: compiler.extern_funcs,
        funcs: ordered_funcs,
        rodata_strings: compiler.rodata_strings,
        constant_vars: compiler.constant_vars,
        has_cuda_launches: compiler.has_cuda_launches,
        monomorph_stats,
        unwind_tables: true,
        symbol_aliases: Vec::new(),
        sym_visibilities: StdHashMap::new(),
        weak_externs: std::collections::HashSet::new(),
        ctors: compiler.ctors,
        dtors: compiler.dtors,
    })
}

fn register_cxx_constant_var<B: ComputeBackend + Clone>(
    compiler: &mut CxxCompiler<B>,
    cvar: &CxxConstantVarAst,
    env: &TemplateSubstEnv,
) -> Result<(), String> {
    let (elem_cxx_ty, elem_eff_align) =
        compiler.resolve_type_with_effective_align(&cvar.elem_ty, &cvar.ns_path, None, env)?;
    let explicit_align = compiler
        .eval_align_specs(&cvar.align_specs, &cvar.ns_path, None, env)?
        .unwrap_or(1);
    let elem_hir = elem_cxx_ty.to_hir_type(&mut compiler.types, &compiler.classes, &compiler.enums);
    let elem_sz = compiler.types.size_of(elem_hir).max(1);
    if cvar.array_len.is_some() && elem_eff_align > 1 && elem_sz % elem_eff_align != 0 {
        return Err(format!(
            "alignment of array elements ({elem_eff_align}) is greater than element size ({elem_sz})"
        ));
    }
    let align = compiler
        .types
        .align_of(elem_hir)
        .max(elem_eff_align)
        .max(explicit_align)
        .max(4);

    let (is_array, count) = match &cvar.array_len {
        None => (false, 1u32),
        Some(Some(len_e)) => {
            let n = compiler
                .eval_cxx_constexpr(len_e, &cvar.ns_path, None, env, &StdHashMap::new())?
                .as_i64()?;
            if n <= 0 {
                return Err(format!("invalid `__constant__` array size {n} on `{}`", cvar.name));
            }
            (true, n as u32)
        }
        Some(None) => {
            if let Some(CxxExpr::InitList(elems)) = &cvar.init
                && !elems.is_empty()
            {
                (true, elems.len() as u32)
            } else {
                (true, 1u32)
            }
        }
    };

    let var_ty = if is_array {
        compiler.types.intern_array(elem_hir, count)
    } else {
        elem_hir
    };
    let byte_size = elem_sz * count;

    let sym_name = if cvar.ns_path.is_empty() {
        cvar.name.clone()
    } else {
        let mut segs: Vec<NameSegment> = cvar
            .ns_path
            .iter()
            .map(|s| NameSegment::ident(s.clone()))
            .collect();
        segs.push(NameSegment::ident(cvar.name.clone()));
        types::postprocess_vector_mangling(mangle_global_var(AbiLinkage::CxxItanium, &segs))
    };
    let fq = join_ns_name(&cvar.ns_path, &cvar.name);

    let init_bytes = if let Some(ref init_e) = cvar.init {
        let mut bytes = vec![0u8; byte_size as usize];
        match (is_array, init_e) {
            (true, CxxExpr::InitList(elems)) => {
                for (i, item) in elems.iter().take(count as usize).enumerate() {
                    write_const_elem_bytes(
                        compiler,
                        item,
                        &cvar.ns_path,
                        env,
                        elem_hir,
                        &mut bytes[(i * elem_sz as usize)..((i + 1) * elem_sz as usize)],
                    )?;
                }
            }
            (false, expr) => {
                write_const_elem_bytes(compiler, expr, &cvar.ns_path, env, elem_hir, &mut bytes)?;
            }
            _ => {}
        }
        Some(bytes)
    } else {
        None
    };

    let linkage = if cvar.is_static {
        SymLinkage::Local
    } else {
        SymLinkage::Global
    };

    if let Some(&existing_idx) = compiler.constant_var_by_fq.get(&fq) {
        let entry = &mut compiler.constant_vars[existing_idx as usize];
        entry.align = entry.align.max(align);
        if entry.is_extern && !cvar.is_extern {
            entry.is_extern = false;
            entry.var_ty = var_ty;
            entry.byte_size = byte_size;
            entry.init_bytes = init_bytes;
        }
        return Ok(());
    }

    let idx = compiler.constant_vars.len() as u32;
    let var_cxx_ty = if is_array {
        CxxType::Ptr(Box::new(elem_cxx_ty))
    } else {
        elem_cxx_ty
    };
    compiler.constant_vars.push(HirConstantVar {
        name: sym_name,
        elem_ty: elem_hir,
        var_ty,
        is_array,
        byte_size,
        align,
        linkage,
        is_extern: cvar.is_extern,
        init_bytes,
    });
    compiler.constant_var_cxx_tys.push(var_cxx_ty);
    compiler.constant_var_by_fq.insert(fq, idx);
    Ok(())
}

fn mangle_cxx_namespace_var_symbol(ns: &[String], name: &str) -> String {
    if ns.is_empty() {
        return name.to_string();
    }
    let mut path: Vec<_> = ns.iter().cloned().map(NameSegment::ident).collect();
    path.push(NameSegment::ident(name));
    mangle_global_var(AbiLinkage::CxxItanium, &path)
}

fn extract_cxx_string_lit(mut expr: &CxxExpr) -> Option<&str> {
    loop {
        match expr {
            CxxExpr::StringLit(s) => return Some(s.as_str()),
            CxxExpr::InitList(items) if items.len() == 1 => expr = &items[0],
            CxxExpr::Cast { expr: inner, .. } => expr = inner,
            _ => return None,
        }
    }
}

fn emit_anon_cxx_rodata_cstr<B: ComputeBackend + Clone>(
    compiler: &mut CxxCompiler<B>,
    s: &str,
    anon_str_counter: &mut u32,
) -> String {
    let id = *anon_str_counter;
    *anon_str_counter += 1;
    let sym = format!(".Lcxx.str.{id}");
    let mut raw = gpucc_ir::mir::string_literal_bytes(s);
    raw.push(0);
    let len = raw.len() as u32;
    let arr_ty = compiler.types.intern_array(HirTypeTable::I8, len);
    compiler.globals.push(crate::hir::HirGlobalVar {
        name: sym.clone(),
        ty: arr_ty,
        linkage: SymLinkage::Local,
        section: gpucc_ir::mir::GlobalSectionKind::Rodata,
        size: len,
        align: 1,
        init_bytes: raw,
        relocs: Vec::new(),
    });
    sym
}

/// [expr.const] An initialized const integral object can be used in a
/// constant expression even when not declared `constexpr`.
fn register_integral_constant<B: ComputeBackend + Clone>(
    compiler: &mut CxxCompiler<B>,
    var: &CxxGlobalVarAst,
    ty: &CxxType,
    env: &TemplateSubstEnv,
) {
    let Some(init) = &var.init else { return };
    let Some(kind) = ty.const_int_kind_for_target(&compiler.enums, compiler.is_aarch64) else {
        return;
    };
    let scalar = match init {
        CxxExpr::InitList(items) if items.len() == 1 => &items[0],
        other => other,
    };
    if let Ok(cv) = compiler.eval_cxx_constexpr(scalar, &var.ns_path, None, env, &StdHashMap::new())
        && let Ok(value) = cv.cast_to_int(kind)
    {
        compiler
            .const_env
            .insert_const(join_ns_name(&var.ns_path, &var.name), value);
    }
}

impl CxxGlobalVarAst {
    fn symbol(&self) -> String {
        match self.linkage {
            AbiLinkage::ExternC => self.name.clone(),
            AbiLinkage::CxxItanium => mangle_cxx_namespace_var_symbol(&self.ns_path, &self.name),
        }
    }

    fn symbol_linkage(&self, is_top_const: bool) -> SymLinkage {
        if self.is_static || (!self.is_extern && !self.is_inline && is_top_const) {
            SymLinkage::Local
        } else if self.is_inline {
            SymLinkage::Weak
        } else {
            SymLinkage::Global
        }
    }
}

impl<B: ComputeBackend + Clone> CxxCompiler<B> {
    fn is_static_aggregate(&self, cid: types::ClassId) -> bool {
        let cls = &self.classes[cid.0 as usize];
        !cls.is_union
            && !cls.is_polymorphic
            && cls.base_class.is_none()
            && !cls.has_bitfields
            && !cls.has_nontrivial_dtor()
            && !self.class_has_user_ctors(cid)
    }

    /// Use static storage, not a scalar zero or a new temporary at every
    /// reference to a constexpr aggregate. Keep one object per specialization.
    fn register_const_aggregate(
        &mut self,
        key: String,
        symbol: String,
        ty: CxxType,
        value: &ConstVal,
        linkage: SymLinkage,
        align: Option<u32>,
    ) -> Result<u32, String> {
        if let Some(&idx) = self.cxx_global_var_by_fq.get(&key) {
            return Ok(idx);
        }
        if !matches!(value, ConstVal::Struct { .. }) {
            return Err(format!("expected aggregate initializer for `{key}`"));
        }
        let hir = ty.to_hir_type(&mut self.types, &self.classes, &self.enums);
        let size = self.types.size_of(hir).max(1);
        let mut bytes = vec![0; size as usize];
        write_const_value_bytes(&self.types, value, hir, &mut bytes)?;
        let idx = self.cxx_global_vars.len() as u32;
        self.cxx_global_vars
            .push((symbol.clone(), ty.with_const(), hir));
        self.cxx_global_var_by_fq.insert(key, idx);
        self.globals.push(crate::hir::HirGlobalVar {
            name: symbol,
            ty: hir,
            linkage,
            section: GlobalSectionKind::Rodata,
            size,
            align: self.types.align_of(hir).max(align.unwrap_or(1)),
            init_bytes: bytes,
            relocs: Vec::new(),
        });
        Ok(idx)
    }
}

fn register_cxx_global_var<B: ComputeBackend + Clone>(
    compiler: &mut CxxCompiler<B>,
    gvar: &CxxGlobalVarAst,
    env: &TemplateSubstEnv,
    anon_str_counter: &mut u32,
    pending_dyn_init_stmts: &mut Vec<(Vec<String>, CxxStmt)>,
) -> Result<(), String> {
    let (mut cxx_ty, type_eff_align) =
        compiler.resolve_type_with_effective_align(&gvar.ty, &gvar.ns_path, None, env)?;
    let explicit_align = compiler
        .eval_align_specs(&gvar.align_specs, &gvar.ns_path, None, env)?
        .unwrap_or(1);
    let is_top_const = cxx_ty.is_const_qualified();
    let (data, bss, import) = if gvar.is_thread_local {
        (
            GlobalSectionKind::Tdata,
            GlobalSectionKind::Tbss,
            GlobalSectionKind::TlsExtern,
        )
    } else {
        (
            GlobalSectionKind::Data,
            GlobalSectionKind::Bss,
            GlobalSectionKind::Extern,
        )
    };
    let initialized = if is_top_const && !gvar.is_thread_local {
        GlobalSectionKind::Rodata
    } else {
        data
    };

    // Deduce unsized outer array bound `T arr[] = ...` (preserving `Const` on element/array).
    if let CxxType::Array(elem_box, 0) = cxx_ty.unqualified().clone() {
        let deduced_len = match &gvar.init {
            Some(init_e) => {
                if let Some(s) = extract_cxx_string_lit(init_e)
                    && matches!(
                        elem_box.unqualified(),
                        CxxType::Builtin(
                            crate::itanium_mangle::BuiltinType::Char
                                | crate::itanium_mangle::BuiltinType::SChar
                                | crate::itanium_mangle::BuiltinType::UChar
                        )
                    )
                {
                    (gpucc_ir::mir::string_literal_bytes(s).len() + 1) as u32
                } else if let CxxExpr::InitList(items) = init_e {
                    items.len().max(1) as u32
                } else {
                    1
                }
            }
            None if gvar.is_extern => 1,
            None => {
                return Err(format!(
                    "definition of unsized array `{}` requires an initializer",
                    gvar.name
                ))
            }
        };
        let sized = CxxType::Array(elem_box, deduced_len);
        cxx_ty = if is_top_const {
            sized.with_const()
        } else {
            sized
        };
    }

    let fq = join_ns_name(&gvar.ns_path, &gvar.name);
    let sym_name = gvar.symbol();

    if is_top_const && compiler.const_env.get_const(&fq).is_none() {
        register_integral_constant(compiler, gvar, &cxx_ty, env);
    }

    let hir_ty = cxx_ty.to_hir_type(&mut compiler.types, &compiler.classes, &compiler.enums);
    let size = compiler.types.size_of(hir_ty).max(1);
    let align = compiler
        .types
        .align_of(hir_ty)
        .max(type_eff_align)
        .max(explicit_align)
        .max(1);

    if let Some(&existing_idx) = compiler.cxx_global_var_by_fq.get(&fq) {
        if gvar.is_extern && gvar.init.is_none() {
            return Ok(());
        }
        compiler.cxx_global_vars[existing_idx as usize] =
            (sym_name.clone(), cxx_ty.clone(), hir_ty);
    } else {
        let gidx = compiler.cxx_global_vars.len() as u32;
        compiler
            .cxx_global_vars
            .push((sym_name.clone(), cxx_ty.clone(), hir_ty));
        compiler.cxx_global_var_by_fq.insert(fq.clone(), gidx);
    }

    if gvar.is_extern && gvar.init.is_none() {
        compiler.globals.push(crate::hir::HirGlobalVar {
            name: sym_name,
            ty: hir_ty,
            linkage: SymLinkage::Global,
            section: import,
            size: 0,
            align,
            init_bytes: Vec::new(),
            relocs: Vec::new(),
        });
        return Ok(());
    }

    let linkage = gvar.symbol_linkage(is_top_const);

    let Some(ref init_e) = gvar.init else {
        compiler.globals.push(crate::hir::HirGlobalVar {
            name: sym_name,
            ty: hir_ty,
            linkage,
            section: bss,
            size,
            align,
            init_bytes: Vec::new(),
            relocs: Vec::new(),
        });
        return Ok(());
    };

    // Case 1: Pointer initialized from a string literal (`char const* info_compiler = "INFO:...";`)
    if matches!(cxx_ty.unqualified(), CxxType::Ptr(_))
        && let Some(s) = extract_cxx_string_lit(init_e)
    {
        let str_sym = emit_anon_cxx_rodata_cstr(compiler, s, anon_str_counter);
        compiler.globals.push(crate::hir::HirGlobalVar {
            name: sym_name,
            ty: hir_ty,
            linkage,
            section: data,
            size: 8,
            align: align.max(8),
            init_bytes: vec![0u8; 8],
            relocs: vec![gpucc_ir::mir::DataReloc {
                offset: 0,
                symbol: str_sym,
                addend: 0,
            }],
        });
        return Ok(());
    }

    // Case 2: Character array initialized from a string literal (`const char s[] = "hello";`)
    if let CxxType::Array(elem_box, _) = cxx_ty.unqualified()
        && matches!(
            elem_box.unqualified(),
            CxxType::Builtin(
                crate::itanium_mangle::BuiltinType::Char
                    | crate::itanium_mangle::BuiltinType::SChar
                    | crate::itanium_mangle::BuiltinType::UChar
            )
        )
        && let Some(s) = extract_cxx_string_lit(init_e)
    {
        let raw = gpucc_ir::mir::string_literal_bytes(s);
        let mut bytes = vec![0u8; size as usize];
        let copy_n = raw.len().min(bytes.len());
        bytes[..copy_n].copy_from_slice(&raw[..copy_n]);
        compiler.globals.push(crate::hir::HirGlobalVar {
            name: sym_name,
            ty: hir_ty,
            linkage,
            section: initialized,
            size,
            align,
            init_bytes: bytes,
            relocs: Vec::new(),
        });
        return Ok(());
    }

    // Case 3: Array initialized from `{ item0, item1, ... }` (e.g. `CMakeCXXCompilerABI.cpp`
    // `char const info_sizeof_dptr[] = { 'I', 'N', ..., ('0' + (sizeof(void*) % 10)), ']', '\0' };`)
    if let (CxxType::Array(elem_box, _), CxxExpr::InitList(items)) = (cxx_ty.unqualified(), init_e) {
        let elem_hir =
            elem_box.to_hir_type(&mut compiler.types, &compiler.classes, &compiler.enums);
        let elem_sz = compiler.types.size_of(elem_hir).max(1) as usize;
        let mut bytes = vec![0u8; size as usize];
        let mut relocs = Vec::new();
        let mut all_const = true;
        for (idx, item) in items.iter().enumerate() {
            let off = idx * elem_sz;
            if off + elem_sz > bytes.len() {
                break;
            }
            if matches!(elem_box.unqualified(), CxxType::Ptr(_))
                && let Some(s) = extract_cxx_string_lit(item)
            {
                let str_sym = emit_anon_cxx_rodata_cstr(compiler, s, anon_str_counter);
                relocs.push(gpucc_ir::mir::DataReloc {
                    offset: off as u64,
                    symbol: str_sym,
                    addend: 0,
                });
            } else if write_const_elem_bytes(
                compiler,
                item,
                &gvar.ns_path,
                env,
                elem_hir,
                &mut bytes[off..off + elem_sz],
            )
            .is_err()
            {
                all_const = false;
                break;
            }
        }
        if all_const {
            let section = if relocs.is_empty() { initialized } else { data };
            compiler.globals.push(crate::hir::HirGlobalVar {
                name: sym_name,
                ty: hir_ty,
                linkage,
                section,
                size,
                align,
                init_bytes: bytes,
                relocs,
            });
            return Ok(());
        }
    }

    // Case 3b: Trivially-initializable aggregate struct (`struct S { long a; long b; } g = { 20, 22 };`)
    // with all-constant field initializers — emit directly into `.data`/`.rodata`/`.bss` like `g++`!
    if let (CxxType::Class(cid), CxxExpr::InitList(items)) = (cxx_ty.unqualified(), init_e) {
        let cls = &compiler.classes[cid.0 as usize];
        if compiler.is_static_aggregate(*cid) && items.len() <= cls.fields.len() {
            let fields_snapshot: Vec<(u16, TypeId, Option<CxxExpr>)> = cls
                .fields
                .iter()
                .zip(cls.field_hir_indices.iter())
                .map(|((_, fty, def_e), &fidx)| {
                    let fh = fty.to_hir_type(&mut compiler.types, &compiler.classes, &compiler.enums);
                    (fidx, fh, def_e.clone())
                })
                .collect();
            let sid = compiler.classes[cid.0 as usize].struct_id;
            let field_offsets = compiler.types.structs[sid.0 as usize]
                .layout
                .field_offsets
                .clone();
            let mut bytes = vec![0u8; size as usize];
            let mut ok_const = true;
            for (i, (fidx, fh, def_e)) in fields_snapshot.iter().enumerate() {
                let Some(val_e) = items.get(i).or(def_e.as_ref()) else {
                    continue;
                };
                let off = field_offsets[*fidx as usize] as usize;
                let fsz = compiler.types.size_of(*fh).max(1) as usize;
                if off + fsz > bytes.len()
                    || write_const_elem_bytes(
                        compiler,
                        val_e,
                        &gvar.ns_path,
                        env,
                        *fh,
                        &mut bytes[off..off + fsz],
                    )
                    .is_err()
                {
                    ok_const = false;
                    break;
                }
            }
            if ok_const {
                let all_zero = bytes.iter().all(|&b| b == 0);
                let section = if all_zero && !is_top_const {
                    bss
                } else {
                    initialized
                };
                compiler.globals.push(crate::hir::HirGlobalVar {
                    name: sym_name,
                    ty: hir_ty,
                    linkage,
                    section,
                    size,
                    align,
                    init_bytes: if section == bss { Vec::new() } else { bytes },
                    relocs: Vec::new(),
                });
                return Ok(());
            }
        }
    }

    // Case 4: Scalar / SIMD vector constant expression (`int g = 42;`, `const char* p = nullptr;`, `float32x4_t v = {1,2,3,4};`)
    if !matches!(cxx_ty.unqualified(), CxxType::Array(..) | CxxType::Class(_)) {
        let mut bytes = vec![0u8; size as usize];
        let is_vec = matches!(compiler.types.get(hir_ty), HirType::Vector { .. });
        let scalar_res = match init_e {
            CxxExpr::InitList(items) if items.is_empty() => Ok(()),
            CxxExpr::InitList(items) if items.len() == 1 && !is_vec => write_const_elem_bytes(
                compiler,
                &items[0],
                &gvar.ns_path,
                env,
                hir_ty,
                &mut bytes,
            ),
            other if matches!(other, CxxExpr::Nullptr) && !is_vec => Ok(()),
            other => write_const_elem_bytes(
                compiler,
                other,
                &gvar.ns_path,
                env,
                hir_ty,
                &mut bytes,
            ),
        };
        if scalar_res.is_ok() {
            let all_zero = bytes.iter().all(|&b| b == 0);
            let section = if all_zero && !is_top_const {
                bss
            } else {
                initialized
            };
            compiler.globals.push(crate::hir::HirGlobalVar {
                name: sym_name,
                ty: hir_ty,
                linkage,
                section,
                size,
                align,
                init_bytes: if section == bss { Vec::new() } else { bytes },
                relocs: Vec::new(),
            });
            return Ok(());
        }
    }

    if gvar.is_thread_local {
        return Err(format!(
            "dynamic thread-local initialization of `{}` is not supported",
            gvar.name
        ));
    }

    // Case 5: Dynamic C++ initializer (`int g = runtime_fn();`) — emit `.bss` storage and run
    // assignment inside a synthesized `.init_array` constructor before `main()`!
    compiler.globals.push(crate::hir::HirGlobalVar {
        name: sym_name,
        ty: hir_ty,
        linkage,
        section: bss,
        size,
        align,
        init_bytes: Vec::new(),
        relocs: Vec::new(),
    });
    let rhs_expr = match init_e {
        CxxExpr::InitList(items)
            if matches!(
                cxx_ty.unqualified(),
                CxxType::Class(_) | CxxType::Vector { .. }
            ) =>
        {
            CxxExpr::Construct {
                ty: gvar.ty.clone(),
                args: items.iter().cloned().map(ast::CxxCallArg::Single).collect(),
                is_brace: true,
            }
        }
        CxxExpr::InitList(items) if items.len() == 1 => items[0].clone(),
        other => other.clone(),
    };
    let assign_stmt = CxxStmt::Expr(CxxExpr::Binary {
        op: BinOp::Assign,
        lhs: Box::new(CxxExpr::Name(CxxQualName::simple(gvar.name.clone()))),
        rhs: Box::new(rhs_expr),
    });
    pending_dyn_init_stmts.push((gvar.ns_path.clone(), assign_stmt));
    Ok(())
}

fn write_const_elem_bytes<B: ComputeBackend + Clone>(
    compiler: &mut CxxCompiler<B>,
    expr: &CxxExpr,
    ns: &[String],
    env: &TemplateSubstEnv,
    elem_hir: TypeId,
    dst: &mut [u8],
) -> Result<(), String> {
    if let HirType::Vector { elem, lanes } = *compiler.types.get(elem_hir) {
        let lane_sz = compiler.types.size_of(elem).max(1) as usize;
        let items: Vec<CxxExpr> = match expr {
            CxxExpr::InitList(elems) => elems.clone(),
            CxxExpr::Construct { args, .. } => compiler.expand_call_args(args, env)?,
            _ => return Err("non-constant vector global initializer".to_string()),
        };
        if items.len() > lanes as usize {
            return Err("excess elements in constant vector initializer".to_string());
        }
        for (i, item) in items.iter().enumerate() {
            let off = i * lane_sz;
            write_const_elem_bytes(compiler, item, ns, env, elem, &mut dst[off..off + lane_sz])?;
        }
        return Ok(());
    }
    if elem_hir == HirTypeTable::F64 {
        let d = match expr {
            CxxExpr::Float64Lit(v) => *v,
            CxxExpr::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } if matches!(inner.as_ref(), CxxExpr::Float64Lit(_)) => {
                let CxxExpr::Float64Lit(v) = inner.as_ref() else {
                    unreachable!()
                };
                -*v
            }
            other => {
                let cv = compiler.eval_cxx_constexpr(other, ns, None, env, &StdHashMap::new())?;
                match cv {
                    gpucc_ir::constexpr_eval::ConstVal::Float(f) => f64::from(f),
                    other_cv => other_cv.as_i64()? as f64,
                }
            }
        };
        dst[..8].copy_from_slice(&d.to_le_bytes());
        return Ok(());
    }
    let cv = compiler.eval_cxx_constexpr(expr, ns, None, env, &StdHashMap::new())?;
    write_const_value_bytes(&compiler.types, &cv, elem_hir, dst)
}

fn write_const_value_bytes(
    types: &HirTypeTable,
    cv: &ConstVal,
    ty: TypeId,
    dst: &mut [u8],
) -> Result<(), String> {
    if let ConstVal::Struct { fields, .. } = cv {
        let HirType::Struct(sid) = *types.get(ty) else {
            return Err("expected a class type for a constexpr object".into());
        };
        let def = &types.structs[sid.0 as usize];
        for (i, (name, value)) in fields.iter().enumerate() {
            let Some((_, field_ty)) = def.fields.get(i).filter(|(n, _)| n == name) else {
                return Err(format!("unsupported constexpr field `{name}`"));
            };
            let offset = def.layout.field_offsets[i] as usize;
            let end = offset + types.size_of(*field_ty) as usize;
            let bytes = dst
                .get_mut(offset..end)
                .ok_or("invalid constexpr object layout")?;
            write_const_value_bytes(types, value, *field_ty, bytes)?;
        }
        return Ok(());
    }
    if ty == HirTypeTable::F32 {
        dst[..4].copy_from_slice(&cv.as_f32()?.to_le_bytes());
        return Ok(());
    }
    if ty == HirTypeTable::F64 {
        let d = match cv {
            ConstVal::Float(v) => f64::from(*v),
            _ => cv.as_i64()? as f64,
        };
        dst[..8].copy_from_slice(&d.to_le_bytes());
        return Ok(());
    }
    let iv = cv.as_i128()?;
    match types.get(ty) {
        HirType::Bool | HirType::I8 | HirType::U8 => {
            dst[0] = iv as u8;
        }
        HirType::I16 | HirType::U16 => {
            dst[..2].copy_from_slice(&(iv as i16).to_le_bytes());
        }
        HirType::I32 | HirType::U32 => {
            dst[..4].copy_from_slice(&(iv as i32).to_le_bytes());
        }
        _ => {
            let n = dst.len().min(8);
            dst[..n].copy_from_slice(&(iv as i64).to_le_bytes()[..n]);
        }
    }
    Ok(())
}

fn propagate_device_exec_space(funcs: &mut [HirFunc]) {
    // Any `HostDevice` function containing PTX inline `asm` or GPU coordinate builtins (`threadIdx`, etc.)
    // is strictly device-only and cannot be emitted into the host CPU object file.
    for f in funcs.iter_mut() {
        if f.exec_space == ExecSpace::HostDevice
            && (!f.inline_asms.is_empty()
                || f.ops
                    .iter()
                    .any(|op| matches!(op.kind, HirOpKind::GpuBuiltin(_))))
        {
            f.exec_space = ExecSpace::Device;
        }
    }

    let name_to_idx: FxHashMap<String, usize> = funcs
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name.clone(), i))
        .collect();

    let uses_rodata: Vec<bool> = funcs
        .iter()
        .map(|f| {
            f.ops
                .iter()
                .any(|op| matches!(op.kind, HirOpKind::StringAddr(_)))
        })
        .collect();

    let callees_per_fn: Vec<Vec<usize>> = funcs
        .iter()
        .map(|f| {
            let mut cs = Vec::new();
            for op in &f.ops {
                if let HirOpKind::Call { ref callee, .. } | HirOpKind::CallSret { ref callee, .. } =
                    op.kind
                    && let Some(&cidx) = name_to_idx.get(callee)
                    && !cs.contains(&cidx)
                {
                    cs.push(cidx);
                }
            }
            cs
        })
        .collect();

    let mut worklist: Vec<usize> = funcs
        .iter()
        .enumerate()
        .filter_map(|(i, f)| {
            matches!(
                f.exec_space,
                ExecSpace::GlobalKernel | ExecSpace::Device | ExecSpace::HostDevice
            )
            .then_some(i)
        })
        .collect();

    while let Some(caller_idx) = worklist.pop() {
        for &callee_idx in &callees_per_fn[caller_idx] {
            if funcs[callee_idx].exec_space == ExecSpace::Host && !uses_rodata[callee_idx] {
                funcs[callee_idx].exec_space = ExecSpace::HostDevice;
                worklist.push(callee_idx);
            }
        }
    }
}

fn topo_sort_hir_funcs(funcs: Vec<HirFunc>) -> Vec<HirFunc> {
    let n = funcs.len();
    let name_to_idx: FxHashMap<String, usize> = funcs
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name.clone(), i))
        .collect();

    let mut state = vec![0u8; n];
    let mut post_order = Vec::with_capacity(n);

    fn dfs(
        u: usize,
        funcs: &[HirFunc],
        name_to_idx: &FxHashMap<String, usize>,
        state: &mut [u8],
        post_order: &mut Vec<usize>,
    ) {
        state[u] = 1;
        for op in &funcs[u].ops {
            if let HirOpKind::Call { ref callee, .. } | HirOpKind::CallSret { ref callee, .. } =
                op.kind
                && let Some(&v) = name_to_idx.get(callee)
                && state[v] == 0
            {
                dfs(v, funcs, name_to_idx, state, post_order);
            }
        }
        state[u] = 2;
        post_order.push(u);
    }

    for i in 0..n {
        if state[i] == 0 {
            dfs(i, &funcs, &name_to_idx, &mut state, &mut post_order);
        }
    }

    let mut slots: Vec<Option<HirFunc>> = funcs.into_iter().map(Some).collect();
    post_order
        .into_iter()
        .map(|idx| slots[idx].take().unwrap())
        .collect()
}

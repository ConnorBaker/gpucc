//! Transactional overload and partial-specialization probes ([temp.deduct]).
//!
//! A rejected candidate may have completed classes, installed nested declarations,
//! and queued functions (including destructors and virtuals) while substituting an
//! earlier parameter. Merely removing the last class_cache entry isn't sufficient.

use crate::hir::{HirAggMemberSpec, HirTypeTable};
use gpucc_algebra::ComputeBackend;
use gpucc_ir::constexpr_eval::{ConstEnv, ConstVal};
use rustc_hash::{FxHashMap, FxHashSet};

use super::ast::CxxGlobalVarAst;
use super::types::*;

/// Parsed declarations are append-only during substitution. Don't copy the
/// translation unit, function bodies, or already lowered HIR for each overload.
/// The HIR interner, on the other hand, has private caches keyed by numeric IDs
/// and must be restored together with its records.
pub(super) struct Checkpoint {
    class_asts: usize,
    func_asts: usize,
    var_asts: usize,
    enums: usize,
    globals: usize,
    variables: usize,
    queue: usize,
    externs: usize,
    insts: usize,
    calls: usize,
    classes: Vec<ConcreteClass>,
    functions: Vec<FuncInstance>,
    types: HirTypeTable,
    const_env: ConstEnv,
    const_decl_tys: FxHashMap<String, CxxType>,
    vars: FxHashMap<(String, Vec<ConcreteTemplateArg>), (CxxType, ConstVal)>,
    aliases: FxHashMap<String, CxxType>,
    alignments: FxHashMap<String, (u32, bool)>,
    pending_externs: FxHashMap<String, CxxGlobalVarAst>,
    pending_bases: FxHashMap<ClassId, Vec<(ClassId, Vec<HirAggMemberSpec>)>>,
    vtables: FxHashSet<String>,
    rtti: FxHashSet<String>,
}

impl<B: ComputeBackend + Clone> CxxCompiler<B> {
    /// Most probes only read previously interned types. Defer the snapshot to
    /// the first declaration, and transfer it up on nested success so an outer
    /// failure also rolls back the effects of successful inner substitutions.
    pub(super) fn try_substitution<T>(
        &mut self,
        probe: impl FnOnce(&mut Self) -> Option<T>,
    ) -> Option<T> {
        self.substitutions.push(None);
        let result = probe(self);
        if let Some(saved) = self.substitutions.pop().unwrap() {
            if result.is_none() {
                self.restore_substitution(*saved);
            } else if let Some(parent @ None) = self.substitutions.last_mut() {
                *parent = Some(saved);
            }
        }
        result
    }

    /// For trait and conversion checks only the answer (e.g. an existing
    /// method's AST index) escapes; even successful probes are unevaluated.
    pub(super) fn probe_only<T>(&mut self, probe: impl FnOnce(&mut Self) -> T) -> T {
        self.substitutions.push(None);
        let result = probe(self);
        if let Some(saved) = self.substitutions.pop().unwrap() {
            self.restore_substitution(*saved);
        }
        result
    }

    pub(super) fn before_declaration(&mut self) {
        let Some(slot @ None) = self.substitutions.last_mut() else {
            return;
        };
        *slot = Some(Box::new(Checkpoint {
            class_asts: self.class_asts.len(),
            func_asts: self.func_asts.len(),
            var_asts: self.var_template_asts.len(),
            enums: self.enums.len(),
            globals: self.globals.len(),
            variables: self.cxx_global_vars.len(),
            queue: self.pending_func_queue.len(),
            externs: self.extern_funcs.len(),
            insts: self.unique_template_insts.len(),
            calls: self.total_template_calls,
            classes: self.classes.clone(),
            functions: self.func_instances.clone(),
            types: self.types.clone(),
            const_env: self.const_env.clone(),
            const_decl_tys: self.const_decl_tys.clone(),
            vars: self.var_template_cache.clone(),
            aliases: self.resolved_aliases.clone(),
            alignments: self.alias_alignments.clone(),
            pending_externs: self.pending_extern_vars.clone(),
            pending_bases: self.pending_base_layouts.clone(),
            vtables: self.emitted_vtables.clone(),
            rtti: self.emitted_rtti.clone(),
        }));
    }

    fn restore_substitution(&mut self, saved: Checkpoint) {
        fn trim(groups: &mut FxHashMap<String, Vec<usize>>, limit: usize) {
            groups.retain(|_, ids| {
                ids.retain(|&id| id < limit);
                !ids.is_empty()
            });
        }
        self.class_asts.truncate(saved.class_asts);
        self.func_asts.truncate(saved.func_asts);
        self.var_template_asts.truncate(saved.var_asts);
        trim(&mut self.class_groups, saved.class_asts);
        trim(&mut self.func_by_short_name, saved.func_asts);
        trim(&mut self.var_template_groups, saved.var_asts);
        self.func_friend_class.retain(|&id, _| id < saved.func_asts);
        self.classes = saved.classes;
        self.class_cache
            .retain(|_, id| (id.0 as usize) < self.classes.len());
        self.class_template_owners
            .retain(|_, id| (id.0 as usize) < self.classes.len());
        self.enums.truncate(saved.enums);
        self.enum_by_fq
            .retain(|_, id| (id.0 as usize) < saved.enums);
        self.func_instances = saved.functions;
        self.func_inst_by_key
            .retain(|_, id| (id.0 as usize) < self.func_instances.len());
        self.pending_func_queue.truncate(saved.queue);
        for f in self.extern_funcs.drain(saved.externs..) {
            self.seen_externs.remove(&f.name);
        }
        self.unique_template_insts.truncate(saved.insts);
        self.total_template_calls = saved.calls;
        self.globals.truncate(saved.globals);
        self.cxx_global_vars.truncate(saved.variables);
        self.cxx_global_var_by_fq
            .retain(|_, i| (*i as usize) < saved.variables);
        self.types = saved.types;
        self.const_env = saved.const_env;
        self.const_decl_tys = saved.const_decl_tys;
        self.var_template_cache = saved.vars;
        self.resolved_aliases = saved.aliases;
        self.alias_alignments = saved.alignments;
        self.pending_extern_vars = saved.pending_externs;
        self.pending_base_layouts = saved.pending_bases;
        self.emitted_vtables = saved.vtables;
        self.emitted_rtti = saved.rtti;
    }
}

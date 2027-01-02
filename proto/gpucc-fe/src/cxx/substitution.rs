//! Transactional overload and partial-specialization probes ([temp.deduct]).
//!
//! A rejected candidate may have completed classes, installed nested declarations,
//! and queued functions (including destructors and virtuals) while substituting an
//! earlier parameter. Merely removing the last class_cache entry isn't sufficient.

use crate::hir::{HirAggMemberSpec, HirTypeTable, TypeId};
use gpucc_algebra::ComputeBackend;
use gpucc_ir::constexpr_eval::{ConstFuncDef, ConstVal};
use rustc_hash::FxHashMap;

use super::ast::CxxGlobalVarAst;
use super::types::*;

type ClassKey = (String, Option<Vec<ConcreteTemplateArg>>);
type VariableKey = (String, Vec<ConcreteTemplateArg>);
type BaseLayout = (ClassId, Vec<HirAggMemberSpec>);
type Global = (String, CxxType, TypeId);

/// Take the watermarks at probe entry: even substitutions that don't declare
/// anything can populate a cache or increment the template call count.
/// Probes append to `pending_func_queue`; only the outer body-lowering loop
/// takes a batch. Likewise new extern names are paired with `extern_funcs`
/// pushes. Neither worklist can be consumed until all probes have returned.
pub(super) struct Checkpoint {
    trail: usize,
    class_asts: usize,
    func_asts: usize,
    var_asts: usize,
    classes: usize,
    enums: usize,
    functions: usize,
    globals: usize,
    variables: usize,
    queue: usize,
    externs: usize,
    insts: usize,
    calls: usize,
    types: Option<Box<HirTypeTable>>,
}

/// A single LIFO trail spans all active probes. Group pushes need only the
/// previous length (None for a new key), not a copy of the overload set. Box
/// displaced values so large ASTs don't inflate every entry; the common case
/// of adding a new name doesn't allocate a box.
pub(super) enum Undo {
    Class(ClassId, Box<ConcreteClass>),
    CopyInfo(ClassId, Option<ClassCopyInfo>),
    Function(FuncInstanceId, Box<FuncInstance>),
    Global(u32, Box<Global>),
    ClassGroup(String, Option<usize>),
    FunctionGroup(String, Option<usize>),
    VariableGroup(String, Option<usize>),
    Friend(usize, Option<Box<ClassId>>),
    ClassCache(ClassKey, Option<Box<ClassId>>),
    Owner(String, Option<Box<ClassId>>),
    Enum(String, Option<Box<EnumId>>),
    FunctionKey(String, Option<Box<FuncInstanceId>>),
    GlobalKey(String, Option<Box<u32>>),
    Constant(String, Option<Box<ConstVal>>),
    ConstFunction(String, Option<Box<ConstFuncDef>>),
    ConstType(String, Option<Box<CxxType>>),
    Variable(VariableKey, Option<Box<(CxxType, ConstVal)>>),
    Alias(String, Option<Box<CxxType>>),
    Alignment(String, Option<Box<(u32, bool)>>),
    PendingExtern(String, Option<Box<CxxGlobalVarAst>>),
    BasePush(ClassId, Option<usize>),
    BasesRemoved(ClassId, Vec<BaseLayout>),
    Vtable(String),
    Rtti(String),
}

// Keep the write barrier and the write together. Outside a substitution these
// are ordinary map operations: no key clone, extra lookup or trail allocation.
macro_rules! insert {
    ($method:ident, $($field:ident).+, $undo:ident, $key:ty, $value:ty) => {
        pub(super) fn $method(&mut self, key: $key, value: $value) {
            if self.substitutions.is_empty() {
                self.$($field).+.insert(key, value);
            } else {
                let old = self.$($field).+.insert(key.clone(), value);
                self.undo.push(Undo::$undo(key, old.map(Box::new)));
            }
        }
    };
}

macro_rules! append {
    ($method:ident, $field:ident, $undo:ident, $key:ty, $value:ty) => {
        pub(super) fn $method(&mut self, key: $key, value: $value) {
            if !self.substitutions.is_empty() {
                let old = self.$field.get(&key).map(Vec::len);
                self.undo.push(Undo::$undo(key.clone(), old));
            }
            self.$field.entry(key).or_default().push(value);
        }
    };
}

impl<B: ComputeBackend + Clone> CxxCompiler<B> {
    pub(super) fn try_substitution<T>(
        &mut self,
        probe: impl FnOnce(&mut Self) -> Option<T>,
    ) -> Option<T> {
        self.begin_substitution();
        let result = probe(self);
        let saved = self.substitutions.pop().unwrap();
        if result.is_none() {
            self.restore_substitution(saved);
        } else if let Some(parent) = self.substitutions.last_mut() {
            // An inner commit leaves its entries on the parent's trail. The
            // earliest HIR snapshot is the one needed by an outer failure.
            if parent.types.is_none() {
                parent.types = saved.types;
            }
        } else {
            self.undo.clear();
        }
        result
    }

    /// For trait and conversion checks only the answer (e.g. an existing
    /// method's AST index) escapes; even successful probes are unevaluated.
    pub(super) fn probe_only<T>(&mut self, probe: impl FnOnce(&mut Self) -> T) -> T {
        self.begin_substitution();
        let result = probe(self);
        let saved = self.substitutions.pop().unwrap();
        self.restore_substitution(saved);
        result
    }

    fn begin_substitution(&mut self) {
        self.substitutions.push(Checkpoint {
            trail: self.undo.len(),
            class_asts: self.class_asts.len(),
            func_asts: self.func_asts.len(),
            var_asts: self.var_template_asts.len(),
            classes: self.classes.len(),
            enums: self.enums.len(),
            functions: self.func_instances.len(),
            globals: self.globals.len(),
            variables: self.cxx_global_vars.len(),
            queue: self.pending_func_queue.len(),
            externs: self.extern_funcs.len(),
            insts: self.unique_template_insts.len(),
            calls: self.total_template_calls,
            types: None,
        });
    }

    /// The HIR interner has private name and type caches keyed by numeric IDs.
    /// Its records cannot safely be truncated independently of those caches.
    pub(super) fn before_declaration(&mut self) {
        if let Some(saved) = self.substitutions.last_mut()
            && saved.types.is_none()
        {
            saved.types = Some(Box::new(self.types.clone()));
        }
    }

    /// Class construction initializes newly appended records directly. Writes
    /// to existing records (e.g. resolving a deferred alias) need an undo entry.
    pub(super) fn before_class_change(&mut self, id: ClassId) {
        let i = id.0 as usize;
        if self.substitutions.last().is_some_and(|s| i < s.classes) {
            self.undo
                .push(Undo::Class(id, Box::new(self.classes[i].clone())));
        }
    }

    pub(super) fn cache_copy_info(&mut self, id: ClassId, info: ClassCopyInfo) {
        let i = id.0 as usize;
        let old = self.classes[i].copy_info.replace(info);
        if self.substitutions.last().is_some_and(|s| i < s.classes) {
            self.undo.push(Undo::CopyInfo(id, old));
        }
    }

    pub(super) fn function_mut(&mut self, id: FuncInstanceId) -> &mut FuncInstance {
        let i = id.0 as usize;
        if self.substitutions.last().is_some_and(|s| i < s.functions) {
            self.undo
                .push(Undo::Function(id, Box::new(self.func_instances[i].clone())));
        }
        &mut self.func_instances[i]
    }

    pub(super) fn replace_global(&mut self, id: u32, value: Global) {
        let i = id as usize;
        let old = std::mem::replace(&mut self.cxx_global_vars[i], value);
        if self.substitutions.last().is_some_and(|s| i < s.variables) {
            self.undo.push(Undo::Global(id, Box::new(old)));
        }
    }

    append!(push_class_decl, class_groups, ClassGroup, String, usize);
    append!(
        push_func_decl,
        func_by_short_name,
        FunctionGroup,
        String,
        usize
    );
    append!(
        push_var_decl,
        var_template_groups,
        VariableGroup,
        String,
        usize
    );
    append!(
        push_base_layout,
        pending_base_layouts,
        BasePush,
        ClassId,
        BaseLayout
    );
    insert!(set_friend, func_friend_class, Friend, usize, ClassId);
    insert!(cache_class, class_cache, ClassCache, ClassKey, ClassId);
    insert!(
        set_class_owner,
        class_template_owners,
        Owner,
        String,
        ClassId
    );
    insert!(cache_enum, enum_by_fq, Enum, String, EnumId);
    insert!(
        cache_function,
        func_inst_by_key,
        FunctionKey,
        String,
        FuncInstanceId
    );
    insert!(cache_global, cxx_global_var_by_fq, GlobalKey, String, u32);
    insert!(set_const, const_env.constants, Constant, String, ConstVal);
    insert!(
        set_const_func,
        const_env.funcs,
        ConstFunction,
        String,
        ConstFuncDef
    );
    insert!(set_const_type, const_decl_tys, ConstType, String, CxxType);
    insert!(
        cache_variable,
        var_template_cache,
        Variable,
        VariableKey,
        (CxxType, ConstVal)
    );
    insert!(cache_alias, resolved_aliases, Alias, String, CxxType);
    insert!(
        set_alignment,
        alias_alignments,
        Alignment,
        String,
        (u32, bool)
    );
    insert!(
        defer_extern,
        pending_extern_vars,
        PendingExtern,
        String,
        CxxGlobalVarAst
    );

    pub(super) fn uncache_class(&mut self, key: ClassKey) {
        if let Some(old) = self.class_cache.remove(&key)
            && !self.substitutions.is_empty()
        {
            self.undo.push(Undo::ClassCache(key, Some(Box::new(old))));
        }
    }

    pub(super) fn remove_const_func(&mut self, key: String) {
        if let Some(old) = self.const_env.funcs.remove(&key)
            && !self.substitutions.is_empty()
        {
            self.undo
                .push(Undo::ConstFunction(key, Some(Box::new(old))));
        }
    }

    pub(super) fn take_pending_extern(&mut self, key: &str) -> Option<CxxGlobalVarAst> {
        let var = self.pending_extern_vars.remove(key)?;
        if !self.substitutions.is_empty() {
            self.undo.push(Undo::PendingExtern(
                key.to_owned(),
                Some(Box::new(var.clone())),
            ));
        }
        Some(var)
    }

    pub(super) fn take_base_layouts(&mut self, id: ClassId) -> Option<Vec<BaseLayout>> {
        let layouts = self.pending_base_layouts.remove(&id)?;
        if !self.substitutions.is_empty() {
            self.undo.push(Undo::BasesRemoved(id, layouts.clone()));
        }
        Some(layouts)
    }

    pub(super) fn mark_vtable(&mut self, name: &str) -> bool {
        let new = self.emitted_vtables.insert(name.to_owned());
        if new && !self.substitutions.is_empty() {
            self.undo.push(Undo::Vtable(name.to_owned()));
        }
        new
    }

    pub(super) fn mark_rtti(&mut self, name: &str) -> bool {
        let new = self.emitted_rtti.insert(name.to_owned());
        if new && !self.substitutions.is_empty() {
            self.undo.push(Undo::Rtti(name.to_owned()));
        }
        new
    }

    fn restore_substitution(&mut self, saved: Checkpoint) {
        fn truncate<K: Eq + std::hash::Hash, V>(
            map: &mut FxHashMap<K, Vec<V>>,
            key: K,
            old: Option<usize>,
        ) {
            if let Some(len) = old {
                map.get_mut(&key).unwrap().truncate(len);
            } else {
                map.remove(&key);
            }
        }
        // Works for both the C++ maps and the IR evaluator's public maps.
        macro_rules! restore {
            ($map:expr, $key:expr, $old:expr) => {
                if let Some(value) = $old {
                    $map.insert($key, *value);
                } else {
                    $map.remove(&$key);
                }
            };
        }

        // Replay before truncation: a committed child may have changed a
        // record that its parent created. Don't log the inverse writes.
        for change in self.undo.drain(saved.trail..).rev() {
            match change {
                Undo::Class(id, old) => self.classes[id.0 as usize] = *old,
                Undo::CopyInfo(id, old) => self.classes[id.0 as usize].copy_info = old,
                Undo::Function(id, old) => self.func_instances[id.0 as usize] = *old,
                Undo::Global(id, old) => self.cxx_global_vars[id as usize] = *old,
                Undo::ClassGroup(k, n) => truncate(&mut self.class_groups, k, n),
                Undo::FunctionGroup(k, n) => truncate(&mut self.func_by_short_name, k, n),
                Undo::VariableGroup(k, n) => truncate(&mut self.var_template_groups, k, n),
                Undo::BasePush(k, n) => truncate(&mut self.pending_base_layouts, k, n),
                Undo::Friend(k, v) => restore!(self.func_friend_class, k, v),
                Undo::ClassCache(k, v) => restore!(self.class_cache, k, v),
                Undo::Owner(k, v) => restore!(self.class_template_owners, k, v),
                Undo::Enum(k, v) => restore!(self.enum_by_fq, k, v),
                Undo::FunctionKey(k, v) => restore!(self.func_inst_by_key, k, v),
                Undo::GlobalKey(k, v) => restore!(self.cxx_global_var_by_fq, k, v),
                Undo::Constant(k, v) => restore!(self.const_env.constants, k, v),
                Undo::ConstFunction(k, v) => restore!(self.const_env.funcs, k, v),
                Undo::ConstType(k, v) => restore!(self.const_decl_tys, k, v),
                Undo::Variable(k, v) => restore!(self.var_template_cache, k, v),
                Undo::Alias(k, v) => restore!(self.resolved_aliases, k, v),
                Undo::Alignment(k, v) => restore!(self.alias_alignments, k, v),
                Undo::PendingExtern(k, v) => restore!(self.pending_extern_vars, k, v),
                Undo::BasesRemoved(k, v) => {
                    self.pending_base_layouts.insert(k, v);
                }
                Undo::Vtable(k) => {
                    self.emitted_vtables.remove(&k);
                }
                Undo::Rtti(k) => {
                    self.emitted_rtti.remove(&k);
                }
            }
        }
        self.class_asts.truncate(saved.class_asts);
        self.func_asts.truncate(saved.func_asts);
        self.var_template_asts.truncate(saved.var_asts);
        self.classes.truncate(saved.classes);
        self.enums.truncate(saved.enums);
        self.func_instances.truncate(saved.functions);
        self.pending_func_queue.truncate(saved.queue);
        for f in self.extern_funcs.drain(saved.externs..) {
            self.seen_externs.remove(&f.name);
        }
        self.unique_template_insts.truncate(saved.insts);
        self.total_template_calls = saved.calls;
        self.globals.truncate(saved.globals);
        self.cxx_global_vars.truncate(saved.variables);
        if let Some(types) = saved.types {
            self.types = *types;
        }
    }
}

#[cfg(test)]
mod tests;

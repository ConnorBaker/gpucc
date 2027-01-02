//! HIR Function, Statement, Constructor/Destructor, NRVO & Euler-Tour RAII Lowerer.

use std::collections::HashMap as StdHashMap;

use crate::hir::{
    HirBinOp, HirInlineAsm, HirLValue, HirOp, HirOpId, HirOpKind, HirScopeId, HirStmt, HirStmtId,
    HirSymId, HirSymbol, HirType, HirTypeTable, HirUnaryOp, HirVarStorage, TypeId,
};
use crate::itanium_mangle::BuiltinType;
use crate::layout_euler::NO_NODE;
use gpucc_algebra::ComputeBackend;
use gpucc_ir::constexpr_eval::{ConstIntKind, ConstVal};
use gpucc_ir::mir::ExecSpace;
use rustc_hash::{FxHashMap, FxHashSet};

use super::ast::*;
use super::lower_class::inspect_auto_qualifiers;
use super::types::*;

#[derive(Clone)]
pub(super) struct LocalVar {
    pub(super) sym: HirSymId,
    pub(super) cxx_ty: CxxType,
    /// True when `sym` holds a hidden non-null `HirType::Ptr` (`T&`, `const T&`, `T&&`,
    /// `ParamAbi::IndirectStruct`, or an NRVO variable backed directly by `__sret`).
    pub(super) is_ref_storage: bool,
    /// True when `sym` is a by-value non-trivial parameter (`ParamAbi::IndirectStruct`),
    /// which ISO C++ `[class.copy.elision]/3` treats as implicitly movable on `return`.
    pub(super) is_indirect_val_param: bool,
    /// True when `sym` is the function's active NRVO local variable constructed directly in `*__sret`.
    pub(super) is_nrvo_sret: bool,
    /// True when `sym` is a non-assignable array or `extern __shared__` decay address.
    pub(super) is_array_ptr: bool,
}

#[derive(Clone)]
pub(super) struct LoweredVal {
    pub(super) op: HirOpId,
    pub(super) cxx_ty: CxxType,
    pub(super) is_lval: bool,
    pub(super) lval: Option<HirLValue>,
}

pub(super) struct FuncLowerer<'a, B: ComputeBackend + Clone> {
    pub(super) compiler: &'a mut CxxCompiler<B>,
    pub(super) inst_id: FuncInstanceId,
    pub(super) ns_path: Vec<String>,
    pub(super) enclosing_class: Option<ClassId>,
    pub(super) func_exec_space: ExecSpace,
    pub(super) is_destructor_fn: bool,
    pub(super) subst_env: TemplateSubstEnv,
    pub(super) ret_cxx_ty: CxxType,
    pub(super) ret_abi: RetAbi,
    pub(super) hir_ret_ty: TypeId,
    pub(super) sret_sym: Option<HirSymId>,
    pub(super) this_sym: Option<HirSymId>,
    /// Keep the caller's full-expression cleanup scope, but not its lexical
    /// bindings, when lowering a default argument at the call site.
    pub(super) in_default_argument: bool,
    pub(super) body_root_scope: Option<HirScopeId>,
    pub(super) nrvo_candidate: Option<String>,
    pub(super) nrvo_active: bool,

    pub(super) symbols: Vec<HirSymbol>,
    pub(super) ops: Vec<HirOp>,
    pub(super) call_args: Vec<HirOpId>,
    pub(super) stmts: Vec<HirStmt>,
    pub(super) block_items: Vec<HirStmtId>,
    pub(super) inline_asms: Vec<HirInlineAsm>,

    /// Pass 4 Tarjan-Vishkin Euler-Tour scope & AST parent forest!
    pub(super) ast_parents: Vec<u32>,
    pub(super) ast_is_scope: Vec<bool>,
    pub(super) scope_vars: Vec<FxHashMap<String, LocalVar>>,
    /// Block-scope externs and statics refer to globals but have lexical visibility.
    pub(super) block_globals: FxHashMap<HirScopeId, FxHashMap<String, u32>>,
    pub(super) scope_consts: Vec<FxHashMap<String, ConstVal>>,
    pub(super) scope_aliases: Vec<FxHashMap<String, CxxType>>,
    pub(super) scope_alias_alignments: Vec<FxHashMap<String, (u32, bool)>>,
    /// Ordered RAII variables per lexical scope, destroyed in strict reverse construction order
    /// on scope exit, full-expression end (`[class.temporary]/4`), and `return`!
    pub(super) scope_raii: Vec<Vec<RaiiEntry>>,
    pub(super) loop_stack: Vec<LoopCtx>,
    pub(super) jumps: Option<FunctionJumps>,
    pub(super) prvalue_temps: FxHashSet<HirSymId>,
    pub(super) expr_depth: u32,
    pub(super) result_slots: Vec<ResultSlot>,
    pub(super) next_slot_offer: u32,
    pub(super) tmp_counter: u32,
    pub(super) var_decl_backing_scope: Option<HirScopeId>,
    /// Shared per-function exception pointer + selector stack slots for `HirStmt::EhTry`.
    pub(super) eh_slots: Option<(HirSymId, HirSymId)>,
    /// Function-wide 1-based LSDA type-filter table (`None` = `catch (...)`, `Some(sym)` = `_ZTI*`).
    pub(super) eh_type_filters: Vec<Option<String>>,
}

/// A [stmt.dcl] jump can only enter scopes with vacuous initializations.
/// For jumps leaving scopes (including backward jumps within a scope) keep
/// the live cleanup stack at the source until the target is known.
#[derive(Default)]
pub(super) struct FunctionJumps {
    labels: FxHashMap<String, (u32, JumpPoint)>,
    gotos: Vec<(String, HirStmtId, JumpPoint, Vec<RaiiEntry>)>,
    initializations: FxHashMap<HirScopeId, usize>,
}

type JumpPoint = Vec<(HirScopeId, usize, usize)>; // scope, non-vacuous initializations, RAII depth

#[derive(Clone)]
pub(super) enum RaiiAction {
    /// Destroy automatic local variable `sym` (`dtor(&sym)`).
    LocalDtor { sym: HirSymId, dtor: String },
    /// Unwind-only cleanup call `callee(ptr_sym)` (e.g. NRVO `*__sret` destructor or
    /// `__cxa_free_exception(buf_sym)` while constructing an exception object).
    UnwindOnlyPtrCall { ptr_sym: HirSymId, callee: String },
    /// Unwind-only base subobject destructor inside a constructor (`[except.ctor]/2`).
    UnwindOnlyThisBase {
        cid: ClassId,
        base_cid: ClassId,
        dtor: String,
    },
    /// Unwind-only member field destructor inside a constructor (`[except.ctor]/2`).
    UnwindOnlyThisField {
        struct_id: crate::hir::StructId,
        field_idx: u16,
        sub_hir_ty: TypeId,
        dtor: String,
    },
    /// Exit an active `catch` handler (`__cxa_end_catch()`), executed on both normal exit and unwind.
    EndCatch,
    /// Destroy element `index` of automatic local array `arr_sym` (`dtor(&arr_sym[index])`),
    /// executed on both normal scope exit and exception unwind.
    ArrayElemDtor {
        arr_sym: HirSymId,
        arr_hir: TypeId,
        elem_hir: TypeId,
        index: u32,
        dtor: String,
    },
}

impl RaiiAction {
    pub(super) fn runs_on_normal_exit(&self) -> bool {
        matches!(
            self,
            Self::LocalDtor { .. } | Self::ArrayElemDtor { .. } | Self::EndCatch
        )
    }

    pub(super) fn local_sym(&self) -> Option<HirSymId> {
        match self {
            Self::LocalDtor { sym, .. } | Self::ArrayElemDtor { arr_sym: sym, .. } => Some(*sym),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub(super) struct RaiiEntry {
    pub(super) action: RaiiAction,
    /// `None` = unconditionally active; `Some(flag_sym)` = conditionally constructed inside
    /// a short-circuit branch (`&&`, `||`, `?:`), gated by `if (flag_sym != 0)` at cleanup.
    pub(super) cond_flag: Option<HirSymId>,
    /// `self.stmts.len()` right after this entry became active: statements in the owning scope
    /// with `id.0 >= born_after_stmt` execute while this entry is live and unwind through it.
    pub(super) born_after_stmt: u32,
}

#[derive(Clone)]
pub(super) struct LoopCtx {
    pub(super) body_scope: HirScopeId,
    /// `switch` body: a `break` target, transparent to `continue`.
    pub(super) is_switch: bool,
}

#[derive(Clone, Copy)]
pub(super) struct ResultSlot {
    pub(super) offer: u32,
    pub(super) idx: usize,
    pub(super) depth: u32,
    pub(super) dest_ptr: HirOpId,
    pub(super) struct_ty: TypeId,
}

impl<'a, B: ComputeBackend + Clone> FuncLowerer<'a, B> {
    pub(super) fn push_scope(&mut self, parent: Option<HirScopeId>) -> HirScopeId {
        let id = HirScopeId(self.ast_parents.len() as u32);
        self.ast_parents.push(parent.map_or(NO_NODE, |p| p.0));
        self.ast_is_scope.push(true);
        self.scope_vars.push(FxHashMap::default());
        self.scope_consts.push(FxHashMap::default());
        self.scope_aliases.push(FxHashMap::default());
        self.scope_alias_alignments.push(FxHashMap::default());
        self.scope_raii.push(Vec::new());
        id
    }

    pub(super) fn push_ast_leaf(&mut self, scope: HirScopeId) {
        self.ast_parents.push(scope.0);
        self.ast_is_scope.push(false);
        self.scope_vars.push(FxHashMap::default());
        self.scope_consts.push(FxHashMap::default());
        self.scope_aliases.push(FxHashMap::default());
        self.scope_alias_alignments.push(FxHashMap::default());
        self.scope_raii.push(Vec::new());
    }

    pub(super) fn fresh_tmp_name(&mut self, prefix: &str) -> String {
        let id = self.tmp_counter;
        self.tmp_counter += 1;
        format!("__{prefix}_{id}")
    }

    pub(super) fn declare_raw_sym(
        &mut self,
        name: String,
        hir_ty: TypeId,
        scope: HirScopeId,
        is_param: bool,
    ) -> HirSymId {
        self.declare_sym_with_storage(name, hir_ty, scope, is_param, HirVarStorage::Auto)
    }

    pub(super) fn declare_sym_with_storage(
        &mut self,
        name: String,
        hir_ty: TypeId,
        scope: HirScopeId,
        is_param: bool,
        storage: HirVarStorage,
    ) -> HirSymId {
        let sym = HirSymId(self.symbols.len() as u32);
        self.symbols.push(HirSymbol {
            name,
            ty: hir_ty,
            scope,
            is_param,
            address_taken: false,
            storage,
        });
        sym
    }

    pub(super) fn register_local_var(&mut self, scope: HirScopeId, name: String, var: LocalVar) {
        self.scope_vars[scope.0 as usize].insert(name, var);
    }

    pub(super) fn push_raii_action(&mut self, scope: HirScopeId, action: RaiiAction) {
        let born_after_stmt = self.stmts.len() as u32;
        self.scope_raii[scope.0 as usize].push(RaiiEntry {
            action,
            cond_flag: None,
            born_after_stmt,
        });
    }

    /// Record an unwind-only destructor `dtor(sub_ptr)` in `unwind_scope` for an already-constructed
    /// base, member, or array-element subobject (`[except.ctor]/2`) so if a subsequent subobject
    /// initializer throws, all completed subobjects unwind in reverse construction order.
    pub(super) fn push_subobject_unwind_dtor(
        &mut self,
        unwind_scope: HirScopeId,
        sub_ptr: HirOpId,
        dtor: String,
        out: &mut Vec<HirStmtId>,
    ) {
        let ptr_ty = self.ops[sub_ptr.0 as usize].ty;
        let tname = self.fresh_tmp_name("sub_eh_ptr");
        let ptr_sym = self.declare_raw_sym(tname, ptr_ty, unwind_scope, false);
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: ptr_sym,
                init: Some(sub_ptr),
            },
            unwind_scope,
        ));
        self.push_raii_action(
            unwind_scope,
            RaiiAction::UnwindOnlyPtrCall {
                ptr_sym,
                callee: dtor,
            },
        );
    }

    pub(super) fn register_raii_if_needed(
        &mut self,
        scope: HirScopeId,
        sym: HirSymId,
        cxx_ty: &CxxType,
    ) {
        if cxx_ty.is_ref() {
            return;
        }
        if let CxxType::Class(cid) = cxx_ty.unqualified()
            && let Some(dtor_sym) = self.compiler.classes[cid.0 as usize].dtor_mangled_d1.clone()
        {
            self.symbols[sym.0 as usize].address_taken = true;
            self.push_raii_action(
                scope,
                RaiiAction::LocalDtor {
                    sym,
                    dtor: dtor_sym,
                },
            );
        }
    }

    /// Lifetime-extend a temporary `sym` (bound to a local `const T&` / `T&&` reference variable)
    /// by hoisting its destructor entry from the initializer's full-expression scope into `target_scope`.
    pub(super) fn hoist_raii_sym_to_scope(&mut self, sym: HirSymId, target_scope: HirScopeId) {
        for sc_idx in (0..self.scope_raii.len()).rev() {
            if let Some(pos) = self.scope_raii[sc_idx]
                .iter()
                .position(|e| e.action.local_sym() == Some(sym))
            {
                if sc_idx != target_scope.0 as usize {
                    let entry = self.scope_raii[sc_idx].remove(pos);
                    self.symbols[sym.0 as usize].scope = target_scope;
                    if let Some(f) = entry.cond_flag {
                        self.symbols[f.0 as usize].scope = target_scope;
                    }
                    self.scope_raii[target_scope.0 as usize].push(entry);
                }
                return;
            }
        }
    }

    /// Hoist RAII temporaries materialized inside a conditionally-evaluated branch (`&&`, `||`, `?:`)
    /// into `parent_scope` under boolean construction flags so they stay alive until the end of the
    /// enclosing full-expression (`[class.temporary]/4`) while never running destructors for
    /// unevaluated branches!
    pub(super) fn hoist_conditional_raii_from_branch(
        &mut self,
        branch_scope: HirScopeId,
        parent_scope: HirScopeId,
        pre_branch_out: &mut Vec<HirStmtId>,
        branch_stmts: &mut Vec<HirStmtId>,
    ) {
        let entries = std::mem::take(&mut self.scope_raii[branch_scope.0 as usize]);
        if entries.is_empty() {
            return;
        }
        for mut entry in entries {
            if let Some(sym) = entry.action.local_sym() {
                self.symbols[sym.0 as usize].scope = parent_scope;
            }
            match entry.cond_flag {
                None => {
                    let fname = self.fresh_tmp_name("cond_dtor");
                    let fsym = self.declare_raw_sym(fname, HirTypeTable::I8, parent_scope, false);
                    let zero = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I8);
                    pre_branch_out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: fsym,
                            init: Some(zero),
                        },
                        parent_scope,
                    ));
                    let one = self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I8);
                    let set_flag = self.push_stmt(
                        HirStmt::Assign {
                            target: HirLValue::Var(fsym),
                            value: one,
                        },
                        branch_scope,
                    );
                    let ins_at = branch_stmts
                        .iter()
                        .position(|id| id.0 >= entry.born_after_stmt)
                        .unwrap_or(branch_stmts.len());
                    branch_stmts.insert(ins_at, set_flag);
                    entry.cond_flag = Some(fsym);
                }
                Some(existing_flag) => {
                    self.symbols[existing_flag.0 as usize].scope = parent_scope;
                    let zero = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I8);
                    pre_branch_out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: existing_flag,
                            init: Some(zero),
                        },
                        parent_scope,
                    ));
                }
            }
            entry.born_after_stmt = self.stmts.len() as u32;
            self.scope_raii[parent_scope.0 as usize].push(entry);
        }
    }

    pub(super) fn lookup_local(&self, name: &str, mut scope: HirScopeId) -> Option<LocalVar> {
        if self.in_default_argument {
            return None;
        }
        loop {
            if let Some(v) = self.scope_vars[scope.0 as usize].get(name) {
                return Some(v.clone());
            }
            let p = self.ast_parents[scope.0 as usize];
            if p == NO_NODE {
                return None;
            }
            scope = HirScopeId(p);
        }
    }

    pub(super) fn lookup_block_global(&self, name: &str, mut scope: HirScopeId) -> Option<u32> {
        if self.in_default_argument || self.block_globals.is_empty() {
            return None;
        }
        loop {
            if let Some(&index) = self
                .block_globals
                .get(&scope)
                .and_then(|vars| vars.get(name))
            {
                return Some(index);
            }
            let parent = self.ast_parents[scope.0 as usize];
            if parent == NO_NODE || self.scope_vars[scope.0 as usize].contains_key(name) {
                return None;
            }
            scope = HirScopeId(parent);
        }
    }

    pub(super) fn lookup_local_const(&self, name: &str, mut scope: HirScopeId) -> Option<ConstVal> {
        if self.in_default_argument {
            return None;
        }
        loop {
            if let Some(v) = self.scope_consts[scope.0 as usize].get(name) {
                return Some(v.clone());
            }
            let p = self.ast_parents[scope.0 as usize];
            if p == NO_NODE {
                return None;
            }
            scope = HirScopeId(p);
        }
    }

    pub(super) fn collect_constexpr_locals(
        &self,
        mut scope: HirScopeId,
    ) -> StdHashMap<String, ConstVal> {
        let mut map = self.subst_env.to_constexpr_locals();
        if self.in_default_argument {
            return map;
        }
        let mut chain = Vec::new();
        loop {
            chain.push(scope);
            let p = self.ast_parents[scope.0 as usize];
            if p == NO_NODE {
                break;
            }
            scope = HirScopeId(p);
        }
        for sc in chain.into_iter().rev() {
            for (k, v) in &self.scope_consts[sc.0 as usize] {
                map.insert(k.clone(), v.clone());
            }
        }
        map
    }

    pub(super) fn collect_local_var_types(
        &self,
        mut scope: HirScopeId,
    ) -> FxHashMap<String, CxxType> {
        let mut map = FxHashMap::default();
        if self.in_default_argument {
            return map;
        }
        let mut chain = Vec::new();
        loop {
            chain.push(scope);
            let p = self.ast_parents[scope.0 as usize];
            if p == NO_NODE {
                break;
            }
            scope = HirScopeId(p);
        }
        for sc in chain.into_iter().rev() {
            if let Some(vars) = self.block_globals.get(&sc) {
                for (k, &i) in vars {
                    map.insert(
                        k.clone(),
                        self.compiler.cxx_global_vars[i as usize].1.clone(),
                    );
                }
            }
            for (k, v) in &self.scope_vars[sc.0 as usize] {
                map.insert(k.clone(), v.cxx_ty.clone());
            }
        }
        map
    }

    pub(super) fn eval_align_specs_in_scope(
        &mut self,
        specs: &[CxxAlignSpec],
        scope: HirScopeId,
    ) -> Result<Option<u32>, String> {
        let mut max_align: Option<u32> = None;
        let mut push_align = |a: u32| {
            max_align = Some(max_align.map_or(a, |prev| prev.max(a)));
        };
        for spec in specs {
            match spec {
                CxxAlignSpec::DefaultGnu => {
                    push_align(crate::simd::DEFAULT_GNU_ALIGNED_BYTES);
                }
                CxxAlignSpec::Expr(e) => {
                    let val = self.eval_constexpr_in_scope(e, scope)?.as_i128()?;
                    if let Some(a) = crate::simd::validate_alignment_value(val)? {
                        push_align(a);
                    }
                }
                CxxAlignSpec::Type(te) => {
                    if let CxxTypeExpr::Named(qn) = te
                        && let Some(single) = qn.as_single_ident()
                    {
                        if let Some(&(_, val)) = self.subst_env.nttps.get(single) {
                            if let Some(a) = crate::simd::validate_alignment_value(val)? {
                                push_align(a);
                            }
                            continue;
                        }
                        if let Some(cv) = self.lookup_local_const(single, scope) {
                            let val = cv.as_i128()?;
                            if let Some(a) = crate::simd::validate_alignment_value(val)? {
                                push_align(a);
                            }
                            continue;
                        }
                    }
                    match self.resolve_local_or_global_type_with_align(te, scope) {
                        Ok((ty, eff_a)) => {
                            if ty.is_void() || matches!(ty.unqualified(), CxxType::Function(_)) {
                                return Err(
                                    "`alignas` cannot be applied to incomplete or function type"
                                        .to_string(),
                                );
                            }
                            push_align(eff_a.max(1));
                        }
                        Err(type_err) => {
                            if let CxxTypeExpr::Named(qn) = te
                                && let Ok(cv) =
                                    self.eval_constexpr_in_scope(&CxxExpr::Name(qn.clone()), scope)
                            {
                                let val = cv.as_i128()?;
                                if let Some(a) = crate::simd::validate_alignment_value(val)? {
                                    push_align(a);
                                }
                                continue;
                            }
                            return Err(type_err);
                        }
                    }
                }
                CxxAlignSpec::PackType(_) | CxxAlignSpec::PackExpr(_) => {
                    if let Some(a) = self.compiler.eval_align_specs(
                        std::slice::from_ref(spec),
                        &self.ns_path,
                        self.enclosing_class,
                        &self.subst_env,
                    )? {
                        push_align(a);
                    }
                }
            }
        }
        Ok(max_align)
    }

    pub(super) fn resolve_local_or_global_type_with_align(
        &mut self,
        texpr: &CxxTypeExpr,
        scope: HirScopeId,
    ) -> Result<(CxxType, u32), String> {
        match texpr {
            CxxTypeExpr::Const(i) => {
                let (t, a) = self.resolve_local_or_global_type_with_align(i, scope)?;
                Ok((t.with_const(), a))
            }
            CxxTypeExpr::Volatile(i) => {
                let (t, a) = self.resolve_local_or_global_type_with_align(i, scope)?;
                Ok((t.with_volatile(), a))
            }
            CxxTypeExpr::Attributed {
                inner,
                is_packed,
                align_specs,
            } => {
                let (mut t, base_a) = self.resolve_local_or_global_type_with_align(inner, scope)?;
                let mut eff = if *is_packed { 1 } else { base_a };
                if let Some(req_a) = self.eval_align_specs_in_scope(align_specs, scope)? {
                    eff = if *is_packed { req_a } else { eff.max(req_a) };
                    t = self
                        .compiler
                        .apply_alias_alignment_to_type(t, eff, *is_packed);
                }
                Ok((t, eff))
            }
            CxxTypeExpr::Array(elem_e, _) => {
                let ty = self.resolve_local_or_global_type(texpr, scope)?;
                let (elem_ty, elem_a) =
                    self.resolve_local_or_global_type_with_align(elem_e, scope)?;
                let elem_h = elem_ty.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let elem_sz = self.compiler.types.size_of(elem_h).max(1);
                if elem_a > 1 && elem_sz % elem_a != 0 {
                    return Err(format!(
                        "alignment of array elements ({elem_a}) is greater than element size ({elem_sz})"
                    ));
                }
                let hty = ty.non_ref().to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let nat_a = self.compiler.types.align_of(hty).max(1);
                Ok((ty, nat_a.max(elem_a)))
            }
            CxxTypeExpr::Named(qn) => {
                if !self.in_default_argument && let Some(single) = qn.as_single_ident() {
                    let mut s = scope;
                    loop {
                        if let Some(t) = self.scope_aliases[s.0 as usize].get(single).cloned() {
                            let hty = t.non_ref().to_hir_type(
                                &mut self.compiler.types,
                                &self.compiler.classes,
                                &self.compiler.enums,
                            );
                            let nat_a = self.compiler.types.align_of(hty).max(1);
                            if let Some(&(al, allow_under)) =
                                self.scope_alias_alignments[s.0 as usize].get(single)
                            {
                                let eff = if allow_under { al } else { nat_a.max(al) };
                                return Ok((t, eff));
                            }
                            return Ok((t, nat_a));
                        }
                        let p = self.ast_parents[s.0 as usize];
                        if p == NO_NODE {
                            break;
                        }
                        s = HirScopeId(p);
                    }
                }
                self.compiler.resolve_type_with_effective_align(
                    texpr,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                )
            }
            _ => {
                let ty = self.resolve_local_or_global_type(texpr, scope)?;
                let hty = ty.non_ref().to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let nat_a = self.compiler.types.align_of(hty).max(1);
                Ok((ty, nat_a))
            }
        }
    }

    pub(super) fn resolve_local_or_global_type(
        &mut self,
        texpr: &CxxTypeExpr,
        scope: HirScopeId,
    ) -> Result<CxxType, String> {
        match texpr {
            CxxTypeExpr::Const(i) => Ok(self.resolve_local_or_global_type(i, scope)?.with_const()),
            CxxTypeExpr::Volatile(i) => {
                Ok(self.resolve_local_or_global_type(i, scope)?.with_volatile())
            }
            CxxTypeExpr::Ptr(i) => Ok(CxxType::Ptr(Box::new(
                self.resolve_local_or_global_type(i, scope)?,
            ))),
            CxxTypeExpr::LValueRef(i) => {
                let t = self.resolve_local_or_global_type(i, scope)?;
                match t {
                    CxxType::LValueRef(_) => Ok(t),
                    CxxType::RValueRef(x) => Ok(CxxType::LValueRef(x)),
                    other => Ok(CxxType::LValueRef(Box::new(other))),
                }
            }
            CxxTypeExpr::RValueRef(i) => {
                let t = self.resolve_local_or_global_type(i, scope)?;
                match t {
                    CxxType::LValueRef(_) | CxxType::RValueRef(_) => Ok(t),
                    other => Ok(CxxType::RValueRef(Box::new(other))),
                }
            }
            CxxTypeExpr::Array(elem_e, opt_len) => {
                let (elem_t, elem_a) =
                    self.resolve_local_or_global_type_with_align(elem_e, scope)?;
                if elem_t.is_void() || elem_t.is_ref() || matches!(elem_t, CxxType::Function(_)) {
                    return Err(
                        "cannot form array of void, reference, or function type".to_string(),
                    );
                }
                let elem_h = elem_t.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let elem_sz = self.compiler.types.size_of(elem_h).max(1);
                if elem_a > 1 && elem_sz % elem_a != 0 {
                    return Err(format!(
                        "alignment of array elements ({elem_a}) is greater than element size ({elem_sz})"
                    ));
                }
                let n = if let Some(len_e) = opt_len {
                    let v = self.eval_constexpr_in_scope(len_e, scope)?.as_i64()?;
                    if v <= 0 {
                        return Err(format!("non-positive array bound {v}"));
                    }
                    if v > i64::from(i32::MAX) {
                        return Err(format!("array bound {v} is too large"));
                    }
                    if u64::from(elem_sz).saturating_mul(v as u64) > u64::from(i32::MAX as u32) {
                        return Err(format!("size of array of {v} elements is too large"));
                    }
                    v as u32
                } else {
                    0
                };
                Ok(CxxType::Array(Box::new(elem_t), n))
            }
            CxxTypeExpr::VectorBytes { elem, bytes } => {
                let elem_t = self.resolve_local_or_global_type(elem, scope)?;
                let n = self.eval_constexpr_in_scope(bytes, scope)?.as_i128()?;
                if !(1..=i128::from(u32::MAX)).contains(&n) {
                    return Err(format!("invalid SIMD `vector_size({n})`"));
                }
                self.compiler.apply_cxx_vector_size(elem_t, n as u32)
            }
            CxxTypeExpr::Attributed { .. } => Ok(self
                .resolve_local_or_global_type_with_align(texpr, scope)?
                .0),
            CxxTypeExpr::Decltype {
                expr,
                is_parenthesized_id,
            } => {
                let local_tys = self.collect_local_var_types(scope);
                self.compiler.infer_decltype_unevaluated(
                    expr,
                    *is_parenthesized_id,
                    &local_tys,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                )
            }
            CxxTypeExpr::TypeTransform { kind, arg } => {
                let t = self.resolve_local_or_global_type(arg, scope)?;
                self.compiler.apply_type_transform(*kind, t)
            }
            CxxTypeExpr::Named(qn) => {
                if !self.in_default_argument && let Some(single) = qn.as_single_ident() {
                    let mut s = scope;
                    loop {
                        if let Some(t) = self.scope_aliases[s.0 as usize].get(single) {
                            return Ok(t.clone());
                        }
                        let p = self.ast_parents[s.0 as usize];
                        if p == NO_NODE {
                            break;
                        }
                        s = HirScopeId(p);
                    }
                }
                self.compiler.resolve_type_expr(
                    texpr,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                )
            }
            _ => self.compiler.resolve_type_expr(
                texpr,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
            ),
        }
    }

    pub(super) fn push_op(&mut self, kind: HirOpKind, ty: TypeId) -> HirOpId {
        let id = HirOpId(self.ops.len() as u32);
        self.ops.push(HirOp { kind, ty });
        id
    }

    pub(super) fn push_stmt(&mut self, stmt: HirStmt, scope: HirScopeId) -> HirStmtId {
        self.push_ast_leaf(scope);
        let id = HirStmtId(self.stmts.len() as u32);
        self.stmts.push(stmt);
        id
    }

    pub(super) fn pack_slice(&mut self, ids: &[HirStmtId]) -> (u32, u32) {
        let start = self.block_items.len() as u32;
        self.block_items.extend_from_slice(ids);
        (start, ids.len() as u32)
    }

    pub(super) fn has_active_raii_to_root(&self, mut scope: HirScopeId) -> bool {
        loop {
            if self.scope_raii[scope.0 as usize]
                .iter()
                .any(|e| e.action.runs_on_normal_exit())
            {
                return true;
            }
            let p = self.ast_parents[scope.0 as usize];
            if p == NO_NODE {
                return false;
            }
            scope = HirScopeId(p);
        }
    }

    pub(super) fn ensure_cxxabi_extern(
        &mut self,
        name: &str,
        ret_ty: TypeId,
        param_tys: Vec<TypeId>,
    ) {
        if self.compiler.seen_externs.insert(name.to_string()) {
            self.compiler.extern_funcs.push(crate::hir::HirExternFunc {
                name: name.to_string(),
                exec_space: ExecSpace::Host,
                ret_ty,
                param_tys,
                variadic: false,
            });
        }
    }

    pub(super) fn ensure_eh_slots(&mut self) -> (HirSymId, HirSymId) {
        if let Some(pair) = self.eh_slots {
            return pair;
        }
        let root = HirScopeId(0);
        let void_ptr = self.compiler.types.intern_ptr(HirTypeTable::I8);
        let exc_name = self.fresh_tmp_name("eh_exc");
        let sel_name = self.fresh_tmp_name("eh_sel");
        let exc_sym = self.declare_raw_sym(exc_name, void_ptr, root, false);
        let sel_sym = self.declare_raw_sym(sel_name, HirTypeTable::I64, root, false);
        self.symbols[exc_sym.0 as usize].address_taken = true;
        self.symbols[sel_sym.0 as usize].address_taken = true;
        self.eh_slots = Some((exc_sym, sel_sym));
        (exc_sym, sel_sym)
    }

    pub(super) fn eh_filter_for(&mut self, tinfo_sym: Option<String>) -> u32 {
        if let Some(pos) = self.eh_type_filters.iter().position(|t| *t == tinfo_sym) {
            return (pos + 1) as u32;
        }
        self.eh_type_filters.push(tinfo_sym);
        self.eh_type_filters.len() as u32
    }

    pub(super) fn emit_dtor_call(
        &mut self,
        sym: HirSymId,
        dtor_callee: &str,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) {
        self.symbols[sym.0 as usize].address_taken = true;
        let sty = self.symbols[sym.0 as usize].ty;
        let pty = self.compiler.types.intern_ptr(sty);
        let vop = self.push_op(HirOpKind::Var(sym), sty);
        let addr_op = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::AddrOf,
                arg: vop,
            },
            pty,
        );
        let args_start = self.call_args.len() as u32;
        self.call_args.push(addr_op);
        let call_op = self.push_op(
            HirOpKind::Call {
                callee: dtor_callee.to_string(),
                args_start,
                args_len: 1,
            },
            HirTypeTable::VOID,
        );
        out.push(self.push_stmt(HirStmt::Expr(call_op), scope));
    }

    pub(super) fn addr_of_sym(&mut self, sym: HirSymId) -> HirOpId {
        self.symbols[sym.0 as usize].address_taken = true;
        let sty = self.symbols[sym.0 as usize].ty;
        let pty = self.compiler.types.intern_ptr(sty);
        let vop = self.push_op(HirOpKind::Var(sym), sty);
        self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::AddrOf,
                arg: vop,
            },
            pty,
        )
    }

    /// Adjust `derived_ptr` (`Derived*`) to the `Base*` sub-object pointer for `ancestor_cid`.
    pub(super) fn base_subobject_ptr(
        &mut self,
        derived_ptr: HirOpId,
        derived_cid: ClassId,
        ancestor_cid: ClassId,
    ) -> HirOpId {
        let base_hir = self.compiler.classes[ancestor_cid.0 as usize].hir_ty;
        let base_ptr_ty = self.compiler.types.intern_ptr(base_hir);
        if derived_cid == ancestor_cid {
            return self.coerce_hir_op(derived_ptr, base_ptr_ty);
        }
        // In a member of a stream base the actual address of its one
        // shared virtual subobject depends on the most-derived object.
        // The Itanium address point precedes it by offset-to-top, RTTI,
        // and (for a single virtual base) the vbase-offset entry.
        let cls = &self.compiler.classes[derived_cid.0 as usize];
        if let &[(id, _)] = cls.virtual_bases.as_slice()
            && let Some(tail) = self.compiler.cumulative_base_offset(id, ancestor_cid)
        {
            // Itanium §2.5.2: vptr[-1] = RTTI, [-2] = offset-to-top,
            // [-3] = the single vbase offset. A nonvirtual ancestor of the
            // vbase (e.g. ios_base in basic_ios) is relative to that base.
            let slot_ty = self.compiler.types.intern_ptr(HirTypeTable::I64);
            let vptr_ty = self.compiler.types.intern_ptr(slot_ty);
            let raw = self.coerce_hir_op(derived_ptr, vptr_ty);
            let vptr = self.push_op(HirOpKind::Unary { op: HirUnaryOp::Deref, arg: raw }, slot_ty);
            let index = self.push_op(HirOpKind::ConstInt(-3), HirTypeTable::I64);
            let offset = self.push_op(HirOpKind::Index { base: vptr, index }, HirTypeTable::I64);
            let lhs = self.coerce_hir_op(derived_ptr, HirTypeTable::U64);
            let ptr = self.push_op(HirOpKind::Binary { op: HirBinOp::Add, lhs, rhs: offset }, HirTypeTable::U64);
            return self.ptr_at_byte_offset(ptr, i64::from(tail), base_ptr_ty);
        }
        let byte_off = self
            .compiler
            .cumulative_base_offset(derived_cid, ancestor_cid)
            .unwrap_or(0);
        self.ptr_at_byte_offset(derived_ptr, i64::from(byte_off), base_ptr_ty)
    }

    pub(super) fn ptr_at_byte_offset(
        &mut self,
        derived_ptr: HirOpId,
        byte_off: i64,
        base_ptr_ty: TypeId,
    ) -> HirOpId {
        if byte_off == 0 {
            return self.coerce_hir_op(derived_ptr, base_ptr_ty);
        }
        let i8_ptr = self.compiler.types.intern_ptr(HirTypeTable::I8);
        let base_i8 = self.coerce_hir_op(derived_ptr, i8_ptr);
        let idx = self.push_op(HirOpKind::ConstInt(byte_off), HirTypeTable::I64);
        let byte_elem = self.push_op(
            HirOpKind::Index {
                base: base_i8,
                index: idx,
            },
            HirTypeTable::I8,
        );
        let raw_addr = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::AddrOf,
                arg: byte_elem,
            },
            i8_ptr,
        );
        self.coerce_hir_op(raw_addr, base_ptr_ty)
    }

    /// Store `&_ZTV<cid> + 16` into `*(u64**)obj_ptr` per Itanium C++ ABI §2.5.2.
    pub(super) fn emit_store_vptr(
        &mut self,
        obj_ptr: HirOpId,
        cid: ClassId,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) {
        if !self.compiler.classes[cid.0 as usize].is_polymorphic
            || !matches!(self.func_exec_space, ExecSpace::Host | ExecSpace::HostDevice)
        {
            return;
        }
        let Some(vt_sym) = self.compiler.classes[cid.0 as usize].vtable_symbol.clone() else {
            return;
        };
        let total_qwords = (2 + self.compiler.classes[cid.0 as usize].vtable_slots.len()) as u32;
        let vt_arr_ty = self
            .compiler
            .types
            .intern_array(HirTypeTable::U64, total_qwords);
        let u64_ptr_ty = self.compiler.types.intern_ptr(HirTypeTable::U64);
        let base_u64_ptr = if self.compiler.emitted_vtables.contains(&vt_sym) {
            let g_op = self.push_op(HirOpKind::GlobalVar(vt_sym), vt_arr_ty);
            self.coerce_hir_op(g_op, u64_ptr_ty)
        } else {
            // The key function and its vtable can reside in another DSO.
            // Use the same indirect address slot as external RTTI in PIEs.
            let slot = self.compiler.ensure_dw_ref_slot(&vt_sym);
            self.push_op(HirOpKind::GlobalVar(slot), u64_ptr_ty)
        };
        let idx2 = self.push_op(HirOpKind::ConstInt(2), HirTypeTable::I64);
        let elem2 = self.push_op(
            HirOpKind::Index {
                base: base_u64_ptr,
                index: idx2,
            },
            HirTypeTable::U64,
        );
        let vptr_val = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::AddrOf,
                arg: elem2,
            },
            u64_ptr_ty,
        );
        let u64_ptr_ptr = self.compiler.types.intern_ptr(u64_ptr_ty);
        let dst_vptr_slot = self.coerce_hir_op(obj_ptr, u64_ptr_ptr);
        out.push(self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Deref(dst_vptr_slot),
                value: vptr_val,
            },
            scope,
        ));
    }

    /// Emit member field destructors (in reverse declaration order) followed by `Base::~Base()` (`D2`/`D1`).
    pub(super) fn emit_destructor_member_and_base_cleanup(
        &mut self,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) {
        let (Some(cid), Some(tsym)) = (self.enclosing_class, self.this_sym) else {
            return;
        };
        let sid = self.compiler.classes[cid.0 as usize].struct_id;
        let cls_field_indices = self.compiler.classes[cid.0 as usize].field_hir_indices.clone();
        let cls_fields = self.compiler.classes[cid.0 as usize].fields.clone();
        let this_pty = self.symbols[tsym.0 as usize].ty;

        for (fidx, (_, fty, _)) in cls_fields.iter().enumerate().rev() {
            if fty.is_ref() {
                continue;
            }
            if let CxxType::Class(fcid) = *fty.unqualified()
                && let Some(fdtor) =
                    self.compiler.classes[fcid.0 as usize].dtor_mangled_d1.clone()
            {
                let this_ptr = self.push_op(HirOpKind::Var(tsym), this_pty);
                let f_hir = self.compiler.classes[fcid.0 as usize].hir_ty;
                let f_addr = self.address_of_lvalue(
                    &HirLValue::Field {
                        base: this_ptr,
                        struct_id: sid,
                        field_idx: cls_field_indices[fidx],
                        is_arrow: true,
                    },
                    f_hir,
                );
                let astart = self.call_args.len() as u32;
                self.call_args.push(f_addr);
                let cop = self.push_op(
                    HirOpKind::Call {
                        callee: fdtor,
                        args_start: astart,
                        args_len: 1,
                    },
                    HirTypeTable::VOID,
                );
                out.push(self.push_stmt(HirStmt::Expr(cop), scope));
            }
        }

        let bases: Vec<_> = self.compiler.classes[cid.0 as usize].direct_bases().rev().collect();
        for base_cid in bases {
            let base = &self.compiler.classes[base_cid.0 as usize];
            let Some(base_dtor) = base.dtor_mangled_d2.clone().or_else(|| base.dtor_mangled_d1.clone())
            else { continue };
            let this_ptr = self.push_op(HirOpKind::Var(tsym), this_pty);
            let base_ptr = self.base_subobject_ptr(this_ptr, cid, base_cid);
            let astart = self.call_args.len() as u32;
            self.call_args.push(base_ptr);
            let cop = self.push_op(
                HirOpKind::Call {
                    callee: base_dtor,
                    args_start: astart,
                    args_len: 1,
                },
                HirTypeTable::VOID,
            );
            out.push(self.push_stmt(HirStmt::Expr(cop), scope));
        }
    }

    pub(super) fn class_val_at(&mut self, ptr: HirOpId, cid: ClassId, is_lval: bool) -> LoweredVal {
        let sty = self.compiler.classes[cid.0 as usize].hir_ty;
        let op = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::Deref,
                arg: ptr,
            },
            sty,
        );
        LoweredVal {
            op,
            cxx_ty: CxxType::Class(cid),
            is_lval,
            lval: Some(HirLValue::Deref(ptr)),
        }
    }

    pub(super) fn adopt_prvalue_temp(&mut self, val: &LoweredVal) -> Option<HirSymId> {
        if val.is_lval {
            return None;
        }
        match val.lval {
            Some(HirLValue::Var(sym)) if self.prvalue_temps.remove(&sym) => Some(sym),
            _ => None,
        }
    }

    pub(super) fn peek_result_slot(&self) -> Option<(HirOpId, TypeId)> {
        let depth = self.expr_depth;
        self.result_slots
            .iter()
            .rev()
            .find(|s| s.depth == depth)
            .map(|s| (s.dest_ptr, s.struct_ty))
    }

    pub(super) fn take_result_slot(&mut self, struct_ty: TypeId) -> Option<HirOpId> {
        let depth = self.expr_depth;
        let pos = self
            .result_slots
            .iter()
            .rposition(|s| s.depth == depth && s.struct_ty == struct_ty)?;
        Some(self.result_slots.remove(pos).dest_ptr)
    }

    pub(super) fn lower_expr_into_slots(
        &mut self,
        expr: &CxxExpr,
        slots: &[(HirOpId, TypeId)],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(LoweredVal, Option<usize>), String> {
        let yields_own_prvalue = match expr {
            CxxExpr::Construct { .. }
            | CxxExpr::Call { .. }
            | CxxExpr::Unary { .. }
            | CxxExpr::Ternary { .. } => true,
            CxxExpr::Binary { op, .. } => !op.is_assignment() && *op != BinOp::Comma,
            _ => false,
        };
        if !yields_own_prvalue {
            return Ok((self.lower_expr(expr, scope, out)?, None));
        }
        self.with_result_slots(slots, self.expr_depth + 1, |this| this.lower_expr(expr, scope, out))
    }

    fn with_result_slots<T>(
        &mut self,
        slots: &[(HirOpId, TypeId)],
        depth: u32,
        lower: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<(T, Option<usize>), String> {
        let offer = self.next_slot_offer;
        self.next_slot_offer += 1;
        for (idx, &(dest_ptr, struct_ty)) in slots.iter().enumerate() {
            self.result_slots.push(ResultSlot {
                offer,
                idx,
                depth,
                dest_ptr,
                struct_ty,
            });
        }
        let res = lower(self);
        let used = (0..slots.len()).find(|&idx| {
            !self
                .result_slots
                .iter()
                .any(|s| s.offer == offer && s.idx == idx)
        });
        self.result_slots.retain(|s| s.offer != offer);
        Ok((res?, used))
    }

    pub(super) fn init_class_at(
        &mut self,
        dest_ptr: HirOpId,
        cid: ClassId,
        expr: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        if let CxxExpr::InitList(elems) = expr {
            let cargs: Vec<CxxCallArg> = elems.iter().cloned().map(CxxCallArg::Single).collect();
            return self.construct_class_at(dest_ptr, cid, &cargs, true, scope, out);
        }
        let sty = self.compiler.classes[cid.0 as usize].hir_ty;
        let (val, used) = self.lower_expr_into_slots(expr, &[(dest_ptr, sty)], scope, out)?;
        if used.is_some() {
            return Ok(());
        }
        self.convert_construct_class_at(dest_ptr, cid, &val, scope, out)
    }

    pub(super) fn convert_construct_class_at(
        &mut self,
        dest_ptr: HirOpId,
        cid: ClassId,
        val: &LoweredVal,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        if val.cxx_ty.decay() == CxxType::Class(cid) {
            return self.copy_construct_class_at(dest_ptr, cid, val, scope, out);
        }
        if let CxxType::Class(src_cid) = val.cxx_ty.decay()
            && self.compiler.is_same_or_base_of(cid, src_cid)
        {
            // Derived -> Base slicing copy/move construction!
            let src_ptr = self.struct_addr_op(val)?;
            let base_src_ptr = self.base_subobject_ptr(src_ptr, src_cid, cid);
            let base_val = self.class_val_at(base_src_ptr, cid, val.is_lval);
            return self.copy_construct_class_at(dest_ptr, cid, &base_val, scope, out);
        }
        let ctor = self.compiler.resolve_constructor_call(
            cid, std::slice::from_ref(&val.cxx_ty), &[val.is_lval],
            &self.ns_path, self.enclosing_class, &self.subst_env,
        );
        if let Ok(Some(ctor_fid)) = ctor {
            self.emit_call_to_func_instance(
                ctor_fid, Some(dest_ptr), std::slice::from_ref(val), scope, out,
            )?;
            return Ok(());
        }
        // Copy-initialization can instead use a source conversion function.
        // Offer the destination as the conversion's result object so the
        // prvalue requires neither a temporary nor a copy/move constructor.
        if matches!(val.cxx_ty.decay(), CxxType::Class(_))
            && (ctor.is_ok() || matches!(&ctor, Err(e) if e.starts_with("no matching")))
        {
            let struct_ty = self.compiler.classes[cid.0 as usize].hir_ty;
            let (converted, used) = self.with_result_slots(
                &[(dest_ptr, struct_ty)], self.expr_depth,
                |this| this.try_apply_user_conversion_op(val, &CxxType::Class(cid), scope, out),
            )?;
            if let Some(converted) = converted {
                if used.is_some() { return Ok(()); }
                return self.copy_construct_class_at(dest_ptr, cid, &converted, scope, out);
            }
        }
        ctor?;
        if matches!(val.cxx_ty.decay(), CxxType::Class(_)) {
            out.push(self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Deref(dest_ptr),
                    value: val.op,
                },
                scope,
            ));
            return Ok(());
        }
        let sid = self.compiler.classes[cid.0 as usize].struct_id;
        let cls_field_indices = self.compiler.classes[cid.0 as usize].field_hir_indices.clone();
        let first = self.compiler.classes[cid.0 as usize].fields.first().cloned();
        let Some((_, fty, _)) = first else {
            return Err(format!(
                "cannot initialize empty class `{}` from a scalar",
                self.compiler.classes[cid.0 as usize].canonical_key
            ));
        };
        let value = self.coerce_cxx_scalar(val, &fty);
        out.push(self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Field {
                    base: dest_ptr,
                    struct_id: sid,
                    field_idx: cls_field_indices[0],
                    is_arrow: true,
                },
                value,
            },
            scope,
        ));
        Ok(())
    }

    pub(super) fn copy_construct_class_at(
        &mut self,
        dest_ptr: HirOpId,
        cid: ClassId,
        src: &LoweredVal,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        let info = self.compiler.class_copy_info(cid);
        let src_is_const = src.cxx_ty.non_ref().is_const_qualified();
        let ctor_ast = if src.is_lval || src_is_const {
            if info.copy_deleted {
                return Err(format!(
                    "copy constructor of `{}` is deleted",
                    self.compiler.classes[cid.0 as usize].canonical_key
                ));
            }
            info.copy_ctor
        } else {
            if info.move_deleted && info.copy_deleted {
                return Err(format!(
                    "move/copy constructor of `{}` is deleted",
                    self.compiler.classes[cid.0 as usize].canonical_key
                ));
            }
            info.move_ctor.or(info.copy_ctor)
        };
        if let Some(ast_idx) = ctor_ast {
            let fid = self
                .compiler
                .get_or_queue_func_instance(ast_idx, Some(cid), &[])?;
            let _ = self.emit_call_to_func_instance(
                fid,
                Some(dest_ptr),
                std::slice::from_ref(src),
                scope,
                out,
            )?;
            return Ok(());
        }

        // Implicit memberwise copy/move constructor:
        out.push(self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Deref(dest_ptr),
                value: src.op,
            },
            scope,
        ));
        if info.nontrivial {
            let sub_eh_scope = self.push_scope(Some(scope));
            let src_ptr = self.struct_addr_op(src)?;
            let bases: Vec<_> = self.compiler.classes[cid.0 as usize].direct_bases().collect();
            for bcid in bases {
                let b_dest = self.base_subobject_ptr(dest_ptr, cid, bcid);
                if self.compiler.class_copy_info(bcid).nontrivial {
                    let b_src = self.base_subobject_ptr(src_ptr, cid, bcid);
                    let b_val = self.class_val_at(b_src, bcid, src.is_lval);
                    self.copy_construct_class_at(b_dest, bcid, &b_val, scope, out)?;
                }
                if let Some(base_dtor) = self.compiler.classes[bcid.0 as usize]
                    .dtor_mangled_d2
                    .clone()
                    .or_else(|| self.compiler.classes[bcid.0 as usize].dtor_mangled_d1.clone())
                {
                    self.push_subobject_unwind_dtor(sub_eh_scope, b_dest, base_dtor, out);
                }
            }
            // Stamp `cid`'s own vtable pointer so polymorphic slicing (`Base b = derived;`)
            // binds `b`'s dynamic type to `Base`, not `Derived`!
            if self.compiler.classes[cid.0 as usize].is_polymorphic {
                self.emit_store_vptr(dest_ptr, cid, scope, out);
            }
            let sid = self.compiler.classes[cid.0 as usize].struct_id;
            let cls_field_indices =
                self.compiler.classes[cid.0 as usize].field_hir_indices.clone();
            let cls_fields = self.compiler.classes[cid.0 as usize].fields.clone();
            for (fidx, (_, fty, _)) in cls_fields.iter().enumerate() {
                if fty.is_ref() {
                    continue;
                }
                let CxxType::Class(fcid) = *fty.unqualified() else {
                    continue;
                };
                let f_hir = self.compiler.classes[fcid.0 as usize].hir_ty;
                let hir_fidx = cls_field_indices[fidx];
                let field_of = |base: HirOpId| HirLValue::Field {
                    base,
                    struct_id: sid,
                    field_idx: hir_fidx,
                    is_arrow: true,
                };
                let f_dest = self.address_of_lvalue(&field_of(dest_ptr), f_hir);
                if self.compiler.class_copy_info(fcid).nontrivial {
                    let f_src = self.address_of_lvalue(&field_of(src_ptr), f_hir);
                    let f_val = self.class_val_at(f_src, fcid, src.is_lval);
                    self.copy_construct_class_at(f_dest, fcid, &f_val, scope, out)?;
                }
                if let Some(f_dtor) = self.compiler.classes[fcid.0 as usize].dtor_mangled_d1.clone()
                {
                    self.push_subobject_unwind_dtor(sub_eh_scope, f_dest, f_dtor, out);
                }
            }
            self.close_scope_raii(sub_eh_scope, out, false);
        }
        Ok(())
    }

    fn emit_raii_action_raw(
        &mut self,
        action: &RaiiAction,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) {
        match action {
            RaiiAction::LocalDtor { sym, dtor } => {
                self.emit_dtor_call(*sym, dtor, scope, out);
            }
            RaiiAction::UnwindOnlyPtrCall { ptr_sym, callee } => {
                let pty = self.symbols[ptr_sym.0 as usize].ty;
                self.ensure_cxxabi_extern(callee, HirTypeTable::VOID, vec![pty]);
                let pop = self.push_op(HirOpKind::Var(*ptr_sym), pty);
                let astart = self.call_args.len() as u32;
                self.call_args.push(pop);
                let cop = self.push_op(
                    HirOpKind::Call {
                        callee: callee.clone(),
                        args_start: astart,
                        args_len: 1,
                    },
                    HirTypeTable::VOID,
                );
                out.push(self.push_stmt(HirStmt::Expr(cop), scope));
            }
            RaiiAction::UnwindOnlyThisBase {
                cid,
                base_cid,
                dtor,
            } => {
                if let Some(tsym) = self.this_sym {
                    let this_pty = self.symbols[tsym.0 as usize].ty;
                    let this_ptr = self.push_op(HirOpKind::Var(tsym), this_pty);
                    let base_ptr = self.base_subobject_ptr(this_ptr, *cid, *base_cid);
                    let astart = self.call_args.len() as u32;
                    self.call_args.push(base_ptr);
                    let cop = self.push_op(
                        HirOpKind::Call {
                            callee: dtor.clone(),
                            args_start: astart,
                            args_len: 1,
                        },
                        HirTypeTable::VOID,
                    );
                    out.push(self.push_stmt(HirStmt::Expr(cop), scope));
                }
            }
            RaiiAction::UnwindOnlyThisField {
                struct_id,
                field_idx,
                sub_hir_ty,
                dtor,
            } => {
                if let Some(tsym) = self.this_sym {
                    let this_pty = self.symbols[tsym.0 as usize].ty;
                    let this_ptr = self.push_op(HirOpKind::Var(tsym), this_pty);
                    let f_addr = self.address_of_lvalue(
                        &HirLValue::Field {
                            base: this_ptr,
                            struct_id: *struct_id,
                            field_idx: *field_idx,
                            is_arrow: true,
                        },
                        *sub_hir_ty,
                    );
                    let astart = self.call_args.len() as u32;
                    self.call_args.push(f_addr);
                    let cop = self.push_op(
                        HirOpKind::Call {
                            callee: dtor.clone(),
                            args_start: astart,
                            args_len: 1,
                        },
                        HirTypeTable::VOID,
                    );
                    out.push(self.push_stmt(HirStmt::Expr(cop), scope));
                }
            }
            RaiiAction::EndCatch => {
                self.ensure_cxxabi_extern("__cxa_end_catch", HirTypeTable::VOID, Vec::new());
                let astart = self.call_args.len() as u32;
                let cop = self.push_op(
                    HirOpKind::Call {
                        callee: "__cxa_end_catch".to_string(),
                        args_start: astart,
                        args_len: 0,
                    },
                    HirTypeTable::VOID,
                );
                out.push(self.push_stmt(HirStmt::Expr(cop), scope));
            }
            RaiiAction::ArrayElemDtor {
                arr_sym,
                arr_hir,
                elem_hir,
                index,
                dtor,
            } => {
                let arr_op = self.push_op(HirOpKind::Var(*arr_sym), *arr_hir);
                let idx_op = self.push_op(HirOpKind::ConstInt(i64::from(*index)), HirTypeTable::I64);
                let elem_addr = self.address_of_lvalue(
                    &HirLValue::Index {
                        base: arr_op,
                        index: idx_op,
                    },
                    *elem_hir,
                );
                let ptr_ty = self.compiler.types.intern_ptr(*elem_hir);
                self.ensure_cxxabi_extern(dtor, HirTypeTable::VOID, vec![ptr_ty]);
                let astart = self.call_args.len() as u32;
                self.call_args.push(elem_addr);
                let cop = self.push_op(
                    HirOpKind::Call {
                        callee: dtor.clone(),
                        args_start: astart,
                        args_len: 1,
                    },
                    HirTypeTable::VOID,
                );
                out.push(self.push_stmt(HirStmt::Expr(cop), scope));
            }
        }
    }

    fn emit_raii_entry_cleanup(
        &mut self,
        entry: &RaiiEntry,
        scope: HirScopeId,
        for_unwind: bool,
        out: &mut Vec<HirStmtId>,
    ) {
        if !for_unwind && !entry.action.runs_on_normal_exit() {
            return;
        }
        if let Some(flag_sym) = entry.cond_flag {
            let f_op = self.push_op(HirOpKind::Var(flag_sym), HirTypeTable::I8);
            let z_op = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I8);
            let cond_op = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Ne,
                    lhs: f_op,
                    rhs: z_op,
                },
                HirTypeTable::I32,
            );
            let mut dtor_stmts = Vec::new();
            self.emit_raii_action_raw(&entry.action, scope, &mut dtor_stmts);
            let then_slice = self.pack_slice(&dtor_stmts);
            out.push(self.push_stmt(
                HirStmt::If {
                    cond: cond_op,
                    then_slice,
                    else_slice: (0, 0),
                },
                scope,
            ));
        } else {
            self.emit_raii_action_raw(&entry.action, scope, out);
        }
    }

    /// Emit normal-exit RAII cleanups for `scope` WITHOUT consuming `scope_raii[scope]` (used by
    /// non-local `return` / `break` / `continue` jumps inside a scope that is still being lowered).
    pub(super) fn emit_normal_raii_for_scope(
        &mut self,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) {
        let vars: Vec<RaiiEntry> = self.scope_raii[scope.0 as usize]
            .iter()
            .rev()
            .cloned()
            .collect();
        for entry in vars {
            self.emit_raii_entry_cleanup(&entry, scope, false, out);
        }
    }

    /// Close `scope`: wrap every suffix of `out` executed while each RAII entry in `scope` was
    /// active inside a `HirStmt::EhTry` cleanup landing pad (in reverse construction order), and
    /// optionally emit the normal-exit cleanup after each region when `emit_normal` is true and
    /// the protected statements do not unconditionally leave via `return` / `break` / `continue`.
    pub(super) fn close_scope_raii(
        &mut self,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
        emit_normal: bool,
    ) {
        let entries = std::mem::take(&mut self.scope_raii[scope.0 as usize]);
        if entries.is_empty() {
            return;
        }
        let host_unwind = matches!(self.func_exec_space, ExecSpace::Host | ExecSpace::HostDevice);
        for entry in entries.into_iter().rev() {
            let split_at = out
                .iter()
                .position(|id| id.0 >= entry.born_after_stmt)
                .unwrap_or(out.len());
            if !host_unwind || split_at >= out.len() {
                let tail_jumps = self.stmt_ends_with_unconditional_return(out);
                if emit_normal && !tail_jumps {
                    self.emit_raii_entry_cleanup(&entry, scope, false, out);
                }
                continue;
            }
            let protected: Vec<HirStmtId> = out.split_off(split_at);
            let tail_jumps = self.stmt_ends_with_unconditional_return(&protected);
            let (exc_sym, sel_sym) = self.ensure_eh_slots();
            let mut pad_stmts = Vec::new();
            self.emit_raii_entry_cleanup(&entry, scope, true, &mut pad_stmts);
            pad_stmts.push(self.push_stmt(HirStmt::EhResume { exc_sym }, scope));
            let body_slice = self.pack_slice(&protected);
            let pad_slice = self.pack_slice(&pad_stmts);
            out.push(self.push_stmt(
                HirStmt::EhTry {
                    body_slice,
                    pad_slice,
                    exc_sym,
                    sel_sym,
                    catches: Vec::new(),
                    is_cleanup: true,
                },
                scope,
            ));
            if emit_normal && !tail_jumps {
                self.emit_raii_entry_cleanup(&entry, scope, false, out);
            }
        }
    }

    pub(super) fn emit_scope_exit_raii(&mut self, scope: HirScopeId, out: &mut Vec<HirStmtId>) {
        self.close_scope_raii(scope, out, true);
    }

    pub(super) fn emit_all_enclosing_raii_on_return(
        &mut self,
        mut scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) {
        loop {
            self.emit_normal_raii_for_scope(scope, out);
            let p = self.ast_parents[scope.0 as usize];
            if p == NO_NODE {
                break;
            }
            scope = HirScopeId(p);
        }
    }

    pub(super) fn stmt_ends_with_unconditional_return(&self, ids: &[HirStmtId]) -> bool {
        let Some(&last) = ids.last() else {
            return false;
        };
        match &self.stmts[last.0 as usize] {
            HirStmt::Return(_) | HirStmt::Break | HirStmt::Continue | HirStmt::Goto(_) => true,
            HirStmt::EhTry {
                body_slice,
                catches,
                ..
            } if catches.is_empty() => {
                let s = body_slice.0 as usize;
                let e = s + body_slice.1 as usize;
                self.stmt_ends_with_unconditional_return(&self.block_items[s..e])
            }
            _ => false,
        }
    }

    /// `switch`: the condition (after integral promotion) is evaluated once into a temporary,
    /// its own temporaries are destroyed, and each `case` constant is converted to the promoted
    /// condition type before the HIR dispatch table is built.
    /// Constant-evaluate `e` at `scope`: besides constexpr locals, the TYPES of all locals and
    /// parameters are visible to unevaluated operands (`requires { t.size(); }`, `decltype(x)`).
    pub(super) fn eval_constexpr_in_scope(
        &mut self,
        e: &CxxExpr,
        scope: HirScopeId,
    ) -> Result<ConstVal, String> {
        let locals = self.collect_constexpr_locals(scope);
        let tys = self.collect_local_var_types(scope);
        let saved = self.compiler.fn_param_scope.replace((self.enclosing_class, tys));
        let r = self.compiler.eval_cxx_constexpr(
            e,
            &self.ns_path,
            self.enclosing_class,
            &self.subst_env,
            &locals,
        );
        self.compiler.fn_param_scope = saved;
        r
    }

    pub(super) fn lower_switch_stmt(
        &mut self,
        cond: &CxxExpr,
        body: &[CxxStmt],
        cases: &[(CxxExpr, u32)],
        default_idx: Option<u32>,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        let mut out = Vec::new();
        let cond_scope = self.push_scope(Some(scope));
        let cond_val = self.lower_expr(cond, cond_scope, &mut out)?;
        let cond_cxx = cond_val.cxx_ty.non_ref().unqualified().clone();
        let Some(ik) =
            cond_cxx.const_int_kind_for_target(&self.compiler.enums, self.compiler.is_aarch64)
        else {
            return Err("`switch` condition must have integral or enumeration type".to_string());
        };
        let (prom_ty, prom_kind) = match ik {
            ConstIntKind::U32 => (CxxType::Builtin(BuiltinType::UInt), ConstIntKind::U32),
            ConstIntKind::I64 => (CxxType::Builtin(BuiltinType::Long), ConstIntKind::I64),
            ConstIntKind::U64 => (CxxType::Builtin(BuiltinType::ULong), ConstIntKind::U64),
            _ => (CxxType::i32_ty(), ConstIntKind::I32),
        };
        let cond_op = self.coerce_cxx_scalar(&cond_val, &prom_ty);
        let cond_hir = self.ops[cond_op.0 as usize].ty;
        let cname = self.fresh_tmp_name("switch_cond");
        let csym = self.declare_raw_sym(cname, cond_hir, scope, false);
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: csym,
                init: Some(cond_op),
            },
            scope,
        ));
        self.emit_scope_exit_raii(cond_scope, &mut out);
        let disc = self.push_op(HirOpKind::Var(csym), cond_hir);

        let locals = self.collect_constexpr_locals(scope);
        let mut label_vals: Vec<(i64, u32)> = Vec::with_capacity(cases.len());
        for (ce, at) in cases {
            let v = self
                .compiler
                .eval_cxx_constexpr(ce, &self.ns_path, self.enclosing_class, &self.subst_env, &locals)
                .map_err(|e| format!("`case` label is not a constant expression: {e}"))?
                .cast_to_int(prom_kind)?
                .as_i64()?;
            if label_vals.iter().any(|&(prev, _)| prev == v) {
                return Err(format!("duplicate `case {v}:` label in `switch`"));
            }
            label_vals.push((v, *at));
        }

        let sw_scope = self.push_scope(Some(scope));
        self.loop_stack.push(LoopCtx {
            body_scope: sw_scope,
            is_switch: true,
        });
        let mut body_ids: Vec<HirStmtId> = Vec::new();
        // HIR statement offset at which AST statement `i` of the body starts.
        let mut starts: Vec<u32> = Vec::with_capacity(body.len() + 1);
        let mut res = Ok(());
        for st in body {
            starts.push(body_ids.len() as u32);
            match self.lower_stmt(st, sw_scope) {
                Ok(ids) => body_ids.extend(ids),
                Err(e) => {
                    res = Err(e);
                    break;
                }
            }
        }
        self.loop_stack.pop();
        res?;
        starts.push(body_ids.len() as u32);
        self.emit_scope_exit_raii(sw_scope, &mut body_ids);

        let hir_cases: Vec<(i64, u32)> = label_vals
            .iter()
            .map(|&(v, at)| (v, starts[at as usize]))
            .collect();
        let default_offset = default_idx.map(|at| starts[at as usize]);
        let body_slice = self.pack_slice(&body_ids);
        out.push(self.push_stmt(
            HirStmt::Switch {
                cond: disc,
                body_slice,
                cases: hir_cases,
                default_offset,
            },
            scope,
        ));
        Ok(out)
    }

    pub(super) fn lower_loop_jump(
        &mut self,
        is_break: bool,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        let what = if is_break { "break" } else { "continue" };
        let Some(ctx) = self
            .loop_stack
            .iter()
            .rev()
            .find(|c| is_break || !c.is_switch)
            .cloned()
        else {
            return Err(format!("`{what}` statement is not inside a loop or `switch`"));
        };
        let mut out = Vec::new();
        let mut s = scope;
        loop {
            self.emit_normal_raii_for_scope(s, &mut out);
            if s == ctx.body_scope {
                break;
            }
            let p = self.ast_parents[s.0 as usize];
            if p == NO_NODE {
                return Err(format!("`{what}` statement escapes its enclosing loop scope"));
            }
            s = HirScopeId(p);
        }
        let jump = if is_break {
            HirStmt::Break
        } else {
            HirStmt::Continue
        };
        out.push(self.push_stmt(jump, scope));
        Ok(out)
    }

    pub(super) fn struct_addr_op(&mut self, val: &LoweredVal) -> Result<HirOpId, String> {
        let op_ty = self.ops[val.op.0 as usize].ty;
        if matches!(self.compiler.types.get(op_ty), HirType::Ptr(_)) {
            return Ok(val.op);
        }
        match &self.ops[val.op.0 as usize].kind {
            HirOpKind::Var(sym) => {
                let sym = *sym;
                self.symbols[sym.0 as usize].address_taken = true;
                let pty = self.compiler.types.intern_ptr(op_ty);
                Ok(self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: val.op,
                    },
                    pty,
                ))
            }
            HirOpKind::Unary {
                op: HirUnaryOp::Deref,
                arg,
            } => Ok(*arg),
            _ => match val.lval.clone() {
                Some(lv) => Ok(self.address_of_lvalue(&lv, op_ty)),
                None => Err("expected addressable struct value".to_string()),
            },
        }
    }

    pub(super) fn zext_i32_to_u64(&mut self, op_i32: HirOpId) -> HirOpId {
        let s64 = self.coerce_hir_op(op_i32, HirTypeTable::I64);
        let u64_raw = self.coerce_hir_op(s64, HirTypeTable::U64);
        let mask = self.push_op(HirOpKind::ConstInt(0xFFFF_FFFF), HirTypeTable::U64);
        self.push_op(
            HirOpKind::Binary {
                op: HirBinOp::BitAnd,
                lhs: u64_raw,
                rhs: mask,
            },
            HirTypeTable::U64,
        )
    }

    pub(super) fn coerce_hir_op(&mut self, op: HirOpId, target_ty: TypeId) -> HirOpId {
        let cur = self.ops[op.0 as usize].ty;
        if cur == target_ty || target_ty == HirTypeTable::VOID {
            return op;
        }
        self.push_op(HirOpKind::Cast { arg: op, target_ty }, target_ty)
    }

    pub(super) fn preserve_null(&mut self, val: &LoweredVal, adjusted: HirOpId) -> HirOpId {
        // [conv.ptr] A null pointer remains null. This must be a lazy
        // branch, not a mask: even loading the vptr from null is invalid.
        let ty = self.ops[adjusted.0 as usize].ty;
        let cond = self.to_cond_op(val);
        let null = self.push_op(HirOpKind::ConstInt(0), ty);
        self.push_op(HirOpKind::Ternary {
            cond, then_op: adjusted, else_op: null,
        }, ty)
    }

    pub(super) fn coerce_cxx_scalar(
        &mut self,
        val: &LoweredVal,
        target_cxx: &CxxType,
    ) -> HirOpId {
        // Pointer-to-data-member (`T C::*`): `-1i64` represents `nullptr`, and contravariant
        // `T Base::*` -> `T Derived::*` adds `+delta` ONLY when `val != -1`!
        if target_cxx.is_member_data_ptr() {
            if matches!(val.cxx_ty.decay(), CxxType::Builtin(BuiltinType::Nullptr)) {
                return self.push_op(HirOpKind::ConstInt(-1), HirTypeTable::I64);
            }
            let raw64 = self.coerce_hir_op(val.op, HirTypeTable::I64);
            if let (
                CxxType::MemberPtr { class_ty: fc, .. },
                CxxType::MemberPtr { class_ty: tc, .. },
            ) = (val.cxx_ty.decay(), target_cxx.decay())
                && let (CxxType::Class(fcid), CxxType::Class(tcid)) =
                    (fc.unqualified(), tc.unqualified())
                && fcid != tcid
                && self.compiler.is_same_or_base_of(*fcid, *tcid)
            {
                let delta = self
                    .compiler
                    .cumulative_base_offset(*tcid, *fcid)
                    .unwrap_or(0);
                if delta > 0 {
                    let neg_one = self.push_op(HirOpKind::ConstInt(-1), HirTypeTable::I64);
                    let non_null32 = self.push_op(
                        HirOpKind::Binary {
                            op: HirBinOp::Ne,
                            lhs: raw64,
                            rhs: neg_one,
                        },
                        HirTypeTable::I32,
                    );
                    let non_null64 = self.coerce_hir_op(non_null32, HirTypeTable::I64);
                    let delta_op =
                        self.push_op(HirOpKind::ConstInt(i64::from(delta)), HirTypeTable::I64);
                    let scaled = self.push_op(
                        HirOpKind::Binary {
                            op: HirBinOp::Mul,
                            lhs: non_null64,
                            rhs: delta_op,
                        },
                        HirTypeTable::I64,
                    );
                    return self.push_op(
                        HirOpKind::Binary {
                            op: HirBinOp::Add,
                            lhs: raw64,
                            rhs: scaled,
                        },
                        HirTypeTable::I64,
                    );
                }
            }
            return raw64;
        }

        // Derived* -> Base* pointer adjustment (when `Base` sits at non-zero offset inside `Derived`):
        if let (CxxType::Ptr(from_inner), CxxType::Ptr(to_inner)) =
            (val.cxx_ty.decay(), target_cxx.decay())
            && let (CxxType::Class(fcid), CxxType::Class(tcid)) =
                (from_inner.unqualified(), to_inner.unqualified())
            && fcid != tcid
            && self.compiler.is_same_or_base_of(*tcid, *fcid)
        {
            let adjusted = self.base_subobject_ptr(val.op, *fcid, *tcid);
            if self.compiler.cumulative_base_offset(*fcid, *tcid) == Some(0) {
                return adjusted;
            }
            return self.preserve_null(val, adjusted);
        }

        let target_hir = target_cxx.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        if target_cxx.vector_info().is_some() || val.cxx_ty.vector_info().is_some() {
            return self.coerce_hir_op(val.op, target_hir);
        }
        if target_cxx.is_bool() {
            let b32 = self.to_cond_op(val);
            return self.coerce_hir_op(b32, HirTypeTable::I8);
        }

        if let Some(bits) = val.cxx_ty.is_unsigned_small() {
            let i32_raw = self.coerce_hir_op(val.op, HirTypeTable::I32);
            let mask_v = if bits == 1 {
                1i64
            } else if bits == 8 {
                0xFF
            } else {
                0xFFFF
            };
            let mask = self.push_op(HirOpKind::ConstInt(mask_v), HirTypeTable::I32);
            let clean32 = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::BitAnd,
                    lhs: i32_raw,
                    rhs: mask,
                },
                HirTypeTable::I32,
            );
            return self.coerce_hir_op(clean32, target_hir);
        }
        if val.cxx_ty.is_unsigned_32()
            && matches!(
                target_hir,
                HirTypeTable::I64 | HirTypeTable::U64 | HirTypeTable::F32 | HirTypeTable::F64
            )
        {
            let u64_op = self.zext_i32_to_u64(val.op);
            if matches!(target_hir, HirTypeTable::F32 | HirTypeTable::F64) {
                let s64 = self.coerce_hir_op(u64_op, HirTypeTable::I64);
                return self.coerce_hir_op(s64, target_hir);
            }
            return self.coerce_hir_op(u64_op, target_hir);
        }

        self.coerce_hir_op(val.op, target_hir)
    }

    // --- Statement Lowering ---

    fn jump_point(&self, mut scope: HirScopeId) -> JumpPoint {
        let mut point = Vec::new();
        let jumps = self.jumps.as_ref().unwrap();
        loop {
            let initialized = jumps
                .initializations
                .get(&scope)
                .copied()
                .unwrap_or_default();
            point.push((scope, initialized, self.scope_raii[scope.0 as usize].len()));
            let parent = self.ast_parents[scope.0 as usize];
            if parent == NO_NODE {
                return point;
            }
            scope = HirScopeId(parent);
        }
    }

    pub(super) fn resolve_gotos(&mut self, body: &mut (u32, u32)) -> Result<(), String> {
        let Some(jumps) = self.jumps.take() else {
            return Ok(());
        };
        let mut before = FxHashMap::default();
        for (name, id, from, cleanups) in jumps.gotos {
            let (label, to) = jumps
                .labels
                .get(&name)
                .ok_or_else(|| format!("undefined label `{name}`"))?;
            self.stmts[id.0 as usize] = HirStmt::Goto(*label);
            for &(s, initialized, depth) in to {
                let active = from.iter().find(|p| p.0 == s);
                if initialized > active.map_or(0, |p| p.1) || depth > active.map_or(0, |p| p.2) {
                    return Err(format!("goto `{name}` crosses initialization"));
                }
            }
            let mut cleanups = cleanups.into_iter();
            let mut ids = Vec::new();
            for (s, _, depth) in from {
                let keep = to.iter().find(|p| p.0 == s).map_or(0, |p| p.2);
                for entry in cleanups.by_ref().take(depth - keep) {
                    self.emit_raii_entry_cleanup(&entry, s, false, &mut ids);
                }
                cleanups.by_ref().take(keep).for_each(drop);
            }
            if !ids.is_empty() {
                before.insert(id, ids);
            }
        }
        if !before.is_empty() {
            self.insert_jump_cleanups(before, body);
        }
        Ok(())
    }

    /// Forward targets are resolved after block slices have been packed. Insert
    /// the exit cleanups immediately before the branch, inside its EH region.
    fn insert_jump_cleanups(
        &mut self,
        before: FxHashMap<HirStmtId, Vec<HirStmtId>>,
        body: &mut (u32, u32),
    ) {
        let mut offsets = Vec::with_capacity(self.block_items.len() + 1);
        for id in std::mem::take(&mut self.block_items) {
            offsets.push(self.block_items.len() as u32);
            if let Some(ids) = before.get(&id) {
                self.block_items.extend_from_slice(ids);
            }
            self.block_items.push(id);
        }
        offsets.push(self.block_items.len() as u32);
        let adjust = |slice: &mut (u32, u32)| {
            let start = offsets[slice.0 as usize];
            *slice = (start, offsets[(slice.0 + slice.1) as usize] - start);
        };
        adjust(body);
        for stmt in &mut self.stmts {
            match stmt {
                HirStmt::If {
                    then_slice: a,
                    else_slice: b,
                    ..
                }
                | HirStmt::EhTry {
                    body_slice: a,
                    pad_slice: b,
                    ..
                }
                | HirStmt::For {
                    body_slice: a,
                    step_slice: b,
                    ..
                } => {
                    adjust(a);
                    adjust(b);
                }
                HirStmt::While { body_slice, .. } | HirStmt::DoWhile { body_slice, .. } => {
                    adjust(body_slice)
                }
                HirStmt::Switch {
                    body_slice,
                    cases,
                    default_offset,
                    ..
                } => {
                    let start = body_slice.0;
                    for pos in cases
                        .iter_mut()
                        .map(|(_, i)| i)
                        .chain(default_offset.iter_mut())
                    {
                        *pos = offsets[(start + *pos) as usize] - offsets[start as usize];
                    }
                    adjust(body_slice);
                }
                _ => {}
            }
        }
    }

    pub(super) fn lower_block_in_scope(
        &mut self,
        stmts: &[CxxStmt],
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        let mut ids = Vec::new();
        let saved_nttps = self.subst_env.nttps.clone();
        let mut ended_with_ret = false;
        for st in stmts {
            let sub = self.lower_stmt(st, scope)?;
            ended_with_ret = self.stmt_ends_with_unconditional_return(&sub);
            ids.extend(sub);
            if ended_with_ret && self.jumps.is_none() {
                break;
            }
        }
        self.subst_env.nttps = saved_nttps;
        self.close_scope_raii(scope, &mut ids, !ended_with_ret);
        Ok(ids)
    }

    pub(super) fn lower_stmt(
        &mut self,
        stmt: &CxxStmt,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        match stmt {
            CxxStmt::Block(inner) => {
                let child = self.push_scope(Some(scope));
                self.lower_block_in_scope(inner, child)
            }
            CxxStmt::DeclGroup(inner) => {
                let mut out = Vec::new();
                for s in inner {
                    out.extend(self.lower_stmt(s, scope)?);
                }
                Ok(out)
            }
            CxxStmt::UsingAlias {
                name,
                target,
                align_specs,
                allow_underalign,
            } => {
                let (mut resolved, target_eff_a) =
                    self.resolve_local_or_global_type_with_align(target, scope)?;
                let hty = resolved.non_ref().to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let nat_a = self.compiler.types.align_of(hty).max(1);
                let mut eff_a = target_eff_a;
                let mut allow_under = *allow_underalign || eff_a < nat_a;
                if let Some(req_a) = self.eval_align_specs_in_scope(align_specs, scope)? {
                    eff_a = if *allow_underalign {
                        req_a
                    } else {
                        eff_a.max(req_a)
                    };
                    allow_under |= *allow_underalign;
                    resolved = self.compiler.apply_alias_alignment_to_type(
                        resolved,
                        eff_a,
                        *allow_underalign,
                    );
                }
                if eff_a != nat_a {
                    self.scope_alias_alignments[scope.0 as usize]
                        .insert(name.clone(), (eff_a, allow_under));
                } else {
                    self.scope_alias_alignments[scope.0 as usize].remove(name);
                }
                self.scope_aliases[scope.0 as usize].insert(name.clone(), resolved.clone());
                self.subst_env.types.insert(name.clone(), resolved);
                Ok(Vec::new())
            }
            CxxStmt::StaticAssert { cond, message } => {
                let val = self.eval_constexpr_in_scope(cond, scope)?;
                if !self.compiler.const_val_as_bool(val)? {
                    return Err(if message.is_empty() {
                        "static_assert failed".to_string()
                    } else {
                        format!("static_assert failed: {message}")
                    });
                }
                Ok(Vec::new())
            }
            CxxStmt::If {
                is_constexpr,
                cond,
                then_branch,
                else_branch,
            } => {
                if *is_constexpr {
                    let take_then = self.eval_constexpr_in_scope(cond, scope)?.as_bool()?;
                    if take_then {
                        let then_scope = self.push_scope(Some(scope));
                        return self.lower_Single_or_block_in_scope(then_branch, then_scope);
                    } else if let Some(eb) = else_branch {
                        let else_scope = self.push_scope(Some(scope));
                        return self.lower_Single_or_block_in_scope(eb, else_scope);
                    } else {
                        return Ok(Vec::new());
                    }
                }

                let mut pre = Vec::new();
                let cond_scope = self.push_scope(Some(scope));
                let cond_val = self.lower_expr(cond, cond_scope, &mut pre)?;
                let raw_cond_op = self.to_cond_op_in_scope(&cond_val, cond_scope, &mut pre)?;
                let cond_op = if !self.scope_raii[cond_scope.0 as usize].is_empty() {
                    let cname = self.fresh_tmp_name("if_cond");
                    let csym = self.declare_raw_sym(cname, HirTypeTable::I32, scope, false);
                    pre.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: csym,
                            init: Some(raw_cond_op),
                        },
                        scope,
                    ));
                    self.emit_scope_exit_raii(cond_scope, &mut pre);
                    self.push_op(HirOpKind::Var(csym), HirTypeTable::I32)
                } else {
                    raw_cond_op
                };

                let then_scope = self.push_scope(Some(scope));
                let then_ids = self.lower_Single_or_block_in_scope(then_branch, then_scope)?;
                let then_slice = self.pack_slice(&then_ids);

                let else_slice = if let Some(eb) = else_branch {
                    let else_scope = self.push_scope(Some(scope));
                    let else_ids = self.lower_Single_or_block_in_scope(eb, else_scope)?;
                    self.pack_slice(&else_ids)
                } else {
                    (0, 0)
                };

                pre.push(self.push_stmt(
                    HirStmt::If {
                        cond: cond_op,
                        then_slice,
                        else_slice,
                    },
                    scope,
                ));
                Ok(pre)
            }
            CxxStmt::While { cond, body } => {
                let mut cond_pre = Vec::new();
                let cond_scope = self.push_scope(Some(scope));
                let cond_val = self.lower_expr(cond, cond_scope, &mut cond_pre)?;
                let raw_cond_op = self.to_cond_op_in_scope(&cond_val, cond_scope, &mut cond_pre)?;
                let cond_has_stmts =
                    !cond_pre.is_empty() || !self.scope_raii[cond_scope.0 as usize].is_empty();

                let body_scope = self.push_scope(Some(scope));
                self.loop_stack.push(LoopCtx {
                    body_scope,
                    is_switch: false,
                });
                let body_res = self.lower_Single_or_block_in_scope(body, body_scope);
                self.loop_stack.pop();
                let mut body_ids = body_res?;

                let header_cond_op = if cond_has_stmts {
                    let cname = self.fresh_tmp_name("while_cond");
                    let csym = self.declare_raw_sym(cname, HirTypeTable::I32, cond_scope, false);
                    cond_pre.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: csym,
                            init: Some(raw_cond_op),
                        },
                        cond_scope,
                    ));
                    self.emit_scope_exit_raii(cond_scope, &mut cond_pre);
                    let cv = self.push_op(HirOpKind::Var(csym), HirTypeTable::I32);
                    let not_cv = self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::LogNot,
                            arg: cv,
                        },
                        HirTypeTable::I32,
                    );
                    let brk = self.push_stmt(HirStmt::Break, cond_scope);
                    let brk_slice = self.pack_slice(&[brk]);
                    cond_pre.push(self.push_stmt(
                        HirStmt::If {
                            cond: not_cv,
                            then_slice: brk_slice,
                            else_slice: (0, 0),
                        },
                        cond_scope,
                    ));
                    cond_pre.extend(body_ids);
                    body_ids = cond_pre;
                    self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I32)
                } else {
                    raw_cond_op
                };

                let body_slice = self.pack_slice(&body_ids);
                Ok(vec![self.push_stmt(
                    HirStmt::While {
                        cond: header_cond_op,
                        body_slice,
                    },
                    scope,
                )])
            }
            CxxStmt::Switch {
                cond,
                body,
                cases,
                default_idx,
            } => self.lower_switch_stmt(cond, body, cases, *default_idx, scope),
            CxxStmt::DoWhile { body, cond } => {
                let body_scope = self.push_scope(Some(scope));
                self.loop_stack.push(LoopCtx {
                    body_scope,
                    is_switch: false,
                });
                let body_res = self.lower_Single_or_block_in_scope(body, body_scope);
                self.loop_stack.pop();
                let mut body_ids = body_res?;

                let mut cond_pre = Vec::new();
                let cond_scope = self.push_scope(Some(scope));
                let cond_val = self.lower_expr(cond, cond_scope, &mut cond_pre)?;
                let raw_cond_op = self.to_cond_op_in_scope(&cond_val, cond_scope, &mut cond_pre)?;
                let cond_op =
                    if !cond_pre.is_empty() || !self.scope_raii[cond_scope.0 as usize].is_empty() {
                        let cname = self.fresh_tmp_name("do_cond");
                        let csym = self.declare_raw_sym(cname, HirTypeTable::I32, scope, false);
                        let mut out = vec![self.push_stmt(
                            HirStmt::VarDecl {
                                sym: csym,
                                init: None,
                            },
                            scope,
                        )];
                        cond_pre.push(self.push_stmt(
                            HirStmt::Assign {
                                target: HirLValue::Var(csym),
                                value: raw_cond_op,
                            },
                            cond_scope,
                        ));
                        self.emit_scope_exit_raii(cond_scope, &mut cond_pre);
                        body_ids.extend(cond_pre);
                        let body_slice = self.pack_slice(&body_ids);
                        let cv = self.push_op(HirOpKind::Var(csym), HirTypeTable::I32);
                        out.push(self.push_stmt(
                            HirStmt::DoWhile {
                                body_slice,
                                cond: cv,
                            },
                            scope,
                        ));
                        return Ok(out);
                    } else {
                        raw_cond_op
                    };

                let body_slice = self.pack_slice(&body_ids);
                Ok(vec![self.push_stmt(
                    HirStmt::DoWhile {
                        body_slice,
                        cond: cond_op,
                    },
                    scope,
                )])
            }
            CxxStmt::For {
                init,
                cond,
                step,
                body,
            } => {
                let for_scope = self.push_scope(Some(scope));
                let mut out = Vec::new();
                if let Some(init_st) = init {
                    out.extend(self.lower_stmt(init_st, for_scope)?);
                }

                let mut cond_pre = Vec::new();
                let cond_scope = self.push_scope(Some(for_scope));
                let raw_cond_op = if let Some(c_e) = cond {
                    let cv = self.lower_expr(c_e, cond_scope, &mut cond_pre)?;
                    self.to_cond_op_in_scope(&cv, cond_scope, &mut cond_pre)?
                } else {
                    self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I32)
                };
                let cond_has_stmts =
                    !cond_pre.is_empty() || !self.scope_raii[cond_scope.0 as usize].is_empty();

                let body_scope = self.push_scope(Some(for_scope));
                self.loop_stack.push(LoopCtx {
                    body_scope,
                    is_switch: false,
                });
                let body_res = self.lower_Single_or_block_in_scope(body, body_scope);
                self.loop_stack.pop();
                let mut body_ids = body_res?;

                let cond_op = if cond_has_stmts {
                    let cname = self.fresh_tmp_name("for_cond");
                    let csym = self.declare_raw_sym(cname, HirTypeTable::I32, cond_scope, false);
                    cond_pre.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: csym,
                            init: Some(raw_cond_op),
                        },
                        cond_scope,
                    ));
                    self.emit_scope_exit_raii(cond_scope, &mut cond_pre);
                    let cv = self.push_op(HirOpKind::Var(csym), HirTypeTable::I32);
                    let not_cv = self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::LogNot,
                            arg: cv,
                        },
                        HirTypeTable::I32,
                    );
                    let brk = self.push_stmt(HirStmt::Break, cond_scope);
                    let brk_slice = self.pack_slice(&[brk]);
                    cond_pre.push(self.push_stmt(
                        HirStmt::If {
                            cond: not_cv,
                            then_slice: brk_slice,
                            else_slice: (0, 0),
                        },
                        cond_scope,
                    ));
                    cond_pre.extend(body_ids);
                    body_ids = cond_pre;
                    self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I32)
                } else {
                    raw_cond_op
                };

                let mut step_ids = Vec::new();
                if let Some(step_e) = step {
                    let step_scope = self.push_scope(Some(for_scope));
                    let _ = self.lower_expr(step_e, step_scope, &mut step_ids)?;
                    self.emit_scope_exit_raii(step_scope, &mut step_ids);
                }
                let body_slice = self.pack_slice(&body_ids);
                let step_slice = self.pack_slice(&step_ids);
                out.push(self.push_stmt(
                    HirStmt::For {
                        cond: cond_op,
                        body_slice,
                        step_slice,
                    },
                    for_scope,
                ));
                self.emit_scope_exit_raii(for_scope, &mut out);
                Ok(out)
            }
            CxxStmt::Label(name) => {
                let point = self.jump_point(scope);
                let jumps = self.jumps.as_mut().unwrap();
                let id = jumps.labels.len() as u32;
                if jumps.labels.insert(name.clone(), (id, point)).is_some() {
                    return Err(format!("duplicate label `{name}`"));
                }
                Ok(vec![self.push_stmt(HirStmt::Label(id), scope)])
            }
            CxxStmt::Goto(name) => {
                let point = self.jump_point(scope);
                let cleanups = point
                    .iter()
                    .flat_map(|(s, _, _)| self.scope_raii[s.0 as usize].iter().rev().cloned())
                    .collect();
                let id = self.push_stmt(HirStmt::Goto(0), scope);
                self.jumps
                    .as_mut()
                    .unwrap()
                    .gotos
                    .push((name.clone(), id, point, cleanups));
                Ok(vec![id])
            }
            CxxStmt::Return(opt_expr) => self.lower_return_stmt(opt_expr.as_ref(), scope),
            CxxStmt::Break => self.lower_loop_jump(true, scope),
            CxxStmt::Continue => self.lower_loop_jump(false, scope),
            CxxStmt::VarDecl {
                is_constexpr,
                storage,
                ty,
                name,
                array_dims,
                align_specs,
                init,
            } => {
                let ids = self.lower_var_decl(
                    *is_constexpr,
                    *storage,
                    ty,
                    name,
                    array_dims,
                    align_specs,
                    init,
                    scope,
                )?;
                if let Some(jumps) = &mut self.jumps
                    && *storage == CxxVarStorage::Auto
                    && (!matches!(init, VarInit::None)
                        || self.scope_vars[scope.0 as usize]
                            .get(name)
                            .is_some_and(|v| {
                                !self
                                    .compiler
                                    .type_is_trivially_default_constructible(&v.cxx_ty)
                            }))
                {
                    *jumps.initializations.entry(scope).or_default() += 1;
                }
                Ok(ids)
            }
            CxxStmt::Expr(e) => {
                // ISO C++ `[class.temporary]`: every temporary materialized inside a full-expression
                // statement is destroyed at the `;` in strict reverse construction order!
                let mut out = Vec::new();
                let full_expr_scope = self.push_scope(Some(scope));
                let _ = self.lower_expr(e, full_expr_scope, &mut out)?;
                self.emit_scope_exit_raii(full_expr_scope, &mut out);
                Ok(out)
            }
            CxxStmt::TryCatch { try_body, catches } => {
                self.lower_try_catch_stmt(try_body, catches, scope)
            }
            CxxStmt::InlineAsm(asm_ast) => {
                let mut out = Vec::new();
                let full_expr_scope = self.push_scope(Some(scope));
                let mut outputs = Vec::with_capacity(asm_ast.outputs.len());
                for (constr, out_e) in &asm_ast.outputs {
                    let lv = self.lower_expr(out_e, full_expr_scope, &mut out)?;
                    let place = lv.lval.ok_or_else(|| {
                        "inline `asm` output operand must be a modifiable lvalue".to_string()
                    })?;
                    let oty = self.ops[lv.op.0 as usize].ty;
                    outputs.push((constr.clone(), place, oty));
                }
                let mut inputs = Vec::with_capacity(asm_ast.inputs.len());
                for (constr, in_e) in &asm_ast.inputs {
                    let iv = self.lower_expr(in_e, full_expr_scope, &mut out)?;
                    inputs.push((constr.clone(), iv.op));
                }
                let asm_idx = self.inline_asms.len() as u32;
                self.inline_asms.push(HirInlineAsm {
                    template: asm_ast.template.clone(),
                    is_volatile: asm_ast.is_volatile,
                    outputs,
                    inputs,
                    clobbers: asm_ast.clobbers.clone(),
                });
                out.push(self.push_stmt(HirStmt::InlineAsm(asm_idx), scope));
                self.emit_scope_exit_raii(full_expr_scope, &mut out);
                Ok(out)
            }
        }
    }

    #[allow(non_snake_case)]
    pub(super) fn lower_Single_or_block_in_scope(
        &mut self,
        stmt: &CxxStmt,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        match stmt {
            CxxStmt::Block(inner) => self.lower_block_in_scope(inner, scope),
            other => self.lower_block_in_scope(std::slice::from_ref(other), scope),
        }
    }

    pub(super) fn lower_return_stmt(
        &mut self,
        opt_expr: Option<&CxxExpr>,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        let mut out = Vec::new();
        let ret_expr_scope = self.push_scope(Some(scope));

        match self.ret_abi {
            RetAbi::Void => {
                if let Some(e) = opt_expr {
                    let _ = self.lower_expr(e, ret_expr_scope, &mut out)?;
                }
                self.close_scope_raii(ret_expr_scope, &mut out, true);
                self.emit_all_enclosing_raii_on_return(scope, &mut out);
                if self.is_destructor_fn {
                    self.emit_destructor_member_and_base_cleanup(scope, &mut out);
                }
                out.push(self.push_stmt(HirStmt::Return(None), scope));
            }
            RetAbi::Scalar(ret_hir_ty) => {
                let e = opt_expr.ok_or_else(|| "missing return value".to_string())?;
                let mut val = self.lower_expr(e, ret_expr_scope, &mut out)?;
                let ret_op = if self.ret_cxx_ty.is_ref() {
                    self.take_address_for_reference(
                        &val,
                        &self.ret_cxx_ty.clone(),
                        ret_expr_scope,
                        &mut out,
                    )?
                } else {
                    let rty = self.ret_cxx_ty.clone();
                    if let Some(conv) =
                        self.try_apply_user_conversion_op(&val, &rty, ret_expr_scope, &mut out)?
                    {
                        val = conv;
                    }
                    self.coerce_cxx_scalar(&val, &rty)
                };
                let has_raii = self.has_active_raii_to_root(ret_expr_scope);
                let final_op = if has_raii {
                    let tmp_name = self.fresh_tmp_name("ret");
                    let tmp_sym = self.declare_raw_sym(tmp_name, ret_hir_ty, scope, false);
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: tmp_sym,
                            init: Some(ret_op),
                        },
                        scope,
                    ));
                    self.push_op(HirOpKind::Var(tmp_sym), ret_hir_ty)
                } else {
                    ret_op
                };
                self.close_scope_raii(ret_expr_scope, &mut out, true);
                self.emit_all_enclosing_raii_on_return(scope, &mut out);
                out.push(self.push_stmt(HirStmt::Return(Some(final_op)), scope));
            }
            RetAbi::RegStruct { struct_ty } => {
                let e = opt_expr.ok_or_else(|| "missing struct return value".to_string())?;
                if self.ret_cxx_ty.is_member_fn_ptr() {
                    let val = self.lower_expr(e, ret_expr_scope, &mut out)?;
                    let rty = self.ret_cxx_ty.clone();
                    let pmf_v =
                        self.coerce_or_materialize_pmf(&val, &rty, ret_expr_scope, &mut out)?;
                    let tmp_nm = self.fresh_tmp_name("ret_pmf");
                    let tmp_sym = self.declare_raw_sym(
                        tmp_nm,
                        struct_ty,
                        scope,
                        false,
                    );
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: tmp_sym,
                            init: Some(pmf_v.op),
                        },
                        scope,
                    ));
                    self.close_scope_raii(ret_expr_scope, &mut out, true);
                    self.emit_all_enclosing_raii_on_return(scope, &mut out);
                    let ret_op = self.push_op(HirOpKind::Var(tmp_sym), struct_ty);
                    out.push(self.push_stmt(HirStmt::Return(Some(ret_op)), scope));
                    return Ok(out);
                }
                let tmp_name = self.fresh_tmp_name("ret_reg");
                let tmp_sym = self.declare_raw_sym(tmp_name, struct_ty, scope, false);
                self.symbols[tmp_sym.0 as usize].address_taken = true;
                out.push(self.push_stmt(
                    HirStmt::VarDecl {
                        sym: tmp_sym,
                        init: None,
                    },
                    scope,
                ));
                let CxxType::Class(ret_cid) = *self.ret_cxx_ty.unqualified() else {
                    unreachable!()
                };
                let dest_ptr = self.addr_of_sym(tmp_sym);
                self.init_class_at(dest_ptr, ret_cid, e, ret_expr_scope, &mut out)?;
                self.close_scope_raii(ret_expr_scope, &mut out, true);
                self.emit_all_enclosing_raii_on_return(scope, &mut out);
                let ret_op = self.push_op(HirOpKind::Var(tmp_sym), struct_ty);
                out.push(self.push_stmt(HirStmt::Return(Some(ret_op)), scope));
            }
            RetAbi::SretPtr { struct_ty } => {
                let e = opt_expr.ok_or_else(|| "missing struct return value".to_string())?;
                let sret = self.sret_sym.unwrap();
                let pty = self.compiler.types.intern_ptr(struct_ty);
                let sret_ptr = self.push_op(HirOpKind::Var(sret), pty);
                let CxxType::Class(ret_cid) = *self.ret_cxx_ty.unqualified() else {
                    unreachable!()
                };

                let local_hit = match e {
                    CxxExpr::Name(qn) => qn
                        .as_single_ident()
                        .and_then(|n| self.lookup_local(n, scope)),
                    _ => None,
                };

                if local_hit.as_ref().is_some_and(|lv| lv.is_nrvo_sret) {
                    // NRVO: `local` was ALREADY constructed directly into `*__sret`!
                    // Destroy any other active RAII locals without copying or destroying `*__sret`.
                } else if local_hit
                    .as_ref()
                    .is_some_and(|lv| !lv.is_ref_storage || lv.is_indirect_val_param)
                {
                    // `return local;` / `return byval_param;`: implicitly movable (`[class.copy.elision]/3`),
                    // move- or copy-constructed into `*__sret` BEFORE any local destructor runs!
                    let mut val = self.lower_expr(e, ret_expr_scope, &mut out)?;
                    val.is_lval = false;
                    self.convert_construct_class_at(
                        sret_ptr,
                        ret_cid,
                        &val,
                        ret_expr_scope,
                        &mut out,
                    )?;
                } else {
                    self.init_class_at(sret_ptr, ret_cid, e, ret_expr_scope, &mut out)?;
                }

                self.close_scope_raii(ret_expr_scope, &mut out, true);
                self.emit_all_enclosing_raii_on_return(scope, &mut out);
                let ret_ptr = self.push_op(HirOpKind::Var(sret), pty);
                out.push(self.push_stmt(HirStmt::Return(Some(ret_ptr)), scope));
            }
        }
        Ok(out)
    }

    /// Lower `try { ... } catch (...) { ... }` into `HirStmt::EhTry` with selector dispatch,
    /// `__cxa_begin_catch` / `__cxa_get_exception_ptr`, `__cxa_end_catch` RAII protection, and
    /// `HirStmt::EhResume` fallback for unmatched selectors.
    pub(super) fn lower_try_catch_stmt(
        &mut self,
        try_body: &[CxxStmt],
        catches: &[CxxCatchClause],
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        if !matches!(self.func_exec_space, ExecSpace::Host | ExecSpace::HostDevice) {
            let child = self.push_scope(Some(scope));
            return self.lower_block_in_scope(try_body, child);
        }

        let (exc_sym, sel_sym) = self.ensure_eh_slots();
        let try_scope = self.push_scope(Some(scope));
        if let Some(jumps) = &mut self.jumps {
            jumps.initializations.insert(try_scope, 1);
        }
        let try_ids = self.lower_block_in_scope(try_body, try_scope)?;
        let body_slice = self.pack_slice(&try_ids);

        let void_ptr = self.compiler.types.intern_ptr(HirTypeTable::I8);
        self.ensure_cxxabi_extern("__cxa_begin_catch", void_ptr, vec![void_ptr]);
        self.ensure_cxxabi_extern("__cxa_end_catch", HirTypeTable::VOID, Vec::new());

        struct PreparedClause<'c> {
            filter: u32,
            param: Option<(CxxType, CxxType, Option<String>)>, // (catch_ty, match_ty, opt_name)
            body: &'c [CxxStmt],
        }

        let mut hir_catches: Vec<(Option<String>, u32)> = Vec::new();
        let mut prepared: Vec<PreparedClause<'_>> = Vec::new();
        for clause in catches {
            match &clause.param {
                None => {
                    let filter = self.eh_filter_for(None);
                    if !hir_catches.iter().any(|(t, _)| t.is_none()) {
                        hir_catches.push((None, filter));
                        prepared.push(PreparedClause {
                            filter,
                            param: None,
                            body: &clause.body,
                        });
                    }
                    break;
                }
                Some((texpr, opt_name)) => {
                    let catch_ty = self.resolve_local_or_global_type(texpr, scope)?;
                    let match_ty = catch_ty.decay();
                    let tinfo = self.compiler.ensure_rtti_type_info(&match_ty);
                    let key = Some(tinfo);
                    if hir_catches.iter().any(|(t, _)| *t == key) {
                        continue;
                    }
                    let filter = self.eh_filter_for(key.clone());
                    hir_catches.push((key, filter));
                    prepared.push(PreparedClause {
                        filter,
                        param: Some((catch_ty, match_ty, opt_name.clone())),
                        body: &clause.body,
                    });
                }
            }
        }

        let mut branch_blocks: Vec<(u32, Vec<HirStmtId>)> = Vec::with_capacity(prepared.len());
        for pc in &prepared {
            let handler_outer = self.push_scope(Some(scope));
            let mut h_stmts: Vec<HirStmtId> = Vec::new();
            let exc_op = self.push_op(HirOpKind::Var(exc_sym), void_ptr);

            match &pc.param {
                None => {
                    let astart = self.call_args.len() as u32;
                    self.call_args.push(exc_op);
                    let bcall = self.push_op(
                        HirOpKind::Call {
                            callee: "__cxa_begin_catch".to_string(),
                            args_start: astart,
                            args_len: 1,
                        },
                        void_ptr,
                    );
                    h_stmts.push(self.push_stmt(HirStmt::Expr(bcall), handler_outer));
                    self.push_raii_action(handler_outer, RaiiAction::EndCatch);
                }
                Some((catch_ty, match_ty, opt_name))
                    if !catch_ty.is_ref() && matches!(match_ty, CxxType::Class(_)) =>
                {
                    let CxxType::Class(cid) = *match_ty else {
                        unreachable!()
                    };
                    self.ensure_cxxabi_extern(
                        "__cxa_get_exception_ptr",
                        void_ptr,
                        vec![void_ptr],
                    );
                    let astart0 = self.call_args.len() as u32;
                    self.call_args.push(exc_op);
                    let raw_ptr = self.push_op(
                        HirOpKind::Call {
                            callee: "__cxa_get_exception_ptr".to_string(),
                            args_start: astart0,
                            args_len: 1,
                        },
                        void_ptr,
                    );
                    let cls_hir = self.compiler.classes[cid.0 as usize].hir_ty;
                    let cls_ptr_ty = self.compiler.types.intern_ptr(cls_hir);
                    let typed_src_ptr = self.coerce_hir_op(raw_ptr, cls_ptr_ty);
                    let pname = opt_name
                        .clone()
                        .unwrap_or_else(|| self.fresh_tmp_name("catch_val"));
                    let psym = self.declare_raw_sym(pname.clone(), cls_hir, handler_outer, false);
                    self.symbols[psym.0 as usize].address_taken = true;
                    h_stmts.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: psym,
                            init: None,
                        },
                        handler_outer,
                    ));
                    let copy_scope = self.push_scope(Some(handler_outer));
                    let src_val = self.class_val_at(typed_src_ptr, cid, true);
                    let dest_ptr = self.addr_of_sym(psym);
                    self.copy_construct_class_at(
                        dest_ptr,
                        cid,
                        &src_val,
                        copy_scope,
                        &mut h_stmts,
                    )?;
                    self.close_scope_raii(copy_scope, &mut h_stmts, true);

                    let exc_op2 = self.push_op(HirOpKind::Var(exc_sym), void_ptr);
                    let astart1 = self.call_args.len() as u32;
                    self.call_args.push(exc_op2);
                    let bcall = self.push_op(
                        HirOpKind::Call {
                            callee: "__cxa_begin_catch".to_string(),
                            args_start: astart1,
                            args_len: 1,
                        },
                        void_ptr,
                    );
                    h_stmts.push(self.push_stmt(HirStmt::Expr(bcall), handler_outer));
                    // Register `EndCatch` before `psym`'s destructor so `~Class(&psym)` runs first!
                    self.push_raii_action(handler_outer, RaiiAction::EndCatch);
                    self.register_raii_if_needed(handler_outer, psym, catch_ty);
                    if let Some(user_name) = opt_name {
                        self.register_local_var(
                            handler_outer,
                            user_name.clone(),
                            LocalVar {
                                sym: psym,
                                cxx_ty: catch_ty.clone(),
                                is_ref_storage: false,
                                is_indirect_val_param: false,
                                is_nrvo_sret: false,
                                is_array_ptr: false,
                            },
                        );
                    }
                }
                Some((catch_ty, match_ty, opt_name)) => {
                    let astart = self.call_args.len() as u32;
                    self.call_args.push(exc_op);
                    let bcall = self.push_op(
                        HirOpKind::Call {
                            callee: "__cxa_begin_catch".to_string(),
                            args_start: astart,
                            args_len: 1,
                        },
                        void_ptr,
                    );
                    let adj_name = self.fresh_tmp_name("catch_adj");
                    let adj_sym =
                        self.declare_raw_sym(adj_name, void_ptr, handler_outer, false);
                    h_stmts.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: adj_sym,
                            init: Some(bcall),
                        },
                        handler_outer,
                    ));
                    self.push_raii_action(handler_outer, RaiiAction::EndCatch);

                    if let Some(user_name) = opt_name {
                        let is_ptr_exc = matches!(
                            match_ty,
                            CxxType::Ptr(_) | CxxType::Builtin(BuiltinType::Nullptr)
                        );
                        let adj_var = self.push_op(HirOpKind::Var(adj_sym), void_ptr);
                        if catch_ty.is_ref() {
                            let ref_hir = catch_ty.to_hir_type(
                                &mut self.compiler.types,
                                &self.compiler.classes,
                                &self.compiler.enums,
                            );
                            let ptr_init = if is_ptr_exc {
                                let val_hir = match_ty.to_hir_type(
                                    &mut self.compiler.types,
                                    &self.compiler.classes,
                                    &self.compiler.enums,
                                );
                                let spill_nm = self.fresh_tmp_name("catch_ptr_val");
                                let spill_sym = self.declare_raw_sym(
                                    spill_nm,
                                    val_hir,
                                    handler_outer,
                                    false,
                                );
                                self.symbols[spill_sym.0 as usize].address_taken = true;
                                let coerced_val = self.coerce_hir_op(adj_var, val_hir);
                                h_stmts.push(self.push_stmt(
                                    HirStmt::VarDecl {
                                        sym: spill_sym,
                                        init: Some(coerced_val),
                                    },
                                    handler_outer,
                                ));
                                let addr = self.addr_of_sym(spill_sym);
                                self.coerce_hir_op(addr, ref_hir)
                            } else {
                                self.coerce_hir_op(adj_var, ref_hir)
                            };
                            let psym = self.declare_raw_sym(
                                user_name.clone(),
                                ref_hir,
                                handler_outer,
                                false,
                            );
                            h_stmts.push(self.push_stmt(
                                HirStmt::VarDecl {
                                    sym: psym,
                                    init: Some(ptr_init),
                                },
                                handler_outer,
                            ));
                            self.register_local_var(
                                handler_outer,
                                user_name.clone(),
                                LocalVar {
                                    sym: psym,
                                    cxx_ty: catch_ty.clone(),
                                    is_ref_storage: true,
                                    is_indirect_val_param: false,
                                    is_nrvo_sret: false,
                                    is_array_ptr: false,
                                },
                            );
                        } else {
                            let param_hir = catch_ty.to_hir_type(
                                &mut self.compiler.types,
                                &self.compiler.classes,
                                &self.compiler.enums,
                            );
                            let val_init = if is_ptr_exc {
                                self.coerce_hir_op(adj_var, param_hir)
                            } else {
                                let p_ty = self.compiler.types.intern_ptr(param_hir);
                                let typed_p = self.coerce_hir_op(adj_var, p_ty);
                                self.push_op(
                                    HirOpKind::Unary {
                                        op: HirUnaryOp::Deref,
                                        arg: typed_p,
                                    },
                                    param_hir,
                                )
                            };
                            let psym = self.declare_raw_sym(
                                user_name.clone(),
                                param_hir,
                                handler_outer,
                                false,
                            );
                            h_stmts.push(self.push_stmt(
                                HirStmt::VarDecl {
                                    sym: psym,
                                    init: Some(val_init),
                                },
                                handler_outer,
                            ));
                            self.register_local_var(
                                handler_outer,
                                user_name.clone(),
                                LocalVar {
                                    sym: psym,
                                    cxx_ty: catch_ty.clone(),
                                    is_ref_storage: false,
                                    is_indirect_val_param: false,
                                    is_nrvo_sret: false,
                                    is_array_ptr: false,
                                },
                            );
                        }
                    }
                }
            }

            let body_scope = self.push_scope(Some(handler_outer));
            let body_ids = self.lower_block_in_scope(pc.body, body_scope)?;
            let ended_ret = self.stmt_ends_with_unconditional_return(&body_ids);
            h_stmts.extend(body_ids);
            self.close_scope_raii(handler_outer, &mut h_stmts, !ended_ret);
            branch_blocks.push((pc.filter, h_stmts));
        }

        // Build right-nested `if (sel == filter_i) { handler_i } else { ... else { EhResume } }`.
        let resume_id = self.push_stmt(HirStmt::EhResume { exc_sym }, scope);
        let mut cur_else = vec![resume_id];
        for (filter, h_stmts) in branch_blocks.into_iter().rev() {
            let sel_op = self.push_op(HirOpKind::Var(sel_sym), HirTypeTable::I64);
            let flt_op = self.push_op(HirOpKind::ConstInt(i64::from(filter)), HirTypeTable::I64);
            let cmp_op = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Eq,
                    lhs: sel_op,
                    rhs: flt_op,
                },
                HirTypeTable::I32,
            );
            let then_slice = self.pack_slice(&h_stmts);
            let else_slice = self.pack_slice(&cur_else);
            let if_id = self.push_stmt(
                HirStmt::If {
                    cond: cmp_op,
                    then_slice,
                    else_slice,
                },
                scope,
            );
            cur_else = vec![if_id];
        }
        let pad_slice = self.pack_slice(&cur_else);
        Ok(vec![self.push_stmt(
            HirStmt::EhTry {
                body_slice,
                pad_slice,
                exc_sym,
                sel_sym,
                catches: hir_catches,
                is_cleanup: false,
            },
            scope,
        )])
    }

    // [ABI 5.1.8] Local names are qualified by the enclosing function.
    fn block_static_symbol(&self, name: &str, scope: HirScopeId) -> (String, bool) {
        let instance = &self.compiler.func_instances[self.inst_id.0 as usize];
        let function = &instance.mangled_name;
        let encoding = function.strip_prefix("_Z").unwrap_or(function);
        let mut symbol = format!("_ZZ{encoding}E{}{name}", name.len());
        if self.compiler.globals.iter().any(|g| g.name == symbol) {
            symbol.push_str(&format!("_{}", scope.0));
        }
        (symbol, instance.linkage == gpucc_ir::mir::SymLinkage::Weak)
    }

    /// A local declaration does not imply automatic storage. In particular
    /// `Foo extern obj;` must bind the namespace object even when shadowing
    /// an automatic `obj` in an outer block. Reuse the global layout path.
    #[allow(clippy::too_many_arguments)]
    fn bind_block_global(
        &mut self,
        ty_expr: &CxxTypeExpr,
        name: &str,
        array_dims: &[Option<CxxExpr>],
        align_specs: &[CxxAlignSpec],
        init: &VarInit,
        scope: HirScopeId,
        is_extern: bool,
        is_thread_local: bool,
    ) -> Result<(), String> {
        let mut ty = ty_expr.clone();
        for dim in array_dims.iter().rev() {
            ty = CxxTypeExpr::Array(Box::new(ty), dim.clone().map(Box::new));
        }
        let ty = self.resolve_local_or_global_type(&ty, scope)?;
        let (symbol, inline) = if is_extern {
            (name.to_string(), false)
        } else {
            self.block_static_symbol(name, scope)
        };
        let init = match init {
            VarInit::None => None,
            _ if is_extern => {
                return Err(format!("block-scope extern `{name}` has an initializer"));
            }
            VarInit::Copy(e) => Some(e.clone()),
            VarInit::DirectBraces(args) | VarInit::DirectParens(args) => Some(CxxExpr::InitList(
                self.compiler.expand_call_args(args, &self.subst_env)?,
            )),
        };
        let var = CxxGlobalVarAst {
            ns_path: self.ns_path.clone(),
            name: symbol,
            ty: self.compiler.cxx_type_to_expr(&ty),
            linkage: if is_extern {
                crate::itanium_mangle::AbiLinkage::CxxItanium
            } else {
                crate::itanium_mangle::AbiLinkage::ExternC
            },
            is_static: !is_extern && !inline,
            is_extern,
            is_inline: inline,
            is_thread_local,
            is_constexpr: false,
            align_specs: align_specs.to_vec(),
            init,
        };
        let mut dyn_inits = Vec::new();
        let mut next_string = self.compiler.globals.len() as u32;
        super::register_cxx_global_var(
            self.compiler,
            &var,
            &self.subst_env,
            &mut next_string,
            &mut dyn_inits,
        )?;
        if !dyn_inits.is_empty() {
            return Err(format!(
                "dynamic block static initialization of `{name}` is not supported"
            ));
        }
        let fq = super::cursor::join_ns_name(&var.ns_path, &var.name);
        let idx = self.compiler.cxx_global_var_by_fq[&fq];
        self.block_globals
            .entry(scope)
            .or_default()
            .insert(name.to_string(), idx);
        if ty.is_const_qualified()
            && let Some(value) = self.compiler.const_env.get_const(&fq)
        {
            self.scope_consts[scope.0 as usize].insert(name.to_string(), value.clone());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_var_decl(
        &mut self,
        is_constexpr: bool,
        storage: CxxVarStorage,
        ty_expr: &CxxTypeExpr,
        name: &str,
        array_dims: &[Option<CxxExpr>],
        align_specs: &[CxxAlignSpec],
        init: &VarInit,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        let mut out = Vec::new();
        let explicit_var_align = self.eval_align_specs_in_scope(align_specs, scope)?;

        if let CxxVarStorage::NonAutomatic {
            is_extern,
            is_thread_local,
        } = storage
            && !is_constexpr
        {
            self.bind_block_global(
                ty_expr,
                name,
                array_dims,
                align_specs,
                init,
                scope,
                is_extern,
                is_thread_local,
            )?;
            return Ok(out);
        }

        // 0. Dynamic CUDA shared memory: `extern __shared__ T smem[];`
        if storage == CxxVarStorage::SharedExternDynamic {
            let (elem_ty, elem_eff_align) =
                self.resolve_local_or_global_type_with_align(ty_expr, scope)?;
            let elem_hir = elem_ty.to_hir_type(
                &mut self.compiler.types,
                &self.compiler.classes,
                &self.compiler.enums,
            );
            let align = self
                .compiler
                .types
                .align_of(elem_hir)
                .max(elem_eff_align)
                .max(explicit_var_align.unwrap_or(1))
                .max(16);
            let ptr_hir = self.compiler.types.intern_ptr(elem_hir);
            let sym = self.declare_sym_with_storage(
                name.to_string(),
                ptr_hir,
                scope,
                false,
                HirVarStorage::SharedExternDynamic { align },
            );
            out.push(self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope));
            self.register_local_var(
                scope,
                name.to_string(),
                LocalVar {
                    sym,
                    cxx_ty: CxxType::Ptr(Box::new(elem_ty)),
                    is_ref_storage: false,
                    is_indirect_val_param: false,
                    is_nrvo_sret: false,
                    is_array_ptr: true,
                },
            );
            return Ok(out);
        }

        // 1. Local fixed-size stack or `__shared__` array `T arr[N]` / `T mat[M][N]`!
        if !array_dims.is_empty() {
            let (elem_ty, elem_eff_align) =
                self.resolve_local_or_global_type_with_align(ty_expr, scope)?;
            if elem_ty.is_void() || elem_ty.is_ref() || matches!(elem_ty, CxxType::Function(_)) {
                return Err("cannot form array of void, reference, or function type".to_string());
            }
            let locals = self.collect_constexpr_locals(scope);
            let mut resolved_dims: Vec<u32> = Vec::with_capacity(array_dims.len());
            for (d_idx, opt_dim) in array_dims.iter().enumerate() {
                if let Some(dim_e) = opt_dim {
                    let n = self
                        .compiler
                        .eval_cxx_constexpr(
                            dim_e,
                            &self.ns_path,
                            self.enclosing_class,
                            &self.subst_env,
                            &locals,
                        )?
                        .as_i64()?;
                    if n <= 0 {
                        return Err(format!("invalid array dimension {n} on `{name}`"));
                    }
                    if n > i64::from(i32::MAX) {
                        return Err(format!("array dimension {n} on `{name}` is too large"));
                    }
                    resolved_dims.push(n as u32);
                } else if d_idx == 0
                    && let VarInit::Copy(CxxExpr::InitList(elems)) = init
                    && !elems.is_empty()
                {
                    resolved_dims.push(elems.len() as u32);
                } else {
                    return Err(format!("array `{name}` requires an explicit size bound"));
                }
            }

            let elem_hir = elem_ty.to_hir_type(
                &mut self.compiler.types,
                &self.compiler.classes,
                &self.compiler.enums,
            );
            let elem_sz = self.compiler.types.size_of(elem_hir).max(1);
            if elem_eff_align > 1 && elem_sz % elem_eff_align != 0 {
                return Err(format!(
                    "alignment of array elements ({elem_eff_align}) is greater than element size ({elem_sz})"
                ));
            }
            let mut total_bytes = u64::from(elem_sz);
            for &d in &resolved_dims {
                total_bytes = total_bytes.saturating_mul(u64::from(d));
            }
            if total_bytes > u64::from(i32::MAX as u32) {
                return Err(format!("size of array `{name}` is too large"));
            }
            let mut cur_hir = elem_hir;
            let mut cur_cxx = elem_ty.clone();
            for &d in resolved_dims.iter().rev() {
                cur_hir = self.compiler.types.intern_array(cur_hir, d);
                cur_cxx = CxxType::Array(Box::new(cur_cxx), d);
            }

            let nat_align = self.compiler.types.align_of(cur_hir).max(1);
            let eff_align = nat_align
                .max(elem_eff_align)
                .max(explicit_var_align.unwrap_or(1));
            let hir_storage = if storage == CxxVarStorage::SharedStatic {
                let byte_size = self.compiler.types.size_of(cur_hir).max(1);
                let align = eff_align.max(4);
                HirVarStorage::SharedStatic { byte_size, align }
            } else if eff_align > nat_align {
                HirVarStorage::AutoAligned { align: eff_align }
            } else {
                HirVarStorage::Auto
            };

            let sym = self.declare_sym_with_storage(
                name.to_string(),
                cur_hir,
                scope,
                false,
                hir_storage,
            );
            out.push(self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope));

            if storage == CxxVarStorage::Auto
                && resolved_dims.len() == 1
                && !elem_ty.is_ref()
                && let CxxType::Class(ecid) = *elem_ty.unqualified()
            {
                self.symbols[sym.0 as usize].address_taken = true;
                let total_len = resolved_dims[0] as usize;
                let (elems, is_brace_init): (Vec<CxxExpr>, bool) = match init {
                    VarInit::Copy(CxxExpr::InitList(raw_elems)) => {
                        (self.expand_init_list_elems(raw_elems)?, true)
                    }
                    VarInit::DirectBraces(args) => {
                        (self.compiler.expand_call_args(args, &self.subst_env)?, true)
                    }
                    VarInit::None => (Vec::new(), false),
                    _ => (Vec::new(), false),
                };
                for idx in 0..total_len {
                    let elem_scope = self.push_scope(Some(scope));
                    let base_op = self.push_op(HirOpKind::Var(sym), cur_hir);
                    let idx_op = self.push_op(HirOpKind::ConstInt(idx as i64), HirTypeTable::I64);
                    let elem_lv = HirLValue::Index {
                        base: base_op,
                        index: idx_op,
                    };
                    let e_addr = self.address_of_lvalue(&elem_lv, elem_hir);
                    if let Some(item_e) = elems.get(idx) {
                        self.init_class_at(e_addr, ecid, item_e, elem_scope, &mut out)?;
                    } else {
                        self.construct_class_at(
                            e_addr,
                            ecid,
                            &[],
                            is_brace_init,
                            elem_scope,
                            &mut out,
                        )?;
                    }
                    self.emit_scope_exit_raii(elem_scope, &mut out);
                    if let Some(dtor) =
                        self.compiler.classes[ecid.0 as usize].dtor_mangled_d1.clone()
                    {
                        self.push_raii_action(
                            scope,
                            RaiiAction::ArrayElemDtor {
                                arr_sym: sym,
                                arr_hir: cur_hir,
                                elem_hir,
                                index: idx as u32,
                                dtor,
                            },
                        );
                    }
                }
            } else if storage == CxxVarStorage::Auto
                && let VarInit::Copy(CxxExpr::InitList(raw_elems)) = init
            {
                let elems = self.expand_init_list_elems(raw_elems)?;
                let total_len = resolved_dims[0] as usize;
                if elems.len() < total_len {
                    let byte_size = self.compiler.types.size_of(cur_hir);
                    out.push(self.push_stmt(
                        HirStmt::ZeroBytes {
                            sym,
                            offset: 0,
                            len: byte_size,
                        },
                        scope,
                    ));
                }
                let init_scope = self.push_scope(Some(scope));
                for (idx, item_e) in elems.iter().take(total_len).enumerate() {
                    let coerced = self.lower_and_coerce_nonclass_init(
                        item_e,
                        &elem_ty,
                        init_scope,
                        &mut out,
                    )?;
                    let base_op = self.push_op(HirOpKind::Var(sym), cur_hir);
                    let idx_op = self.push_op(HirOpKind::ConstInt(idx as i64), HirTypeTable::I64);
                    out.push(self.push_stmt(
                        HirStmt::Assign {
                            target: HirLValue::Index {
                                base: base_op,
                                index: idx_op,
                            },
                            value: coerced,
                        },
                        scope,
                    ));
                }
                self.emit_scope_exit_raii(init_scope, &mut out);
            }

            self.register_local_var(
                scope,
                name.to_string(),
                LocalVar {
                    sym,
                    cxx_ty: cur_cxx,
                    is_ref_storage: false,
                    is_indirect_val_param: false,
                    is_nrvo_sret: false,
                    is_array_ptr: true,
                },
            );
            return Ok(out);
        }

        // 1b. Scalar/struct static CUDA `__shared__ T s_var;`
        if storage == CxxVarStorage::SharedStatic {
            let (var_ty, type_eff_align) =
                self.resolve_local_or_global_type_with_align(ty_expr, scope)?;
            let hir_ty = var_ty.to_hir_type(
                &mut self.compiler.types,
                &self.compiler.classes,
                &self.compiler.enums,
            );
            let byte_size = self.compiler.types.size_of(hir_ty).max(1);
            let align = self
                .compiler
                .types
                .align_of(hir_ty)
                .max(type_eff_align)
                .max(explicit_var_align.unwrap_or(1))
                .max(4);
            let sym = self.declare_sym_with_storage(
                name.to_string(),
                hir_ty,
                scope,
                false,
                HirVarStorage::SharedStatic { byte_size, align },
            );
            out.push(self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope));
            self.register_local_var(
                scope,
                name.to_string(),
                LocalVar {
                    sym,
                    cxx_ty: var_ty,
                    is_ref_storage: false,
                    is_indirect_val_param: false,
                    is_nrvo_sret: false,
                    is_array_ptr: false,
                },
            );
            return Ok(out);
        }

        // A const integral variable initialized by a constant expression
        // can be used in a template argument even without `constexpr`.
        if !is_constexpr && let CxxTypeExpr::Const(inner) = ty_expr
            && let VarInit::Copy(expr) = init
            && let Ok(CxxType::Builtin(bty)) = self.resolve_local_or_global_type(inner, scope)
            && let Some(ik) = CxxType::Builtin(bty).const_int_kind()
            && let Ok(value) = self.eval_constexpr_in_scope(expr, scope)
            && let Ok(value) = value.cast_to_int(ik)
        {
            self.subst_env.nttps.insert(name.to_string(), (bty, value.as_i128()?));
            self.scope_consts[scope.0 as usize].insert(name.to_string(), value);
        }

        // 2. Local `constexpr` constant evaluation!
        if is_constexpr {
            let init_expr = match init {
                VarInit::Copy(e) => e.clone(),
                VarInit::DirectParens(args) | VarInit::DirectBraces(args) => {
                    CxxExpr::InitList(self.compiler.expand_call_args(args, &self.subst_env)?)
                }
                VarInit::None => {
                    return Err(format!("constexpr variable `{name}` requires an initializer"));
                }
            };
            let locals = self.collect_constexpr_locals(scope);
            let resolved_ce_ty = if matches!(ty_expr, CxxTypeExpr::Auto | CxxTypeExpr::AutoConstrained(_))
                || matches!(ty_expr, CxxTypeExpr::Const(inner) if matches!(inner.as_ref(), CxxTypeExpr::Auto))
            {
                None
            } else {
                Some(self.resolve_local_or_global_type(ty_expr, scope)?)
            };
            let mut cval = self.compiler.eval_const_initializer(
                resolved_ce_ty.as_ref(),
                &init_expr,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
                &locals,
            )?;
            let var_ty = if let Some(rt) = resolved_ce_ty {
                rt
            } else {
                match &cval {
                    ConstVal::Bool(_) => CxxType::bool_ty(),
                    ConstVal::Float(_) => CxxType::Builtin(BuiltinType::Float),
                    ConstVal::Int { kind, .. } => match kind {
                        ConstIntKind::Bool => CxxType::bool_ty(),
                        ConstIntKind::I8 => CxxType::Builtin(BuiltinType::SChar),
                        ConstIntKind::U8 => CxxType::Builtin(BuiltinType::UChar),
                        ConstIntKind::I16 => CxxType::Builtin(BuiltinType::Short),
                        ConstIntKind::U16 => CxxType::Builtin(BuiltinType::UShort),
                        ConstIntKind::I32 => CxxType::Builtin(BuiltinType::Int),
                        ConstIntKind::U32 => CxxType::Builtin(BuiltinType::UInt),
                        ConstIntKind::I64 => CxxType::Builtin(BuiltinType::Long),
                        ConstIntKind::U64 => CxxType::Builtin(BuiltinType::ULong),
                    },
                    _ => CxxType::i32_ty(),
                }
            };
            if let Some(ik) =
                var_ty.const_int_kind_for_target(&self.compiler.enums, self.compiler.is_aarch64)
            {
                cval = cval.cast_to_int(ik)?;
            }
            self.scope_consts[scope.0 as usize].insert(name.to_string(), cval.clone());
            // Template argument resolution runs with a substitution
            // environment, outside the statement evaluator's locals map.
            if let CxxType::Builtin(bty) = *var_ty.unqualified()
                && var_ty.const_int_kind().is_some()
            {
                self.subst_env.nttps.insert(name.to_string(), (bty, cval.as_i128()?));
            }

            if let CxxVarStorage::NonAutomatic {
                is_extern: false,
                is_thread_local: false,
            } = storage
                && let CxxType::Class(cid) = *var_ty.unqualified()
                && self.compiler.is_static_aggregate(cid)
            {
                let (symbol, inline) = self.block_static_symbol(name, scope);
                let linkage = if inline {
                    gpucc_ir::mir::SymLinkage::Weak
                } else {
                    gpucc_ir::mir::SymLinkage::Local
                };
                let idx = self.compiler.register_const_aggregate(
                    symbol.clone(),
                    symbol,
                    var_ty,
                    &cval,
                    linkage,
                    explicit_var_align,
                )?;
                self.block_globals
                    .entry(scope)
                    .or_default()
                    .insert(name.to_string(), idx);
            } else if !matches!(cval, ConstVal::Struct { .. } | ConstVal::Void) {
                let hir_ty = var_ty.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let const_op = self.const_val_to_hir_op(&cval, hir_ty);
                let sym = self.declare_raw_sym(name.to_string(), hir_ty, scope, false);
                out.push(self.push_stmt(
                    HirStmt::VarDecl {
                        sym,
                        init: Some(const_op),
                    },
                    scope,
                ));
                self.register_local_var(
                    scope,
                    name.to_string(),
                    LocalVar {
                        sym,
                        cxx_ty: CxxType::Const(Box::new(var_ty.decay())),
                        is_ref_storage: false,
                        is_indirect_val_param: false,
                        is_nrvo_sret: false,
                        is_array_ptr: false,
                    },
                );
            }
            return Ok(out);
        }

        // 2b. `decltype(auto)` local variable deduction (`[dcl.type.auto.deduct]/4`)!
        if matches!(ty_expr, CxxTypeExpr::DecltypeAuto) {
            let VarInit::Copy(init_e) = init else {
                return Err(format!(
                    "`decltype(auto)` variable `{name}` requires `= expr` initializer"
                ));
            };
            let local_tys = self.collect_local_var_types(scope);
            let exact_ty = self.compiler.infer_decltype_unevaluated(
                init_e,
                false,
                &local_tys,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
            )?;
            let resolved_te = self.compiler.cxx_type_to_expr(&exact_ty);
            return self.lower_var_decl(
                is_constexpr,
                storage,
                &resolved_te,
                name,
                array_dims,
                align_specs,
                init,
                scope,
            );
        }

        // 3. `auto` / `Concept auto` local variable deduction (`auto x = e;`, `const auto x = e;`, `auto& r = e;`, `const auto& cr = e;`)
        let (has_auto, auto_lref, auto_rref, auto_const, auto_concept) =
            inspect_auto_qualifiers(ty_expr);
        if has_auto {
            let VarInit::Copy(init_e) = init else {
                return Err(format!("`auto` variable `{name}` requires `= expr` initializer"));
            };
            let init_expr_scope = self.push_scope(Some(scope));
            let prev_backing = if matches!(init_e, CxxExpr::InitList(_)) {
                self.var_decl_backing_scope.replace(scope)
            } else {
                self.var_decl_backing_scope.take()
            };
            let rhs_res = self.lower_expr(init_e, init_expr_scope, &mut out);
            self.var_decl_backing_scope = prev_backing;
            let rhs = rhs_res?;
            let mut deduced = rhs.cxx_ty.decay();
            if let Some(cqn) = auto_concept {
                let mut full_qn = cqn;
                let d_arg = CxxTemplateArgExpr::Type(self.compiler.cxx_type_to_expr(&deduced));
                let last = full_qn.segments.last_mut().unwrap();
                match &mut last.1 {
                    Some(existing) => existing.insert(0, d_arg),
                    None => last.1 = Some(vec![d_arg]),
                }
                if !self
                    .compiler
                    .try_eval_concept_id(
                        &full_qn,
                        &self.ns_path,
                        self.enclosing_class,
                        &self.subst_env,
                    )
                    .and_then(|r| r.ok())
                    .unwrap_or(false)
                {
                    return Err(format!(
                        "type constraint failed on `auto` variable `{name}`"
                    ));
                }
            }
            if auto_const {
                deduced = CxxType::Const(Box::new(deduced));
            }
            if auto_lref || auto_rref {
                let ref_ty = if auto_rref && !rhs.is_lval {
                    CxxType::RValueRef(Box::new(deduced))
                } else {
                    CxxType::LValueRef(Box::new(deduced))
                };
                let ptr_hir = ref_ty.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let ptr_op = self.take_address_for_reference(&rhs, &ref_ty, scope, &mut out)?;
                self.emit_scope_exit_raii(init_expr_scope, &mut out);
                let sym = self.declare_raw_sym(name.to_string(), ptr_hir, scope, false);
                out.push(self.push_stmt(
                    HirStmt::VarDecl {
                        sym,
                        init: Some(ptr_op),
                    },
                    scope,
                ));
                self.register_local_var(
                    scope,
                    name.to_string(),
                    LocalVar {
                        sym,
                        cxx_ty: ref_ty,
                        is_ref_storage: true,
                        is_indirect_val_param: false,
                        is_nrvo_sret: false,
                        is_array_ptr: false,
                    },
                );
                return Ok(out);
            }

            let hir_ty = deduced.to_hir_type(
                &mut self.compiler.types,
                &self.compiler.classes,
                &self.compiler.enums,
            );
            let nat_align = self.compiler.types.align_of(hir_ty).max(1);
            let eff_align = nat_align.max(explicit_var_align.unwrap_or(1));
            let auto_storage = if eff_align > nat_align {
                HirVarStorage::AutoAligned { align: eff_align }
            } else {
                HirVarStorage::Auto
            };
            if let CxxType::Class(dcid) = *deduced.unqualified() {
                let sym = if eff_align <= nat_align
                    && let Some(tmp_sym) = self.adopt_prvalue_temp(&rhs)
                {
                    self.hoist_raii_sym_to_scope(tmp_sym, scope);
                    self.emit_scope_exit_raii(init_expr_scope, &mut out);
                    tmp_sym
                } else {
                    let sym = self.declare_sym_with_storage(
                        name.to_string(),
                        hir_ty,
                        scope,
                        false,
                        auto_storage,
                    );
                    out.push(self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope));
                    let dest_ptr = self.addr_of_sym(sym);
                    self.convert_construct_class_at(dest_ptr, dcid, &rhs, init_expr_scope, &mut out)?;
                    self.emit_scope_exit_raii(init_expr_scope, &mut out);
                    self.register_raii_if_needed(scope, sym, &deduced);
                    sym
                };
                self.register_local_var(
                    scope,
                    name.to_string(),
                    LocalVar {
                        sym,
                        cxx_ty: deduced,
                        is_ref_storage: false,
                        is_indirect_val_param: false,
                        is_nrvo_sret: false,
                        is_array_ptr: false,
                    },
                );
                return Ok(out);
            }
            let sym = self.declare_sym_with_storage(
                name.to_string(),
                hir_ty,
                scope,
                false,
                auto_storage,
            );
            let coerced = self.coerce_cxx_scalar(&rhs, &deduced);
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym,
                    init: Some(coerced),
                },
                scope,
            ));
            self.emit_scope_exit_raii(init_expr_scope, &mut out);
            self.register_local_var(
                scope,
                name.to_string(),
                LocalVar {
                    sym,
                    cxx_ty: deduced,
                    is_ref_storage: false,
                    is_indirect_val_param: false,
                    is_nrvo_sret: false,
                    is_array_ptr: false,
                },
            );
            return Ok(out);
        }

        let (var_ty, type_eff_align) =
            self.resolve_local_or_global_type_with_align(ty_expr, scope)?;

        // 4. Reference variable declaration `T& r = lval;` / `const T& cr = expr;` / `T&& rr = expr;`
        //    with ISO C++ `[class.temporary]/6` lifetime extension to `scope`!
        if var_ty.is_ref() {
            let init_e = match init {
                VarInit::Copy(e) => e,
                VarInit::DirectParens(args) | VarInit::DirectBraces(args) => {
                    let Some(CxxCallArg::Single(e)) = args.first() else {
                        return Err(format!("reference `{name}` requires an initializer"));
                    };
                    e
                }
                VarInit::None => {
                    return Err(format!("reference `{name}` must be initialized"));
                }
            };
            let init_expr_scope = self.push_scope(Some(scope));
            let extends_il_backing = match var_ty.non_ref().unqualified() {
                CxxType::Class(rcid) => self.compiler.is_std_initializer_list_class(*rcid).is_some(),
                _ => false,
            };
            let prev_backing = if extends_il_backing {
                self.var_decl_backing_scope.replace(scope)
            } else {
                self.var_decl_backing_scope.take()
            };
            let rhs_res = self.lower_expr(init_e, init_expr_scope, &mut out);
            self.var_decl_backing_scope = prev_backing;
            let rhs = rhs_res?;
            let ptr_op = self.take_address_for_reference(&rhs, &var_ty, scope, &mut out)?;
            self.emit_scope_exit_raii(init_expr_scope, &mut out);
            let ptr_hir = var_ty.to_hir_type(
                &mut self.compiler.types,
                &self.compiler.classes,
                &self.compiler.enums,
            );
            let sym = self.declare_raw_sym(name.to_string(), ptr_hir, scope, false);
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym,
                    init: Some(ptr_op),
                },
                scope,
            ));
            self.register_local_var(
                scope,
                name.to_string(),
                LocalVar {
                    sym,
                    cxx_ty: var_ty,
                    is_ref_storage: true,
                    is_indirect_val_param: false,
                    is_nrvo_sret: false,
                    is_array_ptr: false,
                },
            );
            return Ok(out);
        }

        // 5. Class / Struct local variable (with NRVO, C++17 guaranteed copy elision, full-expr temp cleanup, and RAII!)
        if let CxxType::Class(cid) = *var_ty.unqualified() {
            let hir_ty = self.compiler.classes[cid.0 as usize].hir_ty;
            let nat_align = self.compiler.types.align_of(hir_ty).max(1);
            let eff_align = nat_align
                .max(type_eff_align)
                .max(explicit_var_align.unwrap_or(1));
            let is_nrvo = eff_align <= nat_align
                && !self.nrvo_active
                && self.body_root_scope == Some(scope)
                && self.nrvo_candidate.as_deref() == Some(name)
                && self.sret_sym.is_some()
                && CxxType::Class(cid) == self.ret_cxx_ty.decay();

            if is_nrvo {
                self.nrvo_active = true;
                let sret_sym = self.sret_sym.unwrap();
                let sret_pty = self.symbols[sret_sym.0 as usize].ty;
                let sret_ptr = self.push_op(HirOpKind::Var(sret_sym), sret_pty);
                let init_expr_scope = self.push_scope(Some(scope));
                match init {
                    VarInit::None => {
                        self.construct_class_at(
                            sret_ptr,
                            cid,
                            &[],
                            false,
                            init_expr_scope,
                            &mut out,
                        )?;
                    }
                    VarInit::DirectParens(args) => {
                        self.construct_class_at(
                            sret_ptr,
                            cid,
                            args,
                            false,
                            init_expr_scope,
                            &mut out,
                        )?;
                    }
                    VarInit::DirectBraces(args) => {
                        self.construct_class_at(
                            sret_ptr,
                            cid,
                            args,
                            true,
                            init_expr_scope,
                            &mut out,
                        )?;
                    }
                    VarInit::Copy(expr) => {
                        self.init_class_at(sret_ptr, cid, expr, init_expr_scope, &mut out)?;
                    }
                }
                self.emit_scope_exit_raii(init_expr_scope, &mut out);
                if let Some(dtor_sym) =
                    self.compiler.classes[cid.0 as usize].dtor_mangled_d1.clone()
                {
                    self.push_raii_action(
                        scope,
                        RaiiAction::UnwindOnlyPtrCall {
                            ptr_sym: sret_sym,
                            callee: dtor_sym,
                        },
                    );
                }
                // Bind `name` directly to `*__sret`; caller owns destruction of `*__sret` on normal return!
                self.register_local_var(
                    scope,
                    name.to_string(),
                    LocalVar {
                        sym: sret_sym,
                        cxx_ty: CxxType::LValueRef(Box::new(var_ty)),
                        is_ref_storage: true,
                        is_indirect_val_param: false,
                        is_nrvo_sret: true,
                        is_array_ptr: false,
                    },
                );
                return Ok(out);
            }

            let cls_storage = if eff_align > nat_align {
                HirVarStorage::AutoAligned { align: eff_align }
            } else {
                HirVarStorage::Auto
            };
            let sym =
                self.declare_sym_with_storage(name.to_string(), hir_ty, scope, false, cls_storage);
            self.symbols[sym.0 as usize].address_taken = true;
            let init_expr_scope = self.push_scope(Some(scope));

            let prev_backing = if self.compiler.is_std_initializer_list_class(cid).is_some() {
                self.var_decl_backing_scope.replace(scope)
            } else {
                self.var_decl_backing_scope.take()
            };
            let init_res = (|| -> Result<(), String> {
                match init {
                    VarInit::None => {
                        out.push(self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope));
                        self.construct_struct_in_place(
                            sym,
                            cid,
                            &[],
                            false,
                            init_expr_scope,
                            &mut out,
                        )?;
                    }
                    VarInit::DirectParens(args) => {
                        out.push(self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope));
                        self.construct_struct_in_place(
                            sym,
                            cid,
                            args,
                            false,
                            init_expr_scope,
                            &mut out,
                        )?;
                    }
                    VarInit::DirectBraces(args) => {
                        out.push(self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope));
                        self.construct_struct_in_place(
                            sym,
                            cid,
                            args,
                            true,
                            init_expr_scope,
                            &mut out,
                        )?;
                    }
                    VarInit::Copy(expr) => {
                        out.push(self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope));
                        let dest_ptr = self.addr_of_sym(sym);
                        self.init_class_at(dest_ptr, cid, expr, init_expr_scope, &mut out)?;
                    }
                }
                Ok(())
            })();
            self.var_decl_backing_scope = prev_backing;
            init_res?;

            self.emit_scope_exit_raii(init_expr_scope, &mut out);
            self.register_raii_if_needed(scope, sym, &var_ty);
            self.register_local_var(
                scope,
                name.to_string(),
                LocalVar {
                    sym,
                    cxx_ty: var_ty,
                    is_ref_storage: false,
                    is_indirect_val_param: false,
                    is_nrvo_sret: false,
                    is_array_ptr: false,
                },
            );
            return Ok(out);
        }

        // 5b. 128-bit SIMD Vector local variable (`float32x4_t`, `__m128`, `__m128i`, `__m128d`, etc.)
        if var_ty.vector_info().is_some() {
            let hir_ty = var_ty.to_hir_type(
                &mut self.compiler.types,
                &self.compiler.classes,
                &self.compiler.enums,
            );
            let nat_align = self.compiler.types.align_of(hir_ty).max(1);
            let eff_align = if type_eff_align < nat_align && explicit_var_align.is_none() {
                type_eff_align
            } else {
                nat_align
                    .max(type_eff_align)
                    .max(explicit_var_align.unwrap_or(1))
            };
            let vec_storage = if eff_align != nat_align {
                HirVarStorage::AutoAligned { align: eff_align }
            } else {
                HirVarStorage::Auto
            };
            let init_expr_scope = self.push_scope(Some(scope));
            let init_op = match init {
                VarInit::None => None,
                VarInit::Copy(CxxExpr::InitList(raw_elems)) => {
                    let elems = self.expand_init_list_elems(raw_elems)?;
                    Some(self.build_cxx_vector_init_op(
                        &var_ty,
                        &elems,
                        true,
                        init_expr_scope,
                        &mut out,
                    )?)
                }
                VarInit::DirectBraces(args) => {
                    let elems = self.compiler.expand_call_args(args, &self.subst_env)?;
                    Some(self.build_cxx_vector_init_op(
                        &var_ty,
                        &elems,
                        true,
                        init_expr_scope,
                        &mut out,
                    )?)
                }
                VarInit::DirectParens(args) => {
                    let elems = self.compiler.expand_call_args(args, &self.subst_env)?;
                    Some(self.build_cxx_vector_init_op(
                        &var_ty,
                        &elems,
                        false,
                        init_expr_scope,
                        &mut out,
                    )?)
                }
                VarInit::Copy(e) => {
                    let mut v = self.lower_expr(e, init_expr_scope, &mut out)?;
                    if let Some(conv) =
                        self.try_apply_user_conversion_op(&v, &var_ty, init_expr_scope, &mut out)?
                    {
                        v = conv;
                    }
                    Some(self.coerce_cxx_scalar(&v, &var_ty))
                }
            };
            let sym =
                self.declare_sym_with_storage(name.to_string(), hir_ty, scope, false, vec_storage);
            out.push(self.push_stmt(
                HirStmt::VarDecl { sym, init: init_op },
                scope,
            ));
            self.emit_scope_exit_raii(init_expr_scope, &mut out);
            self.register_local_var(
                scope,
                name.to_string(),
                LocalVar {
                    sym,
                    cxx_ty: var_ty,
                    is_ref_storage: false,
                    is_indirect_val_param: false,
                    is_nrvo_sret: false,
                    is_array_ptr: false,
                },
            );
            return Ok(out);
        }

        // 6. Scalar / Pointer / MemberPtr / Enum local variable
        let hir_ty = var_ty.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let nat_align = self.compiler.types.align_of(hir_ty).max(1);
        let eff_align = nat_align
            .max(type_eff_align)
            .max(explicit_var_align.unwrap_or(1));
        let scalar_storage = if eff_align > nat_align {
            HirVarStorage::AutoAligned { align: eff_align }
        } else {
            HirVarStorage::Auto
        };
        let init_expr_scope = self.push_scope(Some(scope));
        let expected_pmf_ft = match var_ty.unqualified() {
            CxxType::MemberPtr { member_ty, .. } => match member_ty.as_ref() {
                CxxType::Function(ft) => Some(ft.clone()),
                _ => None,
            },
            _ => None,
        };
        let lower_scalar_init_e =
            |this: &mut Self, e: &CxxExpr, out: &mut Vec<HirStmtId>| -> Result<HirOpId, String> {
                if let Some(ref exp_ft) = expected_pmf_ft
                    && let CxxExpr::Unary {
                        op: UnaryOp::AddrOf,
                        expr: inner,
                    } = e
                    && let CxxExpr::Name(qn) = inner.as_ref()
                    && let Some(mp_v) = this.try_lower_member_ptr_literal(
                        qn,
                        Some(exp_ft),
                        init_expr_scope,
                        out,
                    )?
                {
                    let pmf_v =
                        this.coerce_or_materialize_pmf(&mp_v, &var_ty, init_expr_scope, out)?;
                    return Ok(pmf_v.op);
                }
                let mut v = this.lower_expr(e, init_expr_scope, out)?;
                if var_ty.is_member_fn_ptr() {
                    let pmf_v =
                        this.coerce_or_materialize_pmf(&v, &var_ty, init_expr_scope, out)?;
                    return Ok(pmf_v.op);
                }
                if let Some(conv) =
                    this.try_apply_user_conversion_op(&v, &var_ty, init_expr_scope, out)?
                {
                    v = conv;
                }
                Ok(this.coerce_cxx_scalar(&v, &var_ty))
            };
        let init_op = match init {
            VarInit::None => None,
            VarInit::Copy(e) => Some(lower_scalar_init_e(self, e, &mut out)?),
            VarInit::DirectParens(args) | VarInit::DirectBraces(args) => {
                if let Some(CxxCallArg::Single(e)) = args.first() {
                    Some(lower_scalar_init_e(self, e, &mut out)?)
                } else if var_ty.is_member_data_ptr() {
                    Some(self.push_op(HirOpKind::ConstInt(-1), HirTypeTable::I64))
                } else if var_ty.is_member_fn_ptr() {
                    let z0 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64);
                    let z1 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64);
                    Some(
                        self.materialize_pmf_pair(z0, z1, var_ty.decay(), init_expr_scope, &mut out)
                            .op,
                    )
                } else {
                    Some(self.zero_op_for_hir(hir_ty))
                }
            }
        };
        let sym =
            self.declare_sym_with_storage(name.to_string(), hir_ty, scope, false, scalar_storage);
        out.push(self.push_stmt(
            HirStmt::VarDecl { sym, init: init_op },
            scope,
        ));
        self.emit_scope_exit_raii(init_expr_scope, &mut out);
        self.register_local_var(
            scope,
            name.to_string(),
            LocalVar {
                sym,
                cxx_ty: var_ty,
                is_ref_storage: false,
                is_indirect_val_param: false,
                is_nrvo_sret: false,
                is_array_ptr: false,
            },
        );
        Ok(out)
    }

}


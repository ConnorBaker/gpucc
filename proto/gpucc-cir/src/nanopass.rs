//! Unboxed Catamorphism & Nanopass Rewrite Combinators ([`CirFolder`], [`CirMapper`]) and
//! Canonical `CIR` Passes ([`ConstFoldPass`], [`DesugarCompoundOpPass`]).
//!
//! Follows **Sarkar, Waddell & Dybvig (*ICFP 2004*, "A Nanopass Infrastructure for Compiler
//! Education")** and **Vollmer et al. (*PLDI 2017*, "`Gibbon`: Compiling Tree Traversals to Operate
//! on Serialized Data")**:
//! - [`CirFolder`] and [`CirMapper`] traverse flat unboxed [`ExprId`] / [`StmtId`] pools with
//!   **zero-copy subtree & slice sharing**: when all mapped children keep their original IDs,
//!   neither a new [`CirExpr`]/[`CirStmt`](crate::dialect::CirStmt) nor a new side-slice is allocated!
//! - [`compact_arena`] performs Gibbon-style stream compaction into a dense, dead-node-free
//!   [`CirArena`].
//! - [`ConstFoldPass`] performs pure algebraic constant folding, `sizeof`/`alignof`/`offsetof`
//!   resolution, and unevaluated / pure-local GNU `StmtExpr` (`({ ... })`) evaluation with **zero
//!   side-effect leakage**.
//! - [`DesugarCompoundOpPass`] lowers all compound assignments (`a += b`, ...) and pre/post
//!   increments/decrements (`++a`, `a++`, `--a`, `a--`) — including **bitfield** and **SIMD
//!   vector-lane** lvalues — into canonical load-compute-store `CIR` evaluating lvalue addresses
//!   and indices **strictly once** via [`CirExprKind::LetTmp`]. The same pass lowers `_Complex`
//!   arithmetic and equality to scalar operations with one snapshot of each operand.
//! - [`DesugarBitfieldPass`] lowers reads and stores to ordinary memory and integer operations,
//!   including byte-precise packed fields. Run after [`DesugarCompoundOpPass`].
//! - [`DesugarTransparentUnionPass`] replaces GNU argument conversions with ordinary
//!   designated initializers.

use rustc_hash::FxHashMap;

use crate::bidir::{
    common_arithmetic_type, convert_arithmetic, object_pointer_type, promoted_expr_type,
};
use crate::dialect::{
    AssignOp, BinOp, BuiltinId, BytesId, CastKind, CatchClause, CatchSlice, CirArena, CirDecl,
    CirExpr, CirExprKind, CirStmtKind, CirVar, CleanupAction, CleanupSlice, DeclId, ExprId,
    ExprSlice, InitElem, InitElemSlice, Span, StmtId, StmtSlice, SwitchCase, SwitchCaseSlice,
    UnaryOp, ValueCat, VarId,
};
use crate::types::{CirType, CirTypeId, CirTypeTable, FloatFormat};

mod bitfield;
mod parallel;
mod transparent_union;

pub use bitfield::{DesugarBitfieldPass, OwnedDesugarBitfieldPass};
pub use parallel::{IsolatedRunner, ParallelPassError};
pub use transparent_union::{DesugarTransparentUnionPass, OwnedDesugarTransparentUnionPass};

/// Top-down / custom-order unboxed arena endomorphism trait.
///
/// Default implementations call [`walk_fold_expr`] and [`walk_fold_stmt`], automatically traversing
/// children and sharing unchanged subtrees and slices zero-copy.
pub trait CirFolder {
    fn fold_expr(&mut self, arena: &mut CirArena, id: ExprId) -> ExprId {
        walk_fold_expr(self, arena, id)
    }

    fn fold_stmt(&mut self, arena: &mut CirArena, id: StmtId) -> StmtId {
        walk_fold_stmt(self, arena, id)
    }

    fn fold_module(&mut self, arena: &mut CirArena) {
        let num_decls = arena.decls.len();
        for i in 0..num_decls {
            match arena.decls[i].clone() {
                CirDecl::Function {
                    body: Some(body_id),
                    ..
                } => {
                    let new_body = self.fold_stmt(arena, body_id);
                    if new_body != body_id
                        && let CirDecl::Function { body, .. } = &mut arena.decls[i]
                    {
                        *body = Some(new_body);
                    }
                }
                CirDecl::GlobalVar {
                    init: Some(init_id),
                    ..
                } => {
                    let new_init = self.fold_expr(arena, init_id);
                    if new_init != init_id
                        && let CirDecl::GlobalVar { init, .. } = &mut arena.decls[i]
                    {
                        *init = Some(new_init);
                    }
                }
                _ => {}
            }
        }
    }
}

/// Bottom-up post-order catamorphism trait for concise Nanopass rewrites: all child [`ExprId`]s
/// and [`StmtId`]s are automatically traversed and rebuilt (zero-copy when unchanged) *before*
/// [`CirMapper::map_expr`] or [`CirMapper::map_stmt`] is invoked.
pub trait CirMapper {
    fn map_expr(&mut self, _arena: &mut CirArena, id: ExprId) -> ExprId {
        id
    }

    fn map_stmt(&mut self, _arena: &mut CirArena, id: StmtId) -> StmtId {
        id
    }
}

struct MapperAsFolder<'a, M: CirMapper + ?Sized>(&'a mut M);

impl<M: CirMapper + ?Sized> CirFolder for MapperAsFolder<'_, M> {
    fn fold_expr(&mut self, arena: &mut CirArena, id: ExprId) -> ExprId {
        let rebuilt = walk_fold_expr(self, arena, id);
        self.0.map_expr(arena, rebuilt)
    }

    fn fold_stmt(&mut self, arena: &mut CirArena, id: StmtId) -> StmtId {
        let rebuilt = walk_fold_stmt(self, arena, id);
        self.0.map_stmt(arena, rebuilt)
    }
}

/// Run a [`CirMapper`] bottom-up over a single [`ExprId`].
pub fn run_mapper_expr<M: CirMapper>(mapper: &mut M, arena: &mut CirArena, id: ExprId) -> ExprId {
    MapperAsFolder(mapper).fold_expr(arena, id)
}

/// Run a [`CirMapper`] bottom-up over a single [`StmtId`].
pub fn run_mapper_stmt<M: CirMapper>(mapper: &mut M, arena: &mut CirArena, id: StmtId) -> StmtId {
    MapperAsFolder(mapper).fold_stmt(arena, id)
}

/// Run a [`CirMapper`] bottom-up across all declarations in `arena`.
pub fn run_mapper_module<M: CirMapper>(mapper: &mut M, arena: &mut CirArena) {
    MapperAsFolder(mapper).fold_module(arena);
}

fn fold_expr_slice<F: CirFolder + ?Sized>(
    folder: &mut F,
    arena: &mut CirArena,
    slice: ExprSlice,
) -> ExprSlice {
    for i in 0..slice.len {
        let orig = arena.expr_lists[(slice.start + i) as usize];
        let mapped = folder.fold_expr(arena, orig);
        if mapped != orig {
            let mut rebuilt = Vec::with_capacity(slice.len as usize);
            let s = slice.start as usize;
            rebuilt.extend_from_slice(&arena.expr_lists[s..s + i as usize]);
            rebuilt.push(mapped);
            for j in (i + 1)..slice.len {
                let next_orig = arena.expr_lists[(slice.start + j) as usize];
                rebuilt.push(folder.fold_expr(arena, next_orig));
            }
            return arena.push_expr_slice(&rebuilt);
        }
    }
    slice
}

fn fold_stmt_slice<F: CirFolder + ?Sized>(
    folder: &mut F,
    arena: &mut CirArena,
    slice: StmtSlice,
) -> StmtSlice {
    for i in 0..slice.len {
        let orig = arena.stmt_lists[(slice.start + i) as usize];
        let mapped = folder.fold_stmt(arena, orig);
        if mapped != orig {
            let mut rebuilt = Vec::with_capacity(slice.len as usize);
            let s = slice.start as usize;
            rebuilt.extend_from_slice(&arena.stmt_lists[s..s + i as usize]);
            rebuilt.push(mapped);
            for j in (i + 1)..slice.len {
                let next_orig = arena.stmt_lists[(slice.start + j) as usize];
                rebuilt.push(folder.fold_stmt(arena, next_orig));
            }
            return arena.push_stmt_slice(&rebuilt);
        }
    }
    slice
}

fn fold_init_elem_slice<F: CirFolder + ?Sized>(
    folder: &mut F,
    arena: &mut CirArena,
    slice: InitElemSlice,
) -> InitElemSlice {
    for i in 0..slice.len {
        let orig = arena.init_elems[(slice.start + i) as usize];
        let mapped_val = folder.fold_expr(arena, orig.value);
        if mapped_val != orig.value {
            let mut rebuilt = Vec::with_capacity(slice.len as usize);
            let s = slice.start as usize;
            rebuilt.extend_from_slice(&arena.init_elems[s..s + i as usize]);
            rebuilt.push(InitElem {
                designator: orig.designator,
                value: mapped_val,
            });
            for j in (i + 1)..slice.len {
                let next_orig = arena.init_elems[(slice.start + j) as usize];
                rebuilt.push(InitElem {
                    designator: next_orig.designator,
                    value: folder.fold_expr(arena, next_orig.value),
                });
            }
            return arena.push_init_elems(&rebuilt);
        }
    }
    slice
}

fn fold_cleanup_slice<F: CirFolder + ?Sized>(
    folder: &mut F,
    arena: &mut CirArena,
    slice: CleanupSlice,
) -> CleanupSlice {
    for i in 0..slice.len {
        let orig = arena.cleanups[(slice.start + i) as usize];
        let mapped = match orig {
            CleanupAction::UnwindLandingPad { handler } => CleanupAction::UnwindLandingPad {
                handler: folder.fold_stmt(arena, handler),
            },
            other => other,
        };
        if mapped != orig {
            let mut rebuilt = Vec::with_capacity(slice.len as usize);
            let s = slice.start as usize;
            rebuilt.extend_from_slice(&arena.cleanups[s..s + i as usize]);
            rebuilt.push(mapped);
            for j in (i + 1)..slice.len {
                let next_orig = arena.cleanups[(slice.start + j) as usize];
                let next_mapped = match next_orig {
                    CleanupAction::UnwindLandingPad { handler } => {
                        CleanupAction::UnwindLandingPad {
                            handler: folder.fold_stmt(arena, handler),
                        }
                    }
                    other => other,
                };
                rebuilt.push(next_mapped);
            }
            return arena.push_cleanup_slice(&rebuilt);
        }
    }
    slice
}

fn fold_switch_case_slice<F: CirFolder + ?Sized>(
    folder: &mut F,
    arena: &mut CirArena,
    slice: SwitchCaseSlice,
) -> SwitchCaseSlice {
    for i in 0..slice.len {
        let orig = arena.switch_cases[(slice.start + i) as usize];
        let mapped_body = fold_stmt_slice(folder, arena, orig.body);
        if mapped_body != orig.body {
            let mut rebuilt = Vec::with_capacity(slice.len as usize);
            let s = slice.start as usize;
            rebuilt.extend_from_slice(&arena.switch_cases[s..s + i as usize]);
            rebuilt.push(SwitchCase {
                value: orig.value,
                body: mapped_body,
            });
            for j in (i + 1)..slice.len {
                let next_orig = arena.switch_cases[(slice.start + j) as usize];
                rebuilt.push(SwitchCase {
                    value: next_orig.value,
                    body: fold_stmt_slice(folder, arena, next_orig.body),
                });
            }
            return arena.push_switch_cases(&rebuilt);
        }
    }
    slice
}

fn fold_catch_slice<F: CirFolder + ?Sized>(
    folder: &mut F,
    arena: &mut CirArena,
    slice: CatchSlice,
) -> CatchSlice {
    for i in 0..slice.len {
        let orig = arena.catch_clauses[(slice.start + i) as usize];
        let mapped_body = folder.fold_stmt(arena, orig.body);
        if mapped_body != orig.body {
            let mut rebuilt = Vec::with_capacity(slice.len as usize);
            let s = slice.start as usize;
            rebuilt.extend_from_slice(&arena.catch_clauses[s..s + i as usize]);
            rebuilt.push(CatchClause {
                catch_ty: orig.catch_ty,
                catch_var: orig.catch_var,
                body: mapped_body,
            });
            for j in (i + 1)..slice.len {
                let next_orig = arena.catch_clauses[(slice.start + j) as usize];
                rebuilt.push(CatchClause {
                    catch_ty: next_orig.catch_ty,
                    catch_var: next_orig.catch_var,
                    body: folder.fold_stmt(arena, next_orig.body),
                });
            }
            return arena.push_catch_clauses(&rebuilt);
        }
    }
    slice
}

/// Default structural child traversal for [`CirFolder::fold_expr`] with zero-copy sharing when
/// child IDs are unchanged. Unevaluated `SizeOfExpr` / `AlignOfExpr` operands are deliberately
/// preserved untouched so runtime passes never mutate unevaluated expressions.
pub fn walk_fold_expr<F: CirFolder + ?Sized>(
    folder: &mut F,
    arena: &mut CirArena,
    id: ExprId,
) -> ExprId {
    let expr = arena.expr(id);
    let new_kind = match expr.kind {
        CirExprKind::IntLit(_)
        | CirExprKind::FloatLit(_)
        | CirExprKind::BoolLit(_)
        | CirExprKind::NullPtrLit
        | CirExprKind::StringLit(_)
        | CirExprKind::VarRef(_)
        | CirExprKind::GlobalRef(_)
        | CirExprKind::SizeOfType(_)
        | CirExprKind::SizeOfExpr(_)
        | CirExprKind::AlignOfType(_)
        | CirExprKind::AlignOfExpr(_)
        | CirExprKind::OffsetOf { .. } => return id,

        CirExprKind::Cast {
            kind,
            src,
            target_ty,
        } => CirExprKind::Cast {
            kind,
            src: folder.fold_expr(arena, src),
            target_ty,
        },
        CirExprKind::ComplexMake { real, imag } => CirExprKind::ComplexMake {
            real: folder.fold_expr(arena, real),
            imag: folder.fold_expr(arena, imag),
        },
        CirExprKind::Binary { op, lhs, rhs } => CirExprKind::Binary {
            op,
            lhs: folder.fold_expr(arena, lhs),
            rhs: folder.fold_expr(arena, rhs),
        },
        CirExprKind::PtrDiff { lhs, rhs, stride } => CirExprKind::PtrDiff {
            lhs: folder.fold_expr(arena, lhs),
            rhs: folder.fold_expr(arena, rhs),
            stride,
        },
        CirExprKind::Unary { op, operand } => CirExprKind::Unary {
            op,
            operand: folder.fold_expr(arena, operand),
        },
        CirExprKind::Assign { op, lhs, rhs } => CirExprKind::Assign {
            op,
            lhs: folder.fold_expr(arena, lhs),
            rhs: folder.fold_expr(arena, rhs),
        },
        CirExprKind::Call { callee, args } => CirExprKind::Call {
            callee: folder.fold_expr(arena, callee),
            args: fold_expr_slice(folder, arena, args),
        },
        CirExprKind::MemberAccess {
            base,
            record,
            field_idx,
            is_arrow,
        } => CirExprKind::MemberAccess {
            base: folder.fold_expr(arena, base),
            record,
            field_idx,
            is_arrow,
        },
        CirExprKind::BitfieldAccess {
            base,
            record,
            bitfield_idx,
            is_arrow,
        } => CirExprKind::BitfieldAccess {
            base: folder.fold_expr(arena, base),
            record,
            bitfield_idx,
            is_arrow,
        },
        CirExprKind::Subscript { base, index } => CirExprKind::Subscript {
            base: folder.fold_expr(arena, base),
            index: folder.fold_expr(arena, index),
        },
        CirExprKind::VectorSubscript {
            vec_expr,
            lane_index,
        } => CirExprKind::VectorSubscript {
            vec_expr: folder.fold_expr(arena, vec_expr),
            lane_index: folder.fold_expr(arena, lane_index),
        },
        CirExprKind::VectorInsertLane {
            vec_expr,
            lane_index,
            value,
        } => CirExprKind::VectorInsertLane {
            vec_expr: folder.fold_expr(arena, vec_expr),
            lane_index: folder.fold_expr(arena, lane_index),
            value: folder.fold_expr(arena, value),
        },
        CirExprKind::VectorShuffle { lhs, rhs, mask } => CirExprKind::VectorShuffle {
            lhs: folder.fold_expr(arena, lhs),
            rhs: folder.fold_expr(arena, rhs),
            mask,
        },
        CirExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => CirExprKind::Select {
            cond: folder.fold_expr(arena, cond),
            then_expr: folder.fold_expr(arena, then_expr),
            else_expr: folder.fold_expr(arena, else_expr),
        },
        CirExprKind::InitList { elems } => CirExprKind::InitList {
            elems: fold_init_elem_slice(folder, arena, elems),
        },
        CirExprKind::CompoundLiteral { ty, init } => CirExprKind::CompoundLiteral {
            ty,
            init: folder.fold_expr(arena, init),
        },
        CirExprKind::StmtExpr { body, result } => CirExprKind::StmtExpr {
            body: folder.fold_stmt(arena, body),
            result: result.map(|r| folder.fold_expr(arena, r)),
        },
        CirExprKind::LetTmp {
            tmp_var,
            init,
            body,
        } => CirExprKind::LetTmp {
            tmp_var,
            init: folder.fold_expr(arena, init),
            body: folder.fold_expr(arena, body),
        },
        CirExprKind::VaArg { list, arg_ty } => CirExprKind::VaArg {
            list: folder.fold_expr(arena, list),
            arg_ty,
        },
        CirExprKind::Builtin(bid, args) => {
            CirExprKind::Builtin(bid, fold_expr_slice(folder, arena, args))
        }
    };

    if new_kind == expr.kind {
        id
    } else {
        arena.push_expr(CirExpr {
            kind: new_kind,
            ..expr
        })
    }
}

/// Default structural child traversal for [`CirFolder::fold_stmt`] with zero-copy sharing when
/// child IDs are unchanged.
pub fn walk_fold_stmt<F: CirFolder + ?Sized>(
    folder: &mut F,
    arena: &mut CirArena,
    id: StmtId,
) -> StmtId {
    let stmt = arena.stmt(id);
    let new_kind = match stmt.kind {
        CirStmtKind::Break | CirStmtKind::Continue => return id,
        CirStmtKind::Scope { body, cleanups } => CirStmtKind::Scope {
            body: fold_stmt_slice(folder, arena, body),
            cleanups: fold_cleanup_slice(folder, arena, cleanups),
        },
        CirStmtKind::VarDecl { var, init } => CirStmtKind::VarDecl {
            var,
            init: init.map(|e| folder.fold_expr(arena, e)),
        },
        CirStmtKind::Expr(e) => CirStmtKind::Expr(folder.fold_expr(arena, e)),
        CirStmtKind::If {
            cond,
            then_branch,
            else_branch,
        } => CirStmtKind::If {
            cond: folder.fold_expr(arena, cond),
            then_branch: folder.fold_stmt(arena, then_branch),
            else_branch: else_branch.map(|s| folder.fold_stmt(arena, s)),
        },
        CirStmtKind::While {
            cond,
            body,
            is_do_while,
        } => CirStmtKind::While {
            cond: folder.fold_expr(arena, cond),
            body: folder.fold_stmt(arena, body),
            is_do_while,
        },
        CirStmtKind::For {
            init,
            cond,
            step,
            body,
        } => CirStmtKind::For {
            init: init.map(|s| folder.fold_stmt(arena, s)),
            cond: cond.map(|e| folder.fold_expr(arena, e)),
            step: step.map(|e| folder.fold_expr(arena, e)),
            body: folder.fold_stmt(arena, body),
        },
        CirStmtKind::Switch { cond, cases } => CirStmtKind::Switch {
            cond: folder.fold_expr(arena, cond),
            cases: fold_switch_case_slice(folder, arena, cases),
        },
        CirStmtKind::Return(opt_e) => {
            CirStmtKind::Return(opt_e.map(|e| folder.fold_expr(arena, e)))
        }
        CirStmtKind::TryCatch { try_body, catches } => CirStmtKind::TryCatch {
            try_body: folder.fold_stmt(arena, try_body),
            catches: fold_catch_slice(folder, arena, catches),
        },
        CirStmtKind::Throw(opt_e) => CirStmtKind::Throw(opt_e.map(|e| folder.fold_expr(arena, e))),
    };

    if new_kind == stmt.kind {
        id
    } else {
        arena.push_stmt(new_kind, stmt.span)
    }
}

/// Composable Nanopass transformation unit operating over `(CirArena, CirTypeTable)`.
pub trait Nanopass {
    fn name(&self) -> &'static str;
    fn run_module(&mut self, arena: &mut CirArena, types: &mut CirTypeTable);

    /// Opt in only for passes local to one definition, with immutable symbol
    /// declarations and no module-wide state. See [`IsolatedRunner`].
    fn isolated_runner(&self) -> Option<IsolatedRunner<'_>> {
        None
    }
}

/// Ordered Nanopass pipeline with sequential and isolated-declaration runners.
#[derive(Default)]
pub struct NanopassPipeline {
    passes: Vec<Box<dyn Nanopass>>,
}

impl NanopassPipeline {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_pass<P: Nanopass + 'static>(&mut self, pass: P) -> &mut Self {
        self.passes.push(Box::new(pass));
        self
    }

    pub fn run(&mut self, arena: &mut CirArena, types: &mut CirTypeTable) {
        for pass in &mut self.passes {
            pass.run_module(arena, types);
        }
    }
}

/// Gibbon-style serialized stream compaction: copies only reachable declarations, statements,
/// expressions, and slices from `src` into a fresh dense [`CirArena`].
pub fn compact_arena(src: &CirArena) -> CirArena {
    let mut dst = CirArena::new();
    dst.next_tmp_id = src.next_tmp_id;
    for v in &src.vars {
        let name = dst.intern_str(src.get_str(v.name));
        dst.push_var(CirVar { name, ..*v });
    }
    copy_declarations(src, &mut dst, &src.decls, Relocate::Identity);
    dst
}

/// Share the exhaustive graph copier between compaction, extraction and
/// merge. Stmt/expr IDs are always local; symbol and variable IDs depend
/// on the boundary being crossed.
enum Relocate<'a> {
    Identity,
    Extract {
        variables: FxHashMap<VarId, VarId>,
        symbols: FxHashMap<DeclId, DeclId>,
        originals: &'a mut Vec<DeclId>,
        byte_origins: &'a mut Vec<BytesId>,
    },
    Merge {
        var_offset: u32,
        originals: &'a [DeclId],
        symbols: &'a mut FxHashMap<DeclId, DeclId>,
        imports: &'a mut Vec<DeclId>,
        byte_origins: &'a [BytesId],
        literals: &'a mut FxHashMap<BytesId, BytesId>,
    },
}

fn copy_declarations(
    src: &CirArena,
    dst: &mut CirArena,
    decls: &[CirDecl],
    relocation: Relocate<'_>,
) {
    struct Compactor<'a> {
        src: &'a CirArena,
        dst: &'a mut CirArena,
        relocation: Relocate<'a>,
        expr_cache: FxHashMap<ExprId, ExprId>,
        stmt_cache: FxHashMap<StmtId, StmtId>,
        byte_cache: FxHashMap<BytesId, BytesId>,
    }

    impl Compactor<'_> {
        fn var(&mut self, id: VarId) -> VarId {
            match &mut self.relocation {
                Relocate::Identity => id,
                Relocate::Extract { variables, .. } => *variables.entry(id).or_insert_with(|| {
                    let v = self.src.var(id);
                    let name = self.dst.intern_str(self.src.get_str(v.name));
                    self.dst.push_var(CirVar { name, ..v })
                }),
                Relocate::Merge { var_offset, .. } => VarId(*var_offset + id.0),
            }
        }

        fn symbol(&mut self, id: DeclId) -> DeclId {
            match &mut self.relocation {
                Relocate::Identity => id,
                Relocate::Extract {
                    symbols, originals, ..
                } => *symbols.entry(id).or_insert_with(|| {
                    let local = DeclId(originals.len() as u32);
                    originals.push(id);
                    local
                }),
                Relocate::Merge {
                    originals,
                    symbols,
                    imports,
                    ..
                } => {
                    let global = originals[id.0 as usize];
                    let next = DeclId(symbols.len() as u32);
                    *symbols.entry(global).or_insert_with(|| {
                        imports.push(global);
                        next
                    })
                }
            }
        }

        // A string literal is an object, not just a sequence of bytes. Keep
        // shared source IDs shared, but never coalesce distinct objects by
        // contents or confuse equal worker-private indices during merge.
        fn literal(&mut self, id: BytesId) -> BytesId {
            *self.byte_cache.entry(id).or_insert_with(|| {
                let mut copy = || self.dst.push_bytes(self.src.get_bytes(id).to_vec());
                match &mut self.relocation {
                    Relocate::Extract { byte_origins, .. } => {
                        byte_origins.push(id);
                        copy()
                    }
                    Relocate::Merge {
                        byte_origins,
                        literals,
                        ..
                    } => {
                        if let Some(&origin) = byte_origins.get(id.0 as usize) {
                            *literals.entry(origin).or_insert_with(copy)
                        } else {
                            copy()
                        }
                    }
                    Relocate::Identity => copy(),
                }
            })
        }

        fn copy_expr(&mut self, id: ExprId) -> ExprId {
            if let Some(&mapped) = self.expr_cache.get(&id) {
                return mapped;
            }
            let e = self.src.expr(id);
            let kind = match e.kind {
                CirExprKind::IntLit(v) => CirExprKind::IntLit(v),
                CirExprKind::FloatLit(v) => CirExprKind::FloatLit(v),
                CirExprKind::BoolLit(v) => CirExprKind::BoolLit(v),
                CirExprKind::NullPtrLit => CirExprKind::NullPtrLit,
                CirExprKind::StringLit(bid) => CirExprKind::StringLit(self.literal(bid)),
                CirExprKind::VarRef(v) => CirExprKind::VarRef(self.var(v)),
                CirExprKind::GlobalRef(d) => CirExprKind::GlobalRef(self.symbol(d)),
                CirExprKind::Cast {
                    kind,
                    src,
                    target_ty,
                } => CirExprKind::Cast {
                    kind,
                    src: self.copy_expr(src),
                    target_ty,
                },
                CirExprKind::ComplexMake { real, imag } => CirExprKind::ComplexMake {
                    real: self.copy_expr(real),
                    imag: self.copy_expr(imag),
                },
                CirExprKind::Binary { op, lhs, rhs } => CirExprKind::Binary {
                    op,
                    lhs: self.copy_expr(lhs),
                    rhs: self.copy_expr(rhs),
                },
                CirExprKind::PtrDiff { lhs, rhs, stride } => CirExprKind::PtrDiff {
                    lhs: self.copy_expr(lhs),
                    rhs: self.copy_expr(rhs),
                    stride,
                },
                CirExprKind::Unary { op, operand } => CirExprKind::Unary {
                    op,
                    operand: self.copy_expr(operand),
                },
                CirExprKind::Assign { op, lhs, rhs } => CirExprKind::Assign {
                    op,
                    lhs: self.copy_expr(lhs),
                    rhs: self.copy_expr(rhs),
                },
                CirExprKind::Call { callee, args } => {
                    let new_callee = self.copy_expr(callee);
                    let new_args = self.copy_expr_slice(args);
                    CirExprKind::Call {
                        callee: new_callee,
                        args: new_args,
                    }
                }
                CirExprKind::MemberAccess {
                    base,
                    record,
                    field_idx,
                    is_arrow,
                } => CirExprKind::MemberAccess {
                    base: self.copy_expr(base),
                    record,
                    field_idx,
                    is_arrow,
                },
                CirExprKind::BitfieldAccess {
                    base,
                    record,
                    bitfield_idx,
                    is_arrow,
                } => CirExprKind::BitfieldAccess {
                    base: self.copy_expr(base),
                    record,
                    bitfield_idx,
                    is_arrow,
                },
                CirExprKind::Subscript { base, index } => CirExprKind::Subscript {
                    base: self.copy_expr(base),
                    index: self.copy_expr(index),
                },
                CirExprKind::VectorSubscript {
                    vec_expr,
                    lane_index,
                } => CirExprKind::VectorSubscript {
                    vec_expr: self.copy_expr(vec_expr),
                    lane_index: self.copy_expr(lane_index),
                },
                CirExprKind::VectorInsertLane {
                    vec_expr,
                    lane_index,
                    value,
                } => CirExprKind::VectorInsertLane {
                    vec_expr: self.copy_expr(vec_expr),
                    lane_index: self.copy_expr(lane_index),
                    value: self.copy_expr(value),
                },
                CirExprKind::VectorShuffle { lhs, rhs, mask } => {
                    let nl = self.copy_expr(lhs);
                    let nr = self.copy_expr(rhs);
                    let m = self.dst.push_shuffle_mask(self.src.get_shuffle_mask(mask));
                    CirExprKind::VectorShuffle {
                        lhs: nl,
                        rhs: nr,
                        mask: m,
                    }
                }
                CirExprKind::Select {
                    cond,
                    then_expr,
                    else_expr,
                } => CirExprKind::Select {
                    cond: self.copy_expr(cond),
                    then_expr: self.copy_expr(then_expr),
                    else_expr: self.copy_expr(else_expr),
                },
                CirExprKind::InitList { elems } => {
                    let copied: Vec<InitElem> = self
                        .src
                        .get_init_elems(elems)
                        .iter()
                        .map(|el| InitElem {
                            designator: el.designator,
                            value: self.copy_expr(el.value),
                        })
                        .collect();
                    CirExprKind::InitList {
                        elems: self.dst.push_init_elems(&copied),
                    }
                }
                CirExprKind::CompoundLiteral { ty, init } => CirExprKind::CompoundLiteral {
                    ty,
                    init: self.copy_expr(init),
                },
                CirExprKind::StmtExpr { body, result } => CirExprKind::StmtExpr {
                    body: self.copy_stmt(body),
                    result: result.map(|r| self.copy_expr(r)),
                },
                CirExprKind::LetTmp {
                    tmp_var,
                    init,
                    body,
                } => CirExprKind::LetTmp {
                    tmp_var: self.var(tmp_var),
                    init: self.copy_expr(init),
                    body: self.copy_expr(body),
                },
                CirExprKind::SizeOfType(ty) => CirExprKind::SizeOfType(ty),
                CirExprKind::SizeOfExpr(inner) => CirExprKind::SizeOfExpr(self.copy_expr(inner)),
                CirExprKind::AlignOfType(ty) => CirExprKind::AlignOfType(ty),
                CirExprKind::AlignOfExpr(inner) => CirExprKind::AlignOfExpr(self.copy_expr(inner)),
                CirExprKind::OffsetOf { record, field_idx } => {
                    CirExprKind::OffsetOf { record, field_idx }
                }
                CirExprKind::VaArg { list, arg_ty } => CirExprKind::VaArg {
                    list: self.copy_expr(list),
                    arg_ty,
                },
                CirExprKind::Builtin(bid, args) => {
                    let bid = match bid {
                        BuiltinId::Custom(name) => {
                            BuiltinId::Custom(self.dst.intern_str(self.src.get_str(name)))
                        }
                        other => other,
                    };
                    let new_args = self.copy_expr_slice(args);
                    CirExprKind::Builtin(bid, new_args)
                }
            };
            let new_id = self.dst.push_expr(CirExpr { kind, ..e });
            self.expr_cache.insert(id, new_id);
            new_id
        }

        fn copy_expr_slice(&mut self, slice: ExprSlice) -> ExprSlice {
            let copied: Vec<ExprId> = self
                .src
                .get_expr_slice(slice)
                .iter()
                .map(|&e| self.copy_expr(e))
                .collect();
            self.dst.push_expr_slice(&copied)
        }

        fn copy_stmt_slice(&mut self, slice: StmtSlice) -> StmtSlice {
            let copied: Vec<StmtId> = self
                .src
                .get_stmt_slice(slice)
                .iter()
                .map(|&s| self.copy_stmt(s))
                .collect();
            self.dst.push_stmt_slice(&copied)
        }

        fn copy_stmt(&mut self, id: StmtId) -> StmtId {
            if let Some(&mapped) = self.stmt_cache.get(&id) {
                return mapped;
            }
            let s = self.src.stmt(id);
            let kind = match s.kind {
                CirStmtKind::Break => CirStmtKind::Break,
                CirStmtKind::Continue => CirStmtKind::Continue,
                CirStmtKind::Scope { body, cleanups } => {
                    let nb = self.copy_stmt_slice(body);
                    let cl: Vec<CleanupAction> = self
                        .src
                        .get_cleanup_slice(cleanups)
                        .iter()
                        .map(|&c| match c {
                            CleanupAction::UnwindLandingPad { handler } => {
                                CleanupAction::UnwindLandingPad {
                                    handler: self.copy_stmt(handler),
                                }
                            }
                            CleanupAction::RaiiDtor { var, dtor } => CleanupAction::RaiiDtor {
                                var: self.var(var),
                                dtor: self.symbol(dtor),
                            },
                            CleanupAction::AttrCleanup { var, cleanup_fn } => {
                                CleanupAction::AttrCleanup {
                                    var: self.var(var),
                                    cleanup_fn: self.symbol(cleanup_fn),
                                }
                            }
                        })
                        .collect();
                    CirStmtKind::Scope {
                        body: nb,
                        cleanups: self.dst.push_cleanup_slice(&cl),
                    }
                }
                CirStmtKind::VarDecl { var, init } => CirStmtKind::VarDecl {
                    var: self.var(var),
                    init: init.map(|e| self.copy_expr(e)),
                },
                CirStmtKind::Expr(e) => CirStmtKind::Expr(self.copy_expr(e)),
                CirStmtKind::If {
                    cond,
                    then_branch,
                    else_branch,
                } => CirStmtKind::If {
                    cond: self.copy_expr(cond),
                    then_branch: self.copy_stmt(then_branch),
                    else_branch: else_branch.map(|eb| self.copy_stmt(eb)),
                },
                CirStmtKind::While {
                    cond,
                    body,
                    is_do_while,
                } => CirStmtKind::While {
                    cond: self.copy_expr(cond),
                    body: self.copy_stmt(body),
                    is_do_while,
                },
                CirStmtKind::For {
                    init,
                    cond,
                    step,
                    body,
                } => CirStmtKind::For {
                    init: init.map(|i| self.copy_stmt(i)),
                    cond: cond.map(|c| self.copy_expr(c)),
                    step: step.map(|st| self.copy_expr(st)),
                    body: self.copy_stmt(body),
                },
                CirStmtKind::Switch { cond, cases } => {
                    let nc = self.copy_expr(cond);
                    let cs: Vec<SwitchCase> = self
                        .src
                        .get_switch_cases(cases)
                        .iter()
                        .map(|c| SwitchCase {
                            value: c.value,
                            body: self.copy_stmt_slice(c.body),
                        })
                        .collect();
                    CirStmtKind::Switch {
                        cond: nc,
                        cases: self.dst.push_switch_cases(&cs),
                    }
                }
                CirStmtKind::Return(opt_e) => {
                    CirStmtKind::Return(opt_e.map(|e| self.copy_expr(e)))
                }
                CirStmtKind::TryCatch { try_body, catches } => {
                    let tb = self.copy_stmt(try_body);
                    let cs: Vec<CatchClause> = self
                        .src
                        .get_catch_clauses(catches)
                        .iter()
                        .map(|c| CatchClause {
                            catch_ty: c.catch_ty,
                            catch_var: c.catch_var.map(|v| self.var(v)),
                            body: self.copy_stmt(c.body),
                        })
                        .collect();
                    CirStmtKind::TryCatch {
                        try_body: tb,
                        catches: self.dst.push_catch_clauses(&cs),
                    }
                }
                CirStmtKind::Throw(opt_e) => CirStmtKind::Throw(opt_e.map(|e| self.copy_expr(e))),
            };
            let new_id = self.dst.push_stmt(kind, s.span);
            self.stmt_cache.insert(id, new_id);
            new_id
        }
    }

    let mut comp = Compactor {
        src,
        dst,
        relocation,
        expr_cache: FxHashMap::default(),
        stmt_cache: FxHashMap::default(),
        byte_cache: FxHashMap::default(),
    };

    for d in decls {
        let mut decl = copy_header(src, comp.dst, d);
        match (&mut decl, d) {
            (
                CirDecl::Function { params, body, .. },
                CirDecl::Function {
                    params: old,
                    body: root,
                    ..
                },
            ) => {
                *params = old.iter().map(|&v| comp.var(v)).collect();
                *body = root.map(|b| comp.copy_stmt(b));
            }
            (CirDecl::GlobalVar { init, .. }, CirDecl::GlobalVar { init: root, .. }) => {
                *init = root.map(|e| comp.copy_expr(e));
            }
            _ => unreachable!(),
        }
        comp.dst.push_decl(decl);
    }
}

/// A symbol import contains its type and linkage, never another function's
/// local variables, body, or a global's initializer.
fn copy_header(src: &CirArena, dst: &mut CirArena, decl: &CirDecl) -> CirDecl {
    match *decl {
        CirDecl::Function {
            name,
            sig,
            func_ty,
            exec_space,
            linkage,
            span,
            ..
        } => CirDecl::Function {
            name: dst.intern_str(src.get_str(name)),
            sig,
            func_ty,
            params: Vec::new(),
            body: None,
            exec_space,
            linkage,
            span,
        },
        CirDecl::GlobalVar {
            name,
            ty,
            addr_space,
            is_const,
            is_tls,
            linkage,
            align_override,
            span,
            ..
        } => CirDecl::GlobalVar {
            name: dst.intern_str(src.get_str(name)),
            ty,
            addr_space,
            init: None,
            is_const,
            is_tls,
            linkage,
            align_override,
            span,
        },
    }
}

/// Pure read-only effect analysis: returns `true` if evaluating `id` may cause observable side
/// effects (stores, pre/post inc/dec, impure calls/builtins, `va_arg`, `throw`, or volatile reads).
pub fn expr_has_side_effects(arena: &CirArena, types: &CirTypeTable, id: ExprId) -> bool {
    let expr = arena.expr(id);
    if expr.ty.is_known() && types.top_quals(expr.ty).is_volatile() {
        return true;
    }
    match expr.kind {
        CirExprKind::IntLit(_)
        | CirExprKind::FloatLit(_)
        | CirExprKind::BoolLit(_)
        | CirExprKind::NullPtrLit
        | CirExprKind::StringLit(_)
        | CirExprKind::SizeOfType(_)
        | CirExprKind::SizeOfExpr(_)
        | CirExprKind::AlignOfType(_)
        | CirExprKind::AlignOfExpr(_)
        | CirExprKind::OffsetOf { .. } => false,

        CirExprKind::VarRef(v) => {
            let vty = arena.var(v).ty;
            vty.is_known() && types.top_quals(vty).is_volatile()
        }
        CirExprKind::GlobalRef(d) => match arena.decl(d) {
            CirDecl::GlobalVar { ty, .. } => ty.is_known() && types.top_quals(*ty).is_volatile(),
            CirDecl::Function { .. } => false,
        },
        CirExprKind::Cast { src, .. } => expr_has_side_effects(arena, types, src),
        CirExprKind::ComplexMake {
            real: lhs,
            imag: rhs,
        }
        | CirExprKind::Binary { lhs, rhs, .. }
        | CirExprKind::PtrDiff { lhs, rhs, .. } => {
            expr_has_side_effects(arena, types, lhs) || expr_has_side_effects(arena, types, rhs)
        }
        CirExprKind::Unary { op, operand } => {
            op.is_inc_dec() || expr_has_side_effects(arena, types, operand)
        }
        CirExprKind::Assign { .. } | CirExprKind::Call { .. } | CirExprKind::VaArg { .. } => true,
        CirExprKind::MemberAccess { base, .. } | CirExprKind::BitfieldAccess { base, .. } => {
            expr_has_side_effects(arena, types, base)
        }
        CirExprKind::Subscript { base, index } => {
            expr_has_side_effects(arena, types, base)
                || expr_has_side_effects(arena, types, index)
        }
        CirExprKind::VectorSubscript {
            vec_expr,
            lane_index,
        } => {
            expr_has_side_effects(arena, types, vec_expr)
                || expr_has_side_effects(arena, types, lane_index)
        }
        CirExprKind::VectorInsertLane {
            vec_expr,
            lane_index,
            value,
        } => {
            expr_has_side_effects(arena, types, vec_expr)
                || expr_has_side_effects(arena, types, lane_index)
                || expr_has_side_effects(arena, types, value)
        }
        CirExprKind::VectorShuffle { lhs, rhs, .. } => {
            expr_has_side_effects(arena, types, lhs) || expr_has_side_effects(arena, types, rhs)
        }
        CirExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_has_side_effects(arena, types, cond)
                || expr_has_side_effects(arena, types, then_expr)
                || expr_has_side_effects(arena, types, else_expr)
        }
        CirExprKind::InitList { elems } => arena
            .get_init_elems(elems)
            .iter()
            .any(|el| expr_has_side_effects(arena, types, el.value)),
        CirExprKind::CompoundLiteral { init, .. } => expr_has_side_effects(arena, types, init),
        CirExprKind::StmtExpr { body, result } => {
            stmt_has_side_effects(arena, types, body)
                || result.is_some_and(|r| expr_has_side_effects(arena, types, r))
        }
        CirExprKind::LetTmp { init, body, .. } => {
            expr_has_side_effects(arena, types, init) || expr_has_side_effects(arena, types, body)
        }
        CirExprKind::Builtin(bid, args) => {
            !bid.is_pure()
                || arena
                    .get_expr_slice(args)
                    .iter()
                    .any(|&a| expr_has_side_effects(arena, types, a))
        }
    }
}

/// Pure read-only statement side-effect check.
pub fn stmt_has_side_effects(arena: &CirArena, types: &CirTypeTable, id: StmtId) -> bool {
    match arena.stmt(id).kind {
        CirStmtKind::Scope { body, cleanups } => {
            !cleanups.is_empty()
                || arena
                    .get_stmt_slice(body)
                    .iter()
                    .any(|&s| stmt_has_side_effects(arena, types, s))
        }
        CirStmtKind::VarDecl { init, .. } => {
            init.is_some_and(|e| expr_has_side_effects(arena, types, e))
        }
        CirStmtKind::Expr(e) => expr_has_side_effects(arena, types, e),
        CirStmtKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_has_side_effects(arena, types, cond)
                || stmt_has_side_effects(arena, types, then_branch)
                || else_branch.is_some_and(|eb| stmt_has_side_effects(arena, types, eb))
        }
        CirStmtKind::While { cond, body, .. } => {
            expr_has_side_effects(arena, types, cond)
                || stmt_has_side_effects(arena, types, body)
        }
        CirStmtKind::For {
            init,
            cond,
            step,
            body,
        } => {
            init.is_some_and(|s| stmt_has_side_effects(arena, types, s))
                || cond.is_some_and(|e| expr_has_side_effects(arena, types, e))
                || step.is_some_and(|e| expr_has_side_effects(arena, types, e))
                || stmt_has_side_effects(arena, types, body)
        }
        CirStmtKind::Switch { cond, cases } => {
            expr_has_side_effects(arena, types, cond)
                || arena.get_switch_cases(cases).iter().any(|c| {
                    arena
                        .get_stmt_slice(c.body)
                        .iter()
                        .any(|&s| stmt_has_side_effects(arena, types, s))
                })
        }
        CirStmtKind::Return(_)
        | CirStmtKind::Break
        | CirStmtKind::Continue
        | CirStmtKind::TryCatch { .. }
        | CirStmtKind::Throw(_) => true,
    }
}

// ================================================================================================
// Nanopass 1: `ConstFoldPass`
// ================================================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
enum ConstVal {
    Bool(bool),
    Int { raw: u128, bits: u16, signed: bool },
    F32(f32),
    F64(f64),
    C32([f32; 2]),
    C64([f64; 2]),
}

impl ConstVal {
    fn mask_for_bits(bits: u16) -> u128 {
        if bits >= 128 {
            u128::MAX
        } else {
            (1u128 << bits) - 1
        }
    }

    fn new_int(raw: u128, bits: u16, signed: bool) -> Self {
        Self::Int {
            raw: raw & Self::mask_for_bits(bits),
            bits,
            signed,
        }
    }

    fn to_signed_i128(raw: u128, bits: u16) -> i128 {
        if bits >= 128 {
            raw as i128
        } else {
            let masked = raw & Self::mask_for_bits(bits);
            let sign_bit = 1u128 << (bits - 1);
            if (masked & sign_bit) != 0 {
                (masked | (!0u128 << bits)) as i128
            } else {
                masked as i128
            }
        }
    }

    // Do not round binary128 or x87 through a host double. Their bit-exact
    // projections still fold directly in ConstFoldPass.
    fn complex(parts: [Self; 2]) -> Option<Self> {
        match parts {
            [Self::F32(r), Self::F32(i)] => Some(Self::C32([r, i])),
            [Self::F64(r), Self::F64(i)] => Some(Self::C64([r, i])),
            _ => None,
        }
    }

    fn components(self) -> Option<[Self; 2]> {
        match self {
            Self::C32(parts) => Some(parts.map(Self::F32)),
            Self::C64(parts) => Some(parts.map(Self::F64)),
            _ => None,
        }
    }

    fn finite_float(self) -> bool {
        match self {
            Self::F32(x) => x.is_finite(),
            Self::F64(x) => x.is_finite(),
            _ => false,
        }
    }

    fn as_truthy(self) -> bool {
        match self {
            Self::Bool(b) => b,
            Self::Int { raw, bits, .. } => (raw & Self::mask_for_bits(bits)) != 0,
            Self::F32(v) => v != 0.0,
            Self::F64(v) => v != 0.0,
            Self::C32([r, i]) => r != 0.0 || i != 0.0,
            Self::C64([r, i]) => r != 0.0 || i != 0.0,
        }
    }

    fn materialize(self, arena: &mut CirArena, ty: CirTypeId, span: Span) -> ExprId {
        match self {
            Self::C32(parts) => {
                let [real, imag] = parts.map(|v| arena.f32_lit(v, span));
                arena.prvalue(CirExprKind::ComplexMake { real, imag }, ty, span)
            }
            Self::C64(parts) => {
                let [real, imag] = parts.map(|v| arena.f64_lit(v, span));
                arena.prvalue(CirExprKind::ComplexMake { real, imag }, ty, span)
            }
            Self::Bool(b) if ty == CirTypeTable::BOOL => arena.bool_lit(b, span),
            Self::Bool(b) => arena.uint_lit(u128::from(b), ty, span),
            Self::Int { raw, .. } => arena.push_expr(CirExpr {
                kind: CirExprKind::IntLit(raw),
                ty,
                value_cat: ValueCat::PRValue,
                span,
            }),
            Self::F32(v) => arena.push_expr(CirExpr {
                kind: CirExprKind::FloatLit(u128::from(v.to_bits())),
                ty,
                value_cat: ValueCat::PRValue,
                span,
            }),
            Self::F64(v) => arena.push_expr(CirExpr {
                kind: CirExprKind::FloatLit(u128::from(v.to_bits())),
                ty,
                value_cat: ValueCat::PRValue,
                span,
            }),
        }
    }
}

fn extract_const_val(arena: &CirArena, types: &CirTypeTable, id: ExprId) -> Option<ConstVal> {
    let e = arena.expr(id);
    if !e.ty.is_known() {
        return None;
    }
    let u = types.non_ref_unqualified(e.ty);
    match e.kind {
        CirExprKind::ComplexMake { real, imag } => ConstVal::complex([
            extract_const_val(arena, types, real)?,
            extract_const_val(arena, types, imag)?,
        ]),
        CirExprKind::BoolLit(b) => Some(ConstVal::Bool(b)),
        CirExprKind::IntLit(raw) => match *types.get(u) {
            CirType::Bool => Some(ConstVal::Bool(raw != 0)),
            CirType::Int { bits, signed } => Some(ConstVal::new_int(raw, bits, signed)),
            CirType::Enum(eid) => {
                let under = types.unqualified(types.enum_def(eid).underlying_ty);
                if let CirType::Int { bits, signed } = *types.get(under) {
                    Some(ConstVal::new_int(raw, bits, signed))
                } else {
                    None
                }
            }
            _ => None,
        },
        CirExprKind::FloatLit(bits) => match *types.get(u) {
            CirType::Float {
                bits: 32,
                format: FloatFormat::Ieee,
            } => Some(ConstVal::F32(f32::from_bits(bits as u32))),
            CirType::Float {
                bits: 64,
                format: FloatFormat::Ieee,
            } => Some(ConstVal::F64(f64::from_bits(bits as u64))),
            _ => None,
        },
        _ => None,
    }
}

fn eval_const_cast(val: ConstVal, kind: CastKind, types: &CirTypeTable, target_ty: CirTypeId) -> Option<ConstVal> {
    let dst = types.non_ref_unqualified(target_ty);
    match kind {
        CastKind::LValueToRValue => Some(val),
        CastKind::ToBool => Some(ConstVal::Bool(val.as_truthy())),
        CastKind::IntegralExtend | CastKind::IntegralTrunc | CastKind::BitCast => {
            match (*types.get(dst), val) {
                (CirType::Bool, v) => Some(ConstVal::Bool(v.as_truthy())),
                (
                    CirType::Int {
                        bits: dst_bits,
                        signed: dst_signed,
                    },
                    ConstVal::Bool(b),
                ) => Some(ConstVal::new_int(u128::from(b), dst_bits, dst_signed)),
                (
                    CirType::Int {
                        bits: dst_bits,
                        signed: dst_signed,
                    },
                    ConstVal::Int {
                        raw,
                        bits: src_bits,
                        signed: src_signed,
                    },
                ) => {
                    let extended = if kind == CastKind::IntegralExtend && src_signed {
                        ConstVal::to_signed_i128(raw, src_bits) as u128
                    } else {
                        raw & ConstVal::mask_for_bits(src_bits)
                    };
                    Some(ConstVal::new_int(extended, dst_bits, dst_signed))
                }
                (
                    CirType::Int {
                        bits: 32,
                        signed: dst_signed,
                    },
                    ConstVal::F32(f),
                ) if kind == CastKind::BitCast => {
                    Some(ConstVal::new_int(u128::from(f.to_bits()), 32, dst_signed))
                }
                (
                    CirType::Float {
                        bits: 32,
                        format: FloatFormat::Ieee,
                    },
                    ConstVal::Int { raw, bits: 32, .. },
                ) if kind == CastKind::BitCast => Some(ConstVal::F32(f32::from_bits(raw as u32))),
                _ => None,
            }
        }
        CastKind::FloatExtend | CastKind::FloatTrunc => match (*types.get(dst), val) {
            (
                CirType::Float {
                    bits: 64,
                    format: FloatFormat::Ieee,
                },
                ConstVal::F32(f),
            ) => Some(ConstVal::F64(f64::from(f))),
            (
                CirType::Float {
                    bits: 32,
                    format: FloatFormat::Ieee,
                },
                ConstVal::F64(d),
            ) => Some(ConstVal::F32(d as f32)),
            (
                CirType::Float {
                    bits: 32,
                    format: FloatFormat::Ieee,
                },
                ConstVal::F32(f),
            ) => Some(ConstVal::F32(f)),
            (
                CirType::Float {
                    bits: 64,
                    format: FloatFormat::Ieee,
                },
                ConstVal::F64(d),
            ) => Some(ConstVal::F64(d)),
            _ => None,
        },
        CastKind::IntToFloat => {
            // Round once at the actual component precision, not via f64 for
            // large integers being converted to float (including float _Complex).
            let (as_f32, as_f64) = match val {
                ConstVal::Bool(b) => (f32::from(u8::from(b)), f64::from(u8::from(b))),
                ConstVal::Int {
                    raw,
                    bits,
                    signed: true,
                } => {
                    let n = ConstVal::to_signed_i128(raw, bits);
                    (n as f32, n as f64)
                }
                ConstVal::Int {
                    raw,
                    bits,
                    signed: false,
                } => {
                    let n = raw & ConstVal::mask_for_bits(bits);
                    (n as f32, n as f64)
                }
                _ => return None,
            };
            match dst {
                CirTypeTable::F32 => Some(ConstVal::F32(as_f32)),
                CirTypeTable::F64 => Some(ConstVal::F64(as_f64)),
                _ => None,
            }
        }
        CastKind::FloatToInt => {
            let f = match val {
                ConstVal::F32(v) => f64::from(v),
                ConstVal::F64(v) => v,
                _ => return None,
            };
            if !f.is_finite() {
                return None;
            }
            match *types.get(dst) {
                CirType::Bool => Some(ConstVal::Bool(f != 0.0)),
                CirType::Int {
                    bits,
                    signed: true,
                } => {
                    let t = f.trunc();
                    if t < (i128::MIN as f64) || t >= (i128::MAX as f64) {
                        return None;
                    }
                    let i = t as i128;
                    if bits < 128 {
                        let min = -(1i128 << (bits - 1));
                        let max = (1i128 << (bits - 1)) - 1;
                        if i < min || i > max {
                            return None;
                        }
                    }
                    Some(ConstVal::new_int(i as u128, bits, true))
                }
                CirType::Int {
                    bits,
                    signed: false,
                } => {
                    let t = f.trunc();
                    if t < 0.0 || t >= (u128::MAX as f64) {
                        return None;
                    }
                    let u = t as u128;
                    if bits < 128 && u > ConstVal::mask_for_bits(bits) {
                        return None;
                    }
                    Some(ConstVal::new_int(u, bits, false))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn eval_const_unary(op: UnaryOp, val: ConstVal) -> Option<ConstVal> {
    match (op, val) {
        (UnaryOp::Plus, v) => Some(v),
        (UnaryOp::ComplexReal, v) => Some(v.components()?[0]),
        (UnaryOp::ComplexImag, v) => Some(v.components()?[1]),
        (UnaryOp::Neg, ConstVal::C32([r, i])) => Some(ConstVal::C32([-r, -i])),
        (UnaryOp::Neg, ConstVal::C64([r, i])) => Some(ConstVal::C64([-r, -i])),
        (UnaryOp::ComplexConj, ConstVal::C32([r, i])) => Some(ConstVal::C32([r, -i])),
        (UnaryOp::ComplexConj, ConstVal::C64([r, i])) => Some(ConstVal::C64([r, -i])),
        (
            UnaryOp::Neg,
            ConstVal::Int {
                raw,
                bits,
                signed: true,
            },
        ) => {
            let s = ConstVal::to_signed_i128(raw, bits);
            let neg = s.checked_neg()?;
            if bits < 128 {
                let min = -(1i128 << (bits - 1));
                let max = (1i128 << (bits - 1)) - 1;
                if neg < min || neg > max {
                    return None;
                }
            }
            Some(ConstVal::new_int(neg as u128, bits, true))
        }
        (
            UnaryOp::Neg,
            ConstVal::Int {
                raw,
                bits,
                signed: false,
            },
        ) => Some(ConstVal::new_int(raw.wrapping_neg(), bits, false)),
        (UnaryOp::Neg, ConstVal::F32(f)) => Some(ConstVal::F32(-f)),
        (UnaryOp::Neg, ConstVal::F64(d)) => Some(ConstVal::F64(-d)),
        (UnaryOp::BitNot, ConstVal::Int { raw, bits, signed }) => {
            Some(ConstVal::new_int(!raw, bits, signed))
        }
        (UnaryOp::LogicalNot, v) => Some(ConstVal::Bool(!v.as_truthy())),
        _ => None,
    }
}

/// The same component arithmetic is interpreted by the constant folder and
/// emitted as scalar CIR during lowering. Division first scales both operands
/// by max(|c|,|d|), so c²+d² cannot spuriously overflow or round to zero for
/// a finite nonzero divisor. `binary` can decline unsafe constant operations.
fn complex_arithmetic<T: Copy>(
    op: BinOp,
    [mut a, mut b]: [T; 2],
    [mut c, mut d]: [T; 2],
    scale: Option<(T, T)>,
    mut binary: impl FnMut(BinOp, T, T) -> Option<T>,
) -> Option<[T; 2]> {
    use BinOp::*;
    if matches!(op, Add | Sub) {
        return Some([binary(op, a, c)?, binary(op, b, d)?]);
    }
    if op == Div {
        let (m, headroom) = scale?;
        c = binary(Div, c, m)?;
        d = binary(Div, d, m)?;
        // Leave two exponent bits for the products and sum if the
        // numerator could overflow. Scale the divisor (not a or b) by
        // a power of two so even subnormal inputs retain their precision.
        let denom = binary(Mul, m, headroom)?;
        a = binary(Div, a, denom)?;
        b = binary(Div, b, denom)?;
    }
    let ac = binary(Mul, a, c)?;
    let bd = binary(Mul, b, d)?;
    let ad = binary(Mul, a, d)?;
    let bc = binary(Mul, b, c)?;
    match op {
        Mul => Some([binary(Sub, ac, bd)?, binary(Add, ad, bc)?]),
        Div => {
            let (_, headroom) = scale?;
            let cc = binary(Mul, c, c)?;
            let dd = binary(Mul, d, d)?;
            let norm = binary(Add, cc, dd)?;
            let re = binary(Add, ac, bd)?;
            let im = binary(Sub, bc, ad)?;
            let real = binary(Div, re, norm)?;
            let imag = binary(Div, im, norm)?;
            Some([binary(Mul, real, headroom)?, binary(Mul, imag, headroom)?])
        }
        _ => None,
    }
}

fn eval_const_binary(
    op: BinOp,
    lhs: ConstVal,
    rhs: ConstVal,
    types: &CirTypeTable,
    res_ty: CirTypeId,
) -> Option<ConstVal> {
    let wrap_cmp = |b: bool| -> Option<ConstVal> {
        let u = types.non_ref_unqualified(res_ty);
        match *types.get(u) {
            CirType::Bool => Some(ConstVal::Bool(b)),
            CirType::Int { bits, signed } => Some(ConstVal::new_int(u128::from(b), bits, signed)),
            _ => Some(ConstVal::Bool(b)),
        }
    };

    if matches!(op, BinOp::LogicalAnd | BinOp::LogicalOr) {
        let res = match op {
            BinOp::LogicalAnd => lhs.as_truthy() && rhs.as_truthy(),
            BinOp::LogicalOr => lhs.as_truthy() || rhs.as_truthy(),
            _ => unreachable!(),
        };
        return wrap_cmp(res);
    }
    if op == BinOp::Comma {
        return Some(rhs);
    }

    // C11 §6.5.5p5: without a specific IEC 60559 environment do not invent
    // a result for division by zero, including in lowered complex LetTmps.
    if op == BinOp::Div && !rhs.as_truthy() {
        return None;
    }
    if let (Some(l), Some(r)) = (lhs.components(), rhs.components()) {
        if matches!(op, BinOp::Eq | BinOp::Ne) {
            return wrap_cmp((op == BinOp::Eq) == (l == r));
        }
        if !l.into_iter().chain(r).all(ConstVal::finite_float) {
            return None;
        }
        let scale = match (lhs, rhs) {
            (ConstVal::C32([a, b]), ConstVal::C32([c, d])) => {
                let m = c.abs().max(d.abs());
                let h = if c != 0.0
                    && d != 0.0
                    && m < 2.0
                    && m * (f32::MAX / 2.0) < a.abs().max(b.abs())
                {
                    4.0
                } else {
                    1.0
                };
                (ConstVal::F32(m), ConstVal::F32(h))
            }
            (ConstVal::C64([a, b]), ConstVal::C64([c, d])) => {
                let m = c.abs().max(d.abs());
                let h = if c != 0.0
                    && d != 0.0
                    && m < 2.0
                    && m * (f64::MAX / 2.0) < a.abs().max(b.abs())
                {
                    4.0
                } else {
                    1.0
                };
                (ConstVal::F64(m), ConstVal::F64(h))
            }
            _ => return None,
        };
        let elem = types.complex_element_ty(res_ty)?;
        let parts = complex_arithmetic(op, l, r, Some(scale), |op, x, y| {
            let v = eval_const_binary(op, x, y, types, elem)?;
            v.finite_float().then_some(v)
        })?;
        return ConstVal::complex(parts);
    }

    match (lhs, rhs) {
        (
            ConstVal::Int {
                raw: l_raw,
                bits: l_bits,
                signed: l_signed,
            },
            ConstVal::Int {
                raw: r_raw,
                bits: r_bits,
                signed: r_signed,
            },
        ) => {
            if matches!(op, BinOp::Shl | BinOp::Shr) {
                let shift_amt = if r_signed {
                    let rs = ConstVal::to_signed_i128(r_raw, r_bits);
                    if rs < 0 || rs >= i128::from(l_bits) {
                        return None;
                    }
                    rs as u32
                } else {
                    let ru = r_raw & ConstVal::mask_for_bits(r_bits);
                    if ru >= u128::from(l_bits) {
                        return None;
                    }
                    ru as u32
                };
                if op == BinOp::Shl {
                    // Without a language-version flag, only fold signed shifts
                    // defined even in ISO C11. Unsigned results wrap at l_bits.
                    if l_signed && l_raw > (ConstVal::mask_for_bits(l_bits) >> 1) >> shift_amt {
                        return None;
                    }
                    let shifted =
                        (l_raw & ConstVal::mask_for_bits(l_bits)).checked_shl(shift_amt)?;
                    return Some(ConstVal::new_int(shifted, l_bits, l_signed));
                } else if l_signed {
                    let ls = ConstVal::to_signed_i128(l_raw, l_bits);
                    return Some(ConstVal::new_int((ls >> shift_amt) as u128, l_bits, true));
                } else {
                    let lu = l_raw & ConstVal::mask_for_bits(l_bits);
                    return Some(ConstVal::new_int(lu >> shift_amt, l_bits, false));
                }
            }

            if l_bits != r_bits || l_signed != r_signed {
                return None;
            }
            let bits = l_bits;
            if l_signed {
                let l = ConstVal::to_signed_i128(l_raw, bits);
                let r = ConstVal::to_signed_i128(r_raw, bits);
                let check_range = |v: i128| -> Option<ConstVal> {
                    if bits < 128 {
                        let min = -(1i128 << (bits - 1));
                        let max = (1i128 << (bits - 1)) - 1;
                        if v < min || v > max {
                            return None;
                        }
                    }
                    Some(ConstVal::new_int(v as u128, bits, true))
                };
                match op {
                    BinOp::Add => check_range(l.checked_add(r)?),
                    BinOp::Sub => check_range(l.checked_sub(r)?),
                    BinOp::Mul => check_range(l.checked_mul(r)?),
                    BinOp::Div => check_range(l.checked_div(r)?),
                    BinOp::Rem => {
                        // C11 §6.5.5p6: `%` is also undefined if the quotient does
                        // not fit the *source* type, even when i128 can hold it.
                        if r == -1 && l_raw == 1u128 << (bits - 1) {
                            return None;
                        }
                        check_range(l.checked_rem(r)?)
                    }
                    BinOp::BitAnd => Some(ConstVal::new_int(l_raw & r_raw, bits, true)),
                    BinOp::BitOr => Some(ConstVal::new_int(l_raw | r_raw, bits, true)),
                    BinOp::BitXor => Some(ConstVal::new_int(l_raw ^ r_raw, bits, true)),
                    BinOp::Eq => wrap_cmp(l == r),
                    BinOp::Ne => wrap_cmp(l != r),
                    BinOp::Lt => wrap_cmp(l < r),
                    BinOp::Le => wrap_cmp(l <= r),
                    BinOp::Gt => wrap_cmp(l > r),
                    BinOp::Ge => wrap_cmp(l >= r),
                    _ => None,
                }
            } else {
                let mask = ConstVal::mask_for_bits(bits);
                let l = l_raw & mask;
                let r = r_raw & mask;
                match op {
                    BinOp::Add => Some(ConstVal::new_int(l.wrapping_add(r), bits, false)),
                    BinOp::Sub => Some(ConstVal::new_int(l.wrapping_sub(r), bits, false)),
                    BinOp::Mul => Some(ConstVal::new_int(l.wrapping_mul(r), bits, false)),
                    BinOp::Div => Some(ConstVal::new_int(l.checked_div(r)?, bits, false)),
                    BinOp::Rem => Some(ConstVal::new_int(l.checked_rem(r)?, bits, false)),
                    BinOp::BitAnd => Some(ConstVal::new_int(l & r, bits, false)),
                    BinOp::BitOr => Some(ConstVal::new_int(l | r, bits, false)),
                    BinOp::BitXor => Some(ConstVal::new_int(l ^ r, bits, false)),
                    BinOp::Eq => wrap_cmp(l == r),
                    BinOp::Ne => wrap_cmp(l != r),
                    BinOp::Lt => wrap_cmp(l < r),
                    BinOp::Le => wrap_cmp(l <= r),
                    BinOp::Gt => wrap_cmp(l > r),
                    BinOp::Ge => wrap_cmp(l >= r),
                    _ => None,
                }
            }
        }
        (ConstVal::Bool(l), ConstVal::Bool(r)) => match op {
            BinOp::Eq => wrap_cmp(l == r),
            BinOp::Ne | BinOp::BitXor => wrap_cmp(l != r),
            BinOp::BitAnd => Some(ConstVal::Bool(l && r)),
            BinOp::BitOr => Some(ConstVal::Bool(l || r)),
            _ => None,
        },
        (ConstVal::F32(l), ConstVal::F32(r)) => match op {
            BinOp::Add => Some(ConstVal::F32(l + r)),
            BinOp::Sub => Some(ConstVal::F32(l - r)),
            BinOp::Mul => Some(ConstVal::F32(l * r)),
            BinOp::Div => Some(ConstVal::F32(l / r)),
            BinOp::Eq => wrap_cmp(l == r),
            BinOp::Ne => wrap_cmp(l != r),
            BinOp::Lt => wrap_cmp(l < r),
            BinOp::Le => wrap_cmp(l <= r),
            BinOp::Gt => wrap_cmp(l > r),
            BinOp::Ge => wrap_cmp(l >= r),
            _ => None,
        },
        (ConstVal::F64(l), ConstVal::F64(r)) => match op {
            BinOp::Add => Some(ConstVal::F64(l + r)),
            BinOp::Sub => Some(ConstVal::F64(l - r)),
            BinOp::Mul => Some(ConstVal::F64(l * r)),
            BinOp::Div => Some(ConstVal::F64(l / r)),
            BinOp::Eq => wrap_cmp(l == r),
            BinOp::Ne => wrap_cmp(l != r),
            BinOp::Lt => wrap_cmp(l < r),
            BinOp::Le => wrap_cmp(l <= r),
            BinOp::Gt => wrap_cmp(l > r),
            BinOp::Ge => wrap_cmp(l >= r),
            _ => None,
        },
        _ => None,
    }
}

/// Evaluate a hermetic statement expression or `LetTmp` in an isolated local
/// variable map, returning `None` if any external state, cleanup, or impure
/// operation is touched (guaranteeing **zero side-effect leakage**).
fn try_eval_pure_expr(
    arena: &CirArena,
    types: &CirTypeTable,
    result_expr: ExprId,
) -> Option<ConstVal> {
    struct LocalEvaluator<'a> {
        arena: &'a CirArena,
        types: &'a CirTypeTable,
        locals: FxHashMap<VarId, Option<ConstVal>>,
        fuel: u32,
    }

    impl<'a> LocalEvaluator<'a> {
        fn step(&mut self) -> Option<()> {
            if self.fuel == 0 {
                return None;
            }
            self.fuel -= 1;
            Some(())
        }

        fn exec_stmt(&mut self, sid: StmtId) -> Option<()> {
            self.step()?;
            match self.arena.stmt(sid).kind {
                CirStmtKind::Scope { body, cleanups } => {
                    if !cleanups.is_empty() {
                        return None;
                    }
                    for &s in self.arena.get_stmt_slice(body) {
                        self.exec_stmt(s)?;
                    }
                    Some(())
                }
                CirStmtKind::VarDecl { var, init } => {
                    let vty = self.arena.var(var).ty;
                    if vty.is_known() && self.types.top_quals(vty).is_volatile() {
                        return None;
                    }
                    let val = match init {
                        Some(e) => Some(self.eval_expr(e)?),
                        None => None,
                    };
                    self.locals.insert(var, val);
                    Some(())
                }
                CirStmtKind::Expr(e) => {
                    let _ = self.eval_expr(e)?;
                    Some(())
                }
                CirStmtKind::If {
                    cond,
                    then_branch,
                    else_branch,
                } => {
                    let c = self.eval_expr(cond)?;
                    if c.as_truthy() {
                        self.exec_stmt(then_branch)
                    } else if let Some(eb) = else_branch {
                        self.exec_stmt(eb)
                    } else {
                        Some(())
                    }
                }
                _ => None,
            }
        }

        fn eval_expr(&mut self, eid: ExprId) -> Option<ConstVal> {
            self.step()?;
            if let Some(c) = extract_const_val(self.arena, self.types, eid) {
                return Some(c);
            }
            let e = self.arena.expr(eid);
            if e.ty.is_known() && self.types.top_quals(e.ty).is_volatile() {
                return None;
            }
            match e.kind {
                CirExprKind::VarRef(v) => self.locals.get(&v).and_then(|slot| *slot),
                CirExprKind::ComplexMake { real, imag } => {
                    ConstVal::complex([self.eval_expr(real)?, self.eval_expr(imag)?])
                }
                CirExprKind::Cast {
                    kind,
                    src,
                    target_ty,
                } => {
                    let sv = self.eval_expr(src)?;
                    eval_const_cast(sv, kind, self.types, target_ty)
                }
                CirExprKind::Unary { op, operand } => {
                    let v = self.eval_expr(operand)?;
                    eval_const_unary(op, v)
                }
                CirExprKind::Binary { op, lhs, rhs } => {
                    if op == BinOp::LogicalAnd {
                        let l = self.eval_expr(lhs)?;
                        if !l.as_truthy() {
                            return eval_const_binary(
                                op,
                                ConstVal::Bool(false),
                                ConstVal::Bool(false),
                                self.types,
                                e.ty,
                            );
                        }
                        let r = self.eval_expr(rhs)?;
                        return eval_const_binary(op, l, r, self.types, e.ty);
                    }
                    if op == BinOp::LogicalOr {
                        let l = self.eval_expr(lhs)?;
                        if l.as_truthy() {
                            return eval_const_binary(
                                op,
                                ConstVal::Bool(true),
                                ConstVal::Bool(true),
                                self.types,
                                e.ty,
                            );
                        }
                        let r = self.eval_expr(rhs)?;
                        return eval_const_binary(op, l, r, self.types, e.ty);
                    }
                    let l = self.eval_expr(lhs)?;
                    let r = self.eval_expr(rhs)?;
                    eval_const_binary(op, l, r, self.types, e.ty)
                }
                CirExprKind::Select {
                    cond,
                    then_expr,
                    else_expr,
                } => {
                    let c = self.eval_expr(cond)?;
                    if c.as_truthy() {
                        self.eval_expr(then_expr)
                    } else {
                        self.eval_expr(else_expr)
                    }
                }
                CirExprKind::Assign {
                    op: AssignOp::Assign,
                    lhs,
                    rhs,
                } => {
                    let CirExprKind::VarRef(v) = self.arena.expr(lhs).kind else {
                        return None;
                    };
                    if !self.locals.contains_key(&v) {
                        return None;
                    }
                    let rv = self.eval_expr(rhs)?;
                    self.locals.insert(v, Some(rv));
                    Some(rv)
                }
                CirExprKind::LetTmp {
                    tmp_var,
                    init,
                    body,
                } => {
                    let iv = self.eval_expr(init)?;
                    let previous = self.locals.insert(tmp_var, Some(iv));
                    let result = self.eval_expr(body);
                    if let Some(slot) = previous {
                        self.locals.insert(tmp_var, slot);
                    } else {
                        self.locals.remove(&tmp_var);
                    }
                    result
                }
                CirExprKind::StmtExpr {
                    body,
                    result: Some(res),
                } => {
                    self.exec_stmt(body)?;
                    self.eval_expr(res)
                }
                _ => None,
            }
        }
    }

    let mut ev = LocalEvaluator {
        arena,
        types,
        locals: FxHashMap::default(),
        fuel: 4096,
    };
    ev.eval_expr(result_expr)
}

/// Nanopass 1: Pure algebraic constant folding, `sizeof` / `alignof` / `offsetof` evaluation,
/// and unevaluated / hermetic `StmtExpr` folding with **zero side-effect leakage**.
pub struct ConstFoldPass<'a> {
    pub types: &'a CirTypeTable,
}

impl<'a> ConstFoldPass<'a> {
    pub fn new(types: &'a CirTypeTable) -> Self {
        Self { types }
    }

    fn size_result_ty(&self, expr_ty: CirTypeId) -> CirTypeId {
        if expr_ty.is_known() {
            expr_ty
        } else {
            CirTypeTable::U64
        }
    }
}

impl CirFolder for ConstFoldPass<'_> {
    fn fold_expr(&mut self, arena: &mut CirArena, id: ExprId) -> ExprId {
        let orig = arena.expr(id);

        // 1. Unevaluated `sizeof`, `alignof`, and `offsetof` queries fold straight to integer
        //    constants WITHOUT ever evaluating or leaking side effects from inner expressions
        //    (including `sizeof(i++)` and `sizeof(({ ext_call(); 1; }))`!).
        match orig.kind {
            CirExprKind::SizeOfType(ty) if self.types.is_complete(ty) => {
                let sz = u128::from(self.types.size_of(ty));
                return arena.uint_lit(sz, self.size_result_ty(orig.ty), orig.span);
            }
            CirExprKind::SizeOfExpr(inner) => {
                let inner_ty = arena.expr(inner).ty;
                if inner_ty.is_known() && self.types.is_complete(inner_ty) {
                    let sz = u128::from(self.types.size_of(inner_ty));
                    return arena.uint_lit(sz, self.size_result_ty(orig.ty), orig.span);
                }
                return id;
            }
            CirExprKind::AlignOfType(ty) => {
                let al = u128::from(self.types.align_of(ty));
                return arena.uint_lit(al, self.size_result_ty(orig.ty), orig.span);
            }
            CirExprKind::AlignOfExpr(inner) => {
                let inner_ty = arena.expr(inner).ty;
                if inner_ty.is_known() {
                    let al = u128::from(self.types.align_of(inner_ty));
                    return arena.uint_lit(al, self.size_result_ty(orig.ty), orig.span);
                }
                return id;
            }
            CirExprKind::OffsetOf { record, field_idx } => {
                if let Some(off) = self.types.field_offset(record, field_idx) {
                    return arena.uint_lit(
                        u128::from(off),
                        self.size_result_ty(orig.ty),
                        orig.span,
                    );
                }
                return id;
            }
            _ => {}
        }

        // 2. Fold children bottom-up (preserving unchanged subtrees zero-copy).
        let walked_id = walk_fold_expr(self, arena, id);
        let expr = arena.expr(walked_id);
        if !expr.ty.is_known() {
            return walked_id;
        }

        match expr.kind {
            CirExprKind::Cast {
                kind,
                src,
                target_ty,
            } => {
                if let Some(sv) = extract_const_val(arena, self.types, src)
                    && let Some(folded) = eval_const_cast(sv, kind, self.types, target_ty)
                {
                    return folded.materialize(arena, target_ty, expr.span);
                }
                walked_id
            }
            CirExprKind::Unary { op, operand } => {
                // This also works for x87/binary128. Never discard an impure
                // initializer, even when only the other component is requested.
                if matches!(op, UnaryOp::ComplexReal | UnaryOp::ComplexImag)
                    && let CirExprKind::ComplexMake { real, imag } = arena.expr(operand).kind
                    && matches!(arena.expr(real).kind, CirExprKind::FloatLit(_))
                    && matches!(arena.expr(imag).kind, CirExprKind::FloatLit(_))
                {
                    return if op == UnaryOp::ComplexReal {
                        real
                    } else {
                        imag
                    };
                }
                if let Some(v) = extract_const_val(arena, self.types, operand)
                    && let Some(folded) = eval_const_unary(op, v)
                {
                    return folded.materialize(arena, expr.ty, expr.span);
                }
                walked_id
            }
            CirExprKind::Binary { op, lhs, rhs } => {
                let lc = extract_const_val(arena, self.types, lhs);
                let rc = extract_const_val(arena, self.types, rhs);

                // Short-circuit `&&` and `||`: dead RHS is NEVER evaluated in C/C++, so folding
                // `false && side_effect()` -> `false` and `true || side_effect()` -> `true` is exact!
                if op == BinOp::LogicalAnd
                    && let Some(lv) = lc
                    && !lv.as_truthy()
                {
                    return eval_const_binary(
                        op,
                        ConstVal::Bool(false),
                        ConstVal::Bool(false),
                        self.types,
                        expr.ty,
                    )
                    .unwrap()
                    .materialize(arena, expr.ty, expr.span);
                }
                if op == BinOp::LogicalOr
                    && let Some(lv) = lc
                    && lv.as_truthy()
                {
                    return eval_const_binary(
                        op,
                        ConstVal::Bool(true),
                        ConstVal::Bool(true),
                        self.types,
                        expr.ty,
                    )
                    .unwrap()
                    .materialize(arena, expr.ty, expr.span);
                }

                // Comma operator `(pure_const, rhs) -> rhs` ONLY when `lhs` has zero side effects!
                if op == BinOp::Comma && !expr_has_side_effects(arena, self.types, lhs) {
                    return rhs;
                }

                if let (Some(lv), Some(rv)) = (lc, rc)
                    && let Some(folded) = eval_const_binary(op, lv, rv, self.types, expr.ty)
                {
                    return folded.materialize(arena, expr.ty, expr.span);
                }

                // Side-effect-safe integer algebraic identities.
                let is_int_zero = |c: Option<ConstVal>| {
                    matches!(c, Some(ConstVal::Int { raw: 0, .. }))
                };
                let is_int_one = |c: Option<ConstVal>| {
                    matches!(c, Some(ConstVal::Int { raw: 1, .. }))
                };

                if arena.expr(lhs).ty == expr.ty && arena.expr(rhs).ty == expr.ty {
                    match op {
                        BinOp::Add | BinOp::BitOr | BinOp::BitXor if is_int_zero(rc) => return lhs,
                        BinOp::Add | BinOp::BitOr | BinOp::BitXor if is_int_zero(lc) => return rhs,
                        BinOp::Sub if is_int_zero(rc) => return lhs,
                        BinOp::Mul if is_int_one(rc) => return lhs,
                        BinOp::Mul if is_int_one(lc) => return rhs,
                        // `x * 0 -> 0` and `x & 0 -> 0` ONLY when the discarded operand is pure!
                        BinOp::Mul | BinOp::BitAnd
                            if is_int_zero(rc) && !expr_has_side_effects(arena, self.types, lhs) =>
                        {
                            return rhs;
                        }
                        BinOp::Mul | BinOp::BitAnd
                            if is_int_zero(lc) && !expr_has_side_effects(arena, self.types, rhs) =>
                        {
                            return lhs;
                        }
                        _ => {}
                    }
                }

                walked_id
            }
            CirExprKind::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                // Short-circuit ternary `cond ? a : b`: the unselected branch is unevaluated at runtime.
                if let Some(cv) = extract_const_val(arena, self.types, cond) {
                    return if cv.as_truthy() { then_expr } else { else_expr };
                }
                walked_id
            }
            CirExprKind::StmtExpr {
                result: Some(_), ..
            }
            | CirExprKind::LetTmp { .. }
                if expr.value_cat == ValueCat::PRValue =>
            {
                if let Some(cv) = try_eval_pure_expr(arena, self.types, walked_id) {
                    return cv.materialize(arena, expr.ty, expr.span);
                }
                walked_id
            }
            _ => walked_id,
        }
    }
}

/// Owned [`Nanopass`] wrapper around [`ConstFoldPass`].
#[derive(Default)]
pub struct OwnedConstFoldPass;

impl Nanopass for OwnedConstFoldPass {
    fn isolated_runner(&self) -> Option<crate::nanopass::IsolatedRunner<'_>> {
        Some(Box::new(|arena, types| Self.run_module(arena, types)))
    }

    fn name(&self) -> &'static str {
        "cir-const-fold"
    }

    fn run_module(&mut self, arena: &mut CirArena, types: &mut CirTypeTable) {
        ConstFoldPass::new(types).fold_module(arena);
    }
}

// ================================================================================================
// Nanopass 2: `DesugarCompoundOpPass`
// ================================================================================================

/// Load a scalar glvalue once. Array/function decay belongs to checking.
fn ensure_rvalue(types: &CirTypeTable, arena: &mut CirArena, id: ExprId) -> ExprId {
    let e = arena.expr(id);
    if !e.value_cat.is_glvalue() {
        return id;
    }
    let target_ty = types.non_ref_unqualified(e.ty);
    arena.prvalue(
        CirExprKind::Cast {
            kind: CastKind::LValueToRValue,
            src: id,
            target_ty,
        },
        target_ty,
        e.span,
    )
}

/// A bitfield itself has no address. For `->` load the pointer; for `.`
/// form the address of the containing object in its original address space.
fn object_address(
    types: &mut CirTypeTable,
    arena: &mut CirArena,
    object: ExprId,
    arrow: bool,
    span: Span,
) -> ExprId {
    if arrow {
        return ensure_rvalue(types, arena, object);
    }
    let ptr_ty = object_pointer_type(types, arena, object);
    arena.prvalue(
        CirExprKind::Unary {
            op: UnaryOp::AddrOf,
            operand: object,
        },
        ptr_ty,
        span,
    )
}

/// Nanopass 2: Desugars all compound assignments (`a += b`, `a <<= b`, ...) and pre/post
/// increment/decrement (`++a`, `--a`, `a++`, `a--`) — including **bitfield** and **vector-lane**
/// lvalues — into canonical load-compute-store `CIR` evaluating `a`'s address (and lane index)
/// **once** via [`CirExprKind::LetTmp`]. It also expands complex operators,
/// including those introduced by `op=`, to projections and scalar arithmetic.
pub struct DesugarCompoundOpPass<'a> {
    pub types: &'a mut CirTypeTable,
}

impl<'a> DesugarCompoundOpPass<'a> {
    pub fn new(types: &'a mut CirTypeTable) -> Self {
        Self { types }
    }

    pub fn run_expr(&mut self, arena: &mut CirArena, id: ExprId) -> ExprId {
        run_mapper_expr(self, arena, id)
    }

    pub fn run_stmt(&mut self, arena: &mut CirArena, id: StmtId) -> StmtId {
        run_mapper_stmt(self, arena, id)
    }

    pub fn run_module(&mut self, arena: &mut CirArena) {
        run_mapper_module(self, arena);
    }

    fn scalar_cast(
        &self,
        arena: &mut CirArena,
        src: ExprId,
        dst_ty: CirTypeId,
        span: Span,
    ) -> ExprId {
        let dst = self.types.non_ref_unqualified(dst_ty);
        convert_arithmetic(self.types, arena, src, dst, span).unwrap_or_else(|| {
            arena.prvalue(
                CirExprKind::Cast {
                    kind: CastKind::BitCast,
                    src,
                    target_ty: dst,
                },
                dst,
                span,
            )
        })
    }

    /// Only project the saved prvalue. In particular, neither a volatile
    /// complex load nor a function call may be repeated for the second part.
    fn save_complex(
        &self,
        arena: &mut CirArena,
        value: ExprId,
        span: Span,
    ) -> (VarId, [ExprId; 2]) {
        let ty = self.types.non_ref_unqualified(arena.expr(value).ty);
        let elem = self.types.complex_element_ty(ty).unwrap();
        let tmp = arena.fresh_temp_var("complex", ty, span);
        let operand = arena.temp_value(tmp, span);
        let parts = [UnaryOp::ComplexReal, UnaryOp::ComplexImag]
            .map(|op| arena.prvalue(CirExprKind::Unary { op, operand }, elem, span));
        (tmp, parts)
    }

    /// Scalar max(|c|, |d|) for division. Use real arithmetic rather than
    /// narrowing a long double through a host-sized `fabs` builtin.
    fn max_abs(arena: &mut CirArena, [c, d]: [ExprId; 2], elem: CirTypeId, span: Span) -> ExprId {
        let zero = arena.prvalue(CirExprKind::FloatLit(0), elem, span);
        let [x, y] = [c, d].map(|v| {
            let cond = arena.prvalue(
                CirExprKind::Binary {
                    op: BinOp::Lt,
                    lhs: v,
                    rhs: zero,
                },
                CirTypeTable::BOOL,
                span,
            );
            let neg = arena.prvalue(
                CirExprKind::Unary {
                    op: UnaryOp::Neg,
                    operand: v,
                },
                elem,
                span,
            );
            arena.prvalue(
                CirExprKind::Select {
                    cond,
                    then_expr: neg,
                    else_expr: v,
                },
                elem,
                span,
            )
        });
        let cond = arena.prvalue(
            CirExprKind::Binary {
                op: BinOp::Gt,
                lhs: x,
                rhs: y,
            },
            CirTypeTable::BOOL,
            span,
        );
        arena.prvalue(
            CirExprKind::Select {
                cond,
                then_expr: x,
                else_expr: y,
            },
            elem,
            span,
        )
    }

    fn complex_binary(
        &self,
        arena: &mut CirArena,
        op: BinOp,
        lhs: ExprId,
        rhs: ExprId,
        result: CirTypeId,
        span: Span,
    ) -> ExprId {
        let (lt, l) = self.save_complex(arena, lhs, span);
        let (rt, r) = self.save_complex(arena, rhs, span);
        let elem = arena.expr(l[0]).ty;
        let body = if matches!(op, BinOp::Eq | BinOp::Ne) {
            // Both operands are evaluated before either short-circuit test.
            let [real, imag] = [0, 1].map(|i| {
                let cmp = arena.prvalue(
                    CirExprKind::Binary {
                        op,
                        lhs: l[i],
                        rhs: r[i],
                    },
                    result,
                    span,
                );
                self.scalar_cast(arena, cmp, CirTypeTable::BOOL, span)
            });
            let op = if op == BinOp::Eq {
                BinOp::LogicalAnd
            } else {
                BinOp::LogicalOr
            };
            arena.prvalue(
                CirExprKind::Binary {
                    op,
                    lhs: real,
                    rhs: imag,
                },
                result,
                span,
            )
        } else {
            let scale = (op == BinOp::Div).then(|| {
                let divisor = Self::max_abs(arena, r, elem, span);
                let m_tmp = arena.fresh_temp_var("complex_scale", elem, span);
                let m = arena.temp_value(m_tmp, span);
                // Match eval_const_binary: leave headroom only if an addition
                // could overflow. For an axis divisor each sum has just one
                // nonzero term. Even dividing by 1+i0 can otherwise round a
                // subnormal component to zero before multiplying back by 4.
                let [one, two, four] = [1, 2, 4].map(|v| {
                    let i = arena.int_lit(v, CirTypeTable::I32, span);
                    self.scalar_cast(arena, i, elem, span)
                });
                let numerator = Self::max_abs(arena, l, elem, span);
                // MAX/2: decrement the largest finite exponent by one,
                // retaining every significand bit (including the x87 integer bit).
                let half_max = match elem {
                    CirTypeTable::F16 => 0x77ff,
                    CirTypeTable::F32 => u128::from((f32::MAX / 2.0).to_bits()),
                    CirTypeTable::F64 => u128::from((f64::MAX / 2.0).to_bits()),
                    CirTypeTable::F80_X87 => 0x7ffd_ffff_ffff_ffff_ffff,
                    CirTypeTable::F128 => 0x7ffd_ffff_ffff_ffff_ffff_ffff_ffff_ffff,
                    _ => unreachable!("validated complex element"),
                };
                let half_max = arena.prvalue(CirExprKind::FloatLit(half_max), elem, span);
                let zero = arena.prvalue(CirExprKind::FloatLit(0), elem, span);
                let mut binary = |op, lhs, rhs, ty| {
                    arena.prvalue(CirExprKind::Binary { op, lhs, rhs }, ty, span)
                };
                let boolean = CirTypeTable::BOOL;
                let [c, d] = r.map(|v| binary(BinOp::Ne, v, zero, boolean));
                let both = binary(BinOp::LogicalAnd, c, d, boolean);
                let small = binary(BinOp::Lt, m, two, boolean);
                let check = binary(BinOp::LogicalAnd, both, small, boolean);
                // Short circuit m >= 2 so computing the bound cannot overflow.
                let bound = binary(BinOp::Mul, m, half_max, elem);
                let large = binary(BinOp::Lt, bound, numerator, boolean);
                let cond = binary(BinOp::LogicalAnd, check, large, boolean);
                let headroom = arena.prvalue(
                    CirExprKind::Select {
                        cond,
                        then_expr: four,
                        else_expr: one,
                    },
                    elem,
                    span,
                );
                let h_tmp = arena.fresh_temp_var("complex_headroom", elem, span);
                (
                    (m_tmp, divisor),
                    (h_tmp, headroom),
                    (m, arena.temp_value(h_tmp, span)),
                )
            });
            let [real, imag] =
                complex_arithmetic(op, l, r, scale.map(|(_, _, v)| v), |op, lhs, rhs| {
                    Some(arena.prvalue(CirExprKind::Binary { op, lhs, rhs }, elem, span))
                })
                .expect("checked complex arithmetic");
            let make = arena.prvalue(CirExprKind::ComplexMake { real, imag }, result, span);
            if let Some(((m, divisor), (h, headroom), _)) = scale {
                let body = arena.let_tmp(h, headroom, make, span);
                arena.let_tmp(m, divisor, body, span)
            } else {
                make
            }
        };
        let body = arena.let_tmp(rt, rhs, body, span);
        arena.let_tmp(lt, lhs, body, span)
    }

    fn build_updated_value(
        &mut self,
        arena: &mut CirArena,
        bin_op: BinOp,
        old_rval: ExprId,
        rhs_rval: ExprId,
        lhs: ExprId,
        span: Span,
    ) -> ExprId {
        let lhs_u = self.types.non_ref_unqualified(arena.expr(old_rval).ty);
        let rhs_u = self.types.non_ref_unqualified(arena.expr(rhs_rval).ty);

        if self.types.is_pointer(lhs_u) {
            return arena.push_expr(CirExpr {
                kind: CirExprKind::Binary {
                    op: bin_op,
                    lhs: old_rval,
                    rhs: rhs_rval,
                },
                ty: lhs_u,
                value_cat: ValueCat::PRValue,
                span,
            });
        }

        if let CirType::Vector { elem, .. } = *self.types.get(lhs_u) {
            let rhs_vec = if self.types.is_vector(rhs_u) {
                rhs_rval
            } else {
                let elem_val = self.scalar_cast(arena, rhs_rval, elem, span);
                arena.push_expr(CirExpr {
                    kind: CirExprKind::Cast {
                        kind: CastKind::VectorSplat,
                        src: elem_val,
                        target_ty: lhs_u,
                    },
                    ty: lhs_u,
                    value_cat: ValueCat::PRValue,
                    span,
                })
            };
            return arena.push_expr(CirExpr {
                kind: CirExprKind::Binary {
                    op: bin_op,
                    lhs: old_rval,
                    rhs: rhs_vec,
                },
                ty: lhs_u,
                value_cat: ValueCat::PRValue,
                span,
            });
        }

        let lp = promoted_expr_type(self.types, arena, lhs, lhs_u);
        let rp = promoted_expr_type(self.types, arena, rhs_rval, rhs_u);
        let comp_ty = common_arithmetic_type(self.types, lp, rp, bin_op).unwrap_or(lp);
        let lhs_conv = self.scalar_cast(arena, old_rval, comp_ty, span);
        let rhs_conv = if matches!(bin_op, BinOp::Shl | BinOp::Shr) {
            self.scalar_cast(arena, rhs_rval, rp, span)
        } else {
            self.scalar_cast(arena, rhs_rval, comp_ty, span)
        };
        let computed = if self.types.is_complex(comp_ty) {
            self.complex_binary(arena, bin_op, lhs_conv, rhs_conv, comp_ty, span)
        } else {
            arena.prvalue(
                CirExprKind::Binary {
                    op: bin_op,
                    lhs: lhs_conv,
                    rhs: rhs_conv,
                },
                comp_ty,
                span,
            )
        };
        self.scalar_cast(arena, computed, lhs_u, span)
    }

    fn unit_delta(&mut self, arena: &mut CirArena, lhs_ty: CirTypeId, span: Span) -> ExprId {
        let u = self.types.non_ref_unqualified(lhs_ty);
        match *self.types.get(u) {
            CirType::Float {
                bits: 32,
                format: FloatFormat::Ieee,
            } => arena.f32_lit(1.0, span),
            CirType::Float {
                bits: 64,
                format: FloatFormat::Ieee,
            } => arena.f64_lit(1.0, span),
            CirType::Vector { elem, .. } => {
                let one_elem = self.unit_delta(arena, elem, span);
                arena.push_expr(CirExpr {
                    kind: CirExprKind::Cast {
                        kind: CastKind::VectorSplat,
                        src: one_elem,
                        target_ty: u,
                    },
                    ty: u,
                    value_cat: ValueCat::PRValue,
                    span,
                })
            }
            CirType::Ptr { .. } => arena.int_lit(1, CirTypeTable::I64, span),
            _ => arena.int_lit(1, CirTypeTable::I32, span),
        }
    }

    /// Ordinary and bitfield updates have identical sequencing. Bind the
    /// containing object, not the (non-addressable) bitfield, in the latter case.
    fn desugar_addressable_update(
        &mut self,
        arena: &mut CirArena,
        lhs: ExprId,
        bin_op: BinOp,
        rhs_rval: ExprId,
        is_post: bool,
        result: CirExpr,
    ) -> ExprId {
        let span = result.span;
        let lhs_expr = arena.expr(lhs);
        let object_ty = if lhs_expr.ty.is_known() {
            lhs_expr.ty
        } else {
            result.ty
        };
        let lhs_ty = self.types.non_ref_unqualified(object_ty);
        let (object, arrow, field) = match lhs_expr.kind {
            CirExprKind::BitfieldAccess {
                base,
                is_arrow,
                record,
                bitfield_idx,
            } => (base, is_arrow, Some((record, bitfield_idx))),
            _ => (lhs, false, None),
        };
        let addr_init = object_address(self.types, arena, object, arrow, span);
        let ptr_ty = arena.expr(addr_init).ty;
        let ptr_tmp = arena.fresh_temp_var("lv_ptr", ptr_ty, span);
        let ptr = arena.temp_value(ptr_tmp, span);
        let lv = arena.push_expr(CirExpr {
            kind: match field {
                Some((record, bitfield_idx)) => CirExprKind::BitfieldAccess {
                    base: ptr,
                    record,
                    bitfield_idx,
                    is_arrow: true,
                },
                None => CirExprKind::Unary {
                    op: UnaryOp::Deref,
                    operand: ptr,
                },
            },
            ty: object_ty,
            value_cat: ValueCat::LValue,
            span,
        });
        let normalize = |pass: &mut Self, arena: &mut CirArena, value| match field {
            Some((record, index)) => {
                let Some(bf) = pass
                    .types
                    .record_layout(record)
                    .and_then(|l| l.bitfields.get(index as usize))
                else {
                    return value;
                };
                bitfield::normalize(pass.types, arena, value, bf, span)
            }
            None => value,
        };
        let loaded = ensure_rvalue(self.types, arena, lv);
        let old = normalize(self, arena, loaded);
        // Snapshot only after truncation/sign extension, before either the store
        // or the computation. Both consumers use the same single load.
        let old_tmp = is_post.then(|| arena.fresh_temp_var("post_old", lhs_ty, span));
        let input = old_tmp.map_or(old, |tmp| arena.temp_value(tmp, span));
        let computed = self.build_updated_value(arena, bin_op, input, rhs_rval, lhs, span);
        let new = normalize(self, arena, computed);
        let store = arena.push_expr(CirExpr {
            kind: CirExprKind::Assign {
                op: AssignOp::Assign,
                lhs: lv,
                rhs: new,
            },
            ..result
        });
        let body = if let Some(tmp_var) = old_tmp {
            let saved = arena.temp_value(tmp_var, span);
            let comma = arena.push_expr(CirExpr {
                kind: CirExprKind::Binary {
                    op: BinOp::Comma,
                    lhs: store,
                    rhs: saved,
                },
                ..result
            });
            arena.push_expr(CirExpr {
                kind: CirExprKind::LetTmp {
                    tmp_var,
                    init: old,
                    body: comma,
                },
                ..result
            })
        } else {
            // Assignment yields the stored value in C, the modified lvalue in C++.
            store
        };
        arena.push_expr(CirExpr {
            kind: CirExprKind::LetTmp {
                tmp_var: ptr_tmp,
                init: addr_init,
                body,
            },
            ..result
        })
    }

    fn desugar_lvalue_update(
        &mut self,
        arena: &mut CirArena,
        lhs: ExprId,
        bin_op: BinOp,
        rhs_rval: ExprId,
        is_post: bool,
        result: CirExpr,
    ) -> ExprId {
        let span = result.span;
        let lhs_expr = arena.expr(lhs);
        let lhs_ty = self.types.non_ref_unqualified(if lhs_expr.ty.is_known() {
            lhs_expr.ty
        } else {
            result.ty
        });

        match lhs_expr.kind {
            // SIMD vector-lane lvalue (`vec[idx]`) — bind BOTH `&vec` and `idx` once,
            // then perform functional lane update `*vec_ptr = VectorInsertLane(*vec_ptr, idx_tmp, new_val)`.
            CirExprKind::VectorSubscript {
                vec_expr,
                lane_index,
            } => {
                let vec_ty = self.types.non_ref_unqualified(arena.expr(vec_expr).ty);
                let vec_ptr_ty = self.types.intern_ptr(vec_ty);
                let idx_rval_init = ensure_rvalue(self.types, arena, lane_index);
                let idx_ty = self.types.non_ref_unqualified(arena.expr(idx_rval_init).ty);

                let addr_init = arena.push_expr(CirExpr {
                    kind: CirExprKind::Unary {
                        op: UnaryOp::AddrOf,
                        operand: vec_expr,
                    },
                    ty: vec_ptr_ty,
                    value_cat: ValueCat::PRValue,
                    span,
                });

                let vec_ptr_tmp = arena.fresh_temp_var("vec_ptr", vec_ptr_ty, span);
                let idx_tmp = arena.fresh_temp_var("lane_idx", idx_ty, span);

                let deref_vec_lv = |ar: &mut CirArena| -> ExprId {
                    let pr = ar.temp_value(vec_ptr_tmp, span);
                    ar.push_expr(CirExpr {
                        kind: CirExprKind::Unary {
                            op: UnaryOp::Deref,
                            operand: pr,
                        },
                        ty: vec_ty,
                        value_cat: ValueCat::LValue,
                        span,
                    })
                };

                let vec_lv_1 = deref_vec_lv(arena);
                let idx_rv_1 = arena.temp_value(idx_tmp, span);
                let lane_lv = arena.push_expr(CirExpr {
                    kind: CirExprKind::VectorSubscript {
                        vec_expr: vec_lv_1,
                        lane_index: idx_rv_1,
                    },
                    ty: lhs_ty,
                    value_cat: ValueCat::LValue,
                    span,
                });
                let old_lane_rv = ensure_rvalue(self.types, arena, lane_lv);
                let old_tmp = arena.fresh_temp_var("lane_old", lhs_ty, span);

                let old_tmp_rv1 = arena.temp_value(old_tmp, span);
                let computed_new =
                    self.build_updated_value(arena, bin_op, old_tmp_rv1, rhs_rval, lhs, span);
                let new_tmp = arena.fresh_temp_var("lane_new", lhs_ty, span);

                let vec_lv_read = deref_vec_lv(arena);
                let vec_rv_read = ensure_rvalue(self.types, arena, vec_lv_read);
                let idx_rv_2 = arena.temp_value(idx_tmp, span);
                let new_tmp_rv1 = arena.temp_value(new_tmp, span);
                let inserted_vec = arena.push_expr(CirExpr {
                    kind: CirExprKind::VectorInsertLane {
                        vec_expr: vec_rv_read,
                        lane_index: idx_rv_2,
                        value: new_tmp_rv1,
                    },
                    ty: vec_ty,
                    value_cat: ValueCat::PRValue,
                    span,
                });
                let vec_lv_write = deref_vec_lv(arena);
                let vec_store = arena.push_expr(CirExpr {
                    kind: CirExprKind::Assign {
                        op: AssignOp::Assign,
                        lhs: vec_lv_write,
                        rhs: inserted_vec,
                    },
                    ty: vec_ty,
                    value_cat: ValueCat::PRValue,
                    span,
                });

                let yielded = if is_post {
                    arena.temp_value(old_tmp, span)
                } else if result.value_cat.is_glvalue() {
                    lane_lv
                } else {
                    arena.temp_value(new_tmp, span)
                };
                let comma = arena.push_expr(CirExpr {
                    kind: CirExprKind::Binary {
                        op: BinOp::Comma,
                        lhs: vec_store,
                        rhs: yielded,
                    },
                    ..result
                });
                let let_new = arena.push_expr(CirExpr {
                    kind: CirExprKind::LetTmp {
                        tmp_var: new_tmp,
                        init: computed_new,
                        body: comma,
                    },
                    ..result
                });
                let let_old = arena.push_expr(CirExpr {
                    kind: CirExprKind::LetTmp {
                        tmp_var: old_tmp,
                        init: old_lane_rv,
                        body: let_new,
                    },
                    ..result
                });
                let let_idx = arena.push_expr(CirExpr {
                    kind: CirExprKind::LetTmp {
                        tmp_var: idx_tmp,
                        init: idx_rval_init,
                        body: let_old,
                    },
                    ..result
                });
                arena.push_expr(CirExpr {
                    kind: CirExprKind::LetTmp {
                        tmp_var: vec_ptr_tmp,
                        init: addr_init,
                        body: let_idx,
                    },
                    ..result
                })
            }

            _ => self.desugar_addressable_update(arena, lhs, bin_op, rhs_rval, is_post, result),
        }
    }
}

impl CirMapper for DesugarCompoundOpPass<'_> {
    fn map_expr(&mut self, arena: &mut CirArena, id: ExprId) -> ExprId {
        let expr = arena.expr(id);
        match expr.kind {
            CirExprKind::Binary { op, lhs, rhs }
                if matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Eq | BinOp::Ne
                ) && arena.expr(lhs).ty.is_known()
                    && self.types.is_complex(arena.expr(lhs).ty)
                    && arena.expr(lhs).ty == arena.expr(rhs).ty =>
            {
                self.complex_binary(arena, op, lhs, rhs, expr.ty, expr.span)
            }
            CirExprKind::Unary {
                op: op @ (UnaryOp::Plus | UnaryOp::Neg | UnaryOp::ComplexConj),
                operand,
            } if expr.ty.is_known() && self.types.is_complex(expr.ty) => {
                if op == UnaryOp::Plus {
                    return ensure_rvalue(self.types, arena, operand);
                }
                let (tmp, [mut real, imag]) = self.save_complex(arena, operand, expr.span);
                let elem = arena.expr(real).ty;
                let neg = |ar: &mut CirArena, operand| {
                    ar.prvalue(
                        CirExprKind::Unary {
                            op: UnaryOp::Neg,
                            operand,
                        },
                        elem,
                        expr.span,
                    )
                };
                if op == UnaryOp::Neg {
                    real = neg(arena, real);
                }
                let imag = neg(arena, imag);
                let body =
                    arena.prvalue(CirExprKind::ComplexMake { real, imag }, expr.ty, expr.span);
                arena.let_tmp(tmp, operand, body, expr.span)
            }
            CirExprKind::Assign { op, lhs, rhs } => {
                let Some(bin_op) = op.compound_bin_op() else {
                    return id;
                };
                let rhs_rv = ensure_rvalue(self.types, arena, rhs);
                self.desugar_lvalue_update(arena, lhs, bin_op, rhs_rv, false, expr)
            }
            CirExprKind::Unary {
                op:
                    op @ (UnaryOp::PreInc | UnaryOp::PreDec | UnaryOp::PostInc | UnaryOp::PostDec),
                operand,
            } => {
                let bin_op = match op {
                    UnaryOp::PreInc | UnaryOp::PostInc => BinOp::Add,
                    UnaryOp::PreDec | UnaryOp::PostDec => BinOp::Sub,
                    _ => unreachable!(),
                };
                let is_post = matches!(op, UnaryOp::PostInc | UnaryOp::PostDec);
                let lhs_ty = if arena.expr(operand).ty.is_known() {
                    arena.expr(operand).ty
                } else {
                    expr.ty
                };
                let one = self.unit_delta(arena, lhs_ty, expr.span);
                self.desugar_lvalue_update(arena, operand, bin_op, one, is_post, expr)
            }
            _ => id,
        }
    }
}

/// Owned [`Nanopass`] wrapper around [`DesugarCompoundOpPass`].
#[derive(Default)]
pub struct OwnedDesugarCompoundOpPass;

impl Nanopass for OwnedDesugarCompoundOpPass {
    fn isolated_runner(&self) -> Option<crate::nanopass::IsolatedRunner<'_>> {
        Some(Box::new(|arena, types| Self.run_module(arena, types)))
    }

    fn name(&self) -> &'static str {
        "cir-desugar-compound-op"
    }

    fn run_module(&mut self, arena: &mut CirArena, types: &mut CirTypeTable) {
        DesugarCompoundOpPass::new(types).run_module(arena);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialect::{CirVar, ExecSpace, Linkage};
    use crate::types::{AddrSpace, FuncSig, RecordMemberSpec, RecordSpec};

    #[test]
    fn zero_copy_subtree_and_slice_sharing_when_unchanged() {
        let mut arena = CirArena::new();
        let span = Span::DUMMY;
        let a = arena.int_lit(10, CirTypeTable::I32, span);
        let b = arena.int_lit(20, CirTypeTable::I32, span);
        let var_nm = arena.intern_str("x");
        let x_var = arena.push_var(CirVar {
            name: var_nm,
            ty: CirTypeTable::I32,
            addr_space: AddrSpace::Default,
            is_param: true,
            is_temporary: false,
            align_override: None,
            span,
        });
        let x_ref = arena.push_expr(CirExpr {
            kind: CirExprKind::VarRef(x_var),
            ty: CirTypeTable::I32,
            value_cat: ValueCat::LValue,
            span,
        });
        let sum = arena.push_expr(CirExpr {
            kind: CirExprKind::Binary {
                op: BinOp::Add,
                lhs: x_ref,
                rhs: a,
            },
            ty: CirTypeTable::I32,
            value_cat: ValueCat::PRValue,
            span,
        });
        let s1 = arena.push_stmt(CirStmtKind::Expr(sum), span);
        let s2 = arena.push_stmt(CirStmtKind::Return(Some(b)), span);
        let body = arena.push_stmt_slice(&[s1, s2]);
        let scope = arena.push_stmt(
            CirStmtKind::Scope {
                body,
                cleanups: CleanupSlice::EMPTY,
            },
            span,
        );

        let expr_len_before = arena.exprs.len();
        let stmt_len_before = arena.stmts.len();
        let list_len_before = arena.stmt_lists.len();

        struct NoOpMapper;
        impl CirMapper for NoOpMapper {}

        let mapped_scope = run_mapper_stmt(&mut NoOpMapper, &mut arena, scope);
        assert_eq!(mapped_scope, scope);
        assert_eq!(arena.exprs.len(), expr_len_before);
        assert_eq!(arena.stmts.len(), stmt_len_before);
        assert_eq!(arena.stmt_lists.len(), list_len_before);
    }

    #[test]
    fn const_fold_arithmetic_sizeof_offsetof_and_stmt_expr_zero_leakage() {
        let mut types = CirTypeTable::default();
        let (rec_id, rec_ty) = types
            .register_record(RecordSpec::c_struct(
                Some("Pair"),
                vec![
                    RecordMemberSpec::field("tag", CirTypeTable::U8),
                    RecordMemberSpec::field("val", CirTypeTable::I64),
                ],
            ))
            .unwrap();

        let mut arena = CirArena::new();
        let span = Span::DUMMY;

        // Impure extern function `int side_effect(void);`
        let fn_sig = types.intern_func_sig(FuncSig {
            ret_ty: CirTypeTable::I32,
            params: vec![],
            is_variadic: false,
        });
        let fn_ty = types.intern(CirType::Func(fn_sig));
        let fn_nm = arena.intern_str("side_effect");
        let fn_decl = arena.push_decl(CirDecl::Function {
            name: fn_nm,
            sig: fn_sig,
            func_ty: fn_ty,
            params: vec![],
            body: None,
            exec_space: ExecSpace::Host,
            linkage: Linkage::External,
            span,
        });
        let callee = arena.push_expr(CirExpr {
            kind: CirExprKind::GlobalRef(fn_decl),
            ty: fn_ty,
            value_cat: ValueCat::LValue,
            span,
        });
        let call_expr = arena.push_expr(CirExpr {
            kind: CirExprKind::Call {
                callee,
                args: ExprSlice::EMPTY,
            },
            ty: CirTypeTable::I32,
            value_cat: ValueCat::PRValue,
            span,
        });

        // 1. `side_effect() * 0` MUST NOT fold to `0` (would drop side effect!).
        let zero = arena.int_lit(0, CirTypeTable::I32, span);
        let impure_mul_zero = arena.push_expr(CirExpr {
            kind: CirExprKind::Binary {
                op: BinOp::Mul,
                lhs: call_expr,
                rhs: zero,
            },
            ty: CirTypeTable::I32,
            value_cat: ValueCat::PRValue,
            span,
        });
        let mut folder = ConstFoldPass::new(&types);
        let folded_impure = folder.fold_expr(&mut arena, impure_mul_zero);
        assert_eq!(folded_impure, impure_mul_zero);

        // 2. `sizeof(({ side_effect(); Pair; }))` MUST fold to `16` with ZERO side-effect leakage!
        let call_stmt = arena.push_stmt(CirStmtKind::Expr(call_expr), span);
        let dummy_pair_var_nm = arena.intern_str("p");
        let dummy_pair_var = arena.push_var(CirVar {
            name: dummy_pair_var_nm,
            ty: rec_ty,
            addr_space: AddrSpace::Default,
            is_param: false,
            is_temporary: false,
            align_override: None,
            span,
        });
        let pair_ref = arena.push_expr(CirExpr {
            kind: CirExprKind::VarRef(dummy_pair_var),
            ty: rec_ty,
            value_cat: ValueCat::LValue,
            span,
        });
        let se_body = arena.push_stmt_slice(&[call_stmt]);
        let se_scope = arena.push_stmt(
            CirStmtKind::Scope {
                body: se_body,
                cleanups: CleanupSlice::EMPTY,
            },
            span,
        );
        let impure_stmt_expr = arena.push_expr(CirExpr {
            kind: CirExprKind::StmtExpr {
                body: se_scope,
                result: Some(pair_ref),
            },
            ty: rec_ty,
            value_cat: ValueCat::PRValue,
            span,
        });
        let sizeof_se = arena.push_expr(CirExpr {
            kind: CirExprKind::SizeOfExpr(impure_stmt_expr),
            ty: CirTypeTable::U64,
            value_cat: ValueCat::PRValue,
            span,
        });
        let folded_sizeof = folder.fold_expr(&mut arena, sizeof_se);
        assert_eq!(arena.expr(folded_sizeof).kind, CirExprKind::IntLit(16));
        assert!(!expr_has_side_effects(&arena, &types, folded_sizeof));

        // 3. `offsetof(Pair, val)` folds to `8`.
        let off_expr = arena.push_expr(CirExpr {
            kind: CirExprKind::OffsetOf {
                record: rec_id,
                field_idx: 1,
            },
            ty: CirTypeTable::U64,
            value_cat: ValueCat::PRValue,
            span,
        });
        let folded_off = folder.fold_expr(&mut arena, off_expr);
        assert_eq!(arena.expr(folded_off).kind, CirExprKind::IntLit(8));

        // 4. Hermetic local GNU `StmtExpr`: `({ int a = 6; int b = a * 7; b; })` -> `42`!
        let a_nm = arena.intern_str("a");
        let a_var = arena.push_var(CirVar {
            name: a_nm,
            ty: CirTypeTable::I32,
            addr_space: AddrSpace::Default,
            is_param: false,
            is_temporary: false,
            align_override: None,
            span,
        });
        let b_nm = arena.intern_str("b");
        let b_var = arena.push_var(CirVar {
            name: b_nm,
            ty: CirTypeTable::I32,
            addr_space: AddrSpace::Default,
            is_param: false,
            is_temporary: false,
            align_override: None,
            span,
        });
        let lit6 = arena.int_lit(6, CirTypeTable::I32, span);
        let lit7 = arena.int_lit(7, CirTypeTable::I32, span);
        let decl_a = arena.push_stmt(
            CirStmtKind::VarDecl {
                var: a_var,
                init: Some(lit6),
            },
            span,
        );
        let a_lv = arena.push_expr(CirExpr {
            kind: CirExprKind::VarRef(a_var),
            ty: CirTypeTable::I32,
            value_cat: ValueCat::LValue,
            span,
        });
        let a_rv = arena.push_expr(CirExpr {
            kind: CirExprKind::Cast {
                kind: CastKind::LValueToRValue,
                src: a_lv,
                target_ty: CirTypeTable::I32,
            },
            ty: CirTypeTable::I32,
            value_cat: ValueCat::PRValue,
            span,
        });
        let mul_ab = arena.push_expr(CirExpr {
            kind: CirExprKind::Binary {
                op: BinOp::Mul,
                lhs: a_rv,
                rhs: lit7,
            },
            ty: CirTypeTable::I32,
            value_cat: ValueCat::PRValue,
            span,
        });
        let decl_b = arena.push_stmt(
            CirStmtKind::VarDecl {
                var: b_var,
                init: Some(mul_ab),
            },
            span,
        );
        let b_lv = arena.push_expr(CirExpr {
            kind: CirExprKind::VarRef(b_var),
            ty: CirTypeTable::I32,
            value_cat: ValueCat::LValue,
            span,
        });
        let b_rv = arena.push_expr(CirExpr {
            kind: CirExprKind::Cast {
                kind: CastKind::LValueToRValue,
                src: b_lv,
                target_ty: CirTypeTable::I32,
            },
            ty: CirTypeTable::I32,
            value_cat: ValueCat::PRValue,
            span,
        });
        let pure_body = arena.push_stmt_slice(&[decl_a, decl_b]);
        let pure_block = arena.push_stmt(
            CirStmtKind::Scope {
                body: pure_body,
                cleanups: CleanupSlice::EMPTY,
            },
            span,
        );
        let pure_se = arena.push_expr(CirExpr {
            kind: CirExprKind::StmtExpr {
                body: pure_block,
                result: Some(b_rv),
            },
            ty: CirTypeTable::I32,
            value_cat: ValueCat::PRValue,
            span,
        });
        let folded_se = folder.fold_expr(&mut arena, pure_se);
        assert_eq!(arena.expr(folded_se).kind, CirExprKind::IntLit(42));
    }

    /// Count how many `Call` expressions remain reachable under `root`.
    fn count_calls(arena: &CirArena, root: ExprId) -> usize {
        match arena.expr(root).kind {
            CirExprKind::Call { callee, args } => {
                1 + count_calls(arena, callee)
                    + arena
                        .get_expr_slice(args)
                        .iter()
                        .map(|&a| count_calls(arena, a))
                        .sum::<usize>()
            }
            CirExprKind::Cast { src, .. }
            | CirExprKind::Unary { operand: src, .. }
            | CirExprKind::MemberAccess { base: src, .. }
            | CirExprKind::BitfieldAccess { base: src, .. }
            | CirExprKind::CompoundLiteral { init: src, .. } => count_calls(arena, src),
            CirExprKind::Binary { lhs, rhs, .. }
            | CirExprKind::PtrDiff { lhs, rhs, .. }
            | CirExprKind::Assign { lhs, rhs, .. }
            | CirExprKind::Subscript {
                base: lhs,
                index: rhs,
            }
            | CirExprKind::VectorSubscript {
                vec_expr: lhs,
                lane_index: rhs,
            }
            | CirExprKind::VectorShuffle { lhs, rhs, .. }
            | CirExprKind::LetTmp {
                init: lhs,
                body: rhs,
                ..
            } => count_calls(arena, lhs) + count_calls(arena, rhs),
            CirExprKind::VectorInsertLane {
                vec_expr,
                lane_index,
                value,
            }
            | CirExprKind::Select {
                cond: vec_expr,
                then_expr: lane_index,
                else_expr: value,
            } => {
                count_calls(arena, vec_expr)
                    + count_calls(arena, lane_index)
                    + count_calls(arena, value)
            }
            _ => 0,
        }
    }

    /// Verify no residual compound `op=` or `PreInc`/`PostInc`/`PreDec`/`PostDec` remain under `root`.
    fn has_any_compound_or_incdec(arena: &CirArena, root: ExprId) -> bool {
        match arena.expr(root).kind {
            CirExprKind::Assign { op, lhs, rhs } => {
                op != AssignOp::Assign
                    || has_any_compound_or_incdec(arena, lhs)
                    || has_any_compound_or_incdec(arena, rhs)
            }
            CirExprKind::Unary { op, operand } => {
                op.is_inc_dec() || has_any_compound_or_incdec(arena, operand)
            }
            CirExprKind::Cast { src, .. }
            | CirExprKind::MemberAccess { base: src, .. }
            | CirExprKind::BitfieldAccess { base: src, .. } => {
                has_any_compound_or_incdec(arena, src)
            }
            CirExprKind::Binary { lhs, rhs, .. }
            | CirExprKind::PtrDiff { lhs, rhs, .. }
            | CirExprKind::Subscript {
                base: lhs,
                index: rhs,
            }
            | CirExprKind::VectorSubscript {
                vec_expr: lhs,
                lane_index: rhs,
            }
            | CirExprKind::LetTmp {
                init: lhs,
                body: rhs,
                ..
            } => has_any_compound_or_incdec(arena, lhs) || has_any_compound_or_incdec(arena, rhs),
            CirExprKind::VectorInsertLane {
                vec_expr,
                lane_index,
                value,
            } => {
                has_any_compound_or_incdec(arena, vec_expr)
                    || has_any_compound_or_incdec(arena, lane_index)
                    || has_any_compound_or_incdec(arena, value)
            }
            _ => false,
        }
    }

    #[test]
    fn desugar_compound_op_single_eval_for_pointer_bitfield_and_vector_lane() {
        let mut types = CirTypeTable::default();
        let (bf_rec, bf_rec_ty) = types
            .register_record(RecordSpec::c_struct(
                Some("Reg"),
                vec![RecordMemberSpec::bitfield(
                    Some("count"),
                    CirTypeTable::U32,
                    5,
                )],
            ))
            .unwrap();
        let bf_ptr_ty = types.intern_ptr(bf_rec_ty);
        let f32x4 = types.intern_vector(CirTypeTable::F32, 4);
        let f32x4_ptr = types.intern_ptr(f32x4);
        let i32_ptr = types.intern_ptr(CirTypeTable::I32);

        let mut arena = CirArena::new();
        let span = Span::DUMMY;

        fn make_call(
            arena: &mut CirArena,
            types: &mut CirTypeTable,
            name: &str,
            ret_ty: CirTypeId,
            span: Span,
        ) -> ExprId {
            let sig = types.intern_func_sig(FuncSig {
                ret_ty,
                params: vec![],
                is_variadic: false,
            });
            let fty = types.intern(CirType::Func(sig));
            let nm = arena.intern_str(name);
            let decl = arena.push_decl(CirDecl::Function {
                name: nm,
                sig,
                func_ty: fty,
                params: vec![],
                body: None,
                exec_space: ExecSpace::Host,
                linkage: Linkage::External,
                span,
            });
            let callee = arena.push_expr(CirExpr {
                kind: CirExprKind::GlobalRef(decl),
                ty: fty,
                value_cat: ValueCat::LValue,
                span,
            });
            arena.push_expr(CirExpr {
                kind: CirExprKind::Call {
                    callee,
                    args: ExprSlice::EMPTY,
                },
                ty: ret_ty,
                value_cat: ValueCat::PRValue,
                span,
            })
        }

        // 1. `(*get_i32_ptr())++` -> `get_i32_ptr()` called strictly ONCE!
        let call_i32p = make_call(&mut arena, &mut types, "get_i32_ptr", i32_ptr, span);
        let deref_i32 = arena.push_expr(CirExpr {
            kind: CirExprKind::Unary {
                op: UnaryOp::Deref,
                operand: call_i32p,
            },
            ty: CirTypeTable::I32,
            value_cat: ValueCat::LValue,
            span,
        });
        let post_inc = arena.push_expr(CirExpr {
            kind: CirExprKind::Unary {
                op: UnaryOp::PostInc,
                operand: deref_i32,
            },
            ty: CirTypeTable::I32,
            value_cat: ValueCat::PRValue,
            span,
        });

        // 2. `get_reg_ptr()->count += 3` -> `get_reg_ptr()` called strictly ONCE!
        let call_regp = make_call(&mut arena, &mut types, "get_reg_ptr", bf_ptr_ty, span);
        let bf_lv = arena.push_expr(CirExpr {
            kind: CirExprKind::BitfieldAccess {
                base: call_regp,
                record: bf_rec,
                bitfield_idx: 0,
                is_arrow: true,
            },
            ty: CirTypeTable::U32,
            value_cat: ValueCat::LValue,
            span,
        });
        let lit3 = arena.uint_lit(3, CirTypeTable::U32, span);
        let bf_add_assign = arena.push_expr(CirExpr {
            kind: CirExprKind::Assign {
                op: AssignOp::AddAssign,
                lhs: bf_lv,
                rhs: lit3,
            },
            ty: CirTypeTable::U32,
            value_cat: ValueCat::PRValue,
            span,
        });

        // 3. `(*get_vec_ptr())[get_lane()] += 2.0f` -> BOTH calls appear strictly ONCE in `LetTmp`!
        let call_vecp = make_call(&mut arena, &mut types, "get_vec_ptr", f32x4_ptr, span);
        let call_lane = make_call(&mut arena, &mut types, "get_lane", CirTypeTable::I32, span);
        let vec_deref = arena.push_expr(CirExpr {
            kind: CirExprKind::Unary {
                op: UnaryOp::Deref,
                operand: call_vecp,
            },
            ty: f32x4,
            value_cat: ValueCat::LValue,
            span,
        });
        let vec_lane_lv = arena.push_expr(CirExpr {
            kind: CirExprKind::VectorSubscript {
                vec_expr: vec_deref,
                lane_index: call_lane,
            },
            ty: CirTypeTable::F32,
            value_cat: ValueCat::LValue,
            span,
        });
        let lit2f = arena.f32_lit(2.0, span);
        let vec_lane_add = arena.push_expr(CirExpr {
            kind: CirExprKind::Assign {
                op: AssignOp::AddAssign,
                lhs: vec_lane_lv,
                rhs: lit2f,
            },
            ty: CirTypeTable::F32,
            value_cat: ValueCat::PRValue,
            span,
        });

        let mut pass = DesugarCompoundOpPass::new(&mut types);
        let d_post = pass.run_expr(&mut arena, post_inc);
        let d_bf = pass.run_expr(&mut arena, bf_add_assign);
        let d_vec = pass.run_expr(&mut arena, vec_lane_add);

        assert!(!has_any_compound_or_incdec(&arena, d_post));
        assert!(!has_any_compound_or_incdec(&arena, d_bf));
        assert!(!has_any_compound_or_incdec(&arena, d_vec));

        assert_eq!(count_calls(&arena, d_post), 1);
        assert_eq!(count_calls(&arena, d_bf), 1);
        assert_eq!(count_calls(&arena, d_vec), 2);
        assert!(matches!(arena.expr(d_post).kind, CirExprKind::LetTmp { .. }));
        assert!(matches!(arena.expr(d_bf).kind, CirExprKind::LetTmp { .. }));
        assert!(matches!(arena.expr(d_vec).kind, CirExprKind::LetTmp { .. }));
        assert_eq!(arena.expr(d_vec).ty, CirTypeTable::F32);
    }
}

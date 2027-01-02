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
use crate::const_eval::{CirConstEval, CirConstVal as ConstVal};
use crate::dialect::{
    AsmOperand, AsmOperandSlice, AssignOp, BinOp, BuiltinId, BytesId, CastKind, CatchClause,
    CatchSlice, CirArena, CirDecl, CirExpr, CirExprKind, CirStmtKind, CirVar, CleanupAction,
    CleanupSlice, DeclId, ExprId, ExprSlice, InitElem, InitElemSlice, Span, StmtId, StmtSlice,
    SwitchCase, SwitchCaseSlice, UnaryOp, ValueCat, VarId,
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

fn fold_asm_operands<F: CirFolder + ?Sized>(
    folder: &mut F,
    arena: &mut CirArena,
    slice: AsmOperandSlice,
) -> AsmOperandSlice {
    let mut rebuilt = None;
    for i in 0..arena.get_asm_operands(slice).len() {
        let old = arena.get_asm_operands(slice)[i].expr;
        let mapped = folder.fold_expr(arena, old);
        if old != mapped {
            let operands = rebuilt.get_or_insert_with(|| arena.get_asm_operands(slice).to_vec());
            operands[i].expr = mapped;
        }
    }
    rebuilt.map_or(slice, |ops| arena.push_asm_operands(&ops))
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
        CirExprKind::CudaLaunch {
            callee,
            config,
            args,
        } => CirExprKind::CudaLaunch {
            callee: folder.fold_expr(arena, callee),
            config: fold_expr_slice(folder, arena, config),
            args: fold_expr_slice(folder, arena, args),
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
        CirStmtKind::Break | CirStmtKind::Continue | CirStmtKind::Goto { .. } => return id,
        CirStmtKind::Label { label, body } => CirStmtKind::Label {
            label,
            body: folder.fold_stmt(arena, body),
        },
        CirStmtKind::InlineAsm {
            template,
            is_volatile,
            outputs,
            inputs,
            clobbers,
        } => CirStmtKind::InlineAsm {
            template,
            is_volatile,
            clobbers,
            outputs: fold_asm_operands(folder, arena, outputs),
            inputs: fold_asm_operands(folder, arena, inputs),
        },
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

/// Copy a CUDA partition with dense, independent IDs. A reference to any
/// redeclaration resolves to the selected definition, even for recursive
/// calls. Host roots are closed; device roots import dual-space helpers.
pub(crate) fn extract_partition(
    src: &CirArena,
    roots: Vec<(DeclId, CirDecl)>,
    canonical: &[DeclId],
    follow_imports: bool,
) -> Result<(CirArena, Vec<DeclId>), String> {
    let mut dst = CirArena::new();
    dst.next_tmp_id = src.next_tmp_id;
    let mut originals: Vec<_> = roots.iter().map(|(id, _)| *id).collect();
    let symbols: FxHashMap<_, _> = originals
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, DeclId(i as u32)))
        .collect();
    let decls: Vec<_> = roots.into_iter().map(|(_, d)| d).collect();
    copy_declarations(
        src,
        &mut dst,
        &decls,
        Relocate::Extract {
            symbols,
            variables: FxHashMap::default(),
            originals: &mut originals,
            byte_origins: &mut Vec::new(),
            follow_imports,
            canonical,
        },
    );
    if dst.decls.len() != originals.len() {
        return Err(format!(
            "host reference to device-only declaration {:?}",
            originals[dst.decls.len()]
        ));
    }
    Ok((dst, originals))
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
        follow_imports: bool,
        canonical: &'a [DeclId],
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
                    symbols,
                    originals,
                    canonical,
                    ..
                } => {
                    let id = canonical.get(id.0 as usize).copied().unwrap_or(id);
                    *symbols.entry(id).or_insert_with(|| {
                        let local = DeclId(originals.len() as u32);
                        originals.push(id);
                        local
                    })
                }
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
            let partition = matches!(&self.relocation, Relocate::Extract { canonical, .. } if !canonical.is_empty());
            let kind = match e.kind {
                // `sizeof(host_global)` in a kernel is not a device import.
                // Typechecking has already recorded the unevaluated type.
                CirExprKind::SizeOfExpr(inner)
                    if partition && self.src.expr(inner).ty.is_known() =>
                {
                    CirExprKind::SizeOfType(self.src.expr(inner).ty)
                }
                CirExprKind::AlignOfExpr(inner)
                    if partition && self.src.expr(inner).ty.is_known() =>
                {
                    CirExprKind::AlignOfType(self.src.expr(inner).ty)
                }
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
                CirExprKind::CudaLaunch {
                    callee,
                    config,
                    args,
                } => CirExprKind::CudaLaunch {
                    callee: self.copy_expr(callee),
                    config: self.copy_expr_slice(config),
                    args: self.copy_expr_slice(args),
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

        fn copy_asm_operands(&mut self, slice: AsmOperandSlice) -> AsmOperandSlice {
            let ops: Vec<_> = self
                .src
                .get_asm_operands(slice)
                .iter()
                .map(|op| AsmOperand {
                    constraint: self.dst.intern_str(self.src.get_str(op.constraint)),
                    expr: self.copy_expr(op.expr),
                })
                .collect();
            self.dst.push_asm_operands(&ops)
        }

        fn copy_stmt(&mut self, id: StmtId) -> StmtId {
            if let Some(&mapped) = self.stmt_cache.get(&id) {
                return mapped;
            }
            let s = self.src.stmt(id);
            let kind = match s.kind {
                CirStmtKind::Label { label, body } => CirStmtKind::Label {
                    label: self.dst.intern_str(self.src.get_str(label)),
                    body: self.copy_stmt(body),
                },
                CirStmtKind::Goto { target } => CirStmtKind::Goto {
                    target: self.dst.intern_str(self.src.get_str(target)),
                },
                CirStmtKind::InlineAsm {
                    template,
                    is_volatile,
                    outputs,
                    inputs,
                    clobbers,
                } => {
                    let names: Vec<_> = self
                        .src
                        .get_str_slice(clobbers)
                        .iter()
                        .map(|&s| self.dst.intern_str(self.src.get_str(s)))
                        .collect();
                    CirStmtKind::InlineAsm {
                        template: self.dst.intern_str(self.src.get_str(template)),
                        is_volatile,
                        outputs: self.copy_asm_operands(outputs),
                        inputs: self.copy_asm_operands(inputs),
                        clobbers: self.dst.push_str_slice(&names),
                    }
                }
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

    let mut index = 0;
    loop {
        // The extraction map is also a FIFO of newly discovered symbols.
        // CUDA device roots follow this queue transitively; an isolated
        // nanopass instead imports signatures only.
        let d = if let Some(d) = decls.get(index) {
            d
        } else if let Relocate::Extract {
            originals,
            follow_imports: true,
            ..
        } = &comp.relocation
            && let Some(&next) = originals.get(index)
        {
            src.decl(next)
        } else {
            break;
        };
        index += 1;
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
/// effects (stores, pre/post inc/dec, impure calls/builtins, `va_arg`, `throw`, or volatile/atomic reads).
pub fn expr_has_side_effects(arena: &CirArena, types: &CirTypeTable, id: ExprId) -> bool {
    let observable = |ty: CirTypeId| {
        if !ty.is_known() {
            return false;
        }
        let q = types.top_quals(ty);
        q.is_volatile() || q.is_atomic()
    };
    let expr = arena.expr(id);
    if observable(expr.ty) {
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

        CirExprKind::VarRef(v) => observable(arena.var(v).ty),
        CirExprKind::GlobalRef(d) => match arena.decl(d) {
            CirDecl::GlobalVar { ty, .. } => observable(*ty),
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
        CirExprKind::Assign { .. }
        | CirExprKind::Call { .. }
        | CirExprKind::CudaLaunch { .. }
        | CirExprKind::VaArg { .. } => true,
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
        // Even an empty label is a potential entry point from another subtree.
        CirStmtKind::Label { .. }
        | CirStmtKind::Goto { .. }
        | CirStmtKind::InlineAsm { .. }
        | CirStmtKind::Return(_)
        | CirStmtKind::Break
        | CirStmtKind::Continue
        | CirStmtKind::TryCatch { .. }
        | CirStmtKind::Throw(_) => true,
    }
}

// ================================================================================================
// Nanopass 1: `ConstFoldPass`
// ================================================================================================

// Keep the bottom-up folder local: symbolic or non-literal values are not
// substituted into runtime code. All arithmetic and statement interpretation
// (including overflow checks) goes through the same evaluator as constexpr.
fn literal(arena: &CirArena, id: ExprId) -> bool {
    match arena.expr(id).kind {
        CirExprKind::IntLit(_) | CirExprKind::BoolLit(_) | CirExprKind::FloatLit(_) => true,
        CirExprKind::ComplexMake { real, imag } => [real, imag]
            .iter()
            .all(|&v| matches!(arena.expr(v).kind, CirExprKind::FloatLit(_))),
        _ => false,
    }
}

fn materialize(
    arena: &mut CirArena,
    types: &CirTypeTable,
    v: ConstVal,
    ty: CirTypeId,
    span: Span,
) -> Option<ExprId> {
    let kind = match v {
        ConstVal::Bool(b) => CirExprKind::BoolLit(b),
        ConstVal::Int { raw, .. } => CirExprKind::IntLit(raw),
        ConstVal::F32(_) | ConstVal::F64(_) | ConstVal::F128(_) | ConstVal::FloatBits(_) => {
            CirExprKind::FloatLit(v.raw_bits()?)
        }
        ConstVal::Complex { real, imag } => {
            let elem = types.complex_element_ty(ty)?;
            let real = materialize(arena, types, *real, elem, span)?;
            let imag = materialize(arena, types, *imag, elem, span)?;
            CirExprKind::ComplexMake { real, imag }
        }
        _ => return None,
    };
    Some(arena.prvalue(kind, ty, span))
}

/// The same component arithmetic is interpreted by the constant folder and
/// emitted as scalar CIR during lowering. Division first scales both operands
/// by max(|c|,|d|), so c²+d² cannot spuriously overflow or round to zero for
/// a finite nonzero divisor. `binary` can decline unsafe constant operations.
pub(crate) fn complex_arithmetic<T: Copy>(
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

        let cx = CirConstEval::new(self.types, arena)
            .local()
            .with_step_budget(4096);
        let candidate = match expr.kind {
            CirExprKind::Cast { src, .. } => literal(arena, src),
            CirExprKind::Unary { op, operand } => {
                if matches!(op, UnaryOp::ComplexReal | UnaryOp::ComplexImag)
                    && let CirExprKind::ComplexMake { real, imag } = arena.expr(operand).kind
                    && literal(arena, operand)
                {
                    return if op == UnaryOp::ComplexReal {
                        real
                    } else {
                        imag
                    };
                }
                literal(arena, operand)
            }
            CirExprKind::Binary { op, lhs, rhs } => {
                literal(arena, lhs)
                    && (literal(arena, rhs) || matches!(op, BinOp::LogicalAnd | BinOp::LogicalOr))
            }
            CirExprKind::StmtExpr {
                result: Some(_), ..
            }
            | CirExprKind::LetTmp { .. } => expr.value_cat == ValueCat::PRValue,
            _ => false,
        };
        if candidate
            && let Ok(v) = cx.eval_expr(walked_id)
            && let Some(out) = materialize(arena, self.types, v, expr.ty, expr.span)
        {
            return out;
        }
        match expr.kind {
            CirExprKind::Binary { op, lhs, rhs } => {
                if op == BinOp::Comma && !expr_has_side_effects(arena, self.types, lhs) {
                    return rhs;
                }
                let lc = arena.expr(lhs).kind;
                let rc = arena.expr(rhs).kind;
                let is_int_zero = |c| matches!(c, CirExprKind::IntLit(0));
                let is_int_one = |c| matches!(c, CirExprKind::IntLit(1));
                if arena.expr(lhs).ty == expr.ty && arena.expr(rhs).ty == expr.ty {
                    match op {
                        BinOp::Add | BinOp::BitOr | BinOp::BitXor if is_int_zero(rc) => return lhs,
                        BinOp::Add | BinOp::BitOr | BinOp::BitXor if is_int_zero(lc) => return rhs,
                        BinOp::Sub if is_int_zero(rc) => return lhs,
                        BinOp::Mul if is_int_one(rc) => return lhs,
                        BinOp::Mul if is_int_one(lc) => return rhs,
                        // `x * 0 -> 0` and `x & 0 -> 0` ONLY when the discarded operand is pure!
                        BinOp::Mul | BinOp::BitAnd
                            if is_int_zero(rc)
                                && !expr_has_side_effects(arena, self.types, lhs) =>
                        {
                            return rhs;
                        }
                        BinOp::Mul | BinOp::BitAnd
                            if is_int_zero(lc)
                                && !expr_has_side_effects(arena, self.types, rhs) =>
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
            } if literal(arena, cond) => {
                if let Ok(c) = CirConstEval::new(self.types, arena)
                    .local()
                    .eval_expr(cond)
                    .and_then(|v| v.truth())
                {
                    return if c { then_expr } else { else_expr };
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
                // Match CirConstEval: leave headroom only if an addition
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

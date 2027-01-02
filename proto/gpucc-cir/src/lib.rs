#![forbid(unsafe_code)]
//! `gpucc-cir` — High-Level C / C++ / CUDA Convergence IR (`CIR`) & Declarative `TargetAbi` Crate.
//!
//! Designed after **MLIR / ClangIR (`CIR`)**, **Carbon's `SemIR`**, **Sarkar–Waddell–Dybvig's
//! Nanopass Framework (*ICFP 2004*)**, **Vollmer et al.'s `Gibbon` unboxed flat arenas
//! (*PLDI 2017*)**, and **Dunfield & Krishnaswami's Bidirectional Typechecking (*ICFP 2013/2021*)**:
//!
//! - [`types`]: Hash-consed `O(1)`-equality [`CirTypeTable`] (`CirTypeId(u32)`) covering C11/C23,
//!   C++17/20, GNU SIMD `vector_size`, and CUDA address spaces, paired with a unified algebraic
//!   record-layout engine powered by [`gpucc_algebra::AffineAlign`].
//! - [`dialect`]: Zero-`Box` flat unboxed arena [`CirArena`] (`ExprId(u32)`, `StmtId(u32)`,
//!   `DeclId(u32)`) preserving explicit casts, structured control flow, and unified RAII /
//!   `__attribute__((cleanup))` / EH landing-pad scopes.
//! - [`cuda_outline`]: Typed single-source host/device partitioning and cudart synthesis.
//! - [`const_eval`]: Direct checked constant evaluation and relocatable initializer bytes.
//! - [`nanopass`]: Zero-copy subtree-sharing [`CirFolder`] & [`CirMapper`] catamorphism / rewrite
//!   combinators, plus [`ConstFoldPass`], [`DesugarCompoundOpPass`], [`DesugarBitfieldPass`],
//!   [`DesugarTransparentUnionPass`] and [`NanopassPipeline::run_module_parallel`].
//! - [`bidir`]: Pure side-effect-free bidirectional [`TypeChecker`] (`synth` / `check`) enforcing
//!   C/C++ promotions, usual arithmetic conversions, vector-scalar splats, pointer scaling,
//!   `?:` common types, and zero-ODR-use unevaluated contexts (`sizeof`, `alignof`, `__typeof__`,
//!   `decltype`).
//! - [`abi`]: Target-decoupled declarative [`TargetAbi`] classifiers ([`Aapcs64Abi`],
//!   [`SysvAmd64Abi`], [`NvptxAbi`]) producing explicit [`AbiFunctionPlan`]s and [`VaListLayout`]s.

pub mod abi;
pub mod bidir;
pub mod const_eval;
pub mod cuda_outline;
pub mod dialect;
pub mod nanopass;
pub mod types;

pub use abi::{
    Aapcs64Abi, AbiArgPlan, AbiFunctionPlan, AbiRegClass, AbiReturnPlan, EightbyteClass, NvptxAbi,
    SysvAmd64Abi, TargetAbi, VaListLayout,
};
pub use bidir::{EvalMode, TypeChecker, TypeError};
pub use const_eval::{
    CirConstError, CirConstEval, CirConstReloc, CirConstVal, CirRelocTarget, CirStaticInit,
};
pub use cuda_outline::{
    CudaOutline, CudaOutlineConfig, deterministic_cuda_module_id, outline_cuda_module,
};
pub use dialect::{
    ArgSlice, AsmOperand, AsmOperandSlice, AssignOp, BinOp, BuiltinId, BytesId, CastKind,
    CatchClause, CatchSlice, CirArena, CirDecl, CirExpr, CirExprKind, CirModule, CirStmt,
    CirStmtKind, CirVar, CleanupAction, CleanupSlice, CudaAxis, DeclId, ExecSpace, ExprId,
    ExprSlice, FpTest, InitDesignator, InitElem, InitElemSlice, Linkage, ShuffleMaskSlice, SimdOp,
    Span, StmtId, StmtSlice, StrId, StrSlice, SwitchCase, SwitchCaseSlice, UnaryOp, ValueCat,
    VarId,
};
pub use nanopass::{
    CirFolder, CirMapper, ConstFoldPass, DesugarBitfieldPass, DesugarCompoundOpPass,
    DesugarTransparentUnionPass, IsolatedRunner, Nanopass, NanopassPipeline, OwnedConstFoldPass,
    OwnedDesugarBitfieldPass, OwnedDesugarCompoundOpPass, OwnedDesugarTransparentUnionPass,
    ParallelPassError, compact_arena, expr_has_side_effects, run_mapper_expr, run_mapper_module,
    run_mapper_stmt, stmt_has_side_effects, walk_fold_expr, walk_fold_stmt,
};
pub use types::{
    AddrSpace, AlignSpec, BaseSpec, BaseSubobjectLayout, BitfieldLayout, CirType, CirTypeId,
    CirTypeTable, EnumDef, EnumId, FieldLayout, FloatFormat, FuncSig, FuncSigId, LayoutError,
    RecordDef, RecordId, RecordKind, RecordLayout, RecordMemberIndex, RecordMemberSpec, RecordSpec,
    RecordSpecialMembers, TargetLayoutConfig, TypeQuals,
};

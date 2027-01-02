//! Unboxed Flat-Arena `CIR` Dialect ([`CirArena`], [`ExprId`], [`StmtId`], [`DeclId`]).
//!
//! Inspired by **MLIR / ClangIR (`CIR`)**, **Carbon's `SemIR`**, and **Vollmer et al.'s `Gibbon`
//! (*PLDI 2017*)**:
//! - **Zero `Box<Expr>` / `Box<Stmt>` pointer chasing**: every [`CirExpr`] and [`CirStmt`] is a
//!   fixed-size `Copy` value residing in contiguous `Vec` pools indexed by 32-bit newtype IDs.
//! - Variable-arity argument lists, compound block statements, initializer lists, SIMD shuffle
//!   masks, switch cases, catch clauses, and scope cleanups live in flat side-pools referenced via
//!   `(start: u32, len: u32)` slice handles.
//! - Preserves high-level structured control flow, explicit [`CastKind`] conversions, GNU
//!   statement expressions (`({ ... })`), temporary bindings ([`CirExprKind::LetTmp`]), and unified
//!   RAII / `__attribute__((cleanup))` / EH landing-pad scopes ([`CirStmtKind::Scope`]).

use rustc_hash::FxHashMap;

use crate::types::{AddrSpace, CirTypeId, CirTypeTable, FuncSigId, RecordId};

/// Compact 12-byte source provenance ready for `gpucc_preproc::PreprocTokenStream`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Span {
    pub file_id: u32,
    pub line: u32,
    pub col: u32,
}

impl Span {
    pub const DUMMY: Self = Self {
        file_id: 0,
        line: 0,
        col: 0,
    };

    #[inline]
    pub const fn new(file_id: u32, line: u32, col: u32) -> Self {
        Self { file_id, line, col }
    }
}

/// Index into [`CirArena::exprs`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExprId(pub u32);

/// Index into [`CirArena::stmts`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StmtId(pub u32);

/// Index into [`CirArena::decls`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeclId(pub u32);

/// Index into [`CirArena::vars`] (parameters, local variables, and `LetTmp` temporaries).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VarId(pub u32);

/// Interned identifier/symbol string index for [`CirArena::get_str`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StrId(pub u32);

/// Literal object index for [`CirArena::get_bytes`]. Distinct objects may have identical bytes.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BytesId(pub u32);

/// Contiguous slice of [`ExprId`]s inside [`CirArena::expr_lists`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ExprSlice {
    pub start: u32,
    pub len: u32,
}

impl ExprSlice {
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// Alias for call & builtin argument slices inside [`CirArena::expr_lists`].
pub type ArgSlice = ExprSlice;

/// Contiguous slice of [`StmtId`]s inside [`CirArena::stmt_lists`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StmtSlice {
    pub start: u32,
    pub len: u32,
}

impl StmtSlice {
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// Contiguous slice of [`CleanupAction`]s inside [`CirArena::cleanups`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CleanupSlice {
    pub start: u32,
    pub len: u32,
}

impl CleanupSlice {
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// Contiguous slice of [`SwitchCase`]s inside [`CirArena::switch_cases`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SwitchCaseSlice {
    pub start: u32,
    pub len: u32,
}

impl SwitchCaseSlice {
    pub const EMPTY: Self = Self { start: 0, len: 0 };
}

/// Contiguous slice of [`CatchClause`]s inside [`CirArena::catch_clauses`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CatchSlice {
    pub start: u32,
    pub len: u32,
}

impl CatchSlice {
    pub const EMPTY: Self = Self { start: 0, len: 0 };
}

/// Contiguous slice of [`InitElem`]s inside [`CirArena::init_elems`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct InitElemSlice {
    pub start: u32,
    pub len: u32,
}

impl InitElemSlice {
    pub const EMPTY: Self = Self { start: 0, len: 0 };
}

/// Contiguous slice of `i32` lane indices inside [`CirArena::shuffle_masks`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ShuffleMaskSlice {
    pub start: u32,
    pub len: u32,
}

impl ShuffleMaskSlice {
    pub const EMPTY: Self = Self { start: 0, len: 0 };
}

/// C11 / C++20 expression value category.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ValueCat {
    #[default]
    PRValue,
    LValue,
    XValue,
}

impl ValueCat {
    #[inline]
    pub const fn is_glvalue(self) -> bool {
        matches!(self, Self::LValue | Self::XValue)
    }
}

/// Explicit high-level `CIR` conversion kinds inserted by bidirectional checking or casts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CastKind {
    IntegralExtend,
    IntegralTrunc,
    FloatExtend,
    FloatTrunc,
    IntToFloat,
    FloatToInt,
    BitCast,
    PtrToInt,
    IntToPtr,
    /// Construct a null pointer or `nullptr_t` value, not an integer reinterpretation.
    NullToPointer,
    /// Semantic null member pointer (Itanium data: `-1`; function: null function
    /// component, with an unspecified adjustment), not a bitcast of `nullptr`.
    NullToMemberPointer,
    ArrayToPtrDecay,
    FuncToPtrDecay,
    LValueToRValue,
    VectorSplat,
    DerivedToBase,
    ToBool,
    AddrSpaceCast,
    /// Initialize a transparent-union call argument from an already converted
    /// member. `member_index` indexes `RecordLayout::member_order`.
    TransparentUnionWrap {
        member_index: u32,
    },
}

/// Binary operators in `CIR`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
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
    LogicalAnd,
    LogicalOr,
    Comma,
}

impl BinOp {
    #[inline]
    pub const fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge
        )
    }

    #[inline]
    pub const fn is_bitwise_or_shift(self) -> bool {
        matches!(
            self,
            Self::BitAnd | Self::BitOr | Self::BitXor | Self::Shl | Self::Shr
        )
    }
}

/// Unary operators in `CIR`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Plus,
    Neg,
    BitNot,
    LogicalNot,
    /// GNU `__real__ z` / `__imag__ z` preserve lvalueness and cv-qualification.
    ComplexReal,
    ComplexImag,
    /// GNU `~z`: negate the imaginary component, not the representation bits.
    ComplexConj,
    AddrOf,
    Deref,
    PreInc,
    PreDec,
    PostInc,
    PostDec,
}

impl UnaryOp {
    #[inline]
    pub const fn is_inc_dec(self) -> bool {
        matches!(
            self,
            Self::PreInc | Self::PreDec | Self::PostInc | Self::PostDec
        )
    }
}

/// Simple and compound assignment operators in `CIR`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
    RemAssign,
    BitAndAssign,
    BitOrAssign,
    BitXorAssign,
    ShlAssign,
    ShrAssign,
}

impl AssignOp {
    /// Decompose a compound assignment `op=` into its underlying [`BinOp`] (`None` for plain `=`).
    #[inline]
    pub const fn compound_bin_op(self) -> Option<BinOp> {
        match self {
            Self::Assign => None,
            Self::AddAssign => Some(BinOp::Add),
            Self::SubAssign => Some(BinOp::Sub),
            Self::MulAssign => Some(BinOp::Mul),
            Self::DivAssign => Some(BinOp::Div),
            Self::RemAssign => Some(BinOp::Rem),
            Self::BitAndAssign => Some(BinOp::BitAnd),
            Self::BitOrAssign => Some(BinOp::BitOr),
            Self::BitXorAssign => Some(BinOp::BitXor),
            Self::ShlAssign => Some(BinOp::Shl),
            Self::ShrAssign => Some(BinOp::Shr),
        }
    }
}

/// Vector component of a CUDA special register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CudaAxis {
    X,
    Y,
    Z,
}

/// Resource-header operations not otherwise expressible with typed CIR
/// operators. The operand types determine lane layout and signedness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SimdOp {
    Zero,
    Half(bool),
    Combine,
    Shuffle32([u8; 4]),
    Shuffle,
    ExtBytes(u8),
    Convert,
    Fma,
    Fms,
    BitSelect,
    Blend8,
    Blend32,
    Blend64,
    AndNot,
    Min,
    Max,
    QAdd,
    QSub,
    PairwiseAdd,
    Shl,
    Shr,
    Abs,
    Sqrt,
    HorizontalAdd,
    Mask8,
    Mask32,
}

/// Non-signaling floating classification. Class order is the argument
/// order of __builtin_fpclassify, not libc's choice of FP_* constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FpTest {
    Class,
    Sign,
    Finite,
    Infinite,
    InfSign,
    Nan,
    Normal,
}
impl FpTest {
    pub fn eval(self, bits: u16, raw: u128) -> Option<i32> {
        let (exponent, fraction) = match bits {
            32 => (8, 23),
            64 => (11, 52),
            80 => (15, 64),
            128 => (15, 112),
            _ => return None,
        };
        let sign = ((raw >> (bits - 1)) & 1) as i32;
        let max = (1u128 << exponent) - 1;
        let exp = (raw >> fraction) & max;
        let sig = raw & ((1u128 << fraction) - 1);
        let infinite = exp == max && sig == if bits == 80 { 1 << 63 } else { 0 };
        // The x87 integer bit is explicit. Pseudo-denormals encode the
        // same normal values as exponent 1; an absent integer bit with a
        // nonzero exponent is an unsupported encoding (NaN).
        let integer = bits == 80 && sig >> 63 != 0;
        let finite = exp != max && (bits != 80 || exp == 0 || integer);
        let normal = finite && (exp != 0 || integer);
        Some(match self {
            Self::Sign => sign,
            Self::Finite => i32::from(finite),
            Self::Infinite => i32::from(infinite),
            Self::InfSign => i32::from(infinite) * (1 - 2 * sign),
            Self::Nan => i32::from(!finite && !infinite),
            Self::Normal => i32::from(normal),
            Self::Class if normal => 2,
            Self::Class if finite => 3 + i32::from(sig == 0),
            Self::Class => i32::from(infinite),
        })
    }
}

/// Target-independent GCC / Clang / CUDA builtin identifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinId {
    Clz,
    Clzll,
    Ctz,
    Ctzll,
    Popcount,
    Popcountll,
    Ffs,
    Bswap16,
    Bswap32,
    Bswap64,
    Expect,
    ConstantP,
    Unreachable,
    Trap,
    Memcpy,
    Memmove,
    Memset,
    Fabs,
    Fabsf,
    Sqrt,
    Sqrtf,
    Fma,
    Fmaf,
    Inf,
    Inff,
    Nan,
    Nanf,
    VaStart,
    VaEnd,
    VaCopy,
    AtomicLoad,
    AtomicStore,
    AtomicExchange,
    AtomicFetchAdd,
    AtomicFetchSub,
    AtomicCompareExchange,
    CudaSyncThreads,
    CudaSyncWarp,
    CudaThreadFence,
    CudaThreadFenceBlock,
    /// Synchronized shuffles take (mask, value, lane/delta [, width]).
    CudaWarpShfl,
    CudaWarpShflDown,
    CudaWarpShflUp,
    CudaWarpShflXor,
    CudaLegacyShfl,
    CudaLegacyShflDown,
    CudaLegacyShflUp,
    CudaLegacyShflXor,
    CudaAtomicAdd,
    CudaAtomicMax,
    CudaAtomicMin,
    CudaAtomicExch,
    CudaAtomicCas,
    Rsqrtf,
    CudaThreadIdx(CudaAxis),
    CudaBlockIdx(CudaAxis),
    CudaBlockDim(CudaAxis),
    CudaGridDim(CudaAxis),
    CudaWarpSize,
    /// Runtime-sized automatic storage. A scoped allocation initializes a
    /// VLA declaration; ordinary alloca lasts until the function returns.
    StackAlloc {
        align: u32,
        scoped: bool,
        /// C23 empty initialization of a variable-length array.
        zeroed: bool,
    },
    FrameAddress,
    ReturnAddress,
    Simd(SimdOp),
    FpTest {
        op: FpTest,
        bits: u16,
    },
    Crc32 {
        bits: u8,
        castagnoli: bool,
    },
    Custom(StrId),
}

impl BuiltinId {
    /// True iff calling this builtin has no observable memory, control-flow, or synchronization side effects.
    #[inline]
    pub const fn is_pure(self) -> bool {
        matches!(
            self,
            Self::Clz
                | Self::Clzll
                | Self::Ctz
                | Self::Ctzll
                | Self::Popcount
                | Self::Popcountll
                | Self::Ffs
                | Self::Bswap16
                | Self::Bswap32
                | Self::Bswap64
                | Self::Simd(_)
                | Self::FpTest { .. }
                | Self::Crc32 { .. }
                | Self::Expect
                | Self::ConstantP
                | Self::Fabs
                | Self::Fabsf
                | Self::Sqrt
                | Self::Sqrtf
                | Self::Rsqrtf
                | Self::CudaThreadIdx(_)
                | Self::CudaBlockIdx(_)
                | Self::CudaBlockDim(_)
                | Self::CudaGridDim(_)
                | Self::CudaWarpSize
                | Self::Fma
                | Self::Fmaf
                | Self::Inf
                | Self::Inff
                | Self::Nan
                | Self::Nanf
        )
    }
}

/// Optional C99/C++20 initializer-list designator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InitDesignator {
    #[default]
    Positional,
    Field(u32),
    Bitfield(u32),
    ArrayIndex(u64),
}

/// Single element inside [`CirExprKind::InitList`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InitElem {
    pub designator: InitDesignator,
    pub value: ExprId,
}

/// Unboxed `Copy` high-level `CIR` expression payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CirExprKind {
    /// Two's-complement bit-exact integer literal (interpreted via `CirExpr::ty`).
    IntLit(u128),
    /// IEEE / x87 bit-exact floating-point literal (`f32::to_bits() as u128`, `f64::to_bits() as u128`, `binary128`).
    FloatLit(u128),
    /// Construct a complex prvalue from scalars of its corresponding real type.
    ComplexMake {
        real: ExprId,
        imag: ExprId,
    },
    BoolLit(bool),
    NullPtrLit,
    StringLit(BytesId),
    VarRef(VarId),
    GlobalRef(DeclId),
    Cast {
        kind: CastKind,
        src: ExprId,
        target_ty: CirTypeId,
    },
    Binary {
        op: BinOp,
        lhs: ExprId,
        rhs: ExprId,
    },
    /// C/C++ pointer subtraction in *elements*: signed byte difference divided
    /// exactly by the nonzero `stride` (`sizeof(*lhs)`, or 1 for GNU void pointers).
    PtrDiff {
        lhs: ExprId,
        rhs: ExprId,
        stride: u64,
    },
    Unary {
        op: UnaryOp,
        operand: ExprId,
    },
    Assign {
        op: AssignOp,
        lhs: ExprId,
        rhs: ExprId,
    },
    Call {
        callee: ExprId,
        args: ArgSlice,
    },
    /// Single-source kernel call. Execution configuration is grid, block,
    /// optional dynamic shared-memory bytes and optional stream, in that order.
    CudaLaunch {
        callee: ExprId,
        config: ExprSlice,
        args: ArgSlice,
    },
    MemberAccess {
        base: ExprId,
        record: RecordId,
        field_idx: u32,
        is_arrow: bool,
    },
    BitfieldAccess {
        base: ExprId,
        record: RecordId,
        bitfield_idx: u32,
        is_arrow: bool,
    },
    Subscript {
        base: ExprId,
        index: ExprId,
    },
    VectorSubscript {
        vec_expr: ExprId,
        lane_index: ExprId,
    },
    /// Functional vector lane replacement returning a new vector with `lane_index` set to `value`.
    VectorInsertLane {
        vec_expr: ExprId,
        lane_index: ExprId,
        value: ExprId,
    },
    VectorShuffle {
        lhs: ExprId,
        rhs: ExprId,
        mask: ShuffleMaskSlice,
    },
    Select {
        cond: ExprId,
        then_expr: ExprId,
        else_expr: ExprId,
    },
    InitList {
        elems: InitElemSlice,
    },
    CompoundLiteral {
        ty: CirTypeId,
        init: ExprId,
    },
    /// GNU statement expression `({ body; result; })`.
    StmtExpr {
        body: StmtId,
        result: Option<ExprId>,
    },
    /// Scoped temporary binding (`let tmp_var = init in body`) used by Nanopass desugarings to
    /// evaluate side-effectful lvalue addresses/indices once.
    LetTmp {
        tmp_var: VarId,
        init: ExprId,
        body: ExprId,
    },
    SizeOfType(CirTypeId),
    SizeOfExpr(ExprId),
    AlignOfType(CirTypeId),
    AlignOfExpr(ExprId),
    OffsetOf {
        record: RecordId,
        field_idx: u32,
    },
    VaArg {
        list: ExprId,
        arg_ty: CirTypeId,
    },
    Builtin(BuiltinId, ArgSlice),
}

/// Fixed-size `Copy` expression node stored in [`CirArena::exprs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CirExpr {
    pub kind: CirExprKind,
    pub ty: CirTypeId,
    pub value_cat: ValueCat,
    pub span: Span,
}

/// Scope-exit cleanup descriptor unifying C++ RAII destructors, GNU `__attribute__((cleanup))`,
/// and exception unwind landing pads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CleanupAction {
    /// C++ RAII destructor (`dtor(&var)`), invoked on normal scope exit and exceptional unwind.
    RaiiDtor { var: VarId, dtor: DeclId },
    /// GNU C `__attribute__((cleanup(cleanup_fn)))` (`cleanup_fn(&var)`), invoked on scope exit.
    AttrCleanup { var: VarId, cleanup_fn: DeclId },
    /// Exception-only unwind landing-pad handler statement.
    UnwindLandingPad { handler: StmtId },
}

/// One `case V:` (`Some(V)`) or `default:` (`None`) arm inside [`CirStmtKind::Switch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SwitchCase {
    pub value: Option<i128>,
    pub body: StmtSlice,
}

/// One `catch (T var) { ... }` (`Some(ty)`) or `catch (...) { ... }` (`None`) arm inside [`CirStmtKind::TryCatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CatchClause {
    pub catch_ty: Option<CirTypeId>,
    pub catch_var: Option<VarId>,
    pub body: StmtId,
}

/// An output lvalue or input expression and its GNU constraint string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AsmOperand {
    pub constraint: StrId,
    pub expr: ExprId,
}

/// The operand runs are indexed out of line so InlineAsm does not grow
/// every statement in the module. Zero denotes the empty run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AsmOperandSlice(u32);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StrSlice {
    pub start: u32,
    pub len: u32,
}

/// Unboxed `Copy` structured control-flow & cleanup statement payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CirStmtKind {
    /// Unified lexical block + LIFO cleanup / RAII / EH landing-pad scope (`cir.scope`).
    Scope {
        body: StmtSlice,
        cleanups: CleanupSlice,
    },
    VarDecl {
        var: VarId,
        init: Option<ExprId>,
    },
    Expr(ExprId),
    Label {
        label: StrId,
        body: StmtId,
    },
    Goto {
        target: StrId,
    },
    InlineAsm {
        template: StrId,
        is_volatile: bool,
        outputs: AsmOperandSlice,
        inputs: AsmOperandSlice,
        clobbers: StrSlice,
    },
    If {
        cond: ExprId,
        then_branch: StmtId,
        else_branch: Option<StmtId>,
    },
    While {
        cond: ExprId,
        body: StmtId,
        is_do_while: bool,
    },
    For {
        init: Option<StmtId>,
        cond: Option<ExprId>,
        step: Option<ExprId>,
        body: StmtId,
    },
    Switch {
        cond: ExprId,
        cases: SwitchCaseSlice,
    },
    Return(Option<ExprId>),
    Break,
    Continue,
    TryCatch {
        try_body: StmtId,
        catches: CatchSlice,
    },
    Throw(Option<ExprId>),
}

/// Fixed-size `Copy` statement node stored in [`CirArena::stmts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CirStmt {
    pub kind: CirStmtKind,
    pub span: Span,
}

// These records cross flat-column pass boundaries. New operations must
// either fit in the existing payload or use an arena slice.
const _: () = assert!(std::mem::size_of::<CirExpr>() == 64);
const _: () = assert!(std::mem::size_of::<CirStmt>() == 40);

/// CUDA / host execution space annotation on declarations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExecSpace {
    #[default]
    Host,
    Device,
    HostDevice,
    GlobalKernel,
}

/// Symbol linkage kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Linkage {
    #[default]
    External,
    Internal,
    WeakODR,
    LinkOnceODR,
    Common,
}

/// Local variable, function parameter, or compiler-synthesized `LetTmp` temporary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CirVar {
    pub name: StrId,
    pub ty: CirTypeId,
    pub addr_space: AddrSpace,
    pub is_param: bool,
    pub is_temporary: bool,
    pub align_override: Option<u32>,
    pub span: Span,
}

/// Top-level module declaration (function or global/device/constant variable).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CirDecl {
    Function {
        name: StrId,
        sig: FuncSigId,
        func_ty: CirTypeId,
        params: Vec<VarId>,
        body: Option<StmtId>,
        exec_space: ExecSpace,
        linkage: Linkage,
        span: Span,
    },
    GlobalVar {
        name: StrId,
        ty: CirTypeId,
        addr_space: AddrSpace,
        init: Option<ExprId>,
        is_const: bool,
        /// ELF thread storage duration (`__thread`, `_Thread_local`, or
        /// `thread_local`), independent of linkage. Static locals with storage
        /// are represented by internal globals, not automatic `CirVar`s.
        is_tls: bool,
        linkage: Linkage,
        align_override: Option<u32>,
        span: Span,
    },
}

/// A typed translation unit. Functions and globals live in `arena.decls`;
/// there is no separate expression or function representation.
#[derive(Clone, Debug, Default)]
pub struct CirModule {
    pub types: CirTypeTable,
    pub arena: CirArena,
}

/// Flat unboxed `CIR` arena storing all expressions, statements, declarations, variables,
/// side-slices, and interned strings/bytes in contiguous `Vec` buffers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CirArena {
    pub exprs: Vec<CirExpr>,
    pub stmts: Vec<CirStmt>,
    pub decls: Vec<CirDecl>,
    pub vars: Vec<CirVar>,
    pub expr_lists: Vec<ExprId>,
    pub stmt_lists: Vec<StmtId>,
    pub cleanups: Vec<CleanupAction>,
    asm_operands: Vec<AsmOperand>,
    asm_ends: Vec<u32>,
    pub str_lists: Vec<StrId>,
    pub switch_cases: Vec<SwitchCase>,
    pub catch_clauses: Vec<CatchClause>,
    pub init_elems: Vec<InitElem>,
    pub shuffle_masks: Vec<i32>,
    strings: Vec<String>,
    string_map: FxHashMap<String, StrId>,
    byte_literals: Vec<Vec<u8>>,
    pub(crate) next_tmp_id: u32,
}

impl CirArena {
    pub fn new() -> Self {
        Self::default()
    }

    /// Intern an identifier / symbol name into an `O(1)` `Copy` [`StrId`].
    pub fn intern_str(&mut self, s: &str) -> StrId {
        if let Some(&id) = self.string_map.get(s) {
            return id;
        }
        let id = StrId(self.strings.len() as u32);
        let owned = s.to_owned();
        self.strings.push(owned.clone());
        self.string_map.insert(owned, id);
        id
    }

    #[inline]
    pub fn get_str(&self, id: StrId) -> &str {
        &self.strings[id.0 as usize]
    }

    pub fn push_bytes(&mut self, bytes: Vec<u8>) -> BytesId {
        let id = BytesId(self.byte_literals.len() as u32);
        self.byte_literals.push(bytes);
        id
    }

    #[inline]
    pub fn get_bytes(&self, id: BytesId) -> &[u8] {
        &self.byte_literals[id.0 as usize]
    }

    #[inline]
    pub fn push_expr(&mut self, expr: CirExpr) -> ExprId {
        let id = ExprId(self.exprs.len() as u32);
        self.exprs.push(expr);
        id
    }

    /// Emit an already-typed prvalue during checking or lowering.
    #[inline]
    pub(crate) fn prvalue(&mut self, kind: CirExprKind, ty: CirTypeId, span: Span) -> ExprId {
        self.push_expr(CirExpr {
            kind,
            ty,
            value_cat: ValueCat::PRValue,
            span,
        })
    }

    /// Read a `LetTmp` binding without duplicating its initializer.
    pub(crate) fn temp_value(&mut self, var: VarId, span: Span) -> ExprId {
        let ty = self.var(var).ty;
        let src = self.push_expr(CirExpr {
            kind: CirExprKind::VarRef(var),
            ty,
            value_cat: ValueCat::LValue,
            span,
        });
        self.prvalue(
            CirExprKind::Cast {
                kind: CastKind::LValueToRValue,
                src,
                target_ty: ty,
            },
            ty,
            span,
        )
    }

    pub(crate) fn let_tmp(
        &mut self,
        tmp_var: VarId,
        init: ExprId,
        body: ExprId,
        span: Span,
    ) -> ExprId {
        self.push_expr(CirExpr {
            kind: CirExprKind::LetTmp {
                tmp_var,
                init,
                body,
            },
            span,
            ..self.expr(body)
        })
    }

    #[inline]
    pub fn push_untyped_expr(&mut self, kind: CirExprKind, span: Span) -> ExprId {
        self.push_expr(CirExpr {
            kind,
            ty: CirTypeId::UNKNOWN,
            value_cat: ValueCat::PRValue,
            span,
        })
    }

    #[inline]
    pub fn int_lit(&mut self, val: i128, ty: CirTypeId, span: Span) -> ExprId {
        self.push_expr(CirExpr {
            kind: CirExprKind::IntLit(val as u128),
            ty,
            value_cat: ValueCat::PRValue,
            span,
        })
    }

    #[inline]
    pub fn uint_lit(&mut self, val: u128, ty: CirTypeId, span: Span) -> ExprId {
        self.push_expr(CirExpr {
            kind: CirExprKind::IntLit(val),
            ty,
            value_cat: ValueCat::PRValue,
            span,
        })
    }

    #[inline]
    pub fn f32_lit(&mut self, val: f32, span: Span) -> ExprId {
        self.push_expr(CirExpr {
            kind: CirExprKind::FloatLit(u128::from(val.to_bits())),
            ty: CirTypeTable::F32,
            value_cat: ValueCat::PRValue,
            span,
        })
    }

    #[inline]
    pub fn f64_lit(&mut self, val: f64, span: Span) -> ExprId {
        self.push_expr(CirExpr {
            kind: CirExprKind::FloatLit(u128::from(val.to_bits())),
            ty: CirTypeTable::F64,
            value_cat: ValueCat::PRValue,
            span,
        })
    }

    #[inline]
    pub fn bool_lit(&mut self, val: bool, span: Span) -> ExprId {
        self.push_expr(CirExpr {
            kind: CirExprKind::BoolLit(val),
            ty: CirTypeTable::BOOL,
            value_cat: ValueCat::PRValue,
            span,
        })
    }

    #[inline]
    pub fn expr(&self, id: ExprId) -> CirExpr {
        self.exprs[id.0 as usize]
    }

    #[inline]
    pub fn expr_mut(&mut self, id: ExprId) -> &mut CirExpr {
        &mut self.exprs[id.0 as usize]
    }

    #[inline]
    pub fn push_stmt(&mut self, kind: CirStmtKind, span: Span) -> StmtId {
        let id = StmtId(self.stmts.len() as u32);
        self.stmts.push(CirStmt { kind, span });
        id
    }

    #[inline]
    pub fn stmt(&self, id: StmtId) -> CirStmt {
        self.stmts[id.0 as usize]
    }

    #[inline]
    pub fn stmt_mut(&mut self, id: StmtId) -> &mut CirStmt {
        &mut self.stmts[id.0 as usize]
    }

    #[inline]
    pub fn push_var(&mut self, var: CirVar) -> VarId {
        let id = VarId(self.vars.len() as u32);
        self.vars.push(var);
        id
    }

    /// Allocate a fresh compiler-synthesized temporary [`VarId`] (e.g. for `LetTmp` bindings).
    pub fn fresh_temp_var(&mut self, prefix: &str, ty: CirTypeId, span: Span) -> VarId {
        let n = self.next_tmp_id;
        self.next_tmp_id += 1;
        let name = self.intern_str(&format!("__cir_tmp_{prefix}_{n}"));
        self.push_var(CirVar {
            name,
            ty,
            addr_space: AddrSpace::Default,
            is_param: false,
            is_temporary: true,
            align_override: None,
            span,
        })
    }

    #[inline]
    pub fn var(&self, id: VarId) -> CirVar {
        self.vars[id.0 as usize]
    }

    #[inline]
    pub fn push_decl(&mut self, decl: CirDecl) -> DeclId {
        let id = DeclId(self.decls.len() as u32);
        self.decls.push(decl);
        id
    }

    #[inline]
    pub fn decl(&self, id: DeclId) -> &CirDecl {
        &self.decls[id.0 as usize]
    }

    #[inline]
    pub fn decl_mut(&mut self, id: DeclId) -> &mut CirDecl {
        &mut self.decls[id.0 as usize]
    }

    pub fn push_expr_slice(&mut self, items: &[ExprId]) -> ExprSlice {
        if items.is_empty() {
            return ExprSlice::EMPTY;
        }
        let start = self.expr_lists.len() as u32;
        self.expr_lists.extend_from_slice(items);
        ExprSlice {
            start,
            len: items.len() as u32,
        }
    }

    #[inline]
    pub fn get_expr_slice(&self, slice: ExprSlice) -> &[ExprId] {
        let s = slice.start as usize;
        &self.expr_lists[s..s + slice.len as usize]
    }

    pub fn push_stmt_slice(&mut self, items: &[StmtId]) -> StmtSlice {
        if items.is_empty() {
            return StmtSlice::EMPTY;
        }
        let start = self.stmt_lists.len() as u32;
        self.stmt_lists.extend_from_slice(items);
        StmtSlice {
            start,
            len: items.len() as u32,
        }
    }

    #[inline]
    pub fn get_stmt_slice(&self, slice: StmtSlice) -> &[StmtId] {
        let s = slice.start as usize;
        &self.stmt_lists[s..s + slice.len as usize]
    }

    pub fn push_asm_operands(&mut self, items: &[AsmOperand]) -> AsmOperandSlice {
        if items.is_empty() {
            return AsmOperandSlice::default();
        }
        self.asm_operands.extend_from_slice(items);
        self.asm_ends.push(self.asm_operands.len() as u32);
        AsmOperandSlice(self.asm_ends.len() as u32)
    }

    pub fn get_asm_operands(&self, slice: AsmOperandSlice) -> &[AsmOperand] {
        let Some(i) = (slice.0 as usize).checked_sub(1) else {
            return &[];
        };
        let start = if i == 0 { 0 } else { self.asm_ends[i - 1] };
        &self.asm_operands[start as usize..self.asm_ends[i] as usize]
    }

    pub fn push_str_slice(&mut self, items: &[StrId]) -> StrSlice {
        if items.is_empty() {
            return StrSlice::default();
        }
        let start = self.str_lists.len() as u32;
        self.str_lists.extend_from_slice(items);
        StrSlice {
            start,
            len: items.len() as u32,
        }
    }

    pub fn get_str_slice(&self, slice: StrSlice) -> &[StrId] {
        let start = slice.start as usize;
        &self.str_lists[start..start + slice.len as usize]
    }

    pub fn push_cleanup_slice(&mut self, items: &[CleanupAction]) -> CleanupSlice {
        if items.is_empty() {
            return CleanupSlice::EMPTY;
        }
        let start = self.cleanups.len() as u32;
        self.cleanups.extend_from_slice(items);
        CleanupSlice {
            start,
            len: items.len() as u32,
        }
    }

    #[inline]
    pub fn get_cleanup_slice(&self, slice: CleanupSlice) -> &[CleanupAction] {
        let s = slice.start as usize;
        &self.cleanups[s..s + slice.len as usize]
    }

    pub fn push_switch_cases(&mut self, items: &[SwitchCase]) -> SwitchCaseSlice {
        if items.is_empty() {
            return SwitchCaseSlice::EMPTY;
        }
        let start = self.switch_cases.len() as u32;
        self.switch_cases.extend_from_slice(items);
        SwitchCaseSlice {
            start,
            len: items.len() as u32,
        }
    }

    #[inline]
    pub fn get_switch_cases(&self, slice: SwitchCaseSlice) -> &[SwitchCase] {
        let s = slice.start as usize;
        &self.switch_cases[s..s + slice.len as usize]
    }

    pub fn push_catch_clauses(&mut self, items: &[CatchClause]) -> CatchSlice {
        if items.is_empty() {
            return CatchSlice::EMPTY;
        }
        let start = self.catch_clauses.len() as u32;
        self.catch_clauses.extend_from_slice(items);
        CatchSlice {
            start,
            len: items.len() as u32,
        }
    }

    #[inline]
    pub fn get_catch_clauses(&self, slice: CatchSlice) -> &[CatchClause] {
        let s = slice.start as usize;
        &self.catch_clauses[s..s + slice.len as usize]
    }

    pub fn push_init_elems(&mut self, items: &[InitElem]) -> InitElemSlice {
        if items.is_empty() {
            return InitElemSlice::EMPTY;
        }
        let start = self.init_elems.len() as u32;
        self.init_elems.extend_from_slice(items);
        InitElemSlice {
            start,
            len: items.len() as u32,
        }
    }

    #[inline]
    pub fn get_init_elems(&self, slice: InitElemSlice) -> &[InitElem] {
        let s = slice.start as usize;
        &self.init_elems[s..s + slice.len as usize]
    }

    pub fn push_shuffle_mask(&mut self, mask: &[i32]) -> ShuffleMaskSlice {
        if mask.is_empty() {
            return ShuffleMaskSlice::EMPTY;
        }
        let start = self.shuffle_masks.len() as u32;
        self.shuffle_masks.extend_from_slice(mask);
        ShuffleMaskSlice {
            start,
            len: mask.len() as u32,
        }
    }

    #[inline]
    pub fn get_shuffle_mask(&self, slice: ShuffleMaskSlice) -> &[i32] {
        let s = slice.start as usize;
        &self.shuffle_masks[s..s + slice.len as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unboxed_copy_nodes_and_scope_cleanups() {
        // Compile-time proof that `CirExpr` and `CirStmt` are 100% unboxed `Copy` values!
        fn assert_copy<T: Copy>() {}
        assert_copy::<CirExpr>();
        assert_copy::<CirStmt>();

        let mut types = CirTypeTable::default();
        let mut arena = CirArena::new();
        let span = Span::new(1, 42, 8);

        let i32_ptr = types.intern_ptr(CirTypeTable::I32);
        let dtor_sig = types.intern_func_sig(crate::types::FuncSig {
            ret_ty: CirTypeTable::VOID,
            params: vec![i32_ptr],
            is_variadic: false,
        });
        let dtor_fn_ty = types.intern(crate::types::CirType::Func(dtor_sig));
        let dtor_name = arena.intern_str("_ZN5GuardD1Ev");
        let dtor_decl = arena.push_decl(CirDecl::Function {
            name: dtor_name,
            sig: dtor_sig,
            func_ty: dtor_fn_ty,
            params: vec![],
            body: None,
            exec_space: ExecSpace::Host,
            linkage: Linkage::External,
            span,
        });

        let g_name = arena.intern_str("g");
        let g_var = arena.push_var(CirVar {
            name: g_name,
            ty: CirTypeTable::I32,
            addr_space: AddrSpace::Default,
            is_param: false,
            is_temporary: false,
            align_override: None,
            span,
        });

        let init_v = arena.int_lit(7, CirTypeTable::I32, span);
        let decl_stmt = arena.push_stmt(
            CirStmtKind::VarDecl {
                var: g_var,
                init: Some(init_v),
            },
            span,
        );
        let ret_ref = arena.push_expr(CirExpr {
            kind: CirExprKind::VarRef(g_var),
            ty: CirTypeTable::I32,
            value_cat: ValueCat::LValue,
            span,
        });
        let ret_rval = arena.push_expr(CirExpr {
            kind: CirExprKind::Cast {
                kind: CastKind::LValueToRValue,
                src: ret_ref,
                target_ty: CirTypeTable::I32,
            },
            ty: CirTypeTable::I32,
            value_cat: ValueCat::PRValue,
            span,
        });
        let ret_stmt = arena.push_stmt(CirStmtKind::Return(Some(ret_rval)), span);

        let body_slice = arena.push_stmt_slice(&[decl_stmt, ret_stmt]);
        let cleanup_slice = arena.push_cleanup_slice(&[CleanupAction::RaiiDtor {
            var: g_var,
            dtor: dtor_decl,
        }]);
        let scope_stmt = arena.push_stmt(
            CirStmtKind::Scope {
                body: body_slice,
                cleanups: cleanup_slice,
            },
            span,
        );

        let loaded = arena.stmt(scope_stmt);
        match loaded.kind {
            CirStmtKind::Scope { body, cleanups } => {
                assert_eq!(arena.get_stmt_slice(body).len(), 2);
                assert_eq!(
                    arena.get_cleanup_slice(cleanups),
                    &[CleanupAction::RaiiDtor {
                        var: g_var,
                        dtor: dtor_decl
                    }]
                );
            }
            _ => panic!("expected Scope"),
        }
    }
}

#[cfg(test)]
mod floating_tests {
    use super::FpTest::*;

    #[test]
    fn class_argument_order_and_x87_explicit_integer_bit() {
        for (bits, shift, max, integer) in [
            (32, 23, 255, 0),
            (64, 52, 2047, 0),
            (80, 64, 32767, 1u128 << 63),
            (128, 112, 32767, 0),
        ] {
            let inf = (max << shift) | integer;
            for (raw, class) in [
                (0, 4),
                (1, 3),
                ((1 << shift) | integer, 2),
                (inf, 1),
                (inf | 1, 0),
            ] {
                for sign in [0, 1] {
                    let value = raw | ((sign as u128) << (bits - 1));
                    assert_eq!(Class.eval(bits, value), Some(class));
                    assert_eq!(Sign.eval(bits, value), Some(sign));
                    assert_eq!(
                        InfSign.eval(bits, value),
                        Some(if class == 1 { 1 - 2 * sign } else { 0 })
                    );
                }
            }
        }
        let pseudo = (1u128 << 63) | 17;
        let unnormal = (1u128 << 64) | 17;
        for (raw, class) in [(pseudo, 2), (unnormal, 0), (32767u128 << 64, 0)] {
            assert_eq!(Class.eval(80, raw), Some(class));
            assert_eq!(Normal.eval(80, raw), Some(i32::from(class == 2)));
            assert_eq!(Finite.eval(80, raw), Some(i32::from(class == 2)));
            assert_eq!(Nan.eval(80, raw), Some(i32::from(class == 0)));
        }
    }
}

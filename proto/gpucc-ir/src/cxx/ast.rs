//! Clean-Room C++17/20 & Single-Source CUDA Syntactic AST.

use crate::constexpr_eval::ConstBinOp;
use crate::hir::ExecSpace;
use crate::itanium_mangle::{AbiLinkage, BuiltinType, OperatorKind};

#[derive(Clone, Debug, PartialEq)]
pub(super) struct CxxQualName {
    pub(super) global_root: bool,
    pub(super) segments: Vec<(String, Option<Vec<CxxTemplateArgExpr>>)>,
}

impl CxxQualName {
    pub(super) fn simple(name: impl Into<String>) -> Self {
        Self {
            global_root: false,
            segments: vec![(name.into(), None)],
        }
    }

    pub(super) fn as_single_ident(&self) -> Option<&str> {
        if !self.global_root && self.segments.len() == 1 && self.segments[0].1.is_none() {
            Some(self.segments[0].0.as_str())
        } else {
            None
        }
    }
}

/// GCC / Clang / `libstdc++` compiler type-trait builtins (`<type_traits>` & `<utility>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TypeTraitKind {
    IsSame,
    IsTrivial,
    IsTriviallyCopyable,
    IsStandardLayout,
    IsPod,
    IsEmpty,
    IsEnum,
    IsUnion,
    IsClass,
    IsPolymorphic,
    IsAbstract,
    IsFinal,
    IsBaseOf,
    IsConstructible,
    IsTriviallyConstructible,
    IsNothrowConstructible,
    IsAssignable,
    IsTriviallyAssignable,
    IsNothrowAssignable,
    HasTrivialDestructor,
    HasVirtualDestructor,
    IsAggregate,
    IsConvertible,
    IsNothrowConvertible,
    IsLiteralType,
    HasUniqueObjectRepresentations,
}

impl TypeTraitKind {
    pub(super) fn from_builtin_name(name: &str) -> Option<Self> {
        Some(match name {
            "__is_same" | "__is_same_as" => Self::IsSame,
            "__is_trivial" => Self::IsTrivial,
            "__is_trivially_copyable" => Self::IsTriviallyCopyable,
            "__is_standard_layout" => Self::IsStandardLayout,
            "__is_pod" => Self::IsPod,
            "__is_empty" => Self::IsEmpty,
            "__is_enum" => Self::IsEnum,
            "__is_union" => Self::IsUnion,
            "__is_class" => Self::IsClass,
            "__is_polymorphic" => Self::IsPolymorphic,
            "__is_abstract" => Self::IsAbstract,
            "__is_final" => Self::IsFinal,
            "__is_base_of" => Self::IsBaseOf,
            "__is_constructible" => Self::IsConstructible,
            "__is_trivially_constructible" => Self::IsTriviallyConstructible,
            "__is_nothrow_constructible" => Self::IsNothrowConstructible,
            "__is_assignable" => Self::IsAssignable,
            "__is_trivially_assignable" => Self::IsTriviallyAssignable,
            "__is_nothrow_assignable" => Self::IsNothrowAssignable,
            "__has_trivial_destructor" | "__is_trivially_destructible" => {
                Self::HasTrivialDestructor
            }
            "__has_virtual_destructor" => Self::HasVirtualDestructor,
            "__is_aggregate" => Self::IsAggregate,
            "__is_convertible" | "__is_convertible_to" => Self::IsConvertible,
            "__is_nothrow_convertible" => Self::IsNothrowConvertible,
            "__is_literal_type" => Self::IsLiteralType,
            "__has_unique_object_representations" => Self::HasUniqueObjectRepresentations,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum CxxTemplateArgExpr {
    Type(CxxTypeExpr),
    Expr(CxxExpr),
    PackExpand(Box<CxxTemplateArgExpr>),
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum CxxTypeExpr {
    Builtin(BuiltinType),
    Auto,
    Named(CxxQualName),
    Const(Box<CxxTypeExpr>),
    Volatile(Box<CxxTypeExpr>),
    Ptr(Box<CxxTypeExpr>),
    LValueRef(Box<CxxTypeExpr>),
    RValueRef(Box<CxxTypeExpr>),
    Array(Box<CxxTypeExpr>, Option<Box<CxxExpr>>),
    PackExpand(Box<CxxTypeExpr>),
    /// GCC `libstdc++` `__underlying_type(T)` type-transformation intrinsic.
    UnderlyingType(Box<CxxTypeExpr>),
    /// `decltype(expr)` / `__decltype(expr)`.
    Decltype(Box<CxxExpr>),
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum CxxTemplateParam {
    Type {
        name: String,
        is_pack: bool,
        default: Option<CxxTypeExpr>,
    },
    NonType {
        name: String,
        ty: CxxTypeExpr,
        is_pack: bool,
        default: Option<CxxExpr>,
    },
}

impl CxxTemplateParam {
    pub(super) fn name(&self) -> &str {
        match self {
            Self::Type { name, .. } | Self::NonType { name, .. } => name,
        }
    }

    pub(super) fn is_pack(&self) -> bool {
        match self {
            Self::Type { is_pack, .. } | Self::NonType { is_pack, .. } => *is_pack,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UnaryOp {
    Plus,
    Neg,
    LogNot,
    BitNot,
    Deref,
    AddrOf,
    PreInc,
    PreDec,
    PostInc,
    PostDec,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BinOp {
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
    Comma,
}

impl BinOp {
    pub(super) fn compound_base(self) -> Option<BinOp> {
        match self {
            Self::AddAssign => Some(Self::Add),
            Self::SubAssign => Some(Self::Sub),
            Self::MulAssign => Some(Self::Mul),
            Self::DivAssign => Some(Self::Div),
            Self::RemAssign => Some(Self::Rem),
            Self::BitAndAssign => Some(Self::BitAnd),
            Self::BitOrAssign => Some(Self::BitOr),
            Self::BitXorAssign => Some(Self::BitXor),
            Self::ShlAssign => Some(Self::Shl),
            Self::ShrAssign => Some(Self::Shr),
            _ => None,
        }
    }

    pub(super) fn is_assignment(self) -> bool {
        self == Self::Assign || self.compound_base().is_some()
    }

    pub(super) fn to_operator_kind(self) -> Option<OperatorKind> {
        match self {
            Self::Add => Some(OperatorKind::Add),
            Self::Sub => Some(OperatorKind::Sub),
            Self::Mul => Some(OperatorKind::Mul),
            Self::Div => Some(OperatorKind::Div),
            Self::Rem => Some(OperatorKind::Rem),
            Self::BitAnd => Some(OperatorKind::BitAnd),
            Self::BitOr => Some(OperatorKind::BitOr),
            Self::BitXor => Some(OperatorKind::BitXor),
            Self::Shl => Some(OperatorKind::Shl),
            Self::Shr => Some(OperatorKind::Shr),
            Self::Eq => Some(OperatorKind::Eq),
            Self::Ne => Some(OperatorKind::Ne),
            Self::Lt => Some(OperatorKind::Lt),
            Self::Le => Some(OperatorKind::Le),
            Self::Gt => Some(OperatorKind::Gt),
            Self::Ge => Some(OperatorKind::Ge),
            Self::LogAnd => Some(OperatorKind::LogAnd),
            Self::LogOr => Some(OperatorKind::LogOr),
            Self::Assign => Some(OperatorKind::Assign),
            Self::AddAssign => Some(OperatorKind::AddAssign),
            Self::SubAssign => Some(OperatorKind::SubAssign),
            Self::MulAssign => Some(OperatorKind::MulAssign),
            Self::DivAssign => Some(OperatorKind::DivAssign),
            Self::RemAssign => Some(OperatorKind::RemAssign),
            Self::BitAndAssign => Some(OperatorKind::BitAndAssign),
            Self::BitOrAssign => Some(OperatorKind::BitOrAssign),
            Self::BitXorAssign => Some(OperatorKind::BitXorAssign),
            Self::ShlAssign => Some(OperatorKind::ShlAssign),
            Self::ShrAssign => Some(OperatorKind::ShrAssign),
            Self::Comma => Some(OperatorKind::Comma),
        }
    }

    pub(super) fn to_const_binop(self) -> Option<ConstBinOp> {
        match self {
            Self::Add => Some(ConstBinOp::Add),
            Self::Sub => Some(ConstBinOp::Sub),
            Self::Mul => Some(ConstBinOp::Mul),
            Self::Div => Some(ConstBinOp::Div),
            Self::Rem => Some(ConstBinOp::Rem),
            Self::BitAnd => Some(ConstBinOp::BitAnd),
            Self::BitOr => Some(ConstBinOp::BitOr),
            Self::BitXor => Some(ConstBinOp::BitXor),
            Self::Shl => Some(ConstBinOp::Shl),
            Self::Shr => Some(ConstBinOp::Shr),
            Self::Eq => Some(ConstBinOp::Eq),
            Self::Ne => Some(ConstBinOp::Ne),
            Self::Lt => Some(ConstBinOp::Lt),
            Self::Le => Some(ConstBinOp::Le),
            Self::Gt => Some(ConstBinOp::Gt),
            Self::Ge => Some(ConstBinOp::Ge),
            Self::LogAnd => Some(ConstBinOp::LogAnd),
            Self::LogOr => Some(ConstBinOp::LogOr),
            Self::Comma => Some(ConstBinOp::Comma),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CaptureDefault {
    None,
    ByValue,
    ByRef,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum LambdaCaptureItem {
    ByValue(String),
    ByRef(String),
    This,
    Init {
        name: String,
        is_ref: bool,
        expr: CxxExpr,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum CxxCallArg {
    Single(CxxExpr),
    PackExpand(CxxExpr),
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct CxxParamDecl {
    pub(super) ty: CxxTypeExpr,
    pub(super) name: String,
    pub(super) is_pack: bool,
    pub(super) default: Option<CxxExpr>,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct CxxInlineAsmAst {
    pub(super) template: String,
    pub(super) is_volatile: bool,
    pub(super) outputs: Vec<(String, CxxExpr)>,
    pub(super) inputs: Vec<(String, CxxExpr)>,
    pub(super) clobbers: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum CxxExpr {
    IntLit {
        val: i128,
        builtin: BuiltinType,
    },
    FloatLit(f32),
    Float64Lit(f64),
    BoolLit(bool),
    CharLit(i8),
    StringLit(String),
    Nullptr,
    This,
    Name(CxxQualName),
    SizeofPack(String),
    SizeofType(CxxTypeExpr),
    SizeofExpr(Box<CxxExpr>),
    AlignofType(CxxTypeExpr),
    AlignofExpr(Box<CxxExpr>),
    TypeTrait {
        kind: TypeTraitKind,
        args: Vec<CxxTypeExpr>,
    },
    /// GCC `libstdc++` `__integer_pack(N)` (expanded by `...` into `0, 1, ..., N - 1`).
    IntegerPack(Box<CxxExpr>),
    NoexceptExpr(Box<CxxExpr>),
    IsConstantEvaluated,
    Unary {
        op: UnaryOp,
        expr: Box<CxxExpr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<CxxExpr>,
        rhs: Box<CxxExpr>,
    },
    Ternary {
        cond: Box<CxxExpr>,
        then_e: Box<CxxExpr>,
        else_e: Box<CxxExpr>,
    },
    Cast {
        ty: CxxTypeExpr,
        expr: Box<CxxExpr>,
    },
    Member {
        base: Box<CxxExpr>,
        qualifier: Option<CxxQualName>,
        field: String,
        is_arrow: bool,
        template_args: Option<Vec<CxxTemplateArgExpr>>,
    },
    Index {
        base: Box<CxxExpr>,
        index: Box<CxxExpr>,
    },
    Call {
        callee: Box<CxxExpr>,
        args: Vec<CxxCallArg>,
    },
    /// Single-source CUDA kernel launch `callee<<<grid, block[, smem[, stream]]>>>(args...)`.
    CudaLaunch {
        callee: Box<CxxExpr>,
        config: Vec<CxxExpr>,
        args: Vec<CxxCallArg>,
    },
    Construct {
        ty: CxxTypeExpr,
        args: Vec<CxxCallArg>,
        is_brace: bool,
    },
    InitList(Vec<CxxExpr>),
    /// C++17 fold expression:
    /// - Unary left `(... op E)`: `lhs = E, rhs = None, is_unary_left = true`
    /// - Unary right `(E op ...)`: `lhs = E, rhs = None, is_unary_left = false`
    /// - Binary `(A op ... op B)`: `lhs = A, rhs = Some(B)` (left vs right determined by which side holds pack!)
    Fold {
        op: BinOp,
        lhs: Box<CxxExpr>,
        rhs: Option<Box<CxxExpr>>,
        is_unary_left: bool,
    },
    Lambda {
        capture_default: CaptureDefault,
        captures: Vec<LambdaCaptureItem>,
        exec_space: Option<ExecSpace>,
        is_constexpr: bool,
        is_mutable: bool,
        params: Vec<CxxParamDecl>,
        ret_ty: Option<CxxTypeExpr>,
        body: Vec<CxxStmt>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum VarInit {
    None,
    Copy(CxxExpr),
    DirectParens(Vec<CxxCallArg>),
    DirectBraces(Vec<CxxCallArg>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CxxVarStorage {
    Auto,
    SharedStatic,
    SharedExternDynamic,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum CxxStmt {
    Block(Vec<CxxStmt>),
    VarDecl {
        is_constexpr: bool,
        storage: CxxVarStorage,
        ty: CxxTypeExpr,
        name: String,
        array_dims: Vec<Option<CxxExpr>>,
        init: VarInit,
    },
    UsingAlias {
        name: String,
        target: CxxTypeExpr,
    },
    StaticAssert {
        cond: CxxExpr,
        message: String,
    },
    Expr(CxxExpr),
    If {
        is_constexpr: bool,
        cond: CxxExpr,
        then_branch: Box<CxxStmt>,
        else_branch: Option<Box<CxxStmt>>,
    },
    While {
        cond: CxxExpr,
        body: Box<CxxStmt>,
    },
    DoWhile {
        body: Box<CxxStmt>,
        cond: CxxExpr,
    },
    For {
        init: Option<Box<CxxStmt>>,
        cond: Option<CxxExpr>,
        step: Option<CxxExpr>,
        body: Box<CxxStmt>,
    },
    Return(Option<CxxExpr>),
    Break,
    Continue,
    InlineAsm(CxxInlineAsmAst),
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct MemberInit {
    pub(super) target: CxxQualName,
    pub(super) is_brace: bool,
    pub(super) args: Vec<CxxCallArg>,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum FuncSpecialKind {
    Normal,
    Constructor { inits: Vec<MemberInit> },
    Destructor,
    Operator(OperatorKind),
}

#[derive(Clone, Debug)]
pub(super) struct CxxFuncAst {
    pub(super) tu_idx: usize,
    pub(super) ns_path: Vec<String>,
    pub(super) enclosing_class: Option<CxxQualName>,
    pub(super) tparams: Vec<CxxTemplateParam>,
    pub(super) linkage: AbiLinkage,
    pub(super) is_static: bool,
    pub(super) is_constexpr: bool,
    pub(super) is_const_method: bool,
    pub(super) is_virtual: bool,
    pub(super) is_pure_virtual: bool,
    pub(super) is_override: bool,
    pub(super) is_final: bool,
    pub(super) is_deleted: bool,
    pub(super) is_defaulted: bool,
    pub(super) is_noexcept: bool,
    pub(super) exec_space: ExecSpace,
    pub(super) has_explicit_exec_space: bool,
    pub(super) launch_bounds: Option<(CxxExpr, Option<CxxExpr>)>,
    pub(super) name: String,
    pub(super) special: FuncSpecialKind,
    pub(super) ret_ty: CxxTypeExpr,
    pub(super) params: Vec<CxxParamDecl>,
    pub(super) body: Option<Vec<CxxStmt>>,
}

#[derive(Clone, Debug)]
pub(super) struct CxxFieldAst {
    pub(super) name: String,
    pub(super) ty: CxxTypeExpr,
    pub(super) default_init: Option<CxxExpr>,
}

#[derive(Clone, Debug)]
pub(super) struct CxxStaticConstAst {
    pub(super) name: String,
    pub(super) ty: CxxTypeExpr,
    pub(super) init: CxxExpr,
}

#[derive(Clone, Debug)]
pub(super) struct CxxEnumAst {
    pub(super) ns_path: Vec<String>,
    pub(super) name: String,
    pub(super) is_scoped: bool,
    pub(super) underlying_ty: Option<CxxTypeExpr>,
    pub(super) enumerators: Vec<(String, Option<CxxExpr>)>,
}

#[derive(Clone, Debug)]
pub(super) struct CxxAliasAst {
    pub(super) ns_path: Vec<String>,
    pub(super) tparams: Vec<CxxTemplateParam>,
    pub(super) name: String,
    pub(super) target: CxxTypeExpr,
}

#[derive(Clone, Debug)]
pub(super) struct CxxConstantVarAst {
    pub(super) ns_path: Vec<String>,
    pub(super) name: String,
    pub(super) elem_ty: CxxTypeExpr,
    pub(super) array_len: Option<Option<CxxExpr>>,
    pub(super) is_static: bool,
    pub(super) is_extern: bool,
    pub(super) init: Option<CxxExpr>,
}

#[derive(Clone, Debug)]
pub(super) struct CxxClassAst {
    pub(super) ns_path: Vec<String>,
    pub(super) name: String,
    pub(super) is_union: bool,
    pub(super) is_final: bool,
    pub(super) bases: Vec<CxxTypeExpr>,
    pub(super) tparams: Vec<CxxTemplateParam>,
    /// `None` = primary template / concrete struct;
    /// `Some(pattern_args)` = explicit specialization (`tparams.is_empty()`) or partial specialization!
    pub(super) spec_pattern: Option<Vec<CxxTemplateArgExpr>>,
    pub(super) fields: Vec<CxxFieldAst>,
    pub(super) static_consts: Vec<CxxStaticConstAst>,
    pub(super) type_aliases: Vec<(String, CxxTypeExpr)>,
    pub(super) alias_templates: Vec<(Vec<CxxTemplateParam>, String, CxxTypeExpr)>,
    pub(super) enums: Vec<CxxEnumAst>,
    pub(super) static_asserts: Vec<(CxxExpr, String)>,
    pub(super) methods: Vec<CxxFuncAst>,
    pub(super) has_body: bool,
}

#[derive(Clone, Debug)]
pub(super) struct ExplicitFuncInstAst {
    pub(super) ns_path: Vec<String>,
    pub(super) qual_name: CxxQualName,
    pub(super) params: Vec<CxxParamDecl>,
}

#[derive(Default)]
pub(super) struct CxxParsedUnit {
    pub(super) global_consts: Vec<(Vec<String>, String, CxxTypeExpr, CxxExpr)>,
    pub(super) constant_vars: Vec<CxxConstantVarAst>,
    pub(super) aliases: Vec<CxxAliasAst>,
    pub(super) enums: Vec<CxxEnumAst>,
    pub(super) using_namespaces: Vec<(Vec<String>, Vec<String>)>,
    pub(super) static_asserts: Vec<(Vec<String>, CxxExpr, String)>,
    pub(super) classes: Vec<CxxClassAst>,
    pub(super) funcs: Vec<CxxFuncAst>,
    pub(super) explicit_insts: Vec<ExplicitFuncInstAst>,
}

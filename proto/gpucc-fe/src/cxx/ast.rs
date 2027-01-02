//! Clean-Room C++17/20 & Single-Source CUDA Syntactic AST.

use crate::itanium_mangle::{AbiLinkage, BuiltinType, FnRefQual, OperatorKind};
use gpucc_ir::constexpr_eval::ConstBinOp;
use gpucc_ir::mir::ExecSpace;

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
    IsFunction,
    IsPointer,
    IsReference,
    IsLValueReference,
    IsRValueReference,
    IsMemberPointer,
    IsMemberObjectPointer,
    IsMemberFunctionPointer,
    IsObject,
    IsScalar,
    IsCompound,
    IsFundamental,
    IsArithmetic,
    IsIntegral,
    IsFloatingPoint,
    IsVoid,
    IsNullPointer,
    IsConst,
    IsVolatile,
    IsSigned,
    IsUnsigned,
    IsArray,
    IsBoundedArray,
    IsUnboundedArray,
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
    IsDestructible,
    IsNothrowDestructible,
    HasTrivialDestructor,
    HasVirtualDestructor,
    IsAggregate,
    IsConvertible,
    IsNothrowConvertible,
    IsLiteralType,
    HasUniqueObjectRepresentations,
    ReferenceConvertsFromTemporary,
    ReferenceConstructsFromTemporary,
    IsLayoutCompatible,
    IsPointerInterconvertibleBaseOf,
    IsInvocable,
    IsNothrowInvocable,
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
            "__is_function" => Self::IsFunction,
            "__is_pointer" => Self::IsPointer,
            "__is_reference" => Self::IsReference,
            "__is_lvalue_reference" => Self::IsLValueReference,
            "__is_rvalue_reference" => Self::IsRValueReference,
            "__is_member_pointer" => Self::IsMemberPointer,
            "__is_member_object_pointer" => Self::IsMemberObjectPointer,
            "__is_member_function_pointer" => Self::IsMemberFunctionPointer,
            "__is_object" => Self::IsObject,
            "__is_scalar" => Self::IsScalar,
            "__is_compound" => Self::IsCompound,
            "__is_fundamental" => Self::IsFundamental,
            "__is_arithmetic" => Self::IsArithmetic,
            "__is_integral" => Self::IsIntegral,
            "__is_floating_point" => Self::IsFloatingPoint,
            "__is_void" => Self::IsVoid,
            "__is_null_pointer" | "__is_nullptr_t" => Self::IsNullPointer,
            "__is_const" => Self::IsConst,
            "__is_volatile" => Self::IsVolatile,
            "__is_signed" => Self::IsSigned,
            "__is_unsigned" => Self::IsUnsigned,
            "__is_array" => Self::IsArray,
            "__is_bounded_array" => Self::IsBoundedArray,
            "__is_unbounded_array" => Self::IsUnboundedArray,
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
            "__is_destructible" => Self::IsDestructible,
            "__is_nothrow_destructible" => Self::IsNothrowDestructible,
            "__has_trivial_destructor" | "__is_trivially_destructible" => {
                Self::HasTrivialDestructor
            }
            "__has_virtual_destructor" => Self::HasVirtualDestructor,
            "__is_aggregate" => Self::IsAggregate,
            "__is_convertible" | "__is_convertible_to" => Self::IsConvertible,
            "__is_nothrow_convertible" => Self::IsNothrowConvertible,
            "__is_literal_type" => Self::IsLiteralType,
            "__has_unique_object_representations" => Self::HasUniqueObjectRepresentations,
            "__reference_converts_from_temporary" => Self::ReferenceConvertsFromTemporary,
            "__reference_constructs_from_temporary" => Self::ReferenceConstructsFromTemporary,
            "__is_layout_compatible" => Self::IsLayoutCompatible,
            "__is_pointer_interconvertible_base_of" => Self::IsPointerInterconvertibleBaseOf,
            "__is_invocable" => Self::IsInvocable,
            "__is_nothrow_invocable" => Self::IsNothrowInvocable,
            _ => return None,
        })
    }
}

/// GCC / Clang `libstdc++` compiler type-transformation intrinsics (`__remove_cv(T)`, `__decay(T)`, ...).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TypeTransformKind {
    RemoveCv,
    RemoveConst,
    RemoveVolatile,
    RemoveReference,
    RemoveCvRef,
    RemovePointer,
    RemoveExtent,
    RemoveAllExtents,
    AddLValueReference,
    AddRValueReference,
    AddPointer,
    Decay,
    MakeUnsigned,
    MakeSigned,
}

impl TypeTransformKind {
    pub(super) fn from_builtin_name(name: &str) -> Option<Self> {
        Some(match name {
            "__remove_cv" => Self::RemoveCv,
            "__remove_const" => Self::RemoveConst,
            "__remove_volatile" => Self::RemoveVolatile,
            "__remove_reference" => Self::RemoveReference,
            "__remove_cvref" => Self::RemoveCvRef,
            "__remove_pointer" => Self::RemovePointer,
            "__remove_extent" => Self::RemoveExtent,
            "__remove_all_extents" => Self::RemoveAllExtents,
            "__add_lvalue_reference" => Self::AddLValueReference,
            "__add_rvalue_reference" => Self::AddRValueReference,
            "__add_pointer" => Self::AddPointer,
            "__decay" => Self::Decay,
            "__make_unsigned" => Self::MakeUnsigned,
            "__make_signed" => Self::MakeSigned,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum CxxAlignSpec {
    /// Bare `__attribute__((aligned))` / `[[gnu::aligned]]` (16 bytes on LP64).
    DefaultGnu,
    /// `alignas(expr)` / `_Alignas(expr)` / `__attribute__((aligned(expr)))`.
    Expr(CxxExpr),
    /// `alignas(Type)` / `_Alignas(Type)` (or NTTP / constexpr qualified name).
    Type(CxxTypeExpr),
    /// C++17 pack expansion `alignas(Ts...)` (or NTTP pack `alignas(Ns...)`).
    PackType(CxxTypeExpr),
    /// C++17 pack expansion `alignas((expr)...)`.
    PackExpr(CxxExpr),
}

/// CUDA keywords are also spelled as GNU attributes after preprocessing host_defines.h.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct CudaAttrs {
    pub(super) host: bool,
    pub(super) device: bool,
    pub(super) global: bool,
    pub(super) constant: bool,
    pub(super) shared: bool,
    pub(super) launch_bounds: Option<Box<(CxxExpr, Option<CxxExpr>)>>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct CxxParsedAttrs {
    pub(super) cuda: CudaAttrs,
    pub(super) is_packed: bool,
    pub(super) align_specs: Vec<CxxAlignSpec>,
    pub(super) vector_bytes: Option<CxxExpr>,
}

impl CxxParsedAttrs {
    pub(super) fn merge(&mut self, other: Self) {
        self.cuda.host |= other.cuda.host;
        self.cuda.device |= other.cuda.device;
        self.cuda.global |= other.cuda.global;
        self.cuda.constant |= other.cuda.constant;
        self.cuda.shared |= other.cuda.shared;
        if other.cuda.launch_bounds.is_some() {
            self.cuda.launch_bounds = other.cuda.launch_bounds;
        }
        self.is_packed |= other.is_packed;
        self.align_specs.extend(other.align_specs);
        if other.vector_bytes.is_some() {
            self.vector_bytes = other.vector_bytes;
        }
    }
}

pub(super) fn peel_type_attrs(ty: CxxTypeExpr, out: &mut CxxParsedAttrs) -> CxxTypeExpr {
    match ty {
        CxxTypeExpr::Attributed {
            inner,
            is_packed,
            align_specs,
        } => {
            out.is_packed |= is_packed;
            out.align_specs.extend(align_specs);
            peel_type_attrs(*inner, out)
        }
        CxxTypeExpr::Const(inner) => {
            CxxTypeExpr::Const(Box::new(peel_type_attrs(*inner, out)))
        }
        CxxTypeExpr::Volatile(inner) => {
            CxxTypeExpr::Volatile(Box::new(peel_type_attrs(*inner, out)))
        }
        other => other,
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
    /// `decltype(auto)`.
    DecltypeAuto,
    /// C++20 constrained `Concept auto` / `Concept<Args...> auto`.
    AutoConstrained(CxxQualName),
    Named(CxxQualName),
    Const(Box<CxxTypeExpr>),
    Volatile(Box<CxxTypeExpr>),
    Ptr(Box<CxxTypeExpr>),
    LValueRef(Box<CxxTypeExpr>),
    RValueRef(Box<CxxTypeExpr>),
    Array(Box<CxxTypeExpr>, Option<Box<CxxExpr>>),
    /// Bare function type `R(Args...) [cv] [ref] [noexcept]`.
    Function {
        ret: Box<CxxTypeExpr>,
        params: Vec<CxxTypeExpr>,
        is_variadic: bool,
        is_const: bool,
        is_volatile: bool,
        ref_qual: FnRefQual,
        is_noexcept: bool,
    },
    /// Pointer-to-member `T C::*` or `R (C::*)(Args...) [cv] [ref] [noexcept]`.
    MemberPtr {
        class_ty: Box<CxxTypeExpr>,
        member_ty: Box<CxxTypeExpr>,
    },
    PackExpand(Box<CxxTypeExpr>),
    /// GCC `libstdc++` `__underlying_type(T)` type-transformation intrinsic.
    UnderlyingType(Box<CxxTypeExpr>),
    /// GCC / Clang type-transformation intrinsic (`__remove_cv(T)`, `__decay(T)`, ...).
    TypeTransform {
        kind: TypeTransformKind,
        arg: Box<CxxTypeExpr>,
    },
    /// `decltype(expr)` / `__decltype(expr)` (`is_parenthesized_id == true` for `decltype((x))`).
    Decltype {
        expr: Box<CxxExpr>,
        is_parenthesized_id: bool,
    },
    /// GNU / Clang `__attribute__((vector_size(bytes)))` / `[[gnu::vector_size(bytes)]]`.
    VectorBytes {
        elem: Box<CxxTypeExpr>,
        bytes: Box<CxxExpr>,
    },
    /// Inline layout attributes (`packed` / `aligned` / `alignas`) attached to a type specifier.
    Attributed {
        inner: Box<CxxTypeExpr>,
        is_packed: bool,
        align_specs: Vec<CxxAlignSpec>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum CxxTemplateParam {
    Type {
        name: String,
        is_pack: bool,
        default: Option<CxxTypeExpr>,
        /// Optional C++20 type-constraint `template<Concept T>` or `template<Concept<U> T>`.
        constraint: Option<CxxQualName>,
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
    Spaceship,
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
            Self::Spaceship => Some(OperatorKind::Spaceship),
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
pub(super) enum CxxOffsetofStep {
    Field(String),
    Index(Box<CxxExpr>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CastKind {
    Static,
    Reinterpret,
    Other,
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
    Offsetof {
        ty: Box<CxxTypeExpr>,
        steps: Vec<CxxOffsetofStep>,
    },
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
        kind: CastKind,
        ty: CxxTypeExpr,
        expr: Box<CxxExpr>,
    },
    Member {
        base: Box<CxxExpr>,
        qualifier: Option<CxxQualName>,
        field: String,
        is_arrow: bool,
        template_args: Option<Vec<CxxTemplateArgExpr>>,
        /// `v.operator Vec<U>()` names a conversion-type-id, not template arguments.
        conversion_type: Option<Box<CxxTypeExpr>>,
    },
    /// Pointer-to-member access `obj.*pm` (`is_arrow == false`) or `ptr->*pm` (`is_arrow == true`).
    MemberPtrAccess {
        base: Box<CxxExpr>,
        member_ptr: Box<CxxExpr>,
        is_arrow: bool,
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
    /// Pack expansion element `pattern...` inside an initializer list `{ expr... }`.
    PackExpand(Box<CxxExpr>),
    /// C++26 pack indexing `Pack...[index]` (used in GCC 16 `<bits/utility.h>`).
    PackIndex {
        pack_name: String,
        index: Box<CxxExpr>,
    },
    /// C++20 `requires [(Params...)] { reqs...; }` expression.
    Requires {
        params: Vec<CxxParamDecl>,
        reqs: Vec<RequiresItem>,
    },
    /// C++ `throw [expr]` expression.
    Throw(Option<Box<CxxExpr>>),
    /// `[::]new [(placement)] T [(args) | {args}]` or `new T[len]`. `has_init` is false for
    /// default-initialization (`new T`).
    New {
        placement: Option<Box<CxxExpr>>,
        ty: CxxTypeExpr,
        args: Vec<CxxCallArg>,
        has_init: bool,
        is_brace: bool,
        array_len: Option<Box<CxxExpr>>,
    },
    /// `[::]delete expr` / `[::]delete[] expr`.
    Delete { is_array: bool, expr: Box<CxxExpr> },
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
pub(super) enum RequiresItem {
    /// `expr;`
    Simple(CxxExpr),
    /// `typename T::type;`
    Type(CxxTypeExpr),
    /// `{ expr } [noexcept] [-> TypeOrConcept];`
    Compound {
        expr: CxxExpr,
        is_noexcept: bool,
        ret_constraint: Option<CxxTypeExpr>,
    },
    /// `requires constraint_expr;`
    Nested(CxxExpr),
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct CxxCatchClause {
    /// `Some((ty, opt_name))` for `catch (const T& e)`, `None` for `catch (...)`.
    pub(super) param: Option<(CxxTypeExpr, Option<String>)>,
    pub(super) body: Vec<CxxStmt>,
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
    NonAutomatic {
        is_extern: bool,
        is_thread_local: bool,
    },
    SharedStatic,
    SharedExternDynamic,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum CxxStmt {
    Block(Vec<CxxStmt>),
    /// Same-scope sequence, e.g. `T a = 1, *b = &a;` or `label: int x;`.
    /// Unlike a `Block`, this introduces no new bindings scope.
    DeclGroup(Vec<CxxStmt>),
    VarDecl {
        is_constexpr: bool,
        storage: CxxVarStorage,
        ty: CxxTypeExpr,
        name: String,
        array_dims: Vec<Option<CxxExpr>>,
        align_specs: Vec<CxxAlignSpec>,
        init: VarInit,
    },
    UsingAlias {
        name: String,
        target: CxxTypeExpr,
        align_specs: Vec<CxxAlignSpec>,
        allow_underalign: bool,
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
    /// `switch (cond) { ... }`: `cases` / `default_idx` give, for each label, the index in
    /// `body` of the statement it precedes (`body.len()` for a label at the closing brace).
    Switch {
        cond: CxxExpr,
        body: Vec<CxxStmt>,
        cases: Vec<(CxxExpr, u32)>,
        default_idx: Option<u32>,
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
    Label(String),
    Goto(String),
    Return(Option<CxxExpr>),
    Break,
    Continue,
    TryCatch {
        try_body: Vec<CxxStmt>,
        catches: Vec<CxxCatchClause>,
    },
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
    ConversionOp(CxxTypeExpr),
}

#[derive(Clone, Debug)]
pub(super) struct CxxFuncAst {
    pub(super) tu_idx: usize,
    pub(super) ns_path: Vec<String>,
    pub(super) enclosing_class: Option<CxxQualName>,
    pub(super) tparams: Vec<CxxTemplateParam>,
    pub(super) requires_clause: Option<CxxExpr>,
    pub(super) linkage: AbiLinkage,
    pub(super) is_static: bool,
    pub(super) is_constexpr: bool,
    pub(super) is_const_method: bool,
    pub(super) ref_qual: FnRefQual,
    pub(super) is_c_variadic: bool,
    /// Declared `inline` / `constexpr` (an inline function: vague linkage, one definition per
    /// program merged by the linker).
    pub(super) is_inline: bool,
    /// Declaration written inside a class body (with a body it is implicitly inline).
    pub(super) in_class: bool,
    /// `explicit` constructor / conversion function (never used for implicit conversions).
    pub(super) is_explicit: bool,
    pub(super) is_virtual: bool,
    pub(super) is_pure_virtual: bool,
    pub(super) is_override: bool,
    pub(super) is_final: bool,
    pub(super) is_deleted: bool,
    pub(super) is_defaulted: bool,
    pub(super) is_noexcept: bool,
    pub(super) noexcept_expr: Option<CxxExpr>,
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
    pub(super) bit_width: Option<CxxExpr>,
    pub(super) is_packed: bool,
    pub(super) align_specs: Vec<CxxAlignSpec>,
    pub(super) default_init: Option<CxxExpr>,
}

#[derive(Clone, Debug)]
pub(super) struct CxxStaticConstAst {
    pub(super) preceding_aliases: usize,
    pub(super) name: String,
    pub(super) ty: CxxTypeExpr,
    pub(super) init: CxxExpr,
}

#[derive(Clone, Debug)]
pub(super) struct CxxEnumAst {
    pub(super) ns_path: Vec<String>,
    pub(super) name: String,
    pub(super) is_scoped: bool,
    pub(super) is_packed: bool,
    pub(super) underlying_ty: Option<CxxTypeExpr>,
    pub(super) enumerators: Vec<(String, Option<CxxExpr>)>,
}

#[derive(Clone, Debug)]
pub(super) struct CxxGlobalVarAst {
    pub(super) ns_path: Vec<String>,
    pub(super) name: String,
    pub(super) ty: CxxTypeExpr,
    pub(super) linkage: AbiLinkage,
    pub(super) is_static: bool,
    pub(super) is_extern: bool,
    pub(super) is_inline: bool,
    pub(super) is_thread_local: bool,
    pub(super) is_constexpr: bool,
    pub(super) align_specs: Vec<CxxAlignSpec>,
    pub(super) init: Option<CxxExpr>,
}

#[derive(Clone, Debug)]
pub(super) struct CxxAliasAst {
    pub(super) ns_path: Vec<String>,
    pub(super) tparams: Vec<CxxTemplateParam>,
    pub(super) name: String,
    pub(super) target: CxxTypeExpr,
    pub(super) align_specs: Vec<CxxAlignSpec>,
    pub(super) allow_underalign: bool,
}

#[derive(Clone, Debug)]
pub(super) struct CxxConstantVarAst {
    pub(super) ns_path: Vec<String>,
    pub(super) name: String,
    pub(super) elem_ty: CxxTypeExpr,
    pub(super) array_len: Option<Option<CxxExpr>>,
    pub(super) is_static: bool,
    pub(super) is_extern: bool,
    pub(super) align_specs: Vec<CxxAlignSpec>,
    pub(super) init: Option<CxxExpr>,
}

#[derive(Clone, Debug)]
pub(super) struct CxxConceptAst {
    pub(super) ns_path: Vec<String>,
    pub(super) tparams: Vec<CxxTemplateParam>,
    pub(super) name: String,
    pub(super) expr: CxxExpr,
}

#[derive(Clone, Debug)]
pub(super) struct CxxVarTemplateAst {
    pub(super) ns_path: Vec<String>,
    pub(super) tparams: Vec<CxxTemplateParam>,
    pub(super) requires_clause: Option<CxxExpr>,
    pub(super) name: String,
    pub(super) spec_pattern: Option<Vec<CxxTemplateArgExpr>>,
    pub(super) ty: CxxTypeExpr,
    pub(super) init: CxxExpr,
}

#[derive(Clone, Debug)]
pub(super) struct CxxClassAst {
    pub(super) ns_path: Vec<String>,
    pub(super) name: String,
    pub(super) is_union: bool,
    pub(super) is_final: bool,
    pub(super) is_packed: bool,
    pub(super) align_specs: Vec<CxxAlignSpec>,
    pub(super) bases: Vec<(CxxTypeExpr, bool)>, // type and public accessibility
    pub(super) virtual_bases: Vec<usize>,
    pub(super) tparams: Vec<CxxTemplateParam>,
    pub(super) requires_clause: Option<CxxExpr>,
    /// `None` = primary template / concrete struct;
    /// `Some(pattern_args)` = explicit specialization (`tparams.is_empty()`) or partial specialization!
    pub(super) spec_pattern: Option<Vec<CxxTemplateArgExpr>>,
    pub(super) fields: Vec<CxxFieldAst>,
    pub(super) member_var_templates: Vec<CxxVarTemplateAst>,
    pub(super) static_consts: Vec<CxxStaticConstAst>,
    pub(super) type_aliases: Vec<(String, CxxTypeExpr)>,
    pub(super) alias_templates: Vec<(Vec<CxxTemplateParam>, String, CxxTypeExpr)>,
    pub(super) nested_classes: Vec<CxxClassAst>,
    pub(super) enums: Vec<CxxEnumAst>,
    pub(super) static_asserts: Vec<(CxxExpr, String)>,
    pub(super) using_members: Vec<String>,
    pub(super) methods: Vec<CxxFuncAst>,
    pub(super) friends: Vec<CxxFuncAst>,
    pub(super) has_body: bool,
}

impl CxxClassAst {
    pub(super) fn forward(
        ns_stack: &[String], name: String, is_union: bool, is_final: bool,
        tparams: Vec<CxxTemplateParam>, spec_pattern: Option<Vec<CxxTemplateArgExpr>>,
    ) -> Self {
        Self {
            ns_path: ns_stack.to_vec(),
            name,
            is_union,
            is_final,
            is_packed: false,
            align_specs: Vec::new(),
            bases: Vec::new(),
            virtual_bases: Vec::new(),
            tparams,
            requires_clause: None,
            spec_pattern,
            fields: Vec::new(),
            member_var_templates: Vec::new(),
            static_consts: Vec::new(),
            type_aliases: Vec::new(),
            alias_templates: Vec::new(),
            nested_classes: Vec::new(),
            enums: Vec::new(),
            static_asserts: Vec::new(),
            using_members: Vec::new(),
            methods: Vec::new(),
            friends: Vec::new(),
            has_body: false,
        }
    }

    pub(super) fn is_local(&self) -> bool {
        self.ns_path.iter().any(|part| part.starts_with("__local_scope_"))
    }
}

#[derive(Clone, Debug)]
pub(super) struct ExplicitFuncInstAst {
    pub(super) ns_path: Vec<String>,
    pub(super) qual_name: CxxQualName,
    pub(super) params: Vec<CxxParamDecl>,
}

#[derive(Default)]
pub(super) struct CxxParsedUnit {
    pub(super) global_vars: Vec<CxxGlobalVarAst>,
    pub(super) fn_ctor_dtor_attrs: Vec<(Vec<String>, String, Vec<Option<u16>>, Vec<Option<u16>>)>,
    pub(super) var_templates: Vec<CxxVarTemplateAst>,
    pub(super) concepts: Vec<CxxConceptAst>,
    pub(super) constant_vars: Vec<CxxConstantVarAst>,
    pub(super) aliases: Vec<CxxAliasAst>,
    pub(super) enums: Vec<CxxEnumAst>,
    pub(super) using_namespaces: Vec<(Vec<String>, Vec<String>)>,
    pub(super) static_asserts: Vec<(Vec<String>, CxxExpr, String)>,
    pub(super) classes: Vec<CxxClassAst>,
    pub(super) funcs: Vec<CxxFuncAst>,
    pub(super) explicit_insts: Vec<ExplicitFuncInstAst>,
    pub(super) func_specializations: Vec<(CxxFuncAst, Option<Vec<CxxTemplateArgExpr>>)>,
    pub(super) extern_functions: Vec<ExplicitFuncInstAst>,
    pub(super) extern_classes: Vec<(Vec<String>, CxxQualName)>,
}

/// Flattens `DeclGroup`s so callers that track "names declared so far" see each declarator as a
/// statement of the enclosing block.
pub(super) fn flatten_decl_groups(stmts: &[CxxStmt]) -> Vec<&CxxStmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            CxxStmt::DeclGroup(inner) => out.extend(flatten_decl_groups(inner)),
            other => out.push(other),
        }
    }
    out
}

impl CxxStmt {
    /// A terminator can't discard a later statement that contains a jump target.
    pub(super) fn has_label_or_goto(&self) -> bool {
        match self {
            Self::Label(_) | Self::Goto(_) => true,
            Self::Block(body) | Self::DeclGroup(body) | Self::Switch { body, .. } => {
                body.iter().any(Self::has_label_or_goto)
            }
            Self::If {
                then_branch,
                else_branch,
                ..
            } => {
                then_branch.has_label_or_goto()
                    || else_branch.as_deref().is_some_and(Self::has_label_or_goto)
            }
            Self::While { body, .. } | Self::DoWhile { body, .. } | Self::For { body, .. } => {
                body.has_label_or_goto()
            }
            Self::TryCatch { try_body, catches } => {
                try_body.iter().any(Self::has_label_or_goto)
                    || catches
                        .iter()
                        .any(|c| c.body.iter().any(Self::has_label_or_goto))
            }
            _ => false,
        }
    }
}

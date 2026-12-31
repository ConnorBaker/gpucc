//! Clean-Room Algebraic C++17/20 & Single-Source CUDA Frontend (`cxx_frontend`).
//!
//! Builds on `gpucc-ir`'s parallel algebraic passes:
//! - Pass 1 (`lexer`): Parallel `DfaEndo` lexical scan + SoA `TokTable`
//! - Pass 2 (`dyck`): Parallel `DyckMonoid` delimiter validation + `O(1)` `match_idx` jumps
//! - Pass 4 (`layout_euler`): Closed-form `AffineAlign` struct layout + Tarjan-Vishkin
//!   Euler-tour lexical scope tree driving deterministic LIFO RAII destructor emission
//!
//! Supported C++17/20 & CuTe/NCCL capabilities:
//! - Nested namespaces (`namespace a { namespace b { ... } }`, C++17 `namespace a::b { ... }`),
//!   `::` scope resolution, `using Alias = Type;`, `using namespace ...;`, and `extern "C"`
//! - `auto` variable & function return type deduction, `bool` (`true`/`false`), `nullptr`,
//!   `const` qualifiers, and `T&` / `const T&` / `T&&` references lowered as hidden non-null pointers
//! - `struct` / `class` methods (`this`), constructors (`C1`/`C2`, `: member_init(...)`, direct & brace init),
//!   and deterministic Euler-tour RAII destructors (`~T()` `D1`/`D2`) in reverse declaration order
//!   on block scope exit and prior to early `return`
//! - Class/struct templates, NTTPs (`template<int M, int N>`), default template arguments,
//!   explicit & partial template specialization (`template<int A, int B> struct Size<Shape<A, B>>`),
//!   function templates, and C++17 variadic parameter packs + fold expressions (`(xs + ...)`)
//! - Compile-time `constexpr` constants, `static constexpr` struct members, recursive/looping
//!   `constexpr` functions, `static_assert(expr, "msg")`, and `if constexpr` branch pruning
//! - Function & operator overloading (`+`, `-`, `*`, `/`, `==`, `!=`, `<`, `()`, `[]`, `+=`, ...)
//! - C++17 / CUDA `__host__ __device__` lambdas (`[=](int i) { ... }`, `[&](...) { ... }`)
//! - Exact Itanium C++ ABI (`_Z...`) mangling via `crate::itanium_mangle`

use std::collections::{HashMap, HashSet};

use crate::algebra::{ComputeBackend, SequentialBackend};
use crate::constexpr_eval::{
    ConstBinOp, ConstEnv, ConstExpr, ConstFuncDef, ConstIntKind, ConstStmt, ConstUnaryOp, ConstVal,
};
use crate::dyck::{analyze_delimiters, DyckTree};
use crate::expr_ansv::{decode_string_literal, parse_int_literal};
use crate::hir::{
    ExecSpace, GpuBuiltin, HirBinOp, HirExternFunc, HirFunc, HirLValue, HirModule, HirOp, HirOpId,
    HirOpKind, HirScopeId, HirStmt, HirStmtId, HirSymId, HirSymbol, HirType, HirTypeTable,
    HirUnaryOp, HirVarStorage, MonomorphStats, StructId, SymLinkage, TypeId,
};
use crate::itanium_mangle::{
    mangle_function, AbiLinkage, BuiltinType, CtorVariant, DtorVariant, MangleFuncDecl,
    MangleTemplateArg, MangleType, NameSegment, OperatorKind,
};
use crate::layout_euler::{build_euler_tour, NO_NODE};
use crate::lexer::{lex_source, TokKind, TokTable, TOK_FLAG_KEYWORD, TOK_FLAG_OPERATOR};

// ============================================================================
// Section 1: C++17 Translation-Unit Detection & Split-`>>` Token Cursor
// ============================================================================

/// Detect whether a batch of `(filename, source)` translation units uses C++17/20 mode
/// (leaving pure C99 `.c` and legacy C-subset `.cu` TUs untouched on the legacy C path).
pub fn should_use_cxx_frontend<B: ComputeBackend>(
    sources: &[(&str, &str)],
    backend: &B,
) -> bool {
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

    // For `.cu` (or mixed `.c` + `.cu`) batches, lex every TU once (in parallel across TUs when
    // `sources.len() > 1`) and reuse those token tables in the chosen frontend.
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
        // The CUDA runtime surface (`kernel<<<grid, block>>>(...)` launches, `__shared__` /
        // `__constant__` memory spaces and inline PTX `asm`) is implemented by the CUDA C frontend
        // in `hir.rs` only; this frontend cannot parse any of it. A batch that uses it stays there.
        if raw.kinds.iter().any(|k| {
            matches!(
                k,
                TokKind::CudaLll | TokKind::KwShared | TokKind::KwConstant | TokKind::KwAsm
            )
        }) {
            return (false, Some(prelexed));
        }
        uses_cxx17 = uses_cxx17 || has_cxx17_tokens(src, raw);
    }
    (uses_cxx17, Some(prelexed))
}

/// Re-express the shared Pass 1 token stream in the token dialect this parser consumes.
///
/// The C99 / CUDA work on `lexer.rs` promoted many words to dedicated keyword kinds and fused more
/// operators into single tokens. The C++ grammar classifies those words itself (several are
/// contextual, e.g. `default` in `= default`) and needs to split `>>>` / `>>=` inside nested
/// template argument lists, so it reads:
/// - `bool`, `double`, `short`, `signed`, `sizeof`, `break`, `continue`, `inline`, `volatile`, ...
///   as `Ident` (matched by spelling);
/// - the fixed-width LP64 aliases `int32_t` / `int64_t` / `ssize_t` / `uint64_t` / `size_t` as
///   `KwInt` / `KwLong` / `KwUnsigned`;
/// - `...` as three adjacent `Dot`s, and `%=` `&=` `|=` `^=` `<<=` `>>=` `<<<` `>>>` as the
///   operator followed by `=` / `<` / `>`.
///
/// Everything else (string-literal concatenation, hex and leading-dot floats) passes through.
/// Must run before `analyze_delimiters`: `DyckTree::match_idx` indexes the returned table.
fn cxx_token_dialect(src: &str, raw: &TokTable) -> TokTable {
    let mut out = TokTable::default();
    for i in 0..raw.len() {
        let kind = raw.kinds[i];
        let off = raw.offsets[i] as usize;
        let len = raw.lengths[i] as usize;
        let flags = raw.flags[i];
        // `(first operator, its length, trailing single-character token)`
        let split = match kind {
            TokKind::PercentEq => Some((TokKind::Percent, 1, TokKind::Assign)),
            TokKind::AmpEq => Some((TokKind::Amp, 1, TokKind::Assign)),
            TokKind::PipeEq => Some((TokKind::Pipe, 1, TokKind::Assign)),
            TokKind::CaretEq => Some((TokKind::Caret, 1, TokKind::Assign)),
            TokKind::ShlEq => Some((TokKind::Shl, 2, TokKind::Assign)),
            TokKind::ShrEq => Some((TokKind::Shr, 2, TokKind::Assign)),
            TokKind::CudaLll => Some((TokKind::Shl, 2, TokKind::Lt)),
            TokKind::CudaGgg => Some((TokKind::Shr, 2, TokKind::Gt)),
            _ => None,
        };
        if let Some((first, first_len, second)) = split {
            out.push(first, off, first_len, flags);
            out.push(second, off + first_len, 1, flags);
            continue;
        }
        match kind {
            TokKind::Ellipsis => {
                for d in 0..3 {
                    out.push(TokKind::Dot, off + d, 1, TOK_FLAG_OPERATOR);
                }
            }
            TokKind::KwBool
            | TokKind::KwDouble
            | TokKind::KwShort
            | TokKind::KwSigned
            | TokKind::KwUnion
            | TokKind::KwEnum
            | TokKind::KwTypedef
            | TokKind::KwSizeof
            | TokKind::KwDo
            | TokKind::KwSwitch
            | TokKind::KwCase
            | TokKind::KwDefault
            | TokKind::KwBreak
            | TokKind::KwContinue
            | TokKind::KwVolatile
            | TokKind::KwShared
            | TokKind::KwConstant
            | TokKind::KwAsm => out.push(TokKind::Ident, off, len, 0),
            TokKind::Ident => match raw.text(src, i) {
                "int32_t" => out.push(TokKind::KwInt, off, len, TOK_FLAG_KEYWORD),
                "int64_t" | "ssize_t" => out.push(TokKind::KwLong, off, len, TOK_FLAG_KEYWORD),
                "uint64_t" | "size_t" => out.push(TokKind::KwUnsigned, off, len, TOK_FLAG_KEYWORD),
                _ => out.push(kind, off, len, flags),
            },
            _ => out.push(kind, off, len, flags),
        }
    }
    out
}

/// Pass 1 lexical scan delivered in the C++ parser's token dialect (see [`cxx_token_dialect`]).
fn lex_cxx_source<B: ComputeBackend>(src: &str, backend: &B) -> TokTable {
    cxx_token_dialect(src, &lex_source(src, backend))
}

/// Whether `toks` (shared Pass 1 dialect) contains a construct only this frontend implements.
///
/// `extern "C"`, `bool`, `true` / `false`, `nullptr` and `inline` are deliberately NOT in this list:
/// the CUDA C frontend accepts all of them, and single-source CUDA programs written against it
/// (implicit `cudaMalloc` / `cudaLaunchKernel` / `dim3` builtins, unmangled symbols) use them freely.
fn has_cxx17_tokens(src: &str, toks: &TokTable) -> bool {
    let n = toks.len();
    for i in 0..n {
        match toks.kinds[i] {
            TokKind::ColonColon => return true,
            TokKind::KwClass => {
                // `class Foo` (as opposed to `template<class T>` where `>` or `,` follows `T`)
                if i + 2 < n
                    && toks.kinds[i + 1] == TokKind::Ident
                    && matches!(
                        toks.kinds[i + 2],
                        TokKind::LBrace | TokKind::Colon | TokKind::Semi
                    )
                {
                    return true;
                }
            }
            TokKind::Tilde => {
                if i + 2 < n
                    && toks.kinds[i + 1] == TokKind::Ident
                    && toks.kinds[i + 2] == TokKind::LParen
                {
                    return true;
                }
            }
            TokKind::Ident => {
                let w = toks.text(src, i);
                if matches!(
                    w,
                    "namespace"
                        | "constexpr"
                        | "static_assert"
                        | "using"
                        | "auto"
                        | "operator"
                        | "public"
                        | "private"
                        | "protected"
                        | "mutable"
                        | "static_cast"
                        | "reinterpret_cast"
                        | "const_cast"
                ) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Zero-copy token cursor supporting C++11/17 right-angle-bracket (`>>` -> `>` + `>`) splitting
/// and `...` variadic pack ellipsis recognition while preserving Pass 2 `DyckTree::match_idx`.
#[derive(Clone, Copy)]
struct TokCursor<'a> {
    src: &'a str,
    tokens: &'a TokTable,
    dyck: &'a DyckTree,
    pos: usize,
    limit: usize,
    /// True when the first `>` of `tokens[pos]` (`TokKind::Shr` `>>`) was already consumed,
    /// leaving a synthetic second `TokKind::Gt` at `pos`.
    split_shr: bool,
}

impl<'a> TokCursor<'a> {
    fn new(src: &'a str, tokens: &'a TokTable, dyck: &'a DyckTree, pos: usize, limit: usize) -> Self {
        Self {
            src,
            tokens,
            dyck,
            pos,
            limit,
            split_shr: false,
        }
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.pos >= self.limit
    }

    #[inline]
    fn peek_kind(&self) -> Option<TokKind> {
        if self.pos >= self.limit {
            None
        } else if self.split_shr {
            Some(TokKind::Gt)
        } else {
            Some(self.tokens.kinds[self.pos])
        }
    }

    #[inline]
    fn peek_text(&self) -> &'a str {
        if self.pos >= self.limit {
            ""
        } else if self.split_shr {
            ">"
        } else {
            self.tokens.text(self.src, self.pos)
        }
    }

    #[inline]
    fn advance(&mut self) {
        if self.split_shr {
            self.split_shr = false;
            self.pos += 1;
        } else if self.pos < self.limit {
            self.pos += 1;
        }
    }

    #[inline]
    fn is_word(&self, w: &str) -> bool {
        !self.is_eof() && !self.split_shr && self.tokens.text(self.src, self.pos) == w
    }

    #[inline]
    fn eat_word(&mut self, w: &str) -> bool {
        if self.is_word(w) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    fn eat_kind(&mut self, k: TokKind) -> bool {
        if self.peek_kind() == Some(k) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect_kind(&mut self, k: TokKind) -> Result<(), String> {
        if self.eat_kind(k) {
            Ok(())
        } else {
            Err(format!(
                "expected `{k:?}`, found `{:?}` (`{}`) at byte {}",
                self.peek_kind(),
                self.peek_text(),
                self.byte_offset()
            ))
        }
    }

    fn byte_offset(&self) -> u32 {
        if self.pos < self.tokens.len() {
            self.tokens.offsets[self.pos]
        } else {
            self.src.len() as u32
        }
    }

    /// Recognize `...` (three contiguous `.` tokens at consecutive byte offsets).
    fn is_ellipsis(&self) -> bool {
        if self.split_shr || self.pos + 2 >= self.limit {
            return false;
        }
        self.tokens.kinds[self.pos] == TokKind::Dot
            && self.tokens.kinds[self.pos + 1] == TokKind::Dot
            && self.tokens.kinds[self.pos + 2] == TokKind::Dot
            && self.tokens.offsets[self.pos + 1] == self.tokens.offsets[self.pos] + 1
            && self.tokens.offsets[self.pos + 2] == self.tokens.offsets[self.pos] + 2
    }

    fn eat_ellipsis(&mut self) -> bool {
        if self.is_ellipsis() {
            self.pos += 3;
            true
        } else {
            false
        }
    }

    /// Consume closing `>` of a `<...>` template parameter or argument list, splitting `>>` if needed.
    fn consume_template_gt(&mut self) -> Result<(), String> {
        if self.pos >= self.limit {
            return Err("unexpected EOF while expecting closing `>` of template".to_string());
        }
        if self.split_shr {
            self.split_shr = false;
            self.pos += 1;
            Ok(())
        } else if self.tokens.kinds[self.pos] == TokKind::Gt {
            self.pos += 1;
            Ok(())
        } else if self.tokens.kinds[self.pos] == TokKind::Shr {
            self.split_shr = true;
            Ok(())
        } else {
            Err(format!(
                "expected closing `>` in template, found `{}`",
                self.peek_text()
            ))
        }
    }

    fn can_close_template_gt(&self) -> bool {
        if self.pos >= self.limit {
            return false;
        }
        self.split_shr || matches!(self.tokens.kinds[self.pos], TokKind::Gt | TokKind::Shr)
    }

    fn sub_cursor(&self, start: usize, end: usize) -> Self {
        Self {
            src: self.src,
            tokens: self.tokens,
            dyck: self.dyck,
            pos: start,
            limit: end,
            split_shr: false,
        }
    }
}

// ============================================================================
// Section 2: Clean-Room C++17 Syntactic AST
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
struct CxxQualName {
    global_root: bool,
    segments: Vec<(String, Option<Vec<CxxTemplateArgExpr>>)>,
}

impl CxxQualName {
    fn simple(name: impl Into<String>) -> Self {
        Self {
            global_root: false,
            segments: vec![(name.into(), None)],
        }
    }

    fn as_single_ident(&self) -> Option<&str> {
        if !self.global_root && self.segments.len() == 1 && self.segments[0].1.is_none() {
            Some(self.segments[0].0.as_str())
        } else {
            None
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum CxxTemplateArgExpr {
    Type(CxxTypeExpr),
    Expr(CxxExpr),
    PackExpand(Box<CxxTemplateArgExpr>),
}

#[derive(Clone, Debug, PartialEq)]
enum CxxTypeExpr {
    Builtin(BuiltinType),
    Auto,
    Named(CxxQualName),
    Const(Box<CxxTypeExpr>),
    Ptr(Box<CxxTypeExpr>),
    LValueRef(Box<CxxTypeExpr>),
    RValueRef(Box<CxxTypeExpr>),
    PackExpand(Box<CxxTypeExpr>),
}

#[derive(Clone, Debug, PartialEq)]
enum CxxTemplateParam {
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
    fn name(&self) -> &str {
        match self {
            Self::Type { name, .. } | Self::NonType { name, .. } => name,
        }
    }

    fn is_pack(&self) -> bool {
        match self {
            Self::Type { is_pack, .. } | Self::NonType { is_pack, .. } => *is_pack,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnaryOp {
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
enum BinOp {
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
    Comma,
}

impl BinOp {
    fn compound_base(self) -> Option<BinOp> {
        match self {
            Self::AddAssign => Some(Self::Add),
            Self::SubAssign => Some(Self::Sub),
            Self::MulAssign => Some(Self::Mul),
            Self::DivAssign => Some(Self::Div),
            _ => None,
        }
    }

    fn is_assignment(self) -> bool {
        self == Self::Assign || self.compound_base().is_some()
    }

    fn to_operator_kind(self) -> Option<OperatorKind> {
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
            Self::Comma => Some(OperatorKind::Comma),
        }
    }

    fn to_const_binop(self) -> Option<ConstBinOp> {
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
enum CaptureDefault {
    None,
    ByValue,
    ByRef,
}

#[derive(Clone, Debug, PartialEq)]
enum LambdaCaptureItem {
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
enum CxxCallArg {
    Single(CxxExpr),
    PackExpand(CxxExpr),
}

#[derive(Clone, Debug, PartialEq)]
struct CxxParamDecl {
    ty: CxxTypeExpr,
    name: String,
    is_pack: bool,
    default: Option<CxxExpr>,
}

#[derive(Clone, Debug, PartialEq)]
enum CxxExpr {
    IntLit {
        val: i128,
        builtin: BuiltinType,
    },
    FloatLit(f32),
    BoolLit(bool),
    CharLit(i8),
    StringLit(String),
    Nullptr,
    This,
    Name(CxxQualName),
    SizeofPack(String),
    SizeofType(CxxTypeExpr),
    SizeofExpr(Box<CxxExpr>),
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
enum VarInit {
    None,
    Copy(CxxExpr),
    DirectParens(Vec<CxxCallArg>),
    DirectBraces(Vec<CxxCallArg>),
}

#[derive(Clone, Debug, PartialEq)]
enum CxxStmt {
    Block(Vec<CxxStmt>),
    VarDecl {
        is_constexpr: bool,
        ty: CxxTypeExpr,
        name: String,
        array_len: Option<CxxExpr>,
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
    For {
        init: Option<Box<CxxStmt>>,
        cond: Option<CxxExpr>,
        step: Option<CxxExpr>,
        body: Box<CxxStmt>,
    },
    Return(Option<CxxExpr>),
    Break,
    Continue,
}

#[derive(Clone, Debug, PartialEq)]
struct MemberInit {
    field: String,
    args: Vec<CxxCallArg>,
}

#[derive(Clone, Debug, PartialEq)]
enum FuncSpecialKind {
    Normal,
    Constructor { inits: Vec<MemberInit> },
    Destructor,
    Operator(OperatorKind),
}

#[derive(Clone, Debug)]
struct CxxFuncAst {
    tu_idx: usize,
    ns_path: Vec<String>,
    enclosing_class: Option<CxxQualName>,
    tparams: Vec<CxxTemplateParam>,
    linkage: AbiLinkage,
    is_static: bool,
    is_constexpr: bool,
    is_const_method: bool,
    exec_space: ExecSpace,
    has_explicit_exec_space: bool,
    name: String,
    special: FuncSpecialKind,
    ret_ty: CxxTypeExpr,
    params: Vec<CxxParamDecl>,
    body: Option<Vec<CxxStmt>>,
}

#[derive(Clone, Debug)]
struct CxxFieldAst {
    name: String,
    ty: CxxTypeExpr,
    default_init: Option<CxxExpr>,
}

#[derive(Clone, Debug)]
struct CxxStaticConstAst {
    name: String,
    ty: CxxTypeExpr,
    init: CxxExpr,
}

#[derive(Clone, Debug)]
struct CxxClassAst {
    ns_path: Vec<String>,
    name: String,
    tparams: Vec<CxxTemplateParam>,
    /// `None` = primary template / concrete struct;
    /// `Some(pattern_args)` = explicit specialization (`tparams.is_empty()`) or partial specialization!
    spec_pattern: Option<Vec<CxxTemplateArgExpr>>,
    fields: Vec<CxxFieldAst>,
    static_consts: Vec<CxxStaticConstAst>,
    type_aliases: Vec<(String, CxxTypeExpr)>,
    static_asserts: Vec<(CxxExpr, String)>,
    methods: Vec<CxxFuncAst>,
    has_body: bool,
}

#[derive(Clone, Debug)]
struct ExplicitFuncInstAst {
    ns_path: Vec<String>,
    qual_name: CxxQualName,
    params: Vec<CxxParamDecl>,
}

#[derive(Default)]
struct CxxParsedUnit {
    global_consts: Vec<(Vec<String>, String, CxxTypeExpr, CxxExpr)>,
    type_aliases: Vec<(Vec<String>, String, CxxTypeExpr)>,
    using_namespaces: Vec<(Vec<String>, Vec<String>)>,
    static_asserts: Vec<(Vec<String>, CxxExpr, String)>,
    classes: Vec<CxxClassAst>,
    funcs: Vec<CxxFuncAst>,
    explicit_insts: Vec<ExplicitFuncInstAst>,
}

// ============================================================================
// Section 3: C++17 Parser (Declarations, Templates, Expressions & Statements)
// ============================================================================

struct CxxParser {
    tu_idx: usize,
    known_class_templates: HashSet<String>,
    known_type_names: HashSet<String>,
}

#[derive(Clone, Copy, Default)]
struct DeclQuals {
    is_static: bool,
    is_extern: bool,
    extern_c: bool,
    is_inline: bool,
    is_constexpr: bool,
    has_host: bool,
    has_device: bool,
    has_global: bool,
}

impl DeclQuals {
    fn exec_space(&self) -> (ExecSpace, bool) {
        if self.has_global {
            (ExecSpace::GlobalKernel, true)
        } else if self.has_host && self.has_device {
            (ExecSpace::HostDevice, true)
        } else if self.has_device {
            (ExecSpace::Device, true)
        } else if self.has_host {
            (ExecSpace::Host, true)
        } else {
            (ExecSpace::Host, false)
        }
    }
}

impl CxxParser {
    fn new(tu_idx: usize) -> Self {
        Self {
            tu_idx,
            known_class_templates: HashSet::new(),
            known_type_names: HashSet::new(),
        }
    }

    fn register_type_name(&mut self, ns: &[String], short: &str, is_template: bool) {
        self.known_type_names.insert(short.to_string());
        let fq = join_ns_name(ns, short);
        self.known_type_names.insert(fq.clone());
        if is_template {
            self.known_class_templates.insert(short.to_string());
            self.known_class_templates.insert(fq);
        }
    }

    fn parse_unit(&mut self, cur: &mut TokCursor<'_>, out: &mut CxxParsedUnit) -> Result<(), String> {
        let mut ns_stack = Vec::new();
        self.parse_namespace_items(cur, &mut ns_stack, AbiLinkage::CxxItanium, out)
    }

    fn parse_namespace_items(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &mut Vec<String>,
        ambient_linkage: AbiLinkage,
        out: &mut CxxParsedUnit,
    ) -> Result<(), String> {
        while !cur.is_eof() {
            if cur.eat_kind(TokKind::Semi) {
                continue;
            }

            // 1. `namespace a { ... }` and C++17 nested `namespace a::b::c { ... }`
            if cur.eat_word("namespace") {
                let mut pushed = 0usize;
                if cur.peek_kind() == Some(TokKind::Ident) {
                    loop {
                        let seg = cur.peek_text().to_string();
                        cur.advance();
                        ns_stack.push(seg);
                        pushed += 1;
                        if !cur.eat_kind(TokKind::ColonColon) {
                            break;
                        }
                        if cur.peek_kind() != Some(TokKind::Ident) {
                            return Err("expected namespace identifier after `::`".to_string());
                        }
                    }
                }
                if cur.peek_kind() != Some(TokKind::LBrace) {
                    return Err("expected `{` opening namespace body".to_string());
                }
                let lbrace = cur.pos;
                let rbrace = cur.dyck.match_idx[lbrace] as usize;
                let mut body_cur = cur.sub_cursor(lbrace + 1, rbrace);
                self.parse_namespace_items(&mut body_cur, ns_stack, ambient_linkage, out)?;
                for _ in 0..pushed {
                    ns_stack.pop();
                }
                cur.pos = rbrace + 1;
                continue;
            }

            // 2. `extern "C" { ... }` block
            if cur.peek_kind() == Some(TokKind::KwExtern)
                && cur.pos + 2 < cur.limit
                && cur.tokens.kinds[cur.pos + 1] == TokKind::StringLit
                && decode_str_lit(cur.tokens.text(cur.src, cur.pos + 1)) == "C"
                && cur.tokens.kinds[cur.pos + 2] == TokKind::LBrace
            {
                let lbrace = cur.pos + 2;
                let rbrace = cur.dyck.match_idx[lbrace] as usize;
                let mut body_cur = cur.sub_cursor(lbrace + 1, rbrace);
                self.parse_namespace_items(&mut body_cur, ns_stack, AbiLinkage::ExternC, out)?;
                cur.pos = rbrace + 1;
                continue;
            }

            // 3. `static_assert(cond[, "msg"]);`
            if cur.eat_word("static_assert") {
                let (cond, msg) = self.parse_static_assert_tail(cur)?;
                out.static_asserts.push((ns_stack.clone(), cond, msg));
                continue;
            }

            // 4. `using Alias = Type;` or `using namespace foo::bar;`
            if cur.eat_word("using") {
                if cur.eat_word("namespace") {
                    let target = self.parse_ns_path(cur)?;
                    cur.expect_kind(TokKind::Semi)?;
                    out.using_namespaces.push((ns_stack.clone(), target));
                    continue;
                }
                let alias_name = self.expect_ident(cur)?;
                cur.expect_kind(TokKind::Assign)?;
                let target_ty = self.parse_type_expr(cur, &[])?;
                cur.expect_kind(TokKind::Semi)?;
                self.register_type_name(ns_stack, &alias_name, false);
                out.type_aliases
                    .push((ns_stack.clone(), alias_name, target_ty));
                continue;
            }

            // 5. `template < ... >` (class template, partial/explicit specialization, or function template)
            //    OR explicit function template instantiation `template Ret fn<Args...>(params);`!
            if cur.eat_kind(TokKind::KwTemplate) {
                if cur.peek_kind() != Some(TokKind::Lt) {
                    // Explicit function template instantiation `template int foo<int>(int);`
                    let _quals = self.parse_decl_quals(cur);
                    let _ret_ty = self.parse_type_expr(cur, &[])?;
                    let qname = self.parse_qual_name(cur, &[])?;
                    let params = self.parse_param_list(cur, &[])?;
                    cur.expect_kind(TokKind::Semi)?;
                    out.explicit_insts.push(ExplicitFuncInstAst {
                        ns_path: ns_stack.clone(),
                        qual_name: qname,
                        params,
                    });
                    continue;
                }
                let tparams = self.parse_template_param_list(cur)?;
                if matches!(cur.peek_kind(), Some(TokKind::KwStruct | TokKind::KwClass)) {
                    let cls = self.parse_class_decl(cur, ns_stack, tparams)?;
                    out.classes.push(cls);
                } else if cur.eat_word("using") {
                    let alias_name = self.expect_ident(cur)?;
                    cur.expect_kind(TokKind::Assign)?;
                    let tnames: Vec<String> =
                        tparams.iter().map(|p| p.name().to_string()).collect();
                    let target_ty = self.parse_type_expr(cur, &tnames)?;
                    cur.expect_kind(TokKind::Semi)?;
                    self.register_type_name(ns_stack, &alias_name, true);
                    out.type_aliases
                        .push((ns_stack.clone(), alias_name, target_ty));
                } else {
                    let fn_ast =
                        self.parse_func_or_method_decl(cur, ns_stack, None, tparams, ambient_linkage)?;
                    out.funcs.push(fn_ast);
                }
                continue;
            }

            // 6. Concrete `struct Name { ... };` or `class Name { ... };`
            //    (Be careful to distinguish `struct Name { ... }` from `struct Name foo(...)`!)
            if matches!(cur.peek_kind(), Some(TokKind::KwStruct | TokKind::KwClass))
                && self.looks_like_class_def_or_fwd(cur)
            {
                let cls = self.parse_class_decl(cur, ns_stack, Vec::new())?;
                out.classes.push(cls);
                continue;
            }

            // 7. Global/namespace `constexpr` constant OR function/out-of-line method declaration!
            let saved = *cur;
            let quals = self.parse_decl_quals(cur);
            if quals.is_constexpr && self.looks_like_var_const_decl(cur) {
                let ty = self.parse_type_expr(cur, &[])?;
                let cname = self.expect_ident(cur)?;
                cur.expect_kind(TokKind::Assign)?;
                let init = self.parse_expr(cur, &[])?;
                cur.expect_kind(TokKind::Semi)?;
                out.global_consts
                    .push((ns_stack.clone(), cname, ty, init));
                continue;
            }
            *cur = saved;
            let fn_ast =
                self.parse_func_or_method_decl(cur, ns_stack, None, Vec::new(), ambient_linkage)?;
            out.funcs.push(fn_ast);
        }
        Ok(())
    }

    fn looks_like_class_def_or_fwd(&self, cur: &TokCursor<'_>) -> bool {
        let mut probe = *cur;
        probe.advance(); // struct/class
        if probe.peek_kind() != Some(TokKind::Ident) {
            return false;
        }
        probe.advance();
        if probe.peek_kind() == Some(TokKind::Lt) {
            // Template specialization `struct Size<Shape<A, B>> { ... }`
            let mut depth = 0i32;
            while !probe.is_eof() {
                match probe.peek_kind() {
                    Some(TokKind::Lt) => {
                        depth += 1;
                        probe.advance();
                    }
                    Some(TokKind::Gt) => {
                        depth -= 1;
                        probe.advance();
                        if depth == 0 {
                            break;
                        }
                    }
                    Some(TokKind::Shr) => {
                        if depth >= 2 {
                            depth -= 2;
                            probe.advance();
                            if depth == 0 {
                                break;
                            }
                        } else {
                            let _ = probe.consume_template_gt();
                            break;
                        }
                    }
                    // A parenthesized / bracketed template argument (`Inner<int, (32 >> 2)>`) is
                    // one balanced Dyck group: its `<`, `>` and `>>` are operators, never brackets.
                    Some(TokKind::LParen | TokKind::LBracket) => {
                        probe.pos = probe.dyck.match_idx[probe.pos] as usize + 1;
                    }
                    _ => probe.advance(),
                }
            }
        }
        matches!(probe.peek_kind(), Some(TokKind::LBrace | TokKind::Semi))
    }

    fn looks_like_var_const_decl(&mut self, cur: &TokCursor<'_>) -> bool {
        let mut probe = *cur;
        if self.parse_type_expr(&mut probe, &[]).is_err() {
            return false;
        }
        if probe.peek_kind() != Some(TokKind::Ident) {
            return false;
        }
        probe.advance();
        probe.peek_kind() == Some(TokKind::Assign)
    }

    fn parse_decl_quals(&self, cur: &mut TokCursor<'_>) -> DeclQuals {
        let mut q = DeclQuals::default();
        loop {
            if cur.eat_kind(TokKind::KwStatic) {
                q.is_static = true;
            } else if cur.eat_kind(TokKind::KwExtern) {
                q.is_extern = true;
                if cur.peek_kind() == Some(TokKind::StringLit)
                    && decode_str_lit(cur.peek_text()) == "C"
                {
                    q.extern_c = true;
                    cur.advance();
                }
            } else if cur.eat_kind(TokKind::KwHost) {
                q.has_host = true;
            } else if cur.eat_kind(TokKind::KwDevice) {
                q.has_device = true;
            } else if cur.eat_kind(TokKind::KwGlobal) {
                q.has_global = true;
            } else if cur.eat_word("inline") || cur.eat_word("__forceinline__") {
                q.is_inline = true;
            } else if cur.eat_word("constexpr") {
                q.is_constexpr = true;
            } else {
                break;
            }
        }
        q
    }

    fn parse_ns_path(&self, cur: &mut TokCursor<'_>) -> Result<Vec<String>, String> {
        let _ = cur.eat_kind(TokKind::ColonColon);
        let mut path = Vec::new();
        path.push(self.expect_ident(cur)?);
        while cur.eat_kind(TokKind::ColonColon) {
            path.push(self.expect_ident(cur)?);
        }
        Ok(path)
    }

    fn expect_ident(&self, cur: &mut TokCursor<'_>) -> Result<String, String> {
        if cur.peek_kind() == Some(TokKind::Ident) {
            let s = cur.peek_text().to_string();
            cur.advance();
            Ok(s)
        } else {
            Err(format!(
                "expected identifier, found `{}` ({:?})",
                cur.peek_text(),
                cur.peek_kind()
            ))
        }
    }

    fn parse_static_assert_tail(
        &mut self,
        cur: &mut TokCursor<'_>,
    ) -> Result<(CxxExpr, String), String> {
        if cur.peek_kind() != Some(TokKind::LParen) {
            return Err("expected `(` after `static_assert`".to_string());
        }
        let lparen = cur.pos;
        let rparen = cur.dyck.match_idx[lparen] as usize;
        let d_inner = cur.dyck.depth[lparen] + 1;

        // `static_assert(cond, "msg")`: the optional message is always a string literal that is
        // the last argument, so split on the top-level comma directly before it. Counting `<` / `>`
        // cannot work here: `Flag<4 < 8>::value` has a `<` that is a comparison.
        let comma_pos = (rparen >= lparen + 3
            && cur.tokens.kinds[rparen - 1] == TokKind::StringLit
            && cur.tokens.kinds[rparen - 2] == TokKind::Comma
            && cur.dyck.depth[rparen - 2] == d_inner)
            .then_some(rparen - 2);

        let cond_end = comma_pos.unwrap_or(rparen);
        let mut cond_cur = cur.sub_cursor(lparen + 1, cond_end);
        let cond = self.parse_expr(&mut cond_cur, &[])?;

        let msg = if let Some(cp) = comma_pos {
            let msg_cur = cur.sub_cursor(cp + 1, rparen);
            if msg_cur.peek_kind() == Some(TokKind::StringLit) {
                decode_str_lit(msg_cur.peek_text())
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        cur.pos = rparen + 1;
        cur.expect_kind(TokKind::Semi)?;
        Ok((cond, msg))
    }

    fn parse_template_param_list(
        &mut self,
        cur: &mut TokCursor<'_>,
    ) -> Result<Vec<CxxTemplateParam>, String> {
        cur.expect_kind(TokKind::Lt)?;
        let mut params = Vec::new();
        if cur.can_close_template_gt() {
            cur.consume_template_gt()?;
            return Ok(params);
        }

        let mut known_tp_names: Vec<String> = Vec::new();
        loop {
            if matches!(cur.peek_kind(), Some(TokKind::KwTypename | TokKind::KwClass)) {
                cur.advance();
                let is_pack = cur.eat_ellipsis();
                let name = if cur.peek_kind() == Some(TokKind::Ident) {
                    self.expect_ident(cur)?
                } else {
                    format!("__anon_tp_{}", params.len())
                };
                let default = if cur.eat_kind(TokKind::Assign) {
                    Some(self.parse_type_expr(cur, &known_tp_names)?)
                } else {
                    None
                };
                known_tp_names.push(name.clone());
                params.push(CxxTemplateParam::Type {
                    name,
                    is_pack,
                    default,
                });
            } else {
                // Non-type template parameter (`int N`, `size_t S = 1`, `auto V`, `int... Ns`)
                let ty = self.parse_type_expr(cur, &known_tp_names)?;
                let is_pack = cur.eat_ellipsis();
                let name = if cur.peek_kind() == Some(TokKind::Ident) {
                    self.expect_ident(cur)?
                } else {
                    format!("__anon_nttp_{}", params.len())
                };
                let default = if cur.eat_kind(TokKind::Assign) {
                    Some(self.parse_template_default_expr(cur, &known_tp_names)?)
                } else {
                    None
                };
                params.push(CxxTemplateParam::NonType {
                    name,
                    ty,
                    is_pack,
                    default,
                });
            }

            if cur.eat_kind(TokKind::Comma) {
                continue;
            }
            cur.consume_template_gt()?;
            break;
        }
        Ok(params)
    }

    fn parse_template_default_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        tparams: &[String],
    ) -> Result<CxxExpr, String> {
        // Parse expression stopping before top-level `,` or `>` / `>>`.
        self.parse_expr_prec(cur, tparams, 2, true)
    }

    fn parse_class_decl(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        tparams: Vec<CxxTemplateParam>,
    ) -> Result<CxxClassAst, String> {
        if !matches!(cur.peek_kind(), Some(TokKind::KwStruct | TokKind::KwClass)) {
            return Err("expected `struct` or `class`".to_string());
        }
        cur.advance();
        let name = self.expect_ident(cur)?;
        let tp_names: Vec<String> = tparams.iter().map(|p| p.name().to_string()).collect();

        // Check for explicit or partial specialization `< PatternArgs... >`!
        let spec_pattern = if cur.peek_kind() == Some(TokKind::Lt) {
            Some(self.parse_template_arg_list(cur, &tp_names)?)
        } else {
            None
        };

        let is_tmpl = !tparams.is_empty() || spec_pattern.is_some();
        self.register_type_name(ns_stack, &name, is_tmpl);

        if cur.eat_kind(TokKind::Semi) {
            return Ok(CxxClassAst {
                ns_path: ns_stack.to_vec(),
                name,
                tparams,
                spec_pattern,
                fields: Vec::new(),
                static_consts: Vec::new(),
                type_aliases: Vec::new(),
                static_asserts: Vec::new(),
                methods: Vec::new(),
                has_body: false,
            });
        }

        if cur.peek_kind() != Some(TokKind::LBrace) {
            return Err(format!("expected `{{` or `;` in struct/class `{name}`"));
        }
        let lbrace = cur.pos;
        let rbrace = cur.dyck.match_idx[lbrace] as usize;
        let mut body_cur = cur.sub_cursor(lbrace + 1, rbrace);

        let mut fields = Vec::new();
        let mut static_consts = Vec::new();
        let mut type_aliases = Vec::new();
        let mut static_asserts = Vec::new();
        let mut methods = Vec::new();
        let mut local_tp_names = tp_names.clone();
        local_tp_names.push(name.clone());

        let class_qname = CxxQualName::simple(name.clone());

        while !body_cur.is_eof() {
            if body_cur.eat_kind(TokKind::Semi) {
                continue;
            }
            // Access specifiers `public:`, `private:`, `protected:`
            if (body_cur.is_word("public")
                || body_cur.is_word("private")
                || body_cur.is_word("protected"))
                && body_cur.pos + 1 < body_cur.limit
                && body_cur.tokens.kinds[body_cur.pos + 1] == TokKind::Colon
            {
                body_cur.pos += 2;
                continue;
            }

            // `static_assert(...)` inside class body
            if body_cur.eat_word("static_assert") {
                let (cond, msg) = self.parse_static_assert_tail(&mut body_cur)?;
                static_asserts.push((cond, msg));
                continue;
            }

            // `using Alias = Type;` inside class body
            if body_cur.eat_word("using") {
                let alias_name = self.expect_ident(&mut body_cur)?;
                body_cur.expect_kind(TokKind::Assign)?;
                let target_ty = self.parse_type_expr(&mut body_cur, &local_tp_names)?;
                body_cur.expect_kind(TokKind::Semi)?;
                local_tp_names.push(alias_name.clone());
                type_aliases.push((alias_name, target_ty));
                continue;
            }

            // Member function template `template<...> Ret method(...)`
            if body_cur.eat_kind(TokKind::KwTemplate) {
                let mut m_tps = self.parse_template_param_list(&mut body_cur)?;
                for tp in &m_tps {
                    if !local_tp_names.contains(&tp.name().to_string()) {
                        local_tp_names.push(tp.name().to_string());
                    }
                }
                let m = self.parse_class_member_func(
                    &mut body_cur,
                    ns_stack,
                    &name,
                    &class_qname,
                    std::mem::take(&mut m_tps),
                    &local_tp_names,
                )?;
                methods.push(m);
                continue;
            }

            // Destructor `[quals] ~ClassName() { ... }`
            let saved_member = body_cur;
            let mquals = self.parse_decl_quals(&mut body_cur);
            if body_cur.peek_kind() == Some(TokKind::Tilde) {
                body_cur. Pos_or_rewind(saved_member);
                let m = self.parse_class_member_func(
                    &mut body_cur,
                    ns_stack,
                    &name,
                    &class_qname,
                    Vec::new(),
                    &local_tp_names,
                )?;
                methods.push(m);
                continue;
            }

            // Constructor `[quals] ClassName ( ... ) [: init_list] { ... }`
            if body_cur.is_word(&name)
                && body_cur.pos + 1 < body_cur.limit
                && body_cur.tokens.kinds[body_cur.pos + 1] == TokKind::LParen
            {
                body_cur = saved_member;
                let m = self.parse_class_member_func(
                    &mut body_cur,
                    ns_stack,
                    &name,
                    &class_qname,
                    Vec::new(),
                    &local_tp_names,
                )?;
                methods.push(m);
                continue;
            }

            // `static constexpr Type kName = expr;`
            if mquals.is_static && mquals.is_constexpr && !self.looks_like_member_method(&body_cur, &local_tp_names) {
                let fty = self.parse_type_expr(&mut body_cur, &local_tp_names)?;
                let fname = self.expect_ident(&mut body_cur)?;
                body_cur.expect_kind(TokKind::Assign)?;
                let init = self.parse_expr(&mut body_cur, &local_tp_names)?;
                body_cur.expect_kind(TokKind::Semi)?;
                static_consts.push(CxxStaticConstAst {
                    name: fname,
                    ty: fty,
                    init,
                });
                continue;
            }

            // Distinguish member method vs non-static data field(s) `Type a, b;` / `Type x = 0;`
            if self.looks_like_member_method(&body_cur, &local_tp_names) {
                body_cur = saved_member;
                let m = self.parse_class_member_func(
                    &mut body_cur,
                    ns_stack,
                    &name,
                    &class_qname,
                    Vec::new(),
                    &local_tp_names,
                )?;
                methods.push(m);
            } else {
                body_cur = saved_member;
                let _ = self.parse_decl_quals(&mut body_cur);
                let fty = self.parse_type_expr(&mut body_cur, &local_tp_names)?;
                loop {
                    let fname = self.expect_ident(&mut body_cur)?;
                    let default_init = if body_cur.eat_kind(TokKind::Assign) {
                        Some(self.parse_expr_prec(&mut body_cur, &local_tp_names, 2, false)?)
                    } else {
                        None
                    };
                    fields.push(CxxFieldAst {
                        name: fname,
                        ty: fty.clone(),
                        default_init,
                    });
                    if !body_cur.eat_kind(TokKind::Comma) {
                        break;
                    }
                }
                body_cur.expect_kind(TokKind::Semi)?;
            }
        }

        cur.pos = rbrace + 1;
        let _ = cur.eat_kind(TokKind::Semi);

        Ok(CxxClassAst {
            ns_path: ns_stack.to_vec(),
            name,
            tparams,
            spec_pattern,
            fields,
            static_consts,
            type_aliases,
            static_asserts,
            methods,
            has_body: true,
        })
    }

    fn looks_like_member_method(&mut self, cur: &TokCursor<'_>, tparams: &[String]) -> bool {
        let mut probe = *cur;
        if self.parse_type_expr(&mut probe, tparams).is_err() {
            return false;
        }
        if probe.is_word("operator") {
            return true;
        }
        if probe.peek_kind() == Some(TokKind::Ident) {
            probe.advance();
            return probe.peek_kind() == Some(TokKind::LParen);
        }
        false
    }

    fn parse_class_member_func(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        class_name: &str,
        class_qname: &CxxQualName,
        tparams: Vec<CxxTemplateParam>,
        known_tps: &[String],
    ) -> Result<CxxFuncAst, String> {
        let quals = self.parse_decl_quals(cur);
        let (exec_space, has_explicit_exec_space) = quals.exec_space();

        // Destructor `~ClassName()`
        if cur.eat_kind(TokKind::Tilde) {
            let dname = self.expect_ident(cur)?;
            if dname != class_name {
                return Err(format!(
                    "destructor `~{dname}` does not match class `{class_name}`"
                ));
            }
            let params = self.parse_param_list(cur, known_tps)?;
            let body = self.parse_optional_func_body(cur, known_tps)?;
            return Ok(CxxFuncAst {
                tu_idx: self.tu_idx,
                ns_path: ns_stack.to_vec(),
                enclosing_class: Some(class_qname.clone()),
                tparams,
                linkage: AbiLinkage::CxxItanium,
                is_static: false,
                is_constexpr: quals.is_constexpr,
                is_const_method: false,
                exec_space,
                has_explicit_exec_space,
                name: format!("~{class_name}"),
                special: FuncSpecialKind::Destructor,
                ret_ty: CxxTypeExpr::Builtin(BuiltinType::Void),
                params,
                body,
            });
        }

        // Constructor `ClassName(...) [: member(expr), ...] { ... }`
        if cur.is_word(class_name)
            && cur.pos + 1 < cur.limit
            && cur.tokens.kinds[cur.pos + 1] == TokKind::LParen
        {
            cur.advance();
            let params = self.parse_param_list(cur, known_tps)?;
            let inits = self.parse_ctor_init_list(cur, known_tps)?;
            let body = self.parse_optional_func_body(cur, known_tps)?;
            return Ok(CxxFuncAst {
                tu_idx: self.tu_idx,
                ns_path: ns_stack.to_vec(),
                enclosing_class: Some(class_qname.clone()),
                tparams,
                linkage: AbiLinkage::CxxItanium,
                is_static: false,
                is_constexpr: quals.is_constexpr,
                is_const_method: false,
                exec_space,
                has_explicit_exec_space,
                name: class_name.to_string(),
                special: FuncSpecialKind::Constructor { inits },
                ret_ty: CxxTypeExpr::Builtin(BuiltinType::Void),
                params,
                body,
            });
        }

        // Regular method or overloaded member `operator...`
        let ret_ty = self.parse_type_expr(cur, known_tps)?;
        let (raw_name, op_sym) = self.parse_func_or_operator_unqualified_name(cur)?;
        let params = self.parse_param_list(cur, known_tps)?;
        let mut is_const_method = false;
        let mut is_constexpr = quals.is_constexpr;
        loop {
            if cur.eat_kind(TokKind::KwConst) {
                is_const_method = true;
            } else if cur.eat_word("constexpr") {
                is_constexpr = true;
            } else if cur.eat_word("noexcept") {
                if cur.peek_kind() == Some(TokKind::LParen) {
                    let close = cur.dyck.match_idx[cur.pos] as usize;
                    cur.pos = close + 1;
                }
            } else {
                break;
            }
        }
        let special = if let Some(sym) = op_sym {
            let total_arity = if quals.is_static {
                params.len()
            } else {
                params.len() + 1
            };
            let opk = OperatorKind::from_symbol(&sym, Some(total_arity))
                .ok_or_else(|| format!("unsupported overloaded operator `operator{sym}`"))?;
            FuncSpecialKind::Operator(opk)
        } else {
            FuncSpecialKind::Normal
        };
        let body = self.parse_optional_func_body(cur, known_tps)?;

        Ok(CxxFuncAst {
            tu_idx: self.tu_idx,
            ns_path: ns_stack.to_vec(),
            enclosing_class: Some(class_qname.clone()),
            tparams,
            linkage: AbiLinkage::CxxItanium,
            is_static: quals.is_static,
            is_constexpr,
            is_const_method,
            exec_space,
            has_explicit_exec_space,
            name: raw_name,
            special,
            ret_ty,
            params,
            body,
        })
    }

    fn parse_func_or_method_decl(
        &mut self,
        cur: &mut TokCursor<'_>,
        ns_stack: &[String],
        enclosing: Option<CxxQualName>,
        tparams: Vec<CxxTemplateParam>,
        ambient_linkage: AbiLinkage,
    ) -> Result<CxxFuncAst, String> {
        let quals = self.parse_decl_quals(cur);
        let (exec_space, has_explicit_exec_space) = quals.exec_space();
        let linkage = if quals.extern_c {
            AbiLinkage::ExternC
        } else {
            ambient_linkage
        };
        let tp_names: Vec<String> = tparams.iter().map(|p| p.name().to_string()).collect();

        // Check for out-of-line constructor `ns::Class::Class(...)` or destructor `ns::Class::~Class()`!
        if let Some((cls_qname, is_dtor)) = self.try_detect_out_of_line_ctor_dtor(cur, &tp_names) {
            let cls_short = cls_qname.segments.last().unwrap().0.clone();
            let params = self.parse_param_list(cur, &tp_names)?;
            let inits = if !is_dtor {
                self.parse_ctor_init_list(cur, &tp_names)?
            } else {
                Vec::new()
            };
            let body = self.parse_optional_func_body(cur, &tp_names)?;
            return Ok(CxxFuncAst {
                tu_idx: self.tu_idx,
                ns_path: ns_stack.to_vec(),
                enclosing_class: Some(cls_qname),
                tparams,
                linkage: AbiLinkage::CxxItanium,
                is_static: false,
                is_constexpr: quals.is_constexpr,
                is_const_method: false,
                exec_space,
                has_explicit_exec_space,
                name: if is_dtor {
                    format!("~{cls_short}")
                } else {
                    cls_short
                },
                special: if is_dtor {
                    FuncSpecialKind::Destructor
                } else {
                    FuncSpecialKind::Constructor { inits }
                },
                ret_ty: CxxTypeExpr::Builtin(BuiltinType::Void),
                params,
                body,
            });
        }

        let mut ret_ty = self.parse_type_expr(cur, &tp_names)?;

        // Parse optional qualified scope prefix `Class::` / `ns::Class<T>::` before function/operator name!
        let mut scope_segs: Vec<(String, Option<Vec<CxxTemplateArgExpr>>)> = Vec::new();
        let global_root = cur.eat_kind(TokKind::ColonColon);
        loop {
            if cur.is_word("operator") {
                break;
            }
            let seg_ident = self.expect_ident(cur)?;
            let seg_targs = if cur.peek_kind() == Some(TokKind::Lt)
                && self.should_parse_targs_on_declarator(cur)
            {
                Some(self.parse_template_arg_list(cur, &tp_names)?)
            } else {
                None
            };
            if cur.eat_kind(TokKind::ColonColon) {
                scope_segs.push((seg_ident, seg_targs));
            } else {
                // `seg_ident` is the function name itself!
                let params = self.parse_param_list(cur, &tp_names)?;
                let mut is_const_method = false;
                loop {
                    if cur.eat_kind(TokKind::KwConst) {
                        is_const_method = true;
                    } else if cur.eat_word("noexcept") {
                        if cur.peek_kind() == Some(TokKind::LParen) {
                            let close = cur.dyck.match_idx[cur.pos] as usize;
                            cur.pos = close + 1;
                        }
                    } else {
                        break;
                    }
                }
                // Trailing return type `auto foo(...) -> RetType`
                if matches!(ret_ty, CxxTypeExpr::Auto) && cur.eat_kind(TokKind::Arrow) {
                    ret_ty = self.parse_type_expr(cur, &tp_names)?;
                }
                let eff_class = if !scope_segs.is_empty() {
                    Some(CxxQualName {
                        global_root,
                        segments: scope_segs,
                    })
                } else {
                    enclosing
                };
                let body = self.parse_optional_func_body(cur, &tp_names)?;
                return Ok(CxxFuncAst {
                    tu_idx: self.tu_idx,
                    ns_path: ns_stack.to_vec(),
                    enclosing_class: eff_class,
                    tparams,
                    linkage,
                    is_static: quals.is_static,
                    is_constexpr: quals.is_constexpr,
                    is_const_method,
                    exec_space,
                    has_explicit_exec_space,
                    name: seg_ident,
                    special: FuncSpecialKind::Normal,
                    ret_ty,
                    params,
                    body,
                });
            }
        }

        // Overloaded `operator...` (either free function or out-of-line `Class::operator...`)
        let (raw_name, op_sym) = self.parse_func_or_operator_unqualified_name(cur)?;
        let params = self.parse_param_list(cur, &tp_names)?;
        let is_const_method = cur.eat_kind(TokKind::KwConst);
        if matches!(ret_ty, CxxTypeExpr::Auto) && cur.eat_kind(TokKind::Arrow) {
            ret_ty = self.parse_type_expr(cur, &tp_names)?;
        }
        let eff_class = if !scope_segs.is_empty() {
            Some(CxxQualName {
                global_root,
                segments: scope_segs,
            })
        } else {
            enclosing
        };
        let total_arity = if eff_class.is_some() && !quals.is_static {
            params.len() + 1
        } else {
            params.len()
        };
        let sym = op_sym.unwrap();
        let opk = OperatorKind::from_symbol(&sym, Some(total_arity))
            .ok_or_else(|| format!("unsupported operator `operator{sym}`"))?;
        let body = self.parse_optional_func_body(cur, &tp_names)?;

        Ok(CxxFuncAst {
            tu_idx: self.tu_idx,
            ns_path: ns_stack.to_vec(),
            enclosing_class: eff_class,
            tparams,
            linkage,
            is_static: quals.is_static,
            is_constexpr: quals.is_constexpr,
            is_const_method,
            exec_space,
            has_explicit_exec_space,
            name: raw_name,
            special: FuncSpecialKind::Operator(opk),
            ret_ty,
            params,
            body,
        })
    }

    fn should_parse_targs_on_declarator(&self, cur: &TokCursor<'_>) -> bool {
        // True when `<...>` is followed by `::` (e.g. `Layout<A, B>::offset`).
        let mut probe = *cur;
        let mut depth = 0i32;
        while !probe.is_eof() {
            match probe.peek_kind() {
                Some(TokKind::Lt) => {
                    depth += 1;
                    probe.advance();
                }
                Some(TokKind::Gt) => {
                    depth -= 1;
                    probe.advance();
                    if depth == 0 {
                        return probe.peek_kind() == Some(TokKind::ColonColon);
                    }
                }
                Some(TokKind::Shr) => {
                    if depth >= 2 {
                        depth -= 2;
                        probe.advance();
                        if depth == 0 {
                            return probe.peek_kind() == Some(TokKind::ColonColon);
                        }
                    } else {
                        return false;
                    }
                }
                // Skip a balanced `(...)` / `[...]` group (`Box<Inner<int, (32 >> 2)>>::get`):
                // the `>>` inside it is a shift, not two closing angle brackets.
                Some(TokKind::LParen | TokKind::LBracket) => {
                    probe.pos = probe.dyck.match_idx[probe.pos] as usize + 1;
                }
                _ => probe.advance(),
            }
        }
        false
    }

    fn try_detect_out_of_line_ctor_dtor(
        &mut self,
        cur: &mut TokCursor<'_>,
        tp_names: &[String],
    ) -> Option<(CxxQualName, bool)> {
        let saved = *cur;
        let global_root = cur.eat_kind(TokKind::ColonColon);
        let mut segs = Vec::new();
        loop {
            if cur.peek_kind() != Some(TokKind::Ident) {
                *cur = saved;
                return None;
            }
            let id = cur.peek_text().to_string();
            cur.advance();
            let targs = if cur.peek_kind() == Some(TokKind::Lt) {
                self.parse_template_arg_list(cur, tp_names).ok()
            } else {
                None
            };
            segs.push((id, targs));
            if !cur.eat_kind(TokKind::ColonColon) {
                *cur = saved;
                return None;
            }
            // Check `::~Class(` or `::Class(` matching the last class segment!
            let cls_name = &segs.last().unwrap().0;
            if cur.peek_kind() == Some(TokKind::Tilde) {
                cur.advance();
                if cur.is_word(cls_name) {
                    cur.advance();
                    if cur.peek_kind() == Some(TokKind::LParen) {
                        return Some((
                            CxxQualName {
                                global_root,
                                segments: segs,
                            },
                            true,
                        ));
                    }
                }
                *cur = saved;
                return None;
            }
            if cur.is_word(cls_name)
                && cur.pos + 1 < cur.limit
                && cur.tokens.kinds[cur.pos + 1] == TokKind::LParen
            {
                cur.advance();
                return Some((
                    CxxQualName {
                        global_root,
                        segments: segs,
                    },
                    false,
                ));
            }
        }
    }

    fn parse_func_or_operator_unqualified_name(
        &self,
        cur: &mut TokCursor<'_>,
    ) -> Result<(String, Option<String>), String> {
        if cur.eat_word("operator") {
            let sym = match cur.peek_kind() {
                Some(TokKind::LParen) => {
                    cur.advance();
                    cur.expect_kind(TokKind::RParen)?;
                    "()".to_string()
                }
                Some(TokKind::LBracket) => {
                    cur.advance();
                    cur.expect_kind(TokKind::RBracket)?;
                    "[]".to_string()
                }
                Some(
                    TokKind::Plus
                    | TokKind::Minus
                    | TokKind::Star
                    | TokKind::Slash
                    | TokKind::Percent
                    | TokKind::Amp
                    | TokKind::Pipe
                    | TokKind::Caret
                    | TokKind::Tilde
                    | TokKind::Bang
                    | TokKind::Assign
                    | TokKind::Lt
                    | TokKind::Gt
                    | TokKind::Le
                    | TokKind::Ge
                    | TokKind::EqEq
                    | TokKind::Ne
                    | TokKind::Shl
                    | TokKind::Shr
                    | TokKind::AmpAmp
                    | TokKind::PipePipe
                    | TokKind::PlusEq
                    | TokKind::MinusEq
                    | TokKind::StarEq
                    | TokKind::SlashEq
                    | TokKind::PlusPlus
                    | TokKind::MinusMinus
                    | TokKind::Arrow
                    | TokKind::Comma,
                ) => {
                    let s = cur.peek_text().to_string();
                    cur.advance();
                    s
                }
                other => {
                    return Err(format!("unexpected token `{other:?}` after `operator`"))
                }
            };
            Ok((format!("operator{sym}"), Some(sym)))
        } else {
            let n = self.expect_ident(cur)?;
            Ok((n, None))
        }
    }

    fn parse_ctor_init_list(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<Vec<MemberInit>, String> {
        if !cur.eat_kind(TokKind::Colon) {
            return Ok(Vec::new());
        }
        let mut inits = Vec::new();
        loop {
            let field = self.expect_ident(cur)?;
            let args = if cur.peek_kind() == Some(TokKind::LParen) {
                self.parse_call_args_delimited(cur, TokKind::LParen, known_tps)?
            } else if cur.peek_kind() == Some(TokKind::LBrace) {
                self.parse_call_args_delimited(cur, TokKind::LBrace, known_tps)?
            } else {
                return Err(format!(
                    "expected `(` or `{{` in constructor initializer for `{field}`"
                ));
            };
            inits.push(MemberInit { field, args });
            if !cur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        Ok(inits)
    }

    fn parse_optional_func_body(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<Option<Vec<CxxStmt>>, String> {
        if cur.eat_kind(TokKind::Semi) {
            return Ok(None);
        }
        // `= default;`
        if cur.eat_kind(TokKind::Assign) {
            if cur.eat_word("default") {
                cur.expect_kind(TokKind::Semi)?;
                return Ok(Some(Vec::new()));
            }
            return Err("unexpected `=` after function header".to_string());
        }
        if cur.peek_kind() != Some(TokKind::LBrace) {
            return Err(format!(
                "expected `{{` or `;` after function header, found `{}`",
                cur.peek_text()
            ));
        }
        Ok(Some(self.parse_brace_stmts(cur, known_tps)?))
    }

    fn parse_param_list(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<Vec<CxxParamDecl>, String> {
        if cur.peek_kind() != Some(TokKind::LParen) {
            return Err(format!(
                "expected `(` starting parameter list, found `{}`",
                cur.peek_text()
            ));
        }
        let lparen = cur.pos;
        let rparen = cur.dyck.match_idx[lparen] as usize;
        cur.pos = rparen + 1;

        if lparen + 1 == rparen
            || (lparen + 2 == rparen && cur.tokens.kinds[lparen + 1] == TokKind::KwVoid)
        {
            return Ok(Vec::new());
        }

        let mut pcur = cur.sub_cursor(lparen + 1, rparen);
        let mut params = Vec::new();
        while !pcur.is_eof() {
            let mut ty = self.parse_type_expr(&mut pcur, known_tps)?;
            let mut is_pack = false;
            if let CxxTypeExpr::PackExpand(inner) = ty {
                ty = *inner;
                is_pack = true;
            } else if pcur.eat_ellipsis() {
                is_pack = true;
            }
            let name = if pcur.peek_kind() == Some(TokKind::Ident) {
                self.expect_ident(&mut pcur)?
            } else {
                format!("__arg_{}", params.len())
            };
            let default = if pcur.eat_kind(TokKind::Assign) {
                Some(self.parse_expr_prec(&mut pcur, known_tps, 2, false)?)
            } else {
                None
            };
            params.push(CxxParamDecl {
                ty,
                name,
                is_pack,
                default,
            });
            if !pcur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        Ok(params)
    }

    // --- Type & Qualified Name Parsing ---

    fn parse_type_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxTypeExpr, String> {
        let mut leading_const = false;
        while cur.eat_kind(TokKind::KwConst) || cur.eat_word("volatile") {
            leading_const = true;
        }
        // Optional `typename` or `struct` / `class` elaborated specifier
        let _ = cur.eat_kind(TokKind::KwTypename);
        let elaborated_record = matches!(cur.peek_kind(), Some(TokKind::KwStruct | TokKind::KwClass));
        if elaborated_record {
            cur.advance();
        }

        let mut base = if !elaborated_record && cur.eat_word("auto") {
            CxxTypeExpr::Auto
        } else if !elaborated_record && self.is_builtin_type_start(cur) {
            CxxTypeExpr::Builtin(self.parse_builtin_type(cur)?)
        } else {
            let qname = self.parse_qual_name_in_type(cur, known_tps)?;
            CxxTypeExpr::Named(qname)
        };

        while cur.eat_kind(TokKind::KwConst) || cur.eat_word("volatile") {
            leading_const = true;
        }
        if leading_const {
            base = CxxTypeExpr::Const(Box::new(base));
        }

        // Pointer / CV / Reference / Pack suffixes (`*`, `const`, `&`, `&&`, `...`)
        loop {
            if cur.eat_kind(TokKind::Star) {
                base = CxxTypeExpr::Ptr(Box::new(base));
                while cur.eat_kind(TokKind::KwConst) || cur.eat_word("volatile") {
                    base = CxxTypeExpr::Const(Box::new(base));
                }
            } else if cur.eat_kind(TokKind::Amp) {
                base = CxxTypeExpr::LValueRef(Box::new(base));
            } else if cur.eat_kind(TokKind::AmpAmp) {
                base = CxxTypeExpr::RValueRef(Box::new(base));
            } else if cur.eat_ellipsis() {
                base = CxxTypeExpr::PackExpand(Box::new(base));
            } else {
                break;
            }
        }

        Ok(base)
    }

    fn is_builtin_type_start(&self, cur: &TokCursor<'_>) -> bool {
        match cur.peek_kind() {
            Some(
                TokKind::KwVoid
                | TokKind::KwInt
                | TokKind::KwLong
                | TokKind::KwUnsigned
                | TokKind::KwFloat
                | TokKind::KwChar,
            ) => true,
            Some(TokKind::Ident) => matches!(
                cur.peek_text(),
                "bool"
                    | "short"
                    | "signed"
                    | "double"
                    | "uint8_t"
                    | "int8_t"
                    | "uint16_t"
                    | "int16_t"
                    | "uint32_t"
                    | "ptrdiff_t"
                    | "intptr_t"
                    | "uintptr_t"
                    | "nullptr_t"
            ),
            _ => false,
        }
    }

    /// Parse exact LP64 Linux (`aarch64` / `x86_64`) C++ builtin types preserving Itanium ABI distinctions!
    fn parse_builtin_type(&self, cur: &mut TokCursor<'_>) -> Result<BuiltinType, String> {
        if cur.eat_kind(TokKind::KwVoid) {
            return Ok(BuiltinType::Void);
        }
        if cur.eat_kind(TokKind::KwFloat) {
            return Ok(BuiltinType::Float);
        }
        if cur.eat_word("double") {
            return Ok(BuiltinType::Double);
        }
        if cur.eat_word("bool") {
            return Ok(BuiltinType::Bool);
        }
        if cur.eat_word("nullptr_t") {
            return Ok(BuiltinType::Nullptr);
        }
        if cur.eat_word("int8_t") {
            return Ok(BuiltinType::SChar);
        }
        if cur.eat_word("uint8_t") {
            return Ok(BuiltinType::UChar);
        }
        if cur.eat_word("int16_t") {
            return Ok(BuiltinType::Short);
        }
        if cur.eat_word("uint16_t") {
            return Ok(BuiltinType::UShort);
        }
        if cur.eat_word("uint32_t") {
            return Ok(BuiltinType::UInt);
        }
        if cur.eat_word("ptrdiff_t") || cur.eat_word("intptr_t") {
            return Ok(BuiltinType::Long);
        }
        if cur.eat_word("uintptr_t") {
            return Ok(BuiltinType::ULong);
        }

        // Note: `lexer.rs` maps `"uint64_t"` and `"size_t"` to `TokKind::KwUnsigned`
        // and `"int64_t"` / `"ssize_t"` to `TokKind::KwLong` and `"int32_t"` to `TokKind::KwInt`!
        let word = cur.peek_text();
        if word == "uint64_t" || word == "size_t" {
            cur.advance();
            return Ok(BuiltinType::ULong);
        }
        if word == "int64_t" || word == "ssize_t" {
            cur.advance();
            return Ok(BuiltinType::Long);
        }
        if word == "int32_t" {
            cur.advance();
            return Ok(BuiltinType::Int);
        }

        let mut is_unsigned = false;
        let mut is_signed = false;
        if cur.is_word("unsigned") {
            is_unsigned = true;
            cur.advance();
        } else if cur.eat_word("signed") {
            is_signed = true;
        }

        if cur.eat_kind(TokKind::KwChar) {
            return Ok(if is_unsigned {
                BuiltinType::UChar
            } else if is_signed {
                BuiltinType::SChar
            } else {
                BuiltinType::Char
            });
        }
        if cur.eat_word("short") {
            let _ = cur.eat_kind(TokKind::KwInt);
            return Ok(if is_unsigned {
                BuiltinType::UShort
            } else {
                BuiltinType::Short
            });
        }
        if cur.is_word("long") {
            cur.advance();
            if cur.is_word("long") {
                cur.advance();
                let _ = cur.is_word("int") && {
                    cur.advance();
                    true
                };
                return Ok(if is_unsigned {
                    BuiltinType::ULongLong
                } else {
                    BuiltinType::LongLong
                });
            }
            if cur.eat_word("double") {
                return Ok(BuiltinType::LongDouble);
            }
            if cur.is_word("int") {
                cur.advance();
            }
            return Ok(if is_unsigned {
                BuiltinType::ULong
            } else {
                BuiltinType::Long
            });
        }
        if cur.is_word("int") {
            cur.advance();
            return Ok(if is_unsigned {
                BuiltinType::UInt
            } else {
                BuiltinType::Int
            });
        }
        if is_unsigned {
            return Ok(BuiltinType::UInt);
        }
        if is_signed {
            return Ok(BuiltinType::Int);
        }

        Err(format!("expected builtin type, found `{}`", cur.peek_text()))
    }

    fn parse_qual_name_in_type(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxQualName, String> {
        let global_root = cur.eat_kind(TokKind::ColonColon);
        if !global_root && cur.is_word("std") && cur.pos + 2 < cur.limit && cur.tokens.kinds[cur.pos + 1] == TokKind::ColonColon && cur.tokens.text(cur.src, cur.pos + 2) == "nullptr_t" {
            cur.pos += 3;
            return Ok(CxxQualName::simple("nullptr_t"));
        }
        let mut segments = Vec::new();
        loop {
            let _ = cur.eat_kind(TokKind::KwTemplate);
            let seg = self.expect_ident(cur)?;
            let targs = if cur.peek_kind() == Some(TokKind::Lt) {
                Some(self.parse_template_arg_list(cur, known_tps)?)
            } else {
                None
            };
            segments.push((seg, targs));
            if !cur.eat_kind(TokKind::ColonColon) {
                break;
            }
        }
        Ok(CxxQualName {
            global_root,
            segments,
        })
    }

    fn parse_qual_name(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxQualName, String> {
        let global_root = cur.eat_kind(TokKind::ColonColon);
        let mut segments = Vec::new();
        loop {
            let _ = cur.eat_kind(TokKind::KwTemplate);
            let seg = self.expect_ident(cur)?;
            let targs = if cur.peek_kind() == Some(TokKind::Lt)
                && self.can_parse_template_args_in_expr(cur, &seg, known_tps)
            {
                Some(self.parse_template_arg_list(cur, known_tps)?)
            } else {
                None
            };
            segments.push((seg, targs));
            if !cur.eat_kind(TokKind::ColonColon) {
                break;
            }
        }
        Ok(CxxQualName {
            global_root,
            segments,
        })
    }

    /// Decide cleanly whether `ident < ...` in an expression is a template argument list vs `<` comparison!
    fn can_parse_template_args_in_expr(
        &mut self,
        cur: &TokCursor<'_>,
        ident: &str,
        known_tps: &[String],
    ) -> bool {
        if self.known_class_templates.contains(ident) {
            return true;
        }
        let mut probe = *cur;
        if self.parse_template_arg_list(&mut probe, known_tps).is_err() {
            return false;
        }
        // Valid template-id in an expression is immediately followed by `(`, `{`, `::`, `)`, `,`, `;`, `]`!
        matches!(
            probe.peek_kind(),
            Some(
                TokKind::LParen
                    | TokKind::LBrace
                    | TokKind::ColonColon
                    | TokKind::RParen
                    | TokKind::Comma
                    | TokKind::Semi
                    | TokKind::RBracket
            )
        )
    }

    fn parse_template_arg_list(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<Vec<CxxTemplateArgExpr>, String> {
        cur.expect_kind(TokKind::Lt)?;
        let mut args = Vec::new();
        if cur.can_close_template_gt() {
            cur.consume_template_gt()?;
            return Ok(args);
        }
        loop {
            let arg = self.parse_single_template_arg(cur, known_tps)?;
            let arg = if cur.eat_ellipsis() {
                CxxTemplateArgExpr::PackExpand(Box::new(arg))
            } else {
                arg
            };
            args.push(arg);
            if cur.eat_kind(TokKind::Comma) {
                continue;
            }
            cur.consume_template_gt()?;
            break;
        }
        Ok(args)
    }

    fn parse_single_template_arg(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxTemplateArgExpr, String> {
        // 1. Unambiguous type start (`int`, `const T&`, `struct Foo`, `auto`, `typename ...`)
        let starts_type = matches!(
            cur.peek_kind(),
            Some(TokKind::KwConst | TokKind::KwStruct | TokKind::KwClass | TokKind::KwTypename)
        ) || cur.is_word("auto")
            || cur.is_word("volatile")
            || self.is_builtin_type_start(cur);

        if starts_type {
            let mut ty = self.parse_type_expr(cur, known_tps)?;
            if let CxxTypeExpr::PackExpand(inner) = ty {
                ty = *inner;
                return Ok(CxxTemplateArgExpr::PackExpand(Box::new(
                    CxxTemplateArgExpr::Type(ty),
                )));
            }
            return Ok(CxxTemplateArgExpr::Type(ty));
        }

        // 2. Try parsing as `Type` if it begins with an identifier/scope and ends cleanly at `,`, `>`, `>>`, `...`
        //    (without binary arithmetic like `A * B` or `M + 1`!).
        if matches!(cur.peek_kind(), Some(TokKind::Ident | TokKind::ColonColon))
            && !cur.is_word("true")
            && !cur.is_word("false")
            && !cur.is_word("nullptr")
            && !cur.is_word("sizeof")
        {
            let saved = *cur;
            if let Ok(ty) = self.parse_type_expr(cur, known_tps) {
                if cur.peek_kind() == Some(TokKind::Comma)
                    || cur.can_close_template_gt()
                    || cur.is_ellipsis()
                {
                    if let CxxTypeExpr::PackExpand(inner) = ty {
                        return Ok(CxxTemplateArgExpr::PackExpand(Box::new(
                            CxxTemplateArgExpr::Type(*inner),
                        )));
                    }
                    // If `ty` is a known type or template specialization or pointer/ref/const, keep as `Type`;
                    // Note: bare single identifiers `Named(X)` in `CxxTemplateArgExpr::Type(Named(X))`
                    // can ALSO resolve as an NTTP variable `X` during template instantiation!
                    return Ok(CxxTemplateArgExpr::Type(ty));
                }
            }
            *cur = saved;
        }

        // 3. Otherwise parse as an NTTP expression (stopping at top-level `,` or `>` / `>>`)!
        let expr = self.parse_expr_prec(cur, known_tps, 2, true)?;
        Ok(CxxTemplateArgExpr::Expr(expr))
    }

    // --- Statement Parsing ---

    fn parse_brace_stmts(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<Vec<CxxStmt>, String> {
        if cur.peek_kind() != Some(TokKind::LBrace) {
            return Err("expected `{`".to_string());
        }
        let lbrace = cur.pos;
        let rbrace = cur.dyck.match_idx[lbrace] as usize;
        let mut bcur = cur.sub_cursor(lbrace + 1, rbrace);
        let mut local_tps = known_tps.to_vec();
        let mut stmts = Vec::new();
        while !bcur.is_eof() {
            if bcur.eat_kind(TokKind::Semi) {
                continue;
            }
            let s = self.parse_stmt(&mut bcur, &mut local_tps)?;
            stmts.push(s);
        }
        cur.pos = rbrace + 1;
        Ok(stmts)
    }

    fn parse_stmt(
        &mut self,
        cur: &mut TokCursor<'_>,
        local_tps: &mut Vec<String>,
    ) -> Result<CxxStmt, String> {
        if cur.peek_kind() == Some(TokKind::LBrace) {
            let inner_tps = local_tps.clone();
            return Ok(CxxStmt::Block(self.parse_brace_stmts(cur, &inner_tps)?));
        }

        if cur.eat_word("static_assert") {
            let (cond, message) = self.parse_static_assert_tail(cur)?;
            return Ok(CxxStmt::StaticAssert { cond, message });
        }

        if cur.eat_word("using") {
            let name = self.expect_ident(cur)?;
            cur.expect_kind(TokKind::Assign)?;
            let target = self.parse_type_expr(cur, local_tps)?;
            cur.expect_kind(TokKind::Semi)?;
            local_tps.push(name.clone());
            return Ok(CxxStmt::UsingAlias { name, target });
        }

        // `break;` / `continue;` are lexed as plain identifiers; a following `;` makes them the
        // jump statements (C++ reserves both words, so no declaration or expression starts so).
        if (cur.is_word("break") || cur.is_word("continue"))
            && cur.pos + 1 < cur.limit
            && cur.tokens.kinds[cur.pos + 1] == TokKind::Semi
        {
            let is_break = cur.is_word("break");
            cur.advance();
            cur.expect_kind(TokKind::Semi)?;
            return Ok(if is_break { CxxStmt::Break } else { CxxStmt::Continue });
        }

        if cur.eat_kind(TokKind::KwReturn) {
            if cur.eat_kind(TokKind::Semi) {
                return Ok(CxxStmt::Return(None));
            }
            let e = if cur.peek_kind() == Some(TokKind::LBrace) {
                self.parse_init_list_expr(cur, local_tps)?
            } else {
                self.parse_expr(cur, local_tps)?
            };
            cur.expect_kind(TokKind::Semi)?;
            return Ok(CxxStmt::Return(Some(e)));
        }

        if cur.eat_kind(TokKind::KwIf) {
            let is_constexpr = cur.eat_word("constexpr");
            let cond = self.parse_paren_cond(cur, local_tps)?;
            let mut then_tps = local_tps.clone();
            let then_branch = Box::new(self.parse_stmt(cur, &mut then_tps)?);
            let else_branch = if cur.eat_kind(TokKind::KwElse) {
                let mut else_tps = local_tps.clone();
                Some(Box::new(self.parse_stmt(cur, &mut else_tps)?))
            } else {
                None
            };
            return Ok(CxxStmt::If {
                is_constexpr,
                cond,
                then_branch,
                else_branch,
            });
        }

        if cur.eat_kind(TokKind::KwWhile) {
            let cond = self.parse_paren_cond(cur, local_tps)?;
            let mut body_tps = local_tps.clone();
            let body = Box::new(self.parse_stmt(cur, &mut body_tps)?);
            return Ok(CxxStmt::While { cond, body });
        }

        if cur.eat_kind(TokKind::KwFor) {
            if cur.peek_kind() != Some(TokKind::LParen) {
                return Err("expected `(` after `for`".to_string());
            }
            let lparen = cur.pos;
            let rparen = cur.dyck.match_idx[lparen] as usize;
            cur.pos = rparen + 1;

            let mut fcur = cur.sub_cursor(lparen + 1, rparen);
            let mut for_tps = local_tps.clone();
            let init = if fcur.eat_kind(TokKind::Semi) {
                None
            } else if let Some(vd) = self.try_parse_var_decl_stmt(&mut fcur, &for_tps)? {
                Some(Box::new(vd))
            } else {
                let e = self.parse_expr(&mut fcur, &for_tps)?;
                fcur.expect_kind(TokKind::Semi)?;
                Some(Box::new(CxxStmt::Expr(e)))
            };
            let cond = if fcur.eat_kind(TokKind::Semi) {
                None
            } else {
                let c = self.parse_expr(&mut fcur, &for_tps)?;
                fcur.expect_kind(TokKind::Semi)?;
                Some(c)
            };
            let step = if fcur.is_eof() {
                None
            } else {
                Some(self.parse_expr(&mut fcur, &for_tps)?)
            };

            let body = Box::new(self.parse_stmt(cur, &mut for_tps)?);
            return Ok(CxxStmt::For {
                init,
                cond,
                step,
                body,
            });
        }

        if let Some(vdecl) = self.try_parse_var_decl_stmt(cur, local_tps)? {
            return Ok(vdecl);
        }

        let expr = self.parse_expr(cur, local_tps)?;
        cur.expect_kind(TokKind::Semi)?;
        Ok(CxxStmt::Expr(expr))
    }

    fn parse_paren_cond(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        if cur.peek_kind() != Some(TokKind::LParen) {
            return Err("expected `(` before condition".to_string());
        }
        let lparen = cur.pos;
        let rparen = cur.dyck.match_idx[lparen] as usize;
        let mut ccur = cur.sub_cursor(lparen + 1, rparen);
        let e = self.parse_expr(&mut ccur, known_tps)?;
        cur.pos = rparen + 1;
        Ok(e)
    }

    fn try_parse_var_decl_stmt(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<Option<CxxStmt>, String> {
        let saved = *cur;
        let mut is_constexpr = false;
        loop {
            if cur.eat_word("constexpr") {
                is_constexpr = true;
            } else if cur.eat_kind(TokKind::KwStatic) {
                // local static not needed unless constexpr
            } else {
                break;
            }
        }

        // Fast reject: if not `constexpr` and doesn't start like a type or qualified identifier, skip.
        let can_start_type = is_constexpr
            || matches!(
                cur.peek_kind(),
                Some(
                    TokKind::KwConst
                        | TokKind::KwStruct
                        | TokKind::KwClass
                        | TokKind::KwTypename
                        | TokKind::Ident
                        | TokKind::ColonColon
                )
            )
            || self.is_builtin_type_start(cur);
        if !can_start_type {
            *cur = saved;
            return Ok(None);
        }

        // Never treat keywords `true`/`false`/`nullptr`/`this`/`sizeof` as types!
        if !is_constexpr
            && matches!(
                cur.peek_text(),
                "true" | "false" | "nullptr" | "this" | "sizeof"
            )
        {
            *cur = saved;
            return Ok(None);
        }

        let Ok(ty) = self.parse_type_expr(cur, known_tps) else {
            *cur = saved;
            return Ok(None);
        };

        // Must immediately be followed by variable name `Ident`!
        if cur.peek_kind() != Some(TokKind::Ident) {
            *cur = saved;
            return Ok(None);
        }
        let var_name = cur.peek_text().to_string();
        cur.advance();

        // After `Type var_name`, valid variable declaration continuations are `;`, `=`, `(`, `{`, `[`, `,`!
        match cur.peek_kind() {
            Some(TokKind::Semi) => {
                cur.advance();
                Ok(Some(CxxStmt::VarDecl {
                    is_constexpr,
                    ty,
                    name: var_name,
                    array_len: None,
                    init: VarInit::None,
                }))
            }
            Some(TokKind::LBracket) => {
                let lbr = cur.pos;
                let rbr = cur.dyck.match_idx[lbr] as usize;
                let mut lcur = cur.sub_cursor(lbr + 1, rbr);
                let len_expr = self.parse_expr(&mut lcur, known_tps)?;
                cur.pos = rbr + 1;
                let init = if cur.eat_kind(TokKind::Assign) {
                    if cur.peek_kind() == Some(TokKind::LBrace) {
                        VarInit::Copy(self.parse_init_list_expr(cur, known_tps)?)
                    } else {
                        VarInit::Copy(self.parse_expr(cur, known_tps)?)
                    }
                } else if cur.peek_kind() == Some(TokKind::LBrace) {
                    VarInit::Copy(self.parse_init_list_expr(cur, known_tps)?)
                } else {
                    VarInit::None
                };
                cur.expect_kind(TokKind::Semi)?;
                Ok(Some(CxxStmt::VarDecl {
                    is_constexpr,
                    ty,
                    name: var_name,
                    array_len: Some(len_expr),
                    init,
                }))
            }
            Some(TokKind::Assign) => {
                cur.advance();
                let init_expr = if cur.peek_kind() == Some(TokKind::LBrace) {
                    self.parse_init_list_expr(cur, known_tps)?
                } else {
                    self.parse_expr_prec(cur, known_tps, 2, false)?
                };
                // Support multi-declarator `int a = 1, b = 2;` cleanly by bundling into `Block`!
                if cur.eat_kind(TokKind::Comma) {
                    let mut multi = vec![CxxStmt::VarDecl {
                        is_constexpr,
                        ty: ty.clone(),
                        name: var_name,
                        array_len: None,
                        init: VarInit::Copy(init_expr),
                    }];
                    let base_ty = strip_ptr_ref_for_multi(&ty);
                    loop {
                        let mut item_ty = base_ty.clone();
                        while cur.eat_kind(TokKind::Star) {
                            item_ty = CxxTypeExpr::Ptr(Box::new(item_ty));
                        }
                        if cur.eat_kind(TokKind::Amp) {
                            item_ty = CxxTypeExpr::LValueRef(Box::new(item_ty));
                        }
                        let next_name = self.expect_ident(cur)?;
                        let next_init = if cur.eat_kind(TokKind::Assign) {
                            VarInit::Copy(self.parse_expr_prec(cur, known_tps, 2, false)?)
                        } else {
                            VarInit::None
                        };
                        multi.push(CxxStmt::VarDecl {
                            is_constexpr,
                            ty: item_ty,
                            name: next_name,
                            array_len: None,
                            init: next_init,
                        });
                        if !cur.eat_kind(TokKind::Comma) {
                            break;
                        }
                    }
                    cur.expect_kind(TokKind::Semi)?;
                    return Ok(Some(CxxStmt::Block(multi)));
                }
                cur.expect_kind(TokKind::Semi)?;
                Ok(Some(CxxStmt::VarDecl {
                    is_constexpr,
                    ty,
                    name: var_name,
                    array_len: None,
                    init: VarInit::Copy(init_expr),
                }))
            }
            Some(TokKind::Comma) => {
                cur.advance();
                let base_ty = strip_ptr_ref_for_multi(&ty);
                let mut multi = vec![CxxStmt::VarDecl {
                    is_constexpr,
                    ty,
                    name: var_name,
                    array_len: None,
                    init: VarInit::None,
                }];
                loop {
                    let mut item_ty = base_ty.clone();
                    while cur.eat_kind(TokKind::Star) {
                        item_ty = CxxTypeExpr::Ptr(Box::new(item_ty));
                    }
                    let next_name = self.expect_ident(cur)?;
                    let next_init = if cur.eat_kind(TokKind::Assign) {
                        VarInit::Copy(self.parse_expr_prec(cur, known_tps, 2, false)?)
                    } else {
                        VarInit::None
                    };
                    multi.push(CxxStmt::VarDecl {
                        is_constexpr,
                        ty: item_ty,
                        name: next_name,
                        array_len: None,
                        init: next_init,
                    });
                    if !cur.eat_kind(TokKind::Comma) {
                        break;
                    }
                }
                cur.expect_kind(TokKind::Semi)?;
                Ok(Some(CxxStmt::Block(multi)))
            }
            Some(TokKind::LParen) => {
                // Direct initialization `Vec2 v(3, 4);`
                // Guard against `a * b;` misparsed as `TypePtr(a) b` -> `b` followed by `;`?
                // Wait: in `a * b;`, `a` is ONLY a valid `Type` if `a` is not a local variable!
                // Here `LParen` follows `var_name`: `a * fn(x);`! Wait: in `a * fn(x);` as an expression statement,
                // nobody writes a discarded multiply `a * fn(x);`, AND we can verify `ty` looks like a real type!
                if !self.is_plausible_decl_type(&ty, known_tps, is_constexpr) {
                    *cur = saved;
                    return Ok(None);
                }
                let args = self.parse_call_args_delimited(cur, TokKind::LParen, known_tps)?;
                cur.expect_kind(TokKind::Semi)?;
                Ok(Some(CxxStmt::VarDecl {
                    is_constexpr,
                    ty,
                    name: var_name,
                    array_len: None,
                    init: VarInit::DirectParens(args),
                }))
            }
            Some(TokKind::LBrace) => {
                let args = self.parse_call_args_delimited(cur, TokKind::LBrace, known_tps)?;
                cur.expect_kind(TokKind::Semi)?;
                Ok(Some(CxxStmt::VarDecl {
                    is_constexpr,
                    ty,
                    name: var_name,
                    array_len: None,
                    init: VarInit::DirectBraces(args),
                }))
            }
            _ => {
                *cur = saved;
                Ok(None)
            }
        }
    }

    fn is_plausible_decl_type(
        &self,
        ty: &CxxTypeExpr,
        known_tps: &[String],
        is_constexpr: bool,
    ) -> bool {
        if is_constexpr {
            return true;
        }
        match ty {
            CxxTypeExpr::Builtin(_) | CxxTypeExpr::Auto | CxxTypeExpr::Const(_) => true,
            CxxTypeExpr::Ptr(inner)
            | CxxTypeExpr::LValueRef(inner)
            | CxxTypeExpr::RValueRef(inner)
            | CxxTypeExpr::PackExpand(inner) => {
                self.is_plausible_decl_type(inner, known_tps, false)
            }
            CxxTypeExpr::Named(qn) => {
                if qn.segments.len() > 1 || qn.segments[0].1.is_some() {
                    return true;
                }
                let n = &qn.segments[0].0;
                self.known_type_names.contains(n) || known_tps.iter().any(|tp| tp == n)
            }
        }
    }

    // --- Expression Parsing (Pratt Precedence Climbing + C++17 Folds + Lambdas) ---

    fn parse_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        self.parse_expr_prec(cur, known_tps, 1, false)
    }

    fn parse_expr_prec(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        min_prec: u8,
        stop_at_template_gt: bool,
    ) -> Result<CxxExpr, String> {
        let mut lhs = self.parse_prefix_expr(cur, known_tps, stop_at_template_gt)?;

        loop {
            if cur.is_eof() {
                break;
            }
            if stop_at_template_gt && cur.can_close_template_gt() {
                break;
            }

            // Ternary `cond ? then_e : else_e` (precedence 2, right-associative)
            if min_prec <= 2 && cur.peek_kind() == Some(TokKind::Question) {
                cur.advance();
                let then_e = self.parse_expr_prec(cur, known_tps, 1, false)?;
                cur.expect_kind(TokKind::Colon)?;
                let else_e = self.parse_expr_prec(cur, known_tps, 2, stop_at_template_gt)?;
                lhs = CxxExpr::Ternary {
                    cond: Box::new(lhs),
                    then_e: Box::new(then_e),
                    else_e: Box::new(else_e),
                };
                continue;
            }

            let Some((op, prec, right_assoc)) = self.peek_binop(cur, stop_at_template_gt) else {
                break;
            };
            if prec < min_prec {
                break;
            }
            cur.advance();
            let next_min = if right_assoc { prec } else { prec + 1 };
            let rhs = self.parse_expr_prec(cur, known_tps, next_min, stop_at_template_gt)?;
            lhs = CxxExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }

        Ok(lhs)
    }

    fn peek_binop(&self, cur: &TokCursor<'_>, stop_at_template_gt: bool) -> Option<(BinOp, u8, bool)> {
        if cur.is_ellipsis() {
            return None;
        }
        let tk = cur.peek_kind()?;
        if stop_at_template_gt && matches!(tk, TokKind::Gt | TokKind::Shr) {
            return None;
        }
        Some(match tk {
            TokKind::Comma => (BinOp::Comma, 1, false),
            TokKind::Assign => (BinOp::Assign, 2, true),
            TokKind::PlusEq => (BinOp::AddAssign, 2, true),
            TokKind::MinusEq => (BinOp::SubAssign, 2, true),
            TokKind::StarEq => (BinOp::MulAssign, 2, true),
            TokKind::SlashEq => (BinOp::DivAssign, 2, true),
            TokKind::PipePipe => (BinOp::LogOr, 3, false),
            TokKind::AmpAmp => (BinOp::LogAnd, 4, false),
            TokKind::Pipe => (BinOp::BitOr, 5, false),
            TokKind::Caret => (BinOp::BitXor, 6, false),
            TokKind::Amp => (BinOp::BitAnd, 7, false),
            TokKind::EqEq => (BinOp::Eq, 8, false),
            TokKind::Ne => (BinOp::Ne, 8, false),
            TokKind::Lt => (BinOp::Lt, 9, false),
            TokKind::Le => (BinOp::Le, 9, false),
            TokKind::Gt => (BinOp::Gt, 9, false),
            TokKind::Ge => (BinOp::Ge, 9, false),
            TokKind::Shl => (BinOp::Shl, 10, false),
            TokKind::Shr => (BinOp::Shr, 10, false),
            TokKind::Plus => (BinOp::Add, 11, false),
            TokKind::Minus => (BinOp::Sub, 11, false),
            TokKind::Star => (BinOp::Mul, 12, false),
            TokKind::Slash => (BinOp::Div, 12, false),
            TokKind::Percent => (BinOp::Rem, 12, false),
            _ => return None,
        })
    }

    fn parse_prefix_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        stop_at_template_gt: bool,
    ) -> Result<CxxExpr, String> {
        // C-style cast `(Type)expr`
        if cur.peek_kind() == Some(TokKind::LParen) && !cur.split_shr {
            let lparen = cur.pos;
            let rparen = cur.dyck.match_idx[lparen] as usize;
            if rparen + 1 < cur.limit && self.can_follow_c_cast(cur, rparen + 1) {
                let mut tcur = cur.sub_cursor(lparen + 1, rparen);
                if let Ok(ty) = self.parse_type_expr(&mut tcur, known_tps) {
                    if tcur.is_eof() && self.is_plausible_decl_type(&ty, known_tps, false) {
                        cur.pos = rparen + 1;
                        let operand =
                            self.parse_prefix_expr(cur, known_tps, stop_at_template_gt)?;
                        return Ok(CxxExpr::Cast {
                            ty,
                            expr: Box::new(operand),
                        });
                    }
                }
            }
        }

        // Prefix unary operators
        let uop = match cur.peek_kind() {
            Some(TokKind::Plus) => Some(UnaryOp::Plus),
            Some(TokKind::Minus) => Some(UnaryOp::Neg),
            Some(TokKind::Bang) => Some(UnaryOp::LogNot),
            Some(TokKind::Tilde) => Some(UnaryOp::BitNot),
            Some(TokKind::Star) => Some(UnaryOp::Deref),
            Some(TokKind::Amp) => Some(UnaryOp::AddrOf),
            Some(TokKind::PlusPlus) => Some(UnaryOp::PreInc),
            Some(TokKind::MinusMinus) => Some(UnaryOp::PreDec),
            _ => None,
        };
        if let Some(op) = uop {
            cur.advance();
            let expr = self.parse_prefix_expr(cur, known_tps, stop_at_template_gt)?;
            return Ok(CxxExpr::Unary {
                op,
                expr: Box::new(expr),
            });
        }

        let primary = self.parse_primary_expr(cur, known_tps)?;
        self.parse_postfix_tail(cur, primary, known_tps)
    }

    fn can_follow_c_cast(&self, cur: &TokCursor<'_>, idx: usize) -> bool {
        let tk = cur.tokens.kinds[idx];
        matches!(
            tk,
            TokKind::Ident
                | TokKind::IntLit
                | TokKind::FloatLit
                | TokKind::CharLit
                | TokKind::StringLit
                | TokKind::LParen
                | TokKind::Star
                | TokKind::Amp
                | TokKind::Minus
                | TokKind::Plus
                | TokKind::Bang
                | TokKind::Tilde
        )
    }

    fn parse_primary_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        // 1. Parenthesized expression OR C++17 Fold Expression `(... op E)` / `(E op ...)` / `(A op ... op B)`!
        if cur.peek_kind() == Some(TokKind::LParen) {
            let lparen = cur.pos;
            let rparen = cur.dyck.match_idx[lparen] as usize;
            let mut pcur = cur.sub_cursor(lparen + 1, rparen);
            cur.pos = rparen + 1;

            if pcur.eat_ellipsis() {
                // Unary left fold `(... op E)`
                let Some((op, _, _)) = self.peek_binop(&pcur, false) else {
                    return Err("expected fold operator after `(...`".to_string());
                };
                pcur.advance();
                let rhs_pat = self.parse_expr(&mut pcur, known_tps)?;
                return Ok(CxxExpr::Fold {
                    op,
                    lhs: Box::new(rhs_pat),
                    rhs: None,
                    is_unary_left: true,
                });
            }

            // Check for top-level `op ...` inside `( ... )`!
            if let Some(fold_expr) = self.try_parse_paren_fold(&pcur, lparen, rparen, known_tps)? {
                return Ok(fold_expr);
            }

            return self.parse_expr(&mut pcur, known_tps);
        }

        // 2. C++17 / CUDA Lambda `[captures] [quals] [(params)] [quals] [-> Ret] { body }`
        if cur.peek_kind() == Some(TokKind::LBracket) {
            return self.parse_lambda_expr(cur, known_tps);
        }

        // 3. Brace initializer list `{ e1, e2, ... }`
        if cur.peek_kind() == Some(TokKind::LBrace) {
            return self.parse_init_list_expr(cur, known_tps);
        }

        // 4. Literals & keywords
        match cur.peek_kind() {
            Some(TokKind::IntLit) => {
                let lit = parse_int_literal(cur.peek_text())?;
                cur.advance();
                let builtin = match (lit.is_long, lit.is_unsigned) {
                    (false, false) => BuiltinType::Int,
                    (false, true) => BuiltinType::UInt,
                    (true, false) => BuiltinType::Long,
                    (true, true) => BuiltinType::ULong,
                };
                let val = if lit.is_unsigned {
                    i128::from(lit.bits)
                } else if !lit.is_long {
                    i128::from(lit.bits as i32)
                } else {
                    i128::from(lit.bits as i64)
                };
                return Ok(CxxExpr::IntLit { val, builtin });
            }
            Some(TokKind::FloatLit) => {
                let raw = cur.peek_text().trim_end_matches(['f', 'F', 'l', 'L']);
                let v: f32 = raw
                    .parse()
                    .map_err(|e| format!("invalid float literal `{raw}`: {e}"))?;
                cur.advance();
                return Ok(CxxExpr::FloatLit(v));
            }
            Some(TokKind::CharLit) => {
                let ch = decode_char_lit(cur.peek_text());
                cur.advance();
                return Ok(CxxExpr::CharLit(ch));
            }
            Some(TokKind::StringLit) => {
                let s = decode_str_lit(cur.peek_text());
                cur.advance();
                return Ok(CxxExpr::StringLit(s));
            }
            _ => {}
        }

        if cur.eat_word("true") {
            return Ok(CxxExpr::BoolLit(true));
        }
        if cur.eat_word("false") {
            return Ok(CxxExpr::BoolLit(false));
        }
        if cur.eat_word("nullptr") {
            return Ok(CxxExpr::Nullptr);
        }
        if cur.eat_word("this") {
            return Ok(CxxExpr::This);
        }

        // `sizeof...(Pack)` and `sizeof(TypeOrExpr)`
        if cur.eat_word("sizeof") {
            if cur.eat_ellipsis() {
                cur.expect_kind(TokKind::LParen)?;
                let pname = self.expect_ident(cur)?;
                cur.expect_kind(TokKind::RParen)?;
                return Ok(CxxExpr::SizeofPack(pname));
            }
            if cur.peek_kind() == Some(TokKind::LParen) {
                let lp = cur.pos;
                let rp = cur.dyck.match_idx[lp] as usize;
                cur.pos = rp + 1;
                let mut scur = cur.sub_cursor(lp + 1, rp);
                let saved = scur;
                if let Ok(ty) = self.parse_type_expr(&mut scur, known_tps) {
                    if scur.is_eof() && self.is_plausible_decl_type(&ty, known_tps, false) {
                        return Ok(CxxExpr::SizeofType(ty));
                    }
                }
                scur = saved;
                let e = self.parse_expr(&mut scur, known_tps)?;
                return Ok(CxxExpr::SizeofExpr(Box::new(e)));
            }
        }

        // C++ named casts: `static_cast<T>(e)`, `reinterpret_cast<T>(e)`, `const_cast<T>(e)`
        if cur.is_word("static_cast")
            || cur.is_word("reinterpret_cast")
            || cur.is_word("const_cast")
        {
            cur.advance();
            cur.expect_kind(TokKind::Lt)?;
            let ty = self.parse_type_expr(cur, known_tps)?;
            cur.consume_template_gt()?;
            let inner = self.parse_paren_cond(cur, known_tps)?;
            return Ok(CxxExpr::Cast {
                ty,
                expr: Box::new(inner),
            });
        }

        // Functional builtin cast `int(x)` / `float(x)` / `bool(x)` / `long(x)`
        if self.is_builtin_type_start(cur) {
            let bty = self.parse_builtin_type(cur)?;
            if cur.peek_kind() == Some(TokKind::LParen) {
                let e = self.parse_paren_cond(cur, known_tps)?;
                return Ok(CxxExpr::Cast {
                    ty: CxxTypeExpr::Builtin(bty),
                    expr: Box::new(e),
                });
            }
            if cur.peek_kind() == Some(TokKind::LBrace) {
                let args = self.parse_call_args_delimited(cur, TokKind::LBrace, known_tps)?;
                let e = match args.into_iter().next() {
                    Some(CxxCallArg::Single(x)) => x,
                    _ => CxxExpr::IntLit {
                        val: 0,
                        builtin: bty,
                    },
                };
                return Ok(CxxExpr::Cast {
                    ty: CxxTypeExpr::Builtin(bty),
                    expr: Box::new(e),
                });
            }
            return Err(format!("unexpected builtin type `{bty:?}` in expression"));
        }

        // Qualified/unqualified identifier, temporary construction `Type{...}` / `Type(...)`, or variable/fn reference!
        let qname = self.parse_qual_name(cur, known_tps)?;
        if cur.peek_kind() == Some(TokKind::LBrace) {
            let args = self.parse_call_args_delimited(cur, TokKind::LBrace, known_tps)?;
            return Ok(CxxExpr::Construct {
                ty: CxxTypeExpr::Named(qname),
                args,
                is_brace: true,
            });
        }
        Ok(CxxExpr::Name(qname))
    }

    fn try_parse_paren_fold(
        &mut self,
        pcur: &TokCursor<'_>,
        lparen: usize,
        rparen: usize,
        known_tps: &[String],
    ) -> Result<Option<CxxExpr>, String> {
        let inner_d = pcur.dyck.depth[lparen] + 1;
        // Scan for `...` at `inner_d` inside `( ... )`!
        let mut ell_idx = None;
        let mut i = lparen + 1;
        while i + 2 < rparen {
            if pcur.dyck.depth[i] == inner_d
                && pcur.tokens.kinds[i] == TokKind::Dot
                && pcur.tokens.kinds[i + 1] == TokKind::Dot
                && pcur.tokens.kinds[i + 2] == TokKind::Dot
                && pcur.tokens.offsets[i + 1] == pcur.tokens.offsets[i] + 1
                && pcur.tokens.offsets[i + 2] == pcur.tokens.offsets[i] + 2
            {
                // Make sure `...` is preceded by a binary fold operator (not `fn(xs...)`)!
                if i > lparen + 1 {
                    let op_cur = pcur.sub_cursor(i - 1, i);
                    if self.peek_binop(&op_cur, false).is_some() {
                        ell_idx = Some(i);
                        break;
                    }
                }
            }
            i += 1;
        }
        let Some(ell) = ell_idx else {
            return Ok(None);
        };
        let op1_tok = ell - 1;
        let op1_cur = pcur.sub_cursor(op1_tok, ell);
        let (op1, _, _) = self
            .peek_binop(&op1_cur, false)
            .ok_or_else(|| "invalid operator before `...` in fold expression".to_string())?;
        let mut lhs_cur = pcur.sub_cursor(lparen + 1, op1_tok);
        let lhs = self.parse_expr(&mut lhs_cur, known_tps)?;

        let after_ell = ell + 3;
        if after_ell == rparen {
            // Unary right fold `(E op ...)`
            return Ok(Some(CxxExpr::Fold {
                op: op1,
                lhs: Box::new(lhs),
                rhs: None,
                is_unary_left: false,
            }));
        }

        // Binary fold `(A op ... op B)`
        let op2_cur = pcur.sub_cursor(after_ell, after_ell + 1);
        let (op2, _, _) = self
            .peek_binop(&op2_cur, false)
            .ok_or_else(|| "expected matching binary operator after `...` in fold".to_string())?;
        if op1 != op2 {
            return Err(format!(
                "mismatched operators `{op1:?}` and `{op2:?}` in binary fold expression"
            ));
        }
        let mut rhs_cur = pcur.sub_cursor(after_ell + 1, rparen);
        let rhs = self.parse_expr(&mut rhs_cur, known_tps)?;
        Ok(Some(CxxExpr::Fold {
            op: op1,
            lhs: Box::new(lhs),
            rhs: Some(Box::new(rhs)),
            is_unary_left: false,
        }))
    }

    fn parse_postfix_tail(
        &mut self,
        cur: &mut TokCursor<'_>,
        mut base: CxxExpr,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        loop {
            match cur.peek_kind() {
                Some(TokKind::LParen) => {
                    let args = self.parse_call_args_delimited(cur, TokKind::LParen, known_tps)?;
                    // Check if `base` is actually a known type/class construction `Vec2(3, 4)`!
                    if let CxxExpr::Name(ref qn) = base {
                        let is_type = if qn.segments.len() == 1 && qn.segments[0].1.is_none() {
                            let n = &qn.segments[0].0;
                            self.known_type_names.contains(n) || known_tps.iter().any(|tp| tp == n)
                        } else {
                            qn.segments.last().unwrap().1.is_some()
                                && self
                                    .known_class_templates
                                    .contains(&qn.segments.last().unwrap().0)
                        };
                        if is_type {
                            base = CxxExpr::Construct {
                                ty: CxxTypeExpr::Named(qn.clone()),
                                args,
                                is_brace: false,
                            };
                            continue;
                        }
                    }
                    base = CxxExpr::Call {
                        callee: Box::new(base),
                        args,
                    };
                }
                Some(TokKind::LBracket) => {
                    let lbr = cur.pos;
                    let rbr = cur.dyck.match_idx[lbr] as usize;
                    let mut icur = cur.sub_cursor(lbr + 1, rbr);
                    let idx = self.parse_expr(&mut icur, known_tps)?;
                    cur.pos = rbr + 1;
                    base = CxxExpr::Index {
                        base: Box::new(base),
                        index: Box::new(idx),
                    };
                }
                Some(TokKind::Dot) if !cur.is_ellipsis() => {
                    cur.advance();
                    let _ = cur.eat_kind(TokKind::KwTemplate);
                    let field = if cur.is_word("operator") {
                        self.parse_func_or_operator_unqualified_name(cur)?.0
                    } else {
                        self.expect_ident(cur)?
                    };
                    let template_args = if cur.peek_kind() == Some(TokKind::Lt)
                        && self.can_parse_template_args_in_expr(cur, &field, known_tps)
                    {
                        Some(self.parse_template_arg_list(cur, known_tps)?)
                    } else {
                        None
                    };
                    base = CxxExpr::Member {
                        base: Box::new(base),
                        field,
                        is_arrow: false,
                        template_args,
                    };
                }
                Some(TokKind::Arrow) => {
                    cur.advance();
                    let _ = cur.eat_kind(TokKind::KwTemplate);
                    let field = if cur.is_word("operator") {
                        self.parse_func_or_operator_unqualified_name(cur)?.0
                    } else {
                        self.expect_ident(cur)?
                    };
                    let template_args = if cur.peek_kind() == Some(TokKind::Lt)
                        && self.can_parse_template_args_in_expr(cur, &field, known_tps)
                    {
                        Some(self.parse_template_arg_list(cur, known_tps)?)
                    } else {
                        None
                    };
                    base = CxxExpr::Member {
                        base: Box::new(base),
                        field,
                        is_arrow: true,
                        template_args,
                    };
                }
                Some(TokKind::PlusPlus) => {
                    cur.advance();
                    base = CxxExpr::Unary {
                        op: UnaryOp::PostInc,
                        expr: Box::new(base),
                    };
                }
                Some(TokKind::MinusMinus) => {
                    cur.advance();
                    base = CxxExpr::Unary {
                        op: UnaryOp::PostDec,
                        expr: Box::new(base),
                    };
                }
                _ => break,
            }
        }
        Ok(base)
    }

    fn parse_call_args_delimited(
        &mut self,
        cur: &mut TokCursor<'_>,
        open_kind: TokKind,
        known_tps: &[String],
    ) -> Result<Vec<CxxCallArg>, String> {
        if cur.peek_kind() != Some(open_kind) {
            return Err(format!("expected `{open_kind:?}`"));
        }
        let open = cur.pos;
        let close = cur.dyck.match_idx[open] as usize;
        cur.pos = close + 1;
        if open + 1 == close {
            return Ok(Vec::new());
        }
        let mut acur = cur.sub_cursor(open + 1, close);
        let mut args = Vec::new();
        while !acur.is_eof() {
            let e = if acur.peek_kind() == Some(TokKind::LBrace) {
                self.parse_init_list_expr(&mut acur, known_tps)?
            } else {
                self.parse_expr_prec(&mut acur, known_tps, 2, false)?
            };
            let item = if acur.eat_ellipsis() {
                CxxCallArg::PackExpand(e)
            } else {
                CxxCallArg::Single(e)
            };
            args.push(item);
            if !acur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        Ok(args)
    }

    fn parse_init_list_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        let lbrace = cur.pos;
        let rbrace = cur.dyck.match_idx[lbrace] as usize;
        cur.pos = rbrace + 1;
        if lbrace + 1 == rbrace {
            return Ok(CxxExpr::InitList(Vec::new()));
        }
        let mut icur = cur.sub_cursor(lbrace + 1, rbrace);
        let mut elems = Vec::new();
        while !icur.is_eof() {
            let e = self.parse_expr_prec(&mut icur, known_tps, 2, false)?;
            elems.push(e);
            if !icur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        Ok(CxxExpr::InitList(elems))
    }

    fn parse_lambda_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxExpr, String> {
        let lbr = cur.pos;
        let rbr = cur.dyck.match_idx[lbr] as usize;
        cur.pos = rbr + 1;

        let mut ccur = cur.sub_cursor(lbr + 1, rbr);
        let mut capture_default = CaptureDefault::None;
        let mut captures = Vec::new();

        if !ccur.is_eof() {
            if ccur.peek_kind() == Some(TokKind::Assign)
                && (ccur.pos + 1 == ccur.limit
                    || ccur.tokens.kinds[ccur.pos + 1] == TokKind::Comma)
            {
                capture_default = CaptureDefault::ByValue;
                ccur.advance();
                let _ = ccur.eat_kind(TokKind::Comma);
            } else if ccur.peek_kind() == Some(TokKind::Amp)
                && (ccur.pos + 1 == ccur.limit
                    || ccur.tokens.kinds[ccur.pos + 1] == TokKind::Comma)
            {
                capture_default = CaptureDefault::ByRef;
                ccur.advance();
                let _ = ccur.eat_kind(TokKind::Comma);
            }

            while !ccur.is_eof() {
                if ccur.eat_word("this") {
                    captures.push(LambdaCaptureItem::This);
                } else {
                    let is_ref = ccur.eat_kind(TokKind::Amp);
                    let cname = self.expect_ident(&mut ccur)?;
                    if ccur.eat_kind(TokKind::Assign) {
                        let expr = self.parse_expr_prec(&mut ccur, known_tps, 2, false)?;
                        captures.push(LambdaCaptureItem::Init {
                            name: cname,
                            is_ref,
                            expr,
                        });
                    } else if is_ref {
                        captures.push(LambdaCaptureItem::ByRef(cname));
                    } else {
                        captures.push(LambdaCaptureItem::ByValue(cname));
                    }
                }
                if !ccur.eat_kind(TokKind::Comma) {
                    break;
                }
            }
        }

        let mut has_host = false;
        let mut has_device = false;
        let mut is_constexpr = false;
        let mut is_mutable = false;

        let parse_lambda_quals =
            |c: &mut TokCursor<'_>, hh: &mut bool, hd: &mut bool, ce: &mut bool, mu: &mut bool| {
                loop {
                    if c.eat_kind(TokKind::KwHost) {
                        *hh = true;
                    } else if c.eat_kind(TokKind::KwDevice) {
                        *hd = true;
                    } else if c.eat_word("constexpr") {
                        *ce = true;
                    } else if c.eat_word("mutable") {
                        *mu = true;
                    } else if c.eat_word("noexcept") {
                        if c.peek_kind() == Some(TokKind::LParen) {
                            let close = c.dyck.match_idx[c.pos] as usize;
                            c.pos = close + 1;
                        }
                    } else {
                        break;
                    }
                }
            };

        parse_lambda_quals(
            cur,
            &mut has_host,
            &mut has_device,
            &mut is_constexpr,
            &mut is_mutable,
        );

        let params = if cur.peek_kind() == Some(TokKind::LParen) {
            self.parse_param_list(cur, known_tps)?
        } else {
            Vec::new()
        };

        parse_lambda_quals(
            cur,
            &mut has_host,
            &mut has_device,
            &mut is_constexpr,
            &mut is_mutable,
        );

        let ret_ty = if cur.eat_kind(TokKind::Arrow) {
            Some(self.parse_type_expr(cur, known_tps)?)
        } else {
            None
        };

        parse_lambda_quals(
            cur,
            &mut has_host,
            &mut has_device,
            &mut is_constexpr,
            &mut is_mutable,
        );

        let exec_space = if has_host && has_device {
            Some(ExecSpace::HostDevice)
        } else if has_device {
            Some(ExecSpace::Device)
        } else if has_host {
            Some(ExecSpace::Host)
        } else {
            None
        };

        let body = self.parse_brace_stmts(cur, known_tps)?;
        Ok(CxxExpr::Lambda {
            capture_default,
            captures,
            exec_space,
            is_constexpr,
            is_mutable,
            params,
            ret_ty,
            body,
        })
    }
}

impl<'a> TokCursor<'a> {
    #[allow(non_snake_case)]
    fn Pos_or_rewind(&mut self, saved: Self) {
        *self = saved;
    }
}

fn strip_ptr_ref_for_multi(ty: &CxxTypeExpr) -> CxxTypeExpr {
    match ty {
        CxxTypeExpr::Ptr(inner)
        | CxxTypeExpr::LValueRef(inner)
        | CxxTypeExpr::RValueRef(inner) => strip_ptr_ref_for_multi(inner),
        other => other.clone(),
    }
}

fn join_ns_name(ns: &[String], name: &str) -> String {
    if ns.is_empty() {
        name.to_string()
    } else {
        format!("{}::{name}", ns.join("::"))
    }
}

/// Decode a string-literal token with the decoder shared with the C frontend: the lexer merges
/// adjacent literals (`"ab" "cd"`) into one token, and `HirModule::rodata_strings` carries the
/// execution-charset bytes as a Latin-1 `String` (see `expr_ansv::string_literal_bytes`).
fn decode_str_lit(raw: &str) -> String {
    decode_string_literal(raw)
}

fn decode_char_lit(raw: &str) -> i8 {
    let inner = raw
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
        .unwrap_or(raw);
    let bytes = inner.as_bytes();
    if bytes.is_empty() {
        0
    } else if bytes[0] == b'\\' && bytes.len() > 1 {
        (match bytes[1] {
            b'n' => b'\n',
            b'r' => b'\r',
            b't' => b'\t',
            b'0' => 0,
            b'\\' => b'\\',
            b'\'' => b'\'',
            b'"' => b'"',
            other => other,
        }) as i8
    } else {
        bytes[0] as i8
    }
}

// ============================================================================
// Section 4: Semantic Type System, Partial Specialization Unifier & ABI Bridge
// ============================================================================

/// Maximum nesting of template instantiations (class templates, function templates and
/// `constexpr` function bodies registered on demand). Exceeding it is a compile error instead of
/// unbounded recursion on the compiler's own call stack.
const MAX_TEMPLATE_INSTANTIATION_DEPTH: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ClassId(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FuncInstanceId(u32);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ConcreteTemplateArg {
    Type(CxxType),
    Int { ty: BuiltinType, val: i128 },
}

impl ConcreteTemplateArg {
    fn to_mangle_arg(&self, classes: &[ConcreteClass]) -> MangleTemplateArg {
        match self {
            Self::Type(t) => MangleTemplateArg::Type(t.to_mangle_type(classes)),
            Self::Int { ty, val } => MangleTemplateArg::Integral {
                ty: *ty,
                value: *val,
            },
        }
    }

    fn display_key(&self, classes: &[ConcreteClass]) -> String {
        match self {
            Self::Type(t) => t.display_key(classes),
            Self::Int { val, .. } => format!("{val}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CxxType {
    Builtin(BuiltinType),
    Class(ClassId),
    Const(Box<CxxType>),
    Ptr(Box<CxxType>),
    LValueRef(Box<CxxType>),
    RValueRef(Box<CxxType>),
}

impl CxxType {
    fn void() -> Self {
        Self::Builtin(BuiltinType::Void)
    }

    fn bool_ty() -> Self {
        Self::Builtin(BuiltinType::Bool)
    }

    fn i32_ty() -> Self {
        Self::Builtin(BuiltinType::Int)
    }

    fn unqualified(&self) -> &CxxType {
        let mut cur = self;
        while let CxxType::Const(inner) = cur {
            cur = inner;
        }
        cur
    }

    fn non_ref(&self) -> &CxxType {
        match self {
            CxxType::LValueRef(inner) | CxxType::RValueRef(inner) => inner,
            other => other,
        }
    }

    fn decay(&self) -> CxxType {
        self.non_ref().unqualified().clone()
    }

    fn is_ref(&self) -> bool {
        matches!(self, CxxType::LValueRef(_) | CxxType::RValueRef(_))
    }

    fn is_lvalue_nonconst_ref(&self) -> bool {
        matches!(self, CxxType::LValueRef(inner) if !matches!(inner.as_ref(), CxxType::Const(_)))
    }

    fn is_const_qualified(&self) -> bool {
        matches!(self, CxxType::Const(_))
    }

    fn is_void(&self) -> bool {
        matches!(self.unqualified(), CxxType::Builtin(BuiltinType::Void))
    }

    fn is_bool(&self) -> bool {
        matches!(self.non_ref().unqualified(), CxxType::Builtin(BuiltinType::Bool))
    }

    fn is_float(&self) -> bool {
        matches!(
            self.non_ref().unqualified(),
            CxxType::Builtin(BuiltinType::Float | BuiltinType::Double | BuiltinType::LongDouble)
        )
    }

    fn is_unsigned_32(&self) -> bool {
        matches!(
            self.non_ref().unqualified(),
            CxxType::Builtin(BuiltinType::UInt)
        )
    }

    fn is_unsigned_small(&self) -> Option<u32> {
        match self.non_ref().unqualified() {
            CxxType::Builtin(BuiltinType::Bool) => Some(1),
            CxxType::Builtin(BuiltinType::UChar) => Some(8),
            CxxType::Builtin(BuiltinType::UShort) => Some(16),
            _ => None,
        }
    }

    fn const_int_kind(&self) -> Option<ConstIntKind> {
        match self.non_ref().unqualified() {
            CxxType::Builtin(b) => match b {
                BuiltinType::Bool => Some(ConstIntKind::Bool),
                BuiltinType::Char | BuiltinType::SChar => Some(ConstIntKind::I8),
                BuiltinType::UChar => Some(ConstIntKind::U8),
                BuiltinType::Short => Some(ConstIntKind::I16),
                BuiltinType::UShort => Some(ConstIntKind::U16),
                BuiltinType::Int => Some(ConstIntKind::I32),
                BuiltinType::UInt => Some(ConstIntKind::U32),
                BuiltinType::Long | BuiltinType::LongLong => Some(ConstIntKind::I64),
                BuiltinType::ULong | BuiltinType::ULongLong => Some(ConstIntKind::U64),
                _ => None,
            },
            _ => None,
        }
    }

    fn to_hir_type(&self, types: &mut HirTypeTable, classes: &[ConcreteClass]) -> TypeId {
        match self {
            CxxType::Const(inner) => inner.to_hir_type(types, classes),
            CxxType::Ptr(inner) | CxxType::LValueRef(inner) | CxxType::RValueRef(inner) => {
                let inner_hir = if inner.is_void() {
                    HirTypeTable::I8
                } else {
                    inner.to_hir_type(types, classes)
                };
                types.intern_ptr(inner_hir)
            }
            CxxType::Class(cid) => classes[cid.0 as usize].hir_ty,
            CxxType::Builtin(b) => match b {
                BuiltinType::Void => HirTypeTable::VOID,
                BuiltinType::Bool
                | BuiltinType::Char
                | BuiltinType::SChar
                | BuiltinType::UChar => HirTypeTable::I8,
                BuiltinType::Short
                | BuiltinType::UShort
                | BuiltinType::Int
                | BuiltinType::UInt
                | BuiltinType::WChar
                | BuiltinType::Char16
                | BuiltinType::Char32 => HirTypeTable::I32,
                BuiltinType::Long | BuiltinType::LongLong | BuiltinType::Int128 => {
                    HirTypeTable::I64
                }
                BuiltinType::ULong | BuiltinType::ULongLong | BuiltinType::UInt128 => {
                    HirTypeTable::U64
                }
                BuiltinType::Float | BuiltinType::Double | BuiltinType::LongDouble => {
                    HirTypeTable::F32
                }
                BuiltinType::Nullptr => types.intern_ptr(HirTypeTable::I8),
                BuiltinType::Auto => HirTypeTable::I32,
            },
        }
    }

    fn to_mangle_type(&self, classes: &[ConcreteClass]) -> MangleType {
        match self {
            CxxType::Builtin(b) => MangleType::Builtin(*b),
            CxxType::Const(inner) => MangleType::Const(Box::new(inner.to_mangle_type(classes))),
            CxxType::Ptr(inner) => MangleType::Ptr(Box::new(inner.to_mangle_type(classes))),
            CxxType::LValueRef(inner) => {
                MangleType::LValueRef(Box::new(inner.to_mangle_type(classes)))
            }
            CxxType::RValueRef(inner) => {
                MangleType::RValueRef(Box::new(inner.to_mangle_type(classes)))
            }
            CxxType::Class(cid) => MangleType::Named(classes[cid.0 as usize].mangle_segments(classes)),
        }
    }

    fn display_key(&self, classes: &[ConcreteClass]) -> String {
        match self {
            CxxType::Builtin(b) => b.mangle_code().to_string(),
            CxxType::Class(cid) => classes[cid.0 as usize].canonical_key.clone(),
            CxxType::Const(inner) => format!("const {}", inner.display_key(classes)),
            CxxType::Ptr(inner) => format!("{}*", inner.display_key(classes)),
            CxxType::LValueRef(inner) => format!("{}&", inner.display_key(classes)),
            CxxType::RValueRef(inner) => format!("{}&&", inner.display_key(classes)),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct TemplateSubstEnv {
    types: HashMap<String, CxxType>,
    nttps: HashMap<String, (BuiltinType, i128)>,
    type_packs: HashMap<String, Vec<CxxType>>,
    nttp_packs: HashMap<String, Vec<(BuiltinType, i128)>>,
    pack_vars: HashMap<String, Vec<String>>,
}

impl TemplateSubstEnv {
    fn to_constexpr_locals(&self) -> HashMap<String, ConstVal> {
        let mut map = HashMap::new();
        for (k, &(bty, val)) in &self.nttps {
            let ck = CxxType::Builtin(bty)
                .const_int_kind()
                .unwrap_or(ConstIntKind::I64);
            map.insert(k.clone(), ConstVal::typed_int(val, ck));
        }
        map
    }
}

#[derive(Clone, Debug)]
struct ConcreteClass {
    ns_path: Vec<String>,
    name: String,
    targs: Option<Vec<ConcreteTemplateArg>>,
    canonical_key: String,
    hir_ty: TypeId,
    struct_id: StructId,
    fields: Vec<(String, CxxType, Option<CxxExpr>)>,
    static_consts: HashMap<String, (CxxType, ConstVal)>,
    type_aliases: HashMap<String, CxxType>,
    dtor_inst: Option<FuncInstanceId>,
    dtor_mangled_d1: Option<String>,
    dtor_mangled_d2: Option<String>,
    method_ast_ids: Vec<usize>,
    subst_env: TemplateSubstEnv,
    /// Members and methods are fully registered (special-member facts may be cached).
    is_complete: bool,
    /// Cached copy / move constructor facts (see `CxxCompiler::class_copy_info`).
    copy_info: Option<ClassCopyInfo>,
}

/// Which user-provided copy / move constructors a class has (`func_asts` indices), and whether
/// copying it runs user code at all (its own constructor or a by-value member's).
#[derive(Clone, Copy, Debug, Default)]
struct ClassCopyInfo {
    copy_ctor: Option<usize>,
    move_ctor: Option<usize>,
    nontrivial: bool,
}

impl ConcreteClass {
    fn mangle_segments(&self, classes: &[ConcreteClass]) -> Vec<NameSegment> {
        let mut segs: Vec<NameSegment> = self
            .ns_path
            .iter()
            .map(|s| NameSegment::ident(s.clone()))
            .collect();
        if let Some(targs) = &self.targs {
            let margs = targs.iter().map(|a| a.to_mangle_arg(classes)).collect();
            segs.push(NameSegment::ident_with_targs(self.name.clone(), margs));
        } else {
            segs.push(NameSegment::ident(self.name.clone()));
        }
        segs
    }

    /// A destructor exists: user-provided, or implicit because a member has one.
    fn has_nontrivial_dtor(&self) -> bool {
        self.dtor_mangled_d1.is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParamAbi {
    Scalar(TypeId),
    KernelByValStruct(TypeId),
    PackedStruct1 { struct_ty: TypeId, size: u32, align: u32 },
    PackedStruct2 { struct_ty: TypeId, size: u32, align: u32 },
    IndirectStruct { struct_ty: TypeId },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RetAbi {
    Void,
    Scalar(TypeId),
    PackedStruct1 { struct_ty: TypeId, size: u32, align: u32 },
    SretPtr { struct_ty: TypeId },
}

#[derive(Clone, Debug)]
struct FuncInstance {
    ast_idx: usize,
    enclosing_class: Option<ClassId>,
    mangled_name: String,
    secondary_alias_name: Option<String>, // `C2` for constructors, `D2` for destructors!
    exec_space: ExecSpace,
    has_explicit_exec_space: bool,
    linkage: SymLinkage,
    has_this: bool,
    is_const_method: bool,
    ret_cxx_ty: CxxType,
    param_cxx_tys: Vec<CxxType>, // user-level params (excluding `this` and `__sret`)
    expanded_param_names: Vec<String>,
    ret_abi: RetAbi,
    this_hir_ty: Option<TypeId>,
    param_abis: Vec<ParamAbi>,
    subst_env: TemplateSubstEnv,
    has_body: bool,
    /// Length of the chain of instantiations that first requested this instance while lowering
    /// function bodies (`0` for everything queued up front).
    inst_depth: u32,
}

struct CxxCompiler<B: ComputeBackend> {
    backend: B,
    types: HirTypeTable,
    const_env: ConstEnv,
    rodata_strings: Vec<String>,

    // Parsed AST repositories
    class_asts: Vec<CxxClassAst>,
    class_groups: HashMap<String, Vec<usize>>, // fq_name -> indices in `class_asts`
    func_asts: Vec<CxxFuncAst>,
    func_by_short_name: HashMap<String, Vec<usize>>,
    type_aliases: HashMap<String, (Vec<String>, CxxTypeExpr)>,
    resolved_aliases: HashMap<String, CxxType>,
    using_namespaces: HashMap<String, Vec<Vec<String>>>,

    // Concrete monomorphized entities
    classes: Vec<ConcreteClass>,
    class_cache: HashMap<(String, Option<Vec<ConcreteTemplateArg>>), ClassId>,
    func_instances: Vec<FuncInstance>,
    func_inst_by_key: HashMap<String, FuncInstanceId>,
    pending_func_queue: Vec<FuncInstanceId>,
    lowered_funcs: Vec<HirFunc>,
    extern_funcs: Vec<HirExternFunc>,
    seen_externs: HashSet<String>,

    // Monomorphization & lambda counters
    total_template_calls: usize,
    unique_template_insts: Vec<String>,
    lambda_counter: u32,

    /// Instantiations currently in progress on the compiler's call stack.
    inst_nest_depth: u32,
    /// `inst_depth` of the function instance whose body the worklist is lowering right now.
    lowering_inst_depth: Option<u32>,
}

impl<B: ComputeBackend + Clone> CxxCompiler<B> {
    fn new(backend: B) -> Self {
        Self {
            backend,
            types: HirTypeTable::new(),
            const_env: ConstEnv::new(),
            rodata_strings: Vec::new(),
            class_asts: Vec::new(),
            class_groups: HashMap::new(),
            func_asts: Vec::new(),
            func_by_short_name: HashMap::new(),
            type_aliases: HashMap::new(),
            resolved_aliases: HashMap::new(),
            using_namespaces: HashMap::new(),
            classes: Vec::new(),
            class_cache: HashMap::new(),
            func_instances: Vec::new(),
            func_inst_by_key: HashMap::new(),
            pending_func_queue: Vec::new(),
            lowered_funcs: Vec::new(),
            extern_funcs: Vec::new(),
            seen_externs: HashSet::new(),
            total_template_calls: 0,
            unique_template_insts: Vec::new(),
            lambda_counter: 0,
            inst_nest_depth: 0,
            lowering_inst_depth: None,
        }
    }

    /// Enter one level of template instantiation, failing cleanly at the depth limit.
    fn enter_instantiation(&mut self, what: &str) -> Result<(), String> {
        if self.inst_nest_depth >= MAX_TEMPLATE_INSTANTIATION_DEPTH {
            return Err(format!(
                "template instantiation depth exceeds maximum of {MAX_TEMPLATE_INSTANTIATION_DEPTH} while instantiating `{what}`"
            ));
        }
        self.inst_nest_depth += 1;
        Ok(())
    }

    /// Candidate namespace prefixes to search from `ns` outwards (`a::b` -> `a::b`, `a`, `""` + `using namespace`).
    fn search_namespaces(&self, ns: &[String]) -> Vec<Vec<String>> {
        let mut prefixes = Vec::new();
        for len in (0..=ns.len()).rev() {
            let p = ns[..len].to_vec();
            let key = p.join("::");
            prefixes.push(p);
            if let Some(imported) = self.using_namespaces.get(&key) {
                for imp in imported {
                    if !prefixes.contains(imp) {
                        prefixes.push(imp.clone());
                    }
                }
            }
        }
        prefixes
    }

    fn resolve_class_group_fq(&self, ns: &[String], qname: &CxxQualName, class_part_len: usize) -> Option<String> {
        let rel_parts: Vec<&str> = qname.segments[..class_part_len]
            .iter()
            .map(|(s, _)| s.as_str())
            .collect();
        let rel = rel_parts.join("::");
        if qname.global_root {
            return self.class_groups.contains_key(&rel).then_some(rel);
        }
        for pfx in self.search_namespaces(ns) {
            let cand = join_ns_name(&pfx, &rel);
            if self.class_groups.contains_key(&cand) {
                return Some(cand);
            }
        }
        None
    }

    fn resolve_alias_fq(&mut self, ns: &[String], single_or_rel: &str, global_root: bool) -> Result<Option<CxxType>, String> {
        let candidates = if global_root {
            vec![single_or_rel.to_string()]
        } else {
            self.search_namespaces(ns)
                .into_iter()
                .map(|p| join_ns_name(&p, single_or_rel))
                .collect()
        };
        for cand in candidates {
            if let Some(ty) = self.resolved_aliases.get(&cand) {
                return Ok(Some(ty.clone()));
            }
            if let Some((alias_ns, target_expr)) = self.type_aliases.get(&cand).cloned() {
                let empty_env = TemplateSubstEnv::default();
                let resolved = self.resolve_type_expr(&target_expr, &alias_ns, None, &empty_env)?;
                self.resolved_aliases.insert(cand, resolved.clone());
                return Ok(Some(resolved));
            }
        }
        Ok(None)
    }

    /// Resolve a `CxxTypeExpr` into a concrete `CxxType`, instantiating class templates on demand!
    fn resolve_type_expr(
        &mut self,
        texpr: &CxxTypeExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<CxxType, String> {
        match texpr {
            CxxTypeExpr::Builtin(b) => Ok(CxxType::Builtin(*b)),
            CxxTypeExpr::Auto => Err("`auto` requires initializer or return deduction".to_string()),
            CxxTypeExpr::Const(inner) => {
                let t = self.resolve_type_expr(inner, ns, cur_class, env)?;
                if t.is_ref() || t.is_const_qualified() {
                    Ok(t)
                } else {
                    Ok(CxxType::Const(Box::new(t)))
                }
            }
            CxxTypeExpr::Ptr(inner) => {
                let t = self.resolve_type_expr(inner, ns, cur_class, env)?;
                Ok(CxxType::Ptr(Box::new(t)))
            }
            CxxTypeExpr::LValueRef(inner) => {
                let t = self.resolve_type_expr(inner, ns, cur_class, env)?;
                match t {
                    CxxType::LValueRef(_) => Ok(t),
                    CxxType::RValueRef(x) => Ok(CxxType::LValueRef(x)),
                    other => Ok(CxxType::LValueRef(Box::new(other))),
                }
            }
            CxxTypeExpr::RValueRef(inner) => {
                let t = self.resolve_type_expr(inner, ns, cur_class, env)?;
                match t {
                    CxxType::LValueRef(_) | CxxType::RValueRef(_) => Ok(t),
                    other => Ok(CxxType::RValueRef(Box::new(other))),
                }
            }
            CxxTypeExpr::PackExpand(inner) => self.resolve_type_expr(inner, ns, cur_class, env),
            CxxTypeExpr::Named(qn) => {
                if let Some(single) = qn.as_single_ident() {
                    if single == "nullptr_t" {
                        return Ok(CxxType::Builtin(BuiltinType::Nullptr));
                    }
                    // 1. Template type parameter binding
                    if let Some(bound) = env.types.get(single) {
                        return Ok(bound.clone());
                    }
                    // 2. Enclosing class self-name or member `using` alias
                    if let Some(cid) = cur_class {
                        if self.classes[cid.0 as usize].name == single {
                            return Ok(CxxType::Class(cid));
                        }
                        if let Some(alias_ty) =
                            self.classes[cid.0 as usize].type_aliases.get(single)
                        {
                            return Ok(alias_ty.clone());
                        }
                    }
                    // 3. Namespace/global `using` alias
                    if let Some(aty) = self.resolve_alias_fq(ns, single, false)? {
                        return Ok(aty);
                    }
                }

                // Check `Class<...>::MemberTypeAlias` (`qn.segments.len() >= 2` where prefix is a class)!
                if qn.segments.len() >= 2 {
                    let prefix_len = qn.segments.len() - 1;
                    if let Some(fq_cls) = self.resolve_class_group_fq(ns, qn, prefix_len) {
                        let raw_targs = qn.segments[prefix_len - 1].1.as_deref();
                        let cid = self.instantiate_or_get_class(&fq_cls, raw_targs, ns, cur_class, env)?;
                        let member_name = &qn.segments.last().unwrap().0;
                        if let Some(mty) =
                            self.classes[cid.0 as usize].type_aliases.get(member_name)
                        {
                            return Ok(mty.clone());
                        }
                    }
                }

                // Qualified `using` alias (`ns::Alias`)
                if qn.segments.iter().all(|(_, ta)| ta.is_none()) {
                    let rel = qn
                        .segments
                        .iter()
                        .map(|(s, _)| s.as_str())
                        .collect::<Vec<_>>()
                        .join("::");
                    if let Some(aty) = self.resolve_alias_fq(ns, &rel, qn.global_root)? {
                        return Ok(aty);
                    }
                }

                // Concrete struct/class or class template specialization!
                if let Some(fq_cls) = self.resolve_class_group_fq(ns, qn, qn.segments.len()) {
                    let raw_targs = qn.segments.last().unwrap().1.as_deref();
                    let cid =
                        self.instantiate_or_get_class(&fq_cls, raw_targs, ns, cur_class, env)?;
                    return Ok(CxxType::Class(cid));
                }

                let fmt_qn = qn
                    .segments
                    .iter()
                    .map(|(s, _)| s.as_str())
                    .collect::<Vec<_>>()
                    .join("::");
                Err(format!("unknown C++ type `{fmt_qn}`"))
            }
        }
    }

    /// Resolve a `CxxTemplateArgExpr` given an expected `CxxTemplateParam` (or freely for variadic/specialization args).
    fn resolve_concrete_template_args(
        &mut self,
        raw_args: &[CxxTemplateArgExpr],
        expected_params: Option<&[CxxTemplateParam]>,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<Vec<ConcreteTemplateArg>, String> {
        let mut expanded_raw: Vec<CxxTemplateArgExpr> = Vec::new();
        for rarg in raw_args {
            if let CxxTemplateArgExpr::PackExpand(inner) = rarg {
                self.expand_template_arg_pack(inner, env, &mut expanded_raw)?;
            } else {
                expanded_raw.push(rarg.clone());
            }
        }

        let mut out = Vec::new();
        for (idx, rarg) in expanded_raw.iter().enumerate() {
            let param_hint = expected_params.and_then(|ps| {
                if idx < ps.len() {
                    Some(&ps[idx])
                } else {
                    ps.last().filter(|p| p.is_pack())
                }
            });

            match (rarg, param_hint) {
                (_, Some(CxxTemplateParam::NonType { ty: p_ty_expr, .. })) => {
                    let p_ty = self.resolve_type_expr(p_ty_expr, ns, cur_class, env).unwrap_or(CxxType::i32_ty());
                    let bty = match p_ty.unqualified() {
                        CxxType::Builtin(b) if *b != BuiltinType::Auto => *b,
                        _ => BuiltinType::Int,
                    };
                    let val = self.eval_template_arg_as_int(rarg, ns, cur_class, env)?;
                    let ck = CxxType::Builtin(bty)
                        .const_int_kind()
                        .unwrap_or(ConstIntKind::I64);
                    out.push(ConcreteTemplateArg::Int {
                        ty: bty,
                        val: ck.normalize(val),
                    });
                }
                (CxxTemplateArgExpr::Type(te), Some(CxxTemplateParam::Type { .. })) => {
                    let ty = self.resolve_type_expr(te, ns, cur_class, env)?;
                    out.push(ConcreteTemplateArg::Type(ty));
                }
                (CxxTemplateArgExpr::Type(te), None) => {
                    // Could be either a type OR a single identifier referring to an NTTP/constexpr constant!
                    if let CxxTypeExpr::Named(qn) = te {
                        if let Some(single) = qn.as_single_ident() {
                            if let Some(&(bty, val)) = env.nttps.get(single) {
                                out.push(ConcreteTemplateArg::Int { ty: bty, val });
                                continue;
                            }
                        }
                    }
                    if let Ok(ty) = self.resolve_type_expr(te, ns, cur_class, env) {
                        out.push(ConcreteTemplateArg::Type(ty));
                    } else {
                        let (bty, val) =
                            self.eval_template_arg_as_typed_int(rarg, ns, cur_class, env)?;
                        out.push(ConcreteTemplateArg::Int { ty: bty, val });
                    }
                }
                (CxxTemplateArgExpr::Expr(_), _) => {
                    let (bty, val) =
                        self.eval_template_arg_as_typed_int(rarg, ns, cur_class, env)?;
                    out.push(ConcreteTemplateArg::Int { ty: bty, val });
                }
                _ => {
                    return Err("mismatched template argument kind".to_string());
                }
            }
        }
        Ok(out)
    }

    fn expand_template_arg_pack(
        &self,
        pattern: &CxxTemplateArgExpr,
        env: &TemplateSubstEnv,
        out: &mut Vec<CxxTemplateArgExpr>,
    ) -> Result<(), String> {
        match pattern {
            CxxTemplateArgExpr::Type(CxxTypeExpr::Named(qn)) => {
                if let Some(name) = qn.as_single_ident() {
                    if let Some(tpack) = env.type_packs.get(name) {
                        for t in tpack {
                            out.push(CxxTemplateArgExpr::Type(self.cxx_type_to_expr(t)));
                        }
                        return Ok(());
                    }
                    if let Some(npack) = env.nttp_packs.get(name) {
                        for &(bty, val) in npack {
                            out.push(CxxTemplateArgExpr::Expr(CxxExpr::IntLit {
                                val,
                                builtin: bty,
                            }));
                        }
                        return Ok(());
                    }
                }
            }
            CxxTemplateArgExpr::Expr(CxxExpr::Name(qn)) => {
                if let Some(name) = qn.as_single_ident() {
                    if let Some(npack) = env.nttp_packs.get(name) {
                        for &(bty, val) in npack {
                            out.push(CxxTemplateArgExpr::Expr(CxxExpr::IntLit {
                                val,
                                builtin: bty,
                            }));
                        }
                        return Ok(());
                    }
                }
            }
            _ => {}
        }
        Err("could not expand template argument pack".to_string())
    }

    fn cxx_type_to_expr(&self, ty: &CxxType) -> CxxTypeExpr {
        match ty {
            CxxType::Builtin(b) => CxxTypeExpr::Builtin(*b),
            CxxType::Const(i) => CxxTypeExpr::Const(Box::new(self.cxx_type_to_expr(i))),
            CxxType::Ptr(i) => CxxTypeExpr::Ptr(Box::new(self.cxx_type_to_expr(i))),
            CxxType::LValueRef(i) => CxxTypeExpr::LValueRef(Box::new(self.cxx_type_to_expr(i))),
            CxxType::RValueRef(i) => CxxTypeExpr::RValueRef(Box::new(self.cxx_type_to_expr(i))),
            CxxType::Class(cid) => {
                let cls = &self.classes[cid.0 as usize];
                let mut segs: Vec<(String, Option<Vec<CxxTemplateArgExpr>>)> = cls
                    .ns_path
                    .iter()
                    .map(|s| (s.clone(), None))
                    .collect();
                let targs = cls.targs.as_ref().map(|ta| {
                    ta.iter()
                        .map(|a| match a {
                            ConcreteTemplateArg::Type(t) => {
                                CxxTemplateArgExpr::Type(self.cxx_type_to_expr(t))
                            }
                            ConcreteTemplateArg::Int { ty: b, val: v } => {
                                CxxTemplateArgExpr::Expr(CxxExpr::IntLit {
                                    val: *v,
                                    builtin: *b,
                                })
                            }
                        })
                        .collect()
                });
                segs.push((cls.name.clone(), targs));
                CxxTypeExpr::Named(CxxQualName {
                    global_root: true,
                    segments: segs,
                })
            }
        }
    }

    fn eval_template_arg_as_int(
        &mut self,
        rarg: &CxxTemplateArgExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<i128, String> {
        Ok(self
            .eval_template_arg_as_typed_int(rarg, ns, cur_class, env)?
            .1)
    }

    fn eval_template_arg_as_typed_int(
        &mut self,
        rarg: &CxxTemplateArgExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<(BuiltinType, i128), String> {
        let expr = match rarg {
            CxxTemplateArgExpr::Expr(e) => e.clone(),
            CxxTemplateArgExpr::Type(CxxTypeExpr::Named(qn)) => CxxExpr::Name(qn.clone()),
            other => {
                return Err(format!(
                    "expected integral non-type template argument, got `{other:?}`"
                ))
            }
        };
        let locals = env.to_constexpr_locals();
        let val = self.eval_cxx_constexpr(&expr, ns, cur_class, env, &locals)?;
        let bty = match val.int_kind() {
            Some(ConstIntKind::Bool) => BuiltinType::Bool,
            Some(ConstIntKind::I8) => BuiltinType::SChar,
            Some(ConstIntKind::U8) => BuiltinType::UChar,
            Some(ConstIntKind::I16) => BuiltinType::Short,
            Some(ConstIntKind::U16) => BuiltinType::UShort,
            Some(ConstIntKind::U32) => BuiltinType::UInt,
            Some(ConstIntKind::I64) => BuiltinType::Long,
            Some(ConstIntKind::U64) => BuiltinType::ULong,
            _ => BuiltinType::Int,
        };
        Ok((bty, val.as_i128()?))
    }

    /// Instantiate or retrieve a concrete class or class template specialization (selecting
    /// explicit full specialization -> most-specific partial specialization -> primary template!).
    fn instantiate_or_get_class(
        &mut self,
        fq_name: &str,
        raw_targs: Option<&[CxxTemplateArgExpr]>,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<ClassId, String> {
        self.enter_instantiation(fq_name)?;
        let res =
            self.instantiate_or_get_class_inner(fq_name, raw_targs, caller_ns, caller_class, caller_env);
        self.inst_nest_depth -= 1;
        res
    }

    fn instantiate_or_get_class_inner(
        &mut self,
        fq_name: &str,
        raw_targs: Option<&[CxxTemplateArgExpr]>,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<ClassId, String> {
        let group_indices = self
            .class_groups
            .get(fq_name)
            .cloned()
            .ok_or_else(|| format!("unknown struct/class `{fq_name}`"))?;

        // Find primary template (if any) to determine primary parameter kinds & defaults!
        let primary_idx = group_indices
            .iter()
            .copied()
            .find(|&idx| self.class_asts[idx].spec_pattern.is_none() && self.class_asts[idx].has_body)
            .or_else(|| {
                group_indices
                    .iter()
                    .copied()
                    .find(|&idx| self.class_asts[idx].spec_pattern.is_none())
            });

        let concrete_targs: Option<Vec<ConcreteTemplateArg>> = if let Some(raw) = raw_targs {
            let primary_params = primary_idx
                .map(|pidx| self.class_asts[pidx].tparams.clone());
            let mut args = self.resolve_concrete_template_args(
                raw,
                primary_params.as_deref(),
                caller_ns,
                caller_class,
                caller_env,
            )?;
            // Fill default template arguments from primary template if omitted!
            if let Some(pidx) = primary_idx {
                let p_ast = self.class_asts[pidx].clone();
                if args.len() < p_ast.tparams.len() {
                    let mut tmp_env = TemplateSubstEnv::default();
                    for (tp, arg) in p_ast.tparams.iter().zip(args.iter()) {
                        Self::bind_single_tparam(&mut tmp_env, tp, arg);
                    }
                    for tp in &p_ast.tparams[args.len()..] {
                        match tp {
                            CxxTemplateParam::Type {
                                default: Some(def_ty),
                                ..
                            } => {
                                let t = self.resolve_type_expr(
                                    def_ty,
                                    &p_ast.ns_path,
                                    None,
                                    &tmp_env,
                                )?;
                                let ca = ConcreteTemplateArg::Type(t);
                                Self::bind_single_tparam(&mut tmp_env, tp, &ca);
                                args.push(ca);
                            }
                            CxxTemplateParam::NonType {
                                ty: p_ty_e,
                                default: Some(def_e),
                                ..
                            } => {
                                let p_ty = self
                                    .resolve_type_expr(p_ty_e, &p_ast.ns_path, None, &tmp_env)
                                    .unwrap_or(CxxType::i32_ty());
                                let bty = match p_ty.unqualified() {
                                    CxxType::Builtin(b) => *b,
                                    _ => BuiltinType::Int,
                                };
                                let locals = tmp_env.to_constexpr_locals();
                                let v = self
                                    .eval_cxx_constexpr(
                                        def_e,
                                        &p_ast.ns_path,
                                        None,
                                        &tmp_env,
                                        &locals,
                                    )?
                                    .as_i128()?;
                                let ca = ConcreteTemplateArg::Int { ty: bty, val: v };
                                Self::bind_single_tparam(&mut tmp_env, tp, &ca);
                                args.push(ca);
                            }
                            CxxTemplateParam::Type { is_pack: true, .. }
                            | CxxTemplateParam::NonType { is_pack: true, .. } => break,
                            _ => {
                                return Err(format!(
                                    "missing template argument for parameter `{}` of `{fq_name}`",
                                    tp.name()
                                ));
                            }
                        }
                    }
                }
            }
            Some(args)
        } else {
            None
        };

        let cache_key = (fq_name.to_string(), concrete_targs.clone());
        if let Some(&cid) = self.class_cache.get(&cache_key) {
            return Ok(cid);
        }

        let canonical_key = if let Some(ref c_args) = concrete_targs {
            let arg_strs: Vec<String> =
                c_args.iter().map(|a| a.display_key(&self.classes)).collect();
            format!("{fq_name}<{}>", arg_strs.join(", "))
        } else {
            fq_name.to_string()
        };

        // Select the class AST definition to instantiate:
        // 1. Explicit full specialization (`spec_pattern.is_some() && tparams.is_empty()`)
        // 2. The unique most-specialized matching partial specialization (`[temp.class.order]`)
        // 3. Primary definition (`spec_pattern.is_none() && has_body`)
        let mut chosen: Option<(usize, TemplateSubstEnv)> = None;

        if let Some(ref c_args) = concrete_targs {
            let mut partial_matches: Vec<(usize, TemplateSubstEnv)> = Vec::new();
            for &g_idx in &group_indices {
                let cand_ast = self.class_asts[g_idx].clone();
                if !cand_ast.has_body {
                    continue;
                }
                if let Some(ref pat) = cand_ast.spec_pattern {
                    if cand_ast.tparams.is_empty() {
                        // Explicit full specialization
                        let empty_env = TemplateSubstEnv::default();
                        if let Ok(spec_args) = self.resolve_concrete_template_args(
                            pat,
                            None,
                            &cand_ast.ns_path,
                            None,
                            &empty_env,
                        ) {
                            if &spec_args == c_args {
                                chosen = Some((g_idx, empty_env));
                                break;
                            }
                        }
                    } else if let Some(unified_env) = self.unify_partial_specialization(
                        &cand_ast.ns_path,
                        &cand_ast.tparams,
                        pat,
                        c_args,
                    ) {
                        partial_matches.push((g_idx, unified_env));
                    }
                }
            }
            if chosen.is_none() && !partial_matches.is_empty() {
                let winner = self.select_most_specialized_partial(&partial_matches);
                match winner {
                    Some(w) => chosen = Some(partial_matches.swap_remove(w)),
                    None => {
                        let cands: Vec<String> = partial_matches
                            .iter()
                            .map(|(idx, _)| self.describe_partial_spec(*idx))
                            .collect();
                        return Err(format!(
                            "ambiguous partial specializations for `{canonical_key}`: none of {} is more specialized than all the others",
                            cands.join(" / ")
                        ));
                    }
                }
            }
        }

        if chosen.is_none() {
            let pidx = primary_idx.ok_or_else(|| {
                format!("no matching primary definition or specialization for `{fq_name}`")
            })?;
            let p_ast = self.class_asts[pidx].clone();
            let mut env = TemplateSubstEnv::default();
            if let Some(ref c_args) = concrete_targs {
                self.bind_template_params_with_packs(&p_ast.tparams, c_args, &mut env)?;
            }
            chosen = Some((pidx, env));
        }

        let (chosen_idx, subst_env) = chosen.unwrap();
        let cls_ast = self.class_asts[chosen_idx].clone();

        // Reserve `ClassId` early (with placeholder `hir_ty`) so self-referential pointers (`Node* next;`) work!
        let cid = ClassId(self.classes.len() as u32);
        self.classes.push(ConcreteClass {
            ns_path: cls_ast.ns_path.clone(),
            name: cls_ast.name.clone(),
            targs: concrete_targs.clone(),
            canonical_key: canonical_key.clone(),
            hir_ty: HirTypeTable::VOID,
            struct_id: StructId(0),
            fields: Vec::new(),
            static_consts: HashMap::new(),
            type_aliases: HashMap::new(),
            dtor_inst: None,
            dtor_mangled_d1: None,
            dtor_mangled_d2: None,
            is_complete: false,
            copy_info: None,
            method_ast_ids: Vec::new(),
            subst_env: subst_env.clone(),
        });
        self.class_cache.insert(cache_key, cid);

        // 1. Resolve member `using` type aliases first (fields & methods may reference them!).
        for (alias_name, alias_expr) in &cls_ast.type_aliases {
            let resolved =
                self.resolve_type_expr(alias_expr, &cls_ast.ns_path, Some(cid), &subst_env)?;
            self.classes[cid.0 as usize]
                .type_aliases
                .insert(alias_name.clone(), resolved);
        }

        // 2. Resolve non-static data fields & compute Pass 4 `AffineAlign` struct layout!
        //    Remember: in ISO C++ & Itanium ABI, an empty struct (`0` non-static fields) has `sizeof == 1`!
        let mut resolved_fields = Vec::with_capacity(cls_ast.fields.len());
        let mut hir_fields = Vec::with_capacity(cls_ast.fields.len().max(1));
        for f in &cls_ast.fields {
            let fty = self.resolve_type_expr(&f.ty, &cls_ast.ns_path, Some(cid), &subst_env)?;
            let hir_fty = fty.to_hir_type(&mut self.types, &self.classes);
            resolved_fields.push((f.name.clone(), fty, f.default_init.clone()));
            hir_fields.push((f.name.clone(), hir_fty));
        }
        if hir_fields.is_empty() {
            hir_fields.push(("__empty_pad".to_string(), HirTypeTable::I8));
        }
        let hir_struct_name = format!("cxx_{}_{}", cid.0, cls_ast.name);
        let hir_ty = self
            .types
            .register_struct(hir_struct_name, hir_fields, &self.backend);
        let HirType::Struct(sid) = *self.types.get(hir_ty) else {
            unreachable!()
        };
        self.classes[cid.0 as usize].hir_ty = hir_ty;
        self.classes[cid.0 as usize].struct_id = sid;
        self.classes[cid.0 as usize].fields = resolved_fields;

        // 3. Evaluate `static constexpr` members into `ConstEnv` & `ConcreteClass::static_consts`!
        let mut class_locals = subst_env.to_constexpr_locals();
        for sc in &cls_ast.static_consts {
            let sc_ty = self.resolve_type_expr(&sc.ty, &cls_ast.ns_path, Some(cid), &subst_env)?;
            let mut val = self.eval_cxx_constexpr(
                &sc.init,
                &cls_ast.ns_path,
                Some(cid),
                &subst_env,
                &class_locals,
            )?;
            if let Some(ik) = sc_ty.const_int_kind() {
                val = val.cast_to_int(ik)?;
            }
            class_locals.insert(sc.name.clone(), val.clone());
            let member_fq = format!("{canonical_key}::{}", sc.name);
            self.const_env.insert_const(member_fq, val.clone());
            self.classes[cid.0 as usize]
                .static_consts
                .insert(sc.name.clone(), (sc_ty, val));
        }

        // 4. Evaluate class-scope `static_assert` declarations!
        for (sa_cond, sa_msg) in &cls_ast.static_asserts {
            let v = self.eval_cxx_constexpr(
                sa_cond,
                &cls_ast.ns_path,
                Some(cid),
                &subst_env,
                &class_locals,
            )?;
            if !v.as_bool()? {
                return Err(if sa_msg.is_empty() {
                    "static_assert failed".to_string()
                } else {
                    format!("static_assert failed: {sa_msg}")
                });
            }
        }

        // 5. Register inline methods (plus any out-of-line methods belonging to this class)!
        let mut method_ids = Vec::new();
        for mut m_ast in cls_ast.methods {
            if m_ast.body.is_none() {
                // Check if an out-of-line definition exists in `self.func_asts`!
                if let Some(ool_body_and_inits) =
                    self.find_out_of_line_method_def(&cls_ast.ns_path, &cls_ast.name, &m_ast)
                {
                    m_ast.body = ool_body_and_inits.0;
                    if let Some(inits) = ool_body_and_inits.1 {
                        m_ast.special = FuncSpecialKind::Constructor { inits };
                    }
                }
            }
            let mid = self.func_asts.len();
            self.func_asts.push(m_ast);
            method_ids.push(mid);
        }
        self.classes[cid.0 as usize].method_ast_ids = method_ids.clone();

        // If the class has a destructor `~Class()`, instantiate/queue `D1` (+ `D2`) immediately so RAII scopes know it!
        for &mid in &method_ids {
            if matches!(self.func_asts[mid].special, FuncSpecialKind::Destructor) {
                let d_inst = self.get_or_queue_func_instance(mid, Some(cid), &[])?;
                let d1 = self.func_instances[d_inst.0 as usize].mangled_name.clone();
                let d2 = self.func_instances[d_inst.0 as usize]
                    .secondary_alias_name
                    .clone();
                self.classes[cid.0 as usize].dtor_inst = Some(d_inst);
                self.classes[cid.0 as usize].dtor_mangled_d1 = Some(d1);
                self.classes[cid.0 as usize].dtor_mangled_d2 = d2;
            }
        }

        // No `~Class()` but a member needs destruction: declare the implicit destructor
        // (`[class.dtor]`). Its empty body is followed by the member destructors in reverse
        // declaration order (appended for every destructor by `lower_single_func_instance`).
        // Having one also makes the class non-trivial for the purposes of calls, which is how
        // the Itanium C++ ABI classifies such a composite (passed / returned by invisible reference).
        if self.classes[cid.0 as usize].dtor_mangled_d1.is_none() {
            let member_dtor = self.classes[cid.0 as usize]
                .fields
                .iter()
                .find_map(|(_, fty, _)| match fty.unqualified() {
                    CxxType::Class(fcid) if !fty.is_ref() => {
                        self.classes[fcid.0 as usize].dtor_inst
                    }
                    _ => None,
                });
            if let Some(member_dtor) = member_dtor {
                let member_ast = &self.func_asts[self.func_instances[member_dtor.0 as usize].ast_idx];
                let implicit_dtor = CxxFuncAst {
                    tu_idx: member_ast.tu_idx,
                    ns_path: cls_ast.ns_path.clone(),
                    enclosing_class: Some(CxxQualName::simple(cls_ast.name.clone())),
                    tparams: Vec::new(),
                    linkage: AbiLinkage::CxxItanium,
                    is_static: false,
                    is_constexpr: false,
                    is_const_method: false,
                    exec_space: member_ast.exec_space,
                    has_explicit_exec_space: member_ast.has_explicit_exec_space,
                    name: format!("~{}", cls_ast.name),
                    special: FuncSpecialKind::Destructor,
                    ret_ty: CxxTypeExpr::Builtin(BuiltinType::Void),
                    params: Vec::new(),
                    body: Some(Vec::new()),
                };
                let mid = self.func_asts.len();
                self.func_asts.push(implicit_dtor);
                self.classes[cid.0 as usize].method_ast_ids.push(mid);
                let d_inst = self.get_or_queue_func_instance(mid, Some(cid), &[])?;
                // Implicitly-defined members are inline: every TU that needs one emits it.
                self.func_instances[d_inst.0 as usize].linkage = SymLinkage::Weak;
                let d1 = self.func_instances[d_inst.0 as usize].mangled_name.clone();
                let d2 = self.func_instances[d_inst.0 as usize]
                    .secondary_alias_name
                    .clone();
                self.classes[cid.0 as usize].dtor_inst = Some(d_inst);
                self.classes[cid.0 as usize].dtor_mangled_d1 = Some(d1);
                self.classes[cid.0 as usize].dtor_mangled_d2 = d2;
            }
        }

        self.classes[cid.0 as usize].is_complete = true;
        Ok(cid)
    }

    fn class_has_user_ctors(&self, cid: ClassId) -> bool {
        self.classes[cid.0 as usize]
            .method_ast_ids
            .iter()
            .any(|&mid| matches!(self.func_asts[mid].special, FuncSpecialKind::Constructor { .. }))
    }

    /// User-provided copy constructor `T(const T&)` / `T(T&)` and move constructor `T(T&&)` of
    /// `cid`, and whether copying a `cid` runs any user code (its own or a by-value member's).
    fn class_copy_info(&mut self, cid: ClassId) -> ClassCopyInfo {
        if let Some(info) = self.classes[cid.0 as usize].copy_info {
            return info;
        }
        let own = CxxType::Class(cid);
        let env = self.classes[cid.0 as usize].subst_env.clone();
        let mut info = ClassCopyInfo::default();
        for mid in self.classes[cid.0 as usize].method_ast_ids.clone() {
            let ast = &self.func_asts[mid];
            if !matches!(ast.special, FuncSpecialKind::Constructor { .. })
                || !ast.tparams.is_empty()
                || ast.params.len() != 1
                || ast.params[0].is_pack
            {
                continue;
            }
            let (pty, ns) = (ast.params[0].ty.clone(), ast.ns_path.clone());
            match self.resolve_type_expr(&pty, &ns, Some(cid), &env) {
                Ok(CxxType::LValueRef(inner)) if *inner.unqualified() == own => {
                    info.copy_ctor = Some(mid);
                }
                Ok(CxxType::RValueRef(inner)) if *inner.unqualified() == own => {
                    info.move_ctor = Some(mid);
                }
                _ => {}
            }
        }
        info.nontrivial = info.copy_ctor.is_some() || info.move_ctor.is_some();
        for (_, fty, _) in self.classes[cid.0 as usize].fields.clone() {
            if fty.is_ref() {
                continue;
            }
            if let CxxType::Class(fcid) = *fty.unqualified() {
                if fcid != cid && self.class_copy_info(fcid).nontrivial {
                    info.nontrivial = true;
                }
            }
        }
        if self.classes[cid.0 as usize].is_complete {
            self.classes[cid.0 as usize].copy_info = Some(info);
        }
        info
    }

    /// Itanium C++ ABI "non-trivial for the purposes of calls": the class has a non-trivial
    /// destructor or a user-provided copy / move constructor (its own or a member's). Such an
    /// object is passed by invisible reference and returned through the indirect result buffer.
    fn class_nontrivial_for_calls(&mut self, cid: ClassId) -> bool {
        self.classes[cid.0 as usize].has_nontrivial_dtor() || self.class_copy_info(cid).nontrivial
    }

    // --- C++17 `[temp.class.order]` two-way partial ordering of partial specializations ---

    fn describe_partial_spec(&self, class_ast_idx: usize) -> String {
        let ast = &self.class_asts[class_ast_idx];
        let n_pat = ast.spec_pattern.as_ref().map_or(0, |p| p.len());
        format!(
            "`{}<...>` ({} template parameter(s), {} pattern argument(s))",
            join_ns_name(&ast.ns_path, &ast.name),
            ast.tparams.len(),
            n_pat
        )
    }

    /// Index into `matches` of the partial specialization that is more specialized than every
    /// other matching candidate, or `None` when the match is ambiguous. Candidates whose patterns
    /// are equivalent (the same header parsed in two translation units) do not conflict.
    fn select_most_specialized_partial(
        &self,
        matches: &[(usize, TemplateSubstEnv)],
    ) -> Option<usize> {
        if matches.len() == 1 {
            return Some(0);
        }
        (0..matches.len()).find(|&i| {
            (0..matches.len()).all(|j| {
                if i == j {
                    return true;
                }
                let (a, b) = (matches[i].0, matches[j].0);
                let a_ge_b = self.partial_spec_at_least_as_specialized(a, b);
                let b_ge_a = self.partial_spec_at_least_as_specialized(b, a);
                match (a_ge_b, b_ge_a) {
                    (true, false) => true,
                    // Mutually deducible: equivalent unless exactly one of them is variadic, in
                    // which case the non-variadic pattern wins (`[temp.deduct.partial]/11`).
                    (true, true) => {
                        !self.partial_spec_has_pack_expansion(a)
                            || self.partial_spec_has_pack_expansion(b)
                    }
                    _ => false,
                }
            })
        })
    }

    fn partial_spec_has_pack_expansion(&self, class_ast_idx: usize) -> bool {
        self.class_asts[class_ast_idx]
            .spec_pattern
            .as_ref()
            .is_some_and(|p| p.iter().any(|a| matches!(a, CxxTemplateArgExpr::PackExpand(_))))
    }

    /// `A` is at least as specialized as `B` iff `B`'s template parameters can be deduced from
    /// `A`'s pattern, with `A`'s own template parameters standing as distinct opaque entities
    /// (an `A` parameter only ever unifies with a `B` *parameter*, never with a concrete type or
    /// value, and never with a different `A` parameter under the same `B` parameter).
    fn partial_spec_at_least_as_specialized(&self, a_idx: usize, b_idx: usize) -> bool {
        let a = &self.class_asts[a_idx];
        let b = &self.class_asts[b_idx];
        let (Some(a_pat), Some(b_pat)) = (&a.spec_pattern, &b.spec_pattern) else {
            return false;
        };
        let p_side = PatternSide {
            ns: &b.ns_path,
            tparams: &b.tparams,
        };
        let a_side = PatternSide {
            ns: &a.ns_path,
            tparams: &a.tparams,
        };
        let mut bindings: HashMap<String, Vec<CxxTemplateArgExpr>> = HashMap::new();
        if !self.unify_pattern_lists(&p_side, b_pat, &a_side, a_pat, &mut bindings) {
            return false;
        }
        b.tparams.iter().all(|tp| bindings.contains_key(tp.name()))
    }

    fn unify_pattern_lists(
        &self,
        p_side: &PatternSide<'_>,
        p_args: &[CxxTemplateArgExpr],
        a_side: &PatternSide<'_>,
        a_args: &[CxxTemplateArgExpr],
        bindings: &mut HashMap<String, Vec<CxxTemplateArgExpr>>,
    ) -> bool {
        let mut ai = 0usize;
        for (pi, p) in p_args.iter().enumerate() {
            if let CxxTemplateArgExpr::PackExpand(inner) = p {
                // Only a trailing pack expansion of one of P's own packs is deducible.
                if pi + 1 != p_args.len() {
                    return false;
                }
                let Some(tp) = p_side.param_named_by(inner).filter(|tp| tp.is_pack()) else {
                    return false;
                };
                let rest: Vec<CxxTemplateArgExpr> =
                    a_args[ai.min(a_args.len())..].iter().map(canonical_pattern_arg).collect();
                match bindings.get(tp.name()) {
                    Some(prev) if *prev != rest => return false,
                    Some(_) => {}
                    None => {
                        bindings.insert(tp.name().to_string(), rest);
                    }
                }
                ai = a_args.len();
                continue;
            }
            let Some(a) = a_args.get(ai) else {
                return false;
            };
            // `[temp.deduct.type]/9`: an argument that is a pack expansion cannot be deduced
            // against a parameter pattern that is not one.
            if matches!(a, CxxTemplateArgExpr::PackExpand(_)) {
                return false;
            }
            if !self.unify_pattern_arg(p_side, p, a_side, a, bindings) {
                return false;
            }
            ai += 1;
        }
        ai == a_args.len()
    }

    fn unify_pattern_arg(
        &self,
        p_side: &PatternSide<'_>,
        p: &CxxTemplateArgExpr,
        a_side: &PatternSide<'_>,
        a: &CxxTemplateArgExpr,
        bindings: &mut HashMap<String, Vec<CxxTemplateArgExpr>>,
    ) -> bool {
        let a_param = a_side.param_named_by(a);
        if let Some(tp) = p_side.param_named_by(p) {
            if tp.is_pack() {
                return false;
            }
            // A type parameter deduces only from a type, a non-type parameter only from a value.
            let a_is_type = match (a, a_param) {
                (_, Some(ap)) => matches!(ap, CxxTemplateParam::Type { .. }),
                (CxxTemplateArgExpr::Type(_), None) => true,
                (CxxTemplateArgExpr::Expr(_), None) => false,
                (CxxTemplateArgExpr::PackExpand(_), None) => return false,
            };
            if matches!(tp, CxxTemplateParam::Type { .. }) != a_is_type {
                return false;
            }
            let bound = vec![canonical_pattern_arg(a)];
            return match bindings.get(tp.name()) {
                Some(prev) => *prev == bound,
                None => {
                    bindings.insert(tp.name().to_string(), bound);
                    true
                }
            };
        }
        // `P` is concrete or structured here, so an opaque `A` parameter cannot match it.
        if a_param.is_some() {
            return false;
        }
        match (p, a) {
            (CxxTemplateArgExpr::Type(pt), CxxTemplateArgExpr::Type(at)) => {
                self.unify_pattern_type(p_side, pt, a_side, at, bindings)
            }
            (CxxTemplateArgExpr::Expr(pe), CxxTemplateArgExpr::Expr(ae)) => {
                match (pattern_literal_value(pe), pattern_literal_value(ae)) {
                    (Some(x), Some(y)) => x == y,
                    _ => pe == ae,
                }
            }
            _ => false,
        }
    }

    fn unify_pattern_type(
        &self,
        p_side: &PatternSide<'_>,
        p: &CxxTypeExpr,
        a_side: &PatternSide<'_>,
        a: &CxxTypeExpr,
        bindings: &mut HashMap<String, Vec<CxxTemplateArgExpr>>,
    ) -> bool {
        if let CxxTypeExpr::Named(pq) = p {
            if pq
                .as_single_ident()
                .is_some_and(|s| p_side.tparams.iter().any(|tp| tp.name() == s))
            {
                // Nested occurrence of one of P's parameters (`T` inside `T*`).
                return self.unify_pattern_arg(
                    p_side,
                    &CxxTemplateArgExpr::Type(p.clone()),
                    a_side,
                    &CxxTemplateArgExpr::Type(a.clone()),
                    bindings,
                );
            }
        }
        match (p, a) {
            (CxxTypeExpr::Builtin(x), CxxTypeExpr::Builtin(y)) => x == y,
            (CxxTypeExpr::Const(pi), CxxTypeExpr::Const(ai))
            | (CxxTypeExpr::Ptr(pi), CxxTypeExpr::Ptr(ai))
            | (CxxTypeExpr::LValueRef(pi), CxxTypeExpr::LValueRef(ai))
            | (CxxTypeExpr::RValueRef(pi), CxxTypeExpr::RValueRef(ai)) => {
                self.unify_pattern_type(p_side, pi, a_side, ai, bindings)
            }
            (CxxTypeExpr::Named(pq), CxxTypeExpr::Named(aq)) => {
                if aq
                    .as_single_ident()
                    .is_some_and(|s| a_side.tparams.iter().any(|tp| tp.name() == s))
                {
                    return false;
                }
                let p_fq = self.resolve_class_group_fq(p_side.ns, pq, pq.segments.len());
                let a_fq = self.resolve_class_group_fq(a_side.ns, aq, aq.segments.len());
                match (p_fq, a_fq) {
                    (Some(x), Some(y)) => {
                        x == y
                            && match (
                                &pq.segments.last().unwrap().1,
                                &aq.segments.last().unwrap().1,
                            ) {
                                (None, None) => true,
                                (Some(ps), Some(as_)) => {
                                    self.unify_pattern_lists(p_side, ps, a_side, as_, bindings)
                                }
                                _ => false,
                            }
                    }
                    // Aliases and other non-class names: identical spelling only.
                    _ => p == a,
                }
            }
            _ => false,
        }
    }

    fn find_out_of_line_method_def(
        &self,
        cls_ns: &[String],
        cls_name: &str,
        decl: &CxxFuncAst,
    ) -> Option<(Option<Vec<CxxStmt>>, Option<Vec<MemberInit>>)> {
        // Overloads of equal arity (`T(int)` vs `T(const T&)`) are told apart by their parameter
        // types: an out-of-line definition spelling exactly the declaration's parameter types
        // wins; only without one does the first definition of matching kind and arity apply.
        let mut arity_match: Option<&CxxFuncAst> = None;
        for f in &self.func_asts {
            if f.body.is_none() {
                continue;
            }
            let Some(ref enc) = f.enclosing_class else {
                continue;
            };
            if enc.segments.last().map(|(s, _)| s.as_str()) != Some(cls_name) {
                continue;
            }
            // Check namespace compatibility
            let mut full_enc_ns = f.ns_path.clone();
            for (seg, _) in &enc.segments[..enc.segments.len() - 1] {
                full_enc_ns.push(seg.clone());
            }
            if !enc.global_root && full_enc_ns != cls_ns && f.ns_path != cls_ns {
                continue;
            }
            let same_kind = match (&decl.special, &f.special) {
                (FuncSpecialKind::Destructor, FuncSpecialKind::Destructor) => true,
                (FuncSpecialKind::Constructor { .. }, FuncSpecialKind::Constructor { .. }) => {
                    f.params.len() == decl.params.len()
                }
                (FuncSpecialKind::Operator(a), FuncSpecialKind::Operator(b)) => {
                    a == b && f.params.len() == decl.params.len() && f.is_const_method == decl.is_const_method
                }
                (FuncSpecialKind::Normal, FuncSpecialKind::Normal) => {
                    f.name == decl.name
                        && f.params.len() == decl.params.len()
                        && f.is_const_method == decl.is_const_method
                }
                _ => false,
            };
            if same_kind {
                let same_param_types = f.params.len() == decl.params.len()
                    && f
                        .params
                        .iter()
                        .zip(decl.params.iter())
                        .all(|(a, b)| a.ty == b.ty && a.is_pack == b.is_pack);
                if same_param_types {
                    arity_match = Some(f);
                    break;
                }
                if arity_match.is_none() {
                    arity_match = Some(f);
                }
            }
        }
        let f = arity_match?;
        let inits = match &f.special {
            FuncSpecialKind::Constructor { inits } => Some(inits.clone()),
            _ => None,
        };
        Some((f.body.clone(), inits))
    }

    fn bind_single_tparam(
        env: &mut TemplateSubstEnv,
        tp: &CxxTemplateParam,
        arg: &ConcreteTemplateArg,
    ) {
        match (tp, arg) {
            (CxxTemplateParam::Type { name, .. }, ConcreteTemplateArg::Type(t)) => {
                env.types.insert(name.clone(), t.clone());
            }
            (
                CxxTemplateParam::NonType { name, .. },
                ConcreteTemplateArg::Int { ty, val },
            ) => {
                env.nttps.insert(name.clone(), (*ty, *val));
            }
            _ => {}
        }
    }

    fn bind_template_params_with_packs(
        &self,
        tparams: &[CxxTemplateParam],
        args: &[ConcreteTemplateArg],
        env: &mut TemplateSubstEnv,
    ) -> Result<(), String> {
        let mut arg_i = 0usize;
        for (pi, tp) in tparams.iter().enumerate() {
            if tp.is_pack() {
                let remaining_non_pack = tparams[pi + 1..].len();
                if args.len() < arg_i + remaining_non_pack {
                    return Err("insufficient arguments for template parameter list".to_string());
                }
                let pack_end = args.len() - remaining_non_pack;
                let slice = &args[arg_i..pack_end];
                match tp {
                    CxxTemplateParam::Type { name, .. } => {
                        let mut ts = Vec::with_capacity(slice.len());
                        for item in slice {
                            let ConcreteTemplateArg::Type(t) = item else {
                                return Err(format!("expected type argument in pack `{name}`"));
                            };
                            ts.push(t.clone());
                        }
                        env.type_packs.insert(name.clone(), ts);
                    }
                    CxxTemplateParam::NonType { name, .. } => {
                        let mut ns = Vec::with_capacity(slice.len());
                        for item in slice {
                            let ConcreteTemplateArg::Int { ty, val } = item else {
                                return Err(format!(
                                    "expected integral non-type argument in pack `{name}`"
                                ));
                            };
                            ns.push((*ty, *val));
                        }
                        env.nttp_packs.insert(name.clone(), ns);
                    }
                }
                arg_i = pack_end;
            } else {
                if arg_i >= args.len() {
                    return Err(format!(
                        "missing template argument for parameter `{}`",
                        tp.name()
                    ));
                }
                Self::bind_single_tparam(env, tp, &args[arg_i]);
                arg_i += 1;
            }
        }
        if arg_i != args.len() {
            return Err(format!(
                "too many template arguments: expected {}, got {}",
                tparams.len(),
                args.len()
            ));
        }
        Ok(())
    }

    /// Structural unification for C++17 class template partial specialization
    /// (e.g., `template<int A, int B> struct Size<Shape<A, B>>` against `[Type(Shape<4, 8>)]`!).
    fn unify_partial_specialization(
        &self,
        spec_ns: &[String],
        tparams: &[CxxTemplateParam],
        patterns: &[CxxTemplateArgExpr],
        actuals: &[ConcreteTemplateArg],
    ) -> Option<TemplateSubstEnv> {
        let mut env = TemplateSubstEnv::default();
        if !self.unify_arg_list(spec_ns, tparams, patterns, actuals, &mut env) {
            return None;
        }
        // Verify every partial-specialization template parameter was bound!
        for tp in tparams {
            let bound = match tp {
                CxxTemplateParam::Type { name, is_pack: false, .. } => env.types.contains_key(name),
                CxxTemplateParam::Type { name, is_pack: true, .. } => {
                    env.type_packs.contains_key(name)
                }
                CxxTemplateParam::NonType { name, is_pack: false, .. } => {
                    env.nttps.contains_key(name)
                }
                CxxTemplateParam::NonType { name, is_pack: true, .. } => {
                    env.nttp_packs.contains_key(name)
                }
            };
            if !bound {
                return None;
            }
        }
        Some(env)
    }

    fn unify_arg_list(
        &self,
        spec_ns: &[String],
        tparams: &[CxxTemplateParam],
        patterns: &[CxxTemplateArgExpr],
        actuals: &[ConcreteTemplateArg],
        env: &mut TemplateSubstEnv,
    ) -> bool {
        let mut ai = 0usize;
        for (pi, pat) in patterns.iter().enumerate() {
            if let CxxTemplateArgExpr::PackExpand(inner_pat) = pat {
                let rem = patterns.len() - 1 - pi;
                if actuals.len() < ai + rem {
                    return false;
                }
                let pack_end = actuals.len() - rem;
                let slice = &actuals[ai..pack_end];
                if !self.unify_pack_pattern(spec_ns, tparams, inner_pat, slice, env) {
                    return false;
                }
                ai = pack_end;
                continue;
            }
            if ai >= actuals.len() {
                return false;
            }
            if !self.unify_single_arg(spec_ns, tparams, pat, &actuals[ai], env) {
                return false;
            }
            ai += 1;
        }
        ai == actuals.len()
    }

    fn unify_pack_pattern(
        &self,
        _spec_ns: &[String],
        tparams: &[CxxTemplateParam],
        inner_pat: &CxxTemplateArgExpr,
        slice: &[ConcreteTemplateArg],
        env: &mut TemplateSubstEnv,
    ) -> bool {
        let single_name = match inner_pat {
            CxxTemplateArgExpr::Type(CxxTypeExpr::Named(qn)) => qn.as_single_ident(),
            CxxTemplateArgExpr::Expr(CxxExpr::Name(qn)) => qn.as_single_ident(),
            _ => None,
        };
        let Some(pname) = single_name else {
            return false;
        };
        let Some(tp) = tparams.iter().find(|p| p.name() == pname && p.is_pack()) else {
            return false;
        };
        match tp {
            CxxTemplateParam::Type { .. } => {
                let mut ts = Vec::with_capacity(slice.len());
                for item in slice {
                    let ConcreteTemplateArg::Type(t) = item else {
                        return false;
                    };
                    ts.push(t.clone());
                }
                env.type_packs.insert(pname.to_string(), ts);
                true
            }
            CxxTemplateParam::NonType { .. } => {
                let mut ns = Vec::with_capacity(slice.len());
                for item in slice {
                    let ConcreteTemplateArg::Int { ty, val } = item else {
                        return false;
                    };
                    ns.push((*ty, *val));
                }
                env.nttp_packs.insert(pname.to_string(), ns);
                true
            }
        }
    }

    fn unify_single_arg(
        &self,
        spec_ns: &[String],
        tparams: &[CxxTemplateParam],
        pat: &CxxTemplateArgExpr,
        actual: &ConcreteTemplateArg,
        env: &mut TemplateSubstEnv,
    ) -> bool {
        match pat {
            CxxTemplateArgExpr::Type(texpr) => match actual {
                ConcreteTemplateArg::Type(act_ty) => {
                    self.unify_type_pattern(spec_ns, tparams, texpr, act_ty, env)
                }
                ConcreteTemplateArg::Int { ty: act_bty, val: act_val } => {
                    // Bare identifier `A` parsed as `Type(Named(A))` when `A` is actually an NTTP in `tparams`!
                    if let CxxTypeExpr::Named(qn) = texpr {
                        if let Some(name) = qn.as_single_ident() {
                            if let Some(CxxTemplateParam::NonType { is_pack: false, .. }) =
                                tparams.iter().find(|p| p.name() == name)
                            {
                                if let Some(&(_, prev_v)) = env.nttps.get(name) {
                                    return prev_v == *act_val;
                                }
                                env.nttps.insert(name.to_string(), (*act_bty, *act_val));
                                return true;
                            }
                        }
                    }
                    false
                }
            },
            CxxTemplateArgExpr::Expr(e) => {
                let ConcreteTemplateArg::Int {
                    ty: act_bty,
                    val: act_val,
                } = actual
                else {
                    return false;
                };
                match e {
                    CxxExpr::Name(qn) if qn.as_single_ident().is_some() => {
                        let name = qn.as_single_ident().unwrap();
                        if let Some(CxxTemplateParam::NonType { is_pack: false, .. }) =
                            tparams.iter().find(|p| p.name() == name)
                        {
                            if let Some(&(_, prev_v)) = env.nttps.get(name) {
                                return prev_v == *act_val;
                            }
                            env.nttps.insert(name.to_string(), (*act_bty, *act_val));
                            return true;
                        }
                        false
                    }
                    CxxExpr::IntLit { val, .. } => {
                        *val == *act_val
                    }
                    CxxExpr::Unary {
                        op: UnaryOp::Neg,
                        expr: inner,
                    } => {
                        if let CxxExpr::IntLit { val, .. } = inner.as_ref() {
                            (-*val) == *act_val
                        } else {
                            false
                        }
                    }
                    CxxExpr::BoolLit(b) => {
                        i128::from(*b) == *act_val
                    }
                    _ => false,
                }
            }
            CxxTemplateArgExpr::PackExpand(_) => false,
        }
    }

    fn unify_type_pattern(
        &self,
        spec_ns: &[String],
        tparams: &[CxxTemplateParam],
        pat: &CxxTypeExpr,
        actual: &CxxType,
        env: &mut TemplateSubstEnv,
    ) -> bool {
        match pat {
            CxxTypeExpr::Builtin(b) => {
                actual == &CxxType::Builtin(*b)
            }
            CxxTypeExpr::Const(inner_p) => {
                let CxxType::Const(inner_a) = actual else {
                    return false;
                };
                self.unify_type_pattern(spec_ns, tparams, inner_p, inner_a, env)
            }
            CxxTypeExpr::Ptr(inner_p) => {
                let CxxType::Ptr(inner_a) = actual else {
                    return false;
                };
                self.unify_type_pattern(spec_ns, tparams, inner_p, inner_a, env)
            }
            CxxTypeExpr::LValueRef(inner_p) => {
                let CxxType::LValueRef(inner_a) = actual else {
                    return false;
                };
                self.unify_type_pattern(spec_ns, tparams, inner_p, inner_a, env)
            }
            CxxTypeExpr::RValueRef(inner_p) => {
                let CxxType::RValueRef(inner_a) = actual else {
                    return false;
                };
                self.unify_type_pattern(spec_ns, tparams, inner_p, inner_a, env)
            }
            CxxTypeExpr::Named(qn) => {
                if let Some(single) = qn.as_single_ident() {
                    if let Some(CxxTemplateParam::Type { is_pack: false, .. }) =
                        tparams.iter().find(|p| p.name() == single)
                    {
                        if let Some(prev) = env.types.get(single) {
                            return prev == actual;
                        }
                        env.types.insert(single.to_string(), actual.clone());
                        return true;
                    }
                }

                // Match concrete class or class template specialization `Shape<A, B>` against `CxxType::Class(cid)`!
                let CxxType::Class(cid) = actual else {
                    return false;
                };
                let Some(pat_fq) = self.resolve_class_group_fq(spec_ns, qn, qn.segments.len()) else {
                    return false;
                };
                let act_cls = &self.classes[cid.0 as usize];
                let act_fq = join_ns_name(&act_cls.ns_path, &act_cls.name);
                if pat_fq != act_fq {
                    return false;
                }
                match (&qn.segments.last().unwrap().1, &act_cls.targs) {
                    (None, None) => true,
                    (Some(sub_pats), Some(sub_acts)) => {
                        self.unify_arg_list(spec_ns, tparams, sub_pats, sub_acts, env)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    // --- `constexpr` Expression & Function Bridge ---

    fn eval_cxx_constexpr(
        &mut self,
        expr: &CxxExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
        locals: &HashMap<String, ConstVal>,
    ) -> Result<ConstVal, String> {
        let ce = self.lower_to_const_expr(expr, ns, cur_class, env)?;
        self.const_env.eval_expr(&ce, locals)
    }

    fn lower_to_const_expr(
        &mut self,
        expr: &CxxExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<ConstExpr, String> {
        match expr {
            CxxExpr::IntLit { val, builtin } => {
                let ck = CxxType::Builtin(*builtin)
                    .const_int_kind()
                    .unwrap_or(ConstIntKind::I32);
                Ok(ConstExpr::Lit(ConstVal::typed_int(*val, ck)))
            }
            CxxExpr::FloatLit(f) => Ok(ConstExpr::Lit(ConstVal::Float(*f))),
            CxxExpr::BoolLit(b) => Ok(ConstExpr::Lit(ConstVal::Bool(*b))),
            CxxExpr::CharLit(c) => Ok(ConstExpr::Lit(ConstVal::typed_int(
                i128::from(*c),
                ConstIntKind::I8,
            ))),
            CxxExpr::Nullptr => Ok(ConstExpr::Lit(ConstVal::u64(0))),
            CxxExpr::SizeofPack(pname) => {
                let len = if let Some(tp) = env.type_packs.get(pname) {
                    tp.len()
                } else if let Some(np) = env.nttp_packs.get(pname) {
                    np.len()
                } else if let Some(vp) = env.pack_vars.get(pname) {
                    vp.len()
                } else {
                    return Err(format!("unknown parameter pack `{pname}` in `sizeof...`"));
                };
                Ok(ConstExpr::Lit(ConstVal::u64(len as u64)))
            }
            CxxExpr::SizeofType(te) => {
                let ty = self.resolve_type_expr(te, ns, cur_class, env)?;
                let hty = ty.to_hir_type(&mut self.types, &self.classes);
                let sz = self.types.size_of(hty);
                Ok(ConstExpr::Lit(ConstVal::u64(u64::from(sz))))
            }
            CxxExpr::SizeofExpr(_) => Ok(ConstExpr::Lit(ConstVal::u64(4))),
            CxxExpr::Name(qn) => {
                // 1. Check `TypeOrAliasOrTemplate::member` (`Size<Shape<4, 8>>::value`, `Layout4x4::kExtent`, `T::kRank`!)
                if qn.segments.len() >= 2 {
                    let prefix_len = qn.segments.len() - 1;
                    let prefix_ty_expr = CxxTypeExpr::Named(CxxQualName {
                        global_root: qn.global_root,
                        segments: qn.segments[..prefix_len].to_vec(),
                    });
                    match self.resolve_type_expr(&prefix_ty_expr, ns, cur_class, env) {
                        Ok(resolved_prefix) => {
                            if let CxxType::Class(cid) = *resolved_prefix.unqualified() {
                                let member = &qn.segments.last().unwrap().0;
                                if let Some((_, val)) =
                                    self.classes[cid.0 as usize].static_consts.get(member)
                                {
                                    return Ok(ConstExpr::Lit(val.clone()));
                                }
                            }
                        }
                        // The prefix names a known class (template) whose instantiation failed
                        // (ambiguous partial specializations, depth limit, `static_assert`):
                        // report that, not a misleading "undefined identifier".
                        Err(e) if self.resolve_class_group_fq(ns, qn, prefix_len).is_some() => {
                            return Err(e);
                        }
                        Err(_) => {}
                    }
                }
                if let Some(single) = qn.as_single_ident() {
                    if let Some(&(bty, v)) = env.nttps.get(single) {
                        let ck = CxxType::Builtin(bty)
                            .const_int_kind()
                            .unwrap_or(ConstIntKind::I32);
                        return Ok(ConstExpr::Lit(ConstVal::typed_int(v, ck)));
                    }
                    if let Some(cid) = cur_class {
                        if let Some((_, val)) =
                            self.classes[cid.0 as usize].static_consts.get(single)
                        {
                            return Ok(ConstExpr::Lit(val.clone()));
                        }
                    }
                    for pfx in self.search_namespaces(ns) {
                        let cand = join_ns_name(&pfx, single);
                        if let Some(v) = self.const_env.get_const(&cand) {
                            return Ok(ConstExpr::Lit(v.clone()));
                        }
                    }
                    return Ok(ConstExpr::Var(single.to_string()));
                }
                // Qualified namespace constant `a::b::kVal`
                let rel = qn
                    .segments
                    .iter()
                    .map(|(s, _)| s.as_str())
                    .collect::<Vec<_>>()
                    .join("::");
                if qn.global_root {
                    if let Some(v) = self.const_env.get_const(&rel) {
                        return Ok(ConstExpr::Lit(v.clone()));
                    }
                } else {
                    for pfx in self.search_namespaces(ns) {
                        let cand = join_ns_name(&pfx, &rel);
                        if let Some(v) = self.const_env.get_const(&cand) {
                            return Ok(ConstExpr::Lit(v.clone()));
                        }
                    }
                }
                Ok(ConstExpr::Var(rel))
            }
            CxxExpr::Unary { op, expr: inner } => {
                let cop = match op {
                    UnaryOp::Plus => ConstUnaryOp::Plus,
                    UnaryOp::Neg => ConstUnaryOp::Neg,
                    UnaryOp::BitNot => ConstUnaryOp::BitNot,
                    UnaryOp::LogNot => ConstUnaryOp::LogNot,
                    other => {
                        return Err(format!("unsupported unary `{other:?}` in constexpr"))
                    }
                };
                Ok(ConstExpr::Unary {
                    op: cop,
                    arg: Box::new(self.lower_to_const_expr(inner, ns, cur_class, env)?),
                })
            }
            CxxExpr::Binary { op, lhs, rhs } => {
                let cop = op
                    .to_const_binop()
                    .ok_or_else(|| format!("unsupported binary `{op:?}` in constexpr"))?;
                Ok(ConstExpr::Binary {
                    op: cop,
                    lhs: Box::new(self.lower_to_const_expr(lhs, ns, cur_class, env)?),
                    rhs: Box::new(self.lower_to_const_expr(rhs, ns, cur_class, env)?),
                })
            }
            CxxExpr::Ternary {
                cond,
                then_e,
                else_e,
            } => Ok(ConstExpr::Ternary {
                cond: Box::new(self.lower_to_const_expr(cond, ns, cur_class, env)?),
                then_expr: Box::new(self.lower_to_const_expr(then_e, ns, cur_class, env)?),
                else_expr: Box::new(self.lower_to_const_expr(else_e, ns, cur_class, env)?),
            }),
            CxxExpr::Cast { ty, expr: inner } => {
                let cty = self.resolve_type_expr(ty, ns, cur_class, env)?;
                let arg = Box::new(self.lower_to_const_expr(inner, ns, cur_class, env)?);
                if cty.is_bool() {
                    Ok(ConstExpr::CastBool(arg))
                } else if cty.is_float() {
                    Ok(ConstExpr::CastFloat(arg))
                } else if let Some(ik) = cty.const_int_kind() {
                    Ok(ConstExpr::CastInt { arg, kind: ik })
                } else {
                    Ok(*arg)
                }
            }
            CxxExpr::Fold {
                op,
                lhs,
                rhs,
                is_unary_left,
            } => {
                let cop = op
                    .to_const_binop()
                    .ok_or_else(|| format!("invalid fold operator `{op:?}`"))?;
                if let Some(rhs_e) = rhs {
                    let lhs_has_pack = Self::expr_mentions_pack(lhs, env);
                    if lhs_has_pack {
                        let elems_ast = self.expand_pack_pattern_expr(lhs, env)?;
                        let mut elems = Vec::with_capacity(elems_ast.len());
                        for ea in &elems_ast {
                            elems.push(self.lower_to_const_expr(ea, ns, cur_class, env)?);
                        }
                        let init = Box::new(self.lower_to_const_expr(rhs_e, ns, cur_class, env)?);
                        Ok(ConstExpr::FoldBinary {
                            op: cop,
                            init,
                            elems,
                            is_right_fold: true,
                        })
                    } else {
                        let elems_ast = self.expand_pack_pattern_expr(rhs_e, env)?;
                        let mut elems = Vec::with_capacity(elems_ast.len());
                        for ea in &elems_ast {
                            elems.push(self.lower_to_const_expr(ea, ns, cur_class, env)?);
                        }
                        let init = Box::new(self.lower_to_const_expr(lhs, ns, cur_class, env)?);
                        Ok(ConstExpr::FoldBinary {
                            op: cop,
                            init,
                            elems,
                            is_right_fold: false,
                        })
                    }
                } else {
                    let elems_ast = self.expand_pack_pattern_expr(lhs, env)?;
                    let mut elems = Vec::with_capacity(elems_ast.len());
                    for ea in &elems_ast {
                        elems.push(self.lower_to_const_expr(ea, ns, cur_class, env)?);
                    }
                    Ok(ConstExpr::FoldUnary {
                        op: cop,
                        elems,
                        is_right_fold: !*is_unary_left,
                    })
                }
            }
            CxxExpr::Call { callee, args } => {
                // Expand any pack arguments `fn(xs...)` first!
                let expanded_args = self.expand_call_args(args, env)?;
                let mut c_args = Vec::with_capacity(expanded_args.len());
                let mut arg_approx_tys = Vec::with_capacity(expanded_args.len());
                for ea in &expanded_args {
                    let ce = self.lower_to_const_expr(ea, ns, cur_class, env)?;
                    arg_approx_tys.push(self.approx_constexpr_arg_type(ea, ns, cur_class, env));
                    c_args.push(ce);
                }

                // Resolve constexpr function overload or template instantiation!
                if let CxxExpr::Name(qn) = callee.as_ref() {
                    let inst_id = self.resolve_free_or_static_call_constexpr(
                        qn,
                        &arg_approx_tys,
                        ns,
                        cur_class,
                        env,
                    )?;
                    self.ensure_constexpr_func_registered(inst_id)?;
                    let sym = self.func_instances[inst_id.0 as usize].mangled_name.clone();
                    return Ok(ConstExpr::Call {
                        callee: sym,
                        args: c_args,
                    });
                }
                if let CxxExpr::Member {
                    base,
                    field,
                    is_arrow: false,
                    template_args,
                } = callee.as_ref()
                {
                    // Support constexpr method calls on temporary/constexpr struct objects like `Layout<...>{}(2, 3)`!
                    let base_ce = self.lower_to_const_expr(base, ns, cur_class, env)?;
                    if let Some(cid) = self.approx_constexpr_class(base, ns, cur_class, env) {
                        let inst_id = self.resolve_method_call(
                            cid,
                            field,
                            template_args.as_deref(),
                            &arg_approx_tys,
                            true,
                            ns,
                            cur_class,
                            env,
                        )?;
                        self.ensure_constexpr_func_registered(inst_id)?;
                        let sym = self.func_instances[inst_id.0 as usize].mangled_name.clone();
                        return Ok(ConstExpr::MethodCall {
                            base: Box::new(base_ce),
                            callee: sym,
                            args: c_args,
                        });
                    }
                }
                // Check `obj(i, j)` where `callee` is `Construct` (`Layout<...>{}(2, 3)`)!
                if let Some(cid) = self.approx_constexpr_class(callee, ns, cur_class, env) {
                    let base_ce = self.lower_to_const_expr(callee, ns, cur_class, env)?;
                    let inst_id = self.resolve_method_call(
                        cid,
                        "operator()",
                        None,
                        &arg_approx_tys,
                        true,
                        ns,
                        cur_class,
                        env,
                    )?;
                    self.ensure_constexpr_func_registered(inst_id)?;
                    let sym = self.func_instances[inst_id.0 as usize].mangled_name.clone();
                    return Ok(ConstExpr::MethodCall {
                        base: Box::new(base_ce),
                        callee: sym,
                        args: c_args,
                    });
                }
                Err(format!("unsupported constexpr call target `{callee:?}`"))
            }
            CxxExpr::Construct { ty, args, .. } => {
                let cty = self.resolve_type_expr(ty, ns, cur_class, env)?;
                if let CxxType::Class(cid) = cty.unqualified() {
                    let expanded = self.expand_call_args(args, env)?;
                    let cls_fields = self.classes[cid.0 as usize].fields.clone();
                    let tname = self.classes[cid.0 as usize].canonical_key.clone();
                    let mut f_inits = Vec::with_capacity(cls_fields.len());
                    for (idx, (fname, _, def_e)) in cls_fields.iter().enumerate() {
                        let ce = if let Some(arg_e) = expanded.get(idx) {
                            self.lower_to_const_expr(arg_e, ns, cur_class, env)?
                        } else if let Some(de) = def_e {
                            let cls_ns = self.classes[cid.0 as usize].ns_path.clone();
                            let cls_env = self.classes[cid.0 as usize].subst_env.clone();
                            self.lower_to_const_expr(de, &cls_ns, Some(*cid), &cls_env)?
                        } else {
                            ConstExpr::Lit(ConstVal::i32(0))
                        };
                        f_inits.push((fname.clone(), ce));
                    }
                    return Ok(ConstExpr::StructInit {
                        type_name: tname,
                        fields: f_inits,
                    });
                }
                if let Some(first) = args.first() {
                    let CxxCallArg::Single(e) = first else {
                        return Err("unexpected pack in scalar construct".to_string());
                    };
                    self.lower_to_const_expr(e, ns, cur_class, env)
                } else {
                    Ok(ConstExpr::Lit(ConstVal::i32(0)))
                }
            }
            CxxExpr::Member {
                base,
                field,
                is_arrow: false,
                ..
            } => {
                let b = self.lower_to_const_expr(base, ns, cur_class, env)?;
                Ok(ConstExpr::Field {
                    base: Box::new(b),
                    field: field.clone(),
                })
            }
            other => Err(format!("expression `{other:?}` is not valid in constexpr")),
        }
    }

    fn approx_constexpr_class(
        &mut self,
        expr: &CxxExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Option<ClassId> {
        match expr {
            CxxExpr::Construct { ty, .. } => match self.resolve_type_expr(ty, ns, cur_class, env).ok()?.unqualified() {
                CxxType::Class(cid) => Some(*cid),
                _ => None,
            },
            _ => None,
        }
    }

    fn approx_constexpr_arg_type(
        &mut self,
        expr: &CxxExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> CxxType {
        match expr {
            CxxExpr::IntLit { builtin, .. } => CxxType::Builtin(*builtin),
            CxxExpr::FloatLit(_) => CxxType::Builtin(BuiltinType::Float),
            CxxExpr::BoolLit(_) => CxxType::Builtin(BuiltinType::Bool),
            CxxExpr::CharLit(_) => CxxType::Builtin(BuiltinType::Char),
            CxxExpr::Cast { ty, .. } | CxxExpr::Construct { ty, .. } => self
                .resolve_type_expr(ty, ns, cur_class, env)
                .unwrap_or_else(|_| CxxType::i32_ty()),
            _ => CxxType::i32_ty(),
        }
    }

    fn ensure_constexpr_func_registered(&mut self, inst_id: FuncInstanceId) -> Result<(), String> {
        let sym = self.func_instances[inst_id.0 as usize].mangled_name.clone();
        if self.const_env.funcs.contains_key(&sym) {
            return Ok(());
        }
        // Lowering this body may instantiate and register further templates
        // (`bad_tmpl<N>` -> `bad_tmpl<N + 1>` -> ...), so it counts as one nesting level.
        self.enter_instantiation(&sym)?;
        let res = self.register_constexpr_func_body(inst_id, sym);
        self.inst_nest_depth -= 1;
        res
    }

    fn register_constexpr_func_body(
        &mut self,
        inst_id: FuncInstanceId,
        sym: String,
    ) -> Result<(), String> {
        let fi = self.func_instances[inst_id.0 as usize].clone();
        let ast = self.func_asts[fi.ast_idx].clone();
        let _ = (ast.tu_idx, ast.is_constexpr, fi.has_explicit_exec_space);
        let Some(ref body_stmts) = ast.body else {
            return Err(format!("constexpr function `{}` has no body", ast.name));
        };
        let mut c_params = Vec::with_capacity(fi.expanded_param_names.len());
        for (pname, pty) in fi.expanded_param_names.iter().zip(fi.param_cxx_tys.iter()) {
            c_params.push((pname.clone(), pty.const_int_kind()));
        }
        // Pre-insert header before lowering body so recursive constexpr functions (`gcd_rec`) resolve cleanly!
        self.const_env.register_func(ConstFuncDef {
            symbol: sym.clone(),
            params: c_params.clone(),
            has_this: fi.has_this,
            ret_int_kind: fi.ret_cxx_ty.const_int_kind(),
            body: Vec::new(),
        });
        let mut c_stmts = Vec::new();
        for st in body_stmts {
            if let Err(e) =
                self.lower_stmt_to_const(st, &ast.ns_path, fi.enclosing_class, &fi.subst_env, &mut c_stmts)
            {
                self.const_env.funcs.remove(&sym);
                return Err(e);
            }
        }
        self.const_env.register_func(ConstFuncDef {
            symbol: sym,
            params: c_params,
            has_this: fi.has_this,
            ret_int_kind: fi.ret_cxx_ty.const_int_kind(),
            body: c_stmts,
        });
        Ok(())
    }

    fn lower_stmt_to_const(
        &mut self,
        stmt: &CxxStmt,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
        out: &mut Vec<ConstStmt>,
    ) -> Result<(), String> {
        match stmt {
            CxxStmt::Block(inner) => {
                let mut sub = Vec::new();
                for s in inner {
                    self.lower_stmt_to_const(s, ns, cur_class, env, &mut sub)?;
                }
                out.push(ConstStmt::Block(sub));
            }
            CxxStmt::UsingAlias { .. } => {}
            CxxStmt::StaticAssert { cond, message } => {
                let ce = self.lower_to_const_expr(cond, ns, cur_class, env)?;
                out.push(ConstStmt::StaticAssert {
                    cond: ce,
                    message: message.clone(),
                });
            }
            CxxStmt::VarDecl {
                ty,
                name,
                init,
                ..
            } => {
                let kind = if matches!(ty, CxxTypeExpr::Auto) {
                    None
                } else {
                    self.resolve_type_expr(ty, ns, cur_class, env)
                        .ok()
                        .and_then(|t| t.const_int_kind())
                };
                let init_ce = match init {
                    VarInit::None => None,
                    VarInit::Copy(e) => Some(self.lower_to_const_expr(e, ns, cur_class, env)?),
                    VarInit::DirectParens(args) | VarInit::DirectBraces(args) => {
                        if let Some(CxxCallArg::Single(e)) = args.first() {
                            Some(self.lower_to_const_expr(e, ns, cur_class, env)?)
                        } else {
                            None
                        }
                    }
                };
                out.push(ConstStmt::VarDecl {
                    name: name.clone(),
                    kind,
                    init: init_ce,
                });
            }
            CxxStmt::If {
                is_constexpr,
                cond,
                then_branch,
                else_branch,
            } => {
                if *is_constexpr {
                    let locals = env.to_constexpr_locals();
                    let take_then = self
                        .eval_cxx_constexpr(cond, ns, cur_class, env, &locals)?
                        .as_bool()?;
                    if take_then {
                        self.lower_stmt_to_const(then_branch, ns, cur_class, env, out)?;
                    } else if let Some(eb) = else_branch {
                        self.lower_stmt_to_const(eb, ns, cur_class, env, out)?;
                    }
                } else {
                    let c = self.lower_to_const_expr(cond, ns, cur_class, env)?;
                    let mut tb = Vec::new();
                    self.lower_stmt_to_const(then_branch, ns, cur_class, env, &mut tb)?;
                    let mut eb = Vec::new();
                    if let Some(e_ast) = else_branch {
                        self.lower_stmt_to_const(e_ast, ns, cur_class, env, &mut eb)?;
                    }
                    out.push(ConstStmt::If {
                        cond: c,
                        then_body: tb,
                        else_body: eb,
                    });
                }
            }
            CxxStmt::While { cond, body } => {
                let c = self.lower_to_const_expr(cond, ns, cur_class, env)?;
                let mut b = Vec::new();
                self.lower_stmt_to_const(body, ns, cur_class, env, &mut b)?;
                out.push(ConstStmt::While { cond: c, body: b });
            }
            CxxStmt::For {
                init,
                cond,
                step,
                body,
            } => {
                let init_s = if let Some(i) = init {
                    let mut tmp = Vec::new();
                    self.lower_stmt_to_const(i, ns, cur_class, env, &mut tmp)?;
                    tmp.into_iter().next().map(Box::new)
                } else {
                    None
                };
                let cond_e = match cond {
                    Some(c) => Some(self.lower_to_const_expr(c, ns, cur_class, env)?),
                    None => None,
                };
                let step_s = if let Some(se) = step {
                    let mut tmp = Vec::new();
                    self.lower_expr_stmt_to_const(se, ns, cur_class, env, &mut tmp)?;
                    tmp.into_iter().next().map(Box::new)
                } else {
                    None
                };
                let mut b = Vec::new();
                self.lower_stmt_to_const(body, ns, cur_class, env, &mut b)?;
                out.push(ConstStmt::For {
                    init: init_s,
                    cond: cond_e,
                    step: step_s,
                    body: b,
                });
            }
            CxxStmt::Return(e) => {
                let ce = match e {
                    Some(x) => Some(self.lower_to_const_expr(x, ns, cur_class, env)?),
                    None => None,
                };
                out.push(ConstStmt::Return(ce));
            }
            CxxStmt::Break => out.push(ConstStmt::Break),
            CxxStmt::Continue => out.push(ConstStmt::Continue),
            CxxStmt::Expr(e) => {
                self.lower_expr_stmt_to_const(e, ns, cur_class, env, out)?;
            }
        }
        Ok(())
    }

    fn lower_expr_stmt_to_const(
        &mut self,
        expr: &CxxExpr,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
        out: &mut Vec<ConstStmt>,
    ) -> Result<(), String> {
        match expr {
            CxxExpr::Binary { op, lhs, rhs } if op.is_assignment() => {
                let c_op = op.compound_base().and_then(|b| b.to_const_binop());
                let val = self.lower_to_const_expr(rhs, ns, cur_class, env)?;
                if let CxxExpr::Name(qn) = lhs.as_ref() {
                    if let Some(vname) = qn.as_single_ident() {
                        out.push(ConstStmt::Assign {
                            name: vname.to_string(),
                            op: c_op,
                            value: val,
                        });
                        return Ok(());
                    }
                }
                if let CxxExpr::Member {
                    base,
                    field,
                    is_arrow: false,
                    ..
                } = lhs.as_ref()
                {
                    if let CxxExpr::Name(qn) = base.as_ref() {
                        if let Some(vname) = qn.as_single_ident() {
                            out.push(ConstStmt::FieldAssign {
                                var_name: vname.to_string(),
                                field: field.clone(),
                                op: c_op,
                                value: val,
                            });
                            return Ok(());
                        }
                    }
                }
                Err("unsupported assignment target in constexpr function".to_string())
            }
            CxxExpr::Unary {
                op: op @ (UnaryOp::PreInc | UnaryOp::PostInc | UnaryOp::PreDec | UnaryOp::PostDec),
                expr: inner,
            } => {
                if let CxxExpr::Name(qn) = inner.as_ref() {
                    if let Some(vname) = qn.as_single_ident() {
                        let bop = if matches!(op, UnaryOp::PreInc | UnaryOp::PostInc) {
                            ConstBinOp::Add
                        } else {
                            ConstBinOp::Sub
                        };
                        out.push(ConstStmt::Assign {
                            name: vname.to_string(),
                            op: Some(bop),
                            value: ConstExpr::Lit(ConstVal::i32(1)),
                        });
                        return Ok(());
                    }
                }
                Err("unsupported `++`/`--` target in constexpr function".to_string())
            }
            other => {
                let ce = self.lower_to_const_expr(other, ns, cur_class, env)?;
                out.push(ConstStmt::Expr(ce));
                Ok(())
            }
        }
    }

    // --- Variadic Parameter Pack Expansion Helpers ---

    fn expr_mentions_pack(expr: &CxxExpr, env: &TemplateSubstEnv) -> bool {
        match expr {
            CxxExpr::Name(qn) => qn
                .as_single_ident()
                .map(|s| {
                    env.pack_vars.contains_key(s)
                        || env.nttp_packs.contains_key(s)
                        || env.type_packs.contains_key(s)
                })
                .unwrap_or(false),
            CxxExpr::Unary { expr: e, .. }
            | CxxExpr::Cast { expr: e, .. }
            | CxxExpr::Member { base: e, .. } => Self::expr_mentions_pack(e, env),
            CxxExpr::Binary { lhs, rhs, .. } | CxxExpr::Index { base: lhs, index: rhs } => {
                Self::expr_mentions_pack(lhs, env) || Self::expr_mentions_pack(rhs, env)
            }
            CxxExpr::Ternary {
                cond,
                then_e,
                else_e,
            } => {
                Self::expr_mentions_pack(cond, env)
                    || Self::expr_mentions_pack(then_e, env)
                    || Self::expr_mentions_pack(else_e, env)
            }
            CxxExpr::Call { callee, args } => {
                Self::expr_mentions_pack(callee, env)
                    || args.iter().any(|a| match a {
                        CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                            Self::expr_mentions_pack(e, env)
                        }
                    })
            }
            CxxExpr::Construct { args, .. } => args.iter().any(|a| match a {
                CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                    Self::expr_mentions_pack(e, env)
                }
            }),
            _ => false,
        }
    }

    fn find_pack_arity(expr: &CxxExpr, env: &TemplateSubstEnv) -> Option<usize> {
        match expr {
            CxxExpr::Name(qn) => {
                let s = qn.as_single_ident()?;
                if let Some(v) = env.pack_vars.get(s) {
                    Some(v.len())
                } else if let Some(v) = env.nttp_packs.get(s) {
                    Some(v.len())
                } else {
                    env.type_packs.get(s).map(|v| v.len())
                }
            }
            CxxExpr::Unary { expr: e, .. }
            | CxxExpr::Cast { expr: e, .. }
            | CxxExpr::Member { base: e, .. } => Self::find_pack_arity(e, env),
            CxxExpr::Binary { lhs, rhs, .. } | CxxExpr::Index { base: lhs, index: rhs } => {
                Self::find_pack_arity(lhs, env).or_else(|| Self::find_pack_arity(rhs, env))
            }
            CxxExpr::Ternary {
                cond,
                then_e,
                else_e,
            } => Self::find_pack_arity(cond, env)
                .or_else(|| Self::find_pack_arity(then_e, env))
                .or_else(|| Self::find_pack_arity(else_e, env)),
            CxxExpr::Call { callee, args } => Self::find_pack_arity(callee, env).or_else(|| {
                args.iter().find_map(|a| match a {
                    CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                        Self::find_pack_arity(e, env)
                    }
                })
            }),
            _ => None,
        }
    }

    fn subst_pack_elem(&self, expr: &CxxExpr, elem_idx: usize, env: &TemplateSubstEnv) -> CxxExpr {
        match expr {
            CxxExpr::Name(qn) => {
                if let Some(s) = qn.as_single_ident() {
                    if let Some(vars) = env.pack_vars.get(s) {
                        return CxxExpr::Name(CxxQualName::simple(vars[elem_idx].clone()));
                    }
                    if let Some(nvals) = env.nttp_packs.get(s) {
                        let (bty, val) = nvals[elem_idx];
                        return CxxExpr::IntLit { val, builtin: bty };
                    }
                }
                expr.clone()
            }
            CxxExpr::Unary { op, expr: e } => CxxExpr::Unary {
                op: *op,
                expr: Box::new(self.subst_pack_elem(e, elem_idx, env)),
            },
            CxxExpr::Binary { op, lhs, rhs } => CxxExpr::Binary {
                op: *op,
                lhs: Box::new(self.subst_pack_elem(lhs, elem_idx, env)),
                rhs: Box::new(self.subst_pack_elem(rhs, elem_idx, env)),
            },
            CxxExpr::Ternary {
                cond,
                then_e,
                else_e,
            } => CxxExpr::Ternary {
                cond: Box::new(self.subst_pack_elem(cond, elem_idx, env)),
                then_e: Box::new(self.subst_pack_elem(then_e, elem_idx, env)),
                else_e: Box::new(self.subst_pack_elem(else_e, elem_idx, env)),
            },
            CxxExpr::Cast { ty, expr: e } => {
                let sub_ty = self.subst_type_pack_elem(ty, elem_idx, env);
                CxxExpr::Cast {
                    ty: sub_ty,
                    expr: Box::new(self.subst_pack_elem(e, elem_idx, env)),
                }
            }
            CxxExpr::Member {
                base,
                field,
                is_arrow,
                template_args,
            } => CxxExpr::Member {
                base: Box::new(self.subst_pack_elem(base, elem_idx, env)),
                field: field.clone(),
                is_arrow: *is_arrow,
                template_args: template_args.clone(),
            },
            CxxExpr::Index { base, index } => CxxExpr::Index {
                base: Box::new(self.subst_pack_elem(base, elem_idx, env)),
                index: Box::new(self.subst_pack_elem(index, elem_idx, env)),
            },
            CxxExpr::Call { callee, args } => CxxExpr::Call {
                callee: Box::new(self.subst_pack_elem(callee, elem_idx, env)),
                args: args
                    .iter()
                    .map(|a| match a {
                        CxxCallArg::Single(e) => {
                            CxxCallArg::Single(self.subst_pack_elem(e, elem_idx, env))
                        }
                        other => other.clone(),
                    })
                    .collect(),
            },
            other => other.clone(),
        }
    }

    fn subst_type_pack_elem(
        &self,
        ty: &CxxTypeExpr,
        elem_idx: usize,
        env: &TemplateSubstEnv,
    ) -> CxxTypeExpr {
        match ty {
            CxxTypeExpr::Named(qn) => {
                if let Some(s) = qn.as_single_ident() {
                    if let Some(ts) = env.type_packs.get(s) {
                        return self.cxx_type_to_expr(&ts[elem_idx]);
                    }
                }
                ty.clone()
            }
            CxxTypeExpr::Const(i) => {
                CxxTypeExpr::Const(Box::new(self.subst_type_pack_elem(i, elem_idx, env)))
            }
            CxxTypeExpr::Ptr(i) => {
                CxxTypeExpr::Ptr(Box::new(self.subst_type_pack_elem(i, elem_idx, env)))
            }
            CxxTypeExpr::LValueRef(i) => {
                CxxTypeExpr::LValueRef(Box::new(self.subst_type_pack_elem(i, elem_idx, env)))
            }
            CxxTypeExpr::RValueRef(i) => {
                CxxTypeExpr::RValueRef(Box::new(self.subst_type_pack_elem(i, elem_idx, env)))
            }
            other => other.clone(),
        }
    }

    fn expand_pack_pattern_expr(
        &self,
        pattern: &CxxExpr,
        env: &TemplateSubstEnv,
    ) -> Result<Vec<CxxExpr>, String> {
        let arity = Self::find_pack_arity(pattern, env)
            .ok_or_else(|| "fold or pack expansion contains no parameter pack".to_string())?;
        let mut elems = Vec::with_capacity(arity);
        for k in 0..arity {
            elems.push(self.subst_pack_elem(pattern, k, env));
        }
        Ok(elems)
    }

    fn expand_call_args(
        &self,
        args: &[CxxCallArg],
        env: &TemplateSubstEnv,
    ) -> Result<Vec<CxxExpr>, String> {
        let mut out = Vec::with_capacity(args.len());
        for a in args {
            match a {
                CxxCallArg::Single(e) => out.push(e.clone()),
                CxxCallArg::PackExpand(pat) => {
                    out.extend(self.expand_pack_pattern_expr(pat, env)?);
                }
            }
        }
        Ok(out)
    }
}

// ============================================================================
// Section 5A: Overload Resolution, Template Deduction & Itanium Mangling Bridge
// ============================================================================

impl<B: ComputeBackend + Clone> CxxCompiler<B> {
    fn compute_param_abi(&mut self, ty: &CxxType, is_global_kernel: bool) -> ParamAbi {
        if ty.is_ref() {
            let hty = ty.to_hir_type(&mut self.types, &self.classes);
            return ParamAbi::Scalar(hty);
        }
        if let CxxType::Class(cid) = ty.unqualified() {
            let struct_ty = self.classes[cid.0 as usize].hir_ty;
            if is_global_kernel {
                return ParamAbi::KernelByValStruct(struct_ty);
            }
            let nontrivial = self.class_nontrivial_for_calls(*cid);
            let sz = self.types.size_of(struct_ty);
            let al = self.types.align_of(struct_ty);
            if nontrivial || sz > 16 {
                return ParamAbi::IndirectStruct { struct_ty };
            }
            if sz <= 8 {
                return ParamAbi::PackedStruct1 {
                    struct_ty,
                    size: sz,
                    align: al,
                };
            }
            return ParamAbi::PackedStruct2 {
                struct_ty,
                size: sz,
                align: al,
            };
        }
        let hty = ty.to_hir_type(&mut self.types, &self.classes);
        ParamAbi::Scalar(hty)
    }

    fn compute_ret_abi(&mut self, ty: &CxxType) -> RetAbi {
        if ty.is_void() {
            return RetAbi::Void;
        }
        if ty.is_ref() {
            let hty = ty.to_hir_type(&mut self.types, &self.classes);
            return RetAbi::Scalar(hty);
        }
        if let CxxType::Class(cid) = ty.unqualified() {
            let struct_ty = self.classes[cid.0 as usize].hir_ty;
            let nontrivial = self.class_nontrivial_for_calls(*cid);
            let sz = self.types.size_of(struct_ty);
            let al = self.types.align_of(struct_ty);
            if !nontrivial && sz <= 8 {
                return RetAbi::PackedStruct1 {
                    struct_ty,
                    size: sz,
                    align: al,
                };
            }
            return RetAbi::SretPtr { struct_ty };
        }
        let hty = ty.to_hir_type(&mut self.types, &self.classes);
        RetAbi::Scalar(hty)
    }

    /// Build `MangleType` for a function template signature, preserving `T_` / `T0_` / `DpT_`
    /// for the function template's own template parameters per Itanium C++ ABI §5.1.8!
    fn type_expr_to_fn_template_mangle_type(
        &mut self,
        texpr: &CxxTypeExpr,
        fn_tparams: &[CxxTemplateParam],
        is_param_pack: bool,
        ns: &[String],
        cur_class: Option<ClassId>,
        full_env: &TemplateSubstEnv,
    ) -> Result<MangleType, String> {
        let inner = self.type_expr_to_fn_template_mangle_inner(
            texpr, fn_tparams, ns, cur_class, full_env,
        )?;
        if is_param_pack && !matches!(inner, MangleType::PackExpansion(_)) {
            Ok(MangleType::PackExpansion(Box::new(inner)))
        } else {
            Ok(inner)
        }
    }

    fn type_expr_to_fn_template_mangle_inner(
        &mut self,
        texpr: &CxxTypeExpr,
        fn_tparams: &[CxxTemplateParam],
        ns: &[String],
        cur_class: Option<ClassId>,
        full_env: &TemplateSubstEnv,
    ) -> Result<MangleType, String> {
        match texpr {
            CxxTypeExpr::Auto => Ok(MangleType::Builtin(BuiltinType::Auto)),
            CxxTypeExpr::Builtin(b) => Ok(MangleType::Builtin(*b)),
            CxxTypeExpr::Const(i) => Ok(MangleType::Const(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::Ptr(i) => Ok(MangleType::Ptr(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::LValueRef(i) => Ok(MangleType::LValueRef(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::RValueRef(i) => Ok(MangleType::RValueRef(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::PackExpand(i) => Ok(MangleType::PackExpansion(Box::new(
                self.type_expr_to_fn_template_mangle_inner(i, fn_tparams, ns, cur_class, full_env)?,
            ))),
            CxxTypeExpr::Named(qn) => {
                if let Some(single) = qn.as_single_ident() {
                    if let Some((tp_idx, CxxTemplateParam::Type { .. })) = fn_tparams
                        .iter()
                        .enumerate()
                        .find(|(_, p)| p.name() == single)
                    {
                        return Ok(MangleType::TemplateParam(tp_idx as u32));
                    }
                }
                if let Some(dep) =
                    self.dependent_class_mangle_type(qn, fn_tparams, ns, cur_class, full_env)?
                {
                    return Ok(dep);
                }
                let concrete = self.resolve_type_expr(texpr, ns, cur_class, full_env)?;
                Ok(concrete.to_mangle_type(&self.classes))
            }
        }
    }

    /// Index of the function template's own parameter named `name`, with its kind.
    fn fn_tparam_index(fn_tparams: &[CxxTemplateParam], name: &str) -> Option<(u32, bool)> {
        fn_tparams
            .iter()
            .enumerate()
            .find(|(_, p)| p.name() == name)
            .map(|(i, p)| (i as u32, matches!(p, CxxTemplateParam::Type { .. })))
    }

    /// True when `texpr` names one of the function template's own parameters anywhere inside it.
    fn type_expr_mentions_fn_tparam(texpr: &CxxTypeExpr, fn_tparams: &[CxxTemplateParam]) -> bool {
        match texpr {
            CxxTypeExpr::Builtin(_) | CxxTypeExpr::Auto => false,
            CxxTypeExpr::Const(i)
            | CxxTypeExpr::Ptr(i)
            | CxxTypeExpr::LValueRef(i)
            | CxxTypeExpr::RValueRef(i)
            | CxxTypeExpr::PackExpand(i) => Self::type_expr_mentions_fn_tparam(i, fn_tparams),
            CxxTypeExpr::Named(qn) => {
                if let Some(single) = qn.as_single_ident() {
                    if Self::fn_tparam_index(fn_tparams, single).is_some() {
                        return true;
                    }
                }
                qn.segments.iter().any(|(_, targs)| {
                    targs.as_ref().is_some_and(|ta| {
                        ta.iter()
                            .any(|a| Self::targ_expr_mentions_fn_tparam(a, fn_tparams))
                    })
                })
            }
        }
    }

    fn targ_expr_mentions_fn_tparam(
        arg: &CxxTemplateArgExpr,
        fn_tparams: &[CxxTemplateParam],
    ) -> bool {
        match arg {
            CxxTemplateArgExpr::Type(te) => Self::type_expr_mentions_fn_tparam(te, fn_tparams),
            CxxTemplateArgExpr::Expr(CxxExpr::Name(qn)) => qn
                .as_single_ident()
                .is_some_and(|s| Self::fn_tparam_index(fn_tparams, s).is_some()),
            CxxTemplateArgExpr::Expr(_) => false,
            CxxTemplateArgExpr::PackExpand(inner) => {
                Self::targ_expr_mentions_fn_tparam(inner, fn_tparams)
            }
        }
    }

    /// Mangle a class template specialization whose arguments depend on the function template's
    /// own parameters (`const ns::Box<T, -5>&`), keeping `T` as `T_` / `S0_` and a bare non-type
    /// parameter as `XT0_E`, exactly as the Itanium ABI encodes the *declared* signature.
    /// Returns `Ok(None)` when the name is not dependent in a form this encoder handles, so the
    /// caller falls back to the concrete (instantiated) type.
    fn dependent_class_mangle_type(
        &mut self,
        qn: &CxxQualName,
        fn_tparams: &[CxxTemplateParam],
        ns: &[String],
        cur_class: Option<ClassId>,
        full_env: &TemplateSubstEnv,
    ) -> Result<Option<MangleType>, String> {
        let Some((last_name, Some(raw_targs))) = qn.segments.last() else {
            return Ok(None);
        };
        // Only the final segment may carry (dependent) template arguments.
        if qn.segments[..qn.segments.len() - 1]
            .iter()
            .any(|(_, ta)| ta.is_some())
        {
            return Ok(None);
        }
        if !raw_targs
            .iter()
            .any(|a| Self::targ_expr_mentions_fn_tparam(a, fn_tparams))
        {
            return Ok(None);
        }
        let Some(fq_cls) = self.resolve_class_group_fq(ns, qn, qn.segments.len()) else {
            return Ok(None);
        };
        let group = self.class_groups.get(&fq_cls).cloned().unwrap_or_default();
        let Some(primary_idx) = group
            .iter()
            .copied()
            .find(|&i| self.class_asts[i].spec_pattern.is_none())
        else {
            return Ok(None);
        };
        let primary_ns = self.class_asts[primary_idx].ns_path.clone();
        let primary_params = self.class_asts[primary_idx].tparams.clone();
        if raw_targs.len() > primary_params.len() || primary_params.iter().any(|p| p.is_pack()) {
            return Ok(None);
        }

        let mut margs = Vec::with_capacity(raw_targs.len());
        for (arg, param) in raw_targs.iter().zip(primary_params.iter()) {
            let bare_name = match arg {
                CxxTemplateArgExpr::Type(CxxTypeExpr::Named(aqn)) => aqn.as_single_ident(),
                CxxTemplateArgExpr::Expr(CxxExpr::Name(aqn)) => aqn.as_single_ident(),
                _ => None,
            };
            let bare_param = bare_name.and_then(|n| Self::fn_tparam_index(fn_tparams, n));
            let marg = match (arg, param, bare_param) {
                (_, CxxTemplateParam::NonType { .. }, Some((idx, false))) => {
                    MangleTemplateArg::TemplateParamExpr(idx)
                }
                (CxxTemplateArgExpr::Type(te), CxxTemplateParam::Type { .. }, _) => {
                    MangleTemplateArg::Type(self.type_expr_to_fn_template_mangle_inner(
                        te, fn_tparams, ns, cur_class, full_env,
                    )?)
                }
                (_, CxxTemplateParam::NonType { .. }, None)
                    if !Self::targ_expr_mentions_fn_tparam(arg, fn_tparams) =>
                {
                    let concrete = self.resolve_concrete_template_args(
                        std::slice::from_ref(arg),
                        Some(std::slice::from_ref(param)),
                        ns,
                        cur_class,
                        full_env,
                    )?;
                    match concrete.first() {
                        Some(c) => c.to_mangle_arg(&self.classes),
                        None => return Ok(None),
                    }
                }
                // Dependent expressions such as `N + 1` (`XplT0_Li1EE`) are not encoded here.
                _ => return Ok(None),
            };
            margs.push(marg);
        }

        let mut segs: Vec<NameSegment> = primary_ns
            .iter()
            .map(|s| NameSegment::ident(s.clone()))
            .collect();
        segs.push(NameSegment::ident_with_targs(last_name.clone(), margs));
        Ok(Some(MangleType::Named(segs)))
    }

    /// Instantiate or fetch a `FuncInstance` for `func_asts[ast_idx]`, queuing its body for HIR lowering.
    fn get_or_queue_func_instance(
        &mut self,
        ast_idx: usize,
        enclosing_class: Option<ClassId>,
        fn_targs: &[ConcreteTemplateArg],
    ) -> Result<FuncInstanceId, String> {
        let what = self.func_asts[ast_idx].name.clone();
        self.enter_instantiation(&what)?;
        let res = self.get_or_queue_func_instance_inner(ast_idx, enclosing_class, fn_targs);
        self.inst_nest_depth -= 1;
        res
    }

    fn get_or_queue_func_instance_inner(
        &mut self,
        ast_idx: usize,
        enclosing_class: Option<ClassId>,
        fn_targs: &[ConcreteTemplateArg],
    ) -> Result<FuncInstanceId, String> {
        let ast = self.func_asts[ast_idx].clone();

        // Merge enclosing class template bindings + function's own template bindings!
        let mut env = if let Some(cid) = enclosing_class {
            self.classes[cid.0 as usize].subst_env.clone()
        } else {
            TemplateSubstEnv::default()
        };

        // Fill any default template arguments on `ast.tparams`!
        let mut complete_fn_targs = fn_targs.to_vec();
        if !ast.tparams.is_empty() && complete_fn_targs.len() < ast.tparams.len() {
            for (tp, arg) in ast.tparams.iter().zip(complete_fn_targs.iter()) {
                Self::bind_single_tparam(&mut env, tp, arg);
            }
            for tp in &ast.tparams[complete_fn_targs.len()..] {
                match tp {
                    CxxTemplateParam::Type {
                        default: Some(def_ty),
                        ..
                    } => {
                        let t =
                            self.resolve_type_expr(def_ty, &ast.ns_path, enclosing_class, &env)?;
                        let ca = ConcreteTemplateArg::Type(t);
                        Self::bind_single_tparam(&mut env, tp, &ca);
                        complete_fn_targs.push(ca);
                    }
                    CxxTemplateParam::NonType {
                        ty: p_ty_e,
                        default: Some(def_e),
                        ..
                    } => {
                        let p_ty = self
                            .resolve_type_expr(p_ty_e, &ast.ns_path, enclosing_class, &env)
                            .unwrap_or(CxxType::i32_ty());
                        let bty = match p_ty.unqualified() {
                            CxxType::Builtin(b) => *b,
                            _ => BuiltinType::Int,
                        };
                        let locals = env.to_constexpr_locals();
                        let v = self
                            .eval_cxx_constexpr(
                                def_e,
                                &ast.ns_path,
                                enclosing_class,
                                &env,
                                &locals,
                            )?
                            .as_i128()?;
                        let ca = ConcreteTemplateArg::Int { ty: bty, val: v };
                        Self::bind_single_tparam(&mut env, tp, &ca);
                        complete_fn_targs.push(ca);
                    }
                    CxxTemplateParam::Type { is_pack: true, .. }
                    | CxxTemplateParam::NonType { is_pack: true, .. } => break,
                    _ => {
                        return Err(format!(
                            "missing template argument `{}` for function `{}`",
                            tp.name(),
                            ast.name
                        ));
                    }
                }
            }
        }
        if !ast.tparams.is_empty() {
            self.bind_template_params_with_packs(&ast.tparams, &complete_fn_targs, &mut env)?;
        }

        // Expand function parameters (including variadic parameter packs `Ts... xs`!).
        let mut param_cxx_tys = Vec::new();
        let mut expanded_param_names = Vec::new();
        for p in &ast.params {
            if p.is_pack {
                let pack_arity = self.determine_param_pack_arity(&p.ty, &env)?;
                let mut pack_var_names = Vec::with_capacity(pack_arity);
                for k in 0..pack_arity {
                    let sub_te = self.subst_type_pack_elem(&p.ty, k, &env);
                    let pty =
                        self.resolve_type_expr(&sub_te, &ast.ns_path, enclosing_class, &env)?;
                    let ename = format!("__pack_{}_{}", p.name, k);
                    param_cxx_tys.push(pty);
                    expanded_param_names.push(ename.clone());
                    pack_var_names.push(ename);
                }
                env.pack_vars.insert(p.name.clone(), pack_var_names);
            } else {
                let pty = self.resolve_type_expr(&p.ty, &ast.ns_path, enclosing_class, &env)?;
                param_cxx_tys.push(pty);
                expanded_param_names.push(p.name.clone());
            }
        }

        // Resolve return type (including `auto` return type deduction from body!).
        let ret_cxx_ty = if matches!(ast.ret_ty, CxxTypeExpr::Auto) {
            let body = ast
                .body
                .as_ref()
                .ok_or_else(|| format!("`auto` function `{}` requires a body", ast.name))?;
            self.deduce_auto_return_type(
                body,
                &expanded_param_names,
                &param_cxx_tys,
                &ast.ns_path,
                enclosing_class,
                &env,
            )?
        } else {
            self.resolve_type_expr(&ast.ret_ty, &ast.ns_path, enclosing_class, &env)?
        };

        // Build exact Itanium C++ ABI mangled name (plus `C2`/`D2` secondary alias for ctors/dtors)!
        let (mangled_name, secondary_alias_name) = self.mangle_cxx_func_instance(
            &ast,
            enclosing_class,
            &complete_fn_targs,
            &ret_cxx_ty,
            &param_cxx_tys,
            &env,
        )?;

        if let Some(&existing) = self.func_inst_by_key.get(&mangled_name) {
            // Upgrade declaration-only instance if this AST provides a concrete body!
            if !self.func_instances[existing.0 as usize].has_body && ast.body.is_some() {
                self.func_instances[existing.0 as usize].ast_idx = ast_idx;
                self.func_instances[existing.0 as usize].has_body = true;
                self.pending_func_queue.push(existing);
            }
            return Ok(existing);
        }

        let is_template_inst = !ast.tparams.is_empty()
            || enclosing_class
                .map(|cid| self.classes[cid.0 as usize].targs.is_some())
                .unwrap_or(false);

        let linkage = if ast.is_static {
            SymLinkage::Local
        } else if is_template_inst {
            SymLinkage::Weak
        } else {
            SymLinkage::Global
        };

        let has_this = enclosing_class.is_some() && !ast.is_static;
        let this_hir_ty = if let Some(cid) = enclosing_class.filter(|_| has_this) {
            let s_ty = self.classes[cid.0 as usize].hir_ty;
            Some(self.types.intern_ptr(s_ty))
        } else {
            None
        };

        let is_kernel = ast.exec_space == ExecSpace::GlobalKernel;
        let ret_abi = self.compute_ret_abi(&ret_cxx_ty);
        let mut param_abis = Vec::with_capacity(param_cxx_tys.len());
        for pty in &param_cxx_tys {
            param_abis.push(self.compute_param_abi(pty, is_kernel));
        }

        if is_template_inst && ast.body.is_some() {
            self.unique_template_insts.push(mangled_name.clone());
        }

        // A body that keeps requesting ever-new instances (`bad<N>` calling `bad<N + 1>`) never
        // recurses on the call stack (bodies are lowered from a worklist), so bound the chain here.
        let inst_depth = self.lowering_inst_depth.map_or(0, |d| d + 1);
        if inst_depth > MAX_TEMPLATE_INSTANTIATION_DEPTH {
            return Err(format!(
                "template instantiation depth exceeds maximum of {MAX_TEMPLATE_INSTANTIATION_DEPTH} while instantiating `{}`",
                ast.name
            ));
        }

        let fid = FuncInstanceId(self.func_instances.len() as u32);
        self.func_instances.push(FuncInstance {
            ast_idx,
            enclosing_class,
            mangled_name: mangled_name.clone(),
            secondary_alias_name,
            exec_space: ast.exec_space,
            has_explicit_exec_space: ast.has_explicit_exec_space,
            linkage,
            has_this,
            is_const_method: ast.is_const_method,
            ret_cxx_ty,
            param_cxx_tys,
            expanded_param_names,
            ret_abi,
            this_hir_ty,
            param_abis,
            subst_env: env,
            has_body: ast.body.is_some(),
            inst_depth,
        });
        self.func_inst_by_key.insert(mangled_name.clone(), fid);

        if ast.body.is_some() {
            self.pending_func_queue.push(fid);
        } else if !self.seen_externs.contains(&mangled_name) {
            self.seen_externs.insert(mangled_name.clone());
            let (hir_ret, hir_params) = self.build_hir_signature_types(fid);
            self.extern_funcs.push(HirExternFunc {
                name: mangled_name,
                exec_space: ast.exec_space,
                ret_ty: hir_ret,
                param_tys: hir_params,
                variadic: false,
            });
        }

        Ok(fid)
    }

    fn build_hir_signature_types(&mut self, fid: FuncInstanceId) -> (TypeId, Vec<TypeId>) {
        let fi = self.func_instances[fid.0 as usize].clone();
        let mut params = Vec::new();
        let ret_ty = match fi.ret_abi {
            RetAbi::Void => HirTypeTable::VOID,
            RetAbi::Scalar(t) => t,
            RetAbi::PackedStruct1 { .. } => HirTypeTable::U64,
            RetAbi::SretPtr { struct_ty } => {
                // Hidden indirect-result pointer parameter; the function also returns it.
                let pty = self.types.intern_ptr(struct_ty);
                params.push(pty);
                pty
            }
        };
        if let Some(this_ty) = fi.this_hir_ty {
            params.push(this_ty);
        }
        for pabi in &fi.param_abis {
            match *pabi {
                ParamAbi::Scalar(t) | ParamAbi::KernelByValStruct(t) => params.push(t),
                ParamAbi::PackedStruct1 { .. } => params.push(HirTypeTable::U64),
                ParamAbi::PackedStruct2 { .. } => {
                    params.push(HirTypeTable::U64);
                    params.push(HirTypeTable::U64);
                }
                ParamAbi::IndirectStruct { struct_ty } => {
                    params.push(self.types.intern_ptr(struct_ty));
                }
            }
        }
        (ret_ty, params)
    }

    fn determine_param_pack_arity(
        &self,
        ty: &CxxTypeExpr,
        env: &TemplateSubstEnv,
    ) -> Result<usize, String> {
        match ty {
            CxxTypeExpr::Named(qn) => {
                if let Some(s) = qn.as_single_ident() {
                    if let Some(ts) = env.type_packs.get(s) {
                        return Ok(ts.len());
                    }
                }
                Err("parameter pack does not reference a template type pack".to_string())
            }
            CxxTypeExpr::Const(i)
            | CxxTypeExpr::Ptr(i)
            | CxxTypeExpr::LValueRef(i)
            | CxxTypeExpr::RValueRef(i)
            | CxxTypeExpr::PackExpand(i) => self.determine_param_pack_arity(i, env),
            _ => Err("parameter pack does not reference a template type pack".to_string()),
        }
    }

    fn mangle_cxx_func_instance(
        &mut self,
        ast: &CxxFuncAst,
        enclosing_class: Option<ClassId>,
        complete_fn_targs: &[ConcreteTemplateArg],
        ret_cxx_ty: &CxxType,
        param_cxx_tys: &[CxxType],
        env: &TemplateSubstEnv,
    ) -> Result<(String, Option<String>), String> {
        let mut prefix_segs: Vec<NameSegment> = if let Some(cid) = enclosing_class {
            self.classes[cid.0 as usize].mangle_segments(&self.classes)
        } else {
            ast.ns_path
                .iter()
                .map(|s| NameSegment::ident(s.clone()))
                .collect()
        };

        // Pack function template arguments into `MangleTemplateArg` (wrapping variadic pack args in `J...E`)!
        let fn_mangle_targs: Option<Vec<MangleTemplateArg>> = if !ast.tparams.is_empty() {
            let mut margs = Vec::new();
            let mut ai = 0usize;
            for (pi, tp) in ast.tparams.iter().enumerate() {
                if tp.is_pack() {
                    let rem = ast.tparams.len() - 1 - pi;
                    let pack_end = complete_fn_targs.len() - rem;
                    let pack_items: Vec<MangleTemplateArg> = complete_fn_targs[ai..pack_end]
                        .iter()
                        .map(|a| a.to_mangle_arg(&self.classes))
                        .collect();
                    margs.push(MangleTemplateArg::Pack(pack_items));
                    ai = pack_end;
                } else {
                    margs.push(complete_fn_targs[ai].to_mangle_arg(&self.classes));
                    ai += 1;
                }
            }
            Some(margs)
        } else {
            None
        };

        let (m_ret_ty, m_param_tys) = if !ast.tparams.is_empty() {
            let r = self.type_expr_to_fn_template_mangle_type(
                &ast.ret_ty,
                &ast.tparams,
                false,
                &ast.ns_path,
                enclosing_class,
                env,
            )?;
            let mut ps = Vec::with_capacity(ast.params.len());
            for p in &ast.params {
                ps.push(self.type_expr_to_fn_template_mangle_type(
                    &p.ty,
                    &ast.tparams,
                    p.is_pack,
                    &ast.ns_path,
                    enclosing_class,
                    env,
                )?);
            }
            (Some(r), ps)
        } else {
            let ps: Vec<MangleType> = param_cxx_tys
                .iter()
                .map(|t| t.to_mangle_type(&self.classes))
                .collect();
            (Some(ret_cxx_ty.to_mangle_type(&self.classes)), ps)
        };

        let make_decl = |last_seg: NameSegment| MangleFuncDecl {
            linkage: ast.linkage,
            path: {
                let mut p = prefix_segs.clone();
                p.push(last_seg);
                p
            },
            is_const_method: ast.is_const_method,
            is_volatile_method: false,
            ret_ty: m_ret_ty.clone(),
            param_tys: m_param_tys.clone(),
        };

        match &ast.special {
            FuncSpecialKind::Constructor { .. } => {
                let mut seg1 = NameSegment::ctor(CtorVariant::Complete);
                seg1.template_args = fn_mangle_targs.clone();
                let mut seg2 = NameSegment::ctor(CtorVariant::Base);
                seg2.template_args = fn_mangle_targs;
                let c1 = mangle_function(&make_decl(seg1));
                let c2 = mangle_function(&make_decl(seg2));
                Ok((c1, Some(c2)))
            }
            FuncSpecialKind::Destructor => {
                let d1 = mangle_function(&make_decl(NameSegment::dtor(DtorVariant::Complete)));
                let d2 = mangle_function(&make_decl(NameSegment::dtor(DtorVariant::Base)));
                Ok((d1, Some(d2)))
            }
            FuncSpecialKind::Operator(opk) => {
                let mut seg = NameSegment::operator(*opk);
                seg.template_args = fn_mangle_targs;
                let m = mangle_function(&make_decl(seg));
                Ok((m, None))
            }
            FuncSpecialKind::Normal => {
                prefix_segs.push(NameSegment {
                    name: crate::itanium_mangle::UnqualifiedName::Identifier(ast.name.clone()),
                    template_args: fn_mangle_targs,
                });
                let m = mangle_function(&MangleFuncDecl {
                    linkage: ast.linkage,
                    path: prefix_segs,
                    is_const_method: ast.is_const_method,
                    is_volatile_method: false,
                    ret_ty: m_ret_ty,
                    param_tys: m_param_tys,
                });
                Ok((m, None))
            }
        }
    }

    // --- `auto` Return Type Deduction ---

    fn deduce_auto_return_type(
        &mut self,
        stmts: &[CxxStmt],
        param_names: &[String],
        param_tys: &[CxxType],
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<CxxType, String> {
        let mut local_tys: HashMap<String, CxxType> = HashMap::new();
        if let Some(cid) = cur_class {
            let fields = self.classes[cid.0 as usize].fields.clone();
            for (fname, fty, _) in fields {
                local_tys.insert(fname, fty);
            }
        }
        for (pname, pty) in param_names.iter().zip(param_tys.iter()) {
            local_tys.insert(pname.clone(), pty.decay());
        }
        if let Some(deduced) =
            self.deduce_return_in_stmts(stmts, &mut local_tys, ns, cur_class, env)?
        {
            Ok(deduced)
        } else {
            Ok(CxxType::void())
        }
    }

    fn deduce_return_in_stmts(
        &mut self,
        stmts: &[CxxStmt],
        local_tys: &mut HashMap<String, CxxType>,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<Option<CxxType>, String> {
        for st in stmts {
            match st {
                CxxStmt::Return(None) => return Ok(Some(CxxType::void())),
                CxxStmt::Return(Some(e)) => {
                    let t = self.infer_expr_type_light(e, local_tys, ns, cur_class, env)?;
                    return Ok(Some(t.decay()));
                }
                CxxStmt::VarDecl { ty, name, init, .. } => {
                    let vty = if matches!(ty, CxxTypeExpr::Auto) {
                        match init {
                            VarInit::Copy(e) => {
                                self.infer_expr_type_light(e, local_tys, ns, cur_class, env)?
                                    .decay()
                            }
                            _ => CxxType::i32_ty(),
                        }
                    } else {
                        self.resolve_type_expr(ty, ns, cur_class, env)
                            .unwrap_or_else(|_| CxxType::i32_ty())
                            .decay()
                    };
                    local_tys.insert(name.clone(), vty);
                }
                CxxStmt::Block(inner) => {
                    let mut sub = local_tys.clone();
                    if let Some(r) =
                        self.deduce_return_in_stmts(inner, &mut sub, ns, cur_class, env)?
                    {
                        return Ok(Some(r));
                    }
                }
                CxxStmt::If {
                    is_constexpr,
                    cond,
                    then_branch,
                    else_branch,
                } => {
                    if *is_constexpr {
                        let locals = env.to_constexpr_locals();
                        let take_then = self
                            .eval_cxx_constexpr(cond, ns, cur_class, env, &locals)?
                            .as_bool()?;
                        if take_then {
                            let mut sub = local_tys.clone();
                            if let Some(r) = self.deduce_return_in_stmts(
                                std::slice::from_ref(then_branch.as_ref()),
                                &mut sub,
                                ns,
                                cur_class,
                                env,
                            )? {
                                return Ok(Some(r));
                            }
                        } else if let Some(eb) = else_branch {
                            let mut sub = local_tys.clone();
                            if let Some(r) = self.deduce_return_in_stmts(
                                std::slice::from_ref(eb.as_ref()),
                                &mut sub,
                                ns,
                                cur_class,
                                env,
                            )? {
                                return Ok(Some(r));
                            }
                        }
                    } else {
                        let mut sub = local_tys.clone();
                        if let Some(r) = self.deduce_return_in_stmts(
                            std::slice::from_ref(then_branch.as_ref()),
                            &mut sub,
                            ns,
                            cur_class,
                            env,
                        )? {
                            return Ok(Some(r));
                        }
                        if let Some(eb) = else_branch {
                            let mut sub2 = local_tys.clone();
                            if let Some(r) = self.deduce_return_in_stmts(
                                std::slice::from_ref(eb.as_ref()),
                                &mut sub2,
                                ns,
                                cur_class,
                                env,
                            )? {
                                return Ok(Some(r));
                            }
                        }
                    }
                }
                CxxStmt::While { body, .. } | CxxStmt::For { body, .. } => {
                    let mut sub = local_tys.clone();
                    if let Some(r) = self.deduce_return_in_stmts(
                        std::slice::from_ref(body.as_ref()),
                        &mut sub,
                        ns,
                        cur_class,
                        env,
                    )? {
                        return Ok(Some(r));
                    }
                }
                _ => {}
            }
        }
        Ok(None)
    }

    fn infer_expr_type_light(
        &mut self,
        expr: &CxxExpr,
        local_tys: &HashMap<String, CxxType>,
        ns: &[String],
        cur_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Result<CxxType, String> {
        match expr {
            CxxExpr::IntLit { builtin, .. } => Ok(CxxType::Builtin(*builtin)),
            CxxExpr::FloatLit(_) => Ok(CxxType::Builtin(BuiltinType::Float)),
            CxxExpr::BoolLit(_) => Ok(CxxType::bool_ty()),
            CxxExpr::CharLit(_) => Ok(CxxType::Builtin(BuiltinType::Char)),
            CxxExpr::StringLit(_) => Ok(CxxType::Ptr(Box::new(CxxType::Const(Box::new(
                CxxType::Builtin(BuiltinType::Char),
            ))))),
            CxxExpr::Nullptr => Ok(CxxType::Builtin(BuiltinType::Nullptr)),
            CxxExpr::SizeofPack(_) | CxxExpr::SizeofType(_) | CxxExpr::SizeofExpr(_) => {
                Ok(CxxType::Builtin(BuiltinType::ULong))
            }
            CxxExpr::Cast { ty, .. } | CxxExpr::Construct { ty, .. } => {
                self.resolve_type_expr(ty, ns, cur_class, env)
            }
            CxxExpr::Name(qn) => {
                if let Some(s) = qn.as_single_ident() {
                    if let Some(t) = local_tys.get(s) {
                        return Ok(t.clone());
                    }
                    if let Some(&(bty, _)) = env.nttps.get(s) {
                        return Ok(CxxType::Builtin(bty));
                    }
                    if let Some(cid) = cur_class {
                        if let Some((t, _)) = self.classes[cid.0 as usize].static_consts.get(s) {
                            return Ok(t.clone());
                        }
                    }
                }
                if qn.segments.len() >= 2 {
                    let prefix_len = qn.segments.len() - 1;
                    if let Some(fq_cls) = self.resolve_class_group_fq(ns, qn, prefix_len) {
                        let raw_targs = qn.segments[prefix_len - 1].1.as_deref();
                        let cid = self.instantiate_or_get_class(
                            &fq_cls,
                            raw_targs,
                            ns,
                            cur_class,
                            env,
                        )?;
                        let member = &qn.segments.last().unwrap().0;
                        if let Some((t, _)) =
                            self.classes[cid.0 as usize].static_consts.get(member)
                        {
                            return Ok(t.clone());
                        }
                    }
                }
                Ok(CxxType::i32_ty())
            }
            CxxExpr::Unary { op, expr: e } => {
                let inner = self.infer_expr_type_light(e, local_tys, ns, cur_class, env)?;
                match op {
                    UnaryOp::LogNot => Ok(CxxType::bool_ty()),
                    UnaryOp::Deref => match inner.non_ref().unqualified() {
                        CxxType::Ptr(p) => Ok((**p).clone()),
                        _ => Ok(inner),
                    },
                    UnaryOp::AddrOf => Ok(CxxType::Ptr(Box::new(inner.non_ref().clone()))),
                    _ => Ok(inner),
                }
            }
            CxxExpr::Binary { op, lhs, rhs } => {
                if matches!(
                    op,
                    BinOp::Eq
                        | BinOp::Ne
                        | BinOp::Lt
                        | BinOp::Le
                        | BinOp::Gt
                        | BinOp::Ge
                        | BinOp::LogAnd
                        | BinOp::LogOr
                ) {
                    return Ok(CxxType::bool_ty());
                }
                let lt = self.infer_expr_type_light(lhs, local_tys, ns, cur_class, env)?;
                let rt = self.infer_expr_type_light(rhs, local_tys, ns, cur_class, env)?;
                Ok(common_cxx_numeric_type(&lt, &rt))
            }
            CxxExpr::Ternary { then_e, else_e, .. } => {
                let lt = self.infer_expr_type_light(then_e, local_tys, ns, cur_class, env)?;
                let rt = self.infer_expr_type_light(else_e, local_tys, ns, cur_class, env)?;
                Ok(common_cxx_numeric_type(&lt, &rt))
            }
            CxxExpr::Fold {
                op, lhs, rhs, ..
            } => {
                if matches!(op, BinOp::LogAnd | BinOp::LogOr) {
                    return Ok(CxxType::bool_ty());
                }
                let elems = if let Some(r) = rhs {
                    if Self::expr_mentions_pack(lhs, env) {
                        let mut v = self.expand_pack_pattern_expr(lhs, env)?;
                        v.push((**r).clone());
                        v
                    } else {
                        let mut v = vec![(**lhs).clone()];
                        v.extend(self.expand_pack_pattern_expr(r, env)?);
                        v
                    }
                } else {
                    self.expand_pack_pattern_expr(lhs, env)?
                };
                if elems.is_empty() {
                    return Ok(CxxType::i32_ty());
                }
                let mut acc =
                    self.infer_expr_type_light(&elems[0], local_tys, ns, cur_class, env)?;
                for e in &elems[1..] {
                    let t = self.infer_expr_type_light(e, local_tys, ns, cur_class, env)?;
                    acc = common_cxx_numeric_type(&acc, &t);
                }
                Ok(acc)
            }
            CxxExpr::Call { callee, args } => {
                let exp_args = self.expand_call_args(args, env)?;
                let mut arg_tys = Vec::with_capacity(exp_args.len());
                for a in &exp_args {
                    arg_tys.push(self.infer_expr_type_light(a, local_tys, ns, cur_class, env)?);
                }
                if let CxxExpr::Name(qn) = callee.as_ref() {
                    if let Ok(fid) = self.resolve_free_or_static_call_constexpr(
                        qn, &arg_tys, ns, cur_class, env,
                    ) {
                        return Ok(self.func_instances[fid.0 as usize].ret_cxx_ty.clone());
                    }
                }
                Ok(CxxType::i32_ty())
            }
            _ => Ok(CxxType::i32_ty()),
        }
    }

    // --- Function & Method Overload + Template Deduction ---

    fn conversion_cost(&self, from_ty: &CxxType, from_is_lval: bool, to_ty: &CxxType) -> Option<u32> {
        let from_d = from_ty.decay();
        let to_d = to_ty.decay();

        // Reference parameter binding rules (`T&`, `const T&`, `T&&`)
        if let CxxType::LValueRef(inner_to) = to_ty {
            let to_is_const = inner_to.is_const_qualified();
            let target_base = inner_to.unqualified();
            if !to_is_const {
                // Non-const `T&` requires an lvalue of exact (non-const) type `T`!
                if !from_is_lval || from_ty.non_ref().is_const_qualified() {
                    return None;
                }
                return (&from_d == target_base).then_some(0);
            } else {
                // `const T&` binds to lvalue or rvalue of `T` (cost 0 on exact type, cost 3 on convertible scalar)
                if &from_d == target_base {
                    return Some(if from_is_lval { 0 } else { 1 });
                }
                if is_numeric_cxx(&from_d) && is_numeric_cxx(target_base) {
                    return Some(3);
                }
                return None;
            }
        }
        if let CxxType::RValueRef(inner_to) = to_ty {
            let target_base = inner_to.unqualified();
            if &from_d == target_base {
                return Some(if !from_is_lval { 0 } else { 1 });
            }
            return None;
        }

        // By-value parameter matching
        if from_d == to_d {
            return Some(0);
        }

        // Pointer conversions (`nullptr` -> `T*`, `T*` -> `const T*`, `T*` -> `void*`)
        if let CxxType::Ptr(to_inner) = &to_d {
            if matches!(from_d, CxxType::Builtin(BuiltinType::Nullptr)) {
                return Some(1);
            }
            if let CxxType::Ptr(from_inner) = &from_d {
                if from_inner.unqualified() == to_inner.unqualified() && to_inner.is_const_qualified()
                {
                    return Some(1);
                }
                if to_inner.is_void() {
                    return Some(2);
                }
            }
            return None;
        }

        // Numeric promotions & standard conversions
        if is_numeric_cxx(&from_d) && is_numeric_cxx(&to_d) {
            if !from_d.is_float() && !to_d.is_float() {
                return Some(2);
            }
            return Some(3);
        }

        None
    }

    fn resolve_free_or_static_call_constexpr(
        &mut self,
        qn: &CxxQualName,
        arg_tys: &[CxxType],
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<FuncInstanceId, String> {
        let lval_flags = vec![true; arg_tys.len()];
        self.resolve_free_or_static_call(
            qn,
            arg_tys,
            &lval_flags,
            caller_ns,
            caller_class,
            caller_env,
        )
    }

    fn resolve_free_or_static_call(
        &mut self,
        qn: &CxxQualName,
        arg_tys: &[CxxType],
        arg_is_lval: &[bool],
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<FuncInstanceId, String> {
        // Check `Class<...>::static_method(...)` first!
        if qn.segments.len() >= 2 {
            let prefix_len = qn.segments.len() - 1;
            if let Some(fq_cls) = self.resolve_class_group_fq(caller_ns, qn, prefix_len) {
                let raw_cls_targs = qn.segments[prefix_len - 1].1.as_deref();
                let cid = self.instantiate_or_get_class(
                    &fq_cls,
                    raw_cls_targs,
                    caller_ns,
                    caller_class,
                    caller_env,
                )?;
                let (mname, m_targs) = &qn.segments[prefix_len];
                return self.resolve_method_call(
                    cid,
                    mname,
                    m_targs.as_deref(),
                    arg_tys,
                    true,
                    caller_ns,
                    caller_class,
                    caller_env,
                );
            }
        }

        let (fn_short, explicit_raw_targs) = qn.segments.last().unwrap();
        let req_ns_prefix: Option<Vec<String>> = if qn.segments.len() > 1 {
            Some(
                qn.segments[..qn.segments.len() - 1]
                    .iter()
                    .map(|(s, _)| s.clone())
                    .collect(),
            )
        } else if qn.global_root {
            Some(Vec::new())
        } else {
            None
        };

        let candidate_indices: Vec<usize> = self
            .func_by_short_name
            .get(fn_short)
            .cloned()
            .unwrap_or_default();

        let allowed_namespaces: Vec<Vec<String>> = if let Some(req) = req_ns_prefix {
            if qn.global_root {
                vec![req]
            } else {
                let mut v = Vec::new();
                for pfx in self.search_namespaces(caller_ns) {
                    let mut combined = pfx;
                    combined.extend(req.iter().cloned());
                    v.push(combined);
                }
                v
            }
        } else {
            self.search_namespaces(caller_ns)
        };

        let best = self.pick_best_overload(
            &candidate_indices,
            None,
            Some(&allowed_namespaces),
            explicit_raw_targs.as_deref(),
            arg_tys,
            arg_is_lval,
            true,
            caller_ns,
            caller_class,
            caller_env,
        )?;
        Ok(best)
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_method_call(
        &mut self,
        cid: ClassId,
        method_name: &str,
        explicit_raw_targs: Option<&[CxxTemplateArgExpr]>,
        arg_tys: &[CxxType],
        obj_allows_nonconst: bool,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<FuncInstanceId, String> {
        let method_ids = self.classes[cid.0 as usize].method_ast_ids.clone();
        let filtered: Vec<usize> = method_ids
            .into_iter()
            .filter(|&mid| {
                let m = &self.func_asts[mid];
                m.name == method_name
                    && !matches!(
                        m.special,
                        FuncSpecialKind::Constructor { .. } | FuncSpecialKind::Destructor
                    )
                    && (obj_allows_nonconst || m.is_const_method || m.is_static)
            })
            .collect();
        let lvals = vec![true; arg_tys.len()];
        self.pick_best_overload(
            &filtered,
            Some(cid),
            None,
            explicit_raw_targs,
            arg_tys,
            &lvals,
            obj_allows_nonconst,
            caller_ns,
            caller_class,
            caller_env,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_constructor_call(
        &mut self,
        cid: ClassId,
        arg_tys: &[CxxType],
        arg_is_lval: &[bool],
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<Option<FuncInstanceId>, String> {
        let method_ids = self.classes[cid.0 as usize].method_ast_ids.clone();
        let ctors: Vec<usize> = method_ids
            .into_iter()
            .filter(|&mid| matches!(self.func_asts[mid].special, FuncSpecialKind::Constructor { .. }))
            .collect();
        if ctors.is_empty() {
            return Ok(None);
        }
        let fid = self.pick_best_overload(
            &ctors,
            Some(cid),
            None,
            None,
            arg_tys,
            arg_is_lval,
            true,
            caller_ns,
            caller_class,
            caller_env,
        )?;
        Ok(Some(fid))
    }

    #[allow(clippy::too_many_arguments)]
    fn pick_best_overload(
        &mut self,
        candidates: &[usize],
        enclosing_class: Option<ClassId>,
        allowed_ns: Option<&[Vec<String>]>,
        explicit_raw_targs: Option<&[CxxTemplateArgExpr]>,
        arg_tys: &[CxxType],
        arg_is_lval: &[bool],
        _obj_allows_nonconst: bool,
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Result<FuncInstanceId, String> {
        // Score tuple: `(total_conv_cost, is_template_penalty, has_no_body_penalty)`
        let mut best: Option<((u32, u8, u8), usize, Vec<ConcreteTemplateArg>)> = None;

        for &ast_idx in candidates {
            let ast = self.func_asts[ast_idx].clone();
            if enclosing_class.is_none() && ast.enclosing_class.is_some() {
                continue;
            }
            if let Some(ns_list) = allowed_ns {
                if !ns_list.iter().any(|n| n == &ast.ns_path) {
                    continue;
                }
            }

            if ast.tparams.is_empty() && explicit_raw_targs.is_some() {
                continue;
            }

            // Deduce or resolve function template arguments if `!ast.tparams.is_empty()`!
            let concrete_targs = if !ast.tparams.is_empty() {
                let Some(deduced) = self.try_deduce_func_template_args(
                    &ast,
                    enclosing_class,
                    explicit_raw_targs,
                    arg_tys,
                    caller_ns,
                    caller_class,
                    caller_env,
                ) else {
                    continue;
                };
                deduced
            } else {
                Vec::new()
            };

            // Build temporary env to resolve concrete parameter types for scoring!
            let mut env = if let Some(cid) = enclosing_class {
                self.classes[cid.0 as usize].subst_env.clone()
            } else {
                TemplateSubstEnv::default()
            };
            if !ast.tparams.is_empty()
                && self
                    .bind_template_params_with_packs(&ast.tparams, &concrete_targs, &mut env)
                    .is_err()
            {
                continue;
            }

            let mut exp_param_tys = Vec::new();
            let mut ok_params = true;
            for p in &ast.params {
                if p.is_pack {
                    let Ok(arity) = self.determine_param_pack_arity(&p.ty, &env) else {
                        ok_params = false;
                        break;
                    };
                    for k in 0..arity {
                        let sub = self.subst_type_pack_elem(&p.ty, k, &env);
                        let Ok(t) =
                            self.resolve_type_expr(&sub, &ast.ns_path, enclosing_class, &env)
                        else {
                            ok_params = false;
                            break;
                        };
                        exp_param_tys.push(t);
                    }
                } else {
                    let Ok(t) =
                        self.resolve_type_expr(&p.ty, &ast.ns_path, enclosing_class, &env)
                    else {
                        ok_params = false;
                        break;
                    };
                    exp_param_tys.push(t);
                }
            }
            if !ok_params || exp_param_tys.len() != arg_tys.len() {
                continue;
            }

            let mut total_cost = 0u32;
            let mut viable = true;
            for (i, (aty, pty)) in arg_tys.iter().zip(exp_param_tys.iter()).enumerate() {
                let is_lv = arg_is_lval.get(i).copied().unwrap_or(false);
                if let Some(c) = self.conversion_cost(aty, is_lv, pty) {
                    total_cost += c;
                } else {
                    viable = false;
                    break;
                }
            }
            if !viable {
                continue;
            }

            let tmpl_penalty = u8::from(!ast.tparams.is_empty());
            let body_penalty = u8::from(ast.body.is_none());
            let key = (total_cost, tmpl_penalty, body_penalty);
            if best.as_ref().map_or(true, |(bk, _, _)| key < *bk) {
                best = Some((key, ast_idx, concrete_targs));
            }
        }

        let Some((_, best_idx, best_targs)) = best else {
            let sample_name = candidates
                .first()
                .map(|&i| self.func_asts[i].name.as_str())
                .unwrap_or("<unknown>");
            return Err(format!(
                "no matching C++ function overload for `{sample_name}` with {} arguments",
                arg_tys.len()
            ));
        };

        if !self.func_asts[best_idx].tparams.is_empty() {
            self.total_template_calls += 1;
        }
        self.get_or_queue_func_instance(best_idx, enclosing_class, &best_targs)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_deduce_func_template_args(
        &mut self,
        ast: &CxxFuncAst,
        enclosing_class: Option<ClassId>,
        explicit_raw_targs: Option<&[CxxTemplateArgExpr]>,
        arg_tys: &[CxxType],
        caller_ns: &[String],
        caller_class: Option<ClassId>,
        caller_env: &TemplateSubstEnv,
    ) -> Option<Vec<ConcreteTemplateArg>> {
        let explicit_concrete = if let Some(raw) = explicit_raw_targs {
            self.resolve_concrete_template_args(
                raw,
                Some(&ast.tparams),
                caller_ns,
                caller_class,
                caller_env,
            )
            .ok()?
        } else {
            Vec::new()
        };

        let mut env = if let Some(cid) = enclosing_class {
            self.classes[cid.0 as usize].subst_env.clone()
        } else {
            TemplateSubstEnv::default()
        };

        // Pre-bind any explicitly supplied template arguments!
        let mut exp_i = 0usize;
        for (pi, tp) in ast.tparams.iter().enumerate() {
            if exp_i >= explicit_concrete.len() {
                break;
            }
            if tp.is_pack() {
                let rem = ast.tparams.len() - 1 - pi;
                if explicit_concrete.len() >= exp_i + rem {
                    let pack_end = explicit_concrete.len() - rem;
                    if let CxxTemplateParam::Type { name, .. } = tp {
                        let mut ts = Vec::new();
                        for item in &explicit_concrete[exp_i..pack_end] {
                            if let ConcreteTemplateArg::Type(t) = item {
                                ts.push(t.clone());
                            }
                        }
                        env.type_packs.insert(name.clone(), ts);
                        exp_i = pack_end;
                    }
                }
            } else {
                Self::bind_single_tparam(&mut env, tp, &explicit_concrete[exp_i]);
                exp_i += 1;
            }
        }

        // Deduce remaining template arguments from `(ast.params, arg_tys)`!
        let mut call_i = 0usize;
        for (pi, pdecl) in ast.params.iter().enumerate() {
            if pdecl.is_pack {
                let rem_params = ast.params.len() - 1 - pi;
                if arg_tys.len() < call_i + rem_params {
                    return None;
                }
                let pack_end = arg_tys.len() - rem_params;
                let slice = &arg_tys[call_i..pack_end];
                if let Some(pack_tp_name) = Self::find_type_pack_name_in_param(&pdecl.ty, &ast.tparams)
                {
                    if !env.type_packs.contains_key(&pack_tp_name) {
                        let mut deduced_pack = Vec::with_capacity(slice.len());
                        for actual_arg in slice {
                            let mut tmp = TemplateSubstEnv::default();
                            let single_tp = vec![CxxTemplateParam::Type {
                                name: pack_tp_name.clone(),
                                is_pack: false,
                                default: None,
                            }];
                            let stripped_pat = strip_ref_const_for_deduction(&pdecl.ty, actual_arg);
                            let _ = self.unify_type_pattern(
                                &ast.ns_path,
                                &single_tp,
                                &stripped_pat.0,
                                &stripped_pat.1,
                                &mut tmp,
                            );
                            deduced_pack.push(
                                tmp.types
                                    .remove(&pack_tp_name)
                                    .unwrap_or_else(|| actual_arg.decay()),
                            );
                        }
                        env.type_packs.insert(pack_tp_name, deduced_pack);
                    }
                }
                call_i = pack_end;
            } else {
                if call_i >= arg_tys.len() {
                    return None;
                }
                self.deduce_single_param_type(
                    &ast.ns_path,
                    &ast.tparams,
                    &pdecl.ty,
                    &arg_tys[call_i],
                    &mut env,
                );
                call_i += 1;
            }
        }

        // Assemble complete `Vec<ConcreteTemplateArg>` across `ast.tparams` (using defaults where needed)!
        let mut out = Vec::new();
        for tp in &ast.tparams {
            match tp {
                CxxTemplateParam::Type {
                    name,
                    is_pack: true,
                    ..
                } => {
                    let ts = env.type_packs.get(name).cloned().unwrap_or_default();
                    for t in ts {
                        out.push(ConcreteTemplateArg::Type(t));
                    }
                }
                CxxTemplateParam::NonType {
                    name,
                    is_pack: true,
                    ..
                } => {
                    let ns = env.nttp_packs.get(name).cloned().unwrap_or_default();
                    for (bty, v) in ns {
                        out.push(ConcreteTemplateArg::Int { ty: bty, val: v });
                    }
                }
                CxxTemplateParam::Type {
                    name,
                    is_pack: false,
                    default,
                } => {
                    if let Some(t) = env.types.get(name).cloned() {
                        out.push(ConcreteTemplateArg::Type(t));
                    } else if let Some(def_ty) = default {
                        let t = self
                            .resolve_type_expr(def_ty, &ast.ns_path, enclosing_class, &env)
                            .ok()?;
                        env.types.insert(name.clone(), t.clone());
                        out.push(ConcreteTemplateArg::Type(t));
                    } else {
                        return None;
                    }
                }
                CxxTemplateParam::NonType {
                    name,
                    ty: p_ty_e,
                    is_pack: false,
                    default,
                } => {
                    if let Some(&(bty, val)) = env.nttps.get(name) {
                        out.push(ConcreteTemplateArg::Int { ty: bty, val });
                    } else if let Some(def_e) = default {
                        let p_ty = self
                            .resolve_type_expr(p_ty_e, &ast.ns_path, enclosing_class, &env)
                            .unwrap_or_else(|_| CxxType::i32_ty());
                        let bty = match p_ty.unqualified() {
                            CxxType::Builtin(b) => *b,
                            _ => BuiltinType::Int,
                        };
                        let locals = env.to_constexpr_locals();
                        let val = self
                            .eval_cxx_constexpr(def_e, &ast.ns_path, enclosing_class, &env, &locals)
                            .ok()?
                            .as_i128()
                            .ok()?;
                        env.nttps.insert(name.clone(), (bty, val));
                        out.push(ConcreteTemplateArg::Int { ty: bty, val });
                    } else {
                        return None;
                    }
                }
            }
        }
        Some(out)
    }

    fn find_type_pack_name_in_param(
        ty: &CxxTypeExpr,
        tparams: &[CxxTemplateParam],
    ) -> Option<String> {
        match ty {
            CxxTypeExpr::Named(qn) => {
                let s = qn.as_single_ident()?;
                tparams
                    .iter()
                    .any(|p| p.name() == s && p.is_pack())
                    .then(|| s.to_string())
            }
            CxxTypeExpr::Const(i)
            | CxxTypeExpr::Ptr(i)
            | CxxTypeExpr::LValueRef(i)
            | CxxTypeExpr::RValueRef(i)
            | CxxTypeExpr::PackExpand(i) => Self::find_type_pack_name_in_param(i, tparams),
            _ => None,
        }
    }

    fn deduce_single_param_type(
        &self,
        fn_ns: &[String],
        tparams: &[CxxTemplateParam],
        param_pat: &CxxTypeExpr,
        arg_ty: &CxxType,
        env: &mut TemplateSubstEnv,
    ) {
        let (pat, act) = strip_ref_const_for_deduction(param_pat, arg_ty);
        let _ = self.unify_type_pattern(fn_ns, tparams, &pat, &act, env);
    }
}

/// One side of a pattern-vs-pattern unification during partial ordering: the namespace its
/// names are looked up in and the template parameters that are variables on that side.
struct PatternSide<'p> {
    ns: &'p [String],
    tparams: &'p [CxxTemplateParam],
}

impl<'p> PatternSide<'p> {
    /// The template parameter `arg` names when it is a bare identifier (`T` or `N`), parsed
    /// either as a type or as an expression.
    fn param_named_by(&self, arg: &CxxTemplateArgExpr) -> Option<&'p CxxTemplateParam> {
        let name = match arg {
            CxxTemplateArgExpr::Type(CxxTypeExpr::Named(qn)) => qn.as_single_ident(),
            CxxTemplateArgExpr::Expr(CxxExpr::Name(qn)) => qn.as_single_ident(),
            _ => None,
        }?;
        self.tparams.iter().find(|tp| tp.name() == name)
    }
}

/// A bare identifier is parsed as `Type(Named(X))` or `Expr(Name(X))` depending on context;
/// fold both spellings into one so repeated bindings of the same parameter compare equal.
fn canonical_pattern_arg(arg: &CxxTemplateArgExpr) -> CxxTemplateArgExpr {
    match arg {
        CxxTemplateArgExpr::Expr(CxxExpr::Name(qn)) if qn.as_single_ident().is_some() => {
            CxxTemplateArgExpr::Type(CxxTypeExpr::Named(qn.clone()))
        }
        other => other.clone(),
    }
}

fn pattern_literal_value(e: &CxxExpr) -> Option<i128> {
    match e {
        CxxExpr::IntLit { val, .. } => Some(*val),
        CxxExpr::BoolLit(b) => Some(i128::from(*b)),
        CxxExpr::CharLit(c) => Some(i128::from(*c)),
        CxxExpr::Unary {
            op: UnaryOp::Neg,
            expr,
        } => pattern_literal_value(expr).map(|v| -v),
        _ => None,
    }
}

fn strip_ref_const_for_deduction(pat: &CxxTypeExpr, arg: &CxxType) -> (CxxTypeExpr, CxxType) {
    // Per C++ `[temp.deduct.call]`: if parameter is `T`, `const T`, `T&`, `const T&`, `T&&`,
    // strip reference & outer `const` when deducing `T` against `arg.decay()`!
    let p_noref = match pat {
        CxxTypeExpr::LValueRef(i) | CxxTypeExpr::RValueRef(i) => i.as_ref(),
        other => other,
    };
    let p_unqual = match p_noref {
        CxxTypeExpr::Const(i) => i.as_ref().clone(),
        other => other.clone(),
    };
    (p_unqual, arg.decay())
}

fn is_numeric_cxx(ty: &CxxType) -> bool {
    matches!(
        ty.non_ref().unqualified(),
        CxxType::Builtin(b) if !matches!(b, BuiltinType::Void | BuiltinType::Nullptr)
    )
}

fn common_cxx_numeric_type(a: &CxxType, b: &CxxType) -> CxxType {
    let ad = a.decay();
    let bd = b.decay();
    if ad.is_float() || bd.is_float() {
        return CxxType::Builtin(BuiltinType::Float);
    }
    let ak = ad.const_int_kind().unwrap_or(ConstIntKind::I32);
    let bk = bd.const_int_kind().unwrap_or(ConstIntKind::I32);
    match ConstIntKind::common_arith_type(ak, bk) {
        ConstIntKind::U64 => CxxType::Builtin(BuiltinType::ULong),
        ConstIntKind::I64 => CxxType::Builtin(BuiltinType::Long),
        ConstIntKind::U32 => CxxType::Builtin(BuiltinType::UInt),
        _ => CxxType::Builtin(BuiltinType::Int),
    }
}

// ============================================================================
// Section 5B: HIR Body Lowerer (References, Lambdas, Folds & Euler-Tour RAII)
// ============================================================================

#[derive(Clone)]
struct LocalVar {
    sym: HirSymId,
    cxx_ty: CxxType,
    /// True when `sym` holds a hidden non-null `HirType::Ptr` for a `T&` / `const T&` / `T&&` variable.
    is_ref_storage: bool,
    /// True when `sym` is a decay pointer to a local fixed-size stack array `T arr[N]`.
    is_array_ptr: bool,
}

#[derive(Clone)]
struct LoweredVal {
    op: HirOpId,
    cxx_ty: CxxType,
    is_lval: bool,
    lval: Option<HirLValue>,
}

struct FuncLowerer<'a, B: ComputeBackend + Clone> {
    compiler: &'a mut CxxCompiler<B>,
    inst_id: FuncInstanceId,
    ns_path: Vec<String>,
    enclosing_class: Option<ClassId>,
    func_exec_space: ExecSpace,
    subst_env: TemplateSubstEnv,
    ret_cxx_ty: CxxType,
    ret_abi: RetAbi,
    hir_ret_ty: TypeId,
    sret_sym: Option<HirSymId>,
    this_sym: Option<HirSymId>,

    symbols: Vec<HirSymbol>,
    ops: Vec<HirOp>,
    call_args: Vec<HirOpId>,
    stmts: Vec<HirStmt>,
    block_items: Vec<HirStmtId>,

    /// Pass 4 Tarjan-Vishkin Euler-Tour scope & AST parent forest!
    ast_parents: Vec<u32>,
    ast_is_scope: Vec<bool>,
    scope_vars: Vec<HashMap<String, LocalVar>>,
    scope_consts: Vec<HashMap<String, ConstVal>>,
    scope_aliases: Vec<HashMap<String, CxxType>>,
    /// Ordered RAII variables `(struct_sym, dtor_d1_mangled_name)` per lexical scope,
    /// destroyed in strict reverse declaration order on scope exit and early `return`!
    scope_raii: Vec<Vec<(HirSymId, String)>>,
    /// Innermost-last enclosing loops: the boundary scopes `break` / `continue` unwind to.
    loop_stack: Vec<LoopCtx>,
    /// Compiler temporaries holding a class prvalue (`T(...)` results, by-value call results).
    /// Nothing else names such a temporary, so a consumer may bind to it directly instead of
    /// copying it (pass its address as a by-value argument, bind a reference to it).
    prvalue_temps: HashSet<HirSymId>,
    /// Nesting depth of the `lower_expr` call currently running (see `ResultSlot`).
    expr_depth: u32,
    /// Pending offers of storage that the class prvalue produced by the expression at
    /// `ResultSlot::depth` may be constructed into directly (C++17 guaranteed copy elision).
    result_slots: Vec<ResultSlot>,
    next_slot_offer: u32,
    tmp_counter: u32,
}

/// One enclosing loop as seen by `break` / `continue`.
#[derive(Clone)]
struct LoopCtx {
    /// Scope of the loop body: RAII objects of this scope and of every scope nested inside it
    /// (up to the jump statement) die on `break` / `continue`; anything outside survives.
    body_scope: HirScopeId,
}

/// Where a class prvalue may be materialized instead of in a fresh temporary.
#[derive(Clone, Copy)]
struct ResultSlot {
    /// Identifies the `lower_expr_into_slots` call that made the offer, and the slot within it.
    offer: u32,
    idx: usize,
    /// `expr_depth` of the expression whose own result this is (never a sub-expression's).
    depth: u32,
    /// Pointer to uninitialized storage of `struct_ty`.
    dest_ptr: HirOpId,
    struct_ty: TypeId,
}

impl<'a, B: ComputeBackend + Clone> FuncLowerer<'a, B> {
    fn push_scope(&mut self, parent: Option<HirScopeId>) -> HirScopeId {
        let id = HirScopeId(self.ast_parents.len() as u32);
        self.ast_parents.push(parent.map_or(NO_NODE, |p| p.0));
        self.ast_is_scope.push(true);
        self.scope_vars.push(HashMap::new());
        self.scope_consts.push(HashMap::new());
        self.scope_aliases.push(HashMap::new());
        self.scope_raii.push(Vec::new());
        id
    }

    fn push_ast_leaf(&mut self, scope: HirScopeId) {
        self.ast_parents.push(scope.0);
        self.ast_is_scope.push(false);
        self.scope_vars.push(HashMap::new());
        self.scope_consts.push(HashMap::new());
        self.scope_aliases.push(HashMap::new());
        self.scope_raii.push(Vec::new());
    }

    fn fresh_tmp_name(&mut self, prefix: &str) -> String {
        let id = self.tmp_counter;
        self.tmp_counter += 1;
        format!("__{prefix}_{id}")
    }

    fn declare_raw_sym(
        &mut self,
        name: String,
        hir_ty: TypeId,
        scope: HirScopeId,
        is_param: bool,
    ) -> HirSymId {
        let sym = HirSymId(self.symbols.len() as u32);
        self.symbols.push(HirSymbol {
            name,
            ty: hir_ty,
            scope,
            is_param,
            address_taken: false,
            storage: HirVarStorage::Auto,
        });
        sym
    }

    fn register_local_var(&mut self, scope: HirScopeId, name: String, var: LocalVar) {
        self.scope_vars[scope.0 as usize].insert(name, var);
    }

    fn register_raii_if_needed(
        &mut self,
        scope: HirScopeId,
        sym: HirSymId,
        cxx_ty: &CxxType,
    ) {
        if cxx_ty.is_ref() {
            return;
        }
        if let CxxType::Class(cid) = cxx_ty.unqualified() {
            if let Some(ref dtor_sym) = self.compiler.classes[cid.0 as usize].dtor_mangled_d1 {
                self.symbols[sym.0 as usize].address_taken = true;
                self.scope_raii[scope.0 as usize].push((sym, dtor_sym.clone()));
            }
        }
    }

    fn lookup_local(&self, name: &str, mut scope: HirScopeId) -> Option<LocalVar> {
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

    fn lookup_local_const(&self, name: &str, mut scope: HirScopeId) -> Option<ConstVal> {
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

    fn collect_constexpr_locals(&self, mut scope: HirScopeId) -> HashMap<String, ConstVal> {
        let mut map = self.subst_env.to_constexpr_locals();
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

    fn resolve_local_or_global_type(
        &mut self,
        texpr: &CxxTypeExpr,
        scope: HirScopeId,
    ) -> Result<CxxType, String> {
        if let CxxTypeExpr::Named(qn) = texpr {
            if let Some(single) = qn.as_single_ident() {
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
        }
        self.compiler
            .resolve_type_expr(texpr, &self.ns_path, self.enclosing_class, &self.subst_env)
    }

    fn push_op(&mut self, kind: HirOpKind, ty: TypeId) -> HirOpId {
        let id = HirOpId(self.ops.len() as u32);
        self.ops.push(HirOp { kind, ty });
        id
    }

    fn push_stmt(&mut self, stmt: HirStmt, scope: HirScopeId) -> HirStmtId {
        self.push_ast_leaf(scope);
        let id = HirStmtId(self.stmts.len() as u32);
        self.stmts.push(stmt);
        id
    }

    fn pack_slice(&mut self, ids: &[HirStmtId]) -> (u32, u32) {
        let start = self.block_items.len() as u32;
        self.block_items.extend_from_slice(ids);
        (start, ids.len() as u32)
    }

    fn has_active_raii_to_root(&self, mut scope: HirScopeId) -> bool {
        loop {
            if !self.scope_raii[scope.0 as usize].is_empty() {
                return true;
            }
            let p = self.ast_parents[scope.0 as usize];
            if p == NO_NODE {
                return false;
            }
            scope = HirScopeId(p);
        }
    }

    fn emit_dtor_call(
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

    fn addr_of_sym(&mut self, sym: HirSymId) -> HirOpId {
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

    /// The `cid` object stored at `ptr`, as an expression value.
    fn class_val_at(&mut self, ptr: HirOpId, cid: ClassId, is_lval: bool) -> LoweredVal {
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

    /// If `val` is an unnamed class prvalue temporary, hand its storage over to the caller, who
    /// from now on owns the object (the temporary stays registered for destruction in its scope).
    fn adopt_prvalue_temp(&mut self, val: &LoweredVal) -> Option<HirSymId> {
        if val.is_lval {
            return None;
        }
        match val.lval {
            Some(HirLValue::Var(sym)) if self.prvalue_temps.remove(&sym) => Some(sym),
            _ => None,
        }
    }

    /// Storage offered to the expression being lowered right now for a result of `struct_ty`.
    fn take_result_slot(&mut self, struct_ty: TypeId) -> Option<HirOpId> {
        let depth = self.expr_depth;
        let pos = self
            .result_slots
            .iter()
            .rposition(|s| s.depth == depth && s.struct_ty == struct_ty)?;
        Some(self.result_slots.remove(pos).dest_ptr)
    }

    /// Lower `expr`, offering each `(dest_ptr, struct_ty)` in `slots` as uninitialized storage its
    /// class prvalue result may be constructed into directly (C++17 guaranteed copy elision).
    /// Returns the value and the index of the slot that now holds it, if one was used.
    fn lower_expr_into_slots(
        &mut self,
        expr: &CxxExpr,
        slots: &[(HirOpId, TypeId)],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(LoweredVal, Option<usize>), String> {
        // Only forms whose own outermost operation yields the prvalue may construct in place: a
        // functional cast / braced temporary, a call, or an overloaded (non-assignment) operator.
        let yields_own_prvalue = match expr {
            CxxExpr::Construct { .. } | CxxExpr::Call { .. } | CxxExpr::Unary { .. } => true,
            CxxExpr::Binary { op, .. } => !op.is_assignment() && *op != BinOp::Comma,
            _ => false,
        };
        if !yields_own_prvalue {
            return Ok((self.lower_expr(expr, scope, out)?, None));
        }
        let offer = self.next_slot_offer;
        self.next_slot_offer += 1;
        let depth = self.expr_depth + 1;
        for (idx, &(dest_ptr, struct_ty)) in slots.iter().enumerate() {
            self.result_slots.push(ResultSlot {
                offer,
                idx,
                depth,
                dest_ptr,
                struct_ty,
            });
        }
        let res = self.lower_expr(expr, scope, out);
        let used = (0..slots.len()).find(|&idx| {
            !self
                .result_slots
                .iter()
                .any(|s| s.offer == offer && s.idx == idx)
        });
        self.result_slots.retain(|s| s.offer != offer);
        Ok((res?, used))
    }

    /// Initialize the `cid` object at `dest_ptr` (uninitialized storage) from `expr`: a prvalue
    /// of `cid` is constructed directly there; anything else copy / move / convert-constructs.
    fn init_class_at(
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

    /// Construct the `cid` object at `dest_ptr` from the single already-evaluated value `val`.
    fn convert_construct_class_at(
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
        if self.compiler.class_has_user_ctors(cid) {
            // Converting constructor `T(U)`.
            let ctor_fid = self
                .compiler
                .resolve_constructor_call(
                    cid,
                    std::slice::from_ref(&val.cxx_ty),
                    &[val.is_lval],
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                )?
                .ok_or_else(|| "no converting constructor".to_string())?;
            let _ = self.emit_call_to_func_instance(
                ctor_fid,
                Some(dest_ptr),
                std::slice::from_ref(val),
                scope,
                out,
            )?;
            return Ok(());
        }
        if matches!(val.cxx_ty.decay(), CxxType::Class(_)) {
            // Layout-compatible aggregate of another class type: memberwise (bitwise) copy.
            out.push(self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Deref(dest_ptr),
                    value: val.op,
                },
                scope,
            ));
            return Ok(());
        }
        // Aggregate with a single scalar initializer for its first member.
        let sid = self.compiler.classes[cid.0 as usize].struct_id;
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
                    field_idx: 0,
                    is_arrow: true,
                },
                value,
            },
            scope,
        ));
        Ok(())
    }

    /// Copy- or move-construct the `cid` object at `dest_ptr` from `src` (a value of `cid`): the
    /// user-provided `T(T&&)` (rvalue source) or `T(const T&)` when declared, otherwise the
    /// implicit memberwise copy.
    fn copy_construct_class_at(
        &mut self,
        dest_ptr: HirOpId,
        cid: ClassId,
        src: &LoweredVal,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        let info = self.compiler.class_copy_info(cid);
        let ctor_ast = if src.is_lval {
            if info.copy_ctor.is_none() && info.move_ctor.is_some() {
                return Err(format!(
                    "copy constructor of `{}` is implicitly deleted because it declares a move constructor",
                    self.compiler.classes[cid.0 as usize].canonical_key
                ));
            }
            info.copy_ctor
        } else {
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
        // Implicit copy constructor: memberwise. Copy the bytes, then let every by-value member
        // whose own copy runs user code copy-construct itself over its sub-object.
        out.push(self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Deref(dest_ptr),
                value: src.op,
            },
            scope,
        ));
        if info.nontrivial {
            let src_ptr = self.struct_addr_op(src)?;
            let sid = self.compiler.classes[cid.0 as usize].struct_id;
            let cls_fields = self.compiler.classes[cid.0 as usize].fields.clone();
            for (fidx, (_, fty, _)) in cls_fields.iter().enumerate() {
                if fty.is_ref() {
                    continue;
                }
                let CxxType::Class(fcid) = *fty.unqualified() else {
                    continue;
                };
                if !self.compiler.class_copy_info(fcid).nontrivial {
                    continue;
                }
                let f_hir = self.compiler.classes[fcid.0 as usize].hir_ty;
                let field_of = |base: HirOpId| HirLValue::Field {
                    base,
                    struct_id: sid,
                    field_idx: fidx as u16,
                    is_arrow: true,
                };
                let f_dest = self.address_of_lvalue(&field_of(dest_ptr), f_hir);
                let f_src = self.address_of_lvalue(&field_of(src_ptr), f_hir);
                let f_val = self.class_val_at(f_src, fcid, src.is_lval);
                self.copy_construct_class_at(f_dest, fcid, &f_val, scope, out)?;
            }
        }
        Ok(())
    }

    /// Emit destructors for a single lexical scope in reverse declaration order (LIFO).
    fn emit_scope_exit_raii(&mut self, scope: HirScopeId, out: &mut Vec<HirStmtId>) {
        let vars: Vec<(HirSymId, String)> =
            self.scope_raii[scope.0 as usize].iter().rev().cloned().collect();
        for (sym, dtor) in vars {
            self.emit_dtor_call(sym, &dtor, scope, out);
        }
    }

    /// Emit destructors across `scope` and ALL enclosing ancestor scopes up to the function root
    /// in strict reverse declaration order (used prior to `return` statements!).
    fn emit_all_enclosing_raii_on_return(&mut self, mut scope: HirScopeId, out: &mut Vec<HirStmtId>) {
        loop {
            self.emit_scope_exit_raii(scope, out);
            let p = self.ast_parents[scope.0 as usize];
            if p == NO_NODE {
                break;
            }
            scope = HirScopeId(p);
        }
    }

    fn stmt_ends_with_unconditional_return(&self, ids: &[HirStmtId]) -> bool {
        let Some(&last) = ids.last() else {
            return false;
        };
        // `break` / `continue` leave the block just like `return`: they already ran the
        // destructors of every scope they exit, and nothing after them is reachable.
        matches!(
            self.stmts[last.0 as usize],
            HirStmt::Return(_) | HirStmt::Break | HirStmt::Continue
        )
    }

    /// `break;` / `continue;`: destroy, innermost scope first and in reverse declaration order,
    /// every RAII object of the scopes being left (from the statement's scope up to and including
    /// the loop body scope), then jump. Objects declared outside the loop body are untouched;
    /// a `for` init-statement object lives until the loop exits and is destroyed there.
    /// `continue` in a `for` reaches the step through the loop's `HirStmt::For::step_slice`, the
    /// same continue target the C frontend uses.
    fn lower_loop_jump(
        &mut self,
        is_break: bool,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        let what = if is_break { "break" } else { "continue" };
        let Some(ctx) = self.loop_stack.last().cloned() else {
            return Err(format!("`{what}` statement is not inside a loop"));
        };
        let mut out = Vec::new();
        let mut s = scope;
        loop {
            self.emit_scope_exit_raii(s, &mut out);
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

    // --- Struct <-> U64 Register Packing (Aligned 32-bit/8-bit safe for PTX & ARM64!) ---

    fn struct_addr_op(&mut self, val: &LoweredVal) -> Result<HirOpId, String> {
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
            // A member / element sub-object (`w.inner`, `arr[i]`, `arr[i].inner`): its address
            // is the address of the lvalue it designates.
            _ => match val.lval.clone() {
                Some(lv) => Ok(self.address_of_lvalue(&lv, op_ty)),
                None => Err("expected addressable struct value".to_string()),
            },
        }
    }

    fn pack_word_u64_at(&mut self, base_ptr: HirOpId, byte_off: u32, bytes: u32, align: u32) -> HirOpId {
        if bytes == 0 {
            return self.push_op(HirOpKind::ConstInt(0), HirTypeTable::U64);
        }
        if align >= 8 && bytes == 8 && byte_off % 8 == 0 {
            let u64_pty = self.compiler.types.intern_ptr(HirTypeTable::U64);
            let cast_p = self.coerce_hir_op(base_ptr, u64_pty);
            let idx = self.push_op(HirOpKind::ConstInt((byte_off / 8) as i64), HirTypeTable::I64);
            return self.push_op(
                HirOpKind::Index {
                    base: cast_p,
                    index: idx,
                },
                HirTypeTable::U64,
            );
        }
        if align >= 4 && byte_off % 4 == 0 && (bytes == 4 || bytes == 8) {
            let i32_pty = self.compiler.types.intern_ptr(HirTypeTable::I32);
            let cast_p = self.coerce_hir_op(base_ptr, i32_pty);
            let idx0 = self.push_op(HirOpKind::ConstInt((byte_off / 4) as i64), HirTypeTable::I64);
            let w0 = self.push_op(
                HirOpKind::Index {
                    base: cast_p,
                    index: idx0,
                },
                HirTypeTable::I32,
            );
            let lo64 = self.zext_i32_to_u64(w0);
            if bytes == 4 {
                return lo64;
            }
            let idx1 = self.push_op(
                HirOpKind::ConstInt((byte_off / 4 + 1) as i64),
                HirTypeTable::I64,
            );
            let w1 = self.push_op(
                HirOpKind::Index {
                    base: cast_p,
                    index: idx1,
                },
                HirTypeTable::I32,
            );
            let hi64_raw = self.zext_i32_to_u64(w1);
            let sh32 = self.push_op(HirOpKind::ConstInt(32), HirTypeTable::U64);
            let hi64 = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Shl,
                    lhs: hi64_raw,
                    rhs: sh32,
                },
                HirTypeTable::U64,
            );
            return self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::BitOr,
                    lhs: lo64,
                    rhs: hi64,
                },
                HirTypeTable::U64,
            );
        }

        // Byte-wise pack for arbitrary 1/2/3/5/6/7-byte aligned/sized structs (e.g. 1-byte empty C++ struct!)
        let i8_pty = self.compiler.types.intern_ptr(HirTypeTable::I8);
        let cast_p = self.coerce_hir_op(base_ptr, i8_pty);
        let mut acc = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::U64);
        let mask_ff = self.push_op(HirOpKind::ConstInt(0xFF), HirTypeTable::U64);
        for b in 0..bytes {
            let idx = self.push_op(HirOpKind::ConstInt((byte_off + b) as i64), HirTypeTable::I64);
            let byte_val = self.push_op(
                HirOpKind::Index {
                    base: cast_p,
                    index: idx,
                },
                HirTypeTable::I8,
            );
            let ext = self.coerce_hir_op(byte_val, HirTypeTable::U64);
            let masked = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::BitAnd,
                    lhs: ext,
                    rhs: mask_ff,
                },
                HirTypeTable::U64,
            );
            let shifted = if b == 0 {
                masked
            } else {
                let sh = self.push_op(HirOpKind::ConstInt((b * 8) as i64), HirTypeTable::U64);
                self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::Shl,
                        lhs: masked,
                        rhs: sh,
                    },
                    HirTypeTable::U64,
                )
            };
            acc = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::BitOr,
                    lhs: acc,
                    rhs: shifted,
                },
                HirTypeTable::U64,
            );
        }
        acc
    }

    fn unpack_word_u64_into(
        &mut self,
        word: HirOpId,
        dst_ptr: HirOpId,
        byte_off: u32,
        bytes: u32,
        align: u32,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) {
        if bytes == 0 {
            return;
        }
        if align >= 8 && bytes == 8 && byte_off % 8 == 0 {
            let u64_pty = self.compiler.types.intern_ptr(HirTypeTable::U64);
            let cast_p = self.coerce_hir_op(dst_ptr, u64_pty);
            let idx = self.push_op(HirOpKind::ConstInt((byte_off / 8) as i64), HirTypeTable::I64);
            out.push(self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Index {
                        base: cast_p,
                        index: idx,
                    },
                    value: word,
                },
                scope,
            ));
            return;
        }
        if align >= 4 && byte_off % 4 == 0 && (bytes == 4 || bytes == 8) {
            let i32_pty = self.compiler.types.intern_ptr(HirTypeTable::I32);
            let cast_p = self.coerce_hir_op(dst_ptr, i32_pty);
            let idx0 = self.push_op(HirOpKind::ConstInt((byte_off / 4) as i64), HirTypeTable::I64);
            let lo32 = self.coerce_hir_op(word, HirTypeTable::I32);
            out.push(self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Index {
                        base: cast_p,
                        index: idx0,
                    },
                    value: lo32,
                },
                scope,
            ));
            if bytes == 8 {
                let sh32 = self.push_op(HirOpKind::ConstInt(32), HirTypeTable::U64);
                let hi_u64 = self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::Shr,
                        lhs: word,
                        rhs: sh32,
                    },
                    HirTypeTable::U64,
                );
                let hi32 = self.coerce_hir_op(hi_u64, HirTypeTable::I32);
                let idx1 = self.push_op(
                    HirOpKind::ConstInt((byte_off / 4 + 1) as i64),
                    HirTypeTable::I64,
                );
                out.push(self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Index {
                            base: cast_p,
                            index: idx1,
                        },
                        value: hi32,
                    },
                    scope,
                ));
            }
            return;
        }

        let i8_pty = self.compiler.types.intern_ptr(HirTypeTable::I8);
        let cast_p = self.coerce_hir_op(dst_ptr, i8_pty);
        for b in 0..bytes {
            let shifted = if b == 0 {
                word
            } else {
                let sh = self.push_op(HirOpKind::ConstInt((b * 8) as i64), HirTypeTable::U64);
                self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::Shr,
                        lhs: word,
                        rhs: sh,
                    },
                    HirTypeTable::U64,
                )
            };
            let b8 = self.coerce_hir_op(shifted, HirTypeTable::I8);
            let idx = self.push_op(HirOpKind::ConstInt((byte_off + b) as i64), HirTypeTable::I64);
            out.push(self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Index {
                        base: cast_p,
                        index: idx,
                    },
                    value: b8,
                },
                scope,
            ));
        }
    }

    fn zext_i32_to_u64(&mut self, op_i32: HirOpId) -> HirOpId {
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

    fn coerce_hir_op(&mut self, op: HirOpId, target_ty: TypeId) -> HirOpId {
        let cur = self.ops[op.0 as usize].ty;
        if cur == target_ty || target_ty == HirTypeTable::VOID {
            return op;
        }
        self.push_op(HirOpKind::Cast { arg: op, target_ty }, target_ty)
    }

    fn coerce_cxx_scalar(
        &mut self,
        val: &LoweredVal,
        target_cxx: &CxxType,
    ) -> HirOpId {
        let target_hir = target_cxx.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
        if target_cxx.is_bool() {
            let cur_ty = self.ops[val.op.0 as usize].ty;
            let zero = if cur_ty == HirTypeTable::F32 {
                self.push_op(HirOpKind::ConstFloat(0.0), HirTypeTable::F32)
            } else {
                self.push_op(HirOpKind::ConstInt(0), cur_ty)
            };
            let cmp_ty = if matches!(self.compiler.types.get(cur_ty), HirType::Ptr(_)) {
                HirTypeTable::U64
            } else {
                cur_ty
            };
            let l = self.coerce_hir_op(val.op, cmp_ty);
            let r = self.coerce_hir_op(zero, cmp_ty);
            let b32 = self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Ne,
                    lhs: l,
                    rhs: r,
                },
                HirTypeTable::I32,
            );
            return self.coerce_hir_op(b32, HirTypeTable::I8);
        }

        // Zero-extend unsigned 8/16/32-bit integers when widening!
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
            && matches!(target_hir, HirTypeTable::I64 | HirTypeTable::U64 | HirTypeTable::F32)
        {
            let u64_op = self.zext_i32_to_u64(val.op);
            if target_hir == HirTypeTable::F32 {
                let s64 = self.coerce_hir_op(u64_op, HirTypeTable::I64);
                return self.coerce_hir_op(s64, HirTypeTable::F32);
            }
            return self.coerce_hir_op(u64_op, target_hir);
        }

        self.coerce_hir_op(val.op, target_hir)
    }

    // --- Statement Lowering ---

    fn lower_block_in_scope(
        &mut self,
        stmts: &[CxxStmt],
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        let mut ids = Vec::new();
        for st in stmts {
            let sub = self.lower_stmt(st, scope)?;
            let ended_with_ret = self.stmt_ends_with_unconditional_return(&sub);
            ids.extend(sub);
            if ended_with_ret {
                return Ok(ids);
            }
        }
        self.emit_scope_exit_raii(scope, &mut ids);
        Ok(ids)
    }

    fn lower_stmt(
        &mut self,
        stmt: &CxxStmt,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        match stmt {
            CxxStmt::Block(inner) => {
                let child = self.push_scope(Some(scope));
                self.lower_block_in_scope(inner, child)
            }
            CxxStmt::UsingAlias { name, target } => {
                let resolved = self.resolve_local_or_global_type(target, scope)?;
                self.scope_aliases[scope.0 as usize].insert(name.clone(), resolved.clone());
                self.subst_env.types.insert(name.clone(), resolved);
                Ok(Vec::new())
            }
            CxxStmt::StaticAssert { cond, message } => {
                let locals = self.collect_constexpr_locals(scope);
                let val = self.compiler.eval_cxx_constexpr(
                    cond,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                    &locals,
                )?;
                if !val.as_bool()? {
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
                    // C++17 `if constexpr (cond)`: evaluate at compile time & prune unchosen branch!
                    let locals = self.collect_constexpr_locals(scope);
                    let take_then = self
                        .compiler
                        .eval_cxx_constexpr(
                            cond,
                            &self.ns_path,
                            self.enclosing_class,
                            &self.subst_env,
                            &locals,
                        )?
                        .as_bool()?;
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
                let cond_val = self.lower_expr(cond, scope, &mut pre)?;
                let cond_op = self.to_cond_op(&cond_val);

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
                let mut pre = Vec::new();
                let cond_val = self.lower_expr(cond, scope, &mut pre)?;
                let cond_op = self.to_cond_op(&cond_val);
                let body_scope = self.push_scope(Some(scope));
                self.loop_stack.push(LoopCtx { body_scope });
                let body_res = self.lower_Single_or_block_in_scope(body, body_scope);
                self.loop_stack.pop();
                let body_ids = body_res?;
                let body_slice = self.pack_slice(&body_ids);
                pre.push(self.push_stmt(
                    HirStmt::While {
                        cond: cond_op,
                        body_slice,
                    },
                    scope,
                ));
                Ok(pre)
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
                let cond_op = if let Some(c_e) = cond {
                    let cv = self.lower_expr(c_e, for_scope, &mut out)?;
                    self.to_cond_op(&cv)
                } else {
                    self.push_op(HirOpKind::ConstInt(1), HirTypeTable::I32)
                };

                let body_scope = self.push_scope(Some(for_scope));
                self.loop_stack.push(LoopCtx { body_scope });
                let body_res = self.lower_Single_or_block_in_scope(body, body_scope);
                self.loop_stack.pop();
                let body_ids = body_res?;
                // The step is its own slice: falling off the body's end and every `continue`
                // (after the destructors of the scopes it leaves) both land on it.
                let mut step_ids = Vec::new();
                if let Some(step_e) = step {
                    let _ = self.lower_expr(step_e, for_scope, &mut step_ids)?;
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
            CxxStmt::Return(opt_expr) => self.lower_return_stmt(opt_expr.as_ref(), scope),
            CxxStmt::Break => self.lower_loop_jump(true, scope),
            CxxStmt::Continue => self.lower_loop_jump(false, scope),
            CxxStmt::VarDecl {
                is_constexpr,
                ty,
                name,
                array_len,
                init,
            } => self.lower_var_decl(*is_constexpr, ty, name, array_len.as_ref(), init, scope),
            CxxStmt::Expr(e) => {
                let mut out = Vec::new();
                let _ = self.lower_expr(e, scope, &mut out)?;
                Ok(out)
            }
        }
    }

    #[allow(non_snake_case)]
    fn lower_Single_or_block_in_scope(
        &mut self,
        stmt: &CxxStmt,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        match stmt {
            CxxStmt::Block(inner) => self.lower_block_in_scope(inner, scope),
            other => self.lower_block_in_scope(std::slice::from_ref(other), scope),
        }
    }

    fn lower_return_stmt(
        &mut self,
        opt_expr: Option<&CxxExpr>,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        let mut out = Vec::new();
        let has_raii = self.has_active_raii_to_root(scope);

        match self.ret_abi {
            RetAbi::Void => {
                if let Some(e) = opt_expr {
                    let _ = self.lower_expr(e, scope, &mut out)?;
                }
                self.emit_all_enclosing_raii_on_return(scope, &mut out);
                out.push(self.push_stmt(HirStmt::Return(None), scope));
            }
            RetAbi::Scalar(ret_hir_ty) => {
                let e = opt_expr.ok_or_else(|| "missing return value".to_string())?;
                let val = self.lower_expr(e, scope, &mut out)?;
                let ret_op = if self.ret_cxx_ty.is_ref() {
                    self.take_address_for_reference(&val, &self.ret_cxx_ty.clone(), scope, &mut out)?
                } else {
                    let rty = self.ret_cxx_ty.clone();
                    self.coerce_cxx_scalar(&val, &rty)
                };
                // Save return value BEFORE running active RAII destructors (ISO C++ `[stmt.return]`)!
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
                self.emit_all_enclosing_raii_on_return(scope, &mut out);
                out.push(self.push_stmt(HirStmt::Return(Some(final_op)), scope));
            }
            RetAbi::PackedStruct1 {
                struct_ty,
                size,
                align,
            } => {
                let e = opt_expr.ok_or_else(|| "missing struct return value".to_string())?;
                let tmp_name = self.fresh_tmp_name("ret_pack");
                let tmp_sym = self.declare_raw_sym(tmp_name, struct_ty, scope, false);
                self.symbols[tmp_sym.0 as usize].address_taken = true;
                let rty = self.ret_cxx_ty.clone();
                self.init_struct_var_from_expr(tmp_sym, &rty, e, scope, &mut out)?;
                let pty = self.compiler.types.intern_ptr(struct_ty);
                let vop = self.push_op(HirOpKind::Var(tmp_sym), struct_ty);
                let addr = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: vop,
                    },
                    pty,
                );
                let packed = self.pack_word_u64_at(addr, 0, size, align);
                let final_op = if has_raii {
                    let save_name = self.fresh_tmp_name("ret_u64");
                    let save_sym =
                        self.declare_raw_sym(save_name, HirTypeTable::U64, scope, false);
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: save_sym,
                            init: Some(packed),
                        },
                        scope,
                    ));
                    self.push_op(HirOpKind::Var(save_sym), HirTypeTable::U64)
                } else {
                    packed
                };
                self.emit_all_enclosing_raii_on_return(scope, &mut out);
                out.push(self.push_stmt(HirStmt::Return(Some(final_op)), scope));
            }
            RetAbi::SretPtr { struct_ty } => {
                let e = opt_expr.ok_or_else(|| "missing struct return value".to_string())?;
                let sret = self.sret_sym.unwrap();
                let pty = self.compiler.types.intern_ptr(struct_ty);
                let sret_ptr = self.push_op(HirOpKind::Var(sret), pty);
                let CxxType::Class(ret_cid) = *self.ret_cxx_ty.unqualified() else {
                    unreachable!()
                };
                // The returned object is constructed directly in the caller's result buffer
                // (`__sret`): a prvalue operand initializes it in place (C++17 guaranteed copy
                // elision), a named object is copy- / move-constructed into it. Only afterwards
                // do the destructors of the locals run (`[stmt.return]`), never on the result.
                let returns_local = match e {
                    CxxExpr::Name(qn) => qn
                        .as_single_ident()
                        .and_then(|n| self.lookup_local(n, scope))
                        .is_some_and(|lv| !lv.is_ref_storage),
                    _ => false,
                };
                if returns_local {
                    // `return local;` — the operand is an implicitly movable entity (rvalue
                    // for the purpose of selecting the constructor).
                    let mut val = self.lower_expr(e, scope, &mut out)?;
                    val.is_lval = false;
                    self.convert_construct_class_at(sret_ptr, ret_cid, &val, scope, &mut out)?;
                } else {
                    self.init_class_at(sret_ptr, ret_cid, e, scope, &mut out)?;
                }
                self.emit_all_enclosing_raii_on_return(scope, &mut out);
                // Return the buffer address too (SysV AMD64 wants it back in `%rax`).
                let ret_ptr = self.push_op(HirOpKind::Var(sret), pty);
                out.push(self.push_stmt(HirStmt::Return(Some(ret_ptr)), scope));
            }
        }
        Ok(out)
    }

    fn lower_var_decl(
        &mut self,
        is_constexpr: bool,
        ty_expr: &CxxTypeExpr,
        name: &str,
        array_len: Option<&CxxExpr>,
        init: &VarInit,
        scope: HirScopeId,
    ) -> Result<Vec<HirStmtId>, String> {
        let mut out = Vec::new();

        // 1. Local fixed-size stack array `T arr[N] [= { ... }];`
        if let Some(len_expr) = array_len {
            let elem_ty = self.resolve_local_or_global_type(ty_expr, scope)?;
            let locals = self.collect_constexpr_locals(scope);
            let n_val = self
                .compiler
                .eval_cxx_constexpr(
                    len_expr,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                    &locals,
                )?
                .as_i64()?;
            if n_val <= 0 || n_val > 4096 {
                return Err(format!("invalid stack array length {n_val} for `{name}`"));
            }
            let elem_hir = elem_ty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
            let arr_struct_name = format!("__cxx_arr_{}_{}", elem_hir.0, n_val);
            let fields: Vec<(String, TypeId)> = (0..n_val)
                .map(|k| (format!("e{k}"), elem_hir))
                .collect();
            let arr_struct_ty = self.compiler.types.register_struct(
                arr_struct_name,
                fields,
                &self.compiler.backend,
            );
            let storage_name = self.fresh_tmp_name("arr_buf");
            let storage_sym = self.declare_raw_sym(storage_name, arr_struct_ty, scope, false);
            self.symbols[storage_sym.0 as usize].address_taken = true;
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym: storage_sym,
                    init: None,
                },
                scope,
            ));

            let arr_ptr_struct = self.compiler.types.intern_ptr(arr_struct_ty);
            let elem_ptr_hir = self.compiler.types.intern_ptr(elem_hir);
            let st_var = self.push_op(HirOpKind::Var(storage_sym), arr_struct_ty);
            let st_addr = self.push_op(
                HirOpKind::Unary {
                    op: HirUnaryOp::AddrOf,
                    arg: st_var,
                },
                arr_ptr_struct,
            );
            let ptr_op = self.coerce_hir_op(st_addr, elem_ptr_hir);
            let ptr_sym = self.declare_raw_sym(name.to_string(), elem_ptr_hir, scope, false);
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym: ptr_sym,
                    init: Some(ptr_op),
                },
                scope,
            ));

            if let VarInit::Copy(CxxExpr::InitList(elems)) = init {
                for (idx, item_e) in elems.iter().enumerate() {
                    if (idx as i64) >= n_val {
                        break;
                    }
                    let iv = self.lower_expr(item_e, scope, &mut out)?;
                    let coerced = self.coerce_cxx_scalar(&iv, &elem_ty);
                    let base_p = self.push_op(HirOpKind::Var(ptr_sym), elem_ptr_hir);
                    let idx_op = self.push_op(HirOpKind::ConstInt(idx as i64), HirTypeTable::I64);
                    out.push(self.push_stmt(
                        HirStmt::Assign {
                            target: HirLValue::Index {
                                base: base_p,
                                index: idx_op,
                            },
                            value: coerced,
                        },
                        scope,
                    ));
                }
            }

            self.register_local_var(
                scope,
                name.to_string(),
                LocalVar {
                    sym: ptr_sym,
                    cxx_ty: CxxType::Ptr(Box::new(elem_ty)),
                    is_ref_storage: false,
                    is_array_ptr: true,
                },
            );
            return Ok(out);
        }

        // 2. Local `constexpr` constant evaluation!
        if is_constexpr {
            let init_expr = match init {
                VarInit::Copy(e) => e.clone(),
                VarInit::DirectParens(args) | VarInit::DirectBraces(args) => {
                    if let Some(CxxCallArg::Single(e)) = args.first() {
                        e.clone()
                    } else {
                        CxxExpr::IntLit {
                            val: 0,
                            builtin: BuiltinType::Int,
                        }
                    }
                }
                VarInit::None => {
                    return Err(format!("constexpr variable `{name}` requires an initializer"))
                }
            };
            let locals = self.collect_constexpr_locals(scope);
            let mut cval = self.compiler.eval_cxx_constexpr(
                &init_expr,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
                &locals,
            )?;
            let var_ty = if matches!(ty_expr, CxxTypeExpr::Auto)
                || matches!(ty_expr, CxxTypeExpr::Const(inner) if matches!(inner.as_ref(), CxxTypeExpr::Auto))
            {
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
            } else {
                self.resolve_local_or_global_type(ty_expr, scope)?
            };
            if let Some(ik) = var_ty.const_int_kind() {
                cval = cval.cast_to_int(ik)?;
            }
            self.scope_consts[scope.0 as usize].insert(name.to_string(), cval.clone());

            // Also materialize scalar local symbol so `&kVal` or runtime reads work uniformly!
            if !matches!(cval, ConstVal::Struct { .. } | ConstVal::Void) {
                let hir_ty = var_ty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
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
                        is_array_ptr: false,
                    },
                );
            }
            return Ok(out);
        }

        // 3. `auto` local variable deduction (`auto x = e;`, `const auto x = e;`, `auto& r = e;`, `const auto& cr = e;`)
        let (has_auto, auto_ref, auto_const) = inspect_auto_qualifiers(ty_expr);
        if has_auto {
            let VarInit::Copy(init_e) = init else {
                return Err(format!("`auto` variable `{name}` requires `= expr` initializer"));
            };
            let rhs = self.lower_expr(init_e, scope, &mut out)?;
            let mut deduced = rhs.cxx_ty.decay();
            if auto_const {
                deduced = CxxType::Const(Box::new(deduced));
            }
            if auto_ref {
                let ref_ty = CxxType::LValueRef(Box::new(deduced));
                let ptr_hir = ref_ty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                let ptr_op = self.take_address_for_reference(&rhs, &ref_ty, scope, &mut out)?;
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
                        is_array_ptr: false,
                    },
                );
                return Ok(out);
            }

            let hir_ty = deduced.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
            if let CxxType::Class(dcid) = *deduced.unqualified() {
                // `auto s = make_scoped(3);`: the prvalue temporary *is* `s` (guaranteed copy
                // elision; it is already registered for destruction in this scope). Anything
                // else copy-constructs a fresh object.
                let sym = if let Some(tmp_sym) = self.adopt_prvalue_temp(&rhs) {
                    tmp_sym
                } else {
                    let sym = self.declare_raw_sym(name.to_string(), hir_ty, scope, false);
                    out.push(self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope));
                    let dest_ptr = self.addr_of_sym(sym);
                    self.convert_construct_class_at(dest_ptr, dcid, &rhs, scope, &mut out)?;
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
                        is_array_ptr: false,
                    },
                );
                return Ok(out);
            }
            let sym = self.declare_raw_sym(name.to_string(), hir_ty, scope, false);
            let coerced = self.coerce_cxx_scalar(&rhs, &deduced);
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym,
                    init: Some(coerced),
                },
                scope,
            ));
            self.register_local_var(
                scope,
                name.to_string(),
                LocalVar {
                    sym,
                    cxx_ty: deduced,
                    is_ref_storage: false,
                    is_array_ptr: false,
                },
            );
            return Ok(out);
        }

        let var_ty = self.resolve_local_or_global_type(ty_expr, scope)?;

        // 4. Reference variable declaration `T& r = lval;` / `const T& cr = expr;`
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
                    return Err(format!("reference `{name}` must be initialized"))
                }
            };
            let rhs = self.lower_expr(init_e, scope, &mut out)?;
            let ptr_op = self.take_address_for_reference(&rhs, &var_ty, scope, &mut out)?;
            let ptr_hir = var_ty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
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
                    is_array_ptr: false,
                },
            );
            return Ok(out);
        }

        // 5. Class / Struct local variable (with constructors, aggregate init, C++17 guaranteed copy elision, and RAII!)
        if let CxxType::Class(cid) = *var_ty.unqualified() {
            let hir_ty = self.compiler.classes[cid.0 as usize].hir_ty;
            let sym = self.declare_raw_sym(name.to_string(), hir_ty, scope, false);
            self.symbols[sym.0 as usize].address_taken = true;

            match init {
                VarInit::None => {
                    out.push(self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope));
                    self.construct_struct_in_place(sym, cid, &[], false, scope, &mut out)?;
                }
                VarInit::DirectParens(args) => {
                    out.push(self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope));
                    self.construct_struct_in_place(sym, cid, args, false, scope, &mut out)?;
                }
                VarInit::DirectBraces(args) => {
                    out.push(self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope));
                    self.construct_struct_in_place(sym, cid, args, true, scope, &mut out)?;
                }
                VarInit::Copy(expr) => {
                    self.init_struct_var_from_expr(sym, &var_ty, expr, scope, &mut out)?;
                }
            }

            self.register_raii_if_needed(scope, sym, &var_ty);
            self.register_local_var(
                scope,
                name.to_string(),
                LocalVar {
                    sym,
                    cxx_ty: var_ty,
                    is_ref_storage: false,
                    is_array_ptr: false,
                },
            );
            return Ok(out);
        }

        // 6. Scalar / Pointer local variable
        let hir_ty = var_ty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
        let init_op = match init {
            VarInit::None => None,
            VarInit::Copy(e) => {
                let v = self.lower_expr(e, scope, &mut out)?;
                Some(self.coerce_cxx_scalar(&v, &var_ty))
            }
            VarInit::DirectParens(args) | VarInit::DirectBraces(args) => {
                if let Some(CxxCallArg::Single(e)) = args.first() {
                    let v = self.lower_expr(e, scope, &mut out)?;
                    Some(self.coerce_cxx_scalar(&v, &var_ty))
                } else {
                    Some(self.zero_op_for_hir(hir_ty))
                }
            }
        };
        let sym = self.declare_raw_sym(name.to_string(), hir_ty, scope, false);
        out.push(self.push_stmt(
            HirStmt::VarDecl { sym, init: init_op },
            scope,
        ));
        self.register_local_var(
            scope,
            name.to_string(),
            LocalVar {
                sym,
                cxx_ty: var_ty,
                is_ref_storage: false,
                is_array_ptr: false,
            },
        );
        Ok(out)
    }

    fn init_struct_var_from_expr(
        &mut self,
        sym: HirSymId,
        var_ty: &CxxType,
        expr: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        let CxxType::Class(cid) = *var_ty.unqualified() else {
            unreachable!()
        };
        // C++17 guaranteed copy elision (`Vec2 v = Vec2(3, 4);`, `Vec2 v = {3, 4};`,
        // `Scoped s = make_scoped(3);`): the initializer constructs `sym` itself.
        out.push(self.push_stmt(HirStmt::VarDecl { sym, init: None }, scope));
        let dest_ptr = self.addr_of_sym(sym);
        self.init_class_at(dest_ptr, cid, expr, scope, out)
    }

    fn construct_struct_in_place(
        &mut self,
        sym: HirSymId,
        cid: ClassId,
        raw_args: &[CxxCallArg],
        is_brace: bool,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        let dest_ptr = self.addr_of_sym(sym);
        self.construct_class_at(dest_ptr, cid, raw_args, is_brace, scope, out)
    }

    /// Direct-initialize the `cid` object at `dest_ptr` (uninitialized storage) from `raw_args`:
    /// a user constructor when the class declares any, otherwise aggregate / copy initialization.
    fn construct_class_at(
        &mut self,
        dest_ptr: HirOpId,
        cid: ClassId,
        raw_args: &[CxxCallArg],
        is_brace: bool,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        let exp_args = self.compiler.expand_call_args(raw_args, &self.subst_env)?;
        if !self.compiler.class_has_user_ctors(cid) {
            return self.aggregate_init_class_at(dest_ptr, cid, &exp_args, is_brace, scope, out);
        }

        let mut lowered_args = Vec::with_capacity(exp_args.len());
        if let [only] = exp_args.as_slice() {
            // `T x(prvalue of T)`: the prvalue initializes the object itself (no copy).
            let sty = self.compiler.classes[cid.0 as usize].hir_ty;
            let (val, used) = self.lower_expr_into_slots(only, &[(dest_ptr, sty)], scope, out)?;
            if used.is_some() {
                return Ok(());
            }
            if val.cxx_ty.decay() == CxxType::Class(cid) {
                return self.copy_construct_class_at(dest_ptr, cid, &val, scope, out);
            }
            lowered_args.push(val);
        } else {
            for ae in &exp_args {
                lowered_args.push(self.lower_expr(ae, scope, out)?);
            }
        }
        let arg_tys: Vec<CxxType> = lowered_args.iter().map(|v| v.cxx_ty.clone()).collect();
        let arg_lvals: Vec<bool> = lowered_args.iter().map(|v| v.is_lval).collect();
        let ctor_fid = self
            .compiler
            .resolve_constructor_call(
                cid,
                &arg_tys,
                &arg_lvals,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
            )?
            .ok_or_else(|| "class declares constructors but none was found".to_string())?;
        let _ = self.emit_call_to_func_instance(ctor_fid, Some(dest_ptr), &lowered_args, scope, out)?;
        Ok(())
    }

    /// Aggregate-initialize the constructor-less `cid` object at `dest_ptr`: each member from its
    /// initializer (class-typed members in place, so a prvalue initializer is never copied), from
    /// its default member initializer, or value- / default-initialized.
    fn aggregate_init_class_at(
        &mut self,
        dest_ptr: HirOpId,
        cid: ClassId,
        exp_args: &[CxxExpr],
        is_brace: bool,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        let own = CxxType::Class(cid);
        let sty = self.compiler.classes[cid.0 as usize].hir_ty;
        let sid = self.compiler.classes[cid.0 as usize].struct_id;
        let cls_fields = self.compiler.classes[cid.0 as usize].fields.clone();
        // A lone initializer may also be a whole object of the class itself (`Vec2 v(other);`,
        // `Vec2 v{make_vec2()}`), which copies / moves / elides instead of initializing a member.
        let single = exp_args.len() == 1;

        if cls_fields.is_empty() {
            if single {
                let (val, used) =
                    self.lower_expr_into_slots(&exp_args[0], &[(dest_ptr, sty)], scope, out)?;
                if used.is_some() {
                    return Ok(());
                }
                if val.cxx_ty.decay() == own {
                    return self.copy_construct_class_at(dest_ptr, cid, &val, scope, out);
                }
            }
            if !exp_args.is_empty() && !is_brace {
                return Err(format!(
                    "no matching constructor for `{}` with {} arguments",
                    self.compiler.classes[cid.0 as usize].canonical_key,
                    exp_args.len()
                ));
            }
            // Initialize dummy 1-byte pad of empty C++ struct so stack slot is deterministic!
            let z = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I8);
            out.push(self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Field {
                        base: dest_ptr,
                        struct_id: sid,
                        field_idx: 0,
                        is_arrow: true,
                    },
                    value: z,
                },
                scope,
            ));
            return Ok(());
        }

        if !is_brace && exp_args.len() > cls_fields.len() {
            return Err(format!(
                "no matching constructor for `{}` with {} arguments",
                self.compiler.classes[cid.0 as usize].canonical_key,
                exp_args.len()
            ));
        }

        for (fidx, (_fname, fty, def_init)) in cls_fields.iter().enumerate() {
            let f_hir = fty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
            let field_lv = HirLValue::Field {
                base: dest_ptr,
                struct_id: sid,
                field_idx: fidx as u16,
                is_arrow: true,
            };
            let f_class = match fty.unqualified() {
                CxxType::Class(fcid) if !fty.is_ref() => Some(*fcid),
                _ => None,
            };
            let from_arg = fidx < exp_args.len();
            let whole_object_candidate = single && from_arg;
            let init_expr = exp_args.get(fidx).or(def_init.as_ref());

            match (f_class, init_expr) {
                (Some(fcid), Some(e)) => {
                    let f_addr = self.address_of_lvalue(&field_lv, f_hir);
                    if matches!(e, CxxExpr::InitList(_)) {
                        self.init_class_at(f_addr, fcid, e, scope, out)?;
                        continue;
                    }
                    let f_sty = self.compiler.classes[fcid.0 as usize].hir_ty;
                    let mut slots = vec![(f_addr, f_sty)];
                    if whole_object_candidate {
                        slots.push((dest_ptr, sty));
                    }
                    let (val, used) = self.lower_expr_into_slots(e, &slots, scope, out)?;
                    match used {
                        Some(0) => {}
                        Some(_) => return Ok(()),
                        None => {
                            if whole_object_candidate && val.cxx_ty.decay() == own {
                                return self.copy_construct_class_at(dest_ptr, cid, &val, scope, out);
                            }
                            self.convert_construct_class_at(f_addr, fcid, &val, scope, out)?;
                        }
                    }
                }
                (Some(fcid), None) => {
                    // No initializer: value- (`{}`) or default-initialize the member sub-object.
                    let f_addr = self.address_of_lvalue(&field_lv, f_hir);
                    self.construct_class_at(f_addr, fcid, &[], is_brace, scope, out)?;
                }
                (None, Some(e)) => {
                    let val = if whole_object_candidate {
                        let (val, used) =
                            self.lower_expr_into_slots(e, &[(dest_ptr, sty)], scope, out)?;
                        if used.is_some() {
                            return Ok(());
                        }
                        if val.cxx_ty.decay() == own {
                            return self.copy_construct_class_at(dest_ptr, cid, &val, scope, out);
                        }
                        val
                    } else {
                        self.lower_expr(e, scope, out)?
                    };
                    let value = self.coerce_cxx_scalar(&val, fty);
                    out.push(self.push_stmt(
                        HirStmt::Assign {
                            target: field_lv,
                            value,
                        },
                        scope,
                    ));
                }
                (None, None) => {
                    if is_brace {
                        let value = self.zero_op_for_hir(f_hir);
                        out.push(self.push_stmt(
                            HirStmt::Assign {
                                target: field_lv,
                                value,
                            },
                            scope,
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    fn zero_op_for_hir(&mut self, hir_ty: TypeId) -> HirOpId {
        if hir_ty == HirTypeTable::F32 {
            self.push_op(HirOpKind::ConstFloat(0.0), HirTypeTable::F32)
        } else {
            self.push_op(HirOpKind::ConstInt(0), hir_ty)
        }
    }

    fn const_val_to_hir_op(&mut self, val: &ConstVal, hir_ty: TypeId) -> HirOpId {
        match val {
            ConstVal::Float(f) => {
                let op = self.push_op(HirOpKind::ConstFloat(*f), HirTypeTable::F32);
                self.coerce_hir_op(op, hir_ty)
            }
            ConstVal::Bool(b) => self.push_op(HirOpKind::ConstInt(i64::from(*b)), hir_ty),
            ConstVal::Int { val: v, .. } => self.push_op(HirOpKind::ConstInt(*v as i64), hir_ty),
            _ => self.zero_op_for_hir(hir_ty),
        }
    }

    fn to_cond_op(&mut self, val: &LoweredVal) -> HirOpId {
        let ty = self.ops[val.op.0 as usize].ty;
        if ty == HirTypeTable::I32 {
            return val.op;
        }
        if ty == HirTypeTable::I8 {
            return self.coerce_hir_op(val.op, HirTypeTable::I32);
        }
        let zero = self.zero_op_for_hir(ty);
        let cmp_ty = if matches!(self.compiler.types.get(ty), HirType::Ptr(_)) {
            HirTypeTable::U64
        } else {
            ty
        };
        let l = self.coerce_hir_op(val.op, cmp_ty);
        let r = self.coerce_hir_op(zero, cmp_ty);
        self.push_op(
            HirOpKind::Binary {
                op: HirBinOp::Ne,
                lhs: l,
                rhs: r,
            },
            HirTypeTable::I32,
        )
    }

    /// Obtain a hidden `HirType::Ptr` to `val` for binding to `ref_ty` (`T&`, `const T&`, `T&&`),
    /// materializing a stack temporary automatically when binding `const T&` / `T&&` to an rvalue!
    fn take_address_for_reference(
        &mut self,
        val: &LoweredVal,
        ref_ty: &CxxType,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<HirOpId, String> {
        let target_base = ref_ty.decay();
        let target_hir = target_base.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
        let ptr_hir = self.compiler.types.intern_ptr(target_hir);

        if val.is_lval && val.cxx_ty.decay() == target_base {
            if let Some(ref lv) = val.lval {
                return Ok(self.address_of_lvalue(lv, target_hir));
            }
        }
        if ref_ty.is_lvalue_nonconst_ref() {
            return Err("cannot bind non-const lvalue reference `T&` to an rvalue".to_string());
        }
        // A class rvalue that already lives in storage (a prvalue temporary, an xvalue): bind to
        // that object itself. Copying it into a second temporary would destroy it twice.
        if matches!(target_base, CxxType::Class(_)) && val.cxx_ty.decay() == target_base {
            if let Some(ref lv) = val.lval {
                return Ok(self.address_of_lvalue(lv, target_hir));
            }
        }

        // Materialize rvalue temporary in enclosing lexical scope for `const T&` / `T&&`!
        let tmp_name = self.fresh_tmp_name("ref_tmp");
        let tmp_sym = self.declare_raw_sym(tmp_name, target_hir, scope, false);
        self.symbols[tmp_sym.0 as usize].address_taken = true;
        let init_op = if matches!(target_base.unqualified(), CxxType::Class(_)) {
            val.op
        } else {
            self.coerce_cxx_scalar(val, &target_base)
        };
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: tmp_sym,
                init: Some(init_op),
            },
            scope,
        ));
        self.register_raii_if_needed(scope, tmp_sym, &target_base);
        let vop = self.push_op(HirOpKind::Var(tmp_sym), target_hir);
        Ok(self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::AddrOf,
                arg: vop,
            },
            ptr_hir,
        ))
    }

    fn address_of_lvalue(&mut self, lv: &HirLValue, elem_hir_ty: TypeId) -> HirOpId {
        let ptr_ty = self.compiler.types.intern_ptr(elem_hir_ty);
        match lv {
            HirLValue::Var(sym) => {
                self.symbols[sym.0 as usize].address_taken = true;
                let vop = self.push_op(HirOpKind::Var(*sym), elem_hir_ty);
                self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: vop,
                    },
                    ptr_ty,
                )
            }
            HirLValue::GlobalVar(name) => {
                let gop = self.push_op(HirOpKind::GlobalVar(name.clone()), elem_hir_ty);
                self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: gop,
                    },
                    ptr_ty,
                )
            }
            HirLValue::Deref(ptr_op) => *ptr_op,
            HirLValue::Index { base, index } => {
                let elem = self.push_op(
                    HirOpKind::Index {
                        base: *base,
                        index: *index,
                    },
                    elem_hir_ty,
                );
                self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: elem,
                    },
                    ptr_ty,
                )
            }
            HirLValue::Field {
                base,
                struct_id,
                field_idx,
                ..
            } => {
                // Compute byte offset of field directly from Pass 4 `AffineAlign` `StructLayout`!
                let byte_off =
                    self.compiler.types.structs[struct_id.0 as usize].layout.field_offsets
                        [*field_idx as usize];
                let i8_ptr = self.compiler.types.intern_ptr(HirTypeTable::I8);
                let base_i8 = self.coerce_hir_op(*base, i8_ptr);
                let idx = self.push_op(HirOpKind::ConstInt(i64::from(byte_off)), HirTypeTable::I64);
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
                self.coerce_hir_op(raw_addr, ptr_ty)
            }
        }
    }

    // --- Expression Lowering ---

    fn lower_expr(
        &mut self,
        expr: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        self.expr_depth += 1;
        let res = self.lower_expr_inner(expr, scope, out);
        self.expr_depth -= 1;
        res
    }

    fn lower_expr_inner(
        &mut self,
        expr: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        match expr {
            CxxExpr::IntLit { val, builtin } => {
                let cxx_ty = CxxType::Builtin(*builtin);
                let hir_ty = cxx_ty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                let op = self.push_op(HirOpKind::ConstInt(*val as i64), hir_ty);
                Ok(LoweredVal {
                    op,
                    cxx_ty,
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::FloatLit(f) => {
                let op = self.push_op(HirOpKind::ConstFloat(*f), HirTypeTable::F32);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::Float),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::BoolLit(b) => {
                let op = self.push_op(HirOpKind::ConstInt(i64::from(*b)), HirTypeTable::I8);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::bool_ty(),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::CharLit(c) => {
                let op = self.push_op(HirOpKind::ConstInt(i64::from(*c)), HirTypeTable::I8);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::Char),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::StringLit(s) => {
                let sidx = self.compiler.rodata_strings.len() as u32;
                self.compiler.rodata_strings.push(s.clone());
                let pty = self.compiler.types.intern_ptr(HirTypeTable::I8);
                let op = self.push_op(HirOpKind::StringAddr(sidx), pty);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Ptr(Box::new(CxxType::Const(Box::new(CxxType::Builtin(
                        BuiltinType::Char,
                    ))))),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::Nullptr => {
                let pty = self.compiler.types.intern_ptr(HirTypeTable::I8);
                let op = self.push_op(HirOpKind::ConstInt(0), pty);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::Nullptr),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::This => {
                let cid = self
                    .enclosing_class
                    .ok_or_else(|| "`this` used outside non-static member function".to_string())?;
                let tsym = self
                    .this_sym
                    .ok_or_else(|| "`this` used inside static member function".to_string())?;
                let pty = self.symbols[tsym.0 as usize].ty;
                let op = self.push_op(HirOpKind::Var(tsym), pty);
                let inner_cls = if self.compiler.func_instances[self.inst_id.0 as usize].is_const_method {
                    CxxType::Const(Box::new(CxxType::Class(cid)))
                } else {
                    CxxType::Class(cid)
                };
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Ptr(Box::new(inner_cls)),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::SizeofPack(pname) => {
                let len = if let Some(tp) = self.subst_env.type_packs.get(pname) {
                    tp.len()
                } else if let Some(np) = self.subst_env.nttp_packs.get(pname) {
                    np.len()
                } else if let Some(vp) = self.subst_env.pack_vars.get(pname) {
                    vp.len()
                } else {
                    return Err(format!("unknown parameter pack `{pname}` in `sizeof...`"));
                };
                let op = self.push_op(HirOpKind::ConstInt(len as i64), HirTypeTable::U64);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::ULong),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::SizeofType(te) => {
                let ty = self.resolve_local_or_global_type(te, scope)?;
                let hty = ty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                let sz = self.compiler.types.size_of(hty);
                let op = self.push_op(HirOpKind::ConstInt(i64::from(sz)), HirTypeTable::U64);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::ULong),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::SizeofExpr(inner) => {
                let mut discard = Vec::new();
                let lv = self.lower_expr(inner, scope, &mut discard)?;
                let hty = lv
                    .cxx_ty
                    .decay()
                    .to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                let sz = self.compiler.types.size_of(hty);
                let op = self.push_op(HirOpKind::ConstInt(i64::from(sz)), HirTypeTable::U64);
                Ok(LoweredVal {
                    op,
                    cxx_ty: CxxType::Builtin(BuiltinType::ULong),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::Name(qn) => self.lower_name_expr(qn, scope),
            CxxExpr::Cast { ty, expr: inner } => {
                let target_ty = self.resolve_local_or_global_type(ty, scope)?;
                let val = self.lower_expr(inner, scope, out)?;
                if target_ty.is_void() {
                    return Ok(LoweredVal {
                        op: val.op,
                        cxx_ty: CxxType::void(),
                        is_lval: false,
                        lval: None,
                    });
                }
                if target_ty.is_ref() {
                    let ptr = self.take_address_for_reference(&val, &target_ty, scope, out)?;
                    return Ok(self.deref_reference_ptr(ptr, &target_ty));
                }
                let op = self.coerce_cxx_scalar(&val, &target_ty);
                Ok(LoweredVal {
                    op,
                    cxx_ty: target_ty.decay(),
                    is_lval: false,
                    lval: None,
                })
            }
            CxxExpr::Construct { ty, args, is_brace } => {
                let target_ty = self.resolve_local_or_global_type(ty, scope)?;
                if let CxxType::Class(cid) = *target_ty.unqualified() {
                    let sty = self.compiler.classes[cid.0 as usize].hir_ty;
                    if let Some(dest_ptr) = self.take_result_slot(sty) {
                        // The prvalue initializes an object that already has storage (a variable,
                        // a member, the return slot): construct it there, with no temporary.
                        self.construct_class_at(dest_ptr, cid, args, *is_brace, scope, out)?;
                        return Ok(self.class_val_at(dest_ptr, cid, false));
                    }
                    let tmp_name = self.fresh_tmp_name("ctor_tmp");
                    let tmp_sym = self.declare_raw_sym(tmp_name, sty, scope, false);
                    self.symbols[tmp_sym.0 as usize].address_taken = true;
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: tmp_sym,
                            init: None,
                        },
                        scope,
                    ));
                    self.construct_struct_in_place(tmp_sym, cid, args, *is_brace, scope, out)?;
                    self.register_raii_if_needed(scope, tmp_sym, &target_ty);
                    self.prvalue_temps.insert(tmp_sym);
                    let op = self.push_op(HirOpKind::Var(tmp_sym), sty);
                    return Ok(LoweredVal {
                        op,
                        cxx_ty: target_ty.decay(),
                        is_lval: false,
                        lval: Some(HirLValue::Var(tmp_sym)),
                    });
                }
                let exp = self.compiler.expand_call_args(args, &self.subst_env)?;
                if let Some(first) = exp.first() {
                    let v = self.lower_expr(first, scope, out)?;
                    let op = self.coerce_cxx_scalar(&v, &target_ty);
                    Ok(LoweredVal {
                        op,
                        cxx_ty: target_ty.decay(),
                        is_lval: false,
                        lval: None,
                    })
                } else {
                    let hty = target_ty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                    Ok(LoweredVal {
                        op: self.zero_op_for_hir(hty),
                        cxx_ty: target_ty.decay(),
                        is_lval: false,
                        lval: None,
                    })
                }
            }
            CxxExpr::Member {
                base,
                field,
                is_arrow,
                ..
            } => self.lower_member_access(base, field, *is_arrow, scope, out),
            CxxExpr::Index { base, index } => self.lower_index_expr(base, index, scope, out),
            CxxExpr::Unary { op, expr: inner } => self.lower_unary_expr(*op, inner, scope, out),
            CxxExpr::Binary { op, lhs, rhs } => self.lower_binary_expr(*op, lhs, rhs, scope, out),
            CxxExpr::Ternary {
                cond,
                then_e,
                else_e,
            } => self.lower_ternary_expr(cond, then_e, else_e, scope, out),
            CxxExpr::Fold {
                op,
                lhs,
                rhs,
                is_unary_left,
            } => self.lower_fold_expr(*op, lhs, rhs.as_deref(), *is_unary_left, scope, out),
            CxxExpr::Call { callee, args } => self.lower_call_expr(callee, args, scope, out),
            CxxExpr::Lambda {
                capture_default,
                captures,
                exec_space,
                is_constexpr,
                is_mutable,
                params,
                ret_ty,
                body,
            } => self.lower_lambda_expr(
                *capture_default,
                captures,
                *exec_space,
                *is_constexpr,
                *is_mutable,
                params,
                ret_ty.as_ref(),
                body,
                scope,
                out,
            ),
            CxxExpr::InitList(_) => Err("Initializer list requires target type context".to_string()),
        }
    }

    fn deref_reference_ptr(&mut self, ptr_op: HirOpId, ref_ty: &CxxType) -> LoweredVal {
        let inner_ty = ref_ty.non_ref().clone();
        let inner_hir = inner_ty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
        let deref_op = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::Deref,
                arg: ptr_op,
            },
            inner_hir,
        );
        LoweredVal {
            op: deref_op,
            cxx_ty: inner_ty,
            is_lval: true,
            lval: Some(HirLValue::Deref(ptr_op)),
        }
    }

    fn lower_name_expr(&mut self, qn: &CxxQualName, scope: HirScopeId) -> Result<LoweredVal, String> {
        // 1. Single unqualified identifier: local var -> local constexpr -> NTTP -> implicit `this->field` -> class static constexpr -> namespace constexpr!
        if let Some(single) = qn.as_single_ident() {
            if let Some(lv) = self.lookup_local(single, scope) {
                if lv.is_ref_storage {
                    let pty = self.symbols[lv.sym.0 as usize].ty;
                    let ptr_op = self.push_op(HirOpKind::Var(lv.sym), pty);
                    return Ok(self.deref_reference_ptr(ptr_op, &lv.cxx_ty));
                }
                let hty = self.symbols[lv.sym.0 as usize].ty;
                let op = self.push_op(HirOpKind::Var(lv.sym), hty);
                return Ok(LoweredVal {
                    op,
                    cxx_ty: lv.cxx_ty,
                    is_lval: !lv.is_array_ptr,
                    lval: (!lv.is_array_ptr).then_some(HirLValue::Var(lv.sym)),
                });
            }

            if let Some(cv) = self.lookup_local_const(single, scope) {
                return Ok(self.const_val_to_lowered(&cv));
            }
            if let Some(&(bty, val)) = self.subst_env.nttps.get(single) {
                let cty = CxxType::Builtin(bty);
                let hty = cty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                let op = self.push_op(HirOpKind::ConstInt(val as i64), hty);
                return Ok(LoweredVal {
                    op,
                    cxx_ty: cty,
                    is_lval: false,
                    lval: None,
                });
            }

            // Implicit member access `field` or `static constexpr` member inside class method!
            if let Some(cid) = self.enclosing_class {
                if let Some((scty, scval)) = self.compiler.classes[cid.0 as usize]
                    .static_consts
                    .get(single)
                    .cloned()
                {
                    let hty = scty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                    let op = self.const_val_to_hir_op(&scval, hty);
                    return Ok(LoweredVal {
                        op,
                        cxx_ty: scty,
                        is_lval: false,
                        lval: None,
                    });
                }
                if let Some(tsym) = self.this_sym {
                    let cls_fields = self.compiler.classes[cid.0 as usize].fields.clone();
                    if let Some((fidx, (_, fty, _))) = cls_fields
                        .iter()
                        .enumerate()
                        .find(|(_, (fnm, _, _))| fnm == single)
                    {
                        let this_pty = self.symbols[tsym.0 as usize].ty;
                        let this_ptr = self.push_op(HirOpKind::Var(tsym), this_pty);
                        return self.access_struct_field(cid, this_ptr, fidx, fty.clone(), true);
                    }
                }
            }

            for pfx in self.compiler.search_namespaces(&self.ns_path) {
                let cand = join_ns_name(&pfx, single);
                if let Some(cv) = self.compiler.const_env.get_const(&cand).cloned() {
                    return Ok(self.const_val_to_lowered(&cv));
                }
            }
        }

        // 2. Qualified `TypeOrAliasOrClass<...>::static_const_member` (e.g. `Size<Shape<4, 8>>::value`, `LayoutC::kRows`)!
        if qn.segments.len() >= 2 {
            let prefix_len = qn.segments.len() - 1;
            let prefix_ty_expr = CxxTypeExpr::Named(CxxQualName {
                global_root: qn.global_root,
                segments: qn.segments[..prefix_len].to_vec(),
            });
            match self.resolve_local_or_global_type(&prefix_ty_expr, scope) {
                Ok(resolved_prefix) => {
                    if let CxxType::Class(cid) = *resolved_prefix.unqualified() {
                        let member = &qn.segments.last().unwrap().0;
                        if let Some((scty, scval)) = self.compiler.classes[cid.0 as usize]
                            .static_consts
                            .get(member)
                            .cloned()
                        {
                            let hty =
                                scty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                            let op = self.const_val_to_hir_op(&scval, hty);
                            return Ok(LoweredVal {
                                op,
                                cxx_ty: scty,
                                is_lval: false,
                                lval: None,
                            });
                        }
                    }
                }
                // A known class (template) whose instantiation failed: surface the real error.
                Err(e)
                    if self
                        .compiler
                        .resolve_class_group_fq(&self.ns_path, qn, prefix_len)
                        .is_some() =>
                {
                    return Err(e);
                }
                Err(_) => {}
            }
        }

        // 3. Qualified namespace constant `ns::kConst`
        let rel = qn
            .segments
            .iter()
            .map(|(s, _)| s.as_str())
            .collect::<Vec<_>>()
            .join("::");
        if qn.global_root {
            if let Some(cv) = self.compiler.const_env.get_const(&rel).cloned() {
                return Ok(self.const_val_to_lowered(&cv));
            }
        } else {
            for pfx in self.compiler.search_namespaces(&self.ns_path) {
                let cand = join_ns_name(&pfx, &rel);
                if let Some(cv) = self.compiler.const_env.get_const(&cand).cloned() {
                    return Ok(self.const_val_to_lowered(&cv));
                }
            }
        }

        Err(format!("undefined C++ identifier `{rel}`"))
    }

    fn const_val_to_lowered(&mut self, cv: &ConstVal) -> LoweredVal {
        let cxx_ty = match cv {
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
        };
        let hty = cxx_ty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
        let op = self.const_val_to_hir_op(cv, hty);
        LoweredVal {
            op,
            cxx_ty,
            is_lval: false,
            lval: None,
        }
    }

    fn lower_member_access(
        &mut self,
        base_expr: &CxxExpr,
        field: &str,
        is_arrow: bool,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        // Recognize CUDA thread/block coordinate intrinsics (`threadIdx.x`, `blockIdx.x`, `blockDim.x`, `gridDim.x`)!
        if !is_arrow {
            if let CxxExpr::Name(qn) = base_expr {
                if let Some(obj) = qn.as_single_ident() {
                    if let Some(b) = match (obj, field) {
                        ("threadIdx", "x") => Some(GpuBuiltin::ThreadIdxX),
                        ("threadIdx", "y") => Some(GpuBuiltin::ThreadIdxY),
                        ("threadIdx", "z") => Some(GpuBuiltin::ThreadIdxZ),
                        ("blockIdx", "x") => Some(GpuBuiltin::BlockIdxX),
                        ("blockIdx", "y") => Some(GpuBuiltin::BlockIdxY),
                        ("blockIdx", "z") => Some(GpuBuiltin::BlockIdxZ),
                        ("blockDim", "x") => Some(GpuBuiltin::BlockDimX),
                        ("blockDim", "y") => Some(GpuBuiltin::BlockDimY),
                        ("blockDim", "z") => Some(GpuBuiltin::BlockDimZ),
                        ("gridDim", "x") => Some(GpuBuiltin::GridDimX),
                        _ => None,
                    } {
                        let op = self.push_op(HirOpKind::GpuBuiltin(b), HirTypeTable::I32);
                        return Ok(LoweredVal {
                            op,
                            cxx_ty: CxxType::i32_ty(),
                            is_lval: false,
                            lval: None,
                        });
                    }
                }
            }
        }

        let base_val = self.lower_expr(base_expr, scope, out)?;
        let (cid, base_ptr, base_is_const) = if is_arrow {
            let CxxType::Ptr(inner) = base_val.cxx_ty.non_ref().unqualified() else {
                return Err("`->` base is not a pointer".to_string());
            };
            let is_c = inner.is_const_qualified();
            let CxxType::Class(cid) = *inner.unqualified() else {
                return Err("`->` pointer does not point to a struct/class".to_string());
            };
            (cid, base_val.op, is_c)
        } else {
            let is_c = base_val.cxx_ty.non_ref().is_const_qualified();
            let CxxType::Class(cid) = *base_val.cxx_ty.non_ref().unqualified() else {
                return Err("`.` base is not a struct/class".to_string());
            };
            let ptr = self.struct_addr_op(&base_val)?;
            (cid, ptr, is_c)
        };

        // Check `static constexpr` member accessed via `obj.kRank`!
        if let Some((scty, scval)) = self.compiler.classes[cid.0 as usize]
            .static_consts
            .get(field)
            .cloned()
        {
            let hty = scty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
            let op = self.const_val_to_hir_op(&scval, hty);
            return Ok(LoweredVal {
                op,
                cxx_ty: scty,
                is_lval: false,
                lval: None,
            });
        }

        let cls_fields = self.compiler.classes[cid.0 as usize].fields.clone();
        let (fidx, (_, fty_ref, _)) = cls_fields
            .iter()
            .enumerate()
            .find(|(_, (fnm, _, _))| fnm == field)
            .ok_or_else(|| {
                format!(
                    "unknown field `{field}` on `{}`",
                    self.compiler.classes[cid.0 as usize].canonical_key
                )
            })?;
        let mut fty = fty_ref.clone();
        if base_is_const && !fty.is_ref() && !fty.is_const_qualified() {
            fty = CxxType::Const(Box::new(fty));
        }
        self.access_struct_field(cid, base_ptr, fidx, fty, true)
    }

    fn access_struct_field(
        &mut self,
        cid: ClassId,
        base_ptr: HirOpId,
        fidx: usize,
        fty: CxxType,
        is_lval: bool,
    ) -> Result<LoweredVal, String> {
        let sid = self.compiler.classes[cid.0 as usize].struct_id;
        let f_hir = fty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
        let field_op = self.push_op(
            HirOpKind::Field {
                base: base_ptr,
                struct_id: sid,
                field_idx: fidx as u16,
                is_arrow: true,
            },
            f_hir,
        );
        // If the struct field itself is a reference capture (`int&` stored in a `[&]` lambda closure!),
        // automatically dereference the stored pointer!
        if fty.is_ref() {
            return Ok(self.deref_reference_ptr(field_op, &fty));
        }
        Ok(LoweredVal {
            op: field_op,
            cxx_ty: fty,
            is_lval,
            lval: Some(HirLValue::Field {
                base: base_ptr,
                struct_id: sid,
                field_idx: fidx as u16,
                is_arrow: true,
            }),
        })
    }

    fn lower_index_expr(
        &mut self,
        base_e: &CxxExpr,
        idx_e: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let base_val = self.lower_expr(base_e, scope, out)?;
        let idx_val = self.lower_expr(idx_e, scope, out)?;

        // Overloaded `operator[]` on class/struct (`obj[idx]`)!
        if let CxxType::Class(cid) = *base_val.cxx_ty.non_ref().unqualified() {
            let allows_nonconst = !base_val.cxx_ty.non_ref().is_const_qualified();
            let fid = self.compiler.resolve_method_call(
                cid,
                "operator[]",
                None,
                std::slice::from_ref(&idx_val.cxx_ty),
                allows_nonconst,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
            )?;
            let this_ptr = self.struct_addr_op(&base_val)?;
            return self.emit_call_to_func_instance(
                fid,
                Some(this_ptr),
                std::slice::from_ref(&idx_val),
                scope,
                out,
            );
        }

        let CxxType::Ptr(elem_cxx) = base_val.cxx_ty.non_ref().unqualified().clone() else {
            return Err("subscripted value is neither a pointer nor a class with `operator[]`".to_string());
        };
        let elem_hir = elem_cxx.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
        let idx_op = self.coerce_cxx_scalar(&idx_val, &CxxType::Builtin(BuiltinType::Long));
        let op = self.push_op(
            HirOpKind::Index {
                base: base_val.op,
                index: idx_op,
            },
            elem_hir,
        );
        Ok(LoweredVal {
            op,
            cxx_ty: (*elem_cxx).clone(),
            is_lval: true,
            lval: Some(HirLValue::Index {
                base: base_val.op,
                index: idx_op,
            }),
        })
    }

    fn lower_unary_expr(
        &mut self,
        op: UnaryOp,
        inner: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        match op {
            UnaryOp::Plus => self.lower_expr(inner, scope, out),
            UnaryOp::AddrOf => {
                let val = self.lower_expr(inner, scope, out)?;
                let lv = val
                    .lval
                    .as_ref()
                    .ok_or_else(|| "cannot take address `&` of rvalue".to_string())?;
                let inner_ty = val.cxx_ty.non_ref().clone();
                let elem_hir =
                    inner_ty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                let addr = self.address_of_lvalue(lv, elem_hir);
                Ok(LoweredVal {
                    op: addr,
                    cxx_ty: CxxType::Ptr(Box::new(inner_ty)),
                    is_lval: false,
                    lval: None,
                })
            }
            UnaryOp::Deref => {
                let ptr_val = self.lower_expr(inner, scope, out)?;
                let CxxType::Ptr(elem_cxx) = ptr_val.cxx_ty.non_ref().unqualified().clone() else {
                    return Err("cannot dereference non-pointer expression".to_string());
                };
                let elem_hir =
                    elem_cxx.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                let deref = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::Deref,
                        arg: ptr_val.op,
                    },
                    elem_hir,
                );
                Ok(LoweredVal {
                    op: deref,
                    cxx_ty: (*elem_cxx).clone(),
                    is_lval: true,
                    lval: Some(HirLValue::Deref(ptr_val.op)),
                })
            }
            UnaryOp::Neg => {
                let v = self.lower_expr(inner, scope, out)?;
                let res_ty = if v.cxx_ty.is_float() {
                    CxxType::Builtin(BuiltinType::Float)
                } else {
                    common_cxx_numeric_type(&v.cxx_ty, &v.cxx_ty)
                };
                let arg = self.coerce_cxx_scalar(&v, &res_ty);
                let hty = self.ops[arg.0 as usize].ty;
                let neg = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::Neg,
                        arg,
                    },
                    hty,
                );
                Ok(LoweredVal {
                    op: neg,
                    cxx_ty: res_ty,
                    is_lval: false,
                    lval: None,
                })
            }
            UnaryOp::BitNot => {
                let v = self.lower_expr(inner, scope, out)?;
                let res_ty = common_cxx_numeric_type(&v.cxx_ty, &v.cxx_ty);
                let arg = self.coerce_cxx_scalar(&v, &res_ty);
                let hty = self.ops[arg.0 as usize].ty;
                let bn = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::BitNot,
                        arg,
                    },
                    hty,
                );
                Ok(LoweredVal {
                    op: bn,
                    cxx_ty: res_ty,
                    is_lval: false,
                    lval: None,
                })
            }
            UnaryOp::LogNot => {
                let v = self.lower_expr(inner, scope, out)?;
                let cond_i32 = self.to_cond_op(&v);
                let inv_i32 = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::LogNot,
                        arg: cond_i32,
                    },
                    HirTypeTable::I32,
                );
                let b8 = self.coerce_hir_op(inv_i32, HirTypeTable::I8);
                Ok(LoweredVal {
                    op: b8,
                    cxx_ty: CxxType::bool_ty(),
                    is_lval: false,
                    lval: None,
                })
            }
            UnaryOp::PreInc | UnaryOp::PostInc | UnaryOp::PreDec | UnaryOp::PostDec => {
                let v = self.lower_expr(inner, scope, out)?;
                let lv = v
                    .lval
                    .clone()
                    .ok_or_else(|| "operand of `++`/`--` must be a modifiable lvalue".to_string())?;
                let hty = self.ops[v.op.0 as usize].ty;
                let save_old = matches!(op, UnaryOp::PostInc | UnaryOp::PostDec);
                let old_op = if save_old {
                    let tname = self.fresh_tmp_name("post_old");
                    let tsym = self.declare_raw_sym(tname, hty, scope, false);
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: tsym,
                            init: Some(v.op),
                        },
                        scope,
                    ));
                    Some(self.push_op(HirOpKind::Var(tsym), hty))
                } else {
                    None
                };

                let is_inc = matches!(op, UnaryOp::PreInc | UnaryOp::PostInc);
                let updated = if let CxxType::Ptr(elem_cxx) = v.cxx_ty.decay() {
                    let elem_hir =
                        elem_cxx.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                    let delta = if is_inc { 1 } else { -1 };
                    let idx = self.push_op(HirOpKind::ConstInt(delta), HirTypeTable::I64);
                    let elem = self.push_op(
                        HirOpKind::Index {
                            base: v.op,
                            index: idx,
                        },
                        elem_hir,
                    );
                    self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::AddrOf,
                            arg: elem,
                        },
                        hty,
                    )
                } else {
                    let one = if hty == HirTypeTable::F32 {
                        self.push_op(HirOpKind::ConstFloat(1.0), HirTypeTable::F32)
                    } else {
                        self.push_op(HirOpKind::ConstInt(1), hty)
                    };
                    self.push_op(
                        HirOpKind::Binary {
                            op: if is_inc { HirBinOp::Add } else { HirBinOp::Sub },
                            lhs: v.op,
                            rhs: one,
                        },
                        hty,
                    )
                };
                out.push(self.push_stmt(
                    HirStmt::Assign {
                        target: lv.clone(),
                        value: updated,
                    },
                    scope,
                ));
                if let Some(old) = old_op {
                    Ok(LoweredVal {
                        op: old,
                        cxx_ty: v.cxx_ty.decay(),
                        is_lval: false,
                        lval: None,
                    })
                } else {
                    Ok(LoweredVal {
                        op: updated,
                        cxx_ty: v.cxx_ty,
                        is_lval: true,
                        lval: Some(lv),
                    })
                }
            }
        }
    }

    fn lower_binary_expr(
        &mut self,
        op: BinOp,
        lhs_e: &CxxExpr,
        rhs_e: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        if op == BinOp::Comma {
            let _ = self.lower_expr(lhs_e, scope, out)?;
            return self.lower_expr(rhs_e, scope, out);
        }

        // Check overloaded binary / compound-assignment operators on class/struct operands!
        let lhs_val = self.lower_expr(lhs_e, scope, out)?;

        // Short-circuit `&&` / `||` on built-in types BEFORE evaluating `rhs_e`!
        if matches!(op, BinOp::LogAnd | BinOp::LogOr)
            && !matches!(lhs_val.cxx_ty.non_ref().unqualified(), CxxType::Class(_))
        {
            let l_cond = self.to_cond_op(&lhs_val);
            let mut rhs_stmts = Vec::new();
            let rhs_val = self.lower_expr(rhs_e, scope, &mut rhs_stmts)?;
            if rhs_stmts.is_empty() {
                let r_cond = self.to_cond_op(&rhs_val);
                let bop = if op == BinOp::LogAnd {
                    HirBinOp::LogAnd
                } else {
                    HirBinOp::LogOr
                };
                let b32 = self.push_op(
                    HirOpKind::Binary {
                        op: bop,
                        lhs: l_cond,
                        rhs: r_cond,
                    },
                    HirTypeTable::I32,
                );
                let b8 = self.coerce_hir_op(b32, HirTypeTable::I8);
                return Ok(LoweredVal {
                    op: b8,
                    cxx_ty: CxxType::bool_ty(),
                    is_lval: false,
                    lval: None,
                });
            }
            // RHS emitted statements (e.g. call / temporary): lower short-circuit via `HirStmt::If`!
            let res_name = self.fresh_tmp_name("sc_bool");
            let res_sym = self.declare_raw_sym(res_name, HirTypeTable::I8, scope, false);
            let default_bit = i64::from(op == BinOp::LogOr);
            let def_op = self.push_op(HirOpKind::ConstInt(default_bit), HirTypeTable::I8);
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym: res_sym,
                    init: Some(def_op),
                },
                scope,
            ));
            let r_cond = self.to_cond_op(&rhs_val);
            let r_b8 = self.coerce_hir_op(r_cond, HirTypeTable::I8);
            rhs_stmts.push(self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Var(res_sym),
                    value: r_b8,
                },
                scope,
            ));
            let rhs_slice = self.pack_slice(&rhs_stmts);
            let (then_slice, else_slice) = if op == BinOp::LogAnd {
                (rhs_slice, (0, 0))
            } else {
                ((0, 0), rhs_slice)
            };
            out.push(self.push_stmt(
                HirStmt::If {
                    cond: l_cond,
                    then_slice,
                    else_slice,
                },
                scope,
            ));
            return Ok(LoweredVal {
                op: self.push_op(HirOpKind::Var(res_sym), HirTypeTable::I8),
                cxx_ty: CxxType::bool_ty(),
                is_lval: false,
                lval: None,
            });
        }

        let rhs_val = self.lower_expr(rhs_e, scope, out)?;

        // Class/Struct overloaded operator resolution (`lhs.operator<op>(rhs)` or free `operator<op>(lhs, rhs)`)!
        if matches!(lhs_val.cxx_ty.non_ref().unqualified(), CxxType::Class(_))
            || matches!(rhs_val.cxx_ty.non_ref().unqualified(), CxxType::Class(_))
        {
            if let Some(opk) = op.to_operator_kind() {
                let op_name = operator_func_name(opk);
                // 1. Try member operator on `lhs`
                if let CxxType::Class(cid) = *lhs_val.cxx_ty.non_ref().unqualified() {
                    let allows_nc = !lhs_val.cxx_ty.non_ref().is_const_qualified();
                    if let Ok(fid) = self.compiler.resolve_method_call(
                        cid,
                        op_name,
                        None,
                        std::slice::from_ref(&rhs_val.cxx_ty),
                        allows_nc,
                        &self.ns_path,
                        self.enclosing_class,
                        &self.subst_env,
                    ) {
                        let this_ptr = self.struct_addr_op(&lhs_val)?;
                        return self.emit_call_to_func_instance(
                            fid,
                            Some(this_ptr),
                            std::slice::from_ref(&rhs_val),
                            scope,
                            out,
                        );
                    }
                }
                // 2. Try free-function `operator<op>(lhs, rhs)` (including ADL in operand class namespace!)
                let mut search_ns = self.ns_path.clone();
                if let CxxType::Class(cid) = *lhs_val.cxx_ty.non_ref().unqualified() {
                    if search_ns.is_empty() {
                        search_ns = self.compiler.classes[cid.0 as usize].ns_path.clone();
                    }
                }
                let qn = CxxQualName::simple(op_name.to_string());
                let atys = [lhs_val.cxx_ty.clone(), rhs_val.cxx_ty.clone()];
                let alvs = [lhs_val.is_lval, rhs_val.is_lval];
                if let Ok(fid) = self.compiler.resolve_free_or_static_call(
                    &qn,
                    &atys,
                    &alvs,
                    &search_ns,
                    self.enclosing_class,
                    &self.subst_env,
                ) {
                    return self.emit_call_to_func_instance(
                        fid,
                        None,
                        &[lhs_val, rhs_val],
                        scope,
                        out,
                    );
                }
            }
        }

        // Default struct copy assignment `s1 = s2`
        if op == BinOp::Assign {
            let lv = lhs_val
                .lval
                .clone()
                .ok_or_else(|| "left-hand side of `=` is not an lvalue".to_string())?;
            if matches!(lhs_val.cxx_ty.non_ref().unqualified(), CxxType::Class(_)) {
                out.push(self.push_stmt(
                    HirStmt::Assign {
                        target: lv.clone(),
                        value: rhs_val.op,
                    },
                    scope,
                ));
                return Ok(LoweredVal {
                    op: lhs_val.op,
                    cxx_ty: lhs_val.cxx_ty,
                    is_lval: true,
                    lval: Some(lv),
                });
            }
            let coerced = self.coerce_cxx_scalar(&rhs_val, &lhs_val.cxx_ty.decay());
            out.push(self.push_stmt(
                HirStmt::Assign {
                    target: lv.clone(),
                    value: coerced,
                },
                scope,
            ));
            return Ok(LoweredVal {
                op: coerced,
                cxx_ty: lhs_val.cxx_ty,
                is_lval: true,
                lval: Some(lv),
            });
        }

        // Compound assignment `+=`, `-=`, `*=`, `/=`, ...
        if let Some(base_op) = op.compound_base() {
            let lv = lhs_val
                .lval
                .clone()
                .ok_or_else(|| "left-hand side of compound assignment is not an lvalue".to_string())?;
            let computed = self.eval_scalar_binary_values(base_op, &lhs_val, &rhs_val)?;
            let coerced = self.coerce_cxx_scalar(&computed, &lhs_val.cxx_ty.decay());
            out.push(self.push_stmt(
                HirStmt::Assign {
                    target: lv.clone(),
                    value: coerced,
                },
                scope,
            ));
            return Ok(LoweredVal {
                op: coerced,
                cxx_ty: lhs_val.cxx_ty,
                is_lval: true,
                lval: Some(lv),
            });
        }

        self.eval_scalar_binary_values(op, &lhs_val, &rhs_val)
    }

    fn eval_scalar_binary_values(
        &mut self,
        op: BinOp,
        lhs_val: &LoweredVal,
        rhs_val: &LoweredVal,
    ) -> Result<LoweredVal, String> {
        let ld = lhs_val.cxx_ty.decay();
        let rd = rhs_val.cxx_ty.decay();

        // Pointer arithmetic (`ptr + k`, `k + ptr`, `ptr - k`, `ptr - ptr`)
        match (op, &ld, &rd) {
            (BinOp::Add, CxxType::Ptr(inner), _) if is_numeric_cxx(&rd) => {
                let elem_hir =
                    inner.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                let pty = self.ops[lhs_val.op.0 as usize].ty;
                let idx = self.coerce_cxx_scalar(rhs_val, &CxxType::Builtin(BuiltinType::Long));
                let elem = self.push_op(
                    HirOpKind::Index {
                        base: lhs_val.op,
                        index: idx,
                    },
                    elem_hir,
                );
                let addr = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: elem,
                    },
                    pty,
                );
                return Ok(LoweredVal {
                    op: addr,
                    cxx_ty: ld,
                    is_lval: false,
                    lval: None,
                });
            }
            (BinOp::Add, _, CxxType::Ptr(inner)) if is_numeric_cxx(&ld) => {
                let elem_hir =
                    inner.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                let pty = self.ops[rhs_val.op.0 as usize].ty;
                let idx = self.coerce_cxx_scalar(lhs_val, &CxxType::Builtin(BuiltinType::Long));
                let elem = self.push_op(
                    HirOpKind::Index {
                        base: rhs_val.op,
                        index: idx,
                    },
                    elem_hir,
                );
                let addr = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: elem,
                    },
                    pty,
                );
                return Ok(LoweredVal {
                    op: addr,
                    cxx_ty: rd,
                    is_lval: false,
                    lval: None,
                });
            }
            (BinOp::Sub, CxxType::Ptr(inner), _) if is_numeric_cxx(&rd) => {
                let elem_hir =
                    inner.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                let pty = self.ops[lhs_val.op.0 as usize].ty;
                let idx = self.coerce_cxx_scalar(rhs_val, &CxxType::Builtin(BuiltinType::Long));
                let neg_idx = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::Neg,
                        arg: idx,
                    },
                    HirTypeTable::I64,
                );
                let elem = self.push_op(
                    HirOpKind::Index {
                        base: lhs_val.op,
                        index: neg_idx,
                    },
                    elem_hir,
                );
                let addr = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: elem,
                    },
                    pty,
                );
                return Ok(LoweredVal {
                    op: addr,
                    cxx_ty: ld,
                    is_lval: false,
                    lval: None,
                });
            }
            (BinOp::Sub, CxxType::Ptr(inner), CxxType::Ptr(_)) => {
                let elem_hir =
                    inner.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
                let stride = i64::from(self.compiler.types.size_of(elem_hir).max(1));
                let l64 = self.coerce_hir_op(lhs_val.op, HirTypeTable::I64);
                let r64 = self.coerce_hir_op(rhs_val.op, HirTypeTable::I64);
                let diff = self.push_op(
                    HirOpKind::Binary {
                        op: HirBinOp::Sub,
                        lhs: l64,
                        rhs: r64,
                    },
                    HirTypeTable::I64,
                );
                let out_op = if stride == 1 {
                    diff
                } else {
                    let s_op = self.push_op(HirOpKind::ConstInt(stride), HirTypeTable::I64);
                    self.push_op(
                        HirOpKind::Binary {
                            op: HirBinOp::Div,
                            lhs: diff,
                            rhs: s_op,
                        },
                        HirTypeTable::I64,
                    )
                };
                return Ok(LoweredVal {
                    op: out_op,
                    cxx_ty: CxxType::Builtin(BuiltinType::Long),
                    is_lval: false,
                    lval: None,
                });
            }
            _ => {}
        }

        let (hir_op, is_cmp) = match op {
            BinOp::Add => (HirBinOp::Add, false),
            BinOp::Sub => (HirBinOp::Sub, false),
            BinOp::Mul => (HirBinOp::Mul, false),
            BinOp::Div => (HirBinOp::Div, false),
            BinOp::Rem => (HirBinOp::Rem, false),
            BinOp::BitAnd => (HirBinOp::BitAnd, false),
            BinOp::BitOr => (HirBinOp::BitOr, false),
            BinOp::BitXor => (HirBinOp::BitXor, false),
            BinOp::Shl => (HirBinOp::Shl, false),
            BinOp::Shr => (HirBinOp::Shr, false),
            BinOp::Eq => (HirBinOp::Eq, true),
            BinOp::Ne => (HirBinOp::Ne, true),
            BinOp::Lt => (HirBinOp::Lt, true),
            BinOp::Le => (HirBinOp::Le, true),
            BinOp::Gt => (HirBinOp::Gt, true),
            BinOp::Ge => (HirBinOp::Ge, true),
            _ => return Err(format!("unsupported scalar binary op `{op:?}`")),
        };

        // Pointer / `nullptr` comparisons promote to 64-bit `U64`!
        let involves_ptr = matches!(ld, CxxType::Ptr(_) | CxxType::Builtin(BuiltinType::Nullptr))
            || matches!(rd, CxxType::Ptr(_) | CxxType::Builtin(BuiltinType::Nullptr));
        if is_cmp && involves_ptr {
            let l = self.coerce_hir_op(lhs_val.op, HirTypeTable::U64);
            let r = self.coerce_hir_op(rhs_val.op, HirTypeTable::U64);
            let c32 = self.push_op(
                HirOpKind::Binary {
                    op: hir_op,
                    lhs: l,
                    rhs: r,
                },
                HirTypeTable::I32,
            );
            let b8 = self.coerce_hir_op(c32, HirTypeTable::I8);
            return Ok(LoweredVal {
                op: b8,
                cxx_ty: CxxType::bool_ty(),
                is_lval: false,
                lval: None,
            });
        }

        let common_cxx = if matches!(op, BinOp::Shl | BinOp::Shr) {
            common_cxx_numeric_type(&ld, &ld)
        } else {
            common_cxx_numeric_type(&ld, &rd)
        };

        // Exact unsigned 32-bit `uint32_t` handling via zero-extended `U64` for `/`, `%`, `>>`, `<`, `<=`, `>`, `>=`!
        if common_cxx.is_unsigned_32()
            && matches!(
                op,
                BinOp::Div
                    | BinOp::Rem
                    | BinOp::Shr
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
            )
        {
            let l32 = self.coerce_cxx_scalar(lhs_val, &common_cxx);
            let r32 = self.coerce_cxx_scalar(rhs_val, &common_cxx);
            let lu64 = self.zext_i32_to_u64(l32);
            let ru64 = self.zext_i32_to_u64(r32);
            if is_cmp {
                let c32 = self.push_op(
                    HirOpKind::Binary {
                        op: hir_op,
                        lhs: lu64,
                        rhs: ru64,
                    },
                    HirTypeTable::I32,
                );
                let b8 = self.coerce_hir_op(c32, HirTypeTable::I8);
                return Ok(LoweredVal {
                    op: b8,
                    cxx_ty: CxxType::bool_ty(),
                    is_lval: false,
                    lval: None,
                });
            }
            let res64 = self.push_op(
                HirOpKind::Binary {
                    op: hir_op,
                    lhs: lu64,
                    rhs: ru64,
                },
                HirTypeTable::U64,
            );
            let res32 = self.coerce_hir_op(res64, HirTypeTable::I32);
            return Ok(LoweredVal {
                op: res32,
                cxx_ty: common_cxx,
                is_lval: false,
                lval: None,
            });
        }

        let common_hir =
            common_cxx.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
        let lhs_op = self.coerce_cxx_scalar(lhs_val, &common_cxx);
        let rhs_op = if matches!(op, BinOp::Shl | BinOp::Shr) {
            let r = self.coerce_cxx_scalar(rhs_val, &CxxType::i32_ty());
            self.coerce_hir_op(r, common_hir)
        } else {
            self.coerce_cxx_scalar(rhs_val, &common_cxx)
        };

        if is_cmp {
            let c32 = self.push_op(
                HirOpKind::Binary {
                    op: hir_op,
                    lhs: lhs_op,
                    rhs: rhs_op,
                },
                HirTypeTable::I32,
            );
            let b8 = self.coerce_hir_op(c32, HirTypeTable::I8);
            Ok(LoweredVal {
                op: b8,
                cxx_ty: CxxType::bool_ty(),
                is_lval: false,
                lval: None,
            })
        } else {
            let res = self.push_op(
                HirOpKind::Binary {
                    op: hir_op,
                    lhs: lhs_op,
                    rhs: rhs_op,
                },
                common_hir,
            );
            Ok(LoweredVal {
                op: res,
                cxx_ty: common_cxx,
                is_lval: false,
                lval: None,
            })
        }
    }

    fn lower_ternary_expr(
        &mut self,
        cond_e: &CxxExpr,
        then_e: &CxxExpr,
        else_e: &CxxExpr,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let cond_v = self.lower_expr(cond_e, scope, out)?;
        let cond_op = self.to_cond_op(&cond_v);

        let then_scope = self.push_scope(Some(scope));
        let mut then_stmts = Vec::new();
        let then_v = self.lower_expr(then_e, then_scope, &mut then_stmts)?;

        let else_scope = self.push_scope(Some(scope));
        let mut else_stmts = Vec::new();
        let else_v = self.lower_expr(else_e, else_scope, &mut else_stmts)?;

        if then_v.cxx_ty.is_void() {
            self.emit_scope_exit_raii(then_scope, &mut then_stmts);
            self.emit_scope_exit_raii(else_scope, &mut else_stmts);
            let then_slice = self.pack_slice(&then_stmts);
            let else_slice = self.pack_slice(&else_stmts);
            out.push(self.push_stmt(
                HirStmt::If {
                    cond: cond_op,
                    then_slice,
                    else_slice,
                },
                scope,
            ));
            return Ok(LoweredVal {
                op: cond_op,
                cxx_ty: CxxType::void(),
                is_lval: false,
                lval: None,
            });
        }

        let res_cxx = if then_v.cxx_ty.decay() == else_v.cxx_ty.decay() {
            then_v.cxx_ty.decay()
        } else {
            common_cxx_numeric_type(&then_v.cxx_ty, &else_v.cxx_ty)
        };
        let res_hir = res_cxx.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
        let tmp_name = self.fresh_tmp_name("tern");
        let tmp_sym = self.declare_raw_sym(tmp_name, res_hir, scope, false);
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: tmp_sym,
                init: None,
            },
            scope,
        ));

        let tv_op = if matches!(res_cxx.unqualified(), CxxType::Class(_)) {
            then_v.op
        } else {
            self.coerce_cxx_scalar(&then_v, &res_cxx)
        };
        then_stmts.push(self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Var(tmp_sym),
                value: tv_op,
            },
            then_scope,
        ));
        self.emit_scope_exit_raii(then_scope, &mut then_stmts);

        let ev_op = if matches!(res_cxx.unqualified(), CxxType::Class(_)) {
            else_v.op
        } else {
            self.coerce_cxx_scalar(&else_v, &res_cxx)
        };
        else_stmts.push(self.push_stmt(
            HirStmt::Assign {
                target: HirLValue::Var(tmp_sym),
                value: ev_op,
            },
            else_scope,
        ));
        self.emit_scope_exit_raii(else_scope, &mut else_stmts);

        let then_slice = self.pack_slice(&then_stmts);
        let else_slice = self.pack_slice(&else_stmts);
        out.push(self.push_stmt(
            HirStmt::If {
                cond: cond_op,
                then_slice,
                else_slice,
            },
            scope,
        ));
        self.register_raii_if_needed(scope, tmp_sym, &res_cxx);
        Ok(LoweredVal {
            op: self.push_op(HirOpKind::Var(tmp_sym), res_hir),
            cxx_ty: res_cxx,
            is_lval: false,
            lval: Some(HirLValue::Var(tmp_sym)),
        })
    }

    fn lower_fold_expr(
        &mut self,
        op: BinOp,
        lhs: &CxxExpr,
        rhs: Option<&CxxExpr>,
        is_unary_left: bool,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        // Desugar C++17 fold expression into concrete nested `CxxExpr::Binary` tree and lower!
        let desugared = if let Some(rhs_e) = rhs {
            if CxxCompiler::<B>::expr_mentions_pack(lhs, &self.subst_env) {
                // Binary right fold `(E_0 op (E_1 op (... op Init)))`
                let elems = self.compiler.expand_pack_pattern_expr(lhs, &self.subst_env)?;
                let mut acc = rhs_e.clone();
                for e in elems.into_iter().rev() {
                    acc = CxxExpr::Binary {
                        op,
                        lhs: Box::new(e),
                        rhs: Box::new(acc),
                    };
                }
                acc
            } else {
                // Binary left fold `(((Init op E_0) op E_1) op ...)`
                let elems = self.compiler.expand_pack_pattern_expr(rhs_e, &self.subst_env)?;
                let mut acc = lhs.clone();
                for e in elems {
                    acc = CxxExpr::Binary {
                        op,
                        lhs: Box::new(acc),
                        rhs: Box::new(e),
                    };
                }
                acc
            }
        } else {
            let elems = self.compiler.expand_pack_pattern_expr(lhs, &self.subst_env)?;
            if elems.is_empty() {
                match op {
                    BinOp::LogAnd => CxxExpr::BoolLit(true),
                    BinOp::LogOr => CxxExpr::BoolLit(false),
                    BinOp::Add | BinOp::BitOr | BinOp::BitXor => CxxExpr::IntLit {
                        val: 0,
                        builtin: BuiltinType::Int,
                    },
                    BinOp::Mul => CxxExpr::IntLit {
                        val: 1,
                        builtin: BuiltinType::Int,
                    },
                    BinOp::BitAnd => CxxExpr::IntLit {
                        val: -1,
                        builtin: BuiltinType::Int,
                    },
                    BinOp::Comma => {
                        return Ok(LoweredVal {
                            op: self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32),
                            cxx_ty: CxxType::void(),
                            is_lval: false,
                            lval: None,
                        });
                    }
                    _ => {
                        return Err(format!(
                            "empty parameter pack in unary fold expression with `{op:?}`"
                        ))
                    }
                }
            } else if is_unary_left {
                let mut it = elems.into_iter();
                let mut acc = it.next().unwrap();
                for e in it {
                    acc = CxxExpr::Binary {
                        op,
                        lhs: Box::new(acc),
                        rhs: Box::new(e),
                    };
                }
                acc
            } else {
                let mut it = elems.into_iter().rev();
                let mut acc = it.next().unwrap();
                for e in it {
                    acc = CxxExpr::Binary {
                        op,
                        lhs: Box::new(e),
                        rhs: Box::new(acc),
                    };
                }
                acc
            }
        };
        self.lower_expr(&desugared, scope, out)
    }

    fn lower_call_expr(
        &mut self,
        callee_e: &CxxExpr,
        raw_args: &[CxxCallArg],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        // A class temporary spelled as a call (`ns::Vec2(3, 4)`) is a construction. It evaluates
        // its arguments itself, so this is decided before they are evaluated below (they must
        // run exactly once). A local functor / data member or a member function of the same
        // name hides the class name, as in C++ name lookup.
        if let CxxExpr::Name(qn) = callee_e {
            let names_object = qn.as_single_ident().is_some_and(|single| {
                self.lookup_local(single, scope).is_some()
                    || (self.this_sym.is_some()
                        && self.enclosing_class.is_some_and(|cid| {
                            self.compiler.classes[cid.0 as usize]
                                .fields
                                .iter()
                                .any(|(fnm, _, _)| fnm == single)
                        }))
            });
            let names_method = !qn.global_root
                && qn.segments.len() == 1
                && self.enclosing_class.is_some_and(|cid| {
                    self.compiler.classes[cid.0 as usize]
                        .method_ast_ids
                        .iter()
                        .any(|&mid| self.compiler.func_asts[mid].name == qn.segments[0].0)
                });
            if !names_object
                && !names_method
                && self
                    .compiler
                    .resolve_class_group_fq(&self.ns_path, qn, qn.segments.len())
                    .is_some()
            {
                // Same expression: lowered at this nesting depth, so a result slot offered to
                // the call applies to the construction (no extra temporary).
                return self.lower_expr_inner(
                    &CxxExpr::Construct {
                        ty: CxxTypeExpr::Named(qn.clone()),
                        args: raw_args.to_vec(),
                        is_brace: false,
                    },
                    scope,
                    out,
                );
            }
        }

        let exp_args = self.compiler.expand_call_args(raw_args, &self.subst_env)?;
        let mut lowered_args = Vec::with_capacity(exp_args.len());
        let mut arg_tys = Vec::with_capacity(exp_args.len());
        let mut arg_lvals = Vec::with_capacity(exp_args.len());
        for ae in &exp_args {
            let lv = self.lower_expr(ae, scope, out)?;
            arg_tys.push(lv.cxx_ty.clone());
            arg_lvals.push(lv.is_lval);
            lowered_args.push(lv);
        }

        // 1. Explicit member method call `obj.method(args...)` / `ptr->method<T>(args...)`
        if let CxxExpr::Member {
            base,
            field,
            is_arrow,
            template_args,
        } = callee_e
        {
            let base_val = self.lower_expr(base, scope, out)?;
            let (cid, base_ptr, allows_nc) = if *is_arrow {
                let CxxType::Ptr(inner) = base_val.cxx_ty.non_ref().unqualified() else {
                    return Err("`->` method call base is not a pointer".to_string());
                };
                let nc = !inner.is_const_qualified();
                let CxxType::Class(cid) = *inner.unqualified() else {
                    return Err("`->` target is not a struct/class".to_string());
                };
                (cid, base_val.op, nc)
            } else {
                let nc = !base_val.cxx_ty.non_ref().is_const_qualified();
                let CxxType::Class(cid) = *base_val.cxx_ty.non_ref().unqualified() else {
                    return Err("`.` method call base is not a struct/class".to_string());
                };
                let ptr = self.struct_addr_op(&base_val)?;
                (cid, ptr, nc)
            };
            let fid = self.compiler.resolve_method_call(
                cid,
                field,
                template_args.as_deref(),
                &arg_tys,
                allows_nc,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
            )?;
            let has_this = self.compiler.func_instances[fid.0 as usize].has_this;
            return self.emit_call_to_func_instance(
                fid,
                has_this.then_some(base_ptr),
                &lowered_args,
                scope,
                out,
            );
        }

        // 2. Identifier / Qualified name call: could be:
        //    (a) A local functor / lambda variable `fn(args...)` -> `fn.operator()(args...)`!
        //    (b) An implicit `this->method(args...)` inside a class method!
        //    (c) A class temporary construction `ClassName(args...)` (handled above, before the
        //        arguments are evaluated)!
        //    (d) A free/namespaced function or function template `foo(args...)` / `ns::bar<T>(args...)`!
        if let CxxExpr::Name(qn) = callee_e {
            if let Some(single) = qn.as_single_ident() {
                // (a) Local functor / lambda variable `fn(...)`!
                if self.lookup_local(single, scope).is_some()
                    || (self.enclosing_class.is_some()
                        && self.this_sym.is_some()
                        && self.compiler.classes[self.enclosing_class.unwrap().0 as usize]
                            .fields
                            .iter()
                            .any(|(fnm, _, _)| fnm == single))
                {
                    let obj_val = self.lower_name_expr(qn, scope)?;
                    if let CxxType::Class(cid) = *obj_val.cxx_ty.non_ref().unqualified() {
                        let allows_nc = !obj_val.cxx_ty.non_ref().is_const_qualified();
                        let fid = self.compiler.resolve_method_call(
                            cid,
                            "operator()",
                            None,
                            &arg_tys,
                            allows_nc,
                            &self.ns_path,
                            self.enclosing_class,
                            &self.subst_env,
                        )?;
                        let this_ptr = self.struct_addr_op(&obj_val)?;
                        return self.emit_call_to_func_instance(
                            fid,
                            Some(this_ptr),
                            &lowered_args,
                            scope,
                            out,
                        );
                    }
                }
            }

            // (b) Implicit `this->method(...)` or `Class::static_method(...)` inside class method!
            if !qn.global_root && qn.segments.len() == 1 {
                if let Some(cid) = self.enclosing_class {
                    let (mname, mtargs) = &qn.segments[0];
                    let has_method = self.compiler.classes[cid.0 as usize]
                        .method_ast_ids
                        .iter()
                        .any(|&mid| self.compiler.func_asts[mid].name == *mname);
                    if has_method {
                        let allows_nc = !self.compiler.func_instances[self.inst_id.0 as usize]
                            .is_const_method;
                        if let Ok(fid) = self.compiler.resolve_method_call(
                            cid,
                            mname,
                            mtargs.as_deref(),
                            &arg_tys,
                            allows_nc,
                            &self.ns_path,
                            self.enclosing_class,
                            &self.subst_env,
                        ) {
                            let this_ptr = if self.compiler.func_instances[fid.0 as usize].has_this
                            {
                                let tsym = self.this_sym.ok_or_else(|| {
                                    format!("cannot call non-static method `{mname}` without `this`")
                                })?;
                                Some(self.push_op(
                                    HirOpKind::Var(tsym),
                                    self.symbols[tsym.0 as usize].ty,
                                ))
                            } else {
                                None
                            };
                            return self.emit_call_to_func_instance(
                                fid,
                                this_ptr,
                                &lowered_args,
                                scope,
                                out,
                            );
                        }
                    }
                }
            }

            // (d) Free / namespaced / static function or function template call!
            let fid = self.compiler.resolve_free_or_static_call(
                qn,
                &arg_tys,
                &arg_lvals,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
            )?;
            return self.emit_call_to_func_instance(fid, None, &lowered_args, scope, out);
        }

        // 3. Arbitrary functor expression `expr(args...)` (e.g. `Layout<...>{}(i, j)` or `([=](int x){...})(5)`)!
        let obj_val = self.lower_expr(callee_e, scope, out)?;
        if let CxxType::Class(cid) = *obj_val.cxx_ty.non_ref().unqualified() {
            let allows_nc = !obj_val.cxx_ty.non_ref().is_const_qualified();
            let fid = self.compiler.resolve_method_call(
                cid,
                "operator()",
                None,
                &arg_tys,
                allows_nc,
                &self.ns_path,
                self.enclosing_class,
                &self.subst_env,
            )?;
            let this_ptr = self.struct_addr_op(&obj_val)?;
            return self.emit_call_to_func_instance(
                fid,
                Some(this_ptr),
                &lowered_args,
                scope,
                out,
            );
        }

        Err("callee is not a function or callable object with `operator()`".to_string())
    }

    fn emit_call_to_func_instance(
        &mut self,
        fid: FuncInstanceId,
        this_ptr: Option<HirOpId>,
        args: &[LoweredVal],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let fi = self.compiler.func_instances[fid.0 as usize].clone();
        let mut staged_hir_args: Vec<HirOpId> = Vec::new();

        // 1. Hidden `__sret` pointer if `RetAbi::SretPtr`: the object this call's result
        //    initializes when the caller offered one (no temporary at all), else a temporary.
        let mut sret_in_place: Option<HirOpId> = None;
        let sret_tmp_sym = if let RetAbi::SretPtr { struct_ty } = fi.ret_abi {
            if let Some(dest_ptr) = self.take_result_slot(struct_ty) {
                staged_hir_args.push(dest_ptr);
                sret_in_place = Some(dest_ptr);
                None
            } else {
                let tname = self.fresh_tmp_name("sret_out");
                let tsym = self.declare_raw_sym(tname, struct_ty, scope, false);
                out.push(self.push_stmt(
                    HirStmt::VarDecl {
                        sym: tsym,
                        init: None,
                    },
                    scope,
                ));
                staged_hir_args.push(self.addr_of_sym(tsym));
                Some(tsym)
            }
        } else {
            None
        };

        // 2. Implicit `this` pointer parameter!
        if fi.has_this {
            let tp = this_ptr.ok_or_else(|| {
                format!("missing `this` pointer when calling `{}`", fi.mangled_name)
            })?;
            staged_hir_args.push(tp);
        }

        // 3. Marshal user arguments according to `ParamAbi`!
        for ((arg_val, p_cxx_ty), p_abi) in args
            .iter()
            .zip(fi.param_cxx_tys.iter())
            .zip(fi.param_abis.iter())
        {
            match *p_abi {
                ParamAbi::Scalar(_) => {
                    if p_cxx_ty.is_ref() {
                        let ptr =
                            self.take_address_for_reference(arg_val, p_cxx_ty, scope, out)?;
                        staged_hir_args.push(ptr);
                    } else {
                        staged_hir_args.push(self.coerce_cxx_scalar(arg_val, p_cxx_ty));
                    }
                }
                ParamAbi::KernelByValStruct(_) => {
                    staged_hir_args.push(arg_val.op);
                }
                ParamAbi::PackedStruct1 { size, align, .. } => {
                    let addr = self.struct_addr_op(arg_val)?;
                    staged_hir_args.push(self.pack_word_u64_at(addr, 0, size, align));
                }
                ParamAbi::PackedStruct2 { size, align, .. } => {
                    let addr = self.struct_addr_op(arg_val)?;
                    staged_hir_args.push(self.pack_word_u64_at(addr, 0, 8, align));
                    staged_hir_args.push(self.pack_word_u64_at(addr, 8, size - 8, align.min(8)));
                }
                ParamAbi::IndirectStruct { struct_ty } => {
                    // By-value class parameter passed by invisible reference: the caller owns
                    // the parameter object and destroys it after the call (Itanium C++ ABI).
                    let same_class = arg_val.cxx_ty.decay() == p_cxx_ty.decay();
                    if same_class {
                        if let Some(tmp_sym) = self.adopt_prvalue_temp(arg_val) {
                            // A prvalue argument (`f(Scoped(12))`, `f(make_scoped(3))`): the
                            // temporary it was constructed in *is* the parameter object
                            // (guaranteed copy elision): one constructor, one destructor.
                            staged_hir_args.push(self.addr_of_sym(tmp_sym));
                            continue;
                        }
                    }
                    // Anything else initializes a fresh parameter object `__arg_copy` through
                    // the copy / move constructor (or the implicit memberwise copy).
                    let cname = self.fresh_tmp_name("arg_copy");
                    let csym = self.declare_raw_sym(cname, struct_ty, scope, false);
                    self.symbols[csym.0 as usize].address_taken = true;
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: csym,
                            init: None,
                        },
                        scope,
                    ));
                    let dest_ptr = self.addr_of_sym(csym);
                    if let CxxType::Class(pcid) = p_cxx_ty.decay() {
                        self.convert_construct_class_at(dest_ptr, pcid, arg_val, scope, out)?;
                    }
                    self.register_raii_if_needed(scope, csym, p_cxx_ty);
                    staged_hir_args.push(self.addr_of_sym(csym));
                }
            }
        }

        let call_ret_hir = match fi.ret_abi {
            RetAbi::Void => HirTypeTable::VOID,
            // The callee hands the result buffer address back; the buffer itself is the value.
            RetAbi::SretPtr { struct_ty } => self.compiler.types.intern_ptr(struct_ty),
            RetAbi::Scalar(t) => t,
            RetAbi::PackedStruct1 { .. } => HirTypeTable::U64,
        };

        let args_start = self.call_args.len() as u32;
        let args_len = staged_hir_args.len() as u16;
        self.call_args.extend(staged_hir_args);

        let callee = fi.mangled_name.clone();
        let call_kind = if matches!(fi.ret_abi, RetAbi::SretPtr { .. }) {
            // First staged argument is the indirect-result pointer (AAPCS64 `x8`, SysV `%rdi`).
            HirOpKind::CallSret {
                callee,
                args_start,
                args_len,
            }
        } else {
            HirOpKind::Call {
                callee,
                args_start,
                args_len,
            }
        };
        let raw_call = self.push_op(call_kind, call_ret_hir);

        // 4. Unpack return value!
        match fi.ret_abi {
            RetAbi::Void => {
                out.push(self.push_stmt(HirStmt::Expr(raw_call), scope));
                Ok(LoweredVal {
                    op: raw_call,
                    cxx_ty: CxxType::void(),
                    is_lval: false,
                    lval: None,
                })
            }
            RetAbi::Scalar(_) => {
                if fi.ret_cxx_ty.is_ref() {
                    // Save returned pointer so `v[i] = 42;` or reading `v[i]` calls the function once!
                    let pty = call_ret_hir;
                    let rname = self.fresh_tmp_name("ret_ref");
                    let rsym = self.declare_raw_sym(rname, pty, scope, false);
                    out.push(self.push_stmt(
                        HirStmt::VarDecl {
                            sym: rsym,
                            init: Some(raw_call),
                        },
                        scope,
                    ));
                    let ptr_var = self.push_op(HirOpKind::Var(rsym), pty);
                    Ok(self.deref_reference_ptr(ptr_var, &fi.ret_cxx_ty))
                } else {
                    Ok(LoweredVal {
                        op: raw_call,
                        cxx_ty: fi.ret_cxx_ty,
                        is_lval: false,
                        lval: None,
                    })
                }
            }
            RetAbi::PackedStruct1 {
                struct_ty,
                size,
                align,
            } => {
                let uname = self.fresh_tmp_name("ret_u64_tmp");
                let usym = self.declare_raw_sym(uname, HirTypeTable::U64, scope, false);
                out.push(self.push_stmt(
                    HirStmt::VarDecl {
                        sym: usym,
                        init: Some(raw_call),
                    },
                    scope,
                ));
                let sname = self.fresh_tmp_name("ret_struct");
                let ssym = self.declare_raw_sym(sname, struct_ty, scope, false);
                self.symbols[ssym.0 as usize].address_taken = true;
                out.push(self.push_stmt(
                    HirStmt::VarDecl {
                        sym: ssym,
                        init: None,
                    },
                    scope,
                ));
                let pty = self.compiler.types.intern_ptr(struct_ty);
                let sv = self.push_op(HirOpKind::Var(ssym), struct_ty);
                let dst_ptr = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: sv,
                    },
                    pty,
                );
                let word_op = self.push_op(HirOpKind::Var(usym), HirTypeTable::U64);
                self.unpack_word_u64_into(word_op, dst_ptr, 0, size, align, scope, out);
                Ok(LoweredVal {
                    op: self.push_op(HirOpKind::Var(ssym), struct_ty),
                    cxx_ty: fi.ret_cxx_ty.decay(),
                    is_lval: false,
                    lval: Some(HirLValue::Var(ssym)),
                })
            }
            RetAbi::SretPtr { struct_ty } => {
                out.push(self.push_stmt(HirStmt::Expr(raw_call), scope));
                if let Some(dest_ptr) = sret_in_place {
                    // Constructed in the destination object: its owner destroys it.
                    let op = self.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::Deref,
                            arg: dest_ptr,
                        },
                        struct_ty,
                    );
                    return Ok(LoweredVal {
                        op,
                        cxx_ty: fi.ret_cxx_ty.decay(),
                        is_lval: false,
                        lval: Some(HirLValue::Deref(dest_ptr)),
                    });
                }
                let ssym = sret_tmp_sym.unwrap();
                self.register_raii_if_needed(scope, ssym, &fi.ret_cxx_ty);
                self.prvalue_temps.insert(ssym);
                Ok(LoweredVal {
                    op: self.push_op(HirOpKind::Var(ssym), struct_ty),
                    cxx_ty: fi.ret_cxx_ty.decay(),
                    is_lval: false,
                    lval: Some(HirLValue::Var(ssym)),
                })
            }
        }
    }

    // --- C++17 / CUDA Lambda Closure Lowering ---

    #[allow(clippy::too_many_arguments)]
    fn lower_lambda_expr(
        &mut self,
        capture_default: CaptureDefault,
        explicit_captures: &[LambdaCaptureItem],
        explicit_exec: Option<ExecSpace>,
        is_constexpr: bool,
        is_mutable: bool,
        params: &[CxxParamDecl],
        ret_ty_opt: Option<&CxxTypeExpr>,
        body: &[CxxStmt],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<LoweredVal, String> {
        let lam_id = self.compiler.lambda_counter;
        self.compiler.lambda_counter += 1;
        let closure_name = format!("__lambda_{lam_id}");

        // Collect captured fields `(field_name, field_cxx_ty, init_hir_op)`:
        let mut cap_fields: Vec<(String, CxxType, Option<CxxExpr>)> = Vec::new();
        let mut cap_init_ops: Vec<HirOpId> = Vec::new();
        let mut seen_caps: HashSet<String> = HashSet::new();

        // 1. Process explicit capture items first!
        for item in explicit_captures {
            match item {
                LambdaCaptureItem::ByValue(vname) => {
                    if seen_caps.insert(vname.clone()) {
                        let lv = self.lower_name_expr(&CxxQualName::simple(vname.clone()), scope)?;
                        let fty = lv.cxx_ty.decay();
                        let init_op = if matches!(fty.unqualified(), CxxType::Class(_)) {
                            lv.op
                        } else {
                            self.coerce_cxx_scalar(&lv, &fty)
                        };
                        cap_fields.push((vname.clone(), fty, None));
                        cap_init_ops.push(init_op);
                    }
                }
                LambdaCaptureItem::ByRef(vname) => {
                    if seen_caps.insert(vname.clone()) {
                        let lv = self.lower_name_expr(&CxxQualName::simple(vname.clone()), scope)?;
                        let ref_ty = CxxType::LValueRef(Box::new(lv.cxx_ty.non_ref().clone()));
                        let ptr_op =
                            self.take_address_for_reference(&lv, &ref_ty, scope, out)?;
                        cap_fields.push((vname.clone(), ref_ty, None));
                        cap_init_ops.push(ptr_op);
                    }
                }
                LambdaCaptureItem::Init {
                    name: cname,
                    is_ref,
                    expr,
                } => {
                    if seen_caps.insert(cname.clone()) {
                        let lv = self.lower_expr(expr, scope, out)?;
                        if *is_ref {
                            let ref_ty =
                                CxxType::LValueRef(Box::new(lv.cxx_ty.non_ref().clone()));
                            let ptr_op =
                                self.take_address_for_reference(&lv, &ref_ty, scope, out)?;
                            cap_fields.push((cname.clone(), ref_ty, None));
                            cap_init_ops.push(ptr_op);
                        } else {
                            let fty = lv.cxx_ty.decay();
                            let init_op = if matches!(fty.unqualified(), CxxType::Class(_)) {
                                lv.op
                            } else {
                                self.coerce_cxx_scalar(&lv, &fty)
                            };
                            cap_fields.push((cname.clone(), fty, None));
                            cap_init_ops.push(init_op);
                        }
                    }
                }
                LambdaCaptureItem::This => {}
            }
        }

        // 2. Implicitly collect free local variables referenced inside `body` for `[=]` or `[&]`!
        if capture_default != CaptureDefault::None {
            let param_set: HashSet<String> = params.iter().map(|p| p.name.clone()).collect();
            let mut free_idents = Vec::new();
            collect_referenced_idents_in_stmts(body, &param_set, &mut free_idents);

            for ident in free_idents {
                if seen_caps.contains(&ident) {
                    continue;
                }
                let is_capturable_local = self.lookup_local(&ident, scope).is_some()
                    || (self.enclosing_class.is_some()
                        && self.this_sym.is_some()
                        && self.compiler.classes[self.enclosing_class.unwrap().0 as usize]
                            .fields
                            .iter()
                            .any(|(fnm, _, _)| fnm == &ident));
                if !is_capturable_local {
                    continue;
                }
                seen_caps.insert(ident.clone());
                let lv = self.lower_name_expr(&CxxQualName::simple(ident.clone()), scope)?;
                match capture_default {
                    CaptureDefault::ByValue => {
                        let fty = lv.cxx_ty.decay();
                        let init_op = if matches!(fty.unqualified(), CxxType::Class(_)) {
                            lv.op
                        } else {
                            self.coerce_cxx_scalar(&lv, &fty)
                        };
                        cap_fields.push((ident, fty, None));
                        cap_init_ops.push(init_op);
                    }
                    CaptureDefault::ByRef => {
                        let ref_ty = CxxType::LValueRef(Box::new(lv.cxx_ty.non_ref().clone()));
                        let ptr_op =
                            self.take_address_for_reference(&lv, &ref_ty, scope, out)?;
                        cap_fields.push((ident, ref_ty, None));
                        cap_init_ops.push(ptr_op);
                    }
                    CaptureDefault::None => unreachable!(),
                }
            }
        }

        // 3. Register synthesized closure `ConcreteClass` via Pass 4 `AffineAlign` layout!
        let mut hir_fields: Vec<(String, TypeId)> = Vec::with_capacity(cap_fields.len().max(1));
        for (fname, fty, _) in &cap_fields {
            let fh = fty.to_hir_type(&mut self.compiler.types, &self.compiler.classes);
            hir_fields.push((fname.clone(), fh));
        }
        if hir_fields.is_empty() {
            hir_fields.push(("__empty_pad".to_string(), HirTypeTable::I8));
        }
        let cid = ClassId(self.compiler.classes.len() as u32);
        let hir_struct_ty = self.compiler.types.register_struct(
            format!("cxx_{}_{}", cid.0, closure_name),
            hir_fields,
            &self.compiler.backend,
        );
        let HirType::Struct(sid) = *self.compiler.types.get(hir_struct_ty) else {
            unreachable!()
        };

        let lam_exec = explicit_exec.unwrap_or(match self.func_exec_space {
            ExecSpace::GlobalKernel | ExecSpace::HostDevice => ExecSpace::HostDevice,
            ExecSpace::Device => ExecSpace::Device,
            ExecSpace::Host => {
                if is_constexpr {
                    ExecSpace::HostDevice
                } else {
                    ExecSpace::Host
                }
            }
        });

        let op_call_ast = CxxFuncAst {
            tu_idx: 0,
            ns_path: self.ns_path.clone(),
            enclosing_class: Some(CxxQualName::simple(closure_name.clone())),
            tparams: Vec::new(),
            linkage: AbiLinkage::CxxItanium,
            is_static: false,
            is_constexpr,
            is_const_method: !is_mutable,
            exec_space: lam_exec,
            has_explicit_exec_space: explicit_exec.is_some(),
            name: "operator()".to_string(),
            special: FuncSpecialKind::Operator(OperatorKind::Call),
            ret_ty: ret_ty_opt.cloned().unwrap_or(CxxTypeExpr::Auto),
            params: params.to_vec(),
            body: Some(body.to_vec()),
        };
        let op_ast_idx = self.compiler.func_asts.len();
        self.compiler.func_asts.push(op_call_ast);

        let canonical_key = join_ns_name(&self.ns_path, &closure_name);
        self.compiler.classes.push(ConcreteClass {
            ns_path: self.ns_path.clone(),
            name: closure_name.clone(),
            targs: None,
            canonical_key,
            hir_ty: hir_struct_ty,
            struct_id: sid,
            fields: cap_fields,
            static_consts: HashMap::new(),
            type_aliases: HashMap::new(),
            dtor_inst: None,
            dtor_mangled_d1: None,
            dtor_mangled_d2: None,
            is_complete: true,
            copy_info: None,
            method_ast_ids: vec![op_ast_idx],
            subst_env: self.subst_env.clone(),
        });

        // Queue `operator()` immediately (with `SymLinkage::Local` internal linkage per TU)!
        let lam_fid = self
            .compiler
            .get_or_queue_func_instance(op_ast_idx, Some(cid), &[])?;
        self.compiler.func_instances[lam_fid.0 as usize].linkage = SymLinkage::Local;

        // 4. Allocate & populate local closure struct object!
        let ctmp_name = self.fresh_tmp_name("closure");
        let ctmp_sym = self.declare_raw_sym(ctmp_name, hir_struct_ty, scope, false);
        self.symbols[ctmp_sym.0 as usize].address_taken = true;
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: ctmp_sym,
                init: None,
            },
            scope,
        ));
        let pty = self.compiler.types.intern_ptr(hir_struct_ty);
        let cv = self.push_op(HirOpKind::Var(ctmp_sym), hir_struct_ty);
        let cptr = self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::AddrOf,
                arg: cv,
            },
            pty,
        );

        if cap_init_ops.is_empty() {
            let z = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I8);
            out.push(self.push_stmt(
                HirStmt::Assign {
                    target: HirLValue::Field {
                        base: cptr,
                        struct_id: sid,
                        field_idx: 0,
                        is_arrow: true,
                    },
                    value: z,
                },
                scope,
            ));
        } else {
            for (fidx, f_op) in cap_init_ops.into_iter().enumerate() {
                out.push(self.push_stmt(
                    HirStmt::Assign {
                        target: HirLValue::Field {
                            base: cptr,
                            struct_id: sid,
                            field_idx: fidx as u16,
                            is_arrow: true,
                        },
                        value: f_op,
                    },
                    scope,
                ));
            }
        }

        Ok(LoweredVal {
            op: self.push_op(HirOpKind::Var(ctmp_sym), hir_struct_ty),
            cxx_ty: CxxType::Class(cid),
            is_lval: false,
            lval: Some(HirLValue::Var(ctmp_sym)),
        })
    }
}

fn inspect_auto_qualifiers(mut ty: &CxxTypeExpr) -> (bool, bool, bool) {
    let mut is_ref = false;
    let mut is_const = false;
    loop {
        match ty {
            CxxTypeExpr::LValueRef(i) | CxxTypeExpr::RValueRef(i) => {
                is_ref = true;
                ty = i;
            }
            CxxTypeExpr::Const(i) => {
                is_const = true;
                ty = i;
            }
            CxxTypeExpr::Auto => return (true, is_ref, is_const),
            _ => return (false, false, false),
        }
    }
}

fn operator_func_name(opk: OperatorKind) -> &'static str {
    match opk {
        OperatorKind::Add => "operator+",
        OperatorKind::Sub => "operator-",
        OperatorKind::Mul => "operator*",
        OperatorKind::Div => "operator/",
        OperatorKind::Rem => "operator%",
        OperatorKind::BitAnd => "operator&",
        OperatorKind::BitOr => "operator|",
        OperatorKind::BitXor => "operator^",
        OperatorKind::BitNot => "operator~",
        OperatorKind::Shl => "operator<<",
        OperatorKind::Shr => "operator>>",
        OperatorKind::Assign => "operator=",
        OperatorKind::AddAssign => "operator+=",
        OperatorKind::SubAssign => "operator-=",
        OperatorKind::MulAssign => "operator*=",
        OperatorKind::DivAssign => "operator/=",
        OperatorKind::RemAssign => "operator%=",
        OperatorKind::BitAndAssign => "operator&=",
        OperatorKind::BitOrAssign => "operator|=",
        OperatorKind::BitXorAssign => "operator^=",
        OperatorKind::ShlAssign => "operator<<=",
        OperatorKind::ShrAssign => "operator>>=",
        OperatorKind::Eq => "operator==",
        OperatorKind::Ne => "operator!=",
        OperatorKind::Lt => "operator<",
        OperatorKind::Le => "operator<=",
        OperatorKind::Gt => "operator>",
        OperatorKind::Ge => "operator>=",
        OperatorKind::LogNot => "operator!",
        OperatorKind::LogAnd => "operator&&",
        OperatorKind::LogOr => "operator||",
        OperatorKind::Call => "operator()",
        OperatorKind::Index => "operator[]",
        OperatorKind::Arrow => "operator->",
        OperatorKind::Comma => "operator,",
        OperatorKind::Inc => "operator++",
        OperatorKind::Dec => "operator--",
        OperatorKind::UnaryPlus => "operator+",
        OperatorKind::UnaryNeg => "operator-",
        OperatorKind::AddrOf => "operator&",
        OperatorKind::Deref => "operator*",
        OperatorKind::Spaceship => "operator<=>",
    }
}

fn collect_referenced_idents_in_stmts(
    stmts: &[CxxStmt],
    bound: &HashSet<String>,
    out: &mut Vec<String>,
) {
    let mut local_bound = bound.clone();
    for st in stmts {
        match st {
            CxxStmt::Block(inner) => {
                collect_referenced_idents_in_stmts(inner, &local_bound, out);
            }
            CxxStmt::VarDecl {
                name,
                array_len,
                init,
                ..
            } => {
                if let Some(le) = array_len {
                    collect_referenced_idents_in_expr(le, &local_bound, out);
                }
                match init {
                    VarInit::None => {}
                    VarInit::Copy(e) => {
                        collect_referenced_idents_in_expr(e, &local_bound, out);
                    }
                    VarInit::DirectParens(args) | VarInit::DirectBraces(args) => {
                        for a in args {
                            match a {
                                CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                                    collect_referenced_idents_in_expr(e, &local_bound, out);
                                }
                            }
                        }
                    }
                }
                local_bound.insert(name.clone());
            }
            CxxStmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                collect_referenced_idents_in_expr(cond, &local_bound, out);
                collect_referenced_idents_in_stmts(
                    std::slice::from_ref(then_branch.as_ref()),
                    &local_bound,
                    out,
                );
                if let Some(eb) = else_branch {
                    collect_referenced_idents_in_stmts(
                        std::slice::from_ref(eb.as_ref()),
                        &local_bound,
                        out,
                    );
                }
            }
            CxxStmt::While { cond, body } => {
                collect_referenced_idents_in_expr(cond, &local_bound, out);
                collect_referenced_idents_in_stmts(
                    std::slice::from_ref(body.as_ref()),
                    &local_bound,
                    out,
                );
            }
            CxxStmt::For {
                init,
                cond,
                step,
                body,
            } => {
                let mut for_bound = local_bound.clone();
                if let Some(i_st) = init {
                    if let CxxStmt::VarDecl { name, .. } = i_st.as_ref() {
                        collect_referenced_idents_in_stmts(
                            std::slice::from_ref(i_st.as_ref()),
                            &for_bound,
                            out,
                        );
                        for_bound.insert(name.clone());
                    } else {
                        collect_referenced_idents_in_stmts(
                            std::slice::from_ref(i_st.as_ref()),
                            &for_bound,
                            out,
                        );
                    }
                }
                if let Some(c) = cond {
                    collect_referenced_idents_in_expr(c, &for_bound, out);
                }
                if let Some(s) = step {
                    collect_referenced_idents_in_expr(s, &for_bound, out);
                }
                collect_referenced_idents_in_stmts(
                    std::slice::from_ref(body.as_ref()),
                    &for_bound,
                    out,
                );
            }
            CxxStmt::Return(Some(e)) | CxxStmt::Expr(e) | CxxStmt::StaticAssert { cond: e, .. } => {
                collect_referenced_idents_in_expr(e, &local_bound, out);
            }
            CxxStmt::Return(None)
            | CxxStmt::UsingAlias { .. }
            | CxxStmt::Break
            | CxxStmt::Continue => {}
        }
    }
}

fn collect_referenced_idents_in_expr(
    expr: &CxxExpr,
    bound: &HashSet<String>,
    out: &mut Vec<String>,
) {
    match expr {
        CxxExpr::Name(qn) => {
            if let Some(s) = qn.as_single_ident() {
                if !bound.contains(s) && !out.iter().any(|x| x == s) {
                    out.push(s.to_string());
                }
            }
        }
        CxxExpr::Unary { expr: e, .. }
        | CxxExpr::Cast { expr: e, .. }
        | CxxExpr::Member { base: e, .. }
        | CxxExpr::SizeofExpr(e) => collect_referenced_idents_in_expr(e, bound, out),
        CxxExpr::Binary { lhs, rhs, .. } | CxxExpr::Index { base: lhs, index: rhs } => {
            collect_referenced_idents_in_expr(lhs, bound, out);
            collect_referenced_idents_in_expr(rhs, bound, out);
        }
        CxxExpr::Ternary {
            cond,
            then_e,
            else_e,
        } => {
            collect_referenced_idents_in_expr(cond, bound, out);
            collect_referenced_idents_in_expr(then_e, bound, out);
            collect_referenced_idents_in_expr(else_e, bound, out);
        }
        CxxExpr::Fold { lhs, rhs, .. } => {
            collect_referenced_idents_in_expr(lhs, bound, out);
            if let Some(r) = rhs {
                collect_referenced_idents_in_expr(r, bound, out);
            }
        }
        CxxExpr::Call { callee, args } => {
            collect_referenced_idents_in_expr(callee, bound, out);
            for a in args {
                match a {
                    CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                        collect_referenced_idents_in_expr(e, bound, out);
                    }
                }
            }
        }
        CxxExpr::Construct { args, .. } => {
            for a in args {
                match a {
                    CxxCallArg::Single(e) | CxxCallArg::PackExpand(e) => {
                        collect_referenced_idents_in_expr(e, bound, out);
                    }
                }
            }
        }
        CxxExpr::InitList(elems) => {
            for e in elems {
                collect_referenced_idents_in_expr(e, bound, out);
            }
        }
        CxxExpr::Lambda { params, body, .. } => {
            let mut inner_bound = bound.clone();
            for p in params {
                inner_bound.insert(p.name.clone());
            }
            collect_referenced_idents_in_stmts(body, &inner_bound, out);
        }
        _ => {}
    }
}

// ============================================================================
// Section 6: Top-Level C++17 Pipeline Driver, Exec-Space Propagation & TopoSort
// ============================================================================

impl<B: ComputeBackend + Clone> CxxCompiler<B> {
    fn lower_single_func_instance(&mut self, fid: FuncInstanceId) -> Result<(), String> {
        let fi = self.func_instances[fid.0 as usize].clone();
        let ast = self.func_asts[fi.ast_idx].clone();
        let Some(ref body_stmts) = ast.body else {
            return Ok(());
        };

        let hir_ret_ty = match fi.ret_abi {
            RetAbi::Void => HirTypeTable::VOID,
            // Returns the indirect-result buffer address it was handed (see `HirFunc::has_sret`).
            RetAbi::SretPtr { struct_ty } => self.types.intern_ptr(struct_ty),
            RetAbi::Scalar(t) => t,
            RetAbi::PackedStruct1 { .. } => HirTypeTable::U64,
        };

        let mut lowerer = FuncLowerer {
            compiler: self,
            inst_id: fid,
            ns_path: ast.ns_path.clone(),
            enclosing_class: fi.enclosing_class,
            func_exec_space: fi.exec_space,
            subst_env: fi.subst_env.clone(),
            ret_cxx_ty: fi.ret_cxx_ty.clone(),
            ret_abi: fi.ret_abi,
            hir_ret_ty,
            sret_sym: None,
            this_sym: None,
            symbols: Vec::new(),
            ops: Vec::new(),
            call_args: Vec::new(),
            stmts: Vec::new(),
            block_items: Vec::new(),
            ast_parents: Vec::new(),
            ast_is_scope: Vec::new(),
            scope_vars: Vec::new(),
            scope_consts: Vec::new(),
            scope_aliases: Vec::new(),
            scope_raii: Vec::new(),
            loop_stack: Vec::new(),
            prvalue_temps: HashSet::new(),
            expr_depth: 0,
            result_slots: Vec::new(),
            next_slot_offer: 0,
            tmp_counter: 0,
        };

        let root_scope = lowerer.push_scope(None);
        let mut hir_params: Vec<HirSymId> = Vec::new();
        let mut prologue_stmts: Vec<HirStmtId> = Vec::new();

        // 1. Hidden `__sret` parameter 0 if `RetAbi::SretPtr`!
        if let RetAbi::SretPtr { struct_ty } = fi.ret_abi {
            let pty = lowerer.compiler.types.intern_ptr(struct_ty);
            let sret = lowerer.declare_raw_sym("__sret".to_string(), pty, root_scope, true);
            hir_params.push(sret);
            lowerer.sret_sym = Some(sret);
        }

        // 2. Implicit `this` pointer parameter!
        if let Some(this_pty) = fi.this_hir_ty {
            let tsym = lowerer.declare_raw_sym("this".to_string(), this_pty, root_scope, true);
            hir_params.push(tsym);
            lowerer.this_sym = Some(tsym);
        }

        // 3. Marshal incoming parameters according to `ParamAbi`!
        for ((pname, p_cxx_ty), p_abi) in fi
            .expanded_param_names
            .iter()
            .zip(fi.param_cxx_tys.iter())
            .zip(fi.param_abis.iter())
        {
            match *p_abi {
                ParamAbi::Scalar(hty) | ParamAbi::KernelByValStruct(hty) => {
                    let psym = lowerer.declare_raw_sym(pname.clone(), hty, root_scope, true);
                    hir_params.push(psym);
                    lowerer.register_local_var(
                        root_scope,
                        pname.clone(),
                        LocalVar {
                            sym: psym,
                            cxx_ty: p_cxx_ty.clone(),
                            is_ref_storage: p_cxx_ty.is_ref(),
                            is_array_ptr: false,
                        },
                    );
                }
                ParamAbi::PackedStruct1 {
                    struct_ty,
                    size,
                    align,
                } => {
                    let w0_sym = lowerer.declare_raw_sym(
                        format!("__in_w0_{pname}"),
                        HirTypeTable::U64,
                        root_scope,
                        true,
                    );
                    hir_params.push(w0_sym);
                    let local_sym =
                        lowerer.declare_raw_sym(pname.clone(), struct_ty, root_scope, false);
                    lowerer.symbols[local_sym.0 as usize].address_taken = true;
                    prologue_stmts.push(lowerer.push_stmt(
                        HirStmt::VarDecl {
                            sym: local_sym,
                            init: None,
                        },
                        root_scope,
                    ));
                    let pty = lowerer.compiler.types.intern_ptr(struct_ty);
                    let sv = lowerer.push_op(HirOpKind::Var(local_sym), struct_ty);
                    let dst_ptr = lowerer.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::AddrOf,
                            arg: sv,
                        },
                        pty,
                    );
                    let w0_op = lowerer.push_op(HirOpKind::Var(w0_sym), HirTypeTable::U64);
                    lowerer.unpack_word_u64_into(
                        w0_op,
                        dst_ptr,
                        0,
                        size,
                        align,
                        root_scope,
                        &mut prologue_stmts,
                    );
                    lowerer.register_local_var(
                        root_scope,
                        pname.clone(),
                        LocalVar {
                            sym: local_sym,
                            cxx_ty: p_cxx_ty.clone(),
                            is_ref_storage: false,
                            is_array_ptr: false,
                        },
                    );
                }
                ParamAbi::PackedStruct2 {
                    struct_ty,
                    size,
                    align,
                } => {
                    let w0_sym = lowerer.declare_raw_sym(
                        format!("__in_w0_{pname}"),
                        HirTypeTable::U64,
                        root_scope,
                        true,
                    );
                    let w1_sym = lowerer.declare_raw_sym(
                        format!("__in_w1_{pname}"),
                        HirTypeTable::U64,
                        root_scope,
                        true,
                    );
                    hir_params.push(w0_sym);
                    hir_params.push(w1_sym);
                    let local_sym =
                        lowerer.declare_raw_sym(pname.clone(), struct_ty, root_scope, false);
                    lowerer.symbols[local_sym.0 as usize].address_taken = true;
                    prologue_stmts.push(lowerer.push_stmt(
                        HirStmt::VarDecl {
                            sym: local_sym,
                            init: None,
                        },
                        root_scope,
                    ));
                    let pty = lowerer.compiler.types.intern_ptr(struct_ty);
                    let sv = lowerer.push_op(HirOpKind::Var(local_sym), struct_ty);
                    let dst_ptr = lowerer.push_op(
                        HirOpKind::Unary {
                            op: HirUnaryOp::AddrOf,
                            arg: sv,
                        },
                        pty,
                    );
                    let w0_op = lowerer.push_op(HirOpKind::Var(w0_sym), HirTypeTable::U64);
                    let w1_op = lowerer.push_op(HirOpKind::Var(w1_sym), HirTypeTable::U64);
                    lowerer.unpack_word_u64_into(
                        w0_op,
                        dst_ptr,
                        0,
                        8,
                        align,
                        root_scope,
                        &mut prologue_stmts,
                    );
                    lowerer.unpack_word_u64_into(
                        w1_op,
                        dst_ptr,
                        8,
                        size - 8,
                        align.min(8),
                        root_scope,
                        &mut prologue_stmts,
                    );
                    lowerer.register_local_var(
                        root_scope,
                        pname.clone(),
                        LocalVar {
                            sym: local_sym,
                            cxx_ty: p_cxx_ty.clone(),
                            is_ref_storage: false,
                            is_array_ptr: false,
                        },
                    );
                }
                ParamAbi::IndirectStruct { struct_ty } => {
                    let pty = lowerer.compiler.types.intern_ptr(struct_ty);
                    let ptr_sym = lowerer.declare_raw_sym(pname.clone(), pty, root_scope, true);
                    hir_params.push(ptr_sym);
                    // Treat incoming indirect struct pointer identically to an lvalue reference `T&`!
                    lowerer.register_local_var(
                        root_scope,
                        pname.clone(),
                        LocalVar {
                            sym: ptr_sym,
                            cxx_ty: CxxType::LValueRef(Box::new(p_cxx_ty.decay())),
                            is_ref_storage: true,
                            is_array_ptr: false,
                        },
                    );
                }
            }
        }

        // 4. For Constructors (`FuncSpecialKind::Constructor { inits }`), initialize member fields!
        if let FuncSpecialKind::Constructor { ref inits } = ast.special {
            if let (Some(cid), Some(tsym)) = (fi.enclosing_class, lowerer.this_sym) {
                let sid = lowerer.compiler.classes[cid.0 as usize].struct_id;
                let cls_fields = lowerer.compiler.classes[cid.0 as usize].fields.clone();
                let this_pty = lowerer.symbols[tsym.0 as usize].ty;
                let this_ptr = lowerer.push_op(HirOpKind::Var(tsym), this_pty);

                for (fidx, (fname, fty, def_e)) in cls_fields.iter().enumerate() {
                    if !fty.is_ref() {
                        if let CxxType::Class(sub_cid) = *fty.unqualified() {
                            // Class-typed member: constructed in place from its
                            // mem-initializer, else its default member initializer, else
                            // default-initialized.
                            let mem_init = inits.iter().find(|mi| &mi.field == fname);
                            let sub_hir = lowerer.compiler.classes[sub_cid.0 as usize].hir_ty;
                            let sub_addr = lowerer.address_of_lvalue(
                                &HirLValue::Field {
                                    base: this_ptr,
                                    struct_id: sid,
                                    field_idx: fidx as u16,
                                    is_arrow: true,
                                },
                                sub_hir,
                            );
                            match (mem_init, def_e) {
                                (None, Some(de)) => lowerer.init_class_at(
                                    sub_addr,
                                    sub_cid,
                                    de,
                                    root_scope,
                                    &mut prologue_stmts,
                                )?,
                                _ => {
                                    let raw_sub_args: &[CxxCallArg] =
                                        mem_init.map_or(&[], |mi| mi.args.as_slice());
                                    lowerer.construct_class_at(
                                        sub_addr,
                                        sub_cid,
                                        raw_sub_args,
                                        false,
                                        root_scope,
                                        &mut prologue_stmts,
                                    )?;
                                }
                            }
                            continue;
                        }
                    }

                    if let Some(minit) = inits.iter().find(|mi| &mi.field == fname) {
                        let exp = lowerer
                            .compiler
                            .expand_call_args(&minit.args, &lowerer.subst_env)?;
                        if let Some(first_e) = exp.first() {
                            let val =
                                lowerer.lower_expr(first_e, root_scope, &mut prologue_stmts)?;
                            let rhs_op = if fty.is_ref() {
                                lowerer.take_address_for_reference(
                                    &val,
                                    fty,
                                    root_scope,
                                    &mut prologue_stmts,
                                )?
                            } else {
                                lowerer.coerce_cxx_scalar(&val, fty)
                            };
                            prologue_stmts.push(lowerer.push_stmt(
                                HirStmt::Assign {
                                    target: HirLValue::Field {
                                        base: this_ptr,
                                        struct_id: sid,
                                        field_idx: fidx as u16,
                                        is_arrow: true,
                                    },
                                    value: rhs_op,
                                },
                                root_scope,
                            ));
                        }
                    } else if let Some(de) = def_e {
                        let val = lowerer.lower_expr(de, root_scope, &mut prologue_stmts)?;
                        let rhs_op = lowerer.coerce_cxx_scalar(&val, fty);
                        prologue_stmts.push(lowerer.push_stmt(
                            HirStmt::Assign {
                                target: HirLValue::Field {
                                    base: this_ptr,
                                    struct_id: sid,
                                    field_idx: fidx as u16,
                                    is_arrow: true,
                                },
                                value: rhs_op,
                            },
                            root_scope,
                        ));
                    }
                }
            }
        }

        // 5. Lower function body in a dedicated body child scope under `root_scope`!
        let body_scope = lowerer.push_scope(Some(root_scope));
        let mut all_stmts = prologue_stmts;
        let body_ids = lowerer.lower_block_in_scope(body_stmts, body_scope)?;
        let ended_ret = lowerer.stmt_ends_with_unconditional_return(&body_ids);
        all_stmts.extend(body_ids);
        if !ended_ret {
            lowerer.emit_scope_exit_raii(root_scope, &mut all_stmts);
        }

        // For Destructors (`~Class()`), automatically destroy any member fields that themselves have destructors!
        if matches!(ast.special, FuncSpecialKind::Destructor) {
            if let (Some(cid), Some(tsym)) = (fi.enclosing_class, lowerer.this_sym) {
                let sid = lowerer.compiler.classes[cid.0 as usize].struct_id;
                let cls_fields = lowerer.compiler.classes[cid.0 as usize].fields.clone();
                let this_pty = lowerer.symbols[tsym.0 as usize].ty;
                for (fidx, (_, fty, _)) in cls_fields.iter().enumerate().rev() {
                    if let CxxType::Class(fcid) = *fty.unqualified() {
                        if let Some(ref fdtor) =
                            lowerer.compiler.classes[fcid.0 as usize].dtor_mangled_d1.clone()
                        {
                            let this_ptr = lowerer.push_op(HirOpKind::Var(tsym), this_pty);
                            let f_hir = lowerer.compiler.classes[fcid.0 as usize].hir_ty;
                            let f_addr = lowerer.address_of_lvalue(
                                &HirLValue::Field {
                                    base: this_ptr,
                                    struct_id: sid,
                                    field_idx: fidx as u16,
                                    is_arrow: true,
                                },
                                f_hir,
                            );
                            let astart = lowerer.call_args.len() as u32;
                            lowerer.call_args.push(f_addr);
                            let cop = lowerer.push_op(
                                HirOpKind::Call {
                                    callee: fdtor.clone(),
                                    args_start: astart,
                                    args_len: 1,
                                },
                                HirTypeTable::VOID,
                            );
                            all_stmts.push(lowerer.push_stmt(HirStmt::Expr(cop), root_scope));
                        }
                    }
                }
            }
        }

        let body_slice = lowerer.pack_slice(&all_stmts);

        // 6. Run Pass 4 Tarjan-Vishkin / Wyllie Stackless Euler-Tour Scan over the scope & AST forest!
        let scope_euler = build_euler_tour(
            &lowerer.ast_parents,
            &lowerer.ast_is_scope,
            &lowerer.compiler.backend,
        );

        let hir_func = HirFunc {
            name: fi.mangled_name.clone(),
            exec_space: fi.exec_space,
            linkage: fi.linkage,
            ret_ty: lowerer.hir_ret_ty,
            params: hir_params,
            symbols: lowerer.symbols,
            ops: lowerer.ops,
            call_args: lowerer.call_args,
            stmts: lowerer.stmts,
            block_items: lowerer.block_items,
            body_slice,
            inline_asms: Vec::new(),
            scope_euler,
            has_sret: lowerer.sret_sym.is_some(),
        };

        // Also emit Itanium `C2` (base object constructor) or `D2` (base object destructor) host symbol
        // so external `g++` callers referencing either `C1`/`C2` or `D1`/`D2` link cleanly!
        if let Some(ref alias_sym) = fi.secondary_alias_name {
            if matches!(fi.exec_space, ExecSpace::Host | ExecSpace::HostDevice) {
                let mut alias_fn = hir_func.clone();
                alias_fn.name = alias_sym.clone();
                alias_fn.exec_space = ExecSpace::Host;
                self.lowered_funcs.push(alias_fn);
            }
        }

        self.lowered_funcs.push(hir_func);
        Ok(())
    }
}

/// Stack reserved for the C++ frontend. Template instantiation, `constexpr` registration and
/// expression lowering recurse on the call stack, and `MAX_TEMPLATE_INSTANTIATION_DEPTH` nested
/// instantiations must always reach the depth guard's clean error rather than overflow the
/// caller's stack (a 2 MiB test or worker thread cannot hold 128 unoptimized levels). Only the
/// pages actually touched are ever committed.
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
    std::thread::scope(|scope| {
        let spawned = std::thread::Builder::new()
            .name("gpucc-cxx-frontend".to_string())
            .stack_size(CXX_FRONTEND_STACK_BYTES)
            .spawn_scoped(scope, || {
                lower_cxx_sources_to_hir_on_this_thread(sources, prelexed, backend)
            });
        match spawned {
            Ok(handle) => handle
                .join()
                .unwrap_or_else(|payload| std::panic::resume_unwind(payload)),
            // No thread to be had (resource limits): the caller's stack has to do.
            Err(_) => lower_cxx_sources_to_hir_on_this_thread(sources, prelexed, backend),
        }
    })
}

fn lower_cxx_sources_to_hir_on_this_thread<B: ComputeBackend>(
    sources: &[(&str, &str)],
    prelexed: Option<&[TokTable]>,
    backend: &B,
) -> Result<HirModule, String> {
    struct RawTu<'a> {
        src: &'a str,
        tokens: TokTable,
        dyck: DyckTree,
    }

    // Phase 1: Parallel Pass 1 (`DfaEndo` Lexer) + Pass 2 (`DyckMonoid` Delimiter Tree)!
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

    let mut compiler = CxxCompiler::new(SequentialBackend);

    // Phase 2: Parse all C++17 translation units into clean-room `CxxParsedUnit`.
    let mut all_global_consts = Vec::new();
    let mut all_static_asserts = Vec::new();
    let mut all_explicit_insts = Vec::new();
    let mut parser = CxxParser::new(0);

    for (tu_idx, tu) in raw_tus.iter().enumerate() {
        parser.tu_idx = tu_idx;
        let mut unit = CxxParsedUnit::default();
        let mut cur = TokCursor::new(tu.src, &tu.tokens, &tu.dyck, 0, tu.tokens.len());
        parser.parse_unit(&mut cur, &mut unit)?;

        for (ns, alias, target) in unit.type_aliases {
            let fq = join_ns_name(&ns, &alias);
            compiler.type_aliases.insert(fq, (ns, target));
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
        for fn_ast in unit.funcs {
            let idx = compiler.func_asts.len();
            compiler
                .func_by_short_name
                .entry(fn_ast.name.clone())
                .or_default()
                .push(idx);
            compiler.func_asts.push(fn_ast);
        }
        all_global_consts.extend(unit.global_consts);
        all_static_asserts.extend(unit.static_asserts);
        all_explicit_insts.extend(unit.explicit_insts);
    }

    // Phase 3: Instantiate all concrete non-template structs/classes, evaluate global `constexpr`
    // constants, and check all top-level/namespace `static_assert`s!
    let concrete_class_fqs: Vec<String> = compiler
        .class_groups
        .iter()
        .filter_map(|(fq, indices)| {
            let is_non_tmpl = indices.iter().any(|&i| {
                let c = &compiler.class_asts[i];
                c.tparams.is_empty() && c.spec_pattern.is_none() && c.has_body
            });
            is_non_tmpl.then(|| fq.clone())
        })
        .collect();

    let empty_env = TemplateSubstEnv::default();
    for fq in &concrete_class_fqs {
        let _ = compiler.instantiate_or_get_class(fq, None, &[], None, &empty_env)?;
    }

    for (ns, cname, cty_e, cinit) in &all_global_consts {
        let cty = compiler.resolve_type_expr(cty_e, ns, None, &empty_env)?;
        let mut val =
            compiler.eval_cxx_constexpr(cinit, ns, None, &empty_env, &HashMap::new())?;
        if let Some(ik) = cty.const_int_kind() {
            val = val.cast_to_int(ik)?;
        }
        let fq = join_ns_name(ns, cname);
        compiler.const_env.insert_const(fq, val);
    }

    for (ns, sa_cond, sa_msg) in &all_static_asserts {
        let val = compiler.eval_cxx_constexpr(sa_cond, ns, None, &empty_env, &HashMap::new())?;
        if !val.as_bool()? {
            return Err(if sa_msg.is_empty() {
                "static_assert failed".to_string()
            } else {
                format!("static_assert failed: {sa_msg}")
            });
        }
    }

    // Queue all concrete non-template functions AND all methods of concrete non-template classes!
    let initial_func_count = compiler.func_asts.len();
    for idx in 0..initial_func_count {
        let ast = compiler.func_asts[idx].clone();
        if !ast.tparams.is_empty() || ast.body.is_none() {
            continue;
        }
        if let Some(ref enc_qn) = ast.enclosing_class {
            // Skip inline copies already attached to `ConcreteClass::method_ast_ids` unless out-of-line
            if let Some(fq_cls) =
                compiler.resolve_class_group_fq(&ast.ns_path, enc_qn, enc_qn.segments.len())
            {
                let raw_targs = enc_qn.segments.last().unwrap().1.as_deref();
                // Only auto-instantiate concrete (non-dependent) class methods!
                if let Ok(cid) = compiler.instantiate_or_get_class(
                    &fq_cls,
                    raw_targs,
                    &ast.ns_path,
                    None,
                    &empty_env,
                ) {
                    let is_inline_member =
                        compiler.classes[cid.0 as usize].method_ast_ids.contains(&idx);
                    if is_inline_member {
                        let _ = compiler.get_or_queue_func_instance(idx, Some(cid), &[])?;
                    } else {
                        // Out-of-line concrete method that had no inline counterpart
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
            }
        } else {
            let _ = compiler.get_or_queue_func_instance(idx, None, &[])?;
        }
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
    let mut processed: HashSet<FuncInstanceId> = HashSet::new();
    while !compiler.pending_func_queue.is_empty() {
        let batch = std::mem::take(&mut compiler.pending_func_queue);
        for fid in batch {
            if processed.insert(fid) {
                compiler.lowering_inst_depth =
                    Some(compiler.func_instances[fid.0 as usize].inst_depth);
                compiler.lower_single_func_instance(fid)?;
            }
        }
    }

    // Remove any `extern` prototype that was also concretely defined in the module!
    let defined_syms: HashSet<String> = compiler
        .lowered_funcs
        .iter()
        .map(|f| f.name.clone())
        .collect();
    compiler
        .extern_funcs
        .retain(|ef| !defined_syms.contains(&ef.name));

    // Phase 5: Propagate GPU device reachability (`GlobalKernel` / `Device` / `HostDevice` -> callees)
    // and topologically order `HirModule::funcs` (callees before callers for `ptxas`)!
    propagate_device_exec_space(&mut compiler.lowered_funcs);
    let ordered_funcs = topo_sort_hir_funcs(compiler.lowered_funcs);

    let monomorph_stats = MonomorphStats {
        total_call_sites: compiler.total_template_calls,
        unique_instantiations: compiler.unique_template_insts.len(),
        instantiated_names: compiler.unique_template_insts,
    };

    Ok(HirModule {
        types: compiler.types,
        globals: Vec::new(),
        extern_funcs: compiler.extern_funcs,
        funcs: ordered_funcs,
        rodata_strings: compiler.rodata_strings,
        constant_vars: Vec::new(),
        has_cuda_launches: false,
        monomorph_stats,
    })
}

/// Upgrade `Host` helpers transitively called by `GlobalKernel` / `Device` / `HostDevice` functions
/// to `HostDevice` (provided they do not reference host-only `.rodata` string literals), enabling
/// seamless single-source CUDA C++17 `--expt-relaxed-constexpr` & extended-lambda ergonomics!
fn propagate_device_exec_space(funcs: &mut [HirFunc]) {
    let name_to_idx: HashMap<String, usize> = funcs
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name.clone(), i))
        .collect();

    let uses_rodata: Vec<bool> = funcs
        .iter()
        .map(|f| f.ops.iter().any(|op| matches!(op.kind, HirOpKind::StringAddr(_))))
        .collect();

    let callees_per_fn: Vec<Vec<usize>> = funcs
        .iter()
        .map(|f| {
            let mut cs = Vec::new();
            for op in &f.ops {
                if let HirOpKind::Call { ref callee, .. } | HirOpKind::CallSret { ref callee, .. } =
                    op.kind
                {
                    if let Some(&cidx) = name_to_idx.get(callee) {
                        if !cs.contains(&cidx) {
                            cs.push(cidx);
                        }
                    }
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

/// Topologically sort `HirFunc` definitions so callees precede callers (required by NVIDIA `ptxas`
/// whenever a `.func` device helper invokes another `.func` without forward prototypes!).
fn topo_sort_hir_funcs(funcs: Vec<HirFunc>) -> Vec<HirFunc> {
    let n = funcs.len();
    let name_to_idx: HashMap<String, usize> = funcs
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name.clone(), i))
        .collect();

    let mut state = vec![0u8; n]; // 0 = unvisited, 1 = visiting, 2 = done
    let mut post_order = Vec::with_capacity(n);

    fn dfs(
        u: usize,
        funcs: &[HirFunc],
        name_to_idx: &HashMap<String, usize>,
        state: &mut [u8],
        post_order: &mut Vec<usize>,
    ) {
        state[u] = 1;
        for op in &funcs[u].ops {
            if let HirOpKind::Call { ref callee, .. } | HirOpKind::CallSret { ref callee, .. } =
                op.kind
            {
                if let Some(&v) = name_to_idx.get(callee) {
                    if state[v] == 0 {
                        dfs(v, funcs, name_to_idx, state, post_order);
                    }
                }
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

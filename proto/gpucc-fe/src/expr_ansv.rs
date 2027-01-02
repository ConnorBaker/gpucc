//! Pass 3: Stackless Algebraic Expression Parsing via Depth-Weighted Precedence
//! and All-Nearest-Smaller-Values (ANSV) / Min-Cartesian Tree Parent Linking.
//!
//! Parses infix, prefix-unary, postfix call `f(a, b)`, template call `f<T>(a, b)`,
//! array subscript `arr[i + 1]`, C-style cast `(T)x`, and member access `s.x` / `p->x`
//! expressions without any recursive-descent operator stack:
//! 1. Assigns each expression item a unique total-order weight
//!    `AnsvKey = (rel_paren_depth, precedence, associativity_tie, index)`.
//! 2. Builds a parallel `MinAnsvKey` monoid tournament tree and queries
//!    `(left_smaller[i], right_smaller[i])` in parallel (`backend.parallel_map`).
//! 3. By the Cartesian Tree <-> ANSV theorem, `parent[i] = argmax_{L[i], R[i]} Key`
//!    directly links every operator and operand into a flat `ExprForest` in one pass.

use crate::dyck::DyckTree;
use crate::lexer::{TokKind, TokTable};
use gpucc_algebra::{AnsvKey, ComputeBackend, MinAnsvKey, Monoid};
use gpucc_ir::mir::string_literal_bytes;
use std::borrow::Cow;

pub const NO_EXPR: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryExprOp {
    Plus,
    Neg,
    LogNot,
    BitNot,
    Deref,
    AddrOf,
    PreInc,
    PreDec,
    SizeofExpr,
    AlignofExpr,
    Real,
    Imag,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinExprOp {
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
    LogOr,
    LogAnd,
    BitOr,
    BitXor,
    BitAnd,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Shl,
    Shr,
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Dot,
    Arrow,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedTypeSpec {
    Named(String),
    Ptr(Box<ParsedTypeSpec>),
    Array(Box<ParsedTypeSpec>, u32),
    /// Abstract array declarator with a general C integer constant-expression bound
    /// (e.g. `sizeof(char[(c) ? 1 : -1])`, `sizeof(int[ENUM_CONST])`).
    ArrayExpr {
        elem: Box<ParsedTypeSpec>,
        bound_src: String,
    },
    /// GNU `typeof(expr)` / `__typeof__(expr)` / `__typeof(expr)` evaluated against `HirTypeTable`.
    TypeofExpr(String),
    VectorBytes(Box<ParsedTypeSpec>, u32),
    FnPtr {
        ret: Box<ParsedTypeSpec>,
        params: Vec<ParsedTypeSpec>,
        variadic: bool,
    },
}

/// One `type-name : expr` (or `default : expr`) association of a C11 `_Generic` selection.
#[derive(Clone, Debug, PartialEq)]
pub struct GenericAssoc {
    /// `None` for the `default` association.
    pub ty: Option<ParsedTypeSpec>,
    /// Token range of the association's type name (the `default` keyword for the default arm).
    pub ty_range: (usize, usize),
    /// Token range of the association's result expression.
    pub expr_range: (usize, usize),
}

/// Parsed integer literal preserving C width & signedness suffixes (`u`/`U`, `l`/`LL`)
/// as well as hex (`0x`), binary (`0b`), and octal (`0755`) bases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntLitVal {
    pub bits: u64,
    pub is_unsigned: bool,
    pub is_long: bool,
    /// Character constant (`'a'`, `'\xff'`): `bits` holds the byte as a *signed* `char` widened to
    /// `int`; targets whose plain `char` is unsigned re-interpret it as `0..=255` when lowering.
    pub is_char: bool,
}

/// A `long double` literal in both target formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LongDoubleLitVal {
    /// AArch64: IEEE 754 binary128 bit pattern.
    pub binary128: u128,
    /// x86-64: the x87 80-bit extended value (64-bit significand).
    pub x87: X87Const,
}

/// Non-negative x87 extended-precision constant `mant * 2^exp2` (`mant` at most 64 bits wide),
/// or `+inf` when `is_inf`. Used for scalar folding and complex values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X87Const {
    pub mant: u64,
    pub exp2: i32,
    pub is_inf: bool,
}

impl X87Const {
    /// Explicit integer bit, biased exponent and 6 padding bytes for SysV AMD64.
    pub(crate) fn bits(self) -> u128 {
        let packed = if self.is_inf {
            0x7fffu128 << 63
        } else {
            let q = BigNat(vec![self.mant as u32, (self.mant >> 32) as u32]);
            ieee_bits_round(&q, i64::from(self.exp2), false, 63, 15)
        };
        let exp = packed >> 63;
        (exp << 64) | (u128::from(exp != 0) << 63) | (packed & ((1 << 63) - 1))
    }

    /// Round-to-nearest-even conversion to `double` (`(double)lit`).
    pub fn to_f64(self) -> f64 {
        if self.is_inf {
            return f64::INFINITY;
        }
        let q = BigNat(vec![self.mant as u32, (self.mant >> 32) as u32]);
        f64::from_bits(ieee_bits_round(&q, i64::from(self.exp2), false, 52, 11) as u64)
    }

    /// Round-to-nearest-even conversion to `float` (`(float)lit`, a single rounding).
    pub fn to_f32(self) -> f32 {
        if self.is_inf {
            return f32::INFINITY;
        }
        let q = BigNat(vec![self.mant as u32, (self.mant >> 32) as u32]);
        f32::from_bits(ieee_bits_round(&q, i64::from(self.exp2), false, 23, 8) as u32)
    }

    /// Truncation toward zero (`(unsigned long)lit`); `None` when the value does not fit 64 bits.
    pub fn to_u64_trunc(self) -> Option<u64> {
        if self.is_inf {
            return None;
        }
        if self.mant == 0 {
            return Some(0);
        }
        if self.exp2 >= 0 {
            if self.exp2 as u32 > self.mant.leading_zeros() {
                return None;
            }
            Some(self.mant << self.exp2)
        } else if self.exp2 <= -64 {
            Some(0)
        } else {
            Some(self.mant >> (-self.exp2))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ImaginaryLit {
    Float(f32),
    Double(f64),
    Long(LongDoubleLitVal),
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExprNodeKind {
    IntLit(IntLitVal),
    FloatLit(f32),
    DoubleLit(f64),
    /// `long double` constant (`l` / `L` suffix), correctly rounded (to nearest-even) from the
    /// literal's decimal or hexadecimal spelling for both `long double` formats.
    LongDoubleLit(LongDoubleLitVal),
    Imaginary(ImaginaryLit),
    StringLit(String),
    /// Wide / UTF-16 / UTF-32 string literal (`L"..."` / `U"..."` -> `unit_bytes = 4`,
    /// `u"..."` -> `unit_bytes = 2`). `bytes` holds the little-endian encoded code units
    /// WITHOUT the trailing NUL code unit (which is appended on `.rodata` emission).
    WideStringLit {
        unit_bytes: u8,
        bytes: Vec<u8>,
    },
    Ident(String),
    TemplateIdent {
        name: String,
        type_args: Vec<ParsedTypeSpec>,
    },
    Unary(UnaryExprOp),
    Cast(ParsedTypeSpec),
    CompoundLit {
        ty: ParsedTypeSpec,
        lbrace_tok: usize,
    },
    SizeofType(ParsedTypeSpec),
    AlignofType(ParsedTypeSpec),
    VaArg {
        ap_range: (usize, usize),
        ty: ParsedTypeSpec,
    },
    Offsetof {
        ty: ParsedTypeSpec,
        designator_range: (usize, usize),
    },
    StmtExpr {
        lbrace_tok: usize,
    },
    /// C11 §6.5.1.1 generic selection `_Generic(ctrl, type-name: expr, ..., default: expr)`.
    Generic {
        ctrl_range: (usize, usize),
        assocs: Vec<GenericAssoc>,
    },
    Binary(BinExprOp),
    /// Ternary `?`: `left` = condition, `right` = `TernaryColon` node.
    TernaryCond,
    /// Ternary `:`: `left` = true branch, `right` = false branch.
    TernaryColon,
    /// Postfix call `(`: `left` = callee, `right` = arg expression or `Comma` spine (`NO_EXPR` if 0 args).
    Call,
    /// Postfix subscript `[`: `left` = base array/ptr, `right` = index expression.
    Index,
    /// Argument separator `,` inside `Call`: flattens left-to-right into call arguments.
    Comma,
    /// Postfix `++` / `--` (`+1` or `-1` in-place).
    PostfixIncDec { is_inc: bool },
}

/// Flat Structure-of-Arrays expression Cartesian tree built by Pass 3.
#[derive(Clone, Debug)]
pub struct ExprCartesianTree {
    pub kinds: Vec<ExprNodeKind>,
    pub keys: Vec<AnsvKey>,
    pub parent: Vec<u32>,
    pub left: Vec<u32>,
    pub right: Vec<u32>,
    pub root: u32,
}

impl ExprCartesianTree {
    /// Collect flattened call arguments from the `right` subtree of a `Call` node.
    /// Only splits `ExprNodeKind::Comma` nodes at `call_depth + 1` so parenthesized
    /// comma expressions like `add2((10, 20))` remain a single comma-operator argument!
    pub fn collect_call_args(&self, call_node: u32) -> Vec<u32> {
        let mut args = Vec::new();
        let rhs = self.right[call_node as usize];
        if rhs == NO_EXPR {
            return args;
        }
        let arg_depth = self.keys[call_node as usize].depth + 1;
        let mut spine = Vec::new();
        let mut cur = rhs;
        while cur != NO_EXPR {
            if matches!(self.kinds[cur as usize], ExprNodeKind::Comma)
                && self.keys[cur as usize].depth == arg_depth
            {
                spine.push(self.right[cur as usize]);
                cur = self.left[cur as usize];
            } else {
                args.push(cur);
                break;
            }
        }
        while let Some(r) = spine.pop() {
            if r != NO_EXPR {
                args.push(r);
            }
        }
        args
    }
}

/// Parse a type specifier from `tokens[start..end]`, returning `Some(ParsedTypeSpec)` if the entire
/// slice is a valid C/CUDA type name (e.g. `int`, `const double*`, `unsigned short`, `uint32_t`,
/// `struct Pair*`, `union Bits`, `enum Mode`, `int[8]`, `int (*)(int, int)`, or a typedef/template `T`).
pub fn try_parse_type_slice(
    src: &str,
    tokens: &TokTable,
    start: usize,
    end: usize,
    known_type_names: &[String],
) -> Option<ParsedTypeSpec> {
    if start >= end {
        return None;
    }

    // Check for abstract function pointer type `RetType (*)(ParamTypes...)`!
    if let Some(fn_spec) =
        crate::c99_ext::try_parse_abstract_fn_ptr_slice(src, tokens, start, end, known_type_names)
    {
        return Some(fn_spec);
    }

    // Handle inline GNU `__attribute__((...))` / `__extension__` inside type slices!
    let mut vec_attr_bytes: Option<u32> = None;
    let mut i = start;
    while i < end {
        if matches!(tokens.kinds[i], TokKind::KwConst | TokKind::KwVolatile) {
            i += 1;
            continue;
        }
        if tokens.kinds[i] == TokKind::Ident && tokens.text(src, i) == "__extension__" {
            i += 1;
            continue;
        }
        if let Some((after_attr, opt_vb)) = skip_inline_gnu_attr(src, tokens, i, end) {
            if let Some(vb) = opt_vb {
                vec_attr_bytes = Some(vb);
            }
            i = after_attr;
            continue;
        }
        break;
    }
    if i >= end {
        return None;
    }

    let base_name = match tokens.kinds[i] {
        TokKind::KwVoid => {
            i += 1;
            "void".to_string()
        }
        TokKind::KwBool => {
            i += 1;
            "bool".to_string()
        }
        TokKind::KwFloat
        | TokKind::KwComplex
        | TokKind::KwChar
        | TokKind::KwShort
        | TokKind::KwInt
        | TokKind::KwLong
        | TokKind::KwSigned
        | TokKind::KwUnsigned
        | TokKind::KwDouble => {
            let (next_i, cname) = parse_c99_numeric_specifiers(tokens, i, end)?;
            i = next_i;
            cname.to_string()
        }
        TokKind::KwStruct => {
            i += 1;
            while i < end {
                if matches!(tokens.kinds[i], TokKind::KwConst | TokKind::KwVolatile) {
                    i += 1;
                } else if let Some((after_attr, opt_vb)) = skip_inline_gnu_attr(src, tokens, i, end)
                {
                    if let Some(vb) = opt_vb {
                        vec_attr_bytes = Some(vb);
                    }
                    i = after_attr;
                } else {
                    break;
                }
            }
            if i >= end || tokens.kinds[i] != TokKind::Ident {
                return None;
            }
            let sname = format!("struct {}", tokens.text(src, i));
            i += 1;
            sname
        }
        TokKind::KwUnion => {
            i += 1;
            while i < end {
                if matches!(tokens.kinds[i], TokKind::KwConst | TokKind::KwVolatile) {
                    i += 1;
                } else if let Some((after_attr, opt_vb)) = skip_inline_gnu_attr(src, tokens, i, end)
                {
                    if let Some(vb) = opt_vb {
                        vec_attr_bytes = Some(vb);
                    }
                    i = after_attr;
                } else {
                    break;
                }
            }
            if i >= end || tokens.kinds[i] != TokKind::Ident {
                return None;
            }
            let uname = format!("union {}", tokens.text(src, i));
            i += 1;
            uname
        }
        TokKind::KwEnum => {
            i += 1;
            while i < end {
                if matches!(tokens.kinds[i], TokKind::KwConst | TokKind::KwVolatile) {
                    i += 1;
                } else if let Some((after_attr, opt_vb)) = skip_inline_gnu_attr(src, tokens, i, end)
                {
                    if let Some(vb) = opt_vb {
                        vec_attr_bytes = Some(vb);
                    }
                    i = after_attr;
                } else {
                    break;
                }
            }
            if i >= end || tokens.kinds[i] != TokKind::Ident {
                return None;
            }
            let ename = format!("enum {}", tokens.text(src, i));
            i += 1;
            ename
        }
        TokKind::Ident => {
            let ident = tokens.text(src, i);
            if matches!(ident, "typeof" | "__typeof" | "__typeof__")
                && i + 1 < end
                && tokens.kinds[i + 1] == TokKind::LParen
            {
                let mut d = 0i32;
                let mut rp = None;
                for k in (i + 1)..end {
                    match tokens.kinds[k] {
                        TokKind::LParen => d += 1,
                        TokKind::RParen => {
                            d -= 1;
                            if d == 0 {
                                rp = Some(k);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                let rp = rp?;
                if i + 2 >= rp {
                    return None;
                }
                let inner_spec = if let Some(ts) =
                    try_parse_type_slice(src, tokens, i + 2, rp, known_type_names)
                {
                    ts
                } else {
                    let b0 = tokens.offsets[i + 2] as usize;
                    let b1 = tokens.offsets[rp - 1] as usize + tokens.lengths[rp - 1] as usize;
                    ParsedTypeSpec::TypeofExpr(src[b0..b1].to_string())
                };
                i = rp + 1;
                let mut spec = inner_spec;
                let mut array_dims: Vec<Result<u32, String>> = Vec::new();
                while i < end {
                    match tokens.kinds[i] {
                        TokKind::Star if array_dims.is_empty() => {
                            spec = ParsedTypeSpec::Ptr(Box::new(spec));
                            i += 1;
                        }
                        TokKind::KwConst | TokKind::KwVolatile => {
                            i += 1;
                        }
                        TokKind::Ident
                            if matches!(tokens.text(src, i), "__attribute__" | "__attribute") =>
                        {
                            let (after_attr, opt_vb) = skip_inline_gnu_attr(src, tokens, i, end)?;
                            if let Some(vb) = opt_vb {
                                vec_attr_bytes = Some(vb);
                            }
                            i = after_attr;
                        }
                        TokKind::LBracket => {
                            let mut d = 0i32;
                            let mut rbr = None;
                            for k in i..end {
                                match tokens.kinds[k] {
                                    TokKind::LBracket => d += 1,
                                    TokKind::RBracket => {
                                        d -= 1;
                                        if d == 0 {
                                            rbr = Some(k);
                                            break;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            let rbr = rbr?;
                            if i + 1 >= rbr {
                                return None;
                            }
                            if let Some(dim) = eval_type_slice_array_bound(src, tokens, i + 1, rbr)
                            {
                                array_dims.push(Ok(dim));
                            } else {
                                let b0 = tokens.offsets[i + 1] as usize;
                                let b1 = tokens.offsets[rbr - 1] as usize
                                    + tokens.lengths[rbr - 1] as usize;
                                array_dims.push(Err(src[b0..b1].to_string()));
                            }
                            i = rbr + 1;
                        }
                        _ => return None,
                    }
                }
                for dim_res in array_dims.into_iter().rev() {
                    spec = match dim_res {
                        Ok(dim) => ParsedTypeSpec::Array(Box::new(spec), dim),
                        Err(bound_src) => ParsedTypeSpec::ArrayExpr {
                            elem: Box::new(spec),
                            bound_src,
                        },
                    };
                }
                if let Some(vb) = vec_attr_bytes {
                    spec = ParsedTypeSpec::VectorBytes(Box::new(spec), vb);
                }
                return Some(spec);
            } else if known_type_names.iter().any(|t| t == ident)
                || crate::c99_ext::is_builtin_c99_typedef(ident)
                || builtin_cuda_runtime_typedef(ident).is_some()
            {
                i += 1;
                ident.to_string()
            } else {
                return None;
            }
        }
        _ => return None,
    };

    // CUDA runtime handle types (`cudaError_t`, `cudaStream_t`) are recognized even without
    // `<cuda_runtime.h>`; a user `typedef` of the same name takes precedence.
    let mut spec = match builtin_cuda_runtime_typedef(&base_name) {
        Some(builtin) if !known_type_names.iter().any(|t| *t == base_name) => builtin,
        _ => ParsedTypeSpec::Named(base_name),
    };
    let mut array_dims: Vec<Result<u32, String>> = Vec::new();
    while i < end {
        match tokens.kinds[i] {
            TokKind::Star if array_dims.is_empty() => {
                spec = ParsedTypeSpec::Ptr(Box::new(spec));
                i += 1;
            }
            TokKind::KwConst | TokKind::KwVolatile => {
                i += 1;
            }
            TokKind::Ident if matches!(tokens.text(src, i), "__attribute__" | "__attribute") => {
                let (after_attr, opt_vb) = skip_inline_gnu_attr(src, tokens, i, end)?;
                if let Some(vb) = opt_vb {
                    vec_attr_bytes = Some(vb);
                }
                i = after_attr;
            }
            TokKind::LBracket => {
                // Fixed-size or constant-expression array suffix e.g. `sizeof(int[8])`,
                // `sizeof(int[2][4])`, `sizeof(char[(c) ? 1 : -1])`, `sizeof(int[ENUM_CONST])`.
                let mut d = 0i32;
                let mut rbr = None;
                for k in i..end {
                    match tokens.kinds[k] {
                        TokKind::LBracket => d += 1,
                        TokKind::RBracket => {
                            d -= 1;
                            if d == 0 {
                                rbr = Some(k);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                let rbr = rbr?;
                if i + 1 >= rbr {
                    return None;
                }
                if let Some(dim) = eval_type_slice_array_bound(src, tokens, i + 1, rbr) {
                    array_dims.push(Ok(dim));
                } else {
                    let b0 = tokens.offsets[i + 1] as usize;
                    let b1 = tokens.offsets[rbr - 1] as usize + tokens.lengths[rbr - 1] as usize;
                    array_dims.push(Err(src[b0..b1].to_string()));
                }
                i = rbr + 1;
            }
            _ => return None,
        }
    }
    for dim_res in array_dims.into_iter().rev() {
        spec = match dim_res {
            Ok(dim) => ParsedTypeSpec::Array(Box::new(spec), dim),
            Err(bound_src) => ParsedTypeSpec::ArrayExpr {
                elem: Box::new(spec),
                bound_src,
            },
        };
    }
    if let Some(vb) = vec_attr_bytes {
        spec = ParsedTypeSpec::VectorBytes(Box::new(spec), vb);
    }
    Some(spec)
}

/// Parse an order-independent C99 §6.7.2 numeric type-specifier sequence
/// (e.g. `short unsigned int`, `unsigned short int`, `long long unsigned int`,
/// `char signed`, `long double`), allowing interleaved `const` / `volatile`.
fn parse_c99_numeric_specifiers(
    tokens: &TokTable,
    start: usize,
    end: usize,
) -> Option<(usize, &'static str)> {
    let mut i = start;
    let mut has_char = false;
    let mut has_short = false;
    let mut long_cnt = 0u8;
    let mut has_int = false;
    let mut has_double = false;
    let mut has_float = false;
    let mut has_complex = false;
    let mut has_signed = false;
    let mut has_unsigned = false;
    let mut any_type_kw = false;

    while i < end {
        match tokens.kinds[i] {
            TokKind::KwChar => {
                if has_char {
                    return None;
                }
                has_char = true;
                any_type_kw = true;
            }
            TokKind::KwShort => {
                if has_short {
                    return None;
                }
                has_short = true;
                any_type_kw = true;
            }
            TokKind::KwLong => {
                if long_cnt >= 2 {
                    return None;
                }
                long_cnt += 1;
                any_type_kw = true;
            }
            TokKind::KwInt => {
                if has_int {
                    return None;
                }
                has_int = true;
                any_type_kw = true;
            }
            TokKind::KwComplex if !has_complex => {
                has_complex = true;
                any_type_kw = true;
            }
            TokKind::KwFloat if !has_float => {
                has_float = true;
                any_type_kw = true;
            }
            TokKind::KwDouble => {
                if has_double {
                    return None;
                }
                has_double = true;
                any_type_kw = true;
            }
            TokKind::KwSigned => {
                if has_signed {
                    return None;
                }
                has_signed = true;
                any_type_kw = true;
            }
            TokKind::KwUnsigned => {
                if has_unsigned {
                    return None;
                }
                has_unsigned = true;
                any_type_kw = true;
            }
            TokKind::KwConst | TokKind::KwVolatile => {}
            _ => break,
        }
        i += 1;
    }

    if !any_type_kw || (has_signed && has_unsigned) {
        return None;
    }
    let cname = if has_double || has_float || has_complex {
        if has_char || has_short || has_int || has_signed || has_unsigned || long_cnt > 1 {
            return None;
        }
        match (has_float, has_double, long_cnt, has_complex) {
            (true, false, 0, false) => "float",
            (true, false, 0, true) => "float _Complex",
            (false, true, 1, false) => "long double",
            (false, true, 1, true) => "long double _Complex",
            (false, true, 0, false) => "double",
            (false, _, 0, true) => "double _Complex", // GNU bare _Complex
            _ => return None,
        }
    } else if has_char {
        if has_short || long_cnt > 0 || has_int {
            return None;
        }
        if has_unsigned {
            "uchar"
        } else if has_signed {
            "schar"
        } else {
            "char"
        }
    } else if has_short {
        if long_cnt > 0 {
            return None;
        }
        if has_unsigned {
            "ushort"
        } else {
            "short"
        }
    } else if long_cnt > 0 {
        if has_unsigned {
            "ulong"
        } else {
            "long"
        }
    } else if has_unsigned {
        "uint"
    } else {
        "int"
    };
    Some((i, cname))
}

/// Skip `__attribute__((...))` inside `try_parse_type_slice` (which has no `DyckTree`),
/// extracting a literal `vector_size(16)` / `__vector_size__(16)` if present.
fn skip_inline_gnu_attr(
    src: &str,
    tokens: &TokTable,
    idx: usize,
    end: usize,
) -> Option<(usize, Option<u32>)> {
    if idx + 1 >= end
        || tokens.kinds[idx] != TokKind::Ident
        || !matches!(tokens.text(src, idx), "__attribute__" | "__attribute")
        || tokens.kinds[idx + 1] != TokKind::LParen
    {
        return None;
    }
    let mut depth = 0i32;
    let mut close = None;
    for k in (idx + 1)..end {
        match tokens.kinds[k] {
            TokKind::LParen => depth += 1,
            TokKind::RParen => {
                depth -= 1;
                if depth == 0 {
                    close = Some(k);
                    break;
                }
            }
            _ => {}
        }
    }
    let close = close?;
    let mut vb = None;
    let mut k = idx + 2;
    while k < close {
        if tokens.kinds[k] == TokKind::Ident
            && matches!(tokens.text(src, k), "vector_size" | "__vector_size__")
        {
            if k + 1 >= close || tokens.kinds[k + 1] != TokKind::LParen {
                return None;
            }
            let mut sub_depth = 0i32;
            let mut arg_rp = None;
            for p in (k + 1)..close {
                match tokens.kinds[p] {
                    TokKind::LParen => sub_depth += 1,
                    TokKind::RParen => {
                        sub_depth -= 1;
                        if sub_depth == 0 {
                            arg_rp = Some(p);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let arg_rp = arg_rp?;
            let mut inner_s = k + 2;
            let mut inner_e = arg_rp;
            while inner_s + 1 < inner_e
                && tokens.kinds[inner_s] == TokKind::LParen
                && tokens.kinds[inner_e - 1] == TokKind::RParen
            {
                let mut d = 0i32;
                let mut wraps_all = true;
                for p in inner_s..(inner_e - 1) {
                    match tokens.kinds[p] {
                        TokKind::LParen => d += 1,
                        TokKind::RParen => {
                            d -= 1;
                            if d == 0 {
                                wraps_all = false;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                if wraps_all {
                    inner_s += 1;
                    inner_e -= 1;
                } else {
                    break;
                }
            }
            if inner_s + 1 == inner_e && tokens.kinds[inner_s] == TokKind::IntLit {
                let lit = parse_int_literal(tokens.text(src, inner_s)).ok()?;
                vb = Some(lit.bits as u32);
            } else {
                return None;
            }
            k = arg_rp + 1;
        } else {
            k += 1;
        }
    }
    Some((close + 1, vb))
}

/// Built-in CUDA runtime typedefs: `cudaError_t` is an `int`-sized enum and `cudaStream_t` an
/// opaque pointer (`struct CUstream_st*`).
fn builtin_cuda_runtime_typedef(ident: &str) -> Option<ParsedTypeSpec> {
    match ident {
        "cudaError_t" => Some(ParsedTypeSpec::Named("int".to_string())),
        "cudaStream_t" => Some(ParsedTypeSpec::Ptr(Box::new(ParsedTypeSpec::Named(
            "void".to_string(),
        )))),
        _ => None,
    }
}

/// Evaluate a simple arithmetic constant expression `tokens[start..end]` inside a type-slice
/// array bound (`sizeof(char[2 * 4])`, `sizeof(int[(1 << 3)])`) without requiring a `DyckTree`.
fn eval_type_slice_array_bound(
    src: &str,
    tokens: &TokTable,
    start: usize,
    end: usize,
) -> Option<u32> {
    fn parse_add(src: &str, t: &TokTable, pos: &mut usize, end: usize) -> Option<i64> {
        let mut v = parse_mul(src, t, pos, end)?;
        while *pos < end {
            match t.kinds[*pos] {
                TokKind::Plus => {
                    *pos += 1;
                    v = v.checked_add(parse_mul(src, t, pos, end)?)?;
                }
                TokKind::Minus => {
                    *pos += 1;
                    v = v.checked_sub(parse_mul(src, t, pos, end)?)?;
                }
                TokKind::Shl => {
                    *pos += 1;
                    v = v.checked_shl(parse_mul(src, t, pos, end)? as u32)?;
                }
                TokKind::Shr => {
                    *pos += 1;
                    v = v.checked_shr(parse_mul(src, t, pos, end)? as u32)?;
                }
                _ => break,
            }
        }
        Some(v)
    }
    fn parse_mul(src: &str, t: &TokTable, pos: &mut usize, end: usize) -> Option<i64> {
        let mut v = parse_atom(src, t, pos, end)?;
        while *pos < end {
            match t.kinds[*pos] {
                TokKind::Star => {
                    *pos += 1;
                    v = v.checked_mul(parse_atom(src, t, pos, end)?)?;
                }
                TokKind::Slash => {
                    *pos += 1;
                    let r = parse_atom(src, t, pos, end)?;
                    if r == 0 {
                        return None;
                    }
                    v = v.checked_div(r)?;
                }
                _ => break,
            }
        }
        Some(v)
    }
    fn parse_atom(src: &str, t: &TokTable, pos: &mut usize, end: usize) -> Option<i64> {
        if *pos >= end {
            return None;
        }
        match t.kinds[*pos] {
            TokKind::Plus => {
                *pos += 1;
                parse_atom(src, t, pos, end)
            }
            TokKind::Minus => {
                *pos += 1;
                parse_atom(src, t, pos, end)?.checked_neg()
            }
            TokKind::LParen => {
                *pos += 1;
                let v = parse_add(src, t, pos, end)?;
                if *pos >= end || t.kinds[*pos] != TokKind::RParen {
                    return None;
                }
                *pos += 1;
                Some(v)
            }
            TokKind::IntLit => {
                let lit = parse_int_literal(t.text(src, *pos)).ok()?;
                *pos += 1;
                Some(lit.bits as i64)
            }
            _ => None,
        }
    }

    if start >= end {
        return None;
    }
    let mut pos = start;
    let val = parse_add(src, tokens, &mut pos, end)?;
    if pos == end && val > 0 && val <= u32::MAX as i64 {
        Some(val as u32)
    } else {
        None
    }
}

/// Returns `true` if `tokens[idx]` can syntactically begin a C99 §6.5.4 `cast-expression`
/// (or `{` for a C99 compound literal `(Type){ ... }`).
#[inline]
fn can_start_cast_operand(tk: TokKind) -> bool {
    matches!(
        tk,
        TokKind::Ident
            | TokKind::IntLit
            | TokKind::FloatLit
            | TokKind::StringLit
            | TokKind::CharLit
            | TokKind::LParen
            | TokKind::LBrace
            | TokKind::KwSizeof
            | TokKind::Plus
            | TokKind::Minus
            | TokKind::Star
            | TokKind::Amp
            | TokKind::Tilde
            | TokKind::Bang
            | TokKind::PlusPlus
            | TokKind::MinusMinus
    )
}

#[inline]
fn is_alignof_ident(s: &str) -> bool {
    matches!(s, "_Alignof" | "__alignof__" | "__alignof" | "alignof")
}

/// Split `( arg0 , arg1 )` at `lparen..rparen` on its single top-level comma.
fn split_two_top_args(tokens: &TokTable, dyck: &DyckTree, lparen: usize, rparen: usize) -> Option<usize> {
    let inner_d = dyck.depth[lparen] + 1;
    let mut found = None;
    for k in (lparen + 1)..rparen {
        if dyck.depth[k] == inner_d && tokens.kinds[k] == TokKind::Comma {
            if found.is_some() {
                return None;
            }
            found = Some(k);
        }
    }
    found
}

/// Parse an expression token span `tok_start..tok_end` into a flat `ExprCartesianTree`
/// using depth-weighted precedence and parallel ANSV (zero operator stack).
pub fn parse_expr_ansv<B: ComputeBackend>(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    tok_start: usize,
    tok_end: usize,
    known_types: &[String],
    known_templates: &[String],
    backend: &B,
) -> Result<ExprCartesianTree, String> {
    if tok_start >= tok_end {
        return Err("empty expression span".to_string());
    }

    let span_len = tok_end - tok_start;
    let base_depth = dyck.depth[tok_start];
    let mut kinds: Vec<ExprNodeKind> = Vec::with_capacity(span_len);
    let mut keys: Vec<AnsvKey> = Vec::with_capacity(span_len);
    let mut ternary_depths: Vec<u32> = Vec::new();
    let mut after_value = false;

    let mut t = tok_start;

    while t < tok_end {
        let rel_depth = dyck.depth[t].saturating_sub(base_depth);
        let eff_depth = rel_depth + (ternary_depths.len() as u32);
        let tk = tokens.kinds[t];
        let idx = kinds.len() as u32;

        // Skip GNU `__extension__` prefix markers inside expressions.
        if tk == TokKind::Ident && !after_value && tokens.text(src, t) == "__extension__" {
            t += 1;
            continue;
        }

        if tk == TokKind::Ident && !after_value {
            let projection = match tokens.text(src, t) {
                "__real" | "__real__" => Some(UnaryExprOp::Real),
                "__imag" | "__imag__" => Some(UnaryExprOp::Imag),
                _ => None,
            };
            if let Some(op) = projection {
                kinds.push(ExprNodeKind::Unary(op));
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 13,
                    tie: idx,
                    index: idx,
                });
                t += 1;
                continue;
            }
        }

        // 0a. `sizeof(Type)` vs `sizeof(expr)` / `sizeof expr`
        // Note: `sizeof (Type){ ... }` is `sizeof` applied to a C99 compound literal expression!
        if tk == TokKind::KwSizeof && !after_value {
            if t + 1 < tok_end && tokens.kinds[t + 1] == TokKind::LParen {
                let close = dyck.match_idx[t + 1] as usize;
                if close < tok_end
                    && (close + 1 >= tok_end || tokens.kinds[close + 1] != TokKind::LBrace)
                    && let Some(ty) = try_parse_type_slice(src, tokens, t + 2, close, known_types)
                {
                    kinds.push(ExprNodeKind::SizeofType(ty));
                    keys.push(AnsvKey {
                        depth: eff_depth,
                        prec: 15,
                        tie: idx,
                        index: idx,
                    });
                    after_value = true;
                    t = close + 1;
                    continue;
                }
            }
            kinds.push(ExprNodeKind::Unary(UnaryExprOp::SizeofExpr));
            keys.push(AnsvKey {
                depth: eff_depth,
                prec: 13,
                tie: idx,
                index: idx,
            });
            after_value = false;
            t += 1;
            continue;
        }

        // 0b. `_Alignof(Type)` / `__alignof__(Type)` / `__alignof__(expr)`
        if tk == TokKind::Ident && !after_value && is_alignof_ident(tokens.text(src, t)) {
            if t + 1 < tok_end && tokens.kinds[t + 1] == TokKind::LParen {
                let close = dyck.match_idx[t + 1] as usize;
                if close < tok_end
                    && (close + 1 >= tok_end || tokens.kinds[close + 1] != TokKind::LBrace)
                    && let Some(ty) = try_parse_type_slice(src, tokens, t + 2, close, known_types)
                {
                    kinds.push(ExprNodeKind::AlignofType(ty));
                    keys.push(AnsvKey {
                        depth: eff_depth,
                        prec: 15,
                        tie: idx,
                        index: idx,
                    });
                    after_value = true;
                    t = close + 1;
                    continue;
                }
            }
            kinds.push(ExprNodeKind::Unary(UnaryExprOp::AlignofExpr));
            keys.push(AnsvKey {
                depth: eff_depth,
                prec: 13,
                tie: idx,
                index: idx,
            });
            after_value = false;
            t += 1;
            continue;
        }

        // 0c. `__builtin_va_arg(ap_expr, Type)`
        if tk == TokKind::Ident
            && !after_value
            && tokens.text(src, t) == "__builtin_va_arg"
            && t + 1 < tok_end
            && tokens.kinds[t + 1] == TokKind::LParen
        {
            let lp = t + 1;
            let rp = dyck.match_idx[lp] as usize;
            if rp >= tok_end {
                return Err("unclosed `__builtin_va_arg(...)`".to_string());
            }
            let comma = split_two_top_args(tokens, dyck, lp, rp)
                .ok_or_else(|| "`__builtin_va_arg` expects `(ap, type)`".to_string())?;
            if lp + 1 >= comma || comma + 1 >= rp {
                return Err("empty argument in `__builtin_va_arg(ap, type)`".to_string());
            }
            let ty = try_parse_type_slice(src, tokens, comma + 1, rp, known_types)
                .ok_or_else(|| "invalid type name in `__builtin_va_arg(ap, type)`".to_string())?;
            kinds.push(ExprNodeKind::VaArg {
                ap_range: (lp + 1, comma),
                ty,
            });
            keys.push(AnsvKey {
                depth: eff_depth,
                prec: 15,
                tie: idx,
                index: idx,
            });
            after_value = true;
            t = rp + 1;
            continue;
        }

        // 0d. `__builtin_offsetof(Type, member_designator)`
        if tk == TokKind::Ident
            && !after_value
            && tokens.text(src, t) == "__builtin_offsetof"
            && t + 1 < tok_end
            && tokens.kinds[t + 1] == TokKind::LParen
        {
            let lp = t + 1;
            let rp = dyck.match_idx[lp] as usize;
            if rp >= tok_end {
                return Err("unclosed `__builtin_offsetof(...)`".to_string());
            }
            let comma = split_two_top_args(tokens, dyck, lp, rp)
                .ok_or_else(|| "`__builtin_offsetof` expects `(type, member)`".to_string())?;
            if lp + 1 >= comma || comma + 1 >= rp {
                return Err("empty argument in `__builtin_offsetof(type, member)`".to_string());
            }
            let ty = try_parse_type_slice(src, tokens, lp + 1, comma, known_types)
                .ok_or_else(|| "invalid type name in `__builtin_offsetof(type, member)`".to_string())?;
            kinds.push(ExprNodeKind::Offsetof {
                ty,
                designator_range: (comma + 1, rp),
            });
            keys.push(AnsvKey {
                depth: eff_depth,
                prec: 15,
                tie: idx,
                index: idx,
            });
            after_value = true;
            t = rp + 1;
            continue;
        }

        // 0e. C11 `_Generic(ctrl, type-name: expr, ..., default: expr)`
        if tk == TokKind::Ident
            && !after_value
            && tokens.text(src, t) == "_Generic"
            && t + 1 < tok_end
            && tokens.kinds[t + 1] == TokKind::LParen
        {
            let lp = t + 1;
            let rp = dyck.match_idx[lp] as usize;
            if rp >= tok_end {
                return Err("unclosed `_Generic(...)`".to_string());
            }
            let inner_d = dyck.depth[lp] + 1;
            let mut pieces: Vec<(usize, usize)> = Vec::new();
            let mut piece_start = lp + 1;
            for k in (lp + 1)..rp {
                if dyck.depth[k] == inner_d && tokens.kinds[k] == TokKind::Comma {
                    pieces.push((piece_start, k));
                    piece_start = k + 1;
                }
            }
            pieces.push((piece_start, rp));
            if pieces.len() < 2 || pieces.iter().any(|&(s, e)| s >= e) {
                return Err(
                    "`_Generic` expects `(controlling-expression, type-name: expression, ...)`"
                        .to_string(),
                );
            }
            let mut assocs: Vec<GenericAssoc> = Vec::with_capacity(pieces.len() - 1);
            for &(ps, pe) in &pieces[1..] {
                let colon = (ps..pe)
                    .find(|&k| dyck.depth[k] == inner_d && tokens.kinds[k] == TokKind::Colon)
                    .ok_or_else(|| "`_Generic` association is missing `:`".to_string())?;
                if colon == ps || colon + 1 >= pe {
                    return Err("empty type name or expression in `_Generic` association".to_string());
                }
                let ty = if colon == ps + 1 && tokens.kinds[ps] == TokKind::KwDefault {
                    if assocs.iter().any(|a| a.ty.is_none()) {
                        return Err("duplicate `default` association in `_Generic`".to_string());
                    }
                    None
                } else {
                    Some(
                        try_parse_type_slice(src, tokens, ps, colon, known_types).ok_or_else(|| {
                            "invalid type name in `_Generic` association".to_string()
                        })?,
                    )
                };
                assocs.push(GenericAssoc {
                    ty,
                    ty_range: (ps, colon),
                    expr_range: (colon + 1, pe),
                });
            }
            kinds.push(ExprNodeKind::Generic {
                ctrl_range: pieces[0],
                assocs,
            });
            keys.push(AnsvKey {
                depth: eff_depth,
                prec: 15,
                tie: idx,
                index: idx,
            });
            after_value = true;
            t = rp + 1;
            continue;
        }

        // 1. GNU statement expression `({ ... })`, C99 compound literal `(Type){ ... }`, or C-style cast `(Type)expr`.
        if tk == TokKind::LParen && !after_value {
            let close = dyck.match_idx[t] as usize;
            if close < tok_end
                && t + 1 < close
                && tokens.kinds[t + 1] == TokKind::LBrace
                && (dyck.match_idx[t + 1] as usize) + 1 == close
            {
                kinds.push(ExprNodeKind::StmtExpr { lbrace_tok: t + 1 });
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 15,
                    tie: idx,
                    index: idx,
                });
                after_value = true;
                t = close + 1;
                continue;
            }
            if close < tok_end
                && close + 1 < tok_end
                && can_start_cast_operand(tokens.kinds[close + 1])
                && let Some(ty) = try_parse_type_slice(src, tokens, t + 1, close, known_types)
            {
                if tokens.kinds[close + 1] == TokKind::LBrace {
                    let lbrace = close + 1;
                    let rbrace = dyck.match_idx[lbrace] as usize;
                    if rbrace < tok_end {
                        kinds.push(ExprNodeKind::CompoundLit {
                            ty,
                            lbrace_tok: lbrace,
                        });
                        keys.push(AnsvKey {
                            depth: eff_depth,
                            prec: 15,
                            tie: idx,
                            index: idx,
                        });
                        after_value = true;
                        t = rbrace + 1;
                        continue;
                    }
                }
                kinds.push(ExprNodeKind::Cast(ty));
                // Prefix unary: prec 13, right-associative (`tie = idx`).
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 13,
                    tie: idx,
                    index: idx,
                });
                after_value = false;
                t = close + 1;
                continue;
            }
        }

        // 2. Check for explicit template function call `name<T1, T2>(...)`.
        if tk == TokKind::Ident && !after_value && t + 1 < tok_end && tokens.kinds[t + 1] == TokKind::Lt {
            let ident_name = tokens.text(src, t);
            if known_templates.iter().any(|k| k == ident_name)
                && let Some((type_args, after_gt)) =
                    try_parse_template_args(src, tokens, dyck, t + 1, tok_end, known_types)
            {
                kinds.push(ExprNodeKind::TemplateIdent {
                    name: ident_name.to_string(),
                    type_args,
                });
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 15,
                    tie: idx,
                    index: idx,
                });
                after_value = true;
                t = after_gt;
                continue;
            }
        }

        match tk {
            TokKind::LParen => {
                if after_value {
                    // Postfix function call `(`: prec 14, left-associative.
                    kinds.push(ExprNodeKind::Call);
                    keys.push(AnsvKey {
                        depth: eff_depth,
                        prec: 14,
                        tie: u32::MAX - idx,
                        index: idx,
                    });
                }
                // Grouping or call `(` opens a fresh sub-expression context.
                after_value = false;
                t += 1;
            }
            TokKind::RParen | TokKind::RBracket => {
                after_value = true;
                t += 1;
            }
            TokKind::LBracket => {
                // Postfix array index `[`: prec 14, left-associative.
                kinds.push(ExprNodeKind::Index);
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 14,
                    tie: u32::MAX - idx,
                    index: idx,
                });
                after_value = false;
                t += 1;
            }
            TokKind::Comma => {
                kinds.push(ExprNodeKind::Comma);
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 0,
                    tie: u32::MAX - idx,
                    index: idx,
                });
                after_value = false;
                t += 1;
            }
            TokKind::Question if after_value => {
                kinds.push(ExprNodeKind::TernaryCond);
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 2,
                    tie: idx,
                    index: idx,
                });
                ternary_depths.push(rel_depth);
                after_value = false;
                t += 1;
            }
            TokKind::Colon => {
                if ternary_depths.last() != Some(&rel_depth) {
                    return Err("unexpected `:` without matching ternary `?`".to_string());
                }
                ternary_depths.pop();
                let colon_depth = rel_depth + (ternary_depths.len() as u32);
                kinds.push(ExprNodeKind::TernaryColon);
                keys.push(AnsvKey {
                    depth: colon_depth,
                    prec: 2,
                    tie: idx,
                    index: idx,
                });
                after_value = false;
                t += 1;
            }
            // A quote can also form an actual character token next to a
            // number (`1'.'5`). These are operands, not digit separators.
            TokKind::IntLit | TokKind::FloatLit | TokKind::CharLit if after_value => {
                return Err(format!("missing operator before `{}`", tokens.text(src, t)));
            }
            TokKind::IntLit | TokKind::FloatLit
                if let Some(lit) = imaginary_literal(tokens.text(src, t), tk)? =>
            {
                kinds.push(ExprNodeKind::Imaginary(lit));
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 15,
                    tie: idx,
                    index: idx,
                });
                after_value = true;
                t += 1;
            }
            TokKind::IntLit => {
                let val = parse_int_literal(tokens.text(src, t))?;
                kinds.push(ExprNodeKind::IntLit(val));
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 15,
                    tie: idx,
                    index: idx,
                });
                after_value = true;
                t += 1;
            }
            TokKind::CharLit => {
                let raw_ch = tokens.text(src, t);
                let is_wide_ch =
                    raw_ch.starts_with('L') || raw_ch.starts_with('U') || raw_ch.starts_with("u'");
                let val = parse_char_literal(raw_ch)?;
                kinds.push(ExprNodeKind::IntLit(IntLitVal {
                    bits: val as u64,
                    is_unsigned: raw_ch.starts_with("u'"),
                    is_long: false,
                    is_char: !is_wide_ch,
                }));
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 15,
                    tie: idx,
                    index: idx,
                });
                after_value = true;
                t += 1;
            }
            TokKind::FloatLit => {
                let raw_tok = strip_float_digit_separators(tokens.text(src, t))?;
                let is_hex = raw_tok.starts_with("0x") || raw_tok.starts_with("0X");
                let is_f32 = raw_tok.ends_with('f') || raw_tok.ends_with('F');
                let is_long_double = raw_tok.ends_with('l') || raw_tok.ends_with('L');
                let raw = raw_tok
                    .strip_suffix(['f', 'F', 'l', 'L'])
                    .unwrap_or(&raw_tok);
                if is_long_double {
                    kinds.push(ExprNodeKind::LongDoubleLit(LongDoubleLitVal {
                        binary128: f128_bits_from_literal(raw)?,
                        x87: x87_const_from_literal(raw)?,
                    }));
                    keys.push(AnsvKey {
                        depth: eff_depth,
                        prec: 15,
                        tie: idx,
                        index: idx,
                    });
                    after_value = true;
                    t += 1;
                    continue;
                }
                let val: f64 = if is_hex {
                    parse_hex_float(raw)?
                } else {
                    raw.parse()
                        .map_err(|e| format!("invalid floating literal `{raw}`: {e}"))?
                };
                if is_f32 {
                    let fv: f32 = if is_hex {
                        val as f32
                    } else {
                        raw.parse()
                            .map_err(|e| format!("invalid float literal `{raw}`: {e}"))?
                    };
                    kinds.push(ExprNodeKind::FloatLit(fv));
                } else {
                    kinds.push(ExprNodeKind::DoubleLit(val));
                }
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 15,
                    tie: idx,
                    index: idx,
                });
                after_value = true;
                t += 1;
            }
            TokKind::StringLit => {
                let mut unit_w = string_literal_unit_width(tokens.text(src, t));
                let mut s = decode_string_literal(tokens.text(src, t));
                t += 1;
                while t < tok_end && tokens.kinds[t] == TokKind::StringLit {
                    unit_w = unit_w.max(string_literal_unit_width(tokens.text(src, t)));
                    s.push_str(&decode_string_literal(tokens.text(src, t)));
                    t += 1;
                }
                if unit_w > 1 {
                    kinds.push(ExprNodeKind::WideStringLit {
                        unit_bytes: unit_w,
                        bytes: encode_wide_string_units(&s, unit_w),
                    });
                } else {
                    kinds.push(ExprNodeKind::StringLit(s));
                }
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 15,
                    tie: idx,
                    index: idx,
                });
                after_value = true;
            }
            TokKind::Ident => {
                kinds.push(ExprNodeKind::Ident(tokens.text(src, t).to_string()));
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 15,
                    tie: idx,
                    index: idx,
                });
                after_value = true;
                t += 1;
            }
            TokKind::PlusPlus | TokKind::MinusMinus if after_value => {
                kinds.push(ExprNodeKind::PostfixIncDec {
                    is_inc: tk == TokKind::PlusPlus,
                });
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 14,
                    tie: u32::MAX - idx,
                    index: idx,
                });
                after_value = true;
                t += 1;
            }
            _ if !after_value => {
                // Prefix unary operators
                let uop = match tk {
                    // Keep `+`: it promotes narrow integers and, even for an
                    // unchanged type, its result (e.g. `+z`) is not an lvalue.
                    TokKind::Plus => UnaryExprOp::Plus,
                    TokKind::Minus => UnaryExprOp::Neg,
                    TokKind::Bang => UnaryExprOp::LogNot,
                    TokKind::Tilde => UnaryExprOp::BitNot,
                    TokKind::Star => UnaryExprOp::Deref,
                    TokKind::Amp => UnaryExprOp::AddrOf,
                    TokKind::PlusPlus => UnaryExprOp::PreInc,
                    TokKind::MinusMinus => UnaryExprOp::PreDec,
                    _ => {
                        return Err(format!(
                            "unexpected prefix token {:?} (`{}`)",
                            tk,
                            tokens.text(src, t)
                        ))
                    }
                };
                kinds.push(ExprNodeKind::Unary(uop));
                // Prefix unary: prec 13, right-associative (`tie = idx`).
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec: 13,
                    tie: idx,
                    index: idx,
                });
                after_value = false;
                t += 1;
            }
            _ => {
                // Binary operators
                let (bop, prec, right_assoc) = match tk {
                    TokKind::Assign => (BinExprOp::Assign, 1, true),
                    TokKind::PlusEq => (BinExprOp::AddAssign, 1, true),
                    TokKind::MinusEq => (BinExprOp::SubAssign, 1, true),
                    TokKind::StarEq => (BinExprOp::MulAssign, 1, true),
                    TokKind::SlashEq => (BinExprOp::DivAssign, 1, true),
                    TokKind::PercentEq => (BinExprOp::RemAssign, 1, true),
                    TokKind::AmpEq => (BinExprOp::BitAndAssign, 1, true),
                    TokKind::PipeEq => (BinExprOp::BitOrAssign, 1, true),
                    TokKind::CaretEq => (BinExprOp::BitXorAssign, 1, true),
                    TokKind::ShlEq => (BinExprOp::ShlAssign, 1, true),
                    TokKind::ShrEq => (BinExprOp::ShrAssign, 1, true),
                    TokKind::PipePipe => (BinExprOp::LogOr, 3, false),
                    TokKind::AmpAmp => (BinExprOp::LogAnd, 4, false),
                    TokKind::Pipe => (BinExprOp::BitOr, 5, false),
                    TokKind::Caret => (BinExprOp::BitXor, 6, false),
                    TokKind::Amp => (BinExprOp::BitAnd, 7, false),
                    TokKind::EqEq => (BinExprOp::Eq, 8, false),
                    TokKind::Ne => (BinExprOp::Ne, 8, false),
                    TokKind::Lt => (BinExprOp::Lt, 9, false),
                    TokKind::Le => (BinExprOp::Le, 9, false),
                    TokKind::Gt => (BinExprOp::Gt, 9, false),
                    TokKind::Ge => (BinExprOp::Ge, 9, false),
                    TokKind::Shl => (BinExprOp::Shl, 10, false),
                    TokKind::Shr => (BinExprOp::Shr, 10, false),
                    TokKind::Plus => (BinExprOp::Add, 11, false),
                    TokKind::Minus => (BinExprOp::Sub, 11, false),
                    TokKind::Star => (BinExprOp::Mul, 12, false),
                    TokKind::Slash => (BinExprOp::Div, 12, false),
                    TokKind::Percent => (BinExprOp::Rem, 12, false),
                    TokKind::Dot => (BinExprOp::Dot, 14, false),
                    TokKind::Arrow => (BinExprOp::Arrow, 14, false),
                    _ => {
                        return Err(format!(
                            "unexpected binary token {:?} (`{}`)",
                            tk,
                            tokens.text(src, t)
                        ))
                    }
                };
                let tie = if right_assoc { idx } else { u32::MAX - idx };
                kinds.push(ExprNodeKind::Binary(bop));
                keys.push(AnsvKey {
                    depth: eff_depth,
                    prec,
                    tie,
                    index: idx,
                });
                after_value = false;
                t += 1;
            }
        }
    }

    if !ternary_depths.is_empty() {
        return Err("unclosed ternary `?` missing `:`".to_string());
    }

    build_cartesian_tree_ansv(kinds, keys, backend)
}

/// Build the Min-Cartesian Tree from `keys` in parallel via a `MinAnsvKey` tournament tree
/// and All-Nearest-Smaller-Values (`L[i], R[i]`) queries (zero stack).
pub fn build_cartesian_tree_ansv<B: ComputeBackend>(
    kinds: Vec<ExprNodeKind>,
    keys: Vec<AnsvKey>,
    backend: &B,
) -> Result<ExprCartesianTree, String> {
    let m = keys.len();
    if m == 0 {
        return Err("expression contained only empty parentheses".to_string());
    }
    if m == 1 {
        return Ok(ExprCartesianTree {
            kinds,
            keys,
            parent: vec![NO_EXPR],
            left: vec![NO_EXPR],
            right: vec![NO_EXPR],
            root: 0,
        });
    }

    // Build complete binary min-tournament tree over `MinAnsvKey` monoid.
    let size = m.next_power_of_two();
    let mut tree = vec![MinAnsvKey::identity(); 2 * size];
    for i in 0..m {
        tree[size + i] = MinAnsvKey(Some(keys[i]));
    }
    let mut lvl = size / 2;
    while lvl >= 1 {
        let cur_lvl = lvl;
        let row: Vec<MinAnsvKey> = backend.parallel_map(cur_lvl, |k| {
            let idx = cur_lvl + k;
            tree[2 * idx].combine(&tree[2 * idx + 1])
        });
        for (k, v) in row.into_iter().enumerate() {
            tree[cur_lvl + k] = v;
        }
        if lvl == 1 {
            break;
        }
        lvl /= 2;
    }

    // Parallel ANSV (`L[i], R[i]`) queries across all `m` expression items!
    // Each thread independently finds its nearest smaller left and right neighbor in `O(log M)`.
    let parents_and_sides: Vec<(u32, bool)> = backend.parallel_map(m, |i| {
        let my_key = keys[i];
        let left_smaller = find_left_smaller(&tree, size, i, my_key);
        let right_smaller = find_right_smaller(&tree, size, i, my_key);

        match (left_smaller, right_smaller) {
            (None, None) => (NO_EXPR, false),
            (Some(l), None) => (l.index, false), // `i` is right child of `l`
            (None, Some(r)) => (r.index, true),  // `i` is left child of `r`
            (Some(l), Some(r)) => {
                // Deeper ancestor in Min-Cartesian Tree has the LARGER key!
                if l > r {
                    (l.index, false) // `i` is right child of `l`
                } else {
                    (r.index, true) // `i` is left child of `r`
                }
            }
        }
    });

    let mut parent = vec![NO_EXPR; m];
    let mut left = vec![NO_EXPR; m];
    let mut right = vec![NO_EXPR; m];
    let mut root = NO_EXPR;

    for i in 0..m {
        let (p, is_left_child) = parents_and_sides[i];
        parent[i] = p;
        if p == NO_EXPR {
            root = i as u32;
        } else if is_left_child {
            left[p as usize] = i as u32;
        } else {
            right[p as usize] = i as u32;
        }
    }

    Ok(ExprCartesianTree {
        kinds,
        keys,
        parent,
        left,
        right,
        root,
    })
}

#[inline]
fn tree_less(node: MinAnsvKey, target: AnsvKey) -> bool {
    matches!(node.0, Some(k) if k < target)
}

/// Find nearest `j < i` with `keys[j] < target` in `O(log M)` using the tournament tree.
fn find_left_smaller(
    tree: &[MinAnsvKey],
    size: usize,
    i: usize,
    target: AnsvKey,
) -> Option<AnsvKey> {
    let mut cur = size + i;
    while cur > 1 {
        if (cur & 1) == 1 {
            // `cur` is a right child; check left sibling `cur - 1`.
            let sib = cur - 1;
            if tree_less(tree[sib], target) {
                // Descend right-first into `sib`.
                let mut d = sib;
                while d < size {
                    let rc = 2 * d + 1;
                    if tree_less(tree[rc], target) {
                        d = rc;
                    } else {
                        d = 2 * d;
                    }
                }
                return tree[d].0;
            }
        }
        cur >>= 1;
    }
    None
}

/// Find nearest `j > i` with `keys[j] < target` in `O(log M)` using the tournament tree.
fn find_right_smaller(
    tree: &[MinAnsvKey],
    size: usize,
    i: usize,
    target: AnsvKey,
) -> Option<AnsvKey> {
    let mut cur = size + i;
    while cur > 1 {
        if (cur & 1) == 0 {
            // `cur` is a left child; check right sibling `cur + 1`.
            let sib = cur + 1;
            if tree_less(tree[sib], target) {
                // Descend left-first into `sib`.
                let mut d = sib;
                while d < size {
                    let lc = 2 * d;
                    if tree_less(tree[lc], target) {
                        d = lc;
                    } else {
                        d = 2 * d + 1;
                    }
                }
                return tree[d].0;
            }
        }
        cur >>= 1;
    }
    None
}

fn try_parse_template_args(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    lt_idx: usize,
    tok_end: usize,
    known_types: &[String],
) -> Option<(Vec<ParsedTypeSpec>, usize)> {
    let d = dyck.depth[lt_idx];
    let mut args = Vec::new();
    let mut seg_start = lt_idx + 1;
    let mut i = seg_start;
    while i < tok_end {
        if dyck.depth[i] == d {
            if tokens.kinds[i] == TokKind::Comma {
                let ty = try_parse_type_slice(src, tokens, seg_start, i, known_types)?;
                args.push(ty);
                seg_start = i + 1;
            } else if tokens.kinds[i] == TokKind::Gt {
                let ty = try_parse_type_slice(src, tokens, seg_start, i, known_types)?;
                args.push(ty);
                if i + 1 < tok_end && tokens.kinds[i + 1] == TokKind::LParen {
                    return Some((args, i + 1));
                } else {
                    return None;
                }
            }
        }
        i += 1;
    }
    None
}

/// The pp-number grammar is deliberately broader than the literal grammar:
/// each separator must actually lie between digits of the *same* sequence.
/// Keep prefixes and suffixes in `raw` while checking so errors retain the
/// original spelling, and borrow the usual separator-free case.
fn strip_digit_separators(raw: &str, mut radix: u32) -> Result<Cow<'_, str>, String> {
    if !raw.contains('\'') {
        return Ok(Cow::Borrowed(raw));
    }
    let bytes = raw.as_bytes();
    let prefix = if matches!(radix, 2 | 16) { 2 } else { 0 };
    let mut in_suffix = false;
    for (i, &b) in bytes.iter().enumerate().skip(prefix) {
        if b == b'\'' {
            if in_suffix {
                return Err(format!("invalid digit separator in suffix of `{raw}`"));
            }
            if i == 0
                || i + 1 == bytes.len()
                || !char::from(bytes[i - 1]).is_digit(radix)
                || !char::from(bytes[i + 1]).is_digit(radix)
            {
                return Err(format!(
                    "invalid digit separator in `{raw}`: expected a digit of base {radix} on each side"
                ));
            }
        } else if radix == 16 && matches!(b, b'p' | b'P') {
            // A hexadecimal float's binary exponent is written in decimal.
            radix = 10;
        } else if (b.is_ascii_alphabetic() || b == b'_')
            && !char::from(b).is_digit(radix)
            && !matches!(b, b'e' | b'E')
        {
            // Width suffixes (e.g. `f16`) contain digits but no digit sequence.
            in_suffix = true;
        }
    }
    Ok(Cow::Owned(raw.replace('\'', "")))
}

/// Validate and remove C++14 / C23 digit separators from a decimal or
/// hexadecimal floating literal. The suffix, if supplied, is preserved.
pub fn strip_float_digit_separators(raw: &str) -> Result<Cow<'_, str>, String> {
    let hex = raw.starts_with("0x") || raw.starts_with("0X");
    strip_digit_separators(raw, if hex { 16 } else { 10 })
}

/// GNU imaginary suffixes can precede or follow the precision marker. The
/// lexer deliberately keeps integer-spelled `4i` and `0xfi` as `IntLit`s.
fn imaginary_literal(text: &str, kind: TokKind) -> Result<Option<ImaginaryLit>, String> {
    let imag = ['i', 'I', 'j', 'J'];
    let width = ['f', 'F', 'l', 'L'];
    let is_hex = text.starts_with("0x") || text.starts_with("0X");
    let (body, suffix) = if let Some(s) = text.strip_suffix(imag) {
        let core = if is_hex && kind == TokKind::IntLit {
            s.strip_suffix(['l', 'L']).unwrap_or(s)
        } else {
            s.strip_suffix(width).unwrap_or(s)
        };
        (core, &s[core.len()..])
    } else if let Some(s) = text.strip_suffix(width)
        && let Some(core) = s.strip_suffix(imag)
    {
        (core, &text[s.len()..])
    } else {
        return Ok(None);
    };
    let raw = strip_float_digit_separators(body)?;
    let integer = if kind == TokKind::IntLit {
        Some(parse_int_literal(body)?.bits)
    } else {
        None
    };
    if matches!(suffix, "L" | "l") {
        let value = integer.map(|n| n.to_string());
        let raw = value.as_deref().unwrap_or(&raw);
        return Ok(Some(ImaginaryLit::Long(LongDoubleLitVal {
            binary128: f128_bits_from_literal(raw)?,
            x87: x87_const_from_literal(raw)?,
        })));
    }
    let invalid = || format!("invalid imaginary literal `{text}`");
    let val = if let Some(n) = integer {
        n as f64
    } else if is_hex {
        parse_hex_float(&raw)?
    } else {
        raw.parse().map_err(|_| invalid())?
    };
    Ok(Some(if matches!(suffix, "f" | "F") {
        ImaginaryLit::Float(if is_hex || integer.is_some() {
            val as f32
        } else {
            raw.parse().map_err(|_| invalid())?
        })
    } else {
        ImaginaryLit::Double(val)
    }))
}

pub fn parse_int_literal(raw: &str) -> Result<IntLitVal, String> {
    let (radix, prefix, base) = match raw.as_bytes() {
        [b'0', b'x' | b'X', ..] => (16, 2, "hex"),
        [b'0', b'b' | b'B', ..] => (2, 2, "binary"),
        [b'0', _, ..] => (8, 0, "octal"),
        _ => (10, 0, "decimal"),
    };
    // The leading `0` of an octal literal is a digit too (`0'755`).
    let clean = strip_digit_separators(raw, radix)?;
    let digits = clean.trim_end_matches(['u', 'U', 'l', 'L']);
    let suffix = &clean[digits.len()..];
    // A single unsigned marker may appear before or after the width suffix.
    let width = suffix
        .strip_prefix(['u', 'U'])
        .or_else(|| suffix.strip_suffix(['u', 'U']))
        .unwrap_or(suffix);
    let mut is_unsigned = width.len() != suffix.len();
    let mut is_long = match width {
        "" => false,
        "l" | "L" | "ll" | "LL" => true,
        _ => return Err(format!("invalid integer suffix in `{raw}`")),
    };
    let bits = u64::from_str_radix(&digits[prefix..], radix)
        .map_err(|e| format!("invalid {base} literal `{raw}`: {e}"))?;
    let base_is_non_decimal = radix != 10;

    // C99 §6.4.4.1 (LP64): the type of an integer constant is the FIRST of the following that can
    // represent its value:
    //   decimal, no suffix : int, long                       (never unsigned!)
    //   hex/octal/binary   : int, unsigned int, long, unsigned long
    //   `u` suffix         : unsigned int, unsigned long
    //   `l`/`ll` suffix    : long (decimal) | long, unsigned long (hex/octal)
    //   `ul`/`ull`         : unsigned long
    let fits_i32 = bits <= i32::MAX as u64;
    let fits_u32 = bits <= u32::MAX as u64;
    let fits_i64 = bits <= i64::MAX as u64;
    if is_long {
        if !is_unsigned && !fits_i64 {
            // Hex/octal: `unsigned long`. Decimal: no signed type fits (GCC also falls back to unsigned).
            is_unsigned = true;
        }
    } else if is_unsigned {
        if !fits_u32 {
            is_long = true;
        }
    } else if fits_i32 {
        // plain `int`
    } else if base_is_non_decimal && fits_u32 {
        is_unsigned = true;
    } else if fits_i64 {
        is_long = true;
    } else {
        is_long = true;
        is_unsigned = true;
    }

    Ok(IntLitVal {
        bits,
        is_unsigned,
        is_long,
        is_char: false,
    })
}

/// Decode one C99 §6.4.4.4 escape sequence whose backslash sits at `bytes[i]`, returning
/// `(byte_value, index_after_escape)`. Handles simple escapes (`\n`, `\t`, `\a`, ...), octal escapes of
/// 1-3 digits (`\0`, `\33`, `\101`), and hex escapes of any length (`\x41`, `\xff`).
fn decode_c_escape(bytes: &[u8], i: usize) -> (u8, usize) {
    debug_assert_eq!(bytes[i], b'\\');
    let Some(&c) = bytes.get(i + 1) else {
        return (b'\\', i + 1);
    };
    match c {
        b'n' => (b'\n', i + 2),
        b't' => (b'\t', i + 2),
        b'r' => (b'\r', i + 2),
        b'a' => (0x07, i + 2),
        b'b' => (0x08, i + 2),
        b'f' => (0x0C, i + 2),
        b'v' => (0x0B, i + 2),
        b'e' => (0x1B, i + 2),
        b'0'..=b'7' => {
            let mut v = 0u32;
            let mut j = i + 1;
            while j < bytes.len() && j < i + 4 && (b'0'..=b'7').contains(&bytes[j]) {
                v = v * 8 + (bytes[j] - b'0') as u32;
                j += 1;
            }
            (v as u8, j)
        }
        b'x' | b'X' => {
            let mut v = 0u32;
            let mut j = i + 2;
            while j < bytes.len() && bytes[j].is_ascii_hexdigit() {
                v = (v << 4) | (bytes[j] as char).to_digit(16).unwrap_or(0);
                j += 1;
            }
            (v as u8, j)
        }
        other => (other, i + 2),
    }
}

/// Value of a character constant as a *signed* `char` byte widened to `int` (`'\xff' == -1`)
/// for narrow/UTF-8 character literals, or codepoint value for `L'...'` / `u'...'` / `U'...'`.
fn parse_char_literal(raw: &str) -> Result<i64, String> {
    let is_wide = raw.starts_with("L'") || raw.starts_with("u'") || raw.starts_with("U'");
    let stripped = raw
        .strip_prefix("u8")
        .or_else(|| raw.strip_prefix(['L', 'u', 'U']))
        .unwrap_or(raw);
    let inner = stripped
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
        .ok_or_else(|| format!("unterminated character literal `{raw}`"))?;
    // An escaped final quote does not close the token. The lexer also
    // returns the span up to EOF for an unterminated character literal.
    if inner.bytes().rev().take_while(|&b| b == b'\\').count() % 2 != 0 {
        return Err(format!("unterminated character literal `{raw}`"));
    }
    if inner.is_empty() {
        return Err("empty character literal".to_string());
    }
    let bytes = inner.as_bytes();
    let value = if bytes[0] == b'\\' {
        let b = decode_c_escape(bytes, 0).0;
        if is_wide {
            i64::from(b)
        } else {
            b as i8 as i64
        }
    } else if is_wide {
        inner.chars().next().map_or(0, |c| i64::from(c as u32))
    } else {
        bytes[0] as i8 as i64
    };
    Ok(value)
}

/// Inspect a raw string literal token (which may span Phase-6 concatenated segments) and return
/// its character unit byte width on LP64 Linux (`1` for `"..."`/`u8"..."`, `2` for `u"..."`,
/// `4` for `L"..."`/`U"..."`).
pub(crate) fn string_literal_unit_width(raw: &str) -> u8 {
    let bytes = raw.as_bytes();
    let mut width = 1u8;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if matches!(bytes[i], b'L' | b'U')
            && (bytes.get(i + 1) == Some(&b'"')
                || (bytes.get(i + 1) == Some(&b'R') && bytes.get(i + 2) == Some(&b'"')))
        {
            width = width.max(4);
        } else if bytes[i] == b'u'
            && (bytes.get(i + 1) == Some(&b'"')
                || (bytes.get(i + 1) == Some(&b'R') && bytes.get(i + 2) == Some(&b'"')))
        {
            width = width.max(2);
        }
        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
        }
        i += 1;
    }
    width
}

/// Encode the decoded execution-charset string `decoded` into little-endian 2-byte UTF-16 (`unit_bytes == 2`)
/// or 4-byte UTF-32 (`unit_bytes == 4`) code units (without trailing NUL).
pub(crate) fn encode_wide_string_units(decoded: &str, unit_bytes: u8) -> Vec<u8> {
    let raw_bytes = string_literal_bytes(decoded);
    let mut out = Vec::with_capacity(raw_bytes.len() * (unit_bytes as usize));
    if let Ok(utf8_str) = std::str::from_utf8(&raw_bytes) {
        if unit_bytes == 2 {
            for u in utf8_str.encode_utf16() {
                out.extend_from_slice(&u.to_le_bytes());
            }
        } else {
            for ch in utf8_str.chars() {
                out.extend_from_slice(&(ch as u32).to_le_bytes());
            }
        }
    } else if unit_bytes == 2 {
        for b in raw_bytes {
            out.extend_from_slice(&u16::from(b).to_le_bytes());
        }
    } else {
        for b in raw_bytes {
            out.extend_from_slice(&u32::from(b).to_le_bytes());
        }
    }
    out
}

/// Decode a string literal token into its execution-charset bytes. The result is carried through the
/// IR as a Latin-1 `String` (one `char` in `U+0000..=U+00FF` per output byte) so arbitrary bytes such
/// as `"\xff"` or raw UTF-8 source bytes survive; use [`string_literal_bytes`] to get the bytes back.
pub(crate) fn decode_string_literal(raw: &str) -> String {
    let raw_no_enc = raw
        .strip_prefix("u8")
        .or_else(|| raw.strip_prefix(['L', 'u', 'U']))
        .unwrap_or(raw);
    if let Some(rest) = raw_no_enc.strip_prefix("R\"(") {
        if let Some(body) = rest.strip_suffix(")\"") {
            return body.bytes().map(|b| b as char).collect();
        }
    }
    // The token may span several adjacent literals (`"ab" /* c */ "cd"`), which the lexer merged per
    // C99 translation phase 6: decode each quoted segment and skip whatever separates them. Escapes
    // are decoded per segment, so `"\x1" "2"` is the two bytes `0x01 '2'`, not `\x12`.
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'"' {
            if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                // Skip a block comment between segments (it may itself contain `"`).
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
            } else if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            } else {
                i += 1;
            }
            continue;
        }
        i += 1; // opening quote
        while i < bytes.len() && bytes[i] != b'"' {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                if bytes[i + 1] == b'\n' {
                    i += 2; // backslash-newline line splice inside a literal
                    continue;
                }
                let (b, next) = decode_c_escape(bytes, i);
                out.push(b as char);
                i = next;
            } else {
                out.push(bytes[i] as char);
                i += 1;
            }
        }
        i += 1; // closing quote
    }
    out
}

/// Parse a C99 §6.4.4.2 hexadecimal floating constant body (`0x1.8p3`, `0X.8P-2`, no suffix) exactly.
pub fn parse_hex_float(raw: &str) -> Result<f64, String> {
    let raw = strip_float_digit_separators(raw)?;
    let body = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .ok_or_else(|| format!("invalid hex float literal `{raw}`"))?;
    let p_pos = body
        .find(['p', 'P'])
        .ok_or_else(|| format!("hex float literal `{raw}` requires a `p` exponent"))?;
    let (mant_s, exp_s) = (&body[..p_pos], &body[p_pos + 1..]);
    let exp: i64 = exp_s
        .parse()
        .map_err(|e| format!("invalid hex float exponent in `{raw}`: {e}"))?;
    let mut mant: u64 = 0;
    let mut sticky = false;
    let mut bin_exp: i64 = 0;
    let mut seen_dot = false;
    let mut any_digit = false;
    for ch in mant_s.chars() {
        if ch == '.' {
            if seen_dot {
                return Err(format!("invalid hex float literal `{raw}`"));
            }
            seen_dot = true;
            continue;
        }
        let d = ch
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex float literal `{raw}`"))? as u64;
        any_digit = true;
        if mant >> 60 == 0 {
            mant = (mant << 4) | d;
            if seen_dot {
                bin_exp -= 4;
            }
        } else {
            // More precision than fits: fold the dropped digits into a sticky bit for correct rounding.
            sticky |= d != 0;
            if !seen_dot {
                bin_exp += 4;
            }
        }
    }
    if !any_digit {
        return Err(format!("invalid hex float literal `{raw}`"));
    }
    if mant == 0 {
        return Ok(0.0);
    }
    if sticky {
        mant |= 1;
    }
    // Normalize to exactly 64 significant bits, then round ONCE (ties-to-even) at the precision the
    // result really has (53 bits for normals, fewer for subnormals) to avoid double rounding.
    let lz = mant.leading_zeros();
    let m64 = mant << lz;
    // value = m64 * 2^e2, with the MSB of m64 worth 2^(e2 + 63)
    let e2 = bin_exp.saturating_add(exp).saturating_sub(lz as i64);
    let msb_exp = e2.saturating_add(63);
    if msb_exp > 1023 {
        return Ok(f64::INFINITY);
    }
    if msb_exp < -1075 {
        return Ok(0.0);
    }
    // Number of mantissa bits representable at this magnitude.
    let keep: u32 = if msb_exp >= -1022 {
        53
    } else {
        (53 - (-1022 - msb_exp)).max(0) as u32
    };
    let drop = 64 - keep; // 11..=64
    let (mut kept, rem, half) = if drop == 64 {
        (0u64, m64, 1u64 << 63)
    } else {
        (m64 >> drop, m64 & ((1u64 << drop) - 1), 1u64 << (drop - 1))
    };
    if rem > half || (rem == half && kept & 1 == 1) {
        kept += 1;
    }
    // `kept` (< 2^54) is exact in f64; the scale below is a power of two applied in two exact steps.
    let scale = e2 + drop as i64;
    let h1 = scale / 2;
    let h2 = scale - h1;
    Ok(kept as f64 * 2f64.powi(h1 as i32) * 2f64.powi(h2 as i32))
}

// ---------------------------------------------------------------------------------------------
// IEEE 754 binary128 (`long double` on AArch64 AAPCS64) constant construction.
// ---------------------------------------------------------------------------------------------

/// Minimal little-endian arbitrary-precision natural number for exact literal conversion.
struct BigNat(Vec<u32>);

impl BigNat {
    fn is_zero(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    fn bit_len(&self) -> u64 {
        for (i, &w) in self.0.iter().enumerate().rev() {
            if w != 0 {
                return i as u64 * 32 + u64::from(32 - w.leading_zeros());
            }
        }
        0
    }

    fn mul_add_small(&mut self, m: u32, add: u32) {
        let mut carry = u64::from(add);
        for w in self.0.iter_mut() {
            let v = u64::from(*w) * u64::from(m) + carry;
            *w = v as u32;
            carry = v >> 32;
        }
        if carry != 0 {
            self.0.push(carry as u32);
        }
    }

    /// `self /= d`, returning the remainder.
    fn div_small(&mut self, d: u32) -> u32 {
        let mut rem = 0u64;
        for w in self.0.iter_mut().rev() {
            let cur = (rem << 32) | u64::from(*w);
            *w = (cur / u64::from(d)) as u32;
            rem = cur % u64::from(d);
        }
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
        rem as u32
    }

    fn shl(&mut self, bits: u64) {
        let words = (bits / 32) as usize;
        let rem = (bits % 32) as u32;
        if rem != 0 {
            let mut carry = 0u32;
            for w in self.0.iter_mut() {
                let v = (u64::from(*w) << rem) | u64::from(carry);
                *w = v as u32;
                carry = (v >> 32) as u32;
            }
            if carry != 0 {
                self.0.push(carry);
            }
        }
        if words != 0 {
            let mut v = vec![0u32; words];
            v.extend_from_slice(&self.0);
            self.0 = v;
        }
    }

    fn bit(&self, i: u64) -> bool {
        let w = (i / 32) as usize;
        w < self.0.len() && (self.0[w] >> (i % 32)) & 1 != 0
    }

    /// `true` if any of the low `n` bits is set.
    fn any_low_bits(&self, n: u64) -> bool {
        let full = (n / 32) as usize;
        for (i, &w) in self.0.iter().enumerate() {
            if i < full {
                if w != 0 {
                    return true;
                }
            } else if i == full {
                let r = (n % 32) as u32;
                return r != 0 && (w & ((1u32 << r) - 1)) != 0;
            } else {
                break;
            }
        }
        false
    }

    /// Bits `[lo, lo + 128)` as a `u128` (bits beyond the number are zero).
    fn bits_from(&self, lo: u64) -> u128 {
        let mut out = 0u128;
        for k in 0..128u64 {
            if self.bit(lo + k) {
                out |= 1u128 << k;
            }
        }
        out
    }
}

const F128_EXP_INF: u128 = 0x7FFF;
const F128_FRAC_BITS: u32 = 112;

/// Round the exact value `q * 2^exp2` (plus a strictly smaller positive residue when `sticky`)
/// to the nearest value (ties-to-even) of the IEEE 754 binary format with `frac_bits` fraction
/// bits and `exp_bits` exponent bits, returning its bit pattern (sign bit clear).
fn ieee_bits_round(q: &BigNat, exp2: i64, sticky_in: bool, frac_bits: u32, exp_bits: u32) -> u128 {
    let nb = q.bit_len() as i64;
    if nb == 0 {
        return 0;
    }
    let emax = (1i64 << (exp_bits - 1)) - 1;
    let emin = 1 - emax;
    let prec = i64::from(frac_bits) + 1;
    let inf = ((1u128 << exp_bits) - 1) << frac_bits;
    let msb_exp = nb - 1 + exp2;
    if msb_exp > emax {
        return inf;
    }
    // Number of low bits of `q` dropped so the kept part is an integer multiple of the target ulp:
    // `prec` significant bits for normals, the fixed ulp `2^(emin - frac_bits)` for subnormals.
    let drop = if msb_exp >= emin {
        nb - prec
    } else {
        (emin - i64::from(frac_bits)) - exp2
    };
    let (mut mant, round, sticky) = if drop <= 0 {
        (q.bits_from(0) << ((-drop) as u32), false, sticky_in)
    } else if drop > nb + 1 {
        (0u128, false, true)
    } else {
        let d = drop as u64;
        (
            q.bits_from(d),
            q.bit(d - 1),
            sticky_in || q.any_low_bits(d - 1),
        )
    };
    if round && (sticky || (mant & 1) != 0) {
        mant += 1;
    }
    if msb_exp >= emin {
        let mut e = msb_exp;
        if mant >> prec != 0 {
            mant >>= 1;
            e += 1;
        }
        if e > emax {
            return inf;
        }
        (((e + emax) as u128) << frac_bits) | (mant & ((1u128 << frac_bits) - 1))
    } else {
        // Subnormal (a carry into the implicit bit yields the smallest normal, already encoded).
        mant
    }
}

fn f128_bits_round(q: &BigNat, exp2: i64, sticky_in: bool) -> u128 {
    ieee_bits_round(q, exp2, sticky_in, F128_FRAC_BITS, 15)
}

/// The exact value of a floating literal before rounding to a target format.
enum ExactLiteral {
    Zero,
    /// Beyond every supported format's range.
    Overflow,
    /// `q * 2^exp2`, plus a strictly smaller positive residue when `sticky`. Whenever `sticky`
    /// is set `q` carries well over 113 significant bits, so every format rounds correctly.
    Scaled { q: BigNat, exp2: i64, sticky: bool },
}

/// Parse a C floating literal body (suffix already removed): decimal (`12.5e-3`) or hexadecimal
/// (`0x1.8p+3`).
fn parse_exact_float_literal(raw: &str) -> Result<ExactLiteral, String> {
    let clean = strip_float_digit_separators(raw)?;
    let raw = clean.as_ref();
    let bad = || format!("invalid `long double` literal `{raw}`");
    let (is_hex, body) = match raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        Some(b) => (true, b),
        None => (false, raw),
    };
    let exp_chars: [char; 2] = if is_hex { ['p', 'P'] } else { ['e', 'E'] };
    let (digits, exp_str) = match body.find(exp_chars) {
        Some(pos) => (&body[..pos], Some(&body[pos + 1..])),
        None => (body, None),
    };
    if is_hex && exp_str.is_none() {
        return Err(bad());
    }
    let exp: i64 = match exp_str {
        Some(e) => {
            let v: i64 = e.parse().map_err(|_| bad())?;
            v.clamp(-100_000, 100_000)
        }
        None => 0,
    };
    let (int_part, frac_part) = match digits.find('.') {
        Some(pos) => (&digits[..pos], &digits[pos + 1..]),
        None => (digits, ""),
    };
    if int_part.is_empty() && frac_part.is_empty() {
        return Err(bad());
    }
    let radix = if is_hex { 16 } else { 10 };
    let mut mant = BigNat(Vec::new());
    for c in int_part.chars().chain(frac_part.chars()) {
        let d = c.to_digit(radix).ok_or_else(bad)?;
        mant.mul_add_small(radix, d);
    }
    if mant.is_zero() {
        return Ok(ExactLiteral::Zero);
    }
    let frac_len = frac_part.len() as i64;
    if is_hex {
        return Ok(ExactLiteral::Scaled {
            q: mant,
            exp2: exp - 4 * frac_len,
            sticky: false,
        });
    }
    let exp10 = exp - frac_len;
    if exp10 >= 0 {
        // Anything at or above `10^5000` overflows binary128 and x87 (max ~1.19e4932).
        if exp10 > 5000 {
            return Ok(ExactLiteral::Overflow);
        }
        for _ in 0..exp10 {
            mant.mul_add_small(10, 0);
        }
        return Ok(ExactLiteral::Scaled {
            q: mant,
            exp2: 0,
            sticky: false,
        });
    }
    let neg = -exp10;
    let dec_digits = (int_part.len() + frac_part.len()) as i64;
    // Below `10^-5000` everything rounds to zero (smallest subnormals ~6.5e-4966 / ~3.6e-4951).
    if dec_digits - neg < -5000 {
        return Ok(ExactLiteral::Zero);
    }
    // Scale by `2^k` so the quotient by `10^neg` keeps well over 113 significant bits; floor
    // division by ten `neg` times is exact for the quotient, and any non-zero remainder is sticky.
    let need = 116 + (neg * 3322) / 1000 + 2;
    let k = (need - mant.bit_len() as i64).max(0);
    mant.shl(k as u64);
    let mut sticky = false;
    let mut left = neg;
    while left > 0 {
        let step = left.min(9);
        sticky |= mant.div_small(10u32.pow(step as u32)) != 0;
        left -= step;
    }
    Ok(ExactLiteral::Scaled {
        q: mant,
        exp2: -k,
        sticky,
    })
}

/// Exact binary128 bit pattern of a C floating literal body (`l`/`L` suffix already removed):
/// decimal (`12.5e-3`) or hexadecimal (`0x1.8p+3`), correctly rounded to nearest-even.
pub fn f128_bits_from_literal(raw: &str) -> Result<u128, String> {
    Ok(match parse_exact_float_literal(raw)? {
        ExactLiteral::Zero => 0,
        ExactLiteral::Overflow => F128_EXP_INF << F128_FRAC_BITS,
        ExactLiteral::Scaled { q, exp2, sticky } => f128_bits_round(&q, exp2, sticky),
    })
}

/// Round directly to the x87 significand (64 bits, including the explicit
/// integer bit). In particular, avoid double rounding subnormal components.
pub fn x87_const_from_literal(raw: &str) -> Result<X87Const, String> {
    let bits = match parse_exact_float_literal(raw)? {
        ExactLiteral::Zero => 0,
        ExactLiteral::Overflow => F128_EXP_INF << 63,
        ExactLiteral::Scaled { q, exp2, sticky } => ieee_bits_round(&q, exp2, sticky, 63, 15),
    };
    let exp = (bits >> 63) as i32;
    let is_inf = exp == 0x7fff;
    Ok(X87Const {
        mant: if is_inf {
            0
        } else {
            (bits as u64) | (u64::from(exp != 0) << 63)
        },
        exp2: exp.max(1) - 16383 - 63,
        is_inf,
    })
}

/// Exact binary128 bit pattern of a `double` (every `double` is representable).
pub fn f128_bits_from_f64(v: f64) -> u128 {
    let bits = v.to_bits();
    let sign = u128::from(bits >> 63) << 127;
    let exp = ((bits >> 52) & 0x7FF) as i64;
    let frac = bits & ((1u64 << 52) - 1);
    if exp == 0x7FF {
        let payload = if frac == 0 { 0 } else { 1u128 << (F128_FRAC_BITS - 1) };
        return sign | (F128_EXP_INF << F128_FRAC_BITS) | payload;
    }
    if exp == 0 {
        if frac == 0 {
            return sign;
        }
        return sign | f128_bits_round(&BigNat(vec![frac as u32, (frac >> 32) as u32]), -1074, false);
    }
    sign | (((exp - 1023 + 16383) as u128) << F128_FRAC_BITS) | (u128::from(frac) << 60)
}

/// Exact binary128 bit pattern of a 64-bit integer (`is_unsigned` selects the interpretation).
pub fn f128_bits_from_int(bits: i64, is_unsigned: bool) -> u128 {
    let (neg, mag) = if !is_unsigned && bits < 0 {
        (true, (bits as i128).unsigned_abs() as u64)
    } else {
        (false, bits as u64)
    };
    let v = f128_bits_round(&BigNat(vec![mag as u32, (mag >> 32) as u32]), 0, false);
    if neg { v | (1u128 << 127) } else { v }
}

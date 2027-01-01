//! Clean-Room Itanium C++ ABI (`_Z...`) Name Mangler.
//!
//! Implements exact Itanium C++ ABI (`cxx-abi` §5.1) symbol mangling with zero external
//! dependencies, verified differentially against GNU `c++filt` and `g++` cross-TU linking:
//! - `extern "C"` and `main` unmangled linkage
//! - Top-level functions `_Z<len><name><arg_types...>`
//! - Nested namespaces & class methods `_ZN<qual1><qual2>...E<arg_types...>`
//! - `const` / `volatile` methods `_ZNK...E`, `_ZNV...E`, `_ZNVK...E`
//! - Constructors (`C1` complete, `C2` base, `C3` allocating) & destructors (`D0`, `D1`, `D2`)
//! - Overloaded operators (`pl` `+`, `mi` `-`, `ml` `*`, `cl` `()`, `ix` `[]`, `eq` `==`, etc.)
//! - All builtin types (`v`, `b`, `c`, `a`, `h`, `s`, `t`, `i`, `j`, `l`, `m`, `x`, `y`, `f`, `d`, `Da`, `Dn`, ...)
//! - CV-qualifiers, pointers, lvalue/rvalue references, and parameter packs (`K`, `V`, `P`, `R`, `O`, `Dp`)
//! - Class & function template arguments `I<targ1>...E`, integral NTTPs (`Li42E`, `Lm16E`, `Lin1E`),
//!   variadic argument packs `J<targ1>...E`, function template parameter references (`T_`, `T0_`, ...),
//!   and the exact base-36 `S_` / `S0_` prefix & type substitution table!

use std::fmt::Write;

/// Language linkage governing whether a declaration is mangled under Itanium C++ ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AbiLinkage {
    /// `extern "C"` linkage: symbol name is emitted verbatim without `_Z` mangling.
    ExternC,
    /// Standard C++ linkage: symbol name is mangled according to the Itanium C++ ABI.
    CxxItanium,
}

/// Builtin C++ scalar and placeholder types (`<builtin-type>` in Itanium ABI §5.1.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinType {
    Void,       // v
    WChar,      // w
    Bool,       // b
    Char,       // c
    SChar,      // a (signed char)
    UChar,      // h (unsigned char)
    Short,      // s
    UShort,     // t (unsigned short)
    Int,        // i
    UInt,       // j (unsigned int)
    Long,       // l
    ULong,      // m (unsigned long)
    LongLong,   // x
    ULongLong,  // y (unsigned long long)
    Int128,     // n (__int128)
    UInt128,    // o (unsigned __int128)
    Float,      // f
    Double,     // d
    LongDouble, // e
    Char16,     // Ds (char16_t)
    Char32,     // Di (char32_t)
    Auto,       // Da (auto deduced return/placeholder)
    Nullptr,    // Dn (std::nullptr_t)
}

impl BuiltinType {
    #[inline]
    pub fn mangle_code(self) -> &'static str {
        match self {
            Self::Void => "v",
            Self::WChar => "w",
            Self::Bool => "b",
            Self::Char => "c",
            Self::SChar => "a",
            Self::UChar => "h",
            Self::Short => "s",
            Self::UShort => "t",
            Self::Int => "i",
            Self::UInt => "j",
            Self::Long => "l",
            Self::ULong => "m",
            Self::LongLong => "x",
            Self::ULongLong => "y",
            Self::Int128 => "n",
            Self::UInt128 => "o",
            Self::Float => "f",
            Self::Double => "d",
            Self::LongDouble => "e",
            Self::Char16 => "Ds",
            Self::Char32 => "Di",
            Self::Auto => "Da",
            Self::Nullptr => "Dn",
        }
    }

    #[inline]
    pub fn is_unsigned_integral(self) -> bool {
        matches!(
            self,
            Self::Bool
                | Self::UChar
                | Self::UShort
                | Self::UInt
                | Self::ULong
                | Self::ULongLong
                | Self::UInt128
        )
    }
}

/// Overloaded C++ operator codes (`<operator-name>` in Itanium ABI §5.1.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OperatorKind {
    Add,          // pl (+)
    Sub,          // mi (-)
    Mul,          // ml (*)
    Div,          // dv (/)
    Rem,          // rm (%)
    UnaryPlus,    // ps (unary +)
    UnaryNeg,     // ng (unary -)
    BitAnd,       // an (&)
    BitOr,        // or (|)
    BitXor,       // eo (^)
    BitNot,       // co (~)
    AddrOf,       // ad (unary &)
    Deref,        // de (unary *)
    Shl,          // ls (<<)
    Shr,          // rs (>>)
    Assign,       // aS (=)
    AddAssign,    // pL (+=)
    SubAssign,    // mI (-=)
    MulAssign,    // mL (*=)
    DivAssign,    // dV (/=)
    RemAssign,    // rM (%=)
    BitAndAssign, // aN (&=)
    BitOrAssign,  // oR (|=)
    BitXorAssign, // eO (^=)
    ShlAssign,    // lS (<<=)
    ShrAssign,    // rS (>>=)
    Eq,           // eq (==)
    Ne,           // ne (!=)
    Lt,           // lt (<)
    Gt,           // gt (>)
    Le,           // le (<=)
    Ge,           // ge (>=)
    Spaceship,    // ss (<=>)
    LogNot,       // nt (!)
    LogAnd,       // aa (&&)
    LogOr,        // oo (||)
    Inc,          // pp (++)
    Dec,          // mm (--)
    Call,         // cl (operator())
    Index,        // ix (operator[])
    Arrow,        // pt (operator->)
    ArrowStar,    // pm (operator->*)
    Comma,        // cm (operator,)
    New,          // nw (operator new)
    NewArray,     // na (operator new[])
    Delete,       // dl (operator delete)
    DeleteArray,  // da (operator delete[])
}

/// Method / function-type reference qualifier (`&` / `&&` in Itanium ABI `<ref-qualifier>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FnRefQual {
    None,
    LValue, // R (&)
    RValue, // O (&&)
}

impl OperatorKind {
    #[inline]
    pub fn mangle_code(self) -> &'static str {
        match self {
            Self::Add => "pl",
            Self::Sub => "mi",
            Self::Mul => "ml",
            Self::Div => "dv",
            Self::Rem => "rm",
            Self::UnaryPlus => "ps",
            Self::UnaryNeg => "ng",
            Self::BitAnd => "an",
            Self::BitOr => "or",
            Self::BitXor => "eo",
            Self::BitNot => "co",
            Self::AddrOf => "ad",
            Self::Deref => "de",
            Self::Shl => "ls",
            Self::Shr => "rs",
            Self::Assign => "aS",
            Self::AddAssign => "pL",
            Self::SubAssign => "mI",
            Self::MulAssign => "mL",
            Self::DivAssign => "dV",
            Self::RemAssign => "rM",
            Self::BitAndAssign => "aN",
            Self::BitOrAssign => "oR",
            Self::BitXorAssign => "eO",
            Self::ShlAssign => "lS",
            Self::ShrAssign => "rS",
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Gt => "gt",
            Self::Le => "le",
            Self::Ge => "ge",
            Self::Spaceship => "ss",
            Self::LogNot => "nt",
            Self::LogAnd => "aa",
            Self::LogOr => "oo",
            Self::Inc => "pp",
            Self::Dec => "mm",
            Self::Call => "cl",
            Self::Index => "ix",
            Self::Arrow => "pt",
            Self::ArrowStar => "pm",
            Self::Comma => "cm",
            Self::New => "nw",
            Self::NewArray => "na",
            Self::Delete => "dl",
            Self::DeleteArray => "da",
        }
    }

    /// Resolve an operator symbol string given the total operand arity (`1` = unary, `2` = binary,
    /// `None` = default binary interpretation for `+`, `-`, `*`, `&`).
    pub fn from_symbol(sym: &str, total_operands: Option<usize>) -> Option<Self> {
        let is_unary = total_operands == Some(1);
        match sym {
            "+" => Some(if is_unary { Self::UnaryPlus } else { Self::Add }),
            "-" => Some(if is_unary { Self::UnaryNeg } else { Self::Sub }),
            "*" => Some(if is_unary { Self::Deref } else { Self::Mul }),
            "&" => Some(if is_unary { Self::AddrOf } else { Self::BitAnd }),
            "/" => Some(Self::Div),
            "%" => Some(Self::Rem),
            "|" => Some(Self::BitOr),
            "^" => Some(Self::BitXor),
            "~" => Some(Self::BitNot),
            "<<" => Some(Self::Shl),
            ">>" => Some(Self::Shr),
            "=" => Some(Self::Assign),
            "+=" => Some(Self::AddAssign),
            "-=" => Some(Self::SubAssign),
            "*=" => Some(Self::MulAssign),
            "/=" => Some(Self::DivAssign),
            "%=" => Some(Self::RemAssign),
            "&=" => Some(Self::BitAndAssign),
            "|=" => Some(Self::BitOrAssign),
            "^=" => Some(Self::BitXorAssign),
            "<<=" => Some(Self::ShlAssign),
            ">>=" => Some(Self::ShrAssign),
            "==" => Some(Self::Eq),
            "!=" => Some(Self::Ne),
            "<" => Some(Self::Lt),
            ">" => Some(Self::Gt),
            "<=" => Some(Self::Le),
            ">=" => Some(Self::Ge),
            "<=>" => Some(Self::Spaceship),
            "!" => Some(Self::LogNot),
            "&&" => Some(Self::LogAnd),
            "||" => Some(Self::LogOr),
            "++" => Some(Self::Inc),
            "--" => Some(Self::Dec),
            "()" => Some(Self::Call),
            "[]" => Some(Self::Index),
            "->" => Some(Self::Arrow),
            "->*" => Some(Self::ArrowStar),
            "," => Some(Self::Comma),
            " new" => Some(Self::New),
            " new[]" => Some(Self::NewArray),
            " delete" => Some(Self::Delete),
            " delete[]" => Some(Self::DeleteArray),
            _ => None,
        }
    }
}

/// Itanium constructor object variant (`<ctor-dtor-name>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CtorVariant {
    /// `C1`: complete object constructor
    Complete,
    /// `C2`: base object constructor
    Base,
    /// `C3`: complete object allocating constructor
    Allocating,
}

impl CtorVariant {
    #[inline]
    pub fn mangle_code(self) -> &'static str {
        match self {
            Self::Complete => "C1",
            Self::Base => "C2",
            Self::Allocating => "C3",
        }
    }
}

/// Itanium destructor object variant (`<ctor-dtor-name>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DtorVariant {
    /// `D0`: deleting destructor
    Deleting,
    /// `D1`: complete object destructor
    Complete,
    /// `D2`: base object destructor
    Base,
}

impl DtorVariant {
    #[inline]
    pub fn mangle_code(self) -> &'static str {
        match self {
            Self::Deleting => "D0",
            Self::Complete => "D1",
            Self::Base => "D2",
        }
    }
}

/// Unqualified component of a C++ name (`<unqualified-name>`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum UnqualifiedName {
    Identifier(String),
    Ctor(CtorVariant),
    Dtor(DtorVariant),
    Operator(OperatorKind),
    /// User-defined conversion operator `operator T()` (`cv <type>`).
    ConversionOp(Box<MangleType>),
}

impl UnqualifiedName {
    #[inline]
    pub fn is_ctor_or_dtor(&self) -> bool {
        matches!(self, Self::Ctor(_) | Self::Dtor(_))
    }

    pub fn emit(&self, out: &mut String) {
        match self {
            Self::Identifier(s) => {
                let _ = write!(out, "{}{}", s.len(), s);
            }
            Self::Ctor(v) => out.push_str(v.mangle_code()),
            Self::Dtor(v) => out.push_str(v.mangle_code()),
            Self::Operator(op) => out.push_str(op.mangle_code()),
            Self::ConversionOp(ty) => {
                out.push_str("cv");
                out.push_str(&mangle_type_str(ty));
            }
        }
    }
}

/// Template argument in `I<template-arg>+E`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MangleTemplateArg {
    /// Type template argument (`typename T`).
    Type(MangleType),
    /// Non-type integral/boolean template argument (`L<type>[n]<val>E`, e.g. `Li42E`, `Lin1E`, `Lm16E`, `Lb1E`).
    Integral { ty: BuiltinType, value: i128 },
    /// C++11/17 template argument pack (`J<template-arg>*E`).
    Pack(Vec<MangleTemplateArg>),
    /// Dependent non-type argument naming the enclosing function template's own parameter
    /// (`X<template-param>E`, e.g. `Box<T, N>` -> `3BoxIT_XT0_EE`). Never a substitution candidate.
    TemplateParamExpr(u32),
}

/// One segment in a qualified C++ name path (e.g., `cute`, `Shape<4, 8>`, `operator()`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NameSegment {
    pub name: UnqualifiedName,
    pub template_args: Option<Vec<MangleTemplateArg>>,
}

impl NameSegment {
    pub fn ident(name: impl Into<String>) -> Self {
        Self {
            name: UnqualifiedName::Identifier(name.into()),
            template_args: None,
        }
    }

    pub fn ident_with_targs(name: impl Into<String>, args: Vec<MangleTemplateArg>) -> Self {
        Self {
            name: UnqualifiedName::Identifier(name.into()),
            template_args: Some(args),
        }
    }

    pub fn ctor(variant: CtorVariant) -> Self {
        Self {
            name: UnqualifiedName::Ctor(variant),
            template_args: None,
        }
    }

    pub fn dtor(variant: DtorVariant) -> Self {
        Self {
            name: UnqualifiedName::Dtor(variant),
            template_args: None,
        }
    }

    pub fn operator(op: OperatorKind) -> Self {
        Self {
            name: UnqualifiedName::Operator(op),
            template_args: None,
        }
    }

    pub fn without_targs(&self) -> Self {
        Self {
            name: self.name.clone(),
            template_args: None,
        }
    }
}

/// Semantic C++ type descriptor for exact Itanium ABI mangling.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MangleType {
    Builtin(BuiltinType),
    /// Qualified or unqualified class/struct/enum type path (e.g. `[Vec2]` or `[cute, Shape<4, 8>]`).
    Named(Vec<NameSegment>),
    /// `K<type>` (`const T`)
    Const(Box<MangleType>),
    /// `V<type>` (`volatile T`)
    Volatile(Box<MangleType>),
    /// `P<type>` (`T*`)
    Ptr(Box<MangleType>),
    /// `R<type>` (`T&`)
    LValueRef(Box<MangleType>),
    /// `O<type>` (`T&&`)
    RValueRef(Box<MangleType>),
    /// `A<len>_<type>` or `A_<type>` (`T[N]` / `T[]`)
    Array {
        elem: Box<MangleType>,
        len: Option<u32>,
    },
    /// `[V][K][Do]F<ret><params...>[z][R|O]E` (`R(Args...) [cv] [ref] [noexcept]`)
    Function {
        ret: Box<MangleType>,
        params: Vec<MangleType>,
        is_variadic: bool,
        is_const: bool,
        is_volatile: bool,
        ref_qual: FnRefQual,
        is_noexcept: bool,
    },
    /// `M<class><member>` (`T C::*` or `R (C::*)(Args...) [cv] [ref] [noexcept]`)
    MemberPtr {
        class_ty: Box<MangleType>,
        member_ty: Box<MangleType>,
    },
    /// `Dp<type>` (C++11/17 parameter pack expansion `Ts...`)
    PackExpansion(Box<MangleType>),
    /// `T_`, `T0_`, `T1_`, ... (0-based function template parameter reference in template signatures)
    TemplateParam(u32),
}

impl MangleType {
    /// Strip top-level `const` / `volatile` qualifiers per C++ `[dcl.fct]/5` for parameter types.
    /// Qualifiers underneath pointers (`const int*`) or references (`const int&`) are preserved.
    pub fn strip_top_level_cv(&self) -> &MangleType {
        let mut cur = self;
        loop {
            match cur {
                MangleType::Const(inner) | MangleType::Volatile(inner) => cur = inner,
                _ => return cur,
            }
        }
    }
}

/// Complete function/method declaration descriptor for `mangle_function`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MangleFuncDecl {
    pub linkage: AbiLinkage,
    pub path: Vec<NameSegment>,
    pub is_const_method: bool,
    pub is_volatile_method: bool,
    /// Return type; encoded in Itanium ABI iff the function itself is a template instantiation
    /// (`path.last().template_args.is_some()`) and is not a constructor, destructor, or conversion op.
    pub ret_ty: Option<MangleType>,
    pub param_tys: Vec<MangleType>,
}

/// Format an Itanium 0-based substitution or template-parameter index:
/// `0 -> "_"`, `1 -> "0_"`, `2 -> "1_"`, ..., `10 -> "9_"`, `11 -> "A_"`, `36 -> "Z_"`, `37 -> "10_"`.
pub fn format_seq_id(index: usize) -> String {
    if index == 0 {
        return "_".to_string();
    }
    let mut n = index - 1;
    let mut digits = Vec::new();
    loop {
        let rem = (n % 36) as u8;
        let ch = if rem < 10 {
            (b'0' + rem) as char
        } else {
            (b'A' + (rem - 10)) as char
        };
        digits.push(ch);
        n /= 36;
        if n == 0 {
            break;
        }
    }
    let mut out = String::with_capacity(digits.len() + 1);
    for ch in digits.into_iter().rev() {
        out.push(ch);
    }
    out.push('_');
    out
}

/// Canonical entity stored in the Itanium `S_` / `S0_` substitution table.
/// Note that a `Named(segs)` type and a `Prefix(segs)` share the exact same substitution identity
/// in the Itanium ABI (e.g., `math::Vec2` encountered in `_ZN4math4Vec23dotERKS0_` is reused as `S0_`
/// when `const math::Vec2&` is mangled in the parameter list!).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum SubstKey {
    Prefix(Vec<NameSegment>),
    Type(MangleType),
}

impl SubstKey {
    fn from_type(ty: &MangleType) -> Self {
        match ty {
            MangleType::Named(segs) => Self::Prefix(segs.clone()),
            other => Self::Type(other.clone()),
        }
    }
}

struct Mangler {
    out: String,
    substs: Vec<SubstKey>,
}

impl Mangler {
    fn new() -> Self {
        Self {
            out: String::with_capacity(64),
            substs: Vec::new(),
        }
    }

    fn lookup_subst(&self, key: &SubstKey) -> Option<usize> {
        self.substs.iter().position(|k| k == key)
    }

    fn register_subst(&mut self, key: SubstKey) {
        if self.lookup_subst(&key).is_none() {
            self.substs.push(key);
        }
    }

    fn emit_subst_ref(&mut self, idx: usize) {
        self.out.push('S');
        self.out.push_str(&format_seq_id(idx));
    }

    fn is_std_segment(seg: &NameSegment) -> bool {
        seg.template_args.is_none()
            && matches!(&seg.name, UnqualifiedName::Identifier(s) if s == "std")
    }

    /// Emit a qualified `<prefix>` chain `segs[0..segs.len()]`.
    /// If `register_final` is `true` (used for `<class-enum-type>`), the complete path is also
    /// registered as a substitution candidate; if `false` (used for a function's `<encoding>` `<name>`),
    /// every proper prefix (and final `<template-prefix>`, if templated) is registered, while the
    /// complete function entity itself is not.
    fn emit_name_path(&mut self, segs: &[NameSegment], register_final: bool) {
        assert!(!segs.is_empty(), "cannot mangle empty C++ name path");

        let mut start_idx = 0usize;
        {
            // Find the longest already-registered prefix (or `<template-prefix>` of a segment)
            // so nested references like `NS_5ShapeILi4ELi8EEE` reuse `S_` (`cute`) automatically!
            // This runs for `::std` paths too: a second `std::pair<int, int>` is `S_IiiE` and
            // `std::sub::Beta` after `std::sub::Alpha` is `NS_4BetaE`. Bare `std` is never a
            // substitution candidate, so it is never registered and never matched here.
            let max_check = if register_final {
                segs.len()
            } else {
                segs.len().saturating_sub(1)
            };
            let mut matched = None;
            for len in (1..=max_check).rev() {
                let prefix_key = SubstKey::Prefix(segs[..len].to_vec());
                if let Some(sidx) = self.lookup_subst(&prefix_key) {
                    matched = Some((len, sidx, false));
                    break;
                }
                // Also check `<template-prefix>` (segment `len - 1` without its template args)
                if segs[len - 1].template_args.is_some() {
                    let mut bare = segs[..len - 1].to_vec();
                    bare.push(segs[len - 1].without_targs());
                    if let Some(sidx) = self.lookup_subst(&SubstKey::Prefix(bare)) {
                        matched = Some((len - 1, sidx, true));
                        break;
                    }
                }
            }

            if !register_final && matched.is_none() && segs.last().unwrap().template_args.is_some()
            {
                let last_idx = segs.len() - 1;
                let mut bare = segs[..last_idx].to_vec();
                bare.push(segs[last_idx].without_targs());
                if let Some(sidx) = self.lookup_subst(&SubstKey::Prefix(bare)) {
                    self.emit_subst_ref(sidx);
                    self.emit_template_args(segs[last_idx].template_args.as_ref().unwrap());
                    return;
                }
            }

            if let Some((consumed_len, sidx, is_bare_tprefix)) = matched {
                self.emit_subst_ref(sidx);
                if is_bare_tprefix {
                    let targs = segs[consumed_len].template_args.as_ref().unwrap();
                    self.emit_template_args(targs);
                    let is_last = consumed_len + 1 == segs.len();
                    if !is_last || register_final {
                        self.register_subst(SubstKey::Prefix(segs[..=consumed_len].to_vec()));
                    }
                    start_idx = consumed_len + 1;
                } else {
                    start_idx = consumed_len;
                }
            } else if Self::is_std_segment(&segs[0]) && segs.len() > 1 {
                // Standard `::std` prefix compression (`St`), only when no longer prefix matched.
                self.out.push_str("St");
                start_idx = 1;
            }
        }

        for i in start_idx..segs.len() {
            let is_last = i + 1 == segs.len();
            let seg = &segs[i];
            if let Some(targs) = &seg.template_args {
                // Emit `<unqualified-name>`, register `<template-prefix>` (without `<template-args>`),
                // then emit `I<template-args>E`!
                let mut bare_prefix = segs[..i].to_vec();
                bare_prefix.push(seg.without_targs());
                let bare_key = SubstKey::Prefix(bare_prefix);
                if let Some(sidx) = self.lookup_subst(&bare_key) {
                    self.emit_subst_ref(sidx);
                } else {
                    seg.name.emit(&mut self.out);
                    // `::std::<tmpl>` (`St<name>`) IS a substitution candidate (`St` + name).
                    self.register_subst(bare_key);
                }
                self.emit_template_args(targs);
                if !is_last || register_final {
                    self.register_subst(SubstKey::Prefix(segs[..=i].to_vec()));
                }
            } else {
                seg.name.emit(&mut self.out);
                if !is_last || register_final {
                    self.register_subst(SubstKey::Prefix(segs[..=i].to_vec()));
                }
            }
        }
    }

    fn emit_template_args(&mut self, args: &[MangleTemplateArg]) {
        self.out.push('I');
        if args.is_empty() {
            // Explicit empty template argument list `<>` -> `IE`
        } else {
            for arg in args {
                self.emit_template_arg(arg);
            }
        }
        self.out.push('E');
    }

    fn emit_template_arg(&mut self, arg: &MangleTemplateArg) {
        match arg {
            MangleTemplateArg::Type(ty) => self.emit_type(ty),
            MangleTemplateArg::Integral { ty, value } => {
                // `<expr-primary> ::= L <type> <value number> E` (negative prefixed with `n`)
                self.out.push('L');
                self.out.push_str(ty.mangle_code());
                if *ty == BuiltinType::Bool {
                    self.out.push(if *value != 0 { '1' } else { '0' });
                } else if *value < 0 && !ty.is_unsigned_integral() {
                    self.out.push('n');
                    let abs_val = value.unsigned_abs();
                    let _ = write!(self.out, "{abs_val}");
                } else {
                    let _ = write!(self.out, "{value}");
                }
                self.out.push('E');
            }
            MangleTemplateArg::TemplateParamExpr(idx) => {
                self.out.push_str("XT");
                self.out.push_str(&format_seq_id(*idx as usize));
                self.out.push('E');
            }
            MangleTemplateArg::Pack(elems) => {
                self.out.push('J');
                for elem in elems {
                    self.emit_template_arg(elem);
                }
                self.out.push('E');
            }
        }
    }

    fn emit_type(&mut self, ty: &MangleType) {
        // Builtin types are NEVER substitution candidates per Itanium ABI §5.1.8.
        if let MangleType::Builtin(b) = ty {
            self.out.push_str(b.mangle_code());
            return;
        }

        let key = SubstKey::from_type(ty);
        if let Some(sidx) = self.lookup_subst(&key) {
            self.emit_subst_ref(sidx);
            return;
        }

        match ty {
            MangleType::Builtin(_) => unreachable!(),
            MangleType::TemplateParam(idx) => {
                self.out.push('T');
                self.out.push_str(&format_seq_id(*idx as usize));
                self.register_subst(key);
            }
            MangleType::Const(inner) => {
                // Collapse nested `Const(Const(T))` idempotently; emit `VK` if `Const(Volatile(T))`.
                if let MangleType::Volatile(v_inner) = inner.as_ref() {
                    self.out.push_str("VK");
                    self.emit_type(v_inner);
                } else {
                    self.out.push('K');
                    self.emit_type(inner);
                }
                self.register_subst(key);
            }
            MangleType::Volatile(inner) => {
                if let MangleType::Const(c_inner) = inner.as_ref() {
                    self.out.push_str("VK");
                    self.emit_type(c_inner);
                } else {
                    self.out.push('V');
                    self.emit_type(inner);
                }
                self.register_subst(key);
            }
            MangleType::Ptr(inner) => {
                self.out.push('P');
                self.emit_type(inner);
                self.register_subst(key);
            }
            MangleType::LValueRef(inner) => {
                self.out.push('R');
                self.emit_type(inner);
                self.register_subst(key);
            }
            MangleType::RValueRef(inner) => {
                self.out.push('O');
                self.emit_type(inner);
                self.register_subst(key);
            }
            MangleType::Array { elem, len } => {
                self.out.push('A');
                if let Some(n) = len {
                    let _ = write!(self.out, "{n}");
                }
                self.out.push('_');
                self.emit_type(elem);
                self.register_subst(key);
            }
            MangleType::Function {
                ret,
                params,
                is_variadic,
                is_const,
                is_volatile,
                ref_qual,
                is_noexcept,
            } => {
                if *is_volatile {
                    self.out.push('V');
                }
                if *is_const {
                    self.out.push('K');
                }
                if *is_noexcept {
                    self.out.push_str("Do");
                }
                self.out.push('F');
                self.emit_type(ret);
                if params.is_empty() && !*is_variadic {
                    self.out.push('v');
                } else {
                    for p in params {
                        self.emit_type(p.strip_top_level_cv());
                    }
                    if *is_variadic {
                        self.out.push('z');
                    }
                }
                match ref_qual {
                    FnRefQual::None => {}
                    FnRefQual::LValue => self.out.push('R'),
                    FnRefQual::RValue => self.out.push('O'),
                }
                self.out.push('E');
                if *is_const || *is_volatile || *is_noexcept {
                    let bare_fn = MangleType::Function {
                        ret: ret.clone(),
                        params: params.clone(),
                        is_variadic: *is_variadic,
                        is_const: false,
                        is_volatile: false,
                        ref_qual: *ref_qual,
                        is_noexcept: false,
                    };
                    self.register_subst(SubstKey::from_type(&bare_fn));
                    if *is_noexcept && (*is_const || *is_volatile) {
                        let nx_fn = MangleType::Function {
                            ret: ret.clone(),
                            params: params.clone(),
                            is_variadic: *is_variadic,
                            is_const: false,
                            is_volatile: false,
                            ref_qual: *ref_qual,
                            is_noexcept: true,
                        };
                        self.register_subst(SubstKey::from_type(&nx_fn));
                    }
                }
                self.register_subst(key);
            }
            MangleType::MemberPtr {
                class_ty,
                member_ty,
            } => {
                self.out.push('M');
                self.emit_type(class_ty);
                self.emit_type(member_ty);
                self.register_subst(key);
            }
            MangleType::PackExpansion(inner) => {
                self.out.push_str("Dp");
                self.emit_type(inner);
                self.register_subst(key);
            }
            MangleType::Named(segs) => {
                let is_unscoped = segs.len() == 1;
                let is_direct_std = segs.len() == 2 && Self::is_std_segment(&segs[0]);
                if is_unscoped || is_direct_std {
                    // Unscoped `<class-enum-type>` (e.g. `4Vec2`, `5ShapeILi4ELi8EE`, `St4pairIiiE`)
                    // does NOT wrap in `N ... E`.
                    self.emit_name_path(segs, true);
                } else {
                    self.out.push('N');
                    self.emit_name_path(segs, true);
                    self.out.push('E');
                }
            }
        }
    }
}

/// Mangle a C++ function, method, constructor, destructor, or operator under the Itanium C++ ABI.
pub fn mangle_function(decl: &MangleFuncDecl) -> String {
    mangle_function_ext(decl, FnRefQual::None, false)
}

/// `mangle_function` extended with a method `<ref-qualifier>` (`&` / `&&`) and a C-style variadic
/// ellipsis (`z`); kept separate so the `MangleFuncDecl` descriptor stays source-compatible.
pub fn mangle_function_ext(decl: &MangleFuncDecl, ref_qual: FnRefQual, is_c_variadic: bool) -> String {
    assert!(!decl.path.is_empty(), "function path must not be empty");
    let last = decl.path.last().unwrap();

    // 1. `extern "C"` functions and global `main` are never mangled.
    if decl.linkage == AbiLinkage::ExternC {
        return match &last.name {
            UnqualifiedName::Identifier(s) => s.clone(),
            _ => panic!("extern \"C\" declaration must have an identifier name"),
        };
    }
    if decl.path.len() == 1
        && last.template_args.is_none()
        && !decl.is_const_method
        && !decl.is_volatile_method
        && matches!(&last.name, UnqualifiedName::Identifier(s) if s == "main")
    {
        return "main".to_string();
    }

    let mut m = Mangler::new();
    m.out.push_str("_Z");

    let has_method_cv =
        decl.is_const_method || decl.is_volatile_method || ref_qual != FnRefQual::None;
    let is_direct_std_fn =
        !has_method_cv && decl.path.len() == 2 && Mangler::is_std_segment(&decl.path[0]);

    if decl.path.len() == 1 && !has_method_cv {
        // Top-level unscoped function or function template (`_Z3fooi`, `_Z7top_addIiET_S0_`).
        m.emit_name_path(&decl.path, false);
    } else if is_direct_std_fn {
        // `std::foo(...)` -> `_ZSt3foo...` (no `N ... E` wrapper when `::std` is the sole scope).
        m.emit_name_path(&decl.path, false);
    } else {
        // `<nested-name> ::= N [<CV-qualifiers>] [<ref-qualifier>] <prefix> <unqualified-name> E`
        m.out.push('N');
        if decl.is_volatile_method {
            m.out.push('V');
        }
        if decl.is_const_method {
            m.out.push('K');
        }
        match ref_qual {
            FnRefQual::None => {}
            FnRefQual::LValue => m.out.push('R'),
            FnRefQual::RValue => m.out.push('O'),
        }
        if let UnqualifiedName::ConversionOp(ref conv_ty) = decl.path.last().unwrap().name {
            if decl.path.len() > 1 {
                m.emit_name_path(&decl.path[..decl.path.len() - 1], true);
            }
            m.out.push_str("cv");
            m.emit_type(conv_ty);
            if let Some(ref targs) = decl.path.last().unwrap().template_args {
                m.emit_template_args(targs);
            }
        } else {
            m.emit_name_path(&decl.path, false);
        }
        m.out.push('E');
    }

    // Encode return type iff the function itself is a template instantiation and not a ctor/dtor/conversion op!
    let encode_ret = last.template_args.is_some()
        && !last.name.is_ctor_or_dtor()
        && !matches!(last.name, UnqualifiedName::ConversionOp(_));
    if encode_ret {
        let rty = decl
            .ret_ty
            .as_ref()
            .expect("function template instantiation requires `ret_ty` for Itanium mangling");
        m.emit_type(rty);
    }

    // `<bare-function-type>`: empty parameter list mangles as `v` (`void`),
    // and top-level CV-qualifiers on parameters are stripped (`const int` -> `i`).
    if decl.param_tys.is_empty() && !is_c_variadic {
        m.out.push('v');
    } else {
        for pty in &decl.param_tys {
            m.emit_type(pty.strip_top_level_cv());
        }
        if is_c_variadic {
            m.out.push('z');
        }
    }

    m.out
}

/// Mangle a global or `static` data member variable name (`_ZN...E` when scoped, raw name at global scope).
pub fn mangle_global_var(linkage: AbiLinkage, path: &[NameSegment]) -> String {
    assert!(!path.is_empty(), "variable path must not be empty");
    if linkage == AbiLinkage::ExternC || (path.len() == 1 && path[0].template_args.is_none()) {
        return match &path.last().unwrap().name {
            UnqualifiedName::Identifier(s) => s.clone(),
            _ => panic!("variable must have an identifier name"),
        };
    }
    let mut m = Mangler::new();
    m.out.push_str("_Z");
    if path.len() == 1 {
        m.emit_name_path(path, false);
    } else if path.len() == 2 && Mangler::is_std_segment(&path[0]) {
        m.emit_name_path(path, false);
    } else {
        m.out.push('N');
        m.emit_name_path(path, false);
        m.out.push('E');
    }
    m.out
}

/// Standalone helper to mangle a single `MangleType` (useful for RTTI/testing).
pub fn mangle_type_str(ty: &MangleType) -> String {
    let mut m = Mangler::new();
    m.emit_type(ty);
    m.out
}

/// Mangle an Itanium C++ ABI §5.1.4 `std::type_info` object symbol (`_ZTI<type>`).
pub fn mangle_typeinfo(ty: &MangleType) -> String {
    format!("_ZTI{}", mangle_type_str(ty))
}

/// Mangle an Itanium C++ ABI §5.1.4 `std::type_info` NUL-terminated name symbol (`_ZTS<type>`).
pub fn mangle_typeinfo_name(ty: &MangleType) -> String {
    format!("_ZTS{}", mangle_type_str(ty))
}

/// Mangle an Itanium C++ ABI §5.1.4 primary virtual table symbol (`_ZTV<type>`).
pub fn mangle_vtable(ty: &MangleType) -> String {
    format!("_ZTV{}", mangle_type_str(ty))
}

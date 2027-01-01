//! C11 §6.10.1 / C++20 `[cpp.cond]` Constant-Expression Parser & Short-Circuit Evaluator.
//!
//! Evaluates `#if` / `#elif` integer constant expressions after macro and pseudo-operator
//! (`defined`, `__has_include`, `__has_builtin`) expansion:
//! - Full 64-bit LP64 `intmax_t` (`i64`) / `uintmax_t` (`u64`) usual arithmetic conversions.
//! - Parses into a typed AST first so syntax errors in dead branches are caught while evaluation
//!   short-circuits `&&`, `||`, and `?:` (e.g. `0 && (1 / 0)` -> `0`, `1 || (1 % 0)` -> `1`,
//!   `1 ? 42 : (1 / 0)` -> `42`), preserving static C11 §6.5.15 common signedness across ternary
//!   branches (`(1 ? -1 : (1 / 0U)) > 0` -> `1`).
//! - Hex (`0x`), binary (`0b`), octal (`0...`), decimal, C++14/C23 digit separators (`1'000'000`),
//!   and integer suffixes (`U`, `L`, `UL`, `ULL`, `LL`, `LU`, `LLU`, `Z`, `UZ`, `ZU`).
//! - Character literals (`'a'`, `'\n'`, `'\x41'`, `'\101'`, `L'x'`, `u8'x'`, `\uXXXX`, `\UXXXXXXXX`)
//!   typed per target and language ([`IfEvalEnv`]): plain `char` signedness, unsigned
//!   `char16_t` / `char32_t` / `char8_t`.
//! - `__has_c_attribute`, `__has_cpp_attribute`, and `__has_attribute` value tables
//!   ([`has_c_attribute_value`], [`has_cpp_attribute_value`], [`has_gnu_attribute_value`]).
//! - Unknown remaining identifiers evaluate to `0` per C11 §6.10.1 (`true` -> `1` in C++ modes).

use std::fmt;

use crate::macro_expand::{PpToken, PpTokenKind};
use crate::predefs::{LangMode, PreprocTarget};

/// Evaluated 64-bit preprocessor integer (`intmax_t` or `uintmax_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntVal {
    pub bits: u64,
    pub is_unsigned: bool,
}

impl IntVal {
    #[inline]
    pub const fn signed(v: i64) -> Self {
        Self {
            bits: v as u64,
            is_unsigned: false,
        }
    }

    #[inline]
    pub const fn unsigned(v: u64) -> Self {
        Self {
            bits: v,
            is_unsigned: true,
        }
    }

    #[inline]
    pub const fn is_truthy(self) -> bool {
        self.bits != 0
    }

    #[inline]
    pub const fn as_i64(self) -> i64 {
        self.bits as i64
    }
}

/// Errors encountered while parsing or evaluating an `#if` / `#elif` constant expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExprError {
    EmptyExpression,
    UnexpectedToken { token: String },
    UnexpectedEof { expected: &'static str },
    FloatingPointInIf { literal: String },
    InvalidIntegerLiteral { literal: String },
    IntegerOverflow { literal: String },
    InvalidCharLiteral { literal: String },
    DivisionByZero,
    NegativeShiftCount { shift: i64 },
}

impl fmt::Display for ExprError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyExpression => write!(f, "empty `#if` / `#elif` constant expression"),
            Self::UnexpectedToken { token } => {
                write!(f, "unexpected token `{token}` in `#if` expression")
            }
            Self::UnexpectedEof { expected } => {
                write!(
                    f,
                    "unexpected end of `#if` expression (expected {expected})"
                )
            }
            Self::FloatingPointInIf { literal } => {
                write!(
                    f,
                    "floating-point literal `{literal}` is not valid in `#if` constant expression"
                )
            }
            Self::InvalidIntegerLiteral { literal } => {
                write!(f, "invalid integer literal `{literal}` in `#if` expression")
            }
            Self::IntegerOverflow { literal } => {
                write!(
                    f,
                    "integer literal `{literal}` overflows 64-bit `uintmax_t` in `#if` expression"
                )
            }
            Self::InvalidCharLiteral { literal } => {
                write!(
                    f,
                    "invalid character literal `{literal}` in `#if` expression"
                )
            }
            Self::DivisionByZero => {
                write!(f, "division or modulo by zero in `#if` expression")
            }
            Self::NegativeShiftCount { shift } => {
                write!(f, "negative shift count ({shift}) in `#if` expression")
            }
        }
    }
}

impl std::error::Error for ExprError {}

/// Check whether `name` is a recognized GNU / Clang / CUDA compiler builtin for `__has_builtin`.
pub fn is_known_builtin(name: &str) -> bool {
    matches!(
        name,
        "__builtin_expect"
            | "__builtin_expect_with_probability"
            | "__builtin_unreachable"
            | "__builtin_trap"
            | "__builtin_debugtrap"
            | "__builtin_assume"
            | "__builtin_assume_aligned"
            | "__builtin_prefetch"
            | "__builtin_constant_p"
            | "__builtin_types_compatible_p"
            | "__builtin_choose_expr"
            | "__builtin_offsetof"
            | "__builtin_shufflevector"
            | "__builtin_convertvector"
            | "__builtin_clz"
            | "__builtin_clzs"
            | "__builtin_clzl"
            | "__builtin_clzll"
            | "__builtin_ctz"
            | "__builtin_ctzs"
            | "__builtin_ctzl"
            | "__builtin_ctzll"
            | "__builtin_ffs"
            | "__builtin_ffsl"
            | "__builtin_ffsll"
            | "__builtin_popcount"
            | "__builtin_popcountl"
            | "__builtin_popcountll"
            | "__builtin_parity"
            | "__builtin_parityl"
            | "__builtin_parityll"
            | "__builtin_bswap16"
            | "__builtin_bswap32"
            | "__builtin_bswap64"
            | "__builtin_bitreverse8"
            | "__builtin_bitreverse16"
            | "__builtin_bitreverse32"
            | "__builtin_bitreverse64"
            | "__builtin_add_overflow"
            | "__builtin_sub_overflow"
            | "__builtin_mul_overflow"
            | "__builtin_sadd_overflow"
            | "__builtin_saddl_overflow"
            | "__builtin_saddll_overflow"
            | "__builtin_uadd_overflow"
            | "__builtin_uaddl_overflow"
            | "__builtin_uaddll_overflow"
            | "__builtin_memcpy"
            | "__builtin_memmove"
            | "__builtin_memset"
            | "__builtin_memcmp"
            | "__builtin_strlen"
            | "__builtin_strcmp"
            | "__builtin_strncmp"
            | "__builtin_strcpy"
            | "__builtin_strncpy"
            | "__builtin_alloca"
            | "__builtin_alloca_with_align"
            | "__builtin_va_start"
            | "__builtin_va_end"
            | "__builtin_va_copy"
            | "__builtin_huge_val"
            | "__builtin_huge_valf"
            | "__builtin_huge_vall"
            | "__builtin_inf"
            | "__builtin_inff"
            | "__builtin_infl"
            | "__builtin_nan"
            | "__builtin_nanf"
            | "__builtin_nanl"
            | "__builtin_nans"
            | "__builtin_nansf"
            | "__builtin_isnan"
            | "__builtin_isinf"
            | "__builtin_isinf_sign"
            | "__builtin_isfinite"
            | "__builtin_isnormal"
            | "__builtin_signbit"
            | "__builtin_signbitf"
            | "__builtin_fabs"
            | "__builtin_fabsf"
            | "__builtin_copysign"
            | "__builtin_copysignf"
            | "__builtin_sqrt"
            | "__builtin_sqrtf"
            | "__builtin_Launder"
            | "__builtin_launder"
            | "__builtin_bit_cast"
            | "__builtin_addressof"
            | "__builtin_is_constant_evaluated"
            | "__builtin_source_location"
            | "__atomic_load_n"
            | "__atomic_store_n"
            | "__atomic_exchange_n"
            | "__atomic_compare_exchange_n"
            | "__atomic_fetch_add"
            | "__atomic_fetch_sub"
            | "__atomic_fetch_and"
            | "__atomic_fetch_or"
            | "__atomic_fetch_xor"
            | "__atomic_thread_fence"
            | "__atomic_signal_fence"
            | "__sync_synchronize"
    )
}

/// Strip the reserved `__name__` spelling of an attribute or attribute namespace down to `name`.
fn canonical_attribute_name(name: &str) -> &str {
    name.strip_prefix("__")
        .and_then(|rest| rest.strip_suffix("__"))
        .filter(|inner| !inner.is_empty())
        .unwrap_or(name)
}

/// Value of `__has_cpp_attribute(name)` for a standard C++ attribute (`[cpp.cond]` table of
/// feature-test values, as reported by GCC 13), or `0` if `name` is not one.
fn standard_cpp_attribute_value(name: &str) -> u32 {
    match name {
        "assume" => 202207,
        "carries_dependency" => 200809,
        "deprecated" => 201309,
        "fallthrough" => 201603,
        "likely" | "unlikely" => 201803,
        "maybe_unused" => 201603,
        "no_unique_address" => 201803,
        "nodiscard" => 201907,
        "noreturn" => 200809,
        _ => 0,
    }
}

/// Check whether `name` (plain or `__name__`) is a GNU-style `__attribute__((name))` commonly
/// implemented by GCC / Clang, as probed by `__has_attribute(name)`.
pub fn is_known_gnu_attribute(name: &str) -> bool {
    matches!(
        canonical_attribute_name(name),
        "abi_tag"
            | "access"
            | "alias"
            | "aligned"
            | "alloc_align"
            | "alloc_size"
            | "always_inline"
            | "artificial"
            | "assume_aligned"
            | "cleanup"
            | "cold"
            | "common"
            | "const"
            | "constructor"
            | "copy"
            | "deprecated"
            | "destructor"
            | "diagnose_if"
            | "error"
            | "externally_visible"
            | "fallthrough"
            | "flatten"
            | "format"
            | "format_arg"
            | "gnu_inline"
            | "hot"
            | "ifunc"
            | "init_priority"
            | "leaf"
            | "malloc"
            | "may_alias"
            | "mode"
            | "no_instrument_function"
            | "no_sanitize"
            | "no_sanitize_address"
            | "no_sanitize_thread"
            | "no_sanitize_undefined"
            | "no_stack_protector"
            | "noclone"
            | "nocommon"
            | "nodiscard"
            | "noinline"
            | "noipa"
            | "nonnull"
            | "nonstring"
            | "noplt"
            | "noreturn"
            | "nothrow"
            | "optimize"
            | "packed"
            | "pure"
            | "returns_nonnull"
            | "returns_twice"
            | "section"
            | "sentinel"
            | "target"
            | "target_clones"
            | "tls_model"
            | "transparent_union"
            | "unavailable"
            | "uninitialized"
            | "unused"
            | "used"
            | "vector_size"
            | "visibility"
            | "warn_if_not_aligned"
            | "warn_unused_result"
            | "warning"
            | "weak"
            | "weakref"
    )
}

/// Evaluate C23 `__has_c_attribute(name)` or `__has_c_attribute(scope::name)`.
/// ISO/IEC 9899:2024 §6.7.13 gives *all* supported standard attributes the
/// revision 202311L, not the earlier dates used by pre-publication drafts.
pub fn has_c_attribute_value(scope: Option<&str>, name: &str) -> u32 {
    if let Some(scope) = scope {
        return scoped_c_attribute_value(scope, name, false);
    }
    match canonical_attribute_name(name) {
        "deprecated" | "fallthrough" | "maybe_unused" | "nodiscard" | "noreturn" | "_Noreturn"
        | "unsequenced" | "reproducible" => 202311,
        _ => 0,
    }
}

/// GCC exposes `__has_c_attribute` in C++ too, using the C++ standard
/// revisions but *not* `__has_cpp_attribute`'s unscoped GNU fallback.
pub(crate) fn has_c_attribute_in_cxx(scope: Option<&str>, name: &str) -> u32 {
    if let Some(scope) = scope {
        return scoped_c_attribute_value(scope, name, true);
    }
    standard_cpp_attribute_value(canonical_attribute_name(name))
}

fn scoped_c_attribute_value(scope: &str, name: &str, is_cxx: bool) -> u32 {
    if canonical_attribute_name(scope) != "gnu" {
        return 0;
    }
    // The shared GNU/Clang attribute table also contains names that GCC
    // doesn't accept in the `gnu::` namespace, or accepts only in C++.
    match canonical_attribute_name(name) {
        "nodiscard" | "diagnose_if" => 0,
        "abi_tag" | "init_priority" => u32::from(is_cxx),
        _ => u32::from(is_known_gnu_attribute(name)),
    }
}

/// Evaluate `__has_cpp_attribute(scope::name)` / `__has_cpp_attribute(name)`.
///
/// - Unscoped standard attributes yield their feature-test value (`nodiscard` -> `201907`,
///   `maybe_unused` / `fallthrough` -> `201603`, `deprecated` -> `201309`,
///   `no_unique_address` / `likely` / `unlikely` -> `201803`,
///   `noreturn` / `carries_dependency` -> `200809`, `assume` -> `202207`).
/// - `gnu::name`, and (as in GCC) an unscoped name that is not a standard attribute, yield `1`
///   for a known GNU attribute.
/// - Anything else (unknown names, unknown vendor namespaces) yields `0`.
pub fn has_cpp_attribute_value(scope: Option<&str>, name: &str) -> u32 {
    let name = canonical_attribute_name(name);
    match scope.map(canonical_attribute_name) {
        None => match standard_cpp_attribute_value(name) {
            0 => u32::from(is_known_gnu_attribute(name)),
            value => value,
        },
        Some("gnu") => u32::from(is_known_gnu_attribute(name)),
        Some(_) => 0,
    }
}

/// Evaluate GNU `__has_attribute(name)` (also accepting `gnu::name`): `1` for a known GNU
/// attribute, `0` otherwise.
pub fn has_gnu_attribute_value(scope: Option<&str>, name: &str) -> u32 {
    match scope.map(canonical_attribute_name) {
        None | Some("gnu") => u32::from(is_known_gnu_attribute(name)),
        Some(_) => 0,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnaryOp {
    Plus,
    Minus,
    LogNot,
    BitNot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinOp {
    Mul,
    Div,
    Rem,
    Add,
    Sub,
    Shl,
    Shr,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    BitAnd,
    BitXor,
    BitOr,
    LogAnd,
    LogOr,
    Comma,
}

#[derive(Debug, Clone)]
enum Expr {
    Lit(IntVal),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
}

impl Expr {
    /// Static C11 §6.3.1.8 / §6.5.15 signedness (`true` if `uintmax_t`, `false` if `intmax_t`),
    /// computed without evaluating dead branches.
    fn is_unsigned_type(&self) -> bool {
        match self {
            Self::Lit(v) => v.is_unsigned,
            Self::Unary(UnaryOp::LogNot, _) => false,
            Self::Unary(UnaryOp::Plus | UnaryOp::Minus | UnaryOp::BitNot, inner) => {
                inner.is_unsigned_type()
            }
            Self::Binary(
                BinOp::LogAnd
                | BinOp::LogOr
                | BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge,
                _,
                _,
            ) => false,
            Self::Binary(BinOp::Shl | BinOp::Shr, lhs, _) => lhs.is_unsigned_type(),
            Self::Binary(BinOp::Comma, _, rhs) => rhs.is_unsigned_type(),
            Self::Binary(
                BinOp::Mul
                | BinOp::Div
                | BinOp::Rem
                | BinOp::Add
                | BinOp::Sub
                | BinOp::BitAnd
                | BinOp::BitXor
                | BinOp::BitOr,
                lhs,
                rhs,
            ) => lhs.is_unsigned_type() || rhs.is_unsigned_type(),
            Self::Ternary(_, then_e, else_e) => {
                then_e.is_unsigned_type() || else_e.is_unsigned_type()
            }
        }
    }

    fn eval(&self) -> Result<IntVal, ExprError> {
        match self {
            Self::Lit(v) => Ok(*v),
            Self::Unary(op, inner) => {
                let v = inner.eval()?;
                match op {
                    UnaryOp::Plus => Ok(v),
                    UnaryOp::Minus => Ok(IntVal {
                        bits: v.bits.wrapping_neg(),
                        is_unsigned: v.is_unsigned,
                    }),
                    UnaryOp::BitNot => Ok(IntVal {
                        bits: !v.bits,
                        is_unsigned: v.is_unsigned,
                    }),
                    UnaryOp::LogNot => Ok(IntVal::signed(i64::from(v.bits == 0))),
                }
            }
            Self::Binary(BinOp::LogAnd, lhs, rhs) => {
                let l = lhs.eval()?;
                if l.bits == 0 {
                    // Short-circuit dead RHS (e.g. `0 && (1 / 0)`).
                    return Ok(IntVal::signed(0));
                }
                let r = rhs.eval()?;
                Ok(IntVal::signed(i64::from(r.bits != 0)))
            }
            Self::Binary(BinOp::LogOr, lhs, rhs) => {
                let l = lhs.eval()?;
                if l.bits != 0 {
                    // Short-circuit dead RHS (e.g. `1 || (1 / 0)`).
                    return Ok(IntVal::signed(1));
                }
                let r = rhs.eval()?;
                Ok(IntVal::signed(i64::from(r.bits != 0)))
            }
            Self::Binary(BinOp::Comma, lhs, rhs) => {
                let _ = lhs.eval()?;
                rhs.eval()
            }
            Self::Ternary(cond, then_e, else_e) => {
                let common_unsigned = self.is_unsigned_type();
                let c = cond.eval()?;
                let mut chosen = if c.bits != 0 {
                    then_e.eval()?
                } else {
                    else_e.eval()?
                };
                chosen.is_unsigned = common_unsigned;
                Ok(chosen)
            }
            Self::Binary(op, lhs, rhs) => {
                let l = lhs.eval()?;
                let r = rhs.eval()?;
                eval_eager_binop(*op, l, r)
            }
        }
    }
}

fn eval_eager_binop(op: BinOp, l: IntVal, r: IntVal) -> Result<IntVal, ExprError> {
    let common_unsigned = l.is_unsigned || r.is_unsigned;
    match op {
        BinOp::Add => Ok(IntVal {
            bits: l.bits.wrapping_add(r.bits),
            is_unsigned: common_unsigned,
        }),
        BinOp::Sub => Ok(IntVal {
            bits: l.bits.wrapping_sub(r.bits),
            is_unsigned: common_unsigned,
        }),
        BinOp::Mul => Ok(IntVal {
            bits: l.bits.wrapping_mul(r.bits),
            is_unsigned: common_unsigned,
        }),
        BinOp::Div => {
            if r.bits == 0 {
                return Err(ExprError::DivisionByZero);
            }
            let bits = if common_unsigned {
                l.bits / r.bits
            } else {
                (l.as_i64().wrapping_div(r.as_i64())) as u64
            };
            Ok(IntVal {
                bits,
                is_unsigned: common_unsigned,
            })
        }
        BinOp::Rem => {
            if r.bits == 0 {
                return Err(ExprError::DivisionByZero);
            }
            let bits = if common_unsigned {
                l.bits % r.bits
            } else {
                (l.as_i64().wrapping_rem(r.as_i64())) as u64
            };
            Ok(IntVal {
                bits,
                is_unsigned: common_unsigned,
            })
        }
        BinOp::Shl => {
            if !r.is_unsigned && r.as_i64() < 0 {
                return Err(ExprError::NegativeShiftCount { shift: r.as_i64() });
            }
            let bits = if r.bits >= 64 {
                0
            } else {
                l.bits.wrapping_shl(r.bits as u32)
            };
            Ok(IntVal {
                bits,
                is_unsigned: l.is_unsigned,
            })
        }
        BinOp::Shr => {
            if !r.is_unsigned && r.as_i64() < 0 {
                return Err(ExprError::NegativeShiftCount { shift: r.as_i64() });
            }
            let bits = if r.bits >= 64 {
                if l.is_unsigned || l.as_i64() >= 0 {
                    0
                } else {
                    u64::MAX
                }
            } else if l.is_unsigned {
                l.bits >> (r.bits as u32)
            } else {
                ((l.as_i64()) >> (r.bits as u32)) as u64
            };
            Ok(IntVal {
                bits,
                is_unsigned: l.is_unsigned,
            })
        }
        BinOp::Lt => {
            let cmp = if common_unsigned {
                l.bits < r.bits
            } else {
                l.as_i64() < r.as_i64()
            };
            Ok(IntVal::signed(i64::from(cmp)))
        }
        BinOp::Le => {
            let cmp = if common_unsigned {
                l.bits <= r.bits
            } else {
                l.as_i64() <= r.as_i64()
            };
            Ok(IntVal::signed(i64::from(cmp)))
        }
        BinOp::Gt => {
            let cmp = if common_unsigned {
                l.bits > r.bits
            } else {
                l.as_i64() > r.as_i64()
            };
            Ok(IntVal::signed(i64::from(cmp)))
        }
        BinOp::Ge => {
            let cmp = if common_unsigned {
                l.bits >= r.bits
            } else {
                l.as_i64() >= r.as_i64()
            };
            Ok(IntVal::signed(i64::from(cmp)))
        }
        BinOp::Eq => Ok(IntVal::signed(i64::from(l.bits == r.bits))),
        BinOp::Ne => Ok(IntVal::signed(i64::from(l.bits != r.bits))),
        BinOp::BitAnd => Ok(IntVal {
            bits: l.bits & r.bits,
            is_unsigned: common_unsigned,
        }),
        BinOp::BitXor => Ok(IntVal {
            bits: l.bits ^ r.bits,
            is_unsigned: common_unsigned,
        }),
        BinOp::BitOr => Ok(IntVal {
            bits: l.bits | r.bits,
            is_unsigned: common_unsigned,
        }),
        BinOp::LogAnd | BinOp::LogOr | BinOp::Comma => {
            unreachable!("handled by short-circuiting AST evaluator")
        }
    }
}

/// Parse a C11 / C++20 `pp-number` into a 64-bit [`IntVal`].
pub fn parse_int_literal(raw: &str) -> Result<IntVal, ExprError> {
    if raw.is_empty() {
        return Err(ExprError::InvalidIntegerLiteral {
            literal: raw.to_string(),
        });
    }

    // Floating-point tokens contain `.`, or decimal `e`/`E`+sign, or hex `p`/`P`+sign.
    if raw.contains('.') {
        return Err(ExprError::FloatingPointInIf {
            literal: raw.to_string(),
        });
    }

    let bytes = raw.as_bytes();
    let is_hex = bytes.len() >= 2 && bytes[0] == b'0' && (bytes[1] == b'x' || bytes[1] == b'X');
    let is_bin = bytes.len() >= 2 && bytes[0] == b'0' && (bytes[1] == b'b' || bytes[1] == b'B');

    if !is_hex && (raw.contains('e') || raw.contains('E')) {
        return Err(ExprError::FloatingPointInIf {
            literal: raw.to_string(),
        });
    }
    if is_hex && (raw.contains('p') || raw.contains('P')) {
        return Err(ExprError::FloatingPointInIf {
            literal: raw.to_string(),
        });
    }

    // Split integer suffix (`u`, `U`, `l`, `L`, `z`, `Z`).
    // None of `u`, `l`, `z` are valid hex/dec/oct/bin digits!
    let mut suffix_start = bytes.len();
    while suffix_start > 0 {
        let c = bytes[suffix_start - 1].to_ascii_lowercase();
        if matches!(c, b'u' | b'l' | b'z') {
            suffix_start -= 1;
        } else {
            break;
        }
    }

    let suffix = &raw[suffix_start..];
    let has_u = validate_int_suffix(suffix).ok_or_else(|| ExprError::InvalidIntegerLiteral {
        literal: raw.to_string(),
    })?;

    let digits_part = &raw[..suffix_start];
    let (radix, raw_digits) = if is_hex {
        (16u32, &digits_part[2..])
    } else if is_bin {
        (2u32, &digits_part[2..])
    } else {
        (0u32, digits_part) // decide 8 vs 10 after validating digit separators
    };

    if raw_digits.is_empty() || raw_digits.starts_with('\'') || raw_digits.ends_with('\'') {
        return Err(ExprError::InvalidIntegerLiteral {
            literal: raw.to_string(),
        });
    }

    let mut clean = String::with_capacity(raw_digits.len());
    let mut prev_sep = false;
    for ch in raw_digits.chars() {
        if ch == '\'' {
            if prev_sep {
                return Err(ExprError::InvalidIntegerLiteral {
                    literal: raw.to_string(),
                });
            }
            prev_sep = true;
        } else {
            prev_sep = false;
            clean.push(ch);
        }
    }

    if clean.is_empty() {
        return Err(ExprError::InvalidIntegerLiteral {
            literal: raw.to_string(),
        });
    }

    let effective_radix = if radix != 0 {
        radix
    } else if clean.len() > 1 && clean.starts_with('0') {
        8
    } else {
        10
    };

    let mut acc: u64 = 0;
    for ch in clean.chars() {
        let d = ch
            .to_digit(effective_radix)
            .ok_or_else(|| ExprError::InvalidIntegerLiteral {
                literal: raw.to_string(),
            })? as u64;
        acc = acc
            .checked_mul(effective_radix as u64)
            .and_then(|v| v.checked_add(d))
            .ok_or_else(|| ExprError::IntegerOverflow {
                literal: raw.to_string(),
            })?;
    }

    let is_unsigned = has_u || acc > (i64::MAX as u64);
    Ok(IntVal {
        bits: acc,
        is_unsigned,
    })
}

/// Validate integer literal suffix and return `Some(is_unsigned)` if valid.
fn validate_int_suffix(suffix: &str) -> Option<bool> {
    if suffix.is_empty() {
        return Some(false);
    }
    let lower = suffix.to_ascii_lowercase();
    match lower.as_str() {
        "u" | "ul" | "ull" | "lu" | "llu" | "uz" | "zu" => {
            // Reject mixed-case `Ll` or `lL`.
            if suffix.contains("lL") || suffix.contains("Ll") {
                return None;
            }
            Some(true)
        }
        "l" | "ll" | "z" => {
            if suffix == "lL" || suffix == "Ll" {
                return None;
            }
            Some(false)
        }
        _ => None,
    }
}

/// Target and language facts that decide the value and signedness of character constants in
/// `#if` / `#elif` expressions (the rest of the evaluator is target-independent LP64).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IfEvalEnv {
    /// C++ `[cpp.cond]`: `true` evaluates to `1` (all other identifiers to `0`).
    pub is_cxx: bool,
    /// C23 §6.10.1 / C++ `[cpp.cond]`: unexpanded `true` evaluates to `1` and `false` to `0`.
    pub bool_keywords: bool,
    /// Plain `char` is unsigned on the target (`true` on AArch64 Linux, `false` on x86-64 Linux
    /// and NVPTX). A single-byte plain constant such as `'\xff'` is `255` when `true` and
    /// sign-extends to `-1` when `false`.
    pub char_is_unsigned: bool,
    /// `wchar_t` is unsigned on the target (decides `L'...'`).
    pub wchar_is_unsigned: bool,
    /// `u8'...'` has the unsigned type `char8_t` / `unsigned char` (C23 / C++20); otherwise it
    /// follows plain `char`.
    pub char8_is_unsigned: bool,
}

impl IfEvalEnv {
    /// Derive the character-constant and boolean-keyword rules for a `(target, language)` pair.
    pub const fn new(target: PreprocTarget, lang: LangMode) -> Self {
        let char_is_unsigned = target.char_is_unsigned();
        Self {
            is_cxx: lang.is_cxx(),
            bool_keywords: lang.has_bool_keywords(),
            char_is_unsigned,
            wchar_is_unsigned: target.wchar_is_unsigned(),
            char8_is_unsigned: lang.has_char8_t() || char_is_unsigned,
        }
    }
}

/// Encoding class of a character literal, from its prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CharLitClass {
    /// `'x'`: type `int` in C / `char` in C++, one byte per character.
    Plain,
    /// `u8'x'`: `char8_t` (C++20) or `char`.
    Utf8,
    /// `L'x'`: `wchar_t` (32-bit on every supported target).
    Wide,
    /// `u'x'`: `char16_t`.
    Utf16,
    /// `U'x'`: `char32_t`.
    Utf32,
}

/// Parse a C11 / C++20 character literal token (e.g. `'a'`, `'\n'`, `'\x41'`, `L'A'`) into the
/// [`IntVal`] it denotes in an `#if` expression, matching GCC `libcpp` / Clang:
///
/// - Plain single-byte constants take the signedness of `char` on the target: with a signed
///   `char`, `'\xff'` and `'\377'` sign-extend to `-1`; with an unsigned `char` they are `255`
///   of unsigned type.
/// - Plain multi-character constants (`'ab'`, and non-ASCII characters, which occupy several
///   UTF-8 bytes) have type `int`: bytes are packed big-endian, truncated to 32 bits, signed.
/// - `u'...'` (`char16_t`) and `U'...'` (`char32_t`) are unsigned, so they promote to
///   `uintmax_t`; `u8'...'` is unsigned when it is `char8_t` (C++20), else it follows `char`;
///   `L'...'` follows `wchar_t`.
pub fn parse_char_literal(raw: &str, env: IfEvalEnv) -> Result<IntVal, ExprError> {
    let invalid = || ExprError::InvalidCharLiteral {
        literal: raw.to_string(),
    };

    let (class, body) = if let Some(rest) = raw.strip_prefix("u8'") {
        (CharLitClass::Utf8, rest)
    } else if let Some(rest) = raw.strip_prefix("L'") {
        (CharLitClass::Wide, rest)
    } else if let Some(rest) = raw.strip_prefix("u'") {
        (CharLitClass::Utf16, rest)
    } else if let Some(rest) = raw.strip_prefix("U'") {
        (CharLitClass::Utf32, rest)
    } else if let Some(rest) = raw.strip_prefix('\'') {
        (CharLitClass::Plain, rest)
    } else {
        return Err(invalid());
    };

    let inner = body.strip_suffix('\'').ok_or_else(invalid)?;
    if inner.is_empty() {
        return Err(invalid());
    }
    let narrow = matches!(class, CharLitClass::Plain | CharLitClass::Utf8);

    // Decode into code units: bytes for narrow literals, whole code points otherwise.
    let mut units: Vec<u64> = Vec::with_capacity(4);
    let push_code_point = |units: &mut Vec<u64>, cp: u64| {
        if narrow && cp >= 0x80 {
            let ch = u32::try_from(cp).ok().and_then(char::from_u32);
            let Some(ch) = ch else {
                return false;
            };
            let mut utf8 = [0u8; 4];
            units.extend(ch.encode_utf8(&mut utf8).bytes().map(u64::from));
        } else {
            units.push(cp);
        }
        true
    };

    let bytes = inner.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'\\' {
            // Decode UTF-8 char cleanly if multi-byte, else single ASCII byte.
            let ch = inner[i..].chars().next().ok_or_else(invalid)?;
            i += ch.len_utf8();
            if !push_code_point(&mut units, ch as u64) {
                return Err(invalid());
            }
            continue;
        }

        i += 1;
        let esc = *bytes.get(i).ok_or_else(invalid)?;
        match esc {
            b'x' => {
                // Numeric escapes denote one code unit directly (never re-encoded as UTF-8).
                i += 1;
                let start = i;
                let mut hex_acc: u64 = 0;
                while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                    let d = (bytes[i] as char).to_digit(16).ok_or_else(invalid)? as u64;
                    hex_acc = hex_acc.wrapping_shl(4) | d;
                    i += 1;
                }
                if i == start {
                    return Err(invalid());
                }
                units.push(hex_acc);
            }
            b'0'..=b'7' => {
                let mut oct_acc: u64 = 0;
                let mut oct_len = 0;
                while i < bytes.len() && (b'0'..=b'7').contains(&bytes[i]) && oct_len < 3 {
                    oct_acc = (oct_acc << 3) | ((bytes[i] - b'0') as u64);
                    i += 1;
                    oct_len += 1;
                }
                units.push(oct_acc);
            }
            b'u' | b'U' => {
                let digits = if esc == b'u' { 4 } else { 8 };
                i += 1;
                if i + digits > bytes.len() {
                    return Err(invalid());
                }
                let mut u_acc: u64 = 0;
                for _ in 0..digits {
                    let d = (bytes[i] as char).to_digit(16).ok_or_else(invalid)? as u64;
                    u_acc = (u_acc << 4) | d;
                    i += 1;
                }
                if !push_code_point(&mut units, u_acc) {
                    return Err(invalid());
                }
            }
            simple => {
                i += 1;
                units.push(match simple {
                    b'n' => 10,
                    b'r' => 13,
                    b't' => 9,
                    b'v' => 11,
                    b'f' => 12,
                    b'a' => 7,
                    b'b' => 8,
                    b'e' | b'E' => 27,
                    other => other as u64,
                });
            }
        }
    }

    let last = *units.last().ok_or_else(invalid)?;
    Ok(match class {
        CharLitClass::Plain if units.len() == 1 => {
            let byte = (last & 0xff) as u8;
            if env.char_is_unsigned {
                IntVal::unsigned(u64::from(byte))
            } else {
                IntVal::signed(i64::from(byte as i8))
            }
        }
        CharLitClass::Plain => {
            // Multi-character constant: type `int`, bytes packed big-endian, low 32 bits kept.
            let mut packed: u32 = 0;
            for unit in &units {
                packed = (packed << 8) | ((unit & 0xff) as u32);
            }
            IntVal::signed(i64::from(packed as i32))
        }
        CharLitClass::Utf8 => {
            let byte = (last & 0xff) as u8;
            if env.char8_is_unsigned {
                IntVal::unsigned(u64::from(byte))
            } else {
                IntVal::signed(i64::from(byte as i8))
            }
        }
        CharLitClass::Wide => {
            let unit = (last & 0xffff_ffff) as u32;
            if env.wchar_is_unsigned {
                IntVal::unsigned(u64::from(unit))
            } else {
                IntVal::signed(i64::from(unit as i32))
            }
        }
        CharLitClass::Utf16 => IntVal::unsigned(last & 0xffff),
        CharLitClass::Utf32 => IntVal::unsigned(last & 0xffff_ffff),
    })
}

struct ExprParser<'a> {
    tokens: &'a [PpToken],
    pos: usize,
    env: IfEvalEnv,
}

impl<'a> ExprParser<'a> {
    fn new(tokens: &'a [PpToken], env: IfEvalEnv) -> Self {
        Self {
            tokens,
            pos: 0,
            env,
        }
    }

    #[inline]
    fn peek(&self) -> Option<&'a PpToken> {
        self.tokens.get(self.pos)
    }

    fn peek_punct(&self, expected: &str) -> bool {
        matches!(
            self.peek().map(|t| &t.kind),
            Some(PpTokenKind::Punct(p)) if p == expected
        )
    }

    fn eat_punct(&mut self, expected: &str) -> bool {
        if self.peek_punct(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_comma(&mut self) -> Result<Expr, ExprError> {
        let mut lhs = self.parse_ternary()?;
        while self.eat_punct(",") {
            let rhs = self.parse_ternary()?;
            lhs = Expr::Binary(BinOp::Comma, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_ternary(&mut self) -> Result<Expr, ExprError> {
        let cond = self.parse_log_or()?;
        if self.eat_punct("?") {
            let then_e = self.parse_comma()?;
            if !self.eat_punct(":") {
                return Err(match self.peek() {
                    Some(tok) => ExprError::UnexpectedToken {
                        token: tok.spelling().to_string(),
                    },
                    None => ExprError::UnexpectedEof { expected: "`:`" },
                });
            }
            let else_e = self.parse_ternary()?;
            Ok(Expr::Ternary(
                Box::new(cond),
                Box::new(then_e),
                Box::new(else_e),
            ))
        } else {
            Ok(cond)
        }
    }

    fn parse_log_or(&mut self) -> Result<Expr, ExprError> {
        let mut lhs = self.parse_log_and()?;
        while self.eat_punct("||") {
            let rhs = self.parse_log_and()?;
            lhs = Expr::Binary(BinOp::LogOr, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_log_and(&mut self) -> Result<Expr, ExprError> {
        let mut lhs = self.parse_bit_or()?;
        while self.eat_punct("&&") {
            let rhs = self.parse_bit_or()?;
            lhs = Expr::Binary(BinOp::LogAnd, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_bit_or(&mut self) -> Result<Expr, ExprError> {
        let mut lhs = self.parse_bit_xor()?;
        while self.eat_punct("|") {
            let rhs = self.parse_bit_xor()?;
            lhs = Expr::Binary(BinOp::BitOr, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_bit_xor(&mut self) -> Result<Expr, ExprError> {
        let mut lhs = self.parse_bit_and()?;
        while self.eat_punct("^") {
            let rhs = self.parse_bit_and()?;
            lhs = Expr::Binary(BinOp::BitXor, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_bit_and(&mut self) -> Result<Expr, ExprError> {
        let mut lhs = self.parse_equality()?;
        while self.eat_punct("&") {
            let rhs = self.parse_equality()?;
            lhs = Expr::Binary(BinOp::BitAnd, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_equality(&mut self) -> Result<Expr, ExprError> {
        let mut lhs = self.parse_relational()?;
        loop {
            let op = if self.eat_punct("==") {
                BinOp::Eq
            } else if self.eat_punct("!=") {
                BinOp::Ne
            } else {
                break;
            };
            let rhs = self.parse_relational()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_relational(&mut self) -> Result<Expr, ExprError> {
        let mut lhs = self.parse_shift()?;
        loop {
            let op = if self.eat_punct("<=") {
                BinOp::Le
            } else if self.eat_punct(">=") {
                BinOp::Ge
            } else if self.eat_punct("<") {
                BinOp::Lt
            } else if self.eat_punct(">") {
                BinOp::Gt
            } else {
                break;
            };
            let rhs = self.parse_shift()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr, ExprError> {
        let mut lhs = self.parse_additive()?;
        loop {
            let op = if self.eat_punct("<<") {
                BinOp::Shl
            } else if self.eat_punct(">>") {
                BinOp::Shr
            } else {
                break;
            };
            let rhs = self.parse_additive()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_additive(&mut self) -> Result<Expr, ExprError> {
        let mut lhs = self.parse_multiplicative()?;
        loop {
            let op = if self.eat_punct("+") {
                BinOp::Add
            } else if self.eat_punct("-") {
                BinOp::Sub
            } else {
                break;
            };
            let rhs = self.parse_multiplicative()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_multiplicative(&mut self) -> Result<Expr, ExprError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = if self.eat_punct("*") {
                BinOp::Mul
            } else if self.eat_punct("/") {
                BinOp::Div
            } else if self.eat_punct("%") {
                BinOp::Rem
            } else {
                break;
            };
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, ExprError> {
        if self.eat_punct("+") {
            Ok(Expr::Unary(UnaryOp::Plus, Box::new(self.parse_unary()?)))
        } else if self.eat_punct("-") {
            Ok(Expr::Unary(UnaryOp::Minus, Box::new(self.parse_unary()?)))
        } else if self.eat_punct("!") {
            Ok(Expr::Unary(UnaryOp::LogNot, Box::new(self.parse_unary()?)))
        } else if self.eat_punct("~") {
            Ok(Expr::Unary(UnaryOp::BitNot, Box::new(self.parse_unary()?)))
        } else {
            self.parse_primary()
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, ExprError> {
        let Some(tok) = self.peek() else {
            return Err(ExprError::UnexpectedEof {
                expected: "primary expression",
            });
        };

        match &tok.kind {
            PpTokenKind::Punct(p) if p == "(" => {
                self.pos += 1;
                let inner = self.parse_comma()?;
                if !self.eat_punct(")") {
                    return Err(match self.peek() {
                        Some(t) => ExprError::UnexpectedToken {
                            token: t.spelling().to_string(),
                        },
                        None => ExprError::UnexpectedEof { expected: "`)`" },
                    });
                }
                Ok(inner)
            }
            PpTokenKind::PpNumber(num) => {
                self.pos += 1;
                Ok(Expr::Lit(parse_int_literal(num)?))
            }
            PpTokenKind::CharLit(ch) => {
                self.pos += 1;
                Ok(Expr::Lit(parse_char_literal(ch, self.env)?))
            }
            PpTokenKind::Ident(ident) => {
                self.pos += 1;
                // C23 §6.10.1 / C++ `[cpp.cond]`: `true` -> 1, `false` -> 0;
                // C89–C17 §6.10.1: all remaining identifiers -> 0.
                let val = if (self.env.is_cxx || self.env.bool_keywords) && ident == "true" {
                    1
                } else {
                    0
                };
                Ok(Expr::Lit(IntVal::signed(val)))
            }
            _ => Err(ExprError::UnexpectedToken {
                token: tok.spelling().to_string(),
            }),
        }
    }
}

/// Evaluate a macro-expanded `#if` / `#elif` token sequence into [`IntVal`].
///
/// `env` supplies the language mode and the target's character-type signedness (see
/// [`IfEvalEnv::char_is_unsigned`]), which decide how character constants are typed.
pub fn eval_if_tokens(tokens: &[PpToken], env: IfEvalEnv) -> Result<IntVal, ExprError> {
    if tokens.is_empty() {
        return Err(ExprError::EmptyExpression);
    }
    let mut parser = ExprParser::new(tokens, env);
    let ast = parser.parse_comma()?;
    if let Some(extra) = parser.peek() {
        return Err(ExprError::UnexpectedToken {
            token: extra.spelling().to_string(),
        });
    }
    ast.eval()
}

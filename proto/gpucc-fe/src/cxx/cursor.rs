//! C++17/20 Token Dialect Normalization, Feature Classification & Split-`>>` Token Cursor.

use crate::dyck::DyckTree;
use crate::expr_ansv::decode_string_literal;
use crate::lexer::{TOK_FLAG_OPERATOR, TokKind, TokTable, lex_source};
use gpucc_algebra::ComputeBackend;

use super::ast::CxxTypeExpr;

pub(super) fn cxx_token_dialect(_src: &str, raw: &TokTable) -> TokTable {
    let mut out = TokTable::default();
    for i in 0..raw.len() {
        let kind = raw.kinds[i];
        let off = raw.offsets[i] as usize;
        let len = raw.lengths[i] as usize;
        let flags = raw.flags[i];
        // Note: `TokKind::CudaLll` (`<<<`) is preserved intact because `<<<` is unambiguously
        // a CUDA kernel launch configuration opener, while `TokKind::CudaGgg` (`>>>`) is split
        // into `>>` + `>` so nested templates `A<B<C<T>>>` and launches `k<T><<<g, b>>>` both parse!
        let split = match kind {
            TokKind::PercentEq => Some((TokKind::Percent, 1, TokKind::Assign)),
            TokKind::AmpEq => Some((TokKind::Amp, 1, TokKind::Assign)),
            TokKind::PipeEq => Some((TokKind::Pipe, 1, TokKind::Assign)),
            TokKind::CaretEq => Some((TokKind::Caret, 1, TokKind::Assign)),
            TokKind::ShlEq => Some((TokKind::Shl, 2, TokKind::Assign)),
            TokKind::ShrEq => Some((TokKind::Shr, 2, TokKind::Assign)),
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
            _ => out.push(kind, off, len, flags),
        }
    }
    out
}

/// Pass 1 lexical scan delivered in the C++ parser's token dialect (see [`cxx_token_dialect`]).
pub(super) fn lex_cxx_source<B: ComputeBackend>(src: &str, backend: &B) -> TokTable {
    cxx_token_dialect(src, &lex_source(src, backend))
}

/// Whether `toks` (shared Pass 1 dialect) contains a construct only this frontend implements.
///
/// `extern "C"`, `bool`, `true` / `false`, `nullptr` and `inline` are deliberately NOT in this list:
/// the CUDA C frontend accepts all of them, and single-source CUDA programs written against it
/// (implicit `cudaMalloc` / `cudaLaunchKernel` / `dim3` builtins, unmangled symbols) use them freely.
pub(super) fn has_cxx17_tokens(src: &str, toks: &TokTable) -> bool {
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
                        TokKind::LBrace | TokKind::Colon | TokKind::Semi | TokKind::Ident
                    )
                {
                    return true;
                }
            }
            TokKind::KwStruct => {
                // `struct Derived : Base` inheritance
                if i + 2 < n
                    && toks.kinds[i + 1] == TokKind::Ident
                    && toks.kinds[i + 2] == TokKind::Colon
                {
                    return true;
                }
            }
            TokKind::KwEnum => {
                // `enum class` / `enum struct` / `enum Foo : T`
                if i + 1 < n
                    && (matches!(toks.kinds[i + 1], TokKind::KwClass | TokKind::KwStruct)
                        || (i + 2 < n
                            && toks.kinds[i + 1] == TokKind::Ident
                            && toks.kinds[i + 2] == TokKind::Colon))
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
                // device_launch_parameters.h alone is sufficient to require C++
                // declaration parsing, including after CUDA macro expansion.
                if w == "device_builtin" && i > 0 && toks.kinds[i - 1] == TokKind::LParen {
                    return true;
                }
                if matches!(
                    w,
                    "namespace"
                        | "__device_builtin__"
                        | "constexpr"
                        | "static_assert"
                        | "using"
                        | "auto"
                        | "operator"
                        | "public"
                        | "private"
                        | "protected"
                        | "mutable"
                        | "virtual"
                        | "override"
                        | "final"
                        | "noexcept"
                        | "alignas"
                        | "alignof"
                        | "decltype"
                        | "concept"
                        | "requires"
                        | "try"
                        | "catch"
                        | "throw"
                        | "static_cast"
                        | "reinterpret_cast"
                        | "const_cast"
                        | "__integer_pack"
                        | "__underlying_type"
                        | "__remove_cv"
                        | "__remove_reference"
                        | "__remove_cvref"
                        | "__decay"
                        | "__is_same"
                        | "__is_same_as"
                        | "__is_trivial"
                        | "__is_trivially_copyable"
                        | "__is_base_of"
                        | "__is_constructible"
                        | "__is_polymorphic"
                        | "__is_member_pointer"
                        | "__is_member_object_pointer"
                        | "__is_member_function_pointer"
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
pub(super) struct TokCursor<'a> {
    pub(super) src: &'a str,
    pub(super) tokens: &'a TokTable,
    pub(super) dyck: &'a DyckTree,
    pub(super) pos: usize,
    pub(super) limit: usize,
    /// True when the first `>` of `tokens[pos]` (`TokKind::Shr` `>>`) was already consumed,
    /// leaving a synthetic second `TokKind::Gt` at `pos`.
    pub(super) split_shr: bool,
}

impl<'a> TokCursor<'a> {
    pub(super) fn new(
        src: &'a str,
        tokens: &'a TokTable,
        dyck: &'a DyckTree,
        pos: usize,
        limit: usize,
    ) -> Self {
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
    pub(super) fn is_eof(&self) -> bool {
        self.pos >= self.limit
    }

    #[inline]
    pub(super) fn peek_kind(&self) -> Option<TokKind> {
        if self.pos >= self.limit {
            None
        } else if self.split_shr {
            Some(TokKind::Gt)
        } else {
            Some(self.tokens.kinds[self.pos])
        }
    }

    #[inline]
    pub(super) fn peek_text(&self) -> &'a str {
        if self.pos >= self.limit {
            ""
        } else if self.split_shr {
            ">"
        } else {
            self.tokens.text(self.src, self.pos)
        }
    }

    /// Kind of the token after the current one (no `>>` splitting awareness).
    #[inline]
    pub(super) fn next_kind(&self) -> Option<TokKind> {
        (self.pos + 1 < self.limit).then(|| self.tokens.kinds[self.pos + 1])
    }

    /// `true` when the current identifier is used as a builtin call `__name(`; libstdc++ also
    /// declares ordinary templates with such names (`struct __make_unsigned<_Tp>`).
    #[inline]
    pub(super) fn is_builtin_call_head(&self) -> bool {
        self.peek_kind() == Some(TokKind::Ident)
            && !self.split_shr
            && self.next_kind() == Some(TokKind::LParen)
    }

    #[inline]
    pub(super) fn advance(&mut self) {
        if self.split_shr {
            self.split_shr = false;
            self.pos += 1;
        } else if self.pos < self.limit {
            self.pos += 1;
        }
    }

    #[inline]
    pub(super) fn is_word(&self, w: &str) -> bool {
        !self.is_eof() && !self.split_shr && self.tokens.text(self.src, self.pos) == w
    }

    #[inline]
    pub(super) fn eat_word(&mut self, w: &str) -> bool {
        if self.is_word(w) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    pub(super) fn eat_kind(&mut self, k: TokKind) -> bool {
        if self.peek_kind() == Some(k) {
            self.advance();
            true
        } else {
            false
        }
    }

    pub(super) fn expect_kind(&mut self, k: TokKind) -> Result<(), String> {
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

    pub(super) fn byte_offset(&self) -> u32 {
        if self.pos < self.tokens.len() {
            self.tokens.offsets[self.pos]
        } else {
            self.src.len() as u32
        }
    }

    /// Recognize `...` (three contiguous `.` tokens at consecutive byte offsets).
    pub(super) fn is_ellipsis(&self) -> bool {
        if self.split_shr || self.pos + 2 >= self.limit {
            return false;
        }
        self.tokens.kinds[self.pos] == TokKind::Dot
            && self.tokens.kinds[self.pos + 1] == TokKind::Dot
            && self.tokens.kinds[self.pos + 2] == TokKind::Dot
            && self.tokens.offsets[self.pos + 1] == self.tokens.offsets[self.pos] + 1
            && self.tokens.offsets[self.pos + 2] == self.tokens.offsets[self.pos] + 2
    }

    pub(super) fn eat_ellipsis(&mut self) -> bool {
        if self.is_ellipsis() {
            self.pos += 3;
            true
        } else {
            false
        }
    }

    pub(super) fn eat_marker_attribute(&mut self) -> bool {
        if matches!(
            self.peek_text(),
            "__extension__"
                | "__restrict__"
                | "__restrict"
                | "__device_builtin__"
                | "__cudart_builtin__"
                | "__device_builtin_texture_type__"
                | "__device_builtin_surface_type__"
        ) {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Skip C++11/17 `[[...]]` attributes, GNU `__attribute__((...))`, `alignas(...)`,
    /// `__extension__`, and `__restrict__` / `__restrict` annotations used throughout `libstdc++`.
    pub(super) fn skip_attributes(&mut self) {
        while !self.is_eof() && !self.split_shr {
            // `[[ ... ]]`
            if self.pos + 1 < self.limit
                && self.tokens.kinds[self.pos] == TokKind::LBracket
                && self.tokens.kinds[self.pos + 1] == TokKind::LBracket
            {
                let close = self.dyck.match_idx[self.pos] as usize;
                if close < self.limit {
                    self.pos = close + 1;
                    continue;
                }
            }
            if (self.is_word("__attribute__")
                || self.is_word("__attribute")
                || self.is_word("alignas")
                || self.is_word("_Alignas")
                || self.is_word("__alignas")
                || self.is_word("__asm__")
                || self.is_word("__asm"))
                && self.pos + 1 < self.limit
                && self.tokens.kinds[self.pos + 1] == TokKind::LParen
            {
                let close = self.dyck.match_idx[self.pos + 1] as usize;
                if close < self.limit {
                    self.pos = close + 1;
                    continue;
                }
            }
            if self.eat_marker_attribute() {
                continue;
            }
            break;
        }
    }

    /// Consume closing `>` of a `<...>` template parameter or argument list, splitting `>>` if needed.
    pub(super) fn consume_template_gt(&mut self) -> Result<(), String> {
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

    pub(super) fn can_close_template_gt(&self) -> bool {
        if self.pos >= self.limit {
            return false;
        }
        self.split_shr || matches!(self.tokens.kinds[self.pos], TokKind::Gt | TokKind::Shr)
    }

    pub(super) fn sub_cursor(&self, start: usize, end: usize) -> Self {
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

pub(super) fn strip_ptr_ref_for_multi(ty: &CxxTypeExpr) -> CxxTypeExpr {
    match ty {
        CxxTypeExpr::Ptr(inner)
        | CxxTypeExpr::LValueRef(inner)
        | CxxTypeExpr::RValueRef(inner) => strip_ptr_ref_for_multi(inner),
        other => other.clone(),
    }
}

pub(super) fn join_ns_name(ns: &[String], name: &str) -> String {
    if ns.is_empty() {
        name.to_string()
    } else {
        format!("{}::{name}", ns.join("::"))
    }
}

/// Decode a string-literal token with the decoder shared with the C frontend: the lexer merges
/// adjacent literals (`"ab" "cd"`) into one token, and `HirModule::rodata_strings` carries the
/// execution-charset bytes as a Latin-1 `String` (see `expr_ansv::string_literal_bytes`).
pub(super) fn decode_str_lit(raw: &str) -> String {
    decode_string_literal(raw)
}

pub(super) fn decode_char_lit(raw: &str) -> i8 {
    let stripped = raw
        .strip_prefix("u8")
        .or_else(|| raw.strip_prefix(['L', 'u', 'U']))
        .unwrap_or(raw);
    let inner = stripped
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
        .unwrap_or(stripped);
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

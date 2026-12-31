//! C++17/20 Type Specifier, Qualified Name & Template Argument List Parser.

use crate::itanium_mangle::BuiltinType;
use crate::lexer::TokKind;

use super::ast::*;
use super::cursor::TokCursor;
use super::parser_decl::CxxParser;

/// Standard LP64 Linux (`aarch64` / `x86_64`) `<cstddef>` & `<cstdint>` fixed-width typedefs
/// resolved as fallback builtins whenever a TU has not explicitly declared an alias of the same name.
pub(super) const STD_FIXED_WIDTH_ALIAS_NAMES: &[&str] = &[
    "nullptr_t",
    "size_t",
    "ssize_t",
    "ptrdiff_t",
    "intptr_t",
    "uintptr_t",
    "intmax_t",
    "uintmax_t",
    "int8_t",
    "uint8_t",
    "int16_t",
    "uint16_t",
    "int32_t",
    "uint32_t",
    "int64_t",
    "uint64_t",
    "int_least8_t",
    "uint_least8_t",
    "int_least16_t",
    "uint_least16_t",
    "int_least32_t",
    "uint_least32_t",
    "int_least64_t",
    "uint_least64_t",
    "int_fast8_t",
    "uint_fast8_t",
    "int_fast16_t",
    "uint_fast16_t",
    "int_fast32_t",
    "uint_fast32_t",
    "int_fast64_t",
    "uint_fast64_t",
];

pub(super) fn fallback_std_alias_builtin(w: &str) -> Option<BuiltinType> {
    Some(match w {
        "nullptr_t" => BuiltinType::Nullptr,
        "int8_t" | "int_least8_t" | "int_fast8_t" => BuiltinType::SChar,
        "uint8_t" | "uint_least8_t" | "uint_fast8_t" => BuiltinType::UChar,
        "int16_t" | "int_least16_t" => BuiltinType::Short,
        "uint16_t" | "uint_least16_t" => BuiltinType::UShort,
        "int32_t" | "int_least32_t" => BuiltinType::Int,
        "uint32_t" | "uint_least32_t" => BuiltinType::UInt,
        "ssize_t" | "ptrdiff_t" | "int64_t" | "intptr_t" | "intmax_t" | "int_least64_t"
        | "int_fast16_t" | "int_fast32_t" | "int_fast64_t" => BuiltinType::Long,
        "size_t" | "uint64_t" | "uintptr_t" | "uintmax_t" | "uint_least64_t"
        | "uint_fast16_t" | "uint_fast32_t" | "uint_fast64_t" => BuiltinType::ULong,
        _ => return None,
    })
}

impl CxxParser {
    pub(super) fn parse_param_list(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<Vec<CxxParamDecl>, String> {
        if cur.peek_kind() != Some(TokKind::LParen) {
            return Err(format!(
                "expected `(` starting parameter list, found `{}` at byte {}",
                cur.peek_text(),
                cur.byte_offset()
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
            pcur.skip_attributes();
            if pcur.eat_ellipsis() {
                // C-style variadic `...` at end of extern prototype
                break;
            }
            let mut ty = self.parse_type_expr(&mut pcur, known_tps)?;
            let mut is_pack = false;
            if let CxxTypeExpr::PackExpand(inner) = ty {
                ty = *inner;
                is_pack = true;
            } else if pcur.eat_ellipsis() {
                is_pack = true;
            }
            pcur.skip_attributes();
            let name = if pcur.peek_kind() == Some(TokKind::Ident) {
                self.expect_ident(&mut pcur)?
            } else {
                format!("__arg_{}", params.len())
            };
            // Array parameter `T arr[N]` / `T arr[]` decays to `T*`
            if pcur.peek_kind() == Some(TokKind::LBracket) {
                let lb = pcur.pos;
                let rb = pcur.dyck.match_idx[lb] as usize;
                pcur.pos = rb + 1;
                ty = CxxTypeExpr::Ptr(Box::new(ty));
            }
            pcur.skip_attributes();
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

    pub(super) fn parse_type_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxTypeExpr, String> {
        cur.skip_attributes();
        let mut leading_const = false;
        let mut leading_volatile = false;
        loop {
            if cur.eat_kind(TokKind::KwConst) {
                leading_const = true;
            } else if cur.eat_word("volatile") {
                leading_volatile = true;
            } else {
                break;
            }
        }
        cur.skip_attributes();
        let _ = cur.eat_kind(TokKind::KwTypename);
        let elaborated_record = matches!(
            cur.peek_kind(),
            Some(TokKind::KwStruct | TokKind::KwClass)
        ) || cur.is_word("union")
            || cur.is_word("enum");
        if elaborated_record {
            cur.advance();
            cur.skip_attributes();
        }

        let mut base = if !elaborated_record && cur.eat_word("auto") {
            CxxTypeExpr::Auto
        } else if !elaborated_record && cur.eat_word("__underlying_type") {
            if cur.peek_kind() != Some(TokKind::LParen) {
                return Err("expected `(` after `__underlying_type`".to_string());
            }
            let lp = cur.pos;
            let rp = cur.dyck.match_idx[lp] as usize;
            cur.pos = rp + 1;
            let mut ucur = cur.sub_cursor(lp + 1, rp);
            let inner = self.parse_type_expr(&mut ucur, known_tps)?;
            CxxTypeExpr::UnderlyingType(Box::new(inner))
        } else if !elaborated_record
            && (cur.eat_word("decltype") || cur.eat_word("__decltype"))
        {
            if cur.peek_kind() != Some(TokKind::LParen) {
                return Err("expected `(` after `decltype`".to_string());
            }
            let lp = cur.pos;
            let rp = cur.dyck.match_idx[lp] as usize;
            cur.pos = rp + 1;
            let mut dcur = cur.sub_cursor(lp + 1, rp);
            if dcur.eat_word("auto") {
                CxxTypeExpr::Auto
            } else {
                let inner_e = self.parse_expr(&mut dcur, known_tps)?;
                CxxTypeExpr::Decltype(Box::new(inner_e))
            }
        } else if !elaborated_record && self.is_builtin_type_start(cur) {
            CxxTypeExpr::Builtin(self.parse_builtin_type(cur)?)
        } else {
            let qname = self.parse_qual_name_in_type(cur, known_tps)?;
            CxxTypeExpr::Named(qname)
        };

        loop {
            if cur.eat_kind(TokKind::KwConst) {
                leading_const = true;
            } else if cur.eat_word("volatile") {
                leading_volatile = true;
            } else {
                break;
            }
        }
        if leading_volatile {
            base = CxxTypeExpr::Volatile(Box::new(base));
        }
        if leading_const {
            base = CxxTypeExpr::Const(Box::new(base));
        }

        // Pointer / CV / Reference / Abstract-Array / Pack suffixes (`*`, `const`, `volatile`, `&`, `&&`, `[N]`, `...`)
        loop {
            cur.skip_attributes();
            if cur.eat_kind(TokKind::Star) {
                base = CxxTypeExpr::Ptr(Box::new(base));
                loop {
                    if cur.eat_kind(TokKind::KwConst) {
                        base = CxxTypeExpr::Const(Box::new(base));
                    } else if cur.eat_word("volatile") {
                        base = CxxTypeExpr::Volatile(Box::new(base));
                    } else {
                        break;
                    }
                }
            } else if cur.eat_kind(TokKind::Amp) {
                base = CxxTypeExpr::LValueRef(Box::new(base));
            } else if cur.eat_kind(TokKind::AmpAmp) {
                base = CxxTypeExpr::RValueRef(Box::new(base));
            } else if cur.peek_kind() == Some(TokKind::LBracket)
                && !(cur.pos + 1 < cur.limit
                    && cur.tokens.kinds[cur.pos + 1] == TokKind::LBracket)
            {
                // Abstract array type `T[N]` / `T[]` (in `sizeof(int[4])`, `__is_trivial(int[4])`, template args)
                let lb = cur.pos;
                let rb = cur.dyck.match_idx[lb] as usize;
                let len_e = if lb + 1 < rb {
                    let mut lc = cur.sub_cursor(lb + 1, rb);
                    Some(Box::new(self.parse_expr(&mut lc, known_tps)?))
                } else {
                    None
                };
                cur.pos = rb + 1;
                base = CxxTypeExpr::Array(Box::new(base), len_e);
            } else if cur.eat_ellipsis() {
                base = CxxTypeExpr::PackExpand(Box::new(base));
            } else {
                break;
            }
        }

        Ok(base)
    }

    pub(super) fn is_builtin_name(&self, w: &str) -> bool {
        matches!(
            w,
            "bool"
                | "short"
                | "signed"
                | "__signed"
                | "__signed__"
                | "double"
                | "wchar_t"
                | "char8_t"
                | "char16_t"
                | "char32_t"
                | "__int128"
                | "__int128_t"
                | "__uint128_t"
                | "_Float32"
                | "_Float64"
                | "_Float32x"
                | "_Float64x"
                | "_Float128"
                | "__float128"
        )
    }

    pub(super) fn is_builtin_type_start(&self, cur: &TokCursor<'_>) -> bool {
        match cur.peek_kind() {
            Some(
                TokKind::KwVoid
                | TokKind::KwInt
                | TokKind::KwLong
                | TokKind::KwUnsigned
                | TokKind::KwFloat
                | TokKind::KwChar,
            ) => true,
            Some(TokKind::Ident) => self.is_builtin_name(cur.peek_text()),
            _ => false,
        }
    }

    /// Parse exact LP64 Linux (`aarch64` / `x86_64`) C++ builtin types in ANY specifier order
    /// (e.g. `unsigned long int`, `long unsigned int`, `short unsigned int`, `unsigned __int128`,
    /// `long double`, `__signed__ char`) while preserving Itanium ABI mangling distinctions!
    pub(super) fn parse_builtin_type(&self, cur: &mut TokCursor<'_>) -> Result<BuiltinType, String> {
        if cur.eat_kind(TokKind::KwVoid) {
            return Ok(BuiltinType::Void);
        }
        if cur.eat_word("bool") {
            return Ok(BuiltinType::Bool);
        }
        if cur.eat_word("wchar_t") {
            return Ok(BuiltinType::WChar);
        }
        if cur.eat_word("char8_t") {
            return Ok(BuiltinType::UChar);
        }
        if cur.eat_word("char16_t") {
            return Ok(BuiltinType::Char16);
        }
        if cur.eat_word("char32_t") {
            return Ok(BuiltinType::Char32);
        }
        if cur.eat_word("__int128_t") {
            return Ok(BuiltinType::Int128);
        }
        if cur.eat_word("__uint128_t") {
            return Ok(BuiltinType::UInt128);
        }
        if cur.eat_kind(TokKind::KwFloat) || cur.eat_word("_Float32") {
            return Ok(BuiltinType::Float);
        }
        if cur.eat_word("_Float64") || cur.eat_word("_Float32x") {
            return Ok(BuiltinType::Double);
        }
        if cur.eat_word("_Float128") || cur.eat_word("_Float64x") || cur.eat_word("__float128") {
            return Ok(BuiltinType::LongDouble);
        }

        let mut count = 0usize;
        let mut is_unsigned = false;
        let mut is_signed = false;
        let mut is_short = false;
        let mut long_count = 0u8;
        let mut has_int = false;
        let mut has_char = false;
        let mut has_double = false;
        let mut has_int128 = false;

        loop {
            if cur.eat_kind(TokKind::KwUnsigned) || cur.eat_word("unsigned") {
                is_unsigned = true;
            } else if cur.eat_word("signed")
                || cur.eat_word("__signed")
                || cur.eat_word("__signed__")
            {
                is_signed = true;
            } else if cur.eat_word("short") {
                is_short = true;
            } else if cur.eat_kind(TokKind::KwLong) || cur.eat_word("long") {
                long_count = long_count.saturating_add(1);
            } else if cur.eat_kind(TokKind::KwInt) || cur.eat_word("int") {
                has_int = true;
            } else if cur.eat_kind(TokKind::KwChar) {
                has_char = true;
            } else if cur.eat_word("double") {
                has_double = true;
            } else if cur.eat_word("__int128") {
                has_int128 = true;
            } else {
                break;
            }
            count += 1;
        }

        if count == 0 {
            return Err(format!("expected builtin type, found `{}`", cur.peek_text()));
        }
        if has_double {
            return Ok(if long_count > 0 {
                BuiltinType::LongDouble
            } else {
                BuiltinType::Double
            });
        }
        if has_int128 {
            return Ok(if is_unsigned {
                BuiltinType::UInt128
            } else {
                BuiltinType::Int128
            });
        }
        if has_char {
            return Ok(if is_unsigned {
                BuiltinType::UChar
            } else if is_signed {
                BuiltinType::SChar
            } else {
                BuiltinType::Char
            });
        }
        if is_short {
            return Ok(if is_unsigned {
                BuiltinType::UShort
            } else {
                BuiltinType::Short
            });
        }
        if long_count >= 2 {
            return Ok(if is_unsigned {
                BuiltinType::ULongLong
            } else {
                BuiltinType::LongLong
            });
        }
        if long_count == 1 {
            return Ok(if is_unsigned {
                BuiltinType::ULong
            } else {
                BuiltinType::Long
            });
        }
        if has_int || is_unsigned || is_signed {
            return Ok(if is_unsigned {
                BuiltinType::UInt
            } else {
                BuiltinType::Int
            });
        }
        Err(format!("expected builtin type, found `{}`", cur.peek_text()))
    }

    pub(super) fn parse_qual_name_in_type(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxQualName, String> {
        let global_root = cur.eat_kind(TokKind::ColonColon);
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

    pub(super) fn parse_qual_name(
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
    pub(super) fn can_parse_template_args_in_expr(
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
        // Valid template-id in an expression is immediately followed by `(`, `{`, `::`, `<<<`, `)`, `,`, `;`, `]`!
        matches!(
            probe.peek_kind(),
            Some(
                TokKind::LParen
                    | TokKind::LBrace
                    | TokKind::ColonColon
                    | TokKind::CudaLll
                    | TokKind::RParen
                    | TokKind::Comma
                    | TokKind::Semi
                    | TokKind::RBracket
            )
        )
    }

    pub(super) fn parse_template_arg_list(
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

    pub(super) fn parse_single_template_arg(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxTemplateArgExpr, String> {
        // 0. GCC `libstdc++` `__integer_pack(N)` non-type pack generator!
        if cur.is_word("__integer_pack") {
            let expr = self.parse_expr_prec(cur, known_tps, 2, true)?;
            return Ok(CxxTemplateArgExpr::Expr(expr));
        }

        // 1. Unambiguous type start (`int`, `const T&`, `struct Foo`, `auto`, `typename ...`, `__underlying_type(...)`)
        let starts_type = matches!(
            cur.peek_kind(),
            Some(TokKind::KwConst | TokKind::KwStruct | TokKind::KwClass | TokKind::KwTypename)
        ) || cur.is_word("auto")
            || cur.is_word("volatile")
            || cur.is_word("union")
            || cur.is_word("enum")
            || cur.is_word("__underlying_type")
            || cur.is_word("decltype")
            || cur.is_word("__decltype")
            || self.is_builtin_type_start(cur);

        if starts_type {
            // Guard functional builtin cast in NTTP like `size_t(4)` vs type `size_t`:
            let saved = *cur;
            if self.is_builtin_type_start(cur) {
                let _ = self.parse_builtin_type(cur);
                if matches!(cur.peek_kind(), Some(TokKind::LParen | TokKind::LBrace)) {
                    *cur = saved;
                    let expr = self.parse_expr_prec(cur, known_tps, 2, true)?;
                    return Ok(CxxTemplateArgExpr::Expr(expr));
                }
                *cur = saved;
            }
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
        if matches!(cur.peek_kind(), Some(TokKind::Ident | TokKind::ColonColon))
            && !cur.is_word("true")
            && !cur.is_word("false")
            && !cur.is_word("nullptr")
            && !cur.is_word("sizeof")
            && !cur.is_word("alignof")
            && !cur.is_word("__alignof__")
            && !cur.is_word("noexcept")
            && TypeTraitKind::from_builtin_name(cur.peek_text()).is_none()
        {
            let saved = *cur;
            if let Ok(ty) = self.parse_type_expr(cur, known_tps)
                && (cur.peek_kind() == Some(TokKind::Comma)
                    || cur.can_close_template_gt()
                    || cur.is_ellipsis())
            {
                if let CxxTypeExpr::PackExpand(inner) = ty {
                    return Ok(CxxTemplateArgExpr::PackExpand(Box::new(
                        CxxTemplateArgExpr::Type(*inner),
                    )));
                }
                return Ok(CxxTemplateArgExpr::Type(ty));
            }
            *cur = saved;
        }

        // 3. Otherwise parse as an NTTP expression (stopping at top-level `,` or `>` / `>>`)!
        let expr = self.parse_expr_prec(cur, known_tps, 2, true)?;
        Ok(CxxTemplateArgExpr::Expr(expr))
    }
}

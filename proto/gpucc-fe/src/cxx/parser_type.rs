//! C++17/20 Type Specifier, Qualified Name & Template Argument List Parser.

use crate::itanium_mangle::{BuiltinType, FnRefQual};
use crate::lexer::TokKind;

use super::ast::*;
use super::cursor::TokCursor;
use super::parser_decl::{CxxParser, DeclQuals};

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
    pub(super) fn normalize_attr_ident(raw: &str) -> &str {
        if raw.len() > 4 && raw.starts_with("__") && raw.ends_with("__") {
            &raw[2..raw.len() - 2]
        } else {
            raw
        }
    }

    pub(super) fn wrap_type_with_attrs(mut ty: CxxTypeExpr, mut attrs: CxxParsedAttrs) -> CxxTypeExpr {
        if let Some(vb) = attrs.vector_bytes.take() {
            ty = CxxTypeExpr::VectorBytes {
                elem: Box::new(ty),
                bytes: Box::new(vb),
            };
        }
        if attrs.is_packed || !attrs.align_specs.is_empty() {
            ty = CxxTypeExpr::Attributed {
                inner: Box::new(ty),
                is_packed: attrs.is_packed,
                align_specs: attrs.align_specs,
            };
        }
        ty
    }

    fn parse_attr_clause_item(
        &mut self,
        acur: &mut TokCursor<'_>,
        known_tps: &[String],
        out: &mut CxxParsedAttrs,
    ) -> Result<(), String> {
        while acur.eat_kind(TokKind::Comma) {}
        if acur.is_eof() {
            return Ok(());
        }
        // Optional `ns::` scope prefix in `[[gnu::packed]]` / `[[__gnu__::__aligned__(16)]]`.
        if acur.peek_kind() == Some(TokKind::Ident)
            && acur.pos + 1 < acur.limit
            && acur.tokens.kinds[acur.pos + 1] == TokKind::ColonColon
        {
            acur.pos += 2;
        }
        if acur.is_eof() {
            return Ok(());
        }
        let raw_name = acur.peek_text();
        let canon = Self::normalize_attr_ident(raw_name);
        acur.advance();
        match canon {
            "global" => out.cuda.global = true,
            "device" => out.cuda.device = true,
            "host" => out.cuda.host = true,
            "shared" => out.cuda.shared = true,
            "constant" => out.cuda.constant = true,
            "launch_bounds" => {
                out.cuda.launch_bounds =
                    Some(Box::new(self.parse_launch_bounds_args(acur, known_tps)?));
            }
            "packed" => {
                out.is_packed = true;
                if acur.peek_kind() == Some(TokKind::LParen) {
                    let close = acur.dyck.match_idx[acur.pos] as usize;
                    acur.pos = close + 1;
                }
            }
            "aligned" => {
                if acur.peek_kind() == Some(TokKind::LParen) {
                    let lp = acur.pos;
                    let rp = acur.dyck.match_idx[lp] as usize;
                    acur.pos = rp + 1;
                    if lp + 1 == rp {
                        out.align_specs.push(CxxAlignSpec::DefaultGnu);
                    } else {
                        let mut ecur = acur.sub_cursor(lp + 1, rp);
                        let e = self.parse_expr(&mut ecur, known_tps)?;
                        out.align_specs.push(CxxAlignSpec::Expr(e));
                    }
                } else {
                    out.align_specs.push(CxxAlignSpec::DefaultGnu);
                }
            }
            "vector_size" => {
                if acur.peek_kind() != Some(TokKind::LParen) {
                    return Err("`vector_size` attribute requires `(bytes)` argument".to_string());
                }
                let lp = acur.pos;
                let rp = acur.dyck.match_idx[lp] as usize;
                acur.pos = rp + 1;
                if lp + 1 == rp {
                    return Err("`vector_size` attribute requires a byte size argument".to_string());
                }
                let mut vcur = acur.sub_cursor(lp + 1, rp);
                let bytes_expr = self.parse_expr(&mut vcur, known_tps)?;
                out.vector_bytes = Some(bytes_expr);
            }
            _ => {
                if acur.peek_kind() == Some(TokKind::LParen) {
                    let close = acur.dyck.match_idx[acur.pos] as usize;
                    acur.pos = close + 1;
                }
            }
        }
        while !acur.is_eof() && acur.peek_kind() != Some(TokKind::Comma) {
            if matches!(
                acur.peek_kind(),
                Some(TokKind::LParen | TokKind::LBracket | TokKind::LBrace)
            ) {
                let close = acur.dyck.match_idx[acur.pos] as usize;
                acur.pos = close + 1;
            } else {
                acur.advance();
            }
        }
        let _ = acur.eat_kind(TokKind::Comma);
        Ok(())
    }

    /// Parse and consume a sequence of GNU `__attribute__((...))`, C++11/17/23 `[[...]]`,
    /// `alignas(...)`, C11 `_Alignas(...)`, `__extension__`, `__restrict__`, and (when
    /// `allow_asm_label` is true) `__asm__(...)` annotations, returning any layout/SIMD attributes.
    pub(super) fn parse_cxx_attrs(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        allow_asm_label: bool,
    ) -> Result<CxxParsedAttrs, String> {
        let mut out = CxxParsedAttrs::default();
        while !cur.is_eof() && !cur.split_shr {
            // 1. C++11/17/23 `[[ ... ]]`
            if cur.pos + 1 < cur.limit
                && cur.tokens.kinds[cur.pos] == TokKind::LBracket
                && cur.tokens.kinds[cur.pos + 1] == TokKind::LBracket
            {
                let outer_rb = cur.dyck.match_idx[cur.pos] as usize;
                let inner_rb = cur.dyck.match_idx[cur.pos + 1] as usize;
                if outer_rb < cur.limit && inner_rb + 1 == outer_rb {
                    let mut acur = cur.sub_cursor(cur.pos + 2, inner_rb);
                    // Optional C++17 `[[using ns: attr1, attr2]]`
                    if acur.eat_word("using")
                        && acur.peek_kind() == Some(TokKind::Ident)
                        && acur.pos + 1 < acur.limit
                        && acur.tokens.kinds[acur.pos + 1] == TokKind::Colon
                    {
                        acur.pos += 2;
                    }
                    while !acur.is_eof() {
                        self.parse_attr_clause_item(&mut acur, known_tps, &mut out)?;
                    }
                    cur.pos = outer_rb + 1;
                    continue;
                }
            }

            // 2. GNU `__attribute__((...))` / `__attribute((...))`
            if (cur.is_word("__attribute__") || cur.is_word("__attribute"))
                && cur.pos + 1 < cur.limit
                && cur.tokens.kinds[cur.pos + 1] == TokKind::LParen
            {
                let outer_lp = cur.pos + 1;
                let outer_rp = cur.dyck.match_idx[outer_lp] as usize;
                if outer_rp < cur.limit {
                    let (body_s, body_e) = if outer_lp + 1 < outer_rp
                        && cur.tokens.kinds[outer_lp + 1] == TokKind::LParen
                        && cur.dyck.match_idx[outer_lp + 1] as usize == outer_rp - 1
                    {
                        (outer_lp + 2, outer_rp - 1)
                    } else {
                        (outer_lp + 1, outer_rp)
                    };
                    let mut acur = cur.sub_cursor(body_s, body_e);
                    while !acur.is_eof() {
                        self.parse_attr_clause_item(&mut acur, known_tps, &mut out)?;
                    }
                    cur.pos = outer_rp + 1;
                    continue;
                }
            }

            // 3. C++11/17 `alignas(...)` / C11 `_Alignas(...)` / `__alignas(...)`
            if (cur.is_word("alignas") || cur.is_word("_Alignas") || cur.is_word("__alignas"))
                && cur.pos + 1 < cur.limit
                && cur.tokens.kinds[cur.pos + 1] == TokKind::LParen
            {
                let lp = cur.pos + 1;
                let rp = cur.dyck.match_idx[lp] as usize;
                if rp < cur.limit {
                    if lp + 1 == rp {
                        return Err("`alignas()` requires a type or constant expression".to_string());
                    }
                    let has_pack_dots = rp >= lp + 4
                        && cur.tokens.kinds[rp - 3] == TokKind::Dot
                        && cur.tokens.kinds[rp - 2] == TokKind::Dot
                        && cur.tokens.kinds[rp - 1] == TokKind::Dot
                        && cur.tokens.offsets[rp - 2] == cur.tokens.offsets[rp - 3] + 1
                        && cur.tokens.offsets[rp - 1] == cur.tokens.offsets[rp - 3] + 2;
                    let inner_end = if has_pack_dots { rp - 3 } else { rp };
                    let mut icur = cur.sub_cursor(lp + 1, inner_end);
                    let saved = icur;
                    let spec = if !matches!(icur.peek_text(), "__alignof__" | "__alignof" | "alignof" | "sizeof")
                        && let Ok(ty) = self.parse_type_expr(&mut icur, known_tps)
                        && icur.is_eof()
                        && self.is_plausible_decl_type(&ty, known_tps, false)
                    {
                        if has_pack_dots {
                            CxxAlignSpec::PackType(ty)
                        } else if let CxxTypeExpr::PackExpand(inner_ty) = ty {
                            CxxAlignSpec::PackType(*inner_ty)
                        } else {
                            CxxAlignSpec::Type(ty)
                        }
                    } else {
                        icur = saved;
                        let expr = self.parse_expr(&mut icur, known_tps)?;
                        if !icur.is_eof() {
                            return Err(format!(
                                "unexpected trailing token `{}` inside `alignas(...)`",
                                icur.peek_text()
                            ));
                        }
                        if has_pack_dots {
                            CxxAlignSpec::PackExpr(expr)
                        } else {
                            CxxAlignSpec::Expr(expr)
                        }
                    };
                    out.align_specs.push(spec);
                    cur.pos = rp + 1;
                    continue;
                }
            }

            // 4. Optional declarator asm label `__asm__("...")` / `__asm("...")`
            if allow_asm_label
                && (cur.is_word("__asm__") || cur.is_word("__asm"))
                && cur.pos + 1 < cur.limit
                && cur.tokens.kinds[cur.pos + 1] == TokKind::LParen
            {
                let close = cur.dyck.match_idx[cur.pos + 1] as usize;
                if close < cur.limit {
                    cur.pos = close + 1;
                    continue;
                }
            }

            if cur.eat_marker_attribute() {
                continue;
            }
            break;
        }
        Ok(out)
    }

    pub(super) fn parse_param_list(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<Vec<CxxParamDecl>, String> {
        Ok(self.parse_param_list_ext(cur, known_tps)?.0)
    }

    pub(super) fn parse_param_list_ext(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<(Vec<CxxParamDecl>, bool), String> {
        self.parse_parameters(cur, known_tps, false)
    }

    pub(super) fn parse_parameters(
        &mut self, cur: &mut TokCursor<'_>, known_tps: &[String], require_all: bool,
    ) -> Result<(Vec<CxxParamDecl>, bool), String> {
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
            return Ok((Vec::new(), false));
        }

        let mut pcur = cur.sub_cursor(lparen + 1, rparen);
        let mut params = Vec::new();
        let mut is_c_variadic = false;
        while !pcur.is_eof() {
            pcur.skip_attributes();
            if pcur.eat_ellipsis() {
                is_c_variadic = true;
                break;
            }
            let mut quals = self.parse_decl_quals(&mut pcur, known_tps)?;
            let base = self.parse_spec_type(&mut pcur, known_tps, &mut quals, true)?;
            let base = Self::wrap_type_with_attrs(base, quals.attrs);
            let (mut ty, opt_name, mut is_pack) =
                self.apply_declarator_ops(base, &mut pcur, known_tps, true)?;
            if let CxxTypeExpr::PackExpand(inner) = ty {
                ty = *inner;
                is_pack = true;
            } else if !is_pack && pcur.is_ellipsis() {
                if Self::type_expr_mentions_any_name(&ty, known_tps) {
                    pcur.eat_ellipsis();
                    is_pack = true;
                } else {
                    pcur.eat_ellipsis();
                    is_c_variadic = true;
                }
            }
            ty = match ty {
                CxxTypeExpr::Array(elem, _) => CxxTypeExpr::Ptr(elem),
                f @ CxxTypeExpr::Function { .. } => CxxTypeExpr::Ptr(Box::new(f)),
                other => other,
            };
            let name = opt_name.unwrap_or_else(|| format!("__arg_{}", params.len()));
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
            if is_c_variadic {
                break;
            }
            if pcur.eat_ellipsis() {
                is_c_variadic = true;
                break;
            }
            if !pcur.eat_kind(TokKind::Comma) {
                break;
            }
        }
        if require_all && !pcur.is_eof() {
            return Err("unexpected tokens in function parameter list".into());
        }
        Ok((params, is_c_variadic))
    }

    pub(super) fn type_expr_mentions_any_name(ty: &CxxTypeExpr, names: &[String]) -> bool {
        match ty {
            CxxTypeExpr::Builtin(_) | CxxTypeExpr::Auto | CxxTypeExpr::DecltypeAuto => false,
            CxxTypeExpr::AutoConstrained(qn) | CxxTypeExpr::Named(qn) => {
                if let Some(s) = qn.as_single_ident()
                    && names.iter().any(|n| n == s)
                {
                    return true;
                }
                qn.segments.iter().any(|(seg, ta)| {
                    names.iter().any(|n| n == seg)
                        || ta.as_ref().is_some_and(|list| {
                            list.iter().any(|a| match a {
                                CxxTemplateArgExpr::Type(t) => {
                                    Self::type_expr_mentions_any_name(t, names)
                                }
                                CxxTemplateArgExpr::PackExpand(inner) => match inner.as_ref() {
                                    CxxTemplateArgExpr::Type(t) => {
                                        Self::type_expr_mentions_any_name(t, names)
                                    }
                                    _ => true,
                                },
                                CxxTemplateArgExpr::Expr(_) => true,
                            })
                        })
                })
            }
            CxxTypeExpr::Const(i)
            | CxxTypeExpr::Volatile(i)
            | CxxTypeExpr::Ptr(i)
            | CxxTypeExpr::LValueRef(i)
            | CxxTypeExpr::RValueRef(i)
            | CxxTypeExpr::Array(i, _)
            | CxxTypeExpr::PackExpand(i)
            | CxxTypeExpr::UnderlyingType(i)
            | CxxTypeExpr::TypeTransform { arg: i, .. }
            | CxxTypeExpr::VectorBytes { elem: i, .. }
            | CxxTypeExpr::Attributed { inner: i, .. } => {
                Self::type_expr_mentions_any_name(i, names)
            }
            CxxTypeExpr::MemberPtr {
                class_ty,
                member_ty,
            } => {
                Self::type_expr_mentions_any_name(class_ty, names)
                    || Self::type_expr_mentions_any_name(member_ty, names)
            }
            CxxTypeExpr::Function { ret, params, .. } => {
                Self::type_expr_mentions_any_name(ret, names)
                    || params
                        .iter()
                        .any(|p| Self::type_expr_mentions_any_name(p, names))
            }
            CxxTypeExpr::Decltype { .. } => true,
        }
    }

    // --- Type, Pointer-to-Member, Function-Declarator & Qualified Name Parsing ---

    pub(super) fn parse_type_expr(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxTypeExpr, String> {
        let (ty, _, _) = self.parse_declarator_type_and_name(cur, known_tps, false)?;
        Ok(ty)
    }

    /// Parse `conversion-type-id` in `operator T() const` (`[class.conv.fct]/1`).
    pub(super) fn parse_conversion_type_id(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxTypeExpr, String> {
        let mut base = self.parse_base_type_spec(cur, known_tps)?;
        loop {
            cur.skip_attributes();
            if cur.eat_kind(TokKind::Star) {
                base = CxxTypeExpr::Ptr(Box::new(base));
                base = Self::eat_cv_qualifiers(cur, base);
            } else if let Some(cls_qn) = self.try_eat_member_ptr_prefix(cur, known_tps) {
                base = CxxTypeExpr::MemberPtr {
                    class_ty: Box::new(CxxTypeExpr::Named(cls_qn)),
                    member_ty: Box::new(base),
                };
                base = Self::eat_cv_qualifiers(cur, base);
            } else if cur.eat_kind(TokKind::Amp) {
                base = CxxTypeExpr::LValueRef(Box::new(base));
            } else if cur.eat_kind(TokKind::AmpAmp) {
                base = CxxTypeExpr::RValueRef(Box::new(base));
            } else {
                break;
            }
        }
        Ok(base)
    }

    pub(super) fn eat_cv_qualifiers(cur: &mut TokCursor<'_>, mut ty: CxxTypeExpr) -> CxxTypeExpr {
        loop {
            if cur.eat_kind(TokKind::KwConst) {
                ty = CxxTypeExpr::Const(Box::new(ty));
            } else if cur.eat_word("volatile") || cur.eat_word("__volatile__") {
                ty = CxxTypeExpr::Volatile(Box::new(ty));
            } else if cur.eat_word("__restrict__") || cur.eat_word("__restrict") {
                // ignore restrict
            } else {
                break;
            }
        }
        ty
    }

    /// Recognize `<ClassQualName>::*` (e.g. `_Cp::*`, `ns::Foo<T>::*`, `::Bar::*`).
    pub(super) fn try_eat_member_ptr_prefix(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Option<CxxQualName> {
        if !matches!(cur.peek_kind(), Some(TokKind::Ident | TokKind::ColonColon)) {
            return None;
        }
        let mut probe = *cur;
        let global_root = probe.eat_kind(TokKind::ColonColon);
        let mut segments = Vec::new();
        loop {
            let _ = probe.eat_kind(TokKind::KwTemplate);
            // `C::operator <` is a function-id, never a member-pointer prefix.
            if probe.peek_kind() != Some(TokKind::Ident) || probe.is_word("operator") {
                return None;
            }
            let seg = probe.peek_text().to_string();
            probe.advance();
            let targs = if probe.peek_kind() == Some(TokKind::Lt) {
                Some(self.parse_template_arg_list(&mut probe, known_tps).ok()?)
            } else {
                None
            };
            segments.push((seg, targs));
            if !probe.eat_kind(TokKind::ColonColon) {
                return None;
            }
            if probe.eat_kind(TokKind::Star) {
                *cur = probe;
                return Some(CxxQualName {
                    global_root,
                    segments,
                });
            }
        }
    }

    pub(super) fn parse_base_type_spec(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxTypeExpr, String> {
        let mut q = DeclQuals::default();
        self.parse_spec_modifiers(cur, known_tps, &mut q, false)?;
        let base = self.parse_spec_type(cur, known_tps, &mut q, false)?;
        Ok(Self::wrap_type_with_attrs(base, q.attrs))
    }

    /// Parse one defining type-specifier, never a second user identifier.
    /// The declaration parser has already collected the prefix in `q`.
    pub(super) fn parse_spec_type(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        q: &mut DeclQuals,
        declaration: bool,
    ) -> Result<CxxTypeExpr, String> {
        let _ = cur.eat_kind(TokKind::KwTypename);
        let elaborated_record = matches!(
            cur.peek_kind(),
            Some(TokKind::KwStruct | TokKind::KwClass)
        ) || cur.is_word("union")
            || cur.is_word("enum");
        let can_declare_tag = !cur.is_word("enum");
        let is_union = cur.is_word("union");
        if elaborated_record {
            cur.advance();
            q.attrs.merge(self.parse_cxx_attrs(cur, known_tps, false)?);
        }

        let base = if !elaborated_record && cur.eat_word("auto") {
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
            && cur.is_builtin_call_head()
            && let Some(tf_kind) = TypeTransformKind::from_builtin_name(cur.peek_text())
        {
            cur.advance();
            if cur.peek_kind() != Some(TokKind::LParen) {
                return Err(format!("expected `(` after type-transform `{tf_kind:?}`"));
            }
            let lp = cur.pos;
            let rp = cur.dyck.match_idx[lp] as usize;
            cur.pos = rp + 1;
            let mut ucur = cur.sub_cursor(lp + 1, rp);
            let inner = self.parse_type_expr(&mut ucur, known_tps)?;
            CxxTypeExpr::TypeTransform {
                kind: tf_kind,
                arg: Box::new(inner),
            }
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
            if dcur.eat_word("auto") && dcur.is_eof() {
                CxxTypeExpr::DecltypeAuto
            } else {
                let is_paren_wrapper = lp + 1 < rp
                    && cur.tokens.kinds[lp + 1] == TokKind::LParen
                    && (cur.dyck.match_idx[lp + 1] as usize) == rp - 1;
                let inner_e = self.parse_expr(&mut dcur, known_tps)?;
                let is_parenthesized_id = is_paren_wrapper
                    && matches!(
                        inner_e,
                        CxxExpr::Name(_) | CxxExpr::Member { .. } | CxxExpr::This
                    );
                CxxTypeExpr::Decltype {
                    expr: Box::new(inner_e),
                    is_parenthesized_id,
                }
            }
        } else if !elaborated_record
            && cur.next_kind() == Some(TokKind::LParen)
            && (cur.eat_word("__typeof__") || cur.eat_word("__typeof") || cur.eat_word("typeof"))
        {
            // GNU `__typeof__(type)` / `__typeof__(expr)`: the operand's type with any
            // reference removed (`remove_reference_t<decltype((expr))>`).
            let lp = cur.pos;
            let rp = cur.dyck.match_idx[lp] as usize;
            cur.pos = rp + 1;
            let mut tcur = cur.sub_cursor(lp + 1, rp);
            let operand_is_type = self.is_builtin_type_start(&tcur)
                || matches!(
                    tcur.peek_kind(),
                    Some(TokKind::KwConst | TokKind::KwStruct | TokKind::KwClass | TokKind::KwTypename)
                );
            let arg = if operand_is_type {
                self.parse_type_expr(&mut tcur, known_tps)?
            } else {
                let e = self.parse_expr(&mut tcur, known_tps)?;
                CxxTypeExpr::Decltype {
                    expr: Box::new(e),
                    is_parenthesized_id: true,
                }
            };
            if !tcur.is_eof() {
                return Err("unsupported operand of `__typeof__`".to_string());
            }
            CxxTypeExpr::TypeTransform {
                kind: TypeTransformKind::RemoveReference,
                arg: Box::new(arg),
            }
        } else if !elaborated_record && self.is_builtin_type_start(cur) {
            CxxTypeExpr::Builtin(self.parse_builtin_words(cur, known_tps, Some(q), declaration)?)
        } else {
            let qname = self.parse_qual_name_in_type(cur, known_tps)?;
            if elaborated_record && can_declare_tag
                && let Some(tag) = qname.as_single_ident()
                && self.known_type_names.insert(tag.to_string())
            {
                // [dcl.type.elab] `struct opaque *p` may be the first
                // declaration of `opaque` in the enclosing namespace.
                self.pending_nested_classes.push(CxxClassAst::forward(
                    &self.current_ns, tag.to_string(), is_union, false, Vec::new(), None,
                ));
            }
            if !elaborated_record && cur.eat_word("auto") {
                CxxTypeExpr::AutoConstrained(qname)
            } else {
                CxxTypeExpr::Named(qname)
            }
        };

        self.finish_decl_specifiers(cur, known_tps, q, declaration, base)
    }

    pub(super) fn finish_decl_specifiers(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        q: &mut DeclQuals,
        declaration: bool,
        mut base: CxxTypeExpr,
    ) -> Result<CxxTypeExpr, String> {
        self.parse_spec_modifiers(cur, known_tps, q, declaration)?;
        if q.is_volatile {
            base = CxxTypeExpr::Volatile(Box::new(base));
        }
        if q.is_const {
            base = CxxTypeExpr::Const(Box::new(base));
        }
        Ok(base)
    }

    pub(super) fn parse_declarator_type_and_name(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        allow_name: bool,
    ) -> Result<(CxxTypeExpr, Option<String>, bool), String> {
        let base = self.parse_base_type_spec(cur, known_tps)?;
        self.apply_declarator_ops(base, cur, known_tps, allow_name)
    }

    pub(super) fn apply_declarator_ops(
        &mut self,
        mut base: CxxTypeExpr,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        allow_name: bool,
    ) -> Result<(CxxTypeExpr, Option<String>, bool), String> {
        let mut mid_attrs = CxxParsedAttrs::default();
        loop {
            mid_attrs.merge(self.parse_cxx_attrs(cur, known_tps, false)?);
            if cur.eat_kind(TokKind::Star) {
                base = Self::wrap_type_with_attrs(base, std::mem::take(&mut mid_attrs));
                base = CxxTypeExpr::Ptr(Box::new(base));
                base = Self::eat_cv_qualifiers(cur, base);
            } else if let Some(cls_qn) = self.try_eat_member_ptr_prefix(cur, known_tps) {
                base = Self::wrap_type_with_attrs(base, std::mem::take(&mut mid_attrs));
                base = CxxTypeExpr::MemberPtr {
                    class_ty: Box::new(CxxTypeExpr::Named(cls_qn)),
                    member_ty: Box::new(base),
                };
                base = Self::eat_cv_qualifiers(cur, base);
            } else if cur.eat_kind(TokKind::Amp) {
                base = Self::wrap_type_with_attrs(base, std::mem::take(&mut mid_attrs));
                base = CxxTypeExpr::LValueRef(Box::new(base));
                base = Self::eat_cv_qualifiers(cur, base);
            } else if cur.eat_kind(TokKind::AmpAmp) {
                base = Self::wrap_type_with_attrs(base, std::mem::take(&mut mid_attrs));
                base = CxxTypeExpr::RValueRef(Box::new(base));
                base = Self::eat_cv_qualifiers(cur, base);
            } else {
                break;
            }
        }

        mid_attrs.merge(self.parse_cxx_attrs(cur, known_tps, false)?);
        base = Self::wrap_type_with_attrs(base, mid_attrs);

        if cur.peek_kind() == Some(TokKind::LParen)
            && self.looks_like_paren_inner_declarator(cur, known_tps)
        {
            let saved = *cur;
            let outer_base = base.clone();
            let lp = cur.pos;
            let rp = cur.dyck.match_idx[lp] as usize;
            cur.pos = rp + 1;
            base = self.parse_postfix_type_suffixes(base, cur, known_tps, true)?;
            let mut icur = cur.sub_cursor(lp + 1, rp);
            match self.apply_declarator_ops(base, &mut icur, known_tps, allow_name) {
                Ok(res) if icur.is_eof() => return Ok(res),
                _ => {
                    // `f(*p, q)` (a call) or a named declarator where only a type-id is allowed:
                    // not a parenthesized declarator, so leave the `(` for the caller.
                    *cur = saved;
                    return Ok((outer_base, None, false));
                }
            }
        }

        let mut is_pack = false;
        if cur.eat_ellipsis() {
            if allow_name {
                is_pack = true;
            } else {
                base = CxxTypeExpr::PackExpand(Box::new(base));
            }
        }

        let pre_name_attrs = self.parse_cxx_attrs(cur, known_tps, false)?;
        base = Self::wrap_type_with_attrs(base, pre_name_attrs);
        let decl_name = if allow_name
            && cur.peek_kind() == Some(TokKind::Ident)
            && !cur.is_word("const")
            && !cur.is_word("volatile")
            && !cur.is_word("noexcept")
            && !cur.is_word("requires")
            && !cur.is_word("override")
            && !cur.is_word("final")
        {
            Some(self.expect_ident(cur)?)
        } else {
            None
        };

        let allow_bare_fn = !allow_name && decl_name.is_none();
        base = self.parse_postfix_type_suffixes(base, cur, known_tps, allow_bare_fn)?;

        if !allow_name {
            let tail_attrs = self.parse_cxx_attrs(cur, known_tps, false)?;
            base = Self::wrap_type_with_attrs(base, tail_attrs);
            if cur.eat_ellipsis() {
                base = CxxTypeExpr::PackExpand(Box::new(base));
            }
        }

        Ok((base, decl_name, is_pack))
    }

    fn looks_like_paren_inner_declarator(
        &mut self,
        cur: &TokCursor<'_>,
        known_tps: &[String],
    ) -> bool {
        let lp = cur.pos;
        let rp = cur.dyck.match_idx[lp] as usize;
        if lp + 1 >= rp {
            return false;
        }
        let mut icur = cur.sub_cursor(lp + 1, rp);
        icur.skip_attributes();
        matches!(
            icur.peek_kind(),
            Some(TokKind::Star | TokKind::Amp | TokKind::AmpAmp)
        ) || self.try_eat_member_ptr_prefix(&mut icur, known_tps).is_some()
    }

    fn parse_postfix_type_suffixes(
        &mut self,
        mut base: CxxTypeExpr,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        allow_fn_suffix: bool,
    ) -> Result<CxxTypeExpr, String> {
        loop {
            if allow_fn_suffix {
                let s_attrs = self.parse_cxx_attrs(cur, known_tps, false)?;
                base = Self::wrap_type_with_attrs(base, s_attrs);
            }
            if cur.peek_kind() == Some(TokKind::LBracket)
                && !(cur.pos + 1 < cur.limit
                    && cur.tokens.kinds[cur.pos + 1] == TokKind::LBracket)
            {
                let mut dims = Vec::new();
                while cur.peek_kind() == Some(TokKind::LBracket)
                    && !(cur.pos + 1 < cur.limit
                        && cur.tokens.kinds[cur.pos + 1] == TokKind::LBracket)
                {
                    let lb = cur.pos;
                    let rb = cur.dyck.match_idx[lb] as usize;
                    let len_e = if lb + 1 < rb {
                        let mut lc = cur.sub_cursor(lb + 1, rb);
                        Some(Box::new(self.parse_expr(&mut lc, known_tps)?))
                    } else {
                        None
                    };
                    cur.pos = rb + 1;
                    dims.push(len_e);
                }
                for d in dims.into_iter().rev() {
                    base = CxxTypeExpr::Array(Box::new(base), d);
                }
            } else if allow_fn_suffix && cur.peek_kind() == Some(TokKind::LParen) {
                let saved = *cur;
                if let Ok(fn_ty) = self.try_parse_fn_type_suffix(base.clone(), cur, known_tps) {
                    base = fn_ty;
                } else {
                    *cur = saved;
                    break;
                }
            } else {
                break;
            }
        }
        Ok(base)
    }

    fn is_dependent_member_without_typename(ty: &CxxTypeExpr, known_tps: &[String]) -> bool {
        match ty {
            CxxTypeExpr::Const(i)
            | CxxTypeExpr::Volatile(i)
            | CxxTypeExpr::Ptr(i)
            | CxxTypeExpr::LValueRef(i)
            | CxxTypeExpr::RValueRef(i)
            | CxxTypeExpr::PackExpand(i)
            | CxxTypeExpr::VectorBytes { elem: i, .. }
            | CxxTypeExpr::Attributed { inner: i, .. } => {
                Self::is_dependent_member_without_typename(i, known_tps)
            }
            CxxTypeExpr::Named(qn) => {
                qn.segments.len() >= 2
                    && !qn.global_root
                    && qn.segments[0].1.is_none()
                    && known_tps.iter().any(|tp| *tp == qn.segments[0].0)
            }
            _ => false,
        }
    }

    pub(super) fn parse_fn_type_suffix_for_typedef(
        &mut self,
        ret_ty: CxxTypeExpr,
        cur: &mut TokCursor<'_>,
    ) -> Result<CxxTypeExpr, String> {
        self.try_parse_fn_type_suffix(ret_ty, cur, &[])
    }

    fn try_parse_fn_type_suffix(
        &mut self,
        ret_ty: CxxTypeExpr,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
    ) -> Result<CxxTypeExpr, String> {
        let lp = cur.pos;
        let rp = cur.dyck.match_idx[lp] as usize;
        cur.pos = rp + 1;

        let mut params = Vec::new();
        let mut is_variadic = false;
        if !(lp + 1 == rp || (lp + 2 == rp && cur.tokens.kinds[lp + 1] == TokKind::KwVoid)) {
            let mut pcur = cur.sub_cursor(lp + 1, rp);
            while !pcur.is_eof() {
                pcur.skip_attributes();
                if pcur.eat_ellipsis() {
                    is_variadic = true;
                    break;
                }
                let had_typename = pcur.peek_kind() == Some(TokKind::KwTypename);
                let (mut pty, _pname, is_pack) =
                    self.parse_declarator_type_and_name(&mut pcur, known_tps, true)?;
                if !self.is_plausible_decl_type(&pty, known_tps, false) {
                    return Err("not a function parameter type".to_string());
                }
                // `bool(_Bn::value)` is a functional cast, not a function type: a member of a
                // template parameter only names a type when prefixed by `typename`.
                if !had_typename && Self::is_dependent_member_without_typename(&pty, known_tps) {
                    return Err("dependent name is not a type without `typename`".to_string());
                }
                pty = match pty {
                    CxxTypeExpr::Array(elem, _) => CxxTypeExpr::Ptr(elem),
                    f @ CxxTypeExpr::Function { .. } => CxxTypeExpr::Ptr(Box::new(f)),
                    other => other,
                };
                if is_pack {
                    pty = CxxTypeExpr::PackExpand(Box::new(pty));
                } else if pcur.is_ellipsis() {
                    if Self::type_expr_mentions_any_name(&pty, known_tps) {
                        pcur.eat_ellipsis();
                        pty = CxxTypeExpr::PackExpand(Box::new(pty));
                    } else {
                        pcur.eat_ellipsis();
                        is_variadic = true;
                    }
                }
                pcur.skip_attributes();
                if pcur.eat_kind(TokKind::Assign) {
                    let _ = self.parse_expr_prec(&mut pcur, known_tps, 2, false)?;
                }
                params.push(pty);
                if is_variadic {
                    break;
                }
                if pcur.eat_ellipsis() {
                    is_variadic = true;
                    break;
                }
                if pcur.eat_kind(TokKind::Comma) {
                    continue;
                }
                if !pcur.is_eof() {
                    return Err("trailing tokens in function type parameter".to_string());
                }
            }
        }

        let mut is_const = false;
        let mut is_volatile = false;
        let mut ref_qual = FnRefQual::None;
        let mut is_noexcept = false;
        loop {
            cur.skip_attributes();
            if cur.eat_kind(TokKind::KwConst) {
                is_const = true;
            } else if cur.eat_word("volatile") || cur.eat_word("__volatile__") {
                is_volatile = true;
            } else if cur.eat_kind(TokKind::Amp) {
                ref_qual = FnRefQual::LValue;
            } else if cur.eat_kind(TokKind::AmpAmp) {
                ref_qual = FnRefQual::RValue;
            } else if cur.eat_word("noexcept") || cur.eat_word("__noexcept") {
                if cur.peek_kind() == Some(TokKind::LParen) {
                    let nlp = cur.pos;
                    let nrp = cur.dyck.match_idx[nlp] as usize;
                    let inner = cur.sub_cursor(nlp + 1, nrp);
                    is_noexcept = !inner.is_word("false");
                    cur.pos = nrp + 1;
                } else {
                    is_noexcept = true;
                }
            } else {
                break;
            }
        }

        Ok(CxxTypeExpr::Function {
            ret: Box::new(ret_ty),
            params,
            is_variadic,
            is_const,
            is_volatile,
            ref_qual,
            is_noexcept,
        })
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
    pub(super) fn parse_builtin_type(
        &mut self,
        cur: &mut TokCursor<'_>,
    ) -> Result<BuiltinType, String> {
        self.parse_builtin_words(cur, &[], None, false)
    }

    fn parse_builtin_words(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
        mut q: Option<&mut DeclQuals>,
        declaration: bool,
    ) -> Result<BuiltinType, String> {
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
            if let Some(q) = q.as_deref_mut() {
                self.parse_spec_modifiers(cur, known_tps, q, declaration)?;
            }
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
            if matches!(cur.peek_text(), "operator" | "new" | "delete" | "throw") {
                return Err(format!("`{}` cannot appear in a type name", cur.peek_text()));
            }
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
            let explicit_template = cur.eat_kind(TokKind::KwTemplate);
            if cur.is_word("operator") {
                let fname = self.parse_func_or_operator_unqualified_name(cur)?.0;
                let targs = self.try_expr_template_args(cur, &fname, known_tps);
                segments.push((fname, targs));
                break;
            }
            let seg = self.expect_ident(cur)?;
            let dependent = segments.first().is_some_and(|(name, _)| known_tps.contains(name));
            let targs = if cur.peek_kind() == Some(TokKind::Lt)
                && (explicit_template || !dependent || self.known_expr_templates.contains(&seg)
                    || self.known_class_templates.contains(&seg))
            {
                self.try_expr_template_args(cur, &seg, known_tps)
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

    /// The short-name template sets are hints, not lookup: after <iterator>,
    /// `std::distance` is known, but `distance < m.distance` in a member body
    /// is still a comparison. Commit only after parsing a complete template-id.
    pub(super) fn try_expr_template_args(
        &mut self,
        cur: &mut TokCursor<'_>,
        ident: &str,
        known_tps: &[String],
    ) -> Option<Vec<CxxTemplateArgExpr>> {
        if cur.peek_kind() != Some(TokKind::Lt) {
            return None;
        }
        let mut probe = *cur;
        let args = self.parse_template_arg_list(&mut probe, known_tps).ok()?;
        // Valid template-id in an expression is immediately followed by `(`, `{`, `::`, `<<<`,
        // delimiter closers, or boolean/comparison/arithmetic operators on variable templates & concepts!
        if probe.is_eof()
            || self.known_class_templates.contains(ident)
            || self.known_expr_templates.contains(ident)
            || matches!(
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
                        | TokKind::AmpAmp
                        | TokKind::PipePipe
                        | TokKind::EqEq
                        | TokKind::Ne
                        | TokKind::Question
                        | TokKind::Colon
                )
            )
            || probe.can_close_template_gt()
        {
            *cur = probe;
            Some(args)
        } else {
            None
        }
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

        // 1. Unambiguous type start (`int`, `const T&`, `struct Foo`, `auto`, `typename ...`, `__underlying_type(...)`, `__remove_cv(...)`)
        let starts_type = matches!(
            cur.peek_kind(),
            Some(TokKind::KwConst | TokKind::KwStruct | TokKind::KwClass | TokKind::KwTypename)
        ) || cur.is_word("auto")
            || cur.is_word("volatile")
            || cur.is_word("__volatile__")
            || cur.is_word("union")
            || cur.is_word("enum")
            || cur.is_word("__underlying_type")
            || cur.is_word("decltype")
            || cur.is_word("__decltype")
            || cur.is_word("__typeof__")
            || cur.is_word("__typeof")
            || (cur.is_builtin_call_head()
                && TypeTransformKind::from_builtin_name(cur.peek_text()).is_some())
            || self.is_builtin_type_start(cur);

        if starts_type {
            // ISO C++ `[temp.arg]/2`: a template-argument that can be parsed as a valid `type-id`
            // (including function types `int()` / `void(int)`) IS a `type-id`; brace-init `int{4}`
            // or non-type `int(4)` falls back to an NTTP expression!
            let saved = *cur;
            if let Ok(mut ty) = self.parse_type_expr(cur, known_tps)
                && (cur.peek_kind() == Some(TokKind::Comma)
                    || cur.can_close_template_gt()
                    || cur.is_ellipsis())
            {
                if let CxxTypeExpr::PackExpand(inner) = ty {
                    ty = *inner;
                    return Ok(CxxTemplateArgExpr::PackExpand(Box::new(
                        CxxTemplateArgExpr::Type(ty),
                    )));
                }
                return Ok(CxxTemplateArgExpr::Type(ty));
            }
            *cur = saved;
            let expr = self.parse_expr_prec(cur, known_tps, 2, true)?;
            return Ok(CxxTemplateArgExpr::Expr(expr));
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
            && !(cur.is_builtin_call_head()
                && TypeTraitKind::from_builtin_name(cur.peek_text()).is_some())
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

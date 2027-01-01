//! C++17/20 Type Specifier, Qualified Name & Template Argument List Parser.

use crate::itanium_mangle::{BuiltinType, FnRefQual};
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
        Ok(self.parse_param_list_ext(cur, known_tps)?.0)
    }

    pub(super) fn parse_param_list_ext(
        &mut self,
        cur: &mut TokCursor<'_>,
        known_tps: &[String],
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
            let (mut ty, opt_name, mut is_pack) =
                self.parse_declarator_type_and_name(&mut pcur, known_tps, true)?;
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
            | CxxTypeExpr::TypeTransform { arg: i, .. } => {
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

    fn eat_cv_qualifiers(cur: &mut TokCursor<'_>, mut ty: CxxTypeExpr) -> CxxTypeExpr {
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
            if probe.peek_kind() != Some(TokKind::Ident) {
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
        cur.skip_attributes();
        let mut leading_const = false;
        let mut leading_volatile = false;
        loop {
            if cur.eat_kind(TokKind::KwConst) {
                leading_const = true;
            } else if cur.eat_word("volatile") || cur.eat_word("__volatile__") {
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
            CxxTypeExpr::Builtin(self.parse_builtin_type(cur)?)
        } else {
            let qname = self.parse_qual_name_in_type(cur, known_tps)?;
            if !elaborated_record && cur.eat_word("auto") {
                CxxTypeExpr::AutoConstrained(qname)
            } else {
                CxxTypeExpr::Named(qname)
            }
        };

        loop {
            if cur.eat_kind(TokKind::KwConst) {
                leading_const = true;
            } else if cur.eat_word("volatile") || cur.eat_word("__volatile__") {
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
                base = Self::eat_cv_qualifiers(cur, base);
            } else if cur.eat_kind(TokKind::AmpAmp) {
                base = CxxTypeExpr::RValueRef(Box::new(base));
                base = Self::eat_cv_qualifiers(cur, base);
            } else {
                break;
            }
        }

        cur.skip_attributes();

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

        cur.skip_attributes();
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

        if !allow_name && cur.eat_ellipsis() {
            base = CxxTypeExpr::PackExpand(Box::new(base));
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
            cur.skip_attributes();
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
            | CxxTypeExpr::PackExpand(i) => Self::is_dependent_member_without_typename(i, known_tps),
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
        if self.known_class_templates.contains(ident) || self.known_expr_templates.contains(ident) {
            return true;
        }
        let mut probe = *cur;
        if self.parse_template_arg_list(&mut probe, known_tps).is_err() {
            return false;
        }
        // `name<args>` ending the (sub-)expression: `a < b >` cannot end one, so it is a template-id.
        if probe.is_eof() {
            return true;
        }
        // Valid template-id in an expression is immediately followed by `(`, `{`, `::`, `<<<`,
        // delimiter closers, or boolean/comparison/arithmetic operators on variable templates & concepts!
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
                    | TokKind::AmpAmp
                    | TokKind::PipePipe
                    | TokKind::EqEq
                    | TokKind::Ne
                    | TokKind::Question
                    | TokKind::Colon
            )
        ) || probe.can_close_template_gt()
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

//! Preprocessed GNU / glibc C & C++ token-stream normalizer for `gpucc-ir`.
//!
//! `gpucc-ng -E` always emits the raw, untouched [`gpucc_preproc::PreprocOutput::text`].
//! When compiling to `gpucc-ir`, this pass lowers GNU C/C++ header extensions present in real
//! Nixpkgs `glibc.dev` (`<stdint.h>`, `<stddef.h>`, `<stdarg.h>`, `<limits.h>`, `<stdio.h>`,
//! `<stdlib.h>`, ...) into canonical C99 / C++17 source while:
//! - Extracting top-level `asm("...")` module blocks for in-memory assembly by `gpucc-as`;
//! - Recording GNU declaration asm-labels (`int foo(int) __asm__("bar");`, glibc `__REDIRECT`)
//!   for exact ELF symbol renaming on `MirModule`;
//! - Packing C/C++ bitfield storage units according to the LP64 SysV AMD64 / AAPCS64 ABI into
//!   hidden backing fields (preserving exact `sizeof` / `alignof` and rejecting unmasked bitfield
//!   member accesses or non-zero positional initializers);
//! - Lowering GNU `__mode__(...)` integer width attributes (`register_t`) and rejecting unsupported
//!   layout-altering attributes (`packed`, over-`aligned`, `_Alignas`, `#pragma pack`, pinned
//!   local `register ... __asm__("reg")`) with clean diagnostics — NEVER silently miscompiling!

use std::collections::{HashMap, HashSet};

use gpucc_preproc::{PpToken, PpTokenKind, lex_tokens_from_str, render_tokens_to_text};

/// Normalized TU ready for `gpucc-ir`, plus top-level `asm("...")` blocks and symbol asm-labels.
#[derive(Debug, Clone)]
pub struct NormalizedIrSource {
    pub source: String,
    pub top_level_asms: Vec<String>,
    /// Exact C / `extern "C"` linkage symbol renames from GNU `__asm__("target_sym")` labels.
    pub asm_symbol_renames: HashMap<String, String>,
    /// Non-`extern "C"` C++ unqualified function/variable names carrying `__asm__("target_sym")`.
    pub cxx_asm_symbol_renames: Vec<(String, String)>,
}

fn mk_ident(s: &str, space: bool) -> PpToken {
    PpToken::new(PpTokenKind::Ident(s.to_string()), space, false, 1)
}

fn mk_punct(s: &str, space: bool) -> PpToken {
    PpToken::new(PpTokenKind::Punct(s.to_string()), space, false, 1)
}

fn mk_num(s: &str, space: bool) -> PpToken {
    PpToken::new(PpTokenKind::PpNumber(s.to_string()), space, false, 1)
}

fn mk_str_lit(raw_inner: &str, space: bool) -> PpToken {
    let mut lit = String::with_capacity(raw_inner.len() + 4);
    lit.push('"');
    for ch in raw_inner.chars() {
        match ch {
            '\\' => lit.push_str("\\\\"),
            '"' => lit.push_str("\\\""),
            '\n' => lit.push_str("\\n"),
            '\t' => lit.push_str("\\t"),
            '\r' => lit.push_str("\\r"),
            c => lit.push(c),
        }
    }
    lit.push('"');
    PpToken::new(PpTokenKind::StringLit(lit), space, false, 1)
}

fn is_ident(tok: &PpToken, expected: &str) -> bool {
    matches!(&tok.kind, PpTokenKind::Ident(s) if s == expected)
}

fn is_any_asm_kw(tok: &PpToken) -> bool {
    matches!(
        &tok.kind,
        PpTokenKind::Ident(s) if matches!(s.as_str(), "asm" | "__asm" | "__asm__")
    )
}

fn is_any_attr_kw(tok: &PpToken) -> bool {
    matches!(
        &tok.kind,
        PpTokenKind::Ident(s) if matches!(s.as_str(), "__attribute__" | "__attribute")
    )
}

fn is_any_volatile_kw(tok: &PpToken) -> bool {
    matches!(
        &tok.kind,
        PpTokenKind::Ident(s) if matches!(s.as_str(), "volatile" | "__volatile" | "__volatile__")
    )
}

fn is_any_alignof_kw(tok: &PpToken) -> bool {
    matches!(
        &tok.kind,
        PpTokenKind::Ident(s)
            if matches!(s.as_str(), "__alignof__" | "__alignof" | "_Alignof" | "alignof")
    )
}

/// Decode a C string literal token `"..."` into its raw characters.
pub fn decode_c_string_literal(lit: &str) -> String {
    let inner = lit
        .strip_prefix('"')
        .or_else(|| lit.strip_prefix("L\""))
        .or_else(|| lit.strip_prefix("u8\""))
        .or_else(|| lit.strip_prefix("u\""))
        .or_else(|| lit.strip_prefix("U\""))
        .unwrap_or(lit);
    let inner = inner.strip_suffix('"').unwrap_or(inner);
    let mut out = String::with_capacity(inner.len());
    let bytes = inner.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] {
                b'n' => out.push('\n'),
                b't' => out.push('\t'),
                b'r' => out.push('\r'),
                b'\\' => out.push('\\'),
                b'"' => out.push('"'),
                b'\'' => out.push('\''),
                b'0'..=b'7' => {
                    let mut val = (bytes[i] - b'0') as u32;
                    let mut cnt = 1;
                    while cnt < 3 && i + 1 < bytes.len() && (b'0'..=b'7').contains(&bytes[i + 1]) {
                        i += 1;
                        val = (val << 3) | ((bytes[i] - b'0') as u32);
                        cnt += 1;
                    }
                    if let Some(ch) = char::from_u32(val) {
                        out.push(ch);
                    }
                }
                b'x' => {
                    let mut val = 0u32;
                    let mut saw = false;
                    while i + 1 < bytes.len() && bytes[i + 1].is_ascii_hexdigit() {
                        i += 1;
                        saw = true;
                        let d = match bytes[i] {
                            b'0'..=b'9' => bytes[i] - b'0',
                            b'a'..=b'f' => bytes[i] - b'a' + 10,
                            b'A'..=b'F' => bytes[i] - b'A' + 10,
                            _ => 0,
                        };
                        val = (val << 4) | (d as u32);
                    }
                    if saw && let Some(ch) = char::from_u32(val) {
                        out.push(ch);
                    }
                }
                other => out.push(other as char),
            }
        } else {
            let rest = &inner[i..];
            if let Some(ch) = rest.chars().next() {
                out.push(ch);
                i += ch.len_utf8();
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Find the matching closing delimiter (`)`, `}`, `]`) starting at `open_idx`.
fn find_matching_close(
    tokens: &[PpToken],
    open_idx: usize,
    open_p: &str,
    close_p: &str,
) -> Option<usize> {
    if !tokens.get(open_idx)?.is_punct(open_p) {
        return None;
    }
    let mut depth = 0i32;
    for (idx, tok) in tokens.iter().enumerate().skip(open_idx) {
        if tok.is_punct(open_p) {
            depth += 1;
        } else if tok.is_punct(close_p) {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

/// Find the matching opening delimiter (`(`, `{`, `[`) walking backward from `close_idx`.
fn find_matching_open(
    tokens: &[PpToken],
    close_idx: usize,
    open_p: &str,
    close_p: &str,
) -> Option<usize> {
    if !tokens.get(close_idx)?.is_punct(close_p) {
        return None;
    }
    let mut depth = 0i32;
    for idx in (0..=close_idx).rev() {
        if tokens[idx].is_punct(close_p) {
            depth += 1;
        } else if tokens[idx].is_punct(open_p) {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

/// Render preprocessed `.S` assembly tokens preserving line breaks and adjacent assembly syntax
/// (`.text`, `.globl`, `@function`, `#15`, `%rdi`) without inserting C punctuator spaces between
/// `.` and directive names or `#` and immediate numbers.
pub fn render_asm_tokens_to_text(tokens: &[PpToken]) -> String {
    if tokens.is_empty() {
        return String::new();
    }
    let is_word_like =
        |t: &PpToken| matches!(t.kind, PpTokenKind::Ident(_) | PpTokenKind::PpNumber(_));
    let mut out = String::with_capacity(tokens.len() * 5);
    let mut prev: Option<&PpToken> = None;
    for tok in tokens {
        if tok.pragma_line {
            continue;
        }
        if let Some(p) = prev {
            if tok.starts_line || tok.line > p.line {
                out.push('\n');
            } else if tok.leading_space || (is_word_like(p) && is_word_like(tok)) {
                out.push(' ');
            }
        }
        out.push_str(tok.spelling());
        prev = Some(tok);
    }
    out.push('\n');
    out
}

/// Normalize already-preprocessed source text (`.i` / `.ii` / `.cui`) for `gpucc-ir`.
pub fn normalize_text_for_ir(
    raw_text: &str,
    file_label: &str,
    is_cxx: bool,
) -> Result<NormalizedIrSource, String> {
    normalize_text_for_ir_with_arch(raw_text, file_label, is_cxx, cfg!(target_arch = "aarch64"))
}

/// Target-ABI-aware variant of [`normalize_text_for_ir`] (`is_aarch64` selects AAPCS64 vs SysV AMD64 `__builtin_va_list`).
pub fn normalize_text_for_ir_with_arch(
    raw_text: &str,
    file_label: &str,
    is_cxx: bool,
    is_aarch64: bool,
) -> Result<NormalizedIrSource, String> {
    let tokens = lex_tokens_from_str(raw_text, file_label)
        .map_err(|e| format!("lexer error in `{file_label}`: {e}"))?;
    normalize_tokens_for_ir_with_arch(&tokens, is_cxx, is_aarch64)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BraceContext {
    /// `extern "C" { ... }` or C++ `namespace Foo { ... }`.
    ExternCBlock,
    NamespaceBlock,
    /// `struct` / `union` / `class` / `enum` definition body.
    Aggregate { is_system_reserved: bool },
    /// Function body or nested compound statement / initializer block.
    FunctionOrBlock,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GnuModeReplacement {
    Byte1,
    Half2,
    Word4,
    Dword8,
    Float4,
    Float8,
}

#[derive(Debug, Default)]
struct ParsedAttrEffects {
    mode: Option<GnuModeReplacement>,
    keep_vector_size_16: bool,
    /// `packed` was requested.
    packed: bool,
    /// `aligned(N)` with a literal power-of-two `N <= 16` (bare `aligned` is the ABI maximum, 16).
    aligned: Option<u64>,
    /// Preserved declaration/module attributes forwarded in canonical `__attribute__((...))` form to `gpucc-ir`.
    is_weak: bool,
    is_gnu_inline: bool,
    alias_target: Option<String>,
    symvers: Vec<String>,
    visibility: Option<String>,
    ctors: Vec<Option<u16>>,
    dtors: Vec<Option<u16>>,
    /// A layout attribute `gpucc-ir` cannot lower at all (`aligned(64)`, `vector_size(32)`, `mode(TI)`).
    other_layout_hazard: bool,
    layout_hazard: Option<String>,
    hard_error: Option<String>,
}

impl ParsedAttrEffects {
    fn emit_preserved_decl_attr_tokens(
        &self,
        is_cxx: bool,
        after_c_record_kw: bool,
        emit_c_var_align: bool,
    ) -> Vec<PpToken> {
        let mut items: Vec<Vec<PpToken>> = Vec::new();
        if !is_cxx {
            if self.keep_vector_size_16 && self.layout_hazard.is_none() {
                items.push(vec![
                    mk_ident("__vector_size__", false),
                    mk_punct("(", false),
                    mk_num("16", false),
                    mk_punct(")", false),
                ]);
            }
            if emit_c_var_align
                && !after_c_record_kw
                && !self.other_layout_hazard
                && !self.packed
                && let Some(al) = self.aligned
            {
                items.push(vec![
                    mk_ident("__aligned__", false),
                    mk_punct("(", false),
                    mk_num(&al.to_string(), false),
                    mk_punct(")", false),
                ]);
            }
            if self.is_weak {
                items.push(vec![mk_ident("__weak__", false)]);
            }
            if self.is_gnu_inline {
                items.push(vec![mk_ident("__gnu_inline__", false)]);
            }
            if let Some(ref target) = self.alias_target {
                items.push(vec![
                    mk_ident("__alias__", false),
                    mk_punct("(", false),
                    mk_str_lit(target, false),
                    mk_punct(")", false),
                ]);
            }
            for sv in &self.symvers {
                items.push(vec![
                    mk_ident("__symver__", false),
                    mk_punct("(", false),
                    mk_str_lit(sv, false),
                    mk_punct(")", false),
                ]);
            }
            if !after_c_record_kw
                && let Some(ref vis) = self.visibility
            {
                items.push(vec![
                    mk_ident("__visibility__", false),
                    mk_punct("(", false),
                    mk_str_lit(vis, false),
                    mk_punct(")", false),
                ]);
            }
        }
        for &prio_opt in &self.ctors {
            let mut v = vec![mk_ident("__constructor__", false)];
            if let Some(p) = prio_opt {
                v.push(mk_punct("(", false));
                v.push(mk_num(&p.to_string(), false));
                v.push(mk_punct(")", false));
            }
            items.push(v);
        }
        for &prio_opt in &self.dtors {
            let mut v = vec![mk_ident("__destructor__", false)];
            if let Some(p) = prio_opt {
                v.push(mk_punct("(", false));
                v.push(mk_num(&p.to_string(), false));
                v.push(mk_punct(")", false));
            }
            items.push(v);
        }
        if items.is_empty() {
            return Vec::new();
        }
        let mut out = vec![
            mk_ident("__attribute__", true),
            mk_punct("(", false),
            mk_punct("(", false),
        ];
        for (idx, item) in items.into_iter().enumerate() {
            if idx > 0 {
                out.push(mk_punct(",", false));
            }
            out.extend(item);
        }
        out.push(mk_punct(")", false));
        out.push(mk_punct(")", false));
        out
    }
}

fn decode_attr_string_tokens(args: &[PpToken]) -> Option<String> {
    if args.is_empty() {
        return None;
    }
    let mut out = String::new();
    for t in args {
        let PpTokenKind::StringLit(lit) = &t.kind else {
            return None;
        };
        out.push_str(&decode_c_string_literal(lit));
    }
    Some(out)
}

fn strip_attr_underscores(s: &str) -> &str {
    if s.len() > 4 && s.starts_with("__") && s.ends_with("__") {
        &s[2..s.len() - 2]
    } else {
        s
    }
}

fn parse_simple_u64(tokens: &[PpToken]) -> Option<u64> {
    let mut slice = tokens;
    while slice.len() >= 2
        && slice.first().is_some_and(|t| t.is_punct("("))
        && find_matching_close(slice, 0, "(", ")") == Some(slice.len() - 1)
    {
        slice = &slice[1..slice.len() - 1];
    }
    if slice.len() != 1 {
        return None;
    }
    let PpTokenKind::PpNumber(raw) = &slice[0].kind else {
        return None;
    };
    let clean = raw.trim_end_matches(['u', 'U', 'l', 'L']);
    if let Some(hex) = clean.strip_prefix("0x").or_else(|| clean.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        clean.parse::<u64>().ok()
    }
}

/// Inspect tokens inside `__attribute__((...))` or `[[...]]` for layout/ABI effects.
fn analyze_attribute_body(inner: &[PpToken], decl_prefix: &[PpToken]) -> ParsedAttrEffects {
    let mut eff = ParsedAttrEffects::default();
    let mut slice = inner;
    while slice.len() >= 2
        && slice.first().is_some_and(|t| t.is_punct("("))
        && find_matching_close(slice, 0, "(", ")") == Some(slice.len() - 1)
    {
        slice = &slice[1..slice.len() - 1];
    }

    let mut i = 0usize;
    while i < slice.len() {
        if slice[i].is_punct(",") {
            i += 1;
            continue;
        }
        // Handle optional C++/C23 attribute namespace prefix `gnu :: attr`.
        let attr_idx = if i + 2 < slice.len()
            && matches!(slice[i].kind, PpTokenKind::Ident(_))
            && slice[i + 1].is_punct("::")
            && matches!(slice[i + 2].kind, PpTokenKind::Ident(_))
        {
            i + 2
        } else {
            i
        };
        let Some(PpTokenKind::Ident(raw_name)) = slice.get(attr_idx).map(|t| &t.kind) else {
            i += 1;
            continue;
        };
        let canon = strip_attr_underscores(raw_name);
        let mut next_i = attr_idx + 1;
        let args_opt: Option<&[PpToken]> = if next_i < slice.len()
            && slice[next_i].is_punct("(")
            && let Some(rp) = find_matching_close(slice, next_i, "(", ")")
        {
            let sub = &slice[next_i + 1..rp];
            next_i = rp + 1;
            Some(sub)
        } else {
            None
        };

        match canon {
            "packed" => {
                eff.packed = true;
                eff.layout_hazard = Some(
                    "unsupported layout-altering attribute `packed`: `gpucc-ir` does not yet emit unaligned packed aggregate layouts"
                        .to_string(),
                );
            }
            "aligned" => {
                let is_noop_align = match args_opt {
                    None => false, // bare `__attribute__((aligned))` requests max default alignment (16).
                    Some(args) => {
                        if parse_simple_u64(args) == Some(1) {
                            true
                        } else if args.len() >= 4
                            && is_any_alignof_kw(&args[0])
                            && args[1].is_punct("(")
                            && find_matching_close(args, 1, "(", ")") == Some(args.len() - 1)
                        {
                            // `<stddef.h>` `max_align_t`:
                            // `long long __max_align_ll __attribute__((__aligned__(__alignof__(long long))));`
                            decl_prefix.iter().any(|t| {
                                matches!(&t.kind, PpTokenKind::Ident(id) if id.starts_with("__max_align"))
                            })
                        } else {
                            false
                        }
                    }
                };
                if !is_noop_align {
                    match args_opt.map_or(Some(16), parse_simple_u64) {
                        Some(v) if v.is_power_of_two() && v <= 16 => {
                            eff.aligned = Some(eff.aligned.unwrap_or(1).max(v));
                        }
                        _ => eff.other_layout_hazard = true,
                    }
                    eff.layout_hazard = Some(
                        "unsupported layout-altering attribute `aligned`: over-aligned types and objects are not yet supported by `gpucc-ir`"
                            .to_string(),
                    );
                }
            }
            "vector_size" => {
                if args_opt.and_then(parse_simple_u64) == Some(16) {
                    eff.keep_vector_size_16 = true;
                } else {
                    eff.other_layout_hazard = true;
                    eff.layout_hazard = Some(
                        "unsupported SIMD `vector_size` attribute (only 16-byte C SIMD vectors are supported)"
                            .to_string(),
                    );
                }
            }
            "weakref" => {
                eff.hard_error = Some("unsupported symbol `weakref` attribute".to_string());
            }
            "weak" => {
                eff.is_weak = true;
            }
            "gnu_inline" => {
                eff.is_gnu_inline = true;
            }
            "alias" => match args_opt.and_then(decode_attr_string_tokens) {
                Some(t) if !t.is_empty() => eff.alias_target = Some(t),
                _ => {
                    eff.hard_error =
                        Some("`alias` attribute requires a non-empty target symbol string".to_string());
                }
            },
            "symver" => match args_opt.and_then(decode_attr_string_tokens) {
                Some(sv) if sv.contains('@') => eff.symvers.push(sv),
                _ => {
                    eff.hard_error =
                        Some("`symver` attribute requires a `name@VERSION` string".to_string());
                }
            },
            "visibility" => match args_opt.and_then(decode_attr_string_tokens) {
                Some(v) if matches!(v.as_str(), "default" | "hidden" | "protected" | "internal") => {
                    eff.visibility = Some(v);
                }
                _ => {
                    eff.hard_error = Some("invalid `visibility` attribute argument".to_string());
                }
            },
            "constructor" | "destructor" => {
                let prio_res: Result<Option<u16>, String> = match args_opt {
                    None => Ok(None),
                    Some(args) if args.is_empty() => Ok(None),
                    Some(args) => match parse_simple_u64(args) {
                        Some(p) if p <= u16::MAX as u64 => Ok(Some(p as u16)),
                        _ => Err(format!(
                            "`{canon}` attribute priority must be an integer constant in 0..=65535"
                        )),
                    },
                };
                match prio_res {
                    Ok(p) => {
                        if canon == "constructor" {
                            eff.ctors.push(p);
                        } else {
                            eff.dtors.push(p);
                        }
                    }
                    Err(msg) => eff.hard_error = Some(msg),
                }
            }
            "mode" => {
                if let Some(args) = args_opt
                    && args.len() == 1
                    && let PpTokenKind::Ident(mraw) = &args[0].kind
                {
                    match strip_attr_underscores(mraw) {
                        "QI" | "byte" => eff.mode = Some(GnuModeReplacement::Byte1),
                        "HI" => eff.mode = Some(GnuModeReplacement::Half2),
                        "SI" => eff.mode = Some(GnuModeReplacement::Word4),
                        "DI" | "word" | "pointer" => eff.mode = Some(GnuModeReplacement::Dword8),
                        "HF" | "SF" => eff.mode = Some(GnuModeReplacement::Float4),
                        "DF" | "XF" | "TF" | "KF" => eff.mode = Some(GnuModeReplacement::Float8),
                        "TI" => {
                            eff.other_layout_hazard = true;
                            eff.layout_hazard =
                                Some("unsupported 128-bit integer `__mode__(TI)`".to_string());
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }

        i = next_i;
    }

    eff
}

/// Apply a GNU `__attribute__((__mode__(...)))` width override to the base type specifiers of the
/// current declaration in `p1[decl_start..]`.
fn apply_gnu_mode_to_decl(p1: &mut Vec<PpToken>, decl_start: usize, mode: GnuModeReplacement) {
    if decl_start >= p1.len() {
        return;
    }
    let mut depth = 0i32;
    let mut has_unsigned = false;
    let mut has_signed = false;
    let mut width_indices: Vec<usize> = Vec::new();

    for idx in decl_start..p1.len() {
        let t = &p1[idx];
        if t.is_punct("(") || t.is_punct("[") || t.is_punct("{") {
            depth += 1;
        } else if t.is_punct(")") || t.is_punct("]") || t.is_punct("}") {
            depth = (depth - 1).max(0);
        } else if depth == 0
            && let PpTokenKind::Ident(w) = &t.kind
        {
            match w.as_str() {
                "unsigned" => has_unsigned = true,
                "signed" | "__signed" | "__signed__" => has_signed = true,
                "char" | "short" | "int" | "long" | "float" | "double" => {
                    width_indices.push(idx);
                }
                _ => {}
            }
        }
    }

    let Some(&first_w) = width_indices.first() else {
        return;
    };
    let lead_sp = p1[first_w].leading_space;
    // Remove subsequent width tokens (`long long`, `long int`, etc.) in reverse order.
    for &extra in width_indices[1..].iter().rev() {
        p1.remove(extra);
    }

    match mode {
        GnuModeReplacement::Byte1 => {
            if !has_unsigned && !has_signed {
                p1[first_w] = mk_ident("signed", lead_sp);
                p1.insert(first_w + 1, mk_ident("char", true));
            } else {
                p1[first_w] = mk_ident("char", lead_sp);
            }
        }
        GnuModeReplacement::Half2 => {
            p1[first_w] = mk_ident("short", lead_sp);
        }
        GnuModeReplacement::Word4 => {
            p1[first_w] = mk_ident("int", lead_sp);
        }
        GnuModeReplacement::Dword8 => {
            p1[first_w] = mk_ident("long", lead_sp);
        }
        GnuModeReplacement::Float4 => {
            p1[first_w] = mk_ident("float", lead_sp);
        }
        GnuModeReplacement::Float8 => {
            p1[first_w] = mk_ident("double", lead_sp);
        }
    }
}

/// Extract all declared tag or declarator identifiers from a completed `;`-terminated declaration
/// so we can distinguish unused glibc internal `__*` declarations from user declarations.
fn extract_declared_names(decl_tokens: &[PpToken]) -> Vec<String> {
    let mut names = Vec::new();
    let n = decl_tokens.len();
    for idx in 0..n {
        if (is_ident(&decl_tokens[idx], "struct")
            || is_ident(&decl_tokens[idx], "union")
            || is_ident(&decl_tokens[idx], "class"))
            && idx + 1 < n
            && let PpTokenKind::Ident(tag) = &decl_tokens[idx + 1].kind
            && (idx + 2 == n || decl_tokens[idx + 2].is_punct("{") || decl_tokens[idx + 2].is_punct(";"))
        {
            names.push(tag.clone());
        }
    }
    // Also inspect top-level declarator identifier before `;`, `[...]`, `(...)`, or `=`.
    let mut d = 0i32;
    let mut end = n;
    for (idx, t) in decl_tokens.iter().enumerate() {
        if t.is_punct("(") || t.is_punct("[") || t.is_punct("{") {
            d += 1;
        } else if t.is_punct(")") || t.is_punct("]") || t.is_punct("}") {
            d = (d - 1).max(0);
        } else if d == 0 && (t.is_punct("=") || t.is_punct(";")) {
            end = idx;
            break;
        }
    }
    if let Some(dname) = extract_declarator_name(&decl_tokens[..end]) {
        names.push(dname);
    }
    names
}

fn is_system_reserved_ident(name: &str) -> bool {
    name.starts_with("__") || name.starts_with("La_")
}

/// Extract the declared function or variable identifier immediately preceding an `__asm__("...")`
/// label (or `=` / `;`) in a declaration prefix slice `decl`.
fn extract_declarator_name(decl: &[PpToken]) -> Option<String> {
    if decl.is_empty() {
        return None;
    }
    let mut end = decl.len();
    // Skip trailing C++ `noexcept[(...)]`, `throw(...)`, `const`, `volatile`.
    loop {
        if end == 0 {
            return None;
        }
        if decl[end - 1].is_punct(")")
            && let Some(lp) = find_matching_open(decl, end - 1, "(", ")")
            && lp > 0
            && matches!(&decl[lp - 1].kind, PpTokenKind::Ident(kw) if kw == "noexcept" || kw == "throw")
        {
            end = lp - 1;
            continue;
        }
        if matches!(
            &decl[end - 1].kind,
            PpTokenKind::Ident(kw) if matches!(kw.as_str(), "noexcept" | "const" | "volatile" | "__THROW")
        ) {
            end -= 1;
            continue;
        }
        break;
    }
    if end == 0 {
        return None;
    }

    // Strip trailing array dimensions `[N][M]`.
    while end > 0
        && decl[end - 1].is_punct("]")
        && let Some(lb) = find_matching_open(decl, end - 1, "[", "]")
    {
        end = lb;
    }
    if end == 0 {
        return None;
    }

    // Case 1: Function declarator `... fn_name ( params... )` or `... (*fn_name(params...))(ret_params)`.
    if decl[end - 1].is_punct(")")
        && let Some(lp) = find_matching_open(decl, end - 1, "(", ")")
    {
        if lp > 0 {
            if let PpTokenKind::Ident(name) = &decl[lp - 1].kind {
                return Some(name.clone());
            }
            // Parenthesized declarator `(*fn_ptr)` or `(*signal(int, ...))`.
            if decl[lp - 1].is_punct(")")
                && let Some(inner_lp) = find_matching_open(decl, lp - 1, "(", ")")
            {
                return extract_declarator_name(&decl[inner_lp + 1..lp - 1]);
            }
        }
        // `( * var_name )` variable declarator without trailing parameter list.
        for tok in &decl[lp + 1..end - 1] {
            if let PpTokenKind::Ident(name) = &tok.kind
                && !matches!(name.as_str(), "const" | "volatile" | "restrict" | "__restrict" | "__restrict__")
            {
                return Some(name.clone());
            }
        }
    }

    // Case 2: Direct identifier `... var_name`.
    if let PpTokenKind::Ident(name) = &decl[end - 1].kind {
        return Some(name.clone());
    }
    None
}

/// If `tokens[lparen..=rparen]` of a function-level inline `asm(...)` uses GCC symbolic operand
/// names `[dst] "=r"(out)`, rewrite `[name]` -> positional `%0`, `%1`, ... in the template string
/// and drop `[name]` prefixes so `gpucc-ir` lowers them seamlessly.
fn normalize_inline_asm_symbolic_operands(inner: &[PpToken]) -> Result<Vec<PpToken>, String> {
    // 1. Collect leading template string literals.
    let mut pos = 0usize;
    let mut template = String::new();
    let mut first_str_space = false;
    while pos < inner.len() {
        if let PpTokenKind::StringLit(lit) = &inner[pos].kind {
            if pos == 0 {
                first_str_space = inner[pos].leading_space;
            }
            template.push_str(&decode_c_string_literal(lit));
            pos += 1;
        } else {
            break;
        }
    }
    if pos == 0 || pos >= inner.len() {
        return Ok(inner.to_vec());
    }

    // 1b. Split any depth-0 `::` punctuator tokens after the template string into two `:` tokens
    //     so `asm("..." :: [in] "r"(x) : "memory")` and `asm("..." ::: "memory")` normalize cleanly.
    let mut expanded_inner: Vec<PpToken>;
    let inner: &[PpToken] = {
        let mut has_double_colon = false;
        let mut d0 = 0i32;
        for t in inner.iter().skip(pos) {
            if t.is_punct("(") || t.is_punct("[") || t.is_punct("{") {
                d0 += 1;
            } else if t.is_punct(")") || t.is_punct("]") || t.is_punct("}") {
                d0 = (d0 - 1).max(0);
            } else if d0 == 0 && t.is_punct("::") {
                has_double_colon = true;
                break;
            }
        }
        if has_double_colon {
            expanded_inner = Vec::with_capacity(inner.len() + 2);
            expanded_inner.extend_from_slice(&inner[..pos]);
            let mut d = 0i32;
            for t in inner.iter().skip(pos) {
                if t.is_punct("(") || t.is_punct("[") || t.is_punct("{") {
                    d += 1;
                    expanded_inner.push(t.clone());
                } else if t.is_punct(")") || t.is_punct("]") || t.is_punct("}") {
                    d = (d - 1).max(0);
                    expanded_inner.push(t.clone());
                } else if d == 0 && t.is_punct("::") {
                    let mut c1 = t.clone();
                    c1.kind = PpTokenKind::Punct(":".to_string());
                    let mut c2 = c1.clone();
                    c2.leading_space = false;
                    expanded_inner.push(c1);
                    expanded_inner.push(c2);
                } else {
                    expanded_inner.push(t.clone());
                }
            }
            &expanded_inner
        } else {
            inner
        }
    };

    // 2. Scan `: outputs : inputs [: clobbers]` at depth 0 for `[name] "constraint"(expr)`.
    let mut depth = 0i32;
    let mut colon_positions = Vec::new();
    for (idx, t) in inner.iter().enumerate().skip(pos) {
        if t.is_punct("(") || t.is_punct("[") || t.is_punct("{") {
            depth += 1;
        } else if t.is_punct(")") || t.is_punct("]") || t.is_punct("}") {
            depth = (depth - 1).max(0);
        } else if depth == 0 && t.is_punct(":") {
            colon_positions.push(idx);
        }
    }
    if colon_positions.is_empty() {
        return Ok(inner.to_vec());
    }

    let mut sym_names: Vec<(String, usize)> = Vec::new();
    let mut operand_ordinal = 0usize;
    let mut stripped_tail: Vec<PpToken> = Vec::with_capacity(inner.len() - pos);

    for (sec_idx, &cpos) in colon_positions.iter().enumerate() {
        let sec_end = colon_positions
            .get(sec_idx + 1)
            .copied()
            .unwrap_or(inner.len());
        stripped_tail.push(inner[cpos].clone());
        let sec_slice = &inner[cpos + 1..sec_end];

        if sec_idx < 2 && !sec_slice.is_empty() {
            // Split comma-separated operands at depth 0.
            let mut seg_s = 0usize;
            let mut sd = 0i32;
            for k in 0..=sec_slice.len() {
                let at_end = k == sec_slice.len();
                let is_comma = !at_end && sd == 0 && sec_slice[k].is_punct(",");
                if !at_end {
                    if sec_slice[k].is_punct("(")
                        || sec_slice[k].is_punct("[")
                        || sec_slice[k].is_punct("{")
                    {
                        sd += 1;
                    } else if sec_slice[k].is_punct(")")
                        || sec_slice[k].is_punct("]")
                        || sec_slice[k].is_punct("}")
                    {
                        sd = (sd - 1).max(0);
                    }
                }
                if at_end || is_comma {
                    let op_toks = &sec_slice[seg_s..k];
                    if op_toks.len() >= 4
                        && op_toks[0].is_punct("[")
                        && let PpTokenKind::Ident(sname) = &op_toks[1].kind
                        && op_toks[2].is_punct("]")
                    {
                        if sym_names.iter().any(|(existing, _)| existing == sname) {
                            return Err(format!(
                                "duplicate symbolic inline asm operand name `[{sname}]`"
                            ));
                        }
                        sym_names.push((sname.clone(), operand_ordinal));
                        stripped_tail.extend_from_slice(&op_toks[3..]);
                    } else {
                        stripped_tail.extend_from_slice(op_toks);
                    }
                    operand_ordinal += 1;
                    if is_comma {
                        stripped_tail.push(sec_slice[k].clone());
                    }
                    seg_s = k + 1;
                }
            }
        } else {
            stripped_tail.extend_from_slice(sec_slice);
        }
    }

    if sym_names.is_empty() {
        return Ok(inner.to_vec());
    }

    // Rewrite `%[name]` and `%<mod>[name]` inside `template` to `%<idx>` / `%<mod><idx>`.
    let chars: Vec<char> = template.chars().collect();
    let mut new_tmpl = String::with_capacity(template.len());
    let mut ci = 0usize;
    while ci < chars.len() {
        if chars[ci] == '%' {
            if chars.get(ci + 1) == Some(&'%') {
                new_tmpl.push_str("%%");
                ci += 2;
                continue;
            }
            let (mod_ch, bracket_pos) = if chars.get(ci + 1) == Some(&'[') {
                (None, Some(ci + 1))
            } else if chars.get(ci + 1).is_some_and(|c| c.is_ascii_alphabetic())
                && chars.get(ci + 2) == Some(&'[')
            {
                (Some(chars[ci + 1]), Some(ci + 2))
            } else {
                (None, None)
            };
            if let Some(bp) = bracket_pos {
                let Some(rel_close) = chars[bp + 1..].iter().position(|&c| c == ']') else {
                    return Err("unterminated `%[` symbolic operand in inline asm".to_string());
                };
                let name: String = chars[bp + 1..bp + 1 + rel_close].iter().collect();
                let Some(&(_, ord)) = sym_names.iter().find(|(n, _)| n == &name) else {
                    return Err(format!("undefined symbolic inline asm operand `%[{name}]`"));
                };
                new_tmpl.push('%');
                if let Some(m) = mod_ch {
                    new_tmpl.push(m);
                }
                new_tmpl.push_str(&ord.to_string());
                ci = bp + 1 + rel_close + 1;
                continue;
            }
        }
        new_tmpl.push(chars[ci]);
        ci += 1;
    }

    let mut rebuilt = Vec::with_capacity(1 + stripped_tail.len());
    rebuilt.push(mk_str_lit(&new_tmpl, first_str_space));
    rebuilt.extend(stripped_tail);
    Ok(rebuilt)
}

/// Pseudo-member statements understood by `gpucc_ir::c99_ext::parse_aggregate_members`
/// (`__gpucc_<scope>_packed__;` / `__gpucc_<scope>_aligned__(N);`, `scope` = `struct` | `field`).
fn layout_marker_tokens(scope: &str, packed: bool, aligned: Option<u64>) -> Vec<PpToken> {
    let mut v = Vec::new();
    if packed {
        v.push(mk_ident(&format!("__gpucc_{scope}_packed__"), true));
        v.push(mk_punct(";", false));
    }
    if let Some(n) = aligned {
        v.push(mk_ident(&format!("__gpucc_{scope}_aligned__"), true));
        v.push(mk_punct("(", false));
        v.push(mk_num(&n.to_string(), false));
        v.push(mk_punct(")", false));
        v.push(mk_punct(";", false));
    }
    v
}

/// Placement of C `__attribute__((packed))` / `__attribute__((aligned(N)))` (`N <= 16`) onto the
/// aggregate, member or typedef they bind to, as layout markers `gpucc-ir` lays out for real.
/// Every placement this does not recognise stays a hard "unsupported attribute" error.
#[derive(Default)]
struct LayoutAttrPlacer {
    /// Per open `{`: its index in `p1`.
    brace_open_p1: Vec<usize>,
    /// Per open `{`: `true` unless it opens a `struct` / `union` body at file scope.
    brace_not_record: Vec<bool>,
    /// Per open `{`: `Some(enum_kw_p1_idx)` when this `{` opens an `enum` body.
    brace_enum_kw_p1: Vec<Option<usize>>,
    /// Per open `{`: index in `p1` where the member declaration being read starts.
    member_start_p1: Vec<usize>,
    /// `(index of "{", p1.len() just after "}")` of the `struct` / `union` body closed last in the
    /// current declaration.
    last_closed_record: Option<(usize, usize)>,
    /// `(p1 index of `enum` keyword, p1.len() just after "}")` of the `enum` body closed last in
    /// the current declaration (`typedef enum { ... } __attribute__((packed)) ucs_status_t;`).
    last_closed_enum: Option<(usize, usize)>,
    /// Attributes read between `struct` / `union` [Tag] and the body's `{`.
    pending_record: Vec<(bool, Option<u64>)>,
    /// `packed` read between `enum` [Tag] and the body's `{`.
    pending_enum_packed: bool,
    /// Attributes read inside the member declaration being read.
    pending_field: Vec<(bool, Option<u64>)>,
    /// `aligned(N)` read inside a body-less file-scope `typedef`.
    pending_typedef_align: Option<u64>,
    /// The file-scope declaration being read started with `typedef`.
    file_typedef_open: bool,
}

fn enum_packed_attr_tokens() -> Vec<PpToken> {
    vec![
        mk_ident("__attribute__", true),
        mk_punct("(", false),
        mk_punct("(", false),
        mk_ident("__packed__", false),
        mk_punct(")", false),
        mk_punct(")", false),
    ]
}

impl LayoutAttrPlacer {
    /// Try to bind `__attribute__((packed))` onto an `enum` definition (works in both C and C++).
    fn try_place_enum_packed(
        &mut self,
        p1: &mut Vec<PpToken>,
        cur_decl_tokens: &[PpToken],
        paren_depth: i32,
        bracket_depth: i32,
    ) -> Option<Option<(usize, usize)>> {
        if paren_depth != 0 || bracket_depth != 0 {
            return None;
        }
        // 1. Directly after `}` of an `enum` body (or after `Alias` in `typedef enum { ... } Alias __attribute__((packed));`).
        if let Some((enum_kw_idx, after)) = self.last_closed_enum
            && (after == p1.len()
                || (self.file_typedef_open
                    && after + 1 == p1.len()
                    && matches!(p1[after].kind, PpTokenKind::Ident(_))))
        {
            let toks = enum_packed_attr_tokens();
            let len = toks.len();
            let insert_at = enum_kw_idx + 1;
            p1.splice(insert_at..insert_at, toks);
            self.last_closed_enum = Some((enum_kw_idx, after + len));
            return Some(Some((insert_at, len)));
        }
        // 2. Between `enum` [class|struct] [Tag] and `{`.
        let n = cur_decl_tokens.len();
        if n >= 1
            && (is_ident(&cur_decl_tokens[n - 1], "enum")
                || (n >= 2
                    && is_ident(&cur_decl_tokens[n - 2], "enum")
                    && matches!(cur_decl_tokens[n - 1].kind, PpTokenKind::Ident(_)))
                || (n >= 3
                    && is_ident(&cur_decl_tokens[n - 3], "enum")
                    && (is_ident(&cur_decl_tokens[n - 2], "class")
                        || is_ident(&cur_decl_tokens[n - 2], "struct"))
                    && matches!(cur_decl_tokens[n - 1].kind, PpTokenKind::Ident(_))))
        {
            self.pending_enum_packed = true;
            return Some(None);
        }
        None
    }

    /// Try to bind one attribute. `Some(insertion)` when consumed, where `insertion` is the
    /// `(index, count)` of marker tokens spliced into `p1` (if any).
    fn place(
        &mut self,
        packed: bool,
        aligned: Option<u64>,
        p1: &mut Vec<PpToken>,
        cur_decl_tokens: &[PpToken],
        brace_stack: &[BraceContext],
        paren_depth: i32,
        bracket_depth: i32,
    ) -> Option<Option<(usize, usize)>> {
        let record_kw = |t: &PpToken| is_ident(t, "struct") || is_ident(t, "union");
        if paren_depth != 0 || bracket_depth != 0 {
            return None;
        }
        if packed
            && aligned.is_none()
            && let Some(ins) =
                self.try_place_enum_packed(p1, cur_decl_tokens, paren_depth, bracket_depth)
        {
            return Some(ins);
        }
        // 1. Directly after the `}` of a struct/union body (or after `Alias` in `typedef struct { ... } Alias __attribute__((packed));`).
        if let Some((open, after)) = self.last_closed_record
            && (after == p1.len()
                || (packed
                    && self.file_typedef_open
                    && after + 1 == p1.len()
                    && matches!(p1[after].kind, PpTokenKind::Ident(_))))
        {
            let toks = layout_marker_tokens("struct", packed, aligned);
            let len = toks.len();
            p1.splice(open + 1..open + 1, toks);
            self.last_closed_record = Some((open, after + len));
            return Some(Some((open + 1, len)));
        }
        // 2. Between `struct` / `union` [Tag] and `{`: binds to the type being defined.
        let n = cur_decl_tokens.len();
        if n >= 1
            && (record_kw(&cur_decl_tokens[n - 1])
                || (n >= 2
                    && record_kw(&cur_decl_tokens[n - 2])
                    && matches!(cur_decl_tokens[n - 1].kind, PpTokenKind::Ident(_))))
        {
            self.pending_record.push((packed, aligned));
            return Some(None);
        }
        // 3. Inside a member declaration of a struct/union body: binds to that member.
        if matches!(brace_stack.last(), Some(BraceContext::Aggregate { .. }))
            && self.brace_not_record.last() == Some(&false)
        {
            self.pending_field.push((packed, aligned));
            return Some(None);
        }
        // 4. File-scope `typedef ... Name __attribute__((aligned(N)));`: binds to the ALIAS (a
        //    distinct type with alignment `N` whose `sizeof` is unchanged, as in GCC).
        if brace_stack.is_empty()
            && self.file_typedef_open
            && !packed
            && let Some(n) = aligned
        {
            let single_alias_ok = match self.last_closed_record {
                Some((_, after)) => {
                    after + 1 == p1.len() && matches!(p1[after].kind, PpTokenKind::Ident(_))
                }
                None => !cur_decl_tokens
                    .iter()
                    .any(|t| t.is_punct("{") || t.is_punct("(") || t.is_punct(",")),
            };
            if single_alias_ok {
                self.pending_typedef_align = Some(self.pending_typedef_align.unwrap_or(1).max(n));
                return Some(None);
            }
        }
        None
    }
}

/// Normalize `gpucc-preproc` `PpToken` stream into canonical C99 / C++17 text for `gpucc-ir`.
pub fn normalize_tokens_for_ir(
    tokens: &[PpToken],
    is_cxx: bool,
) -> Result<NormalizedIrSource, String> {
    normalize_tokens_for_ir_with_arch(tokens, is_cxx, cfg!(target_arch = "aarch64"))
}

/// Target-ABI-aware variant of [`normalize_tokens_for_ir`].
pub fn normalize_tokens_for_ir_with_arch(
    tokens: &[PpToken],
    is_cxx: bool,
    is_aarch64: bool,
) -> Result<NormalizedIrSource, String> {
    let mut p1: Vec<PpToken> = Vec::with_capacity(tokens.len());
    let mut top_level_asms: Vec<String> = Vec::new();
    let mut asm_symbol_renames: HashMap<String, String> = HashMap::new();
    let mut cxx_asm_symbol_renames: Vec<(String, String)> = Vec::new();
    let mut tainted_layout_idents: HashMap<String, String> = HashMap::new();
    let mut placer = LayoutAttrPlacer::default();
    let mut uses_int128 = false;

    let mut brace_stack: Vec<BraceContext> = Vec::new();
    let mut paren_depth = 0i32;
    let mut bracket_depth = 0i32;
    let mut cuda_lll_depth = 0u32;

    // Tokens accumulated in the current statement/declaration at the active brace level.
    let mut cur_decl_tokens: Vec<PpToken> = Vec::new();
    let mut decl_p1_start: usize = 0;
    let mut cur_decl_hazard: Option<String> = None;
    let mut cur_stmt_saw_register = false;
    let mut cur_stmt_starts_with_extern = false;
    let mut extern_c_single_decl = false;

    let mut i = 0usize;
    let n = tokens.len();
    while i < n {
        let tok = &tokens[i];

        // Inspect `#pragma ...` lines before dropping them so `#pragma pack(1)` is diagnosed!
        if tok.pragma_line {
            let line_start = i;
            i += 1;
            while i < n && tokens[i].pragma_line && !tokens[i].starts_line {
                i += 1;
            }
            let pline = &tokens[line_start..i];
            // Form: `#` `pragma` `pack` `(` ... `)`
            if pline.len() >= 5
                && pline[0].is_punct("#")
                && is_ident(&pline[1], "pragma")
                && is_ident(&pline[2], "pack")
                && pline[3].is_punct("(")
                && let Some(rp) = find_matching_close(pline, 3, "(", ")")
            {
                let args = &pline[4..rp];
                let benign_reset = args.is_empty()
                    || (args.len() == 1 && is_ident(&args[0], "pop"));
                if !benign_reset {
                    return Err(
                        "unsupported `#pragma pack(...)`: `gpucc-ir` does not yet emit packed aggregate layouts"
                            .to_string(),
                    );
                }
            }
            continue;
        }

        // Re-fuse CUDA `<<<` / `>>>` triple-chevron kernel launch delimiters.
        if tok.is_punct("<<")
            && i + 1 < n
            && tokens[i + 1].is_punct("<")
            && !tokens[i + 1].leading_space
        {
            let fused = PpToken::new(
                PpTokenKind::Punct("<<<".to_string()),
                tok.leading_space,
                tok.starts_line,
                tok.line,
            );
            cur_decl_tokens.push(fused.clone());
            p1.push(fused);
            cuda_lll_depth += 1;
            i += 2;
            continue;
        }
        if cuda_lll_depth > 0
            && tok.is_punct(">>")
            && i + 1 < n
            && tokens[i + 1].is_punct(">")
            && !tokens[i + 1].leading_space
        {
            let fused = PpToken::new(
                PpTokenKind::Punct(">>>".to_string()),
                tok.leading_space,
                tok.starts_line,
                tok.line,
            );
            cur_decl_tokens.push(fused.clone());
            p1.push(fused);
            cuda_lll_depth -= 1;
            i += 2;
            continue;
        }

        // Inspect & strip GNU `__attribute__((...))` / `__attribute((...))`.
        if is_any_attr_kw(tok)
            && i + 1 < n
            && tokens[i + 1].is_punct("(")
            && let Some(close) = find_matching_close(tokens, i + 1, "(", ")")
        {
            let mut eff = analyze_attribute_body(&tokens[i + 2..close], &cur_decl_tokens);
            if eff.keep_vector_size_16 && is_cxx && eff.layout_hazard.is_none() {
                eff.keep_vector_size_16 = false;
                eff.layout_hazard = Some(
                    "unsupported C++ SIMD `vector_size` attribute (currently supported in C mode)"
                        .to_string(),
                );
            }
            if let Some(err) = eff.hard_error {
                return Err(err);
            }
            if let Some(mode) = eff.mode {
                apply_gnu_mode_to_decl(&mut p1, decl_p1_start, mode);
            }
            let after_c_record_kw = !is_cxx
                && cur_decl_tokens
                    .last()
                    .is_some_and(|t| is_ident(t, "struct") || is_ident(t, "union"));
            let mut layout_placed = false;
            if is_cxx
                && !eff.other_layout_hazard
                && eff.packed
                && eff.aligned.is_none()
                && let Some(inserted) = placer.try_place_enum_packed(
                    &mut p1,
                    &cur_decl_tokens,
                    paren_depth,
                    bracket_depth,
                )
            {
                if let Some((at, len)) = inserted
                    && decl_p1_start >= at
                {
                    decl_p1_start += len;
                }
                layout_placed = true;
            } else if !is_cxx
                && !eff.other_layout_hazard
                && (eff.packed || eff.aligned.is_some())
                && let Some(inserted) = placer.place(
                    eff.packed,
                    eff.aligned,
                    &mut p1,
                    &cur_decl_tokens,
                    &brace_stack,
                    paren_depth,
                    bracket_depth,
                )
            {
                if let Some((at, len)) = inserted
                    && decl_p1_start >= at
                {
                    decl_p1_start += len;
                }
                layout_placed = true;
            }
            let c_var_align_ok = !is_cxx
                && !layout_placed
                && !after_c_record_kw
                && !eff.other_layout_hazard
                && !eff.packed
                && eff.aligned.is_some()
                && !placer.file_typedef_open
                && !matches!(brace_stack.last(), Some(BraceContext::Aggregate { .. }));
            for vt in eff.emit_preserved_decl_attr_tokens(is_cxx, after_c_record_kw, c_var_align_ok) {
                cur_decl_tokens.push(vt.clone());
                p1.push(vt);
            }
            if !layout_placed
                && !c_var_align_ok
                && let Some(haz) = eff.layout_hazard
                && cur_decl_hazard.is_none()
            {
                cur_decl_hazard = Some(haz);
            }
            i = close + 1;
            continue;
        }

        // Inspect & strip C23 / C++11 `[[ ... ]]` attributes.
        if tok.is_punct("[")
            && i + 1 < n
            && tokens[i + 1].is_punct("[")
            && !tokens[i + 1].leading_space
            && let Some(outer_close) = find_matching_close(tokens, i, "[", "]")
            && outer_close >= i + 3
            && tokens[outer_close - 1].is_punct("]")
        {
            let eff = analyze_attribute_body(&tokens[i + 2..outer_close - 1], &cur_decl_tokens);
            if let Some(err) = eff.hard_error {
                return Err(err);
            }
            let after_c_record_kw = !is_cxx
                && cur_decl_tokens
                    .last()
                    .is_some_and(|t| is_ident(t, "struct") || is_ident(t, "union"));
            let mut layout_placed = false;
            if is_cxx
                && !eff.other_layout_hazard
                && eff.packed
                && eff.aligned.is_none()
                && let Some(inserted) = placer.try_place_enum_packed(
                    &mut p1,
                    &cur_decl_tokens,
                    paren_depth,
                    bracket_depth,
                )
            {
                if let Some((at, len)) = inserted
                    && decl_p1_start >= at
                {
                    decl_p1_start += len;
                }
                layout_placed = true;
            } else if !is_cxx
                && !eff.other_layout_hazard
                && (eff.packed || eff.aligned.is_some())
                && let Some(inserted) = placer.place(
                    eff.packed,
                    eff.aligned,
                    &mut p1,
                    &cur_decl_tokens,
                    &brace_stack,
                    paren_depth,
                    bracket_depth,
                )
            {
                if let Some((at, len)) = inserted
                    && decl_p1_start >= at
                {
                    decl_p1_start += len;
                }
                layout_placed = true;
            }
            let c_var_align_ok = !is_cxx
                && !layout_placed
                && !after_c_record_kw
                && !eff.other_layout_hazard
                && !eff.packed
                && eff.aligned.is_some()
                && !placer.file_typedef_open
                && !matches!(brace_stack.last(), Some(BraceContext::Aggregate { .. }));
            for vt in eff.emit_preserved_decl_attr_tokens(is_cxx, after_c_record_kw, c_var_align_ok) {
                cur_decl_tokens.push(vt.clone());
                p1.push(vt);
            }
            if !layout_placed
                && !c_var_align_ok
                && let Some(haz) = eff.layout_hazard
                && cur_decl_hazard.is_none()
            {
                cur_decl_hazard = Some(haz);
            }
            i = outer_close + 1;
            continue;
        }

        // Inspect C11 `_Alignas(...)` / C++11 `alignas(...)`.
        if matches!(&tok.kind, PpTokenKind::Ident(s) if s == "_Alignas" || s == "alignas")
            && i + 1 < n
            && tokens[i + 1].is_punct("(")
            && let Some(close) = find_matching_close(tokens, i + 1, "(", ")")
        {
            let args = &tokens[i + 2..close];
            if parse_simple_u64(args) != Some(1) && cur_decl_hazard.is_none() {
                cur_decl_hazard = Some(format!(
                    "unsupported `{}` alignment specifier: over-aligned types and objects are not yet supported by `gpucc-ir`",
                    tok.spelling()
                ));
            }
            i = close + 1;
            continue;
        }

        // Strip benign GNU / C11 specifiers, recording `register` on local statements so
        // `register long x0 __asm__("x0")` is caught and rejected instead of miscompiled!
        if let PpTokenKind::Ident(s) = &tok.kind
            && matches!(
                s.as_str(),
                "__extension__" | "register" | "_Noreturn" | "__inline" | "__inline__"
            )
        {
            if s == "register"
                && paren_depth == 0
                && matches!(brace_stack.last(), Some(BraceContext::FunctionOrBlock))
            {
                cur_stmt_saw_register = true;
            }
            if s == "__inline" || s == "__inline__" {
                let inl = mk_ident("inline", tok.leading_space);
                cur_decl_tokens.push(inl.clone());
                p1.push(inl);
            }
            i += 1;
            continue;
        }

        // Handle `asm` / `__asm` / `__asm__`:
        if is_any_asm_kw(tok) {
            let mut after_kw = i + 1;
            let mut has_volatile = false;
            if after_kw < n && is_any_volatile_kw(&tokens[after_kw]) {
                has_volatile = true;
                after_kw += 1;
            }
            if after_kw < n && is_ident(&tokens[after_kw], "goto") {
                return Err("unsupported `asm goto` statement".to_string());
            }

            if after_kw < n
                && tokens[after_kw].is_punct("(")
                && let Some(close_paren) = find_matching_close(tokens, after_kw, "(", ")")
            {
                let inner_slice = &tokens[after_kw + 1..close_paren];
                let is_pure_string_asm = !inner_slice.is_empty()
                    && inner_slice
                        .iter()
                        .all(|t| matches!(t.kind, PpTokenKind::StringLit(_)));
                let decode_pure_strings = || -> String {
                    let mut s = String::new();
                    for st in inner_slice {
                        if let PpTokenKind::StringLit(lit) = &st.kind {
                            s.push_str(&decode_c_string_literal(lit));
                        }
                    }
                    if let Some(stripped) = s.strip_prefix('\x01') {
                        stripped.to_string()
                    } else {
                        s
                    }
                };

                let in_decl_scope = brace_stack.iter().all(|b| {
                    matches!(b, BraceContext::ExternCBlock | BraceContext::NamespaceBlock)
                }) && paren_depth == 0
                    && bracket_depth == 0;
                let in_fn_scope = matches!(brace_stack.last(), Some(BraceContext::FunctionOrBlock))
                    && paren_depth == 0
                    && bracket_depth == 0;

                if in_decl_scope {
                    if cur_decl_tokens.is_empty() {
                        // Top-level module `asm("...");` block for `gpucc-as`.
                        if !is_pure_string_asm {
                            return Err(
                                "top-level `asm(...)` must contain only string literal(s)"
                                    .to_string(),
                            );
                        }
                        let asm_body = decode_pure_strings();
                        let mut rem_asm_lines: Vec<&str> = Vec::new();
                        for raw_stmt in asm_body.split(['\n', ';']) {
                            let stmt = raw_stmt.trim();
                            if stmt.is_empty() {
                                continue;
                            }
                            if let Some(rest) = stmt.strip_prefix(".symver")
                                && rest.starts_with(char::is_whitespace)
                            {
                                let parts: Vec<&str> = rest.trim().splitn(3, ',').collect();
                                if parts.len() >= 2 {
                                    let orig = parts[0].trim();
                                    let ver = parts[1].trim();
                                    if !orig.is_empty() && ver.contains('@') && !is_cxx {
                                        p1.extend([
                                            mk_ident("__attribute__", true),
                                            mk_punct("(", false),
                                            mk_punct("(", false),
                                            mk_ident("__symver_pair__", false),
                                            mk_punct("(", false),
                                            mk_str_lit(orig, false),
                                            mk_punct(",", false),
                                            mk_str_lit(ver, false),
                                            mk_punct(")", false),
                                            mk_punct(")", false),
                                            mk_punct(")", false),
                                            mk_punct(";", false),
                                        ]);
                                        continue;
                                    }
                                }
                            }
                            rem_asm_lines.push(stmt);
                        }
                        if !rem_asm_lines.is_empty() {
                            top_level_asms.push(rem_asm_lines.join("\n"));
                        }
                        i = close_paren + 1;
                        if i < n && tokens[i].is_punct(";") {
                            i += 1;
                        }
                        decl_p1_start = p1.len();
                        continue;
                    } else {
                        // Declaration / definition asm-label rename: `int foo(int) __asm__("bar")`.
                        if has_volatile || !is_pure_string_asm {
                            return Err(
                                "malformed `__asm__(\"symbol\")` label on declaration".to_string()
                            );
                        }
                        let target_sym = decode_pure_strings();
                        let Some(decl_name) = extract_declarator_name(&cur_decl_tokens) else {
                            return Err(format!(
                                "cannot determine declarator name for `__asm__(\"{target_sym}\")` label"
                            ));
                        };
                        if target_sym.is_empty() {
                            return Err(format!(
                                "empty `__asm__(\"\")` symbol label on `{decl_name}`"
                            ));
                        }
                        let in_extern_c = !is_cxx
                            || extern_c_single_decl
                            || brace_stack.contains(&BraceContext::ExternCBlock);
                        if in_extern_c || decl_name == "main" {
                            asm_symbol_renames.insert(decl_name, target_sym);
                        } else {
                            cxx_asm_symbol_renames.push((decl_name, target_sym));
                        }
                        i = close_paren + 1;
                        continue;
                    }
                } else if in_fn_scope {
                    if cur_stmt_saw_register && !has_volatile && is_pure_string_asm {
                        return Err(
                            "unsupported local pinned register variable (`register ... __asm__(\"...\")`): hardware-pinned register variables are not supported by `gpucc-ir`"
                                .to_string(),
                        );
                    }
                    if cur_stmt_starts_with_extern && !has_volatile && is_pure_string_asm {
                        let target_sym = decode_pure_strings();
                        let Some(decl_name) = extract_declarator_name(&cur_decl_tokens) else {
                            return Err(format!(
                                "cannot determine local extern declarator name for `__asm__(\"{target_sym}\")`"
                            ));
                        };
                        asm_symbol_renames.insert(decl_name, target_sym);
                        i = close_paren + 1;
                        continue;
                    }
                    // Function-level inline `asm [volatile] (...)` statement: keep intact
                    // (normalizing `[sym]` symbolic operand names if present)!
                    let norm_inner = normalize_inline_asm_symbolic_operands(inner_slice)?;
                    p1.push(mk_ident("asm", tok.leading_space));
                    if has_volatile {
                        p1.push(mk_ident("volatile", true));
                    }
                    p1.push(tokens[after_kw].clone()); // `(`
                    p1.extend(norm_inner);
                    p1.push(tokens[close_paren].clone()); // `)`
                    i = close_paren + 1;
                    continue;
                }
            }
        }

        // Map `(typeof | __typeof | __typeof__)(nullptr)` (`<stddef.h>` C23 `nullptr_t`) to `void *`.
        if let PpTokenKind::Ident(tk_name) = &tok.kind
            && matches!(tk_name.as_str(), "typeof" | "__typeof" | "__typeof__")
            && i + 3 < n
            && tokens[i + 1].is_punct("(")
            && is_ident(&tokens[i + 2], "nullptr")
            && tokens[i + 3].is_punct(")")
        {
            let v = mk_ident("void", tok.leading_space);
            let s = mk_punct("*", true);
            cur_decl_tokens.push(v.clone());
            cur_decl_tokens.push(s.clone());
            p1.push(v);
            p1.push(s);
            i += 4;
            continue;
        }

        // Map GCC compiler-internal builtin types used in `<stdarg.h>` and `<bits/floatn.h>`.
        if let PpTokenKind::Ident(ident) = &tok.kind {
            match ident.as_str() {
                "__builtin_va_list" => {
                    if is_cxx {
                        let v = mk_ident("void", tok.leading_space);
                        let s = mk_punct("*", true);
                        cur_decl_tokens.push(v.clone());
                        cur_decl_tokens.push(s.clone());
                        p1.push(v);
                        p1.push(s);
                    } else {
                        let va_ty = mk_ident(
                            if is_aarch64 {
                                "__gpucc_aarch64_va_list"
                            } else {
                                "__gpucc_x86_64_va_list"
                            },
                            tok.leading_space,
                        );
                        cur_decl_tokens.push(va_ty.clone());
                        p1.push(va_ty);
                    }
                    i += 1;
                    continue;
                }
                "_Float16" | "_Float32" => {
                    let f = mk_ident("float", tok.leading_space);
                    cur_decl_tokens.push(f.clone());
                    p1.push(f);
                    i += 1;
                    continue;
                }
                "_Float64x" | "_Float128" | "_Float128x" | "__float128" if !is_cxx => {
                    // 16-byte extended types: binary128 on AArch64 (the same representation and
                    // calling convention as `long double`); on x86-64 `gpucc-ir` models only the
                    // size / alignment of `long double` and rejects every value use, so these can
                    // never silently degrade to `double`.
                    for (k, word) in ["long", "double"].into_iter().enumerate() {
                        let t = mk_ident(word, k == 1 || tok.leading_space);
                        cur_decl_tokens.push(t.clone());
                        p1.push(t);
                    }
                    i += 1;
                    continue;
                }
                "_Float64" | "_Float32x" | "_Float64x" | "_Float128" | "_Float128x"
                | "__float128" => {
                    let d = mk_ident("double", tok.leading_space);
                    cur_decl_tokens.push(d.clone());
                    p1.push(d);
                    i += 1;
                    continue;
                }
                "__int128" | "__int128_t" | "__uint128_t" if !is_cxx => {
                    // 128-bit integers keep their exact size and alignment as an opaque record
                    // (`struct __gpucc_int128`, defined once at the top of the unit); arithmetic on
                    // them is a compile error instead of silently truncating to 64 bits.
                    if ident == "__int128" {
                        while p1.last().is_some_and(|t| {
                            is_ident(t, "unsigned")
                                || is_ident(t, "signed")
                                || is_ident(t, "__signed")
                                || is_ident(t, "__signed__")
                        }) {
                            p1.pop();
                            cur_decl_tokens.pop();
                        }
                    }
                    uses_int128 = true;
                    for t in [
                        mk_ident("struct", tok.leading_space),
                        mk_ident("__gpucc_int128", true),
                    ] {
                        cur_decl_tokens.push(t.clone());
                        p1.push(t);
                    }
                    i += 1;
                    continue;
                }
                "__int128" | "__int128_t" => {
                    let l = mk_ident("long", tok.leading_space);
                    cur_decl_tokens.push(l.clone());
                    p1.push(l);
                    i += 1;
                    continue;
                }
                "__uint128_t" => {
                    let u = mk_ident("unsigned", tok.leading_space);
                    let l = mk_ident("long", true);
                    cur_decl_tokens.push(u.clone());
                    cur_decl_tokens.push(l.clone());
                    p1.push(u);
                    p1.push(l);
                    i += 1;
                    continue;
                }
                _ => {}
            }
        }

        // Canonicalize multi-word integer specifier orderings (`short unsigned` -> `unsigned short`).
        if let PpTokenKind::Ident(w0) = &tok.kind
            && matches!(w0.as_str(), "short" | "int" | "char")
            && i + 1 < n
            && let PpTokenKind::Ident(w1) = &tokens[i + 1].kind
            && matches!(w1.as_str(), "unsigned" | "signed" | "__signed" | "__signed__")
        {
            let sign_kw = if w1 == "unsigned" {
                "unsigned"
            } else {
                "signed"
            };
            let t0 = mk_ident(sign_kw, tok.leading_space);
            let t1 = mk_ident(w0, true);
            cur_decl_tokens.push(t0.clone());
            cur_decl_tokens.push(t1.clone());
            p1.push(t0);
            p1.push(t1);
            i += 2;
            continue;
        }

        // Track `extern` / `extern "C"` at statement/declaration start.
        if cur_decl_tokens.is_empty() && is_ident(tok, "extern") {
            cur_stmt_starts_with_extern = true;
            if is_cxx
                && i + 1 < n
                && let PpTokenKind::StringLit(lit) = &tokens[i + 1].kind
                && decode_c_string_literal(lit) == "C"
                && !tokens.get(i + 2).is_some_and(|t| t.is_punct("{"))
            {
                extern_c_single_decl = true;
            }
        }

        // Update delimiter depths & brace stack!
        if tok.is_punct("(") {
            paren_depth += 1;
            cur_decl_tokens.push(tok.clone());
            p1.push(tok.clone());
            i += 1;
            continue;
        }
        if tok.is_punct(")") {
            paren_depth = (paren_depth - 1).max(0);
            cur_decl_tokens.push(tok.clone());
            p1.push(tok.clone());
            i += 1;
            continue;
        }
        if tok.is_punct("[") {
            bracket_depth += 1;
            cur_decl_tokens.push(tok.clone());
            p1.push(tok.clone());
            i += 1;
            continue;
        }
        if tok.is_punct("]") {
            bracket_depth = (bracket_depth - 1).max(0);
            cur_decl_tokens.push(tok.clone());
            p1.push(tok.clone());
            i += 1;
            continue;
        }

        if tok.is_punct("{") {
            let bctx = if matches!(brace_stack.last(), Some(BraceContext::FunctionOrBlock)) {
                BraceContext::FunctionOrBlock
            } else if is_cxx
                && cur_decl_tokens.len() >= 2
                && is_ident(&cur_decl_tokens[0], "extern")
                && matches!(
                    &cur_decl_tokens[1].kind,
                    PpTokenKind::StringLit(lit) if decode_c_string_literal(lit) == "C"
                )
                && cur_decl_tokens.len() == 2
            {
                BraceContext::ExternCBlock
            } else if is_cxx && cur_decl_tokens.iter().any(|t| is_ident(t, "namespace")) {
                BraceContext::NamespaceBlock
            } else if cur_decl_tokens.iter().any(|t| {
                is_ident(t, "struct")
                    || is_ident(t, "union")
                    || is_ident(t, "class")
                    || is_ident(t, "enum")
            }) && !cur_decl_tokens.last().is_some_and(|t| t.is_punct(")"))
            {
                // Check if aggregate tag is system-reserved `__*` (or anonymous before `typedef ... __*`).
                let agg_tag = cur_decl_tokens.windows(2).find_map(|w| {
                    if is_ident(&w[0], "struct")
                        || is_ident(&w[0], "union")
                        || is_ident(&w[0], "class")
                    {
                        if let PpTokenKind::Ident(tn) = &w[1].kind {
                            return Some(tn.clone());
                        }
                    }
                    None
                });
                if let Some(haz) = cur_decl_hazard.take() {
                    if let Some(ref tn) = agg_tag {
                        if is_system_reserved_ident(tn) {
                            tainted_layout_idents.insert(tn.clone(), haz);
                        } else {
                            return Err(haz);
                        }
                    } else {
                        // Anonymous `struct __attribute__((packed)) { ... } Alias;` -> keep hazard until `;`.
                        cur_decl_hazard = Some(haz);
                    }
                }
                let sys_res = agg_tag
                    .as_deref()
                    .is_some_and(is_system_reserved_ident);
                BraceContext::Aggregate {
                    is_system_reserved: sys_res,
                }
            } else {
                BraceContext::FunctionOrBlock
            };

            // A `struct` / `union` (not `enum`) body: the last record keyword decides.
            let last_agg_kw = if matches!(bctx, BraceContext::Aggregate { .. }) {
                cur_decl_tokens.iter().rev().find(|t| {
                    is_ident(t, "struct")
                        || is_ident(t, "union")
                        || is_ident(t, "class")
                        || is_ident(t, "enum")
                })
            } else {
                None
            };
            let opens_record =
                last_agg_kw.is_some_and(|t| is_ident(t, "struct") || is_ident(t, "union"));
            let opens_enum = last_agg_kw.is_some_and(|t| is_ident(t, "enum"));
            let enum_kw_p1_idx = if opens_enum {
                (decl_p1_start..p1.len())
                    .rev()
                    .find(|&k| is_ident(&p1[k], "enum"))
            } else {
                None
            };
            brace_stack.push(bctx);
            p1.push(tok.clone());
            let mut open_brace_p1_idx = p1.len() - 1;
            if std::mem::take(&mut placer.pending_enum_packed) {
                if let Some(ekw) = enum_kw_p1_idx {
                    let toks = enum_packed_attr_tokens();
                    let len = toks.len();
                    p1.splice(ekw + 1..ekw + 1, toks);
                    open_brace_p1_idx += len;
                } else {
                    return Err(
                        "unsupported placement of `packed` attribute (expected `enum` definition)"
                            .to_string(),
                    );
                }
            }
            placer.brace_open_p1.push(open_brace_p1_idx);
            placer.brace_not_record.push(!opens_record);
            placer.brace_enum_kw_p1.push(enum_kw_p1_idx);
            placer.last_closed_record = None;
            placer.last_closed_enum = None;
            if !placer.pending_record.is_empty() {
                if !opens_record {
                    return Err(
                        "unsupported placement of a `packed` / `aligned` attribute (not on a file-scope `struct` / `union` definition)"
                            .to_string(),
                    );
                }
                for (pk, al) in std::mem::take(&mut placer.pending_record) {
                    p1.extend(layout_marker_tokens("struct", pk, al));
                }
            }
            placer.member_start_p1.push(p1.len());
            if matches!(
                bctx,
                BraceContext::ExternCBlock
                    | BraceContext::NamespaceBlock
                    | BraceContext::FunctionOrBlock
            ) {
                cur_decl_tokens.clear();
                decl_p1_start = p1.len();
                cur_stmt_saw_register = false;
                cur_stmt_starts_with_extern = false;
            } else {
                cur_decl_tokens.push(tok.clone());
            }
            i += 1;
            continue;
        }

        if tok.is_punct("}") {
            let popped = brace_stack.pop();
            p1.push(tok.clone());
            let open_p1 = placer.brace_open_p1.pop();
            let not_record = placer.brace_not_record.pop().unwrap_or(true);
            let enum_kw_p1 = placer.brace_enum_kw_p1.pop().flatten();
            placer.member_start_p1.pop();
            if !placer.pending_field.is_empty() {
                return Err(
                    "unsupported placement of a `packed` / `aligned` attribute (dangling member attribute)"
                        .to_string(),
                );
            }
            placer.last_closed_record = match (open_p1, not_record) {
                (Some(open), false) => Some((open, p1.len())),
                _ => None,
            };
            placer.last_closed_enum = enum_kw_p1.map(|ekw| (ekw, p1.len()));
            if brace_stack.is_empty() && !matches!(popped, Some(BraceContext::Aggregate { .. })) {
                placer.file_typedef_open = false;
            }
            match popped {
                Some(BraceContext::Aggregate { .. }) => {
                    // Keep `cur_decl_tokens` alive until trailing `;` (`struct S { ... } __attribute__((packed)) s;`).
                    cur_decl_tokens.push(tok.clone());
                }
                _ => {
                    cur_decl_tokens.clear();
                    decl_p1_start = p1.len();
                    cur_decl_hazard = None;
                    cur_stmt_saw_register = false;
                    cur_stmt_starts_with_extern = false;
                    if brace_stack.iter().all(|b| {
                        matches!(b, BraceContext::ExternCBlock | BraceContext::NamespaceBlock)
                    }) {
                        extern_c_single_decl = false;
                    }
                }
            }
            i += 1;
            continue;
        }

        if tok.is_punct(";") && paren_depth == 0 && bracket_depth == 0 {
            cur_decl_tokens.push(tok.clone());
            p1.push(tok.clone());

            // Bind pending C `packed` / `aligned(N)` attributes of the declaration just closed.
            if !placer.pending_record.is_empty() || placer.pending_enum_packed {
                placer.pending_enum_packed = false;
                return Err(
                    "unsupported placement of a `packed` / `aligned` attribute (on a `struct` / `union` / `enum` reference without a body)"
                        .to_string(),
                );
            }
            if !placer.pending_field.is_empty() {
                let ms = placer.member_start_p1.last().copied().unwrap_or(p1.len() - 1);
                let member = &p1[ms..p1.len() - 1];
                let mut depth = 0i32;
                let mut simple = !member.is_empty();
                for mt in member {
                    if mt.is_punct("(") || mt.is_punct("[") {
                        depth += 1;
                    } else if mt.is_punct(")") || mt.is_punct("]") {
                        depth -= 1;
                    } else if mt.is_punct("{")
                        || mt.is_punct("}")
                        || (depth == 0 && (mt.is_punct(",") || mt.is_punct(":")))
                    {
                        simple = false;
                    }
                }
                if !simple {
                    return Err(
                        "unsupported placement of a `packed` / `aligned` attribute (only a single plain member declarator is supported)"
                            .to_string(),
                    );
                }
                let mut markers = Vec::new();
                for (pk, al) in std::mem::take(&mut placer.pending_field) {
                    markers.extend(layout_marker_tokens("field", pk, al));
                }
                p1.splice(ms..ms, markers);
            }
            if let Some(n) = placer.pending_typedef_align.take() {
                let at = p1.len() - 1;
                p1.insert(at, mk_ident(&format!("__gpucc_typedef_aligned_{n}__"), true));
            }
            placer.last_closed_record = None;
            placer.last_closed_enum = None;
            if brace_stack.is_empty() {
                placer.file_typedef_open = false;
            }
            if let Some(ms) = placer.member_start_p1.last_mut() {
                *ms = p1.len();
            }

            if let Some(haz) = cur_decl_hazard.take() {
                let inside_sys_agg = matches!(
                    brace_stack.last(),
                    Some(BraceContext::Aggregate {
                        is_system_reserved: true
                    })
                );
                let decl_names = extract_declared_names(&cur_decl_tokens);
                let all_sys_reserved = inside_sys_agg
                    || (!decl_names.is_empty()
                        && decl_names.iter().all(|dn| is_system_reserved_ident(dn)));
                if all_sys_reserved {
                    for dn in decl_names {
                        tainted_layout_idents.insert(dn, haz.clone());
                    }
                } else {
                    return Err(haz);
                }
            }

            cur_decl_tokens.clear();
            decl_p1_start = p1.len();
            cur_stmt_saw_register = false;
            cur_stmt_starts_with_extern = false;
            if brace_stack.iter().all(|b| {
                matches!(b, BraceContext::ExternCBlock | BraceContext::NamespaceBlock)
            }) {
                extern_c_single_decl = false;
            }
            i += 1;
            continue;
        }

        if brace_stack.is_empty() && cur_decl_tokens.is_empty() && is_ident(tok, "typedef") {
            placer.file_typedef_open = true;
        }
        cur_decl_tokens.push(tok.clone());
        p1.push(tok.clone());
        i += 1;
    }

    // Verify no tainted system-internal `packed`/`aligned` type was actually referenced!
    if !tainted_layout_idents.is_empty() {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for tok in &p1 {
            if let PpTokenKind::Ident(id) = &tok.kind
                && tainted_layout_idents.contains_key(id.as_str())
            {
                *counts.entry(id.as_str()).or_insert(0) += 1;
            }
        }
        for (tname, reason) in &tainted_layout_idents {
            if counts.get(tname.as_str()).copied().unwrap_or(0) > 1 {
                return Err(format!("cannot use `{tname}`: {reason}"));
            }
        }
    }

    // `__int128` is an opaque 16-byte, 16-aligned record: exact layout, no arithmetic.
    if uses_int128 {
        let mut def = vec![
            mk_ident("struct", false),
            mk_ident("__gpucc_int128", true),
            mk_punct("{", true),
        ];
        def.extend(layout_marker_tokens("struct", false, Some(16)));
        for half in ["__gpucc_lo", "__gpucc_hi"] {
            def.push(mk_ident("unsigned", true));
            def.push(mk_ident("long", true));
            def.push(mk_ident(half, true));
            def.push(mk_punct(";", false));
        }
        def.push(mk_punct("}", true));
        def.push(mk_punct(";", false));
        p1.splice(0..0, def);
    }

    let final_tokens = if is_cxx {
        normalize_cxx_tokens(&p1)?
    } else {
        normalize_c_tokens(&p1)?
    };

    Ok(NormalizedIrSource {
        source: render_tokens_to_text(&final_tokens),
        top_level_asms,
        asm_symbol_renames,
        cxx_asm_symbol_renames,
    })
}

fn is_std_c_type_ident(name: &str) -> bool {
    matches!(
        name,
        "int8_t"
            | "int16_t"
            | "int32_t"
            | "int64_t"
            | "uint8_t"
            | "uint16_t"
            | "uint32_t"
            | "uint64_t"
            | "int_least8_t"
            | "int_least16_t"
            | "int_least32_t"
            | "int_least64_t"
            | "uint_least8_t"
            | "uint_least16_t"
            | "uint_least32_t"
            | "uint_least64_t"
            | "int_fast8_t"
            | "int_fast16_t"
            | "int_fast32_t"
            | "int_fast64_t"
            | "uint_fast8_t"
            | "uint_fast16_t"
            | "uint_fast32_t"
            | "uint_fast64_t"
            | "intptr_t"
            | "uintptr_t"
            | "intmax_t"
            | "uintmax_t"
            | "size_t"
            | "ptrdiff_t"
            | "nullptr_t"
            | "max_align_t"
            | "va_list"
            | "FILE"
            | "fpos_t"
    )
}

// ============================================================================
// LP64 SysV AMD64 / AAPCS64 Bitfield Storage-Unit Packing & Safety Checks
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct IntTypeMetrics {
    bytes: usize,
    align: usize,
    is_bool: bool,
}

#[derive(Debug, Default)]
struct BitfieldSafetyTracker {
    /// `(unit_bytes, unit_align, is_bool)` for integer `typedef`s seen in the TU.
    int_typedefs: HashMap<String, IntTypeMetrics>,
    /// Struct/union tags that contain at least one bitfield.
    bitfield_tags: HashSet<String>,
    /// Typedef aliases pointing directly to a bitfield struct/union.
    bitfield_typedefs: HashSet<String>,
    /// Monotonic counter for hidden `__gpucc_bf_pad_<N>` backing fields.
    pad_counter: u32,
}

const fn align_up_usize(x: usize, align: usize) -> usize {
    if align <= 1 {
        x
    } else {
        (x + align - 1) & !(align - 1)
    }
}

fn resolve_int_type_metrics(
    spec_tokens: &[PpToken],
    int_typedefs: &HashMap<String, IntTypeMetrics>,
) -> Option<IntTypeMetrics> {
    if spec_tokens.is_empty() {
        return None;
    }
    let mut saw_bool = false;
    let mut saw_char = false;
    let mut saw_short = false;
    let mut saw_int = false;
    let mut long_cnt = 0usize;
    let mut saw_sign = false;
    let mut saw_enum = false;
    let mut custom_ident: Option<&str> = None;

    let mut i = 0usize;
    while i < spec_tokens.len() {
        let t = &spec_tokens[i];
        if t.is_punct("*") || t.is_punct("[") || t.is_punct("(") {
            return None;
        }
        if t.is_punct("::") {
            i += 1;
            continue;
        }
        let PpTokenKind::Ident(w) = &t.kind else {
            return None;
        };
        match w.as_str() {
            "const" | "volatile" | "__const" | "__const__" => {}
            "signed" | "__signed" | "__signed__" | "unsigned" => saw_sign = true,
            "_Bool" | "bool" => saw_bool = true,
            "char" => saw_char = true,
            "short" => saw_short = true,
            "int" => saw_int = true,
            "long" => long_cnt += 1,
            "enum" => {
                saw_enum = true;
                if i + 1 < spec_tokens.len()
                    && matches!(spec_tokens[i + 1].kind, PpTokenKind::Ident(_))
                {
                    i += 1;
                }
            }
            "std" => {}
            other => {
                if custom_ident.is_some() {
                    return None;
                }
                custom_ident = Some(other);
            }
        }
        i += 1;
    }

    if let Some(cid) = custom_ident {
        if saw_bool || saw_char || saw_short || saw_int || long_cnt > 0 || saw_sign || saw_enum {
            return None;
        }
        if let Some(&m) = int_typedefs.get(cid) {
            return Some(m);
        }
        return match cid {
            "int8_t" | "uint8_t" | "__int8_t" | "__uint8_t" | "int_least8_t"
            | "uint_least8_t" => Some(IntTypeMetrics {
                bytes: 1,
                align: 1,
                is_bool: false,
            }),
            "int16_t" | "uint16_t" | "__int16_t" | "__uint16_t" | "int_least16_t"
            | "uint_least16_t" => Some(IntTypeMetrics {
                bytes: 2,
                align: 2,
                is_bool: false,
            }),
            "int32_t" | "uint32_t" | "__int32_t" | "__uint32_t" | "int_least32_t"
            | "uint_least32_t" | "wchar_t" => Some(IntTypeMetrics {
                bytes: 4,
                align: 4,
                is_bool: false,
            }),
            "int64_t" | "uint64_t" | "__int64_t" | "__uint64_t" | "int_least64_t"
            | "uint_least64_t" | "size_t" | "ssize_t" | "__ssize_t" | "ptrdiff_t"
            | "intptr_t" | "uintptr_t" | "intmax_t" | "uintmax_t" | "__off_t" | "__off64_t"
            | "off_t" | "time_t" | "__time_t" => Some(IntTypeMetrics {
                bytes: 8,
                align: 8,
                is_bool: false,
            }),
            _ => None,
        };
    }

    if saw_bool {
        Some(IntTypeMetrics {
            bytes: 1,
            align: 1,
            is_bool: true,
        })
    } else if saw_char {
        Some(IntTypeMetrics {
            bytes: 1,
            align: 1,
            is_bool: false,
        })
    } else if saw_short {
        Some(IntTypeMetrics {
            bytes: 2,
            align: 2,
            is_bool: false,
        })
    } else if long_cnt > 0 {
        Some(IntTypeMetrics {
            bytes: 8,
            align: 8,
            is_bool: false,
        })
    } else if saw_int || saw_sign || saw_enum {
        Some(IntTypeMetrics {
            bytes: 4,
            align: 4,
            is_bool: false,
        })
    } else {
        None
    }
}

/// Estimate `(byte_size, byte_align)` of a regular non-bitfield field declaration (LP64) so
/// bitfield runs know exact neighbor alignment (`char _short_backupbuf[1]` vs `int` / pointer).
fn estimate_regular_field_metrics(
    field_no_semi: &[PpToken],
    int_typedefs: &HashMap<String, IntTypeMetrics>,
) -> Option<(usize, usize)> {
    if field_no_semi.is_empty() {
        return None;
    }
    // Separate trailing `[N][M]` array dimensions if present.
    let mut end = field_no_semi.len();
    let mut elem_mult = 1usize;
    while end > 0
        && field_no_semi[end - 1].is_punct("]")
        && let Some(lb) = find_matching_open(field_no_semi, end - 1, "[", "]")
    {
        let len = parse_simple_u64(&field_no_semi[lb + 1..end - 1])? as usize;
        elem_mult = elem_mult.checked_mul(len)?;
        end = lb;
    }
    if end == 0 {
        return None;
    }
    // Any pointer declarator (`*field` or `(*fn_ptr)(...)`) has LP64 `(8, 8)`.
    let mut d = 0i32;
    let mut has_top_star = false;
    for t in &field_no_semi[..end] {
        if t.is_punct("(") {
            d += 1;
        } else if t.is_punct(")") {
            d = (d - 1).max(0);
        } else if d == 0 && t.is_punct("*") {
            has_top_star = true;
        }
    }
    if has_top_star
        || (field_no_semi[end - 1].is_punct(")")
            && find_matching_open(field_no_semi, end - 1, "(", ")")
                .is_some_and(|lp| field_no_semi.get(lp + 1).is_some_and(|t| t.is_punct("*"))))
    {
        return Some((8 * elem_mult, 8));
    }

    // Scalar field `TypeSpec field_name`: last token before `[...]` is `field_name`.
    if end < 2 || !matches!(field_no_semi[end - 1].kind, PpTokenKind::Ident(_)) {
        return None;
    }
    let spec = &field_no_semi[..end - 1];
    if let Some(im) = resolve_int_type_metrics(spec, int_typedefs) {
        return Some((im.bytes * elem_mult, im.align));
    }
    if spec.len() == 1 {
        if is_ident(&spec[0], "float") {
            return Some((4 * elem_mult, 4));
        }
        if is_ident(&spec[0], "double") {
            return Some((8 * elem_mult, 8));
        }
    }
    if spec.len() == 2 && is_ident(&spec[0], "long") && is_ident(&spec[1], "double") {
        return Some((8 * elem_mult, 8));
    }
    None
}

#[derive(Debug)]
struct ParsedBitfieldItem {
    name: Option<String>,
    width: u32,
    metrics: IntTypeMetrics,
}

/// Try to parse a `;`-terminated member declaration (`field[..semi]`, excluding `;`) as one or
/// more bitfield declarators (`unsigned a : 3;` or `unsigned a : 3, b : 5;` or `int : 0;`).
fn try_parse_bitfield_member(
    field_no_semi: &[PpToken],
    int_typedefs: &HashMap<String, IntTypeMetrics>,
) -> Result<Option<Vec<ParsedBitfieldItem>>, String> {
    if field_no_semi.is_empty() {
        return Ok(None);
    }
    // Skip C++ access specifiers `public:` / `private:` / `protected:`.
    if field_no_semi.len() == 2
        && matches!(
            &field_no_semi[0].kind,
            PpTokenKind::Ident(s) if matches!(s.as_str(), "public" | "private" | "protected")
        )
        && field_no_semi[1].is_punct(":")
    {
        return Ok(None);
    }

    // Split top-level comma segments; check if any top-level `:` (not `::`) appears outside `(...)`.
    let mut d = 0i32;
    let mut saw_top_colon = false;
    let mut saw_paren_before_colon = false;
    let mut segs: Vec<&[PpToken]> = Vec::new();
    let mut seg_start = 0usize;
    for (idx, t) in field_no_semi.iter().enumerate() {
        if t.is_punct("(") || t.is_punct("[") || t.is_punct("{") {
            if d == 0 && !saw_top_colon && t.is_punct("(") {
                saw_paren_before_colon = true;
            }
            d += 1;
        } else if t.is_punct(")") || t.is_punct("]") || t.is_punct("}") {
            d = (d - 1).max(0);
        } else if d == 0 && t.is_punct(":") {
            saw_top_colon = true;
        } else if d == 0 && t.is_punct(",") {
            segs.push(&field_no_semi[seg_start..idx]);
            seg_start = idx + 1;
        }
    }
    segs.push(&field_no_semi[seg_start..]);

    if !saw_top_colon || saw_paren_before_colon {
        return Ok(None);
    }

    // Locate `:` in the first segment to extract the shared base integer type specifiers.
    let first_seg = segs[0];
    let Some(first_colon) = first_seg.iter().position(|t| t.is_punct(":")) else {
        return Err("mixed non-bitfield and bitfield declarators in one member statement are not supported".to_string());
    };
    if first_colon == 0 {
        return Ok(None);
    }

    // Determine whether `first_seg[..first_colon]` ends with a field name or is an unnamed bitfield
    // (`unsigned int : 4;` vs `unsigned int a : 4;`).
    let (base_spec, first_name) = if resolve_int_type_metrics(&first_seg[..first_colon], int_typedefs)
        .is_some()
    {
        (&first_seg[..first_colon], None)
    } else if first_colon >= 2
        && let PpTokenKind::Ident(fname) = &first_seg[first_colon - 1].kind
    {
        (&first_seg[..first_colon - 1], Some(fname.clone()))
    } else {
        return Err("unsupported or non-integral bitfield base type".to_string());
    };

    let Some(metrics) = resolve_int_type_metrics(base_spec, int_typedefs) else {
        return Err("bitfield requires an integer or enum base type".to_string());
    };

    let eval_bf_width = |w_toks: &[PpToken], fname: Option<&str>| -> Result<u32, String> {
        let Some(val) = eval_simple_const_expr(w_toks) else {
            return Err("bitfield width must be an integer constant expression".to_string());
        };
        if val < 0 {
            return Err(format!("negative bitfield width `{val}`"));
        }
        let w = val as u32;
        let max_bits = if metrics.is_bool {
            1
        } else {
            (metrics.bytes * 8) as u32
        };
        if w > max_bits {
            return Err(format!(
                "bitfield width ({w}) exceeds width of its base type ({max_bits} bits)"
            ));
        }
        if w == 0 && fname.is_some() {
            return Err("zero-width bitfield shall not have a declarator name".to_string());
        }
        Ok(w)
    };

    let mut items = Vec::with_capacity(segs.len());
    let w0 = eval_bf_width(&first_seg[first_colon + 1..], first_name.as_deref())?;
    items.push(ParsedBitfieldItem {
        name: first_name,
        width: w0,
        metrics,
    });

    for seg in &segs[1..] {
        let Some(cpos) = seg.iter().position(|t| t.is_punct(":")) else {
            return Err(
                "mixed bitfield and non-bitfield declarators in one member statement are not supported"
                    .to_string(),
            );
        };
        let fname = if cpos == 0 {
            None
        } else if cpos == 1
            && let PpTokenKind::Ident(n) = &seg[0].kind
        {
            Some(n.clone())
        } else {
            return Err("malformed comma-separated bitfield declarator".to_string());
        };
        let w = eval_bf_width(&seg[cpos + 1..], fname.as_deref())?;
        items.push(ParsedBitfieldItem {
            name: fname,
            width: w,
            metrics,
        });
    }

    Ok(Some(items))
}

/// Small constant-expression evaluator for bitfield widths (`24`, `3 + 5`, `(1 << 3)`, `8 * 2`).
fn eval_simple_const_expr(toks: &[PpToken]) -> Option<i64> {
    fn parse_expr(t: &[PpToken], pos: &mut usize) -> Option<i64> {
        parse_bitor(t, pos)
    }
    fn parse_bitor(t: &[PpToken], pos: &mut usize) -> Option<i64> {
        let mut v = parse_bitxor(t, pos)?;
        while t.get(*pos).is_some_and(|x| x.is_punct("|")) {
            *pos += 1;
            v |= parse_bitxor(t, pos)?;
        }
        Some(v)
    }
    fn parse_bitxor(t: &[PpToken], pos: &mut usize) -> Option<i64> {
        let mut v = parse_bitand(t, pos)?;
        while t.get(*pos).is_some_and(|x| x.is_punct("^")) {
            *pos += 1;
            v ^= parse_bitand(t, pos)?;
        }
        Some(v)
    }
    fn parse_bitand(t: &[PpToken], pos: &mut usize) -> Option<i64> {
        let mut v = parse_shift(t, pos)?;
        while t.get(*pos).is_some_and(|x| x.is_punct("&")) {
            *pos += 1;
            v &= parse_shift(t, pos)?;
        }
        Some(v)
    }
    fn parse_shift(t: &[PpToken], pos: &mut usize) -> Option<i64> {
        let mut v = parse_add(t, pos)?;
        while let Some(tok) = t.get(*pos) {
            if tok.is_punct("<<") {
                *pos += 1;
                v = v.checked_shl(parse_add(t, pos)? as u32)?;
            } else if tok.is_punct(">>") {
                *pos += 1;
                v = v.checked_shr(parse_add(t, pos)? as u32)?;
            } else {
                break;
            }
        }
        Some(v)
    }
    fn parse_add(t: &[PpToken], pos: &mut usize) -> Option<i64> {
        let mut v = parse_mul(t, pos)?;
        while let Some(tok) = t.get(*pos) {
            if tok.is_punct("+") {
                *pos += 1;
                v = v.checked_add(parse_mul(t, pos)?)?;
            } else if tok.is_punct("-") {
                *pos += 1;
                v = v.checked_sub(parse_mul(t, pos)?)?;
            } else {
                break;
            }
        }
        Some(v)
    }
    fn parse_mul(t: &[PpToken], pos: &mut usize) -> Option<i64> {
        let mut v = parse_unary(t, pos)?;
        while let Some(tok) = t.get(*pos) {
            if tok.is_punct("*") {
                *pos += 1;
                v = v.checked_mul(parse_unary(t, pos)?)?;
            } else if tok.is_punct("/") {
                *pos += 1;
                let r = parse_unary(t, pos)?;
                if r == 0 {
                    return None;
                }
                v = v.checked_div(r)?;
            } else if tok.is_punct("%") {
                *pos += 1;
                let r = parse_unary(t, pos)?;
                if r == 0 {
                    return None;
                }
                v = v.checked_rem(r)?;
            } else {
                break;
            }
        }
        Some(v)
    }
    fn parse_unary(t: &[PpToken], pos: &mut usize) -> Option<i64> {
        let tok = t.get(*pos)?;
        if tok.is_punct("+") {
            *pos += 1;
            return parse_unary(t, pos);
        }
        if tok.is_punct("-") {
            *pos += 1;
            return parse_unary(t, pos)?.checked_neg();
        }
        if tok.is_punct("~") {
            *pos += 1;
            return Some(!parse_unary(t, pos)?);
        }
        if tok.is_punct("(") {
            *pos += 1;
            let inner = parse_expr(t, pos)?;
            if !t.get(*pos).is_some_and(|x| x.is_punct(")")) {
                return None;
            }
            *pos += 1;
            return Some(inner);
        }
        if let PpTokenKind::PpNumber(raw) = &tok.kind {
            *pos += 1;
            let clean = raw.trim_end_matches(['u', 'U', 'l', 'L']);
            let val = if let Some(hex) = clean.strip_prefix("0x").or_else(|| clean.strip_prefix("0X"))
            {
                i64::from_str_radix(hex, 16).ok()?
            } else if let Some(bin) = clean.strip_prefix("0b").or_else(|| clean.strip_prefix("0B")) {
                i64::from_str_radix(bin, 2).ok()?
            } else if clean.len() > 1 && clean.starts_with('0') {
                i64::from_str_radix(&clean[1..], 8).ok()?
            } else {
                clean.parse::<i64>().ok()?
            };
            return Some(val);
        }
        None
    }

    let mut pos = 0usize;
    let v = parse_expr(toks, &mut pos)?;
    (pos == toks.len()).then_some(v)
}

fn push_unsigned_backing_field(
    out: &mut Vec<PpToken>,
    unit_align: usize,
    count: usize,
    pad_id: u32,
) {
    if count == 0 {
        return;
    }
    let kw = match unit_align {
        1 => "char",
        2 => "short",
        4 => "int",
        8 => "long",
        _ => "char",
    };
    if unit_align > 1 && count <= 16 {
        for sub in 0..count {
            out.push(mk_ident("unsigned", true));
            out.push(mk_ident(kw, true));
            out.push(mk_ident(&format!("__gpucc_bf_pad_{pad_id}_{sub}"), true));
            out.push(mk_punct(";", false));
        }
    } else {
        out.push(mk_ident("unsigned", true));
        out.push(mk_ident(kw, true));
        out.push(mk_ident(&format!("__gpucc_bf_pad_{pad_id}"), true));
        if count > 1 {
            out.push(mk_punct("[", false));
            out.push(mk_num(&count.to_string(), false));
            out.push(mk_punct("]", false));
        }
        out.push(mk_punct(";", false));
    }
}

/// Reject non-zero positional brace initializers (`struct S s = { 1, 2 };`) on bitfield structs
/// while permitting zero-initialization (`= {}` or `= { 0 }`).
fn verify_no_nonzero_bitfield_initializers(
    tokens: &[PpToken],
    bf_tags: &HashSet<String>,
    bf_typedefs: &HashSet<String>,
) -> Result<(), String> {
    if bf_tags.is_empty() && bf_typedefs.is_empty() {
        return Ok(());
    }
    let is_zero_brace = |inner: &[PpToken]| -> bool {
        if inner.is_empty() {
            return true;
        }
        let body = if inner.last().is_some_and(|t| t.is_punct(",")) {
            &inner[..inner.len() - 1]
        } else {
            inner
        };
        body.len() == 1 && parse_simple_u64(body) == Some(0)
    };

    let n = tokens.len();
    let mut i = 0usize;
    while i < n {
        // Match `struct Tag var = { ... }` / `union Tag var = { ... }` / `class Tag var = { ... }` or `Tag var = { ... }`.
        let matched_bf_type = if (is_ident(&tokens[i], "struct")
            || is_ident(&tokens[i], "union")
            || is_ident(&tokens[i], "class"))
            && i + 1 < n
            && let PpTokenKind::Ident(tag) = &tokens[i + 1].kind
            && bf_tags.contains(tag)
        {
            Some((tag.as_str(), i + 2))
        } else if let PpTokenKind::Ident(alias) = &tokens[i].kind
            && (bf_typedefs.contains(alias) || bf_tags.contains(alias))
        {
            Some((alias.as_str(), i + 1))
        } else {
            None
        };

        if let Some((tname, after_ty)) = matched_bf_type {
            // Compound literal `(struct Tag){ ... }` or `(Alias){ ... }`
            if i > 0
                && tokens[i - 1].is_punct("(")
                && after_ty < n
                && tokens[after_ty].is_punct(")")
                && after_ty + 1 < n
                && tokens[after_ty + 1].is_punct("{")
                && let Some(rb) = find_matching_close(tokens, after_ty + 1, "{", "}")
                && !is_zero_brace(&tokens[after_ty + 2..rb])
            {
                return Err(format!(
                    "non-zero compound literal initialization of bitfield aggregate `{tname}` is not supported by `gpucc-ir`"
                ));
            }
            // Variable declaration `struct Tag x[N] = { ... };` or C++ `S x{ ... };`
            // (must immediately name an identifier, optionally with `[...]` dimensions, before `=` or `{`).
            let mut k = after_ty;
            while k < n
                && matches!(
                    &tokens[k].kind,
                    PpTokenKind::Ident(q) if matches!(q.as_str(), "const" | "volatile")
                )
            {
                k += 1;
            }
            if k < n && matches!(tokens[k].kind, PpTokenKind::Ident(_)) {
                k += 1;
                while k < n
                    && tokens[k].is_punct("[")
                    && let Some(rbr) = find_matching_close(tokens, k, "[", "]")
                {
                    k = rbr + 1;
                }
                let brace_idx = if k + 1 < n && tokens[k].is_punct("=") && tokens[k + 1].is_punct("{")
                {
                    Some(k + 1)
                } else if k < n && tokens[k].is_punct("{") {
                    Some(k)
                } else {
                    None
                };
                if let Some(bi) = brace_idx
                    && let Some(rb) = find_matching_close(tokens, bi, "{", "}")
                    && !is_zero_brace(&tokens[bi + 1..rb])
                {
                    return Err(format!(
                        "non-zero brace initialization of bitfield aggregate `{tname}` is not supported by `gpucc-ir`"
                    ));
                }
            }
        }
        i += 1;
    }
    Ok(())
}

/// Pack bitfield members inside a C++ `struct` / `union` / `class` body while leaving methods,
/// access specifiers, and non-bitfield members untouched.
fn normalize_cxx_class_bitfields(
    body: &[PpToken],
    is_union: bool,
    self_name: &str,
    bf_tracker: &mut BitfieldSafetyTracker,
) -> Result<(Vec<PpToken>, bool), String> {
    enum CxxMemberSlot<'a> {
        Verbatim(&'a [PpToken]),
        RegularField {
            slice: &'a [PpToken],
            metrics: Option<(usize, usize)>,
        },
        Bitfields(Vec<ParsedBitfieldItem>),
    }

    let mut slots: Vec<CxxMemberSlot<'_>> = Vec::new();
    let mut saw_any_bf = false;
    let mut i = 0usize;
    let n = body.len();

    while i < n {
        if body[i].is_punct(";") {
            slots.push(CxxMemberSlot::Verbatim(&body[i..=i]));
            i += 1;
            continue;
        }
        if (is_ident(&body[i], "public")
            || is_ident(&body[i], "private")
            || is_ident(&body[i], "protected"))
            && i + 1 < n
            && body[i + 1].is_punct(":")
        {
            slots.push(CxxMemberSlot::Verbatim(&body[i..=i + 1]));
            i += 2;
            continue;
        }

        // Scan one member item up to depth-0 `;` or method body `{ ... }`.
        let start = i;
        let mut pd = 0i32;
        let mut bd = 0i32;
        let mut saw_paren = false;
        let mut end = n;
        while i < n {
            if body[i].is_punct("(") {
                if pd == 0 && bd == 0 {
                    saw_paren = true;
                }
                pd += 1;
            } else if body[i].is_punct(")") {
                pd = (pd - 1).max(0);
            } else if body[i].is_punct("[") {
                bd += 1;
            } else if body[i].is_punct("]") {
                bd = (bd - 1).max(0);
            } else if pd == 0 && bd == 0 && body[i].is_punct("{") {
                if let Some(cb) = find_matching_close(body, i, "{", "}") {
                    if saw_paren {
                        // Inline method definition `{ ... }` (consume optional trailing `;`).
                        end = cb + 1;
                        if end < n && body[end].is_punct(";") {
                            end += 1;
                        }
                        i = end;
                        break;
                    } else {
                        i = cb + 1;
                        continue;
                    }
                }
            } else if pd == 0 && bd == 0 && body[i].is_punct(";") {
                end = i + 1;
                i = end;
                break;
            }
            i += 1;
        }

        let item_slice = &body[start..end];
        if item_slice.last().is_some_and(|t| t.is_punct(";")) && !saw_paren {
            let no_semi = &item_slice[..item_slice.len() - 1];
            if let Some(bfs) = try_parse_bitfield_member(no_semi, &bf_tracker.int_typedefs)? {
                saw_any_bf = true;
                slots.push(CxxMemberSlot::Bitfields(bfs));
                continue;
            }
            let metrics = estimate_regular_field_metrics(no_semi, &bf_tracker.int_typedefs);
            slots.push(CxxMemberSlot::RegularField {
                slice: item_slice,
                metrics,
            });
        } else {
            slots.push(CxxMemberSlot::Verbatim(item_slice));
        }
    }

    if !saw_any_bf {
        return Ok((body.to_vec(), false));
    }

    let mut out = Vec::with_capacity(body.len());
    let mut byte_cursor = 0usize;
    let mut emitted_max_align = 1usize;
    let mut required_bf_align = 1usize;

    let mut si = 0usize;
    while si < slots.len() {
        match &slots[si] {
            CxxMemberSlot::Verbatim(s) => {
                out.extend_from_slice(s);
                si += 1;
            }
            CxxMemberSlot::RegularField { slice, metrics } => {
                if let Some((sz, al)) = *metrics {
                    byte_cursor = align_up_usize(byte_cursor, al) + sz;
                    emitted_max_align = emitted_max_align.max(al);
                } else {
                    byte_cursor = align_up_usize(byte_cursor, 8);
                    emitted_max_align = emitted_max_align.max(8);
                }
                out.extend_from_slice(slice);
                si += 1;
            }
            CxxMemberSlot::Bitfields(_) => {
                if is_union {
                    let CxxMemberSlot::Bitfields(bfs) = &slots[si] else {
                        unreachable!()
                    };
                    for bf in bfs {
                        if bf.width == 0 {
                            continue;
                        }
                        let pid = bf_tracker.pad_counter;
                        bf_tracker.pad_counter += 1;
                        if bf.name.is_some() {
                            push_unsigned_backing_field(&mut out, bf.metrics.align, 1, pid);
                            emitted_max_align = emitted_max_align.max(bf.metrics.align);
                        } else {
                            let bytes = (bf.width as usize).div_ceil(8);
                            push_unsigned_backing_field(&mut out, 1, bytes, pid);
                        }
                    }
                    si += 1;
                } else {
                    let run_start_byte = byte_cursor;
                    let mut bit_pos = run_start_byte * 8;
                    let mut run_named_align = 1usize;
                    while si < slots.len() {
                        let CxxMemberSlot::Bitfields(bfs) = &slots[si] else {
                            break;
                        };
                        for bf in bfs {
                            let unit_bits = bf.metrics.bytes * 8;
                            if bf.width == 0 {
                                bit_pos = align_up_usize(bit_pos, unit_bits);
                            } else {
                                let w = bf.width as usize;
                                if (bit_pos / unit_bits) != ((bit_pos + w - 1) / unit_bits) {
                                    bit_pos = align_up_usize(bit_pos, unit_bits);
                                }
                                bit_pos += w;
                                if bf.name.is_some() {
                                    run_named_align = run_named_align.max(bf.metrics.align);
                                    required_bf_align = required_bf_align.max(bf.metrics.align);
                                }
                            }
                        }
                        si += 1;
                    }
                    let occupied_end_byte = bit_pos.div_ceil(8);
                    let occupied_bytes = occupied_end_byte.saturating_sub(run_start_byte);
                    if occupied_bytes > 0 {
                        let next_field_align = slots[si..].iter().find_map(|s| match s {
                            CxxMemberSlot::RegularField { metrics, .. } => {
                                Some(metrics.map(|(_, a)| a).unwrap_or(8))
                            }
                            _ => None,
                        });
                        let shares_tail_with_narrow_next = next_field_align
                            .is_some_and(|na| na < run_named_align && occupied_end_byte % run_named_align != 0);
                        let pid = bf_tracker.pad_counter;
                        bf_tracker.pad_counter += 1;
                        if !shares_tail_with_narrow_next && run_start_byte % run_named_align == 0 {
                            let units =
                                align_up_usize(occupied_bytes, run_named_align) / run_named_align;
                            push_unsigned_backing_field(&mut out, run_named_align, units, pid);
                            byte_cursor = run_start_byte + units * run_named_align;
                            emitted_max_align = emitted_max_align.max(run_named_align);
                        } else {
                            push_unsigned_backing_field(&mut out, 1, occupied_bytes, pid);
                            byte_cursor = occupied_end_byte;
                        }
                    } else {
                        byte_cursor = occupied_end_byte;
                    }
                }
            }
        }
    }

    if !is_union && required_bf_align > emitted_max_align && !is_system_reserved_ident(self_name) {
        return Err(format!(
            "unsupported mixed narrow/bitfield alignment layout in `{self_name}`"
        ));
    }

    Ok((out, true))
}

/// C++17/20 normalizations for `gpucc_ir::cxx_frontend` (`<cstdint>` `using ::int32_t;`, C/C++
/// bitfield ABI packing, and non-zero bitfield initializer rejection).
fn normalize_cxx_tokens(tokens: &[PpToken]) -> Result<Vec<PpToken>, String> {
    let mut typedef_names: HashSet<String> = HashSet::new();
    let mut bf_tracker = BitfieldSafetyTracker::default();
    let n = tokens.len();

    for idx in 0..n {
        if is_ident(&tokens[idx], "typedef") {
            let mut semi = idx + 1;
            let mut d = 0i32;
            while semi < n {
                if tokens[semi].is_punct("{")
                    || tokens[semi].is_punct("(")
                    || tokens[semi].is_punct("[")
                {
                    d += 1;
                } else if tokens[semi].is_punct("}")
                    || tokens[semi].is_punct(")")
                    || tokens[semi].is_punct("]")
                {
                    d = (d - 1).max(0);
                } else if d == 0 && tokens[semi].is_punct(";") {
                    break;
                }
                semi += 1;
            }
            if semi > idx + 1
                && semi < n
                && let PpTokenKind::Ident(alias) = &tokens[semi - 1].kind
            {
                typedef_names.insert(alias.clone());
                if let Some(im) =
                    resolve_int_type_metrics(&tokens[idx + 1..semi - 1], &bf_tracker.int_typedefs)
                {
                    bf_tracker.int_typedefs.insert(alias.clone(), im);
                }
            }
        } else if is_ident(&tokens[idx], "using")
            && idx + 3 < n
            && let PpTokenKind::Ident(alias) = &tokens[idx + 1].kind
            && tokens[idx + 2].is_punct("=")
        {
            let mut semi = idx + 3;
            let mut d = 0i32;
            while semi < n && !(d == 0 && tokens[semi].is_punct(";")) {
                if tokens[semi].is_punct("<") || tokens[semi].is_punct("(") {
                    d += 1;
                } else if tokens[semi].is_punct(">") || tokens[semi].is_punct(")") {
                    d = (d - 1).max(0);
                }
                semi += 1;
            }
            if semi < n
                && let Some(im) =
                    resolve_int_type_metrics(&tokens[idx + 3..semi], &bf_tracker.int_typedefs)
            {
                bf_tracker.int_typedefs.insert(alias.clone(), im);
            }
        }
    }

    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        // `using ::TypeName;` -> `using TypeName = ::TypeName;` for `<cstdint>` / `<cstddef>` types.
        if is_ident(&tokens[i], "using")
            && i + 3 < n
            && tokens[i + 1].is_punct("::")
            && let PpTokenKind::Ident(tname) = &tokens[i + 2].kind
            && tokens[i + 3].is_punct(";")
            && (is_std_c_type_ident(tname) || typedef_names.contains(tname))
        {
            out.push(tokens[i].clone());
            out.push(mk_ident(tname, true));
            out.push(mk_punct("=", true));
            out.push(mk_punct("::", true));
            out.push(mk_ident(tname, false));
            out.push(mk_punct(";", false));
            i += 4;
            continue;
        }

        // Pack bitfields inside C++ `struct` / `union` / `class` definitions.
        if (is_ident(&tokens[i], "struct")
            || is_ident(&tokens[i], "union")
            || is_ident(&tokens[i], "class"))
            && let is_u = is_ident(&tokens[i], "union")
            && let Some((tag_name, open_b)) = if i + 2 < n
                && let PpTokenKind::Ident(tn) = &tokens[i + 1].kind
                && tokens[i + 2].is_punct("{")
            {
                Some((tn.clone(), i + 2))
            } else if i + 1 < n && tokens[i + 1].is_punct("{") {
                Some((String::new(), i + 1))
            } else {
                None
            }
            && let Some(close_b) = find_matching_close(tokens, open_b, "{", "}")
        {
            let (norm_body, had_bf) = normalize_cxx_class_bitfields(
                &tokens[open_b + 1..close_b],
                is_u,
                &tag_name,
                &mut bf_tracker,
            )?;
            if had_bf && !tag_name.is_empty() {
                bf_tracker.bitfield_tags.insert(tag_name);
            }
            out.extend_from_slice(&tokens[i..=open_b]);
            out.extend(norm_body);
            out.push(tokens[close_b].clone());
            i = close_b + 1;
            continue;
        }

        // Track `typedef struct Tag Alias;` for bitfield aggregates in C++.
        if is_ident(&tokens[i], "typedef")
            && i + 4 < n
            && (is_ident(&tokens[i + 1], "struct") || is_ident(&tokens[i + 1], "union"))
            && let PpTokenKind::Ident(tag) = &tokens[i + 2].kind
            && let PpTokenKind::Ident(alias) = &tokens[i + 3].kind
            && tokens[i + 4].is_punct(";")
            && bf_tracker.bitfield_tags.contains(tag)
        {
            bf_tracker.bitfield_typedefs.insert(alias.clone());
        }

        out.push(tokens[i].clone());
        i += 1;
    }

    verify_no_nonzero_bitfield_initializers(
        &out,
        &bf_tracker.bitfield_tags,
        &bf_tracker.bitfield_typedefs,
    )?;

    Ok(out)
}

/// C99/C11 normalizations for `gpucc_ir::hir`:
/// - Forward `struct Tag;` / `union Tag;` / `typedef struct Tag Alias;`, inline nested aggregates,
///   and LP64 C bitfields are now lowered natively by `gpucc_ir::hir` & `gpucc_ir::c99_ext`!
/// - Rewrites bare function-type typedefs `typedef Ret FnName(Params...);` ->
///   `typedef Ret (*FnName)(Params...);` (collapsing `FnName *` -> `FnName`), and
/// - Names unnamed array parameters in function prototypes (`extern char *tmpnam(char[20]);`).
fn normalize_c_tokens(tokens: &[PpToken]) -> Result<Vec<PpToken>, String> {
    let n = tokens.len();
    let mut fn_type_typedefs: HashSet<String> = HashSet::new();
    let mut opaque_vec_aliases: HashSet<String> = HashSet::new();
    let mut out: Vec<PpToken> = Vec::with_capacity(n + 32);

    let mut stmt_start = 0usize;
    let mut i = 0usize;
    let mut brace_d = 0i32;
    let mut paren_d = 0i32;
    let mut bracket_d = 0i32;
    let mut saw_func_body_at_top = false;

    while i < n {
        let tok = &tokens[i];
        if tok.is_punct("(") {
            paren_d += 1;
        } else if tok.is_punct(")") {
            paren_d = (paren_d - 1).max(0);
        } else if tok.is_punct("[") {
            bracket_d += 1;
        } else if tok.is_punct("]") {
            bracket_d = (bracket_d - 1).max(0);
        } else if tok.is_punct("{") {
            if brace_d == 0
                && paren_d == 0
                && bracket_d == 0
                && i > stmt_start
                && tokens[i - 1].is_punct(")")
            {
                saw_func_body_at_top = true;
            }
            brace_d += 1;
        } else if tok.is_punct("}") {
            brace_d = (brace_d - 1).max(0);
            if brace_d == 0 && paren_d == 0 && bracket_d == 0 && saw_func_body_at_top {
                saw_func_body_at_top = false;
                let end = i + 1;
                if !drop_unrepresentable_vector_decl(&tokens[stmt_start..end], &mut opaque_vec_aliases)? {
                    process_c_top_item(&tokens[stmt_start..end], &mut fn_type_typedefs, &mut out);
                }
                stmt_start = end;
                i = end;
                continue;
            }
        } else if brace_d == 0 && paren_d == 0 && bracket_d == 0 && tok.is_punct(";") {
            let end = i + 1;
            if !drop_unrepresentable_vector_decl(&tokens[stmt_start..end], &mut opaque_vec_aliases)? {
                    process_c_top_item(&tokens[stmt_start..end], &mut fn_type_typedefs, &mut out);
                }
            stmt_start = end;
            i = end;
            continue;
        }
        i += 1;
    }

    if stmt_start < n {
        if !drop_unrepresentable_vector_decl(&tokens[stmt_start..n], &mut opaque_vec_aliases)? {
            process_c_top_item(&tokens[stmt_start..n], &mut fn_type_typedefs, &mut out);
        }
    }

    Ok(out)
}

/// GCC / Clang AArch64 builtin vector & ACLE opaque register types `gpucc-ir` has no
/// representation for: fixed 128-bit AdvSIMD `__Float32x4_t` / `__Float64x2_t`, sizeless SVE
/// `__SV*_t`, and `<arm_acle.h>` 512-bit `__arm_data512_t`.
fn is_unrepresentable_builtin_vector_type(name: &str) -> bool {
    matches!(name, "__Float32x4_t" | "__Float64x2_t" | "__arm_data512_t")
        || (name.starts_with("__SV") && name.ends_with("_t"))
}

/// glibc 2.38+ `<bits/math-vector.h>` declares the vector math ABI (`typedef __Float32x4_t
/// __f32x4_t;`, `__f32x4_t _ZGVnN4v_cosf (__f32x4_t);`, SVE variants) for the compiler's
/// auto-vectorizer. Body-less file-scope declarations that mention such a type (directly or via an
/// alias declared this way) are dropped: nothing can reference them without naming the type, and
/// any other mention (a definition, a body) is a hard error. Returns `true` if `item` was dropped.
fn drop_unrepresentable_vector_decl(
    item: &[PpToken],
    opaque_vec_aliases: &mut HashSet<String>,
) -> Result<bool, String> {
    let mention = item.iter().find_map(|t| match &t.kind {
        PpTokenKind::Ident(id)
            if is_unrepresentable_builtin_vector_type(id) || opaque_vec_aliases.contains(id) =>
        {
            Some(id.clone())
        }
        _ => None,
    });
    let Some(name) = mention else {
        return Ok(false);
    };
    let is_plain_decl = item.last().is_some_and(|t| t.is_punct(";"))
        && !item.iter().any(|t| t.is_punct("{") || t.is_punct("="));
    if !is_plain_decl {
        return Err(format!(
            "unsupported AArch64 builtin vector type `{name}`: `gpucc-ir` has no AdvSIMD / SVE register types"
        ));
    }
    if is_ident(&item[0], "typedef")
        && item.len() >= 3
        && let PpTokenKind::Ident(alias) = &item[item.len() - 2].kind
    {
        opaque_vec_aliases.insert(alias.clone());
    }
    Ok(true)
}

fn process_c_top_item(
    raw_item: &[PpToken],
    fn_type_typedefs: &mut HashSet<String>,
    out: &mut Vec<PpToken>,
) {
    if raw_item.is_empty() {
        return;
    }

    let collapsed_buf: Vec<PpToken>;
    let item: &[PpToken] = if !fn_type_typedefs.is_empty() {
        let mut tmp = Vec::with_capacity(raw_item.len());
        let mut idx = 0usize;
        while idx < raw_item.len() {
            if idx + 1 < raw_item.len()
                && let PpTokenKind::Ident(id) = &raw_item[idx].kind
                && fn_type_typedefs.contains(id)
                && raw_item[idx + 1].is_punct("*")
            {
                tmp.push(raw_item[idx].clone());
                idx += 2;
                continue;
            }
            tmp.push(raw_item[idx].clone());
            idx += 1;
        }
        collapsed_buf = tmp;
        &collapsed_buf
    } else {
        raw_item
    };

    // Bare function-type typedef `typedef Ret FnName(Params...);` (or `typedef Ret (FnName)(Params...);`)
    // -> `typedef Ret (*FnName)(Params...);`.
    if item.len() >= 6
        && is_ident(&item[0], "typedef")
        && item.last().is_some_and(|t| t.is_punct(";"))
    {
        let mut d = 0i32;
        let mut first_lp = None;
        for (idx, tok) in item.iter().enumerate().skip(1) {
            if tok.is_punct("(") || tok.is_punct("{") || tok.is_punct("[") {
                if d == 0 && tok.is_punct("(") && first_lp.is_none() {
                    first_lp = Some(idx);
                }
                d += 1;
            } else if tok.is_punct(")") || tok.is_punct("}") || tok.is_punct("]") {
                d = (d - 1).max(0);
            }
        }
        if let Some(lp) = first_lp {
            // Form A: `typedef Ret FnName(Params...);`
            if lp >= 3
                && let PpTokenKind::Ident(fn_alias) = &item[lp - 1].kind
                && !matches!(
                    fn_alias.as_str(),
                    "__attribute__"
                        | "__attribute"
                        | "typeof"
                        | "__typeof__"
                        | "__typeof"
                        | "_Alignas"
                        | "alignas"
                )
                && let Some(rp) = find_matching_close(item, lp, "(", ")")
                && rp + 2 == item.len()
            {
                fn_type_typedefs.insert(fn_alias.clone());
                let mut proto_like = Vec::with_capacity(item.len() + 3);
                proto_like.extend_from_slice(&item[..lp - 1]);
                proto_like.push(mk_punct("(", true));
                proto_like.push(mk_punct("*", false));
                proto_like.push(mk_ident(fn_alias, false));
                proto_like.push(mk_punct(")", false));
                let norm_tail = normalize_prototype_unnamed_array_params(&item[lp - 1..]);
                proto_like.extend_from_slice(&norm_tail[1..]);
                out.extend(proto_like);
                return;
            }
            // Form B: `typedef Ret (FnName)(Params...);`
            if lp >= 2
                && lp + 3 < item.len()
                && let PpTokenKind::Ident(fn_alias) = &item[lp + 1].kind
                && item[lp + 2].is_punct(")")
                && item[lp + 3].is_punct("(")
                && let Some(rp2) = find_matching_close(item, lp + 3, "(", ")")
                && rp2 + 2 == item.len()
            {
                fn_type_typedefs.insert(fn_alias.clone());
                let mut proto_like = Vec::with_capacity(item.len() + 2);
                proto_like.extend_from_slice(&item[..lp]);
                proto_like.push(mk_punct("(", true));
                proto_like.push(mk_punct("*", false));
                proto_like.push(mk_ident(fn_alias, false));
                proto_like.push(mk_punct(")", false));
                let mut synth = Vec::with_capacity(1 + (item.len() - (lp + 3)));
                synth.push(mk_ident(fn_alias, true));
                synth.extend_from_slice(&item[lp + 3..]);
                let norm_tail = normalize_prototype_unnamed_array_params(&synth);
                proto_like.extend_from_slice(&norm_tail[1..]);
                out.extend(proto_like);
                return;
            }
        }
    }

    let is_func_def = item.last().is_some_and(|t| t.is_punct("}"));
    if !is_func_def {
        out.extend(normalize_prototype_unnamed_array_params(item));
    } else {
        out.extend_from_slice(item);
    }
}

/// Rewrite unnamed array parameters in function prototypes (`extern char *tmpnam(char[20]);`
/// -> `extern char *tmpnam(char __gpucc_arr_p0[20]);`).
fn normalize_prototype_unnamed_array_params(item: &[PpToken]) -> Vec<PpToken> {
    let mut d = 0i32;
    let mut lparen = None;
    for (idx, tok) in item.iter().enumerate() {
        if tok.is_punct("(") {
            if d == 0 && lparen.is_none() {
                let is_fn_ptr = item.get(idx + 1).is_some_and(|n| n.is_punct("*"));
                if !is_fn_ptr {
                    lparen = Some(idx);
                }
            }
            d += 1;
        } else if tok.is_punct(")") {
            d = (d - 1).max(0);
        } else if d == 0 && tok.is_punct("=") {
            return item.to_vec();
        }
    }
    let Some(lp) = lparen else {
        return item.to_vec();
    };
    let Some(rp) = find_matching_close(item, lp, "(", ")") else {
        return item.to_vec();
    };
    if rp + 1 >= item.len() || !item[rp + 1].is_punct(";") {
        return item.to_vec();
    }

    let mut out = Vec::with_capacity(item.len() + 4);
    out.extend_from_slice(&item[..=lp]);

    let mut seg_start = lp + 1;
    let mut pd = 0i32;
    let mut param_idx = 0u32;
    for idx in (lp + 1)..=rp {
        let at_end = idx == rp;
        let is_comma = !at_end && pd == 0 && item[idx].is_punct(",");
        if !at_end {
            if item[idx].is_punct("(") || item[idx].is_punct("[") {
                pd += 1;
            } else if item[idx].is_punct(")") || item[idx].is_punct("]") {
                pd = (pd - 1).max(0);
            }
        }
        if at_end || is_comma {
            let param = &item[seg_start..idx];
            if param.last().is_some_and(|t| t.is_punct("]"))
                && let Some(lbr) = param.iter().position(|t| t.is_punct("["))
                && lbr >= 1
            {
                let prev = &param[lbr - 1];
                let prev_is_type_kw = prev.is_punct("*")
                    || matches!(
                        &prev.kind,
                        PpTokenKind::Ident(s)
                            if matches!(
                                s.as_str(),
                                "char"
                                    | "short"
                                    | "int"
                                    | "long"
                                    | "signed"
                                    | "unsigned"
                                    | "float"
                                    | "double"
                                    | "bool"
                                    | "_Bool"
                                    | "const"
                                    | "volatile"
                                    | "restrict"
                                    | "__restrict"
                                    | "__restrict__"
                            )
                    );
                if prev_is_type_kw {
                    out.extend_from_slice(&param[..lbr]);
                    out.push(mk_ident(&format!("__gpucc_arr_p{param_idx}"), true));
                    out.extend_from_slice(&param[lbr..]);
                } else {
                    out.extend_from_slice(param);
                }
            } else {
                out.extend_from_slice(param);
            }
            if is_comma {
                out.push(item[idx].clone());
            }
            param_idx += 1;
            seg_start = idx + 1;
        }
    }

    out.extend_from_slice(&item[rp..]);
    out
}

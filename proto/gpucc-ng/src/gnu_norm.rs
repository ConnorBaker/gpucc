//! Preprocessed GNU / glibc C & C++ token-stream normalizer for `gpucc-ir`.
//!
//! `gpucc-ng -E` always emits the raw, untouched [`gpucc_preproc::PreprocOutput::text`].
//! When compiling to `gpucc-ir`, this pass lowers GNU C/C++ header extensions present in real
//! Nixpkgs `glibc.dev` (`<stdint.h>`, `<stddef.h>`, `<stdarg.h>`, `<limits.h>`, `<stdio.h>`, ...)
//! into canonical C99 / C++17 source while extracting any top-level `asm("...")` module blocks
//! for in-memory assembly by `gpucc-as`.

use std::collections::HashSet;

use gpucc_preproc::{PpToken, PpTokenKind, lex_tokens_from_str, render_tokens_to_text};

/// Normalized TU ready for `gpucc-ir`, plus any top-level `asm("...")` blocks for `gpucc-as`.
#[derive(Debug, Clone)]
pub struct NormalizedIrSource {
    pub source: String,
    pub top_level_asms: Vec<String>,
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
            // Preserve UTF-8 codepoints cleanly.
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
fn find_matching_close(tokens: &[PpToken], open_idx: usize, open_p: &str, close_p: &str) -> Option<usize> {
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

/// Render preprocessed `.S` assembly tokens preserving line breaks and adjacent assembly syntax
/// (`.text`, `.globl`, `@function`, `#15`, `%rdi`) without inserting C punctuator spaces between
/// `.` and directive names or `#` and immediate numbers.
pub fn render_asm_tokens_to_text(tokens: &[PpToken]) -> String {
    if tokens.is_empty() {
        return String::new();
    }
    let is_word_like = |t: &PpToken| {
        matches!(
            t.kind,
            PpTokenKind::Ident(_) | PpTokenKind::PpNumber(_)
        )
    };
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
pub fn normalize_text_for_ir(raw_text: &str, file_label: &str, is_cxx: bool) -> NormalizedIrSource {
    match lex_tokens_from_str(raw_text, file_label) {
        Ok(tokens) => normalize_tokens_for_ir(&tokens, is_cxx),
        Err(_) => NormalizedIrSource {
            source: raw_text.to_string(),
            top_level_asms: Vec::new(),
        },
    }
}

/// Normalize `gpucc-preproc` `PpToken` stream into canonical C99 / C++17 text for `gpucc-ir`.
pub fn normalize_tokens_for_ir(tokens: &[PpToken], is_cxx: bool) -> NormalizedIrSource {
    // Pass 1: Strip `#pragma` lines, `__attribute__((...))`, `[[...]]`, `__extension__`,
    // `register`, `_Noreturn` / `__noreturn__`, non-statement asm-labels, and map compiler-builtin
    // types (`__builtin_va_list`, `_Float*`, `__int128`), while extracting top-level `asm("...")`.
    let mut p1: Vec<PpToken> = Vec::with_capacity(tokens.len());
    let mut top_level_asms: Vec<String> = Vec::new();

    let mut brace_depth = 0i32;
    let mut paren_depth = 0i32;
    let mut bracket_depth = 0i32;
    let mut cuda_lll_depth = 0u32;

    let mut i = 0usize;
    let n = tokens.len();
    while i < n {
        let tok = &tokens[i];

        // Drop `#pragma ...` lines emitted into the preprocessed stream (`gpucc-ir` skips `#...`
        // lines, and dropping them here keeps token depth tracking exact).
        if tok.pragma_line {
            i += 1;
            continue;
        }

        // Re-fuse CUDA `<<<` / `>>>` triple-chevron kernel launch delimiters that C11 maximal-munch
        // lexed as `<<` + `<` and `>>` + `>` (tracking `cuda_lll_depth` so 3-level nested C++
        // templates `A<B<C<T>>>` are never mistaken for `>>>`!).
        if tok.is_punct("<<")
            && i + 1 < n
            && tokens[i + 1].is_punct("<")
            && !tokens[i + 1].leading_space
        {
            p1.push(PpToken::new(
                PpTokenKind::Punct("<<<".to_string()),
                tok.leading_space,
                tok.starts_line,
                tok.line,
            ));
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
            p1.push(PpToken::new(
                PpTokenKind::Punct(">>>".to_string()),
                tok.leading_space,
                tok.starts_line,
                tok.line,
            ));
            cuda_lll_depth -= 1;
            i += 2;
            continue;
        }

        // Strip GNU `__attribute__((...))` / `__attribute((...))`.
        if is_any_attr_kw(tok) && i + 1 < n && tokens[i + 1].is_punct("(") {
            if let Some(close) = find_matching_close(tokens, i + 1, "(", ")") {
                i = close + 1;
                continue;
            }
        }

        // Strip C23 / C++11 `[[ ... ]]` attributes.
        if tok.is_punct("[")
            && i + 1 < n
            && tokens[i + 1].is_punct("[")
            && !tokens[i + 1].leading_space
            && let Some(outer_close) = find_matching_close(tokens, i, "[", "]")
            && outer_close >= i + 3
            && tokens[outer_close - 1].is_punct("]")
        {
            i = outer_close + 1;
            continue;
        }

        // Strip benign GNU / C11 specifiers ignored by `gpucc-ir`.
        if matches!(
            &tok.kind,
            PpTokenKind::Ident(s)
                if matches!(
                    s.as_str(),
                    "__extension__" | "register" | "_Noreturn" | "__inline" | "__inline__"
                )
        ) {
            if matches!(&tok.kind, PpTokenKind::Ident(s) if s == "__inline" || s == "__inline__") {
                p1.push(mk_ident("inline", tok.leading_space));
            }
            i += 1;
            continue;
        }

        // Handle `asm` / `__asm` / `__asm__`:
        // 1. At top-level (`brace_depth == 0 && paren_depth == 0 && bracket_depth == 0`) AND
        //    at statement start (`p1` empty or last emitted token is `;` or `}`):
        //    extract module-level `asm("...");` for `gpucc-as`!
        // 2. When NOT at statement start (i.e. inside a declaration after `)` or an identifier,
        //    such as `extern int foo(void) __asm__("" "foo64");` or `register long x0 __asm__("x0")`):
        //    strip the asm-label `asm(...)`!
        // 3. Inside a function body (`brace_depth > 0`) at statement start: keep intact for `gpucc-ir`!
        if is_any_asm_kw(tok) {
            let mut after_kw = i + 1;
            if after_kw < n && is_any_volatile_kw(&tokens[after_kw]) {
                after_kw += 1;
            }
            if after_kw < n
                && tokens[after_kw].is_punct("(")
                && let Some(close_paren) = find_matching_close(tokens, after_kw, "(", ")")
            {
                let at_stmt_start = p1.last().is_none_or(|prev| {
                    prev.is_punct(";") || prev.is_punct("{") || prev.is_punct("}") || prev.is_punct(":")
                });
                let at_top_level = brace_depth == 0 && paren_depth == 0 && bracket_depth == 0;

                if at_top_level && at_stmt_start {
                    let mut asm_body = String::new();
                    for st in &tokens[after_kw + 1..close_paren] {
                        if let PpTokenKind::StringLit(lit) = &st.kind {
                            asm_body.push_str(&decode_c_string_literal(lit));
                        }
                    }
                    if !asm_body.trim().is_empty() {
                        top_level_asms.push(asm_body);
                    }
                    i = close_paren + 1;
                    if i < n && tokens[i].is_punct(";") {
                        i += 1;
                    }
                    continue;
                } else if !at_stmt_start {
                    // Asm-label rename on declaration: strip `__asm__("...")`.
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
            p1.push(mk_ident("void", tok.leading_space));
            p1.push(mk_punct("*", true));
            i += 4;
            continue;
        }

        // Map GCC compiler-internal builtin types used in `<stdarg.h>` and `<bits/floatn.h>`.
        if let PpTokenKind::Ident(ident) = &tok.kind {
            match ident.as_str() {
                "__builtin_va_list" => {
                    p1.push(mk_ident("void", tok.leading_space));
                    p1.push(mk_punct("*", true));
                    i += 1;
                    continue;
                }
                "_Float16" | "_Float32" => {
                    p1.push(mk_ident("float", tok.leading_space));
                    i += 1;
                    continue;
                }
                "_Float64" | "_Float32x" | "_Float64x" | "_Float128" | "__float128" => {
                    p1.push(mk_ident("double", tok.leading_space));
                    i += 1;
                    continue;
                }
                "__int128" | "__int128_t" => {
                    p1.push(mk_ident("long", tok.leading_space));
                    i += 1;
                    continue;
                }
                "__uint128_t" => {
                    p1.push(mk_ident("unsigned", tok.leading_space));
                    p1.push(mk_ident("long", true));
                    i += 1;
                    continue;
                }
                _ => {}
            }
        }

        // Canonicalize multi-word integer specifier orderings (`short unsigned` -> `unsigned short`,
        // `int unsigned` -> `unsigned int`, `char unsigned` -> `unsigned char`, and `signed` variants)
        // so `gpucc_ir::expr_ansv::try_parse_type_slice` accepts GCC's `__UINT16_TYPE__` (`short unsigned int`).
        if let PpTokenKind::Ident(w0) = &tok.kind
            && matches!(w0.as_str(), "short" | "int" | "char")
            && i + 1 < n
            && let PpTokenKind::Ident(w1) = &tokens[i + 1].kind
            && matches!(w1.as_str(), "unsigned" | "signed" | "__signed" | "__signed__")
        {
            let sign_kw = if w1 == "unsigned" { "unsigned" } else { "signed" };
            p1.push(mk_ident(sign_kw, tok.leading_space));
            p1.push(mk_ident(w0, true));
            i += 2;
            continue;
        }

        if tok.is_punct("{") {
            brace_depth += 1;
        } else if tok.is_punct("}") {
            brace_depth = (brace_depth - 1).max(0);
        } else if tok.is_punct("(") {
            paren_depth += 1;
        } else if tok.is_punct(")") {
            paren_depth = (paren_depth - 1).max(0);
        } else if tok.is_punct("[") {
            bracket_depth += 1;
        } else if tok.is_punct("]") {
            bracket_depth = (bracket_depth - 1).max(0);
        }

        p1.push(tok.clone());
        i += 1;
    }

    let final_tokens = if is_cxx {
        normalize_cxx_tokens(&p1)
    } else {
        normalize_c_tokens(&p1)
    };

    NormalizedIrSource {
        source: render_tokens_to_text(&final_tokens),
        top_level_asms,
    }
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

/// C++17/20 normalizations for `gpucc_ir::cxx_frontend` (e.g. `<cstdint>` `using ::int32_t;`).
fn normalize_cxx_tokens(tokens: &[PpToken]) -> Vec<PpToken> {
    let mut typedef_names: HashSet<String> = HashSet::new();
    let n = tokens.len();
    for idx in 0..n {
        if is_ident(&tokens[idx], "typedef") {
            let mut semi = idx + 1;
            let mut d = 0i32;
            while semi < n {
                if tokens[semi].is_punct("{") || tokens[semi].is_punct("(") || tokens[semi].is_punct("[") {
                    d += 1;
                } else if tokens[semi].is_punct("}") || tokens[semi].is_punct(")") || tokens[semi].is_punct("]") {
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
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}

/// C99/C11 normalizations for `gpucc_ir::hir` (`glibc.dev` `<stdint.h>` & `<stdio.h>` compatibility):
/// 1. Forward `struct Tag;` / `union Tag;`: elided if defined later in the TU, or emitted once as an
///    opaque 1-byte `{ char __gpucc_opaque; }` definition if never defined (`struct _IO_marker;`).
/// 2. Self-referential pointer fields `struct Tag *field` inside `struct Tag { ... }`: rewritten to
///    `void *field` (identical 8-byte LP64 pointer layout, avoiding premature `struct_by_name` lookup).
/// 3. Nested inline `struct/union [InnerTag] { ... } field;` inside an enclosing `struct`/`union`:
///    hoisted to a top-level `struct/union __gpucc_inline_agg_N { ... };` immediately preceding the
///    enclosing top-level declaration (`__mbstate_t` in `<stdio.h>`).
/// 4. Bitfields `Type field : W;` inside `struct`/`union`: `W % 8 == 0 && W < 32` -> `unsigned char field[W/8];`
///    (preserving exact 216-byte `struct _IO_FILE` layout for `int _flags2 : 24;`), otherwise `: W` elided.
/// 5. Unnamed array parameters in prototypes `(char[20])` (`tmpnam` in `<stdio.h>`): named `(char __gpucc_arr_p[20])`.
fn normalize_c_tokens(tokens: &[PpToken]) -> Vec<PpToken> {
    let n = tokens.len();
    let mut defined_structs: HashSet<String> = HashSet::new();
    let mut defined_unions: HashSet<String> = HashSet::new();

    for idx in 0..n.saturating_sub(2) {
        if is_ident(&tokens[idx], "struct")
            && let PpTokenKind::Ident(tag) = &tokens[idx + 1].kind
            && tokens[idx + 2].is_punct("{")
        {
            defined_structs.insert(tag.clone());
        } else if is_ident(&tokens[idx], "union")
            && let PpTokenKind::Ident(tag) = &tokens[idx + 1].kind
            && tokens[idx + 2].is_punct("{")
        {
            defined_unions.insert(tag.clone());
        }
    }

    let mut emitted_opaque_structs: HashSet<String> = HashSet::new();
    let mut emitted_opaque_unions: HashSet<String> = HashSet::new();
    let mut completed_structs: HashSet<String> = HashSet::new();
    let mut completed_unions: HashSet<String> = HashSet::new();
    let mut fn_type_typedefs: HashSet<String> = HashSet::new();
    let mut deferred_tag_typedefs: Vec<(bool, String, Vec<PpToken>)> = Vec::new();
    let mut inline_agg_counter = 0u32;

    // Split top-level statements/declarations so hoisted nested inline aggregates can be placed
    // immediately before the enclosing top-level `typedef` / `struct` / `union`.
    let mut out: Vec<PpToken> = Vec::with_capacity(n + 64);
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
                process_c_top_item(
                    &tokens[stmt_start..end],
                    &defined_structs,
                    &defined_unions,
                    &mut emitted_opaque_structs,
                    &mut emitted_opaque_unions,
                    &mut completed_structs,
                    &mut completed_unions,
                    &mut fn_type_typedefs,
                    &mut deferred_tag_typedefs,
                    &mut inline_agg_counter,
                    &mut out,
                );
                stmt_start = end;
                i = end;
                continue;
            }
        } else if brace_d == 0 && paren_d == 0 && bracket_d == 0 && tok.is_punct(";") {
            let end = i + 1;
            process_c_top_item(
                &tokens[stmt_start..end],
                &defined_structs,
                &defined_unions,
                &mut emitted_opaque_structs,
                &mut emitted_opaque_unions,
                &mut completed_structs,
                &mut completed_unions,
                &mut fn_type_typedefs,
                &mut deferred_tag_typedefs,
                &mut inline_agg_counter,
                &mut out,
            );
            stmt_start = end;
            i = end;
            continue;
        }
        i += 1;
    }

    if stmt_start < n {
        process_c_top_item(
            &tokens[stmt_start..n],
            &defined_structs,
            &defined_unions,
            &mut emitted_opaque_structs,
            &mut emitted_opaque_unions,
            &mut completed_structs,
            &mut completed_unions,
            &mut fn_type_typedefs,
            &mut deferred_tag_typedefs,
            &mut inline_agg_counter,
            &mut out,
        );
    }

    for (_, _, leftover) in deferred_tag_typedefs {
        out.extend(leftover);
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn process_c_top_item(
    raw_item: &[PpToken],
    defined_structs: &HashSet<String>,
    defined_unions: &HashSet<String>,
    emitted_opaque_structs: &mut HashSet<String>,
    emitted_opaque_unions: &mut HashSet<String>,
    completed_structs: &mut HashSet<String>,
    completed_unions: &mut HashSet<String>,
    fn_type_typedefs: &mut HashSet<String>,
    deferred_tag_typedefs: &mut Vec<(bool, String, Vec<PpToken>)>,
    inline_agg_counter: &mut u32,
    out: &mut Vec<PpToken>,
) {
    if raw_item.is_empty() {
        return;
    }

    // Rewrite `FnTypeAlias *` -> `FnTypeAlias` for any bare function-type `typedef Ret FnTypeAlias(Params);`
    // lowered earlier to `typedef Ret (*FnTypeAlias)(Params);` (e.g. `cookie_read_function_t *read;`).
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

    // 0a. Bare function-type typedef `typedef Ret FnName(Params...);` (e.g. glibc `<stdio.h>`
    //     `cookie_read_function_t`): lower to function-pointer typedef `typedef Ret (*FnName)(Params...);`!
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
        if let Some(lp) = first_lp
            && lp >= 3
            && let PpTokenKind::Ident(fn_alias) = &item[lp - 1].kind
            && let Some(rp) = find_matching_close(item, lp, "(", ")")
            && rp + 2 == item.len()
        {
            ensure_opaque_forward_tags_in_slice(
                item,
                defined_structs,
                defined_unions,
                emitted_opaque_structs,
                emitted_opaque_unions,
                out,
            );
            fn_type_typedefs.insert(fn_alias.clone());
            let mut proto_like = Vec::with_capacity(item.len() + 3);
            proto_like.extend_from_slice(&item[..lp - 1]);
            proto_like.push(mk_punct("(", true));
            proto_like.push(mk_punct("*", false));
            proto_like.push(mk_ident(fn_alias, false));
            proto_like.push(mk_punct(")", false));
            let norm_tail = normalize_prototype_unnamed_array_params(&item[lp - 1..]);
            // `norm_tail` starts with `fn_alias (` -> append from `(` onward (`norm_tail[1..]`).
            proto_like.extend_from_slice(&norm_tail[1..]);
            out.extend(proto_like);
            return;
        }
    }

    // 0. Forward `typedef struct Tag [*...] Alias;` where `struct Tag { ... }` is defined later
    //    in the TU (e.g. `<bits/types/FILE.h>` `typedef struct _IO_FILE FILE;` preceding
    //    `<bits/types/struct_FILE.h>` `struct _IO_FILE { ... };`): defer until `struct Tag { ... }`
    //    is emitted so `gpucc-ir` resolves the complete aggregate layout!
    if item.len() >= 5
        && is_ident(&item[0], "typedef")
        && (is_ident(&item[1], "struct") || is_ident(&item[1], "union"))
        && let PpTokenKind::Ident(tag) = &item[2].kind
        && !item[3].is_punct("{")
        && item.last().is_some_and(|t| t.is_punct(";"))
    {
        let is_u = is_ident(&item[1], "union");
        let defined_later = if is_u {
            defined_unions.contains(tag) && !completed_unions.contains(tag)
        } else {
            defined_structs.contains(tag) && !completed_structs.contains(tag)
        };
        if defined_later {
            deferred_tag_typedefs.push((is_u, tag.clone(), item.to_vec()));
            return;
        }
    }

    // 1. Bare forward declaration `struct Tag;` or `union Tag;`.
    if item.len() == 3
        && (is_ident(&item[0], "struct") || is_ident(&item[0], "union"))
        && let PpTokenKind::Ident(tag) = &item[1].kind
        && item[2].is_punct(";")
    {
        let is_union = is_ident(&item[0], "union");
        let is_defined = if is_union {
            defined_unions.contains(tag)
        } else {
            defined_structs.contains(tag)
        };
        if is_defined {
            // Defined later in this TU; drop the redundant forward declaration.
            return;
        }
        let seen = if is_union {
            emitted_opaque_unions
        } else {
            emitted_opaque_structs
        };
        if seen.insert(tag.clone()) {
            out.push(mk_ident(if is_union { "union" } else { "struct" }, true));
            out.push(mk_ident(tag, true));
            out.push(mk_punct("{", true));
            out.push(mk_ident("char", true));
            out.push(mk_ident("__gpucc_opaque", true));
            out.push(mk_punct(";", false));
            out.push(mk_punct("}", true));
            out.push(mk_punct(";", false));
        }
        return;
    }

    // 2. Check if this top-level item contains an aggregate `{ ... }` definition
    //    (e.g. `struct S { ... };` or `typedef struct [S] { ... } Alias;`).
    let is_func_def = item.last().is_some_and(|t| t.is_punct("}"));
    if !is_func_def
        && let Some(agg_kw_pos) = item
            .iter()
            .position(|t| is_ident(t, "struct") || is_ident(t, "union"))
    {
        let self_tag = if agg_kw_pos + 2 < item.len()
            && let PpTokenKind::Ident(tag) = &item[agg_kw_pos + 1].kind
            && item[agg_kw_pos + 2].is_punct("{")
        {
            Some((is_ident(&item[agg_kw_pos], "union"), tag.as_str(), agg_kw_pos + 2))
        } else if agg_kw_pos + 1 < item.len() && item[agg_kw_pos + 1].is_punct("{") {
            Some((is_ident(&item[agg_kw_pos], "union"), "", agg_kw_pos + 1))
        } else {
            None
        };

        if let Some((self_is_union, self_name, open_b)) = self_tag
            && let Some(close_b) = find_matching_close(item, open_b, "{", "}")
        {
            let mut hoisted: Vec<PpToken> = Vec::new();
            let norm_body = normalize_c_aggregate_body(
                &item[open_b + 1..close_b],
                self_is_union,
                self_name,
                defined_structs,
                defined_unions,
                completed_structs,
                completed_unions,
                emitted_opaque_structs,
                emitted_opaque_unions,
                inline_agg_counter,
                &mut hoisted,
            );
            out.extend(hoisted);
            out.extend_from_slice(&item[..=open_b]);
            out.extend(norm_body);
            out.extend_from_slice(&item[close_b..]);
            if !self_name.is_empty() {
                if self_is_union {
                    completed_unions.insert(self_name.to_string());
                } else {
                    completed_structs.insert(self_name.to_string());
                }
                let mut remaining = Vec::with_capacity(deferred_tag_typedefs.len());
                for (is_u, tname, td_toks) in deferred_tag_typedefs.drain(..) {
                    if is_u == self_is_union && tname == self_name {
                        out.extend(td_toks);
                    } else {
                        remaining.push((is_u, tname, td_toks));
                    }
                }
                *deferred_tag_typedefs = remaining;
            }
            return;
        }
    }

    // 3. Function prototype (ends with `;` and has top-level `(...)`):
    //    ensure any unnamed array parameters like `char[20]` get a dummy identifier `char __arr_p[20]`,
    //    and ensure any undeclared `struct Tag *` parameter/return types have an opaque definition!
    ensure_opaque_forward_tags_in_slice(
        item,
        defined_structs,
        defined_unions,
        emitted_opaque_structs,
        emitted_opaque_unions,
        out,
    );

    if !is_func_def {
        out.extend(normalize_prototype_unnamed_array_params(item));
    } else {
        out.extend_from_slice(item);
    }
}

#[allow(clippy::too_many_arguments)]
fn normalize_c_aggregate_body(
    body: &[PpToken],
    self_is_union: bool,
    self_name: &str,
    defined_structs: &HashSet<String>,
    defined_unions: &HashSet<String>,
    completed_structs: &HashSet<String>,
    completed_unions: &HashSet<String>,
    emitted_opaque_structs: &mut HashSet<String>,
    emitted_opaque_unions: &mut HashSet<String>,
    inline_agg_counter: &mut u32,
    hoisted: &mut Vec<PpToken>,
) -> Vec<PpToken> {
    let mut norm = Vec::with_capacity(body.len());
    let mut f_start = 0usize;
    let mut idx = 0usize;
    let mut d = 0i32;

    while idx < body.len() {
        if body[idx].is_punct("{") || body[idx].is_punct("(") || body[idx].is_punct("[") {
            d += 1;
        } else if body[idx].is_punct("}") || body[idx].is_punct(")") || body[idx].is_punct("]") {
            d = (d - 1).max(0);
        } else if d == 0 && body[idx].is_punct(";") {
            let field = &body[f_start..=idx];
            normalize_single_aggregate_field(
                field,
                self_is_union,
                self_name,
                defined_structs,
                defined_unions,
                completed_structs,
                completed_unions,
                emitted_opaque_structs,
                emitted_opaque_unions,
                inline_agg_counter,
                hoisted,
                &mut norm,
            );
            f_start = idx + 1;
        }
        idx += 1;
    }
    if f_start < body.len() {
        norm.extend_from_slice(&body[f_start..]);
    }
    norm
}

#[allow(clippy::too_many_arguments)]
fn normalize_single_aggregate_field(
    field: &[PpToken],
    self_is_union: bool,
    self_name: &str,
    defined_structs: &HashSet<String>,
    defined_unions: &HashSet<String>,
    completed_structs: &HashSet<String>,
    completed_unions: &HashSet<String>,
    emitted_opaque_structs: &mut HashSet<String>,
    emitted_opaque_unions: &mut HashSet<String>,
    inline_agg_counter: &mut u32,
    hoisted: &mut Vec<PpToken>,
    out: &mut Vec<PpToken>,
) {
    if field.len() <= 1 {
        return;
    }

    // 1. Nested inline `struct [Tag] { ... } field_decl;` or `union [Tag] { ... } field_decl;`
    if (is_ident(&field[0], "struct") || is_ident(&field[0], "union"))
        && let Some((inner_is_union, inner_tag, open_b)) = if field.get(1).is_some_and(|t| t.is_punct("{")) {
            Some((is_ident(&field[0], "union"), None, 1usize))
        } else if field.len() > 2
            && matches!(&field[1].kind, PpTokenKind::Ident(_))
            && field[2].is_punct("{")
        {
            let PpTokenKind::Ident(ref t) = field[1].kind else {
                unreachable!()
            };
            Some((is_ident(&field[0], "union"), Some(t.clone()), 2usize))
        } else {
            None
        }
        && let Some(close_b) = find_matching_close(field, open_b, "{", "}")
    {
        let helper_tag = inner_tag.unwrap_or_else(|| {
            let id = *inline_agg_counter;
            *inline_agg_counter += 1;
            format!("__gpucc_inline_agg_{id}")
        });
        let inner_norm = normalize_c_aggregate_body(
            &field[open_b + 1..close_b],
            inner_is_union,
            &helper_tag,
            defined_structs,
            defined_unions,
            completed_structs,
            completed_unions,
            emitted_opaque_structs,
            emitted_opaque_unions,
            inline_agg_counter,
            hoisted,
        );
        let kw = if inner_is_union { "union" } else { "struct" };
        hoisted.push(mk_ident(kw, true));
        hoisted.push(mk_ident(&helper_tag, true));
        hoisted.push(mk_punct("{", true));
        hoisted.extend(inner_norm);
        hoisted.push(mk_punct("}", true));
        hoisted.push(mk_punct(";", false));

        // If `union { ... };` was an anonymous C11 member without a field name, synthesize one.
        out.push(mk_ident(kw, true));
        out.push(mk_ident(&helper_tag, true));
        if close_b + 1 < field.len() && field[close_b + 1].is_punct(";") {
            let anon_id = *inline_agg_counter;
            *inline_agg_counter += 1;
            out.push(mk_ident(&format!("__gpucc_anon_f_{anon_id}"), true));
            out.push(mk_punct(";", false));
        } else {
            out.extend_from_slice(&field[close_b + 1..]);
        }
        return;
    }

    // 2. Ensure opaque tags referenced by pointer inside fields exist, and rewrite self-referential
    //    `struct SelfName *` (or `struct SelfName **`) to `void *` (`void **`).
    ensure_opaque_forward_tags_in_slice(
        field,
        defined_structs,
        defined_unions,
        emitted_opaque_structs,
        emitted_opaque_unions,
        hoisted,
    );

    let mut rewritten: Vec<PpToken> = Vec::with_capacity(field.len());
    let mut k = 0usize;
    while k < field.len() {
        let is_s = is_ident(&field[k], "struct");
        let is_u = is_ident(&field[k], "union");
        if (is_s || is_u)
            && k + 2 < field.len()
            && let PpTokenKind::Ident(ref ftag) = field[k + 1].kind
            && field[k + 2].is_punct("*")
        {
            let is_self = !self_name.is_empty() && (is_u == self_is_union) && ftag == self_name;
            let is_not_yet_defined = if is_u {
                defined_unions.contains(ftag) && !completed_unions.contains(ftag)
            } else {
                defined_structs.contains(ftag) && !completed_structs.contains(ftag)
            };
            if is_self || is_not_yet_defined {
                rewritten.push(mk_ident("void", true));
                rewritten.push(mk_punct("*", true));
                k += 3;
                continue;
            }
        }
        rewritten.push(field[k].clone());
        k += 1;
    }

    // 3. Bitfield `Type name : width;` (or unnamed `Type : width;`).
    if let Some(colon_pos) = rewritten.iter().position(|t| t.is_punct(":")) {
        // Unnamed bitfield padding (`int : 0;`): drop if width == 0.
        if colon_pos + 2 < rewritten.len()
            && let PpTokenKind::PpNumber(num_str) = &rewritten[colon_pos + 1].kind
            && let Ok(bits) = num_str.parse::<u32>()
        {
            if bits == 0 {
                return;
            }
            let has_name = colon_pos >= 2 && matches!(rewritten[colon_pos - 1].kind, PpTokenKind::Ident(_));
            if has_name && bits % 8 == 0 && bits < 32 {
                let fname = rewritten[colon_pos - 1].spelling().to_string();
                out.push(mk_ident("unsigned", true));
                out.push(mk_ident("char", true));
                out.push(mk_ident(&fname, true));
                out.push(mk_punct("[", false));
                out.push(mk_num(&(bits / 8).to_string(), false));
                out.push(mk_punct("]", false));
                out.push(mk_punct(";", false));
                return;
            } else if has_name {
                out.extend_from_slice(&rewritten[..colon_pos]);
                out.push(mk_punct(";", false));
                return;
            }
        }
    }

    out.extend(rewritten);
}

fn ensure_opaque_forward_tags_in_slice(
    slice: &[PpToken],
    defined_structs: &HashSet<String>,
    defined_unions: &HashSet<String>,
    emitted_opaque_structs: &mut HashSet<String>,
    emitted_opaque_unions: &mut HashSet<String>,
    hoisted_out: &mut Vec<PpToken>,
) {
    for idx in 0..slice.len().saturating_sub(2) {
        let is_s = is_ident(&slice[idx], "struct");
        let is_u = is_ident(&slice[idx], "union");
        if (is_s || is_u)
            && let PpTokenKind::Ident(tag) = &slice[idx + 1].kind
            && !slice[idx + 2].is_punct("{")
        {
            let already_def = if is_u {
                defined_unions.contains(tag)
            } else {
                defined_structs.contains(tag)
            };
            if !already_def {
                let seen = if is_u {
                    &mut *emitted_opaque_unions
                } else {
                    &mut *emitted_opaque_structs
                };
                if seen.insert(tag.clone()) {
                    hoisted_out.push(mk_ident(if is_u { "union" } else { "struct" }, true));
                    hoisted_out.push(mk_ident(tag, true));
                    hoisted_out.push(mk_punct("{", true));
                    hoisted_out.push(mk_ident("char", true));
                    hoisted_out.push(mk_ident("__gpucc_opaque", true));
                    hoisted_out.push(mk_punct(";", false));
                    hoisted_out.push(mk_punct("}", true));
                    hoisted_out.push(mk_punct(";", false));
                }
            }
        }
    }
}

/// Rewrite unnamed array parameters in function prototypes (`extern char *tmpnam(char[20]);`
/// -> `extern char *tmpnam(char __gpucc_arr_p0[20]);`).
fn normalize_prototype_unnamed_array_params(item: &[PpToken]) -> Vec<PpToken> {
    // Locate the first top-level `(...)` parameter list of a prototype.
    let mut d = 0i32;
    let mut lparen = None;
    for (idx, tok) in item.iter().enumerate() {
        if tok.is_punct("(") {
            if d == 0 && lparen.is_none() {
                // Skip `(*fn)` function-pointer variable declarators.
                let is_fn_ptr = item.get(idx + 1).is_some_and(|n| n.is_punct("*"));
                if !is_fn_ptr {
                    lparen = Some(idx);
                }
            }
            d += 1;
        } else if tok.is_punct(")") {
            d = (d - 1).max(0);
        } else if d == 0 && tok.is_punct("=") {
            // Variable initializer, not a function prototype.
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

    // Split parameters at depth 0 inside `(lp + 1 .. rp)`.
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
                // Check if the token before `[` is a type keyword rather than a parameter name!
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

//! Preprocessed GNU / glibc C & C++ token-stream normalizer for `gpucc-fe`.
//!
//! The driver bypasses this pass for `-E`.
//! When compiling to `gpucc-fe`, this pass lowers GNU C/C++ header extensions present in real
//! Nixpkgs `glibc.dev` (`<stdint.h>`, `<stddef.h>`, `<stdarg.h>`, `<limits.h>`, `<stdio.h>`,
//! `<stdlib.h>`, ...) into canonical C99 / C++17 source while:
//! - Extracting top-level `asm("...")` module blocks for in-memory assembly by `gpucc-as`;
//! - Recording GNU declaration asm-labels (`int foo(int) __asm__("bar");`, glibc `__REDIRECT`)
//!   for exact ELF symbol renaming on `MirModule`;
//! - Preserving layout and ABI attributes supported by `gpucc-fe`, lowering `__mode__(...)` integer
//!   widths, and diagnosing unsupported constructs such as `#pragma pack` and pinned registers.

use std::borrow::Cow;
use std::collections::HashMap;

use gpucc_preproc::macro_expand::destringize_pragma_literal;
use gpucc_preproc::{
    PpToken, PpTokenKind, SourceFileTable, lex_tokens_from_str, tokens_would_fuse,
};

use crate::Language;
use crate::locations::SourceMap;
use rustc_hash::{FxHashMap, FxHashSet};

/// Normalized TU ready for `gpucc-fe`, plus top-level `asm("...")` blocks and symbol asm-labels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedIrSource {
    pub source: String,
    pub top_level_asms: Vec<String>,
    /// Exact C / `extern "C"` linkage symbol renames from GNU `__asm__("target_sym")` labels.
    pub asm_symbol_renames: HashMap<String, String>,
    /// Non-`extern "C"` C++ unqualified function/variable names carrying `__asm__("target_sym")`.
    pub cxx_asm_symbol_renames: Vec<(String, String)>,
}

/// Rewritten spellings inherit the triggering token's provenance and both spacing flags.
fn replace_ident(tok: &PpToken, name: &str) -> PpToken {
    PpToken {
        kind: PpTokenKind::Ident(name.into()),
        ..tok.clone()
    }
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
    if lit
        .split_once('"')
        .is_some_and(|(prefix, _)| prefix.ends_with('R'))
        && let Some(raw) = destringize_pragma_literal(lit)
    {
        return raw;
    }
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
                _ => {
                    // GNU accepts unknown escapes. Advance by a full UTF-8 scalar,
                    // not a single byte, before taking another string slice.
                    let ch = inner[i..].chars().next().unwrap();
                    out.push(ch);
                    i += ch.len_utf8();
                    continue;
                }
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
        if tok.pragma_line != tokens[open_idx].pragma_line {
            continue;
        }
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

/// Normalize a standalone preprocessed GNU C snippet for the native ABI.
pub fn normalize_gnu_c_source(source: &str) -> Result<NormalizedIrSource, String> {
    normalize_text_for_ir(source, "<input>", false)
}

/// Normalize already-preprocessed source text (`.i` / `.ii` / `.cui`) for `gpucc-fe`.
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
    let language = if !is_cxx {
        Language::C
    } else if file_label.ends_with(".cu") || file_label.ends_with(".cui") {
        Language::Cuda
    } else {
        Language::Cxx
    };
    let (tokens, _) = lex_preprocessed_text(raw_text, file_label)?;
    normalize(&tokens, language, is_aarch64, true, None)
}

pub(super) fn lex_preprocessed_text(
    raw_text: &str,
    file_label: &str,
) -> Result<(Vec<PpToken>, SourceFileTable), String> {
    let mut tokens = lex_tokens_from_str(raw_text, file_label)
        .map_err(|e| format!("lexer error in `{file_label}`: {e}"))?;
    let mut files = SourceFileTable::new();
    let mut file_id = files.intern(file_label, None, false, None);
    let mut delta = 0i64;
    // The standalone lexer does not mark directives. Only inspect actual directive
    // lines, not strings or `#` tokens in the middle of a line.
    for line in tokens.chunk_by_mut(|_, next| !next.starts_line) {
        let mut directive = false;
        if let [hash, keyword, ..] = line
            && hash.is_punct("#")
        {
            directive = is_ident(keyword, "pragma");
            let standard = is_ident(keyword, "line");
            let args = if standard { &line[2..] } else { &line[1..] };
            if let Some(number) = args.first()
                && let PpTokenKind::PpNumber(raw) = &number.kind
                && let Ok(next_line) = raw.parse::<u32>()
            {
                // Both `#line 42 "foo"` and `# 42 "foo" 1 3` refer to the *next*
                // physical line. GNU flag 3 denotes a system header.
                let last = line.last().unwrap().line;
                delta = i64::from(next_line) - i64::from(last) - 1;
                if let Some(PpTokenKind::StringLit(name)) = args.get(1).map(|t| &t.kind) {
                    let system = if standard {
                        files.is_system_header(file_id)
                    } else {
                        args[2..].iter().any(|t| t.spelling() == "3")
                    };
                    file_id = files.intern(&decode_c_string_literal(name), None, system, None);
                }
                directive = true;
            }
        }
        for tok in line {
            tok.file_id = file_id;
            tok.is_system_header = files.is_system_header(file_id);
            tok.line = (i64::from(tok.line) + delta).clamp(1, i64::from(u32::MAX)) as u32;
            // Consume line markers in the same directive pass as pragmas, before rendering.
            tok.pragma_line = directive;
        }
    }
    Ok((tokens, files))
}

/// The preprocessor represents `<<<` as `<<` + `<` and inserts a fusion guard between
/// the two when rendering `-E`. Recover only paired launch delimiters, never across a
/// newline, in `operator<< <T>`, or for `>>>` nested inside a configuration expression.
fn cuda_launch_delimiters(tokens: &[PpToken], from_text: bool) -> FxHashSet<usize> {
    struct Launch {
        start: usize,
        depth: usize,
        angles: usize,
        saw_comma: bool,
    }
    let mut delimiters = FxHashSet::default();
    let mut opens: Vec<Launch> = Vec::new();
    let mut depth = 0usize;
    for (i, tok) in tokens.iter().enumerate() {
        if tok.pragma_line || !matches!(tok.kind, PpTokenKind::Punct(_)) {
            continue;
        }
        let adjacent = |next: &PpToken| !next.starts_line && (from_text || !next.leading_space);
        match tok.spelling() {
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" => {
                depth = depth.saturating_sub(1);
                while opens.last().is_some_and(|open| open.depth > depth) {
                    opens.pop();
                }
            }
            ";" => opens.clear(),
            "<<" if i > 0
                && !is_ident(&tokens[i - 1], "operator")
                && tokens
                    .get(i + 1)
                    .is_some_and(|t| t.is_punct("<") && adjacent(t)) =>
            {
                opens.push(Launch {
                    start: i,
                    depth,
                    angles: 0,
                    saw_comma: false,
                });
            }
            punct => {
                let Some(open) = opens.last_mut() else {
                    continue;
                };
                if depth != open.depth || i == open.start + 1 {
                    continue;
                }
                match punct {
                    // `k<<<g, size_of<Box<Box<T>>>()>>>(p)` contains two `>>>(`
                    // sequences at the same parenthesis depth. Skip template closers.
                    "<" => open.angles += 1,
                    ">" => open.angles = open.angles.saturating_sub(1),
                    "," => open.saw_comma = true,
                    ">>" if open.angles < 3
                        && open.saw_comma
                        && tokens
                            .get(i + 1)
                            .is_some_and(|t| t.is_punct(">") && adjacent(t))
                        && tokens.get(i + 2).is_some_and(|t| t.is_punct("(")) =>
                    {
                        delimiters.extend([open.start, i]);
                        opens.pop();
                    }
                    ">>" => open.angles = open.angles.saturating_sub(2),
                    _ => {}
                }
            }
        }
    }
    delimiters
}

/// Render once, recording offsets *after* separators. Use the preprocessor's fusion
/// guards plus bracket/brace digraphs (not currently recognized by its lexer).
fn append_ir_token(
    out: &mut String,
    prev: Option<&PpToken>,
    tok: &PpToken,
    map: Option<&mut SourceMap<'_>>,
) {
    if let Some(p) = prev {
        if tok.starts_line {
            out.push('\n');
        } else if tok.leading_space
            || tokens_would_fuse(p, tok)
            || matches!(
                (p.spelling(), tok.spelling().as_bytes().first()),
                ("<", Some(b':' | b'%')) | (":" | "%", Some(b'>'))
            )
        {
            out.push(' ');
        }
    }
    if let Some(map) = map {
        map.record(out.len(), tok);
    }
    out.push_str(tok.spelling());
}

fn render_ir_source(tokens: &[PpToken], mut map: Option<&mut SourceMap<'_>>) -> String {
    let mut out = String::with_capacity(tokens.len() * 6);
    let mut prev = None;
    for tok in tokens {
        append_ir_token(&mut out, prev, tok, map.as_deref_mut());
        prev = Some(tok);
    }
    if !tokens.is_empty() {
        out.push('\n');
    }
    out
}

fn check_pragma(body: &[PpToken]) -> Result<(), String> {
    if body.first().is_some_and(|t| is_ident(t, "pack"))
        && let Some(rp) = find_matching_close(body, 1, "(", ")")
    {
        let args = &body[2..rp];
        let reset = args.is_empty() || (args.len() == 1 && is_ident(&args[0], "pop"));
        if !reset {
            return Err("unsupported `#pragma pack(...)`: `gpucc-fe` does not yet emit packed aggregate layouts".into());
        }
    }
    Ok(())
}

/// Check a marked directive (or raw `_Pragma` in a preprocessed snippet) and return the
/// next token after it. A `pack` directive must not disappear inside a bulk rewrite.
fn directive_end(
    tokens: &[PpToken],
    i: usize,
    from_text: bool,
    map: Option<&SourceMap<'_>>,
) -> Result<Option<usize>, String> {
    let tok = &tokens[i];
    let at = |msg| match map {
        Some(map) => map.prefix(tok.location(), msg),
        None => msg,
    };
    if tok.pragma_line {
        let mut end = i + 1;
        while end < tokens.len() && tokens[end].pragma_line && !tokens[end].starts_line {
            end += 1;
        }
        if let [hash, keyword, body @ ..] = &tokens[i..end]
            && hash.is_punct("#")
            && is_ident(keyword, "pragma")
        {
            check_pragma(body).map_err(at)?;
        }
        return Ok(Some(end));
    }
    if from_text
        && is_ident(tok, "_Pragma")
        && let Some(rp) = find_matching_close(tokens, i + 1, "(", ")")
    {
        let bad_operand = || at("expected string literal inside `_Pragma(...)`".into());
        if rp == i + 2 {
            return Err(bad_operand());
        }
        let mut text = String::new();
        for piece in &tokens[i + 2..rp] {
            let part = destringize_pragma_literal(piece.spelling()).ok_or_else(bad_operand)?;
            text.push_str(&part);
        }
        let body = lex_tokens_from_str(&text, "_Pragma").map_err(|e| at(e.to_string()))?;
        check_pragma(&body).map_err(at)?;
        return Ok(Some(rp + 1));
    }
    Ok(None)
}

/// Directives between adjacent asm strings or inside attributes are not operands. Only
/// copy this small subrange if there is a directive; never copy an entire TU to filter it.
fn operand_tokens<'a>(
    tokens: &'a [PpToken],
    from_text: bool,
    map: Option<&SourceMap<'_>>,
) -> Result<Cow<'a, [PpToken]>, String> {
    let mut kept = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < tokens.len() {
        if let Some(end) = directive_end(tokens, i, from_text, map)? {
            kept.extend_from_slice(&tokens[start..i]);
            start = end;
            i = end;
        } else {
            i += 1;
        }
    }
    if start == 0 {
        return Ok(Cow::Borrowed(tokens));
    }
    kept.extend_from_slice(&tokens[start..]);
    Ok(Cow::Owned(kept))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BraceContext {
    /// `extern "C" { ... }` or C++ `namespace Foo { ... }`.
    ExternCBlock,
    NamespaceBlock,
    /// `struct` / `union` / `class` / `enum` definition body.
    Aggregate {
        is_system_reserved: bool,
    },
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
    /// Preserved `vector_size(<tokens>)` argument tokens forwarded to `gpucc-fe` in both C and C++.
    vector_size_args: Option<Vec<PpToken>>,
    /// `packed` was requested (`__attribute__((__packed__))` / `[[gnu::packed]]`).
    packed: bool,
    /// `aligned` / `aligned(<tokens>)` specifiers (`None` = bare `aligned`, `Some(args)` = `aligned(args)`).
    aligned_items: Vec<Option<Vec<PpToken>>>,
    /// Preserved declaration/module attributes forwarded in canonical `__attribute__((...))` form to `gpucc-fe`.
    is_weak: bool,
    is_gnu_inline: bool,
    is_used: bool,
    is_transparent_union: bool,
    alias_target: Option<String>,
    symvers: Vec<String>,
    visibility: Option<String>,
    ctors: Vec<Option<u16>>,
    dtors: Vec<Option<u16>>,
    /// A layout attribute `gpucc-fe` cannot lower at all (`mode(TI)`).
    other_layout_hazard: bool,
    layout_hazard: Option<String>,
    hard_error: Option<String>,
}

impl ParsedAttrEffects {
    fn emit_preserved_decl_attr_tokens(
        &self,
        is_cxx: bool,
        after_c_record_kw: bool,
    ) -> Vec<PpToken> {
        let mut items: Vec<Vec<PpToken>> = Vec::new();
        if self.layout_hazard.is_none() {
            if let Some(ref vs_args) = self.vector_size_args {
                let mut v = vec![mk_ident("__vector_size__", false), mk_punct("(", false)];
                v.extend(vs_args.iter().cloned());
                v.push(mk_punct(")", false));
                items.push(v);
            }
            if self.packed {
                items.push(vec![mk_ident("__packed__", false)]);
            }
            for al_opt in &self.aligned_items {
                match al_opt {
                    None => items.push(vec![mk_ident("__aligned__", false)]),
                    Some(args) => {
                        let mut v = vec![mk_ident("__aligned__", false), mk_punct("(", false)];
                        v.extend(args.iter().cloned());
                        v.push(mk_punct(")", false));
                        items.push(v);
                    }
                }
            }
        }
        if !is_cxx {
            if self.is_weak {
                items.push(vec![mk_ident("__weak__", false)]);
            }
            if self.is_used {
                items.push(vec![mk_ident("__used__", false)]);
            }
            if self.is_gnu_inline {
                items.push(vec![mk_ident("__gnu_inline__", false)]);
            }
            if self.is_transparent_union {
                items.push(vec![mk_ident("__transparent_union__", false)]);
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
            if !after_c_record_kw && let Some(ref vis) = self.visibility {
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
    if let Some(hex) = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
    {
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
        // Skip C++17 `using gnu :` attribute namespace introducer.
        if is_ident(&slice[i], "using") && i + 2 < slice.len() && slice[i + 2].is_punct(":") {
            i += 3;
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
            }
            "aligned" => {
                let is_max_align_stddef_noop = args_opt.is_some_and(|args| {
                    args.len() >= 4
                        && is_any_alignof_kw(&args[0])
                        && args[1].is_punct("(")
                        && find_matching_close(args, 1, "(", ")") == Some(args.len() - 1)
                        && decl_prefix.iter().any(|t| {
                            matches!(&t.kind, PpTokenKind::Ident(id) if id.starts_with("__max_align"))
                        })
                });
                if !is_max_align_stddef_noop {
                    match args_opt {
                        None => eff.aligned_items.push(None),
                        Some([]) => {
                            eff.hard_error =
                                Some("`aligned` attribute argument cannot be empty".to_string());
                        }
                        Some(args) => eff.aligned_items.push(Some(args.to_vec())),
                    }
                }
            }
            "vector_size" => match args_opt {
                Some(args) if !args.is_empty() => {
                    eff.vector_size_args = Some(args.to_vec());
                }
                _ => {
                    eff.hard_error =
                        Some("`vector_size` attribute requires a byte-size argument".to_string());
                }
            },
            "weakref" => {
                eff.hard_error = Some("unsupported symbol `weakref` attribute".to_string());
            }
            "weak" => {
                eff.is_weak = true;
            }
            "used" => eff.is_used = true,
            "gnu_inline" => {
                eff.is_gnu_inline = true;
            }
            "transparent_union" => {
                eff.is_transparent_union = true;
            }
            "alias" => match args_opt.and_then(decode_attr_string_tokens) {
                Some(t) if !t.is_empty() => eff.alias_target = Some(t),
                _ => {
                    eff.hard_error = Some(
                        "`alias` attribute requires a non-empty target symbol string".to_string(),
                    );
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
                Some(v)
                    if matches!(v.as_str(), "default" | "hidden" | "protected" | "internal") =>
                {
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
    // Remove subsequent width tokens (`long long`, `long int`, etc.) in reverse order.
    for &extra in width_indices[1..].iter().rev() {
        p1.remove(extra);
    }

    let word = match mode {
        GnuModeReplacement::Byte1 if !has_unsigned && !has_signed => {
            p1.insert(first_w + 1, mk_ident("char", true));
            "signed"
        }
        GnuModeReplacement::Byte1 => "char",
        GnuModeReplacement::Half2 => "short",
        GnuModeReplacement::Word4 => "int",
        GnuModeReplacement::Dword8 => "long",
        GnuModeReplacement::Float4 => "float",
        GnuModeReplacement::Float8 => "double",
    };
    p1[first_w].kind = PpTokenKind::Ident(word.into());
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
            && (idx + 2 == n
                || decl_tokens[idx + 2].is_punct("{")
                || decl_tokens[idx + 2].is_punct(";"))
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
                && !matches!(
                    name.as_str(),
                    "const" | "volatile" | "restrict" | "__restrict" | "__restrict__"
                )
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
/// and drop `[name]` prefixes so `gpucc-fe` lowers them seamlessly.
fn normalize_inline_asm_symbolic_operands(inner: &[PpToken]) -> Result<Vec<PpToken>, String> {
    // 1. Collect leading template string literals.
    let mut pos = 0usize;
    let mut template = String::new();
    while pos < inner.len() {
        if let PpTokenKind::StringLit(lit) = &inner[pos].kind {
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
    rebuilt.push(PpToken {
        kind: mk_str_lit(&new_tmpl, false).kind,
        ..inner[0].clone()
    });
    rebuilt.extend(stripped_tail);
    Ok(rebuilt)
}

/// Normalize `gpucc-preproc` `PpToken` stream into canonical C99 / C++17 text for `gpucc-fe`.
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
    // This legacy slice API predates the C++/CUDA distinction. Allow adjacent paired
    // launch delimiters in C++ mode, but never recover `-E` spaces from a direct stream.
    let language = if is_cxx { Language::Cuda } else { Language::C };
    normalize(tokens, language, is_aarch64, false, None)
}

pub(super) fn normalize(
    tokens: &[PpToken],
    language: Language,
    is_aarch64: bool,
    from_text: bool,
    map: Option<&mut SourceMap<'_>>,
) -> Result<NormalizedIrSource, String> {
    let is_cxx = language != Language::C;
    let is_cuda = language == Language::Cuda;
    let mut p1: Vec<PpToken> = Vec::with_capacity(tokens.len());
    let mut top_level_asms: Vec<String> = Vec::new();
    let mut asm_symbol_renames: HashMap<String, String> = HashMap::new();
    let mut cxx_asm_symbol_renames: Vec<(String, String)> = Vec::new();
    let mut tainted_layout_idents: FxHashMap<String, String> = FxHashMap::default();
    let mut uses_int128 = false;

    let mut brace_stack: Vec<BraceContext> = Vec::new();
    let mut paren_depth = 0i32;
    let mut bracket_depth = 0i32;
    let launches = is_cuda.then(|| cuda_launch_delimiters(tokens, from_text));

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

        let at = |msg| match map.as_deref() {
            Some(map) => map.prefix(tok.location(), msg),
            None => msg,
        };

        if let Some(end) = directive_end(tokens, i, from_text, map.as_deref())? {
            i = end;
            continue;
        }

        if (tok.is_punct("<<") || tok.is_punct(">>"))
            && launches
                .as_ref()
                .is_some_and(|indices| indices.contains(&i))
        {
            let mut fused = tok.clone();
            fused.kind = PpTokenKind::Punct(if tok.is_punct("<<") { "<<<" } else { ">>>" }.into());
            cur_decl_tokens.push(fused.clone());
            p1.push(fused);
            i += 2;
            continue;
        }

        // Canonicalize both `__attribute__((...))` and C23 / C++11 `[[...]]`.
        let attr = if is_any_attr_kw(tok) {
            find_matching_close(tokens, i + 1, "(", ")").map(|close| (close, close))
        } else if tok.is_punct("[")
            && tokens
                .get(i + 1)
                .is_some_and(|t| t.is_punct("[") && !t.leading_whitespace())
        {
            find_matching_close(tokens, i, "[", "]")
                .filter(|&close| close >= i + 3 && tokens[close - 1].is_punct("]"))
                .map(|close| (close - 1, close))
        } else {
            None
        };
        if let Some((end, close)) = attr {
            let body = operand_tokens(&tokens[i + 2..end], from_text, map.as_deref())?;
            let eff = analyze_attribute_body(&body, &cur_decl_tokens);
            if let Some(err) = eff.hard_error {
                return Err(at(err));
            }
            if let Some(mode) = eff.mode {
                apply_gnu_mode_to_decl(&mut p1, decl_p1_start, mode);
            }
            let after_c_record_kw = !is_cxx
                && cur_decl_tokens
                    .last()
                    .is_some_and(|t| is_ident(t, "struct") || is_ident(t, "union"));
            for mut vt in eff.emit_preserved_decl_attr_tokens(is_cxx, after_c_record_kw) {
                if vt.file_id == gpucc_preproc::FileId::SYNTHETIC {
                    vt.file_id = tok.file_id;
                    vt.line = tok.line;
                    vt.col = tok.col;
                    vt.is_system_header = tok.is_system_header;
                }
                cur_decl_tokens.push(vt.clone());
                p1.push(vt);
            }
            if let Some(haz) = eff.layout_hazard
                && cur_decl_hazard.is_none()
            {
                cur_decl_hazard = Some(haz);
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
                let inl = replace_ident(tok, "inline");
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
                return Err(at("unsupported `asm goto` statement".to_string()));
            }

            if after_kw < n
                && tokens[after_kw].is_punct("(")
                && let Some(close_paren) = find_matching_close(tokens, after_kw, "(", ")")
            {
                let operands = operand_tokens(
                    &tokens[after_kw + 1..close_paren],
                    from_text,
                    map.as_deref(),
                )?;
                let inner_slice = operands.as_ref();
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
                            return Err(at(
                                "top-level `asm(...)` must contain only string literal(s)"
                                    .to_string(),
                            ));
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
                            return Err(at(
                                "malformed `__asm__(\"symbol\")` label on declaration".to_string()
                            ));
                        }
                        let target_sym = decode_pure_strings();
                        let Some(decl_name) = extract_declarator_name(&cur_decl_tokens) else {
                            return Err(at(format!(
                                "cannot determine declarator name for `__asm__(\"{target_sym}\")` label"
                            )));
                        };
                        if target_sym.is_empty() {
                            return Err(at(format!(
                                "empty `__asm__(\"\")` symbol label on `{decl_name}`"
                            )));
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
                        return Err(at(
                            "unsupported local pinned register variable (`register ... __asm__(\"...\")`): hardware-pinned register variables are not supported by `gpucc-fe`"
                                .to_string(),
                        ));
                    }
                    if cur_stmt_starts_with_extern && !has_volatile && is_pure_string_asm {
                        let target_sym = decode_pure_strings();
                        let Some(decl_name) = extract_declarator_name(&cur_decl_tokens) else {
                            return Err(at(format!(
                                "cannot determine local extern declarator name for `__asm__(\"{target_sym}\")`"
                            )));
                        };
                        asm_symbol_renames.insert(decl_name, target_sym);
                        i = close_paren + 1;
                        continue;
                    }
                    // Function-level inline `asm [volatile] (...)` statement: keep intact
                    // (normalizing `[sym]` symbolic operand names if present)!
                    let norm_inner =
                        normalize_inline_asm_symbolic_operands(inner_slice).map_err(at)?;
                    p1.push(replace_ident(tok, "asm"));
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
            let v = replace_ident(tok, "void");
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
                        let v = replace_ident(tok, "void");
                        let s = mk_punct("*", true);
                        cur_decl_tokens.push(v.clone());
                        cur_decl_tokens.push(s.clone());
                        p1.push(v);
                        p1.push(s);
                    } else {
                        let va_ty = replace_ident(
                            tok,
                            if is_aarch64 {
                                "__gpucc_aarch64_va_list"
                            } else {
                                "__gpucc_x86_64_va_list"
                            },
                        );
                        cur_decl_tokens.push(va_ty.clone());
                        p1.push(va_ty);
                    }
                    i += 1;
                    continue;
                }
                "_Float16" | "_Float32" => {
                    let f = replace_ident(tok, "float");
                    cur_decl_tokens.push(f.clone());
                    p1.push(f);
                    i += 1;
                    continue;
                }
                "_Float64x" | "_Float128" | "_Float128x" | "__float128" if !is_cxx => {
                    // 16-byte extended types: binary128 on AArch64 (the same representation and
                    // calling convention as `long double`). As with scalar declarations,
                    // the extended typedefs share the target long double representation.
                    for (k, word) in ["long", "double"].into_iter().enumerate() {
                        let mut t = replace_ident(tok, word);
                        if k == 1 {
                            t.leading_space = true;
                            t.starts_line = false;
                        }
                        cur_decl_tokens.push(t.clone());
                        p1.push(t);
                    }
                    i += 1;
                    continue;
                }
                "_Float64" | "_Float32x" | "_Float64x" | "_Float128" | "_Float128x"
                | "__float128" => {
                    let d = replace_ident(tok, "double");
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
                        replace_ident(tok, "struct"),
                        mk_ident("__gpucc_int128", true),
                    ] {
                        cur_decl_tokens.push(t.clone());
                        p1.push(t);
                    }
                    i += 1;
                    continue;
                }
                "__int128" | "__int128_t" => {
                    let l = replace_ident(tok, "long");
                    cur_decl_tokens.push(l.clone());
                    p1.push(l);
                    i += 1;
                    continue;
                }
                "__uint128_t" => {
                    let u = replace_ident(tok, "unsigned");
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
            && matches!(
                w1.as_str(),
                "unsigned" | "signed" | "__signed" | "__signed__"
            )
        {
            let sign_kw = if w1 == "unsigned" {
                "unsigned"
            } else {
                "signed"
            };
            let mut t0 = replace_ident(&tokens[i + 1], sign_kw);
            t0.leading_space = tok.leading_space;
            t0.starts_line = tok.starts_line;
            let mut t1 = tok.clone();
            t1.leading_space = true;
            t1.starts_line = false;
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
                            return Err(at(haz));
                        }
                    } else {
                        // Anonymous `struct __attribute__((packed)) { ... } Alias;` -> keep hazard until `;`.
                        cur_decl_hazard = Some(haz);
                    }
                }
                let sys_res = agg_tag.as_deref().is_some_and(is_system_reserved_ident);
                BraceContext::Aggregate {
                    is_system_reserved: sys_res,
                }
            } else {
                BraceContext::FunctionOrBlock
            };

            brace_stack.push(bctx);
            p1.push(tok.clone());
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
                    return Err(at(haz));
                }
            }

            cur_decl_tokens.clear();
            decl_p1_start = p1.len();
            cur_stmt_saw_register = false;
            cur_stmt_starts_with_extern = false;
            if brace_stack
                .iter()
                .all(|b| matches!(b, BraceContext::ExternCBlock | BraceContext::NamespaceBlock))
            {
                extern_c_single_decl = false;
            }
            i += 1;
            continue;
        }

        cur_decl_tokens.push(tok.clone());
        p1.push(tok.clone());
        i += 1;
    }

    // Verify no tainted system-internal `packed`/`aligned` type was actually referenced!
    if !tainted_layout_idents.is_empty() {
        let mut counts: FxHashMap<&str, usize> = FxHashMap::default();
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
            mk_ident("__attribute__", true),
            mk_punct("(", false),
            mk_punct("(", false),
            mk_ident("__aligned__", false),
            mk_punct("(", false),
            mk_num("16", false),
            mk_punct(")", false),
            mk_punct(")", false),
            mk_punct(")", false),
            mk_ident("__gpucc_int128", true),
            mk_punct("{", true),
        ];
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
        source: render_ir_source(&final_tokens, map),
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

/// C++17/20 normalizations for `gpucc_fe::cxx_frontend` (`<cstdint>` `using ::int32_t;` — C++
/// bitfields, `packed`, `aligned`/`alignas`, and `vector_size` are now lowered natively by
/// `gpucc_fe::cxx_frontend`!).
fn normalize_cxx_tokens(tokens: &[PpToken]) -> Result<Vec<PpToken>, String> {
    let mut typedef_names: FxHashSet<String> = FxHashSet::default();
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

    Ok(out)
}

/// C99/C11 normalizations for `gpucc_fe::hir`:
/// - Forward `struct Tag;` / `union Tag;` / `typedef struct Tag Alias;`, inline nested aggregates,
///   and LP64 C bitfields are now lowered natively by `gpucc_fe::hir` & `gpucc_fe::c99_ext`!
/// - Rewrites bare function-type typedefs `typedef Ret FnName(Params...);` ->
///   `typedef Ret (*FnName)(Params...);` (collapsing `FnName *` -> `FnName`), and
/// - Names unnamed array parameters in function prototypes (`extern char *tmpnam(char[20]);`).
fn normalize_c_tokens(tokens: &[PpToken]) -> Result<Vec<PpToken>, String> {
    let n = tokens.len();
    let mut fn_type_typedefs: FxHashSet<String> = FxHashSet::default();
    let mut opaque_vec_aliases: FxHashSet<String> = FxHashSet::default();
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
                if !drop_unrepresentable_vector_decl(
                    &tokens[stmt_start..end],
                    &mut opaque_vec_aliases,
                )? {
                    process_c_top_item(&tokens[stmt_start..end], &mut fn_type_typedefs, &mut out);
                }
                stmt_start = end;
                i = end;
                continue;
            }
        } else if brace_d == 0 && paren_d == 0 && bracket_d == 0 && tok.is_punct(";") {
            let end = i + 1;
            if !drop_unrepresentable_vector_decl(&tokens[stmt_start..end], &mut opaque_vec_aliases)?
            {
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

/// GCC / Clang AArch64 builtin vector & ACLE opaque register types `gpucc-fe` has no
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
    opaque_vec_aliases: &mut FxHashSet<String>,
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
            "unsupported AArch64 builtin vector type `{name}`: `gpucc-fe` has no AdvSIMD / SVE register types"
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
    fn_type_typedefs: &mut FxHashSet<String>,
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

/// Render the expanded preprocessing stream for the column frontend. In
/// contrast to the HIR normalizer, preserve declaration attributes, GNU type
/// queries, qualifiers, va_list and builtins. They have typed CIR semantics.
/// This pass only removes already handled directives, guards fusion and
/// records the original coordinates; it never tokenizes the output.
pub fn normalize_parse_stream(
    stream: &gpucc_preproc::PreprocTokenStream,
) -> Result<(String, SourceMap<'static>), String> {
    normalize_parse_tokens(stream.as_slice(), stream.files.clone(), false)
}

/// Preprocessed (.i) files have no expanded token stream. If there are no
/// linemarkers/directives, feed the original bytes directly to the wave.
pub fn normalize_parse_text(
    text: &str,
    label: &str,
) -> Result<(String, SourceMap<'static>), String> {
    if !text.contains('#') && !text.contains("_Pragma") {
        return Ok((
            text.to_owned(),
            SourceMap::new(Cow::Owned(SourceFileTable::new())),
        ));
    }
    let (tokens, files) = lex_preprocessed_text(text, label)?;
    normalize_parse_tokens(&tokens, files, true)
}

fn normalize_parse_tokens(
    tokens: &[PpToken],
    files: SourceFileTable,
    from_text: bool,
) -> Result<(String, SourceMap<'static>), String> {
    let mut map = SourceMap::new(Cow::Owned(files));
    let mut i = 0;
    let mut source = String::with_capacity(tokens.len() * 6);
    let mut prev = None;
    while i < tokens.len() {
        if let Some(end) = directive_end(tokens, i, from_text, Some(&map))? {
            i = end;
            continue;
        }
        let tok = &tokens[i];
        // The preprocessing lexer splits <:, :>, <% and %>. Preserve a
        // contiguous source digraph for GPU compaction, but never create one
        // across a macro/whitespace boundary. Also covers `:>=` (']', '=').
        let adjacent_digraph = prev.is_some_and(|p: &PpToken| {
            !tok.leading_space
                && !tok.starts_line
                && p.file_id == tok.file_id
                && p.line == tok.line
                && p.col.checked_add(1) == Some(tok.col)
                && matches!(
                    (p.spelling(), tok.spelling().as_bytes().first()),
                    ("<", Some(b':' | b'%')) | (":" | "%", Some(b'>'))
                )
        });
        append_ir_token(
            &mut source,
            prev.filter(|_| !adjacent_digraph),
            tok,
            Some(&mut map),
        );
        prev = Some(tok);
        i += 1;
    }
    if !source.is_empty() {
        source.push('\n');
    }
    Ok((source, map))
}

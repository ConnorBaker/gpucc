//! GNU `ld` Symbol Version Scripts (`--version-script`), `--dynamic-list`, and
//! `--retain-symbols-file`:
//! - Parser for anonymous (`{ global: foo*; local: *; };`) and named
//!   (`VER_1 { global: a; local: *; }; VER_2 { global: b; } VER_1;`) version nodes with
//!   `/* ... */` and `#` comments, quoted literal patterns, `extern "C" { ... }` and
//!   `extern "C++" { ... }` blocks, `fnmatch`-style globs (`*`, `?`, `[a-z]`), and parent
//!   version dependencies.
//! - GNU `ld`-compatible pattern precedence (`bfd_find_version_for_sym`): an exact name beats
//!   any glob, a non-`*` glob beats `*`, and `global:` beats `local:` at equal specificity.
//! - `.gnu.version_d` (`SHT_GNU_VERDEF`) serialization and the ELF SysV hash (`elf_hash`).
//! - `.symver`-style versioned symbols of input objects (`foo@VER`, `foo@@VER`) mapped onto
//!   version definitions, and `.gnu.version_r` (`SHT_GNU_VERNEED`) serialization for the
//!   versions an output requires from its shared libraries.

use std::collections::HashSet;

use crate::demangle::demangle_itanium;
use crate::elf::*;
use crate::ingest::ColumnarStore;
use crate::layout::is_synthesized_linker_symbol;
use crate::sym_resolve::{GlobalSymTable, SymResolution};

/// `.gnu.version` index of a symbol that is not exported.
pub const VER_NDX_LOCAL: u16 = 0;
/// `.gnu.version` index of an exported symbol without a version (the base version).
pub const VER_NDX_GLOBAL: u16 = 1;
/// First `.gnu.version` index of a named version node.
pub const VER_NDX_FIRST_NAMED: u16 = 2;
/// `vd_flags` of the base version definition (the library itself).
pub const VER_FLG_BASE: u16 = 0x1;
/// `vd_flags` of a version node that names no symbols.
pub const VER_FLG_WEAK: u16 = 0x2;
/// `.gnu.version` flag: the symbol is not the default version of its name (`foo@VER`).
pub const VERSYM_HIDDEN: u16 = 0x8000;
pub const ELF64_VERDEF_SIZE: usize = 20;
pub const ELF64_VERDAUX_SIZE: usize = 8;
pub const ELF64_VERNEED_SIZE: usize = 16;
pub const ELF64_VERNAUX_SIZE: usize = 16;

/// Split a `.symver`-style symbol name into `(base, version, is_default)`:
/// `foo@@VER` -> `("foo", "VER", true)`, `foo@VER` -> `("foo", "VER", false)`.
/// `None` for a name without a well-formed version suffix.
pub fn split_versioned_name(name: &str) -> Option<(&str, &str, bool)> {
    let at = name.find('@')?;
    let (base, rest) = name.split_at(at);
    let (version, is_default) = match rest.strip_prefix("@@") {
        Some(v) => (v, true),
        None => (&rest[1..], false),
    };
    (!base.is_empty() && !version.is_empty() && !version.contains('@'))
        .then_some((base, version, is_default))
}

/// The name a symbol has in `.dynsym`: `foo` for `foo@VER` (its version lives in
/// `.gnu.version`), the name itself otherwise.
#[inline]
pub fn versioned_base_name(name: &str) -> &str {
    split_versioned_name(name).map_or(name, |(base, _, _)| base)
}

/// The ELF SysV hash (`elf_hash`), used for `vd_hash` in `.gnu.version_d`.
#[inline]
pub fn elf_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 0;
    for &b in name {
        h = (h << 4).wrapping_add(b as u32);
        let g = h & 0xf000_0000;
        if g != 0 {
            h ^= g >> 24;
        }
        h &= !g;
    }
    h
}

/// Match one `[...]` bracket expression starting at `pat[open] == b'['` against `c`.
/// Returns `(matched, index_after_closing_bracket)`, or `None` if the bracket never closes.
fn match_bracket(pat: &[u8], open: usize, c: u8) -> Option<(bool, usize)> {
    let mut i = open + 1;
    let negate = matches!(pat.get(i), Some(b'!' | b'^'));
    if negate {
        i += 1;
    }
    let mut matched = false;
    let mut first = true;
    loop {
        let &b = pat.get(i)?;
        if b == b']' && !first {
            return Some((matched != negate, i + 1));
        }
        first = false;
        let lo = if b == b'\\' {
            i += 1;
            *pat.get(i)?
        } else {
            b
        };
        if pat.get(i + 1) == Some(&b'-') && pat.get(i + 2).is_some_and(|&e| e != b']') {
            let mut hi = pat[i + 2];
            i += 2;
            if hi == b'\\' {
                i += 1;
                hi = *pat.get(i)?;
            }
            if lo <= c && c <= hi {
                matched = true;
            }
        } else if lo == c {
            matched = true;
        }
        i += 1;
    }
}

/// `fnmatch(pattern, text, 0)`: `*` matches any run of bytes, `?` any single byte, `[...]` a
/// bracket expression (ranges, `!` / `^` negation), and `\x` the literal byte `x`.
pub fn glob_match(pat: &[u8], text: &[u8]) -> bool {
    let (mut p, mut t) = (0usize, 0usize);
    let mut backtrack: Option<(usize, usize)> = None;
    while t < text.len() {
        let step = match pat.get(p) {
            Some(b'*') => {
                backtrack = Some((p, t));
                p += 1;
                continue;
            }
            Some(b'?') => Some(p + 1),
            Some(b'[') => match match_bracket(pat, p, text[t]) {
                Some((true, next)) => Some(next),
                Some((false, _)) => None,
                // An unterminated bracket is an ordinary `[`.
                None => (text[t] == b'[').then_some(p + 1),
            },
            Some(b'\\') if p + 1 < pat.len() => (pat[p + 1] == text[t]).then_some(p + 2),
            Some(&c) => (c == text[t]).then_some(p + 1),
            None => None,
        };
        if let Some(next_p) = step {
            p = next_p;
            t += 1;
        } else if let Some((star_p, star_t)) = backtrack {
            // Let the most recent `*` swallow one more byte.
            p = star_p + 1;
            t = star_t + 1;
            backtrack = Some((star_p, star_t + 1));
        } else {
            return false;
        }
    }
    pat[p..].iter().all(|&b| b == b'*')
}

/// One symbol pattern of a version node or dynamic list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionPattern {
    /// The pattern text (backslash escapes already removed when `is_literal`).
    pub pattern: String,
    /// `true`: compared for exact equality (a quoted string, or a token without `*`, `?`, `[`).
    pub is_literal: bool,
    /// `true`: declared inside `extern "C++" { ... }` and matched against the demangled name.
    pub is_cxx: bool,
}

impl VersionPattern {
    fn from_token(text: &str, quoted: bool, is_cxx: bool) -> Self {
        if quoted {
            return Self {
                pattern: text.to_string(),
                is_literal: true,
                is_cxx,
            };
        }
        // A token is a glob only if it has an unescaped `*`, `?` or `[`.
        let bytes = text.as_bytes();
        let mut has_wildcard = false;
        let mut i = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'\\' => i += 1,
                b'*' | b'?' | b'[' => has_wildcard = true,
                _ => {}
            }
            i += 1;
        }
        if has_wildcard {
            return Self {
                pattern: text.to_string(),
                is_literal: false,
                is_cxx,
            };
        }
        let mut unescaped = String::with_capacity(text.len());
        let mut chars = text.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                if let Some(next) = chars.next() {
                    unescaped.push(next);
                }
            } else {
                unescaped.push(c);
            }
        }
        Self {
            pattern: unescaped,
            is_literal: true,
            is_cxx,
        }
    }

    /// `true` for the catch-all glob `*`, which has the lowest precedence.
    #[inline]
    pub fn is_star(&self) -> bool {
        !self.is_literal && self.pattern == "*"
    }

    #[inline]
    fn matches(&self, name: &SymName<'_>) -> bool {
        let subject = if self.is_cxx { name.cxx } else { name.raw };
        if self.is_literal {
            self.pattern == subject
        } else {
            glob_match(self.pattern.as_bytes(), subject.as_bytes())
        }
    }
}

/// A symbol name in both spellings a pattern may be matched against.
struct SymName<'a> {
    raw: &'a str,
    /// The demangled C++ name (the raw name when it is not a mangled C++ name).
    cxx: &'a str,
}

fn any_cxx_pattern(patterns: &[VersionPattern]) -> bool {
    patterns.iter().any(|p| p.is_cxx)
}

/// One `NAME { global: ...; local: ...; } PARENT...;` version node (`name` is empty for the
/// anonymous node).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VersionNode {
    pub name: String,
    pub globals: Vec<VersionPattern>,
    pub locals: Vec<VersionPattern>,
    pub parents: Vec<String>,
}

/// What a version script says about one symbol name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VersionVerdict {
    /// No pattern matches: the symbol keeps its visibility and gets no version.
    Unmatched,
    /// Exported by `nodes[node_idx]`.
    Global { node_idx: usize },
    /// Hidden by `nodes[node_idx]` (`local:`).
    Local { node_idx: usize },
}

/// A parsed GNU `ld` version script.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VersionScript {
    pub nodes: Vec<VersionNode>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    LBrace,
    RBrace,
    Semi,
    Colon,
    Word(String),
    Quoted(String),
}

fn script_err(script_name: &str, msg: impl AsRef<str>) -> LinkError {
    LinkError::Parse(format!("{script_name}: {}", msg.as_ref()))
}

fn tokenize(script_name: &str, text: &str) -> Result<Vec<Tok>, LinkError> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut toks = Vec::new();
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            let Some(close) = text[i + 2..].find("*/") else {
                return Err(script_err(script_name, "unterminated /* ... */ comment"));
            };
            i += 2 + close + 2;
            continue;
        }
        if b == b'#' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match b {
            b'{' => {
                toks.push(Tok::LBrace);
                i += 1;
            }
            b'}' => {
                toks.push(Tok::RBrace);
                i += 1;
            }
            b';' => {
                toks.push(Tok::Semi);
                i += 1;
            }
            b':' if bytes.get(i + 1) != Some(&b':') => {
                toks.push(Tok::Colon);
                i += 1;
            }
            b'"' => {
                let Some(close) = text[i + 1..].find('"') else {
                    return Err(script_err(script_name, "unterminated quoted string"));
                };
                toks.push(Tok::Quoted(text[i + 1..i + 1 + close].to_string()));
                i += close + 2;
            }
            _ => {
                let start = i;
                while i < n {
                    let c = bytes[i];
                    if c == b'\\' && i + 1 < n {
                        i += 2;
                        continue;
                    }
                    if c == b':' && bytes.get(i + 1) == Some(&b':') {
                        i += 2;
                        continue;
                    }
                    if c.is_ascii_whitespace()
                        || matches!(c, b'{' | b'}' | b';' | b':' | b'"' | b'#')
                        || (c == b'/' && bytes.get(i + 1) == Some(&b'*'))
                    {
                        break;
                    }
                    i += 1;
                }
                toks.push(Tok::Word(text[start..i].to_string()));
            }
        }
    }
    Ok(toks)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Section {
    Global,
    Local,
}

struct Parser<'a> {
    script_name: &'a str,
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser<'_> {
    fn err(&self, msg: impl AsRef<str>) -> LinkError {
        script_err(self.script_name, msg)
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn peek_at(&self, ahead: usize) -> Option<&Tok> {
        self.toks.get(self.pos + ahead)
    }

    /// `extern "LANG" { pattern; ... }` (the keyword itself is already consumed).
    fn parse_extern_block(&mut self, out: &mut Vec<VersionPattern>) -> Result<(), LinkError> {
        let Some(Tok::Quoted(lang)) = self.peek().cloned() else {
            return Err(self.err("expected a quoted language after 'extern'"));
        };
        self.pos += 1;
        let is_cxx = match lang.as_str() {
            "C" => false,
            "C++" => true,
            other => {
                return Err(self.err(format!("unsupported language in extern \"{other}\"")));
            }
        };
        if self.peek() != Some(&Tok::LBrace) {
            return Err(self.err(format!("expected '{{' after extern \"{lang}\"")));
        }
        self.pos += 1;
        loop {
            match self.peek().cloned() {
                Some(Tok::RBrace) => {
                    self.pos += 1;
                    break;
                }
                Some(Tok::Semi) => self.pos += 1,
                Some(Tok::Word(w)) if w == "extern" && matches!(self.peek_at(1), Some(Tok::Quoted(_))) => {
                    self.pos += 1;
                    self.parse_extern_block(out)?;
                }
                Some(Tok::Word(w)) => {
                    self.pos += 1;
                    out.push(VersionPattern::from_token(&w, false, is_cxx));
                    self.expect_pattern_end()?;
                }
                Some(Tok::Quoted(q)) => {
                    self.pos += 1;
                    out.push(VersionPattern::from_token(&q, true, is_cxx));
                    self.expect_pattern_end()?;
                }
                Some(Tok::LBrace | Tok::Colon) => {
                    return Err(self.err(format!("unexpected token inside extern \"{lang}\" block")));
                }
                None => return Err(self.err(format!("unterminated extern \"{lang}\" block"))),
            }
        }
        // The `;` after an extern block is optional.
        if self.peek() == Some(&Tok::Semi) {
            self.pos += 1;
        }
        Ok(())
    }

    /// A pattern is followed by `;`, or directly by the `}` that closes its block.
    fn expect_pattern_end(&mut self) -> Result<(), LinkError> {
        match self.peek() {
            Some(Tok::Semi) => {
                self.pos += 1;
                Ok(())
            }
            Some(Tok::RBrace) => Ok(()),
            _ => Err(self.err("expected ';' after a symbol pattern")),
        }
    }

    /// `{ [global:|local:] pattern; ... }` (the opening `{` is already consumed).
    fn parse_body(
        &mut self,
        globals: &mut Vec<VersionPattern>,
        locals: &mut Vec<VersionPattern>,
    ) -> Result<(), LinkError> {
        let mut section = Section::Global;
        loop {
            let tok = self.peek().cloned();
            let target = match section {
                Section::Global => &mut *globals,
                Section::Local => &mut *locals,
            };
            match tok {
                Some(Tok::RBrace) => {
                    self.pos += 1;
                    return Ok(());
                }
                Some(Tok::Semi) => self.pos += 1,
                Some(Tok::Word(w))
                    if (w == "global" || w == "local") && self.peek_at(1) == Some(&Tok::Colon) =>
                {
                    section = if w == "global" {
                        Section::Global
                    } else {
                        Section::Local
                    };
                    self.pos += 2;
                }
                Some(Tok::Word(w)) if w == "extern" && matches!(self.peek_at(1), Some(Tok::Quoted(_))) => {
                    self.pos += 1;
                    self.parse_extern_block(target)?;
                }
                Some(Tok::Word(w)) => {
                    self.pos += 1;
                    target.push(VersionPattern::from_token(&w, false, false));
                    self.expect_pattern_end()?;
                }
                Some(Tok::Quoted(q)) => {
                    self.pos += 1;
                    target.push(VersionPattern::from_token(&q, true, false));
                    self.expect_pattern_end()?;
                }
                Some(Tok::LBrace) => return Err(self.err("unexpected '{' inside a version node")),
                Some(Tok::Colon) => return Err(self.err("unexpected ':' inside a version node")),
                None => return Err(self.err("missing closing '}' of a version node")),
            }
        }
    }
}

impl VersionScript {
    /// Parse the text of a GNU `ld` version script (`script_name` is used in diagnostics).
    pub fn parse(script_name: &str, bytes: &[u8]) -> Result<Self, LinkError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|e| script_err(script_name, format!("invalid UTF-8 in version script: {e}")))?;
        let mut p = Parser {
            script_name,
            toks: tokenize(script_name, text)?,
            pos: 0,
        };
        let mut nodes: Vec<VersionNode> = Vec::new();
        while let Some(tok) = p.peek().cloned() {
            let mut node = VersionNode::default();
            match tok {
                Tok::LBrace => p.pos += 1,
                Tok::Word(name) if p.peek_at(1) == Some(&Tok::LBrace) => {
                    node.name = name;
                    p.pos += 2;
                }
                Tok::Semi => {
                    p.pos += 1;
                    continue;
                }
                other => {
                    return Err(p.err(format!(
                        "expected a version node ('NAME {{ ... }};'), found {other:?}"
                    )));
                }
            }
            p.parse_body(&mut node.globals, &mut node.locals)?;
            loop {
                match p.peek().cloned() {
                    Some(Tok::Semi) => {
                        p.pos += 1;
                        break;
                    }
                    Some(Tok::Word(parent)) if !node.name.is_empty() => {
                        p.pos += 1;
                        node.parents.push(parent);
                    }
                    Some(Tok::Word(_)) => {
                        return Err(p.err("an anonymous version node cannot have a parent version"));
                    }
                    _ => {
                        return Err(p.err(format!(
                            "expected ';' after version node '{}'",
                            node.name
                        )));
                    }
                }
            }
            nodes.push(node);
        }

        if nodes.is_empty() {
            return Err(script_err(script_name, "version script defines no version node"));
        }
        if nodes.len() > 1 && nodes.iter().any(|n| n.name.is_empty()) {
            return Err(script_err(
                script_name,
                "an anonymous version node cannot be combined with other version nodes",
            ));
        }
        let mut seen: HashSet<&str> = HashSet::new();
        for node in &nodes {
            if !seen.insert(node.name.as_str()) {
                return Err(script_err(
                    script_name,
                    format!("duplicate version node '{}'", node.name),
                ));
            }
        }
        for node in &nodes {
            for parent in &node.parents {
                if !seen.contains(parent.as_str()) {
                    return Err(script_err(
                        script_name,
                        format!(
                            "version node '{}' depends on undefined version '{parent}'",
                            node.name
                        ),
                    ));
                }
                if *parent == node.name {
                    return Err(script_err(
                        script_name,
                        format!("version node '{}' depends on itself", node.name),
                    ));
                }
            }
        }
        if nodes.len() > (0x7fff - VER_NDX_FIRST_NAMED as usize) {
            return Err(script_err(script_name, "too many version nodes"));
        }
        Ok(Self { nodes })
    }

    /// `true` for `{ global: ...; local: ...; };`, which only controls symbol export.
    #[inline]
    pub fn is_anonymous(&self) -> bool {
        self.nodes.len() == 1 && self.nodes[0].name.is_empty()
    }

    fn has_cxx_patterns(&self) -> bool {
        self.nodes
            .iter()
            .any(|n| any_cxx_pattern(&n.globals) || any_cxx_pattern(&n.locals))
    }

    /// Decide what the script says about `sym_name`, with GNU `ld`'s precedence: the first
    /// node naming the symbol exactly wins outright; otherwise a non-`*` `global:` glob beats a
    /// non-`*` `local:` glob, which beats `global: *`, which beats `local: *` (among globs of
    /// equal rank the last matching node wins).
    pub fn classify(&self, sym_name: &str) -> VersionVerdict {
        let demangled = if self.has_cxx_patterns() {
            demangle_itanium(sym_name)
        } else {
            None
        };
        let name = SymName {
            raw: sym_name,
            cxx: demangled.as_deref().unwrap_or(sym_name),
        };

        let mut global_ver: Option<usize> = None;
        let mut local_ver: Option<usize> = None;
        let mut star_global_ver: Option<usize> = None;
        let mut star_local_ver: Option<usize> = None;
        for (node_idx, node) in self.nodes.iter().enumerate() {
            if node.globals.iter().any(|p| p.is_literal && p.matches(&name)) {
                return VersionVerdict::Global { node_idx };
            }
            for pat in node.globals.iter().filter(|p| !p.is_literal && p.matches(&name)) {
                if pat.is_star() {
                    star_global_ver = Some(node_idx);
                } else {
                    global_ver = Some(node_idx);
                }
            }
            if node.locals.iter().any(|p| p.is_literal && p.matches(&name)) {
                // An exact `local:` name overrides every glob seen so far.
                return VersionVerdict::Local { node_idx };
            }
            for pat in node.locals.iter().filter(|p| !p.is_literal && p.matches(&name)) {
                if pat.is_star() {
                    star_local_ver = Some(node_idx);
                } else {
                    local_ver = Some(node_idx);
                }
            }
        }
        if global_ver.is_none() && local_ver.is_none() {
            global_ver = star_global_ver;
        }
        if let Some(node_idx) = global_ver {
            return VersionVerdict::Global { node_idx };
        }
        match local_ver.or(star_local_ver) {
            Some(node_idx) => VersionVerdict::Local { node_idx },
            None => VersionVerdict::Unmatched,
        }
    }
}

/// A parsed `--dynamic-list` file: `{ sym; glob*; extern "C++" { ... }; };`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DynamicList {
    pub patterns: Vec<VersionPattern>,
}

impl DynamicList {
    pub fn parse(list_name: &str, bytes: &[u8]) -> Result<Self, LinkError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|e| script_err(list_name, format!("invalid UTF-8 in dynamic list: {e}")))?;
        let mut p = Parser {
            script_name: list_name,
            toks: tokenize(list_name, text)?,
            pos: 0,
        };
        let mut patterns = Vec::new();
        while let Some(tok) = p.peek().cloned() {
            match tok {
                Tok::Semi => p.pos += 1,
                Tok::LBrace => {
                    p.pos += 1;
                    let mut locals = Vec::new();
                    p.parse_body(&mut patterns, &mut locals)?;
                    if !locals.is_empty() {
                        return Err(p.err("a dynamic list cannot contain a 'local:' section"));
                    }
                    if p.peek() != Some(&Tok::Semi) {
                        return Err(p.err("expected ';' after '}' in a dynamic list"));
                    }
                    p.pos += 1;
                }
                other => {
                    return Err(p.err(format!("expected '{{' in a dynamic list, found {other:?}")));
                }
            }
        }
        Ok(Self { patterns })
    }

    pub fn matches(&self, sym_name: &str) -> bool {
        let demangled = if any_cxx_pattern(&self.patterns) {
            demangle_itanium(sym_name)
        } else {
            None
        };
        let name = SymName {
            raw: sym_name,
            cxx: demangled.as_deref().unwrap_or(sym_name),
        };
        self.patterns.iter().any(|p| p.matches(&name))
    }
}

/// Parse a `--retain-symbols-file`: whitespace-separated symbol names to keep in `.symtab`.
pub fn parse_retain_symbols_file(bytes: &[u8]) -> HashSet<String> {
    String::from_utf8_lossy(bytes)
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

/// Parse a `--symbol-ordering-file`: newline-delimited symbol names, trimming leading/trailing
/// whitespace, skipping empty lines and `#` comments, and deduplicating repeated symbol names
/// while keeping first-appearance priority.
pub fn parse_symbol_ordering_file(file_name: &str, bytes: &[u8]) -> Result<Vec<String>, LinkError> {
    let text = std::str::from_utf8(bytes).map_err(|e| {
        script_err(
            file_name,
            format!("invalid UTF-8 in symbol ordering file: {e}"),
        )
    })?;
    let mut seen = HashSet::new();
    let mut ordered = Vec::new();
    for raw_line in text.lines() {
        let without_comment = raw_line.split('#').next().unwrap_or("");
        let sym = without_comment.trim();
        if sym.is_empty() {
            continue;
        }
        if seen.insert(sym.to_string()) {
            ordered.push(sym.to_string());
        }
    }
    Ok(ordered)
}

/// One named version definition of the output (`.gnu.version_d` entry `2 + index`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerDefPlan {
    pub name: String,
    pub parents: Vec<String>,
    /// `VER_FLG_WEAK`: the node names no symbols.
    pub is_weak: bool,
}

/// Per-global-symbol export decisions derived from `--version-script` / `--dynamic-list`.
/// Empty vectors mean "no decision" (every symbol keeps its default treatment).
#[derive(Debug, Clone, Default)]
pub struct SymExportPlan {
    /// `.gnu.version` index per global symbol (`VER_NDX_GLOBAL` or `2 + verdef index`).
    pub versym: Vec<u16>,
    /// The symbol is hidden by a `local:` pattern: it is neither exported nor preemptible.
    pub force_local: Vec<bool>,
    /// The symbol stays exported but references from inside the output bind to it directly
    /// (a `-shared` symbol not named by `--dynamic-list`).
    pub no_preempt: Vec<bool>,
    /// Version definitions of the output: the script's named nodes in script order, then
    /// (executables only) the versions `.symver` definitions introduce on their own.
    pub verdefs: Vec<VerDefPlan>,
    /// Global symbols an input object defines with an explicit version (`foo@VER`,
    /// `foo@@VER`), ordered by global symbol index.
    pub object_versions: Vec<ObjectSymVersion>,
}

/// The explicit version of a global symbol defined as `foo@VER` / `foo@@VER`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectSymVersion {
    pub gsym_idx: u32,
    pub version: String,
    /// `foo@@VER`: the version unversioned references to `foo` bind to.
    pub is_default: bool,
}

impl SymExportPlan {
    #[inline]
    pub fn is_force_local(&self, gsym_idx: usize) -> bool {
        self.force_local.get(gsym_idx).copied().unwrap_or(false)
    }

    #[inline]
    pub fn binds_locally(&self, gsym_idx: usize) -> bool {
        self.is_force_local(gsym_idx) || self.no_preempt.get(gsym_idx).copied().unwrap_or(false)
    }

    #[inline]
    pub fn versym_of(&self, gsym_idx: usize) -> u16 {
        self.versym
            .get(gsym_idx)
            .copied()
            .unwrap_or(VER_NDX_GLOBAL)
            .max(VER_NDX_GLOBAL)
    }
}

/// Check whether an archive file path matches `--exclude-libs` (`ALL`, exact path, canonical path,
/// basename `libfoo.a`, stem `libfoo`, or short `-l` name `foo`).
pub fn is_archive_excluded(archive_path: &str, patterns: &[String]) -> bool {
    if patterns.is_empty() {
        return false;
    }
    let ar_path = std::path::Path::new(archive_path);
    let basename = ar_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(archive_path);
    let stem = basename.strip_suffix(".a").unwrap_or(basename);
    let short = stem.strip_prefix("lib").filter(|s| !s.is_empty());
    let mut canon_ar: Option<Option<std::path::PathBuf>> = None;

    patterns.iter().any(|pat| {
        if pat == "ALL" || pat == archive_path {
            return true;
        }
        if pat.contains('/') {
            let ar_real = canon_ar.get_or_insert_with(|| std::fs::canonicalize(ar_path).ok());
            return ar_real
                .as_ref()
                .is_some_and(|ar_c| std::fs::canonicalize(pat).ok().as_ref() == Some(ar_c));
        }
        let pat_stem = pat.strip_suffix(".a").unwrap_or(pat.as_str());
        pat == basename
            || pat == stem
            || pat_stem == stem
            || short == Some(pat.as_str())
            || short == Some(pat_stem)
    })
}

/// Parse `--exclude-libs` comma- or colon-separated library names into `out`.
pub fn push_exclude_libs(out: &mut Vec<String>, spec: &str) {
    for tok in spec.split([',', ':']) {
        let trimmed = tok.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
}

/// Apply `--exclude-libs`, `--version-script`, `--dynamic-list`, and `-Bsymbolic` /
/// `-Bsymbolic-functions` to the resolved global symbols of a dynamic output.
///
/// - `--exclude-libs`: any `STV_DEFAULT` symbol whose winning definition comes from a matching
///   `.a` archive is demoted to `STV_HIDDEN` (`force_local = true`).
/// - `--version-script`: a symbol hidden by a `local:` pattern has its visibility rewritten to
///   `STV_HIDDEN`, so every later stage (`--gc-sections` roots, ICF, `.dynsym` export, PLT / GOT
///   / dynamic-relocation selection) treats it like `__attribute__((visibility("hidden")))`.
/// - `-Bsymbolic` / `-Bsymbolic-functions` / `--dynamic-list`: marks defined `-shared` symbols
///   `no_preempt = true` so internal references bind directly instead of through PLT / `GLOB_DAT`.
pub fn apply_export_control(
    store: &ColumnarStore,
    global_syms: &mut GlobalSymTable,
    script: Option<&VersionScript>,
    dynamic_list: Option<&DynamicList>,
    exclude_libs: &[String],
    symbolic: SymbolicMode,
    output_kind: OutputKind,
) -> Result<SymExportPlan, LinkError> {
    let mut plan = SymExportPlan::default();
    if !output_kind.is_dynamic() {
        return Ok(plan);
    }

    let n = global_syms.entries.len();
    let mut excluded_by_archive = vec![false; n];
    if !exclude_libs.is_empty() {
        for (g_idx, entry) in global_syms.entries.iter_mut().enumerate() {
            if is_synthesized_linker_symbol(&entry.name, &entry.resolution) {
                continue;
            }
            match &mut entry.resolution {
                SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
                    if matches!(def.st_other & 0x3, STV_DEFAULT | STV_PROTECTED)
                        && let Some((ar_id, _)) = store.objs.archive_ref[def.obj_id as usize]
                        && is_archive_excluded(&store.archive_names[ar_id as usize], exclude_libs)
                    {
                        def.st_other = (def.st_other & !0x3) | STV_HIDDEN;
                        excluded_by_archive[g_idx] = true;
                    }
                }
                SymResolution::CommonDef { min_obj, .. } => {
                    if let Some((ar_id, _)) = store.objs.archive_ref[*min_obj as usize]
                        && is_archive_excluded(&store.archive_names[ar_id as usize], exclude_libs)
                    {
                        excluded_by_archive[g_idx] = true;
                    }
                }
                _ => {}
            }
        }
    }

    // Propagate `STV_HIDDEN` / `STV_INTERNAL` from active references onto unresolved weak symbols
    // so `__attribute__((weak, visibility("hidden")))` binds locally to `NULL` instead of leaking
    // into `.dynsym` as a preemptible `STV_DEFAULT` import.
    let mut hidden_weak_undef = vec![false; n];
    for obj_id in 0..store.objs.len() {
        if !store.objs.active[obj_id] {
            continue;
        }
        let (s_start, s_end) = store.objs.sym_range[obj_id];
        for sym_id in s_start..s_end {
            let si = sym_id as usize;
            if store.syms.st_bind[si] == STB_LOCAL
                || !matches!(store.syms.st_other[si] & 0x3, STV_HIDDEN | STV_INTERNAL)
            {
                continue;
            }
            if let Some(sec_id) = store.syms.sec_id[si]
                && store.secs.discarded[sec_id as usize]
            {
                continue;
            }
            if let Some(&g_idx) = global_syms.by_name.get(store.syms.name[si].as_str())
                && !is_synthesized_linker_symbol(
                    &global_syms.entries[g_idx].name,
                    &global_syms.entries[g_idx].resolution,
                )
                && matches!(
                    global_syms.entries[g_idx].resolution,
                    SymResolution::WeakUndefined { .. }
                )
            {
                hidden_weak_undef[g_idx] = true;
            }
        }
    }

    // Global symbols whose winning definition carries an explicit version.
    for (&sym_id, ver) in &store.sym_versions {
        let si = sym_id as usize;
        if !store.objs.active[store.syms.obj_id[si] as usize] {
            continue;
        }
        let Some(&g_idx) = global_syms.by_name.get(store.syms.name[si].as_str()) else {
            continue;
        };
        if let SymResolution::StrongDef(def) | SymResolution::WeakDef(def) =
            global_syms.entries[g_idx].resolution
            && def.obj_id == store.syms.obj_id[si]
            && def.sec_id == store.syms.sec_id[si]
            && def.value == store.syms.st_value[si]
            && !matches!(def.st_other & 0x3, STV_HIDDEN | STV_INTERNAL)
        {
            plan.object_versions.push(ObjectSymVersion {
                gsym_idx: g_idx as u32,
                version: ver.version.clone(),
                is_default: ver.is_default,
            });
        }
    }
    plan.object_versions.sort_by_key(|v| v.gsym_idx);
    plan.object_versions.dedup_by_key(|v| v.gsym_idx);

    let any_excluded = excluded_by_archive.iter().any(|&b| b);
    let any_hidden_weak = hidden_weak_undef.iter().any(|&b| b);
    let has_symbolic = output_kind == OutputKind::SharedLib && symbolic != SymbolicMode::None;
    if script.is_none()
        && dynamic_list.is_none()
        && plan.object_versions.is_empty()
        && !any_excluded
        && !any_hidden_weak
        && !has_symbolic
    {
        return Ok(plan);
    }

    plan.versym = vec![VER_NDX_GLOBAL; n];
    plan.force_local = vec![false; n];
    plan.no_preempt = vec![false; n];
    for g_idx in 0..n {
        if excluded_by_archive[g_idx] || hidden_weak_undef[g_idx] {
            plan.force_local[g_idx] = true;
            plan.versym[g_idx] = VER_NDX_LOCAL;
        }
    }

    let named = script.is_some_and(|s| !s.is_anonymous());
    if let Some(script) = script.filter(|_| named) {
        plan.verdefs = script
            .nodes
            .iter()
            .map(|node| VerDefPlan {
                name: node.name.clone(),
                parents: node.parents.clone(),
                is_weak: node.globals.is_empty() && node.locals.is_empty(),
            })
            .collect();
    }

    let mut has_object_version = vec![false; n];
    for ver in &plan.object_versions {
        let g_idx = ver.gsym_idx as usize;
        let node_idx = match plan.verdefs.iter().position(|vd| vd.name == ver.version) {
            Some(idx) => idx,
            None if output_kind == OutputKind::SharedLib => {
                let def_obj = match global_syms.entries[g_idx].resolution {
                    SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
                        store.objs.name[def.obj_id as usize].clone()
                    }
                    _ => String::new(),
                };
                return Err(LinkError::UndefinedVersion {
                    object: def_obj,
                    symbol: versioned_base_name(&global_syms.entries[g_idx].name).to_string(),
                    version: ver.version.clone(),
                });
            }
            None => {
                plan.verdefs.push(VerDefPlan {
                    name: ver.version.clone(),
                    parents: Vec::new(),
                    is_weak: false,
                });
                plan.verdefs.len() - 1
            }
        };
        let hidden = if ver.is_default { 0 } else { VERSYM_HIDDEN };
        plan.versym[g_idx] = (VER_NDX_FIRST_NAMED + node_idx as u16) | hidden;
        has_object_version[g_idx] = true;
    }

    let apply_symbolic_mode = |plan: &mut SymExportPlan, g_idx: usize, res: &SymResolution, name: &str| {
        if output_kind != OutputKind::SharedLib {
            return;
        }
        if let Some(list) = dynamic_list {
            if !list.matches(name) {
                plan.no_preempt[g_idx] = true;
            }
        } else {
            match symbolic {
                SymbolicMode::None => {}
                SymbolicMode::All => {
                    plan.no_preempt[g_idx] = true;
                }
                SymbolicMode::Functions => {
                    if matches!(
                        *res,
                        SymResolution::StrongDef(def) | SymResolution::WeakDef(def)
                        if matches!(def.st_type, STT_FUNC | STT_GNU_IFUNC)
                    ) {
                        plan.no_preempt[g_idx] = true;
                    }
                }
            }
        }
    };

    for (g_idx, entry) in global_syms.entries.iter_mut().enumerate() {
        if is_synthesized_linker_symbol(&entry.name, &entry.resolution)
            || excluded_by_archive[g_idx]
        {
            continue;
        }
        if has_object_version[g_idx] {
            apply_symbolic_mode(&mut plan, g_idx, &entry.resolution, &entry.name);
            continue;
        }
        let exported = match entry.resolution {
            SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
                !matches!(def.st_other & 0x3, STV_HIDDEN | STV_INTERNAL)
            }
            SymResolution::CommonDef { .. } => true,
            _ => false,
        };
        if !exported {
            continue;
        }
        if let Some(script) = script {
            match script.classify(&entry.name) {
                VersionVerdict::Unmatched => {}
                VersionVerdict::Global { node_idx } => {
                    if named {
                        plan.versym[g_idx] = VER_NDX_FIRST_NAMED + node_idx as u16;
                    }
                }
                VersionVerdict::Local { .. } => {
                    plan.force_local[g_idx] = true;
                    plan.versym[g_idx] = VER_NDX_LOCAL;
                    match &mut entry.resolution {
                        SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
                            def.st_other = (def.st_other & !0x3) | STV_HIDDEN;
                        }
                        _ => {}
                    }
                    continue;
                }
            }
        }
        apply_symbolic_mode(&mut plan, g_idx, &entry.resolution, &entry.name);
    }
    Ok(plan)
}

/// One version an output requires from a shared library (`Elf64_Vernaux`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerNeedVersion {
    pub name: String,
    /// The `.gnu.version` index symbols of this version carry (`vna_other`).
    pub ndx: u16,
}

/// The versions an output requires from one shared library (`Elf64_Verneed`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerNeedFile {
    /// The library's `DT_SONAME` (`vn_file`).
    pub file: String,
    pub versions: Vec<VerNeedVersion>,
}

/// Serialize `.gnu.version_r`: one `Elf64_Verneed` per library, each followed by one
/// `Elf64_Vernaux` per required version. `intern` returns a name's `.dynstr` offset.
pub fn build_verneed_section(
    files: &[VerNeedFile],
    mut intern: impl FnMut(&str) -> u32,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    for (f_idx, file) in files.iter().enumerate() {
        let base = bytes.len();
        let cnt = file.versions.len();
        bytes.resize(base + ELF64_VERNEED_SIZE + cnt * ELF64_VERNAUX_SIZE, 0);
        write_u16_le(&mut bytes, base, 1); // vn_version = VER_NEED_CURRENT
        write_u16_le(&mut bytes, base + 2, cnt as u16);
        write_u32_le(&mut bytes, base + 4, intern(&file.file)); // vn_file
        write_u32_le(&mut bytes, base + 8, ELF64_VERNEED_SIZE as u32); // vn_aux
        let vn_next = if f_idx + 1 == files.len() {
            0
        } else {
            (ELF64_VERNEED_SIZE + cnt * ELF64_VERNAUX_SIZE) as u32
        };
        write_u32_le(&mut bytes, base + 12, vn_next);
        for (k, ver) in file.versions.iter().enumerate() {
            let aux = base + ELF64_VERNEED_SIZE + k * ELF64_VERNAUX_SIZE;
            write_u32_le(&mut bytes, aux, elf_hash(ver.name.as_bytes())); // vna_hash
            write_u16_le(&mut bytes, aux + 4, 0); // vna_flags
            write_u16_le(&mut bytes, aux + 6, ver.ndx); // vna_other
            write_u32_le(&mut bytes, aux + 8, intern(&ver.name)); // vna_name
            let vna_next = if k + 1 == cnt {
                0
            } else {
                ELF64_VERNAUX_SIZE as u32
            };
            write_u32_le(&mut bytes, aux + 12, vna_next);
        }
    }
    bytes
}

/// Serialize `.gnu.version_d`: the `VER_FLG_BASE` definition (index 1, named `base_name`)
/// followed by one `Elf64_Verdef` per named node (index `2..`), each with one `Elf64_Verdaux`
/// for its own name plus one per parent. `intern` returns a name's `.dynstr` offset.
pub fn build_verdef_section(
    base_name: &str,
    verdefs: &[VerDefPlan],
    mut intern: impl FnMut(&str) -> u32,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    let total = 1 + verdefs.len();
    let mut push_def = |bytes: &mut Vec<u8>, ndx: u16, flags: u16, names: &[&str], is_last: bool| {
        let base = bytes.len();
        let cnt = names.len();
        bytes.resize(base + ELF64_VERDEF_SIZE + cnt * ELF64_VERDAUX_SIZE, 0);
        write_u16_le(bytes, base, 1); // vd_version = VER_DEF_CURRENT
        write_u16_le(bytes, base + 2, flags);
        write_u16_le(bytes, base + 4, ndx);
        write_u16_le(bytes, base + 6, cnt as u16);
        write_u32_le(bytes, base + 8, elf_hash(names[0].as_bytes()));
        write_u32_le(bytes, base + 12, ELF64_VERDEF_SIZE as u32); // vd_aux
        let next = if is_last {
            0
        } else {
            (ELF64_VERDEF_SIZE + cnt * ELF64_VERDAUX_SIZE) as u32
        };
        write_u32_le(bytes, base + 16, next); // vd_next
        for (k, name) in names.iter().enumerate() {
            let aux = base + ELF64_VERDEF_SIZE + k * ELF64_VERDAUX_SIZE;
            write_u32_le(bytes, aux, intern(name)); // vda_name
            let vda_next = if k + 1 == cnt {
                0
            } else {
                ELF64_VERDAUX_SIZE as u32
            };
            write_u32_le(bytes, aux + 4, vda_next);
        }
    };

    push_def(&mut bytes, VER_NDX_GLOBAL, VER_FLG_BASE, &[base_name], total == 1);
    for (i, vd) in verdefs.iter().enumerate() {
        let mut names: Vec<&str> = Vec::with_capacity(1 + vd.parents.len());
        names.push(vd.name.as_str());
        names.extend(vd.parents.iter().map(String::as_str));
        let flags = if vd.is_weak { VER_FLG_WEAK } else { 0 };
        push_def(
            &mut bytes,
            VER_NDX_FIRST_NAMED + i as u16,
            flags,
            &names,
            i + 1 == verdefs.len(),
        );
    }
    bytes
}

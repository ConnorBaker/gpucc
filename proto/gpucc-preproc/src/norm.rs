//! GNU/glibc/libstdc++ normalization at the preprocessing-token boundary.
//! `-E` bypasses this pass. The usual path consumes token kinds directly:
//! unchanged tokens are indices into the input, only rewrites own spellings,
//! and rendering writes straight into one padded byte vector for ParseWave.

use crate::macro_expand::destringize_pragma_literal;
use crate::{
    FileId, FxHashMap, FxHashSet, LangMode, PpToken, PpTokenKind, PreprocTarget,
    PreprocTokenStream, SourceFileTable, TokenLocation, lex_tokens_from_str, tokens_would_fuse,
};
use std::borrow::Cow;
use std::ops::Index;

/// The offset is relative to a single translation unit, not the whole wave.
/// A run spans consecutive tokens with unchanged original byte spacing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ByteSourceMap {
    files: SourceFileTable,
    runs: Vec<(u32, TokenLocation)>,
    len: u32,
}

impl ByteSourceMap {
    fn record(&mut self, offset: u32, loc: TokenLocation) {
        if let Some((start, prev)) = self.runs.last_mut()
            && *start == offset
        {
            *prev = loc;
            return;
        }
        if let Some(&(start, prev)) = self.runs.last()
            && prev.file_id == loc.file_id
            && prev.line == loc.line
            && prev.is_system_header == loc.is_system_header
            && prev.col.checked_add(offset - start) == Some(loc.col)
        {
            return;
        }
        self.runs.push((offset, loc));
    }

    pub fn location_at(&self, offset: u32) -> Option<TokenLocation> {
        if offset >= self.len {
            return None;
        }
        let i = self.runs.partition_point(|&(start, _)| start <= offset);
        let &(start, mut loc) = self.runs.get(i.checked_sub(1)?)?;
        loc.col = loc.col.checked_add(offset - start)?;
        Some(loc)
    }

    pub fn logical_name(&self, id: FileId) -> &str {
        self.files.logical_name(id)
    }

    /// Resolve a GPU token to its original start in O(log R), rejecting
    /// overflow, out-of-bounds tokens and the artificial zero tail.
    pub fn lookup(&self, offset: u32, len: u32) -> Option<(FileId, &str, u32, u32)> {
        if offset.checked_add(len)? > self.len {
            return None;
        }
        let loc = self.location_at(offset)?;
        Some((
            loc.file_id,
            self.logical_name(loc.file_id),
            loc.line,
            loc.col,
        ))
    }

    fn prefix(&self, loc: TokenLocation, msg: String) -> String {
        format!(
            "{}:{}:{}: {msg}",
            self.logical_name(loc.file_id),
            loc.line,
            loc.col
        )
    }
}

/// Physical parse-wave storage. Only the renderer can create it; readers can
/// never truncate or overwrite the initialized look-ahead bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaddedBytes(Vec<u8>);

impl std::ops::Deref for PaddedBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedSourceBuffer {
    /// Includes the initialized tail. Pass `as_bytes()` rather than the tail
    /// to `gpu_parse_frontend_wave`; neither accessor allocates or clones.
    pub bytes: PaddedBytes,
    pub source_map: ByteSourceMap,
    pub top_level_asms: Vec<String>,
    pub asm_symbol_renames: FxHashMap<String, String>,
    pub cxx_asm_symbol_renames: Vec<(String, String)>,
}

impl NormalizedSourceBuffer {
    pub const PADDING: usize = 16;
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.bytes.len() - Self::PADDING]
    }
    pub fn padded_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

pub fn normalize_token_stream(
    stream: &PreprocTokenStream,
    lang: LangMode,
    target: PreprocTarget,
) -> Result<NormalizedSourceBuffer, String> {
    normalize_tokens(&stream.tokens, &stream.files, lang, target)
}

impl PreprocTokenStream {
    /// Consume the stream without cloning its provenance table. Expanded
    /// tokens and macro storage can be dropped as soon as bytes are ready.
    pub fn into_normalized_buffer(
        self,
        lang: LangMode,
        target: PreprocTarget,
    ) -> Result<NormalizedSourceBuffer, String> {
        normalize(&self.tokens, self.files, lang, target, false)
    }
}

/// Normalize already-expanded tokens. `files` is the table that owns their
/// FileIds; macro invocation and include locations are not reconstructed.
pub fn normalize_tokens(
    tokens: &[PpToken],
    files: &SourceFileTable,
    lang: LangMode,
    target: PreprocTarget,
) -> Result<NormalizedSourceBuffer, String> {
    normalize(tokens, files.clone(), lang, target, false)
}

/// Fallback for `.i`, `.ii` and `.cui` inputs, whose file identity has to be
/// reconstructed from linemarkers. This is not used by the direct path.
pub fn normalize_preprocessed_text(
    raw: &str,
    label: &str,
    lang: LangMode,
    target: PreprocTarget,
) -> Result<NormalizedSourceBuffer, String> {
    normalize_preprocessed_text_with_trigraphs(raw, label, lang, target, false)
}

/// As above, but optionally perform strict pre-C23 phase one before
/// reconstructing locations, as on the direct token-stream path.
pub fn normalize_preprocessed_text_with_trigraphs(
    raw: &str,
    label: &str,
    lang: LangMode,
    target: PreprocTarget,
    trigraphs: bool,
) -> Result<NormalizedSourceBuffer, String> {
    let translated = trigraphs
        .then(|| crate::include_cache::replace_trigraphs(raw.as_bytes()))
        .flatten();
    let (raw, columns) = match &translated {
        Some((bytes, cols)) => (
            std::str::from_utf8(bytes).map_err(|e| e.to_string())?,
            Some(cols),
        ),
        None => (raw, None),
    };
    let (tokens, files) = lex_preprocessed_text(raw, label, columns)?;
    normalize(&tokens, files, lang, target, true)
}

/// Pending stream of 32-bit token indices. Rewriting a width before its
/// declarator, for example, does not move any strings or source-map runs.
struct Plan<'a> {
    src: &'a [PpToken],
    generated: Vec<PpToken>,
    order: Vec<u32>,
}
impl Index<usize> for Plan<'_> {
    type Output = PpToken;
    fn index(&self, index: usize) -> &PpToken {
        self.token(self.order[index])
    }
}
impl<'a> Plan<'a> {
    fn new(src: &'a [PpToken]) -> Self {
        Self {
            src,
            generated: Vec::new(),
            order: Vec::with_capacity(src.len()),
        }
    }
    fn token(&self, id: u32) -> &PpToken {
        let i = id as usize;
        if i < self.src.len() {
            &self.src[i]
        } else {
            &self.generated[i - self.src.len()]
        }
    }
    fn generate(&mut self, mut token: PpToken, loc: TokenLocation) -> u32 {
        if token.file_id == FileId::SYNTHETIC {
            token.file_id = loc.file_id;
            token.is_system_header = loc.is_system_header;
            token.line = loc.line;
            token.col = loc.col;
        }
        let id = (self.src.len() + self.generated.len()) as u32;
        self.generated.push(token);
        id
    }
    fn add(&mut self, token: PpToken, loc: TokenLocation) {
        let id = self.generate(token, loc);
        self.order.push(id);
    }
    fn replace(&mut self, origin: &PpToken, word: &str) {
        let mut token = mk_ident(word, origin.leading_space);
        token.starts_line = origin.starts_line;
        self.add(token, origin.location());
    }
    fn render(&self, map: &mut ByteSourceMap) -> Result<PaddedBytes, String> {
        let mut bytes = Vec::with_capacity(self.order.len() * 5 + NormalizedSourceBuffer::PADDING);
        let literal_splices = std::mem::take(&mut map.files.literal_splices);
        let mut prev: Option<&PpToken> = None;
        for &id in &self.order {
            let tok = self.token(id);
            if let Some(p) = prev {
                if tok.starts_line {
                    bytes.push(b'\n');
                } else if tok.leading_space
                    || tokens_would_fuse(p, tok)
                        && !(
                            // Preserve a physical <:, :>, <% or %> for GPU compaction,
                            // but never form one by joining unrelated macro tokens.
                            p.file_id == tok.file_id
                                && p.line == tok.line
                                && p.col.checked_add(1) == Some(tok.col)
                                && matches!(
                                    (p.spelling(), tok.spelling().as_bytes().first()),
                                    ("<", Some(b':' | b'%')) | (":" | "%", Some(b'>'))
                                )
                        )
                {
                    bytes.push(b' ');
                }
            }
            let offset = u32::try_from(bytes.len())
                .map_err(|_| "normalized TU exceeds 32-bit byte offsets")?;
            let mut loc = tok.location();
            map.record(offset, loc);
            // A C++ raw string is a single pp-token, even across physical
            // newlines. Start a fresh byte-column run inside the token.
            if matches!(
                tok.kind,
                PpTokenKind::StringLit(_) | PpTokenKind::CharLit(_)
            ) && let Some(splices) = literal_splices.get(&loc)
                && splices
                    .last()
                    .is_some_and(|&last| (last as usize) < tok.spelling().len())
            {
                for &at in splices {
                    loc.line = loc.line.saturating_add(1);
                    loc.col = 1;
                    map.record(
                        offset
                            .checked_add(at)
                            .ok_or("normalized TU exceeds 32-bit byte offsets")?,
                        loc,
                    );
                }
            } else if let PpTokenKind::StringLit(raw) = &tok.kind {
                for (i, _) in raw.match_indices('\n') {
                    loc.line = loc.line.saturating_add(1);
                    loc.col = 1;
                    let next = u32::try_from(bytes.len() + i + 1)
                        .map_err(|_| "normalized TU exceeds 32-bit byte offsets")?;
                    map.record(next, loc);
                }
            }
            bytes.extend_from_slice(tok.spelling().as_bytes());
            prev = Some(tok);
        }
        if !bytes.is_empty() {
            bytes.push(b'\n');
        }
        map.len = bytes
            .len()
            .try_into()
            .map_err(|_| "normalized TU exceeds 32-bit byte offsets")?;
        bytes.resize(bytes.len() + NormalizedSourceBuffer::PADDING, 0);
        Ok(PaddedBytes(bytes))
    }
}

fn mk_ident(s: &str, space: bool) -> PpToken {
    PpToken::new(PpTokenKind::Ident(s.to_string()), space, false, 1)
}

fn mk_punct(s: &str, space: bool) -> PpToken {
    PpToken::new(PpTokenKind::Punct(s.to_string()), space, false, 1)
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
                b'a' => out.push('\x07'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'v' => out.push('\x0b'),
                b'e' | b'E' => out.push('\x1b'),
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

/// Shared by the token stream and the already-preprocessed input path.
/// Unlike #line, a GNU linemarker is not macro-expanded and can carry flags.
pub(crate) fn line_control(
    args: &[PpToken],
    standard: bool,
    system: bool,
) -> Result<(u32, Option<String>, bool), String> {
    let Some(number) = args.first() else {
        return Err("missing line number in `#line` directive".into());
    };
    let line = number
        .spelling()
        .parse::<u32>()
        .ok()
        .filter(|&n| (n > 0 || !standard) && matches!(number.kind, PpTokenKind::PpNumber(_)))
        .ok_or_else(|| {
            format!(
                "invalid line number `{}` in `#line` directive",
                number.spelling()
            )
        })?;
    if standard && args.len() > 2 {
        return Err(format!(
            "unexpected extra token `{}` at end of `#line` directive",
            args[2].spelling()
        ));
    }
    let Some(file) = args.get(1) else {
        return Ok((line, None, system));
    };
    if !matches!(file.kind, PpTokenKind::StringLit(_)) || !file.spelling().starts_with('"') {
        return Err(format!(
            "expected narrow filename string literal in `#line`, found `{}`",
            file.spelling()
        ));
    }
    let flags = &args[2..];
    if let Some(flag) = flags
        .iter()
        .find(|f| !matches!(f.spelling(), "1" | "2" | "3" | "4"))
    {
        return Err(format!("invalid GNU linemarker flag `{}`", flag.spelling()));
    }
    let system = if standard {
        system
    } else {
        flags.iter().any(|f| f.spelling() == "3")
    };
    Ok((line, Some(decode_c_string_literal(file.spelling())), system))
}

fn lex_preprocessed_text(
    raw_text: &str,
    file_label: &str,
    columns: Option<&crate::include_cache::TrigraphColumns>,
) -> Result<(Vec<PpToken>, SourceFileTable), String> {
    let (mut tokens, mut splices) = crate::macro_expand::lex_with_splices(raw_text, file_label)
        .map_err(|e| format!("lexer error in `{file_label}`: {e}"))?;
    let mut files = SourceFileTable::new();
    let mut file_id = files.intern(file_label, None, false, None);
    let mut delta = 0i64;
    // The standalone lexer does not mark directives. Only inspect actual directive
    // lines, not strings or `#` tokens in the middle of a line.
    for line in tokens.chunk_by_mut(|_, next| !next.starts_line) {
        let mut directive = false;
        if let [hash, keyword, ..] = &*line
            && hash.is_punct("#")
        {
            directive = is_ident(keyword, "pragma");
            let standard = is_ident(keyword, "line");
            let args = if standard { &line[2..] } else { &line[1..] };
            if standard || matches!(keyword.kind, PpTokenKind::PpNumber(_)) {
                let (next_line, name, system) =
                    line_control(args, standard, files.is_system_header(file_id)).map_err(
                        |msg| {
                            format!(
                                "{}:{}:{}: {msg}",
                                files.logical_name(file_id),
                                i64::from(hash.line) + delta,
                                hash.col
                            )
                        },
                    )?;
                let last = line.last().unwrap();
                let last = last.line.saturating_add(
                    splices
                        .get(&(last.line, last.col))
                        .map_or(0, |s| s.len() as u32),
                );
                delta = i64::from(next_line) - i64::from(last) - 1;
                if let Some(name) = name {
                    file_id = files.intern(&name, None, system, None);
                }
                directive = true;
            }
        }
        for tok in line {
            let physical = (tok.line, tok.col);
            if let Some(cols) = columns {
                tok.col = cols.physical(tok.line, tok.col);
            }
            tok.file_id = file_id;
            tok.is_system_header = files.is_system_header(file_id);
            tok.line = (i64::from(tok.line) + delta).clamp(1, i64::from(u32::MAX)) as u32;
            if !splices.is_empty()
                && let Some(offsets) = splices.remove(&physical)
            {
                files.literal_splices.insert(tok.location(), offsets);
            }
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
fn check_pragma(body: &[PpToken]) -> Result<(), String> {
    if body.first().is_some_and(|t| is_ident(t, "pack"))
        && let Some(rp) = find_matching_close(body, 1, "(", ")")
    {
        let args = &body[2..rp];
        let reset = args.is_empty() || (args.len() == 1 && is_ident(&args[0], "pop"));
        if !reset {
            return Err("unsupported `#pragma pack(...)`: the frontend does not yet emit packed aggregate layouts".into());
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
    map: &ByteSourceMap,
) -> Result<Option<usize>, String> {
    let tok = &tokens[i];
    let at = |msg| map.prefix(tok.location(), msg);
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
    map: &ByteSourceMap,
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
/// Rewrite GCC symbolic operand names `[dst] "=r"(out)`, rewrite `[name]` -> positional `%0`, `%1`, ... in the template string
/// and drop `[name]` prefixes so the frontend lowers them seamlessly.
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
                    c2.col = c2.col.saturating_add(1);
                    c2.starts_line = false;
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
    let mut outputs = 0;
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
                    let mut op_toks = &sec_slice[seg_s..k];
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
                        op_toks = &op_toks[3..];
                    }
                    if sec_idx == 0 {
                        outputs += 1;
                    } else if let Some((constraint, rest)) = op_toks.split_first()
                        && let PpTokenKind::StringLit(lit) = &constraint.kind
                        && lit.contains('[')
                    {
                        // Matching constraints can name an output as well:
                        // after removing `[dst]`, `"[dst]"` must become `"0"`.
                        let decoded = decode_c_string_literal(lit);
                        let mut tail = decoded.as_str();
                        let mut fixed = String::new();
                        while let Some((prefix, rest)) = tail.split_once('[') {
                            let (name, after) = rest
                                .split_once(']')
                                .ok_or("unterminated symbolic inline asm constraint")?;
                            let Some((_, ord)) =
                                sym_names.iter().find(|(n, i)| n == name && *i < outputs)
                            else {
                                return Err(format!(
                                    "undefined symbolic inline asm output `[{name}]`"
                                ));
                            };
                            fixed.push_str(prefix);
                            fixed.push_str(&ord.to_string());
                            tail = after;
                        }
                        fixed.push_str(tail);
                        stripped_tail.push(PpToken {
                            kind: mk_str_lit(&fixed, false).kind,
                            ..constraint.clone()
                        });
                        op_toks = rest;
                    }
                    stripped_tail.extend_from_slice(op_toks);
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

    if sym_names.is_empty() {
        return Ok(inner.to_vec());
    }
    let mut rebuilt = Vec::with_capacity(1 + stripped_tail.len());
    rebuilt.push(PpToken {
        kind: mk_str_lit(&new_tmpl, false).kind,
        ..inner[0].clone()
    });
    rebuilt.extend(stripped_tail);
    Ok(rebuilt)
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
fn is_unrepresentable_builtin_vector_type(name: &str) -> bool {
    name == "__arm_data512_t" || (name.starts_with("__SV") && name.ends_with("_t"))
}

/// Keep the spelling of semantic GNU operators (`__real__`, `__imag__`,
/// `__builtin_offsetof`) distinct from ordinary library identifiers. In
/// particular offsetof's first argument is a type, not an expression.
fn keyword(name: &str, lang: LangMode, target: PreprocTarget) -> Option<&'static str> {
    Some(match name {
        "__restrict" | "__restrict__" => "restrict",
        "__inline" | "__inline__" => "inline",
        "__signed" | "__signed__" => "signed",
        "__const" | "__const__" => "const",
        "__volatile" | "__volatile__" => "volatile",
        "__typeof" | "__typeof__" => "typeof",
        "__alignof" | "__alignof__" => {
            if lang.is_cxx() {
                "alignof"
            } else {
                "_Alignof"
            }
        }
        "__real" => "__real__",
        "__imag" => "__imag__",
        "__builtin_va_list" => match target {
            PreprocTarget::AArch64Linux => "__gpucc_aarch64_va_list",
            _ => "__gpucc_x86_64_va_list",
        },
        // _Float16, binary128 and x87 long double have distinct ABIs.
        // Leave non-equivalent extended types to the typed frontend.
        "_Float32" => "float",
        "_Float64" | "_Float32x" => "double",
        "__int128_t" => "__int128",
        _ => return None,
    })
}

fn mode_word(mode: &str) -> Result<&'static str, String> {
    Ok(match strip_attr_underscores(mode) {
        "QI" | "byte" => "char",
        "HI" => "short",
        "SI" => "int",
        "DI" | "word" | "pointer" => "long",
        "TI" => "__int128",
        "HF" => "_Float16",
        "SF" => "float",
        "DF" => "double",
        "TF" => "_Float128",
        other => return Err(format!("unsupported GNU mode `{other}`")),
    })
}

impl Plan<'_> {
    // Replace only base type specifiers, not e.g. integer tokens inside
    // aligned(...), the bounds of a parameter or an earlier record body.
    fn mode(&mut self, start: usize, word: &'static str, target: PreprocTarget) -> bool {
        let mut sign = None;
        let mut widths = Vec::new();
        let mut depth = 0usize;
        for i in start..self.order.len() {
            match self[i].spelling() {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => depth = depth.saturating_sub(1),
                "unsigned" | "signed" if depth == 0 => sign = Some(i),
                // mode(pointer) on a pointer does not change its pointee.
                "*" if depth == 0 => return word == "long",
                "char" | "int" | "short" | "long" | "__int128" | "float" | "double"
                | "_Float16" | "_Float128"
                    if depth == 0 =>
                {
                    widths.push(i)
                }
                _ => {}
            }
        }
        let float = |s: &str| matches!(s, "float" | "double" | "_Float16" | "_Float128");
        if float(word) != widths.iter().any(|&i| float(self[i].spelling())) {
            return false;
        }
        let Some(&first) = widths.first() else {
            if let Some(index) = sign {
                let id = self.generate(mk_ident(word, true), self[index].location());
                self.order.insert(index + 1, id);
                return true;
            }
            return false;
        };
        for &i in widths[1..].iter().rev() {
            self.order.remove(i);
        }
        let loc = self[first].location();
        let mut token = mk_ident(word, self[first].leading_space);
        token.starts_line = self[first].starts_line;
        let unsigned_char = self[first].spelling() == "char" && target.char_is_unsigned();
        if (word == "char" || unsigned_char) && sign.is_none() {
            // QI on int is signed. On AArch64 a mode conversion from
            // plain char instead preserves that type's unsignedness.
            token.kind =
                PpTokenKind::Ident(if unsigned_char { "unsigned" } else { "signed" }.into());
            let extra = self.generate(mk_ident(word, true), loc);
            self.order.insert(first + 1, extra);
        }
        self.order[first] = self.generate(token, loc);
        true
    }

    fn attributes(
        &mut self,
        mut inner: &[PpToken],
        start: usize,
        loc: TokenLocation,
    ) -> Result<Option<&'static str>, String> {
        while !inner.is_empty() && find_matching_close(inner, 0, "(", ")") == Some(inner.len() - 1)
        {
            inner = &inner[1..inner.len() - 1];
        }
        let mut mode = None;
        let mut preserved = Vec::new();
        let mut i = 0;
        while i < inner.len() {
            if is_ident(&inner[i], "using") && inner.get(i + 2).is_some_and(|t| t.is_punct(":")) {
                i += 3;
                continue;
            }
            if inner.get(i + 1).is_some_and(|t| t.is_punct("::")) {
                i += 2;
            }
            let Some(raw) = inner.get(i).and_then(PpToken::as_ident) else {
                i += 1;
                continue;
            };
            let canon = strip_attr_underscores(raw);
            i += 1;
            let args = if let Some(close) = find_matching_close(inner, i, "(", ")") {
                let args = &inner[i + 1..close];
                i = close + 1;
                Some(args)
            } else {
                None
            };
            match canon {
                "mode" => {
                    let Some([name]) = args else {
                        return Err("expected one GNU mode".into());
                    };
                    let word = mode_word(name.spelling())?;
                    if mode.replace(word).is_some_and(|old| old != word) {
                        return Err("conflicting GNU modes".into());
                    }
                    continue;
                }
                "section" | "alias" | "visibility" | "symver" => {
                    let value = args
                        .and_then(decode_attr_string_tokens)
                        .filter(|s| !s.is_empty() && !s.contains('\0'))
                        .ok_or_else(|| format!("`{canon}` requires a nonempty string argument"))?;
                    if canon == "visibility"
                        && !matches!(
                            value.as_str(),
                            "default" | "internal" | "hidden" | "protected"
                        )
                        || canon == "symver" && !value.contains('@')
                    {
                        return Err(format!("invalid `{canon}` attribute argument"));
                    }
                }
                "constructor" | "destructor" => {
                    if let Some(args) = args
                        && !args.is_empty()
                        && !parse_simple_u64(args).is_some_and(|n| n <= u16::MAX as u64)
                    {
                        return Err(format!("`{canon}` priority must be in 0..=65535"));
                    }
                }
                "aligned" => {
                    if let Some([]) = args {
                        return Err("empty `aligned` attribute argument".into());
                    }
                    if let Some([op, ..]) = args
                        && is_any_alignof_kw(op)
                        && (start..self.order.len())
                            .any(|i| self[i].spelling().starts_with("__max_align"))
                    {
                        continue;
                    }
                }
                "vector_size" | "ext_vector_type" | "cleanup"
                    if args.is_none_or(|args| args.is_empty()) =>
                {
                    return Err(format!("`{canon}` requires an argument"));
                }
                "weakref" => return Err("unsupported symbol `weakref` attribute".into()),
                "weak" | "packed" | "vector_size" | "transparent_union" | "used" | "gnu_inline"
                | "cleanup" | "ext_vector_type" | "noreturn" | "always_inline" | "noinline"
                | "cold" | "hot" | "fallthrough" => {}
                _ => continue,
            }
            if !preserved.is_empty() {
                preserved.push(mk_punct(",", false));
            }
            preserved.push(mk_ident(&format!("__{canon}__"), false));
            if let Some(args) = args {
                preserved.push(mk_punct("(", false));
                preserved.extend_from_slice(args);
                preserved.push(mk_punct(")", false));
            }
        }
        if !preserved.is_empty() {
            for token in [
                mk_ident("__attribute__", true),
                mk_punct("(", false),
                mk_punct("(", false),
            ]
            .into_iter()
            .chain(preserved)
            .chain([mk_punct(")", false), mk_punct(")", false)])
            {
                self.add(token, loc);
            }
        }
        Ok(mode)
    }

    fn symver(&mut self, symbol: &str, version: &str, loc: TokenLocation) {
        for t in [
            mk_ident("__attribute__", true),
            mk_punct("(", false),
            mk_punct("(", false),
            mk_ident("__symver_pair__", false),
            mk_punct("(", false),
            mk_str_lit(symbol, false),
            mk_punct(",", false),
            mk_str_lit(version, false),
            mk_punct(")", false),
            mk_punct(")", false),
            mk_punct(")", false),
            mk_punct(";", false),
        ] {
            self.add(t, loc);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Brace {
    ExternC,
    Namespace,
    Record,
    Block,
}

/// Keep `.symver` in the ELF attribute path in C, not in the assembler.
/// Otherwise forward the literal verbatim: newlines, quoted semicolons and
/// assembler comments are part of the input to the module assembler.
fn module_asm(
    plan: &mut Plan<'_>,
    asm: String,
    loc: TokenLocation,
    cxx: bool,
    out: &mut Vec<String>,
) {
    if cxx || !asm.contains(".symver") {
        out.push(asm);
        return;
    }
    let mut rest = String::new();
    // GAS string directives may themselves contain `; .symver ...;`.
    // Do not steal an apparent directive from inside a quoted operand.
    let mut quoted = false;
    let mut escape = false;
    for line in asm.split_inclusive(|ch| {
        if escape {
            escape = false;
        } else if ch == '\\' {
            escape = true;
        } else if ch == '"' {
            quoted = !quoted;
        }
        !quoted && matches!(ch, '\n' | ';')
    }) {
        if let Some(tail) = line
            .trim_end_matches(['\n', ';'])
            .trim()
            .strip_prefix(".symver")
            && tail.starts_with(char::is_whitespace)
            && let Some((orig, ver)) = tail.split_once(',')
            && !orig.trim().is_empty()
            && ver.contains('@')
        {
            plan.symver(orig.trim(), ver.split(',').next().unwrap().trim(), loc);
        } else {
            rest.push_str(line);
        }
    }
    if !rest.trim().is_empty() {
        out.push(rest);
    }
}

fn normalize(
    tokens: &[PpToken],
    files: SourceFileTable,
    lang: LangMode,
    target: PreprocTarget,
    from_text: bool,
) -> Result<NormalizedSourceBuffer, String> {
    if tokens.len() > u32::MAX as usize {
        return Err("too many preprocessing tokens".into());
    }
    let mut map = ByteSourceMap {
        files,
        ..Default::default()
    };
    let mut plan = Plan::new(tokens);
    let mut top_level_asms = Vec::new();
    let mut asm_symbol_renames = FxHashMap::default();
    let mut cxx_asm_symbol_renames = Vec::new();
    let launches = lang
        .is_cuda()
        .then(|| cuda_launch_delimiters(tokens, from_text));
    let mut braces = Vec::new();
    let mut start = 0;
    let mut scope_start = 0;
    let mut depth = 0usize;
    let mut pinned = false;
    // Each parameter/type-id owns its own base type. Never let a nested
    // __mode__ rewrite an enclosing declarator (notably a return type).
    let mut mode_start = 0;
    let mut pending_mode = None;
    let mut mode_parents = Vec::new();
    let mut cxx_aliases = FxHashSet::default();
    let mut i = 0;
    while let Some(tok) = tokens.get(i) {
        let loc = tok.location();
        let at = |msg| map.prefix(loc, msg);
        if let Some(end) = directive_end(tokens, i, from_text, &map)? {
            i = end;
            continue;
        }
        if launches.as_ref().is_some_and(|set| set.contains(&i)) {
            let mut delim = mk_punct(
                if tok.is_punct("<<") { "<<<" } else { ">>>" },
                tok.leading_space,
            );
            delim.starts_line = tok.starts_line;
            plan.add(delim, loc);
            i += 2;
            continue;
        }
        let attr = if is_any_attr_kw(tok) {
            let close = find_matching_close(tokens, i + 1, "(", ")")
                .ok_or_else(|| at("malformed GNU attribute".into()))?;
            Some((close, close))
        } else if tok.is_punct("[")
            && tokens
                .get(i + 1)
                .is_some_and(|t| t.is_punct("[") && !t.leading_whitespace())
        {
            find_matching_close(tokens, i, "[", "]")
                .filter(|&j| j >= i + 3 && tokens[j - 1].is_punct("]"))
                .map(|j| (j - 1, j))
        } else {
            None
        };
        if let Some((end, close)) = attr {
            let pos = plan.order.len();
            let body = operand_tokens(&tokens[i + 2..end], from_text, &map)?;
            if let Some(mode) = plan.attributes(&body, start, loc).map_err(at)?
                && pending_mode
                    .replace((mode, loc, pos))
                    .is_some_and(|(old, _, _)| old != mode)
            {
                return Err(at("conflicting GNU modes".into()));
            }
            i = close + 1;
            continue;
        }
        if is_any_asm_kw(tok) {
            let mut open = i + 1;
            let mut volatile = None;
            let mut inline = false;
            while let Some(qualifier) = tokens.get(open) {
                if is_any_volatile_kw(qualifier) {
                    if volatile.replace(qualifier).is_some() {
                        return Err(at("duplicate volatile asm qualifier".into()));
                    }
                } else if matches!(
                    qualifier.as_ident(),
                    Some("inline" | "__inline" | "__inline__")
                ) {
                    if inline {
                        return Err(at("duplicate inline asm qualifier".into()));
                    }
                    inline = true;
                } else if is_ident(qualifier, "goto") {
                    return Err(at("unsupported `asm goto` statement".into()));
                } else {
                    break;
                }
                open += 1;
            }
            let close = find_matching_close(tokens, open, "(", ")")
                .ok_or_else(|| at("malformed asm statement".into()))?;
            let inner = operand_tokens(&tokens[open + 1..close], from_text, &map)?;
            let decl_scope = !braces.contains(&Brace::Block) && depth == 0;
            // Look through leading attributes and linemarkers. The last
            // statement boundary, not just the first raw token, matters.
            let local_extern = !decl_scope
                && depth == 0
                && (start..plan.order.len()).any(|k| is_ident(&plan[k], "extern"));
            let mut next = close + 1;
            if decl_scope && plan.order.len() == start {
                let asm = decode_attr_string_tokens(&inner)
                    .ok_or_else(|| at("top-level asm requires string literals".into()))?;
                module_asm(&mut plan, asm, loc, lang.is_cxx(), &mut top_level_asms);
                if tokens.get(next).is_some_and(|t| t.is_punct(";")) {
                    next += 1;
                }
                start = plan.order.len();
                mode_start = start;
                scope_start = next;
            } else if decl_scope || local_extern {
                if volatile.is_some() || inline {
                    return Err(at("qualified asm label on declaration".into()));
                }
                let label = decode_attr_string_tokens(&inner)
                    .ok_or_else(|| at("malformed asm label".into()))?;
                let label = label.strip_prefix('\x01').unwrap_or(&label);
                if label.is_empty() || label.contains('\0') {
                    return Err(at("empty or invalid asm label".into()));
                }
                // Do not let trailing attributes, including glibc's nothrow
                // attribute, steal the function name from __REDIRECT_NTH.
                let mut prefix = Vec::new();
                let mut j = scope_start;
                while j < i {
                    if is_any_attr_kw(&tokens[j])
                        && let Some(end) = find_matching_close(tokens, j + 1, "(", ")")
                    {
                        j = end + 1;
                        continue;
                    }
                    if !tokens[j].pragma_line {
                        prefix.push(tokens[j].clone());
                    }
                    j += 1;
                }
                let name = extract_declarator_name(&prefix)
                    .ok_or_else(|| at(format!("cannot identify declarator for `{label}`")))?;
                let extern_c = prefix
                    .windows(2)
                    .any(|p| is_ident(&p[0], "extern") && p[1].spelling() == "\"C\"");
                if !lang.is_cxx()
                    || (local_extern && !decl_scope)
                    || extern_c
                    || braces.contains(&Brace::ExternC)
                    || name == "main"
                {
                    if asm_symbol_renames
                        .insert(name.clone(), label.into())
                        .is_some_and(|old| old != label)
                    {
                        return Err(at(format!("conflicting asm labels for {name}")));
                    }
                } else {
                    cxx_asm_symbol_renames.push((name, label.into()));
                }
            } else {
                if pinned && volatile.is_none() {
                    return Err(at("unsupported local pinned register variable".into()));
                }
                plan.replace(tok, "asm");
                if let Some(qualifier) = volatile {
                    plan.replace(qualifier, "volatile");
                }
                plan.order.push(open as u32);
                for t in normalize_inline_asm_symbolic_operands(&inner).map_err(at)? {
                    plan.add(t, loc);
                }
                plan.order.push(close as u32);
            }
            i = next;
            continue;
        }
        if let Some(name) = tok.as_ident() {
            match name {
                "__extension__" | "register" => {
                    pinned |= name == "register" && depth == 0;
                    i += 1;
                    continue;
                }
                "__uint128_t" => {
                    plan.replace(tok, "unsigned");
                    plan.add(mk_ident("__int128", true), loc);
                    i += 1;
                    continue;
                }
                "short" | "int" | "char"
                    if tokens.get(i + 1).is_some_and(|t| {
                        matches!(
                            t.as_ident(),
                            Some("signed" | "unsigned" | "__signed" | "__signed__")
                        )
                    }) =>
                {
                    let signed = &tokens[i + 1];
                    let mut word = mk_ident(
                        if is_ident(signed, "unsigned") {
                            "unsigned"
                        } else {
                            "signed"
                        },
                        tok.leading_space,
                    );
                    word.starts_line = tok.starts_line;
                    plan.add(word, signed.location());
                    plan.add(mk_ident(name, true), loc);
                    i += 2;
                    continue;
                }
                "using"
                    if lang.is_cxx()
                        && tokens
                            .get(i + 1..i + 4)
                            .is_some_and(|t| t[0].is_punct("::") && t[2].is_punct(";")) =>
                {
                    let alias = &tokens[i + 2];
                    if is_std_c_type_ident(alias.spelling())
                        || cxx_aliases.contains(alias.spelling())
                    {
                        plan.order.push(i as u32);
                        plan.add(mk_ident(alias.spelling(), true), alias.location());
                        plan.add(mk_punct("=", true), loc);
                        i += 1;
                        continue;
                    }
                }
                _ => {}
            }
            if let Some(word) = keyword(name, lang, target) {
                plan.replace(tok, word);
                i += 1;
                continue;
            }
        }
        let boundary = matches!(tok.spelling(), "=" | "{" | ";" | "," | ")" | "]" | "}");
        if boundary && let Some((mode, origin, pos)) = pending_mode.take() {
            // `int a __attribute__((mode(QI))), b;` changes only a. A
            // rewrite of the common base here would silently shrink b too.
            if depth == 0
                && tok.is_punct(",")
                && pos > mode_start
                && plan[pos - 1].as_ident().is_some_and(|s| {
                    !matches!(
                        s,
                        "int"
                            | "long"
                            | "short"
                            | "char"
                            | "unsigned"
                            | "signed"
                            | "float"
                            | "double"
                            | "__int128"
                            | "typedef"
                            | "const"
                            | "volatile"
                            | "static"
                            | "extern"
                    )
                })
            {
                return Err(map.prefix(
                    origin,
                    "GNU mode on one of multiple declarators requires a separate declaration"
                        .into(),
                ));
            }
            if !plan.mode(mode_start, mode, target) {
                return Err(map.prefix(
                    origin,
                    "GNU mode requires a compatible arithmetic or pointer declaration".into(),
                ));
            }
        }
        if tok.is_punct("(") || tok.is_punct("[") {
            mode_parents.push((mode_start, pending_mode.take()));
            mode_start = plan.order.len() + 1;
            depth += 1;
        } else if tok.is_punct(")") || tok.is_punct("]") {
            if let Some((outer, mode)) = mode_parents.pop() {
                mode_start = outer;
                pending_mode = mode;
            }
            depth = depth.saturating_sub(1);
        } else if boundary {
            mode_start = plan.order.len() + 1;
        }
        let mut reset = false;
        if tok.is_punct("{") {
            let prefix = &tokens[scope_start..i];
            let brace = if braces.last() == Some(&Brace::Block) {
                Brace::Block
            } else if plan.order.len() == start + 2
                && is_ident(&plan[start], "extern")
                && plan[start + 1].spelling() == "\"C\""
            {
                Brace::ExternC
            } else if prefix.iter().any(|t| is_ident(t, "namespace")) {
                Brace::Namespace
            } else if prefix
                .iter()
                .any(|t| matches!(t.as_ident(), Some("struct" | "union" | "class" | "enum")))
                && !prefix.last().is_some_and(|t| t.is_punct(")"))
            {
                Brace::Record
            } else {
                Brace::Block
            };
            braces.push(brace);
            reset = true;
        } else if tok.is_punct("}") {
            braces.pop();
            reset = true;
        } else if tok.is_punct(";") && depth == 0 {
            if lang.is_cxx()
                && tokens
                    .get(scope_start)
                    .is_some_and(|t| is_ident(t, "typedef"))
                && i > scope_start
                && let Some(id) = tokens[i - 1].as_ident()
            {
                cxx_aliases.insert(id);
            }
            reset = true;
        }
        plan.order.push(i as u32);
        if reset {
            start = plan.order.len();
            scope_start = i + 1;
            pinned = false;
        }
        i += 1;
    }
    if let Some((_, loc, _)) = pending_mode {
        return Err(map.prefix(loc, "unterminated GNU mode declaration".into()));
    }
    if !lang.is_cxx() {
        plan.c_declarations()?;
    }
    let bytes = plan.render(&mut map)?;
    Ok(NormalizedSourceBuffer {
        bytes,
        source_map: map,
        top_level_asms,
        asm_symbol_renames,
        cxx_asm_symbol_renames,
    })
}

impl Plan<'_> {
    /// C header-only rewrites. Keep the common case (no changes) in place;
    /// defer insertions/deletions to a linear gather over the index vector.
    fn c_declarations(&mut self) -> Result<(), String> {
        let mut opaque = FxHashSet::<String>::default();
        let mut function_types = FxHashSet::<String>::default();
        let mut edits = Vec::<(usize, usize, Vec<u32>)>::new();
        let mut start = 0;
        let mut braces = 0usize;
        let mut depth = 0usize;
        let mut function = false;
        let mut mention = None;
        let mut paren = None;
        let mut close = None;
        let mut init = false;
        for i in 0..self.order.len() {
            let tok = &self[i];
            if let Some(name) = tok.as_ident() {
                if is_unrepresentable_builtin_vector_type(name) || opaque.contains(name) {
                    mention = Some(i);
                }
                if function_types.contains(name)
                    && i + 1 < self.order.len()
                    && self[i + 1].is_punct("*")
                {
                    edits.push((i + 1, i + 2, Vec::new()));
                }
            }
            match tok.spelling() {
                "{" => {
                    if braces == 0 && depth == 0 && i > start && self[i - 1].is_punct(")") && !init
                    {
                        function = true;
                    }
                    braces += 1;
                }
                "}" => braces = braces.saturating_sub(1),
                "=" if braces == 0 && depth == 0 => init = true,
                "(" | "[" => {
                    if tok.is_punct("(") && braces == 0 && depth == 0 && paren.is_none() {
                        paren = Some(i);
                    }
                    depth += 1;
                }
                ")" | "]" => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 && braces == 0 && close.is_none() && paren.is_some() {
                        close = Some(i);
                    }
                }
                _ => {}
            }
            if braces != 0 || depth != 0 || !(tok.is_punct(";") || function && tok.is_punct("}")) {
                continue;
            }
            if let Some(index) = mention.take() {
                // glibc bits/math-vector.h publishes unused declarations of
                // ACLE types. Never erase a use in a body or an initializer.
                if function || init || (start..i).any(|k| self[k].is_punct("{")) {
                    return Err(format!(
                        "unsupported AArch64 builtin vector type `{}`",
                        self[index].spelling()
                    ));
                }
                if is_ident(&self[start], "typedef")
                    && i > start
                    && let Some(alias) = self[i - 1].as_ident()
                {
                    opaque.insert(alias.to_owned());
                }
                while edits.last().is_some_and(|(pos, ..)| *pos >= start) {
                    edits.pop();
                }
                edits.push((start, i + 1, Vec::new()));
            } else if !function
                && !init
                && let Some(mut lp) = paren
                && lp > start
                && i > lp + 1
                && self[i - 1].is_punct(")")
            {
                // Function typedefs in glibc: typedef R Fn(A) or R (Fn)(A).
                let mut prototype = !self[lp + 1].is_punct("*");
                if is_ident(&self[start], "typedef") {
                    let wrapped = lp + 3 < i
                        && self[lp + 1].as_ident().is_some()
                        && self[lp + 2].is_punct(")")
                        && self[lp + 3].is_punct("(");
                    let alias = if wrapped { lp + 1 } else { lp - 1 };
                    if wrapped {
                        lp += 3;
                    }
                    if (wrapped || close == Some(i - 1))
                        && alias >= start + 2
                        && let Some(id) = self[alias].as_ident()
                        && !matches!(id, "typeof" | "__attribute__" | "_Alignas" | "alignas")
                    {
                        function_types.insert(id.to_owned());
                        let at = self[alias].location();
                        let open = self.generate(mk_punct("(", true), at);
                        let star = self.generate(mk_punct("*", false), at);
                        let name = self.generate(mk_ident(self[alias].spelling(), false), at);
                        let close = self.generate(mk_punct(")", false), at);
                        edits.push((
                            alias - usize::from(wrapped),
                            lp,
                            vec![open, star, name, close],
                        ));
                        prototype = true;
                    }
                }
                if prototype
                    && !matches!(
                        self[lp - 1].as_ident(),
                        Some("__attribute__" | "typeof" | "_Static_assert")
                    )
                {
                    let mut param = 0;
                    let mut level = 0usize;
                    let mut array = false;
                    for k in lp + 1..i {
                        match self[k].spelling() {
                            "," if level == 0 => {
                                param += 1;
                                array = false;
                            }
                            "[" | "(" => {
                                if level == 0 && !array && self[k].is_punct("[") {
                                    array = true;
                                    if matches!(
                                        self[k - 1].spelling(),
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
                                            | "*"
                                    ) {
                                        let name = self.generate(
                                            mk_ident(&format!("__gpucc_arr_p{param}"), true),
                                            self[k].location(),
                                        );
                                        edits.push((k, k, vec![name]));
                                    }
                                }
                                level += 1;
                            }
                            ")" | "]" => level = level.saturating_sub(1),
                            _ => {}
                        }
                    }
                }
            }
            start = i + 1;
            paren = None;
            close = None;
            init = false;
            function = false;
        }
        if !edits.is_empty() {
            edits.sort_by_key(|e| e.0);
            let mut order = Vec::with_capacity(self.order.len());
            let mut at = 0;
            for (from, to, new) in edits {
                if at > from {
                    return Err("overlapping declaration rewrites".into());
                }
                order.extend_from_slice(&self.order[at..from]);
                order.extend(new);
                at = to;
            }
            order.extend_from_slice(&self.order[at..]);
            self.order = order;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unchanged_columns_coalesce_but_rewrites_and_file_changes_split_runs() {
        let input = "int a,b,c,d; __const  int x;\n# 1 \"b.h\" 1\nint b;";
        let b =
            normalize_preprocessed_text(input, "a.i", LangMode::C11, PreprocTarget::X86_64Linux)
                .unwrap();
        let map = &b.source_map;
        assert_eq!(map.runs.len(), 3);
        assert!(map.runs.windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(map.lookup(0, 3).unwrap().1, "a.i");
        assert_eq!(map.lookup(map.runs[2].0, 3).unwrap().1, "b.h");
    }
}

//! Pass 1: Extended Lexical DFA Endomorphism Monoid & Columnar SoA Tokenizer.
//!
//! Represents each source byte's lexical effect as a finite state transition
//! table `[u8; N_STATES]` forming an associative endomorphism monoid `(S^S, o, id)`
//! (`f.combine(g)` = `s -> g(f(s))`). Scanning the endomorphisms in parallel
//! resolves lexical context across code, identifiers, pp-numbers, comments,
//! string literals (including raw `R"(...)"`), and character literals,
//! after which tokens are packed into a flat Structure-of-Arrays `TokTable`.

use crate::algebra::{ComputeBackend, Monoid};

pub const N_STATES: usize = 16;

/// Lexical DFA states resolved in parallel across raw C/CUDA source bytes.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LexState {
    NormalCode = 0,
    LineComment = 1,
    BlockCommentOpen = 2,
    BlockComment = 3,
    BlockCommentStar = 4,
    StringLit = 5,
    StringEsc = 6,
    RawStringOpen1 = 7,
    RawStringOpen2 = 8,
    RawString = 9,
    RawStringClose = 10,
    CharLit = 11,
    CharEsc = 12,
    LineCommentEsc = 13,
    InIdentifier = 14,
    InPpNumber = 15,
}

impl LexState {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::NormalCode,
            1 => Self::LineComment,
            2 => Self::BlockCommentOpen,
            3 => Self::BlockComment,
            4 => Self::BlockCommentStar,
            5 => Self::StringLit,
            6 => Self::StringEsc,
            7 => Self::RawStringOpen1,
            8 => Self::RawStringOpen2,
            9 => Self::RawString,
            10 => Self::RawStringClose,
            11 => Self::CharLit,
            12 => Self::CharEsc,
            13 => Self::LineCommentEsc,
            14 => Self::InIdentifier,
            15 => Self::InPpNumber,
            _ => Self::NormalCode,
        }
    }

    #[inline]
    pub fn is_code_like(self) -> bool {
        matches!(
            self,
            Self::NormalCode | Self::InIdentifier | Self::InPpNumber
        )
    }
}

#[inline]
fn starts_identifier(b: u8) -> bool {
    b.is_ascii_alphabetic() || matches!(b, b'_' | b'$')
}

#[inline]
fn starts_number(b: u8, next: Option<u8>) -> bool {
    b.is_ascii_digit() || (b == b'.' && next.is_some_and(|c| c.is_ascii_digit()))
}

/// C++14 [lex.ppnumber] / C23 §6.4.8 allow `'` followed by a digit *or*
/// nondigit, even when the resulting pp-number is not a valid literal.
#[inline]
fn continues_number(b: u8, next: Option<u8>, next2: Option<u8>) -> bool {
    match b {
        // Preserve the existing `1...` integer/ellipsis boundary in both passes.
        b'.' => next != Some(b'.'),
        b'_' => true,
        b'\'' if next.is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_') => true,
        // Keep misplaced/trailing quotes (`1''0`, `1'.5`, `1'`) for a numeric
        // diagnostic, but not an actual character literal like `'{'` or `'\n'`.
        b'\'' => next == Some(b'\'') || (next != Some(b'\\') && next2 != Some(b'\'')),
        _ => b.is_ascii_alphanumeric(),
    }
}

/// A pp-number consumes an exponent sign even before we know the literal's
/// radix. But in `0x1'e+'5'`, `'e` is one separator/nondigit production:
/// the `+` is an operator and the next quote starts a character literal.
#[inline]
fn pp_number_sign(src: &[u8], i: usize) -> bool {
    matches!(src[i], b'+' | b'-')
        && i > 0
        && matches!(src[i - 1], b'e' | b'E' | b'p' | b'P')
        && (i < 2 || src[i - 2] != b'\'')
}

/// Finite transformation monoid element in `S^S` (`[u8; N_STATES]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DfaEndo {
    pub table: [u8; N_STATES],
}

impl Monoid for DfaEndo {
    #[inline]
    fn identity() -> Self {
        let mut table = [0u8; N_STATES];
        let mut i = 0;
        while i < N_STATES {
            table[i] = i as u8;
            i += 1;
        }
        Self { table }
    }

    #[inline]
    fn combine(&self, other: &Self) -> Self {
        let mut table = [0u8; N_STATES];
        let mut s = 0;
        while s < N_STATES {
            table[s] = other.table[self.table[s] as usize];
            s += 1;
        }
        Self { table }
    }
}

impl DfaEndo {
    #[inline]
    pub fn apply(&self, state: LexState) -> LexState {
        LexState::from_u8(self.table[state as usize])
    }

    /// Build the state transition endomorphism for byte `i` of `src` using an `O(1)` local window.
    pub fn from_window(src: &[u8], i: usize) -> Self {
        let b = src[i];
        let next = src.get(i + 1).copied();
        let next2 = src.get(i + 2).copied();
        let mut action = Self::from_bytes(b, next, next2);
        if pp_number_sign(src, i) {
            action.table[LexState::InPpNumber as usize] = LexState::InPpNumber as u8;
        }
        action
    }

    pub fn from_bytes(b: u8, next: Option<u8>, next2: Option<u8>) -> Self {
        let mut t = [0u8; N_STATES];

        // Code-like states share comment, directive and literal openers. In
        // particular the `8` in `u8'x'` continues an identifier, not a number,
        // and `R"(` after an encoding prefix still opens a raw string.
        let code = match b {
            b'#' => LexState::LineComment,
            b'/' if next == Some(b'/') => LexState::LineComment,
            b'/' if next == Some(b'*') => LexState::BlockCommentOpen,
            b'R' if next == Some(b'"') && next2 == Some(b'(') => LexState::RawStringOpen1,
            b'"' => LexState::StringLit,
            b'\'' => LexState::CharLit,
            _ if starts_number(b, next) => LexState::InPpNumber,
            _ if starts_identifier(b) => LexState::InIdentifier,
            _ => LexState::NormalCode,
        };
        t[LexState::NormalCode as usize] = code as u8;
        t[LexState::InIdentifier as usize] = if b.is_ascii_digit() {
            LexState::InIdentifier as u8
        } else {
            code as u8
        };
        t[LexState::InPpNumber as usize] = if continues_number(b, next, next2) {
            LexState::InPpNumber as u8
        } else {
            code as u8
        };

        // 1: LineComment (supports `\` + `\n` and `\` + `\r\n` C Phase-2 line splicing!)
        t[LexState::LineComment as usize] = if b == b'\\' {
            LexState::LineCommentEsc as u8
        } else if b == b'\n' {
            LexState::NormalCode as u8
        } else {
            LexState::LineComment as u8
        };

        // 13: LineCommentEsc (consumes spliced `\n` or `\r\n` without exiting LineComment)
        t[LexState::LineCommentEsc as usize] = if b == b'\\' || b == b'\r' {
            LexState::LineCommentEsc as u8
        } else {
            LexState::LineComment as u8
        };

        // 2: BlockCommentOpen (consumes opening `*` of `/*` so `/*/` doesn't prematurely close)
        t[LexState::BlockCommentOpen as usize] = LexState::BlockComment as u8;

        // 3: BlockComment
        t[LexState::BlockComment as usize] = if b == b'*' {
            LexState::BlockCommentStar as u8
        } else {
            LexState::BlockComment as u8
        };

        // 4: BlockCommentStar
        t[LexState::BlockCommentStar as usize] = if b == b'/' {
            LexState::NormalCode as u8
        } else if b == b'*' {
            LexState::BlockCommentStar as u8
        } else {
            LexState::BlockComment as u8
        };

        // 5: StringLit
        t[LexState::StringLit as usize] = if b == b'\\' {
            LexState::StringEsc as u8
        } else if b == b'"' {
            LexState::NormalCode as u8
        } else {
            LexState::StringLit as u8
        };

        // 6: StringEsc
        t[LexState::StringEsc as usize] = LexState::StringLit as u8;

        // 7..10: RawString R"( ... )"
        t[LexState::RawStringOpen1 as usize] = LexState::RawStringOpen2 as u8;
        t[LexState::RawStringOpen2 as usize] = LexState::RawString as u8;
        t[LexState::RawString as usize] = if b == b')' && next == Some(b'"') {
            LexState::RawStringClose as u8
        } else {
            LexState::RawString as u8
        };
        t[LexState::RawStringClose as usize] = LexState::NormalCode as u8;

        // 11..12: CharLit / CharEsc
        t[LexState::CharLit as usize] = if b == b'\\' {
            LexState::CharEsc as u8
        } else if b == b'\'' {
            LexState::NormalCode as u8
        } else {
            LexState::CharLit as u8
        };
        t[LexState::CharEsc as usize] = LexState::CharLit as u8;

        Self { table: t }
    }
}

/// Token classification in the C/CUDA subset.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TokKind {
    // Identifiers & Literals
    Ident,
    IntLit,
    FloatLit,
    StringLit,
    CharLit,

    // Keywords
    KwVoid,
    KwInt,
    KwLong,
    KwUnsigned,
    KwFloat,
    KwDouble,
    KwShort,
    KwSigned,
    KwBool,
    KwChar,
    KwStruct,
    KwUnion,
    KwEnum,
    KwTypedef,
    KwSizeof,
    KwReturn,
    KwIf,
    KwElse,
    KwWhile,
    KwFor,
    KwDo,
    KwSwitch,
    KwCase,
    KwDefault,
    KwBreak,
    KwContinue,
    KwTemplate,
    KwTypename,
    KwClass,
    KwExtern,
    KwStatic,
    KwConst,
    KwVolatile,

    // CUDA execution space & memory space qualifiers + inline asm
    KwGlobal,
    KwDevice,
    KwHost,
    KwShared,
    KwConstant,
    KwAsm,

    // Delimiters
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,

    // Operators & Punctuation
    CudaLll,
    CudaGgg,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Bang,
    Assign,
    Lt,
    Gt,
    Le,
    Ge,
    EqEq,
    Ne,
    Shl,
    Shr,
    AmpAmp,
    PipePipe,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    AmpEq,
    PipeEq,
    CaretEq,
    ShlEq,
    ShrEq,
    PlusPlus,
    MinusMinus,
    Dot,
    Ellipsis,
    Arrow,
    Comma,
    Semi,
    Colon,
    ColonColon,
    Question,
}

pub const TOK_FLAG_OPEN_DELIM: u16 = 1 << 0;
pub const TOK_FLAG_CLOSE_DELIM: u16 = 1 << 1;
pub const TOK_FLAG_KEYWORD: u16 = 1 << 2;
pub const TOK_FLAG_LITERAL: u16 = 1 << 3;
pub const TOK_FLAG_OPERATOR: u16 = 1 << 4;
pub const TOK_FLAG_CUDA_QUAL: u16 = 1 << 5;
pub const TOK_FLAG_RAW_STRING: u16 = 1 << 6;

/// Flat Structure-of-Arrays token table (`SoA`).
#[derive(Clone, Debug, Default)]
pub struct TokTable {
    pub kinds: Vec<TokKind>,
    pub offsets: Vec<u32>,
    pub lengths: Vec<u16>,
    pub flags: Vec<u16>,
}

impl TokTable {
    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    pub fn push(&mut self, kind: TokKind, offset: usize, len: usize, flags: u16) {
        self.kinds.push(kind);
        self.offsets.push(offset as u32);
        self.lengths.push(len.min(u16::MAX as usize) as u16);
        self.flags.push(flags);
    }

    pub fn slice<'a>(&self, src: &'a [u8], idx: usize) -> &'a [u8] {
        let start = self.offsets[idx] as usize;
        let end = start + self.lengths[idx] as usize;
        &src[start..end]
    }

    pub fn text<'a>(&self, src: &'a str, idx: usize) -> &'a str {
        let start = self.offsets[idx] as usize;
        let end = start + self.lengths[idx] as usize;
        &src[start..end]
    }
}

/// Resolve the entering `LexState` for every byte of `src` using the parallel DFA monoid scan.
pub fn scan_lexical_states<B: ComputeBackend>(src: &[u8], backend: &B) -> Vec<LexState> {
    let endos = backend.parallel_map(src.len(), |i| DfaEndo::from_window(src, i));
    let prefixes = backend.exclusive_scan(&endos);
    backend.parallel_map(prefixes.len(), |i| prefixes[i].apply(LexState::NormalCode))
}

/// Parallel DFA scan + SoA token extraction.
pub fn lex_source<B: ComputeBackend>(src: &str, backend: &B) -> TokTable {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut table = TokTable::default();
    if n == 0 {
        return table;
    }

    let states = scan_lexical_states(bytes, backend);

    let mut i = 0usize;
    while i < n {
        if !states[i].is_code_like() {
            i += 1;
            continue;
        }

        let b = bytes[i];
        let next = bytes.get(i + 1).copied();
        let next2 = bytes.get(i + 2).copied();

        // Whitespace and `\`+`\n` / `\`+`\r\n` line continuations in code
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'\\' && next == Some(b'\n') {
            i += 2;
            continue;
        }
        if b == b'\\' && next == Some(b'\r') && next2 == Some(b'\n') {
            i += 3;
            continue;
        }

        // Preprocessor directive `#...` or line/block comment: skip the body resolved by Pass 1.
        if b == b'#' || (b == b'/' && (next == Some(b'/') || next == Some(b'*'))) {
            i += 1;
            while i < n && !states[i].is_code_like() {
                i += 1;
            }
            continue;
        }

        // Raw string literal R"( ... )"
        if b == b'R' && next == Some(b'"') && next2 == Some(b'(') {
            let start = i;
            i += 1;
            while i < n && !states[i].is_code_like() {
                i += 1;
            }
            table.push(
                TokKind::StringLit,
                start,
                i - start,
                TOK_FLAG_LITERAL | TOK_FLAG_RAW_STRING,
            );
            continue;
        }

        // Standard string literal "..."
        if b == b'"' {
            let start = i;
            i += 1;
            while i < n && !states[i].is_code_like() {
                i += 1;
            }
            // C99 §5.1.1.2 translation phase 6: adjacent string literals (`"ab" "cd"`, possibly split
            // across lines or comments) concatenate into ONE literal. Widen the previous token to span
            // both; `decode_string_literal` decodes every quoted segment inside the span.
            if let Some(last) = table.kinds.len().checked_sub(1) {
                let prev_start = table.offsets[last] as usize;
                if table.kinds[last] == TokKind::StringLit
                    && table.flags[last] & TOK_FLAG_RAW_STRING == 0
                    && i - prev_start <= u16::MAX as usize
                {
                    table.lengths[last] = (i - prev_start) as u16;
                    continue;
                }
            }
            table.push(TokKind::StringLit, start, i - start, TOK_FLAG_LITERAL);
            continue;
        }

        // Character literal '...'
        if b == b'\'' {
            let start = i;
            i += 1;
            while i < n && !states[i].is_code_like() {
                i += 1;
            }
            table.push(TokKind::CharLit, start, i - start, TOK_FLAG_LITERAL);
            continue;
        }

        // C99 / C11 / C23 / C++ encoding-prefixed string & character literals:
        // `L"..."`, `u"..."`, `U"..."`, `u8"..."`, `L'...'`, `u'...'`, `U'...'`, `u8'...'`,
        // plus prefixed raw strings `LR"(...)"`, `uR"(...)"`, `UR"(...)"`, `u8R"(...)"`.
        let enc_prefix_len = if matches!(b, b'L' | b'u' | b'U')
            && matches!(next, Some(b'"') | Some(b'\''))
        {
            Some(1usize)
        } else if b == b'u'
            && next == Some(b'8')
            && matches!(next2, Some(b'"') | Some(b'\''))
        {
            Some(2usize)
        } else if matches!(b, b'L' | b'u' | b'U')
            && next == Some(b'R')
            && next2 == Some(b'"')
            && bytes.get(i + 3) == Some(&b'(')
        {
            Some(1usize)
        } else if b == b'u'
            && next == Some(b'8')
            && next2 == Some(b'R')
            && bytes.get(i + 3) == Some(&b'"')
            && bytes.get(i + 4) == Some(&b'(')
        {
            Some(2usize)
        } else {
            None
        };
        if let Some(plen) = enc_prefix_len {
            let start = i;
            let quote_b = bytes[i + plen];
            i += plen + 1;
            while i < n && !states[i].is_code_like() {
                i += 1;
            }
            if quote_b == b'\'' {
                table.push(TokKind::CharLit, start, i - start, TOK_FLAG_LITERAL);
            } else if quote_b == b'R' {
                table.push(
                    TokKind::StringLit,
                    start,
                    i - start,
                    TOK_FLAG_LITERAL | TOK_FLAG_RAW_STRING,
                );
            } else {
                if let Some(last) = table.kinds.len().checked_sub(1) {
                    let prev_start = table.offsets[last] as usize;
                    if table.kinds[last] == TokKind::StringLit
                        && table.flags[last] & TOK_FLAG_RAW_STRING == 0
                        && i - prev_start <= u16::MAX as usize
                    {
                        table.lengths[last] = (i - prev_start) as u16;
                        continue;
                    }
                }
                table.push(TokKind::StringLit, start, i - start, TOK_FLAG_LITERAL);
            }
            continue;
        }

        // Identifiers & keywords
        if starts_identifier(b) {
            let start = i;
            i += 1;
            while i < n
                && states[i].is_code_like()
                && (starts_identifier(bytes[i]) || bytes[i].is_ascii_digit())
            {
                i += 1;
            }
            let word = &src[start..i];
            let (kind, flags) = classify_ident_or_keyword(word);
            table.push(kind, start, i - start, flags);
            continue;
        }

        // Keep the spelling (even malformed separators) in a single token.
        // The literal parser checks each digit sequence against its radix.
        if starts_number(b, next) {
            let start = i;
            let hex = b == b'0' && matches!(next, Some(b'x' | b'X'));
            let binary = b == b'0' && matches!(next, Some(b'b' | b'B'));
            let mut is_float = b == b'.';
            let mut in_suffix = false;
            i += if hex || binary { 2 } else { 1 };
            while i < n {
                let c = bytes[i];
                if !continues_number(c, bytes.get(i + 1).copied(), bytes.get(i + 2).copied())
                    && !pp_number_sign(bytes, i)
                {
                    break;
                }
                // Only the numeric core determines the kind. An `e` or `f` in
                // a suffix (`1'000_u8_value`) must not turn an integer into a
                // float. Hex `e` and `f` are digits; only `p` starts its exponent.
                if !is_float && !in_suffix {
                    match c {
                        b'.' => is_float = true,
                        b'p' | b'P' if hex => is_float = true,
                        b'e' | b'E' if !hex && !binary => is_float = true,
                        _ if hex && c.is_ascii_hexdigit() => {}
                        _ => in_suffix = starts_identifier(c),
                    }
                }
                i += 1;
            }
            let kind = if is_float {
                TokKind::FloatLit
            } else {
                TokKind::IntLit
            };
            table.push(kind, start, i - start, TOK_FLAG_LITERAL);
            continue;
        }

        // 3-character operators (`<<=`, `>>=`, `...`, and CUDA `<<<` / `>>>`) before 2-char `<<` / `>>`
        if let (Some(n1), Some(n2)) = (next, next2) {
            if states[i + 1].is_code_like() && states[i + 2].is_code_like() {
                let three = match (b, n1, n2) {
                    (b'<', b'<', b'=') => Some((TokKind::ShlEq, TOK_FLAG_OPERATOR)),
                    (b'>', b'>', b'=') => Some((TokKind::ShrEq, TOK_FLAG_OPERATOR)),
                    (b'.', b'.', b'.') => Some((TokKind::Ellipsis, 0)),
                    (b'<', b'<', b'<') => Some((TokKind::CudaLll, TOK_FLAG_OPERATOR)),
                    (b'>', b'>', b'>') => Some((TokKind::CudaGgg, TOK_FLAG_OPERATOR)),
                    _ => None,
                };
                if let Some((kind, flags)) = three {
                    table.push(kind, i, 3, flags);
                    i += 3;
                    continue;
                }
            }
        }

        // Multi-character operators
        if let Some(n1) = next {
            if states[i + 1].is_code_like() {
                let two = match (b, n1) {
                    (b'=', b'=') => Some(TokKind::EqEq),
                    (b'!', b'=') => Some(TokKind::Ne),
                    (b'<', b'=') => Some(TokKind::Le),
                    (b'>', b'=') => Some(TokKind::Ge),
                    (b'<', b'<') => Some(TokKind::Shl),
                    (b'>', b'>') => Some(TokKind::Shr),
                    (b'&', b'&') => Some(TokKind::AmpAmp),
                    (b'|', b'|') => Some(TokKind::PipePipe),
                    (b'+', b'=') => Some(TokKind::PlusEq),
                    (b'-', b'=') => Some(TokKind::MinusEq),
                    (b'*', b'=') => Some(TokKind::StarEq),
                    (b'/', b'=') => Some(TokKind::SlashEq),
                    (b'%', b'=') => Some(TokKind::PercentEq),
                    (b'&', b'=') => Some(TokKind::AmpEq),
                    (b'|', b'=') => Some(TokKind::PipeEq),
                    (b'^', b'=') => Some(TokKind::CaretEq),
                    (b'+', b'+') => Some(TokKind::PlusPlus),
                    (b'-', b'-') => Some(TokKind::MinusMinus),
                    (b'-', b'>') => Some(TokKind::Arrow),
                    (b':', b':') => Some(TokKind::ColonColon),
                    _ => None,
                };
                if let Some(kind) = two {
                    table.push(kind, i, 2, TOK_FLAG_OPERATOR);
                    i += 2;
                    continue;
                }
            }
        }

        // Single-character delimiters & operators
        let single = match b {
            b'(' => Some((TokKind::LParen, TOK_FLAG_OPEN_DELIM)),
            b')' => Some((TokKind::RParen, TOK_FLAG_CLOSE_DELIM)),
            b'{' => Some((TokKind::LBrace, TOK_FLAG_OPEN_DELIM)),
            b'}' => Some((TokKind::RBrace, TOK_FLAG_CLOSE_DELIM)),
            b'[' => Some((TokKind::LBracket, TOK_FLAG_OPEN_DELIM)),
            b']' => Some((TokKind::RBracket, TOK_FLAG_CLOSE_DELIM)),
            b'+' => Some((TokKind::Plus, TOK_FLAG_OPERATOR)),
            b'-' => Some((TokKind::Minus, TOK_FLAG_OPERATOR)),
            b'*' => Some((TokKind::Star, TOK_FLAG_OPERATOR)),
            b'/' => Some((TokKind::Slash, TOK_FLAG_OPERATOR)),
            b'%' => Some((TokKind::Percent, TOK_FLAG_OPERATOR)),
            b'&' => Some((TokKind::Amp, TOK_FLAG_OPERATOR)),
            b'|' => Some((TokKind::Pipe, TOK_FLAG_OPERATOR)),
            b'^' => Some((TokKind::Caret, TOK_FLAG_OPERATOR)),
            b'~' => Some((TokKind::Tilde, TOK_FLAG_OPERATOR)),
            b'!' => Some((TokKind::Bang, TOK_FLAG_OPERATOR)),
            b'=' => Some((TokKind::Assign, TOK_FLAG_OPERATOR)),
            b'<' => Some((TokKind::Lt, TOK_FLAG_OPERATOR)),
            b'>' => Some((TokKind::Gt, TOK_FLAG_OPERATOR)),
            b'.' => Some((TokKind::Dot, TOK_FLAG_OPERATOR)),
            b',' => Some((TokKind::Comma, 0)),
            b';' => Some((TokKind::Semi, 0)),
            b':' => Some((TokKind::Colon, 0)),
            b'?' => Some((TokKind::Question, TOK_FLAG_OPERATOR)),
            _ => None,
        };
        if let Some((kind, flags)) = single {
            table.push(kind, i, 1, flags);
        }
        i += 1;
    }

    table
}

fn classify_ident_or_keyword(word: &str) -> (TokKind, u16) {
    match word {
        "void" => (TokKind::KwVoid, TOK_FLAG_KEYWORD),
        "int" => (TokKind::KwInt, TOK_FLAG_KEYWORD),
        "long" => (TokKind::KwLong, TOK_FLAG_KEYWORD),
        "unsigned" => (TokKind::KwUnsigned, TOK_FLAG_KEYWORD),
        "short" => (TokKind::KwShort, TOK_FLAG_KEYWORD),
        "signed" | "__signed" | "__signed__" => (TokKind::KwSigned, TOK_FLAG_KEYWORD),
        "_Bool" | "bool" => (TokKind::KwBool, TOK_FLAG_KEYWORD),
        "float" => (TokKind::KwFloat, TOK_FLAG_KEYWORD),
        "double" => (TokKind::KwDouble, TOK_FLAG_KEYWORD),
        "char" => (TokKind::KwChar, TOK_FLAG_KEYWORD),
        "struct" => (TokKind::KwStruct, TOK_FLAG_KEYWORD),
        "union" => (TokKind::KwUnion, TOK_FLAG_KEYWORD),
        "enum" => (TokKind::KwEnum, TOK_FLAG_KEYWORD),
        "typedef" => (TokKind::KwTypedef, TOK_FLAG_KEYWORD),
        "sizeof" => (TokKind::KwSizeof, TOK_FLAG_KEYWORD),
        "return" => (TokKind::KwReturn, TOK_FLAG_KEYWORD),
        "if" => (TokKind::KwIf, TOK_FLAG_KEYWORD),
        "else" => (TokKind::KwElse, TOK_FLAG_KEYWORD),
        "while" => (TokKind::KwWhile, TOK_FLAG_KEYWORD),
        "for" => (TokKind::KwFor, TOK_FLAG_KEYWORD),
        "do" => (TokKind::KwDo, TOK_FLAG_KEYWORD),
        "switch" => (TokKind::KwSwitch, TOK_FLAG_KEYWORD),
        "case" => (TokKind::KwCase, TOK_FLAG_KEYWORD),
        "default" => (TokKind::KwDefault, TOK_FLAG_KEYWORD),
        "break" => (TokKind::KwBreak, TOK_FLAG_KEYWORD),
        "continue" => (TokKind::KwContinue, TOK_FLAG_KEYWORD),
        "template" => (TokKind::KwTemplate, TOK_FLAG_KEYWORD),
        "typename" => (TokKind::KwTypename, TOK_FLAG_KEYWORD),
        "class" => (TokKind::KwClass, TOK_FLAG_KEYWORD),
        "extern" => (TokKind::KwExtern, TOK_FLAG_KEYWORD),
        "static" => (TokKind::KwStatic, TOK_FLAG_KEYWORD),
        "const" | "__const" | "__const__" => (TokKind::KwConst, TOK_FLAG_KEYWORD),
        "volatile" | "__volatile" | "__volatile__" | "inline" | "__inline" | "__inline__"
        | "restrict" | "__restrict" | "__restrict__" => (TokKind::KwVolatile, TOK_FLAG_KEYWORD),
        "__global__" => (TokKind::KwGlobal, TOK_FLAG_KEYWORD | TOK_FLAG_CUDA_QUAL),
        "__device__" => (TokKind::KwDevice, TOK_FLAG_KEYWORD | TOK_FLAG_CUDA_QUAL),
        "__host__" => (TokKind::KwHost, TOK_FLAG_KEYWORD | TOK_FLAG_CUDA_QUAL),
        "__shared__" => (TokKind::KwShared, TOK_FLAG_KEYWORD | TOK_FLAG_CUDA_QUAL),
        "__constant__" => (TokKind::KwConstant, TOK_FLAG_KEYWORD | TOK_FLAG_CUDA_QUAL),
        "asm" | "__asm" | "__asm__" => (TokKind::KwAsm, TOK_FLAG_KEYWORD),
        _ => (TokKind::Ident, 0),
    }
}

/// In C / CUDA C-subset mode (`hir.rs`), `template`, `typename`, and `class` are only keywords
/// inside a top-level `template < ... >` header; everywhere else (e.g. `char *template;`) they
/// are ordinary C identifiers.
pub(crate) fn demote_non_template_cxx_keywords(
    tokens: &mut TokTable,
    dyck: &crate::dyck::DyckTree,
) {
    let n = tokens.len();
    let mut in_tmpl_params = false;
    let mut angle_depth = 0i32;
    let mut i = 0usize;
    while i < n {
        let tk = tokens.kinds[i];
        if !in_tmpl_params {
            if dyck.depth[i] == 0
                && tk == TokKind::KwTemplate
                && i + 1 < n
                && tokens.kinds[i + 1] == TokKind::Lt
            {
                in_tmpl_params = true;
                angle_depth = 0;
                i += 1;
                continue;
            }
            if matches!(tk, TokKind::KwTemplate | TokKind::KwTypename | TokKind::KwClass) {
                tokens.kinds[i] = TokKind::Ident;
                tokens.flags[i] &= !TOK_FLAG_KEYWORD;
            }
        } else if dyck.depth[i] == 0 {
            if tk == TokKind::Lt {
                angle_depth += 1;
            } else if tk == TokKind::Gt {
                angle_depth -= 1;
                if angle_depth <= 0 {
                    in_tmpl_params = false;
                }
            }
        }
        i += 1;
    }
}

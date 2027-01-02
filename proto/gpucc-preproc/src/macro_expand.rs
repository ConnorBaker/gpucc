//! Translation Phases 2–4 Lexer, Blue-Paint (C11 §6.10.3.4) Macro Expander, & String/Paste Engine.
//!
//! Capabilities:
//! - **Phase 2+3 Streaming Scanner (`Phase2Cursor`)**:
//!   - Transparent `\<LF>` and `\<CRLF>` line splicing with exact 1-based physical line tracking.
//!   - `//` and `/* ... */` comment stripping replaced by a single space (never fusing adjacent
//!     tokens such as `int/*c*/x` -> `int x`).
//!   - String (`"..."`), character (`'...'`), and C++11/20 raw string (`R"delim(...)delim"`)
//!     preservation (reverting Phase 2 splicing inside raw strings per `[lex.phases]`).
//! - **Full C11 / C++20 / GNU / CUDA Macro Expander**:
//!   - Object-like & function-like `#define` (`FOO(a)` requires adjacent `(`, whereas invocation
//!     `FOO \n (1)` allows arbitrary whitespace and newlines before `(`).
//!   - Variadic macros (`...` -> `__VA_ARGS__`), GNU named variadics (`args...`), C++20
//!     `__VA_OPT__(tokens)`, and GNU comma elision (`, ## __VA_ARGS__`).
//!   - `#param` & `#__VA_OPT__(...)` stringification (escaping `\` and `"` inside string/char
//!     literals and collapsing internal whitespace runs to single spaces per C11 §6.10.3.2).
//!   - `lhs ## rhs` placemarker token pasting (C11 §6.10.3.3).
//!   - C11 §6.10.3.4 "blue paint" recursion prevention with GCC `libcpp` / Clang `TokenLexer`
//!     active-expansion-stack semantics: a macro is disabled only while its own replacement
//!     list is being rescanned, and only identifiers met while their macro is disabled are
//!     painted (so `DEFER` / `EVAL` deferred-recursion idioms work as under `gcc -E`).
//!   - `__FILE__`, `__LINE__`, `__COUNTER__`, `__has_c_attribute`, `__has_cpp_attribute`,
//!     `__has_attribute`, and `_Pragma(...)` with a macro-expanded operand.
//!   - Digraphs `%:` / `%:%:` keep their spelling but act as `#` / `##`.
//!   - Hard `MAX_EXPANSION_TOKENS = 4_194_304` cap against billion-laughs macro bombs.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::cond_dyck::{CondDirective, CondDirectiveKind, CondError};
use crate::expr_eval::{
    ExprError, IfEvalEnv, eval_if_tokens, has_c_attribute_in_cxx, has_c_attribute_value,
    has_cpp_attribute_value, has_gnu_attribute_value, is_known_builtin, parse_int_literal,
};
use crate::predefs::{LangMode, PreprocTarget, UtcCivilTimestamp, resolve_source_date_epoch};

/// Hard expansion token budget protecting against exponential billion-laughs macro bombs.
pub const MAX_EXPANSION_TOKENS: usize = 4_194_304;

/// Preprocessing token kind (C11 §6.4 `preprocessing-token`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PpTokenKind {
    Ident(String),
    PpNumber(String),
    StringLit(String),
    CharLit(String),
    Punct(String),
    Other(String),
}

/// Compact 32-bit identifier indexing into [`crate::include_cache::SourceFileTable`] for
/// per-token file provenance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct FileId(pub u32);

impl FileId {
    /// Default / synthetic origin before per-TU file-table stamping (e.g. standalone
    /// [`lex_tokens_from_str`] snippets or synthesized tokens).
    pub const SYNTHETIC: Self = Self(0);

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Source provenance tuple `(file_id, line, col, is_system_header)` of an expanded [`PpToken`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TokenLocation {
    pub file_id: FileId,
    pub line: u32,
    pub col: u32,
    pub is_system_header: bool,
}

/// Persistent `O(1)`-insert functional set of macro names ("blue paint", C11 §6.10.3.4).
///
/// On a [`PpToken`] it records the names this token must never be replaced as. The expander
/// only ever paints an identifier token with its own name (when the token is met while that
/// macro's replacement list is being rescanned).
#[derive(Debug, Clone, Default)]
pub struct HideSet(Option<Arc<HideNode>>);

#[derive(Debug)]
struct HideNode {
    name: Arc<str>,
    next: Option<Arc<HideNode>>,
}

impl PartialEq for HideSet {
    fn eq(&self, other: &Self) -> bool {
        // Set equality: every element of `self` is in `other` and vice versa.
        let mut cur = self.0.as_deref();
        while let Some(node) = cur {
            if !other.contains(&node.name) {
                return false;
            }
            cur = node.next.as_deref();
        }
        let mut cur_o = other.0.as_deref();
        while let Some(node) = cur_o {
            if !self.contains(&node.name) {
                return false;
            }
            cur_o = node.next.as_deref();
        }
        true
    }
}

impl Eq for HideSet {}

impl HideSet {
    #[inline]
    pub const fn empty() -> Self {
        Self(None)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    #[inline]
    pub fn len(&self) -> usize {
        let mut n = 0usize;
        let mut cur = self.0.as_deref();
        while let Some(node) = cur {
            n += 1;
            cur = node.next.as_deref();
        }
        n
    }

    #[inline]
    pub fn contains(&self, target: &str) -> bool {
        let mut cur = self.0.as_deref();
        while let Some(node) = cur {
            if node.name.as_ref() == target {
                return true;
            }
            cur = node.next.as_deref();
        }
        false
    }

    #[inline]
    pub fn with_inserted(&self, name: &Arc<str>) -> Self {
        if self.contains(name) {
            return self.clone();
        }
        Self(Some(Arc::new(HideNode {
            name: Arc::clone(name),
            next: self.0.clone(),
        })))
    }

    #[inline]
    pub fn union_with(&self, other: &Self) -> Self {
        if self.0.is_none() {
            return other.clone();
        }
        if other.0.is_none() {
            return self.clone();
        }
        let mut acc = other.clone();
        let mut cur = self.0.as_deref();
        while let Some(node) = cur {
            acc = acc.with_inserted(&node.name);
            cur = node.next.as_deref();
        }
        acc
    }

    pub fn intersect(&self, other: &Self) -> Self {
        if self.0.is_none() || other.0.is_none() {
            return Self::empty();
        }
        let mut acc = Self::empty();
        let mut cur = self.0.as_deref();
        while let Some(node) = cur {
            if other.contains(&node.name) {
                acc = acc.with_inserted(&node.name);
            }
            cur = node.next.as_deref();
        }
        acc
    }
}

/// Preprocessing token annotated with spacing, `(FileId, line, col, is_system_header)` provenance,
/// and C11 §6.10.3.4 blue-paint hide-set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PpToken {
    pub kind: PpTokenKind,
    /// True if preceded by horizontal whitespace, a stripped comment, or a newline.
    pub leading_space: bool,
    /// True if preceded by at least one newline before this token.
    pub starts_line: bool,
    /// Per-TU [`FileId`] indexing into [`crate::include_cache::SourceFileTable`].
    pub file_id: FileId,
    /// 1-based effective line number where this token originated (adjusted for `#line`).
    pub line: u32,
    /// 1-based physical byte column number on the originating source line.
    pub col: u32,
    /// True if emitted from a system header (`-isystem`, compiler builtin resource header,
    /// default system include directory, `-idirafter`, or relative include within a system header).
    pub is_system_header: bool,
    /// Blue paint: macro names this token is permanently exempt from being replaced as.
    pub hide_set: HideSet,
    /// True for the tokens of a `#pragma` line in preprocessed output (`#`, `pragma`, and the
    /// pragma's own tokens), whether written as a directive or produced by `_Pragma(...)`.
    /// Such tokens are never macro-replaced, the `#` starts a line, and whatever follows the
    /// last of them starts a new line.
    pub pragma_line: bool,
}

impl PpToken {
    pub fn new(kind: PpTokenKind, leading_space: bool, starts_line: bool, line: u32) -> Self {
        Self {
            kind,
            leading_space,
            starts_line,
            file_id: FileId::SYNTHETIC,
            line,
            col: 1,
            is_system_header: false,
            hide_set: HideSet::empty(),
            pragma_line: false,
        }
    }

    pub fn new_at(
        kind: PpTokenKind,
        leading_space: bool,
        starts_line: bool,
        line: u32,
        col: u32,
    ) -> Self {
        Self {
            kind,
            leading_space,
            starts_line,
            file_id: FileId::SYNTHETIC,
            line,
            col,
            is_system_header: false,
            hide_set: HideSet::empty(),
            pragma_line: false,
        }
    }

    pub fn with_provenance(
        kind: PpTokenKind,
        leading_space: bool,
        starts_line: bool,
        file_id: FileId,
        line: u32,
        col: u32,
        is_system_header: bool,
    ) -> Self {
        Self {
            kind,
            leading_space,
            starts_line,
            file_id,
            line,
            col,
            is_system_header,
            hide_set: HideSet::empty(),
            pragma_line: false,
        }
    }

    /// True if horizontal whitespace, a stripped comment, or a newline preceded this token.
    #[inline]
    pub const fn leading_whitespace(&self) -> bool {
        self.leading_space || self.starts_line
    }

    /// Structured `(FileId, line, col, is_system_header)` provenance of this token.
    #[inline]
    pub const fn location(&self) -> TokenLocation {
        TokenLocation {
            file_id: self.file_id,
            line: self.line,
            col: self.col,
            is_system_header: self.is_system_header,
        }
    }

    #[inline]
    pub fn is_painted(&self, macro_name: &str) -> bool {
        self.hide_set.contains(macro_name)
    }

    #[inline]
    pub fn union_hide_set(&mut self, extra: &HideSet) {
        self.hide_set = self.hide_set.union_with(extra);
    }

    #[inline]
    pub fn spelling(&self) -> &str {
        match &self.kind {
            PpTokenKind::Ident(s)
            | PpTokenKind::PpNumber(s)
            | PpTokenKind::StringLit(s)
            | PpTokenKind::CharLit(s)
            | PpTokenKind::Punct(s)
            | PpTokenKind::Other(s) => s.as_str(),
        }
    }

    /// True if this token is the punctuator `p`. The digraphs `%:` and `%:%:` keep their own
    /// spelling (C11 §6.4.6p3: they differ from `#` / `##` only when stringified) but answer
    /// to `"#"` and `"##"` here, so directive, stringify, and paste recognition treat them alike.
    #[inline]
    pub fn is_punct(&self, p: &str) -> bool {
        match &self.kind {
            PpTokenKind::Punct(s) => {
                s == p || (p == "#" && s == "%:") || (p == "##" && s == "%:%:")
            }
            _ => false,
        }
    }

    #[inline]
    pub fn as_ident(&self) -> Option<&str> {
        match &self.kind {
            PpTokenKind::Ident(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Kind of non-fatal diagnostic emitted during preprocessing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarningKind {
    WarningDirective,
    MacroRedefined,
    InvalidTokenPaste,
    ExtraTokensAfterDirective,
}

/// Collected non-fatal preprocessor warning (`#warning`, macro redefinition, etc.).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreprocWarning {
    pub file: String,
    pub line: u32,
    pub kind: WarningKind,
    pub message: String,
}

impl fmt::Display for PreprocWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: warning: {}", self.file, self.line, self.message)
    }
}

/// Preprocessor fatal error with source file and line provenance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreprocError {
    IoError {
        path: PathBuf,
        message: String,
    },
    UnterminatedComment {
        file: String,
        line: u32,
    },
    UnterminatedLiteral {
        file: String,
        line: u32,
    },
    UnterminatedRawString {
        file: String,
        line: u32,
    },
    ConditionalNesting {
        file: String,
        error: CondError,
    },
    InvalidDirective {
        file: String,
        line: u32,
        message: String,
    },
    InvalidMacroDef {
        file: String,
        line: u32,
        message: String,
    },
    MacroInvocationError {
        file: String,
        line: u32,
        macro_name: String,
        message: String,
    },
    InvalidExpr {
        file: String,
        line: u32,
        error: ExprError,
    },
    ErrorDirective {
        file: String,
        line: u32,
        message: String,
    },
    IncludeNotFound {
        file: String,
        line: u32,
        header: String,
        angled: bool,
        is_next: bool,
    },
    IncludeDepthExceeded {
        file: String,
        line: u32,
        max: usize,
        header: String,
    },
    ExpansionLimitExceeded {
        file: String,
        line: u32,
        max: usize,
    },
}

impl fmt::Display for PreprocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IoError { path, message } => {
                write!(f, "I/O error reading `{}`: {message}", path.display())
            }
            Self::UnterminatedComment { file, line } => {
                write!(f, "{file}:{line}: unterminated `/*` block comment")
            }
            Self::UnterminatedLiteral { file, line } => {
                write!(f, "{file}:{line}: unterminated string or character literal")
            }
            Self::UnterminatedRawString { file, line } => {
                write!(
                    f,
                    "{file}:{line}: malformed or unterminated raw string literal"
                )
            }
            Self::ConditionalNesting { file, error } => {
                write!(f, "{file}:{error}")
            }
            Self::InvalidDirective {
                file,
                line,
                message,
            } => {
                write!(f, "{file}:{line}: invalid preprocessing directive: {message}")
            }
            Self::InvalidMacroDef {
                file,
                line,
                message,
            } => {
                write!(f, "{file}:{line}: invalid `#define`: {message}")
            }
            Self::MacroInvocationError {
                file,
                line,
                macro_name,
                message,
            } => {
                write!(
                    f,
                    "{file}:{line}: in invocation of macro `{macro_name}`: {message}"
                )
            }
            Self::InvalidExpr { file, line, error } => {
                write!(f, "{file}:{line}: {error}")
            }
            Self::ErrorDirective {
                file,
                line,
                message,
            } => {
                write!(f, "{file}:{line}: #error {message}")
            }
            Self::IncludeNotFound {
                file,
                line,
                header,
                angled,
                is_next,
            } => {
                let dir_kw = if *is_next { "#include_next" } else { "#include" };
                let (l, r) = if *angled { ('<', '>') } else { ('"', '"') };
                write!(
                    f,
                    "{file}:{line}: {dir_kw} {l}{header}{r}: file not found"
                )
            }
            Self::IncludeDepthExceeded {
                file,
                line,
                max,
                header,
            } => {
                write!(
                    f,
                    "{file}:{line}: `#include` nesting depth exceeded maximum of {max} while including `{header}`"
                )
            }
            Self::ExpansionLimitExceeded { file, line, max } => {
                write!(
                    f,
                    "{file}:{line}: macro expansion exceeded safety budget of {max} tokens"
                )
            }
        }
    }
}

impl std::error::Error for PreprocError {}

/// Parsed `#include` / `#include_next` header operand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IncludeHeaderSpec {
    /// `#include "path"`
    Quoted(String),
    /// `#include <path>`
    Angled(String),
    /// `#include MACRO_EXPR` (C11 §6.10.2p4 computed include)
    Computed(Vec<PpToken>),
}

/// Pre-parsed Phase 3 preprocessing directive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DirectiveKind {
    If(Vec<PpToken>),
    Ifdef(String),
    Ifndef(String),
    Elif(Vec<PpToken>),
    Elifdef(String),
    Elifndef(String),
    Else,
    Endif,
    Define(MacroDef),
    Undef(String),
    Include {
        spec: IncludeHeaderSpec,
        is_next: bool,
    },
    Error(String),
    Warning(String),
    Line(Vec<PpToken>),
    /// Pre-expanded GNU linemarker (`# 123 "file" 1 3`), not a macro directive.
    LineMarker(Vec<PpToken>),
    PragmaOnce,
    PragmaOther(Vec<PpToken>),
    Null,
    /// Unrecognized directive `#foo` — ignored inside false `#if 0` blocks, error if active!
    Unknown {
        name: String,
    },
}

impl DirectiveKind {
    pub fn as_cond_kind(&self) -> Option<CondDirectiveKind> {
        match self {
            Self::If(_) => Some(CondDirectiveKind::If),
            Self::Ifdef(_) => Some(CondDirectiveKind::Ifdef),
            Self::Ifndef(_) => Some(CondDirectiveKind::Ifndef),
            Self::Elif(_) => Some(CondDirectiveKind::Elif),
            Self::Elifdef(_) => Some(CondDirectiveKind::Elifdef),
            Self::Elifndef(_) => Some(CondDirectiveKind::Elifndef),
            Self::Else => Some(CondDirectiveKind::Else),
            Self::Endif => Some(CondDirectiveKind::Endif),
            _ => None,
        }
    }
}

/// One pre-sliced logical element of a header or source file (cacheable across TUs!).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogicalItem {
    Directive {
        line: u32,
        /// 1-based physical line where this directive ends (after any `\<LF>` / `\<CRLF>` splices
        /// or multi-line `/* ... */` comments on the directive).
        end_line: u32,
        kind: DirectiveKind,
        /// Deferred `#define` parse error if malformed (only fatal when executed in active branch!).
        deferred_err: Option<String>,
    },
    CodeTokens(Vec<PpToken>),
}

/// Object-like or function-like macro signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MacroKind {
    ObjectLike,
    FunctionLike {
        params: Vec<String>,
        /// `None` if non-variadic; `Some("__VA_ARGS__")` for `...`; `Some(name)` for GNU `name...`.
        variadic_param: Option<String>,
    },
}

/// Complete `#define` macro definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacroDef {
    pub name: String,
    pub name_arc: Arc<str>,
    pub kind: MacroKind,
    pub body: Vec<PpToken>,
    pub def_file: Arc<str>,
    pub def_line: u32,
}

impl MacroDef {
    /// C11 §6.10.3p2 benign redefinition equality check (parameter names, kind, spelling, and
    /// internal token spacing match).
    pub fn is_benign_redefinition_of(&self, other: &Self) -> bool {
        if self.name != other.name || self.kind != other.kind || self.body.len() != other.body.len()
        {
            return false;
        }
        for (i, (a, b)) in self.body.iter().zip(other.body.iter()).enumerate() {
            if a.kind != b.kind {
                return false;
            }
            if i > 0 && a.leading_space != b.leading_space {
                return false;
            }
        }
        true
    }
}

/// Fast `FxHashMap`-backed macro symbol table keyed by identifier spelling.
pub type MacroTable = FxHashMap<String, MacroDef>;

// ============================================================================
// Phase 2 + Phase 3 Streaming Cursor & Tokenizer
// ============================================================================

/// Only ordinary quoted literals spanning a phase-two splice need extra
/// byte provenance. Keep the uncommon positions out of the hot PpToken.
pub(crate) type LiteralSplices = FxHashMap<(u32, u32), Vec<u32>>;

struct Phase2Cursor<'a> {
    bytes: &'a [u8],
    literal_splices: LiteralSplices,
    pos: usize,
    line: u32,
    col: u32,
}

impl<'a> Phase2Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        // Strip optional UTF-8 BOM at byte 0.
        let pos = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
            3
        } else {
            0
        };
        Self {
            bytes,
            literal_splices: LiteralSplices::default(),
            pos,
            line: 1,
            col: 1,
        }
    }

    /// Resolve any `\<LF>` or `\<CRLF>` splices starting at `(pos, line, col)`.
    #[inline]
    fn resolve_splices(&self, mut pos: usize, mut line: u32, mut col: u32) -> (usize, u32, u32) {
        let b = self.bytes;
        while pos < b.len() && b[pos] == b'\\' {
            if pos + 1 < b.len() && b[pos + 1] == b'\n' {
                pos += 2;
                line += 1;
                col = 1;
            } else if pos + 2 < b.len() && b[pos + 1] == b'\r' && b[pos + 2] == b'\n' {
                pos += 3;
                line += 1;
                col = 1;
            } else {
                break;
            }
        }
        (pos, line, col)
    }

    #[inline]
    fn skip_splices_in_place(&mut self) {
        let (p, l, c) = self.resolve_splices(self.pos, self.line, self.col);
        self.pos = p;
        self.line = l;
        self.col = c;
    }

    /// Commit a contiguous run with no CR, LF or splice. Columns count physical bytes.
    #[inline]
    fn advance_run(&mut self, len: usize) {
        self.pos += len;
        self.col += len as u32;
    }

    #[inline]
    fn take_ascii(&mut self, len: usize) -> String {
        let run = &self.bytes[self.pos..self.pos + len];
        self.advance_run(len);
        std::str::from_utf8(run).unwrap().to_owned()
    }

    /// Called after `peek` found horizontal whitespace.
    #[inline]
    fn skip_horizontal_ws(&mut self) {
        let len = self.bytes[self.pos..]
            .iter()
            .take_while(|&&b| matches!(b, b' ' | b'\t'))
            .count();
        if len != 0 {
            self.advance_run(len);
        } else {
            // CR, VT, FF, or a pending splice before the byte returned by `peek`.
            let _ = self.advance();
        }
    }

    #[inline]
    fn peek(&self) -> Option<(u8, u32, u32)> {
        let (p, l, c) = self.resolve_splices(self.pos, self.line, self.col);
        self.bytes.get(p).map(|&ch| (ch, l, c))
    }

    /// Peek `n` spliced bytes ahead (`n = 0` equals `peek()`).
    fn peek_nth(&self, n: usize) -> Option<u8> {
        let (mut p, mut l, mut c) = self.resolve_splices(self.pos, self.line, self.col);
        for _ in 0..n {
            if p >= self.bytes.len() {
                return None;
            }
            if self.bytes[p] == b'\n' {
                l += 1;
                c = 1;
            } else if self.bytes[p] != b'\r' {
                c += 1;
            }
            p += 1;
            (p, l, c) = self.resolve_splices(p, l, c);
        }
        self.bytes.get(p).copied()
    }

    #[inline]
    fn advance(&mut self) -> Option<(u8, u32, u32)> {
        self.skip_splices_in_place();
        if self.pos >= self.bytes.len() {
            return None;
        }
        let ch = self.bytes[self.pos];
        let ch_line = self.line;
        let ch_col = self.col;
        self.pos += 1;
        if ch == b'\n' {
            self.line += 1;
            self.col = 1;
        } else if ch != b'\r' {
            self.col += 1;
        }
        Some((ch, ch_line, ch_col))
    }
}

#[inline]
fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'$'
}

#[inline]
fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

#[inline]
fn is_horizontal_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\x0b' | b'\x0c' | b'\r')
}

/// Detect C++11/20 raw string literal prefix (`R"`, `LR"`, `uR"`, `UR"`, `u8R"`) or normal
/// encoded literal prefix (`L"`, `u"`, `U"`, `u8"`, `L'`, `u'`, `U'`, `u8'`).
enum LiteralPrefix {
    RawString(&'static str),
    NormalString(&'static str),
    NormalChar(&'static str),
}

fn check_literal_prefix(cur: &Phase2Cursor<'_>, first: u8) -> Option<LiteralPrefix> {
    match first {
        b'R' if cur.peek_nth(1)? == b'"' => Some(LiteralPrefix::RawString("R")),
        b'L' => match cur.peek_nth(1)? {
            b'"' => Some(LiteralPrefix::NormalString("L")),
            b'\'' => Some(LiteralPrefix::NormalChar("L")),
            b'R' if cur.peek_nth(2) == Some(b'"') => Some(LiteralPrefix::RawString("LR")),
            _ => None,
        },
        b'U' => match cur.peek_nth(1)? {
            b'"' => Some(LiteralPrefix::NormalString("U")),
            b'\'' => Some(LiteralPrefix::NormalChar("U")),
            b'R' if cur.peek_nth(2) == Some(b'"') => Some(LiteralPrefix::RawString("UR")),
            _ => None,
        },
        b'u' => match cur.peek_nth(1)? {
            b'"' => Some(LiteralPrefix::NormalString("u")),
            b'\'' => Some(LiteralPrefix::NormalChar("u")),
            b'R' if cur.peek_nth(2) == Some(b'"') => Some(LiteralPrefix::RawString("uR")),
            b'8' => match cur.peek_nth(2) {
                Some(b'"') => Some(LiteralPrefix::NormalString("u8")),
                Some(b'\'') => Some(LiteralPrefix::NormalChar("u8")),
                Some(b'R') if cur.peek_nth(3) == Some(b'"') => {
                    Some(LiteralPrefix::RawString("u8R"))
                }
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

/// Scan C++11/20 raw string literal `PREFIX"delim(...)delim"` after consuming `PREFIX` and opening `"`.
///
/// Inside raw strings, Phase 2 line splicing does NOT occur (raw bytes from `cur.bytes` are kept verbatim).
fn scan_raw_string_after_open_quote(
    cur: &mut Phase2Cursor<'_>,
    prefix: &str,
    file: &str,
    tok_line: u32,
) -> Result<PpTokenKind, PreprocError> {
    let raw = cur.bytes;
    let start_pos = cur.pos;
    let mut p = start_pos;

    // 1. Scan delimiter up to `(`.
    while p < raw.len() && raw[p] != b'(' {
        let c = raw[p];
        if (p - start_pos) >= 16
            || matches!(
                c,
                b' ' | b')' | b'\\' | b'\t' | b'\x0b' | b'\x0c' | b'\r' | b'\n'
            )
        {
            return Err(PreprocError::UnterminatedRawString {
                file: file.to_string(),
                line: tok_line,
            });
        }
        p += 1;
    }
    if p >= raw.len() {
        return Err(PreprocError::UnterminatedRawString {
            file: file.to_string(),
            line: tok_line,
        });
    }
    let delim = &raw[start_pos..p];
    p += 1; // skip `(`

    // 2. Scan body until `)delim"`.
    loop {
        if p >= raw.len() {
            return Err(PreprocError::UnterminatedRawString {
                file: file.to_string(),
                line: tok_line,
            });
        }
        let c = raw[p];
        if c == b')' {
            let after_rparen = p + 1;
            let end_quote = after_rparen + delim.len();
            if end_quote < raw.len()
                && &raw[after_rparen..end_quote] == delim
                && raw[end_quote] == b'"'
            {
                let mut line = cur.line;
                let mut col = cur.col;
                for &byte in &raw[start_pos..=end_quote] {
                    if byte == b'\n' {
                        line += 1;
                        col = 1;
                    } else if byte != b'\r' {
                        col += 1;
                    }
                }
                cur.line = line;
                cur.col = col;
                let full_inner = String::from_utf8_lossy(&raw[start_pos..=end_quote]);
                cur.pos = end_quote + 1;
                return Ok(PpTokenKind::StringLit(format!("{prefix}\"{full_inner}")));
            }
        }
        p += 1;
    }
}

/// Check if a `'` at `cur`'s current position has a matching closing `'` on the same logical line.
fn has_closing_single_quote_on_line(cur: &Phase2Cursor<'_>) -> bool {
    let mut sim = Phase2Cursor {
        bytes: cur.bytes,
        literal_splices: LiteralSplices::default(),
        pos: cur.pos,
        line: cur.line,
        col: cur.col,
    };
    // Consume opening `'`.
    if sim.advance().map(|(b, _, _)| b) != Some(b'\'') {
        return false;
    }
    while let Some((b, _, _)) = sim.advance() {
        match b {
            b'\'' => return true,
            b'\n' => return false,
            b'\\' => {
                // Consume escaped char unless it's an unescaped newline.
                if let Some((esc, _, _)) = sim.advance() {
                    if esc == b'\n' {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            _ => {}
        }
    }
    false
}

/// Scan a normal quoted `"..."` or `'...'` literal after the opening quote has been consumed.
fn scan_quoted_literal_body(
    cur: &mut Phase2Cursor<'_>,
    prefix: &str,
    quote: u8,
    file: &str,
    tok_line: u32,
    tok_col: u32,
) -> Result<String, PreprocError> {
    let mut buf: Vec<u8> = Vec::with_capacity(32);
    buf.extend_from_slice(prefix.as_bytes());
    buf.push(quote);

    let mut escaped = false;
    let mut previous = cur.line;
    while let Some((b, line, _)) = cur.advance() {
        if line != previous {
            cur.literal_splices
                .entry((tok_line, tok_col))
                .or_default()
                .extend(std::iter::repeat_n(
                    buf.len() as u32,
                    (line - previous) as usize,
                ));
            previous = line;
        }
        if b == b'\n' {
            return Err(PreprocError::UnterminatedLiteral {
                file: file.to_string(),
                line: tok_line,
            });
        }
        if !escaped && b == b'\r' {
            continue;
        }
        buf.push(b);
        if !escaped && b == quote {
            return Ok(String::from_utf8_lossy(&buf).into_owned());
        }
        escaped = !escaped && b == b'\\';
    }

    Err(PreprocError::UnterminatedLiteral {
        file: file.to_string(),
        line: tok_line,
    })
}

/// Skip a `/* ... */` block comment after `/*` has already been consumed.
fn skip_block_comment(
    cur: &mut Phase2Cursor<'_>,
    file: &str,
    open_line: u32,
) -> Result<(), PreprocError> {
    while let Some((b, _, _)) = cur.advance() {
        if b == b'*' && cur.peek().map(|(n, _, _)| n) == Some(b'/') {
            let _ = cur.advance();
            return Ok(());
        }
    }
    Err(PreprocError::UnterminatedComment {
        file: file.to_string(),
        line: open_line,
    })
}

/// Skip a `// ...` line comment up to (but NOT consuming!) the terminating unescaped `\n`.
fn skip_line_comment(cur: &mut Phase2Cursor<'_>) {
    let rest = &cur.bytes[cur.pos..];
    let len = rest
        .iter()
        .position(|&b| matches!(b, b'\n' | b'\\' | b'\r'))
        .unwrap_or(rest.len());
    cur.advance_run(len);

    // At LF or EOF this stops immediately. Otherwise let Phase 2 handle the suffix.
    while let Some((b, _, _)) = cur.peek() {
        if b == b'\n' {
            break;
        }
        let _ = cur.advance();
    }
}

fn scan_identifier(cur: &mut Phase2Cursor<'_>) -> String {
    let rest = &cur.bytes[cur.pos..];
    let len = rest.iter().take_while(|&&b| is_ident_continue(b)).count();
    if !matches!(rest.get(len), Some(b'\\' | 0x80..=0xff)) {
        return cur.take_ascii(len);
    }

    // `peek` can see past a splice even before the first byte. Restart at the
    // unchanged cursor for splices and non-ASCII boundaries.
    let mut ident = Vec::with_capacity(16);
    while let Some((b, _, _)) = cur.peek() {
        if !is_ident_continue(b) {
            break;
        }
        let _ = cur.advance();
        ident.push(b);
    }
    String::from_utf8_lossy(&ident).into_owned()
}

/// Scan a C11 / C++20 `pp-number` starting with `[0-9]` or `.` before `[0-9]`.
fn scan_pp_number(cur: &mut Phase2Cursor<'_>) -> String {
    let rest = &cur.bytes[cur.pos..];
    let mut len = 0;
    while let Some(&b) = rest.get(len) {
        match b {
            b'\\' => return scan_spliced_pp_number(cur),
            // A separator consumes the next byte as a pair, even if it's `e` or `p`.
            b'\'' => match rest.get(len + 1) {
                Some(b'\\') => return scan_spliced_pp_number(cur),
                Some(&n) if n.is_ascii_alphanumeric() || n == b'_' => len += 2,
                _ => break,
            },
            b'e' | b'E' | b'p' | b'P' if matches!(rest.get(len + 1), Some(b'+' | b'-')) => len += 2,
            _ if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.') => len += 1,
            _ => break,
        }
    }
    cur.take_ascii(len)
}

fn scan_spliced_pp_number(cur: &mut Phase2Cursor<'_>) -> String {
    let (first_byte, _, _) = cur.advance().unwrap();
    let mut buf = Vec::with_capacity(16);
    buf.push(first_byte);

    while let Some((b, _, _)) = cur.peek() {
        if b.is_ascii_alphanumeric() || b == b'_' || b == b'.' {
            let _ = cur.advance();
            buf.push(b);
            if matches!(b, b'e' | b'E' | b'p' | b'P')
                && matches!(cur.peek().map(|(n, _, _)| n), Some(b'+' | b'-'))
            {
                let (sign, _, _) = cur.advance().unwrap();
                buf.push(sign);
            }
        } else if b == b'\''
            && cur
                .peek_nth(1)
                .is_some_and(|n| n.is_ascii_alphanumeric() || n == b'_')
        {
            // C++14 / C23 digit separator `'`: consume `'` and following digit/alnum.
            let _ = cur.advance();
            let (next_d, _, _) = cur.advance().unwrap();
            buf.push(b'\'');
            buf.push(next_d);
        } else {
            break;
        }
    }

    String::from_utf8_lossy(&buf).into_owned()
}

/// Scan a multi-character or single-character punctuator starting with `first` (after comments
/// starting with `//` and `/*` have already been ruled out).
fn scan_punct_or_other(cur: &mut Phase2Cursor<'_>, first: u8) -> PpTokenKind {
    let next1 = cur.peek_nth(0);
    let next2 = cur.peek_nth(1);
    let next3 = cur.peek_nth(2);

    // 4-char digraph `%:%:` (alternative spelling of `##`): the spelling is preserved so that
    // `#param` stringification yields `"%:%:"`; `PpToken::is_punct("##")` still recognizes it.
    if first == b'%' && next1 == Some(b':') && next2 == Some(b'%') && next3 == Some(b':') {
        let _ = cur.advance();
        let _ = cur.advance();
        let _ = cur.advance();
        return PpTokenKind::Punct("%:%:".to_string());
    }

    // 3-char punctuators.
    match (first, next1, next2) {
        (b'.', Some(b'.'), Some(b'.')) => {
            let _ = cur.advance();
            let _ = cur.advance();
            return PpTokenKind::Punct("...".to_string());
        }
        (b'<', Some(b'<'), Some(b'=')) => {
            let _ = cur.advance();
            let _ = cur.advance();
            return PpTokenKind::Punct("<<=".to_string());
        }
        (b'>', Some(b'>'), Some(b'=')) => {
            let _ = cur.advance();
            let _ = cur.advance();
            return PpTokenKind::Punct(">>=".to_string());
        }
        (b'<', Some(b'='), Some(b'>')) => {
            let _ = cur.advance();
            let _ = cur.advance();
            return PpTokenKind::Punct("<=>".to_string());
        }
        (b'-', Some(b'>'), Some(b'*')) => {
            let _ = cur.advance();
            let _ = cur.advance();
            return PpTokenKind::Punct("->*".to_string());
        }
        _ => {}
    }

    // 2-char punctuators.
    let two: Option<&'static str> = match (first, next1) {
        (b'#', Some(b'#')) => Some("##"),
        // Digraph `%:` (alternative spelling of `#`), spelling preserved like `%:%:` above.
        (b'%', Some(b':')) => Some("%:"),
        (b'<', Some(b'<')) => Some("<<"),
        (b'>', Some(b'>')) => Some(">>"),
        (b'<', Some(b'=')) => Some("<="),
        (b'>', Some(b'=')) => Some(">="),
        (b'=', Some(b'=')) => Some("=="),
        (b'!', Some(b'=')) => Some("!="),
        (b'&', Some(b'&')) => Some("&&"),
        (b'|', Some(b'|')) => Some("||"),
        (b'+', Some(b'+')) => Some("++"),
        (b'-', Some(b'-')) => Some("--"),
        (b'-', Some(b'>')) => Some("->"),
        (b':', Some(b':')) => Some("::"),
        (b'.', Some(b'*')) => Some(".*"),
        (b'+', Some(b'=')) => Some("+="),
        (b'-', Some(b'=')) => Some("-="),
        (b'*', Some(b'=')) => Some("*="),
        (b'/', Some(b'=')) => Some("/="),
        (b'%', Some(b'=')) => Some("%="),
        (b'&', Some(b'=')) => Some("&="),
        (b'|', Some(b'=')) => Some("|="),
        (b'^', Some(b'=')) => Some("^="),
        _ => None,
    };

    if let Some(p) = two {
        let _ = cur.advance();
        return PpTokenKind::Punct(p.to_string());
    }

    // 1-char standard punctuators.
    if matches!(
        first,
        b'#' | b'('
            | b')'
            | b'['
            | b']'
            | b'{'
            | b'}'
            | b'.'
            | b','
            | b';'
            | b':'
            | b'?'
            | b'~'
            | b'!'
            | b'+'
            | b'-'
            | b'*'
            | b'/'
            | b'%'
            | b'^'
            | b'&'
            | b'|'
            | b'<'
            | b'>'
            | b'='
    ) {
        return PpTokenKind::Punct((first as char).to_string());
    }

    // Multi-byte UTF-8 or stray non-whitespace single char (`@`, `` ` ``, `\`).
    let mut other = vec![first];
    if first >= 0x80 {
        while let Some((cont, _, _)) = cur.peek() {
            if (cont & 0xC0) == 0x80 {
                let _ = cur.advance();
                other.push(cont);
            } else {
                break;
            }
        }
    }
    PpTokenKind::Other(String::from_utf8_lossy(&other).into_owned())
}

/// Scan the next preprocessing token on the current line (or across lines when `stop_at_newline`
/// is `false`). Returns `Ok(None)` at EOF or (when `stop_at_newline == true`) right before `\n`.
fn next_pp_token(
    cur: &mut Phase2Cursor<'_>,
    file: &str,
    stop_at_newline: bool,
    had_space: &mut bool,
    had_newline: &mut bool,
) -> Result<Option<PpToken>, PreprocError> {
    loop {
        let Some((b, b_line, b_col)) = cur.peek() else {
            return Ok(None);
        };

        if b == b'\n' {
            if stop_at_newline {
                return Ok(None);
            }
            let _ = cur.advance();
            *had_space = true;
            *had_newline = true;
            continue;
        }

        if is_horizontal_ws(b) {
            cur.skip_horizontal_ws();
            *had_space = true;
            continue;
        }

        // Check `//` and `/*` comments.
        if b == b'/' {
            match cur.peek_nth(1) {
                Some(b'/') => {
                    let _ = cur.advance();
                    let _ = cur.advance();
                    skip_line_comment(cur);
                    *had_space = true;
                    continue;
                }
                Some(b'*') => {
                    let _ = cur.advance();
                    let _ = cur.advance();
                    skip_block_comment(cur, file, b_line)?;
                    *had_space = true;
                    continue;
                }
                _ => {}
            }
        }

        let leading_space = *had_space;
        let starts_line = *had_newline;
        *had_space = false;
        *had_newline = false;

        // Check literal prefixes (`R"`, `u8R"`, `L"`, `u8'`, etc.) before generic identifiers.
        if let Some(prefix_kind) = check_literal_prefix(cur, b) {
            match prefix_kind {
                LiteralPrefix::RawString(pfx) => {
                    for _ in 0..pfx.len() {
                        let _ = cur.advance();
                    }
                    let _ = cur.advance(); // opening `"`
                    let kind = scan_raw_string_after_open_quote(cur, pfx, file, b_line)?;
                    return Ok(Some(PpToken::new_at(
                        kind,
                        leading_space,
                        starts_line,
                        b_line,
                        b_col,
                    )));
                }
                LiteralPrefix::NormalString(pfx) => {
                    for _ in 0..pfx.len() {
                        let _ = cur.advance();
                    }
                    let _ = cur.advance(); // opening `"`
                    let lit = scan_quoted_literal_body(cur, pfx, b'"', file, b_line, b_col)?;
                    return Ok(Some(PpToken::new_at(
                        PpTokenKind::StringLit(lit),
                        leading_space,
                        starts_line,
                        b_line,
                        b_col,
                    )));
                }
                LiteralPrefix::NormalChar(pfx) => {
                    for _ in 0..pfx.len() {
                        let _ = cur.advance();
                    }
                    if has_closing_single_quote_on_line(cur) {
                        let _ = cur.advance(); // opening `'`
                        let lit = scan_quoted_literal_body(cur, pfx, b'\'', file, b_line, b_col)?;
                        return Ok(Some(PpToken::new_at(
                            PpTokenKind::CharLit(lit),
                            leading_space,
                            starts_line,
                            b_line,
                            b_col,
                        )));
                    } else {
                        return Ok(Some(PpToken::new_at(
                            PpTokenKind::Ident(pfx.to_string()),
                            leading_space,
                            starts_line,
                            b_line,
                            b_col,
                        )));
                    }
                }
            }
        }

        if b == b'"' {
            let _ = cur.advance();
            let lit = scan_quoted_literal_body(cur, "", b'"', file, b_line, b_col)?;
            return Ok(Some(PpToken::new_at(
                PpTokenKind::StringLit(lit),
                leading_space,
                starts_line,
                b_line,
                b_col,
            )));
        }

        if b == b'\'' {
            if has_closing_single_quote_on_line(cur) {
                let _ = cur.advance();
                let lit = scan_quoted_literal_body(cur, "", b'\'', file, b_line, b_col)?;
                return Ok(Some(PpToken::new_at(
                    PpTokenKind::CharLit(lit),
                    leading_space,
                    starts_line,
                    b_line,
                    b_col,
                )));
            } else {
                let _ = cur.advance();
                return Ok(Some(PpToken::new_at(
                    PpTokenKind::Other("'".to_string()),
                    leading_space,
                    starts_line,
                    b_line,
                    b_col,
                )));
            }
        }

        if is_ident_start(b) {
            return Ok(Some(PpToken::new_at(
                PpTokenKind::Ident(scan_identifier(cur)),
                leading_space,
                starts_line,
                b_line,
                b_col,
            )));
        }

        if b.is_ascii_digit() || (b == b'.' && cur.peek_nth(1).is_some_and(|n| n.is_ascii_digit()))
        {
            return Ok(Some(PpToken::new_at(
                PpTokenKind::PpNumber(scan_pp_number(cur)),
                leading_space,
                starts_line,
                b_line,
                b_col,
            )));
        }

        let _ = cur.advance();
        let kind = scan_punct_or_other(cur, b);
        return Ok(Some(PpToken::new_at(
            kind,
            leading_space,
            starts_line,
            b_line,
            b_col,
        )));
    }
}

/// Lex a standalone snippet (e.g. `-DFOO=VAL` or pasted `lhs ## rhs` token) into `Vec<PpToken>`.
pub fn lex_tokens_from_str(src: &str, file: &str) -> Result<Vec<PpToken>, PreprocError> {
    lex_with_splices(src, file).map(|(tokens, _)| tokens)
}

pub(crate) fn lex_with_splices(
    src: &str,
    file: &str,
) -> Result<(Vec<PpToken>, LiteralSplices), PreprocError> {
    let mut cur = Phase2Cursor::new(src.as_bytes());
    let mut tokens = Vec::new();
    let mut had_space = false;
    let mut had_newline = false;
    while let Some(tok) = next_pp_token(&mut cur, file, false, &mut had_space, &mut had_newline)? {
        tokens.push(tok);
    }
    Ok((tokens, cur.literal_splices))
}

/// Skip horizontal spaces and comments on the current directive line (never crossing `\n`).
fn skip_directive_inline_ws(cur: &mut Phase2Cursor<'_>, file: &str) -> Result<(), PreprocError> {
    loop {
        let Some((b, b_line, _)) = cur.peek() else {
            return Ok(());
        };
        if is_horizontal_ws(b) {
            cur.skip_horizontal_ws();
            continue;
        }
        if b == b'/' {
            match cur.peek_nth(1) {
                Some(b'/') => {
                    let _ = cur.advance();
                    let _ = cur.advance();
                    skip_line_comment(cur);
                    return Ok(());
                }
                Some(b'*') => {
                    let _ = cur.advance();
                    let _ = cur.advance();
                    skip_block_comment(cur, file, b_line)?;
                    continue;
                }
                _ => {}
            }
        }
        return Ok(());
    }
}

/// Read the raw text remainder of an `#error` or `#warning` line (stripping comments and splicing
/// `\<LF>`, without failing on unmatched apostrophes like `Don't`).
fn scan_diagnostic_line_message(
    cur: &mut Phase2Cursor<'_>,
    file: &str,
) -> Result<String, PreprocError> {
    skip_directive_inline_ws(cur, file)?;
    let mut out: Vec<u8> = Vec::new();
    while let Some((b, b_line, _)) = cur.peek() {
        if b == b'\n' {
            break;
        }
        if b == b'\r' {
            let _ = cur.advance();
            continue;
        }
        if b == b'/' {
            match cur.peek_nth(1) {
                Some(b'/') => {
                    let _ = cur.advance();
                    let _ = cur.advance();
                    skip_line_comment(cur);
                    break;
                }
                Some(b'*') => {
                    let _ = cur.advance();
                    let _ = cur.advance();
                    skip_block_comment(cur, file, b_line)?;
                    out.push(b' ');
                    continue;
                }
                _ => {}
            }
        }
        let _ = cur.advance();
        out.push(b);
    }
    Ok(String::from_utf8_lossy(&out).trim().to_string())
}

/// Scan an `#include` or `#include_next` operand directly from the directive line per C11 §6.10.2.
fn scan_include_operand(
    cur: &mut Phase2Cursor<'_>,
    file: &str,
    dir_line: u32,
) -> Result<IncludeHeaderSpec, PreprocError> {
    skip_directive_inline_ws(cur, file)?;
    match cur.peek().map(|(b, _, _)| b) {
        Some(b'<') => {
            let _ = cur.advance();
            let mut hdr = Vec::new();
            let mut closed = false;
            while let Some((b, _, _)) = cur.advance() {
                if b == b'\n' {
                    break;
                }
                if b == b'>' {
                    closed = true;
                    break;
                }
                if b != b'\r' {
                    hdr.push(b);
                }
            }
            if !closed {
                return Err(PreprocError::InvalidDirective {
                    file: file.to_string(),
                    line: dir_line,
                    message: "unterminated `<...>` header name in `#include`".to_string(),
                });
            }
            // Consume any trailing comments/whitespace on the directive line.
            let mut hs = false;
            let mut hn = false;
            while next_pp_token(cur, file, true, &mut hs, &mut hn)?.is_some() {}
            Ok(IncludeHeaderSpec::Angled(
                String::from_utf8_lossy(&hdr).into_owned(),
            ))
        }
        Some(b'"') => {
            let _ = cur.advance();
            let mut hdr = Vec::new();
            let mut closed = false;
            while let Some((b, _, _)) = cur.advance() {
                if b == b'\n' {
                    break;
                }
                if b == b'"' {
                    closed = true;
                    break;
                }
                if b != b'\r' {
                    hdr.push(b);
                }
            }
            if !closed {
                return Err(PreprocError::InvalidDirective {
                    file: file.to_string(),
                    line: dir_line,
                    message: "unterminated `\"...\"` header name in `#include`".to_string(),
                });
            }
            let mut hs = false;
            let mut hn = false;
            while next_pp_token(cur, file, true, &mut hs, &mut hn)?.is_some() {}
            Ok(IncludeHeaderSpec::Quoted(
                String::from_utf8_lossy(&hdr).into_owned(),
            ))
        }
        _ => {
            let mut toks = Vec::new();
            let mut hs = false;
            let mut hn = false;
            while let Some(tok) = next_pp_token(cur, file, true, &mut hs, &mut hn)? {
                toks.push(tok);
            }
            Ok(IncludeHeaderSpec::Computed(toks))
        }
    }
}

/// Parse `#define` tokens (everything after the `define` keyword on the directive line).
pub fn parse_define_from_tokens(
    tokens: &[PpToken],
    def_file: &Arc<str>,
    def_line: u32,
) -> Result<MacroDef, String> {
    let Some(first) = tokens.first() else {
        return Err("missing macro name after `#define`".to_string());
    };
    let Some(name) = first.as_ident() else {
        return Err(format!(
            "macro name must be an identifier, found `{}`",
            first.spelling()
        ));
    };
    if name == "defined" {
        return Err("`defined` cannot be used as a macro name".to_string());
    }

    // Function-like iff `(` immediately follows `NAME` with NO leading space!
    if let Some(second) = tokens.get(1)
        && second.is_punct("(")
        && !second.leading_space
        && !second.starts_line
    {
        let mut idx = 2usize;
        let mut params: Vec<String> = Vec::new();
        let mut variadic_param: Option<String> = None;

        if idx < tokens.len() && tokens[idx].is_punct(")") {
            idx += 1;
        } else {
            loop {
                if idx >= tokens.len() {
                    return Err("unterminated parameter list in `#define`".to_string());
                }
                if tokens[idx].is_punct("...") {
                    variadic_param = Some("__VA_ARGS__".to_string());
                    idx += 1;
                    if idx >= tokens.len() || !tokens[idx].is_punct(")") {
                        return Err("`...` must be the last parameter in `#define`".to_string());
                    }
                    idx += 1;
                    break;
                }
                let Some(pname) = tokens[idx].as_ident() else {
                    return Err(format!(
                        "invalid parameter `{}` in `#define {name}`",
                        tokens[idx].spelling()
                    ));
                };
                idx += 1;

                // Check GNU named variadic `args...`!
                if idx < tokens.len() && tokens[idx].is_punct("...") {
                    if params.iter().any(|p| p == pname) {
                        return Err(format!("duplicate parameter `{pname}` in `#define {name}`"));
                    }
                    variadic_param = Some(pname.to_string());
                    idx += 1;
                    if idx >= tokens.len() || !tokens[idx].is_punct(")") {
                        return Err(
                            "GNU named variadic `...` must be the last parameter in `#define`"
                                .to_string(),
                        );
                    }
                    idx += 1;
                    break;
                }

                if params.iter().any(|p| p == pname) {
                    return Err(format!("duplicate parameter `{pname}` in `#define {name}`"));
                }
                params.push(pname.to_string());

                if idx < tokens.len() && tokens[idx].is_punct(",") {
                    idx += 1;
                    continue;
                } else if idx < tokens.len() && tokens[idx].is_punct(")") {
                    idx += 1;
                    break;
                } else {
                    return Err(format!("expected `,` or `)` in `#define {name}`"));
                }
            }
        }

        let mut body = tokens[idx..].to_vec();
        if let Some(b0) = body.first_mut() {
            b0.leading_space = false;
            b0.starts_line = false;
        }
        validate_macro_body(&body, Some((&params, variadic_param.as_deref())))?;

        Ok(MacroDef {
            name: name.to_string(),
            name_arc: Arc::from(name),
            kind: MacroKind::FunctionLike {
                params,
                variadic_param,
            },
            body,
            def_file: Arc::clone(def_file),
            def_line,
        })
    } else {
        let mut body = tokens[1..].to_vec();
        if let Some(b0) = body.first_mut() {
            b0.leading_space = false;
            b0.starts_line = false;
        }
        validate_macro_body(&body, None)?;
        Ok(MacroDef {
            name: name.to_string(),
            name_arc: Arc::from(name),
            kind: MacroKind::ObjectLike,
            body,
            def_file: Arc::clone(def_file),
            def_line,
        })
    }
}

fn validate_macro_body(
    body: &[PpToken],
    fn_sig: Option<(&[String], Option<&str>)>,
) -> Result<(), String> {
    if let Some(first) = body.first()
        && first.is_punct("##")
    {
        return Err("`##` cannot appear at beginning of macro replacement list".to_string());
    }
    if let Some(last) = body.last()
        && last.is_punct("##")
    {
        return Err("`##` cannot appear at end of macro replacement list".to_string());
    }

    if let Some((params, va_param)) = fn_sig {
        let is_param = |id: &str| params.iter().any(|p| p == id) || va_param == Some(id);
        let mut i = 0;
        while i < body.len() {
            if body[i].is_punct("#") {
                let Some(next) = body.get(i + 1) else {
                    return Err(
                        "`#` at end of function-like macro is not followed by a macro parameter"
                            .to_string(),
                    );
                };
                match next.as_ident() {
                    Some("__VA_OPT__") if va_param.is_some() => {}
                    Some(id) if is_param(id) => {}
                    _ => {
                        return Err(format!(
                            "`#` is not followed by a macro parameter (found `{}`)",
                            next.spelling()
                        ));
                    }
                }
            }
            i += 1;
        }
    }
    Ok(())
}

/// Parse a CLI `-D` specification (`"NAME"`, `"NAME=VAL"`, or `"FOO(x)=(x+1)"`) into a [`MacroDef`].
pub fn parse_cli_define(spec: &str) -> Result<MacroDef, PreprocError> {
    let (sig, val) = match spec.find('=') {
        Some(eq) => (&spec[..eq], &spec[eq + 1..]),
        None => (spec, "1"),
    };
    let combined = format!("{sig} {val}");
    let toks = lex_tokens_from_str(&combined, "<command-line>")?;
    let def_file: Arc<str> = Arc::from("<command-line>");
    parse_define_from_tokens(&toks, &def_file, 1).map_err(|message| PreprocError::InvalidMacroDef {
        file: "<command-line>".to_string(),
        line: 1,
        message,
    })
}

/// Pre-slice a source or header file into cacheable [`LogicalItem`]s + located conditional
/// directives for [`crate::cond_dyck::CondMaskMonoid`].
pub fn slice_logical_items(
    bytes: &[u8],
    file_label: &str,
) -> Result<(Vec<LogicalItem>, Vec<(usize, CondDirective)>), PreprocError> {
    slice_with_splices(bytes, file_label, &mut LiteralSplices::default())
}

pub(crate) fn slice_with_splices(
    bytes: &[u8],
    file_label: &str,
    splices: &mut LiteralSplices,
) -> Result<(Vec<LogicalItem>, Vec<(usize, CondDirective)>), PreprocError> {
    let def_file: Arc<str> = Arc::from(file_label);
    let mut cur = Phase2Cursor::new(bytes);
    let mut items: Vec<LogicalItem> = Vec::new();
    let mut cond_dirs: Vec<(usize, CondDirective)> = Vec::new();
    let mut current_code: Vec<PpToken> = Vec::new();

    let mut at_bol = true;
    let mut had_space = false;
    let mut had_newline = false;

    while let Some(tok) = next_pp_token(&mut cur, file_label, false, &mut had_space, &mut had_newline)?
    {
        let tok_starts_bol = at_bol || tok.starts_line;
        if tok_starts_bol && tok.is_punct("#") {
            if !current_code.is_empty() {
                items.push(LogicalItem::CodeTokens(std::mem::take(&mut current_code)));
            }
            let dir_line = tok.line;
            let (kind, deferred_err) = parse_directive_line(&mut cur, &def_file, dir_line)?;
            cur.skip_splices_in_place();
            let dir_end_line = cur.line;
            let item_idx = items.len();
            if let Some(cond_kind) = kind.as_cond_kind() {
                cond_dirs.push((
                    item_idx,
                    CondDirective {
                        kind: cond_kind,
                        line: dir_line,
                    },
                ));
            }
            items.push(LogicalItem::Directive {
                line: dir_line,
                end_line: dir_end_line,
                kind,
                deferred_err,
            });
            // If a newline terminates the directive line, consume it cleanly and mark `at_bol`.
            if cur.peek().map(|(b, _, _)| b) == Some(b'\n') {
                let _ = cur.advance();
            }
            at_bol = true;
            had_space = false;
            had_newline = true;
        } else {
            at_bol = false;
            current_code.push(tok);
        }
    }

    if !current_code.is_empty() {
        items.push(LogicalItem::CodeTokens(current_code));
    }

    *splices = cur.literal_splices;
    Ok((items, cond_dirs))
}

fn parse_directive_line(
    cur: &mut Phase2Cursor<'_>,
    def_file: &Arc<str>,
    dir_line: u32,
) -> Result<(DirectiveKind, Option<String>), PreprocError> {
    let file = def_file.as_ref();
    let mut hs = false;
    let mut hn = false;
    let Some(kw_tok) = next_pp_token(cur, file, true, &mut hs, &mut hn)? else {
        return Ok((DirectiveKind::Null, None));
    };

    let Some(kw) = kw_tok.as_ident() else {
        if matches!(kw_tok.kind, PpTokenKind::PpNumber(_)) {
            let mut args = vec![kw_tok];
            while let Some(t) = next_pp_token(cur, file, true, &mut hs, &mut hn)? {
                args.push(t);
            }
            return Ok((DirectiveKind::LineMarker(args), None));
        }
        return Ok((
            DirectiveKind::Unknown {
                name: kw_tok.spelling().to_string(),
            },
            None,
        ));
    };

    match kw {
        "include" | "include_next" => {
            let is_next = kw == "include_next";
            let spec = scan_include_operand(cur, file, dir_line)?;
            Ok((DirectiveKind::Include { spec, is_next }, None))
        }
        "error" => {
            let msg = scan_diagnostic_line_message(cur, file)?;
            Ok((DirectiveKind::Error(msg), None))
        }
        "warning" => {
            let msg = scan_diagnostic_line_message(cur, file)?;
            Ok((DirectiveKind::Warning(msg), None))
        }
        _ => {
            let mut rest = Vec::new();
            let mut rhs = false;
            let mut rhn = false;
            while let Some(t) = next_pp_token(cur, file, true, &mut rhs, &mut rhn)? {
                rest.push(t);
            }

            match kw {
                "if" => Ok((DirectiveKind::If(rest), None)),
                "elif" => Ok((DirectiveKind::Elif(rest), None)),
                "ifdef" => match rest.first().and_then(PpToken::as_ident) {
                    Some(id) => Ok((DirectiveKind::Ifdef(id.to_string()), None)),
                    None => Ok((
                        DirectiveKind::Ifdef(String::new()),
                        Some("expected identifier after `#ifdef`".to_string()),
                    )),
                },
                "ifndef" => match rest.first().and_then(PpToken::as_ident) {
                    Some(id) => Ok((DirectiveKind::Ifndef(id.to_string()), None)),
                    None => Ok((
                        DirectiveKind::Ifndef(String::new()),
                        Some("expected identifier after `#ifndef`".to_string()),
                    )),
                },
                "elifdef" => match rest.first().and_then(PpToken::as_ident) {
                    Some(id) => Ok((DirectiveKind::Elifdef(id.to_string()), None)),
                    None => Ok((
                        DirectiveKind::Elifdef(String::new()),
                        Some("expected identifier after `#elifdef`".to_string()),
                    )),
                },
                "elifndef" => match rest.first().and_then(PpToken::as_ident) {
                    Some(id) => Ok((DirectiveKind::Elifndef(id.to_string()), None)),
                    None => Ok((
                        DirectiveKind::Elifndef(String::new()),
                        Some("expected identifier after `#elifndef`".to_string()),
                    )),
                },
                "else" => Ok((DirectiveKind::Else, None)),
                "endif" => Ok((DirectiveKind::Endif, None)),
                "define" => match parse_define_from_tokens(&rest, def_file, dir_line) {
                    Ok(def) => Ok((DirectiveKind::Define(def), None)),
                    Err(err_msg) => Ok((
                        DirectiveKind::Define(MacroDef {
                            name: String::new(),
                            name_arc: Arc::from(""),
                            kind: MacroKind::ObjectLike,
                            body: Vec::new(),
                            def_file: Arc::clone(def_file),
                            def_line: dir_line,
                        }),
                        Some(err_msg),
                    )),
                },
                "undef" => match rest.first().and_then(PpToken::as_ident) {
                    Some(id) if id != "defined" => Ok((DirectiveKind::Undef(id.to_string()), None)),
                    _ => Ok((
                        DirectiveKind::Undef(String::new()),
                        Some("expected valid macro identifier after `#undef`".to_string()),
                    )),
                },
                "line" => Ok((DirectiveKind::Line(rest), None)),
                "pragma" => {
                    if rest.len() == 1 && rest[0].as_ident() == Some("once") {
                        Ok((DirectiveKind::PragmaOnce, None))
                    } else {
                        Ok((DirectiveKind::PragmaOther(rest), None))
                    }
                }
                other => Ok((
                    DirectiveKind::Unknown {
                        name: other.to_string(),
                    },
                    None,
                )),
            }
        }
    }
}

// ============================================================================
// C11 §6.10.3.2 Stringification, §6.10.3.3 Token Pasting, & §6.10.3.4 Expander
// ============================================================================

/// Escape a raw string content as a valid C string literal `"..."`.
pub fn make_c_string_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

/// C11 §6.10.3.2 `#param` stringification over raw unexpanded argument tokens.
pub fn stringify_tokens(raw_tokens: &[PpToken], line: u32, leading_space: bool) -> PpToken {
    let mut out = String::with_capacity(32);
    out.push('"');
    for (idx, tok) in raw_tokens.iter().enumerate() {
        if idx > 0 && tok.leading_space {
            out.push(' ');
        }
        match &tok.kind {
            PpTokenKind::StringLit(s) | PpTokenKind::CharLit(s) => {
                for ch in s.chars() {
                    if ch == '"' || ch == '\\' {
                        out.push('\\');
                    }
                    out.push(ch);
                }
            }
            _ => {
                for ch in tok.spelling().chars() {
                    if ch == '\\' {
                        out.push_str("\\\\");
                    } else if ch == '"' {
                        out.push_str("\\\"");
                    } else {
                        out.push(ch);
                    }
                }
            }
        }
    }
    out.push('"');
    PpToken::new(PpTokenKind::StringLit(out), leading_space, false, line)
}

/// Destringize a `_Pragma("...")` string literal token per C11 §6.10.9p1: drop any encoding
/// prefix (`L`, `u8`, `u`, `U`) and the surrounding quotes, then replace `\"` by `"` and `\\` by
/// `\`. A C++ raw string literal (`R"delim(...)delim"`) contributes its contents verbatim.
pub fn destringize_pragma_literal(lit: &str) -> Option<String> {
    let unprefixed = lit
        .strip_prefix("u8")
        .or_else(|| lit.strip_prefix('L'))
        .or_else(|| lit.strip_prefix('u'))
        .or_else(|| lit.strip_prefix('U'))
        .filter(|rest| rest.starts_with('"') || rest.starts_with("R\""))
        .unwrap_or(lit);
    if let Some(raw) = unprefixed.strip_prefix("R\"") {
        let open = raw.find('(')?;
        let delim = &raw[..open];
        let rest = raw[open + 1..].strip_suffix('"')?;
        let contents = rest.strip_suffix(delim)?.strip_suffix(')')?;
        return Some(contents.to_string());
    }
    let inner = unprefixed.strip_prefix('"')?.strip_suffix('"')?;

    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    Some(out)
}

#[derive(Debug, Clone)]
enum SubstItem {
    Tok(PpToken),
    Placemarker { leading_space: bool, line: u32 },
    PasteOp,
}

type AttributeProbe = fn(Option<&str>, &str) -> u32;

/// GCC exposes both language probes in all modes. Use the same set for `defined`
/// and expansion so feature detection always agrees with the available operators.
fn attribute_probe(name: &str, lang: LangMode) -> Option<AttributeProbe> {
    match name {
        "__has_c_attribute" if lang.is_cxx() => Some(has_c_attribute_in_cxx),
        "__has_c_attribute" => Some(has_c_attribute_value),
        "__has_cpp_attribute" => Some(has_cpp_attribute_value),
        "__has_attribute" => Some(has_gnu_attribute_value),
        _ => None,
    }
}

/// Mutable state for macro expansion within a single translation unit.
pub struct MacroExpander {
    // Translation-unit policy, independent of user -D/-U changes to __cplusplus.
    pub(crate) lang: LangMode,
    pub(crate) strict_c23: bool,
    pub macros: MacroTable,
    pub counter: u64,
    pub expanded_token_budget_used: usize,
    pub warnings: Vec<PreprocWarning>,
    /// Macros whose replacement list is currently being rescanned (C11 §6.10.3.4p2). A macro is
    /// inserted when its expansion is pushed onto a work queue and removed when the matching
    /// end-of-expansion marker is reached, exactly like the GCC `libcpp` context stack and the
    /// Clang `TokenLexer` stack.
    active_macros: FxHashSet<Arc<str>>,
    /// Nesting depth of [`MacroExpander::expand_tokens`] (argument pre-expansion recurses).
    expand_depth: usize,
    /// Formatted ISO C `__DATE__` string literal (`"\"Mmm dd yyyy\""`).
    date_literal: String,
    /// Formatted ISO C `__TIME__` string literal (`"\"hh:mm:ss\""`).
    time_literal: String,
    /// Formatted GNU C/C++ `__TIMESTAMP__` string literal (`"\"Ddd Mmm dd hh:mm:ss yyyy\""`).
    timestamp_literal: String,
    /// Root translation unit filename backing `__BASE_FILE__`.
    base_file: Option<String>,
}

/// Per-file expansion context (`__FILE__`, `__LINE__` offset, `_Pragma("once")` callback, and
/// `#if` pseudo-operator callbacks).
pub struct ExpandContext<'a> {
    pub logical_file: &'a str,
    pub line_delta: i64,
    pub in_if_expr: bool,
    pub on_pragma_once: &'a mut dyn FnMut(),
    pub has_include: &'a mut dyn FnMut(&IncludeHeaderSpec, bool) -> bool,
}

/// Entry of a rescan work queue: either a pending token or the end-of-expansion marker of the
/// macro whose replacement tokens precede it on the queue.
#[derive(Debug)]
enum WorkItem {
    Tok(PpToken),
    /// Reaching this marker means every replacement token of the named macro has been rescanned
    /// (or consumed as a macro argument), so the macro may be replaced again.
    EndExpansion(Arc<str>),
}

/// Physical input is shared with the header cache. Only replacement lists and their
/// end markers need owned storage; `overlay` stays unallocated for ordinary code.
struct TokenQueue<'a> {
    input: &'a [PpToken],
    input_pos: usize,
    overlay: VecDeque<WorkItem>,
    // Empty replacements and `_Pragma` can affect the following token's spacing.
    // Defer that edit until pop so even the next input token can be peeked by reference.
    carry_space: bool,
    carry_newline: bool,
}

impl Default for MacroExpander {
    fn default() -> Self {
        Self::new()
    }
}

impl MacroExpander {
    pub fn new() -> Self {
        Self::with_source_date_epoch(resolve_source_date_epoch())
    }

    /// Construct a [`MacroExpander`] with an explicit UTC Unix timestamp (in seconds) for
    /// `__DATE__`, `__TIME__`, and `__TIMESTAMP__` without reading `SOURCE_DATE_EPOCH`.
    pub fn with_source_date_epoch(epoch_secs: u64) -> Self {
        let ts = UtcCivilTimestamp::from_unix_seconds(epoch_secs);
        Self {
            lang: LangMode::C11,
            strict_c23: false,
            macros: FxHashMap::with_capacity_and_hasher(128, Default::default()),
            counter: 0,
            expanded_token_budget_used: 0,
            warnings: Vec::new(),
            active_macros: FxHashSet::default(),
            expand_depth: 0,
            date_literal: ts.date_literal(),
            time_literal: ts.time_literal(),
            timestamp_literal: ts.timestamp_literal(),
            base_file: None,
        }
    }

    /// Override the UTC Unix timestamp (in seconds) backing `__DATE__`, `__TIME__`, and `__TIMESTAMP__`.
    pub fn set_source_date_epoch(&mut self, epoch_secs: u64) {
        let ts = UtcCivilTimestamp::from_unix_seconds(epoch_secs);
        self.date_literal = ts.date_literal();
        self.time_literal = ts.time_literal();
        self.timestamp_literal = ts.timestamp_literal();
    }

    /// Set the root translation unit filename reported by `__BASE_FILE__`.
    pub fn set_base_file<S: Into<String>>(&mut self, base_file: S) {
        self.base_file = Some(base_file.into());
    }

    /// Return the effective integer value of `__STDC_VERSION__` in the active macro table, if
    /// defined as a non-negative integer constant expression (e.g. `202311L` -> `Some(202311)`).
    pub fn active_stdc_version(&self) -> Option<u64> {
        let def = self.macros.get("__STDC_VERSION__")?;
        if !matches!(def.kind, MacroKind::ObjectLike) || def.body.is_empty() {
            return None;
        }
        if def.body.len() == 1
            && let PpTokenKind::PpNumber(ref num) = def.body[0].kind
        {
            let val = parse_int_literal(num).ok()?;
            return (val.is_unsigned || val.as_i64() >= 0).then_some(val.bits);
        }
        let mut toks = def.body.clone();
        for _ in 0..8 {
            let mut changed = false;
            let mut next = Vec::with_capacity(toks.len());
            for t in toks {
                if let Some(id) = t.as_ident()
                    && id != "__STDC_VERSION__"
                    && let Some(m) = self.macros.get(id)
                    && matches!(m.kind, MacroKind::ObjectLike)
                {
                    next.extend(m.body.iter().cloned());
                    changed = true;
                } else {
                    next.push(t);
                }
            }
            toks = next;
            if !changed {
                break;
            }
        }
        let env = IfEvalEnv::new(PreprocTarget::X86_64Linux, LangMode::C11);
        let val = eval_if_tokens(&toks, env).ok()?;
        (val.is_unsigned || val.as_i64() >= 0).then_some(val.bits)
    }

    /// Check whether `name` is defined (including special builtin macros & `#if` operators).
    pub fn is_defined(&self, name: &str) -> bool {
        if self.macros.contains_key(name) {
            return true;
        }
        if name.as_bytes().first() != Some(&b'_') {
            return false;
        }
        matches!(
            name,
            "__FILE__"
                | "__LINE__"
                | "__COUNTER__"
                | "__DATE__"
                | "__TIME__"
                | "__TIMESTAMP__"
                | "__BASE_FILE__"
                | "__has_include"
                | "__has_include_next"
                | "__has_builtin"
        ) || attribute_probe(name, self.lang).is_some()
    }

    #[inline]
    fn charge_tokens(&mut self, n: usize, file: &str, line: u32) -> Result<(), PreprocError> {
        self.expanded_token_budget_used = self.expanded_token_budget_used.saturating_add(n);
        if self.expanded_token_budget_used > MAX_EXPANSION_TOKENS {
            return Err(PreprocError::ExpansionLimitExceeded {
                file: file.to_string(),
                line,
                max: MAX_EXPANSION_TOKENS,
            });
        }
        Ok(())
    }

    #[inline]
    fn effective_line(phys_line: u32, line_delta: i64) -> u32 {
        ((phys_line as i64) + line_delta).clamp(1, i64::from(u32::MAX)) as u32
    }

    /// Define a macro, emitting a non-fatal warning on non-benign redefinition.
    pub fn define_macro(&mut self, def: MacroDef, warn_file: &str, warn_line: u32) {
        if let Some(existing) = self.macros.get(&def.name)
            && !def.is_benign_redefinition_of(existing)
        {
            self.warnings.push(PreprocWarning {
                file: warn_file.to_string(),
                line: warn_line,
                kind: WarningKind::MacroRedefined,
                message: format!(
                    "`{}` redefined (previous definition at {}:{})",
                    def.name, existing.def_file, existing.def_line
                ),
            });
        }
        self.macros.insert(def.name.clone(), def);
    }

    pub fn undef_macro(&mut self, name: &str) {
        self.macros.remove(name);
    }

    /// Expand a sequence of tokens to fixed point per C11 §6.10.3.4.
    ///
    /// Recursion prevention follows the active-expansion-stack model of GCC `libcpp` and Clang:
    /// a macro is disabled only while its own replacement list is being rescanned, and an
    /// identifier token is painted (permanently exempt from replacement) only when it is met
    /// while the macro it names is disabled. Unrelated tokens of the replacement list are never
    /// painted, so deferred-recursion idioms (`DEFER` / `EVAL` in Boost.PP, Cloak, CUTLASS)
    /// behave exactly as under `gcc -E`.
    pub fn expand_tokens(
        &mut self,
        input: &[PpToken],
        ctx: &mut ExpandContext<'_>,
    ) -> Result<Vec<PpToken>, PreprocError> {
        let mut output = Vec::with_capacity(input.len());
        self.expand_tokens_into(input, ctx, |tok| output.push(tok))?;
        Ok(output)
    }

    /// Emit in order without constructing an intermediate vector. The TU sink stamps
    /// provenance; nested argument expansions keep physical lines until the final emit.
    pub(crate) fn expand_tokens_into(
        &mut self,
        input: &[PpToken],
        ctx: &mut ExpandContext<'_>,
        mut emit: impl FnMut(PpToken),
    ) -> Result<(), PreprocError> {
        let outermost = self.expand_depth == 0;
        self.expand_depth += 1;
        // A pragma in a macro argument can acquire its follower only after substitution.
        let mut after_pragma = false;
        let result = self.expand_token_queue(input, ctx, &mut |mut tok| {
            tok.starts_line |= after_pragma && !tok.pragma_line;
            after_pragma = tok.pragma_line;
            emit(tok);
        });
        self.expand_depth -= 1;
        if outermost {
            // Every marker is consumed on success; an error may leave some behind.
            self.active_macros.clear();
        }
        result
    }

    /// Pop the next token, retiring any end-of-expansion markers in front of it.
    #[inline]
    fn pop_token<'a>(&mut self, queue: &mut TokenQueue<'a>) -> Option<Cow<'a, PpToken>> {
        let mut tok = loop {
            if queue.overlay.is_empty() {
                let tok = queue.input.get(queue.input_pos)?;
                queue.input_pos += 1;
                break Cow::Borrowed(tok);
            }
            match queue.overlay.pop_front()? {
                WorkItem::Tok(tok) => break Cow::Owned(tok),
                WorkItem::EndExpansion(name) => {
                    self.active_macros.remove(&name);
                }
            }
        };
        if queue.carry_space || queue.carry_newline {
            let next = tok.to_mut();
            next.leading_space |= std::mem::take(&mut queue.carry_space);
            next.starts_line |= std::mem::take(&mut queue.carry_newline);
        }
        Some(tok)
    }

    /// Look for an opening parenthesis past any end-of-expansion markers. This
    /// re-enables the enclosing macros even when the `(` comes from the input slice.
    fn next_is_lparen(&mut self, queue: &mut TokenQueue<'_>) -> bool {
        while let Some(WorkItem::EndExpansion(name)) = queue.overlay.front() {
            self.active_macros.remove(name);
            queue.overlay.pop_front();
        }
        match queue.overlay.front() {
            Some(WorkItem::Tok(tok)) => tok.is_punct("("),
            _ => queue
                .input
                .get(queue.input_pos)
                .is_some_and(|tok| tok.is_punct("(")),
        }
    }

    /// Paint `tok` if it is an identifier naming a macro that is currently being rescanned.
    fn paint_if_active(&self, tok: &mut PpToken) {
        if let Some(id) = tok.as_ident()
            && let Some(name) = self.active_macros.get(id)
        {
            tok.hide_set = tok.hide_set.with_inserted(name);
        }
    }

    /// Push a macro's substituted replacement list (followed by its end-of-expansion marker)
    /// onto the front of `queue` and disable the macro until the marker is reached.
    fn push_expansion(
        &mut self,
        queue: &mut TokenQueue<'_>,
        name_tok: &PpToken,
        def_name: &Arc<str>,
        substituted: Vec<PpToken>,
    ) {
        if substituted.is_empty() {
            // Preserve leading space/newline onto the next token when macro expands to empty!
            queue.carry_space |= name_tok.leading_space;
            queue.carry_newline |= name_tok.starts_line;
            return;
        }
        queue
            .overlay
            .push_front(WorkItem::EndExpansion(Arc::clone(def_name)));
        for (i, mut st) in substituted.into_iter().enumerate().rev() {
            st.line = name_tok.line;
            st.col = name_tok.col;
            if i == 0 {
                st.leading_space = name_tok.leading_space;
                // `|=`: a `#pragma` line produced by `_Pragma` in an argument keeps its own line.
                st.starts_line |= name_tok.starts_line;
            }
            queue.overlay.push_front(WorkItem::Tok(st));
        }
        self.active_macros.insert(Arc::clone(def_name));
    }

    /// Explicit definitions can override the date/time and base-file defaults,
    /// but not __FILE__, __LINE__ or __COUNTER__.
    fn dynamic_builtin(
        &mut self,
        ident: &str,
        file: &str,
        line: u32,
    ) -> Result<Option<PpTokenKind>, PreprocError> {
        let kind = match ident {
            "__FILE__" => PpTokenKind::StringLit(make_c_string_literal(file)),
            "__LINE__" => PpTokenKind::PpNumber(line.to_string()),
            "__COUNTER__" => PpTokenKind::PpNumber(self.counter.to_string()),
            "__DATE__" if !self.macros.contains_key(ident) => {
                PpTokenKind::StringLit(self.date_literal.clone())
            }
            "__TIME__" if !self.macros.contains_key(ident) => {
                PpTokenKind::StringLit(self.time_literal.clone())
            }
            "__TIMESTAMP__" if !self.macros.contains_key(ident) => {
                PpTokenKind::StringLit(self.timestamp_literal.clone())
            }
            "__BASE_FILE__" if !self.macros.contains_key(ident) => {
                let base = self.base_file.as_deref().unwrap_or(file);
                PpTokenKind::StringLit(make_c_string_literal(base))
            }
            _ => return Ok(None),
        };
        self.charge_tokens(1, file, line)?;
        if ident == "__COUNTER__" {
            self.counter += 1;
        }
        Ok(Some(kind))
    }

    fn expand_token_queue(
        &mut self,
        input: &[PpToken],
        ctx: &mut ExpandContext<'_>,
        emit: &mut impl FnMut(PpToken),
    ) -> Result<(), PreprocError> {
        let mut queue = TokenQueue {
            input,
            input_pos: 0,
            overlay: VecDeque::new(),
            carry_space: false,
            carry_newline: false,
        };

        while let Some(tok) = self.pop_token(&mut queue) {
            // Already-emitted pragma lines and non-identifiers pass straight through.
            let Some(ident) = tok.as_ident().filter(|_| !tok.pragma_line) else {
                emit(tok.into_owned());
                continue;
            };
            let builtin =
                |kind| PpToken::new_at(kind, tok.leading_space, tok.starts_line, tok.line, tok.col);

            // In `#if` / `#elif` expressions, evaluate operators before expanding operands.
            if ctx.in_if_expr {
                let line = Self::effective_line(tok.line, ctx.line_delta);
                let value = match ident {
                    "defined" => {
                        Some(self.consume_defined_operand(&mut queue, ctx.logical_file, line)?)
                    }
                    "__has_include" | "__has_include_next" => {
                        Some(self.consume_has_include_operand(
                            &mut queue,
                            ident == "__has_include_next",
                            ctx,
                            line,
                        )?)
                    }
                    "__has_builtin" => {
                        Some(self.consume_has_builtin_operand(&mut queue, ctx, line)?)
                    }
                    _ => None,
                };
                if let Some(value) = value {
                    emit(builtin(PpTokenKind::PpNumber(
                        if value { "1" } else { "0" }.into(),
                    )));
                    continue;
                }
            }

            // Outside controlling expressions all special names start with `_`.
            if ident.as_bytes().first() == Some(&b'_') {
                let line = Self::effective_line(tok.line, ctx.line_delta);
                // C23 §6.10.2p11 reserves __has_c_attribute for conditional inclusion.
                // In GNU modes allow ordinary calls too, as GCC and Clang do.
                if ident == "__has_c_attribute" && self.strict_c23 && !ctx.in_if_expr {
                    return Err(PreprocError::InvalidDirective {
                        file: ctx.logical_file.to_string(),
                        line,
                        message: "`__has_c_attribute` outside a conditional directive".to_string(),
                    });
                }
                if let Some(probe) = attribute_probe(ident, self.lang)
                    && (ctx.in_if_expr || self.next_is_lparen(&mut queue))
                {
                    let value =
                        self.consume_has_attribute_operand(&mut queue, ident, probe, ctx, line)?;
                    // Standard feature-test values are `long` literals; plain yes/no stay `1` / `0`.
                    let spelled = if value > 1 {
                        format!("{value}L")
                    } else {
                        value.to_string()
                    };
                    emit(builtin(PpTokenKind::PpNumber(spelled)));
                    continue;
                }

                if ident == "_Pragma" && self.next_is_lparen(&mut queue) {
                    self.execute_pragma_operator(&mut queue, &tok, ctx, line, emit)?;
                    continue;
                }

                if !tok.is_painted(ident)
                    && let Some(kind) = self.dynamic_builtin(ident, ctx.logical_file, line)?
                {
                    emit(builtin(kind));
                    continue;
                }
            }

            let Some(def) = self.macros.get(ident) else {
                emit(tok.into_owned());
                continue;
            };
            // C11 §6.10.3.4p2 blue paint: a painted identifier is never replaced again.
            if tok.is_painted(ident) {
                emit(tok.into_owned());
                continue;
            }
            if self.active_macros.contains(ident) {
                let mut tok = tok.into_owned();
                tok.hide_set = tok.hide_set.with_inserted(&def.name_arc);
                emit(tok);
                continue;
            }

            let eff_line = Self::effective_line(tok.line, ctx.line_delta);
            let def = def.clone();
            match &def.kind {
                MacroKind::ObjectLike => {
                    let substituted = self.substitute_body(
                        &def.body,
                        None,
                        ctx,
                        tok.line,
                        eff_line,
                    )?;
                    self.charge_tokens(substituted.len().max(1), ctx.logical_file, eff_line)?;
                    self.push_expansion(&mut queue, &tok, &def.name_arc, substituted);
                }
                MacroKind::FunctionLike {
                    params,
                    variadic_param,
                } => {
                    // Function-like macro only triggers if the next token (across any
                    // whitespace/newlines, and past the end of enclosing expansions) is `(`.
                    if !self.next_is_lparen(&mut queue) {
                        emit(tok.into_owned());
                        continue;
                    }

                    let (raw_args, va_raw) = self.collect_macro_args(
                        &mut queue,
                        &def.name,
                        params.len(),
                        variadic_param.is_some(),
                        ctx.logical_file,
                        eff_line,
                    )?;

                    // Pre-expand only parameters that are actually referenced in non-`#`, non-`##` positions
                    // (or `__VA_OPT__` which inspects expanded variadic tokens per C++20 `[cpp.replace]`).
                    // The macro itself is not yet disabled here, so `F(F(1))` expands both calls.
                    let mut pre_expanded_fixed: Vec<Option<Vec<PpToken>>> =
                        vec![None; raw_args.len()];
                    for (p_idx, p_name) in params.iter().enumerate() {
                        if body_needs_expanded_param(&def.body, p_name) {
                            pre_expanded_fixed[p_idx] =
                                Some(self.expand_tokens(&raw_args[p_idx], ctx)?);
                        }
                    }
                    let expanded_va = if let Some(va_name) = variadic_param.as_deref() {
                        if body_needs_expanded_va(&def.body, va_name) {
                            Some(self.expand_tokens(&va_raw, ctx)?)
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    let fn_env = FnSubstEnv {
                        params,
                        raw_fixed: &raw_args,
                        exp_fixed: &pre_expanded_fixed,
                        variadic_param: variadic_param.as_deref(),
                        raw_va: &va_raw,
                        exp_va: expanded_va.as_deref(),
                    };

                    let substituted = self.substitute_body(
                        &def.body,
                        Some(&fn_env),
                        ctx,
                        tok.line,
                        eff_line,
                    )?;
                    self.charge_tokens(substituted.len().max(1), ctx.logical_file, eff_line)?;
                    self.push_expansion(&mut queue, &tok, &def.name_arc, substituted);
                }
            }
        }

        Ok(())
    }

    /// Collect the balanced operand tokens of `OP ( ... )` (the `(` is at the queue front),
    /// excluding the outer parentheses. Returns `None` when the closing `)` is missing.
    fn collect_paren_operand(&mut self, queue: &mut TokenQueue<'_>) -> Option<Vec<PpToken>> {
        let lp = self.pop_token(queue)?;
        debug_assert!(lp.is_punct("("));
        let mut depth = 1usize;
        let mut inner = Vec::new();
        while let Some(t) = self.pop_token(queue) {
            let mut t = t.into_owned();
            if !t.pragma_line {
                if t.is_punct("(") {
                    depth += 1;
                } else if t.is_punct(")") {
                    depth -= 1;
                    if depth == 0 {
                        return Some(inner);
                    }
                }
                self.paint_if_active(&mut t);
            }
            inner.push(t);
        }
        None
    }

    /// C11 §6.10.9 / C++ `[cpp.pragma.op]`: `_Pragma ( string-literal )`.
    ///
    /// Like GCC and Clang, the operand is macro-expanded first, so
    /// `#define P(x) _Pragma(STR(x))` works. The destringized text is emitted as a `#pragma`
    /// directive on a logical line of its own.
    fn execute_pragma_operator(
        &mut self,
        queue: &mut TokenQueue<'_>,
        pragma_tok: &PpToken,
        ctx: &mut ExpandContext<'_>,
        eff_line: u32,
        emit: &mut impl FnMut(PpToken),
    ) -> Result<(), PreprocError> {
        let pragma_err = |file: &str, message: String| PreprocError::MacroInvocationError {
            file: file.to_string(),
            line: eff_line,
            macro_name: "_Pragma".to_string(),
            message,
        };

        let Some(operand) = self.collect_paren_operand(queue) else {
            return Err(pragma_err(
                ctx.logical_file,
                "missing closing `)` in `_Pragma(...)`".to_string(),
            ));
        };
        let expanded = self.expand_tokens(&operand, ctx)?;
        if expanded.is_empty() {
            return Err(pragma_err(
                ctx.logical_file,
                "expected string literal inside `_Pragma(...)`".to_string(),
            ));
        }

        // Adjacent string literals concatenate (translation phase 6) before destringizing.
        let mut pragma_text = String::new();
        for piece in &expanded {
            let destr = match &piece.kind {
                PpTokenKind::StringLit(raw_lit) => destringize_pragma_literal(raw_lit),
                _ => None,
            };
            let Some(destr) = destr else {
                return Err(pragma_err(
                    ctx.logical_file,
                    format!(
                        "expected string literal inside `_Pragma(...)`, found `{}`",
                        piece.spelling()
                    ),
                ));
            };
            pragma_text.push_str(&destr);
        }

        let pragma_toks = lex_tokens_from_str(&pragma_text, ctx.logical_file)?;
        if pragma_toks.len() == 1 && pragma_toks[0].as_ident() == Some("once") {
            (ctx.on_pragma_once)();
        } else if !ctx.in_if_expr && !pragma_toks.is_empty() {
            // Emit `#pragma <tokens>` on its own line in preprocessed output.
            let mut hash_tok = PpToken::new_at(
                PpTokenKind::Punct("#".to_string()),
                false,
                true,
                pragma_tok.line,
                pragma_tok.col,
            );
            hash_tok.pragma_line = true;
            emit(hash_tok);
            let mut kw_tok = PpToken::new_at(
                PpTokenKind::Ident("pragma".to_string()),
                false,
                false,
                pragma_tok.line,
                pragma_tok.col,
            );
            kw_tok.pragma_line = true;
            emit(kw_tok);
            for (idx, mut pt) in pragma_toks.into_iter().enumerate() {
                if idx == 0 {
                    pt.leading_space = true;
                }
                pt.starts_line = false;
                pt.line = pragma_tok.line;
                pt.col = pragma_tok.col;
                pt.pragma_line = true;
                emit(pt);
            }
            queue.carry_newline = true;
        }
        Ok(())
    }

    fn consume_defined_operand(
        &mut self,
        queue: &mut TokenQueue<'_>,
        file: &str,
        line: u32,
    ) -> Result<bool, PreprocError> {
        let Some(first) = self.pop_token(queue) else {
            return Err(PreprocError::InvalidDirective {
                file: file.to_string(),
                line,
                message: "expected identifier or `(identifier)` after `defined`".to_string(),
            });
        };
        if first.is_punct("(") {
            let Some(id_tok) = self.pop_token(queue) else {
                return Err(PreprocError::InvalidDirective {
                    file: file.to_string(),
                    line,
                    message: "expected identifier inside `defined(...)`".to_string(),
                });
            };
            let Some(id) = id_tok.as_ident() else {
                return Err(PreprocError::InvalidDirective {
                    file: file.to_string(),
                    line,
                    message: format!(
                        "expected identifier inside `defined(...)`, found `{}`",
                        id_tok.spelling()
                    ),
                });
            };
            let Some(rparen) = self.pop_token(queue) else {
                return Err(PreprocError::InvalidDirective {
                    file: file.to_string(),
                    line,
                    message: "missing closing `)` after `defined(ID`".to_string(),
                });
            };
            if !rparen.is_punct(")") {
                return Err(PreprocError::InvalidDirective {
                    file: file.to_string(),
                    line,
                    message: "expected `)` after `defined(ID`".to_string(),
                });
            }
            Ok(self.is_defined(id))
        } else if let Some(id) = first.as_ident() {
            Ok(self.is_defined(id))
        } else {
            Err(PreprocError::InvalidDirective {
                file: file.to_string(),
                line,
                message: format!(
                    "expected identifier after `defined`, found `{}`",
                    first.spelling()
                ),
            })
        }
    }

    fn consume_has_include_operand(
        &mut self,
        queue: &mut TokenQueue<'_>,
        is_next: bool,
        ctx: &mut ExpandContext<'_>,
        line: u32,
    ) -> Result<bool, PreprocError> {
        let op_name = if is_next {
            "__has_include_next"
        } else {
            "__has_include"
        };
        if !self.next_is_lparen(queue) {
            return Err(PreprocError::InvalidDirective {
                file: ctx.logical_file.to_string(),
                line,
                message: format!("expected `(` after `{op_name}`"),
            });
        }

        // Collect balanced tokens inside `(...)`.
        let Some(inner) = self.collect_paren_operand(queue) else {
            return Err(PreprocError::InvalidDirective {
                file: ctx.logical_file.to_string(),
                line,
                message: format!("unterminated `{op_name}(...)`"),
            });
        };

        let spec = if inner.first().is_some_and(|t| t.is_punct("<"))
            && inner.last().is_some_and(|t| t.is_punct(">"))
            && inner.len() >= 2
        {
            IncludeHeaderSpec::Angled(reconstruct_header_tokens(&inner[1..inner.len() - 1]))
        } else if inner.len() == 1
            && let PpTokenKind::StringLit(ref s) = inner[0].kind
        {
            let unquoted = unquote_string_lit(s).ok_or_else(|| PreprocError::InvalidDirective {
                file: ctx.logical_file.to_string(),
                line,
                message: format!("invalid string literal `{s}` in `{op_name}`"),
            })?;
            IncludeHeaderSpec::Quoted(unquoted)
        } else {
            // Macro-expand argument per C++17 `[cpp.cond]`.
            let expanded = self.expand_tokens(&inner, ctx)?;
            extract_header_spec_from_expanded(&expanded, ctx.logical_file, line)?
        };

        Ok((ctx.has_include)(&spec, is_next))
    }

    fn consume_has_builtin_operand(
        &mut self,
        queue: &mut TokenQueue<'_>,
        ctx: &mut ExpandContext<'_>,
        line: u32,
    ) -> Result<bool, PreprocError> {
        if !self.next_is_lparen(queue) {
            return Err(PreprocError::InvalidDirective {
                file: ctx.logical_file.to_string(),
                line,
                message: "expected `(` after `__has_builtin`".to_string(),
            });
        }
        let inner = self.collect_paren_operand(queue).unwrap_or_default();
        if inner.is_empty() {
            return Err(PreprocError::InvalidDirective {
                file: ctx.logical_file.to_string(),
                line,
                message: "expected builtin identifier inside `__has_builtin(...)`".to_string(),
            });
        }
        if inner.len() == 1
            && let Some(direct_name) = inner[0].as_ident()
            && is_known_builtin(direct_name)
        {
            return Ok(true);
        }
        let expanded = self.expand_tokens(&inner, ctx)?;
        if expanded.len() != 1 {
            return Err(PreprocError::InvalidDirective {
                file: ctx.logical_file.to_string(),
                line,
                message: "expected single identifier inside `__has_builtin(...)`".to_string(),
            });
        }
        let Some(name) = expanded[0].as_ident() else {
            return Err(PreprocError::InvalidDirective {
                file: ctx.logical_file.to_string(),
                line,
                message: "expected identifier inside `__has_builtin(...)`".to_string(),
            });
        };
        Ok(is_known_builtin(name))
    }

    /// Evaluate the C, C++, or GNU attribute probe named by `op_name`.
    ///
    /// The operand is macro-expanded first (as GCC and Clang do) and must then be `name` or
    /// `scope::name`.
    fn consume_has_attribute_operand(
        &mut self,
        queue: &mut TokenQueue<'_>,
        op_name: &str,
        probe: AttributeProbe,
        ctx: &mut ExpandContext<'_>,
        line: u32,
    ) -> Result<u32, PreprocError> {
        let invalid = |file: &str, message: String| PreprocError::InvalidDirective {
            file: file.to_string(),
            line,
            message,
        };
        if !self.next_is_lparen(queue) {
            return Err(invalid(
                ctx.logical_file,
                format!("expected `(` after `{op_name}`"),
            ));
        }
        let Some(inner) = self.collect_paren_operand(queue) else {
            return Err(invalid(
                ctx.logical_file,
                format!("unterminated `{op_name}(...)`"),
            ));
        };
        // This is an attribute token, not another controlling expression. In
        // particular, `vendor::defined` contains a name, not a unary operator.
        let mut operand_ctx = ExpandContext {
            logical_file: ctx.logical_file,
            line_delta: ctx.line_delta,
            in_if_expr: false,
            on_pragma_once: ctx.on_pragma_once,
            has_include: ctx.has_include,
        };
        let expanded = self.expand_tokens(&inner, &mut operand_ctx)?;

        let (scope, name) = match expanded.as_slice() {
            [name] => (None, name.as_ident()),
            [scope, sep, name] if sep.is_punct("::") => (scope.as_ident(), name.as_ident()),
            _ => (None, None),
        };
        let scope_ok = expanded.len() != 3 || scope.is_some();
        let Some(name) = name.filter(|_| scope_ok) else {
            return Err(invalid(
                ctx.logical_file,
                format!("expected attribute name (`name` or `scope::name`) inside `{op_name}(...)`"),
            ));
        };

        Ok(probe(scope, name))
    }

    /// Collect raw arguments of a function-like macro invocation starting at `(` on `queue`.
    ///
    /// Reading past an end-of-expansion marker re-enables that macro; an identifier naming a
    /// macro that is still disabled at the point it is read is painted, as in GCC `collect_args`.
    fn collect_macro_args(
        &mut self,
        queue: &mut TokenQueue<'_>,
        macro_name: &str,
        num_fixed: usize,
        is_variadic: bool,
        file: &str,
        line: u32,
    ) -> Result<(Vec<Vec<PpToken>>, Vec<PpToken>), PreprocError> {
        let lp = self.pop_token(queue).expect("checked `(` at queue front");
        debug_assert!(lp.is_punct("("));

        let mut raw_comma_split: Vec<Vec<PpToken>> = Vec::new();
        let mut curr_arg: Vec<PpToken> = Vec::new();
        let mut depth = 1usize;
        let mut closed = false;

        while let Some(t) = self.pop_token(queue) {
            let mut t = t.into_owned();
            // Normalize newlines inside macro arguments into horizontal spaces (an emitted
            // `#pragma` line keeps its own line).
            if t.starts_line && !t.pragma_line {
                t.leading_space = true;
                t.starts_line = false;
            }
            if t.pragma_line {
                curr_arg.push(t);
            } else if t.is_punct("(") {
                depth += 1;
                curr_arg.push(t);
            } else if t.is_punct(")") {
                depth -= 1;
                if depth == 0 {
                    closed = true;
                    break;
                }
                curr_arg.push(t);
            } else if depth == 1 && t.is_punct(",") {
                if let Some(f) = curr_arg.first_mut() {
                    f.leading_space = false;
                }
                raw_comma_split.push(std::mem::take(&mut curr_arg));
            } else {
                self.paint_if_active(&mut t);
                curr_arg.push(t);
            }
        }

        if !closed {
            return Err(PreprocError::MacroInvocationError {
                file: file.to_string(),
                line,
                macro_name: macro_name.to_string(),
                message: "unterminated function-like macro invocation (missing `)`)".to_string(),
            });
        }

        if let Some(f) = curr_arg.first_mut() {
            f.leading_space = false;
        }
        raw_comma_split.push(curr_arg);

        // Reconcile comma-split slots against `(num_fixed, is_variadic)`.
        if !is_variadic {
            if num_fixed == 0 {
                if raw_comma_split.len() == 1 && raw_comma_split[0].is_empty() {
                    return Ok((Vec::new(), Vec::new()));
                }
                return Err(PreprocError::MacroInvocationError {
                    file: file.to_string(),
                    line,
                    macro_name: macro_name.to_string(),
                    message: format!(
                        "expected 0 arguments, found {}",
                        raw_comma_split.len()
                    ),
                });
            }
            if raw_comma_split.len() != num_fixed {
                return Err(PreprocError::MacroInvocationError {
                    file: file.to_string(),
                    line,
                    macro_name: macro_name.to_string(),
                    message: format!(
                        "expected {num_fixed} arguments, found {}",
                        raw_comma_split.len()
                    ),
                });
            }
            Ok((raw_comma_split, Vec::new()))
        } else {
            // Variadic macro (`...` or `args...`).
            if num_fixed == 0 {
                if raw_comma_split.len() == 1 && raw_comma_split[0].is_empty() {
                    return Ok((Vec::new(), Vec::new()));
                }
                let joined_va = join_variadic_slots(&raw_comma_split, line);
                Ok((Vec::new(), joined_va))
            } else {
                // In GNU C / C++20 / CUDA, calling `LOG(fmt)` with `num_fixed` args (omitting `, ...`)
                // is legal and binds `va_raw = []`!
                if raw_comma_split.len() < num_fixed {
                    return Err(PreprocError::MacroInvocationError {
                        file: file.to_string(),
                        line,
                        macro_name: macro_name.to_string(),
                        message: format!(
                            "expected at least {num_fixed} arguments, found {}",
                            raw_comma_split.len()
                        ),
                    });
                }
                let fixed = raw_comma_split[..num_fixed].to_vec();
                let va = if raw_comma_split.len() == num_fixed {
                    Vec::new()
                } else {
                    join_variadic_slots(&raw_comma_split[num_fixed..], line)
                };
                Ok((fixed, va))
            }
        }
    }

    fn substitute_body(
        &mut self,
        body: &[PpToken],
        fn_env: Option<&FnSubstEnv<'_>>,
        ctx: &ExpandContext<'_>,
        call_phys_line: u32,
        eff_line: u32,
    ) -> Result<Vec<PpToken>, PreprocError> {
        let mut items: Vec<SubstItem> = Vec::with_capacity(body.len());
        let mut carry_space = false;
        let mut i = 0usize;

        while i < body.len() {
            let mut tok_space = body[i].leading_space || carry_space;
            carry_space = false;
            let tok = &body[i];

            // 1. GNU comma elision: `, ## <va_param>`!
            if let Some(env) = fn_env
                && let Some(va_name) = env.variadic_param
                && tok.is_punct(",")
                && i + 2 < body.len()
                && body[i + 1].is_punct("##")
                && body[i + 2].as_ident() == Some(va_name)
            {
                if env.raw_va.is_empty() {
                    // Elide `,`, `##`, and `__VA_ARGS__` completely!
                    i += 3;
                    continue;
                } else {
                    // Keep `,` as a normal comma token followed by expanded variadic tokens.
                    let mut comma_tok = tok.clone();
                    comma_tok.leading_space = tok_space;
                    items.push(SubstItem::Tok(comma_tok));
                    let va_toks = env.exp_va.unwrap_or(env.raw_va);
                    for (idx, mut vt) in va_toks.iter().cloned().enumerate() {
                        if idx == 0 {
                            vt.leading_space = body[i + 2].leading_space;
                        }
                        items.push(SubstItem::Tok(vt));
                    }
                    i += 3;
                    continue;
                }
            }

            // 2. `#param` or `#__VA_OPT__(...)` stringification (in function-like macros).
            if let Some(env) = fn_env
                && tok.is_punct("#")
                && let Some(next) = body.get(i + 1)
            {
                if next.as_ident() == Some("__VA_OPT__") && env.variadic_param.is_some() {
                    let (va_opt_inner, next_idx) =
                        parse_va_opt_slice(body, i + 1, ctx.logical_file, eff_line)?;
                    let va_nonempty = !env.exp_va.unwrap_or(env.raw_va).is_empty();
                    let inner_toks = if va_nonempty {
                        self.substitute_body(va_opt_inner, Some(env), ctx, call_phys_line, eff_line)?
                    } else {
                        Vec::new()
                    };
                    items.push(SubstItem::Tok(stringify_tokens(
                        &inner_toks,
                        call_phys_line,
                        tok_space,
                    )));
                    i = next_idx;
                    continue;
                } else if let Some(pname) = next.as_ident()
                    && let Some(raw_slice) = env.lookup_raw(pname)
                {
                    items.push(SubstItem::Tok(stringify_tokens(
                        raw_slice,
                        call_phys_line,
                        tok_space,
                    )));
                    i += 2;
                    continue;
                }
            }

            // 3. `##` token-paste operator.
            if tok.is_punct("##") {
                items.push(SubstItem::PasteOp);
                i += 1;
                continue;
            }

            let prev_is_paste = i > 0 && body[i - 1].is_punct("##");

            // 4. C++20 `__VA_OPT__(...)` inside variadic macros.
            if let Some(env) = fn_env
                && env.variadic_param.is_some()
                && tok.as_ident() == Some("__VA_OPT__")
            {
                let (va_opt_inner, next_idx) =
                    parse_va_opt_slice(body, i, ctx.logical_file, eff_line)?;
                let next_is_paste = body.get(next_idx).is_some_and(|t| t.is_punct("##"));
                let adj_paste = prev_is_paste || next_is_paste;

                let va_nonempty = !env.exp_va.unwrap_or(env.raw_va).is_empty();
                let inner_toks = if va_nonempty {
                    self.substitute_body(va_opt_inner, Some(env), ctx, call_phys_line, eff_line)?
                } else {
                    Vec::new()
                };

                if inner_toks.is_empty() {
                    if adj_paste {
                        items.push(SubstItem::Placemarker {
                            leading_space: tok_space,
                            line: call_phys_line,
                        });
                    } else if tok_space {
                        carry_space = true;
                    }
                } else {
                    for (idx, mut it) in inner_toks.into_iter().enumerate() {
                        if idx == 0 {
                            it.leading_space = tok_space;
                        }
                        items.push(SubstItem::Tok(it));
                    }
                }
                i = next_idx;
                continue;
            }

            // 5. Macro parameter substitution.
            if let Some(env) = fn_env
                && let Some(pname) = tok.as_ident()
                && let Some(raw_slice) = env.lookup_raw(pname)
            {
                let next_is_paste = body.get(i + 1).is_some_and(|t| t.is_punct("##"));
                let adj_paste = prev_is_paste || next_is_paste;
                let chosen = if adj_paste {
                    raw_slice
                } else {
                    env.lookup_expanded(pname).unwrap_or(raw_slice)
                };

                if chosen.is_empty() {
                    if adj_paste {
                        items.push(SubstItem::Placemarker {
                            leading_space: tok_space,
                            line: call_phys_line,
                        });
                    } else if tok_space {
                        carry_space = true;
                    }
                } else {
                    for (idx, mut at) in chosen.iter().cloned().enumerate() {
                        if idx == 0 {
                            at.leading_space = tok_space;
                        }
                        items.push(SubstItem::Tok(at));
                    }
                }
                i += 1;
                continue;
            }

            // 6. Ordinary literal token from macro replacement list.
            let mut cloned = tok.clone();
            if prev_is_paste {
                tok_space = tok.leading_space;
            }
            cloned.leading_space = tok_space;
            items.push(SubstItem::Tok(cloned));
            i += 1;
        }

        // Evaluate `PasteOp`s left-to-right across `items`.
        self.evaluate_pastes(items, ctx.logical_file, eff_line)
    }

    fn evaluate_pastes(
        &mut self,
        items: Vec<SubstItem>,
        file: &str,
        eff_line: u32,
    ) -> Result<Vec<PpToken>, PreprocError> {
        let mut stack: Vec<SubstItem> = Vec::with_capacity(items.len());
        let mut iter = items.into_iter();

        while let Some(item) = iter.next() {
            if matches!(item, SubstItem::PasteOp) {
                let Some(lhs) = stack.pop() else {
                    continue;
                };
                let Some(rhs) = iter.next() else {
                    stack.push(lhs);
                    break;
                };

                match (lhs, rhs) {
                    (
                        SubstItem::Placemarker {
                            leading_space,
                            line,
                        },
                        SubstItem::Placemarker { .. },
                    ) => {
                        stack.push(SubstItem::Placemarker {
                            leading_space,
                            line,
                        });
                    }
                    (SubstItem::Tok(t), SubstItem::Placemarker { .. }) => {
                        stack.push(SubstItem::Tok(t));
                    }
                    (
                        SubstItem::Placemarker { leading_space, .. },
                        SubstItem::Tok(mut t),
                    ) => {
                        t.leading_space = leading_space;
                        stack.push(SubstItem::Tok(t));
                    }
                    (SubstItem::Tok(l), SubstItem::Tok(r)) => {
                        let combined_str = format!("{}{}", l.spelling(), r.spelling());
                        let valid_single = match lex_tokens_from_str(&combined_str, file) {
                            Ok(mut relexed)
                                if relexed.len() == 1 && relexed[0].spelling() == combined_str =>
                            {
                                relexed.pop()
                            }
                            _ => None,
                        };

                        if let Some(mut fused) = valid_single {
                            // A pasted token is a brand-new token: it carries no paint and is
                            // painted during rescan only if it names a macro disabled then.
                            fused.leading_space = l.leading_space;
                            fused.starts_line = l.starts_line;
                            fused.line = l.line;
                            fused.col = l.col;
                            stack.push(SubstItem::Tok(fused));
                        } else {
                            self.warnings.push(PreprocWarning {
                                file: file.to_string(),
                                line: eff_line,
                                kind: WarningKind::InvalidTokenPaste,
                                message: format!(
                                    "pasting `{}` and `{}` does not form a single valid preprocessing token",
                                    l.spelling(),
                                    r.spelling()
                                ),
                            });
                            // Keep the two original operand tokens separate (with zero intervening
                            // whitespace), preserving each operand's own blue-paint hide-set and
                            // location without Phase 3 comment stripping (`/*`, `//`) or errors.
                            let mut r_adj = r;
                            r_adj.leading_space = false;
                            r_adj.starts_line = false;
                            stack.push(SubstItem::Tok(l));
                            stack.push(SubstItem::Tok(r_adj));
                        }
                    }
                    (other_l, other_r) => {
                        stack.push(other_l);
                        stack.push(other_r);
                    }
                }
            } else {
                stack.push(item);
            }
        }

        let mut out = Vec::with_capacity(stack.len());
        for item in stack {
            if let SubstItem::Tok(t) = item {
                out.push(t);
            }
        }
        Ok(out)
    }
}

struct FnSubstEnv<'a> {
    params: &'a [String],
    raw_fixed: &'a [Vec<PpToken>],
    exp_fixed: &'a [Option<Vec<PpToken>>],
    variadic_param: Option<&'a str>,
    raw_va: &'a [PpToken],
    exp_va: Option<&'a [PpToken]>,
}

impl<'a> FnSubstEnv<'a> {
    fn lookup_raw(&self, name: &str) -> Option<&'a [PpToken]> {
        if self.variadic_param == Some(name) {
            return Some(self.raw_va);
        }
        let idx = self.params.iter().position(|p| p == name)?;
        Some(&self.raw_fixed[idx])
    }

    fn lookup_expanded(&self, name: &str) -> Option<&'a [PpToken]> {
        if self.variadic_param == Some(name) {
            return self.exp_va;
        }
        let idx = self.params.iter().position(|p| p == name)?;
        self.exp_fixed[idx].as_deref()
    }
}

fn body_needs_expanded_param(body: &[PpToken], param: &str) -> bool {
    for (i, tok) in body.iter().enumerate() {
        if tok.as_ident() == Some(param) {
            let after_hash = i > 0 && body[i - 1].is_punct("#");
            let before_paste = body.get(i + 1).is_some_and(|t| t.is_punct("##"));
            let after_paste = i > 0 && body[i - 1].is_punct("##");
            if !after_hash && !before_paste && !after_paste {
                return true;
            }
        }
    }
    false
}

fn body_needs_expanded_va(body: &[PpToken], va_name: &str) -> bool {
    for (i, tok) in body.iter().enumerate() {
        if tok.as_ident() == Some("__VA_OPT__") {
            return true;
        }
        if tok.as_ident() == Some(va_name) {
            // `, ## __VA_ARGS__` ALSO uses expanded variadic args when non-empty!
            if i >= 2 && body[i - 2].is_punct(",") && body[i - 1].is_punct("##") {
                return true;
            }
            let after_hash = i > 0 && body[i - 1].is_punct("#");
            let before_paste = body.get(i + 1).is_some_and(|t| t.is_punct("##"));
            let after_paste = i > 0 && body[i - 1].is_punct("##");
            if !after_hash && !before_paste && !after_paste {
                return true;
            }
        }
    }
    false
}

fn parse_va_opt_slice<'a>(
    body: &'a [PpToken],
    va_opt_idx: usize,
    file: &str,
    line: u32,
) -> Result<(&'a [PpToken], usize), PreprocError> {
    let Some(lp) = body.get(va_opt_idx + 1) else {
        return Err(PreprocError::MacroInvocationError {
            file: file.to_string(),
            line,
            macro_name: "__VA_OPT__".to_string(),
            message: "expected `(` after `__VA_OPT__`".to_string(),
        });
    };
    if !lp.is_punct("(") {
        return Err(PreprocError::MacroInvocationError {
            file: file.to_string(),
            line,
            macro_name: "__VA_OPT__".to_string(),
            message: "expected `(` after `__VA_OPT__`".to_string(),
        });
    }
    let start = va_opt_idx + 2;
    let mut idx = start;
    let mut depth = 1usize;
    while idx < body.len() {
        if body[idx].is_punct("(") {
            depth += 1;
        } else if body[idx].is_punct(")") {
            depth -= 1;
            if depth == 0 {
                return Ok((&body[start..idx], idx + 1));
            }
        }
        idx += 1;
    }
    Err(PreprocError::MacroInvocationError {
        file: file.to_string(),
        line,
        macro_name: "__VA_OPT__".to_string(),
        message: "unterminated `__VA_OPT__(...)`".to_string(),
    })
}

fn join_variadic_slots(slots: &[Vec<PpToken>], line: u32) -> Vec<PpToken> {
    let mut out = Vec::new();
    for (s_idx, slot) in slots.iter().enumerate() {
        if s_idx > 0 {
            out.push(PpToken::new(
                PpTokenKind::Punct(",".to_string()),
                false,
                false,
                line,
            ));
        }
        for (t_idx, mut tok) in slot.iter().cloned().enumerate() {
            if s_idx > 0 && t_idx == 0 {
                tok.leading_space = true;
            }
            out.push(tok);
        }
    }
    out
}

pub fn unquote_string_lit(s: &str) -> Option<String> {
    let inner = s.strip_prefix('"')?.strip_suffix('"')?;
    Some(inner.to_string())
}

pub fn reconstruct_header_tokens(tokens: &[PpToken]) -> String {
    let mut out = String::new();
    for (i, t) in tokens.iter().enumerate() {
        if i > 0 && t.leading_space {
            out.push(' ');
        }
        out.push_str(t.spelling());
    }
    out
}

pub fn extract_header_spec_from_expanded(
    expanded: &[PpToken],
    file: &str,
    line: u32,
) -> Result<IncludeHeaderSpec, PreprocError> {
    if expanded.len() == 1
        && let PpTokenKind::StringLit(ref s) = expanded[0].kind
        && let Some(unquoted) = unquote_string_lit(s)
    {
        return Ok(IncludeHeaderSpec::Quoted(unquoted));
    }
    if expanded.len() >= 3
        && expanded.first().is_some_and(|t| t.is_punct("<"))
        && expanded.last().is_some_and(|t| t.is_punct(">"))
    {
        return Ok(IncludeHeaderSpec::Angled(reconstruct_header_tokens(
            &expanded[1..expanded.len() - 1],
        )));
    }
    Err(PreprocError::InvalidDirective {
        file: file.to_string(),
        line,
        message: "computed `#include` did not expand to `\"header\"` or `<header>`".to_string(),
    })
}

/// Check whether emitting `prev` immediately adjacent to `curr` (with zero spaces) could
/// accidentally fuse them into a different token if re-lexed.
pub fn tokens_would_fuse(prev: &PpToken, curr: &PpToken) -> bool {
    let ps = prev.spelling();
    let cs = curr.spelling();
    let Some(p_last) = ps.bytes().last() else {
        return false;
    };
    let Some(c_first) = cs.bytes().next() else {
        return false;
    };

    // Multi-character digraph / C++ operator continuations depending on more than `p_last`:
    // - `%:` + `%:` would re-lex as the single digraph `%:%:`.
    // - `->` + `*` (or `*=`) would re-lex as C++ `->*`.
    // - `<=` + `>` (or `>=`, `>>`, `>>=`) would re-lex as C++20 `<=>`.
    if (ps == "%:" && cs.starts_with("%:"))
        || (ps == "->" && c_first == b'*')
        || (ps == "<=" && c_first == b'>')
        // Preserve distinct tokens even for implementations recognizing
        // all four bracket/brace digraphs (notably `<` followed by `::`).
        || matches!((ps, c_first), ("<", b':' | b'%') | (":" | "%", b'>'))
    {
        return true;
    }
    // Any `pp-number` (including one ending in an exponent sign such as `0x1p+` or `1e-`) greedily
    // absorbs trailing `[0-9A-Za-z_.]`, digit-separator `'`, or string/char quotes.
    if matches!(prev.kind, PpTokenKind::PpNumber(_))
        && (is_ident_continue(c_first) || c_first == b'.' || c_first == b'"' || c_first == b'\'')
    {
        return true;
    }
    // Two alphanumeric/ident/number tokens or `Ident` + literal quote (`L` + `"a"` -> `L"a"`).
    if (is_ident_continue(p_last) || p_last == b'.')
        && (is_ident_continue(c_first) || c_first == b'.' || c_first == b'"' || c_first == b'\'')
    {
        return true;
    }
    // Keep actual C++ user-defined literal suffixes intact, but don't
    // manufacture one by juxtaposing an expansion with an identifier or
    // the encoding prefix of the next string.
    if matches!(
        prev.kind,
        PpTokenKind::StringLit(_) | PpTokenKind::CharLit(_)
    ) && is_ident_start(c_first)
        && (!matches!(curr.kind, PpTokenKind::Ident(_))
            || prev.file_id != curr.file_id
            || prev.line != curr.line
            || prev.col.checked_add(ps.len() as u32) != Some(curr.col))
    {
        return true;
    }
    // Exponent sign fusion: `1e` + `+` -> `1e+`.
    if matches!(prev.kind, PpTokenKind::PpNumber(_))
        && matches!(p_last, b'e' | b'E' | b'p' | b'P')
        && matches!(c_first, b'+' | b'-')
    {
        return true;
    }
    // Multi-char punctuator or comment fusion (`/` + `*`, `/` + `/`, `-` + `-`, `+` + `+`, `<` + `<`, etc.).
    matches!(
        (p_last, c_first),
        (b'/', b'/' | b'*' | b'=')
            | (b'+', b'+' | b'=')
            | (b'-', b'-' | b'=' | b'>')
            | (b'<', b'<' | b'=')
            | (b'>', b'>' | b'=')
            | (b'=', b'=')
            | (b'!', b'=')
            | (b'&', b'&' | b'=')
            | (b'|', b'|' | b'=')
            | (b'*' | b'%' | b'^', b'=')
            | (b':', b':')
            | (b'.', b'.' | b'*')
            | (b'#', b'#')
            | (b'%', b':')
    )
}

/// Render an expanded preprocessing token stream into valid, token-fusion-safe C/C++/CUDA text.
pub fn render_tokens_to_text(tokens: &[PpToken]) -> String {
    if tokens.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(tokens.len() * 6);
    let mut prev: Option<&PpToken> = None;

    for tok in tokens {
        if let Some(p) = prev {
            // A `#pragma` line always ends at its last token, whatever the follower's flags say.
            if tok.starts_line || (p.pragma_line && !tok.pragma_line) {
                out.push('\n');
            } else if tok.leading_space || tokens_would_fuse(p, tok) {
                out.push(' ');
            }
        }
        out.push_str(tok.spelling());
        prev = Some(tok);
    }
    out.push('\n');
    out
}

/// Format a single [`MacroDef`] as a canonical GCC/Clang `-dM` `#define` line (without trailing `\n`).
pub fn format_macro_def_dm(def: &MacroDef) -> String {
    let mut out = String::with_capacity(def.name.len() + def.body.len() * 6 + 16);
    out.push_str("#define ");
    out.push_str(&def.name);

    if let MacroKind::FunctionLike {
        ref params,
        ref variadic_param,
    } = def.kind
    {
        out.push('(');
        for (idx, p) in params.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            out.push_str(p);
        }
        if let Some(va) = variadic_param.as_deref() {
            if !params.is_empty() {
                out.push_str(", ");
            }
            if va == "__VA_ARGS__" {
                out.push_str("...");
            } else {
                out.push_str(va);
                out.push_str("...");
            }
        }
        out.push(')');
    }

    if !def.body.is_empty() {
        out.push(' ');
        let mut prev: Option<&PpToken> = None;
        for tok in &def.body {
            if let Some(p) = prev
                && (tok.leading_space || tok.starts_line || tokens_would_fuse(p, tok))
            {
                out.push(' ');
            }
            out.push_str(tok.spelling());
            prev = Some(tok);
        }
    }

    out
}

/// Render a deterministic, lexicographically sorted `-dM` macro dump from a [`MacroTable`].
///
/// Sorting strictly by macro name ensures 100% deterministic `-dM` output independent of
/// `FxHashMap` bucket ordering or parallel header evaluation order.
pub fn dump_macros_dm(macros: &MacroTable) -> String {
    if macros.is_empty() {
        return String::new();
    }
    let mut defs: Vec<&MacroDef> = macros.values().collect();
    defs.sort_unstable_by(|a, b| a.name.cmp(&b.name));

    let mut out = String::with_capacity(defs.len() * 36);
    for def in defs {
        out.push_str(&format_macro_def_dm(def));
        out.push('\n');
    }
    out
}

//! Lexer for GNU `as` source: comment stripping, statement splitting and tokenization.
//!
//! Comment and separator rules follow GNU as for the two supported targets:
//! `/* */` and `//` everywhere, `#` to end of line on x86-64, `#` only as the first
//! non-blank character of a line on AArch64 (elsewhere it is the immediate prefix),
//! and both newline and `;` end a statement.

use crate::{Arch, Diagnostic};

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Tok {
    Ident(String),
    Int(u64),
    Float(f64),
    Str(Vec<u8>),
    /// Numeric local label reference: `1b` (false) / `1f` (true).
    Local(u32, bool),
    P(&'static str),
}

#[derive(Clone, Debug)]
pub(crate) struct Stmt {
    pub line: usize,
    pub toks: Vec<Tok>,
}

const PUNCT2: &[&str] = &["<<", ">>", "==", "!=", "<=", ">=", "&&", "||", "<>"];
const PUNCT1: &[&str] = &[
    "(", ")", "[", "]", "{", "}", ",", ":", "!", "#", "$", "%", "@", "+", "-", "*", "/", "~", "&",
    "|", "^", "<", ">", "=",
];

fn ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_' || c == b'.'
}

fn ident_cont(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'.' || c == b'$'
}

struct Lexer<'a> {
    s: &'a [u8],
    i: usize,
    line: usize,
    errs: Vec<Diagnostic>,
}

impl Lexer<'_> {
    fn err(&mut self, msg: impl Into<String>) {
        self.errs.push(Diagnostic { line: self.line, message: msg.into() });
    }

    fn peek(&self, k: usize) -> u8 {
        self.s.get(self.i + k).copied().unwrap_or(0)
    }

    fn escape(&mut self) -> u8 {
        // Called with `self.i` just past the backslash.
        let c = self.peek(0);
        self.i += 1;
        match c {
            b'n' => b'\n',
            b't' => b'\t',
            b'r' => b'\r',
            b'b' => 8,
            b'f' => 12,
            b'v' => 11,
            b'a' => 7,
            b'e' => 27,
            b'0'..=b'7' => {
                let mut v = (c - b'0') as u32;
                for _ in 0..2 {
                    let d = self.peek(0);
                    if !(b'0'..=b'7').contains(&d) {
                        break;
                    }
                    v = v * 8 + (d - b'0') as u32;
                    self.i += 1;
                }
                v as u8
            }
            b'x' | b'X' => {
                let mut v = 0u32;
                while self.peek(0).is_ascii_hexdigit() {
                    v = (v << 4) | (self.peek(0) as char).to_digit(16).unwrap_or(0);
                    self.i += 1;
                }
                v as u8
            }
            other => other,
        }
    }

    fn string(&mut self) -> Tok {
        // `self.i` is just past the opening quote.
        let mut out = Vec::new();
        loop {
            if self.i >= self.s.len() {
                self.err("unterminated string");
                break;
            }
            let c = self.s[self.i];
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    if self.peek(0) == b'\n' {
                        self.line += 1;
                        self.i += 1;
                    } else {
                        let b = self.escape();
                        out.push(b);
                    }
                }
                b'\n' => {
                    self.line += 1;
                    out.push(c);
                }
                _ => out.push(c),
            }
        }
        Tok::Str(out)
    }

    fn number(&mut self) -> Tok {
        let start = self.i;
        let s = self.s;
        if s[self.i] == b'0' && matches!(self.peek(1), b'x' | b'X') && self.peek(2).is_ascii_hexdigit()
        {
            self.i += 2;
            let mut v: u64 = 0;
            while self.peek(0).is_ascii_hexdigit() {
                v = v.wrapping_shl(4) | (self.peek(0) as char).to_digit(16).unwrap_or(0) as u64;
                self.i += 1;
            }
            return self.finish_int(v);
        }
        if s[self.i] == b'0' && matches!(self.peek(1), b'b' | b'B') && matches!(self.peek(2), b'0' | b'1')
        {
            self.i += 2;
            let mut v: u64 = 0;
            while matches!(self.peek(0), b'0' | b'1') {
                v = v.wrapping_shl(1) | (self.peek(0) - b'0') as u64;
                self.i += 1;
            }
            return self.finish_int(v);
        }
        while self.peek(0).is_ascii_digit() {
            self.i += 1;
        }
        let digits_end = self.i;
        // Floating point: digits '.' digit...  or digits [.digits] e[+-]digits
        let mut j = self.i;
        let mut is_float = false;
        if self.s.get(j) == Some(&b'.') && self.s.get(j + 1).is_some_and(|c| c.is_ascii_digit()) {
            j += 1;
            while self.s.get(j).is_some_and(|c| c.is_ascii_digit()) {
                j += 1;
            }
            is_float = true;
        }
        if matches!(self.s.get(j), Some(b'e' | b'E')) {
            let mut k = j + 1;
            if matches!(self.s.get(k), Some(b'+' | b'-')) {
                k += 1;
            }
            if self.s.get(k).is_some_and(|c| c.is_ascii_digit()) {
                while self.s.get(k).is_some_and(|c| c.is_ascii_digit()) {
                    k += 1;
                }
                j = k;
                is_float = true;
            }
        }
        if is_float {
            self.i = j;
            let text = std::str::from_utf8(&s[start..j]).unwrap_or("0");
            return match text.parse::<f64>() {
                Ok(f) => Tok::Float(f),
                Err(_) => {
                    self.err(format!("bad floating point constant `{text}`"));
                    Tok::Float(0.0)
                }
            };
        }
        let text = std::str::from_utf8(&s[start..digits_end]).unwrap_or("0");
        // Numeric local label reference.
        if matches!(self.peek(0), b'b' | b'f') && !ident_cont(self.peek(1)) {
            let fwd = self.peek(0) == b'f';
            self.i += 1;
            return match text.parse::<u32>() {
                Ok(n) => Tok::Local(n, fwd),
                Err(_) => {
                    self.err("local label number out of range");
                    Tok::Int(0)
                }
            };
        }
        let radix = if text.len() > 1 && text.starts_with('0') { 8 } else { 10 };
        let mut v: u64 = 0;
        for c in text.bytes() {
            let d = (c - b'0') as u64;
            if d >= radix {
                self.err(format!("bad digit in octal constant `{text}`"));
                break;
            }
            v = v.wrapping_mul(radix).wrapping_add(d);
        }
        self.finish_int(v)
    }

    fn finish_int(&mut self, v: u64) -> Tok {
        if ident_cont(self.peek(0)) && self.peek(0) != b'.' {
            self.err("junk after numeric constant");
            while ident_cont(self.peek(0)) {
                self.i += 1;
            }
        }
        Tok::Int(v)
    }
}

/// Split `src` into statements of tokens. Lexical errors are returned alongside whatever
/// could be tokenized so that later stages can keep reporting diagnostics.
pub(crate) fn lex(src: &str, arch: Arch) -> (Vec<Stmt>, Vec<Diagnostic>) {
    let x86 = arch == Arch::X86_64;
    let mut lx = Lexer { s: src.as_bytes(), i: 0, line: 1, errs: Vec::new() };
    let mut stmts: Vec<Stmt> = Vec::new();
    let mut cur: Vec<Tok> = Vec::new();
    let mut cur_line = 1usize;
    let mut line_start = true;

    macro_rules! end_stmt {
        () => {
            if !cur.is_empty() {
                stmts.push(Stmt { line: cur_line, toks: std::mem::take(&mut cur) });
            }
        };
    }

    while lx.i < lx.s.len() {
        let c = lx.s[lx.i];
        match c {
            b'\n' => {
                end_stmt!();
                lx.line += 1;
                lx.i += 1;
                line_start = true;
                continue;
            }
            b' ' | b'\t' | b'\r' | 0x0c => {
                lx.i += 1;
                continue;
            }
            b'\\' if lx.peek(1) == b'\n' => {
                lx.line += 1;
                lx.i += 2;
                continue;
            }
            b'/' if lx.peek(1) == b'*' => {
                lx.i += 2;
                let mut closed = false;
                while lx.i < lx.s.len() {
                    if lx.s[lx.i] == b'*' && lx.peek(1) == b'/' {
                        lx.i += 2;
                        closed = true;
                        break;
                    }
                    if lx.s[lx.i] == b'\n' {
                        lx.line += 1;
                    }
                    lx.i += 1;
                }
                if !closed {
                    lx.err("unterminated /* comment");
                }
                continue;
            }
            b'/' if lx.peek(1) == b'/' => {
                while lx.i < lx.s.len() && lx.s[lx.i] != b'\n' {
                    lx.i += 1;
                }
                continue;
            }
            b'#' if x86 || line_start => {
                while lx.i < lx.s.len() && lx.s[lx.i] != b'\n' {
                    lx.i += 1;
                }
                continue;
            }
            b';' => {
                end_stmt!();
                lx.i += 1;
                line_start = false;
                continue;
            }
            _ => {}
        }
        line_start = false;
        if cur.is_empty() {
            cur_line = lx.line;
        }
        let tok = if c == b'"' {
            lx.i += 1;
            lx.string()
        } else if c == b'\'' {
            lx.i += 1;
            let v = if lx.peek(0) == b'\\' {
                lx.i += 1;
                lx.escape()
            } else {
                let v = lx.peek(0);
                lx.i += 1;
                v
            };
            if lx.peek(0) == b'\'' {
                lx.i += 1;
            }
            Tok::Int(v as u64)
        } else if c.is_ascii_digit() {
            lx.number()
        } else if ident_start(c) || c >= 0x80 {
            let start = lx.i;
            while lx.i < lx.s.len() && (ident_cont(lx.s[lx.i]) || lx.s[lx.i] >= 0x80) {
                lx.i += 1;
            }
            Tok::Ident(String::from_utf8_lossy(&lx.s[start..lx.i]).into_owned())
        } else {
            let two = lx.s.get(lx.i..lx.i + 2).and_then(|b| std::str::from_utf8(b).ok());
            if let Some(p) = two.and_then(|t| PUNCT2.iter().find(|p| **p == t)) {
                lx.i += 2;
                Tok::P(p)
            } else if let Some(p) = PUNCT1.iter().find(|p| p.as_bytes()[0] == c) {
                lx.i += 1;
                Tok::P(p)
            } else {
                lx.err(format!("unexpected character `{}`", c as char));
                lx.i += 1;
                continue;
            }
        };
        cur.push(tok);
    }
    end_stmt!();
    (stmts, lx.errs)
}

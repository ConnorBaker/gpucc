//! Token cursor and GNU-as expression parser.

use std::borrow::Cow;

use crate::lex::Tok;

/// Symbolic expression tree. Symbols are kept by name and resolved by the assembler
/// once layout is known. Only synthetic labels (numeric locals and `.`) need owned
/// names; source identifiers stay borrowed even in deferred fixups.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Expr<'a> {
    Num(i64),
    /// Symbol reference with an optional x86 `@SPEC` relocation specifier.
    Sym(Cow<'a, str>, Option<Cow<'a, str>>),
    Un(u8, Box<Expr<'a>>),
    Bin(&'static str, Box<Expr<'a>>, Box<Expr<'a>>),
}

impl<'a> Expr<'a> {
    /// The relocation specifier (`@PLT`, `@GOTPCREL`, ...) attached to any symbol in the tree.
    pub(crate) fn spec(&self) -> Option<&str> {
        match self {
            Expr::Num(_) => None,
            Expr::Sym(_, s) => s.as_deref(),
            Expr::Un(_, e) => e.spec(),
            Expr::Bin(_, a, b) => a.spec().or_else(|| b.spec()),
        }
    }

    /// The single symbol name when the expression is exactly `sym` or `sym@SPEC`.
    pub(crate) fn plain_symbol(&self) -> Option<&str> {
        match self {
            Expr::Sym(n, _) => Some(n),
            _ => None,
        }
    }

    /// Attach a `@SPEC` relocation operator to the single symbol in a parenthesized expression.
    fn set_spec(&mut self, spec: Cow<'a, str>) -> R<()> {
        fn find<'a, 'b>(e: &'b mut Expr<'a>) -> Result<Option<&'b mut Option<Cow<'a, str>>>, ()> {
            match e {
                Expr::Num(_) => Ok(None),
                Expr::Sym(_, s) => Ok(Some(s)),
                Expr::Un(_, a) => find(a),
                Expr::Bin(_, a, b) => match (find(a)?, find(b)?) {
                    (Some(_), Some(_)) => Err(()),
                    (Some(s), None) | (None, Some(s)) => Ok(Some(s)),
                    (None, None) => Ok(None),
                },
            }
        }
        match find(self) {
            Ok(Some(slot @ None)) => {
                *slot = Some(spec);
                Ok(())
            }
            _ => Err(format!("relocation specifier `@{spec}` requires a single symbol")),
        }
    }
}

/// Symbol state snapshot used by encoders that need GNU-as "as of this statement" semantics.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SymFlags {
    pub defined: bool,
    pub global: bool,
    pub weak: bool,
}

/// Services the assembler core provides to the expression parser and instruction encoders.
pub(crate) trait Ctx {
    /// Name of the symbol a numeric local label reference (`1b` / `1f`) denotes.
    fn local_ref(&mut self, n: u32, fwd: bool) -> Result<String, String>;
    /// Name of a fresh symbol bound to the current location (`.`).
    fn dot(&mut self) -> String;
    /// Value of `name` if it is currently an absolute (`.set`) constant.
    fn abs_now(&self, name: &str) -> Option<i64>;
    /// Value of `e` if it can be computed to a constant right now.
    fn const_eval(&self, e: &Expr) -> Option<i64>;
    fn sym_flags(&self, name: &str) -> SymFlags;
}

/// Canonicalize an x86 relocation operator only when it isn't already uppercase.
fn reloc_spec(s: &str) -> Cow<'_, str> {
    if !s.bytes().any(|b| b.is_ascii_lowercase()) {
        return Cow::Borrowed(s);
    }
    // Mixed-case spellings can use the canonical static name even in deferred fixups.
    const SPECS: &[&str] = &[
        "PLT", "GOTPCREL", "GOTTPOFF", "TLSGD", "TLSLD", "TLSDESC", "TLSCALL", "TPOFF", "DTPOFF",
    ];
    match SPECS.iter().find(|name| name.eq_ignore_ascii_case(s)) {
        Some(name) => Cow::Borrowed(name),
        None => Cow::Owned(s.to_ascii_uppercase()),
    }
}

/// Cursor over the tokens of one statement.
pub(crate) struct P<'a> {
    pub toks: &'a [Tok<'a>],
    pub i: usize,
    pub x86: bool,
}

pub(crate) type R<T> = Result<T, String>;

impl<'a> P<'a> {
    pub(crate) fn new(toks: &'a [Tok<'a>], x86: bool) -> Self {
        P { toks, i: 0, x86 }
    }

    pub(crate) fn peek(&self) -> Option<&'a Tok<'a>> {
        self.toks.get(self.i)
    }

    pub(crate) fn peek_at(&self, k: usize) -> Option<&'a Tok<'a>> {
        self.toks.get(self.i + k)
    }

    pub(crate) fn at_end(&self) -> bool {
        self.i >= self.toks.len()
    }

    pub(crate) fn is_p(&self, p: &str) -> bool {
        matches!(self.peek(), Some(Tok::P(q)) if *q == p)
    }

    pub(crate) fn eat(&mut self, p: &str) -> bool {
        if self.is_p(p) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    pub(crate) fn expect(&mut self, p: &str) -> R<()> {
        if self.eat(p) { Ok(()) } else { Err(format!("expected `{p}`{}", self.near())) }
    }

    pub(crate) fn ident(&mut self) -> R<&'a str> {
        match self.peek() {
            Some(Tok::Ident(s)) => {
                self.i += 1;
                Ok(s)
            }
            _ => Err(format!("expected identifier{}", self.near())),
        }
    }

    pub(crate) fn end(&self) -> R<()> {
        if self.at_end() { Ok(()) } else { Err(format!("junk at end of statement{}", self.near())) }
    }

    /// Short description of the upcoming token for diagnostics.
    pub(crate) fn near(&self) -> String {
        match self.peek() {
            None => " at end of statement".to_string(),
            Some(t) => format!(" near `{}`", tok_text(t)),
        }
    }

    pub(crate) fn expr(&mut self, cx: &mut dyn Ctx) -> R<Expr<'a>> {
        self.binary(cx, 0)
    }

    /// Parse an expression that must fold to a constant immediately.
    pub(crate) fn const_expr(&mut self, cx: &mut dyn Ctx) -> R<i64> {
        let e = self.expr(cx)?;
        cx.const_eval(&e).ok_or_else(|| "constant expression required".to_string())
    }

    fn binop(&self) -> Option<(&'static str, u8)> {
        let Some(Tok::P(p)) = self.peek() else { return None };
        // GNU as operator ranks (expr.c): higher binds tighter.
        let rank = match *p {
            "||" => 1,
            "&&" => 2,
            "==" | "!=" | "<>" | "<" | "<=" | ">=" | ">" => 3,
            "+" | "-" => 4,
            "&" | "^" | "|" => 6,
            "*" | "/" | "<<" | ">>" => 7,
            "%" if !self.x86
                || !matches!(self.peek_at(1), Some(Tok::Ident(s)) if crate::x86_64::is_reg(s)) =>
            {
                7
            }
            _ => return None,
        };
        Some((p, rank))
    }

    fn binary(&mut self, cx: &mut dyn Ctx, min_rank: u8) -> R<Expr<'a>> {
        let mut lhs = self.unary(cx)?;
        while let Some((op, rank)) = self.binop() {
            if rank <= min_rank {
                break;
            }
            self.i += 1;
            let rhs = self.binary(cx, rank)?;
            lhs = fold_bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn unary(&mut self, cx: &mut dyn Ctx) -> R<Expr<'a>> {
        match self.peek() {
            Some(Tok::P("-")) => {
                self.i += 1;
                Ok(match self.unary(cx)? {
                    Expr::Num(n) => Expr::Num(n.wrapping_neg()),
                    e => Expr::Un(b'-', Box::new(e)),
                })
            }
            Some(Tok::P("+")) => {
                self.i += 1;
                self.unary(cx)
            }
            Some(Tok::P("~")) => {
                self.i += 1;
                Ok(match self.unary(cx)? {
                    Expr::Num(n) => Expr::Num(!n),
                    e => Expr::Un(b'~', Box::new(e)),
                })
            }
            Some(Tok::P("!")) => {
                self.i += 1;
                Ok(match self.unary(cx)? {
                    Expr::Num(n) => Expr::Num((n == 0) as i64),
                    e => Expr::Un(b'!', Box::new(e)),
                })
            }
            _ => self.primary(cx),
        }
    }

    fn primary(&mut self, cx: &mut dyn Ctx) -> R<Expr<'a>> {
        let Some(t) = self.peek() else {
            return Err("expected expression at end of statement".to_string());
        };
        match t {
            Tok::Int(n, _) => {
                self.i += 1;
                Ok(Expr::Num(*n as i64))
            }
            Tok::Local(n, fwd) => {
                self.i += 1;
                Ok(Expr::Sym(cx.local_ref(*n, *fwd)?.into(), None))
            }
            Tok::Ident(name) => {
                self.i += 1;
                if *name == "." {
                    return Ok(Expr::Sym(cx.dot().into(), None));
                }
                if self.x86
                    && self.is_p("@")
                    && let Some(Tok::Ident(spec)) = self.peek_at(1)
                {
                    self.i += 2;
                    return Ok(Expr::Sym(Cow::Borrowed(name), Some(reloc_spec(spec))));
                }
                if let Some(v) = cx.abs_now(name) {
                    return Ok(Expr::Num(v));
                }
                Ok(Expr::Sym(Cow::Borrowed(name), None))
            }
            Tok::P("(") => {
                self.i += 1;
                let mut e = self.expr(cx)?;
                self.expect(")")?;
                if self.x86
                    && self.is_p("@")
                    && let Some(Tok::Ident(spec)) = self.peek_at(1)
                {
                    self.i += 2;
                    e.set_spec(reloc_spec(spec))?;
                }
                Ok(e)
            }
            _ => Err(format!("expected expression{}", self.near())),
        }
    }
}

pub(crate) fn tok_text<'a>(t: &Tok<'a>) -> Cow<'a, str> {
    match t {
        Tok::Ident(s) | Tok::P(s) => Cow::Borrowed(s),
        Tok::Int(n, _) => Cow::Owned(n.to_string()),
        Tok::Float(f) => Cow::Owned(f.to_string()),
        Tok::Str(_) => Cow::Borrowed("\"...\""),
        Tok::Local(n, fwd) => Cow::Owned(format!("{n}{}", if *fwd { 'f' } else { 'b' })),
    }
}

/// Apply a binary operator to two constants using GNU-as semantics
/// (comparisons yield -1 / 0, logical operators 1 / 0).
pub(crate) fn apply_bin(op: &str, a: i64, b: i64) -> R<i64> {
    Ok(match op {
        "+" => a.wrapping_add(b),
        "-" => a.wrapping_sub(b),
        "*" => a.wrapping_mul(b),
        "/" => {
            if b == 0 {
                return Err("division by zero".to_string());
            }
            a.wrapping_div(b)
        }
        "%" => {
            if b == 0 {
                return Err("division by zero".to_string());
            }
            a.wrapping_rem(b)
        }
        "<<" => {
            if (0..64).contains(&b) {
                ((a as u64) << b) as i64
            } else {
                0
            }
        }
        ">>" => {
            if (0..64).contains(&b) {
                ((a as u64) >> b) as i64
            } else {
                0
            }
        }
        "&" => a & b,
        "|" => a | b,
        "^" => a ^ b,
        "==" => -((a == b) as i64),
        "!=" | "<>" => -((a != b) as i64),
        "<" => -((a < b) as i64),
        ">" => -((a > b) as i64),
        "<=" => -((a <= b) as i64),
        ">=" => -((a >= b) as i64),
        "&&" => (a != 0 && b != 0) as i64,
        "||" => (a != 0 || b != 0) as i64,
        _ => return Err(format!("unsupported operator `{op}`")),
    })
}

fn fold_bin<'a>(op: &'static str, a: Expr<'a>, b: Expr<'a>) -> Expr<'a> {
    if let (Expr::Num(x), Expr::Num(y)) = (&a, &b)
        && let Ok(v) = apply_bin(op, *x, *y)
    {
        return Expr::Num(v);
    }
    Expr::Bin(op, Box::new(a), Box::new(b))
}

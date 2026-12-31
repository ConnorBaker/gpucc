//! A deliberately conservative Itanium C++ ABI demangler for `extern "C++" { ... }` patterns in
//! version scripts and dynamic lists.
//!
//! It covers the constructs ordinary library interfaces use (namespaces, classes, templates,
//! constructors / destructors, operators, `std::` abbreviations, substitutions, ABI tags,
//! builtin / pointer / reference / `const` parameter types, vtables, typeinfo and thunks) and
//! prints them exactly as GNU `ld` sees them (`c++filt --no-verbose`). Anything else (function-pointer and array types,
//! expressions, lambdas, local names, pack expansions, ...) makes it return `None` instead of
//! guessing, in which case the caller matches the pattern against the mangled name.

struct Sub {
    text: String,
    /// The entity's unqualified name without template arguments (names its constructors).
    base: String,
}

struct NameInfo {
    text: String,
    /// Unqualified name of the entity without template arguments.
    base: String,
    /// ` const` / ` &` / ` &&` member-function qualifiers, printed after the parameter list.
    suffix: String,
    /// The name ends in template arguments (so a function's return type is encoded).
    is_template: bool,
    is_ctor_or_dtor: bool,
    template_args: Vec<String>,
}

struct Demangler<'a> {
    s: &'a [u8],
    pos: usize,
    subs: Vec<Sub>,
    /// Template arguments of the function being demangled (targets of `T_`, `T0_`, ...).
    template_args: Vec<String>,
    depth: u32,
}

const MAX_DEPTH: u32 = 64;

fn builtin_type(c: u8) -> Option<&'static str> {
    Some(match c {
        b'v' => "void",
        b'w' => "wchar_t",
        b'b' => "bool",
        b'c' => "char",
        b'a' => "signed char",
        b'h' => "unsigned char",
        b's' => "short",
        b't' => "unsigned short",
        b'i' => "int",
        b'j' => "unsigned int",
        b'l' => "long",
        b'm' => "unsigned long",
        b'x' => "long long",
        b'y' => "unsigned long long",
        b'n' => "__int128",
        b'o' => "unsigned __int128",
        b'f' => "float",
        b'd' => "double",
        b'e' => "long double",
        b'g' => "__float128",
        b'z' => "...",
        _ => return None,
    })
}

fn operator_name(code: &[u8]) -> Option<&'static str> {
    Some(match code {
        b"nw" => "operator new",
        b"na" => "operator new[]",
        b"dl" => "operator delete",
        b"da" => "operator delete[]",
        b"ps" | b"pl" => "operator+",
        b"ng" | b"mi" => "operator-",
        b"ad" | b"an" => "operator&",
        b"de" | b"ml" => "operator*",
        b"co" => "operator~",
        b"dv" => "operator/",
        b"rm" => "operator%",
        b"or" => "operator|",
        b"eo" => "operator^",
        b"aS" => "operator=",
        b"pL" => "operator+=",
        b"mI" => "operator-=",
        b"mL" => "operator*=",
        b"dV" => "operator/=",
        b"rM" => "operator%=",
        b"aN" => "operator&=",
        b"oR" => "operator|=",
        b"eO" => "operator^=",
        b"ls" => "operator<<",
        b"rs" => "operator>>",
        b"lS" => "operator<<=",
        b"rS" => "operator>>=",
        b"eq" => "operator==",
        b"ne" => "operator!=",
        b"lt" => "operator<",
        b"gt" => "operator>",
        b"le" => "operator<=",
        b"ge" => "operator>=",
        b"ss" => "operator<=>",
        b"nt" => "operator!",
        b"aa" => "operator&&",
        b"oo" => "operator||",
        b"pp" => "operator++",
        b"mm" => "operator--",
        b"cm" => "operator,",
        b"pm" => "operator->*",
        b"pt" => "operator->",
        b"cl" => "operator()",
        b"ix" => "operator[]",
        _ => return None,
    })
}

/// `(short form, form used before a constructor / destructor, unqualified name)` of the
/// `Sa` / `Sb` / `Ss` / `Si` / `So` / `Sd` standard substitutions.
fn std_abbreviation(c: u8) -> Option<(&'static str, &'static str, &'static str)> {
    Some(match c {
        b'a' => ("std::allocator", "std::allocator", "allocator"),
        b'b' => ("std::basic_string", "std::basic_string", "basic_string"),
        b's' => (
            "std::string",
            "std::basic_string<char, std::char_traits<char>, std::allocator<char> >",
            "basic_string",
        ),
        b'i' => (
            "std::istream",
            "std::basic_istream<char, std::char_traits<char> >",
            "basic_istream",
        ),
        b'o' => (
            "std::ostream",
            "std::basic_ostream<char, std::char_traits<char> >",
            "basic_ostream",
        ),
        b'd' => (
            "std::iostream",
            "std::basic_iostream<char, std::char_traits<char> >",
            "basic_iostream",
        ),
        _ => return None,
    })
}

impl Demangler<'_> {
    #[inline]
    fn peek(&self) -> Option<u8> {
        self.s.get(self.pos).copied()
    }

    #[inline]
    fn peek_at(&self, ahead: usize) -> Option<u8> {
        self.s.get(self.pos + ahead).copied()
    }

    #[inline]
    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn push_sub(&mut self, text: &str, base: &str) {
        self.subs.push(Sub {
            text: text.to_string(),
            base: base.to_string(),
        });
    }

    /// `<source-name> ::= <decimal length> <identifier>`
    fn source_name(&mut self) -> Option<String> {
        let start = self.pos;
        let mut len = 0usize;
        while let Some(c) = self.peek().filter(u8::is_ascii_digit) {
            len = len.checked_mul(10)?.checked_add((c - b'0') as usize)?;
            self.pos += 1;
        }
        if self.pos == start || len == 0 {
            return None;
        }
        let bytes = self.s.get(self.pos..self.pos.checked_add(len)?)?;
        self.pos += len;
        let ident = std::str::from_utf8(bytes).ok()?;
        if ident.starts_with("_GLOBAL__N") {
            return Some("(anonymous namespace)".to_string());
        }
        Some(ident.to_string())
    }

    /// `B <source-name>` ABI tags following an unqualified name.
    fn abi_tags(&mut self, name: &mut String) -> Option<()> {
        while self.eat(b'B') {
            let tag = self.source_name()?;
            name.push_str("[abi:");
            name.push_str(&tag);
            name.push(']');
        }
        Some(())
    }

    /// A source name or operator name (with ABI tags); returns `(printed, base)`.
    fn unqualified_name(&mut self) -> Option<(String, String)> {
        let c = self.peek()?;
        let mut name = if c.is_ascii_digit() {
            self.source_name()?
        } else if c.is_ascii_lowercase() {
            let op = operator_name(self.s.get(self.pos..self.pos + 2)?)?;
            self.pos += 2;
            // `operator< <T>` and `operator<< <T>` need spacing rules this demangler skips.
            if op.ends_with('<') && self.peek() == Some(b'I') {
                return None;
            }
            op.to_string()
        } else {
            return None;
        };
        let base = name.clone();
        self.abi_tags(&mut name)?;
        Some((name, base))
    }

    /// `S_`, `S<seq-id>_`, or a standard abbreviation; inside a nested-name prefix
    /// (`in_prefix`) an abbreviation directly followed by a constructor / destructor is
    /// printed in its expanded spelling, as GNU `ld` / `c++filt --no-verbose` do.
    fn substitution(&mut self, in_prefix: bool) -> Option<(String, String)> {
        if !self.eat(b'S') {
            return None;
        }
        let c = self.peek()?;
        if let Some((short, full, base)) = std_abbreviation(c) {
            self.pos += 1;
            let expand = in_prefix && matches!(self.peek(), Some(b'C' | b'D'));
            let text = if expand { full } else { short };
            return Some((text.to_string(), base.to_string()));
        }
        let idx = if self.eat(b'_') {
            0usize
        } else {
            let mut n = 0usize;
            let start = self.pos;
            while let Some(c) = self.peek() {
                let digit = match c {
                    b'0'..=b'9' => c - b'0',
                    b'A'..=b'Z' => c - b'A' + 10,
                    _ => break,
                };
                n = n.checked_mul(36)?.checked_add(digit as usize)?;
                self.pos += 1;
            }
            if self.pos == start || !self.eat(b'_') {
                return None;
            }
            n + 1
        };
        let sub = self.subs.get(idx)?;
        Some((sub.text.clone(), sub.base.clone()))
    }

    /// `I <template-arg>+ E`; returns the printed `<...>` and the individual arguments.
    fn template_args(&mut self) -> Option<(String, Vec<String>)> {
        if !self.eat(b'I') {
            return None;
        }
        let mut args: Vec<String> = Vec::new();
        self.template_arg_list(&mut args)?;
        if args.is_empty() {
            // An empty parameter pack: `c++filt` prints `<>`.
            return Some(("<>".to_string(), args));
        }
        let mut text = String::from("<");
        text.push_str(&args.join(", "));
        if text.ends_with('>') {
            text.push(' ');
        }
        text.push('>');
        Some((text, args))
    }

    fn template_arg_list(&mut self, args: &mut Vec<String>) -> Option<()> {
        while !self.eat(b'E') {
            match self.peek()? {
                b'L' => {
                    self.pos += 1;
                    let ty = self.peek()?;
                    self.pos += 1;
                    let negative = self.eat(b'n');
                    let start = self.pos;
                    while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                        self.pos += 1;
                    }
                    let digits = std::str::from_utf8(&self.s[start..self.pos]).ok()?;
                    if digits.is_empty() || !self.eat(b'E') {
                        return None;
                    }
                    let sign = if negative { "-" } else { "" };
                    let lit = match ty {
                        b'b' if !negative && digits == "0" => "false".to_string(),
                        b'b' if !negative && digits == "1" => "true".to_string(),
                        b'i' => format!("{sign}{digits}"),
                        b'j' => format!("{sign}{digits}u"),
                        b'l' => format!("{sign}{digits}l"),
                        b'm' => format!("{sign}{digits}ul"),
                        b'x' => format!("{sign}{digits}ll"),
                        b'y' => format!("{sign}{digits}ull"),
                        _ => return None,
                    };
                    args.push(lit);
                }
                // A parameter pack would need `Dp` expansion bookkeeping; expressions are
                // out of scope.
                b'J' | b'X' => return None,
                _ => args.push(self.type_()?),
            }
        }
        Some(())
    }

    /// `N [<CV-qualifiers>] [<ref-qualifier>] <prefix>... E`
    fn nested_name(&mut self) -> Option<NameInfo> {
        if !self.eat(b'N') {
            return None;
        }
        let mut suffix = String::new();
        if self.eat(b'K') {
            suffix.push_str(" const");
        }
        if self.eat(b'R') {
            suffix.push_str(" &");
        } else if self.eat(b'O') {
            suffix.push_str(" &&");
        }

        let mut cur = String::new();
        let mut base = String::new();
        let mut info = NameInfo {
            text: String::new(),
            base: String::new(),
            suffix,
            is_template: false,
            is_ctor_or_dtor: false,
            template_args: Vec::new(),
        };
        loop {
            let c = self.peek()?;
            let mut from_substitution = false;
            match c {
                b'E' => {
                    self.pos += 1;
                    break;
                }
                b'S' if self.peek_at(1) == Some(b't') => {
                    if !cur.is_empty() {
                        return None;
                    }
                    self.pos += 2;
                    cur.push_str("std");
                    // `std` itself is never a substitution candidate.
                    from_substitution = true;
                    info.is_template = false;
                }
                b'S' => {
                    if !cur.is_empty() {
                        return None;
                    }
                    let (text, sub_base) = self.substitution(true)?;
                    cur = text;
                    base = sub_base;
                    from_substitution = true;
                    info.is_template = false;
                }
                b'I' => {
                    if cur.is_empty() || info.is_template {
                        return None;
                    }
                    let (text, args) = self.template_args()?;
                    cur.push_str(&text);
                    info.is_template = true;
                    info.template_args = args;
                }
                b'C' | b'D' => {
                    let kind = self.peek_at(1)?;
                    let is_ctor = c == b'C';
                    let valid = if is_ctor {
                        matches!(kind, b'1' | b'2' | b'3')
                    } else {
                        matches!(kind, b'0' | b'1' | b'2')
                    };
                    if !valid || base.is_empty() || cur.is_empty() {
                        return None;
                    }
                    self.pos += 2;
                    cur.push_str(if is_ctor { "::" } else { "::~" });
                    cur.push_str(&base);
                    let mut tagged = String::new();
                    self.abi_tags(&mut tagged)?;
                    cur.push_str(&tagged);
                    info.is_ctor_or_dtor = true;
                    info.is_template = false;
                }
                _ => {
                    let (name, name_base) = self.unqualified_name()?;
                    if !cur.is_empty() {
                        cur.push_str("::");
                    }
                    cur.push_str(&name);
                    base = name_base;
                    info.is_ctor_or_dtor = false;
                    info.is_template = false;
                }
            }
            // Every proper prefix is a substitution candidate; the complete name is not.
            if !from_substitution && self.peek()? != b'E' {
                self.push_sub(&cur, &base);
            }
        }
        if cur.is_empty() || cur == "std" {
            return None;
        }
        info.text = cur;
        info.base = base;
        Some(info)
    }

    /// `<name>` of a function or object: nested, `std::`-scoped, or unscoped, optionally a
    /// template-id.
    fn name(&mut self) -> Option<NameInfo> {
        let mut info = NameInfo {
            text: String::new(),
            base: String::new(),
            suffix: String::new(),
            is_template: false,
            is_ctor_or_dtor: false,
            template_args: Vec::new(),
        };
        let base;
        match self.peek()? {
            b'N' => return self.nested_name(),
            b'S' if self.peek_at(1) == Some(b't') => {
                self.pos += 2;
                let (name, name_base) = self.unqualified_name()?;
                info.text = format!("std::{name}");
                base = name_base;
            }
            b'S' => {
                let (text, sub_base) = self.substitution(false)?;
                if self.peek() != Some(b'I') {
                    return None;
                }
                let (targs, args) = self.template_args()?;
                info.text = text + &targs;
                info.base = sub_base;
                info.is_template = true;
                info.template_args = args;
                return Some(info);
            }
            _ => {
                let (name, name_base) = self.unqualified_name()?;
                info.text = name;
                base = name_base;
            }
        }
        if self.peek() == Some(b'I') {
            self.push_sub(&info.text.clone(), &base);
            let (targs, args) = self.template_args()?;
            info.text.push_str(&targs);
            info.is_template = true;
            info.template_args = args;
        }
        info.base = base;
        Some(info)
    }

    fn type_(&mut self) -> Option<String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return None;
        }
        let out = self.type_inner();
        self.depth -= 1;
        out
    }

    fn type_inner(&mut self) -> Option<String> {
        let c = self.peek()?;
        if let Some(b) = builtin_type(c) {
            self.pos += 1;
            return Some(b.to_string());
        }
        match c {
            b'D' => {
                let text = match self.peek_at(1)? {
                    b'n' => "decltype(nullptr)",
                    b'i' => "char32_t",
                    b's' => "char16_t",
                    b'u' => "char8_t",
                    b'a' => "auto",
                    _ => return None,
                };
                self.pos += 2;
                Some(text.to_string())
            }
            b'K' => {
                self.pos += 1;
                // `const` applied to a function or array type prints differently.
                let inner = self.type_()?;
                let text = format!("{inner} const");
                self.push_sub(&text, "");
                Some(text)
            }
            b'P' | b'R' | b'O' => {
                self.pos += 1;
                let inner = self.type_()?;
                // Reference collapsing (`T&` with `T = U&`) is not modelled.
                if c != b'P' && inner.ends_with('&') {
                    return None;
                }
                let text = match c {
                    b'P' => format!("{inner}*"),
                    b'R' => format!("{inner}&"),
                    _ => format!("{inner}&&"),
                };
                self.push_sub(&text, "");
                Some(text)
            }
            b'T' => {
                self.pos += 1;
                let idx = if self.eat(b'_') {
                    0usize
                } else {
                    let start = self.pos;
                    let mut n = 0usize;
                    while let Some(d) = self.peek().filter(u8::is_ascii_digit) {
                        n = n.checked_mul(10)?.checked_add((d - b'0') as usize)?;
                        self.pos += 1;
                    }
                    if self.pos == start || !self.eat(b'_') {
                        return None;
                    }
                    n + 1
                };
                let text = self.template_args.get(idx)?.clone();
                // A template template parameter (`T_<...>`) is out of scope.
                if self.peek() == Some(b'I') {
                    return None;
                }
                self.push_sub(&text, "");
                Some(text)
            }
            b'S' if self.peek_at(1) == Some(b't') => {
                self.pos += 2;
                let (name, base) = self.unqualified_name()?;
                let mut text = format!("std::{name}");
                self.push_sub(&text, &base);
                if self.peek() == Some(b'I') {
                    let (targs, _) = self.template_args()?;
                    text.push_str(&targs);
                    self.push_sub(&text, &base);
                }
                Some(text)
            }
            b'S' => {
                let (mut text, base) = self.substitution(false)?;
                if self.peek() == Some(b'I') {
                    let (targs, _) = self.template_args()?;
                    text.push_str(&targs);
                    self.push_sub(&text, &base);
                }
                Some(text)
            }
            b'N' => {
                let info = self.nested_name()?;
                if !info.suffix.is_empty() || info.is_ctor_or_dtor {
                    return None;
                }
                self.push_sub(&info.text, &info.base);
                Some(info.text)
            }
            b'0'..=b'9' => {
                let mut text = self.source_name()?;
                let base = text.clone();
                self.push_sub(&text, &base);
                if self.peek() == Some(b'I') {
                    let (targs, _) = self.template_args()?;
                    text.push_str(&targs);
                    self.push_sub(&text, &base);
                }
                Some(text)
            }
            _ => None,
        }
    }

    /// `<encoding>`: a function (name + parameter types), an object name, or a special name.
    fn encoding(&mut self) -> Option<String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return None;
        }
        let special = match (self.peek()?, self.peek_at(1)) {
            (b'T', Some(b'V')) => Some("vtable for "),
            (b'T', Some(b'T')) => Some("VTT for "),
            (b'T', Some(b'I')) => Some("typeinfo for "),
            (b'T', Some(b'S')) => Some("typeinfo name for "),
            _ => None,
        };
        if let Some(prefix) = special {
            self.pos += 2;
            let ty = self.type_()?;
            return Some(format!("{prefix}{ty}"));
        }
        match (self.peek()?, self.peek_at(1)) {
            (b'G', Some(b'V')) => {
                self.pos += 2;
                let name = self.name()?;
                return Some(format!("guard variable for {}", name.text));
            }
            (b'T', Some(b'h')) => {
                // `Th <offset> _ <encoding>`
                self.pos += 2;
                self.eat(b'n');
                while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    self.pos += 1;
                }
                if !self.eat(b'_') {
                    return None;
                }
                let target = self.encoding()?;
                return Some(format!("non-virtual thunk to {target}"));
            }
            (b'T', Some(b'v')) => {
                // `Tv <vcall offset> _ <vbase offset> _ <encoding>`
                self.pos += 2;
                for _ in 0..2 {
                    self.eat(b'n');
                    while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                        self.pos += 1;
                    }
                    if !self.eat(b'_') {
                        return None;
                    }
                }
                let target = self.encoding()?;
                return Some(format!("virtual thunk to {target}"));
            }
            (b'T' | b'G', _) => return None,
            _ => {}
        }

        let name = self.name()?;
        if self.pos == self.s.len() {
            return Some(name.text + &name.suffix);
        }
        self.template_args = name.template_args.clone();
        let mut out = String::new();
        if name.is_template && !name.is_ctor_or_dtor {
            out.push_str(&self.type_()?);
            out.push(' ');
        }
        out.push_str(&name.text);
        out.push('(');
        let mut params: Vec<String> = Vec::new();
        while self.pos < self.s.len() {
            params.push(self.type_()?);
        }
        if params.is_empty() {
            return None;
        }
        if !(params.len() == 1 && params[0] == "void") {
            out.push_str(&params.join(", "));
        }
        out.push(')');
        out.push_str(&name.suffix);
        Some(out)
    }
}

/// Demangle an Itanium C++ ABI symbol (`_Z...`) to the text `c++filt --no-verbose` prints (the
/// spelling GNU `ld` matches `extern "C++"` version-script patterns against), or `None`
/// if `sym` is not a mangled name or uses a construct outside this demangler's scope.
pub fn demangle_itanium(sym: &str) -> Option<String> {
    let rest = sym.strip_prefix("_Z")?;
    let mut d = Demangler {
        s: rest.as_bytes(),
        pos: 0,
        subs: Vec::new(),
        template_args: Vec::new(),
        depth: 0,
    };
    let out = d.encoding()?;
    (d.pos == d.s.len()).then_some(out)
}

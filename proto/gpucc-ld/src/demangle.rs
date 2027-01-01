//! Full Itanium C++ ABI demangler (`_Z...`) backed by `cpp_demangle`, normalized to GNU
//! `c++filt --no-verbose` spelling for `extern "C++" { ... }` version scripts and dynamic lists.

use std::borrow::Cow;
use std::fmt;

use cpp_demangle::{DemangleOptions, ParseOptions, Symbol};

/// Upper bound on accepted mangled input symbol byte length (`16 KiB`).
pub const MAX_MANGLED_SYMBOL_LEN: usize = 16 * 1024;
/// Upper bound on demangled output text length (`64 KiB`) to defeat exponential `S_` / `S0_`
/// back-reference substitution bombs (`O(2^N)` expansion at shallow AST depth).
pub const MAX_DEMANGLED_OUTPUT_LEN: usize = 64 * 1024;
/// Upper bound on `cpp_demangle` AST parse and demangle recursion depth.
const MAX_DEMANGLE_RECURSION: u32 = 96;
/// Upper bound on chained `_ZT*` thunk prefixes.
const MAX_THUNK_PREFIXES: usize = 16;

struct BoundedDemangleWriter {
    out: String,
    max_len: usize,
}

impl fmt::Write for BoundedDemangleWriter {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if self.out.len().saturating_add(s.len()) > self.max_len {
            return Err(fmt::Error);
        }
        self.out.push_str(s);
        Ok(())
    }
}

fn eat_call_offset(s: &str) -> Option<&str> {
    if let Some(rest) = s.strip_prefix('h') {
        let rest = rest.strip_prefix('n').unwrap_or(rest);
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        (digits > 0).then(|| rest[digits..].strip_prefix('_'))?
    } else if let Some(mut rest) = s.strip_prefix('v') {
        for _ in 0..2 {
            rest = rest.strip_prefix('n').unwrap_or(rest);
            let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
            if digits == 0 {
                return None;
            }
            rest = rest[digits..].strip_prefix('_')?;
        }
        Some(rest)
    } else {
        None
    }
}

/// Work around `cpp_demangle` 0.5 consuming a return `<type>` on templated constructors/destructors
/// (`_ZN ... [CD][0123] I...E E <params>`): in Itanium ABI §5.1.5 ctors/dtors never encode a return
/// type, and builtin `v` (`void`) adds zero entries to the substitution table.
fn patch_templated_ctor_dtor(sym: &str) -> Cow<'_, str> {
    let Some(rest) = sym.strip_prefix("_ZN") else {
        return Cow::Borrowed(sym);
    };
    let bytes = rest.as_bytes();
    let mut i = 0usize;
    if matches!(bytes.get(i), Some(b'K' | b'V' | b'r')) {
        i += 1;
    }
    if matches!(bytes.get(i), Some(b'R' | b'O')) {
        i += 1;
    }
    let mut depth = 0usize;
    let mut last_was_cd = false;
    let mut last_was_targs = false;
    while i < bytes.len() {
        match bytes[i] {
            b'S' | b'T' => {
                if depth == 0 {
                    last_was_cd = false;
                    last_was_targs = false;
                }
                let head = bytes[i];
                i += 1;
                if head == b'S' && bytes.get(i).is_some_and(u8::is_ascii_lowercase) {
                    i += 1;
                } else {
                    while i < bytes.len() && bytes[i] != b'_' {
                        i += 1;
                    }
                    i = i.saturating_add(1);
                }
            }
            b'0'..=b'9' => {
                let mut len = 0usize;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    len = len.saturating_mul(10).saturating_add((bytes[i] - b'0') as usize);
                    i += 1;
                }
                i = i.saturating_add(len);
                if depth == 0 {
                    last_was_cd = false;
                    last_was_targs = false;
                }
            }
            b'I' | b'N' | b'L' | b'J' | b'X' | b'Z' => {
                let was_i = bytes[i] == b'I';
                if depth == 0 && !was_i {
                    last_was_cd = false;
                    last_was_targs = false;
                }
                depth += 1;
                i += 1;
            }
            b'D' if matches!(bytes.get(i + 1), Some(b't' | b'T')) => {
                depth += 1;
                i += 2;
            }
            b'E' => {
                if depth == 0 {
                    if last_was_cd && last_was_targs && i + 1 < bytes.len() {
                        let split = 3 + i + 1;
                        let mut patched = String::with_capacity(sym.len() + 1);
                        patched.push_str(&sym[..split]);
                        patched.push('v');
                        patched.push_str(&sym[split..]);
                        return Cow::Owned(patched);
                    }
                    break;
                }
                depth -= 1;
                i += 1;
                if depth == 0 {
                    last_was_targs = true;
                }
            }
            b'C' | b'D' if depth == 0 && matches!(bytes.get(i + 1), Some(b'0'..=b'3')) => {
                last_was_cd = true;
                last_was_targs = false;
                i += 2;
            }
            _ => {
                if depth == 0 {
                    last_was_cd = false;
                    last_was_targs = false;
                }
                i += 1;
            }
        }
    }
    Cow::Borrowed(sym)
}

fn rewrite_cast_int_literals(s: &str) -> String {
    const CASTS: [(&str, &str); 6] = [
        ("(unsigned long long)", "ull"),
        ("(long long)", "ll"),
        ("(unsigned long)", "ul"),
        ("(long)", "l"),
        ("(unsigned int)", "u"),
        ("(int)", ""),
    ];
    let mut out = s.to_string();
    for (cast, suffix) in CASTS {
        let mut cursor = 0usize;
        while let Some(rel) = out[cursor..].find(cast) {
            let pos = cursor + rel;
            let after = pos + cast.len();
            let tail = out[after..].as_bytes();
            let mut n = usize::from(tail.first() == Some(&b'-'));
            let d_start = n;
            while n < tail.len() && tail[n].is_ascii_digit() {
                n += 1;
            }
            if n == d_start {
                cursor = after;
                continue;
            }
            let replacement = format!("{}{suffix}", &out[after..after + n]);
            let rep_len = replacement.len();
            out.replace_range(pos..after + n, &replacement);
            cursor = pos + rep_len;
        }
    }
    out
}

fn fix_nested_sub_qualifiers(mut s: String) -> Option<String> {
    for qual in [" const&", " const*", "&&", "&", "*"] {
        let needle = format!("{qual}::");
        let mut cursor = 0usize;
        while let Some(rel) = s[cursor..].find(&needle) {
            let pos = cursor + rel;
            let after_colons = pos + qual.len() + 2;
            let tail = s[after_colons..].as_bytes();
            let mut len = 0usize;
            let mut angle = 0usize;
            while len < tail.len() {
                match tail[len] {
                    b'<' => angle += 1,
                    b'>' if angle > 0 => angle -= 1,
                    c if angle == 0 && !(c.is_ascii_alphanumeric() || c == b'_') => break,
                    _ => {}
                }
                len += 1;
            }
            if len == 0 {
                cursor = after_colons;
                continue;
            }
            let replacement = format!("{}{qual}", &s[pos + qual.len()..after_colons + len]);
            s.replace_range(pos..after_colons + len, &replacement);
            if s.len() > MAX_DEMANGLED_OUTPUT_LEN {
                return None;
            }
            cursor = pos;
        }
    }
    Some(s)
}

fn normalize_gnu_cxxfilt(sym: &str, mut s: String) -> Option<String> {
    if let Some(inner) = s.strip_prefix("{vtable(").and_then(|t| t.strip_suffix(")}")) {
        s = format!("vtable for {inner}");
    } else if let Some(inner) = s.strip_prefix("{vtt(").and_then(|t| t.strip_suffix(")}")) {
        s = format!("VTT for {inner}");
    }

    if s.contains("std::nullptr_t") && !sym.contains("9nullptr_t") {
        s = s.replace("std::nullptr_t", "decltype(nullptr)");
    }
    if s.contains(")0") || s.contains(")1") || s.contains(")-") || s.contains("(long)") || s.contains("(int)") || s.contains("(unsigned ") {
        s = rewrite_cast_int_literals(&s);
    }
    if s.contains("&::") || s.contains("*::") {
        s = fix_nested_sub_qualifiers(s)?;
    }

    const EXP_STRING: &str =
        "std::basic_string<char, std::char_traits<char>, std::allocator<char> >";
    const EXP_ISTREAM: &str = "std::basic_istream<char, std::char_traits<char> >";
    const EXP_OSTREAM: &str = "std::basic_ostream<char, std::char_traits<char> >";
    const EXP_IOSTREAM: &str = "std::basic_iostream<char, std::char_traits<char> >";

    for (from, to) in [
        ("std::string::string", &format!("{EXP_STRING}::basic_string")),
        ("std::string::~string", &format!("{EXP_STRING}::~basic_string")),
        ("std::ostream::ostream", &format!("{EXP_OSTREAM}::basic_ostream")),
        ("std::ostream::~ostream", &format!("{EXP_OSTREAM}::~basic_ostream")),
    ] {
        if s.contains(from) {
            s = s.replace(from, to);
            if s.len() > MAX_DEMANGLED_OUTPUT_LEN {
                return None;
            }
        }
    }

    for (full, short, explicit_marker, ctor, dtor) in [
        (EXP_ISTREAM, "std::istream", "13basic_istream", "::basic_istream", "::~basic_istream"),
        (EXP_IOSTREAM, "std::iostream", "14basic_iostream", "::basic_iostream", "::~basic_iostream"),
    ] {
        if s.contains(full) && !sym.contains(explicit_marker) {
            let keep_ctor = format!("{full}{ctor}");
            let keep_dtor = format!("{full}{dtor}");
            s = s
                .replace(&keep_ctor, "\x01CTOR\x01")
                .replace(&keep_dtor, "\x01DTOR\x01")
                .replace(full, short)
                .replace("\x01CTOR\x01", &keep_ctor)
                .replace("\x01DTOR\x01", &keep_dtor);
        }
    }
    (s.len() <= MAX_DEMANGLED_OUTPUT_LEN).then_some(s)
}

/// Demangle an Itanium C++ ABI symbol (`_Z...`) to the text `c++filt --no-verbose` prints (the
/// spelling GNU `ld` matches `extern "C++"` version-script patterns against), or `None` if `sym`
/// is not a valid Itanium C++ mangled symbol or exceeds resource bounds.
pub fn demangle_itanium(sym: &str) -> Option<String> {
    if sym.len() > MAX_MANGLED_SYMBOL_LEN {
        return None;
    }
    let mut body = sym.strip_prefix("_Z")?;
    let mut thunk_prefix = String::new();
    let mut thunk_depth = 0usize;
    while body.starts_with('T') {
        if let Some(rest) = eat_call_offset(&body[1..]) {
            thunk_depth += 1;
            if thunk_depth > MAX_THUNK_PREFIXES {
                return None;
            }
            let prefix = if body.as_bytes().get(1) == Some(&b'h') {
                "non-virtual thunk to "
            } else {
                "virtual thunk to "
            };
            thunk_prefix.push_str(prefix);
            body = rest;
        } else if let Some(after_c) = body.strip_prefix("Tc") {
            thunk_depth += 1;
            if thunk_depth > MAX_THUNK_PREFIXES {
                return None;
            }
            let after_first = eat_call_offset(after_c)?;
            let rest = eat_call_offset(after_first)?;
            thunk_prefix.push_str("covariant return thunk to ");
            body = rest;
        } else {
            break;
        }
    }

    let target_owned: String;
    let target_sym = if thunk_depth == 0 {
        sym
    } else {
        target_owned = format!("_Z{body}");
        target_owned.as_str()
    };

    let eff = patch_templated_ctor_dtor(target_sym);
    let parse_opts = ParseOptions::default().recursion_limit(MAX_DEMANGLE_RECURSION);
    let parsed = Symbol::new_with_options(eff.as_bytes(), &parse_opts).ok()?;
    let demangle_opts = DemangleOptions::new().recursion_limit(MAX_DEMANGLE_RECURSION);
    let mut writer = BoundedDemangleWriter {
        out: String::new(),
        max_len: MAX_DEMANGLED_OUTPUT_LEN,
    };
    parsed.structured_demangle(&mut writer, &demangle_opts).ok()?;
    let mut out = writer.out;
    if matches!(eff, Cow::Owned(_))
        && let Some(stripped) = out.strip_prefix("void ")
    {
        out = stripped.to_string();
    }
    let normalized = normalize_gnu_cxxfilt(target_sym, out)?;
    if thunk_prefix.is_empty() {
        Some(normalized)
    } else {
        if thunk_prefix.len().saturating_add(normalized.len()) > MAX_DEMANGLED_OUTPUT_LEN {
            return None;
        }
        thunk_prefix.push_str(&normalized);
        Some(thunk_prefix)
    }
}

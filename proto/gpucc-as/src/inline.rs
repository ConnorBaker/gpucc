//! GNU inline-asm template support: expands `%0`, `%[name]`, `%w0`-style operand
//! references and `{att|intel}` dialect alternatives so that the body of an
//! `__asm__("...")` statement can be assembled after the compiler picked operands.

use crate::{Arch, AsmError, Diagnostic, Module, assemble_module};

/// One inline-asm operand as chosen by the compiler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlineOperand {
    /// Symbolic name from `[name] "constraint" (expr)`, if any.
    pub name: Option<String>,
    /// Assembly text of the operand: a register (`x3`, `%rax`), a memory reference
    /// (`[x2]`, `8(%rdi)`), or an immediate (`#4`, `$4`).
    pub text: String,
}

impl InlineOperand {
    pub fn new(text: &str) -> InlineOperand {
        InlineOperand { name: None, text: text.to_string() }
    }

    pub fn named(name: &str, text: &str) -> InlineOperand {
        InlineOperand { name: Some(name.to_string()), text: text.to_string() }
    }
}

const X86_FAMILIES: [[&str; 5]; 16] = [
    ["rax", "eax", "ax", "al", "ah"],
    ["rcx", "ecx", "cx", "cl", "ch"],
    ["rdx", "edx", "dx", "dl", "dh"],
    ["rbx", "ebx", "bx", "bl", "bh"],
    ["rsp", "esp", "sp", "spl", ""],
    ["rbp", "ebp", "bp", "bpl", ""],
    ["rsi", "esi", "si", "sil", ""],
    ["rdi", "edi", "di", "dil", ""],
    ["r8", "r8d", "r8w", "r8b", ""],
    ["r9", "r9d", "r9w", "r9b", ""],
    ["r10", "r10d", "r10w", "r10b", ""],
    ["r11", "r11d", "r11w", "r11b", ""],
    ["r12", "r12d", "r12w", "r12b", ""],
    ["r13", "r13d", "r13w", "r13b", ""],
    ["r14", "r14d", "r14w", "r14b", ""],
    ["r15", "r15d", "r15w", "r15b", ""],
];

fn err(msg: String) -> AsmError {
    AsmError { diagnostics: vec![Diagnostic { line: 1, message: msg }] }
}

/// Apply a GCC operand modifier letter to an operand's text.
fn modify(arch: Arch, modifier: Option<char>, text: &str) -> Result<String, String> {
    let Some(m) = modifier else { return Ok(text.to_string()) };
    match (arch, m) {
        (Arch::Aarch64, 'w' | 'x') => {
            let lower = text.to_ascii_lowercase();
            let number = lower.strip_prefix(['x', 'w']).filter(|n| {
                !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())
            });
            match (number, lower.as_str()) {
                (Some(n), _) => Ok(format!("{m}{n}")),
                (None, "xzr" | "wzr") => Ok(format!("{m}zr")),
                (None, "sp" | "wsp") => Ok(if m == 'w' { "wsp".to_string() } else { "sp".to_string() }),
                (None, "fp") => Ok(format!("{m}29")),
                (None, "lr") => Ok(format!("{m}30")),
                (None, "ip0") => Ok(format!("{m}16")),
                (None, "ip1") => Ok(format!("{m}17")),
                _ => Err(format!("modifier `%{m}` needs a general-purpose register, got `{text}`")),
            }
        }
        (Arch::X86_64, 'b' | 'w' | 'k' | 'q' | 'h') => {
            let name = text.strip_prefix('%').unwrap_or(text).to_ascii_lowercase();
            let column = match m {
                'q' => 0,
                'k' => 1,
                'w' => 2,
                'b' => 3,
                _ => 4,
            };
            match X86_FAMILIES.iter().find(|f| f.contains(&name.as_str())) {
                Some(f) if !f[column].is_empty() => Ok(format!("%{}", f[column])),
                Some(_) => Err(format!("register `{text}` has no `%{m}` form")),
                // Memory and immediate operands are size-agnostic in AT&T syntax.
                None => Ok(text.to_string()),
            }
        }
        // `%c`: constant without immediate punctuation; `%a`: address; `%P`, `%p`: raw symbol.
        (_, 'c' | 'a' | 'P' | 'p') => Ok(text.trim_start_matches(['$', '#']).to_string()),
        _ => Err(format!("unsupported operand modifier `%{m}`")),
    }
}

/// Expand a GNU inline-asm template: `%%` -> `%`, `%N` / `%[name]` (with an optional
/// modifier letter) -> operand text, `{att|intel}` -> the AT&T alternative.
pub fn expand_inline_template(
    template: &str,
    arch: Arch,
    operands: &[InlineOperand],
) -> Result<String, AsmError> {
    let chars: Vec<char> = template.chars().collect();
    let mut out = String::with_capacity(template.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        i += 1;
        match c {
            '{' if arch == Arch::X86_64 => {
                // Keep the first (AT&T) alternative, drop the rest.
                let Some(close) = chars[i..].iter().position(|&c| c == '}') else {
                    return Err(err("unterminated `{` dialect alternative".to_string()));
                };
                let body: String = chars[i..i + close].iter().collect();
                let first = body.split('|').next().unwrap_or("");
                out.push_str(&expand_inline_template(first, arch, operands)?);
                i += close + 1;
            }
            '%' => {
                if chars.get(i) == Some(&'%') {
                    out.push('%');
                    i += 1;
                    continue;
                }
                let mut modifier = None;
                if let Some(&m) = chars.get(i)
                    && m.is_ascii_alphabetic()
                    && chars.get(i + 1).is_some_and(|n| n.is_ascii_digit() || *n == '[')
                {
                    modifier = Some(m);
                    i += 1;
                }
                let operand = if chars.get(i) == Some(&'[') {
                    let Some(close) = chars[i..].iter().position(|&c| c == ']') else {
                        return Err(err("unterminated `%[` operand name".to_string()));
                    };
                    let name: String = chars[i + 1..i + close].iter().collect();
                    i += close + 1;
                    operands
                        .iter()
                        .find(|o| o.name.as_deref() == Some(name.as_str()))
                        .ok_or_else(|| err(format!("undefined named operand `%[{name}]`")))?
                } else if chars.get(i).is_some_and(|c| c.is_ascii_digit()) {
                    let mut n = 0usize;
                    while let Some(d) = chars.get(i).and_then(|c| c.to_digit(10)) {
                        n = n.saturating_mul(10).saturating_add(d as usize);
                        i += 1;
                    }
                    operands
                        .get(n)
                        .ok_or_else(|| err(format!("operand number `%{n}` out of range")))?
                } else if arch == Arch::X86_64 {
                    // A literal register prefix written with a single `%`.
                    out.push('%');
                    continue;
                } else {
                    return Err(err("stray `%` in inline-asm template".to_string()));
                };
                out.push_str(&modify(arch, modifier, &operand.text).map_err(err)?);
            }
            _ => out.push(c),
        }
    }
    Ok(out)
}

/// Expand an inline-asm template and assemble it (into `.text` unless the body switches
/// sections itself).
pub fn assemble_inline(
    template: &str,
    arch: Arch,
    operands: &[InlineOperand],
) -> Result<Module, AsmError> {
    assemble_module(&expand_inline_template(template, arch, operands)?, arch)
}

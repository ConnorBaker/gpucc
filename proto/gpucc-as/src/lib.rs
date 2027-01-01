//! `gpucc-as` — clean-room GNU-`as`-compatible assembler subset for gpucc.
//!
//! Turns `.s` / preprocessed `.S` sources and GNU inline-asm bodies into ELF64 relocatable
//! objects for AArch64 (A64 integer, LSE/LS64 atomics, system, scalar FP and AdvSIMD/NEON) and
//! x86-64 (integer, SSE..SSE4.1, AVX/AVX2 and FMA3 in AT&T syntax), including PIC-safe
//! `.eh_frame` unwind tables generated from `.cfi_*` directives.
//!
//! Pipeline:
//! 1. `lex`: comment stripping, statement splitting, tokenization.
//! 2. `asm`: labels, directives, sections, symbols, fragment layout with x86 branch
//!    relaxation, fixup resolution into bytes or relocations, and `.eh_frame` emission.
//! 3. `aarch64` / `x86_64`: table-driven instruction encoders.
//! 4. `elf`: ELF64 `ET_REL` writer (`.symtab` locals first, `.rela.*`, `.note.GNU-stack`).
//!
//! The behaviour that GNU as exposes in object files (encoding choice, relaxation, which
//! relocations are resolved at assembly time, section-symbol conversion) is verified by
//! `tests/differential_gnu_as.rs` against the real GNU assembler when it is installed, and
//! by `tests/golden_corpus.rs` against its recorded output everywhere else.
//!
//! Deliberately out of scope, and rejected with a diagnostic rather than guessed at:
//! `.macro` / `.irp` / `.include` (run the C preprocessor first for `.S` files), AArch64
//! literal pools (`ldr x0, =value`), SVE / AVX-512, and Intel syntax.
//! x86-64 operands whose size GNU as would guess with a warning (no suffix and no
//! register, immediates that do not fit) are errors here.

#![forbid(unsafe_code)]

mod aarch64;
mod asm;
mod elf;
mod expr;
pub mod inline;
mod lex;
mod x86_64;

use std::fmt;

/// Target architecture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arch {
    Aarch64,
    X86_64,
}

impl Arch {
    /// Architecture of the machine this crate was compiled for, if supported.
    pub fn host() -> Option<Arch> {
        if cfg!(target_arch = "aarch64") {
            Some(Arch::Aarch64)
        } else if cfg!(target_arch = "x86_64") {
            Some(Arch::X86_64)
        } else {
            None
        }
    }

    /// Parse a target name (`aarch64`, `arm64`, `x86_64`, `x86-64`, `amd64`, or a triple
    /// starting with one of those).
    pub fn parse(s: &str) -> Option<Arch> {
        let head = s.split('-').next().unwrap_or(s);
        match head {
            "aarch64" | "arm64" => Some(Arch::Aarch64),
            "x86_64" | "amd64" => Some(Arch::X86_64),
            "x86" if s.starts_with("x86-64") => Some(Arch::X86_64),
            _ => None,
        }
    }
}

/// One assembler diagnostic, attributed to a 1-based source line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub line: usize,
    pub message: String,
}

/// Assembly failure: every diagnostic found, in source order (never empty).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsmError {
    pub diagnostics: Vec<Diagnostic>,
}

impl AsmError {
    /// Line of the first diagnostic.
    pub fn line(&self) -> usize {
        self.diagnostics.first().map_or(0, |d| d.line)
    }
}

impl fmt::Display for AsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, d) in self.diagnostics.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            write!(f, "line {}: {}", d.line, d.message)?;
        }
        Ok(())
    }
}

impl std::error::Error for AsmError {}

/// Symbol binding.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Binding {
    Local,
    Global,
    Weak,
}

/// Where a symbol is defined.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SymbolSection {
    Undefined,
    Absolute,
    Common,
    /// Index into [`Module::sections`].
    Section(usize),
}

/// An entry of the output symbol table (section symbols are synthesized by the ELF writer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Symbol {
    pub name: String,
    pub section: SymbolSection,
    /// Offset within the section, absolute value, or alignment for common symbols.
    pub value: u64,
    pub size: u64,
    pub binding: Binding,
    /// ELF `STT_*` type.
    pub kind: u8,
    /// ELF `STV_*` visibility.
    pub visibility: u8,
}

/// What a relocation refers to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RelocTarget {
    /// Index into [`Module::symbols`].
    Symbol(usize),
    /// The section symbol of [`Module::sections`]`[i]`.
    Section(usize),
}

/// A RELA relocation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Reloc {
    pub offset: u64,
    /// ELF `R_AARCH64_*` / `R_X86_64_*` type number.
    pub rtype: u32,
    pub target: RelocTarget,
    pub addend: i64,
}

/// An assembled section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    /// ELF `SHT_*` type.
    pub kind: u32,
    /// ELF `SHF_*` flags.
    pub flags: u64,
    pub align: u64,
    pub entsize: u64,
    /// Contents (empty for `SHT_NOBITS`).
    pub data: Vec<u8>,
    /// Size in bytes (equals `data.len()` unless `SHT_NOBITS`).
    pub size: u64,
    pub relocs: Vec<Reloc>,
    /// COMDAT group signature, if the section is a group member.
    pub group: Option<String>,
}

/// The result of assembling one translation unit, before ELF serialization. This is the
/// form a compiler back end can splice into its own object writer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Module {
    pub arch: Arch,
    pub sections: Vec<Section>,
    /// Local symbols first, then global and weak ones.
    pub symbols: Vec<Symbol>,
}

impl Module {
    /// Serialize as an ELF64 little-endian `ET_REL` object.
    pub fn to_elf(&self) -> Vec<u8> {
        elf::write(self)
    }

    /// Name of the symbol (or section) a relocation targets.
    pub fn reloc_target_name(&self, r: &Reloc) -> &str {
        match r.target {
            RelocTarget::Symbol(i) => &self.symbols[i].name,
            RelocTarget::Section(i) => &self.sections[i].name,
        }
    }

    /// Look up a section by name.
    pub fn section(&self, name: &str) -> Option<&Section> {
        self.sections.iter().find(|s| s.name == name)
    }
}

/// Assemble GNU-as source into sections, symbols and relocations.
pub fn assemble_module(src: &str, arch: Arch) -> Result<Module, AsmError> {
    asm::assemble_module(src, arch)
}

/// Assemble GNU-as source into an ELF64 relocatable object.
pub fn assemble(src: &str, arch: Arch) -> Result<Vec<u8>, AsmError> {
    Ok(assemble_module(src, arch)?.to_elf())
}

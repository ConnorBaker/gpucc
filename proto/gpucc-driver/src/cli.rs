//! Cycle-Safe GNU `libiberty` `@response` Walker & Unified Multi-Target Clang/GCC/NVCC CLI Parser.
//!
//! Features:
//! 1. **GNU `libiberty` `@response` Expansion**:
//!    - Cycle-safe via a Unix `(dev, ino)` ancestor set (`std::os::unix::fs::MetadataExt`) that
//!      detects direct, mutual, and symlink loops while permitting valid DAG reuse of shared
//!      `@common.rsp` fragments.
//!    - Hard-capped at [`MAX_ARGS`] (`262,144`) to defeat response-file expansion bombs.
//!    - Matches `libiberty/argv.c` `buildargv` with hardened quote/splice semantics: backslash
//!      escaping (`bsquote`) takes precedence even **inside single quotes** (`'foo\'bar'` ->
//!      `foo'bar`), `\` + `\n` / `\r\n` line continuations splice cleanly without injecting
//!      leading `'\n'`, trailing lone `\` at EOF never emits a phantom empty token, and unclosed
//!      single/double quotes return [`CliError::UnterminatedQuote`].
//!    - Non-existent `@file` tokens pass through literally untouched per GNU `expandargv`.
//! 2. **Unified Multi-Target CLI Parser**:
//!    - Supports `--target=aarch64|x86_64|nvptx64|spirv64` (plus full target triples),
//!      `-c`, `-S`, `-E`, `-o`, 5-tier includes (`-iquote`, `-I`, `-isystem`, `-idirafter`),
//!      `-D`, `-U`, `--freestanding`, `-fgpu-rdc` / `-rdc=true|false`,
//!      `-gencode arch=compute_XX,code=sm_XX`, `-arch sm_XX` / `--cuda-gpu-arch`,
//!      `--expt-extended-lambda`, `--expt-relaxed-constexpr`, quote-aware `-Xcompiler`,
//!      GCC `.d` depfile options (`-M`..`-MP`), and `--daemon` / `--socket`.
//! 3. **Language standards**: `-std=<val>`, `--std=<val>`, `-std <val>`, `-ansi` and `-x <lang>`
//!    resolve to a [`LanguageStandard`] per input, which is folded into
//!    [`ParsedCommand::abi_flags_digest`].
//! 4. **`nvcc` persona**: [`parse_argv`] picks a [`DriverPersona`] from `argv[0]` (or
//!    `--driver-mode=`), and the parser accepts `-optf` / `--options-file`, `-ccbin`, the
//!    `-X<tool>` option lists, `-dc`, `-dw`, `-dlink`, `-fatbin`, `-ptx`, `-cubin` and
//!    `--forward-unknown-to-host-compiler`.

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use crate::depfile::{DepTarget, DepfileOptions};
use crate::nvcc_persona::{DriverPersona, NvccPhase};
use crate::standards::LanguageStandard;
use crate::vfs_hash::{ContentDigest128, SipHasher13_128};

/// Hard expansion budget cap (`262,144` arguments) protecting against exponential `@response` DAGs.
pub const MAX_ARGS: usize = 262_144;

/// Supported target compilation architectures.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TargetArch {
    AArch64,
    X86_64,
    Nvptx64,
    Spirv64,
}

impl TargetArch {
    pub const fn host_default() -> Self {
        if cfg!(target_arch = "aarch64") {
            Self::AArch64
        } else {
            Self::X86_64
        }
    }

    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::AArch64 => "aarch64",
            Self::X86_64 => "x86_64",
            Self::Nvptx64 => "nvptx64",
            Self::Spirv64 => "spirv64",
        }
    }

    pub fn parse_triple_or_arch(raw: &str) -> Option<Self> {
        let arch_prefix = raw.split('-').next().unwrap_or(raw);
        match arch_prefix {
            "aarch64" | "arm64" => Some(Self::AArch64),
            "x86_64" | "amd64" => Some(Self::X86_64),
            "nvptx64" | "nvptx" => Some(Self::Nvptx64),
            "spirv64" | "spirv" => Some(Self::Spirv64),
            _ => None,
        }
    }
}

/// Include directory precedence tier (matching Nixpkgs `glibc` `#include_next` ordering).
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IncludeTier {
    Iquote = 1,
    Include = 2,
    Isystem = 3,
    Idirafter = 5,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncludeDir {
    pub tier: IncludeTier,
    pub path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MacroDirective {
    Define { name: String, value: String },
    Undef { name: String },
}

/// Parsed CUDA `-gencode arch=compute_XX,code=sm_YY` target specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GencodeSpec {
    pub virtual_arch: String,
    pub real_code: String,
    pub sm_number: u32,
    pub arch_accelerated: bool, // e.g., `sm_90a`, `sm_100a`, `sm_120a`
    pub emit_cubin: bool,
    pub emit_ptx: bool,
}

/// Complete parsed compiler / daemon invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCommand {
    pub target: TargetArch,
    pub compile_only: bool,
    pub assemble_only: bool,
    pub preprocess_only: bool,
    pub output: Option<PathBuf>,
    pub inputs: Vec<PathBuf>,
    pub include_dirs: Vec<IncludeDir>,
    pub macros: Vec<MacroDirective>,
    pub freestanding: bool,
    pub gpu_rdc: bool,
    pub gencode_specs: Vec<GencodeSpec>,
    pub expt_extended_lambda: bool,
    pub expt_relaxed_constexpr: bool,
    pub host_compiler_args: Vec<String>,
    pub depfile: DepfileOptions,
    pub daemon_mode: bool,
    pub socket_path: Option<PathBuf>,
    pub daemon_window_ms: Option<u64>,
    pub daemon_max_batch: Option<usize>,
    /// Canonical list of ISA / ABI / macro / codegen flags used to isolate ABI-incompatible waves
    /// in the micro-batch coalescer.
    pub codegen_abi_flags: Vec<String>,
    /// Driver this command line is written for: taken from `argv[0]` by [`parse_argv`], passed to
    /// [`parse_cli_as`], or set by `--driver-mode=`.
    pub persona: DriverPersona,
    /// The last `-std=` on the command line, or `None` when there is none or a later `-ansi`
    /// replaced it. Use [`ParsedCommand::effective_language_standard`] for the dialect of an
    /// input.
    pub language_standard: Option<LanguageStandard>,
    /// `-ansi` is in effect: `c90` for C inputs and `c++98` for C++ inputs.
    pub ansi: bool,
    /// The last `-x <language>`, or `None` when there is none or it was `-x none`. It applies to
    /// every input, wherever it appears on the command line.
    pub explicit_language: Option<String>,
    /// `-dlink`, `-fatbin`, `-ptx` or `-cubin`.
    pub nvcc_phase: NvccPhase,
    /// `-ccbin` / `--compiler-bindir`: the host compiler, or the directory holding it.
    pub host_compiler_bindir: Option<PathBuf>,
    /// `-Xlinker` / `--linker-options`.
    pub host_linker_args: Vec<String>,
    /// `-Xptxas` / `--ptxas-options`.
    pub ptxas_args: Vec<String>,
    /// `-Xfatbin` / `--fatbin-options`.
    pub fatbin_args: Vec<String>,
    /// `-Xcudafe`.
    pub cudafe_args: Vec<String>,
    /// `-Xcicc`.
    pub cicc_args: Vec<String>,
    /// `-Xnvlink` / `--nvlink-options`.
    pub nvlink_args: Vec<String>,
    /// `--forward-unknown-to-host-compiler` or `--forward-unknown-opts`: every unrecognised
    /// `-flag` is appended to [`host_compiler_args`](Self::host_compiler_args).
    pub forward_unknown_to_host_compiler: bool,
    /// `--forward-unknown-to-host-linker` or `--forward-unknown-opts`: every unrecognised
    /// `-flag` is appended to [`host_linker_args`](Self::host_linker_args).
    pub forward_unknown_to_host_linker: bool,
    /// `-optf` / `--options-file` values that reached [`parse_cli`] without being expanded.
    /// [`expand_response_args`] expands them in place, so this is empty after
    /// [`parse_cli_with_response_files`] or [`parse_argv`].
    pub options_files: Vec<PathBuf>,
    /// `--version`, or `-V` under the `nvcc` persona.
    pub print_version: bool,
    /// `-v` / `--verbose`.
    pub verbose: bool,
    /// `--dryrun`: list the commands without running them.
    pub dry_run: bool,
    /// `--keep` / `--save-temps`: keep intermediate files.
    pub keep_intermediates: bool,
    /// `--keep-dir <dir>`: where intermediate files go.
    pub keep_dir: Option<PathBuf>,
    /// `--threads <n>` / `-t <n>`: parallel compilation steps, where 0 means one per core.
    pub threads: Option<u32>,
}

impl Default for ParsedCommand {
    fn default() -> Self {
        Self {
            target: TargetArch::host_default(),
            compile_only: false,
            assemble_only: false,
            preprocess_only: false,
            output: None,
            inputs: Vec::new(),
            include_dirs: Vec::new(),
            macros: Vec::new(),
            freestanding: false,
            gpu_rdc: false,
            gencode_specs: Vec::new(),
            expt_extended_lambda: false,
            expt_relaxed_constexpr: false,
            host_compiler_args: Vec::new(),
            depfile: DepfileOptions::default(),
            daemon_mode: false,
            socket_path: None,
            daemon_window_ms: None,
            daemon_max_batch: None,
            codegen_abi_flags: Vec::new(),
            persona: DriverPersona::GpuccNg,
            language_standard: None,
            ansi: false,
            explicit_language: None,
            nvcc_phase: NvccPhase::Default,
            host_compiler_bindir: None,
            host_linker_args: Vec::new(),
            ptxas_args: Vec::new(),
            fatbin_args: Vec::new(),
            cudafe_args: Vec::new(),
            cicc_args: Vec::new(),
            nvlink_args: Vec::new(),
            forward_unknown_to_host_compiler: false,
            forward_unknown_to_host_linker: false,
            options_files: Vec::new(),
            print_version: false,
            verbose: false,
            dry_run: false,
            keep_intermediates: false,
            keep_dir: None,
            threads: None,
        }
    }
}

impl ParsedCommand {
    /// The dialect `input` is compiled as, or `None` when it is not a C, C++ or CUDA source.
    ///
    /// The language comes from `-x <language>` when given, otherwise from the file extension as
    /// the [`persona`](Self::persona) reads it (`g++` compiles `.c` as C++). `-ansi` or `-std=`
    /// then picks the dialect. A `-std=` for the other language is ignored, as GCC does when
    /// `-std=c++17` meets a C file, and the input keeps its default.
    pub fn effective_language_standard(&self, input: &Path) -> Option<LanguageStandard> {
        let default = match &self.explicit_language {
            Some(language) => LanguageStandard::default_for_extension(language)?,
            None => self
                .persona
                .default_standard_for(input.extension()?.to_str()?)?,
        };
        if self.ansi {
            return Some(LanguageStandard::ansi_for(default.family()));
        }
        match self.language_standard {
            Some(explicit) if explicit.family() == default.family() => Some(explicit),
            _ => Some(default),
        }
    }

    /// The distinct dialects of all source inputs, sorted.
    pub fn effective_language_standards(&self) -> Vec<LanguageStandard> {
        let mut standards: Vec<LanguageStandard> = self
            .inputs
            .iter()
            .filter_map(|input| self.effective_language_standard(input))
            .collect();
        standards.sort_unstable();
        standards.dedup();
        standards
    }

    /// Deterministic 128-bit digest of target + ABI/ISA/macro/CUDA codegen flags for wave partitioning.
    ///
    /// The language dialect is part of it twice over: the explicit `-std=` / `-ansi` / `-x`
    /// selection, and the dialect each input resolves to. Two commands therefore share a digest
    /// only when their translation units agree on the dialect, so a header or template cache
    /// built for `c11` is never reused for `c23`, nor one for `c++17` for `c++20`.
    pub fn abi_flags_digest(&self) -> ContentDigest128 {
        let mut h = SipHasher13_128::new();
        h.update_len_prefixed(b"gpucc.cli.abi_flags.v3");
        h.update_len_prefixed(self.target.canonical_name().as_bytes());
        h.update(&[
            self.freestanding as u8,
            self.gpu_rdc as u8,
            self.expt_extended_lambda as u8,
            self.expt_relaxed_constexpr as u8,
        ]);
        h.update_u64(self.gencode_specs.len() as u64);
        for spec in &self.gencode_specs {
            h.update_len_prefixed(spec.virtual_arch.as_bytes());
            h.update_len_prefixed(spec.real_code.as_bytes());
            h.update_u32(spec.sm_number);
            h.update(&[
                spec.arch_accelerated as u8,
                spec.emit_cubin as u8,
                spec.emit_ptx as u8,
            ]);
        }
        h.update_u64(self.macros.len() as u64);
        for m in &self.macros {
            match m {
                MacroDirective::Define { name, value } => {
                    h.update(&[1]);
                    h.update_len_prefixed(name.as_bytes());
                    h.update_len_prefixed(value.as_bytes());
                }
                MacroDirective::Undef { name } => {
                    h.update(&[2]);
                    h.update_len_prefixed(name.as_bytes());
                }
            }
        }
        h.update_u64(self.codegen_abi_flags.len() as u64);
        for flag in &self.codegen_abi_flags {
            h.update_len_prefixed(flag.as_bytes());
        }

        // Language dialect: the explicit selection, then what each input resolves to.
        h.update(&[
            self.language_standard.map_or(0, LanguageStandard::abi_code),
            self.ansi as u8,
            self.nvcc_phase.abi_code(),
        ]);
        match &self.explicit_language {
            Some(language) => {
                h.update(&[1]);
                h.update_len_prefixed(language.as_bytes());
            }
            None => h.update(&[0]),
        }
        let effective = self.effective_language_standards();
        h.update_u64(effective.len() as u64);
        for standard in effective {
            h.update(&[standard.abi_code()]);
        }

        // Options for the device tools change the device code inside the object file.
        for tool_args in [
            &self.ptxas_args,
            &self.fatbin_args,
            &self.cudafe_args,
            &self.cicc_args,
            &self.nvlink_args,
        ] {
            h.update_u64(tool_args.len() as u64);
            for tool_arg in tool_args {
                h.update_len_prefixed(tool_arg.as_bytes());
            }
        }
        h.finalize()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliError {
    ResponseFileCycle {
        path: PathBuf,
        dev: u64,
        ino: u64,
    },
    ResponseFileIo {
        path: PathBuf,
        message: String,
    },
    TooManyArguments {
        limit: usize,
    },
    UnterminatedQuote {
        quote: char,
    },
    MissingFlagValue {
        flag: String,
    },
    UnsupportedTarget {
        target: String,
    },
    InvalidBooleanFlag {
        flag: String,
        value: String,
    },
    InvalidGencodeSpec {
        spec: String,
    },
    InvalidNumericFlag {
        flag: String,
        value: String,
    },
    UnsupportedLanguageStandard {
        value: String,
    },
    UnsupportedDriverMode {
        value: String,
    },
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ResponseFileCycle { path, dev, ino } => write!(
                f,
                "cycle detected in @response file '{}' (dev={dev}, ino={ino})",
                path.display()
            ),
            Self::ResponseFileIo { path, message } => {
                write!(
                    f,
                    "failed reading @response file '{}': {message}",
                    path.display()
                )
            }
            Self::TooManyArguments { limit } => {
                write!(f, "expanded argument count exceeded MAX_ARGS ({limit})")
            }
            Self::UnterminatedQuote { quote } => {
                write!(f, "unterminated {quote} quote in arguments")
            }
            Self::MissingFlagValue { flag } => write!(f, "missing argument after '{flag}'"),
            Self::UnsupportedTarget { target } => write!(f, "unsupported --target '{target}'"),
            Self::InvalidBooleanFlag { flag, value } => {
                write!(f, "invalid boolean value '{value}' for '{flag}'")
            }
            Self::InvalidGencodeSpec { spec } => {
                write!(f, "invalid -gencode specification '{spec}'")
            }
            Self::InvalidNumericFlag { flag, value } => {
                write!(f, "invalid numeric value '{value}' for '{flag}'")
            }
            Self::UnsupportedLanguageStandard { value } => {
                write!(f, "unsupported language standard '-std={value}'")
            }
            Self::UnsupportedDriverMode { value } => {
                write!(f, "unsupported '--driver-mode={value}'")
            }
        }
    }
}

impl std::error::Error for CliError {}

// ============================================================
// Cycle-Safe & Budget-Capped GNU `libiberty` `@response` Expander
// ============================================================

/// Expand recursive `@response` arguments according to GNU `libiberty` (`expandargv` + `buildargv`),
/// enforcing `(dev, ino)` ancestor cycle detection and [`MAX_ARGS`] (`262,144`) total budget.
///
/// NVCC options files are expanded the same way: `-optf <file>,...`, `--options-file <file>,...`
/// and their `=<file>` forms are replaced by the options the files contain. The files are split
/// into options like `@response` files, may use `@response` and `-optf` themselves, and share the
/// cycle detection and the budget. Unlike a missing `@file`, which stays a literal argument, a
/// missing options file is an error, as it is for `nvcc`.
pub fn expand_response_args(raw_args: &[String]) -> Result<Vec<String>, CliError> {
    if raw_args.len() > MAX_ARGS {
        return Err(CliError::TooManyArguments { limit: MAX_ARGS });
    }
    let mut out = Vec::with_capacity(raw_args.len());
    let mut ancestors: HashSet<(u64, u64)> = HashSet::new();
    expand_arg_stream(raw_args, &mut ancestors, &mut out)?;
    Ok(out)
}

/// Expand a run of arguments, replacing `-optf` / `--options-file` (with its value) and `@file`.
fn expand_arg_stream(
    args: &[String],
    ancestors: &mut HashSet<(u64, u64)>,
    out: &mut Vec<String>,
) -> Result<(), CliError> {
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let (options_files, consumed) = match match_valued_flag(arg, &OPTIONS_FILE_FLAGS) {
            Some(Some(inline)) => (Some(inline), 1),
            // A trailing `-optf` with no value stays as it is; `parse_cli` reports it.
            Some(None) => match args.get(i + 1) {
                Some(next) => (Some(next.as_str()), 2),
                None => (None, 1),
            },
            None => (None, 1),
        };
        match options_files {
            Some(list) => {
                for file in list.split(',').filter(|file| !file.is_empty()) {
                    expand_options_file(Path::new(file), ancestors, out)?;
                }
            }
            None => expand_one_arg(arg, ancestors, out)?,
        }
        i += consumed;
    }
    Ok(())
}

fn expand_options_file(
    path: &Path,
    ancestors: &mut HashSet<(u64, u64)>,
    out: &mut Vec<String>,
) -> Result<(), CliError> {
    let meta = fs::metadata(path).map_err(|e| CliError::ResponseFileIo {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    if !meta.is_file() {
        return Err(CliError::ResponseFileIo {
            path: path.to_path_buf(),
            message: "options file is not a regular file".to_string(),
        });
    }
    expand_file_once(path, (meta.dev(), meta.ino()), ancestors, out)
}

/// Expand one file, failing if it is already being expanded further up the include chain.
fn expand_file_once(
    path: &Path,
    key: (u64, u64),
    ancestors: &mut HashSet<(u64, u64)>,
    out: &mut Vec<String>,
) -> Result<(), CliError> {
    if !ancestors.insert(key) {
        return Err(CliError::ResponseFileCycle {
            path: path.to_path_buf(),
            dev: key.0,
            ino: key.1,
        });
    }
    let result = expand_response_file(path, ancestors, out);
    ancestors.remove(&key);
    result
}

fn expand_one_arg(
    arg: &str,
    ancestors: &mut HashSet<(u64, u64)>,
    out: &mut Vec<String>,
) -> Result<(), CliError> {
    if let Some(file_part) = arg.strip_prefix('@') {
        if !file_part.is_empty() {
            let rsp_path = Path::new(file_part);
            match fs::metadata(rsp_path) {
                Ok(meta) if meta.is_file() => {
                    return expand_file_once(rsp_path, (meta.dev(), meta.ino()), ancestors, out);
                }
                Ok(_) => {
                    // Directory or special non-regular node: GNU `expandargv` leaves literal `@...`.
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    // Non-existent file: GNU `expandargv` leaves literal `@...` untouched.
                }
                Err(e) => {
                    return Err(CliError::ResponseFileIo {
                        path: rsp_path.to_path_buf(),
                        message: e.to_string(),
                    });
                }
            }
        }
    }

    if out.len() >= MAX_ARGS {
        return Err(CliError::TooManyArguments { limit: MAX_ARGS });
    }
    out.push(arg.to_string());
    Ok(())
}

fn expand_response_file(
    rsp_path: &Path,
    ancestors: &mut HashSet<(u64, u64)>,
    out: &mut Vec<String>,
) -> Result<(), CliError> {
    let content = fs::read_to_string(rsp_path).map_err(|e| CliError::ResponseFileIo {
        path: rsp_path.to_path_buf(),
        message: e.to_string(),
    })?;
    let remaining_budget = MAX_ARGS.saturating_sub(out.len());
    let tokens = tokenize_libiberty_buildargv(&content, remaining_budget)?;
    expand_arg_stream(&tokens, ancestors, out)
}

#[inline]
fn is_libiberty_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c')
}

/// Consume `\n` or `\r\n` immediately following a `\` line-continuation character.
fn try_consume_line_continuation(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> bool {
    match chars.peek().copied() {
        Some('\n') => {
            chars.next();
            true
        }
        Some('\r') => {
            let mut lookahead = chars.clone();
            lookahead.next();
            if lookahead.peek() == Some(&'\n') {
                chars.next();
                chars.next();
            } else {
                chars.next();
            }
            true
        }
        _ => false,
    }
}

/// Tokenize response file text matching GNU `libiberty/argv.c` `buildargv()`:
/// - `bsquote` (`\\`) is evaluated BEFORE `squote` (`'`) and `dquote` (`"`), so `\'` inside single
///   quotes yields a literal `'` without terminating the single-quoted span;
/// - `\` + `\n` / `\r\n` line continuations splice cleanly without injecting `'\n'`;
/// - Trailing whitespace + lone `\` at EOF does not emit a phantom `""` token;
/// - Unclosed single or double quotes return [`CliError::UnterminatedQuote`].
pub fn tokenize_libiberty_buildargv(
    input: &str,
    max_tokens: usize,
) -> Result<Vec<String>, CliError> {
    let mut args: Vec<String> = Vec::new();
    let mut chars = input.chars().peekable();

    while let Some(&ch) = chars.peek() {
        if is_libiberty_space(ch) {
            chars.next();
            continue;
        }
        // Elide top-level `\<newline>` continuations between arguments and trailing lone `\` at EOF.
        if ch == '\\' {
            let mut lookahead = chars.clone();
            lookahead.next();
            match lookahead.peek().copied() {
                None => {
                    chars.next();
                    break;
                }
                Some('\n') => {
                    chars.next();
                    chars.next();
                    continue;
                }
                Some('\r') => {
                    chars.next();
                    try_consume_line_continuation(&mut chars);
                    continue;
                }
                _ => {}
            }
        }

        let mut arg = String::new();
        let mut squote = false;
        let mut dquote = false;
        let mut bsquote = false;
        let mut saw_quote = false;
        let mut pushed_any = false;

        while let Some(c) = chars.next() {
            if is_libiberty_space(c) && !squote && !dquote && !bsquote {
                break;
            }
            if bsquote {
                bsquote = false;
                arg.push(c);
                pushed_any = true;
            } else if c == '\\' {
                if !squote && try_consume_line_continuation(&mut chars) {
                    continue;
                }
                bsquote = true;
            } else if squote {
                if c == '\'' {
                    squote = false;
                } else {
                    arg.push(c);
                    pushed_any = true;
                }
            } else if dquote {
                if c == '"' {
                    dquote = false;
                } else {
                    arg.push(c);
                    pushed_any = true;
                }
            } else if c == '\'' {
                squote = true;
                saw_quote = true;
            } else if c == '"' {
                dquote = true;
                saw_quote = true;
            } else {
                arg.push(c);
                pushed_any = true;
            }
        }

        if squote {
            return Err(CliError::UnterminatedQuote { quote: '\'' });
        }
        if dquote {
            return Err(CliError::UnterminatedQuote { quote: '"' });
        }

        if pushed_any || saw_quote {
            if args.len() >= max_tokens {
                return Err(CliError::TooManyArguments { limit: MAX_ARGS });
            }
            args.push(arg);
        }
    }

    Ok(args)
}

// ============================================================
// Unified Multi-Target Clang / GCC / NVCC CLI Parser
// ============================================================

/// Expand `@response` files and parse the resulting unified CLI argument list.
pub fn parse_cli_with_response_files(raw_args: &[String]) -> Result<ParsedCommand, CliError> {
    let expanded = expand_response_args(raw_args)?;
    parse_cli(&expanded)
}

/// Parse a full `argv`, including `argv[0]`: pick the [`DriverPersona`] from the program name,
/// expand `@response` and options files, then parse. A `--driver-mode=` argument overrides the
/// persona taken from the name.
pub fn parse_argv(argv: &[String]) -> Result<ParsedCommand, CliError> {
    let Some((argv0, rest)) = argv.split_first() else {
        return Ok(ParsedCommand::default());
    };
    let expanded = expand_response_args(rest)?;
    parse_cli_as(DriverPersona::from_argv0(argv0), &expanded)
}

/// Parse an already-expanded CLI argument slice (excluding `argv[0]`).
pub fn parse_cli(args: &[String]) -> Result<ParsedCommand, CliError> {
    parse_cli_as(DriverPersona::GpuccNg, args)
}

/// Parse an already-expanded CLI argument slice (excluding `argv[0]`) for a given persona.
pub fn parse_cli_as(persona: DriverPersona, args: &[String]) -> Result<ParsedCommand, CliError> {
    let mut cmd = ParsedCommand {
        persona,
        ..ParsedCommand::default()
    };
    let mut explicit_dash_e = false;
    let mut saw_capital_v = false;
    let mut unknown_flags: Vec<String> = Vec::new();
    let mut i = 0usize;

    let next_val = |idx: &mut usize, flag: &str| -> Result<String, CliError> {
        *idx += 1;
        args.get(*idx)
            .cloned()
            .ok_or_else(|| CliError::MissingFlagValue {
                flag: flag.to_string(),
            })
    };

    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--" => {
                for rest in &args[i + 1..] {
                    cmd.inputs.push(PathBuf::from(rest));
                }
                break;
            }
            "-c" => cmd.compile_only = true,
            "-S" => cmd.assemble_only = true,
            "-E" => {
                explicit_dash_e = true;
                cmd.preprocess_only = true;
            }
            "-o" => {
                cmd.output = Some(PathBuf::from(next_val(&mut i, "-o")?));
            }
            "--target" | "-target" => {
                let val = next_val(&mut i, arg)?;
                cmd.target = TargetArch::parse_triple_or_arch(&val)
                    .ok_or(CliError::UnsupportedTarget { target: val })?;
            }
            "--freestanding" | "-ffreestanding" => {
                cmd.freestanding = true;
                cmd.codegen_abi_flags.push("--freestanding".to_string());
            }
            "-fgpu-rdc" => {
                cmd.gpu_rdc = true;
                cmd.codegen_abi_flags.push("-fgpu-rdc".to_string());
            }
            "-fno-gpu-rdc" => {
                cmd.gpu_rdc = false;
                cmd.codegen_abi_flags.push("-fno-gpu-rdc".to_string());
            }
            "-rdc" | "--relocatable-device-code" => {
                let val = next_val(&mut i, arg)?;
                cmd.gpu_rdc = parse_bool_flag(arg, &val)?;
                cmd.codegen_abi_flags
                    .push(format!("-rdc={}", cmd.gpu_rdc));
            }
            "--expt-extended-lambda" | "-expt-extended-lambda" | "--extended-lambda" => {
                cmd.expt_extended_lambda = true;
                cmd.codegen_abi_flags
                    .push("--expt-extended-lambda".to_string());
            }
            "--expt-relaxed-constexpr" | "-expt-relaxed-constexpr" => {
                cmd.expt_relaxed_constexpr = true;
                cmd.codegen_abi_flags
                    .push("--expt-relaxed-constexpr".to_string());
            }
            "-gencode" | "--generate-code" => {
                let spec_str = next_val(&mut i, arg)?;
                let parsed = parse_gencode_clause(&spec_str)?;
                cmd.gencode_specs.extend(parsed);
            }
            "-arch" | "--gpu-architecture" | "--cuda-gpu-arch" => {
                let sm_str = next_val(&mut i, arg)?;
                let parsed = parse_shorthand_cuda_arch(&sm_str)?;
                cmd.gencode_specs.push(parsed);
            }
            "--preprocess" => {
                explicit_dash_e = true;
                cmd.preprocess_only = true;
            }
            "-V" => saw_capital_v = true,
            "--daemon" => cmd.daemon_mode = true,
            "--socket" => {
                cmd.socket_path = Some(PathBuf::from(next_val(&mut i, "--socket")?));
            }
            // Include directories (separate arg form)
            "-iquote" => cmd.include_dirs.push(IncludeDir {
                tier: IncludeTier::Iquote,
                path: PathBuf::from(next_val(&mut i, "-iquote")?),
            }),
            "-I" => cmd.include_dirs.push(IncludeDir {
                tier: IncludeTier::Include,
                path: PathBuf::from(next_val(&mut i, "-I")?),
            }),
            "-isystem" | "-cxx-isystem" => cmd.include_dirs.push(IncludeDir {
                tier: IncludeTier::Isystem,
                path: PathBuf::from(next_val(&mut i, arg)?),
            }),
            "-idirafter" => cmd.include_dirs.push(IncludeDir {
                tier: IncludeTier::Idirafter,
                path: PathBuf::from(next_val(&mut i, "-idirafter")?),
            }),
            // Preprocessor macros (separate arg form)
            "-D" => {
                let spec = next_val(&mut i, "-D")?;
                push_define_directive(&mut cmd, &spec);
            }
            "-U" => {
                let name = next_val(&mut i, "-U")?;
                push_undef_directive(&mut cmd, &name);
            }
            // GCC Makefile dependency flags
            "-M" => {
                cmd.depfile.enabled = true;
                cmd.depfile.preprocess_only = true;
                cmd.depfile.exclude_system = false;
                cmd.preprocess_only = true;
            }
            "-MM" => {
                cmd.depfile.enabled = true;
                cmd.depfile.preprocess_only = true;
                cmd.depfile.exclude_system = true;
                cmd.preprocess_only = true;
            }
            "-MD" => {
                cmd.depfile.enabled = true;
                cmd.depfile.preprocess_only = false;
                cmd.depfile.exclude_system = false;
                cmd.preprocess_only = explicit_dash_e;
            }
            "-MMD" => {
                cmd.depfile.enabled = true;
                cmd.depfile.preprocess_only = false;
                cmd.depfile.exclude_system = true;
                cmd.preprocess_only = explicit_dash_e;
            }
            "-MP" => cmd.depfile.phony_targets = true,
            "-MF" => {
                cmd.depfile.output_file = Some(PathBuf::from(next_val(&mut i, "-MF")?));
            }
            "-MT" => {
                cmd.depfile
                    .targets
                    .push(DepTarget::LiteralMt(next_val(&mut i, "-MT")?));
            }
            "-MQ" => {
                cmd.depfile
                    .targets
                    .push(DepTarget::QuotedMq(next_val(&mut i, "-MQ")?));
            }
            _ => {
                if parse_standard_or_nvcc_flag(&mut cmd, args, &mut i)? {
                    // Consumed, along with its value if it takes one.
                } else if let Some(val) = arg.strip_prefix("--target=") {
                    cmd.target = TargetArch::parse_triple_or_arch(val).ok_or_else(|| {
                        CliError::UnsupportedTarget {
                            target: val.to_string(),
                        }
                    })?;
                } else if let Some(val) = arg
                    .strip_prefix("-rdc=")
                    .or_else(|| arg.strip_prefix("--relocatable-device-code="))
                {
                    cmd.gpu_rdc = parse_bool_flag("-rdc", val)?;
                    cmd.codegen_abi_flags
                        .push(format!("-rdc={}", cmd.gpu_rdc));
                } else if let Some(spec_str) = arg
                    .strip_prefix("-gencode=")
                    .or_else(|| arg.strip_prefix("--generate-code="))
                {
                    let parsed = parse_gencode_clause(spec_str)?;
                    cmd.gencode_specs.extend(parsed);
                } else if let Some(sm_str) = arg
                    .strip_prefix("--cuda-gpu-arch=")
                    .or_else(|| arg.strip_prefix("--gpu-architecture="))
                    .or_else(|| arg.strip_prefix("-arch="))
                {
                    let parsed = parse_shorthand_cuda_arch(sm_str)?;
                    cmd.gencode_specs.push(parsed);
                } else if let Some(sock) = arg.strip_prefix("--socket=") {
                    cmd.socket_path = Some(PathBuf::from(sock));
                } else if let Some(ms_str) = arg.strip_prefix("--window-ms=") {
                    let ms = ms_str
                        .parse::<u64>()
                        .map_err(|_| CliError::InvalidNumericFlag {
                            flag: "--window-ms".to_string(),
                            value: ms_str.to_string(),
                        })?;
                    cmd.daemon_window_ms = Some(ms);
                } else if let Some(mb_str) = arg.strip_prefix("--max-batch=") {
                    let mb =
                        mb_str
                            .parse::<usize>()
                            .map_err(|_| CliError::InvalidNumericFlag {
                                flag: "--max-batch".to_string(),
                                value: mb_str.to_string(),
                            })?;
                    cmd.daemon_max_batch = Some(mb);
                } else if let Some(rest) = arg.strip_prefix("-iquote") {
                    cmd.include_dirs.push(IncludeDir {
                        tier: IncludeTier::Iquote,
                        path: PathBuf::from(rest),
                    });
                } else if let Some(rest) = arg.strip_prefix("-isystem") {
                    cmd.include_dirs.push(IncludeDir {
                        tier: IncludeTier::Isystem,
                        path: PathBuf::from(rest),
                    });
                } else if let Some(rest) = arg.strip_prefix("-idirafter") {
                    cmd.include_dirs.push(IncludeDir {
                        tier: IncludeTier::Idirafter,
                        path: PathBuf::from(rest),
                    });
                } else if let Some(rest) = arg.strip_prefix("-I") {
                    cmd.include_dirs.push(IncludeDir {
                        tier: IncludeTier::Include,
                        path: PathBuf::from(rest),
                    });
                } else if let Some(rest) = arg.strip_prefix("-D") {
                    push_define_directive(&mut cmd, rest);
                } else if let Some(rest) = arg.strip_prefix("-U") {
                    push_undef_directive(&mut cmd, rest);
                } else if let Some(rest) = arg.strip_prefix("-MF") {
                    cmd.depfile.output_file = Some(PathBuf::from(rest));
                } else if let Some(rest) = arg.strip_prefix("-MT") {
                    cmd.depfile.targets.push(DepTarget::LiteralMt(rest.to_string()));
                } else if let Some(rest) = arg.strip_prefix("-MQ") {
                    cmd.depfile.targets.push(DepTarget::QuotedMq(rest.to_string()));
                } else if let Some(rest) = arg.strip_prefix("-o") {
                    cmd.output = Some(PathBuf::from(rest));
                } else if arg.starts_with('-') && arg.len() > 1 {
                    record_if_abi_flag(&mut cmd.codegen_abi_flags, arg);
                    unknown_flags.push(arg.to_string());
                } else {
                    cmd.inputs.push(PathBuf::from(arg));
                }
            }
        }
        i += 1;
    }

    // `-V` prints the version for `nvcc` only, whichever side of `--driver-mode=` it was on.
    if saw_capital_v {
        if cmd.persona.is_nvcc() {
            cmd.print_version = true;
        } else {
            unknown_flags.push("-V".to_string());
        }
    }
    // NVCC forwards every option it does not know, wherever the forwarding flag appears.
    if cmd.forward_unknown_to_host_compiler {
        cmd.host_compiler_args.extend(unknown_flags.iter().cloned());
    }
    if cmd.forward_unknown_to_host_linker {
        cmd.host_linker_args.extend(unknown_flags);
    }

    Ok(cmd)
}

/// `-optf` / `--options-file`, shared by the expander and the parser.
const OPTIONS_FILE_FLAGS: [&str; 2] = ["-optf", "--options-file"];

/// Match `arg` against flags that take a value, written either `flag value` or `flag=value`.
/// Returns `Some(None)` for the bare flag, whose value is the next argument, and
/// `Some(Some(value))` for the `=` form.
fn match_valued_flag<'a>(arg: &'a str, names: &[&str]) -> Option<Option<&'a str>> {
    names.iter().find_map(|name| {
        let rest = arg.strip_prefix(name)?;
        if rest.is_empty() {
            Some(None)
        } else {
            rest.strip_prefix('=').map(Some)
        }
    })
}

/// The value of a flag matched by [`match_valued_flag`]: the inline one, or the next argument.
fn valued_flag_value(
    args: &[String],
    i: &mut usize,
    inline: Option<&str>,
) -> Result<String, CliError> {
    if let Some(value) = inline {
        return Ok(value.to_string());
    }
    let flag = &args[*i];
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| CliError::MissingFlagValue { flag: flag.clone() })
}

/// The `-X<tool>` option lists of `nvcc` and the tool each one feeds.
#[derive(Copy, Clone)]
enum ToolOptions {
    HostCompiler,
    HostLinker,
    Ptxas,
    Fatbin,
    Cudafe,
    Cicc,
    Nvlink,
}

const TOOL_OPTION_FLAGS: [(&[&str], ToolOptions); 7] = [
    (&["-Xcompiler", "--compiler-options"], ToolOptions::HostCompiler),
    (&["-Xlinker", "--linker-options"], ToolOptions::HostLinker),
    (&["-Xptxas", "--ptxas-options"], ToolOptions::Ptxas),
    (&["-Xfatbin", "--fatbin-options"], ToolOptions::Fatbin),
    (&["-Xcudafe"], ToolOptions::Cudafe),
    (&["-Xcicc"], ToolOptions::Cicc),
    (&["-Xnvlink", "--nvlink-options"], ToolOptions::Nvlink),
];

/// Parse `args[*i]` if it is a language-standard flag or an `nvcc` flag, consuming the following
/// argument as well when the flag takes its value from there. Returns `false` when the argument
/// is something else.
fn parse_standard_or_nvcc_flag(
    cmd: &mut ParsedCommand,
    args: &[String],
    i: &mut usize,
) -> Result<bool, CliError> {
    let arg = args[*i].as_str();

    // Flags without a value.
    match arg {
        "-ansi" => {
            cmd.ansi = true;
            cmd.language_standard = None;
            cmd.codegen_abi_flags.push("-ansi".to_string());
        }
        // NVCC documents `-dc` as `-rdc=true -c` and `-dw` as `-rdc=false -c`.
        "-dc" | "--device-c" => set_device_compile(cmd, true),
        "-dw" | "--device-w" => set_device_compile(cmd, false),
        "-dlink" | "--device-link" => cmd.nvcc_phase = NvccPhase::DeviceLink,
        "-fatbin" | "--fatbin" => cmd.nvcc_phase = NvccPhase::Fatbin,
        "-ptx" | "--ptx" => cmd.nvcc_phase = NvccPhase::Ptx,
        "-cubin" | "--cubin" => cmd.nvcc_phase = NvccPhase::Cubin,
        // CMake writes these with a single dash (`-forward-unknown-to-host-compiler`).
        "--forward-unknown-to-host-compiler" | "-forward-unknown-to-host-compiler" => {
            cmd.forward_unknown_to_host_compiler = true;
        }
        "--forward-unknown-to-host-linker" | "-forward-unknown-to-host-linker" => {
            cmd.forward_unknown_to_host_linker = true;
        }
        "--forward-unknown-opts" | "-forward-unknown-opts" => {
            cmd.forward_unknown_to_host_compiler = true;
            cmd.forward_unknown_to_host_linker = true;
        }
        "--version" => cmd.print_version = true,
        "-v" | "--verbose" => cmd.verbose = true,
        "--dryrun" | "-dryrun" => cmd.dry_run = true,
        "--keep" | "-keep" | "--save-temps" | "-save-temps" => cmd.keep_intermediates = true,
        "--compile" => cmd.compile_only = true,
        _ => return parse_valued_standard_or_nvcc_flag(cmd, args, i),
    }
    Ok(true)
}

fn set_device_compile(cmd: &mut ParsedCommand, relocatable: bool) {
    cmd.gpu_rdc = relocatable;
    cmd.compile_only = true;
    cmd.codegen_abi_flags.push(format!("-rdc={relocatable}"));
}

fn parse_valued_standard_or_nvcc_flag(
    cmd: &mut ParsedCommand,
    args: &[String],
    i: &mut usize,
) -> Result<bool, CliError> {
    let arg = args[*i].as_str();

    if let Some(inline) = match_valued_flag(arg, &["-std", "--std"]) {
        let value = valued_flag_value(args, i, inline)?;
        let standard = LanguageStandard::parse(&value)
            .ok_or(CliError::UnsupportedLanguageStandard { value })?;
        cmd.language_standard = Some(standard);
        cmd.ansi = false;
        // The canonical spelling, so `-std=c18` and `-std=iso9899:2017` share a wave with `c17`.
        cmd.codegen_abi_flags.push(standard.canonical_flag());
    } else if let Some(inline) = match_valued_flag(arg, &OPTIONS_FILE_FLAGS) {
        let value = valued_flag_value(args, i, inline)?;
        cmd.options_files.extend(
            value
                .split(',')
                .filter(|file| !file.is_empty())
                .map(PathBuf::from),
        );
    } else if let Some(inline) = match_valued_flag(arg, &["-ccbin", "--compiler-bindir"]) {
        cmd.host_compiler_bindir = Some(PathBuf::from(valued_flag_value(args, i, inline)?));
    } else if let Some((inline, tool)) = TOOL_OPTION_FLAGS
        .iter()
        .find_map(|(names, tool)| Some((match_valued_flag(arg, names)?, *tool)))
    {
        let value = valued_flag_value(args, i, inline)?;
        match tool {
            ToolOptions::HostCompiler => ingest_xcompiler_value(cmd, &value)?,
            ToolOptions::HostLinker => cmd.host_linker_args.extend(split_xcompiler_tokens(&value)?),
            ToolOptions::Ptxas => cmd.ptxas_args.extend(split_xcompiler_tokens(&value)?),
            ToolOptions::Fatbin => cmd.fatbin_args.extend(split_xcompiler_tokens(&value)?),
            ToolOptions::Cudafe => cmd.cudafe_args.extend(split_xcompiler_tokens(&value)?),
            ToolOptions::Cicc => cmd.cicc_args.extend(split_xcompiler_tokens(&value)?),
            ToolOptions::Nvlink => cmd.nvlink_args.extend(split_xcompiler_tokens(&value)?),
        }
    } else if let Some(inline) = match_valued_flag(arg, &["--keep-dir", "-keep-dir"]) {
        cmd.keep_dir = Some(PathBuf::from(valued_flag_value(args, i, inline)?));
    } else if let Some(inline) = match_valued_flag(arg, &["--threads"]) {
        let value = valued_flag_value(args, i, inline)?;
        cmd.threads = Some(parse_thread_count("--threads", &value)?);
    } else if arg == "-t" && args.get(*i + 1).is_some_and(|next| is_all_digits(next)) {
        // `-t <n>` is nvcc's `--threads`. A `-t` not followed by a number is left alone.
        *i += 1;
        cmd.threads = Some(parse_thread_count("-t", &args[*i])?);
    } else if let Some(value) = arg.strip_prefix("--driver-mode=") {
        cmd.persona =
            DriverPersona::from_driver_mode(value).ok_or_else(|| CliError::UnsupportedDriverMode {
                value: value.to_string(),
            })?;
    } else if let Some(inline) = match_valued_flag(arg, &["--output-file"]) {
        cmd.output = Some(PathBuf::from(valued_flag_value(args, i, inline)?));
    } else if let Some(inline) = match_valued_flag(arg, &["--include-path"]) {
        for dir in split_nvcc_list(&valued_flag_value(args, i, inline)?) {
            cmd.include_dirs.push(IncludeDir {
                tier: IncludeTier::Include,
                path: PathBuf::from(dir),
            });
        }
    } else if let Some(inline) = match_valued_flag(arg, &["--system-include"]) {
        for dir in split_nvcc_list(&valued_flag_value(args, i, inline)?) {
            cmd.include_dirs.push(IncludeDir {
                tier: IncludeTier::Isystem,
                path: PathBuf::from(dir),
            });
        }
    } else if let Some(inline) = match_valued_flag(arg, &["--define-macro"]) {
        for spec in split_nvcc_list(&valued_flag_value(args, i, inline)?) {
            push_define_directive(cmd, &spec);
        }
    } else if let Some(inline) = match_valued_flag(arg, &["--undefine-macro"]) {
        for name in split_nvcc_list(&valued_flag_value(args, i, inline)?) {
            push_undef_directive(cmd, &name);
        }
    } else if let Some(attached) = arg.strip_prefix("-x") {
        // `-x <language>` or `-x<language>`. `-x none` goes back to choosing by extension.
        let language = if attached.is_empty() {
            valued_flag_value(args, i, None)?
        } else {
            attached.to_string()
        };
        cmd.codegen_abi_flags.push(format!("-x{language}"));
        cmd.explicit_language = (language != "none").then_some(language);
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Split the `<value>,...` list of an nvcc long option on commas.
fn split_nvcc_list(value: &str) -> Vec<String> {
    value
        .split(',')
        .filter(|item| !item.is_empty())
        .map(String::from)
        .collect()
}

fn is_all_digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit())
}

fn parse_thread_count(flag: &str, value: &str) -> Result<u32, CliError> {
    value
        .parse::<u32>()
        .map_err(|_| CliError::InvalidNumericFlag {
            flag: flag.to_string(),
            value: value.to_string(),
        })
}

fn parse_bool_flag(flag: &str, val: &str) -> Result<bool, CliError> {
    match val {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(CliError::InvalidBooleanFlag {
            flag: flag.to_string(),
            value: val.to_string(),
        }),
    }
}

fn parse_define_spec(spec: &str) -> (String, String) {
    if let Some((name, val)) = spec.split_once('=') {
        (name.to_string(), val.to_string())
    } else {
        (spec.to_string(), "1".to_string())
    }
}

fn push_define_directive(cmd: &mut ParsedCommand, spec: &str) {
    let (name, value) = parse_define_spec(spec);
    cmd.codegen_abi_flags.push(format!("-D{name}={value}"));
    cmd.macros.push(MacroDirective::Define { name, value });
}

fn push_undef_directive(cmd: &mut ParsedCommand, name: &str) {
    cmd.codegen_abi_flags.push(format!("-U{name}"));
    cmd.macros.push(MacroDirective::Undef {
        name: name.to_string(),
    });
}

/// Quote-aware NVCC `-Xcompiler` scanner: splits on unquoted whitespace AND unquoted commas while
/// keeping quoted substrings (such as `"-Wl,-rpath,/nix/store/foo"` or `-DMSG="hello, world"`)
/// intact, and forwards every extracted host flag through ABI/macro tracking.
fn split_xcompiler_tokens(raw: &str) -> Result<Vec<String>, CliError> {
    let mut tokens: Vec<String> = Vec::new();
    let mut chars = raw.chars().peekable();

    while let Some(&ch) = chars.peek() {
        if is_libiberty_space(ch) || ch == ',' {
            chars.next();
            continue;
        }

        let mut tok = String::new();
        let mut squote = false;
        let mut dquote = false;
        let mut bsquote = false;
        let mut saw_quote = false;
        let mut pushed_any = false;

        for c in chars.by_ref() {
            if (is_libiberty_space(c) || c == ',') && !squote && !dquote && !bsquote {
                break;
            }
            if bsquote {
                bsquote = false;
                tok.push(c);
                pushed_any = true;
            } else if c == '\\' {
                bsquote = true;
            } else if squote {
                if c == '\'' {
                    squote = false;
                } else {
                    tok.push(c);
                    pushed_any = true;
                }
            } else if dquote {
                if c == '"' {
                    dquote = false;
                } else {
                    tok.push(c);
                    pushed_any = true;
                }
            } else if c == '\'' {
                squote = true;
                saw_quote = true;
            } else if c == '"' {
                dquote = true;
                saw_quote = true;
            } else {
                tok.push(c);
                pushed_any = true;
            }
        }

        if squote {
            return Err(CliError::UnterminatedQuote { quote: '\'' });
        }
        if dquote {
            return Err(CliError::UnterminatedQuote { quote: '"' });
        }
        if pushed_any || saw_quote {
            tokens.push(tok);
        }
    }

    Ok(tokens)
}

fn ingest_xcompiler_value(cmd: &mut ParsedCommand, raw: &str) -> Result<(), CliError> {
    let tokens = split_xcompiler_tokens(raw)?;
    let mut idx = 0usize;
    while idx < tokens.len() {
        let tok = &tokens[idx];
        cmd.host_compiler_args.push(tok.clone());
        if tok == "-D" {
            if let Some(spec) = tokens.get(idx + 1) {
                cmd.host_compiler_args.push(spec.clone());
                push_define_directive(cmd, spec);
                idx += 2;
                continue;
            }
        } else if tok == "-U" {
            if let Some(name) = tokens.get(idx + 1) {
                cmd.host_compiler_args.push(name.clone());
                push_undef_directive(cmd, name);
                idx += 2;
                continue;
            }
        } else if let Some(spec) = tok.strip_prefix("-D") {
            if !spec.is_empty() {
                push_define_directive(cmd, spec);
                idx += 1;
                continue;
            }
        } else if let Some(name) = tok.strip_prefix("-U") {
            if !name.is_empty() {
                push_undef_directive(cmd, name);
                idx += 1;
                continue;
            }
        }
        record_if_abi_flag(&mut cmd.codegen_abi_flags, tok);
        idx += 1;
    }
    Ok(())
}

fn record_if_abi_flag(abi_flags: &mut Vec<String>, flag: &str) {
    // Track ISA, optimization, PIC/PIE, exceptions/RTTI, char/enum/wchar ABI, sanitizers,
    // pthreads, OpenMP, defines, and language-standard flags that govern wave ABI compatibility.
    let is_abi_relevant = flag.starts_with("-m")
        || flag.starts_with("-O")
        || flag.starts_with("-std=")
        || flag.starts_with("-ftls-model=")
        || flag.starts_with("-fopenmp")
        || flag.starts_with("-fclang-abi-compat=")
        || flag.starts_with("-fvisibility=")
        || flag.starts_with("-fabi-version=")
        || flag.starts_with("-fsanitize=")
        || flag.starts_with("-fno-sanitize=")
        || flag.starts_with("-D")
        || flag.starts_with("-U")
        || matches!(
            flag,
            "-fPIC"
                | "-fno-PIC"
                | "-fpic"
                | "-fno-pic"
                | "-fPIE"
                | "-fno-PIE"
                | "-fpie"
                | "-fno-pie"
                | "-fno-exceptions"
                | "-fexceptions"
                | "-fno-rtti"
                | "-frtti"
                | "-funsigned-char"
                | "-fno-unsigned-char"
                | "-fsigned-char"
                | "-fno-signed-char"
                | "-fshort-enums"
                | "-fno-short-enums"
                | "-fshort-wchar"
                | "-fno-short-wchar"
                | "-ffast-math"
                | "-fno-fast-math"
                | "-ffreestanding"
                | "-fhosted"
                | "-pthread"
        );
    if is_abi_relevant {
        abi_flags.push(flag.to_string());
    }
}

/// Parse `-gencode arch=compute_90,code=sm_90` or `arch=compute_90,code=[sm_90,compute_90]`.
fn parse_gencode_clause(spec: &str) -> Result<Vec<GencodeSpec>, CliError> {
    let mut virtual_arch: Option<String> = None;
    let mut saw_code = false;
    let mut code_items: Vec<String> = Vec::new();

    // Split on commas outside `[...]` brackets, strictly rejecting unmatched `[` or `]`.
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in spec.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                if depth == 0 {
                    return Err(CliError::InvalidGencodeSpec {
                        spec: spec.to_string(),
                    });
                }
                depth -= 1;
            }
            ',' if depth == 0 => {
                parts.push(&spec[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(CliError::InvalidGencodeSpec {
            spec: spec.to_string(),
        });
    }
    parts.push(&spec[start..]);

    for part in parts {
        let Some((k, v)) = part.trim().split_once('=') else {
            return Err(CliError::InvalidGencodeSpec {
                spec: spec.to_string(),
            });
        };
        let v_clean = v.trim().trim_matches('"').trim_matches('\'');
        match k.trim() {
            "arch" => {
                if virtual_arch.is_some() {
                    return Err(CliError::InvalidGencodeSpec {
                        spec: spec.to_string(),
                    });
                }
                virtual_arch = Some(v_clean.to_string());
            }
            "code" => {
                if saw_code {
                    return Err(CliError::InvalidGencodeSpec {
                        spec: spec.to_string(),
                    });
                }
                saw_code = true;
                let inner = if v_clean.starts_with('[') || v_clean.ends_with(']') {
                    v_clean
                        .strip_prefix('[')
                        .and_then(|s| s.strip_suffix(']'))
                        .ok_or_else(|| CliError::InvalidGencodeSpec {
                            spec: spec.to_string(),
                        })?
                } else {
                    v_clean
                };
                if inner.contains('[') || inner.contains(']') {
                    return Err(CliError::InvalidGencodeSpec {
                        spec: spec.to_string(),
                    });
                }
                for item in inner.split(',') {
                    let t = item.trim();
                    if !t.is_empty() {
                        code_items.push(t.to_string());
                    }
                }
            }
            _ => {
                return Err(CliError::InvalidGencodeSpec {
                    spec: spec.to_string(),
                });
            }
        }
    }

    let Some(v_arch) = virtual_arch else {
        return Err(CliError::InvalidGencodeSpec {
            spec: spec.to_string(),
        });
    };
    let Some(v_digits) = v_arch.strip_prefix("compute_") else {
        return Err(CliError::InvalidGencodeSpec {
            spec: spec.to_string(),
        });
    };
    let Some((virtual_sm, _virtual_accel)) = parse_sm_digits(v_digits) else {
        return Err(CliError::InvalidGencodeSpec {
            spec: spec.to_string(),
        });
    };
    if code_items.is_empty() {
        return Err(CliError::InvalidGencodeSpec {
            spec: spec.to_string(),
        });
    }

    let mut out = Vec::with_capacity(code_items.len());
    for code in code_items {
        let (sm_num, accel, emit_cubin, emit_ptx) = if let Some(rest) = code.strip_prefix("sm_") {
            let (num, acc) =
                parse_sm_digits(rest).ok_or_else(|| CliError::InvalidGencodeSpec {
                    spec: spec.to_string(),
                })?;
            (num, acc, true, false)
        } else if let Some(rest) = code.strip_prefix("compute_") {
            let (num, acc) =
                parse_sm_digits(rest).ok_or_else(|| CliError::InvalidGencodeSpec {
                    spec: spec.to_string(),
                })?;
            (num, acc, false, true)
        } else if let Some(rest) = code.strip_prefix("lto_") {
            let (num, acc) =
                parse_sm_digits(rest).ok_or_else(|| CliError::InvalidGencodeSpec {
                    spec: spec.to_string(),
                })?;
            (num, acc, true, false)
        } else {
            return Err(CliError::InvalidGencodeSpec {
                spec: spec.to_string(),
            });
        };

        // NVCC rejects virtual compute capability exceeding real SM target (`compute_120,code=sm_50`).
        if virtual_sm > sm_num {
            return Err(CliError::InvalidGencodeSpec {
                spec: spec.to_string(),
            });
        }

        out.push(GencodeSpec {
            virtual_arch: v_arch.clone(),
            real_code: code,
            sm_number: sm_num,
            arch_accelerated: accel,
            emit_cubin,
            emit_ptx,
        });
    }
    Ok(out)
}

fn parse_shorthand_cuda_arch(raw: &str) -> Result<GencodeSpec, CliError> {
    if let Some(rest) = raw.strip_prefix("sm_") {
        let (num, accel) = parse_sm_digits(rest).ok_or_else(|| CliError::InvalidGencodeSpec {
            spec: raw.to_string(),
        })?;
        let suffix = if accel { "a" } else { "" };
        Ok(GencodeSpec {
            virtual_arch: format!("compute_{num}{suffix}"),
            real_code: raw.to_string(),
            sm_number: num,
            arch_accelerated: accel,
            emit_cubin: true,
            emit_ptx: false,
        })
    } else if let Some(rest) = raw.strip_prefix("compute_") {
        let (num, accel) = parse_sm_digits(rest).ok_or_else(|| CliError::InvalidGencodeSpec {
            spec: raw.to_string(),
        })?;
        Ok(GencodeSpec {
            virtual_arch: raw.to_string(),
            real_code: raw.to_string(),
            sm_number: num,
            arch_accelerated: accel,
            emit_cubin: false,
            emit_ptx: true,
        })
    } else {
        Err(CliError::InvalidGencodeSpec {
            spec: raw.to_string(),
        })
    }
}

fn parse_sm_digits(s: &str) -> Option<(u32, bool)> {
    let (digits, accel) = if let Some(d) = s.strip_suffix('a') {
        (d, true)
    } else if let Some(d) = s.strip_suffix('f') {
        (d, false)
    } else {
        (s, false)
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let num = digits.parse::<u32>().ok()?;
    if num == 0 {
        return None;
    }
    Some((num, accel))
}

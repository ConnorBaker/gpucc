//! Cycle-Safe GNU `libiberty` `@response` Walker & Unified Single-Pass Clang/GCC/NVCC/Hosted CLI Parser.
//!
//! Features:
//! 1. **GNU `libiberty` `@response` & NVCC `-optf` Expansion (with Optional `cwd` Base)**:
//!    - Cycle-safe via a Unix `(dev, ino)` ancestor set (`rustc_hash::FxHashSet`) that detects
//!      direct, mutual, and symlink loops while permitting valid DAG reuse of shared `@common.rsp`.
//!    - Hard-capped at [`MAX_ARGS`] (`262,144`) to defeat response-file expansion bombs.
//!    - Resolves relative `@file` and `-optf` paths against an explicit `cwd: Option<&Path>`
//!      (via [`join_cwd_preserving_curdir`]) so concurrent daemon workers never mutate global `cwd`.
//! 2. **Unified Single-Pass Multi-Target Compiler + Hosted Linker CLI Parser**:
//!    - Parses core Clang/GCC/NVCC flags, `-std=` / `-ansi` dialects, positional `-x <lang>`
//!      overrides, stdin `"-"` rules, 5-tier include paths + `-include` + `-nostdinc*`, GCC `.d`
//!      depfile flags (`-M`..`-MP`), PIC/PIE/char-signedness/pthreads/OpenMP/visibility, CUDA
//!      (`-gencode`, `-arch`, `--cuda-gpu-arch`, `-rdc`, `-dc`, `-dw`, `-dlink`, `-fatbin`, `-ptx`,
//!      `-cubin`, `--cuda-host-only`, `--cuda-device-only`, `-Xcompiler`, `-Xlinker`), and hosted
//!      ELF64 linker streams (`-B`, `-L`, `-l`, `-Wl,*`, `--as-needed`, `--push-state`/`--pop-state`,
//!      `--whole-archive`, `-shared`, `-pie`, `-no-pie`, `-static`, `-rdynamic`, `--version-script`,
//!      `$NIX_CFLAGS_COMPILE*`, `$NIX_LDFLAGS*`) in **one authoritative pass**.

use std::fmt;
use std::fs;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use rustc_hash::FxHashSet;

use crate::depfile::{DepTarget, DepfileOptions};
use crate::hosted::{
    DriverEnv, DriverParseOutcome, HostedOptions, LinkerStreamState, OrderedDriverItem,
    SourceInputKind, classify_input_path, ingest_linker_tokens, join_cwd_preserving_curdir,
    parse_daemon_subcommand, parse_shell_words_str, try_ingest_linker_arg,
};
use crate::nvcc_persona::{DriverPersona, NvccPhase};
use crate::standards::LanguageStandard;
use crate::vfs_hash::{Blake3Hasher128, ContentDigest128};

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
        match raw.split('-').next().unwrap_or(raw) {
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
    pub arch_accelerated: bool,
    pub emit_cubin: bool,
    pub emit_ptx: bool,
}

/// Complete unified parsed compiler / linker / daemon invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCommand {
    pub prog_name: String,
    pub target: TargetArch,
    pub compile_only: bool,
    pub assemble_only: bool,
    pub preprocess_only: bool,
    pub output: Option<PathBuf>,
    pub inputs: Vec<PathBuf>,
    pub ordered_items: Vec<OrderedDriverItem>,
    pub include_dirs: Vec<IncludeDir>,
    pub macros: Vec<MacroDirective>,
    pub freestanding: bool,
    pub gpu_rdc: bool,
    pub cuda_host_only: bool,
    pub cuda_device_only: bool,
    pub gencode_specs: Vec<GencodeSpec>,
    pub expt_extended_lambda: bool,
    pub expt_relaxed_constexpr: bool,
    pub host_compiler_args: Vec<String>,
    pub depfile: DepfileOptions,
    pub daemon_mode: bool,
    pub daemon_stop: bool,
    pub socket_path: Option<PathBuf>,
    pub daemon_window_ms: Option<u64>,
    pub daemon_max_batch: Option<usize>,
    pub codegen_abi_flags: Vec<String>,
    pub persona: DriverPersona,
    pub language_standard: Option<LanguageStandard>,
    pub ansi: bool,
    pub explicit_language: Option<String>,
    pub nvcc_phase: NvccPhase,
    pub host_compiler_bindir: Option<PathBuf>,
    pub host_linker_args: Vec<String>,
    pub ptxas_args: Vec<String>,
    pub fatbin_args: Vec<String>,
    pub cudafe_args: Vec<String>,
    pub cicc_args: Vec<String>,
    pub nvlink_args: Vec<String>,
    pub forward_unknown_to_host_compiler: bool,
    pub forward_unknown_to_host_linker: bool,
    pub options_files: Vec<PathBuf>,
    pub print_version: bool,
    pub verbose: bool,
    pub dry_run: bool,
    pub keep_intermediates: bool,
    pub keep_dir: Option<PathBuf>,
    pub threads: Option<u32>,
    pub hosted: HostedOptions,
    pub expanded_cli_args: Vec<String>,
}

impl Default for ParsedCommand {
    fn default() -> Self {
        Self {
            prog_name: DriverPersona::GpuccNg.canonical_name().to_string(),
            target: TargetArch::host_default(),
            compile_only: false,
            assemble_only: false,
            preprocess_only: false,
            output: None,
            inputs: Vec::new(),
            ordered_items: Vec::new(),
            include_dirs: Vec::new(),
            macros: Vec::new(),
            freestanding: false,
            gpu_rdc: false,
            cuda_host_only: false,
            cuda_device_only: false,
            gencode_specs: Vec::new(),
            expt_extended_lambda: false,
            expt_relaxed_constexpr: false,
            host_compiler_args: Vec::new(),
            depfile: DepfileOptions::default(),
            daemon_mode: false,
            daemon_stop: false,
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
            hosted: HostedOptions::default(),
            expanded_cli_args: Vec::new(),
        }
    }
}

impl ParsedCommand {
    /// Resolve the dialect of `input` given an explicit per-input `-x <language>` override.
    pub fn effective_language_standard_with_lang(
        &self,
        input: &Path,
        explicit_lang: Option<&str>,
    ) -> Option<LanguageStandard> {
        let default = match explicit_lang {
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

    /// The dialect `input` is compiled as, or `None` when it is not a C, C++ or CUDA source.
    pub fn effective_language_standard(&self, input: &Path) -> Option<LanguageStandard> {
        self.effective_language_standard_with_lang(input, self.explicit_language.as_deref())
    }

    /// Resolve the effective [`LanguageStandard`] for a classified [`SourceInputKind`].
    pub fn resolve_input_standard(
        &self,
        source_path: &Path,
        kind: SourceInputKind,
        per_input_lang: Option<&str>,
    ) -> Option<LanguageStandard> {
        let effective_lang = if self.ordered_items.is_empty() {
            per_input_lang.or(self.explicit_language.as_deref())
        } else {
            per_input_lang
        };
        if let Some(s) = self.effective_language_standard_with_lang(source_path, effective_lang) {
            return Some(s);
        }
        match kind {
            SourceInputKind::Cuda | SourceInputKind::PreprocessedCuda => {
                Some(LanguageStandard::Cxx17)
            }
            SourceInputKind::Cxx | SourceInputKind::PreprocessedCxx => {
                Some(LanguageStandard::GnuCxx17)
            }
            SourceInputKind::C | SourceInputKind::PreprocessedC | SourceInputKind::AsmWithCpp => {
                Some(LanguageStandard::Gnu23)
            }
            SourceInputKind::AsmRaw => None,
        }
    }

    /// The distinct dialects of all source inputs, sorted.
    pub fn effective_language_standards(&self) -> Vec<LanguageStandard> {
        let mut standards: Vec<LanguageStandard> = if !self.ordered_items.is_empty() {
            self.ordered_items
                .iter()
                .filter_map(|item| match item {
                    OrderedDriverItem::Source {
                        path,
                        explicit_lang,
                        ..
                    } => {
                        self.effective_language_standard_with_lang(path, explicit_lang.as_deref())
                    }
                    _ => None,
                })
                .collect()
        } else {
            self.inputs
                .iter()
                .filter_map(|input| self.effective_language_standard(input))
                .collect()
        };
        standards.sort_unstable();
        standards.dedup();
        standards
    }

    /// Populate `ordered_items` from `inputs` for callers that constructed [`ParsedCommand`] directly.
    pub fn ensure_ordered_items_from_inputs(&mut self) {
        if !self.ordered_items.is_empty() || self.inputs.is_empty() {
            return;
        }
        self.ordered_items = self
            .inputs
            .iter()
            .map(|p| {
                if let Some(kind) =
                    classify_input_path(p, self.explicit_language.as_deref(), self.persona)
                {
                    OrderedDriverItem::Source {
                        path: p.clone(),
                        kind,
                        explicit_lang: self.explicit_language.clone(),
                    }
                } else {
                    OrderedDriverItem::ExternalObject {
                        path: p.clone(),
                        as_needed: None,
                        whole_archive: false,
                    }
                }
            })
            .collect();
    }

    /// Apply `$NIX_CFLAGS_COMPILE*` / `$NIX_LDFLAGS*` and any unharvested `host_*_args` on legacy
    /// manually-built [`ParsedCommand`] instances through the unified parser.
    pub fn apply_legacy_env_and_forwarded_args(&mut self, env: &DriverEnv) {
        let was_manual = self.ordered_items.is_empty();
        self.ensure_ordered_items_from_inputs();
        if was_manual {
            let mut lstate = LinkerStreamState::new();
            if !self.host_linker_args.is_empty() {
                let args = self.host_linker_args.clone();
                let _ = ingest_linker_tokens(
                    &args,
                    &mut self.hosted,
                    &mut self.ordered_items,
                    &mut lstate,
                    true,
                );
            }
            for harg in &self.host_compiler_args {
                apply_xcompiler_host_flag(&mut self.hosted, harg);
            }
        }
        if !env.nix_cc_wrapper_active && !self.freestanding {
            let mut state = CliParserState::from_existing(std::mem::take(self));
            state.cur_x_lang = None;
            let before_ld = parse_shell_words_str(env.nix_ldflags_before.as_deref());
            let mut before_ld_items = Vec::new();
            let _ = ingest_linker_tokens(
                &before_ld,
                &mut state.cmd.hosted,
                &mut before_ld_items,
                &mut state.lstate,
                true,
            );

            for raw in [
                env.nix_cflags_compile_before.as_deref(),
                env.nix_cflags_compile.as_deref(),
            ] {
                let toks = parse_shell_words_str(raw);
                let _ = state.ingest_segment(&toks);
            }
            let is_linking = command_is_linking(&state.cmd);
            if is_linking && !before_ld_items.is_empty() {
                before_ld_items.append(&mut state.cmd.ordered_items);
                state.cmd.ordered_items = before_ld_items;
            }
            let after_ld = parse_shell_words_str(env.nix_ldflags.as_deref());
            let _ = ingest_linker_tokens(
                &after_ld,
                &mut state.cmd.hosted,
                &mut state.cmd.ordered_items,
                &mut state.lstate,
                is_linking,
            );
            *self = state.cmd;
        }
    }

    /// Deterministic 128-bit `blake3` digest of target + ABI/ISA/macro/CUDA codegen flags for wave partitioning.
    pub fn abi_flags_digest(&self) -> ContentDigest128 {
        let mut h = Blake3Hasher128::new();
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
    ResponseFileCycle { path: PathBuf, dev: u64, ino: u64 },
    ResponseFileIo { path: PathBuf, message: String },
    TooManyArguments { limit: usize },
    UnterminatedQuote { quote: char },
    MissingFlagValue { flag: String },
    UnsupportedTarget { target: String },
    InvalidBooleanFlag { flag: String, value: String },
    InvalidGencodeSpec { spec: String },
    InvalidNumericFlag { flag: String, value: String },
    UnsupportedLanguageStandard { value: String },
    UnsupportedDriverMode { value: String },
    StdinRequiresPreprocessOrLanguage,
    CannotSpecifyOutputWithMultipleFiles,
    InvalidDaemonSubcommand { message: String },
    InvalidLinkerFlag { message: String },
    UnrecognizedOption { option: String },
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ResponseFileCycle { path, dev, ino } => write!(
                f,
                "cycle detected in @response file '{}' (dev={dev}, ino={ino})",
                path.display()
            ),
            Self::ResponseFileIo { path, message } => write!(
                f,
                "failed reading @response file '{}': {message}",
                path.display()
            ),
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
            Self::StdinRequiresPreprocessOrLanguage => {
                write!(f, "-E or -x required when input is from standard input")
            }
            Self::CannotSpecifyOutputWithMultipleFiles => {
                f.write_str("cannot specify '-o' with '-c', '-S' or '-E' with multiple files")
            }
            Self::InvalidDaemonSubcommand { message }
            | Self::InvalidLinkerFlag { message } => f.write_str(message),
            Self::UnrecognizedOption { option } => {
                write!(f, "unrecognized command-line option '{option}'")
            }
        }
    }
}

impl std::error::Error for CliError {}

// ============================================================
// Cycle-Safe & Budget-Capped GNU `libiberty` `@response` Expander
// ============================================================

pub fn expand_response_args(raw_args: &[String]) -> Result<Vec<String>, CliError> {
    expand_response_args_in_cwd(raw_args, None)
}

pub fn expand_response_args_in_cwd(
    raw_args: &[String],
    cwd: Option<&Path>,
) -> Result<Vec<String>, CliError> {
    if raw_args.len() > MAX_ARGS {
        return Err(CliError::TooManyArguments { limit: MAX_ARGS });
    }
    let mut out = Vec::with_capacity(raw_args.len());
    let mut ancestors: FxHashSet<(u64, u64)> = FxHashSet::default();
    expand_arg_stream(raw_args, cwd, &mut ancestors, &mut out)?;
    Ok(out)
}

fn resolve_rsp_path(raw: &Path, cwd: Option<&Path>) -> PathBuf {
    match cwd {
        Some(base) => join_cwd_preserving_curdir(base, raw),
        None => raw.to_path_buf(),
    }
}

fn expand_arg_stream(
    args: &[String],
    cwd: Option<&Path>,
    ancestors: &mut FxHashSet<(u64, u64)>,
    out: &mut Vec<String>,
) -> Result<(), CliError> {
    let mut i = 0usize;
    let mut after_double_dash = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if !after_double_dash && arg == "--" {
            after_double_dash = true;
            if out.len() >= MAX_ARGS {
                return Err(CliError::TooManyArguments { limit: MAX_ARGS });
            }
            out.push(arg.to_string());
            i += 1;
            continue;
        }
        let (options_files, consumed) = if after_double_dash {
            (None, 1)
        } else {
            match match_valued_flag(arg, &OPTIONS_FILE_FLAGS) {
                Some(Some(inline)) => (Some(inline), 1),
                Some(None) => match args.get(i + 1) {
                    Some(next) => (Some(next.as_str()), 2),
                    None => (None, 1),
                },
                None => (None, 1),
            }
        };
        match options_files {
            Some(list) => {
                for file in list.split(',').filter(|file| !file.is_empty()) {
                    let raw_path = Path::new(file);
                    let fs_path = resolve_rsp_path(raw_path, cwd);
                    let meta = fs::metadata(&fs_path).map_err(|e| CliError::ResponseFileIo {
                        path: raw_path.to_path_buf(),
                        message: e.to_string(),
                    })?;
                    if !meta.is_file() {
                        return Err(CliError::ResponseFileIo {
                            path: raw_path.to_path_buf(),
                            message: "options file is not a regular file".to_string(),
                        });
                    }
                    expand_file_once(
                        &fs_path,
                        raw_path,
                        (meta.dev(), meta.ino()),
                        cwd,
                        ancestors,
                        out,
                    )?;
                }
            }
            None => {
                if let Some(file_part) = arg.strip_prefix('@')
                    && !file_part.is_empty()
                {
                    let raw_path = Path::new(file_part);
                    let fs_path = resolve_rsp_path(raw_path, cwd);
                    match fs::metadata(&fs_path) {
                        Ok(meta) if meta.is_file() => {
                            expand_file_once(
                                &fs_path,
                                raw_path,
                                (meta.dev(), meta.ino()),
                                cwd,
                                ancestors,
                                out,
                            )?;
                            i += consumed;
                            continue;
                        }
                        Ok(_) => {}
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => {
                            return Err(CliError::ResponseFileIo {
                                path: raw_path.to_path_buf(),
                                message: e.to_string(),
                            });
                        }
                    }
                }
                if out.len() >= MAX_ARGS {
                    return Err(CliError::TooManyArguments { limit: MAX_ARGS });
                }
                out.push(arg.to_string());
            }
        }
        i += consumed;
    }
    Ok(())
}

fn expand_file_once(
    fs_path: &Path,
    display_path: &Path,
    key: (u64, u64),
    cwd: Option<&Path>,
    ancestors: &mut FxHashSet<(u64, u64)>,
    out: &mut Vec<String>,
) -> Result<(), CliError> {
    if !ancestors.insert(key) {
        return Err(CliError::ResponseFileCycle {
            path: display_path.to_path_buf(),
            dev: key.0,
            ino: key.1,
        });
    }
    let result = (|| {
        let content = fs::read_to_string(fs_path).map_err(|e| CliError::ResponseFileIo {
            path: display_path.to_path_buf(),
            message: e.to_string(),
        })?;
        let tokens = tokenize_libiberty_buildargv(&content, MAX_ARGS.saturating_sub(out.len()))?;
        expand_arg_stream(&tokens, cwd, ancestors, out)
    })();
    ancestors.remove(&key);
    result
}

#[inline]
fn is_libiberty_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c')
}

fn try_consume_line_continuation(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> bool {
    match chars.peek().copied() {
        Some('\n') => {
            chars.next();
            true
        }
        Some('\r') => {
            chars.next();
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            true
        }
        _ => false,
    }
}

/// Tokenize response file text matching GNU `libiberty/argv.c` `buildargv()`.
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
        if ch == '\\' {
            let mut lookahead = chars.clone();
            lookahead.next();
            match lookahead.peek().copied() {
                None => break,
                Some('\n' | '\r') => {
                    chars.next();
                    try_consume_line_continuation(&mut chars);
                    continue;
                }
                _ => {}
            }
        }

        let (mut arg, mut squote, mut dquote, mut bsquote) = (String::new(), false, false, false);
        let (mut saw_quote, mut pushed_any) = (false, false);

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
// Unified Single-Pass Multi-Target Clang / GCC / NVCC / Hosted CLI Parser
// ============================================================

fn clean_prog_basename(argv0: &str) -> &str {
    let prog_base = argv0.rsplit('/').next().unwrap_or(argv0);
    prog_base
        .strip_prefix('.')
        .and_then(|b| b.strip_suffix("-wrapped"))
        .unwrap_or(prog_base)
}

fn resolve_driver_modes(
    base: DriverPersona,
    segments: &[&[String]],
) -> Result<DriverPersona, CliError> {
    let mut persona = base;
    for seg in segments {
        for arg in seg.iter().take_while(|a| a.as_str() != "--") {
            if let Some(value) = arg.strip_prefix("--driver-mode=") {
                persona = DriverPersona::from_driver_mode(value).ok_or_else(|| {
                    CliError::UnsupportedDriverMode {
                        value: value.to_string(),
                    }
                })?;
            }
        }
    }
    Ok(persona)
}

/// Parse a full multi-call driver `argv` (including `argv[0]` and synthetic `--__gpucc-env-*`).
pub fn parse_driver_command(argv: &[String]) -> Result<DriverParseOutcome, CliError> {
    let (clean_argv, encoded_env) = DriverEnv::strip_from_synthetic_args(argv);
    let env = encoded_env.unwrap_or_else(DriverEnv::from_process_env);
    parse_driver_command_with_env_and_cwd(&clean_argv, &env, None)
}

/// Parse a full multi-call driver `argv` against an explicit [`DriverEnv`] and optional non-global
/// `cwd` in one single-pass invocation.
pub fn parse_driver_command_with_env_and_cwd(
    argv: &[String],
    env: &DriverEnv,
    cwd: Option<&Path>,
) -> Result<DriverParseOutcome, CliError> {
    let argv0 = argv.first().map(|s| s.as_str()).unwrap_or("gpucc-ng");
    let clean_base = clean_prog_basename(argv0);

    if clean_base == "expand-response-params" {
        let raw_tail = argv.get(1..).unwrap_or(&[]);
        let expanded =
            expand_response_args_in_cwd(raw_tail, cwd).unwrap_or_else(|_| raw_tail.to_vec());
        return Ok(DriverParseOutcome::ExpandResponseParams(expanded));
    }

    let raw_args = argv.get(1..).unwrap_or(&[]);
    if raw_args.is_empty() && DriverPersona::from_argv0(argv0) == DriverPersona::GpuccNg {
        return Ok(DriverParseOutcome::PrintHelp);
    }

    let expanded_cli = if env.args_preexpanded {
        raw_args.to_vec()
    } else {
        expand_response_args_in_cwd(raw_args, cwd)?
    };

    let head = || expanded_cli.iter().take_while(|a| a.as_str() != "--");
    if head().any(|a| a == "-h" || a == "--help") {
        return Ok(DriverParseOutcome::PrintHelp);
    }
    if head().any(|a| a == "--vk-probe") {
        return Ok(DriverParseOutcome::VulkanProbe);
    }
    if head().any(|a| a == "--daemon" || a == "--daemon-stop") {
        return parse_daemon_subcommand(&expanded_cli);
    }

    let base_persona = env
        .driver_persona
        .as_deref()
        .and_then(DriverPersona::from_driver_mode)
        .unwrap_or_else(|| DriverPersona::from_argv0(argv0));

    let wrapper_active = env.nix_cc_wrapper_active;
    let before_cflags = if !wrapper_active {
        let raw = parse_shell_words_str(env.nix_cflags_compile_before.as_deref());
        expand_response_args_in_cwd(&raw, cwd)?
    } else {
        Vec::new()
    };
    let after_cflags = if !wrapper_active {
        let raw = parse_shell_words_str(env.nix_cflags_compile.as_deref());
        expand_response_args_in_cwd(&raw, cwd)?
    } else {
        Vec::new()
    };

    let persona = resolve_driver_modes(
        base_persona,
        &[&before_cflags, &expanded_cli, &after_cflags],
    )?;

    let mut state = CliParserState::new(persona, clean_base.to_string());
    state.cmd.hosted.ptxas_bin = env.ptxas.as_ref().map(PathBuf::from);

    let mut before_ld_items = Vec::new();
    if !wrapper_active {
        let raw_before_ld = parse_shell_words_str(env.nix_ldflags_before.as_deref());
        let before_ld = expand_response_args_in_cwd(&raw_before_ld, cwd)?;
        ingest_linker_tokens(
            &before_ld,
            &mut state.cmd.hosted,
            &mut before_ld_items,
            &mut state.lstate,
            true,
        )?;
    }

    if !before_cflags.is_empty() {
        state.ingest_segment(&before_cflags)?;
    }
    state.ingest_segment(&expanded_cli)?;
    if !after_cflags.is_empty() {
        state.ingest_segment(&after_cflags)?;
    }

    let is_linking = command_is_linking(&state.cmd);
    if !wrapper_active {
        if is_linking && !before_ld_items.is_empty() {
            before_ld_items.append(&mut state.cmd.ordered_items);
            state.cmd.ordered_items = before_ld_items;
        }
        let raw_after_ld = parse_shell_words_str(env.nix_ldflags.as_deref());
        let after_ld = expand_response_args_in_cwd(&raw_after_ld, cwd)?;
        ingest_linker_tokens(
            &after_ld,
            &mut state.cmd.hosted,
            &mut state.cmd.ordered_items,
            &mut state.lstate,
            is_linking,
        )?;
    }

    let mut cmd = state.finish()?;
    cmd.expanded_cli_args = expanded_cli;
    if cmd.nvcc_phase == NvccPhase::Ptx || cmd.cuda_device_only {
        if cmd.cuda_device_only && cmd.nvcc_phase == NvccPhase::Default {
            cmd.nvcc_phase = if cmd.compile_only && !cmd.assemble_only {
                NvccPhase::Fatbin
            } else {
                NvccPhase::Ptx
            };
        }
        cmd.target = TargetArch::Nvptx64;
    }

    Ok(DriverParseOutcome::Command(Box::new(cmd)))
}

pub fn parse_cli_with_response_files(raw_args: &[String]) -> Result<ParsedCommand, CliError> {
    let expanded = expand_response_args(raw_args)?;
    let mut cmd = parse_cli(&expanded)?;
    cmd.expanded_cli_args = expanded;
    Ok(cmd)
}

pub fn parse_argv(argv: &[String]) -> Result<ParsedCommand, CliError> {
    let Some((argv0, rest)) = argv.split_first() else {
        return Ok(ParsedCommand::default());
    };
    let expanded = expand_response_args(rest)?;
    let persona = resolve_driver_modes(DriverPersona::from_argv0(argv0), &[&expanded])?;
    let mut state = CliParserState::new(persona, clean_prog_basename(argv0).to_string());
    state.ingest_segment(&expanded)?;
    let mut cmd = state.finish()?;
    cmd.expanded_cli_args = expanded;
    Ok(cmd)
}

pub fn parse_cli(args: &[String]) -> Result<ParsedCommand, CliError> {
    parse_cli_as(DriverPersona::GpuccNg, args)
}

pub fn parse_cli_as(persona: DriverPersona, args: &[String]) -> Result<ParsedCommand, CliError> {
    let resolved = resolve_driver_modes(persona, &[args])?;
    let mut state = CliParserState::new(resolved, resolved.canonical_name().to_string());
    state.ingest_segment(args)?;
    state.finish()
}

/// `-optf` / `--options-file`, shared by the expander and the parser.
const OPTIONS_FILE_FLAGS: [&str; 2] = ["-optf", "--options-file"];

pub(crate) fn match_valued_flag<'a>(arg: &'a str, names: &[&str]) -> Option<Option<&'a str>> {
    names.iter().find_map(|name| {
        let rest = arg.strip_prefix(name)?;
        if rest.is_empty() {
            Some(None)
        } else {
            rest.strip_prefix('=').map(Some)
        }
    })
}

fn match_attached_flag<'a>(arg: &'a str, prefixes: &[&str]) -> Option<Option<&'a str>> {
    prefixes.iter().find_map(|pfx| {
        let rest = arg.strip_prefix(pfx)?;
        Some((!rest.is_empty()).then_some(rest))
    })
}

pub(crate) fn valued_flag_value(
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

struct CliParserState {
    cmd: ParsedCommand,
    lstate: LinkerStreamState,
    pending_linker_tokens: Vec<String>,
    pending_xcompiler_tokens: Vec<String>,
    pending_xpreprocessor_tokens: Vec<String>,
    cur_x_lang: Option<String>,
    explicit_dash_e: bool,
    saw_capital_v: bool,
    saw_untyped_stdin: bool,
    nvcc_forwardable_flags: Vec<String>,
}

impl CliParserState {
    fn new(persona: DriverPersona, prog_name: String) -> Self {
        Self {
            cmd: ParsedCommand {
                prog_name,
                persona,
                ..ParsedCommand::default()
            },
            lstate: LinkerStreamState::new(),
            pending_linker_tokens: Vec::new(),
            pending_xcompiler_tokens: Vec::new(),
            pending_xpreprocessor_tokens: Vec::new(),
            cur_x_lang: None,
            explicit_dash_e: false,
            saw_capital_v: false,
            saw_untyped_stdin: false,
            nvcc_forwardable_flags: Vec::new(),
        }
    }

    fn from_existing(cmd: ParsedCommand) -> Self {
        let cur_x_lang = cmd.explicit_language.clone();
        let explicit_dash_e = cmd.preprocess_only && !cmd.depfile.preprocess_only;
        Self {
            cmd,
            lstate: LinkerStreamState::new(),
            pending_linker_tokens: Vec::new(),
            pending_xcompiler_tokens: Vec::new(),
            pending_xpreprocessor_tokens: Vec::new(),
            cur_x_lang,
            explicit_dash_e,
            saw_capital_v: false,
            saw_untyped_stdin: false,
            nvcc_forwardable_flags: Vec::new(),
        }
    }

    fn flush_pending_linker_tokens(&mut self) -> Result<(), CliError> {
        if !self.pending_linker_tokens.is_empty() {
            let drained = std::mem::take(&mut self.pending_linker_tokens);
            ingest_linker_tokens(
                &drained,
                &mut self.cmd.hosted,
                &mut self.cmd.ordered_items,
                &mut self.lstate,
                true,
            )?;
        }
        Ok(())
    }

    fn flush_pending_xpreprocessor_tokens(&mut self) -> Result<(), CliError> {
        if self.pending_xpreprocessor_tokens.is_empty() {
            return Ok(());
        }
        let tokens = std::mem::take(&mut self.pending_xpreprocessor_tokens);
        let mut idx = 0usize;
        while idx < tokens.len() {
            let tok = tokens[idx].as_str();
            match tok {
                "-M" => {
                    self.cmd.depfile.enabled = true;
                    self.cmd.depfile.preprocess_only = true;
                    self.cmd.depfile.exclude_system = false;
                    self.cmd.preprocess_only = true;
                }
                "-MM" => {
                    self.cmd.depfile.enabled = true;
                    self.cmd.depfile.preprocess_only = true;
                    self.cmd.depfile.exclude_system = true;
                    self.cmd.preprocess_only = true;
                }
                "-MD" => {
                    // In GNU `cc1` (`-Wp,-MD,dep.d`), `-MD` takes the output depfile directly!
                    self.cmd.depfile.enabled = true;
                    self.cmd.depfile.preprocess_only = false;
                    self.cmd.depfile.exclude_system = false;
                    self.cmd.preprocess_only = self.explicit_dash_e;
                    if let Some(next) = tokens.get(idx + 1)
                        && !next.starts_with('-')
                    {
                        idx += 1;
                        self.cmd.depfile.output_file = Some(PathBuf::from(next));
                    }
                }
                "-MMD" => {
                    self.cmd.depfile.enabled = true;
                    self.cmd.depfile.preprocess_only = false;
                    self.cmd.depfile.exclude_system = true;
                    self.cmd.preprocess_only = self.explicit_dash_e;
                    if let Some(next) = tokens.get(idx + 1)
                        && !next.starts_with('-')
                    {
                        idx += 1;
                        self.cmd.depfile.output_file = Some(PathBuf::from(next));
                    }
                }
                "-MP" => self.cmd.depfile.phony_targets = true,
                "-nostdinc" => self.cmd.hosted.nostdinc = true,
                "-nostdinc++" => self.cmd.hosted.nostdincxx = true,
                "-nobuiltininc" => self.cmd.hosted.nobuiltininc = true,
                "-nostdlibinc" => self.cmd.hosted.nostdlibinc = true,
                _ if let Some(inl) = match_valued_flag(tok, &["-include", "--include"]) => {
                    let inc = valued_flag_value(&tokens, &mut idx, inl)?;
                    self.cmd.hosted.pre_includes.push(PathBuf::from(inc));
                }
                _ if let Some(att) = match_attached_flag(tok, &["-MF"]) => {
                    let p = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.depfile.output_file = Some(PathBuf::from(p));
                }
                _ if let Some(att) = match_attached_flag(tok, &["-MT"]) => {
                    let t = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.depfile.targets.push(DepTarget::LiteralMt(t));
                }
                _ if let Some(att) = match_attached_flag(tok, &["-MQ"]) => {
                    let t = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.depfile.targets.push(DepTarget::QuotedMq(t));
                }
                _ if let Some(att) = match_attached_flag(tok, &["-iquote"]) => {
                    let p = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.include_dirs.push(IncludeDir {
                        tier: IncludeTier::Iquote,
                        path: PathBuf::from(p),
                    });
                }
                _ if let Some(att) = match_attached_flag(tok, &["-isystem", "-cxx-isystem"]) => {
                    let p = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.include_dirs.push(IncludeDir {
                        tier: IncludeTier::Isystem,
                        path: PathBuf::from(p),
                    });
                }
                _ if let Some(att) = match_attached_flag(tok, &["-idirafter"]) => {
                    let p = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.include_dirs.push(IncludeDir {
                        tier: IncludeTier::Idirafter,
                        path: PathBuf::from(p),
                    });
                }
                _ if let Some(att) = match_attached_flag(tok, &["-I"]) => {
                    let p = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.include_dirs.push(IncludeDir {
                        tier: IncludeTier::Include,
                        path: PathBuf::from(p),
                    });
                }
                _ if let Some(att) = match_attached_flag(tok, &["-D"]) => {
                    let spec = valued_flag_value(&tokens, &mut idx, att)?;
                    push_define_directive(&mut self.cmd, &spec);
                }
                _ if let Some(att) = match_attached_flag(tok, &["-U"]) => {
                    let name = valued_flag_value(&tokens, &mut idx, att)?;
                    push_undef_directive(&mut self.cmd, &name);
                }
                _ => {}
            }
            idx += 1;
        }
        Ok(())
    }

    fn flush_pending_xcompiler_tokens(&mut self) -> Result<(), CliError> {
        if self.pending_xcompiler_tokens.is_empty() {
            return Ok(());
        }
        let tokens = std::mem::take(&mut self.pending_xcompiler_tokens);
        let mut idx = 0usize;
        let mut in_unquoted_wl = false;
        while idx < tokens.len() {
            let tok = tokens[idx].as_str();
            if tok == "-Wl" {
                in_unquoted_wl = true;
                idx += 1;
                continue;
            }
            if let Some(wl_rest) = tok.strip_prefix("-Wl,") {
                self.pending_linker_tokens
                    .extend(wl_rest.split(',').filter(|p| !p.is_empty()).map(String::from));
                idx += 1;
                continue;
            }
            if let Some(inl) = match_valued_flag(tok, &["-Xlinker", "--linker-options"]) {
                let val = valued_flag_value(&tokens, &mut idx, inl)?;
                if !val.is_empty() {
                    self.pending_linker_tokens.push(val);
                }
                idx += 1;
                continue;
            }
            self.flush_pending_linker_tokens()?;

            if in_unquoted_wl {
                let _ = try_ingest_linker_arg(
                    &tokens,
                    &mut idx,
                    &mut self.cmd.hosted,
                    &mut self.cmd.ordered_items,
                    &mut self.lstate,
                    false,
                    true,
                )?;
                idx += 1;
                continue;
            }

            match tok {
                "-M" => {
                    self.cmd.depfile.enabled = true;
                    self.cmd.depfile.preprocess_only = true;
                    self.cmd.depfile.exclude_system = false;
                    self.cmd.preprocess_only = true;
                }
                "-MM" => {
                    self.cmd.depfile.enabled = true;
                    self.cmd.depfile.preprocess_only = true;
                    self.cmd.depfile.exclude_system = true;
                    self.cmd.preprocess_only = true;
                }
                "-MD" => {
                    self.cmd.depfile.enabled = true;
                    self.cmd.depfile.preprocess_only = false;
                    self.cmd.depfile.exclude_system = false;
                    self.cmd.preprocess_only = self.explicit_dash_e;
                }
                "-MMD" => {
                    self.cmd.depfile.enabled = true;
                    self.cmd.depfile.preprocess_only = false;
                    self.cmd.depfile.exclude_system = true;
                    self.cmd.preprocess_only = self.explicit_dash_e;
                }
                "-MP" => self.cmd.depfile.phony_targets = true,
                "-nostdinc" => self.cmd.hosted.nostdinc = true,
                "-nostdinc++" => self.cmd.hosted.nostdincxx = true,
                "-nobuiltininc" => self.cmd.hosted.nobuiltininc = true,
                "-nostdlibinc" => self.cmd.hosted.nostdlibinc = true,
                "-nostdlib" => self.cmd.hosted.nostdlib = true,
                "-nostartfiles" => self.cmd.hosted.nostartfiles = true,
                "-nodefaultlibs" => self.cmd.hosted.nodefaultlibs = true,
                "-ffreestanding" => {
                    self.cmd.freestanding = true;
                    self.cmd.codegen_abi_flags.push("--freestanding".to_string());
                }
                "-ansi" => {
                    self.cmd.ansi = true;
                    self.cmd.language_standard = None;
                    self.cmd.codegen_abi_flags.push("-ansi".to_string());
                }
                "-rdynamic" | "--export-dynamic" | "-export-dynamic" => {
                    self.cmd.hosted.export_dynamic = true;
                }
                "-shared" | "--shared" => {
                    self.cmd.hosted.shared = true;
                    self.cmd.hosted.static_link = false;
                    self.lstate.allow_shared = true;
                }
                "-pie" | "--pie" => {
                    self.cmd.hosted.pie_override = Some(true);
                    self.cmd.hosted.static_link = false;
                    self.lstate.allow_shared = true;
                }
                "-no-pie" | "--no-pie" => self.cmd.hosted.pie_override = Some(false),
                "-static" | "--static" | "-static-pie" => {
                    self.cmd.hosted.static_link = true;
                    self.lstate.allow_shared = false;
                }
                _ if let Some(inl) = match_valued_flag(tok, &["-std", "--std"]) => {
                    let value = valued_flag_value(&tokens, &mut idx, inl)?;
                    let standard = LanguageStandard::parse(&value)
                        .ok_or(CliError::UnsupportedLanguageStandard { value })?;
                    self.cmd.language_standard = Some(standard);
                    self.cmd.ansi = false;
                    self.cmd.codegen_abi_flags.push(standard.canonical_flag());
                }
                _ if let Some(inl) = match_valued_flag(tok, &["-include", "--include"]) => {
                    let inc = valued_flag_value(&tokens, &mut idx, inl)?;
                    self.cmd.hosted.pre_includes.push(PathBuf::from(inc));
                }
                _ if tok.starts_with("-include")
                    && !tok.starts_with("-include-pch")
                    && tok.len() > "-include".len() =>
                {
                    self.cmd
                        .hosted
                        .pre_includes
                        .push(PathBuf::from(&tok["-include".len()..]));
                }
                _ if let Some(att) = match_attached_flag(tok, &["-iquote"]) => {
                    let p = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.include_dirs.push(IncludeDir {
                        tier: IncludeTier::Iquote,
                        path: PathBuf::from(p),
                    });
                }
                _ if let Some(att) = match_attached_flag(tok, &["-isystem", "-cxx-isystem"]) => {
                    let p = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.include_dirs.push(IncludeDir {
                        tier: IncludeTier::Isystem,
                        path: PathBuf::from(p),
                    });
                }
                _ if let Some(att) = match_attached_flag(tok, &["-idirafter"]) => {
                    let p = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.include_dirs.push(IncludeDir {
                        tier: IncludeTier::Idirafter,
                        path: PathBuf::from(p),
                    });
                }
                _ if let Some(att) = match_attached_flag(tok, &["-MF"]) => {
                    let p = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.depfile.output_file = Some(PathBuf::from(p));
                }
                _ if let Some(att) = match_attached_flag(tok, &["-MT"]) => {
                    let t = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.depfile.targets.push(DepTarget::LiteralMt(t));
                }
                _ if let Some(att) = match_attached_flag(tok, &["-MQ"]) => {
                    let t = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.depfile.targets.push(DepTarget::QuotedMq(t));
                }
                _ if let Some(att) = match_attached_flag(tok, &["-I"]) => {
                    let p = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.include_dirs.push(IncludeDir {
                        tier: IncludeTier::Include,
                        path: PathBuf::from(p),
                    });
                }
                _ if let Some(att) = match_attached_flag(tok, &["-B"]) => {
                    let dir = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.hosted.b_dirs.push(PathBuf::from(dir));
                }
                _ if let Some(att) = match_attached_flag(tok, &["-L"]) => {
                    let dir = valued_flag_value(&tokens, &mut idx, att)?;
                    self.cmd.hosted.search_dirs.push(PathBuf::from(dir));
                }
                _ if let Some(att) = match_attached_flag(tok, &["-l"]) => {
                    let spec = valued_flag_value(&tokens, &mut idx, att)?;
                    self.lstate
                        .push_library(&self.cmd.hosted, &mut self.cmd.ordered_items, spec);
                }
                _ if let Some(att) = match_attached_flag(tok, &["-D"]) => {
                    let spec = valued_flag_value(&tokens, &mut idx, att)?;
                    push_define_directive(&mut self.cmd, &spec);
                }
                _ if let Some(att) = match_attached_flag(tok, &["-U"]) => {
                    let name = valued_flag_value(&tokens, &mut idx, att)?;
                    push_undef_directive(&mut self.cmd, &name);
                }
                _ => {
                    apply_xcompiler_host_flag(&mut self.cmd.hosted, tok);
                    record_if_abi_flag(&mut self.cmd.codegen_abi_flags, tok);
                }
            }
            idx += 1;
        }
        self.flush_pending_linker_tokens()
    }

    fn push_positional_input(&mut self, raw: &str) -> Result<(), CliError> {
        let p = PathBuf::from(raw);
        self.cmd.inputs.push(p.clone());
        if let Some(kind) = classify_input_path(&p, self.cur_x_lang.as_deref(), self.cmd.persona) {
            self.cmd.ordered_items.push(OrderedDriverItem::Source {
                path: p,
                kind,
                explicit_lang: self.cur_x_lang.clone(),
            });
        } else if raw == "-" {
            if self.cur_x_lang.is_some() {
                return Err(CliError::StdinRequiresPreprocessOrLanguage);
            }
            let kind = if self.cmd.persona.is_cxx_driver() {
                SourceInputKind::Cxx
            } else {
                SourceInputKind::C
            };
            self.cmd.ordered_items.push(OrderedDriverItem::Source {
                path: p,
                kind,
                explicit_lang: None,
            });
            self.saw_untyped_stdin = true;
        } else {
            self.cmd
                .ordered_items
                .push(OrderedDriverItem::ExternalObject {
                    path: p,
                    as_needed: self.lstate.cur_as_needed,
                    whole_archive: self.lstate.whole_archive,
                });
        }
        Ok(())
    }

    fn ingest_segment(&mut self, args: &[String]) -> Result<(), CliError> {
        let mut i = 0usize;
        while i < args.len() {
            let arg = args[i].as_str();

            if let Some(inline) = match_valued_flag(arg, &["-Xcompiler", "--compiler-options"]) {
                self.flush_pending_xpreprocessor_tokens()?;
                self.flush_pending_linker_tokens()?;
                let value = valued_flag_value(args, &mut i, inline)?;
                let toks = split_xcompiler_tokens(&value)?;
                self.cmd.host_compiler_args.extend(toks.iter().cloned());
                self.pending_xcompiler_tokens.extend(toks);
                i += 1;
                continue;
            }
            self.flush_pending_xcompiler_tokens()?;

            if let Some(wp_rest) = arg.strip_prefix("-Wp,") {
                self.flush_pending_linker_tokens()?;
                self.nvcc_forwardable_flags.push(arg.to_string());
                self.pending_xpreprocessor_tokens
                    .extend(wp_rest.split(',').filter(|p| !p.is_empty()).map(String::from));
                i += 1;
                continue;
            }
            if let Some(inline) = match_valued_flag(arg, &["-Xpreprocessor"]) {
                self.flush_pending_linker_tokens()?;
                let orig = arg.to_string();
                let value = valued_flag_value(args, &mut i, inline)?;
                if inline.is_some() {
                    self.nvcc_forwardable_flags.push(orig);
                } else {
                    self.nvcc_forwardable_flags.push(orig);
                    self.nvcc_forwardable_flags.push(value.clone());
                }
                if !value.is_empty() {
                    self.pending_xpreprocessor_tokens.push(value);
                }
                i += 1;
                continue;
            }
            self.flush_pending_xpreprocessor_tokens()?;

            if let Some(wl_rest) = arg.strip_prefix("-Wl,") {
                self.nvcc_forwardable_flags.push(arg.to_string());
                self.pending_linker_tokens
                    .extend(wl_rest.split(',').filter(|p| !p.is_empty()).map(String::from));
                i += 1;
                continue;
            }
            if let Some(inline) = match_valued_flag(arg, &["-Xlinker", "--linker-options"]) {
                let is_gcc_clang_xlinker = arg.starts_with("-Xlinker")
                    && matches!(
                        self.cmd.persona,
                        DriverPersona::Gcc
                            | DriverPersona::Gxx
                            | DriverPersona::Clang
                            | DriverPersona::Clangxx
                    );
                let value = valued_flag_value(args, &mut i, inline)?;
                let toks = if is_gcc_clang_xlinker
                    || (!value.starts_with('-')
                        && pending_linker_flag_awaits_value(self.pending_linker_tokens.last()))
                {
                    if value.is_empty() {
                        Vec::new()
                    } else {
                        vec![value]
                    }
                } else {
                    split_xcompiler_tokens(&value)?
                };
                self.cmd.host_linker_args.extend(toks.iter().cloned());
                self.pending_linker_tokens.extend(toks);
                i += 1;
                continue;
            }

            self.flush_pending_linker_tokens()?;

            if arg == "--" {
                for rest in &args[i + 1..] {
                    self.push_positional_input(rest)?;
                }
                break;
            }

            if !self.try_ingest_exact_or_valued_flag(args, &mut i)?
                && !try_ingest_linker_arg(
                    args,
                    &mut i,
                    &mut self.cmd.hosted,
                    &mut self.cmd.ordered_items,
                    &mut self.lstate,
                    true,
                    false,
                )?
                && !self.try_ingest_attached_or_positional(args, &mut i)?
            {
                let a = args[i].as_str();
                if is_rejected_foreign_compiler_flag(self.cmd.persona, a) {
                    return Err(CliError::UnrecognizedOption {
                        option: a.to_string(),
                    });
                }
                record_if_abi_flag(&mut self.cmd.codegen_abi_flags, a);
                self.nvcc_forwardable_flags.push(a.to_string());
            }
            i += 1;
        }
        self.flush_pending_xcompiler_tokens()?;
        self.flush_pending_xpreprocessor_tokens()?;
        self.flush_pending_linker_tokens()?;
        // Never allow `-x <lang>` at the end of `$NIX_CFLAGS_COMPILE_BEFORE` or user CLI to leak
        // across segment boundaries into subsequent segments!
        self.cur_x_lang = None;
        Ok(())
    }

    fn try_ingest_exact_or_valued_flag(
        &mut self,
        args: &[String],
        i: &mut usize,
    ) -> Result<bool, CliError> {
        let arg = args[*i].as_str();
        match arg {
            "-c" | "--compile" => self.cmd.compile_only = true,
            "-S" => self.cmd.assemble_only = true,
            "-E" | "--preprocess" => {
                self.explicit_dash_e = true;
                self.cmd.preprocess_only = true;
            }
            "--freestanding" => {
                self.cmd.freestanding = true;
                self.cmd.codegen_abi_flags.push("--freestanding".to_string());
            }
            "-ffreestanding" => {
                self.cmd.freestanding = true;
                self.cmd.codegen_abi_flags.push("--freestanding".to_string());
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "--cuda-host-only" => {
                self.cmd.cuda_host_only = true;
                self.cmd.cuda_device_only = false;
                self.cmd.codegen_abi_flags.push("--cuda-host-only".to_string());
            }
            "--cuda-device-only" => {
                self.cmd.cuda_device_only = true;
                self.cmd.cuda_host_only = false;
                self.cmd
                    .codegen_abi_flags
                    .push("--cuda-device-only".to_string());
            }
            "--cuda-compile-host-device" => {
                self.cmd.cuda_host_only = false;
                self.cmd.cuda_device_only = false;
            }
            "--no-cuda-version-check" => {}
            "-fgpu-rdc" => {
                self.cmd.gpu_rdc = true;
                self.cmd.codegen_abi_flags.push("-fgpu-rdc".to_string());
            }
            "-fno-gpu-rdc" => {
                self.cmd.gpu_rdc = false;
                self.cmd.codegen_abi_flags.push("-fno-gpu-rdc".to_string());
            }
            "--expt-extended-lambda" | "-expt-extended-lambda" | "--extended-lambda" => {
                self.cmd.expt_extended_lambda = true;
                self.cmd
                    .codegen_abi_flags
                    .push("--expt-extended-lambda".to_string());
            }
            "--expt-relaxed-constexpr" | "-expt-relaxed-constexpr" => {
                self.cmd.expt_relaxed_constexpr = true;
                self.cmd
                    .codegen_abi_flags
                    .push("--expt-relaxed-constexpr".to_string());
            }
            "-ansi" => {
                self.cmd.ansi = true;
                self.cmd.language_standard = None;
                self.cmd.codegen_abi_flags.push("-ansi".to_string());
            }
            "-dc" | "--device-c" => set_device_compile(&mut self.cmd, true),
            "-dw" | "--device-w" => set_device_compile(&mut self.cmd, false),
            // Device linking can target a fatbin or cubin but not PTX, regardless
            // of the order of the phase flags.
            "-dlink" | "--device-link" if self.cmd.nvcc_phase == NvccPhase::Ptx => {}
            "-fatbin" | "--fatbin" | "-cubin" | "--cubin"
                if self.cmd.nvcc_phase == NvccPhase::DeviceLink => {}
            "-dlink" | "--device-link" => self.cmd.nvcc_phase = NvccPhase::DeviceLink,
            "-fatbin" | "--fatbin" => self.cmd.nvcc_phase = NvccPhase::Fatbin,
            "-ptx" | "--ptx" => self.cmd.nvcc_phase = NvccPhase::Ptx,
            "-cubin" | "--cubin" => self.cmd.nvcc_phase = NvccPhase::Cubin,
            "--forward-unknown-to-host-compiler" | "-forward-unknown-to-host-compiler" => {
                self.cmd.forward_unknown_to_host_compiler = true;
            }
            "--forward-unknown-to-host-linker" | "-forward-unknown-to-host-linker" => {
                self.cmd.forward_unknown_to_host_linker = true;
            }
            "--forward-unknown-opts" | "-forward-unknown-opts" => {
                self.cmd.forward_unknown_to_host_compiler = true;
                self.cmd.forward_unknown_to_host_linker = true;
            }
            "-V" => self.saw_capital_v = true,
            "--version" => self.cmd.print_version = true,
            "-v" | "--verbose" => self.cmd.verbose = true,
            "--dryrun" | "-dryrun" => self.cmd.dry_run = true,
            "--keep" | "-keep" | "--save-temps" | "-save-temps" => {
                self.cmd.keep_intermediates = true;
            }
            "--daemon" => self.cmd.daemon_mode = true,
            "--daemon-stop" => self.cmd.daemon_stop = true,
            "--vk-accel" => self.cmd.hosted.use_vulkan_lex_prescan = true,
            "-M" | "--generate-dependencies" => {
                self.cmd.depfile.enabled = true;
                self.cmd.depfile.preprocess_only = true;
                self.cmd.depfile.exclude_system = false;
                self.cmd.preprocess_only = true;
            }
            "-MM" | "--generate-nonsystem-dependencies" => {
                self.cmd.depfile.enabled = true;
                self.cmd.depfile.preprocess_only = true;
                self.cmd.depfile.exclude_system = true;
                self.cmd.preprocess_only = true;
            }
            "-MD" | "--generate-dependencies-with-compile" => {
                self.cmd.depfile.enabled = true;
                self.cmd.depfile.preprocess_only = false;
                self.cmd.depfile.exclude_system = false;
                self.cmd.preprocess_only = self.explicit_dash_e;
            }
            "-MMD" | "--generate-nonsystem-dependencies-with-compile" => {
                self.cmd.depfile.enabled = true;
                self.cmd.depfile.preprocess_only = false;
                self.cmd.depfile.exclude_system = true;
                self.cmd.preprocess_only = self.explicit_dash_e;
            }
            "-MP" | "--generate-dependency-targets" => self.cmd.depfile.phony_targets = true,
            // Accept -MG without an operand; missing-header handling isn't modeled here.
            "-MG" => self.nvcc_forwardable_flags.push(arg.to_string()),
            // Host GCC/Clang query, standard-include, PIC/PIE, and linker mode flags
            "-dumpmachine" | "--dumpmachine" => {
                self.cmd.hosted.query_dumpmachine = true;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-dumpversion" | "--dumpversion" | "-dumpfullversion" | "--dumpfullversion" => {
                self.cmd.hosted.query_dumpversion = true;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-print-search-dirs" | "--print-search-dirs" => {
                self.cmd.hosted.query_print_search_dirs = true;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-print-multiarch" | "--print-multiarch" => {
                self.cmd.hosted.query_print_multiarch = true;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-print-libgcc-file-name" | "--print-libgcc-file-name" => {
                self.cmd.hosted.query_print_file_name = Some("libgcc.a".to_string());
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-fsyntax-only" => {
                self.cmd.hosted.syntax_only = true;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-nostdinc" => {
                self.cmd.hosted.nostdinc = true;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-nostdinc++" => {
                self.cmd.hosted.nostdincxx = true;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-nobuiltininc" => {
                self.cmd.hosted.nobuiltininc = true;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-nostdlibinc" => {
                self.cmd.hosted.nostdlibinc = true;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-nostdlib" => {
                self.cmd.hosted.nostdlib = true;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-nostartfiles" => {
                self.cmd.hosted.nostartfiles = true;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-nodefaultlibs" => {
                self.cmd.hosted.nodefaultlibs = true;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-pie" | "--pie" => {
                self.cmd.hosted.pie_override = Some(true);
                self.cmd.hosted.static_link = false;
                self.lstate.allow_shared = true;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-no-pie" | "--no-pie" => {
                self.cmd.hosted.pie_override = Some(false);
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-static" | "--static" | "-static-pie" => {
                self.cmd.hosted.static_link = true;
                self.lstate.allow_shared = false;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-rdynamic" | "--export-dynamic" | "-export-dynamic" => {
                self.cmd.hosted.export_dynamic = true;
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            "-target" => {
                let val = valued_flag_value(args, i, None)?;
                self.cmd.target = TargetArch::parse_triple_or_arch(&val)
                    .ok_or(CliError::UnsupportedTarget { target: val })?;
            }
            // Keep opaque host options paired with their operands. In particular,
            // -Xclang/-Xassembler values are not driver options or input files.
            "--param"
            | "-param"
            | "-isysroot"
            | "-imacros"
            | "-aux-info"
            | "-iprefix"
            | "-iwithprefix"
            | "-iwithprefixbefore"
            | "-dumpdir"
            | "-dumpbase"
            | "-dumpbase-ext"
            | "-Xassembler"
            | "-Xclang"
            | "-resource-dir"
            | "-include-pch"
            | "-MJ"
            | "-serialize-diagnostics" => {
                let flag_s = arg.to_string();
                let val = valued_flag_value(args, i, None)?;
                self.nvcc_forwardable_flags.push(flag_s);
                self.nvcc_forwardable_flags.push(val);
            }
            _ if apply_single_host_compiler_flag(&mut self.cmd.hosted, arg) => {
                record_if_abi_flag(&mut self.cmd.codegen_abi_flags, arg);
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--target"]) => {
                let val = valued_flag_value(args, i, inl)?;
                self.cmd.target = TargetArch::parse_triple_or_arch(&val)
                    .ok_or(CliError::UnsupportedTarget { target: val })?;
            }
            _ if let Some(inl) = match_valued_flag(arg, &["-rdc", "--relocatable-device-code"]) => {
                let val = valued_flag_value(args, i, inl)?;
                self.cmd.gpu_rdc = parse_bool_flag("-rdc", &val)?;
                self.cmd
                    .codegen_abi_flags
                    .push(format!("-rdc={}", self.cmd.gpu_rdc));
            }
            _ if let Some(inl) = match_valued_flag(arg, &["-gencode", "--generate-code"]) => {
                let spec_str = valued_flag_value(args, i, inl)?;
                self.cmd.gencode_specs.extend(parse_gencode_clause(&spec_str)?);
            }
            _ if let Some(inl) =
                match_valued_flag(arg, &["-arch", "--gpu-architecture", "--cuda-gpu-arch"]) =>
            {
                let sm_str = valued_flag_value(args, i, inl)?;
                self.cmd
                    .gencode_specs
                    .push(parse_shorthand_cuda_arch(&sm_str)?);
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--socket", "--daemon-sock"]) => {
                self.cmd.socket_path = Some(PathBuf::from(valued_flag_value(args, i, inl)?));
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--window-ms", "--daemon-window-ms"]) => {
                let v = valued_flag_value(args, i, inl)?;
                self.cmd.daemon_window_ms =
                    Some(v.parse::<u64>().map_err(|_| CliError::InvalidNumericFlag {
                        flag: "--window-ms".to_string(),
                        value: v,
                    })?);
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--max-batch", "--daemon-max-batch"]) => {
                let v = valued_flag_value(args, i, inl)?;
                self.cmd.daemon_max_batch =
                    Some(v.parse::<usize>().map_err(|_| CliError::InvalidNumericFlag {
                        flag: "--max-batch".to_string(),
                        value: v,
                    })?);
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--ptxas"]) => {
                self.cmd.hosted.ptxas_bin = Some(PathBuf::from(valued_flag_value(args, i, inl)?));
            }
            _ if let Some(inl) = match_valued_flag(arg, &["-include", "--include"]) => {
                let orig_flag = arg.to_string();
                let inc = valued_flag_value(args, i, inl)?;
                if inl.is_some() {
                    self.nvcc_forwardable_flags.push(orig_flag);
                } else {
                    self.nvcc_forwardable_flags.push(orig_flag);
                    self.nvcc_forwardable_flags.push(inc.clone());
                }
                self.cmd.hosted.pre_includes.push(PathBuf::from(inc));
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--library-path"]) => {
                self.cmd
                    .hosted
                    .search_dirs
                    .push(PathBuf::from(valued_flag_value(args, i, inl)?));
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--library"]) => {
                let spec = valued_flag_value(args, i, inl)?;
                self.lstate
                    .push_library(&self.cmd.hosted, &mut self.cmd.ordered_items, spec);
            }
            _ if let Some(prog) = arg
                .strip_prefix("-print-prog-name=")
                .or_else(|| arg.strip_prefix("--print-prog-name=")) =>
            {
                self.cmd.hosted.query_print_prog_name = Some(prog.to_string());
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            _ if let Some(file) = arg
                .strip_prefix("-print-file-name=")
                .or_else(|| arg.strip_prefix("--print-file-name=")) =>
            {
                self.cmd.hosted.query_print_file_name = Some(file.to_string());
                self.nvcc_forwardable_flags.push(arg.to_string());
            }
            _ if let Some(inl) = match_valued_flag(arg, &["-std", "--std"]) => {
                let value = valued_flag_value(args, i, inl)?;
                let standard = LanguageStandard::parse(&value)
                    .ok_or(CliError::UnsupportedLanguageStandard { value })?;
                self.cmd.language_standard = Some(standard);
                self.cmd.ansi = false;
                self.cmd.codegen_abi_flags.push(standard.canonical_flag());
            }
            _ if let Some(inl) = match_valued_flag(arg, &OPTIONS_FILE_FLAGS) => {
                let value = valued_flag_value(args, i, inl)?;
                self.cmd.options_files.extend(
                    value
                        .split(',')
                        .filter(|file| !file.is_empty())
                        .map(PathBuf::from),
                );
            }
            _ if let Some(inl) = match_valued_flag(arg, &["-ccbin", "--compiler-bindir"]) => {
                self.cmd.host_compiler_bindir =
                    Some(PathBuf::from(valued_flag_value(args, i, inl)?));
            }
            _ if let Some((inl, tool)) = TOOL_OPTION_FLAGS
                .iter()
                .find_map(|(names, tool)| Some((match_valued_flag(arg, names)?, *tool))) =>
            {
                let value = valued_flag_value(args, i, inl)?;
                match tool {
                    ToolOptions::Ptxas => {
                        self.cmd.ptxas_args.extend(split_xcompiler_tokens(&value)?);
                    }
                    ToolOptions::Fatbin => {
                        self.cmd.fatbin_args.extend(split_xcompiler_tokens(&value)?);
                    }
                    ToolOptions::Cudafe => {
                        self.cmd.cudafe_args.extend(split_xcompiler_tokens(&value)?);
                    }
                    ToolOptions::Cicc => self.cmd.cicc_args.extend(split_xcompiler_tokens(&value)?),
                    ToolOptions::Nvlink => {
                        self.cmd.nvlink_args.extend(split_xcompiler_tokens(&value)?);
                    }
                }
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--keep-dir", "-keep-dir"]) => {
                self.cmd.keep_dir = Some(PathBuf::from(valued_flag_value(args, i, inl)?));
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--threads"]) => {
                let value = valued_flag_value(args, i, inl)?;
                self.cmd.threads = Some(parse_thread_count("--threads", &value)?);
            }
            "-t" if args.get(*i + 1).is_some_and(|next| is_all_digits(next)) => {
                *i += 1;
                self.cmd.threads = Some(parse_thread_count("-t", &args[*i])?);
            }
            // resolve_driver_modes already validated all overrides. Replaying
            // them here would parse intervening options under the wrong persona.
            _ if arg.starts_with("--driver-mode=") => {}
            _ if let Some(inl) = match_valued_flag(arg, &["--dependency-output"]) => {
                self.cmd.depfile.output_file =
                    Some(PathBuf::from(valued_flag_value(args, i, inl)?));
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--dependency-target-name"]) => {
                let target = valued_flag_value(args, i, inl)?;
                self.cmd.depfile.targets.push(DepTarget::LiteralMt(target));
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--output-file"]) => {
                self.cmd.output = Some(PathBuf::from(valued_flag_value(args, i, inl)?));
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--include-path"]) => {
                for dir in split_nvcc_list(&valued_flag_value(args, i, inl)?) {
                    self.cmd.include_dirs.push(IncludeDir {
                        tier: IncludeTier::Include,
                        path: PathBuf::from(dir),
                    });
                }
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--system-include"]) => {
                for dir in split_nvcc_list(&valued_flag_value(args, i, inl)?) {
                    self.cmd.include_dirs.push(IncludeDir {
                        tier: IncludeTier::Isystem,
                        path: PathBuf::from(dir),
                    });
                }
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--define-macro"]) => {
                for spec in split_nvcc_list(&valued_flag_value(args, i, inl)?) {
                    push_define_directive(&mut self.cmd, &spec);
                }
            }
            _ if let Some(inl) = match_valued_flag(arg, &["--undefine-macro"]) => {
                for name in split_nvcc_list(&valued_flag_value(args, i, inl)?) {
                    push_undef_directive(&mut self.cmd, &name);
                }
            }
            // Recognize nvcc's -o... options before the attached -o<file> fallback.
            "-objtemp" | "--objdir-as-tempdir" | "-optix-ir" | "--optix-ir"
                if self.cmd.persona.is_nvcc() => {}
            // Don't eat a source or the next flag after a bare host -O/-Werror.
            // Numeric arguments have the same ABI and forwarding policy as -O3/-m64.
            "-O" | "--optimize" | "-m" | "--machine"
                if self.cmd.persona.is_nvcc()
                    && args.get(*i + 1).is_some_and(|v| is_all_digits(v)) =>
            {
                let prefix = if matches!(arg, "-O" | "--optimize") {
                    "-O"
                } else {
                    "-m"
                };
                let joined = format!("{prefix}{}", valued_flag_value(args, i, None)?);
                self.cmd.codegen_abi_flags.push(joined.clone());
                self.nvcc_forwardable_flags.push(joined);
            }
            "-Werror" | "--Werror"
                if self.cmd.persona.is_nvcc()
                    && args
                        .get(*i + 1)
                        .is_some_and(|v| v.split(',').all(is_nvcc_warning_kind)) =>
            {
                *i += 1;
            }
            _ if self.cmd.persona.is_nvcc()
                && let Some(inl) = match_diag_flag(arg, &["suppress", "error", "warn"])
                    .or_else(|| match_valued_flag(arg, NVCC_VALUE_OPTIONS)) =>
            {
                let _ = valued_flag_value(args, i, inl)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn try_ingest_attached_or_positional(
        &mut self,
        args: &[String],
        i: &mut usize,
    ) -> Result<bool, CliError> {
        let arg = args[*i].as_str();
        // Multi-char attached prefixes first, then single-char attached prefixes, then positional.
        if arg.starts_with("-include")
            && !arg.starts_with("-include=")
            && !arg.starts_with("-include-pch")
            && arg.len() > "-include".len()
        {
            self.nvcc_forwardable_flags.push(arg.to_string());
            self.cmd
                .hosted
                .pre_includes
                .push(PathBuf::from(&arg["-include".len()..]));
        } else if let Some(att) = match_attached_flag(arg, &["-iquote"]) {
            self.cmd.include_dirs.push(IncludeDir {
                tier: IncludeTier::Iquote,
                path: PathBuf::from(valued_flag_value(args, i, att)?),
            });
        } else if let Some(att) = match_attached_flag(arg, &["-isystem", "-cxx-isystem"]) {
            self.cmd.include_dirs.push(IncludeDir {
                tier: IncludeTier::Isystem,
                path: PathBuf::from(valued_flag_value(args, i, att)?),
            });
        } else if let Some(att) = match_attached_flag(arg, &["-idirafter"]) {
            self.cmd.include_dirs.push(IncludeDir {
                tier: IncludeTier::Idirafter,
                path: PathBuf::from(valued_flag_value(args, i, att)?),
            });
        } else if let Some(att) = match_attached_flag(arg, &["-MF"]) {
            self.cmd.depfile.output_file = Some(PathBuf::from(valued_flag_value(args, i, att)?));
        } else if let Some(att) = match_attached_flag(arg, &["-MT"]) {
            self.cmd
                .depfile
                .targets
                .push(DepTarget::LiteralMt(valued_flag_value(args, i, att)?));
        } else if let Some(att) = match_attached_flag(arg, &["-MQ"]) {
            self.cmd
                .depfile
                .targets
                .push(DepTarget::QuotedMq(valued_flag_value(args, i, att)?));
        } else if let Some(att) = match_attached_flag(arg, &["-I"]) {
            self.cmd.include_dirs.push(IncludeDir {
                tier: IncludeTier::Include,
                path: PathBuf::from(valued_flag_value(args, i, att)?),
            });
        } else if let Some(att) = match_attached_flag(arg, &["-B"]) {
            let orig = arg.to_string();
            let dir = valued_flag_value(args, i, att)?;
            if att.is_some() {
                self.nvcc_forwardable_flags.push(orig);
            } else {
                self.nvcc_forwardable_flags.push(orig);
                self.nvcc_forwardable_flags.push(dir.clone());
            }
            self.cmd.hosted.b_dirs.push(PathBuf::from(dir));
        } else if let Some(att) = match_attached_flag(arg, &["-L"]) {
            self.cmd
                .hosted
                .search_dirs
                .push(PathBuf::from(valued_flag_value(args, i, att)?));
        } else if let Some(att) = match_attached_flag(arg, &["-l"]) {
            let spec = valued_flag_value(args, i, att)?;
            self.lstate
                .push_library(&self.cmd.hosted, &mut self.cmd.ordered_items, spec);
        } else if let Some(att) = match_attached_flag(arg, &["-D"]) {
            let spec = valued_flag_value(args, i, att)?;
            push_define_directive(&mut self.cmd, &spec);
        } else if let Some(att) = match_attached_flag(arg, &["-U"]) {
            let name = valued_flag_value(args, i, att)?;
            push_undef_directive(&mut self.cmd, &name);
        } else if let Some(att) = match_attached_flag(arg, &["-o"]) {
            self.cmd.output = Some(PathBuf::from(valued_flag_value(args, i, att)?));
        } else if let Some(att) = match_attached_flag(arg, &["-x"]) {
            let language = valued_flag_value(args, i, att)?;
            self.cmd.codegen_abi_flags.push(format!("-x{language}"));
            let active = (language != "none").then_some(language);
            self.cur_x_lang = active.clone();
            self.cmd.explicit_language = active;
        } else if !arg.starts_with('-') || arg == "-" {
            self.push_positional_input(arg)?;
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    fn output_is_per_input(&self) -> bool {
        let cmd = &self.cmd;
        // Clang's -fsyntax-only overrides -c/-S, but not preprocessing.
        if cmd.hosted.syntax_only
            && matches!(cmd.persona, DriverPersona::Clang | DriverPersona::Clangxx)
        {
            return cmd.preprocess_only;
        }
        // GCC permits -M/-MM alone to share a dependency destination, as does
        // the native driver. Clang and nvcc treat it as a per-input output.
        let preprocess = match cmd.persona {
            DriverPersona::Gcc | DriverPersona::Gxx | DriverPersona::GpuccNg => {
                self.explicit_dash_e
            }
            _ => cmd.preprocess_only,
        };
        cmd.compile_only || cmd.assemble_only || preprocess || device_only(cmd)
    }

    fn finish(mut self) -> Result<ParsedCommand, CliError> {
        self.flush_pending_xcompiler_tokens()?;
        self.flush_pending_xpreprocessor_tokens()?;
        self.flush_pending_linker_tokens()?;
        self.lstate.ensure_groups_closed()?;

        if self.saw_capital_v {
            if self.cmd.persona.is_nvcc() {
                self.cmd.print_version = true;
            } else {
                self.nvcc_forwardable_flags.push("-V".to_string());
            }
        }

        if self.saw_untyped_stdin
            && !(self.cmd.preprocess_only || self.cmd.depfile.preprocess_only)
        {
            return Err(CliError::StdinRequiresPreprocessOrLanguage);
        }

        // Count every driver operand, even a stray number or object, but not
        // linker-only inputs injected into ordered_items by -Wl, or -Xlinker.
        if self.cmd.output.is_some() && self.output_is_per_input() {
            let mut files = self.cmd.inputs.iter().filter(|path| {
                !self.cmd.persona.is_nvcc() || path.as_path() != Path::new("__cmake_determine_cuda")
            });
            if files.nth(1).is_some() {
                return Err(CliError::CannotSpecifyOutputWithMultipleFiles);
            }
        }

        if self.cmd.forward_unknown_to_host_compiler {
            self.cmd
                .host_compiler_args
                .extend(self.nvcc_forwardable_flags.iter().cloned());
        }
        if self.cmd.forward_unknown_to_host_linker {
            self.cmd
                .host_linker_args
                .extend(self.nvcc_forwardable_flags);
        }

        Ok(self.cmd)
    }
}

// These nvcc options also take a separate operand. Even where the backend
// doesn't model the option, its value must not become an input file.
const NVCC_VALUE_OPTIONS: &[&str] = &[
    "-odir",
    "--output-directory",
    "-opt-info",
    "--optimization-info",
    "-code",
    "--gpu-code",
    "-split-compile",
    "--split-compile",
    "-split-compile-extended",
    "--split-compile-extended",
    "-cudart",
    "--cudart",
    "-cudadevrt",
    "--cudadevrt",
    "-maxrregcount",
    "--maxrregcount",
    "-default-stream",
    "--default-stream",
];

#[derive(Copy, Clone)]
enum ToolOptions {
    Ptxas,
    Fatbin,
    Cudafe,
    Cicc,
    Nvlink,
}

const TOOL_OPTION_FLAGS: [(&[&str], ToolOptions); 5] = [
    (&["-Xptxas", "--ptxas-options"], ToolOptions::Ptxas),
    (&["-Xfatbin", "--fatbin-options"], ToolOptions::Fatbin),
    (&["-Xcudafe"], ToolOptions::Cudafe),
    (&["-Xcicc"], ToolOptions::Cicc),
    (&["-Xnvlink", "--nvlink-options"], ToolOptions::Nvlink),
];

fn device_only(cmd: &ParsedCommand) -> bool {
    cmd.cuda_device_only
        || matches!(
            cmd.nvcc_phase,
            NvccPhase::Ptx | NvccPhase::Fatbin | NvccPhase::Cubin
        )
}

fn command_is_linking(cmd: &ParsedCommand) -> bool {
    let is_cmake_nvcc_dummy = cmd.persona.is_nvcc()
        && cmd.ordered_items.len() == 1
        && matches!(
            &cmd.ordered_items[0],
            OrderedDriverItem::ExternalObject { path, .. }
                if path == Path::new("__cmake_determine_cuda")
        );
    let has_real_inputs = !cmd.ordered_items.is_empty() && !is_cmake_nvcc_dummy;
    has_real_inputs
        && !cmd.compile_only
        && !cmd.assemble_only
        && !cmd.preprocess_only
        && !cmd.depfile.preprocess_only
        && !cmd.hosted.syntax_only
        && !device_only(cmd)
}

fn pending_linker_flag_awaits_value(last: Option<&String>) -> bool {
    let Some(tok) = last.map(String::as_str) else {
        return false;
    };
    matches!(
        tok,
        "-rpath"
            | "--rpath"
            | "-rpath-link"
            | "--rpath-link"
            | "-soname"
            | "--soname"
            | "-h"
            | "--dynamic-linker"
            | "-dynamic-linker"
            | "--sysroot"
            | "-e"
            | "--entry"
            | "-init"
            | "--init"
            | "-fini"
            | "--fini"
            | "-u"
            | "--undefined"
            | "-undefined"
            | "-T"
            | "--script"
            | "-z"
            | "-Map"
            | "--Map"
            | "-L"
            | "-l"
            | "--base-addr"
            | "--veneer-range"
            | "--version-script"
            | "-version-script"
            | "--dynamic-list"
            | "-dynamic-list"
            | "--retain-symbols-file"
            | "-retain-symbols-file"
            | "--symbol-ordering-file"
            | "-symbol-ordering-file"
            | "--exclude-libs"
            | "-exclude-libs"
            | "--unresolved-symbols"
            | "-unresolved-symbols"
            | "-m"
            | "-O"
            | "--thread-count"
            | "-plugin"
            | "--plugin"
            | "-plugin-opt"
            | "--plugin-opt"
            | "--hash-style"
            | "-hash-style"
    )
}

fn set_device_compile(cmd: &mut ParsedCommand, relocatable: bool) {
    cmd.gpu_rdc = relocatable;
    cmd.compile_only = true;
    cmd.codegen_abi_flags.push(format!("-rdc={relocatable}"));
}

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

fn is_nvcc_warning_kind(value: &str) -> bool {
    matches!(
        value,
        "all-warnings"
            | "conversion"
            | "cross-execution-space-call"
            | "default-stream-launch"
            | "deprecated-declarations"
            | "ext-lambda-captures-this"
            | "missing-launch-bounds"
            | "reorder"
    )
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

fn push_define_directive(cmd: &mut ParsedCommand, spec: &str) {
    let (name, value) = match spec.split_once('=') {
        Some((n, v)) => (n.to_string(), v.to_string()),
        None => (spec.to_string(), "1".to_string()),
    };
    cmd.codegen_abi_flags.push(format!("-D{name}={value}"));
    cmd.macros.push(MacroDirective::Define { name, value });
}

fn push_undef_directive(cmd: &mut ParsedCommand, name: &str) {
    cmd.codegen_abi_flags.push(format!("-U{name}"));
    cmd.macros.push(MacroDirective::Undef {
        name: name.to_string(),
    });
}

fn split_xcompiler_tokens(raw: &str) -> Result<Vec<String>, CliError> {
    let mut tokens: Vec<String> = Vec::new();
    let mut chars = raw.chars().peekable();

    while let Some(&ch) = chars.peek() {
        if is_libiberty_space(ch) || ch == ',' {
            chars.next();
            continue;
        }

        let (mut tok, mut squote, mut dquote, mut bsquote) = (String::new(), false, false, false);
        let (mut saw_quote, mut pushed_any) = (false, false);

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

// EDG-style diagnostic controls accept one or two leading dashes, '-' or '_' after
// `diag`, and either a separate or an `=`-joined value.
fn match_diag_flag<'a>(arg: &'a str, actions: &[&str]) -> Option<Option<&'a str>> {
    let rest = arg
        .strip_prefix("-diag")
        .or_else(|| arg.strip_prefix("--diag"))?;
    match_valued_flag(rest.strip_prefix(['-', '_'])?, actions)
}

fn is_rejected_foreign_compiler_flag(persona: DriverPersona, arg: &str) -> bool {
    if persona.is_nvcc() {
        return false;
    }

    // Intel's -wd/-we/-ww/-wr take numeric lists. Leave -W... and unrelated -w... alone.
    if let Some(codes) = arg
        .strip_prefix("-w")
        .and_then(|s| s.strip_prefix(['d', 'e', 'w', 'r']))
    {
        return codes.split(',').all(is_all_digits);
    }

    // Foreign options probed by Autoconf/CMake against host GCC/Clang drivers.
    const DIAG_ACTIONS: &[&str] = &[
        "error", "disable", "warn", "warning", "remark", "once", "enable", "suppress",
    ];
    if match_diag_flag(arg, DIAG_ACTIONS).is_some()
        || matches!(
            arg,
            "--display_error_number"
                | "-display_error_number"
                | "--no_exceptions"
                | "-no_exceptions"
                | "-qopenmp"
                | "-qno-openmp"
                | "-ipo"
                | "-no-ipo"
                | "-intel-extensions"
                | "-no-intel-extensions"
                | "-silent"
                | "-noswitcherror"
        )
        || arg.starts_with("-Minfo") // includes -Minform=...
        || arg.starts_with("-qhalt=")
        || arg.starts_with("-qflag=")
        || arg.starts_with("-errwarn=")
        || arg.starts_with("-errtags=")
    {
        return true;
    }

    // Clang-only options probed by CMake / gnulib `gl_WARN_ADD` against `gcc` / `g++` personas
    // (where stock GCC exits non-zero with `unrecognized command-line option '...'`).
    if matches!(persona, DriverPersona::Gcc | DriverPersona::Gxx)
        && (arg == "-Qunused-arguments"
            || arg.starts_with("-fmax-type-align=")
            || matches!(
                arg,
                "-Weverything"
                    | "-Warray-bounds-pointer-arithmetic"
                    | "-Wassign-enum"
                    | "-Wc11-extensions"
                    | "-Wc2x-compat"
                    | "-Wc2x-extensions"
                    | "-Wc99-compat"
                    | "-Wconditional-uninitialized"
                    | "-Wdocumentation"
                    | "-Wduplicate-enum"
                    | "-Wempty-translation-unit"
                    | "-Wextra-semi-stmt"
                    | "-Wflexible-array-extensions"
                    | "-Wnewline-eof"
                    | "-Wshift-sign-overflow"
                    | "-Wstring-conversion"
            ))
    {
        return true;
    }

    false
}

fn apply_single_host_compiler_flag(hosted: &mut HostedOptions, tok: &str) -> bool {
    match tok {
        "-fPIC" | "-fpic" | "-fPIE" | "-fpie" => hosted.pic_override = Some(true),
        "-fno-PIC" | "-fno-pic" => hosted.pic_override = Some(false),
        "-fno-PIE" | "-fno-pie" => {
            if hosted.pic_override.is_none() {
                hosted.pic_override = Some(false);
            }
            if hosted.pie_override.is_none() {
                hosted.pie_override = Some(false);
            }
        }
        "-funsigned-char" | "-fno-signed-char" => hosted.char_unsigned_override = Some(true),
        "-fsigned-char" | "-fno-unsigned-char" => hosted.char_unsigned_override = Some(false),
        "-pthread" => hosted.pthread = true,
        "-fopenmp" => hosted.fopenmp = true,
        "-fno-openmp" => hosted.fopenmp = false,
        "-ffunction-sections" => hosted.function_sections = true,
        "-fno-function-sections" => hosted.function_sections = false,
        "-fdata-sections" => hosted.data_sections = true,
        "-fno-data-sections" => hosted.data_sections = false,
        _ if tok.starts_with("-fopenmp=") => hosted.fopenmp = true,
        _ if let Some(vis) = tok.strip_prefix("-fvisibility=") => {
            hosted.visibility = Some(vis.to_string());
        }
        _ => return false,
    }
    true
}

fn apply_xcompiler_host_flag(hosted: &mut HostedOptions, tok: &str) {
    if !apply_single_host_compiler_flag(hosted, tok) {
        match tok {
            "-shared" | "--shared" => {
                hosted.shared = true;
                hosted.static_link = false;
            }
            "-pie" | "--pie" => {
                hosted.pie_override = Some(true);
                hosted.static_link = false;
            }
            "-no-pie" | "--no-pie" => hosted.pie_override = Some(false),
            "-static" | "--static" | "-static-pie" => hosted.static_link = true,
            _ => {}
        }
    }
}

fn record_if_abi_flag(abi_flags: &mut Vec<String>, flag: &str) {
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

fn parse_gencode_clause(spec: &str) -> Result<Vec<GencodeSpec>, CliError> {
    let mut virtual_arch: Option<String> = None;
    let mut saw_code = false;
    let mut code_items: Vec<String> = Vec::new();

    let (mut parts, mut depth, mut start) = (Vec::new(), 0usize, 0usize);
    for (idx, ch) in spec.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' if depth > 0 => depth -= 1,
            ']' => return Err(CliError::InvalidGencodeSpec { spec: spec.to_string() }),
            ',' if depth == 0 => {
                parts.push(&spec[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(CliError::InvalidGencodeSpec { spec: spec.to_string() });
    }
    parts.push(&spec[start..]);

    for part in parts {
        let Some((k, v)) = part.trim().split_once('=') else {
            return Err(CliError::InvalidGencodeSpec { spec: spec.to_string() });
        };
        let v_clean = v.trim().trim_matches('"').trim_matches('\'');
        match k.trim() {
            "arch" if virtual_arch.is_none() => virtual_arch = Some(v_clean.to_string()),
            "code" if !saw_code => {
                saw_code = true;
                let inner = if v_clean.starts_with('[') || v_clean.ends_with(']') {
                    v_clean
                        .strip_prefix('[')
                        .and_then(|s| s.strip_suffix(']'))
                        .ok_or_else(|| CliError::InvalidGencodeSpec { spec: spec.to_string() })?
                } else {
                    v_clean
                };
                if inner.contains('[') || inner.contains(']') {
                    return Err(CliError::InvalidGencodeSpec { spec: spec.to_string() });
                }
                code_items.extend(
                    inner
                        .split(',')
                        .map(str::trim)
                        .filter(|t| !t.is_empty())
                        .map(String::from),
                );
            }
            _ => return Err(CliError::InvalidGencodeSpec { spec: spec.to_string() }),
        }
    }

    let v_arch = virtual_arch.ok_or_else(|| CliError::InvalidGencodeSpec { spec: spec.to_string() })?;
    let (virtual_sm, _) = v_arch
        .strip_prefix("compute_")
        .and_then(parse_sm_digits)
        .ok_or_else(|| CliError::InvalidGencodeSpec { spec: spec.to_string() })?;
    if code_items.is_empty() {
        return Err(CliError::InvalidGencodeSpec { spec: spec.to_string() });
    }

    let mut out = Vec::with_capacity(code_items.len());
    for code in code_items {
        let (rest, emit_cubin, emit_ptx) = if let Some(r) = code.strip_prefix("sm_") {
            (r, true, false)
        } else if let Some(r) = code.strip_prefix("compute_") {
            (r, false, true)
        } else if let Some(r) = code.strip_prefix("lto_") {
            (r, true, false)
        } else {
            return Err(CliError::InvalidGencodeSpec { spec: spec.to_string() });
        };
        let (sm_num, accel) =
            parse_sm_digits(rest).ok_or_else(|| CliError::InvalidGencodeSpec { spec: spec.to_string() })?;
        if virtual_sm > sm_num {
            return Err(CliError::InvalidGencodeSpec { spec: spec.to_string() });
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
        let (num, accel) =
            parse_sm_digits(rest).ok_or_else(|| CliError::InvalidGencodeSpec { spec: raw.to_string() })?;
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
        let (num, accel) =
            parse_sm_digits(rest).ok_or_else(|| CliError::InvalidGencodeSpec { spec: raw.to_string() })?;
        Ok(GencodeSpec {
            virtual_arch: raw.to_string(),
            real_code: raw.to_string(),
            sm_number: num,
            arch_accelerated: accel,
            emit_cubin: false,
            emit_ptx: true,
        })
    } else {
        Err(CliError::InvalidGencodeSpec { spec: raw.to_string() })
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
    digits.parse::<u32>().ok().filter(|&n| n > 0).map(|n| (n, accel))
}

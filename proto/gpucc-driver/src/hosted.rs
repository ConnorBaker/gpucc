//! Hosted Compiler, Preprocessor-Search, Linker Stream & Environment Options for `gpucc-driver`.
//!
//! Provides the modular hosted & linker schema consumed by [`crate::cli::ParsedCommand`], sharing
//! one linker-option parser across top-level driver invocations, `-Wl,*` / `-Xlinker` streams, and
//! `$NIX_LDFLAGS_BEFORE` / `$NIX_LDFLAGS`.

use std::path::{Path, PathBuf};

use crate::cli::{
    CliError, MAX_ARGS, ParsedCommand, match_valued_flag, tokenize_libiberty_buildargv,
    valued_flag_value,
};
use crate::nvcc_persona::DriverPersona;

/// CLI options for `gpucc-ng --daemon`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DaemonCliOptions {
    pub socket_path: Option<PathBuf>,
    pub window_ms: Option<u64>,
    pub max_batch: Option<usize>,
}

/// Snapshot of client process environment variables affecting driver parsing and header search.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DriverEnv {
    pub driver_persona: Option<String>,
    pub nix_cc_wrapper_active: bool,
    pub args_preexpanded: bool,
    pub nix_cflags_compile_before: Option<String>,
    pub nix_cflags_compile: Option<String>,
    pub nix_ldflags_before: Option<String>,
    pub nix_ldflags: Option<String>,
    pub ptxas: Option<String>,
    pub path: Option<String>,
    pub source_date_epoch: Option<String>,
    pub c_include_path: Option<String>,
    pub cplus_include_path: Option<String>,
    pub gpucc_system_includes: Option<String>,
    pub gpucc_cxx_system_includes: Option<String>,
    pub gpucc_cuda_root: Option<String>,
    pub gpucc_lib_dirs: Option<String>,
}

const SYNTH_ENV_PREFIX: &str = "--__gpucc-env-";
const SYNTH_ENV_PRESENT: &str = "--__gpucc-env-present=1";

pub fn nix_cc_wrapper_already_active() -> bool {
    std::env::vars_os()
        .any(|(k, v)| k.to_string_lossy().starts_with("NIX_CC_WRAPPER_FLAGS_SET") && !v.is_empty())
}

impl DriverEnv {
    /// Capture compilation-relevant environment variables from the current process.
    pub fn from_process_env() -> Self {
        let get = |k: &str| -> Option<String> {
            std::env::var_os(k)
                .filter(|v| !v.is_empty())
                .map(|v| v.to_string_lossy().into_owned())
        };
        Self {
            driver_persona: get("GPUCC_DRIVER_PERSONA"),
            nix_cc_wrapper_active: nix_cc_wrapper_already_active(),
            args_preexpanded: false,
            nix_cflags_compile_before: get("NIX_CFLAGS_COMPILE_BEFORE"),
            nix_cflags_compile: get("NIX_CFLAGS_COMPILE"),
            nix_ldflags_before: get("NIX_LDFLAGS_BEFORE"),
            nix_ldflags: get("NIX_LDFLAGS"),
            ptxas: get("PTXAS"),
            path: get("PATH"),
            source_date_epoch: get("SOURCE_DATE_EPOCH"),
            c_include_path: get("C_INCLUDE_PATH"),
            cplus_include_path: get("CPLUS_INCLUDE_PATH"),
            gpucc_system_includes: get("GPUCC_SYSTEM_INCLUDES"),
            gpucc_cxx_system_includes: get("GPUCC_CXX_SYSTEM_INCLUDES"),
            gpucc_cuda_root: get("GPUCC_CUDA_ROOT"),
            gpucc_lib_dirs: get("GPUCC_LIB_DIRS"),
        }
    }

    /// Encode this environment snapshot into synthetic internal CLI arguments for `CompileRequest.argv`.
    pub fn encode_to_synthetic_args(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(18);
        out.push(SYNTH_ENV_PRESENT.to_string());
        if self.nix_cc_wrapper_active {
            out.push("--__gpucc-env-nix-wrapped=1".to_string());
        }
        if self.args_preexpanded {
            out.push("--__gpucc-env-preexpanded=1".to_string());
        }
        for (key, val) in [
            ("persona", &self.driver_persona),
            ("nix-cflags-before", &self.nix_cflags_compile_before),
            ("nix-cflags", &self.nix_cflags_compile),
            ("nix-ldflags-before", &self.nix_ldflags_before),
            ("nix-ldflags", &self.nix_ldflags),
            ("ptxas", &self.ptxas),
            ("path", &self.path),
            ("source-date-epoch", &self.source_date_epoch),
            ("c-inc", &self.c_include_path),
            ("cplus-inc", &self.cplus_include_path),
            ("sys-inc", &self.gpucc_system_includes),
            ("cxx-sys-inc", &self.gpucc_cxx_system_includes),
            ("cuda-root", &self.gpucc_cuda_root),
            ("lib-dirs", &self.gpucc_lib_dirs),
        ] {
            if let Some(v) = val {
                out.push(format!("{SYNTH_ENV_PREFIX}{key}={v}"));
            }
        }
        out
    }

    /// Strip synthetic `--__gpucc-env-*` flags from `argv`, returning `(clean_argv, Some(env))` if
    /// encoded client env flags were present, or `(clean_argv, None)` otherwise.
    pub fn strip_from_synthetic_args(argv: &[String]) -> (Vec<String>, Option<Self>) {
        let mut clean = Vec::with_capacity(argv.len());
        let mut env = Self::default();
        let mut saw_env = false;
        let mut after_double_dash = false;

        for (idx, arg) in argv.iter().enumerate() {
            if idx == 0 || after_double_dash {
                clean.push(arg.clone());
                continue;
            }
            if arg == "--" {
                after_double_dash = true;
                clean.push(arg.clone());
                continue;
            }
            if arg == SYNTH_ENV_PRESENT {
                saw_env = true;
                continue;
            }
            if let Some(rest) = arg.strip_prefix(SYNTH_ENV_PREFIX) {
                saw_env = true;
                if rest == "nix-wrapped=1" {
                    env.nix_cc_wrapper_active = true;
                } else if rest == "preexpanded=1" {
                    env.args_preexpanded = true;
                } else if let Some((k, v)) = rest.split_once('=') {
                    let val = (!v.is_empty()).then(|| v.to_string());
                    match k {
                        "persona" => env.driver_persona = val,
                        "nix-cflags-before" => env.nix_cflags_compile_before = val,
                        "nix-cflags" => env.nix_cflags_compile = val,
                        "nix-ldflags-before" => env.nix_ldflags_before = val,
                        "nix-ldflags" => env.nix_ldflags = val,
                        "ptxas" => env.ptxas = val,
                        "path" => env.path = val,
                        "source-date-epoch" => env.source_date_epoch = val,
                        "c-inc" => env.c_include_path = val,
                        "cplus-inc" => env.cplus_include_path = val,
                        "sys-inc" => env.gpucc_system_includes = val,
                        "cxx-sys-inc" => env.gpucc_cxx_system_includes = val,
                        "cuda-root" => env.gpucc_cuda_root = val,
                        "lib-dirs" => env.gpucc_lib_dirs = val,
                        _ => {}
                    }
                }
                continue;
            }
            clean.push(arg.clone());
        }
        (clean, saw_env.then_some(env))
    }
}

/// Join `rel` onto `base` while preserving explicit leading `./` segments (unlike `Path::join`,
/// which drops a leading `Component::CurDir` and would strip `./` from `__FILE__` and `.d` paths).
pub fn join_cwd_preserving_curdir(base: &Path, rel: &Path) -> PathBuf {
    if !rel.is_relative() {
        return rel.to_path_buf();
    }
    let rel_s = rel.to_string_lossy();
    if rel_s.starts_with("./") || rel_s == "." {
        let base_s = base.to_string_lossy();
        let trimmed = base_s.trim_end_matches('/');
        if trimmed.is_empty() {
            return PathBuf::from(format!("/{rel_s}"));
        }
        return PathBuf::from(format!("{trimmed}/{rel_s}"));
    }
    base.join(rel)
}

pub fn parse_shell_words_str(raw: Option<&str>) -> Vec<String> {
    let Some(s) = raw else {
        return Vec::new();
    };
    tokenize_libiberty_buildargv(s, MAX_ARGS)
        .unwrap_or_else(|_| s.split_whitespace().map(String::from).collect())
}

/// Classification of a compilable/assemblable source input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SourceInputKind {
    C,
    Cxx,
    Cuda,
    PreprocessedC,
    PreprocessedCxx,
    PreprocessedCuda,
    AsmRaw,
    AsmWithCpp,
}

impl SourceInputKind {
    pub const fn needs_preproc(self) -> bool {
        matches!(self, Self::C | Self::Cxx | Self::Cuda | Self::AsmWithCpp)
    }

    pub const fn is_assembly(self) -> bool {
        matches!(self, Self::AsmRaw | Self::AsmWithCpp)
    }

    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::Cuda | Self::PreprocessedCuda)
    }
}

pub fn classify_input_path(
    path: &Path,
    explicit_lang: Option<&str>,
    persona: DriverPersona,
) -> Option<SourceInputKind> {
    if let Some(lang) = explicit_lang {
        return match lang {
            "c" | "c-header" => Some(SourceInputKind::C),
            "c++" | "c++-header" | "c++-system-header" | "c++-user-header" | "c++-module" => {
                Some(SourceInputKind::Cxx)
            }
            "cu" | "cuda" => Some(SourceInputKind::Cuda),
            "cpp-output" => Some(SourceInputKind::PreprocessedC),
            "c++-cpp-output" => Some(SourceInputKind::PreprocessedCxx),
            "cuda-cpp-output" => Some(SourceInputKind::PreprocessedCuda),
            "assembler" => Some(SourceInputKind::AsmRaw),
            "assembler-with-cpp" => Some(SourceInputKind::AsmWithCpp),
            _ => None,
        };
    }

    match path.extension()?.to_str()? {
        "c" if persona.is_cxx_driver() => Some(SourceInputKind::Cxx),
        "c" => Some(SourceInputKind::C),
        "cc" | "cp" | "cxx" | "cpp" | "CPP" | "c++" | "C" => Some(SourceInputKind::Cxx),
        "cu" => Some(SourceInputKind::Cuda),
        "i" if persona.is_cxx_driver() => Some(SourceInputKind::PreprocessedCxx),
        "i" => Some(SourceInputKind::PreprocessedC),
        "ii" => Some(SourceInputKind::PreprocessedCxx),
        "cui" => Some(SourceInputKind::PreprocessedCuda),
        "s" => Some(SourceInputKind::AsmRaw),
        "S" | "sx" => Some(SourceInputKind::AsmWithCpp),
        _ => None,
    }
}

/// Positional item on the driver command line, preserving exact left-to-right linker ordering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrderedDriverItem {
    Source {
        path: PathBuf,
        kind: SourceInputKind,
        explicit_lang: Option<String>,
    },
    ExternalObject {
        path: PathBuf,
        as_needed: Option<bool>,
        whole_archive: bool,
    },
    Library {
        spec: String,
        as_needed: Option<bool>,
        allow_shared: bool,
        whole_archive: bool,
    },
    LinkerScript {
        path: PathBuf,
        as_needed: Option<bool>,
    },
    StartGroup,
    EndGroup,
}

/// Identical Code Folding mode parsed from `--icf` / `-Wl,--icf=...`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub enum LinkIcfMode {
    None,
    #[default]
    Safe,
    All,
}

/// Dynamic symbol preemption binding mode parsed from `-Wl,-Bsymbolic*`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub enum LinkSymbolicMode {
    #[default]
    None,
    Functions,
    All,
}

/// Unresolved-symbol reporting policy parsed from `--unresolved-symbols=<mode>` and `-z defs`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub enum LinkUnresolvedPolicy {
    #[default]
    Default,
    IgnoreAll,
    ReportAll,
    IgnoreInObjectFiles,
    IgnoreInSharedLibs,
}

impl LinkUnresolvedPolicy {
    pub fn parse(mode: &str) -> Result<Self, CliError> {
        match mode {
            "ignore-all" => Ok(Self::IgnoreAll),
            "report-all" => Ok(Self::ReportAll),
            "ignore-in-object-files" => Ok(Self::IgnoreInObjectFiles),
            "ignore-in-shared-libs" => Ok(Self::IgnoreInSharedLibs),
            _ => Err(CliError::InvalidLinkerFlag {
                message: format!(
                    "unsupported --unresolved-symbols mode '{mode}' (expected ignore-all, \
                     report-all, ignore-in-object-files, or ignore-in-shared-libs)"
                ),
            }),
        }
    }
}

/// Hosted toolchain, preprocessor-search, query, PIC/PIE, and ELF64 linker options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostedOptions {
    pub gc_sections: bool,
    pub icf: LinkIcfMode,
    pub merge_strings: bool,
    pub entry_symbol: Option<String>,
    pub init_symbol: Option<String>,
    pub fini_symbol: Option<String>,
    pub ptxas_bin: Option<PathBuf>,
    pub use_vulkan_lex_prescan: bool,
    pub print_stats: bool,
    pub syntax_only: bool,
    pub nostdinc: bool,
    pub nostdincxx: bool,
    pub nobuiltininc: bool,
    pub nostdlibinc: bool,
    pub pre_includes: Vec<PathBuf>,
    pub pic_override: Option<bool>,
    pub char_unsigned_override: Option<bool>,
    pub pthread: bool,
    pub fopenmp: bool,
    pub function_sections: bool,
    pub data_sections: bool,
    pub visibility: Option<String>,
    pub b_dirs: Vec<PathBuf>,
    pub shared: bool,
    pub pie_override: Option<bool>,
    pub static_link: bool,
    pub nostdlib: bool,
    pub nostartfiles: bool,
    pub nodefaultlibs: bool,
    pub soname: Option<String>,
    pub rpaths: Vec<String>,
    pub dynamic_linker: Option<String>,
    pub sysroot: Option<PathBuf>,
    pub search_dirs: Vec<PathBuf>,
    pub bind_now: bool,
    pub fatbin_after_bss: bool,
    pub tls_optimize: bool,
    pub base_addr: Option<u64>,
    pub veneer_range_bytes: Option<u64>,
    pub version_script: Option<PathBuf>,
    pub dynamic_list: Option<PathBuf>,
    pub retain_symbols_file: Option<PathBuf>,
    pub symbol_ordering_file: Option<PathBuf>,
    pub undefined_symbols: Vec<String>,
    pub no_undefined: bool,
    pub allow_shlib_undefined: Option<bool>,
    pub unresolved_symbols: LinkUnresolvedPolicy,
    pub allow_multiple_definition: bool,
    pub map_file: Option<PathBuf>,
    pub eh_frame_hdr_override: Option<bool>,
    pub exclude_libs: Vec<String>,
    pub export_dynamic: bool,
    pub symbolic: LinkSymbolicMode,
    pub build_id: Option<String>,
    pub default_as_needed: bool,
    pub query_dumpmachine: bool,
    pub query_dumpversion: bool,
    pub query_print_search_dirs: bool,
    pub query_print_multiarch: bool,
    pub query_print_prog_name: Option<String>,
    pub query_print_file_name: Option<String>,
}

impl Default for HostedOptions {
    fn default() -> Self {
        Self {
            gc_sections: true,
            icf: LinkIcfMode::Safe,
            merge_strings: true,
            entry_symbol: None,
            init_symbol: None,
            fini_symbol: None,
            ptxas_bin: None,
            use_vulkan_lex_prescan: false,
            print_stats: false,
            syntax_only: false,
            nostdinc: false,
            nostdincxx: false,
            nobuiltininc: false,
            nostdlibinc: false,
            pre_includes: Vec::new(),
            pic_override: None,
            char_unsigned_override: None,
            pthread: false,
            fopenmp: false,
            function_sections: false,
            data_sections: false,
            visibility: None,
            b_dirs: Vec::new(),
            shared: false,
            pie_override: None,
            static_link: false,
            nostdlib: false,
            nostartfiles: false,
            nodefaultlibs: false,
            soname: None,
            rpaths: Vec::new(),
            dynamic_linker: None,
            sysroot: None,
            search_dirs: Vec::new(),
            bind_now: false,
            fatbin_after_bss: false,
            tls_optimize: true,
            base_addr: None,
            veneer_range_bytes: None,
            version_script: None,
            dynamic_list: None,
            retain_symbols_file: None,
            symbol_ordering_file: None,
            undefined_symbols: Vec::new(),
            no_undefined: false,
            allow_shlib_undefined: None,
            unresolved_symbols: LinkUnresolvedPolicy::Default,
            allow_multiple_definition: false,
            map_file: None,
            eh_frame_hdr_override: None,
            exclude_libs: Vec::new(),
            export_dynamic: false,
            symbolic: LinkSymbolicMode::None,
            build_id: None,
            default_as_needed: false,
            query_dumpmachine: false,
            query_dumpversion: false,
            query_print_search_dirs: false,
            query_print_multiarch: bool::default(),
            query_print_prog_name: None,
            query_print_file_name: None,
        }
    }
}

impl HostedOptions {
    /// `-z defs` / `--no-undefined`: report unresolved references in object files, overriding the
    /// object-file half of any earlier `--unresolved-symbols=ignore-*` (matching GNU `ld`).
    pub fn set_no_undefined(&mut self) {
        self.no_undefined = true;
        self.unresolved_symbols = match self.unresolved_symbols {
            LinkUnresolvedPolicy::IgnoreAll => LinkUnresolvedPolicy::IgnoreInSharedLibs,
            LinkUnresolvedPolicy::IgnoreInObjectFiles => LinkUnresolvedPolicy::ReportAll,
            other => other,
        };
    }

    /// `-z undefs` / `-z nodefs`: allow unresolved object references in `-shared` links again.
    pub fn set_allow_undefined_in_objects(&mut self) {
        self.no_undefined = false;
        self.unresolved_symbols = match self.unresolved_symbols {
            LinkUnresolvedPolicy::ReportAll => LinkUnresolvedPolicy::IgnoreInObjectFiles,
            LinkUnresolvedPolicy::IgnoreInSharedLibs => LinkUnresolvedPolicy::IgnoreAll,
            other => other,
        };
    }

    /// `--[no-]allow-shlib-undefined`: adjust the shared-library half of unresolved reporting.
    pub fn set_allow_shlib_undefined(&mut self, allow: bool) {
        self.allow_shlib_undefined = Some(allow);
        self.unresolved_symbols = match (self.unresolved_symbols, allow) {
            (LinkUnresolvedPolicy::ReportAll, true) => LinkUnresolvedPolicy::IgnoreInSharedLibs,
            (LinkUnresolvedPolicy::IgnoreInObjectFiles, true) => LinkUnresolvedPolicy::IgnoreAll,
            (LinkUnresolvedPolicy::IgnoreAll, false) => LinkUnresolvedPolicy::IgnoreInObjectFiles,
            (LinkUnresolvedPolicy::IgnoreInSharedLibs, false) => LinkUnresolvedPolicy::ReportAll,
            (other, _) => other,
        };
    }

    pub fn apply_z_keyword(&mut self, keyword: &str) {
        match keyword {
            "now" => self.bind_now = true,
            "lazy" => self.bind_now = false,
            "defs" => self.set_no_undefined(),
            "undefs" | "nodefs" => self.set_allow_undefined_in_objects(),
            "muldefs" => self.allow_multiple_definition = true,
            _ => {}
        }
    }
}

/// Outcome of unified full-`argv` driver parsing ([`crate::cli::parse_driver_command_with_env_and_cwd`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DriverParseOutcome {
    Command(Box<ParsedCommand>),
    ExpandResponseParams(Vec<String>),
    PrintHelp,
    VulkanProbe,
    RunDaemon(DaemonCliOptions),
    StopDaemon { socket_path: Option<PathBuf> },
}

/// Mutable positional linker stream state tracking `--as-needed`, `-Bstatic`/`-Bdynamic`,
/// `--whole-archive`, `--start-group`/`--end-group`, and `--push-state`/`--pop-state` across
/// positional libraries & objects.
#[derive(Debug, Clone)]
pub struct LinkerStreamState {
    pub cur_as_needed: Option<bool>,
    pub allow_shared: bool,
    pub whole_archive: bool,
    pub group_depth: usize,
    stack: Vec<(Option<bool>, bool, bool)>,
}

impl Default for LinkerStreamState {
    fn default() -> Self {
        Self::new()
    }
}

impl LinkerStreamState {
    pub fn new() -> Self {
        Self {
            cur_as_needed: Some(false),
            allow_shared: true,
            whole_archive: false,
            group_depth: 0,
            stack: Vec::new(),
        }
    }

    pub fn push_state(&mut self) {
        self.stack
            .push((self.cur_as_needed, self.allow_shared, self.whole_archive));
    }

    pub fn pop_state(&mut self) {
        if let Some((an, sh, wa)) = self.stack.pop() {
            self.cur_as_needed = an;
            self.allow_shared = sh;
            self.whole_archive = wa;
        }
    }

    pub fn start_group(
        &mut self,
        items: &mut Vec<OrderedDriverItem>,
        record_positional: bool,
    ) {
        self.group_depth += 1;
        if record_positional {
            items.push(OrderedDriverItem::StartGroup);
        }
    }

    pub fn end_group(
        &mut self,
        flag: &str,
        items: &mut Vec<OrderedDriverItem>,
        record_positional: bool,
    ) -> Result<(), CliError> {
        if self.group_depth == 0 {
            return Err(CliError::InvalidLinkerFlag {
                message: format!("unmatched '{flag}' without preceding --start-group / -("),
            });
        }
        self.group_depth -= 1;
        if record_positional {
            items.push(OrderedDriverItem::EndGroup);
        }
        Ok(())
    }

    pub fn ensure_groups_closed(&self) -> Result<(), CliError> {
        if self.group_depth != 0 {
            return Err(CliError::InvalidLinkerFlag {
                message: "unclosed --start-group / -( without matching --end-group / -)"
                    .to_string(),
            });
        }
        Ok(())
    }

    pub fn push_library(&self, hosted: &HostedOptions, items: &mut Vec<OrderedDriverItem>, spec: String) {
        items.push(OrderedDriverItem::Library {
            spec,
            as_needed: self.cur_as_needed,
            allow_shared: self.allow_shared && !hosted.static_link,
            whole_archive: self.whole_archive,
        });
    }
}

fn require_nonempty_flag_val(flag: &str, val: String) -> Result<String, CliError> {
    if val.is_empty() {
        return Err(CliError::MissingFlagValue {
            flag: flag.to_string(),
        });
    }
    Ok(val)
}

pub fn push_exclude_libs_spec(out: &mut Vec<String>, spec: &str) {
    for tok in spec.split([',', ':']) {
        let trimmed = tok.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
}

pub fn parse_u64_flag(flag: &str, s: &str) -> Result<u64, CliError> {
    let parsed = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
    } else {
        s.parse::<u64>()
    };
    parsed.map_err(|_| CliError::InvalidNumericFlag {
        flag: flag.to_string(),
        value: s.to_string(),
    })
}

/// Shared linker-option matcher invoked by BOTH top-level CLI parsing (`ld_only = false`) and
/// `-Wl,*` / `-Xlinker` / `$NIX_LDFLAGS` linker streams (`ld_only = true`).
pub fn try_ingest_linker_arg(
    tokens: &[String],
    i: &mut usize,
    hosted: &mut HostedOptions,
    ordered_items: &mut Vec<OrderedDriverItem>,
    lstate: &mut LinkerStreamState,
    record_positional: bool,
    ld_only: bool,
) -> Result<bool, CliError> {
    let tok = tokens[*i].as_str();
    match tok {
        "-shared" | "--shared" => {
            hosted.shared = true;
            hosted.static_link = false;
            lstate.allow_shared = true;
        }
        "--as-needed" => lstate.cur_as_needed = Some(true),
        "--no-as-needed" => lstate.cur_as_needed = Some(false),
        "--push-state" => lstate.push_state(),
        "--pop-state" => lstate.pop_state(),
        "--whole-archive" => lstate.whole_archive = true,
        "--no-whole-archive" => lstate.whole_archive = false,
        "--start-group" | "-(" => lstate.start_group(ordered_items, record_positional),
        "--end-group" | "-)" => lstate.end_group(tok, ordered_items, record_positional)?,
        "--eh-frame-hdr" => hosted.eh_frame_hdr_override = Some(true),
        "--no-eh-frame-hdr" => hosted.eh_frame_hdr_override = Some(false),
        "--build-id" => hosted.build_id = Some("sha1".to_string()),
        "--gc-sections" => hosted.gc_sections = true,
        "--no-gc-sections" => hosted.gc_sections = false,
        "--icf" | "--icf=all" => hosted.icf = LinkIcfMode::All,
        "--icf=safe" => hosted.icf = LinkIcfMode::Safe,
        "--no-icf" | "--icf=none" => hosted.icf = LinkIcfMode::None,
        "--no-merge-strings" => hosted.merge_strings = false,
        "--fatbin-after-bss" => hosted.fatbin_after_bss = true,
        "--tls-optimize" => hosted.tls_optimize = true,
        "--no-tls-optimize" => hosted.tls_optimize = false,
        "--stats" => hosted.print_stats = true,
        "--no-undefined" => hosted.set_no_undefined(),
        "--allow-shlib-undefined" => hosted.set_allow_shlib_undefined(true),
        "--no-allow-shlib-undefined" => hosted.set_allow_shlib_undefined(false),
        "--allow-multiple-definition" => hosted.allow_multiple_definition = true,
        "-e" => hosted.entry_symbol = Some(valued_flag_value(tokens, i, None)?),
        "-u" => {
            let sym = require_nonempty_flag_val("-u", valued_flag_value(tokens, i, None)?)?;
            hosted.undefined_symbols.push(sym);
        }
        "-T" => {
            let sc = require_nonempty_flag_val("-T", valued_flag_value(tokens, i, None)?)?;
            if record_positional {
                ordered_items.push(OrderedDriverItem::LinkerScript {
                    path: PathBuf::from(sc),
                    as_needed: lstate.cur_as_needed,
                });
            }
        }
        "-z" => {
            let kw = valued_flag_value(tokens, i, None)?;
            hosted.apply_z_keyword(&kw);
        }
        _ if let Some(inl) = match_valued_flag(tok, &["-rpath", "--rpath"]) => {
            hosted.rpaths.push(valued_flag_value(tokens, i, inl)?);
        }
        _ if let Some(inl) = match_valued_flag(tok, &["-rpath-link", "--rpath-link"]) => {
            hosted
                .search_dirs
                .push(PathBuf::from(valued_flag_value(tokens, i, inl)?));
        }
        _ if let Some(inl) = match_valued_flag(tok, &["-soname", "--soname"]) => {
            hosted.soname = Some(valued_flag_value(tokens, i, inl)?);
        }
        _ if let Some(inl) = match_valued_flag(tok, &["--dynamic-linker", "-dynamic-linker"]) => {
            hosted.dynamic_linker = Some(valued_flag_value(tokens, i, inl)?);
        }
        _ if let Some(inl) = match_valued_flag(tok, &["--sysroot"]) => {
            hosted.sysroot = Some(PathBuf::from(valued_flag_value(tokens, i, inl)?));
        }
        _ if let Some(inl) = match_valued_flag(tok, &["--entry"]) => {
            hosted.entry_symbol = Some(valued_flag_value(tokens, i, inl)?);
        }
        _ if let Some(inl) = match_valued_flag(tok, &["-init", "--init"]) => {
            let flag_name = tok.split('=').next().unwrap_or("-init").to_string();
            let sym = require_nonempty_flag_val(&flag_name, valued_flag_value(tokens, i, inl)?)?;
            hosted.init_symbol = Some(sym);
        }
        _ if let Some(inl) = match_valued_flag(tok, &["-fini", "--fini"]) => {
            let flag_name = tok.split('=').next().unwrap_or("-fini").to_string();
            let sym = require_nonempty_flag_val(&flag_name, valued_flag_value(tokens, i, inl)?)?;
            hosted.fini_symbol = Some(sym);
        }
        _ if let Some(inl) = match_valued_flag(
            tok,
            if ld_only {
                &["--undefined", "-undefined"][..]
            } else {
                &["--undefined"][..]
            },
        ) =>
        {
            let flag_name = tok.split('=').next().unwrap_or("--undefined").to_string();
            let sym = require_nonempty_flag_val(&flag_name, valued_flag_value(tokens, i, inl)?)?;
            hosted.undefined_symbols.push(sym);
        }
        _ if let Some(inl) = match_valued_flag(
            tok,
            if ld_only {
                &["--script", "-T"][..]
            } else {
                &["--script"][..]
            },
        ) =>
        {
            let flag_name = tok.split('=').next().unwrap_or("--script").to_string();
            let sc = require_nonempty_flag_val(&flag_name, valued_flag_value(tokens, i, inl)?)?;
            if record_positional {
                ordered_items.push(OrderedDriverItem::LinkerScript {
                    path: PathBuf::from(sc),
                    as_needed: lstate.cur_as_needed,
                });
            }
        }
        _ if let Some(inl) = match_valued_flag(
            tok,
            if ld_only {
                &["-Map", "--Map"][..]
            } else {
                &["--Map"][..]
            },
        ) =>
        {
            let flag_name = tok.split('=').next().unwrap_or("-Map").to_string();
            let mp = require_nonempty_flag_val(&flag_name, valued_flag_value(tokens, i, inl)?)?;
            hosted.map_file = Some(PathBuf::from(mp));
        }
        _ if let Some(inl) = match_valued_flag(
            tok,
            if ld_only {
                &["--unresolved-symbols", "-unresolved-symbols"][..]
            } else {
                &["--unresolved-symbols"][..]
            },
        ) =>
        {
            let mode = valued_flag_value(tokens, i, inl)?;
            hosted.unresolved_symbols = LinkUnresolvedPolicy::parse(&mode)?;
        }
        _ if let Some(inl) = match_valued_flag(tok, &["--base-addr"]) => {
            let v = valued_flag_value(tokens, i, inl)?;
            hosted.base_addr = Some(parse_u64_flag("--base-addr", &v)?);
        }
        _ if let Some(inl) = match_valued_flag(tok, &["--veneer-range"]) => {
            let v = valued_flag_value(tokens, i, inl)?;
            hosted.veneer_range_bytes = Some(parse_u64_flag("--veneer-range", &v)?);
        }
        _ if let Some(inl) = match_valued_flag(
            tok,
            if ld_only {
                &["--version-script", "-version-script"][..]
            } else {
                &["--version-script"][..]
            },
        ) =>
        {
            let flag_name = tok.split('=').next().unwrap_or("--version-script").to_string();
            let p = require_nonempty_flag_val(&flag_name, valued_flag_value(tokens, i, inl)?)?;
            hosted.version_script = Some(PathBuf::from(p));
        }
        _ if let Some(inl) = match_valued_flag(
            tok,
            if ld_only {
                &["--dynamic-list", "-dynamic-list"][..]
            } else {
                &["--dynamic-list"][..]
            },
        ) =>
        {
            let flag_name = tok.split('=').next().unwrap_or("--dynamic-list").to_string();
            let p = require_nonempty_flag_val(&flag_name, valued_flag_value(tokens, i, inl)?)?;
            hosted.dynamic_list = Some(PathBuf::from(p));
        }
        _ if let Some(inl) = match_valued_flag(
            tok,
            if ld_only {
                &["--retain-symbols-file", "-retain-symbols-file"][..]
            } else {
                &["--retain-symbols-file"][..]
            },
        ) =>
        {
            let flag_name = tok
                .split('=')
                .next()
                .unwrap_or("--retain-symbols-file")
                .to_string();
            let p = require_nonempty_flag_val(&flag_name, valued_flag_value(tokens, i, inl)?)?;
            hosted.retain_symbols_file = Some(PathBuf::from(p));
        }
        _ if let Some(inl) = match_valued_flag(
            tok,
            if ld_only {
                &["--symbol-ordering-file", "-symbol-ordering-file"][..]
            } else {
                &["--symbol-ordering-file"][..]
            },
        ) =>
        {
            let flag_name = tok
                .split('=')
                .next()
                .unwrap_or("--symbol-ordering-file")
                .to_string();
            let p = require_nonempty_flag_val(&flag_name, valued_flag_value(tokens, i, inl)?)?;
            hosted.symbol_ordering_file = Some(PathBuf::from(p));
        }
        _ if let Some(inl) = match_valued_flag(
            tok,
            if ld_only {
                &["--exclude-libs", "-exclude-libs"][..]
            } else {
                &["--exclude-libs"][..]
            },
        ) =>
        {
            push_exclude_libs_spec(&mut hosted.exclude_libs, &valued_flag_value(tokens, i, inl)?);
        }
        _ if let Some(v) = tok.strip_prefix("--build-id=") => {
            hosted.build_id = Some(v.to_string());
        }
        _ if tok.starts_with("-u")
            && tok.len() > 2
            && tok != "-undef"
            && !tok.starts_with("-undefined")
            && !tok.starts_with("-unresolved-symbols") =>
        {
            hosted.undefined_symbols.push(tok[2..].to_string());
        }
        _ if tok.starts_with("-T")
            && tok.len() > 2
            && !tok.starts_with("-Ttext")
            && !tok.starts_with("-Tdata")
            && !tok.starts_with("-Tbss") =>
        {
            let sc = tok[2..].strip_prefix('=').unwrap_or(&tok[2..]);
            if sc.is_empty() {
                return Err(CliError::MissingFlagValue {
                    flag: "-T".to_string(),
                });
            }
            if record_positional {
                ordered_items.push(OrderedDriverItem::LinkerScript {
                    path: PathBuf::from(sc),
                    as_needed: lstate.cur_as_needed,
                });
            }
        }
        _ if ld_only => match tok {
            "-Bshareable" => {
                hosted.shared = true;
                hosted.static_link = false;
                lstate.allow_shared = true;
            }
            "-pie" | "--pie" => {
                hosted.pie_override = Some(true);
                hosted.static_link = false;
                lstate.allow_shared = true;
            }
            "-no-pie" | "--no-pie" => hosted.pie_override = Some(false),
            // In GNU `ld` streams (`-Wl,-static ... -Wl,-Bdynamic`), `-static` is an exact
            // positional synonym for `-Bstatic` (affecting subsequent `-l` searches until
            // `-Bdynamic`), without permanently forcing `hosted.static_link`!
            "-static" | "--static" | "-Bstatic" | "-dn" | "-non_shared" => {
                lstate.allow_shared = false;
            }
            "-Bdynamic" | "-dy" | "-call_shared" => lstate.allow_shared = true,
            "-as-needed" => lstate.cur_as_needed = Some(true),
            "-no-as-needed" => lstate.cur_as_needed = Some(false),
            "-push-state" => lstate.push_state(),
            "-pop-state" => lstate.pop_state(),
            "-whole-archive" => lstate.whole_archive = true,
            "-no-whole-archive" => lstate.whole_archive = false,
            "-start-group" => lstate.start_group(ordered_items, record_positional),
            "-end-group" => lstate.end_group(tok, ordered_items, record_positional)?,
            "-no-undefined" => hosted.set_no_undefined(),
            "-allow-shlib-undefined" => hosted.set_allow_shlib_undefined(true),
            "-no-allow-shlib-undefined" => hosted.set_allow_shlib_undefined(false),
            "-allow-multiple-definition" => hosted.allow_multiple_definition = true,
            "-eh-frame-hdr" => hosted.eh_frame_hdr_override = Some(true),
            "-build-id" => hosted.build_id = Some("sha1".to_string()),
            "-E" | "--export-dynamic" | "-export-dynamic" | "-rdynamic" => {
                hosted.export_dynamic = true;
            }
            "--no-export-dynamic" | "-no-export-dynamic" => hosted.export_dynamic = false,
            "-Bsymbolic" | "--Bsymbolic" => hosted.symbolic = LinkSymbolicMode::All,
            "-Bsymbolic-functions" | "--Bsymbolic-functions" => {
                hosted.symbolic = LinkSymbolicMode::Functions;
            }
            "-Bno-symbolic" | "--no-Bsymbolic" => hosted.symbolic = LinkSymbolicMode::None,
            "-L" => hosted
                .search_dirs
                .push(PathBuf::from(valued_flag_value(tokens, i, None)?)),
            "-l" => {
                let spec = valued_flag_value(tokens, i, None)?;
                if record_positional {
                    lstate.push_library(hosted, ordered_items, spec);
                }
            }
            _ if let Some(inl) = match_valued_flag(tok, &["-h"]) => {
                hosted.soname = Some(valued_flag_value(tokens, i, inl)?);
            }
            _ if let Some(v) = tok.strip_prefix("-build-id=") => {
                hosted.build_id = Some(v.to_string());
            }
            _ if let Some(inl) = match_valued_flag(
                tok,
                &[
                    "-m",
                    "-O",
                    "--thread-count",
                    "-plugin",
                    "--plugin",
                    "-plugin-opt",
                    "--plugin-opt",
                    "--hash-style",
                    "-hash-style",
                    "--compress-debug-sections",
                    "--orphan-handling",
                    "-y",
                    "--trace-symbol",
                    "--defsym",
                    "-defsym",
                ],
            ) =>
            {
                let _ = valued_flag_value(tokens, i, inl)?;
            }
            _ if tok.starts_with("-e") && tok.len() > 2 => {
                hosted.entry_symbol = Some(tok[2..].to_string());
            }
            _ if tok.starts_with("-h") && tok.len() > 2 && !tok.starts_with("-hash-style") => {
                hosted.soname = Some(tok[2..].to_string());
            }
            _ if let Some(kw) = tok.strip_prefix("-z") => {
                hosted.apply_z_keyword(kw);
            }
            _ if let Some(dir) = tok.strip_prefix("-L") => {
                hosted.search_dirs.push(PathBuf::from(dir));
            }
            _ if let Some(spec) = tok.strip_prefix("-l") => {
                if record_positional {
                    lstate.push_library(hosted, ordered_items, spec.to_string());
                }
            }
            _ if !tok.starts_with('-') => {
                if record_positional {
                    ordered_items.push(OrderedDriverItem::ExternalObject {
                        path: PathBuf::from(tok),
                        as_needed: lstate.cur_as_needed,
                        whole_archive: lstate.whole_archive,
                    });
                }
            }
            _ => {}
        },
        _ => return Ok(false),
    }
    Ok(true)
}

/// Ingest linker tokens (from `-Wl,...`, `-Xlinker ...`, or `$NIX_LDFLAGS*`) into `hosted` and
/// positional `ordered_items`.
pub fn ingest_linker_tokens(
    tokens: &[String],
    hosted: &mut HostedOptions,
    ordered_items: &mut Vec<OrderedDriverItem>,
    lstate: &mut LinkerStreamState,
    record_positional: bool,
) -> Result<(), CliError> {
    let mut flat: Vec<String> = Vec::with_capacity(tokens.len());
    let mut idx = 0usize;
    while idx < tokens.len() {
        let t = tokens[idx].as_str();
        if let Some(wl_rest) = t.strip_prefix("-Wl,") {
            flat.extend(wl_rest.split(',').filter(|p| !p.is_empty()).map(String::from));
        } else if let Some(inl) = match_valued_flag(t, &["-Xlinker", "--linker-options"]) {
            let val = valued_flag_value(tokens, &mut idx, inl)?;
            if !val.is_empty() {
                flat.push(val);
            }
        } else if !t.is_empty() {
            flat.push(tokens[idx].clone());
        }
        idx += 1;
    }

    let mut i = 0usize;
    while i < flat.len() {
        if !flat[i].is_empty() {
            try_ingest_linker_arg(
                &flat,
                &mut i,
                hosted,
                ordered_items,
                lstate,
                record_positional,
                true,
            )?;
        }
        i += 1;
    }
    Ok(())
}

/// Parse dedicated `gpucc-ng --daemon` / `gpucc-ng --daemon-stop` subcommand invocations.
pub fn parse_daemon_subcommand(args: &[String]) -> Result<DriverParseOutcome, CliError> {
    let mut is_start = false;
    let mut is_stop = false;
    let mut opts = DaemonCliOptions::default();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--daemon" => is_start = true,
            "--daemon-stop" => is_stop = true,
            _ if let Some(inl) = match_valued_flag(a, &["--daemon-sock", "--socket"]) => {
                opts.socket_path = Some(PathBuf::from(valued_flag_value(args, &mut i, inl)?));
            }
            _ if let Some(inl) = match_valued_flag(a, &["--daemon-window-ms", "--window-ms"]) => {
                let v = valued_flag_value(args, &mut i, inl)?;
                opts.window_ms =
                    Some(v.parse::<u64>().map_err(|_| CliError::InvalidNumericFlag {
                        flag: "--daemon-window-ms".to_string(),
                        value: v,
                    })?);
            }
            _ if let Some(inl) = match_valued_flag(a, &["--daemon-max-batch", "--max-batch"]) => {
                let v = valued_flag_value(args, &mut i, inl)?;
                opts.max_batch =
                    Some(v.parse::<usize>().map_err(|_| CliError::InvalidNumericFlag {
                        flag: "--daemon-max-batch".to_string(),
                        value: v,
                    })?);
            }
            other => {
                return Err(CliError::InvalidDaemonSubcommand {
                    message: format!(
                        "unrecognized option `{other}` in `--daemon` / `--daemon-stop` invocation"
                    ),
                });
            }
        }
        i += 1;
    }
    if is_start && is_stop {
        return Err(CliError::InvalidDaemonSubcommand {
            message: "cannot specify both `--daemon` and `--daemon-stop`".to_string(),
        });
    }
    if is_stop {
        Ok(DriverParseOutcome::StopDaemon {
            socket_path: opts.socket_path,
        })
    } else {
        Ok(DriverParseOutcome::RunDaemon(opts))
    }
}

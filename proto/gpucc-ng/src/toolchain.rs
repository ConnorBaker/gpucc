//! Multi-call `gcc`/`g++`/`cc`/`c++`/`clang`/`clang++`/`nvcc`/`gpucc-ng` persona detection,
//! build-system query handlers (`--version`, `-v`, `-dumpmachine`, `-dumpversion`, `-print-*`),
//! hermetic Nix / host CRT & system-header discovery, and ordered `-Wl,` / `$NIX_LDFLAGS` parser.

use std::collections::HashSet;
use std::fs;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_driver::cli::tokenize_libiberty_buildargv;
use gpucc_driver::{
    DriverPersona, IncludeDir, IncludeTier, LanguageFamily, LanguageStandard,
    NVCC_PERSONA_DEFAULT_SM, NVCC_PERSONA_VERSION, NvccToolkitLayout, NvccVerboseJob,
    ParsedCommand, TargetArch as CliTargetArch, expand_response_args, format_nvcc_verbose_preamble,
    format_nvcc_verbose_trace, format_nvcc_version_banner, parse_cli_as,
};
use gpucc_ld::{
    BuildIdStyle, IcfMode, LinkerConfig, OutputKind, SymbolicMode, push_exclude_libs,
    resolve_library_in_dirs,
};
use gpucc_preproc::{
    CliMacroOp, LangMode, PreprocConfig, PreprocTarget, default_builtin_system_dirs,
};

pub const COMPAT_GCC_VERSION: &str = "13.3.0";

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
        let mut push_opt = |key: &str, val: &Option<String>| {
            if let Some(v) = val {
                out.push(format!("{SYNTH_ENV_PREFIX}{key}={v}"));
            }
        };
        push_opt("persona", &self.driver_persona);
        push_opt("nix-cflags-before", &self.nix_cflags_compile_before);
        push_opt("nix-cflags", &self.nix_cflags_compile);
        push_opt("nix-ldflags-before", &self.nix_ldflags_before);
        push_opt("nix-ldflags", &self.nix_ldflags);
        push_opt("ptxas", &self.ptxas);
        push_opt("path", &self.path);
        push_opt("source-date-epoch", &self.source_date_epoch);
        push_opt("c-inc", &self.c_include_path);
        push_opt("cplus-inc", &self.cplus_include_path);
        push_opt("sys-inc", &self.gpucc_system_includes);
        push_opt("cxx-sys-inc", &self.gpucc_cxx_system_includes);
        push_opt("cuda-root", &self.gpucc_cuda_root);
        push_opt("lib-dirs", &self.gpucc_lib_dirs);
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
            if idx == 0 {
                clean.push(arg.clone());
                continue;
            }
            if after_double_dash {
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

/// Maps daemon-resolved filesystem paths (`<cwd>/<rel>`) back to exact CLI-relative spellings
/// for `.d` Makefile dependency generation without mutating process-global `cwd`.
#[derive(Debug, Clone, Default)]
pub struct CwdPathMapper {
    base_dir: Option<PathBuf>,
    explicit_abs_dirs: Vec<PathBuf>,
    rel_dir_mappings: Vec<(PathBuf, PathBuf)>,
    dot_dir_mappings: Vec<(PathBuf, PathBuf)>,
    rel_pre_includes: Vec<(PathBuf, PathBuf)>,
}

impl CwdPathMapper {
    pub fn explicit_abs_dirs(&self) -> &[PathBuf] {
        &self.explicit_abs_dirs
    }

    pub fn rel_pre_includes(&self) -> &[(PathBuf, PathBuf)] {
        &self.rel_pre_includes
    }

    pub fn map_included_path(&self, inc_path: &Path) -> String {
        for (abs_p, rel_p) in &self.rel_pre_includes {
            if inc_path == abs_p {
                return rel_p.to_string_lossy().into_owned();
            }
        }
        let inc_str = inc_path.to_string_lossy();
        for (abs_d, rel_d) in &self.rel_dir_mappings {
            let abs_s = abs_d.to_string_lossy();
            let pfx = format!("{}/", abs_s.trim_end_matches('/'));
            if let Some(tail) = inc_str.strip_prefix(&pfx) {
                let rel_s = rel_d.to_string_lossy();
                return format!("{}/{tail}", rel_s.trim_end_matches('/'));
            }
            if let Ok(tail) = inc_path.strip_prefix(abs_d) {
                return rel_d.join(tail).to_string_lossy().into_owned();
            }
        }
        if self
            .explicit_abs_dirs
            .iter()
            .any(|abs_d| inc_path.starts_with(abs_d))
        {
            return inc_str.into_owned();
        }
        if let Some(base) = &self.base_dir {
            let base_s = base.to_string_lossy();
            let base_trimmed = base_s.trim_end_matches('/');
            if !base_trimmed.is_empty() {
                let pfx = format!("{base_trimmed}/");
                if let Some(tail) = inc_str.strip_prefix(&pfx) {
                    return tail.to_string();
                }
            }
            if let Ok(tail) = inc_path.strip_prefix(base) {
                return tail.to_string_lossy().into_owned();
            }
        }
        for (abs_d, rel_d) in &self.dot_dir_mappings {
            if let Ok(tail) = inc_path.strip_prefix(abs_d) {
                return rel_d.join(tail).to_string_lossy().into_owned();
            }
        }
        inc_path.to_string_lossy().into_owned()
    }

    pub fn map_dep_includes(&self, deps: &[gpucc_driver::DepInclude]) -> Vec<gpucc_driver::DepInclude> {
        if self.base_dir.is_none()
            && self.rel_dir_mappings.is_empty()
            && self.dot_dir_mappings.is_empty()
            && self.rel_pre_includes.is_empty()
        {
            return deps.to_vec();
        }
        deps.iter()
            .map(|d| gpucc_driver::DepInclude {
                path: self.map_included_path(Path::new(&d.path)),
                is_system: d.is_system,
            })
            .collect()
    }
}

/// Early query outcome handled directly by the driver without compiling/linking.
#[derive(Debug, Clone)]
pub enum DriverEarlyOutcome {
    /// `argv[0] == "expand-response-params"`: write NUL-delimited expanded arguments to `stdout`.
    ExpandResponseParams(Vec<String>),
    /// Print text to `stdout` and exit 0.
    PrintStdout(String),
    /// Print text to `stderr` and exit 0 (e.g. `gcc -v` or `nvcc -v` with no inputs).
    PrintStderr(String),
    /// Run `--vk-probe` and exit.
    VulkanProbe,
    /// Run resident micro-batch coalescing daemon (`gpucc-ng --daemon`).
    RunDaemon(DaemonCliOptions),
    /// Gracefully stop a running resident daemon (`gpucc-ng --daemon-stop`).
    StopDaemon { socket_path: Option<PathBuf> },
}

/// Classification of a compilable/assemblable source input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceInputKind {
    /// `.c` (or `-x c`): run `gpucc-preproc` -> `gpucc-ir` C frontend (or C++ under `g++`).
    C,
    /// `.cc`, `.cpp`, `.cxx`, `.C`, `.c++` (or `-x c++`): run `gpucc-preproc` -> `gpucc-ir` C++ frontend.
    Cxx,
    /// `.cu` (or `-x cu` / `-x cuda`): run `gpucc-preproc` -> `gpucc-ir` CUDA pipeline.
    Cuda,
    /// `.i` (or `-x cpp-output`): already-preprocessed C source (skip `gpucc-preproc`).
    PreprocessedC,
    /// `.ii` (or `-x c++-cpp-output`): already-preprocessed C++ source (skip `gpucc-preproc`).
    PreprocessedCxx,
    /// `.cui` (or `-x cuda-cpp-output`): already-preprocessed CUDA source (skip `gpucc-preproc`).
    PreprocessedCuda,
    /// `.s` (or `-x assembler`): raw GNU assembly (skip `gpucc-preproc`, assemble via `gpucc-as`).
    AsmRaw,
    /// `.S`, `.sx` (or `-x assembler-with-cpp`): preprocess via `gpucc-preproc` (`__ASSEMBLER__=1`),
    /// then assemble via `gpucc-as`.
    AsmWithCpp,
}

impl SourceInputKind {
    pub const fn needs_preproc(self) -> bool {
        matches!(
            self,
            Self::C | Self::Cxx | Self::Cuda | Self::AsmWithCpp
        )
    }

    pub const fn is_assembly(self) -> bool {
        matches!(self, Self::AsmRaw | Self::AsmWithCpp)
    }

    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::Cuda | Self::PreprocessedCuda)
    }
}

/// Positional item on the driver command line, preserving exact left-to-right linker ordering.
#[derive(Debug, Clone)]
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
}

/// Extended driver options extracted alongside [`ParsedCommand`].
#[derive(Debug, Clone)]
pub struct NgDriverInvocation {
    pub prog_name: String,
    pub parsed: ParsedCommand,
    pub gc_sections: bool,
    pub icf: IcfMode,
    pub merge_strings: bool,
    pub entry_symbol: String,
    pub explicit_entry: bool,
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
    pub eh_frame_hdr_override: Option<bool>,
    pub exclude_libs: Vec<String>,
    pub export_dynamic: bool,
    pub symbolic: SymbolicMode,
    pub build_id: BuildIdStyle,
    pub default_as_needed: bool,
    pub ordered_items: Vec<OrderedDriverItem>,
    pub verbose_banner: Option<String>,
    pub expanded_cli_args: Vec<String>,
}

pub fn target_gnu_triple(arch: CliTargetArch) -> &'static str {
    match arch {
        CliTargetArch::AArch64 => "aarch64-unknown-linux-gnu",
        CliTargetArch::X86_64 => "x86_64-unknown-linux-gnu",
        CliTargetArch::Nvptx64 => "nvptx64-nvidia-cuda",
        CliTargetArch::Spirv64 => "spirv64-unknown-unknown",
    }
}

pub fn target_multiarch(arch: CliTargetArch) -> &'static str {
    match arch {
        CliTargetArch::AArch64 => "aarch64-linux-gnu",
        CliTargetArch::X86_64 => "x86_64-linux-gnu",
        CliTargetArch::Nvptx64 => "nvptx64-nvidia-cuda",
        CliTargetArch::Spirv64 => "spirv64",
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
            "c++"
            | "c++-header"
            | "c++-system-header"
            | "c++-user-header"
            | "c++-module" => Some(SourceInputKind::Cxx),
            "cu" | "cuda" => Some(SourceInputKind::Cuda),
            "cpp-output" => Some(SourceInputKind::PreprocessedC),
            "c++-cpp-output" => Some(SourceInputKind::PreprocessedCxx),
            "cuda-cpp-output" => Some(SourceInputKind::PreprocessedCuda),
            "assembler" => Some(SourceInputKind::AsmRaw),
            "assembler-with-cpp" => Some(SourceInputKind::AsmWithCpp),
            _ => None,
        };
    }

    let ext = path.extension()?.to_str()?;
    match ext {
        "c" => {
            if persona.is_cxx_driver() {
                Some(SourceInputKind::Cxx)
            } else {
                Some(SourceInputKind::C)
            }
        }
        "cc" | "cp" | "cxx" | "cpp" | "CPP" | "c++" | "C" => Some(SourceInputKind::Cxx),
        "cu" => Some(SourceInputKind::Cuda),
        "i" => {
            if persona.is_cxx_driver() {
                Some(SourceInputKind::PreprocessedCxx)
            } else {
                Some(SourceInputKind::PreprocessedC)
            }
        }
        "ii" => Some(SourceInputKind::PreprocessedCxx),
        "cui" => Some(SourceInputKind::PreprocessedCuda),
        "s" => Some(SourceInputKind::AsmRaw),
        "S" | "sx" => Some(SourceInputKind::AsmWithCpp),
        _ => None,
    }
}

fn nix_cc_wrapper_already_active() -> bool {
    std::env::vars_os().any(|(k, v)| {
        k.to_string_lossy().starts_with("NIX_CC_WRAPPER_FLAGS_SET") && !v.is_empty()
    })
}

fn nix_dont_set_rpath() -> bool {
    std::env::vars_os().any(|(k, v)| {
        let ks = k.to_string_lossy();
        (ks == "NIX_DONT_SET_RPATH" || ks.starts_with("NIX_DONT_SET_RPATH_")) && v == "1"
    })
}

fn split_colon_paths_str(raw: Option<&str>) -> Vec<PathBuf> {
    let Some(s) = raw else {
        return Vec::new();
    };
    s.split(':')
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .collect()
}

fn split_env_colon_paths(var_name: &str) -> Vec<PathBuf> {
    let Some(val) = std::env::var_os(var_name) else {
        return Vec::new();
    };
    let s = val.to_string_lossy();
    split_colon_paths_str(Some(s.as_ref()))
}

fn parse_shell_words_str(raw: Option<&str>) -> Vec<String> {
    let Some(s) = raw else {
        return Vec::new();
    };
    tokenize_libiberty_buildargv(s, gpucc_driver::MAX_ARGS)
        .unwrap_or_else(|_| s.split_whitespace().map(String::from).collect())
}

fn parse_u64_arg(s: &str) -> Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex value `{s}`: {e}"))
    } else {
        s.parse::<u64>()
            .map_err(|e| format!("invalid integer `{s}`: {e}"))
    }
}

/// Compare GCC version directory names (`13`, `13.3.0`, `16.2.0`) numerically.
fn gcc_version_key(name: &str) -> Option<Vec<u32>> {
    let parts: Option<Vec<u32>> = name.split('.').map(|p| p.parse::<u32>().ok()).collect();
    parts.filter(|v| !v.is_empty())
}

/// Discover all ordered CRT & library directories for `target` without shelling out when
/// `-B`, `-L`, `GPUCC_CRT_DIR`, `GPUCC_LIB_DIRS`, `LIBRARY_PATH`, or FHS paths are available.
pub fn discover_crt_and_lib_dirs(
    target: CliTargetArch,
    b_dirs: &[PathBuf],
    l_dirs: &[PathBuf],
) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut push_dir = |p: PathBuf| {
        if !p.as_os_str().is_empty() && p.is_dir() && seen.insert(p.clone()) {
            dirs.push(p);
        }
    };

    for d in b_dirs {
        push_dir(d.clone());
    }
    for d in split_env_colon_paths("GPUCC_CRT_DIR") {
        push_dir(d);
    }
    for d in l_dirs {
        push_dir(d.clone());
    }
    for d in split_env_colon_paths("GPUCC_LIB_DIRS") {
        push_dir(d);
    }
    for d in split_env_colon_paths("LIBRARY_PATH") {
        push_dir(d);
    }

    // Pure-Rust FHS multiarch probe when not exclusively bounded by pure Nix store env vars.
    if std::env::var_os("GPUCC_CRT_DIR").is_none()
        && std::env::var_os("GPUCC_LIB_DIRS").is_none()
        && std::env::var_os("GPUCC_PURE_SANDBOX").is_none()
    {
        let multiarch = target_multiarch(target);
        let triple = target_gnu_triple(target);
        for gcc_base in [
            Path::new("/usr/lib/gcc").join(multiarch),
            Path::new("/usr/lib/gcc").join(triple),
            Path::new("/usr/lib64/gcc").join(multiarch),
            Path::new("/usr/lib64/gcc").join(triple),
        ] {
            let mut newest: Option<(Vec<u32>, PathBuf)> = None;
            if let Ok(entries) = fs::read_dir(&gcc_base) {
                for ent in entries.flatten() {
                    let name = ent.file_name().to_string_lossy().into_owned();
                    if let Some(key) = gcc_version_key(&name)
                        && ent.path().is_dir()
                        && newest.as_ref().is_none_or(|(best, _)| key > *best)
                    {
                        newest = Some((key, ent.path()));
                    }
                }
            }
            if let Some((_, best_dir)) = newest {
                push_dir(best_dir);
            }
        }
        push_dir(Path::new("/usr/lib").join(multiarch));
        push_dir(Path::new("/lib").join(multiarch));
        push_dir(PathBuf::from("/usr/lib64"));
        push_dir(PathBuf::from("/lib64"));
        push_dir(PathBuf::from("/usr/lib"));
        push_dir(PathBuf::from("/lib"));
    }

    dirs
}

/// Find a CRT file or support file (e.g. `Scrt1.o`, `crt1.o`, `crti.o`, `crtbeginS.o`, `libc.so`)
/// across `search_dirs`, with a read-only host `cc --print-file-name=` fallback ONLY when outside
/// `GPUCC_PURE_SANDBOX` and outside `GPUCC_CRT_DIR`/`GPUCC_LIB_DIRS` Nix wrappers.
pub fn find_toolchain_file(
    file_name: &str,
    target: CliTargetArch,
    search_dirs: &[PathBuf],
) -> Option<PathBuf> {
    for dir in search_dirs {
        let cand = dir.join(file_name);
        if cand.exists() {
            return Some(cand);
        }
    }

    if std::env::var_os("GPUCC_PURE_SANDBOX").is_none()
        && std::env::var_os("GPUCC_CRT_DIR").is_none()
        && std::env::var_os("GPUCC_LIB_DIRS").is_none()
        && target == CliTargetArch::host_default()
    {
        for probe_cc in ["gcc", "cc"] {
            if let Ok(out) = Command::new(probe_cc)
                .arg(format!("--print-file-name={file_name}"))
                .output()
                && out.status.success()
            {
                let trimmed = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !trimmed.is_empty() && trimmed != file_name {
                    let p = PathBuf::from(trimmed);
                    if p.exists() {
                        return Some(p);
                    }
                }
            }
        }
    }

    None
}

/// Find a companion tool (`ld`, `as`, `ar`, `nm`, `ranlib`, ...) for `-print-prog-name=<prog>`.
pub fn find_toolchain_prog(prog_name: &str, b_dirs: &[PathBuf]) -> Option<PathBuf> {
    let is_exec_file = |p: &Path| -> bool { p.is_file() };

    if let Ok(exe) = std::env::current_exe()
        && let Some(bin_dir) = exe.parent()
    {
        // Map `ld` -> `ld` or `gpucc-ld`, `as` -> `as` or `gpucc-as`.
        let direct = bin_dir.join(prog_name);
        if is_exec_file(&direct) {
            return Some(direct);
        }
        let mapped = match prog_name {
            "ld" | "collect2" => Some(bin_dir.join("gpucc-ld")),
            "as" => Some(bin_dir.join("gpucc-as")),
            "cc1" | "cc1plus" | "cpp" => Some(exe.clone()),
            _ => None,
        };
        if let Some(m) = mapped
            && is_exec_file(&m)
        {
            return Some(m);
        }
    }

    for dir in b_dirs {
        let cand = dir.join(prog_name);
        if is_exec_file(&cand) {
            return Some(cand);
        }
    }
    for dir in split_env_colon_paths("GPUCC_BINTOOLS_DIR") {
        let cand = dir.join(prog_name);
        if is_exec_file(&cand) {
            return Some(cand);
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(prog_name);
            if is_exec_file(&cand) {
                return Some(cand);
            }
        }
    }
    None
}

/// Build the `nvcc -v` toolkit layout from `GPUCC_CUDA_ROOT` or the running binary's prefix.
pub fn build_nvcc_toolkit_layout(target: CliTargetArch) -> NvccToolkitLayout {
    build_nvcc_toolkit_layout_with_env(target, &DriverEnv::from_process_env())
}

pub fn build_nvcc_toolkit_layout_with_env(
    target: CliTargetArch,
    env: &DriverEnv,
) -> NvccToolkitLayout {
    let target_dir = match target {
        CliTargetArch::AArch64 => "targets/sbsa-linux",
        _ => "targets/x86_64-linux",
    };
    if let Some(root) = &env.gpucc_cuda_root {
        return NvccToolkitLayout::monolithic(&PathBuf::from(root), target_dir);
    }
    let root = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().and_then(|b| b.parent()).map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"));
    let mut layout = NvccToolkitLayout::monolithic(&root, target_dir);
    if let Ok(exe) = std::env::current_exe()
        && let Some(bin_dir) = exe.parent()
    {
        layout.bin_dir = bin_dir.to_path_buf();
        let cc_cand = bin_dir.join("gcc");
        if cc_cand.exists() {
            layout.host_compiler = cc_cand.to_string_lossy().into_owned();
        }
        let cxx_cand = bin_dir.join("g++");
        if cxx_cand.exists() {
            layout.host_link_launcher = cxx_cand.to_string_lossy().into_owned();
        }
    }
    let sys_incs = split_colon_paths_str(env.gpucc_system_includes.as_deref());
    if !sys_incs.is_empty() {
        layout.system_include_dirs = sys_incs;
    }
    let lib_dirs = split_colon_paths_str(env.gpucc_lib_dirs.as_deref());
    if !lib_dirs.is_empty() {
        layout.library_dirs = lib_dirs;
    }
    layout
}

pub fn format_host_version_stdout(persona: DriverPersona, prog_name: &str, target: CliTargetArch) -> String {
    let triple = target_gnu_triple(target);
    let installed = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "/bin".to_string());
    match persona {
        DriverPersona::Nvcc => format_nvcc_version_banner(),
        DriverPersona::Clang | DriverPersona::Clangxx => format!(
            "clang version 18.1.8 (gpucc-ng {ver})\nTarget: {triple}\nThread model: posix\nInstalledDir: {installed}\n",
            ver = env!("CARGO_PKG_VERSION"),
        ),
        _ => format!(
            "{prog_name} (GCC) {COMPAT_GCC_VERSION} (gpucc-ng {ver})\n\
             Copyright (C) 2026 gpucc contributors (MIT OR Apache-2.0)\n",
            ver = env!("CARGO_PKG_VERSION"),
        ),
    }
}

pub fn format_host_verbose_stderr(persona: DriverPersona, prog_name: &str, target: CliTargetArch) -> String {
    let triple = target_gnu_triple(target);
    match persona {
        DriverPersona::Clang | DriverPersona::Clangxx => format!(
            "clang version 18.1.8 (gpucc-ng {ver})\nTarget: {triple}\nThread model: posix\n",
            ver = env!("CARGO_PKG_VERSION"),
        ),
        _ => format!(
            "Using built-in specs.\n\
             COLLECT_GCC={prog_name}\n\
             Target: {triple}\n\
             Configured with: --enable-languages=c,c++,cuda --disable-multilib\n\
             Thread model: posix\n\
             Supported LTO compression algorithms: none\n\
             gcc version {COMPAT_GCC_VERSION} (gpucc-ng {ver})\n",
            ver = env!("CARGO_PKG_VERSION"),
        ),
    }
}

pub fn usage_banner() -> &'static str {
    "gpucc-ng — Unified Next-Gen Multi-Target C/C++/CUDA Zero-.o Compiler, Assembler & Parallel Linker\n\
     Usage:\n\
       gpucc-ng [options] <inputs.c/.cpp/.cu/.s/.S/.o/.a/.so...> [-o <output>]\n\
       gpucc-ng --daemon [--daemon-sock <path>] [--daemon-window-ms=<N>] [--daemon-max-batch=<N>]\n\
       gpucc-ng --daemon-stop [--daemon-sock <path>]\n\
       gpucc-ng --vk-probe\n\n\
     Options:\n\
       --target=<aarch64|x86_64|nvptx64>  Target architecture (default: host native)\n\
       -E                                 Preprocess only via gpucc-preproc\n\
       -fsyntax-only                      Preprocess & check syntax/types via gpucc-ir without codegen\n\
       -c                                 Compile/assemble to .o without linking\n\
       -shared / -pie / -no-pie / -static Hosted dynamic library, PIE, dynamic exec, or static exec\n\
       -fPIC / -fPIE                      Emit GOT-relative position-independent machine code\n\
       --freestanding                     Emit freestanding _start entry wrapper around main()\n\
       -I / -iquote / -isystem / -D / -U  Preprocessor include search tiers & macro definitions\n\
       -L <dir> / -l<lib> / -Wl,<opts>    In-process gpucc-ld library search & linker options\n\
       -arch <sm_XX> / -gencode ...       CUDA device SM target(s) for .cu device kernels\n\
       --ptxas <path>                     Assemble SASS cubins into .nv_fatbin via ptxas\n\
       --vk-accel                         Run zero-copy Vulkan UnifiedBuffer<LexEndo16> prescan\n\
       --gc-sections / --no-gc-sections   Enable/disable frontier-BFS dead section GC (default: on)\n\
       --icf=<none|safe|all>              Enable 128-bit Merkle Identical Code Folding (default: safe)\n\
       -MMD / -MD / -MF <d> / -MQ <t>     Emit GCC/Ninja-compatible .d dependency files\n\
       --stats                            Print compile + zero-copy SealedMemfd link timings\n\
       --daemon                           Start resident warm HeaderCache + Vulkan 1.4 coalescer\n\
       --daemon-stop                      Gracefully stop resident daemon at --daemon-sock / $GPUCC_SOCKET\n"
}

#[derive(Default)]
struct LinkerStreamState {
    cur_as_needed: Option<bool>,
    allow_shared: bool,
    whole_archive: bool,
    stack: Vec<(Option<bool>, bool, bool)>,
}

impl LinkerStreamState {
    fn new() -> Self {
        Self {
            cur_as_needed: Some(false),
            allow_shared: true,
            whole_archive: false,
            stack: Vec::new(),
        }
    }
}

/// Apply one linker token (from `-Wl,...`, `-Xlinker ...`, or `$NIX_LDFLAGS`), consuming a
/// follow-up token from `pending` when needed.
fn ingest_linker_tokens(
    tokens: &[String],
    inv: &mut NgDriverInvocation,
    lstate: &mut LinkerStreamState,
    record_positional: bool,
) -> Result<(), String> {
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok.is_empty() {
            i += 1;
            continue;
        }
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            tokens
                .get(*idx)
                .cloned()
                .ok_or_else(|| format!("linker option `{flag}` requires an argument"))
        };

        match tok {
            "-shared" | "--shared" | "-Bshareable" => {
                inv.shared = true;
                inv.static_link = false;
                lstate.allow_shared = true;
            }
            "-pie" | "--pie" => {
                inv.pie_override = Some(true);
                inv.static_link = false;
                lstate.allow_shared = true;
            }
            "-no-pie" | "--no-pie" => {
                inv.pie_override = Some(false);
            }
            "-static" => {
                inv.static_link = true;
                lstate.allow_shared = false;
            }
            "-Bstatic" | "-dn" | "-non_shared" => {
                lstate.allow_shared = false;
            }
            "-Bdynamic" | "-dy" | "-call_shared" => {
                lstate.allow_shared = true;
            }
            "--as-needed" | "-as-needed" => {
                lstate.cur_as_needed = Some(true);
            }
            "--no-as-needed" | "-no-as-needed" => {
                lstate.cur_as_needed = Some(false);
            }
            "--push-state" => {
                lstate.stack.push((
                    lstate.cur_as_needed,
                    lstate.allow_shared,
                    lstate.whole_archive,
                ));
            }
            "--pop-state" => {
                if let Some((an, sh, wa)) = lstate.stack.pop() {
                    lstate.cur_as_needed = an;
                    lstate.allow_shared = sh;
                    lstate.whole_archive = wa;
                }
            }
            "--whole-archive" | "-whole-archive" => {
                lstate.whole_archive = true;
            }
            "--no-whole-archive" | "-no-whole-archive" => {
                lstate.whole_archive = false;
            }
            "--eh-frame-hdr" => {
                inv.eh_frame_hdr_override = Some(true);
            }
            "--no-eh-frame-hdr" => {
                inv.eh_frame_hdr_override = Some(false);
            }
            "-E" | "--export-dynamic" | "-export-dynamic" => {
                inv.export_dynamic = true;
            }
            "--no-export-dynamic" => {
                inv.export_dynamic = false;
            }
            "-Bsymbolic" => {
                inv.symbolic = SymbolicMode::All;
            }
            "-Bsymbolic-functions" => {
                inv.symbolic = SymbolicMode::Functions;
            }
            "-Bno-symbolic" => {
                inv.symbolic = SymbolicMode::None;
            }
            "--build-id" => {
                inv.build_id = BuildIdStyle::Sha1;
            }
            "--exclude-libs" | "-exclude-libs" => {
                push_exclude_libs(&mut inv.exclude_libs, &next(&mut i, tok)?);
            }
            "-rpath" | "--rpath" => {
                inv.rpaths.push(next(&mut i, tok)?);
            }
            "-rpath-link" | "--rpath-link" => {
                inv.search_dirs.push(PathBuf::from(next(&mut i, tok)?));
            }
            "-soname" | "--soname" | "-h" => {
                inv.soname = Some(next(&mut i, tok)?);
            }
            "--dynamic-linker" | "-dynamic-linker" => {
                inv.dynamic_linker = Some(next(&mut i, tok)?);
            }
            "--sysroot" => {
                inv.sysroot = Some(PathBuf::from(next(&mut i, tok)?));
            }
            "-e" | "--entry" => {
                inv.entry_symbol = next(&mut i, tok)?;
                inv.explicit_entry = true;
            }
            "--gc-sections" => inv.gc_sections = true,
            "--no-gc-sections" => inv.gc_sections = false,
            "--icf" | "--icf=all" => inv.icf = IcfMode::All,
            "--icf=safe" => inv.icf = IcfMode::Safe,
            "--no-icf" | "--icf=none" => inv.icf = IcfMode::None,
            "--no-merge-strings" => inv.merge_strings = false,
            "--fatbin-after-bss" => inv.fatbin_after_bss = true,
            "--tls-optimize" => inv.tls_optimize = true,
            "--no-tls-optimize" => inv.tls_optimize = false,
            "--base-addr" => {
                inv.base_addr = Some(parse_u64_arg(&next(&mut i, tok)?)?);
            }
            "--veneer-range" => {
                inv.veneer_range_bytes = Some(parse_u64_arg(&next(&mut i, tok)?)?);
            }
            "-L" => {
                inv.search_dirs.push(PathBuf::from(next(&mut i, tok)?));
            }
            "-l" => {
                let spec = next(&mut i, tok)?;
                if record_positional {
                    inv.ordered_items.push(OrderedDriverItem::Library {
                        spec,
                        as_needed: lstate.cur_as_needed,
                        allow_shared: lstate.allow_shared && !inv.static_link,
                        whole_archive: lstate.whole_archive,
                    });
                }
            }
            "-z" => {
                let kw = next(&mut i, tok)?;
                match kw.as_str() {
                    "now" => inv.bind_now = true,
                    "lazy" => inv.bind_now = false,
                    _ => {}
                }
            }
            "--version-script" | "-version-script" => {
                inv.version_script = Some(PathBuf::from(next(&mut i, tok)?));
            }
            "--dynamic-list" | "-dynamic-list" => {
                inv.dynamic_list = Some(PathBuf::from(next(&mut i, tok)?));
            }
            "--retain-symbols-file" | "-retain-symbols-file" => {
                inv.retain_symbols_file = Some(PathBuf::from(next(&mut i, tok)?));
            }
            "-m" | "-Map" | "--Map" | "-plugin" | "-plugin-opt" => {
                let _ = next(&mut i, tok)?;
            }
            // Benign GNU ld compatibility switches.
            "-nostdlib"
            | "-EL"
            | "-X"
            | "-x"
            | "-s"
            | "-S"
            | "--fix-cortex-a53-843419"
            | "--allow-shlib-undefined"
            | "--no-allow-shlib-undefined"
            | "--no-undefined"
            | "--defs"
            | "--start-group"
            | "-("
            | "--end-group"
            | "-)"
            | "--sort-common"
            | "--discard-all"
            | "--strip-all"
            | "--strip-debug"
            | "--enable-new-dtags"
            | "--disable-new-dtags"
            | "--stats" => {
                if tok == "--stats" {
                    inv.print_stats = true;
                }
            }
            _ if tok.starts_with("-O") => {}
            _ if let Some(v) = tok.strip_prefix("-rpath=").or_else(|| tok.strip_prefix("--rpath=")) => {
                inv.rpaths.push(v.to_string());
            }
            _ if let Some(v) = tok
                .strip_prefix("-rpath-link=")
                .or_else(|| tok.strip_prefix("--rpath-link=")) =>
            {
                inv.search_dirs.push(PathBuf::from(v));
            }
            _ if let Some(v) = tok.strip_prefix("-soname=").or_else(|| tok.strip_prefix("--soname=")) => {
                inv.soname = Some(v.to_string());
            }
            _ if let Some(v) = tok
                .strip_prefix("--dynamic-linker=")
                .or_else(|| tok.strip_prefix("-dynamic-linker=")) =>
            {
                inv.dynamic_linker = Some(v.to_string());
            }
            _ if let Some(v) = tok.strip_prefix("--sysroot=") => {
                inv.sysroot = Some(PathBuf::from(v));
            }
            _ if let Some(v) = tok.strip_prefix("--entry=") => {
                inv.entry_symbol = v.to_string();
                inv.explicit_entry = true;
            }
            _ if tok.starts_with("-e") && tok.len() > 2 => {
                inv.entry_symbol = tok[2..].to_string();
                inv.explicit_entry = true;
            }
            _ if let Some(v) = tok.strip_prefix("--base-addr=") => {
                inv.base_addr = Some(parse_u64_arg(v)?);
            }
            _ if let Some(v) = tok.strip_prefix("--veneer-range=") => {
                inv.veneer_range_bytes = Some(parse_u64_arg(v)?);
            }
            _ if let Some(v) = tok
                .strip_prefix("--version-script=")
                .or_else(|| tok.strip_prefix("-version-script=")) =>
            {
                inv.version_script = Some(PathBuf::from(v));
            }
            _ if let Some(v) = tok
                .strip_prefix("--dynamic-list=")
                .or_else(|| tok.strip_prefix("-dynamic-list=")) =>
            {
                inv.dynamic_list = Some(PathBuf::from(v));
            }
            _ if let Some(v) = tok
                .strip_prefix("--retain-symbols-file=")
                .or_else(|| tok.strip_prefix("-retain-symbols-file=")) =>
            {
                inv.retain_symbols_file = Some(PathBuf::from(v));
            }
            _ if let Some(kw) = tok.strip_prefix("-z") => match kw {
                "now" => inv.bind_now = true,
                "lazy" => inv.bind_now = false,
                _ => {}
            },
            _ if let Some(dir) = tok.strip_prefix("-L") => {
                inv.search_dirs.push(PathBuf::from(dir));
            }
            _ if let Some(spec) = tok.strip_prefix("-l") => {
                if record_positional {
                    inv.ordered_items.push(OrderedDriverItem::Library {
                        spec: spec.to_string(),
                        as_needed: lstate.cur_as_needed,
                        allow_shared: lstate.allow_shared && !inv.static_link,
                        whole_archive: lstate.whole_archive,
                    });
                }
            }
            _ if let Some(v) = tok.strip_prefix("--build-id=") => {
                inv.build_id = BuildIdStyle::parse(v)?;
            }
            _ if let Some(v) = tok
                .strip_prefix("--exclude-libs=")
                .or_else(|| tok.strip_prefix("-exclude-libs=")) =>
            {
                push_exclude_libs(&mut inv.exclude_libs, v);
            }
            _ if tok.starts_with("--hash-style=")
                || tok.starts_with("-Map=")
                || tok.starts_with("--Map=")
                || tok.starts_with("-plugin")
                || tok.starts_with("-m") => {}
            _ if !tok.starts_with('-') && record_positional => {
                inv.ordered_items.push(OrderedDriverItem::ExternalObject {
                    path: PathBuf::from(tok),
                    as_needed: lstate.cur_as_needed,
                    whole_archive: lstate.whole_archive,
                });
            }
            _ => {}
        }
        i += 1;
    }
    Ok(())
}

fn parse_daemon_subcommand(args: &[String]) -> Result<DriverEarlyOutcome, String> {
    let mut is_start = false;
    let mut is_stop = false;
    let mut opts = DaemonCliOptions::default();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--daemon" => is_start = true,
            "--daemon-stop" => is_stop = true,
            "--daemon-sock" | "--socket" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err(format!("missing argument to `{a}`"));
                };
                opts.socket_path = Some(PathBuf::from(val));
            }
            "--daemon-window-ms" | "--window-ms" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err(format!("missing argument to `{a}`"));
                };
                let ms = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid integer `{val}` for `{a}`"))?;
                opts.window_ms = Some(ms);
            }
            "--daemon-max-batch" | "--max-batch" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err(format!("missing argument to `{a}`"));
                };
                let mb = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid integer `{val}` for `{a}`"))?;
                opts.max_batch = Some(mb);
            }
            _ if let Some(v) = a
                .strip_prefix("--daemon-sock=")
                .or_else(|| a.strip_prefix("--socket=")) =>
            {
                opts.socket_path = Some(PathBuf::from(v));
            }
            _ if let Some(v) = a
                .strip_prefix("--daemon-window-ms=")
                .or_else(|| a.strip_prefix("--window-ms=")) =>
            {
                let ms = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid integer `{v}` for `--daemon-window-ms`"))?;
                opts.window_ms = Some(ms);
            }
            _ if let Some(v) = a
                .strip_prefix("--daemon-max-batch=")
                .or_else(|| a.strip_prefix("--max-batch=")) =>
            {
                let mb = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid integer `{v}` for `--daemon-max-batch`"))?;
                opts.max_batch = Some(mb);
            }
            other => {
                return Err(format!(
                    "unrecognized option `{other}` in `--daemon` / `--daemon-stop` invocation"
                ));
            }
        }
        i += 1;
    }
    if is_start && is_stop {
        return Err("cannot specify both `--daemon` and `--daemon-stop`".to_string());
    }
    if is_stop {
        Ok(DriverEarlyOutcome::StopDaemon {
            socket_path: opts.socket_path,
        })
    } else {
        Ok(DriverEarlyOutcome::RunDaemon(opts))
    }
}

/// Cycle-safe, `MAX_ARGS`-bounded `@response` and `-optf` / `--options-file` expander that
/// resolves every top-level and recursively nested relative response file against `cwd` when
/// `cwd` is `Some(base)` (never relying on process-global `cwd`).
pub fn expand_response_args_in_cwd(
    raw_args: &[String],
    cwd: Option<&Path>,
) -> Result<Vec<String>, String> {
    let Some(base) = cwd else {
        return expand_response_args(raw_args).map_err(|e| e.to_string());
    };
    if raw_args.len() > gpucc_driver::MAX_ARGS {
        return Err(format!(
            "expanded argument count exceeded MAX_ARGS ({})",
            gpucc_driver::MAX_ARGS
        ));
    }
    let mut out = Vec::with_capacity(raw_args.len());
    let mut ancestors: HashSet<(u64, u64)> = HashSet::new();
    expand_stream_in_cwd(raw_args, base, &mut ancestors, &mut out)?;
    Ok(out)
}

fn expand_stream_in_cwd(
    args: &[String],
    base: &Path,
    ancestors: &mut HashSet<(u64, u64)>,
    out: &mut Vec<String>,
) -> Result<(), String> {
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let (optf_list, consumed) = if arg == "-optf" || arg == "--options-file" {
            match args.get(i + 1) {
                Some(next) => (Some(next.as_str()), 2),
                None => (None, 1),
            }
        } else if let Some(v) = arg
            .strip_prefix("-optf=")
            .or_else(|| arg.strip_prefix("--options-file="))
        {
            (Some(v), 1)
        } else {
            (None, 1)
        };

        if let Some(list) = optf_list {
            for file in list.split(',').filter(|f| !f.is_empty()) {
                let resolved = join_cwd_preserving_curdir(base, Path::new(file));
                let meta = fs::metadata(&resolved).map_err(|e| {
                    format!("failed reading @response file '{}': {e}", file)
                })?;
                if !meta.is_file() {
                    return Err(format!(
                        "failed reading @response file '{}': options file is not a regular file",
                        file
                    ));
                }
                expand_rsp_file_in_cwd(&resolved, file, (meta.dev(), meta.ino()), base, ancestors, out)?;
            }
        } else if let Some(file_part) = arg.strip_prefix('@')
            && !file_part.is_empty()
        {
            let resolved = join_cwd_preserving_curdir(base, Path::new(file_part));
            match fs::metadata(&resolved) {
                Ok(meta) if meta.is_file() => {
                    expand_rsp_file_in_cwd(
                        &resolved,
                        file_part,
                        (meta.dev(), meta.ino()),
                        base,
                        ancestors,
                        out,
                    )?;
                }
                Ok(_) => {
                    if out.len() >= gpucc_driver::MAX_ARGS {
                        return Err(format!(
                            "expanded argument count exceeded MAX_ARGS ({})",
                            gpucc_driver::MAX_ARGS
                        ));
                    }
                    out.push(arg.to_string());
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    if out.len() >= gpucc_driver::MAX_ARGS {
                        return Err(format!(
                            "expanded argument count exceeded MAX_ARGS ({})",
                            gpucc_driver::MAX_ARGS
                        ));
                    }
                    out.push(arg.to_string());
                }
                Err(e) => {
                    return Err(format!("failed reading @response file '{file_part}': {e}"));
                }
            }
        } else {
            if out.len() >= gpucc_driver::MAX_ARGS {
                return Err(format!(
                    "expanded argument count exceeded MAX_ARGS ({})",
                    gpucc_driver::MAX_ARGS
                ));
            }
            out.push(arg.to_string());
        }
        i += consumed;
    }
    Ok(())
}

fn expand_rsp_file_in_cwd(
    fs_path: &Path,
    display_label: &str,
    key: (u64, u64),
    base: &Path,
    ancestors: &mut HashSet<(u64, u64)>,
    out: &mut Vec<String>,
) -> Result<(), String> {
    if !ancestors.insert(key) {
        return Err(format!(
            "cycle detected in @response file '{display_label}' (dev={}, ino={})",
            key.0, key.1
        ));
    }
    let res = (|| {
        let content = fs::read_to_string(fs_path)
            .map_err(|e| format!("failed reading @response file '{display_label}': {e}"))?;
        let budget = gpucc_driver::MAX_ARGS.saturating_sub(out.len());
        let tokens = tokenize_libiberty_buildargv(&content, budget).map_err(|e| e.to_string())?;
        expand_stream_in_cwd(&tokens, base, ancestors, out)
    })();
    ancestors.remove(&key);
    res
}

/// Parse a full multi-call driver `argv` (including `argv[0]`), returning either an early query
/// outcome or a complete [`NgDriverInvocation`] ready for in-process compilation & linking.
pub fn parse_driver_argv(
    argv: &[String],
) -> Result<Result<NgDriverInvocation, DriverEarlyOutcome>, String> {
    let (clean_argv, encoded_env) = DriverEnv::strip_from_synthetic_args(argv);
    let env = encoded_env.unwrap_or_else(DriverEnv::from_process_env);
    parse_driver_argv_with_env_and_cwd(&clean_argv, &env, None)
}

/// Parse `argv` against an explicit [`DriverEnv`] and optional non-global `cwd` (used by the
/// resident coalescing daemon so concurrent workers never mutate process-global `cwd` or `env`).
pub fn parse_driver_argv_with_env_and_cwd(
    argv: &[String],
    env: &DriverEnv,
    cwd: Option<&Path>,
) -> Result<Result<NgDriverInvocation, DriverEarlyOutcome>, String> {
    let argv0 = argv.first().map(|s| s.as_str()).unwrap_or("gpucc-ng");
    let prog_base = argv0.rsplit('/').next().unwrap_or(argv0);

    // 1. Nixpkgs `cc-wrapper` `@response` NUL-delimited helper persona!
    let clean_base = prog_base
        .strip_prefix('.')
        .and_then(|b| b.strip_suffix("-wrapped"))
        .unwrap_or(prog_base);
    if clean_base == "expand-response-params" {
        let expanded =
            expand_response_args_in_cwd(&argv[1..], cwd).unwrap_or_else(|_| argv[1..].to_vec());
        return Ok(Err(DriverEarlyOutcome::ExpandResponseParams(expanded)));
    }

    let raw_args = &argv[1..];
    if raw_args.is_empty() && DriverPersona::from_argv0(argv0) == DriverPersona::GpuccNg {
        return Ok(Err(DriverEarlyOutcome::PrintStdout(usage_banner().to_string())));
    }

    let expanded_cli = if env.args_preexpanded {
        raw_args.to_vec()
    } else {
        expand_response_args_in_cwd(raw_args, cwd)?
    };
    if expanded_cli.iter().any(|a| a == "-h" || a == "--help") {
        return Ok(Err(DriverEarlyOutcome::PrintStdout(usage_banner().to_string())));
    }
    if expanded_cli.iter().any(|a| a == "--vk-probe") {
        return Ok(Err(DriverEarlyOutcome::VulkanProbe));
    }
    if expanded_cli
        .iter()
        .take_while(|a| a.as_str() != "--")
        .any(|a| a == "--daemon" || a == "--daemon-stop")
    {
        return parse_daemon_subcommand(&expanded_cli).map(Err);
    }

    // Detect persona (`argv[0]` overridden by `--driver-mode=`, or `GPUCC_DRIVER_PERSONA` env).
    let base_persona = if let Some(env_mode) = &env.driver_persona {
        DriverPersona::from_driver_mode(env_mode)
            .unwrap_or_else(|| DriverPersona::from_argv0(argv0))
    } else {
        DriverPersona::from_argv0(argv0)
    };
    let persona = expanded_cli
        .iter()
        .filter_map(|a| a.strip_prefix("--driver-mode="))
        .filter_map(DriverPersona::from_driver_mode)
        .next_back()
        .unwrap_or(base_persona);

    // Build combined argument stream: when NOT already wrapped by Nixpkgs `cc-wrapper`, prepend
    // `$NIX_CFLAGS_COMPILE_BEFORE` and append `$NIX_CFLAGS_COMPILE`, validating each segment
    // independently first so a dangling 2-arg CLI option (e.g. trailing `-L` or `-o`) can never
    // swallow the first flag of `$NIX_CFLAGS_COMPILE`!
    let check_segment = |seg: &[String]| -> Result<(), String> {
        let mut idx = 0usize;
        while idx < seg.len() {
            let tok = seg[idx].as_str();
            if tok == "--" {
                break;
            }
            let takes_next = matches!(
                tok,
                "-o"
                    | "-L"
                    | "-l"
                    | "-B"
                    | "-x"
                    | "-e"
                    | "--entry"
                    | "-include"
                    | "--include"
                    | "-rpath"
                    | "--rpath"
                    | "-soname"
                    | "--soname"
                    | "--dynamic-linker"
                    | "-dynamic-linker"
                    | "--sysroot"
                    | "--version-script"
                    | "--dynamic-list"
                    | "--retain-symbols-file"
                    | "-z"
                    | "--ptxas"
                    | "-Xlinker"
                    | "--target"
                    | "-target"
                    | "-rdc"
                    | "--relocatable-device-code"
                    | "-gencode"
                    | "--generate-code"
                    | "-arch"
                    | "--gpu-architecture"
                    | "--cuda-gpu-arch"
                    | "--socket"
                    | "--daemon-sock"
                    | "--daemon-window-ms"
                    | "--daemon-max-batch"
                    | "--window-ms"
                    | "--max-batch"
                    | "-iquote"
                    | "-I"
                    | "-isystem"
                    | "-cxx-isystem"
                    | "-idirafter"
                    | "-D"
                    | "-U"
                    | "-MF"
                    | "-MT"
                    | "-MQ"
                    | "-std"
                    | "--std"
                    | "-optf"
                    | "--options-file"
                    | "-ccbin"
                    | "--compiler-bindir"
                    | "-Xcompiler"
                    | "--compiler-options"
                    | "-Xptxas"
                    | "--ptxas-options"
                    | "-Xfatbin"
                    | "--fatbin-options"
                    | "-Xcudafe"
                    | "-Xcicc"
                    | "-Xnvlink"
                    | "--nvlink-options"
                    | "--keep-dir"
                    | "-keep-dir"
                    | "--threads"
                    | "--output-file"
                    | "--include-path"
                    | "--system-include"
                    | "--define-macro"
                    | "--undefine-macro"
                    | "--param"
                    | "-param"
                    | "-isysroot"
                    | "-imacros"
                    | "-aux-info"
            );
            if takes_next {
                if idx + 1 >= seg.len() {
                    return Err(format!("missing argument to `{tok}`"));
                }
                idx += 2;
            } else {
                idx += 1;
            }
        }
        Ok(())
    };

    check_segment(&expanded_cli)?;
    let wrapper_active = env.nix_cc_wrapper_active;
    let mut full_args: Vec<String> = Vec::new();
    if !wrapper_active {
        let before = parse_shell_words_str(env.nix_cflags_compile_before.as_deref());
        check_segment(&before)?;
        full_args.extend(before);
    }
    full_args.extend(expanded_cli.iter().cloned());
    if !wrapper_active {
        let after = parse_shell_words_str(env.nix_cflags_compile.as_deref());
        check_segment(&after)?;
        full_args.extend(after);
    }

    let mut inv = NgDriverInvocation {
        prog_name: clean_base.to_string(),
        parsed: ParsedCommand {
            persona,
            ..ParsedCommand::default()
        },
        gc_sections: true,
        icf: IcfMode::Safe,
        merge_strings: true,
        entry_symbol: gpucc_ld::DEFAULT_ENTRY_SYMBOL.to_string(),
        explicit_entry: false,
        ptxas_bin: env.ptxas.as_ref().map(PathBuf::from),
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
        eh_frame_hdr_override: None,
        exclude_libs: Vec::new(),
        export_dynamic: false,
        symbolic: SymbolicMode::None,
        build_id: BuildIdStyle::None,
        default_as_needed: false,
        ordered_items: Vec::new(),
        verbose_banner: None,
        expanded_cli_args: expanded_cli,
    };

    if !wrapper_active {
        let mut env_lstate = LinkerStreamState::new();
        let before_ld = parse_shell_words_str(env.nix_ldflags_before.as_deref());
        ingest_linker_tokens(&before_ld, &mut inv, &mut env_lstate, false)?;
    }

    // Extract driver/query/linker flags in one pass while forwarding compiler CLI flags to
    // `gpucc_driver::parse_cli_as`.
    let mut compiler_args: Vec<String> = Vec::with_capacity(full_args.len());
    let mut pending_wl_tokens: Vec<String> = Vec::new();
    let mut lstate = LinkerStreamState::new();
    let mut cur_x_lang: Option<String> = None;

    let mut query_dumpmachine = false;
    let mut query_dumpversion = false;
    let mut query_print_search_dirs = false;
    let mut query_print_multiarch = false;
    let mut query_print_prog: Option<String> = None;
    let mut query_print_file: Option<String> = None;

    let flush_wl = |pending: &mut Vec<String>,
                    inv_ref: &mut NgDriverInvocation,
                    st_ref: &mut LinkerStreamState|
     -> Result<(), String> {
        if !pending.is_empty() {
            let drained = std::mem::take(pending);
            ingest_linker_tokens(&drained, inv_ref, st_ref, true)?;
        }
        Ok(())
    };

    let mut i = 0usize;
    while i < full_args.len() {
        let a = full_args[i].as_str();

        // Keep `-Wl,...` tokens buffered across adjacent `-Wl,` args so Nix `cc-wrapper`'s
        // `-Wl,-rpath -Wl,/nix/store/...` pairs parse seamlessly as `["-rpath", "/nix/store/..."]`!
        if let Some(wl_rest) = a.strip_prefix("-Wl,") {
            for part in wl_rest.split(',') {
                if !part.is_empty() {
                    pending_wl_tokens.push(part.to_string());
                }
            }
            i += 1;
            continue;
        }
        if a == "-Xlinker" {
            if i + 1 >= full_args.len() {
                return Err("missing argument to `-Xlinker`".to_string());
            }
            pending_wl_tokens.push(full_args[i + 1].clone());
            i += 2;
            continue;
        }
        if let Some(xl_val) = a.strip_prefix("-Xlinker=") {
            pending_wl_tokens.push(xl_val.to_string());
            i += 1;
            continue;
        }

        // Any non-`-Wl` argument flushes accumulated `-Wl,` tokens before continuing so positional
        // ordering relative to `.c` / `.o` / `-l` inputs is exact!
        flush_wl(&mut pending_wl_tokens, &mut inv, &mut lstate)?;

        match a {
            "--" => {
                compiler_args.push("--".to_string());
                for rest in &full_args[i + 1..] {
                    let p = PathBuf::from(rest);
                    if let Some(sk) = classify_input_path(&p, cur_x_lang.as_deref(), persona) {
                        inv.ordered_items.push(OrderedDriverItem::Source {
                            path: p.clone(),
                            kind: sk,
                            explicit_lang: cur_x_lang.clone(),
                        });
                        compiler_args.push(rest.clone());
                    } else {
                        inv.ordered_items.push(OrderedDriverItem::ExternalObject {
                            path: p,
                            as_needed: lstate.cur_as_needed,
                            whole_archive: lstate.whole_archive,
                        });
                        compiler_args.push(rest.clone());
                    }
                }
                break;
            }
            "-dumpmachine" | "--dumpmachine" => query_dumpmachine = true,
            "-dumpversion" | "--dumpversion" | "-dumpfullversion" | "--dumpfullversion" => {
                query_dumpversion = true;
            }
            "-print-search-dirs" | "--print-search-dirs" => query_print_search_dirs = true,
            "-print-multiarch" | "--print-multiarch" => query_print_multiarch = true,
            "-print-libgcc-file-name" | "--print-libgcc-file-name" => {
                query_print_file = Some("libgcc.a".to_string());
            }
            "-fsyntax-only" => inv.syntax_only = true,
            "-nostdinc" => inv.nostdinc = true,
            "-nostdinc++" => inv.nostdincxx = true,
            "-nobuiltininc" => inv.nobuiltininc = true,
            "-nostdlibinc" => inv.nostdlibinc = true,
            "-nostdlib" => inv.nostdlib = true,
            "-nostartfiles" => inv.nostartfiles = true,
            "-nodefaultlibs" => inv.nodefaultlibs = true,
            "-pthread" => inv.pthread = true,
            "-fPIC" | "-fpic" => {
                inv.pic_override = Some(true);
                compiler_args.push(a.to_string());
            }
            "-fno-PIC" | "-fno-pic" => {
                inv.pic_override = Some(false);
                compiler_args.push(a.to_string());
            }
            "-fPIE" | "-fpie" => {
                inv.pic_override = Some(true);
                compiler_args.push(a.to_string());
            }
            "-fno-PIE" | "-fno-pie" => {
                if inv.pic_override.is_none() {
                    inv.pic_override = Some(false);
                }
                if inv.pie_override.is_none() {
                    inv.pie_override = Some(false);
                }
                compiler_args.push(a.to_string());
            }
            "-funsigned-char" | "-fno-signed-char" => {
                inv.char_unsigned_override = Some(true);
                compiler_args.push(a.to_string());
            }
            "-fsigned-char" | "-fno-unsigned-char" => {
                inv.char_unsigned_override = Some(false);
                compiler_args.push(a.to_string());
            }
            "-shared" | "--shared" => {
                inv.shared = true;
                inv.static_link = false;
                lstate.allow_shared = true;
            }
            "-pie" | "--pie" => {
                inv.pie_override = Some(true);
                inv.static_link = false;
                lstate.allow_shared = true;
            }
            "-no-pie" | "--no-pie" => {
                inv.pie_override = Some(false);
            }
            "-static" | "-static-pie" => {
                inv.static_link = true;
                lstate.allow_shared = false;
            }
            "--gc-sections" => inv.gc_sections = true,
            "--no-gc-sections" => inv.gc_sections = false,
            "--icf" | "--icf=all" => inv.icf = IcfMode::All,
            "--icf=safe" => inv.icf = IcfMode::Safe,
            "--icf=none" | "--no-icf" => inv.icf = IcfMode::None,
            "--no-merge-strings" => inv.merge_strings = false,
            "--fatbin-after-bss" => inv.fatbin_after_bss = true,
            "--vk-accel" => inv.use_vulkan_lex_prescan = true,
            "--stats" => inv.print_stats = true,
            "--ptxas" => {
                if i + 1 >= full_args.len() {
                    return Err("missing argument to `--ptxas`".to_string());
                }
                inv.ptxas_bin = Some(PathBuf::from(&full_args[i + 1]));
                i += 1;
            }
            "-e" | "--entry" => {
                if i + 1 >= full_args.len() {
                    return Err(format!("missing argument to `{a}`"));
                }
                inv.entry_symbol = full_args[i + 1].clone();
                inv.explicit_entry = true;
                i += 1;
            }
            "-include" | "--include" => {
                if i + 1 >= full_args.len() {
                    return Err(format!("missing argument to `{a}`"));
                }
                inv.pre_includes.push(PathBuf::from(&full_args[i + 1]));
                i += 1;
            }
            "-B" => {
                if i + 1 >= full_args.len() {
                    return Err("missing argument to `-B`".to_string());
                }
                inv.b_dirs.push(PathBuf::from(&full_args[i + 1]));
                i += 1;
            }
            "-L" => {
                if i + 1 >= full_args.len() {
                    return Err("missing argument to `-L`".to_string());
                }
                inv.search_dirs.push(PathBuf::from(&full_args[i + 1]));
                i += 1;
            }
            "-l" => {
                if i + 1 >= full_args.len() {
                    return Err("missing argument to `-l`".to_string());
                }
                inv.ordered_items.push(OrderedDriverItem::Library {
                    spec: full_args[i + 1].clone(),
                    as_needed: lstate.cur_as_needed,
                    allow_shared: lstate.allow_shared && !inv.static_link,
                    whole_archive: lstate.whole_archive,
                });
                i += 1;
            }
            "-rpath" | "--rpath" => {
                if i + 1 >= full_args.len() {
                    return Err(format!("missing argument to `{a}`"));
                }
                inv.rpaths.push(full_args[i + 1].clone());
                i += 1;
            }
            "-soname" | "--soname" => {
                if i + 1 >= full_args.len() {
                    return Err(format!("missing argument to `{a}`"));
                }
                inv.soname = Some(full_args[i + 1].clone());
                i += 1;
            }
            "--dynamic-linker" | "-dynamic-linker" => {
                if i + 1 >= full_args.len() {
                    return Err(format!("missing argument to `{a}`"));
                }
                inv.dynamic_linker = Some(full_args[i + 1].clone());
                i += 1;
            }
            "--sysroot" => {
                if i + 1 >= full_args.len() {
                    return Err("missing argument to `--sysroot`".to_string());
                }
                inv.sysroot = Some(PathBuf::from(&full_args[i + 1]));
                i += 1;
            }
            "--version-script" => {
                if i + 1 >= full_args.len() {
                    return Err("missing argument to `--version-script`".to_string());
                }
                inv.version_script = Some(PathBuf::from(&full_args[i + 1]));
                i += 1;
            }
            "--dynamic-list" => {
                if i + 1 >= full_args.len() {
                    return Err("missing argument to `--dynamic-list`".to_string());
                }
                inv.dynamic_list = Some(PathBuf::from(&full_args[i + 1]));
                i += 1;
            }
            "--retain-symbols-file" => {
                if i + 1 >= full_args.len() {
                    return Err("missing argument to `--retain-symbols-file`".to_string());
                }
                inv.retain_symbols_file = Some(PathBuf::from(&full_args[i + 1]));
                i += 1;
            }
            "-z" => {
                if i + 1 >= full_args.len() {
                    return Err("missing argument to `-z`".to_string());
                }
                match full_args[i + 1].as_str() {
                    "now" => inv.bind_now = true,
                    "lazy" => inv.bind_now = false,
                    _ => {}
                }
                i += 1;
            }
            "--as-needed" => {
                lstate.cur_as_needed = Some(true);
            }
            "--no-as-needed" => {
                lstate.cur_as_needed = Some(false);
            }
            "--push-state" => {
                lstate.stack.push((
                    lstate.cur_as_needed,
                    lstate.allow_shared,
                    lstate.whole_archive,
                ));
            }
            "--pop-state" => {
                if let Some((an, sh, wa)) = lstate.stack.pop() {
                    lstate.cur_as_needed = an;
                    lstate.allow_shared = sh;
                    lstate.whole_archive = wa;
                }
            }
            "-rdynamic" | "--export-dynamic" => {
                inv.export_dynamic = true;
            }
            "--whole-archive" => {
                lstate.whole_archive = true;
            }
            "--no-whole-archive" => {
                lstate.whole_archive = false;
            }
            "--eh-frame-hdr" => {
                inv.eh_frame_hdr_override = Some(true);
            }
            "--no-eh-frame-hdr" => {
                inv.eh_frame_hdr_override = Some(false);
            }
            // Known 2-argument compiler flags forwarded verbatim to `parse_cli_as`.
            "-o"
            | "--target"
            | "-target"
            | "-rdc"
            | "--relocatable-device-code"
            | "-gencode"
            | "--generate-code"
            | "-arch"
            | "--gpu-architecture"
            | "--cuda-gpu-arch"
            | "--socket"
            | "-iquote"
            | "-I"
            | "-isystem"
            | "-cxx-isystem"
            | "-idirafter"
            | "-D"
            | "-U"
            | "-MF"
            | "-MT"
            | "-MQ"
            | "-std"
            | "--std"
            | "-optf"
            | "--options-file"
            | "-ccbin"
            | "--compiler-bindir"
            | "-Xcompiler"
            | "--compiler-options"
            | "-Xptxas"
            | "--ptxas-options"
            | "-Xfatbin"
            | "--fatbin-options"
            | "-Xcudafe"
            | "-Xcicc"
            | "-Xnvlink"
            | "--nvlink-options"
            | "--keep-dir"
            | "-keep-dir"
            | "--threads"
            | "--output-file"
            | "--include-path"
            | "--system-include"
            | "--define-macro"
            | "--undefine-macro"
                if i + 1 < full_args.len() =>
            {
                compiler_args.push(a.to_string());
                compiler_args.push(full_args[i + 1].clone());
                i += 1;
            }
            "-x" => {
                if i + 1 >= full_args.len() {
                    return Err("missing argument to `-x`".to_string());
                }
                let lang = full_args[i + 1].clone();
                cur_x_lang = (lang != "none").then_some(lang.clone());
                compiler_args.push("-x".to_string());
                compiler_args.push(lang);
                i += 1;
            }
            // Benign 2-arg GCC/Clang flags whose value must not be misread as an input path.
            "--param" | "-param" | "-isysroot" | "-imacros" | "-aux-info"
                if i + 1 < full_args.len() =>
            {
                i += 1;
            }
            _ if let Some(p) = a.strip_prefix("--ptxas=") => {
                inv.ptxas_bin = Some(PathBuf::from(p));
            }
            _ if let Some(prog) = a
                .strip_prefix("-print-prog-name=")
                .or_else(|| a.strip_prefix("--print-prog-name=")) =>
            {
                query_print_prog = Some(prog.to_string());
            }
            _ if let Some(file) = a
                .strip_prefix("-print-file-name=")
                .or_else(|| a.strip_prefix("--print-file-name=")) =>
            {
                query_print_file = Some(file.to_string());
            }
            _ if let Some(inc) = a
                .strip_prefix("--include=")
                .or_else(|| a.strip_prefix("-include=")) =>
            {
                inv.pre_includes.push(PathBuf::from(inc));
            }
            _ if let Some(dir) = a.strip_prefix("-B") => {
                inv.b_dirs.push(PathBuf::from(dir));
            }
            _ if let Some(dir) = a.strip_prefix("-cxx-isystem") => {
                compiler_args.push("-cxx-isystem".to_string());
                compiler_args.push(dir.to_string());
            }
            _ if let Some(dir) = a.strip_prefix("-L") => {
                inv.search_dirs.push(PathBuf::from(dir));
            }
            _ if let Some(spec) = a.strip_prefix("-l") => {
                inv.ordered_items.push(OrderedDriverItem::Library {
                    spec: spec.to_string(),
                    as_needed: lstate.cur_as_needed,
                    allow_shared: lstate.allow_shared && !inv.static_link,
                    whole_archive: lstate.whole_archive,
                });
            }
            _ if let Some(rp) = a.strip_prefix("-rpath=").or_else(|| a.strip_prefix("--rpath=")) => {
                inv.rpaths.push(rp.to_string());
            }
            _ if let Some(sn) = a.strip_prefix("-soname=").or_else(|| a.strip_prefix("--soname=")) => {
                inv.soname = Some(sn.to_string());
            }
            _ if let Some(dl) = a
                .strip_prefix("--dynamic-linker=")
                .or_else(|| a.strip_prefix("-dynamic-linker=")) =>
            {
                inv.dynamic_linker = Some(dl.to_string());
            }
            _ if let Some(sr) = a.strip_prefix("--sysroot=") => {
                inv.sysroot = Some(PathBuf::from(sr));
            }
            _ if let Some(vs) = a.strip_prefix("--version-script=") => {
                inv.version_script = Some(PathBuf::from(vs));
            }
            _ if let Some(dl) = a.strip_prefix("--dynamic-list=") => {
                inv.dynamic_list = Some(PathBuf::from(dl));
            }
            _ if let Some(rs) = a.strip_prefix("--retain-symbols-file=") => {
                inv.retain_symbols_file = Some(PathBuf::from(rs));
            }
            _ if let Some(lang) = a.strip_prefix("-x") => {
                cur_x_lang = (lang != "none").then_some(lang.to_string());
                compiler_args.push(a.to_string());
            }
            _ if a.starts_with('-') && a != "-" => {
                compiler_args.push(a.to_string());
            }
            _ => {
                let p = PathBuf::from(a);
                let resolved_kind = classify_input_path(&p, cur_x_lang.as_deref(), persona)
                    .or_else(|| {
                        if a == "-" {
                            let has_preproc_only = full_args
                                .iter()
                                .take_while(|arg| arg.as_str() != "--")
                                .any(|arg| {
                                    matches!(arg.as_str(), "-E" | "--preprocess" | "-M" | "-MM")
                                });
                            if has_preproc_only {
                                return Some(if persona.is_cxx_driver() {
                                    SourceInputKind::Cxx
                                } else {
                                    SourceInputKind::C
                                });
                            }
                        }
                        None
                    });
                if a == "-" && resolved_kind.is_none() {
                    return Err(
                        "-E or -x required when input is from standard input".to_string()
                    );
                }
                if let Some(sk) = resolved_kind {
                    inv.ordered_items.push(OrderedDriverItem::Source {
                        path: p,
                        kind: sk,
                        explicit_lang: cur_x_lang.clone(),
                    });
                } else {
                    inv.ordered_items.push(OrderedDriverItem::ExternalObject {
                        path: p,
                        as_needed: lstate.cur_as_needed,
                        whole_archive: lstate.whole_archive,
                    });
                }
                compiler_args.push(a.to_string());
            }
        }

        i += 1;
    }
    flush_wl(&mut pending_wl_tokens, &mut inv, &mut lstate)?;

    if !wrapper_active {
        let after_ld = parse_shell_words_str(env.nix_ldflags.as_deref());
        ingest_linker_tokens(&after_ld, &mut inv, &mut lstate, true)?;
    }

    let mut parsed = parse_cli_as(persona, &compiler_args).map_err(|e| e.to_string())?;
    if parsed.nvcc_phase == gpucc_driver::NvccPhase::Ptx {
        parsed.target = CliTargetArch::Nvptx64;
    }

    // Harvest any `-Xcompiler` / `-Xlinker` flags unpacked by `parse_cli_as` (e.g. `nvcc -Xcompiler -fPIC`).
    if !parsed.host_linker_args.is_empty() {
        ingest_linker_tokens(&parsed.host_linker_args, &mut inv, &mut lstate, true)?;
    }
    for harg in &parsed.host_compiler_args {
        match harg.as_str() {
            "-fPIC" | "-fpic" | "-fPIE" | "-fpie" => inv.pic_override = Some(true),
            "-fno-PIC" | "-fno-pic" => inv.pic_override = Some(false),
            "-shared" => inv.shared = true,
            "-pie" => inv.pie_override = Some(true),
            "-no-pie" | "-fno-pie" => inv.pie_override = Some(false),
            "-static" => inv.static_link = true,
            "-pthread" => inv.pthread = true,
            _ => {}
        }
    }

    // Handle build-system query flags!
    if query_dumpmachine {
        return Ok(Err(DriverEarlyOutcome::PrintStdout(format!(
            "{}\n",
            target_gnu_triple(parsed.target)
        ))));
    }
    if query_dumpversion {
        return Ok(Err(DriverEarlyOutcome::PrintStdout(format!(
            "{COMPAT_GCC_VERSION}\n"
        ))));
    }
    if let Some(prog) = query_print_prog {
        let answer = find_toolchain_prog(&prog, &inv.b_dirs)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or(prog);
        return Ok(Err(DriverEarlyOutcome::PrintStdout(format!("{answer}\n"))));
    }
    if let Some(file) = query_print_file {
        let dirs = discover_crt_and_lib_dirs(parsed.target, &inv.b_dirs, &inv.search_dirs);
        let answer = find_toolchain_file(&file, parsed.target, &dirs)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or(file);
        return Ok(Err(DriverEarlyOutcome::PrintStdout(format!("{answer}\n"))));
    }
    if query_print_multiarch {
        return Ok(Err(DriverEarlyOutcome::PrintStdout(format!(
            "{}\n",
            target_multiarch(parsed.target)
        ))));
    }
    if query_print_search_dirs {
        let install_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "/bin".to_string());
        let lib_dirs = discover_crt_and_lib_dirs(parsed.target, &inv.b_dirs, &inv.search_dirs);
        let libs_joined = lib_dirs
            .iter()
            .map(|d| d.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join(":");
        return Ok(Err(DriverEarlyOutcome::PrintStdout(format!(
            "install: {install_dir}/\nprograms: ={install_dir}\nlibraries: ={libs_joined}\n"
        ))));
    }
    if parsed.print_version {
        return Ok(Err(DriverEarlyOutcome::PrintStdout(
            format_host_version_stdout(parsed.persona, &inv.prog_name, parsed.target),
        )));
    }

    // `-v` / `--verbose`:
    // - Under `nvcc` persona with no inputs or `__cmake_determine_cuda`: print `#$ ...` preamble!
    // - Under host C/C++ persona with no inputs: print GCC/Clang `Target:` + `Thread model: posix` banner and exit 0!
    // - With real inputs: print banner/trace to `stderr` AND continue compiling/linking!
    let is_cmake_nvcc_dummy = parsed.persona.is_nvcc()
        && inv.ordered_items.len() == 1
        && matches!(
            &inv.ordered_items[0],
            OrderedDriverItem::ExternalObject { path, .. }
                if path == Path::new("__cmake_determine_cuda")
        );

    if parsed.verbose {
        if parsed.persona.is_nvcc() {
            let layout = build_nvcc_toolkit_layout_with_env(parsed.target, env);
            if inv.ordered_items.is_empty() || is_cmake_nvcc_dummy {
                return Ok(Err(DriverEarlyOutcome::PrintStderr(
                    format_nvcc_verbose_preamble(&layout),
                )));
            }
            let first_src = inv
                .ordered_items
                .iter()
                .find_map(|item| match item {
                    OrderedDriverItem::Source { path, .. } => {
                        Some(path.to_string_lossy().into_owned())
                    }
                    _ => None,
                })
                .unwrap_or_else(|| "input.cu".to_string());
            let sm = parsed
                .gencode_specs
                .first()
                .map(|g| g.sm_number)
                .unwrap_or(NVCC_PERSONA_DEFAULT_SM);
            let job = NvccVerboseJob {
                source: first_src,
                keep_dir: parsed
                    .keep_dir
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                output: parsed
                    .output
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "a.out".to_string()),
                sm_number: sm,
                version: NVCC_PERSONA_VERSION,
            };
            inv.verbose_banner = Some(format_nvcc_verbose_trace(&layout, &job));
        } else {
            let banner = format_host_verbose_stderr(parsed.persona, &inv.prog_name, parsed.target);
            if inv.ordered_items.is_empty() {
                return Ok(Err(DriverEarlyOutcome::PrintStderr(banner)));
            }
            inv.verbose_banner = Some(banner);
        }
    }

    inv.parsed = parsed;
    Ok(Ok(inv))
}

/// Build the per-TU [`PreprocConfig`] wiring all CLI tiers, `-std=` dialect macros, target/CUDA
/// predefs, `-fPIC`/`-fPIE`, `-pthread`, `GPUCC_SYSTEM_INCLUDES`, `C_INCLUDE_PATH`, and
/// `CPLUS_INCLUDE_PATH`.
pub fn build_tu_preproc_config(
    inv: &NgDriverInvocation,
    source_path: &Path,
    kind: SourceInputKind,
    per_input_lang: Option<&str>,
    sm_number: u32,
    effective_pic: bool,
) -> PreprocConfig {
    let env = DriverEnv::from_process_env();
    build_tu_preproc_config_in_cwd(
        inv,
        &env,
        None,
        source_path,
        kind,
        per_input_lang,
        sm_number,
        effective_pic,
    )
    .0
}

/// Build the per-TU [`PreprocConfig`] against an explicit [`DriverEnv`] and optional `cwd`,
/// resolving relative include/pre-include paths against `cwd` without mutating process-global
/// working directory and returning a [`CwdPathMapper`] to restore exact CLI-relative depfile paths.
#[allow(clippy::too_many_arguments)]
pub fn build_tu_preproc_config_in_cwd(
    inv: &NgDriverInvocation,
    env: &DriverEnv,
    cwd: Option<&Path>,
    source_path: &Path,
    kind: SourceInputKind,
    per_input_lang: Option<&str>,
    sm_number: u32,
    effective_pic: bool,
) -> (PreprocConfig, CwdPathMapper) {
    let parsed = &inv.parsed;
    let pp_target = match parsed.target {
        CliTargetArch::AArch64 => PreprocTarget::AArch64Linux,
        CliTargetArch::X86_64 => PreprocTarget::X86_64Linux,
        CliTargetArch::Nvptx64 => PreprocTarget::Nvptx64 { sm_arch: sm_number },
        CliTargetArch::Spirv64 => PreprocTarget::host_linux(),
    };

    // Resolve effective dialect (`LanguageStandard`) for this input.
    let eff_std = resolve_effective_standard(parsed, source_path, kind, per_input_lang);
    let pp_lang = match kind {
        SourceInputKind::Cuda | SourceInputKind::PreprocessedCuda => {
            if parsed.target == CliTargetArch::Nvptx64 {
                LangMode::CudaDevice { sm_arch: sm_number }
            } else {
                LangMode::CudaHost { sm_arch: sm_number }
            }
        }
        SourceInputKind::Cxx | SourceInputKind::PreprocessedCxx => {
            if eff_std.is_some_and(|s| s >= LanguageStandard::Cxx20) {
                LangMode::Cxx20
            } else {
                LangMode::Cxx17
            }
        }
        _ => LangMode::C11,
    };

    let mut cfg = PreprocConfig::from_driver_command(parsed, pp_target, pp_lang)
        .with_cuda_version(
            NVCC_PERSONA_VERSION.major,
            NVCC_PERSONA_VERSION.minor,
            NVCC_PERSONA_VERSION.build,
        );

    if let Some(std_sel) = eff_std {
        cfg.gnu_extensions = std_sel.has_gnu_extensions();
    }
    if inv.nostdinc {
        cfg.nostdinc = true;
    }
    if inv.nobuiltininc {
        cfg.nobuiltininc = true;
    }
    if inv.nostdlibinc || parsed.freestanding {
        cfg = cfg.with_nostdlibinc();
    }
    cfg.pre_includes.extend(inv.pre_includes.iter().cloned());

    // Environment include paths (`CPLUS_INCLUDE_PATH` for C++/CUDA, `C_INCLUDE_PATH` for C/C++/Asm).
    // Under `--freestanding` or `-nostdlibinc`, host standard library directories stay cleared
    // while clean-room compiler builtin resource headers (`<stddef.h>`, `<stdint.h>`,
    // `<arm_neon.h>`, `<immintrin.h>`, ...) remain available unless `-nostdinc`/`-nobuiltininc`.
    if !cfg.nostdinc && !inv.nostdlibinc && !parsed.freestanding {
        if pp_lang.is_cxx() && !inv.nostdincxx {
            for d in split_colon_paths_str(env.cplus_include_path.as_deref()) {
                cfg.system_dirs.push(d);
            }
        }
        for d in split_colon_paths_str(env.c_include_path.as_deref()) {
            cfg.system_dirs.push(d);
        }

        // Hermetic Nix wrapper system include overrides (`GPUCC_CXX_SYSTEM_INCLUDES` + `GPUCC_SYSTEM_INCLUDES`).
        let nix_c_sys = split_colon_paths_str(env.gpucc_system_includes.as_deref());
        let nix_cxx_sys = split_colon_paths_str(env.gpucc_cxx_system_includes.as_deref());
        if !nix_c_sys.is_empty() || !nix_cxx_sys.is_empty() {
            let mut builtins = Vec::new();
            if pp_lang.is_cxx() && !inv.nostdincxx {
                builtins.extend(nix_cxx_sys);
            }
            builtins.extend(nix_c_sys);
            cfg.builtin_system_dirs = builtins;
        } else if inv.nostdincxx && pp_lang.is_cxx() {
            // Omit C++ stdlib dirs while keeping C system dirs.
            cfg.builtin_system_dirs = default_builtin_system_dirs(pp_target, LangMode::C11);
        }
    }

    let mut mapper = CwdPathMapper::default();
    if let Some(base) = cwd {
        if source_path.is_relative() {
            mapper.base_dir = Some(base.to_path_buf());
        }
        let mut resolve_dirs = |dirs: &mut Vec<PathBuf>| {
            for d in dirs.iter_mut() {
                if d.is_relative() {
                    let orig = d.clone();
                    let abs = join_cwd_preserving_curdir(base, &orig);
                    if orig == Path::new(".") {
                        mapper.dot_dir_mappings.push((abs.clone(), orig));
                    } else {
                        mapper.rel_dir_mappings.push((abs.clone(), orig));
                    }
                    *d = abs;
                } else {
                    mapper.explicit_abs_dirs.push(d.clone());
                }
            }
        };
        resolve_dirs(&mut cfg.quote_dirs);
        resolve_dirs(&mut cfg.include_dirs);
        resolve_dirs(&mut cfg.system_dirs);
        resolve_dirs(&mut cfg.builtin_system_dirs);
        resolve_dirs(&mut cfg.after_dirs);

        // GCC `-include <file>` searches the compiler's working directory FIRST; if `<cwd>/<file>`
        // does not exist, leave `<file>` relative so `Preprocessor` searches `-iquote` -> `-I` ->
        // `-isystem` -> builtin -> `-idirafter`!
        for p in &mut cfg.pre_includes {
            if p.is_relative() {
                let orig = p.clone();
                let abs = join_cwd_preserving_curdir(base, &orig);
                if abs.is_file() {
                    mapper.rel_pre_includes.push((abs.clone(), orig));
                    *p = abs;
                }
            }
        }
    } else if source_path
        .parent()
        .is_some_and(|parent| !parent.as_os_str().is_empty())
        && let Ok(proc_cwd) = std::env::current_dir()
    {
        // Standalone parity when compiling `sub/foo.c` with `-include rel_pre.h` located in `.`:
        // resolve `rel_pre.h` against process `cwd` before `Preprocessor` checks `sub/`.
        for p in &mut cfg.pre_includes {
            if p.is_relative() && p.is_file() {
                let orig = p.clone();
                let abs = join_cwd_preserving_curdir(&proc_cwd, &orig);
                mapper.rel_pre_includes.push((abs.clone(), orig));
                *p = abs;
            }
        }
    }

    // Prepend C11 `__DATE__` / `__TIME__` / `__TIMESTAMP__` (`SOURCE_DATE_EPOCH`-aware per client),
    // language-standard, assembler, PIC/PIE, char-signedness, and `-pthread` predefs BEFORE user
    // CLI `-D`/`-U` directives so explicit user `-D`/`-U` always win!
    let user_macros = std::mem::take(&mut cfg.cli_macros);
    let (date_lit, time_lit, ts_lit) =
        format_c_date_time_macros(env.source_date_epoch.as_deref());
    cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
        name: "__DATE__".to_string(),
        value: date_lit,
    });
    cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
        name: "__TIME__".to_string(),
        value: time_lit,
    });
    cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
        name: "__TIMESTAMP__".to_string(),
        value: ts_lit,
    });
    if kind == SourceInputKind::AsmWithCpp {
        cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
            name: "__ASSEMBLER__".to_string(),
            value: "1".to_string(),
        });
    }
    if let Some(std_sel) = eff_std {
        match std_sel.family() {
            LanguageFamily::C => {
                if let Some(ver) = std_sel.stdc_version_macro() {
                    cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
                        name: "__STDC_VERSION__".to_string(),
                        value: ver.to_string(),
                    });
                } else {
                    cfg.cli_macros
                        .push(CliMacroOp::Undef("__STDC_VERSION__".to_string()));
                }
            }
            LanguageFamily::Cxx => {
                if let Some(ver) = std_sel.cplusplus_macro() {
                    cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
                        name: "__cplusplus".to_string(),
                        value: ver.to_string(),
                    });
                }
            }
        }
    }
    // Under `nvcc` persona, CMake identifies `NVIDIA` via `__NVCC__` + `__CUDACC_VER_*__`.
    if parsed.persona.is_nvcc() && !pp_lang.is_cuda() {
        for (k, v) in NVCC_PERSONA_VERSION.predefined_macros() {
            cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
                name: k.to_string(),
                value: v,
            });
        }
    }
    if effective_pic {
        cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
            name: "__PIC__".to_string(),
            value: "2".to_string(),
        });
        cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
            name: "__pic__".to_string(),
            value: "2".to_string(),
        });
        if inv.pie_override == Some(true) {
            cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
                name: "__PIE__".to_string(),
                value: "2".to_string(),
            });
            cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
                name: "__pie__".to_string(),
                value: "2".to_string(),
            });
        }
    }
    if let Some(char_unsigned) = inv.char_unsigned_override {
        if char_unsigned {
            cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
                name: "__CHAR_UNSIGNED__".to_string(),
                value: "1".to_string(),
            });
        } else {
            cfg.cli_macros
                .push(CliMacroOp::Undef("__CHAR_UNSIGNED__".to_string()));
        }
    }
    if inv.pthread {
        cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
            name: "_REENTRANT".to_string(),
            value: "1".to_string(),
        });
    }
    cfg.cli_macros.extend(user_macros);

    (cfg, mapper)
}

/// Format C11 `__DATE__`, `__TIME__`, and GNU `__TIMESTAMP__` string literal macro values in UTC
/// from `SOURCE_DATE_EPOCH` (if set and valid non-negative integer seconds) or current wall UTC.
pub fn format_c_date_time_macros(source_date_epoch: Option<&str>) -> (String, String, String) {
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    const WEEKDAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

    let epoch_secs = source_date_epoch
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        });

    let secs_of_day = epoch_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let min = (secs_of_day % 3_600) / 60;
    let sec = secs_of_day % 60;

    let days = (epoch_secs / 86_400) as i64;
    let wday = WEEKDAYS[(4 + days).rem_euclid(7) as usize];

    // Howard Hinnant `civil_from_days` proleptic Gregorian UTC conversion.
    let z = days + 719_468;
    let era = (if z >= 0 { z } else { z - 146_096 }) / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);
    let mon_str = MONTHS[(month as usize - 1).min(11)];

    let date_lit = format!("\"{mon_str} {day:2} {year:04}\"");
    let time_lit = format!("\"{hour:02}:{min:02}:{sec:02}\"");
    let ts_lit = format!("\"{wday} {mon_str} {day:2} {hour:02}:{min:02}:{sec:02} {year:04}\"");
    (date_lit, time_lit, ts_lit)
}

pub fn resolve_effective_standard(
    parsed: &ParsedCommand,
    source_path: &Path,
    kind: SourceInputKind,
    per_input_lang: Option<&str>,
) -> Option<LanguageStandard> {
    if per_input_lang.is_some() {
        let mut tmp = parsed.clone();
        tmp.explicit_language = per_input_lang.map(String::from);
        if let Some(s) = tmp.effective_language_standard(source_path) {
            return Some(s);
        }
    }
    if let Some(s) = parsed.effective_language_standard(source_path) {
        return Some(s);
    }
    match kind {
        SourceInputKind::Cuda | SourceInputKind::PreprocessedCuda => Some(LanguageStandard::Cxx17),
        SourceInputKind::Cxx | SourceInputKind::PreprocessedCxx => Some(LanguageStandard::GnuCxx17),
        SourceInputKind::C | SourceInputKind::PreprocessedC | SourceInputKind::AsmWithCpp => {
            Some(LanguageStandard::Gnu23)
        }
        SourceInputKind::AsmRaw => None,
    }
}

/// Convert a plain [`ParsedCommand`] (from callers using [`crate::NgBuildOptions`] directly) into
/// an [`NgDriverInvocation`] so `execute_build` and `run_driver_argv` share a single pipeline!
pub fn invocation_from_legacy_options(opts: &crate::NgBuildOptions) -> NgDriverInvocation {
    let mut ordered_items = Vec::with_capacity(opts.parsed.inputs.len());
    for p in &opts.parsed.inputs {
        if let Some(sk) = classify_input_path(
            p,
            opts.parsed.explicit_language.as_deref(),
            opts.parsed.persona,
        ) {
            ordered_items.push(OrderedDriverItem::Source {
                path: p.clone(),
                kind: sk,
                explicit_lang: opts.parsed.explicit_language.clone(),
            });
        } else {
            ordered_items.push(OrderedDriverItem::ExternalObject {
                path: p.clone(),
                as_needed: None,
                whole_archive: false,
            });
        }
    }

    let mut inv = NgDriverInvocation {
        prog_name: opts.parsed.persona.canonical_name().to_string(),
        parsed: opts.parsed.clone(),
        gc_sections: opts.gc_sections,
        icf: opts.icf,
        merge_strings: opts.merge_strings,
        entry_symbol: opts.entry_symbol.clone(),
        explicit_entry: opts.entry_symbol != gpucc_ld::DEFAULT_ENTRY_SYMBOL,
        ptxas_bin: opts.ptxas_bin.clone(),
        use_vulkan_lex_prescan: opts.use_vulkan_lex_prescan,
        print_stats: opts.print_stats,
        syntax_only: false,
        nostdinc: false,
        nostdincxx: false,
        nobuiltininc: false,
        nostdlibinc: opts.parsed.freestanding,
        pre_includes: Vec::new(),
        pic_override: None,
        char_unsigned_override: None,
        pthread: false,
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
        eh_frame_hdr_override: None,
        exclude_libs: Vec::new(),
        export_dynamic: false,
        symbolic: SymbolicMode::None,
        build_id: BuildIdStyle::None,
        default_as_needed: false,
        ordered_items,
        verbose_banner: None,
        expanded_cli_args: Vec::new(),
    };

    // Also harvest any `-L` / `-l` / `-Wl,` / `-fPIC` forwarded through `host_compiler_args` / `host_linker_args`.
    let mut lstate = LinkerStreamState::new();
    if !opts.parsed.host_linker_args.is_empty() {
        let _ = ingest_linker_tokens(&opts.parsed.host_linker_args, &mut inv, &mut lstate, true);
    }
    for harg in &opts.parsed.host_compiler_args {
        match harg.as_str() {
            "-fPIC" | "-fpic" | "-fPIE" | "-fpie" => inv.pic_override = Some(true),
            "-fno-PIC" | "-fno-pic" => inv.pic_override = Some(false),
            "-shared" => inv.shared = true,
            "-pie" => inv.pie_override = Some(true),
            "-no-pie" | "-fno-pie" => inv.pie_override = Some(false),
            "-static" => inv.static_link = true,
            _ => {}
        }
    }

    // Apply `$NIX_CFLAGS_COMPILE` include paths if not already present.
    if !nix_cc_wrapper_already_active() && !opts.parsed.freestanding {
        let env = DriverEnv::from_process_env();
        for raw_flags in [
            env.nix_cflags_compile_before.as_deref(),
            env.nix_cflags_compile.as_deref(),
        ] {
            let toks = parse_shell_words_str(raw_flags);
            let mut k = 0usize;
            while k < toks.len() {
                match toks[k].as_str() {
                    "-I" if k + 1 < toks.len() => {
                        inv.parsed.include_dirs.push(IncludeDir {
                            tier: IncludeTier::Include,
                            path: PathBuf::from(&toks[k + 1]),
                        });
                        k += 1;
                    }
                    "-isystem" | "-cxx-isystem" if k + 1 < toks.len() => {
                        inv.parsed.include_dirs.push(IncludeDir {
                            tier: IncludeTier::Isystem,
                            path: PathBuf::from(&toks[k + 1]),
                        });
                        k += 1;
                    }
                    "-idirafter" if k + 1 < toks.len() => {
                        inv.parsed.include_dirs.push(IncludeDir {
                            tier: IncludeTier::Idirafter,
                            path: PathBuf::from(&toks[k + 1]),
                        });
                        k += 1;
                    }
                    "-B" if k + 1 < toks.len() => {
                        inv.b_dirs.push(PathBuf::from(&toks[k + 1]));
                        k += 1;
                    }
                    s if s.starts_with("-B") && s.len() > 2 => {
                        inv.b_dirs.push(PathBuf::from(&s[2..]));
                    }
                    _ => {}
                }
                k += 1;
            }
        }
        let after_ld = parse_shell_words_str(env.nix_ldflags.as_deref());
        let _ = ingest_linker_tokens(&after_ld, &mut inv, &mut lstate, true);
    }

    inv
}

/// Resolved hosted or freestanding linker plan ready for `gpucc_ld::link_input_specs_named`.
#[derive(Debug)]
pub struct ResolvedLinkPlan {
    pub config: LinkerConfig,
    pub allow_shared_inputs: bool,
    pub prologue_crt_files: Vec<PathBuf>,
    pub epilogue_crt_files: Vec<PathBuf>,
    pub default_tail_libs: Vec<(PathBuf, Option<bool>)>,
    pub needs_weak_cudart_stub: bool,
}

/// Record `/nix/store/...` library directories into `rpaths` (mirroring Nixpkgs `ld-wrapper` so
/// in-process `gpucc-ld` dynamic binaries run hermetically inside pure Nix sandboxes!).
pub fn record_nix_store_rpath_for_lib(lib_path: &Path, rpaths: &mut Vec<String>) {
    if nix_dont_set_rpath() {
        return;
    }
    let nix_store = std::env::var("NIX_STORE").unwrap_or_else(|_| "/nix/store".to_string());
    let mut push_unique = |dir: &Path| {
        let s = dir.to_string_lossy();
        if s.starts_with(&nix_store) && !rpaths.iter().any(|existing| existing == s.as_ref()) {
            rpaths.push(s.into_owned());
        }
    };

    if let Some(parent) = lib_path.parent() {
        push_unique(parent);
    }
    if let Ok(canon) = fs::canonicalize(lib_path)
        && let Some(cparent) = canon.parent()
    {
        push_unique(cparent);
    }
}

/// Build the complete [`LinkerConfig`], CRT prologue/epilogue list, and default runtime library
/// list for a hosted or `--freestanding` link.
pub fn build_link_plan(
    inv: &NgDriverInvocation,
    has_cxx_tu: bool,
    has_cuda_registration: bool,
    has_cuda_launches: bool,
) -> Result<ResolvedLinkPlan, String> {
    let target = inv.parsed.target;

    // 1. Determine output kind & shared-library search policy.
    let (output_kind, allow_shared_inputs) = if inv.parsed.freestanding {
        if inv.shared {
            (OutputKind::SharedLib, true)
        } else if inv.pie_override == Some(true) {
            (OutputKind::PieExec, true)
        } else {
            (OutputKind::StaticExec, !inv.static_link)
        }
    } else if inv.shared {
        (OutputKind::SharedLib, true)
    } else if inv.static_link {
        (OutputKind::StaticExec, false)
    } else if inv.pie_override == Some(true) {
        (OutputKind::PieExec, true)
    } else {
        (OutputKind::DynamicExec, true)
    };

    // 2. Assemble search directories (`-L`, `-B`, `GPUCC_CRT_DIR`, `GPUCC_LIB_DIRS`, `LIBRARY_PATH`, FHS).
    let all_search_dirs = discover_crt_and_lib_dirs(target, &inv.b_dirs, &inv.search_dirs);
    let mut search_dirs = inv.search_dirs.clone();
    for d in &all_search_dirs {
        if !search_dirs.contains(d) {
            search_dirs.push(d.clone());
        }
    }

    // 3. Resolve `PT_INTERP` dynamic linker for hosted dynamic/PIE executables.
    let mut dynamic_linker = inv.dynamic_linker.clone();
    if dynamic_linker.is_none()
        && !inv.parsed.freestanding
        && matches!(output_kind, OutputKind::DynamicExec | OutputKind::PieExec)
    {
        if let Some(env_dl) = std::env::var_os("GPUCC_DYNAMIC_LINKER")
            .filter(|v| !v.is_empty())
            .map(|v| v.to_string_lossy().into_owned())
        {
            dynamic_linker = Some(env_dl);
        } else {
            // Check `NIX_DYNAMIC_LINKER` / `NIX_DYNAMIC_LINKER_<triple>`
            let triple_env = format!(
                "NIX_DYNAMIC_LINKER_{}",
                target_gnu_triple(target).replace('-', "_")
            );
            if let Some(ndl) = std::env::var_os(&triple_env)
                .or_else(|| std::env::var_os("NIX_DYNAMIC_LINKER"))
                .filter(|v| !v.is_empty())
            {
                dynamic_linker = Some(ndl.to_string_lossy().into_owned());
            } else {
                let interp_name = match target {
                    CliTargetArch::AArch64 => "ld-linux-aarch64.so.1",
                    _ => "ld-linux-x86-64.so.2",
                };
                if let Some(found_interp) = find_toolchain_file(interp_name, target, &all_search_dirs)
                {
                    dynamic_linker = Some(found_interp.to_string_lossy().into_owned());
                }
            }
        }
    }

    // 4. Discover CRT prologue (`Scrt1.o` / `crt1.o`, `crti.o`, `crtbeginS.o` / `crtbegin.o`) &
    //    epilogue (`crtendS.o` / `crtend.o`, `crtn.o`) unless `--freestanding`, `-nostdlib`, or `-nostartfiles`.
    let mut prologue_crt_files = Vec::new();
    let mut epilogue_crt_files = Vec::new();

    if !inv.parsed.freestanding && !inv.nostdlib && !inv.nostartfiles {
        match output_kind {
            OutputKind::SharedLib => {
                if let Some(crti) = find_toolchain_file("crti.o", target, &all_search_dirs) {
                    prologue_crt_files.push(crti);
                }
                if let Some(crtbegin) = find_toolchain_file("crtbeginS.o", target, &all_search_dirs)
                    .or_else(|| find_toolchain_file("crtbegin.o", target, &all_search_dirs))
                {
                    prologue_crt_files.push(crtbegin);
                }
                if let Some(crtend) = find_toolchain_file("crtendS.o", target, &all_search_dirs)
                    .or_else(|| find_toolchain_file("crtend.o", target, &all_search_dirs))
                {
                    epilogue_crt_files.push(crtend);
                }
                if let Some(crtn) = find_toolchain_file("crtn.o", target, &all_search_dirs) {
                    epilogue_crt_files.push(crtn);
                }
            }
            OutputKind::PieExec => {
                let crt1 = find_toolchain_file("Scrt1.o", target, &all_search_dirs)
                    .or_else(|| find_toolchain_file("crt1.o", target, &all_search_dirs))
                    .ok_or_else(|| {
                        format!(
                            "cannot find `Scrt1.o` or `crt1.o` for `{}` hosted PIE link (searched {:?})",
                            target_gnu_triple(target),
                            all_search_dirs
                        )
                    })?;
                prologue_crt_files.push(crt1);
                if let Some(crti) = find_toolchain_file("crti.o", target, &all_search_dirs) {
                    prologue_crt_files.push(crti);
                }
                if let Some(crtbegin) = find_toolchain_file("crtbeginS.o", target, &all_search_dirs)
                    .or_else(|| find_toolchain_file("crtbegin.o", target, &all_search_dirs))
                {
                    prologue_crt_files.push(crtbegin);
                }
                if let Some(crtend) = find_toolchain_file("crtendS.o", target, &all_search_dirs)
                    .or_else(|| find_toolchain_file("crtend.o", target, &all_search_dirs))
                {
                    epilogue_crt_files.push(crtend);
                }
                if let Some(crtn) = find_toolchain_file("crtn.o", target, &all_search_dirs) {
                    epilogue_crt_files.push(crtn);
                }
            }
            OutputKind::DynamicExec | OutputKind::StaticExec => {
                let crt1 = find_toolchain_file("crt1.o", target, &all_search_dirs)
                    .or_else(|| find_toolchain_file("Scrt1.o", target, &all_search_dirs))
                    .ok_or_else(|| {
                        format!(
                            "cannot find `crt1.o` for `{}` hosted link (searched {:?}; pass `--freestanding` or `-nostdlib` for freestanding builds)",
                            target_gnu_triple(target),
                            all_search_dirs
                        )
                    })?;
                prologue_crt_files.push(crt1);
                if let Some(crti) = find_toolchain_file("crti.o", target, &all_search_dirs) {
                    prologue_crt_files.push(crti);
                }
                let begin_cand = if output_kind == OutputKind::StaticExec {
                    find_toolchain_file("crtbeginT.o", target, &all_search_dirs)
                        .or_else(|| find_toolchain_file("crtbegin.o", target, &all_search_dirs))
                } else {
                    find_toolchain_file("crtbegin.o", target, &all_search_dirs)
                        .or_else(|| find_toolchain_file("crtbeginS.o", target, &all_search_dirs))
                };
                if let Some(crtbegin) = begin_cand {
                    prologue_crt_files.push(crtbegin);
                }
                if let Some(crtend) = find_toolchain_file("crtend.o", target, &all_search_dirs)
                    .or_else(|| find_toolchain_file("crtendS.o", target, &all_search_dirs))
                {
                    epilogue_crt_files.push(crtend);
                }
                if let Some(crtn) = find_toolchain_file("crtn.o", target, &all_search_dirs) {
                    epilogue_crt_files.push(crtn);
                }
            }
        }
    }

    // 5. Discover default libraries (`-lcudart` if CUDA + in `-L`, `-lstdc++ -lm` for C++,
    //    `--as-needed -lgcc_s --no-as-needed`, `-lc`) unless `--freestanding`, `-nostdlib`, or `-nodefaultlibs`.
    let mut default_tail_libs: Vec<(PathBuf, Option<bool>)> = Vec::new();
    let mut rpaths = inv.rpaths.clone();
    let mut needs_weak_cudart_stub = false;

    let explicit_lcudart = inv.ordered_items.iter().any(|it| {
        matches!(it, OrderedDriverItem::Library { spec, .. } if spec.starts_with("cudart"))
    });

    let has_cuda_runtime = has_cuda_registration || has_cuda_launches;

    if !inv.parsed.freestanding && !inv.nostdlib && !inv.nodefaultlibs {
        if has_cuda_runtime && !explicit_lcudart {
            if let Ok(cudart_path) =
                resolve_library_in_dirs("cudart", &search_dirs, allow_shared_inputs)
            {
                if allow_shared_inputs {
                    record_nix_store_rpath_for_lib(&cudart_path, &mut rpaths);
                }
                default_tail_libs.push((cudart_path, None));
            } else if output_kind != OutputKind::SharedLib {
                if has_cuda_launches {
                    return Err(
                        "CUDA kernel launch (`<<<...>>>`) requires `libcudart`, which was not found in library search paths; pass `-L<cuda>/lib64 -lcudart`"
                            .to_string(),
                    );
                }
                needs_weak_cudart_stub = true;
            }
        }

        let is_cxx_link = inv.parsed.persona.is_cxx_driver()
            || inv.parsed.persona.is_nvcc()
            || has_cxx_tu;
        if is_cxx_link {
            if let Ok(stdcxx) =
                resolve_library_in_dirs("stdc++", &search_dirs, allow_shared_inputs)
            {
                if allow_shared_inputs {
                    record_nix_store_rpath_for_lib(&stdcxx, &mut rpaths);
                }
                // `--as-needed` ensures clean-room C++17 programs that don't reference `libstdc++`
                // symbols don't acquire an unnecessary `DT_NEEDED`, while programs using `operator new`
                // or libstdc++ symbols link `libstdc++.so.6` automatically!
                default_tail_libs.push((stdcxx, Some(true)));
            }
            if let Ok(libm) = resolve_library_in_dirs("m", &search_dirs, allow_shared_inputs) {
                if allow_shared_inputs {
                    record_nix_store_rpath_for_lib(&libm, &mut rpaths);
                }
                default_tail_libs.push((libm, Some(true)));
            }
        }

        if inv.pthread
            && let Ok(libpthread) =
                resolve_library_in_dirs("pthread", &search_dirs, allow_shared_inputs)
        {
            if allow_shared_inputs {
                record_nix_store_rpath_for_lib(&libpthread, &mut rpaths);
            }
            default_tail_libs.push((libpthread, Some(true)));
        }

        if allow_shared_inputs {
            if let Ok(gcc_s) = resolve_library_in_dirs("gcc_s", &search_dirs, true) {
                record_nix_store_rpath_for_lib(&gcc_s, &mut rpaths);
                default_tail_libs.push((gcc_s, Some(true)));
            }
        } else if let Ok(libgcc) = resolve_library_in_dirs("gcc", &search_dirs, false) {
            default_tail_libs.push((libgcc, None));
        }

        let libc_path = resolve_library_in_dirs("c", &search_dirs, allow_shared_inputs)
            .map_err(|e| format!("failed resolving hosted default `-lc`: {e}"))?;
        if allow_shared_inputs {
            record_nix_store_rpath_for_lib(&libc_path, &mut rpaths);
        }
        default_tail_libs.push((libc_path, None));

        if allow_shared_inputs {
            if let Ok(gcc_s) = resolve_library_in_dirs("gcc_s", &search_dirs, true) {
                default_tail_libs.push((gcc_s, Some(true)));
            }
        } else if let Ok(libgcc) = resolve_library_in_dirs("gcc", &search_dirs, false) {
            default_tail_libs.push((libgcc, None));
        }
    } else if has_cuda_runtime
        && !inv.parsed.freestanding
        && !explicit_lcudart
        && output_kind != OutputKind::SharedLib
    {
        if has_cuda_launches {
            return Err(
                "CUDA kernel launch (`<<<...>>>`) requires `libcudart`, which was not found in library search paths; pass `-L<cuda>/lib64 -lcudart`"
                    .to_string(),
            );
        }
        needs_weak_cudart_stub = true;
    }

    let mut config = LinkerConfig {
        output_kind,
        entry_symbol: inv.entry_symbol.clone(),
        base_addr: inv.base_addr.unwrap_or(gpucc_ld::DEFAULT_BASE_ADDR),
        gc_sections: inv.gc_sections,
        icf: inv.icf,
        merge_strings: inv.merge_strings,
        as_needed: inv.default_as_needed,
        soname: inv.soname.clone(),
        rpaths,
        dynamic_linker,
        search_dirs,
        sysroot: inv.sysroot.clone(),
        veneer_range_bytes: inv
            .veneer_range_bytes
            .unwrap_or(gpucc_ld::DEFAULT_VENEER_RANGE_BYTES),
        fatbin_after_bss: inv.fatbin_after_bss,
        bind_now: inv.bind_now,
        eh_frame_hdr: inv
            .eh_frame_hdr_override
            .unwrap_or(!inv.parsed.freestanding && output_kind != OutputKind::StaticExec),
        exclude_libs: inv.exclude_libs.clone(),
        export_dynamic: inv.export_dynamic,
        symbolic: inv.symbolic,
        build_id: inv.build_id.clone(),
        version_script: None,
        dynamic_list: None,
        retain_symbols: None,
        tls_optimize: inv.tls_optimize,
        ..LinkerConfig::default()
    };

    if let Some(vs) = &inv.version_script {
        config
            .load_version_script(vs)
            .map_err(|e| format!("failed loading `--version-script {}`: {e}", vs.display()))?;
    }
    if let Some(dl) = &inv.dynamic_list {
        config
            .load_dynamic_list(dl)
            .map_err(|e| format!("failed loading `--dynamic-list {}`: {e}", dl.display()))?;
    }
    if let Some(rs) = &inv.retain_symbols_file {
        config
            .load_retain_symbols_file(rs)
            .map_err(|e| format!("failed loading `--retain-symbols-file {}`: {e}", rs.display()))?;
    }

    Ok(ResolvedLinkPlan {
        config,
        allow_shared_inputs,
        prologue_crt_files,
        epilogue_crt_files,
        default_tail_libs,
        needs_weak_cudart_stub,
    })
}

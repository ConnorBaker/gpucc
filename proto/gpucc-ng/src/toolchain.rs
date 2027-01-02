//! Multi-call `gcc`/`g++`/`cc`/`c++`/`clang`/`clang++`/`nvcc`/`gpucc-ng` persona query handlers
//! (`--version`, `-v`, `-dumpmachine`, `-dumpversion`, `-print-*`), hermetic Nix / host CRT &
//! system-header discovery, per-TU [`PreprocConfig`] wiring, and hosted [`LinkerConfig`] planning.
//!
//! All CLI, `@response` / `-optf`, preprocessor-search, depfile, PIC/PIE, language-override,
//! `$NIX_CFLAGS_COMPILE*`, `$NIX_LDFLAGS*`, and positional linker-stream parsing is delegated in
//! a single pass to [`gpucc_driver::parse_driver_command_with_env_and_cwd`].

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use rustc_hash::FxHashSet;

use gpucc_driver::{
    DaemonCliOptions, DriverEnv, DriverParseOutcome, DriverPersona, LanguageFamily,
    LanguageStandard, LinkIcfMode, LinkSymbolicMode, LinkUnresolvedPolicy, NVCC_PERSONA_DEFAULT_SM,
    NVCC_PERSONA_VERSION, NvccToolkitLayout, NvccVerboseJob, NvccVersion, OrderedDriverItem,
    ParsedCommand, SourceInputKind, TargetArch as CliTargetArch, format_nvcc_verbose_preamble,
    format_nvcc_verbose_trace, format_nvcc_version_banner, join_cwd_preserving_curdir,
    parse_driver_command_with_env_and_cwd,
};
use gpucc_ld::{
    BuildIdStyle, IcfMode, LinkerConfig, OutputKind, SymbolicMode, UnresolvedSymbolsPolicy,
    resolve_library_in_dirs,
};
use gpucc_preproc::{
    CliMacroOp, LangMode, PreprocConfig, PreprocTarget, default_builtin_system_dirs,
};

pub const COMPAT_GCC_VERSION: &str = "13.3.0";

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

    pub fn map_dep_includes(
        &self,
        deps: &[gpucc_driver::DepInclude],
    ) -> Vec<gpucc_driver::DepInclude> {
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

/// Resolved unified driver invocation wrapping [`ParsedCommand`] plus validated `gpucc-ld` modes.
#[derive(Debug, Clone)]
pub struct NgDriverInvocation {
    pub parsed: ParsedCommand,
    pub icf: IcfMode,
    pub symbolic: SymbolicMode,
    pub build_id: BuildIdStyle,
    pub verbose_banner: Option<String>,
    pub time_report: bool,
}

fn map_link_icf(icf: LinkIcfMode) -> IcfMode {
    match icf {
        LinkIcfMode::None => IcfMode::None,
        LinkIcfMode::Safe => IcfMode::Safe,
        LinkIcfMode::All => IcfMode::All,
    }
}

fn map_link_symbolic(sym: LinkSymbolicMode) -> SymbolicMode {
    match sym {
        LinkSymbolicMode::None => SymbolicMode::None,
        LinkSymbolicMode::Functions => SymbolicMode::Functions,
        LinkSymbolicMode::All => SymbolicMode::All,
    }
}

fn map_link_unresolved(pol: LinkUnresolvedPolicy) -> UnresolvedSymbolsPolicy {
    match pol {
        LinkUnresolvedPolicy::Default => UnresolvedSymbolsPolicy::Default,
        LinkUnresolvedPolicy::IgnoreAll => UnresolvedSymbolsPolicy::IgnoreAll,
        LinkUnresolvedPolicy::ReportAll => UnresolvedSymbolsPolicy::ReportAll,
        LinkUnresolvedPolicy::IgnoreInObjectFiles => UnresolvedSymbolsPolicy::IgnoreInObjectFiles,
        LinkUnresolvedPolicy::IgnoreInSharedLibs => UnresolvedSymbolsPolicy::IgnoreInSharedLibs,
    }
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

/// Compare GCC version directory names (`13`, `13.3.0`, `16.2.0`) numerically.
fn gcc_version_key(name: &str) -> Option<Vec<u32>> {
    let parts: Option<Vec<u32>> = name.split('.').map(|p| p.parse::<u32>().ok()).collect();
    parts.filter(|v| !v.is_empty())
}

#[inline]
fn is_pp_horiz_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\x0b' | b'\x0c')
}

fn trim_pp_horiz_ws(mut b: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = b.split_first() {
        if is_pp_horiz_ws(first) {
            b = rest;
        } else {
            break;
        }
    }
    b
}

/// Fast single-line byte matcher for `#define CUDART_VERSION <decimal>` or
/// `#define CUDA_VERSION <decimal>` on a Phase 2+3 line-spliced, comment-stripped logical line.
fn parse_clean_version_define_line(clean_line: &[u8], macro_name: &[u8]) -> Option<u32> {
    let s = trim_pp_horiz_ws(clean_line);
    let after_hash = s.strip_prefix(b"#")?;
    let after_hash = trim_pp_horiz_ws(after_hash);
    let after_def = after_hash.strip_prefix(b"define")?;
    if !after_def.first().is_some_and(|&b| is_pp_horiz_ws(b)) {
        return None;
    }
    let after_def = trim_pp_horiz_ws(after_def);
    let after_name = after_def.strip_prefix(macro_name)?;
    if !after_name.first().is_some_and(|&b| is_pp_horiz_ws(b)) {
        return None;
    }
    let val_part = trim_pp_horiz_ws(after_name);
    let digits_len = val_part.iter().take_while(|b| b.is_ascii_digit()).count();
    if digits_len == 0 {
        return None;
    }
    let tail = &val_part[digits_len..];
    if !tail
        .iter()
        .all(|&b| is_pp_horiz_ws(b) || matches!(b, b'\r' | b'\n'))
    {
        return None;
    }
    let ver_str = std::str::from_utf8(&val_part[..digits_len]).ok()?;
    let ver = ver_str.parse::<u32>().ok()?;
    (7_000..100_000).contains(&ver).then_some(ver)
}

/// Stream `path` logical-line-by-logical-line over raw bytes (early-exiting on the first match and
/// tolerating arbitrary non-UTF-8 bytes such as Latin-1 `0xa9` copyright banners), performing C
/// Phase 2 `\`-newline splicing and stateful Phase 3 `/* ... */` + `//` comment stripping before
/// matching `#define <macro_name> <decimal>` (`7_000 <= ver < 100_000`).
fn scan_header_file_version_define(path: &Path, macro_name: &[u8]) -> Option<u32> {
    use std::io::{BufRead, BufReader};
    let file = fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let mut first_read = true;
    let mut in_block_comment = false;
    let mut logical_buf = Vec::with_capacity(256);
    let mut clean_buf = Vec::with_capacity(256);

    loop {
        logical_buf.clear();
        let mut saw_any_bytes = false;
        loop {
            let n = reader.read_until(b'\n', &mut logical_buf).ok()?;
            if n == 0 {
                break;
            }
            saw_any_bytes = true;
            if first_read {
                first_read = false;
                if logical_buf.starts_with(b"\xEF\xBB\xBF") {
                    logical_buf.drain(..3);
                }
            }
            let mut content_end = logical_buf.len();
            if logical_buf.get(content_end.wrapping_sub(1)) == Some(&b'\n') {
                content_end -= 1;
                if logical_buf.get(content_end.wrapping_sub(1)) == Some(&b'\r') {
                    content_end -= 1;
                }
                if content_end > 0
                    && logical_buf[content_end - 1] == b'\\'
                    && logical_buf.len() <= 65_536
                {
                    logical_buf.truncate(content_end - 1);
                    continue;
                }
            }
            break;
        }
        if !saw_any_bytes {
            return None;
        }

        clean_buf.clear();
        let bytes = logical_buf.as_slice();
        let mut i = 0usize;
        while i < bytes.len() {
            if in_block_comment {
                if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    in_block_comment = false;
                    clean_buf.push(b' ');
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            match bytes[i] {
                b'/' if bytes.get(i + 1) == Some(&b'*') => {
                    in_block_comment = true;
                    clean_buf.push(b' ');
                    i += 2;
                }
                b'/' if bytes.get(i + 1) == Some(&b'/') => {
                    clean_buf.push(b' ');
                    break;
                }
                q @ (b'"' | b'\'') => {
                    clean_buf.push(q);
                    i += 1;
                    while i < bytes.len() {
                        let c = bytes[i];
                        clean_buf.push(c);
                        i += 1;
                        if c == b'\\' && i < bytes.len() {
                            clean_buf.push(bytes[i]);
                            i += 1;
                        } else if c == q {
                            break;
                        }
                    }
                }
                other => {
                    clean_buf.push(other);
                    i += 1;
                }
            }
        }

        if let Some(ver) = parse_clean_version_define_line(&clean_buf, macro_name) {
            return Some(ver);
        }
    }
}

/// Discover all ordered CRT & library directories for `target` without shelling out when
/// `-B`, `-L`, `GPUCC_CRT_DIR`, `GPUCC_LIB_DIRS`, `LIBRARY_PATH`, or FHS paths are available.
pub fn discover_crt_and_lib_dirs(
    target: CliTargetArch,
    b_dirs: &[PathBuf],
    l_dirs: &[PathBuf],
) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut seen: FxHashSet<PathBuf> = FxHashSet::default();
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

pub fn format_host_version_stdout(
    persona: DriverPersona,
    prog_name: &str,
    target: CliTargetArch,
) -> String {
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

pub fn format_host_verbose_stderr(
    persona: DriverPersona,
    prog_name: &str,
    target: CliTargetArch,
) -> String {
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
       -fsyntax-only                      Preprocess & check syntax/types via gpucc-fe without codegen\n\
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
       -ftime-report                      Print phase wall times to stderr (or GPUCC_TIME_REPORT=1)\n\
       --stats                            Print compile + zero-copy SealedMemfd link timings\n\
       --daemon                           Start resident warm HeaderCache + Vulkan 1.4 coalescer\n\
       --daemon-stop                      Gracefully stop resident daemon at --daemon-sock / $GPUCC_SOCKET\n"
}

/// Cycle-safe, `MAX_ARGS`-bounded `@response` and `-optf` / `--options-file` expander resolving
/// relative paths against `cwd` when `Some(base)`.
pub fn expand_response_args_in_cwd(
    raw_args: &[String],
    cwd: Option<&Path>,
) -> Result<Vec<String>, String> {
    gpucc_driver::expand_response_args_in_cwd(raw_args, cwd).map_err(|e| e.to_string())
}

/// The unified driver accepts ng-only `-f` switches as inert pass-throughs.
/// Find them in its already-expanded command line, skipping option operands
/// and positional files. Never *remove* anything from the forwarded argv:
/// deleting a value here can turn the next option into an operand on the daemon.
pub(crate) fn driver_options(args: &[String]) -> impl Iterator<Item = (&str, Option<&str>)> {
    let mut args = args.iter().map(String::as_str);
    std::iter::from_fn(move || {
        let arg = args.next()?;
        let operand = match arg {
            "--" => return None,
            "-o" | "--output-file" | "-MF" | "-MT" | "-MQ" | "-x" | "-I" | "-iquote" | "-isystem"
            | "-cxx-isystem" | "-idirafter" | "-include" | "--include" | "-D" | "-U" | "-L" | "-l" | "-B"
            | "--include-path" | "--system-include" | "--define-macro" | "--undefine-macro"
            | "--ptxas" | "-Xassembler" | "-Xcompiler" | "--compiler-options" | "-Xlinker" | "--linker-options"
            | "-Xpreprocessor" | "-Xptxas" | "--ptxas-options" | "-Xfatbin" | "--fatbin-options"
            | "-Xcudafe" | "-Xcicc" | "-Xnvlink" | "--nvlink-options" | "--library-path" | "--library"
            | "-ccbin" | "--compiler-bindir" | "--keep-dir" | "-keep-dir" | "--socket" | "--daemon-sock"
            | "--param" | "-param" | "-isysroot" | "-imacros" | "-aux-info" | "--diag-suppress"
            | "-diag-suppress" | "--diag_suppress" | "-diag_suppress" | "-e" | "-u" | "-T" | "-z"
            | "-rpath" | "--rpath" | "-rpath-link" | "--rpath-link" | "-soname" | "--soname"
            | "--dynamic-linker" | "-dynamic-linker" | "--sysroot" | "--entry" | "-init" | "--init"
            | "-fini" | "--fini" | "--undefined" | "--script" | "--Map" | "--version-script"
            | "--dynamic-list" | "--retain-symbols-file" | "--symbol-ordering-file" | "--exclude-libs"
            | "-target" | "--target" | "-std" | "--std" | "-rdc" | "--relocatable-device-code"
            | "-gencode" | "--generate-code" | "-arch" | "--gpu-architecture" | "--cuda-gpu-arch"
            | "--window-ms" | "--daemon-window-ms" | "--max-batch" | "--daemon-max-batch" | "--threads"
            | "--unresolved-symbols" | "--base-addr" | "--veneer-range" | "-optf" | "--options-file" => args.next(),
            _ => None,
        };
        Some((arg, operand))
    })
    .fuse()
}

pub(crate) fn has_time_report_flag(parsed: &ParsedCommand) -> bool {
    parsed
        .expanded_cli_args
        .iter()
        .any(|arg| arg == "-ftime-report")
        && driver_options(&parsed.expanded_cli_args).any(|(arg, _)| arg == "-ftime-report")
}

fn time_report_requested(parsed: &ParsedCommand) -> bool {
    std::env::var_os("GPUCC_TIME_REPORT").is_some_and(|v| v == "1") || has_time_report_flag(parsed)
}

// Only the contiguous prefix emitted by encode_to_synthetic_args is metadata.
// A dependency target, filename or other operand may start with the same text.
pub(crate) fn split_driver_env(argv: &[String]) -> (Vec<String>, DriverEnv) {
    let end = argv.len().min(1)
        + argv
            .iter()
            .skip(1)
            .take_while(|s| s.starts_with("--__gpucc-env-"))
            .count();
    let (mut args, env) = DriverEnv::strip_from_synthetic_args(&argv[..end]);
    args.extend_from_slice(&argv[end..]);
    (args, env.unwrap_or_else(DriverEnv::from_process_env))
}

/// Parse a full multi-call driver `argv` (including `argv[0]`), returning either an early query
/// outcome or a complete [`NgDriverInvocation`] ready for in-process compilation & linking.
pub fn parse_driver_argv(
    argv: &[String],
) -> Result<Result<NgDriverInvocation, DriverEarlyOutcome>, String> {
    let (clean_argv, env) = split_driver_env(argv);
    parse_driver_argv_with_env_and_cwd(&clean_argv, &env, None)
}

/// Parse `argv` against an explicit [`DriverEnv`] and optional non-global `cwd` using
/// `gpucc-driver`'s unified single-pass CLI parser.
pub fn parse_driver_argv_with_env_and_cwd(
    argv: &[String],
    env: &DriverEnv,
    cwd: Option<&Path>,
) -> Result<Result<NgDriverInvocation, DriverEarlyOutcome>, String> {
    let parsed = match parse_driver_command_with_env_and_cwd(argv, env, cwd)
        .map_err(|e| e.to_string())?
    {
        DriverParseOutcome::ExpandResponseParams(expanded) => {
            return Ok(Err(DriverEarlyOutcome::ExpandResponseParams(expanded)));
        }
        DriverParseOutcome::PrintHelp => {
            return Ok(Err(DriverEarlyOutcome::PrintStdout(
                usage_banner().to_string(),
            )));
        }
        DriverParseOutcome::VulkanProbe => {
            return Ok(Err(DriverEarlyOutcome::VulkanProbe));
        }
        DriverParseOutcome::RunDaemon(opts) => {
            return Ok(Err(DriverEarlyOutcome::RunDaemon(opts)));
        }
        DriverParseOutcome::StopDaemon { socket_path } => {
            return Ok(Err(DriverEarlyOutcome::StopDaemon { socket_path }));
        }
        DriverParseOutcome::Command(cmd) => *cmd,
    };

    let h = &parsed.hosted;
    let build_id = match &h.build_id {
        Some(spec) => BuildIdStyle::parse(spec)?,
        None => BuildIdStyle::None,
    };

    // Handle build-system query flags.
    if h.query_dumpmachine {
        return Ok(Err(DriverEarlyOutcome::PrintStdout(format!(
            "{}\n",
            target_gnu_triple(parsed.target)
        ))));
    }
    if h.query_dumpversion {
        return Ok(Err(DriverEarlyOutcome::PrintStdout(format!(
            "{COMPAT_GCC_VERSION}\n"
        ))));
    }
    if let Some(prog) = &h.query_print_prog_name {
        let answer = find_toolchain_prog(prog, &h.b_dirs)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| prog.clone());
        return Ok(Err(DriverEarlyOutcome::PrintStdout(format!("{answer}\n"))));
    }
    if let Some(file) = &h.query_print_file_name {
        let dirs = discover_crt_and_lib_dirs(parsed.target, &h.b_dirs, &h.search_dirs);
        let answer = find_toolchain_file(file, parsed.target, &dirs)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| file.clone());
        return Ok(Err(DriverEarlyOutcome::PrintStdout(format!("{answer}\n"))));
    }
    if h.query_print_multiarch {
        return Ok(Err(DriverEarlyOutcome::PrintStdout(format!(
            "{}\n",
            target_multiarch(parsed.target)
        ))));
    }
    if h.query_print_search_dirs {
        let install_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "/bin".to_string());
        let lib_dirs = discover_crt_and_lib_dirs(parsed.target, &h.b_dirs, &h.search_dirs);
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
            format_host_version_stdout(parsed.persona, &parsed.prog_name, parsed.target),
        )));
    }

    let is_cmake_nvcc_dummy = parsed.persona.is_nvcc()
        && parsed.ordered_items.len() == 1
        && matches!(
            &parsed.ordered_items[0],
            OrderedDriverItem::ExternalObject { path, .. }
                if path == Path::new("__cmake_determine_cuda")
        );

    let mut verbose_banner = None;
    if parsed.verbose {
        if parsed.persona.is_nvcc() {
            let layout = build_nvcc_toolkit_layout_with_env(parsed.target, env);
            if parsed.ordered_items.is_empty() || is_cmake_nvcc_dummy {
                return Ok(Err(DriverEarlyOutcome::PrintStderr(
                    format_nvcc_verbose_preamble(&layout),
                )));
            }
            let first_src = parsed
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
            verbose_banner = Some(format_nvcc_verbose_trace(&layout, &job));
        } else {
            let banner =
                format_host_verbose_stderr(parsed.persona, &parsed.prog_name, parsed.target);
            if parsed.ordered_items.is_empty() {
                return Ok(Err(DriverEarlyOutcome::PrintStderr(banner)));
            }
            verbose_banner = Some(banner);
        }
    }

    let icf = map_link_icf(h.icf);
    let symbolic = map_link_symbolic(h.symbolic);

    Ok(Ok(NgDriverInvocation {
        time_report: time_report_requested(&parsed),
        parsed,
        icf,
        symbolic,
        build_id,
        verbose_banner,
    }))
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
    let h = &parsed.hosted;
    let pp_target = match parsed.target {
        CliTargetArch::AArch64 => PreprocTarget::AArch64Linux,
        CliTargetArch::X86_64 => PreprocTarget::X86_64Linux,
        CliTargetArch::Nvptx64 => PreprocTarget::Nvptx64 { sm_arch: sm_number },
        CliTargetArch::Spirv64 => PreprocTarget::host_linux(),
    };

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
        _ if matches!(
            eff_std,
            Some(LanguageStandard::C23 | LanguageStandard::Gnu23)
        ) =>
        {
            LangMode::C23
        }
        _ => LangMode::C11,
    };

    let mut cfg = PreprocConfig::from_driver_command(parsed, pp_target, pp_lang).with_cuda_version(
        NVCC_PERSONA_VERSION.major,
        NVCC_PERSONA_VERSION.minor,
        NVCC_PERSONA_VERSION.build,
    );

    if let Some(std_sel) = eff_std {
        cfg.gnu_extensions = std_sel.has_gnu_extensions();
    }
    if h.nostdinc {
        cfg.nostdinc = true;
    }
    if h.nobuiltininc {
        cfg.nobuiltininc = true;
    }
    if h.nostdlibinc || parsed.freestanding {
        cfg = cfg.with_nostdlibinc();
    }
    cfg.pre_includes.extend(h.pre_includes.iter().cloned());

    if !cfg.nostdinc && !h.nostdlibinc && !parsed.freestanding {
        if pp_lang.is_cxx() && !h.nostdincxx {
            for d in split_colon_paths_str(env.cplus_include_path.as_deref()) {
                cfg.system_dirs.push(d);
            }
        }
        for d in split_colon_paths_str(env.c_include_path.as_deref()) {
            cfg.system_dirs.push(d);
        }

        let nix_c_sys = split_colon_paths_str(env.gpucc_system_includes.as_deref());
        let nix_cxx_sys = split_colon_paths_str(env.gpucc_cxx_system_includes.as_deref());
        if !nix_c_sys.is_empty() || !nix_cxx_sys.is_empty() {
            let mut builtins = Vec::new();
            if pp_lang.is_cxx() && !h.nostdincxx {
                builtins.extend(nix_cxx_sys);
            }
            builtins.extend(nix_c_sys);
            cfg.builtin_system_dirs = builtins;
        } else if h.nostdincxx && pp_lang.is_cxx() {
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
        for p in &mut cfg.pre_includes {
            if p.is_relative() && p.is_file() {
                let orig = p.clone();
                let abs = join_cwd_preserving_curdir(&proc_cwd, &orig);
                mapper.rel_pre_includes.push((abs.clone(), orig));
                *p = abs;
            }
        }
    }

    // Auto-detect CUDA toolkit version (`CUDART_VERSION` in `cuda_runtime_api.h`, fallback
    // `CUDA_VERSION` in `cuda.h`) across the finalized include search tiers so CCCL's
    // `_CCCL_CUDACC_EQUAL((CUDART_VERSION / 1000), (CUDART_VERSION % 1000) / 10)` check matches
    // any toolkit release (e.g. Nixpkgs CUDA 13.4 vs default 13.5.37) even when `<cuda/std/...>`
    // is included before `<cuda_runtime.h>`.
    let mut effective_nvcc_version = NVCC_PERSONA_VERSION;
    let mut detected_cudart_version: Option<u32> = None;
    if pp_lang.is_cuda() || parsed.persona.is_nvcc() {
        let builtin_slice: &[PathBuf] = if cfg.nostdinc {
            &[]
        } else {
            &cfg.builtin_system_dirs
        };
        let search_tiers: [&[PathBuf]; 4] = [
            &cfg.include_dirs,
            &cfg.system_dirs,
            builtin_slice,
            &cfg.after_dirs,
        ];
        detected_cudart_version = search_tiers
            .into_iter()
            .flat_map(|tier| tier.iter())
            .find_map(|dir| {
                scan_header_file_version_define(&dir.join("cuda_runtime_api.h"), b"CUDART_VERSION")
            });
        let detected_ver = detected_cudart_version.or_else(|| {
            search_tiers
                .into_iter()
                .flat_map(|tier| tier.iter())
                .find_map(|dir| {
                    scan_header_file_version_define(&dir.join("cuda.h"), b"CUDA_VERSION")
                })
        });
        if let Some(ver) = detected_ver {
            let major = ver / 1000;
            let minor = (ver % 1000) / 10;
            let build = if (major, minor)
                == (NVCC_PERSONA_VERSION.major, NVCC_PERSONA_VERSION.minor)
            {
                NVCC_PERSONA_VERSION.build
            } else {
                ver % 10
            };
            effective_nvcc_version = NvccVersion {
                major,
                minor,
                build,
            };
            cfg = cfg.with_cuda_version(major, minor, build);
        }
    }

    cfg.source_date_epoch = Some(
        env.source_date_epoch
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or_else(|| {
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0)
            }),
    );
    let user_macros = std::mem::take(&mut cfg.cli_macros);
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
    if parsed.persona.is_nvcc() && !pp_lang.is_cuda() {
        for (k, v) in effective_nvcc_version.predefined_macros() {
            cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
                name: k.to_string(),
                value: v,
            });
        }
    }
    if (pp_lang.is_cuda() || parsed.persona.is_nvcc())
        && let Some(ver) = detected_cudart_version
    {
        cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
            name: "CUDART_VERSION".to_string(),
            value: ver.to_string(),
        });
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
        if h.pie_override == Some(true) {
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
    if let Some(char_unsigned) = h.char_unsigned_override {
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
    if h.pthread {
        cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
            name: "_REENTRANT".to_string(),
            value: "1".to_string(),
        });
    }
    cfg.cli_macros.extend(user_macros);

    (cfg, mapper)
}

pub fn resolve_effective_standard(
    parsed: &ParsedCommand,
    source_path: &Path,
    kind: SourceInputKind,
    per_input_lang: Option<&str>,
) -> Option<LanguageStandard> {
    parsed.resolve_input_standard(source_path, kind, per_input_lang)
}

/// Convert a legacy [`crate::NgBuildOptions`] directly into an [`NgDriverInvocation`] so
/// `execute_build` and `run_driver_argv` share one unified pipeline.
pub fn invocation_from_legacy_options(opts: &crate::NgBuildOptions) -> NgDriverInvocation {
    let mut parsed = opts.parsed.clone();
    parsed.prog_name = parsed.persona.canonical_name().to_string();
    parsed.hosted.gc_sections = opts.gc_sections;
    parsed.hosted.merge_strings = opts.merge_strings;
    if opts.entry_symbol != gpucc_ld::DEFAULT_ENTRY_SYMBOL {
        parsed.hosted.entry_symbol = Some(opts.entry_symbol.clone());
    }
    if opts.ptxas_bin.is_some() {
        parsed.hosted.ptxas_bin = opts.ptxas_bin.clone();
    }
    parsed.hosted.use_vulkan_lex_prescan = opts.use_vulkan_lex_prescan;
    parsed.hosted.print_stats = opts.print_stats;
    parsed.hosted.nostdlibinc |= parsed.freestanding;
    parsed.apply_legacy_env_and_forwarded_args(&DriverEnv::from_process_env());

    let build_id = parsed
        .hosted
        .build_id
        .as_deref()
        .and_then(|s| BuildIdStyle::parse(s).ok())
        .unwrap_or(BuildIdStyle::None);
    let symbolic = map_link_symbolic(parsed.hosted.symbolic);

    NgDriverInvocation {
        time_report: time_report_requested(&parsed),
        parsed,
        icf: opts.icf,
        symbolic,
        build_id,
        verbose_banner: None,
    }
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
    let h = &inv.parsed.hosted;

    // 1. Determine output kind & shared-library search policy.
    let (output_kind, allow_shared_inputs) = if inv.parsed.freestanding {
        if h.shared {
            (OutputKind::SharedLib, true)
        } else if h.pie_override == Some(true) {
            (OutputKind::PieExec, true)
        } else {
            (OutputKind::StaticExec, !h.static_link)
        }
    } else if h.shared {
        (OutputKind::SharedLib, true)
    } else if h.static_link {
        (OutputKind::StaticExec, false)
    } else if h.pie_override == Some(true) {
        (OutputKind::PieExec, true)
    } else {
        (OutputKind::DynamicExec, true)
    };

    // 2. Assemble search directories (`-L`, `-B`, `GPUCC_CRT_DIR`, `GPUCC_LIB_DIRS`, `LIBRARY_PATH`, FHS).
    let all_search_dirs = discover_crt_and_lib_dirs(target, &h.b_dirs, &h.search_dirs);
    let mut search_dirs = h.search_dirs.clone();
    for d in &all_search_dirs {
        if !search_dirs.contains(d) {
            search_dirs.push(d.clone());
        }
    }

    // 3. Resolve `PT_INTERP` dynamic linker for hosted dynamic/PIE executables.
    let mut dynamic_linker = h.dynamic_linker.clone();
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

    // 4. Discover CRT prologue & epilogue unless `--freestanding`, `-nostdlib`, or `-nostartfiles`.
    let mut prologue_crt_files = Vec::new();
    let mut epilogue_crt_files = Vec::new();

    if !inv.parsed.freestanding && !h.nostdlib && !h.nostartfiles {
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

    // 5. Discover default libraries unless `--freestanding`, `-nostdlib`, or `-nodefaultlibs`.
    let mut default_tail_libs: Vec<(PathBuf, Option<bool>)> = Vec::new();
    let mut rpaths = h.rpaths.clone();
    let mut needs_weak_cudart_stub = false;

    let explicit_lcudart = inv.parsed.ordered_items.iter().any(|it| {
        matches!(it, OrderedDriverItem::Library { spec, .. } if spec.starts_with("cudart"))
    });

    let has_cuda_runtime = has_cuda_registration || has_cuda_launches;

    if !inv.parsed.freestanding && !h.nostdlib && !h.nodefaultlibs {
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
                default_tail_libs.push((stdcxx, Some(true)));
            }
            if let Ok(libm) = resolve_library_in_dirs("m", &search_dirs, allow_shared_inputs) {
                if allow_shared_inputs {
                    record_nix_store_rpath_for_lib(&libm, &mut rpaths);
                }
                default_tail_libs.push((libm, Some(true)));
            }
        }

        if h.pthread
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

    let entry_symbol = h
        .entry_symbol
        .clone()
        .unwrap_or_else(|| gpucc_ld::DEFAULT_ENTRY_SYMBOL.to_string());

    let mut config = LinkerConfig {
        output_kind,
        entry_symbol,
        init_symbol: h.init_symbol.clone(),
        fini_symbol: h.fini_symbol.clone(),
        base_addr: h.base_addr.unwrap_or(gpucc_ld::DEFAULT_BASE_ADDR),
        gc_sections: h.gc_sections,
        icf: inv.icf,
        merge_strings: h.merge_strings,
        as_needed: h.default_as_needed,
        soname: h.soname.clone(),
        rpaths,
        dynamic_linker,
        search_dirs,
        sysroot: h.sysroot.clone(),
        veneer_range_bytes: h
            .veneer_range_bytes
            .unwrap_or(gpucc_ld::DEFAULT_VENEER_RANGE_BYTES),
        fatbin_after_bss: h.fatbin_after_bss,
        bind_now: h.bind_now,
        eh_frame_hdr: h
            .eh_frame_hdr_override
            .unwrap_or(!inv.parsed.freestanding && output_kind != OutputKind::StaticExec),
        exclude_libs: h.exclude_libs.clone(),
        export_dynamic: h.export_dynamic,
        symbolic: inv.symbolic,
        build_id: inv.build_id.clone(),
        version_script: None,
        dynamic_list: None,
        retain_symbols: None,
        tls_optimize: h.tls_optimize,
        undefined_symbols: h.undefined_symbols.clone(),
        unresolved_symbols: map_link_unresolved(h.unresolved_symbols),
        no_undefined: h.no_undefined,
        allow_shlib_undefined: h.allow_shlib_undefined,
        allow_multiple_definition: h.allow_multiple_definition,
        map_file: h.map_file.clone(),
        ..LinkerConfig::default()
    };

    if let Some(vs) = &h.version_script {
        config
            .load_version_script(vs)
            .map_err(|e| format!("failed loading `--version-script {}`: {e}", vs.display()))?;
    }
    if let Some(dl) = &h.dynamic_list {
        config
            .load_dynamic_list(dl)
            .map_err(|e| format!("failed loading `--dynamic-list {}`: {e}", dl.display()))?;
    }
    if let Some(rs) = &h.retain_symbols_file {
        config
            .load_retain_symbols_file(rs)
            .map_err(|e| format!("failed loading `--retain-symbols-file {}`: {e}", rs.display()))?;
    }
    if let Some(sof) = &h.symbol_ordering_file {
        config.load_symbol_ordering_file(sof).map_err(|e| {
            format!(
                "failed loading `--symbol-ordering-file {}`: {e}",
                sof.display()
            )
        })?;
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

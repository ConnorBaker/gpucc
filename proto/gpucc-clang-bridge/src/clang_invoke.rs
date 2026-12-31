//! Unwrapped Clang C11 / C++20 / CUDA AST Frontend Invoker (`clang_invoke.rs`).
//!
//! Responsibilities:
//! 1. Discover unwrapped `clang++` / `clang` (`GPUCC_CLANG_BIN` -> `CLANGXX` -> `CLANG` -> `$PATH`
//!    -> `/nix/store/3mqif7jvrlxkyr3w56g35i14rvl7m073-clang-23.1.7/bin/clang++` -> `/nix/store/*-clang-*/bin/clang++`).
//! 2. Automatically propagate Nix sandbox / unwrapped glibc & libstdc++ `-isystem` paths from
//!    `GPUCC_CLANG_SYSTEM_ARGS`, `NIX_CFLAGS_COMPILE`, `CPLUS_INCLUDE_PATH`, `C_INCLUDE_PATH`, or
//!    a sibling `g++ -E -x c++ - -v` probe when `/usr/include` is absent inside a pure Nix sandbox.
//! 3. Support C11 (`-std=gnu11`), C++17/20 (`-std=c++20`), and single-source CUDA `.cu`
//!    (`-x cuda --cuda-gpu-arch=sm_90 --cuda-host-only` / `--cuda-device-only`), automatically
//!    providing a lightweight synthetic CUDA runtime prelude (`threadIdx`, `blockIdx`, `blockDim`,
//!    `gridDim`, `__global__`, `__device__`, `__host__`, `__shared__`) when `-nocudainc` / no CUDA
//!    SDK headers are passed, OR real `cuda_cudart` headers when passed via `--cuda-path` / `-I`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use crate::json_arena::JsonArena;

pub const NIX_CACHED_CLANGXX: &str =
    "/nix/store/3mqif7jvrlxkyr3w56g35i14rvl7m073-clang-23.1.7/bin/clang++";

/// Built-in lightweight synthetic CUDA runtime header for zero-SDK single-source `.cu` parsing.
pub const SYNTHETIC_CUDA_PRELUDE: &str = r#"#ifndef __GPUCC_SYNTHETIC_CUDA_PRELUDE_H__
#define __GPUCC_SYNTHETIC_CUDA_PRELUDE_H__

#ifndef __global__
#define __global__ __attribute__((global))
#endif
#ifndef __device__
#define __device__ __attribute__((device))
#endif
#ifndef __host__
#define __host__ __attribute__((host))
#endif
#ifndef __shared__
#define __shared__ __attribute__((shared))
#endif
#ifndef __constant__
#define __constant__ __attribute__((constant))
#endif
#ifndef __managed__
#define __managed__ __attribute__((managed))
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#endif
#ifndef __forceinline__
#define __forceinline__ inline __attribute__((always_inline))
#endif
#ifndef __noinline__
#define __noinline__ __attribute__((noinline))
#endif

struct uint3 { unsigned int x, y, z; };
struct int3 { int x, y, z; };
struct uint4 { unsigned int x, y, z, w; };
struct int4 { int x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };

struct dim3 {
    unsigned int x, y, z;
#ifdef __cplusplus
    constexpr __host__ __device__ dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
#endif
};

extern const __device__ uint3 threadIdx;
extern const __device__ uint3 blockIdx;
extern const __device__ dim3 blockDim;
extern const __device__ dim3 gridDim;
extern const __device__ int warpSize;

#ifdef __cplusplus
extern "C" {
#endif
typedef int cudaError_t;
typedef void* cudaStream_t;
enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
};
static const int cudaSuccess = 0;

__device__ void __syncthreads(void);
unsigned __cudaPushCallConfiguration(
    dim3 gridDim,
    dim3 blockDim,
    unsigned long sharedMem
#ifdef __cplusplus
    = 0
#endif
    ,
    void* stream
#ifdef __cplusplus
    = 0
#endif
);
int cudaConfigureCall(
    dim3 gridDim,
    dim3 blockDim,
    unsigned long sharedMem
#ifdef __cplusplus
    = 0
#endif
    ,
    void* stream
#ifdef __cplusplus
    = 0
#endif
);
cudaError_t cudaMalloc(void** devPtr, unsigned long size);
cudaError_t cudaFree(void* devPtr);
cudaError_t cudaMemcpy(void* dst, const void* src, unsigned long count, enum cudaMemcpyKind kind);
cudaError_t cudaDeviceSynchronize(void);
#ifdef __cplusplus
}
#endif

#endif
"#;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceDialect {
    C11,
    Cpp20,
    CudaHost,
    CudaDevice,
}

impl SourceDialect {
    pub fn detect_for_path(path: &Path, force_cuda_device: bool) -> Self {
        match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
            "c" | "i" => Self::C11,
            "cu" | "cuh" => {
                if force_cuda_device {
                    Self::CudaDevice
                } else {
                    Self::CudaHost
                }
            }
            _ => Self::Cpp20,
        }
    }

    /// Map a driver `-x <lang>` argument to a dialect (`None` for languages the bridge does not parse).
    pub fn from_x_language(lang: &str) -> Option<Self> {
        match lang {
            "c" | "c-header" | "cpp-output" => Some(Self::C11),
            "c++" | "c++-header" | "c++-cpp-output" => Some(Self::Cpp20),
            "cuda" => Some(Self::CudaHost),
            _ => None,
        }
    }

    /// The `-std=` flag to hand Clang for this dialect.
    ///
    /// An explicit flag is honoured only if it names a standard of the *same language family*:
    /// `-std=c++20` with `-x c` (and `-std=gnu11` with `-x c++`) is a hard Clang error, and a
    /// driver invoked as `g++ -std=c++20 a.cpp probe.c` still has to parse `probe.c` as C.
    pub fn std_flag(self, explicit: Option<&str>) -> String {
        let default = if self.is_cpp_family() {
            "-std=c++20"
        } else {
            "-std=gnu11"
        };
        match explicit {
            Some(flag) if flag.contains("++") == self.is_cpp_family() => flag.to_string(),
            _ => default.to_string(),
        }
    }

    pub fn is_cuda(self) -> bool {
        matches!(self, Self::CudaHost | Self::CudaDevice)
    }

    pub fn is_cpp_family(self) -> bool {
        !matches!(self, Self::C11)
    }
}

#[derive(Clone, Debug)]
pub struct ClangAstConfig {
    /// Optional explicit path to `clang++` / `clang`.
    pub clang_bin: Option<PathBuf>,
    /// Optional explicit `-std=...` flag (defaults to `-std=gnu11` for C, `-std=c++20` for C++/CUDA).
    pub std_flag: Option<String>,
    /// Target triple passed via `-target <triple>` when cross-compiling AST layouts/types.
    pub target_triple: Option<String>,
    /// CUDA SM architecture (default `"sm_90"`).
    pub cuda_gpu_arch: String,
    /// Optional real CUDA SDK path (`--cuda-path=...`). When `None` and no `cuda_runtime.h` is in
    /// `include_dirs`, the built-in zero-dependency synthetic CUDA prelude is injected automatically.
    pub cuda_path: Option<PathBuf>,
    /// Force `-nocudainc` synthetic CUDA runtime header even if a CUDA installation exists on disk.
    pub prefer_synthetic_cuda_prelude: bool,
    /// User `-I`, `-isystem`, `-D`, `-U`, `-include` forwarding arguments.
    pub extra_frontend_args: Vec<String>,
    /// Explicit `-x <lang>` override. `None` picks the dialect from each file's extension.
    pub forced_dialect: Option<SourceDialect>,
    /// Deduplicate identical `STB_WEAK` definitions across the TUs of one batch (whole-program
    /// link mode: every object of the batch is linked together, so one copy is enough). Must be
    /// `false` when the objects are handed out individually (`-c`): each relocatable `.o` then
    /// keeps its own copy of every inline function / template instantiation it uses.
    pub cross_tu_weak_dedup: bool,
}

impl Default for ClangAstConfig {
    fn default() -> Self {
        Self {
            clang_bin: None,
            std_flag: None,
            target_triple: None,
            cuda_gpu_arch: "sm_90".to_string(),
            cuda_path: None,
            prefer_synthetic_cuda_prelude: true,
            extra_frontend_args: Vec::new(),
            forced_dialect: None,
            cross_tu_weak_dedup: true,
        }
    }
}

/// Discover a runnable `clang++` (or `clang`) binary on this host or inside `/nix/store`.
pub fn discover_clang_binary(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!("explicit clang binary `{}` does not exist", p.display()));
    }

    for var in ["GPUCC_CLANG_BIN", "CLANGXX", "CLANG"] {
        if let Some(val) = env::var_os(var) && !val.is_empty() {
            let pb = PathBuf::from(&val);
            if pb.is_file() {
                return Ok(pb);
            }
            if let Some(resolved) = find_in_path(&pb) {
                return Ok(resolved);
            }
        }
    }

    for name in ["clang++", "clang"] {
        if let Some(p) = find_in_path(Path::new(name)) {
            return Ok(p);
        }
    }

    let cached = PathBuf::from(NIX_CACHED_CLANGXX);
    if cached.is_file() {
        return Ok(cached);
    }

    if let Ok(entries) = fs::read_dir("/nix/store") {
        let mut candidates: Vec<PathBuf> = entries
            .flatten()
            .filter_map(|ent| {
                let name = ent.file_name();
                let s = name.to_string_lossy();
                if s.contains("-clang-") && !s.ends_with(".drv") && !s.ends_with("-lib") {
                    let c = ent.path().join("bin/clang++");
                    if c.is_file() {
                        return Some(c);
                    }
                }
                None
            })
            .collect();
        candidates.sort();
        if let Some(best) = candidates.pop() {
            return Ok(best);
        }
    }

    Err("unable to locate `clang++` via GPUCC_CLANG_BIN, CLANG, PATH, or /nix/store".to_string())
}

fn find_in_path(bin: &Path) -> Option<PathBuf> {
    if bin.components().count() > 1 {
        return bin.is_file().then(|| bin.to_path_buf());
    }
    let path_var = env::var_os("PATH")?;
    let self_exe = env::current_exe().ok();
    for dir in env::split_paths(&path_var) {
        let cand = dir.join(bin);
        if cand.is_file() {
            // Avoid infinite self-recursion if `clang++` is symlinked to `gpucc-clang-bridge`!
            if let (Some(me), Ok(canon)) = (&self_exe, fs::canonicalize(&cand))
                && let Ok(me_canon) = fs::canonicalize(me)
                && canon == me_canon
            {
                continue;
            }
            return Some(cand);
        }
    }
    None
}

fn materialise_synthetic_cuda_prelude() -> Result<PathBuf, String> {
    static PRELUDE_PATH: OnceLock<PathBuf> = OnceLock::new();
    if let Some(p) = PRELUDE_PATH.get()
        && p.is_file()
    {
        return Ok(p.clone());
    }
    let dir = env::temp_dir().join(format!("gpucc_clang_bridge_prelude_{}", std::process::id()));
    fs::create_dir_all(&dir)
        .map_err(|e| format!("failed creating synthetic CUDA header dir `{}`: {e}", dir.display()))?;
    let hdr = dir.join("gpucc_synthetic_cuda_prelude.h");
    if !hdr.is_file() {
        let tmp = dir.join(format!(
            ".gpucc_synthetic_cuda_prelude.{}.tmp",
            std::process::id()
        ));
        fs::write(&tmp, SYNTHETIC_CUDA_PRELUDE)
            .map_err(|e| format!("failed writing synthetic CUDA header: {e}"))?;
        let _ = fs::rename(&tmp, &hdr);
        if !hdr.is_file() {
            fs::write(&hdr, SYNTHETIC_CUDA_PRELUDE)
                .map_err(|e| format!("failed writing synthetic CUDA header: {e}"))?;
        }
    }
    let _ = PRELUDE_PATH.set(hdr.clone());
    Ok(hdr)
}

/// Collect system `-isystem` / `-idirafter` include arguments needed when unwrapped `clang++`
/// executes inside a pure Nix sandbox (where `/usr/include` and `/usr/lib/gcc` do not exist).
fn discover_system_include_args(is_cpp: bool) -> Vec<String> {
    let mut args = Vec::new();

    if let Ok(extra) = env::var("GPUCC_CLANG_SYSTEM_ARGS") {
        args.extend(split_shell_words(&extra));
    }
    if is_cpp && let Ok(cxx_extra) = env::var("GPUCC_CLANG_CXX_SYSTEM_ARGS") {
        args.extend(split_shell_words(&cxx_extra));
    }

    // Extract `-isystem`, `-idirafter`, `-I`, `-B` flags from Nix's `NIX_CFLAGS_COMPILE`.
    if let Ok(nix_cflags) = env::var("NIX_CFLAGS_COMPILE") {
        let toks = split_shell_words(&nix_cflags);
        let mut i = 0;
        while i < toks.len() {
            let t = &toks[i];
            if matches!(t.as_str(), "-isystem" | "-idirafter" | "-I" | "-B") && i + 1 < toks.len() {
                args.push(t.clone());
                args.push(toks[i + 1].clone());
                i += 2;
                continue;
            }
            if t.starts_with("-I") || t.starts_with("-B") || t.starts_with("-isystem") {
                args.push(t.clone());
            }
            i += 1;
        }
    }

    if is_cpp && let Some(cplus) = env::var_os("CPLUS_INCLUDE_PATH") {
        for p in env::split_paths(&cplus) {
            if p.is_dir() {
                args.push("-isystem".to_string());
                args.push(p.to_string_lossy().into_owned());
            }
        }
    }
    if let Some(cinc) = env::var_os("C_INCLUDE_PATH") {
        for p in env::split_paths(&cinc) {
            if p.is_dir() {
                args.push("-isystem".to_string());
                args.push(p.to_string_lossy().into_owned());
            }
        }
    }

    // Fallback for pure Nix sandboxes where `/usr/include` is absent and `NIX_CFLAGS_COMPILE` wasn't exported:
    // probe `g++ -E -x c++ - -v` once if available on PATH!
    if args.is_empty() && !Path::new("/usr/include").is_dir() {
        static PROBED_GCC_ISYSTEM: OnceLock<Vec<String>> = OnceLock::new();
        let probed = PROBED_GCC_ISYSTEM.get_or_init(|| probe_gcc_default_isystem_dirs());
        args.extend(probed.iter().cloned());
    }

    args
}

fn probe_gcc_default_isystem_dirs() -> Vec<String> {
    let compiler = find_in_path(Path::new("g++"))
        .or_else(|| find_in_path(Path::new("c++")))
        .or_else(|| find_in_path(Path::new("gcc")));
    let Some(cc) = compiler else {
        return Vec::new();
    };
    let Ok(out) = Command::new(cc)
        .args(["-E", "-x", "c++", "/dev/null", "-v"])
        .output()
    else {
        return Vec::new();
    };
    let stderr = String::from_utf8_lossy(&out.stderr);
    let mut in_search_list = false;
    let mut flags = Vec::new();
    for line in stderr.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("#include <...> search starts here:") {
            in_search_list = true;
            continue;
        }
        if trimmed.starts_with("End of search list.") {
            break;
        }
        if in_search_list && Path::new(trimmed).is_dir() {
            flags.push("-isystem".to_string());
            flags.push(trimmed.to_string());
        }
    }
    flags
}

fn split_shell_words(s: &str) -> Vec<String> {
    s.split_whitespace().map(ToString::to_string).collect()
}

fn user_supplied_real_cuda_headers(cfg: &ClangAstConfig) -> bool {
    if cfg.cuda_path.is_some() || !cfg.prefer_synthetic_cuda_prelude {
        return true;
    }
    let mut i = 0;
    while i < cfg.extra_frontend_args.len() {
        let a = &cfg.extra_frontend_args[i];
        if a.starts_with("--cuda-path=") {
            return true;
        }
        let dir_opt = if (a == "-I" || a == "-isystem") && i + 1 < cfg.extra_frontend_args.len() {
            i += 1;
            Some(Path::new(&cfg.extra_frontend_args[i]))
        } else if let Some(rest) = a.strip_prefix("-I") {
            Some(Path::new(rest))
        } else {
            None
        };
        if let Some(d) = dir_opt && d.join("cuda_runtime.h").is_file() {
            return true;
        }
        i += 1;
    }
    false
}

/// Language, standard, target, CUDA and include-path arguments shared by every frontend
/// invocation for one TU (AST dump and header-dependency scan alike).
fn build_clang_frontend_base_args(
    dialect: SourceDialect,
    cfg: &ClangAstConfig,
) -> Result<Vec<String>, String> {
    let mut args: Vec<String> = Vec::with_capacity(32 + cfg.extra_frontend_args.len());

    if let Some(triple) = &cfg.target_triple {
        args.push("-target".to_string());
        args.push(triple.clone());
    }

    args.push("-x".to_string());
    args.push(
        match dialect {
            SourceDialect::C11 => "c",
            SourceDialect::Cpp20 => "c++",
            SourceDialect::CudaHost | SourceDialect::CudaDevice => "cuda",
        }
        .to_string(),
    );
    args.push(dialect.std_flag(cfg.std_flag.as_deref()));

    if dialect.is_cuda() {
        let arch = if cfg.cuda_gpu_arch.is_empty() {
            "sm_90"
        } else {
            cfg.cuda_gpu_arch.as_str()
        };
        args.push(format!("--cuda-gpu-arch={arch}"));
        args.push("-Wno-unknown-cuda-version".to_string());
        if dialect == SourceDialect::CudaDevice {
            args.push("--cuda-device-only".to_string());
        } else {
            args.push("--cuda-host-only".to_string());
        }

        if user_supplied_real_cuda_headers(cfg) {
            if let Some(cp) = &cfg.cuda_path {
                args.push(format!("--cuda-path={}", cp.display()));
            }
        } else {
            let prelude = materialise_synthetic_cuda_prelude()?;
            args.push("-nocudainc".to_string());
            args.push("-nocudalib".to_string());
            args.push("-include".to_string());
            args.push(prelude.to_string_lossy().into_owned());
        }
    }

    // Avoid generating stack-protector / exception frame intrinsics inside pure MIR AST dumps.
    args.push("-fno-stack-protector".to_string());
    if dialect.is_cpp_family() {
        args.push("-fno-exceptions".to_string());
        args.push("-fno-rtti".to_string());
    }

    args.extend(discover_system_include_args(dialect.is_cpp_family()));
    args.extend(cfg.extra_frontend_args.iter().cloned());
    Ok(args)
}

/// Build the exact unwrapped `clang++` command arguments for `-Xclang -ast-dump=json -fsyntax-only`.
pub fn build_clang_ast_args(
    source_path: &Path,
    dialect: SourceDialect,
    cfg: &ClangAstConfig,
) -> Result<Vec<String>, String> {
    let mut args = build_clang_frontend_base_args(dialect, cfg)?;
    args.push("-fsyntax-only".to_string());
    args.push("-Xclang".to_string());
    args.push("-ast-dump=json".to_string());
    args.push(source_path.to_string_lossy().into_owned());
    Ok(args)
}

/// Makefile target name used for the header-dependency scan (never written to a depfile).
const DEP_SCAN_TARGET: &str = "gpucc_dep_scan_target";

/// The headers `source_path` includes, transitively, in preprocessing order.
///
/// Runs the same frontend as the AST dump in dependency mode (`-M`, or `-MM` when
/// `exclude_system` is set, which leaves out headers found through `-isystem` / `-idirafter` and
/// the compiler's own resource directory - the `-MMD` vs `-MD` distinction). The primary source
/// file and the bridge's synthetic CUDA prelude are not part of the result.
pub fn collect_header_dependencies(
    source_path: &Path,
    dialect: SourceDialect,
    cfg: &ClangAstConfig,
    exclude_system: bool,
) -> Result<Vec<String>, String> {
    let clang_bin = discover_clang_binary(cfg.clang_bin.as_deref())?;
    let mut args = build_clang_frontend_base_args(dialect, cfg)?;
    args.push(if exclude_system { "-MM" } else { "-M" }.to_string());
    args.push("-MT".to_string());
    args.push(DEP_SCAN_TARGET.to_string());
    args.push(source_path.to_string_lossy().into_owned());

    let output = Command::new(&clang_bin).args(&args).output().map_err(|e| {
        format!(
            "failed executing Clang dependency scan `{}` on `{}`: {e}",
            clang_bin.display(),
            source_path.display()
        )
    })?;
    if !output.status.success() {
        return Err(format!(
            "Clang dependency scan `{}` failed on `{}` (exit {:?}):\n{}",
            clang_bin.display(),
            source_path.display(),
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let primary = source_path.to_string_lossy();
    Ok(
        parse_make_rule_prerequisites(&String::from_utf8_lossy(&output.stdout))
            .into_iter()
            .filter(|dep| *dep != primary && !dep.contains("gpucc_synthetic_cuda_prelude.h"))
            .collect(),
    )
}

/// Prerequisites of the first rule in Clang's Makefile-format dependency output, unescaped
/// (`\ ` -> space, `\#` -> `#`, `$$` -> `$`, backslash-newline continuations joined).
fn parse_make_rule_prerequisites(text: &str) -> Vec<String> {
    let joined = text.replace("\\\r\n", " ").replace("\\\n", " ");
    let rule = joined.lines().next().unwrap_or("");
    let body = match rule.find(": ") {
        Some(colon) => &rule[colon + 1..],
        None => match rule.strip_suffix(':') {
            Some(_) => "",
            None => rule,
        },
    };

    let mut deps = Vec::new();
    let mut cur = String::new();
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if matches!(chars.peek(), Some(' ' | '#' | '\\')) => {
                cur.push(chars.next().unwrap_or(' '));
            }
            '$' if chars.peek() == Some(&'$') => {
                chars.next();
                cur.push('$');
            }
            c if c.is_whitespace() => {
                if !cur.is_empty() {
                    deps.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        deps.push(cur);
    }
    deps
}

/// Invoke unwrapped `clang++ -Xclang -ast-dump=json -fsyntax-only` on `source_path`
/// and parse the resulting JSON AST into a zero-copy `JsonArena`.
pub fn invoke_clang_ast_json(
    source_path: &Path,
    dialect: SourceDialect,
    cfg: &ClangAstConfig,
) -> Result<JsonArena, String> {
    let clang_bin = discover_clang_binary(cfg.clang_bin.as_deref())?;
    let args = build_clang_ast_args(source_path, dialect, cfg)?;

    let output = Command::new(&clang_bin).args(&args).output().map_err(|e| {
        format!(
            "failed executing Clang frontend `{}` on `{}`: {e}",
            clang_bin.display(),
            source_path.display()
        )
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "Clang frontend `{}` failed on `{}` (exit {:?}):\n{stderr}",
            clang_bin.display(),
            source_path.display(),
            output.status.code()
        ));
    }

    JsonArena::parse(output.stdout).map_err(|e| {
        format!(
            "failed parsing Clang AST JSON for `{}`: {e}",
            source_path.display()
        )
    })
}

/// Check whether a Clang `loc.file` / `includedFrom.file` path belongs to a system or synthetic header.
pub fn is_system_or_synthetic_header(file_path: &str) -> bool {
    if file_path.is_empty() {
        return false;
    }
    file_path.contains("gpucc_synthetic_cuda_prelude.h")
        || file_path.starts_with("/usr/include")
        || file_path.starts_with("/usr/lib/gcc")
        || file_path.starts_with("/usr/local/cuda")
        || file_path.contains("/lib/clang/")
        || (file_path.starts_with("/nix/store/")
            && (file_path.contains("-glibc-")
                || file_path.contains("-gcc-")
                || file_path.contains("-clang-")
                || file_path.contains("-libcxx-")
                || file_path.contains("-linux-headers-")
                || file_path.contains("-cuda_cudart-")
                || file_path.contains("-cuda_cccl-")
                || file_path.contains("-cccl-")))
}

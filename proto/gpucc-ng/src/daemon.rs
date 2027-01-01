//! Resident Warm `gpucc-ng --daemon` Micro-Batch Coalescing Server & Transparent `GPUCC_SOCKET`
//! Zero-Config Client Router.
//!
//! Architecture:
//! 1. **Resident State**:
//!    - One cross-wave `Arc<HeaderCache>` (128-bit content-hashed `ContentHashedVfs` + pre-sliced
//!      `LogicalItem`s + `CondMaskMonoid` jump tables + `$O(1)$` `#pragma once` / MIOPT skips),
//!      re-reading live file bytes from page cache on every lookup so sub-millisecond `conftest.h`
//!      in-place overwrites on the exact same path and inode NEVER serve stale header contents.
//!    - One cross-wave `Arc<HybridBackend>` (`gpucc-hal` / `AdaptiveWaveEngine`) keeping the
//!      Vulkan 1.4 `VkDevice`, all 33 SPIR-V 1.6 compute pipelines, and zero-copy coherent-cached
//!      `UnifiedBuffer` `SlabPool`s warm across waves.
//! 2. **Multi-TU Wave Coalescing (`BatchCompileFn`)**:
//!    - Receives 1..64 concurrent single-TU requests drained by `gpucc_driver::CoalescerServer`.
//!    - Decodes per-client `DriverEnv` (`GPUCC_DRIVER_PERSONA`, `C_INCLUDE_PATH`,
//!      `CPLUS_INCLUDE_PATH`, `GPUCC_SYSTEM_INCLUDES`, `NIX_CFLAGS_COMPILE*`, `PTXAS`, ...) and
//!      resolves every relative input/include/output/depfile path strictly against `Path::new(&req.cwd)`
//!      **without ever mutating process-global `std::env::set_current_dir`**.
//!    - Preprocesses all TUs in the wave in parallel (`std::thread::scope`) over `Arc<HeaderCache>`.
//!    - Runs a single-submit coalesced `HybridBackend::fused_lex_dyck_multi_tu_wave` (`7.7–12.8 GB/s`
//!      `FusedFrontendOptions::LEX_DYCK` fast mode) across preprocessed TUs when `wave_tus >= 2`
//!      or `total_bytes >= backend.fused_wave_gpu_min_grain()`.
//!    - Compiles all valid TUs in parallel (`std::thread::scope`) over `&*backend`, isolating any
//!      parse/preprocess/type/assembly error strictly to the broken TU while sibling TUs succeed.
//! 3. **Transparent `GPUCC_SOCKET` Client Routing**:
//!    - Single-TU `-c` invocations under any persona (`cc`, `gcc`, `c++`, `g++`, `clang`, `nvcc`,
//!      `gpucc-ng`) automatically forward to `GPUCC_SOCKET` when set and reachable, atomically
//!      writing `.o` and `.d` artifacts in the client's working directory, and fall back
//!      **seamlessly and silently** to normal in-process compilation when unset or unreachable.

use std::fs;
use std::io;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use gpucc_driver::{
    AbiWaveKey, CoalescerClient, CoalescerConfig, CoalescerMetrics, CoalescerServer,
    CoalescerServerHandle, CompileRequest, ContentDigest128, DepfileOptions, LanguageFamily,
    NvccPhase, TargetArch as CliTargetArch, TuCompileResult, compute_abi_flags_digest,
    derive_depfile_output_path, format_depfile,
};
use gpucc_hal::{
    BackendStatsSnapshot, HalConfig, HybridBackend, SelectionEnv, select_backend_with,
};
use gpucc_ir::TargetArch as IrTargetArch;
use gpucc_ir::algebra::ParallelCpuBackend;
use gpucc_ir::hir::FrontendOptions;
use gpucc_preproc::{
    HeaderCache, HeaderCacheStats, PpTokenKind, Preprocessor, render_tokens_to_text,
};

use crate::gnu_norm::render_asm_tokens_to_text;
use crate::toolchain::{
    CwdPathMapper, DaemonCliOptions, DriverEarlyOutcome, DriverEnv, NgDriverInvocation,
    OrderedDriverItem, SourceInputKind, build_tu_preproc_config_in_cwd,
    join_cwd_preserving_curdir, parse_driver_argv_with_env_and_cwd, resolve_effective_standard,
};
use crate::{
    NgBuildReport, PreprocessedTuEntry, compile_single_tu_object, effective_gencode_specs,
    emit_device_phase_tus, map_host_targets, validate_single_tu_syntax,
};

/// Environment variable pointing compiler driver invocations at a live resident daemon socket.
pub const GPUCC_SOCKET_ENV: &str = "GPUCC_SOCKET";

const SHUTDOWN_SENTINEL_FLAG: &str = "--__gpucc-internal-daemon-shutdown";
const SHUTDOWN_SENTINEL_SOURCE: &str = "__GPUCC_DAEMON_SHUTDOWN__";
const DEFAULT_DAEMON_IO_TIMEOUT_MS: u64 = 30_000;

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Discover the effective numeric UID of the running process using 100% safe Rust (`stat("/proc/self")`).
pub fn current_uid_safe() -> u32 {
    if let Ok(meta) = fs::metadata("/proc/self") {
        return meta.uid();
    }
    if let Some(uid_str) = std::env::var_os("UID")
        && let Ok(parsed) = uid_str.to_string_lossy().trim().parse::<u32>()
    {
        return parsed;
    }
    0
}

/// Default Unix domain socket path: `$GPUCC_SOCKET` if set and non-empty, else `/tmp/gpucc-ng-$UID.sock`.
pub fn default_daemon_socket_path() -> PathBuf {
    if let Some(env_sock) = std::env::var_os(GPUCC_SOCKET_ENV)
        && !env_sock.is_empty()
    {
        return PathBuf::from(env_sock);
    }
    PathBuf::from(format!("/tmp/gpucc-ng-{}.sock", current_uid_safe()))
}

/// Resolve an explicit `--daemon-sock` override or fall back to [`default_daemon_socket_path`].
pub fn resolve_daemon_socket_path(explicit: Option<&Path>) -> PathBuf {
    match explicit {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => default_daemon_socket_path(),
    }
}

/// Telemetry snapshot of a running [`ResidentDaemonHandle`].
#[derive(Debug, Clone)]
pub struct ResidentDaemonMetrics {
    pub coalescer: CoalescerMetrics,
    pub header_cache: HeaderCacheStats,
    pub hal: BackendStatsSnapshot,
    pub fused_prescan_waves: u64,
    pub fused_prescan_bytes: u64,
    pub compiled_tus: u64,
}

#[derive(Default)]
struct DaemonCounters {
    fused_prescan_waves: AtomicU64,
    fused_prescan_bytes: AtomicU64,
    compiled_tus: AtomicU64,
}

/// Live handle to an in-process resident `gpucc-ng` micro-batch coalescing daemon.
pub struct ResidentDaemonHandle {
    socket_path: PathBuf,
    header_cache: Arc<HeaderCache>,
    backend: Arc<HybridBackend>,
    counters: Arc<DaemonCounters>,
    stop_signal: Arc<(Mutex<bool>, Condvar)>,
    server: Option<CoalescerServerHandle>,
}

impl ResidentDaemonHandle {
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn header_cache(&self) -> &Arc<HeaderCache> {
        &self.header_cache
    }

    pub fn backend(&self) -> &Arc<HybridBackend> {
        &self.backend
    }

    pub fn metrics(&self) -> ResidentDaemonMetrics {
        let coalescer = self
            .server
            .as_ref()
            .map(CoalescerServerHandle::metrics)
            .unwrap_or_default();
        ResidentDaemonMetrics {
            coalescer,
            header_cache: self.header_cache.stats(),
            hal: self.backend.stats(),
            fused_prescan_waves: self.counters.fused_prescan_waves.load(Ordering::Relaxed),
            fused_prescan_bytes: self.counters.fused_prescan_bytes.load(Ordering::Relaxed),
            compiled_tus: self.counters.compiled_tus.load(Ordering::Relaxed),
        }
    }

    /// Block until a graceful shutdown request (`gpucc-ng --daemon-stop`) arrives.
    pub fn wait_for_stop(&self) {
        let (lock, cv) = &*self.stop_signal;
        let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !*stopped {
            stopped = cv.wait(stopped).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Gracefully drain in-flight requests, join server threads, and unlink the Unix socket.
    pub fn shutdown(mut self) {
        if let Some(srv) = self.server.take() {
            srv.shutdown();
        }
    }
}

impl Drop for ResidentDaemonHandle {
    fn drop(&mut self) {
        if let Some(srv) = self.server.take() {
            srv.shutdown();
        }
    }
}

/// Verify `socket_path` is not actively bound by a live daemon or occupied by a non-socket file,
/// recovering cleanly by unlinking `socket_path` ONLY when it is a dead/stale Unix domain socket
/// (`ECONNREFUSED`).
fn prepare_daemon_socket_path(socket_path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(socket_path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!(
            "failed inspecting daemon socket path `{}`: {e}",
            socket_path.display()
        )),
        Ok(meta) => {
            if !meta.file_type().is_socket() {
                return Err(format!(
                    "refusing to bind daemon socket `{}`: path already exists and is not a Unix domain socket",
                    socket_path.display()
                ));
            }
            match UnixStream::connect(socket_path) {
                Ok(_live_stream) => Err(format!(
                    "resident daemon is already running and listening on `{}`",
                    socket_path.display()
                )),
                Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => {
                    fs::remove_file(socket_path).map_err(|rm_err| {
                        format!(
                            "failed removing stale daemon socket `{}`: {rm_err}",
                            socket_path.display()
                        )
                    })
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(e) => Err(format!(
                    "refusing to replace active or inaccessible daemon socket `{}`: {e}",
                    socket_path.display()
                )),
            }
        }
    }
}

/// Start a resident warm `gpucc-ng` coalescing daemon in background threads and return its handle.
pub fn start_resident_daemon(opts: &DaemonCliOptions) -> Result<ResidentDaemonHandle, String> {
    let socket_path = resolve_daemon_socket_path(opts.socket_path.as_deref());
    // Refuse immediately if a live daemon is already listening (before spending time opening Vulkan).
    prepare_daemon_socket_path(&socket_path)?;

    let mut cfg = CoalescerConfig::new(&socket_path);
    if let Some(ms) = opts.window_ms {
        cfg.window_ms = ms;
    }
    if let Some(mb) = opts.max_batch {
        cfg.max_batch = mb.max(1);
    }
    cfg.io_timeout_ms = DEFAULT_DAEMON_IO_TIMEOUT_MS;

    let header_cache = Arc::new(HeaderCache::new());
    let backend = select_backend_with(HalConfig::default(), SelectionEnv::from_process_env());
    if backend.is_vulkan() {
        // Pre-warm the Vulkan 1.4 zero-copy `UnifiedBuffer` SlabPools (`raw_slab`, `states_slab`,
        // `meta_slab`, `sum_slab`) at daemon startup so even Wave #1 incurs zero `vkAllocateMemory`
        // / `vkMapMemory` latency, then reset telemetry counters cleanly to zero.
        let warm_buf = [b' '; 65_536];
        let _ = backend.fused_lex_dyck_multi_tu_wave(&[&warm_buf[..32_768], &warm_buf[32_768..]]);
        backend.reset_stats();
    }
    let backend = Arc::new(backend);
    let counters = Arc::new(DaemonCounters::default());
    let stop_signal = Arc::new((Mutex::new(false), Condvar::new()));

    // Re-check immediately prior to `CoalescerServer::start` so a concurrent daemon startup during
    // Vulkan warmup can never unlink a newly live listener's socket.
    prepare_daemon_socket_path(&socket_path)?;

    let hc_cb = Arc::clone(&header_cache);
    let be_cb = Arc::clone(&backend);
    let cnt_cb = Arc::clone(&counters);
    let stop_cb = Arc::clone(&stop_signal);

    let server = CoalescerServer::start(cfg, move |abi_key, reqs| {
        execute_coalesced_wave(abi_key, reqs, &hc_cb, &be_cb, &cnt_cb, &stop_cb)
    })
    .map_err(|e| {
        format!(
            "failed binding resident daemon socket `{}`: {e}",
            socket_path.display()
        )
    })?;

    Ok(ResidentDaemonHandle {
        socket_path,
        header_cache,
        backend,
        counters,
        stop_signal,
        server: Some(server),
    })
}

/// Start `gpucc-ng --daemon` and block until `gpucc-ng --daemon-stop` signals graceful termination.
pub fn run_daemon_blocking(opts: &DaemonCliOptions) -> Result<(), String> {
    let handle = start_resident_daemon(opts)?;
    handle.wait_for_stop();
    handle.shutdown();
    Ok(())
}

/// Send a graceful shutdown RPC to the resident daemon at `socket_override` (or default socket path)
/// and wait for its socket file to be unlinked.
pub fn stop_daemon(socket_override: Option<&Path>) -> Result<(), String> {
    let sock_path = resolve_daemon_socket_path(socket_override);
    if !sock_path.exists() {
        return Ok(());
    }

    let req = CompileRequest {
        cwd: "/".to_string(),
        source_path: SHUTDOWN_SENTINEL_SOURCE.to_string(),
        output_path: String::new(),
        target_arch: "__daemon_control__".to_string(),
        codegen_abi_flags_digest: ContentDigest128::ZERO,
        tu_closure_digest: ContentDigest128::ZERO,
        argv: vec!["gpucc-ng".to_string(), SHUTDOWN_SENTINEL_FLAG.to_string()],
    };

    match CoalescerClient::compile(&sock_path, &req) {
        Ok(_) => {
            let deadline = Instant::now() + Duration::from_secs(2);
            while sock_path.exists() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(2));
            }
            let _ = fs::remove_file(&sock_path);
            Ok(())
        }
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
            ) =>
        {
            let _ = fs::remove_file(&sock_path);
            Ok(())
        }
        Err(e) => Err(format!(
            "failed stopping daemon at `{}`: {e}",
            sock_path.display()
        )),
    }
}

fn is_shutdown_request(req: &CompileRequest) -> bool {
    req.source_path == SHUTDOWN_SENTINEL_SOURCE
        || req.argv.iter().any(|a| a == SHUTDOWN_SENTINEL_FLAG)
}

fn prog_name_from_argv(argv: &[String]) -> &str {
    argv.first()
        .and_then(|s| s.rsplit('/').next())
        .filter(|s| !s.is_empty())
        .unwrap_or("gpucc-ng")
}

fn format_tu_error(prog_name: &str, verbose_banner: Option<&str>, err: &str) -> TuCompileResult {
    let mut diag = String::new();
    if let Some(b) = verbose_banner {
        diag.push_str(b);
    }
    diag.push_str(prog_name);
    diag.push_str(": error: ");
    diag.push_str(err);
    if !diag.ends_with('\n') {
        diag.push('\n');
    }
    TuCompileResult {
        exit_code: 1,
        diagnostics: diag,
        output_bytes: Vec::new(),
        depfile_bytes: None,
    }
}

fn available_worker_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 64))
        .unwrap_or(4)
}

/// Execute `f` over every item of `items` using at most `max_workers` OS threads via an atomic
/// work-stealing index, preserving deterministic input order without spawning `> cores` threads.
fn parallel_work_queue<T, R, F>(items: Vec<T>, max_workers: usize, f: F) -> Vec<R>
where
    T: Send,
    R: Send,
    F: Fn(T) -> R + Sync,
{
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    let workers = max_workers.clamp(1, n);
    if workers == 1 {
        return items.into_iter().map(f).collect();
    }

    let slots_in: Vec<Mutex<Option<T>>> = items.into_iter().map(|it| Mutex::new(Some(it))).collect();
    let slots_out: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next_idx = AtomicUsize::new(0);

    std::thread::scope(|s| {
        for _ in 0..(workers - 1) {
            let slots_in = &slots_in;
            let slots_out = &slots_out;
            let next_idx = &next_idx;
            let f = &f;
            s.spawn(move || {
                loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    if let Some(item) = slots_in[i]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    {
                        let res = f(item);
                        *slots_out[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                    }
                }
            });
        }
        // Participate on the calling batch thread as worker #workers (`1` fewer OS thread spawn).
        loop {
            let i = next_idx.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            if let Some(item) = slots_in[i]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                let res = f(item);
                *slots_out[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
            }
        }
    });

    slots_out
        .into_iter()
        .map(|m| {
            m.into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .expect("every work-queue slot populated")
        })
        .collect()
}
fn resolve_path_in_cwd(cwd: &Path, path: &Path) -> PathBuf {
    join_cwd_preserving_curdir(cwd, path)
}

fn resolve_program_in_cwd_and_path(
    cwd: &Path,
    prog: &Path,
    client_path_env: Option<&str>,
) -> PathBuf {
    if prog.is_absolute() {
        return prog.to_path_buf();
    }
    let prog_s = prog.to_string_lossy();
    if prog_s.contains('/') {
        return join_cwd_preserving_curdir(cwd, prog);
    }
    if let Some(path_str) = client_path_env {
        for dir in std::env::split_paths(path_str) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let base_dir = if dir.is_relative() {
                join_cwd_preserving_curdir(cwd, &dir)
            } else {
                dir
            };
            let cand = base_dir.join(prog);
            if cand.is_file() {
                return cand;
            }
        }
    }
    prog.to_path_buf()
}

fn escape_c_string_prefix(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            other => out.push(other),
        }
    }
    out
}

/// Strip `<cwd>/` from `__FILE__`-expanded string literal tokens originating from relative source
/// or relative include/pre-include paths (while preserving explicit absolute paths), guaranteeing
/// byte-for-byte `.o` `.rodata` identity with standalone in-cwd compilation even under `assert()`.
pub(crate) fn strip_daemon_cwd_from_file_tokens(
    cwd: &Path,
    logical_source: &Path,
    mapper: &CwdPathMapper,
    raw_root_bytes: &[u8],
    tokens: &mut [gpucc_preproc::PpToken],
) -> bool {
    let cwd_str = cwd.to_string_lossy();
    let trimmed = cwd_str.trim_end_matches('/');
    if trimmed.is_empty() {
        return false;
    }
    let cwd_slash = format!("{trimmed}/");
    if raw_root_bytes
        .windows(cwd_slash.len())
        .any(|w| w == cwd_slash.as_bytes())
    {
        return false;
    }
    let quoted_prefix = format!("\"{}", escape_c_string_prefix(&cwd_slash));
    let protected_abs_source = logical_source.is_absolute().then(|| {
        format!(
            "\"{}\"",
            escape_c_string_prefix(&logical_source.to_string_lossy())
        )
    });
    let protected_abs_dirs: Vec<String> = mapper
        .explicit_abs_dirs()
        .iter()
        .map(|d| {
            let ds = d.to_string_lossy();
            let d_slash = format!("{}/", ds.trim_end_matches('/'));
            format!("\"{}", escape_c_string_prefix(&d_slash))
        })
        .collect();

    let mut changed = false;
    for tok in tokens.iter_mut() {
        if let PpTokenKind::StringLit(ref mut lit) = tok.kind {
            if protected_abs_source.as_deref() == Some(lit.as_str()) {
                continue;
            }
            if protected_abs_dirs
                .iter()
                .any(|abs_pfx| lit.starts_with(abs_pfx))
            {
                continue;
            }
            if let Some(rest) = lit.strip_prefix(&quoted_prefix) {
                *lit = format!("\"{rest}");
                changed = true;
            }
        }
    }
    changed
}

struct ParsedDaemonJob {
    req_idx: usize,
    cwd: PathBuf,
    prog_name: String,
    env: DriverEnv,
    inv: NgDriverInvocation,
    logical_source: PathBuf,
    source_kind: SourceInputKind,
    explicit_lang: Option<String>,
}

struct PreprocessedDaemonJob {
    job: ParsedDaemonJob,
    tu: PreprocessedTuEntry,
    depfile_bytes: Option<Vec<u8>>,
}

fn parse_single_daemon_request(
    req_idx: usize,
    req: &CompileRequest,
) -> Result<ParsedDaemonJob, TuCompileResult> {
    let prog_fallback = prog_name_from_argv(&req.argv).to_string();
    let cwd = if req.cwd.is_empty() {
        PathBuf::from(".")
    } else {
        PathBuf::from(&req.cwd)
    };
    let (clean_argv, encoded_env) = DriverEnv::strip_from_synthetic_args(&req.argv);
    let env = encoded_env.unwrap_or_else(DriverEnv::from_process_env);

    let inv = match parse_driver_argv_with_env_and_cwd(&clean_argv, &env, Some(&cwd)) {
        Ok(Ok(inv)) => inv,
        Ok(Err(DriverEarlyOutcome::PrintStdout(text))) => {
            return Err(TuCompileResult {
                exit_code: 0,
                diagnostics: String::new(),
                output_bytes: text.into_bytes(),
                depfile_bytes: None,
            });
        }
        Ok(Err(DriverEarlyOutcome::PrintStderr(text))) => {
            return Err(TuCompileResult {
                exit_code: 0,
                diagnostics: text,
                output_bytes: Vec::new(),
                depfile_bytes: None,
            });
        }
        Ok(Err(_)) => {
            return Err(format_tu_error(
                &prog_fallback,
                None,
                "unsupported query mode over coalescing daemon socket",
            ));
        }
        Err(e) => {
            return Err(format_tu_error(&prog_fallback, None, &e));
        }
    };

    let prog_name = inv.prog_name.clone();
    let banner = inv.verbose_banner.as_deref();

    if inv.ordered_items.is_empty() {
        return Err(format_tu_error(
            &prog_name,
            banner,
            "no input files provided",
        ));
    }
    if inv.parsed.assemble_only && inv.parsed.target != CliTargetArch::Nvptx64 {
        return Err(format_tu_error(
            &prog_name,
            banner,
            "textual host `-S` emission is not supported (`gpucc-ir` emits ELF64 machine code directly; use `-c` or `--target=nvptx64`)",
        ));
    }
    if !inv.parsed.compile_only
        && !inv.parsed.preprocess_only
        && !inv.parsed.depfile.preprocess_only
        && !inv.syntax_only
        && inv.parsed.target != CliTargetArch::Nvptx64
        && !matches!(
            inv.parsed.nvcc_phase,
            NvccPhase::Ptx | NvccPhase::Fatbin | NvccPhase::Cubin
        )
    {
        return Err(format_tu_error(
            &prog_name,
            banner,
            "resident coalescing daemon handles single-TU `-c`, `-S`, `-E`, and `-fsyntax-only` requests (not multi-file link steps)",
        ));
    }
    if inv.ordered_items.len() != 1 {
        return Err(format_tu_error(
            &prog_name,
            banner,
            "resident coalescing daemon expects exactly one source translation unit per CompileRequest",
        ));
    }

    let (logical_source, source_kind, explicit_lang) = match &inv.ordered_items[0] {
        OrderedDriverItem::Source {
            path,
            kind,
            explicit_lang,
        } if path != Path::new("-") => (path.clone(), *kind, explicit_lang.clone()),
        _ => {
            return Err(format_tu_error(
                &prog_name,
                banner,
                "CompileRequest input is not a compilable disk source file",
            ));
        }
    };

    Ok(ParsedDaemonJob {
        req_idx,
        cwd,
        prog_name,
        env,
        inv,
        logical_source,
        source_kind,
        explicit_lang,
    })
}

fn execute_coalesced_wave(
    _abi_key: &AbiWaveKey,
    reqs: &[CompileRequest],
    header_cache: &Arc<HeaderCache>,
    backend: &Arc<HybridBackend>,
    counters: &Arc<DaemonCounters>,
    stop_signal: &Arc<(Mutex<bool>, Condvar)>,
) -> Vec<TuCompileResult> {
    let mut final_results: Vec<Option<TuCompileResult>> = vec![None; reqs.len()];
    let mut active_reqs: Vec<(usize, &CompileRequest)> = Vec::with_capacity(reqs.len());

    for (req_idx, req) in reqs.iter().enumerate() {
        if is_shutdown_request(req) {
            let (lock, cv) = &**stop_signal;
            let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
            *stopped = true;
            drop(stopped);
            cv.notify_all();

            final_results[req_idx] = Some(TuCompileResult {
                exit_code: 0,
                diagnostics: String::new(),
                output_bytes: b"STOPPED\n".to_vec(),
                depfile_bytes: None,
            });
        } else {
            active_reqs.push((req_idx, req));
        }
    }

    if active_reqs.is_empty() {
        return final_results
            .into_iter()
            .map(|r| {
                r.unwrap_or_else(|| format_tu_error("gpucc-ng", None, "missing daemon result"))
            })
            .collect();
    }

    let hw_threads = available_worker_threads();

    // Stage 1: Fused parallel CLI/env parsing + `Arc<HeaderCache>` preprocessing strictly relative
    // to each client's `req.cwd`!
    let preproc_outcomes: Vec<Result<PreprocessedDaemonJob, (usize, TuCompileResult)>> =
        parallel_work_queue(active_reqs, hw_threads, |(req_idx, req)| {
            match parse_single_daemon_request(req_idx, req) {
                Ok(job) => preprocess_daemon_job(job, Arc::clone(header_cache)),
                Err(early_or_err) => Err((req_idx, early_or_err)),
            }
        });

    let mut ready_jobs: Vec<PreprocessedDaemonJob> = Vec::with_capacity(preproc_outcomes.len());
    for outcome in preproc_outcomes {
        match outcome {
            Ok(ready) => {
                // Early completion for `-M` / `-MM` depfile-only or `-E` preprocess-only requests.
                let parsed = &ready.job.inv.parsed;
                if parsed.depfile.enabled && parsed.depfile.preprocess_only {
                    let out_bytes = if parsed.depfile.output_file.is_none()
                        && parsed.output.is_none()
                    {
                        ready.depfile_bytes.clone().unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                    final_results[ready.job.req_idx] = Some(TuCompileResult {
                        exit_code: 0,
                        diagnostics: ready.job.inv.verbose_banner.clone().unwrap_or_default(),
                        output_bytes: out_bytes,
                        depfile_bytes: ready.depfile_bytes,
                    });
                } else if parsed.preprocess_only {
                    let mut text = ready.tu.raw_preproc_text;
                    if !text.is_empty() && !text.ends_with('\n') {
                        text.push('\n');
                    }
                    final_results[ready.job.req_idx] = Some(TuCompileResult {
                        exit_code: 0,
                        diagnostics: ready.job.inv.verbose_banner.clone().unwrap_or_default(),
                        output_bytes: text.into_bytes(),
                        depfile_bytes: ready.depfile_bytes,
                    });
                } else {
                    ready_jobs.push(ready);
                }
            }
            Err((req_idx, err_res)) => {
                final_results[req_idx] = Some(err_res);
            }
        }
    }

    if !ready_jobs.is_empty() {
        // Stage 2: Coalesced multi-TU `fused_lex_dyck_multi_tu_wave` prescan (`7.7–12.8 GB/s`
        // `LEX_DYCK` fast mode) on the resident `HybridBackend` whenever `wave_tus >= 2` or
        // `total_bytes >= gpu_min_grain`.
        let prescan_slices: Vec<&[u8]> = ready_jobs
            .iter()
            .filter(|j| !j.tu.kind.is_assembly())
            .map(|j| j.tu.raw_preproc_text.as_bytes())
            .collect();
        let total_prescan_bytes: usize = prescan_slices.iter().map(|s| s.len()).sum();
        if !prescan_slices.is_empty()
            && (prescan_slices.len() >= 2
                || total_prescan_bytes >= backend.fused_wave_gpu_min_grain())
            && let Ok(wave) = backend.fused_lex_dyck_multi_tu_wave(&prescan_slices)
        {
            counters.fused_prescan_waves.fetch_add(1, Ordering::Relaxed);
            counters
                .fused_prescan_bytes
                .fetch_add(wave.report.total_source_bytes as u64, Ordering::Relaxed);
        }

        // Stage 3: Parallel per-TU compilation to `.o` (or `-fsyntax-only` / PTX / fatbin / cubin)
        // sharing the resident `HybridBackend` for large GPU-eligible TUs and sizing per-TU CPU
        // threads so `outer_workers * inner_threads <= hw_threads` (zero nested thread thrashing!).
        let outer_workers = ready_jobs.len().min(hw_threads).max(1);
        let inner_cpu_threads = (hw_threads / outer_workers).max(1);
        let per_tu_cpu = ParallelCpuBackend::with_threads(inner_cpu_threads);
        let gpu_dfa_grain = backend.grain().dfa_endo;
        let use_hal_for_single = ready_jobs.len() == 1;

        let compiled_outcomes: Vec<(usize, TuCompileResult)> =
            parallel_work_queue(ready_jobs, outer_workers, |ready| {
                let req_idx = ready.job.req_idx;
                let use_hal = use_hal_for_single
                    || (backend.is_vulkan() && ready.tu.raw_preproc_text.len() >= gpu_dfa_grain);
                let res = if use_hal {
                    compile_daemon_job(ready, &**backend)
                } else {
                    compile_daemon_job(ready, &per_tu_cpu)
                };
                if res.exit_code == 0 {
                    counters.compiled_tus.fetch_add(1, Ordering::Relaxed);
                }
                (req_idx, res)
            });

        for (req_idx, res) in compiled_outcomes {
            final_results[req_idx] = Some(res);
        }
    }

    final_results
        .into_iter()
        .map(|r| r.unwrap_or_else(|| format_tu_error("gpucc-ng", None, "missing daemon result")))
        .collect()
}

fn preprocess_daemon_job(
    job: ParsedDaemonJob,
    hc: Arc<HeaderCache>,
) -> Result<PreprocessedDaemonJob, (usize, TuCompileResult)> {
    let req_idx = job.req_idx;
    let parsed = &job.inv.parsed;
    let gencodes = effective_gencode_specs(parsed);
    let sm_number = gencodes[0].sm_number;
    let default_pic = !parsed.compile_only
        && !parsed.preprocess_only
        && !job.inv.syntax_only
        && (job.inv.shared || job.inv.pie_override == Some(true));
    let effective_pic = job.inv.pic_override.unwrap_or(default_pic);

    let fs_source = resolve_path_in_cwd(&job.cwd, &job.logical_source);
    let blob = match hc.read_blob(&fs_source) {
        Ok(b) => b,
        Err(e) => {
            let msg = format!("cannot read input `{}`: {e}", job.logical_source.display());
            return Err((
                req_idx,
                format_tu_error(&job.prog_name, job.inv.verbose_banner.as_deref(), &msg),
            ));
        }
    };

    let eff_std = resolve_effective_standard(
        parsed,
        &job.logical_source,
        job.source_kind,
        job.explicit_lang.as_deref(),
    );
    let is_cxx = job.source_kind.is_cuda()
        || matches!(
            job.source_kind,
            SourceInputKind::Cxx | SourceInputKind::PreprocessedCxx
        )
        || eff_std.is_some_and(|st| st.family() == LanguageFamily::Cxx);

    let (raw_preproc_text, preproc_tokens, dep_includes) = if job.source_kind.needs_preproc() {
        let (pp_cfg, path_mapper) = build_tu_preproc_config_in_cwd(
            &job.inv,
            &job.env,
            Some(&job.cwd),
            &job.logical_source,
            job.source_kind,
            job.explicit_lang.as_deref(),
            sm_number,
            effective_pic,
        );
        let pp = Preprocessor::new(pp_cfg, hc);
        let mut pp_out = match pp.preprocess_file(&fs_source) {
            Ok(out) => out,
            Err(e) => {
                let msg = format!(
                    "preprocessor error in `{}`: {e}",
                    job.logical_source.display()
                );
                return Err((
                    req_idx,
                    format_tu_error(&job.prog_name, job.inv.verbose_banner.as_deref(), &msg),
                ));
            }
        };

        if strip_daemon_cwd_from_file_tokens(
            &job.cwd,
            &job.logical_source,
            &path_mapper,
            &blob.bytes,
            &mut pp_out.tokens,
        ) {
            pp_out.text = render_tokens_to_text(&pp_out.tokens);
        }

        let mapped_deps = path_mapper.map_dep_includes(&pp_out.to_driver_dep_includes());
        let text = if job.source_kind == SourceInputKind::AsmWithCpp {
            render_asm_tokens_to_text(&pp_out.tokens)
        } else {
            pp_out.text
        };
        (text, Some(pp_out.tokens), mapped_deps)
    } else {
        let text = match std::str::from_utf8(&blob.bytes) {
            Ok(s) => s.to_string(),
            Err(e) => {
                let msg = format!(
                    "input `{}` is not valid UTF-8: {e}",
                    job.logical_source.display()
                );
                return Err((
                    req_idx,
                    format_tu_error(&job.prog_name, job.inv.verbose_banner.as_deref(), &msg),
                ));
            }
        };
        (text, None, Vec::new())
    };

    let depfile_bytes = if parsed.depfile.enabled {
        let dep_text = format_depfile(
            &parsed.depfile,
            &job.logical_source,
            parsed.output.as_deref(),
            &dep_includes,
        );
        Some(dep_text.into_bytes())
    } else {
        None
    };

    let tu = PreprocessedTuEntry {
        order_idx: 0,
        path: job.logical_source.clone(),
        kind: job.source_kind,
        is_cxx,
        digest: blob.digest,
        raw_preproc_text,
        preproc_tokens,
        dep_includes,
    };

    Ok(PreprocessedDaemonJob {
        job,
        tu,
        depfile_bytes,
    })
}

fn compile_daemon_job<B: gpucc_ir::algebra::ComputeBackend>(
    ready: PreprocessedDaemonJob,
    backend: &B,
) -> TuCompileResult {
    let inv = &ready.job.inv;
    let parsed = &inv.parsed;
    let banner = inv.verbose_banner.as_deref();

    let (ir_arch, host_elf_arch) = match map_host_targets(parsed.target) {
        Ok(pair) => pair,
        Err(e) => return format_tu_error(&ready.job.prog_name, banner, &e),
    };

    let gencodes = effective_gencode_specs(parsed);
    let default_pic = !parsed.compile_only
        && !parsed.preprocess_only
        && !inv.syntax_only
        && (inv.shared || inv.pie_override == Some(true));
    let effective_pic = inv.pic_override.unwrap_or(default_pic);
    let char_is_unsigned = inv
        .char_unsigned_override
        .unwrap_or_else(|| ir_arch.plain_char_is_unsigned());
    let fe_opts = FrontendOptions { char_is_unsigned };

    let resolved_ptxas = inv.ptxas_bin.as_deref().map(|p| {
        resolve_program_in_cwd_and_path(&ready.job.cwd, p, ready.job.env.path.as_deref())
    });

    if inv.syntax_only {
        return match validate_single_tu_syntax(&ready.tu, ir_arch, &fe_opts, backend) {
            Ok(()) => TuCompileResult {
                exit_code: 0,
                diagnostics: inv.verbose_banner.clone().unwrap_or_default(),
                output_bytes: Vec::new(),
                depfile_bytes: ready.depfile_bytes,
            },
            Err(e) => format_tu_error(&ready.job.prog_name, banner, &e),
        };
    }

    if ir_arch == IrTargetArch::Ptx
        || matches!(
            parsed.nvcc_phase,
            NvccPhase::Ptx | NvccPhase::Fatbin | NvccPhase::Cubin
        )
    {
        return match emit_device_phase_tus(
            std::slice::from_ref(&ready.tu),
            parsed.nvcc_phase,
            &gencodes,
            resolved_ptxas.as_deref(),
            parsed.gpu_rdc,
            backend,
        ) {
            Ok((bytes, _, _)) => TuCompileResult {
                exit_code: 0,
                diagnostics: inv.verbose_banner.clone().unwrap_or_default(),
                output_bytes: bytes,
                depfile_bytes: ready.depfile_bytes,
            },
            Err(e) => format_tu_error(&ready.job.prog_name, banner, &e),
        };
    }

    match compile_single_tu_object(
        &ready.tu,
        0,
        ir_arch,
        host_elf_arch,
        &fe_opts,
        effective_pic,
        parsed.freestanding,
        parsed.gpu_rdc,
        &gencodes,
        resolved_ptxas.as_deref(),
        backend,
    ) {
        Ok((obj_bytes, _fatbin_imgs)) => TuCompileResult {
            exit_code: 0,
            diagnostics: inv.verbose_banner.clone().unwrap_or_default(),
            output_bytes: obj_bytes,
            depfile_bytes: ready.depfile_bytes,
        },
        Err(e) => format_tu_error(&ready.job.prog_name, banner, &e),
    }
}

// ============================================================================
// Transparent Zero-Config `GPUCC_SOCKET` Client Routing
// ============================================================================

/// Compute the ABI wave key `(target_arch, codegen_abi_flags_digest)` used by `CoalescerServer`
/// so mixed-ISA or mixed-PIC/RDC invocations partition cleanly while compatible C, C++, and CUDA
/// `-c` invocations coalesce into one shared compilation wave.
pub fn compute_invocation_wave_digest(inv: &NgDriverInvocation) -> (String, ContentDigest128) {
    let target_str = inv.parsed.target.canonical_name().to_string();
    let default_pic = !inv.parsed.compile_only
        && !inv.parsed.preprocess_only
        && !inv.syntax_only
        && (inv.shared || inv.pie_override == Some(true));
    let effective_pic = inv.pic_override.unwrap_or(default_pic);
    let gencodes = effective_gencode_specs(&inv.parsed);

    let mut abi_flags = Vec::with_capacity(inv.parsed.codegen_abi_flags.len() + 6);
    abi_flags.push(format!("pic={effective_pic}"));
    abi_flags.push(format!("freestanding={}", inv.parsed.freestanding));
    abi_flags.push(format!("rdc={}", inv.parsed.gpu_rdc));
    if let Some(cu) = inv.char_unsigned_override {
        abi_flags.push(format!("uchar={cu}"));
    }
    for g in &gencodes {
        abi_flags.push(format!(
            "sm={}:{}:{}:{}",
            g.virtual_arch, g.real_code, g.emit_cubin, g.emit_ptx
        ));
    }
    for f in &inv.parsed.codegen_abi_flags {
        // Preprocessor `-D`/`-U` macros and C-vs-C++ `-std=` dialect flags are handled per-TU by
        // `Preprocessor` and `gpucc-ir`; exclude them from the wave partition key so mixed C/C++
        // TUs and per-TU `-D` defines targeting the same ISA/ABI coalesce into one unified wave!
        if f.starts_with("-D")
            || f.starts_with("-U")
            || f.starts_with("-std=")
            || f.starts_with("--std=")
            || f == "-ansi"
        {
            continue;
        }
        abi_flags.push(f.clone());
    }
    let digest = compute_abi_flags_digest(&target_str, &abi_flags);
    (target_str, digest)
}

fn single_tu_compile_source(inv: &NgDriverInvocation) -> Option<&Path> {
    let parsed = &inv.parsed;
    if !parsed.compile_only
        || parsed.preprocess_only
        || parsed.depfile.preprocess_only
        || parsed.assemble_only
        || inv.syntax_only
        || inv.use_vulkan_lex_prescan
        || parsed.dry_run
        || parsed.target == CliTargetArch::Nvptx64
        || matches!(
            parsed.nvcc_phase,
            NvccPhase::Ptx | NvccPhase::Fatbin | NvccPhase::Cubin | NvccPhase::DeviceLink
        )
    {
        return None;
    }
    if parsed.output.as_deref() == Some(Path::new("-")) || inv.ordered_items.len() != 1 {
        return None;
    }
    match &inv.ordered_items[0] {
        OrderedDriverItem::Source { path, .. } if path != Path::new("-") => Some(path.as_path()),
        _ => None,
    }
}

/// Derive the `.d` depfile output path, mapping `-MMD -o /dev/null` (without `-MF`) to `/dev/null`
/// per GCC `HOST_BIT_BUCKET` instead of attempting to create `/dev/null.d`.
pub(crate) fn effective_depfile_output_path(
    opts: &DepfileOptions,
    source_path: &Path,
    compile_output: Option<&Path>,
) -> Option<PathBuf> {
    if opts.output_file.is_none() && compile_output == Some(Path::new("/dev/null")) {
        return opts.enabled.then(|| PathBuf::from("/dev/null"));
    }
    derive_depfile_output_path(opts, source_path, compile_output)
}

fn derive_single_tu_object_output(inv: &NgDriverInvocation, source_path: &Path) -> PathBuf {
    if let Some(explicit) = &inv.parsed.output {
        explicit.clone()
    } else {
        let stem = source_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "out_0".to_string());
        PathBuf::from(format!("{stem}.o"))
    }
}

/// Write `bytes` to `target` atomically via a sibling temporary file + `fs::rename`, while
/// safely writing directly to character devices / FIFOs / symlinks-to-devices (such as
/// `-o /dev/null`) without unlinking, replacing, or `chmod`-ing the device node.
pub fn write_artifact_atomic(target: &Path, bytes: &[u8]) -> Result<(), String> {
    write_artifact_atomic_with_mode(target, bytes, false)
}

pub fn write_artifact_atomic_with_mode(
    target: &Path,
    bytes: &[u8],
    executable: bool,
) -> Result<(), String> {
    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            format!(
                "failed creating parent directory for `{}`: {e}",
                target.display()
            )
        })?;
    }

    // `fs::metadata` follows symlinks, so `/dev/null`, `/dev/stdout`, FIFOs, sockets, and symlinks
    // pointing to special device nodes are all written in-place without `unlink`/`rename`/`chmod`.
    let is_special_existing = target == Path::new("/dev/null")
        || fs::metadata(target).is_ok_and(|m| !m.file_type().is_file());
    if is_special_existing {
        return fs::write(target, bytes)
            .map_err(|e| format!("failed writing `{}`: {e}", target.display()));
    }

    let file_name = target
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "out.o".to_string());
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = target.with_file_name(format!(
        ".{file_name}.gpucc_dtmp_{}_{}_{}",
        std::process::id(),
        seq,
        nanos
    ));

    if fs::write(&tmp_path, bytes).is_ok() {
        #[cfg(unix)]
        if executable {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(meta) = fs::metadata(&tmp_path) {
                let mut perms = meta.permissions();
                perms.set_mode(0o755);
                let _ = fs::set_permissions(&tmp_path, perms);
            }
        }
        if fs::rename(&tmp_path, target).is_ok() {
            return Ok(());
        }
        let _ = fs::remove_file(&tmp_path);
    }

    fs::write(target, bytes).map_err(|e| format!("failed writing `{}`: {e}", target.display()))?;
    #[cfg(unix)]
    if executable {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(target)
            && meta.file_type().is_file()
        {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            let _ = fs::set_permissions(target, perms);
        }
    }
    Ok(())
}

fn strip_prog_error_envelope(prog_name: &str, raw_diag: &str) -> String {
    let trimmed = raw_diag.trim_end_matches('\n');
    let prefix = format!("{prog_name}: error: ");
    if let Some(rest) = trimmed.strip_prefix(&prefix) {
        return rest.to_string();
    }
    // If verbose banner preceded `{prog}: error: ...`, print the banner now and return the error message.
    let needle = format!("\n{prefix}");
    if let Some(pos) = trimmed.rfind(&needle) {
        let banner_part = &trimmed[..=pos];
        eprint!("{banner_part}");
        return trimmed[pos + needle.len()..].to_string();
    }
    trimmed.to_string()
}

/// If `GPUCC_SOCKET` is set to a live reachable daemon socket AND `inv` is an eligible single-TU
/// `-c` compilation job, route the compilation transparently over `CoalescerClient`.
///
/// Returns:
/// - `None` when `GPUCC_SOCKET` is unset, empty, not eligible, or unreachable (`NotFound`,
///   `ConnectionRefused`, etc.) so the caller falls back **seamlessly and silently** to normal
///   in-process compilation!
/// - `Some(Ok(report))` when the daemon compiled the TU (`exit_code == 0`) and the client wrote
///   the `.o` (and `.d` depfile if enabled).
/// - `Some(Err((exit_code, message)))` when the daemon reported a compilation error.
pub fn try_route_compile_via_env_socket(
    inv: &NgDriverInvocation,
    raw_argv: &[String],
) -> Option<Result<NgBuildReport, (i32, String)>> {
    let sock_os = std::env::var_os(GPUCC_SOCKET_ENV)?;
    if sock_os.is_empty() {
        return None;
    }
    let sock_path = PathBuf::from(sock_os);
    let source_path = single_tu_compile_source(inv)?;
    let cwd = std::env::current_dir().ok()?;
    let t0 = Instant::now();

    let out_path = derive_single_tu_object_output(inv, source_path);
    let (target_arch, codegen_abi_flags_digest) = compute_invocation_wave_digest(inv);

    let argv0 = raw_argv
        .first()
        .cloned()
        .unwrap_or_else(|| inv.prog_name.clone());
    let mut env = DriverEnv::from_process_env();
    env.args_preexpanded = true;
    let synth_env = env.encode_to_synthetic_args();
    let mut forwarded_argv =
        Vec::with_capacity(1 + synth_env.len() + inv.expanded_cli_args.len());
    forwarded_argv.push(argv0);
    forwarded_argv.extend(synth_env);
    forwarded_argv.extend(inv.expanded_cli_args.iter().cloned());

    let req = CompileRequest {
        cwd: cwd.to_string_lossy().into_owned(),
        source_path: source_path.to_string_lossy().into_owned(),
        output_path: out_path.to_string_lossy().into_owned(),
        target_arch,
        codegen_abi_flags_digest,
        tu_closure_digest: ContentDigest128::ZERO,
        argv: forwarded_argv,
    };

    // Any socket transport failure (`NotFound`, `ConnectionRefused`, etc.) returns `None` for
    // silent zero-regression fallback to local in-process compilation!
    let resp = CoalescerClient::compile(&sock_path, &req).ok()?;

    if resp.exit_code != 0 {
        let code = if resp.exit_code > 0 {
            resp.exit_code
        } else {
            1
        };
        let clean_msg = strip_prog_error_envelope(&inv.prog_name, &resp.diagnostics);
        return Some(Err((code, clean_msg)));
    }

    if !resp.diagnostics.is_empty() {
        eprint!("{}", resp.diagnostics);
        let _ = io::Write::flush(&mut io::stderr());
    }

    if inv.parsed.depfile.enabled
        && let Some(dep_bytes) = &resp.depfile_bytes
        && let Some(dep_out) = effective_depfile_output_path(
            &inv.parsed.depfile,
            source_path,
            inv.parsed.output.as_deref(),
        )
        && let Err(e) = write_artifact_atomic(&dep_out, dep_bytes)
    {
        return Some(Err((1, e)));
    }

    if let Err(e) = write_artifact_atomic(&out_path, &resp.output_bytes) {
        return Some(Err((1, e)));
    }

    Some(Ok(NgBuildReport {
        output_path: out_path,
        compiled_source_tus: 1,
        external_link_inputs: 0,
        sealed_memfd_objects: 0,
        fatbin_images_packed: 0,
        vulkan_prescan_bytes: 0,
        vulkan_device_name: None,
        vfs_content_digests: Vec::new(),
        link_stats: None,
        total_wall_us: t0.elapsed().as_micros() as u64,
    }))
}

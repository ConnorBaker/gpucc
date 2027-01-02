//! Resident Warm `gpucc-ng --daemon` Micro-Batch Coalescing Server & Transparent `GPUCC_SOCKET`
//! Zero-Config Client Router.
//!
//! Architecture:
//! 1. **Resident State**:
//!    - One cross-wave `Arc<HeaderCache>` (128-bit content-hashed `ContentHashedVfs` + pre-sliced
//!      `LogicalItem`s + `CondMaskMonoid` jump tables + `$O(1)$` `#pragma once` / MIOPT skips),
//!      re-reading live file bytes from page cache on every lookup so sub-millisecond `conftest.h`
//!      in-place overwrites on the exact same path and inode NEVER serve stale header contents.
//!    - A bounded, sharded artifact memo keyed *after* live preprocessing. Successful
//!      hits reuse only codegen outputs and assembler warnings, never a previous
//!      request's banner, preprocessor diagnostics, timing or depfile.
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
//!    - Resolves memo hits first and retains one `gpu_parse_frontend_wave` across all
//!      normalized misses, borrowing each lane directly during Stage 3.
//!    - Compiles all valid TUs in parallel (`std::thread::scope`) over `&*backend`, isolating any
//!      parse/preprocess/type/assembly error strictly to the broken TU while sibling TUs succeed.
//! 3. **Transparent `GPUCC_SOCKET` Client Routing**:
//!    - Single-TU `-c` and device-only invocations under any persona (`cc`, `gcc`, `c++`, `g++`, `clang`, `nvcc`,
//!      `gpucc-ng`) automatically forward to `GPUCC_SOCKET` when set and reachable, atomically
//!      writing `.o` and `.d` artifacts in the client's working directory, and fall back
//!      **seamlessly and silently** to normal in-process compilation when unset or unreachable.

mod memo;

use std::any::Any;
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::net::UnixStream;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use gpucc_algebra::{ComputeBackend, ParallelCpuBackend};
use gpucc_driver::{
    CoalescerClient, CoalescerConfig, CoalescerMetrics, CoalescerServer, CoalescerServerHandle,
    CompileRequest, ContentDigest128, DaemonCliOptions, DepfileOptions, DriverEnv, NvccPhase,
    OrderedDriverItem, ParsedCommand, SourceInputKind, TargetArch as CliTargetArch,
    TuCompileResult, compute_abi_flags_digest, derive_depfile_output_path, format_depfile,
    join_cwd_preserving_curdir,
};
use gpucc_hal::{
    BackendStatsSnapshot, HalConfig, HybridBackend, SelectionEnv, select_backend_with,
};
use gpucc_ir::{FrontendOptions, TargetArch as IrTargetArch};
use gpucc_preproc::{HeaderCache, HeaderCacheStats, PpTokenKind};

use self::memo::{ArtifactMemo, artifact_key};
use crate::parse_wave::{WaveInput, WaveTu};
use crate::timing::{Phase, PhaseClock, PhaseTimings};
use crate::toolchain::{
    CwdPathMapper, DriverEarlyOutcome, NgDriverInvocation, has_time_report_flag,
    parse_driver_argv_with_env_and_cwd, split_driver_env,
};
use crate::{
    NgBuildReport, PreprocessedTuEntry, PtxAssembler, TuPreprocessor, compile_single_tu_object,
    effective_gencode_specs, effective_pic, emit_device_phase_tus, map_host_targets,
    validate_single_tu_syntax,
};

/// Environment variable pointing compiler driver invocations at a live resident daemon socket.
pub const GPUCC_SOCKET_ENV: &str = "GPUCC_SOCKET";

// The existing coalescer frame has no extension fields. Only an ng client
// advertises support for a private timings record on successful responses.
const TIMINGS_RECORD_ARG: &str = "--__gpucc-ng-timings-v1";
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
    /// Wave totals include the fused lex/delimiter stages inside parse
    /// submissions. `backend().stats()` is the raw HAL snapshot (dispatches
    /// but no generic fused-wave accounting for those submissions).
    pub hal: BackendStatsSnapshot,
    pub fused_prescan_waves: u64,
    pub fused_prescan_bytes: u64,
    pub parse_queue_submits: u64,
    pub parse_tokens: u64,
    pub cir_tus: u64,
    /// Successful Stage 3 requests, including artifact memo hits.
    pub compiled_tus: u64,
    pub memo_hits: u64,
}

#[derive(Default)]
struct DaemonState {
    fused_prescan_waves: AtomicU64,
    fused_prescan_bytes: AtomicU64,
    parse_queue_submits: AtomicU64,
    parse_tokens: AtomicU64,
    cir_tus: AtomicU64,
    compiled_tus: AtomicU64,
    memo_hits: AtomicU64,
    memo: ArtifactMemo,
}

/// Live handle to an in-process resident `gpucc-ng` micro-batch coalescing daemon.
pub struct ResidentDaemonHandle {
    socket_path: PathBuf,
    header_cache: Arc<HeaderCache>,
    backend: Arc<HybridBackend>,
    state: Arc<DaemonState>,
    stop_signal: Arc<(Mutex<bool>, Condvar)>,
    _daemon_pool: Option<Arc<rayon::ThreadPool>>,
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
        let fused_prescan_waves = self.state.fused_prescan_waves.load(Ordering::Relaxed);
        let fused_prescan_bytes = self.state.fused_prescan_bytes.load(Ordering::Relaxed);
        let parse_queue_submits = self.state.parse_queue_submits.load(Ordering::Relaxed);
        // The HAL currently records only vkCmdDispatch for ParseWave. Account
        // for its lex + delimiter work once here, on both CPU and GPU routes.
        // Don't count warmup, memo hits or empty inputs, or infer dispatches
        // from wave size; queue_submits is the actual device count.
        let mut hal = self.backend.stats();
        hal.fused_waves += fused_prescan_waves;
        hal.fused_lex_dyck_waves += fused_prescan_waves;
        hal.fused_source_bytes += fused_prescan_bytes;
        hal.fused_gpu_waves += parse_queue_submits;
        ResidentDaemonMetrics {
            coalescer,
            header_cache: self.header_cache.stats(),
            hal,
            fused_prescan_waves,
            fused_prescan_bytes,
            parse_queue_submits,
            parse_tokens: self.state.parse_tokens.load(Ordering::Relaxed),
            cir_tus: self.state.cir_tus.load(Ordering::Relaxed),
            compiled_tus: self.state.compiled_tus.load(Ordering::Relaxed),
            memo_hits: self.state.memo_hits.load(Ordering::Relaxed),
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

    // Hash the running executable once outside the wave pool. Never block
    // parallel workers on another worker doing nested Rayon BLAKE3 work.
    let _ = memo::compiler_digest();
    let header_cache = Arc::new(HeaderCache::new());
    let backend = select_backend_with(HalConfig::default(), SelectionEnv::from_process_env());
    if backend.is_vulkan() {
        // Compile the parse shaders outside the first client's critical path.
        backend.gpu_parse_frontend_wave(&[b"int warm;", b"int f(void){return 0;}"])?;
        backend.reset_stats();
    }
    let backend = Arc::new(backend);
    let state = Arc::new(DaemonState::default());
    let stop_signal = Arc::new((Mutex::new(false), Condvar::new()));
    let daemon_pool = rayon::ThreadPoolBuilder::new()
        .thread_name(|i| format!("gpucc-daemon-{i}"))
        .build()
        .ok()
        .map(Arc::new);

    // Re-check immediately prior to `CoalescerServer::start` so a concurrent daemon startup during
    // Vulkan warmup can never unlink a newly live listener's socket.
    prepare_daemon_socket_path(&socket_path)?;

    let hc_cb = Arc::clone(&header_cache);
    let be_cb = Arc::clone(&backend);
    let state_cb = Arc::clone(&state);
    let stop_cb = Arc::clone(&stop_signal);
    let pool_cb = daemon_pool.clone();

    let server = CoalescerServer::start(cfg, move |_, reqs| {
        execute_coalesced_wave(
            reqs,
            &hc_cb,
            &be_cb,
            &state_cb,
            &stop_cb,
            pool_cb.as_deref(),
        )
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
        state,
        stop_signal,
        _daemon_pool: daemon_pool,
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
    // A dependency target or other operand may have a reserved spelling.
    req.source_path == SHUTDOWN_SENTINEL_SOURCE
        && matches!(req.argv.as_slice(), [_, flag] if flag == SHUTDOWN_SENTINEL_FLAG)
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
            let base_dir = if dir.is_relative() {
                join_cwd_preserving_curdir(cwd, &dir)
            } else {
                dir
            };
            let cand = base_dir.join(prog);
            if fs::metadata(&cand).is_ok_and(|m| m.is_file() && m.mode() & 0o111 != 0) {
                return cand;
            }
        }
    }
    prog.to_path_buf()
}

/// Restore only filenames the daemon actually synthesized. A CWD prefix can
/// also occur in an unrelated string literal, in a comment or in a #line name;
/// none of those should change either the object or an assembler `.file`.
pub(crate) fn remap_file_tokens(
    fs_path: &Path,
    logical_source: &Path,
    mapper: &CwdPathMapper,
    stream: &mut gpucc_preproc::PreprocTokenStream,
) {
    use gpucc_preproc::make_c_string_literal;
    if !stream
        .tokens
        .iter()
        .any(|t| matches!(&t.kind, PpTokenKind::StringLit(s) if s.starts_with("\"/")))
    {
        return;
    }
    // __BASE_FILE__ can be expanded from an included header as well.
    let root = make_c_string_literal(&fs_path.to_string_lossy());
    let source = make_c_string_literal(&logical_source.to_string_lossy());
    let names: Vec<_> = stream
        .files
        .entries()
        .iter()
        .map(|file| {
            let path = file.physical_path.as_deref()?;
            if path == fs_path || path.as_os_str() != Path::new(&file.logical_name).as_os_str() {
                return None;
            }
            let mapped = mapper.map_included_path(path);
            (mapped != file.logical_name).then(|| {
                (
                    make_c_string_literal(&file.logical_name),
                    make_c_string_literal(&mapped),
                )
            })
        })
        .collect();
    for token in &mut stream.tokens {
        if let PpTokenKind::StringLit(literal) = &mut token.kind {
            if *literal == root {
                literal.clone_from(&source);
            } else if let Some((original, mapped)) = &names[token.file_id.index()]
                && literal == original
            {
                literal.clone_from(mapped);
            }
        }
    }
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
    timings_record: bool,
    diagnostics: String,
}

struct PreprocessedDaemonJob {
    job: ParsedDaemonJob,
    tu: PreprocessedTuEntry,
    depfile_bytes: Option<Vec<u8>>,
    clock: PhaseClock,
    resolved_ptxas: Option<PathBuf>,
    effective_pic: bool,
    memo_key: Option<memo::ArtifactKey>,
}

// Stage 1 (including normalization) runs in the per-client panic boundary.
// Key the memo on the exact inputs to normalization so warm hits skip it
// entirely, and so a malformed sibling cannot prevent a warm reply.
struct PreparedJob {
    ready: PreprocessedDaemonJob,
    stage: PreparedStage,
}
enum PreparedStage {
    PreprocessOnly,
    MemoHit((Vec<u8>, usize)),
    // No Stage 2 input for C++, CUDA, assembly, or device-only emission.
    Compile(Option<WaveInput>),
}

impl ParsedDaemonJob {
    fn result(
        self,
        output: Result<(Vec<u8>, usize), String>,
        depfile_bytes: Option<Vec<u8>>,
        clock: PhaseClock,
    ) -> TuCompileResult {
        let mut diagnostics = self.inv.verbose_banner.unwrap_or_default();
        diagnostics.push_str(&self.diagnostics);
        let timings = clock.finish();
        if self.timings_record
            && let Ok((_, images)) = &output
        {
            timings.append_record(&mut diagnostics, *images);
        } else if self.inv.time_report {
            diagnostics.push_str(&timings.to_string());
        }
        match output {
            Ok((output_bytes, _)) => TuCompileResult {
                exit_code: 0,
                diagnostics,
                output_bytes,
                depfile_bytes,
            },
            Err(e) => format_tu_error(&self.prog_name, Some(&diagnostics), &e),
        }
    }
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
    let (mut clean_argv, env) = split_driver_env(&req.argv);
    let timings_record = clean_argv.get(1).is_some_and(|a| a == TIMINGS_RECORD_ARG);
    if timings_record {
        clean_argv.remove(1);
    }

    let mut inv = match parse_driver_argv_with_env_and_cwd(&clean_argv, &env, Some(&cwd)) {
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

    // The server's environment is never a client's timing preference, even
    // for a raw RPC or on a compilation error. CLI clients forward their opt-in.
    inv.time_report = has_time_report_flag(&inv.parsed);
    let prog_name = inv.parsed.prog_name.clone();
    let banner = inv.verbose_banner.as_deref();

    if inv.parsed.ordered_items.is_empty() {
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
            "textual host `-S` emission is not supported (`gpucc-codegen` emits ELF64 machine code directly; use `-c` or `--target=nvptx64`)",
        ));
    }
    if !emits_compile_artifact(&inv.parsed)
        && !inv.parsed.preprocess_only
        && !inv.parsed.depfile.preprocess_only
        && !inv.parsed.hosted.syntax_only
    {
        return Err(format_tu_error(
            &prog_name,
            banner,
            "resident coalescing daemon handles single-TU `-c`, `-S`, `-E`, and `-fsyntax-only` requests (not multi-file link steps)",
        ));
    }
    let mut source_items = Vec::new();
    let mut saw_external_object = false;
    for item in &inv.parsed.ordered_items {
        match item {
            OrderedDriverItem::Source {
                path,
                kind,
                explicit_lang,
            } => source_items.push((path, *kind, explicit_lang)),
            OrderedDriverItem::ExternalObject { .. } => saw_external_object = true,
            OrderedDriverItem::Library { .. }
            | OrderedDriverItem::LinkerScript { .. }
            | OrderedDriverItem::StartGroup
            | OrderedDriverItem::EndGroup => {}
        }
    }
    if saw_external_object {
        return Err(format_tu_error(
            &prog_name,
            banner,
            "CompileRequest input is not a compilable disk source file",
        ));
    }
    if source_items.len() != 1 {
        return Err(format_tu_error(
            &prog_name,
            banner,
            "resident coalescing daemon expects exactly one source translation unit per CompileRequest",
        ));
    }

    let (logical_source, source_kind, explicit_lang) = match source_items[0] {
        (path, kind, explicit_lang) if path != Path::new("-") => {
            (path.clone(), kind, explicit_lang.clone())
        }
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
        timings_record,
        diagnostics: String::new(),
    })
}

fn panic_payload_message(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

fn run_in_daemon_pool<R: Send>(
    pool: Option<&rayon::ThreadPool>,
    op: impl FnOnce() -> R + Send,
) -> R {
    match pool {
        Some(p) => p.install(op),
        None => op(),
    }
}

#[cfg(test)]
static TEST_PANIC_INJECTOR: Mutex<Option<(u8, String)>> = Mutex::new(None);

#[cfg(test)]
fn maybe_trigger_test_panic(stage: u8, source_label: &str) {
    let guard = TEST_PANIC_INJECTOR.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((want_stage, ref needle)) = *guard
        && want_stage == stage
        && source_label.contains(needle.as_str())
    {
        drop(guard);
        panic!("simulated stage-{stage} internal compiler panic on {source_label}");
    }
}

fn execute_coalesced_wave(
    reqs: &[CompileRequest],
    header_cache: &Arc<HeaderCache>,
    backend: &Arc<HybridBackend>,
    state: &DaemonState,
    stop_signal: &Arc<(Mutex<bool>, Condvar)>,
    daemon_pool: Option<&rayon::ThreadPool>,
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
    // to each client's `req.cwd` over `daemon_pool` (isolated from any caller global `rayon` pool)
    // with per-client `catch_unwind` so a panic in one TU never aborts sibling TUs in the wave!
    let before = header_cache.stats();
    let preproc_outcomes: Vec<Result<PreparedJob, (usize, TuCompileResult)>> =
        run_in_daemon_pool(daemon_pool, || {
            active_reqs
                .into_par_iter()
                .map(|(req_idx, req)| {
                    let prog_fb = prog_name_from_argv(&req.argv).to_string();
                    match panic::catch_unwind(AssertUnwindSafe(|| {
                        #[cfg(test)]
                        maybe_trigger_test_panic(1, &req.source_path);
                        match parse_single_daemon_request(req_idx, req) {
                            Ok(job) => {
                                let mut ready = preprocess_daemon_job(job, header_cache)?;
                                let parsed = &ready.job.inv.parsed;
                                let bypass = ready.tu.is_cxx || ready.tu.kind.is_assembly();
                                let stage =
                                    if parsed.preprocess_only || parsed.depfile.preprocess_only {
                                        PreparedStage::PreprocessOnly
                                    } else if let Some(artifact) = memo_lookup(&mut ready, state) {
                                        PreparedStage::MemoHit(artifact)
                                    } else if bypass {
                                        PreparedStage::Compile(None)
                                    } else {
                                        match WaveInput::prepare(&mut ready.tu, &ready.clock) {
                                            Ok(input) => PreparedStage::Compile(Some(input)),
                                            Err(e) => {
                                                return Err((
                                                    req_idx,
                                                    ready.job.result(
                                                        Err(e),
                                                        ready.depfile_bytes,
                                                        ready.clock,
                                                    ),
                                                ));
                                            }
                                        }
                                    };
                                Ok(PreparedJob { ready, stage })
                            }
                            Err(early_or_err) => Err((req_idx, early_or_err)),
                        }
                    })) {
                        Ok(res) => res,
                        Err(payload) => {
                            let msg = format!(
                                "internal compiler panic during preprocess: {}",
                                panic_payload_message(&*payload)
                            );
                            Err((req_idx, format_tu_error(&prog_fb, None, &msg)))
                        }
                    }
                })
                .collect()
        });

    // HeaderCache counters are shared and atomic. Take one delta for the
    // entire parallel wave rather than mixing cumulative totals into each TU.
    let after = header_cache.stats();
    let cache_delta = HeaderCacheStats {
        cached_units: after.cached_units,
        unit_cache_hits: after.unit_cache_hits - before.unit_cache_hits,
        unit_cache_misses: after.unit_cache_misses - before.unit_cache_misses,
        pragma_once_skips: after.pragma_once_skips - before.pragma_once_skips,
        include_guard_skips: after.include_guard_skips - before.include_guard_skips,
    };
    let mut inputs = Vec::with_capacity(preproc_outcomes.len());
    let mut ready_jobs = Vec::with_capacity(preproc_outcomes.len());
    for outcome in preproc_outcomes {
        match outcome {
            Ok(PreparedJob { mut ready, stage }) => {
                ready.clock.stats.header_cache = cache_delta;
                let req_idx = ready.job.req_idx;
                let output = match stage {
                    PreparedStage::PreprocessOnly => {
                        let parsed = &ready.job.inv.parsed;
                        if parsed.depfile.enabled && parsed.depfile.preprocess_only {
                            let bytes = if parsed.depfile.output_file.is_none()
                                && parsed.output.is_none()
                            {
                                ready.depfile_bytes.clone().unwrap_or_default()
                            } else {
                                Vec::new()
                            };
                            (bytes, 0)
                        } else {
                            let mut text = ready.tu.raw_preproc_text;
                            if !text.is_empty() && !text.ends_with('\n') {
                                text.push('\n');
                            }
                            (text.into_bytes(), 0)
                        }
                    }
                    PreparedStage::MemoHit(hit) => {
                        state.compiled_tus.fetch_add(1, Ordering::Relaxed);
                        hit
                    }
                    PreparedStage::Compile(input) => {
                        let lane = input.map(|input| {
                            let lane = inputs.len();
                            inputs.push(input);
                            lane
                        });
                        ready_jobs.push((ready, lane));
                        continue;
                    }
                };
                final_results[req_idx] = Some(ready.job.result(
                    Ok(output),
                    ready.depfile_bytes,
                    ready.clock,
                ));
            }
            Err((req_idx, err_res)) => {
                final_results[req_idx] = Some(err_res);
            }
        }
    }

    if !ready_jobs.is_empty() {
        // Stage 2: exactly one submission across C misses. A failure here
        // affects only clients consuming those columns; memo hits, raw
        // assembly and other languages never depend on this submission.
        let parse_wave = if inputs.is_empty() {
            None
        } else {
            let _timers: Vec<_> = ready_jobs
                .iter()
                .filter(|(_, lane)| lane.is_some())
                .map(|(j, _)| j.clock.start(Phase::FrontendMir))
                .collect();
            let wave_inputs: Vec<_> = inputs.iter().map(WaveInput::as_bytes).collect();
            Some(
                panic::catch_unwind(AssertUnwindSafe(|| {
                    run_in_daemon_pool(daemon_pool, || {
                        backend.gpu_parse_frontend_wave(&wave_inputs)
                    })
                }))
                .unwrap_or_else(|payload| {
                    Err(format!(
                        "internal compiler panic during parse wave: {}",
                        panic_payload_message(&*payload)
                    ))
                }),
            )
        };
        if let Some(Ok(wave)) = &parse_wave
            && wave.report.source_bytes != 0
        {
            state.fused_prescan_waves.fetch_add(1, Ordering::Relaxed);
            state
                .fused_prescan_bytes
                .fetch_add(wave.report.source_bytes as u64, Ordering::Relaxed);
            state
                .parse_tokens
                .fetch_add(wave.report.token_count as u64, Ordering::Relaxed);
            state
                .parse_queue_submits
                .fetch_add(u64::from(wave.report.queue_submits), Ordering::Relaxed);
        }

        // Stage 3: Parallel per-TU compilation to `.o` (or `-fsyntax-only` / PTX / fatbin / cubin)
        // sharing the resident `HybridBackend` for large GPU-eligible TUs and sizing per-TU CPU
        // threads so `outer_workers * inner_threads <= hw_threads` (zero nested thread thrashing!).
        let outer_workers = ready_jobs.len().min(hw_threads).max(1);
        let inner_cpu_threads = (hw_threads / outer_workers).max(1);
        let per_tu_cpu = ParallelCpuBackend::with_threads(inner_cpu_threads);
        let use_hal = backend.is_vulkan() || ready_jobs.len() == 1;

        let compiled_outcomes: Vec<(usize, TuCompileResult)> =
            run_in_daemon_pool(daemon_pool, || {
                ready_jobs
                    .into_par_iter()
                    .map(|(ready, lane)| {
                        let req_idx = ready.job.req_idx;
                        let prog_name = ready.job.prog_name.clone();
                        let banner = ready.job.inv.verbose_banner.clone();
                        let src_label = ready.job.logical_source.to_string_lossy().into_owned();
                        let res = match panic::catch_unwind(AssertUnwindSafe(|| {
                            #[cfg(test)]
                            maybe_trigger_test_panic(3, &src_label);
                            let lane = lane
                                .map(|idx| {
                                    let _phase = ready.clock.start(Phase::FrontendMir);
                                    let wave = parse_wave
                                        .as_ref()
                                        .ok_or("missing parse wave")?
                                        .as_ref()
                                        .map_err(Clone::clone)?;
                                    let lane = inputs[idx].lane(wave, idx)?;
                                    Ok::<_, String>(lane.uses_cir(&ready.tu).then_some(lane))
                                })
                                .transpose()
                                .map(Option::flatten);
                            match lane {
                                Ok(view) if use_hal => {
                                    compile_daemon_job(ready, view, &**backend, state)
                                }
                                Ok(view) => compile_daemon_job(ready, view, &per_tu_cpu, state),
                                Err(e) => {
                                    ready.job.result(Err(e), ready.depfile_bytes, ready.clock)
                                }
                            }
                        })) {
                            Ok(res) => res,
                            Err(payload) => {
                                let msg = format!(
                                    "internal compiler panic during codegen of `{src_label}`: {}",
                                    panic_payload_message(&*payload)
                                );
                                format_tu_error(&prog_name, banner.as_deref(), &msg)
                            }
                        };
                        if res.exit_code == 0 {
                            state.compiled_tus.fetch_add(1, Ordering::Relaxed);
                        }
                        (req_idx, res)
                    })
                    .collect()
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
    mut job: ParsedDaemonJob,
    hc: &Arc<HeaderCache>,
) -> Result<PreprocessedDaemonJob, (usize, TuCompileResult)> {
    let mut clock = PhaseClock::new();
    let req_idx = job.req_idx;
    let parsed = &job.inv.parsed;
    let h = &parsed.hosted;
    let gencodes = effective_gencode_specs(parsed);
    let sm_number = gencodes[0].sm_number;
    let effective_pic = effective_pic(parsed);

    let preproc = clock.start(Phase::Preproc);
    let tu = TuPreprocessor {
        inv: &job.inv,
        env: &job.env,
        cwd: Some(&job.cwd),
        cache: hc,
        sm_number,
        effective_pic,
    }
    .ingest(
        0,
        &job.logical_source,
        job.source_kind,
        job.explicit_lang.as_deref(),
    );
    drop(preproc);
    let mut tu = match tu {
        Ok(tu) => tu,
        Err(e) => return Err((req_idx, job.result(Err(e), None, clock))),
    };
    clock.stats.expanded_tokens = tu.expanded_tokens;

    let depfile_bytes = if parsed.depfile.enabled {
        let dep_text = format_depfile(
            &parsed.depfile,
            &job.logical_source,
            parsed.output.as_deref(),
            &tu.dep_includes,
        );
        Some(dep_text.into_bytes())
    } else {
        None
    };

    let resolved_ptxas = h
        .ptxas_bin
        .as_deref()
        .map(|p| resolve_program_in_cwd_and_path(&job.cwd, p, job.env.path.as_deref()));
    let key_start = Instant::now();
    let memo_key = artifact_key(
        &job,
        &tu,
        effective_pic,
        sm_number,
        resolved_ptxas.as_deref(),
    );
    if memo_key.is_some() {
        clock.stats.memo_key_us = key_start.elapsed().as_micros() as u64;
    }
    job.diagnostics = std::mem::take(&mut tu.diagnostics);
    Ok(PreprocessedDaemonJob {
        job,
        tu,
        depfile_bytes,
        clock,
        resolved_ptxas,
        effective_pic,
        memo_key,
    })
}

fn memo_lookup(ready: &mut PreprocessedDaemonJob, state: &DaemonState) -> Option<(Vec<u8>, usize)> {
    if let Some(key) = ready.memo_key
        && key.still_current(ready.resolved_ptxas.as_deref())
    {
        let start = Instant::now();
        let hit = state.memo.get(key.digest, &mut ready.job.diagnostics);
        ready.clock.stats.memo_lookup_us = start.elapsed().as_micros() as u64;
        if let Some(artifact) = hit {
            state.memo_hits.fetch_add(1, Ordering::Relaxed);
            ready.clock.stats.memo_hit = true;
            return Some(artifact);
        }
    }
    None
}

fn compile_daemon_job<B: ComputeBackend>(
    mut ready: PreprocessedDaemonJob,
    lane: Option<WaveTu<'_>>,
    backend: &B,
    state: &DaemonState,
) -> TuCompileResult {
    let mut tool_diagnostics = String::new();
    let result = compile_artifact(&ready, lane, backend, &mut tool_diagnostics, state);
    if let (Some(key), Ok((bytes, images))) = (ready.memo_key, &result)
        && key.still_current(ready.resolved_ptxas.as_deref())
    {
        state
            .memo
            .insert(key.digest, bytes, *images, &tool_diagnostics);
    }
    ready.job.diagnostics.push_str(&tool_diagnostics);
    ready.job.result(result, ready.depfile_bytes, ready.clock)
}

fn compile_artifact<B: ComputeBackend>(
    ready: &PreprocessedDaemonJob,
    lane: Option<WaveTu<'_>>,
    backend: &B,
    tool_diagnostics: &mut String,
    state: &DaemonState,
) -> Result<(Vec<u8>, usize), String> {
    let parsed = &ready.job.inv.parsed;
    let h = &parsed.hosted;
    let (ir_arch, host_elf_arch) = map_host_targets(parsed.target)?;
    let gencodes = effective_gencode_specs(parsed);
    let char_is_unsigned = h
        .char_unsigned_override
        .unwrap_or_else(|| ir_arch.plain_char_is_unsigned());
    let fe_opts = FrontendOptions { char_is_unsigned };

    if h.syntax_only {
        validate_single_tu_syntax(&ready.tu, lane, ir_arch, &fe_opts, backend, &ready.clock)?;
        if lane.is_some() {
            state.cir_tus.fetch_add(1, Ordering::Relaxed);
        }
        return Ok((Vec::new(), 0));
    }

    let assembler = ready.resolved_ptxas.as_deref().map(|bin| PtxAssembler {
        bin,
        cwd: Some(&ready.job.cwd),
        path: ready.job.env.path.as_deref(),
        diagnostics: Some(tool_diagnostics),
    });
    if ir_arch == IrTargetArch::Ptx
        || matches!(
            parsed.nvcc_phase,
            NvccPhase::Ptx | NvccPhase::Fatbin | NvccPhase::Cubin
        )
    {
        let result = emit_device_phase_tus(
            std::slice::from_ref(&ready.tu),
            &[lane],
            parsed.nvcc_phase,
            &gencodes,
            assembler,
            parsed.gpu_rdc,
            backend,
            &ready.clock,
        )
        .map(|(bytes, images, _)| (bytes, images));
        if result.is_ok() && lane.is_some() {
            state.cir_tus.fetch_add(1, Ordering::Relaxed);
        }
        return result;
    }

    let result = compile_single_tu_object(
        &ready.tu,
        0,
        lane,
        ir_arch,
        host_elf_arch,
        &fe_opts,
        ready.effective_pic,
        parsed.freestanding,
        parsed.gpu_rdc,
        &gencodes,
        assembler,
        backend,
        &ready.clock,
    );
    if lane.is_some() && result.is_ok() {
        state.cir_tus.fetch_add(1, Ordering::Relaxed);
    }
    result
}

// ============================================================================
// Transparent Zero-Config `GPUCC_SOCKET` Client Routing
// ============================================================================

/// Compute the ABI wave key `(target_arch, codegen_abi_flags_digest)` used by `CoalescerServer`
/// so mixed-ISA or mixed-PIC/RDC invocations partition cleanly while compatible C, C++, and CUDA
/// `-c` invocations coalesce into one shared compilation wave.
pub fn compute_invocation_wave_digest(inv: &NgDriverInvocation) -> (String, ContentDigest128) {
    let h = &inv.parsed.hosted;
    let target_str = inv.parsed.target.canonical_name().to_string();
    let effective_pic = effective_pic(&inv.parsed);
    let gencodes = effective_gencode_specs(&inv.parsed);

    let mut abi_flags = Vec::with_capacity(inv.parsed.codegen_abi_flags.len() + 6);
    abi_flags.push(format!("pic={effective_pic}"));
    abi_flags.push(format!("freestanding={}", inv.parsed.freestanding));
    abi_flags.push(format!("rdc={}", inv.parsed.gpu_rdc));
    if let Some(cu) = h.char_unsigned_override {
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
        // `Preprocessor` and `gpucc-fe`; exclude them from the wave partition key so mixed C/C++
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

// nvlink is only invoked during whole-program linking. Neither the router nor
// the artifact memo may handle a link (even a mixed `-dlink -c` request).
fn emits_compile_artifact(parsed: &ParsedCommand) -> bool {
    parsed.nvcc_phase != NvccPhase::DeviceLink
        && (parsed.compile_only
            || parsed.target == CliTargetArch::Nvptx64
            || matches!(
                parsed.nvcc_phase,
                NvccPhase::Ptx | NvccPhase::Fatbin | NvccPhase::Cubin
            ))
        && !parsed.preprocess_only
        && !parsed.depfile.preprocess_only
        && !parsed.hosted.syntax_only
        && (!parsed.assemble_only || parsed.target == CliTargetArch::Nvptx64)
}

fn single_tu_compile_source(inv: &NgDriverInvocation) -> Option<&Path> {
    let parsed = &inv.parsed;
    if !emits_compile_artifact(parsed) || parsed.hosted.use_vulkan_lex_prescan || parsed.dry_run {
        return None;
    }
    let mut single_source: Option<&Path> = None;
    for item in &parsed.ordered_items {
        match item {
            OrderedDriverItem::Source { path, .. } if path != Path::new("-") => {
                if single_source.is_some() {
                    return None;
                }
                single_source = Some(path.as_path());
            }
            OrderedDriverItem::Source { .. } | OrderedDriverItem::ExternalObject { .. } => {
                return None;
            }
            OrderedDriverItem::Library { .. }
            | OrderedDriverItem::LinkerScript { .. }
            | OrderedDriverItem::StartGroup
            | OrderedDriverItem::EndGroup => {}
        }
    }
    single_source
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

fn derive_single_tu_output(inv: &NgDriverInvocation, source_path: &Path) -> PathBuf {
    if let Some(explicit) = &inv.parsed.output {
        explicit.clone()
    } else if inv.parsed.nvcc_phase == NvccPhase::Fatbin {
        PathBuf::from("a.fatbin")
    } else if inv.parsed.nvcc_phase == NvccPhase::Cubin {
        PathBuf::from("a.cubin")
    } else if inv.parsed.target == CliTargetArch::Nvptx64 {
        PathBuf::from("a.ptx")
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
    // The client, never the daemon, owns stdout. Use the binary stream, not
    // print! (objects and fatbins are arbitrary bytes, including NULs).
    if target == Path::new("-") {
        let mut out = io::stdout().lock();
        return out
            .write_all(bytes)
            .and_then(|()| out.flush())
            .map_err(|e| format!("failed writing artifact to stdout: {e}"));
    }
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

    // Don't embed the target name: it may already be NAME_MAX bytes. Never
    // fall back to truncating an existing regular file on a staging error.
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp_path =
        target.with_file_name(format!(".gpucc_dtmp_{}_{seq}_{nanos}", std::process::id()));
    // create_new applies the *client's* umask, including on a memo hit, and
    // prevents a preexisting scratch file or symlink from being overwritten.
    let mut file = fs::File::create_new(&tmp_path)
        .map_err(|e| format!("failed staging `{}`: {e}", target.display()))?;
    let commit = || -> io::Result<()> {
        file.write_all(bytes)?;
        if executable {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(0o755))?;
        }
        drop(file);
        fs::rename(&tmp_path, target)
    };
    commit().map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("failed writing `{}`: {e}", target.display())
    })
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
/// `-c` or device-only compilation job, route the compilation transparently over `CoalescerClient`.
///
/// Returns:
/// - `None` when `GPUCC_SOCKET` is unset, empty, not eligible, or unreachable (`NotFound`,
///   `ConnectionRefused`, etc.) so the caller falls back **seamlessly and silently** to normal
///   in-process compilation!
/// - `Some(Ok(report))` when the daemon compiled the TU (`exit_code == 0`) and the client wrote
///   the object or device artifact (and `.d` depfile if enabled).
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

    let out_path = derive_single_tu_output(inv, source_path);
    let (target_arch, codegen_abi_flags_digest) = compute_invocation_wave_digest(inv);

    let argv0 = raw_argv
        .first()
        .cloned()
        .unwrap_or_else(|| inv.parsed.prog_name.clone());
    let mut env = DriverEnv::from_process_env();
    env.args_preexpanded = true;
    let synth_env = env.encode_to_synthetic_args();
    let mut forwarded_argv =
        Vec::with_capacity(3 + synth_env.len() + inv.parsed.expanded_cli_args.len());
    forwarded_argv.push(argv0);
    forwarded_argv.extend(synth_env);
    forwarded_argv.push(TIMINGS_RECORD_ARG.to_string());
    if inv.time_report && !has_time_report_flag(&inv.parsed) {
        forwarded_argv.push("-ftime-report".to_string());
    }
    forwarded_argv.extend(inv.parsed.expanded_cli_args.iter().cloned());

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
    let mut resp = CoalescerClient::compile(&sock_path, &req).ok()?;

    if resp.exit_code != 0 {
        let code = if resp.exit_code > 0 {
            resp.exit_code
        } else {
            1
        };
        let clean_msg = strip_prog_error_envelope(&inv.parsed.prog_name, &resp.diagnostics);
        return Some(Err((code, clean_msg)));
    }

    let record = PhaseTimings::take_record(&mut resp.diagnostics);
    if !resp.diagnostics.is_empty() {
        eprint!("{}", resp.diagnostics);
        let _ = io::stderr().flush();
    }

    let written = (|| {
        if let Some(dep_out) = effective_depfile_output_path(
            &inv.parsed.depfile,
            source_path,
            inv.parsed.output.as_deref(),
        ) {
            let dep_bytes = resp
                .depfile_bytes
                .as_deref()
                .ok_or_else(|| "daemon response missing requested depfile".to_string())?;
            write_artifact_atomic(&dep_out, dep_bytes)
                .map_err(|e| format!("failed writing depfile `{}`: {e}", dep_out.display()))?;
        }
        write_artifact_atomic(&out_path, &resp.output_bytes)
    })();

    // Include transport, coalescing delay and output writes in client wall time.
    // Older servers may not return a structured record.
    let total_wall_us = t0.elapsed().as_micros() as u64;
    let (mut phase_timings, fatbin_images_packed) = record.unwrap_or_default();
    phase_timings.total_wall_us = total_wall_us;
    if record.is_some() && inv.time_report {
        eprint!("{phase_timings}");
    }
    if let Err(e) = written {
        return Some(Err((1, e)));
    }
    Some(Ok(NgBuildReport {
        output_path: out_path,
        compiled_source_tus: 1,
        fatbin_images_packed,
        total_wall_us,
        phase_timings,
        ..NgBuildReport::default()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    fn request(src: &str, flags: &[&str]) -> CompileRequest {
        let env = DriverEnv {
            nix_cc_wrapper_active: true,
            args_preexpanded: true,
            ..DriverEnv::default()
        };
        let mut argv = vec!["gcc".to_string()];
        argv.extend(env.encode_to_synthetic_args());
        argv.extend(flags.iter().map(|s| s.to_string()));
        argv.push("--freestanding".to_string());
        argv.push(src.to_string());
        CompileRequest {
            cwd: "/client".into(),
            source_path: src.into(),
            output_path: "test.o".into(),
            target_arch: CliTargetArch::host_default().canonical_name().to_string(),
            codegen_abi_flags_digest: ContentDigest128::ZERO,
            tu_closure_digest: ContentDigest128::ZERO,
            argv,
        }
    }

    fn preprocess(cache: &Arc<HeaderCache>, src: &str, flags: &[&str]) -> PreprocessedDaemonJob {
        let job = parse_single_daemon_request(0, &request(src, flags)).unwrap();
        preprocess_daemon_job(job, cache).unwrap()
    }

    #[test]
    fn mixed_wave_keeps_lane_indices_and_charges_only_participants() {
        let cache = Arc::new(HeaderCache::new());
        let backend = Arc::new(HybridBackend::cpu_only(ParallelCpuBackend::default()));
        let state = DaemonState::default();
        let signal = Arc::new((Mutex::new(false), Condvar::new()));
        let run = |requests: &[CompileRequest]| {
            execute_coalesced_wave(requests, &cache, &backend, &state, &signal, None)
        };
        let inputs = [
            ("hit.c", "int cached(void){return 41;}"),
            ("broken.c", "int bad(void){return missing;}"),
            ("data.s", ".data\n.long 42\n"),
            ("ok.c", "int fresh(void){return 42;}"),
            (
                "vla.c",
                "int dyn(int n){int x=2, buf[n];buf[0]=x;return sizeof buf+buf[0];}",
            ),
            ("pp.c", "#define N 5\nint n=N;"),
            ("bad_norm.c", "#pragma pack(push,1)\nint n;"),
            ("other.cpp", "extern \"C\" int other(){return 3;}"),
        ];
        let requests: Vec<_> = inputs
            .iter()
            .map(|&(path, src)| {
                cache.insert_virtual_file(format!("/client/{path}"), src.as_bytes());
                let mode = if path == "pp.c" { "-E" } else { "-c" };
                request(path, &[TIMINGS_RECORD_ARG, mode, "-ftime-report"])
            })
            .collect();
        let first = run(&requests[..1]);
        assert_eq!(first[0].exit_code, 0, "{}", first[0].diagnostics);
        let before = state.fused_prescan_bytes.load(Ordering::Relaxed);
        let mut replies = run(&requests);
        assert_eq!(replies.len(), inputs.len());
        for (idx, result) in replies.iter_mut().enumerate() {
            let path = inputs[idx].0;
            if matches!(path, "broken.c" | "bad_norm.c") {
                assert_ne!(result.exit_code, 0);
                assert!(result.diagnostics.contains(if idx == 1 {
                    "missing"
                } else {
                    "pragma pack"
                }));
                assert!(result.output_bytes.is_empty());
                continue;
            }
            assert_eq!(result.exit_code, 0, "{path}: {}", result.diagnostics);
            let (t, _) = PhaseTimings::take_record(&mut result.diagnostics).unwrap();
            assert!(result.diagnostics.is_empty());
            assert_eq!(t.memo_hit, idx == 0);
            assert!(
                t.preproc_us
                    + t.token_norm_us
                    + t.frontend_mir_us
                    + t.inline_asm_us
                    + t.codegen_elf_us
                    <= t.total_wall_us
            );
            assert_eq!(t.link_us, 0);
            if idx == 0 {
                assert_eq!(
                    t.token_norm_us + t.frontend_mir_us + t.inline_asm_us + t.codegen_elf_us,
                    0
                );
                assert_eq!(result.output_bytes, first[0].output_bytes);
            } else if matches!(path, "data.s" | "pp.c") {
                assert_eq!(t.token_norm_us + t.frontend_mir_us, 0);
            } else {
                assert!(t.frontend_mir_us > 0 && t.codegen_elf_us > 0);
            }
        }
        let bytes: usize = [1, 3, 4]
            .iter()
            .map(|&i| {
                let mut ready = preprocess(&cache, inputs[i].0, &["-c"]);
                WaveInput::prepare(&mut ready.tu, &ready.clock)
                    .unwrap()
                    .as_bytes()
                    .len()
            })
            .sum();
        assert_eq!(
            state.fused_prescan_bytes.load(Ordering::Relaxed) - before,
            bytes as u64
        );
        assert_eq!(state.memo_hits.load(Ordering::Relaxed), 1);
        assert_eq!(state.fused_prescan_waves.load(Ordering::Relaxed), 2);
        assert_eq!(state.cir_tus.load(Ordering::Relaxed), 3);
        assert_eq!(state.parse_queue_submits.load(Ordering::Relaxed), 0);
        let again = run(&requests[3..4]);
        assert_eq!(again[0].output_bytes, replies[3].output_bytes);
        assert_eq!(state.memo_hits.load(Ordering::Relaxed), 2);
        assert_eq!(state.fused_prescan_waves.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn daemon_ingests_tokens_and_prepares_normalized_lanes() {
        let cache = Arc::new(HeaderCache::new());
        cache.insert_virtual_file(
            "/client/test.c",
            br#"#include "test.h"
const char *file = __FILE__;
int n = 1+PLUS 2;
"#,
        );
        cache.insert_virtual_file("/client/test.h", b"#define PLUS +\n#pragma pack(pop)\n");
        cache.insert_virtual_file("/client/text.i", b"int raw;\n");
        cache.insert_virtual_file("/client/start.S", b"#define SYM main\n.text\n.globl SYM\n");
        let mut c = preprocess(&cache, "test.c", &["-c", "-MD"]);
        let expected = b"#pragma pack(pop)\nconst char *file = \"test.c\";\nint n = 1+ + 2;\n";
        assert_eq!(c.tu.raw_preproc_text.capacity(), 0);
        let stream = c.tu.preproc_tokens.as_ref().unwrap();
        assert!(stream.macros.is_empty());
        assert!(
            stream
                .token_file(&stream.tokens[0])
                .logical_name
                .ends_with("test.h")
        );
        let lane = WaveInput::prepare(&mut c.tu, &c.clock).unwrap();
        assert_eq!(
            lane.as_bytes(),
            b"const char *file = \"test.c\";\nint n = 1+ + 2;\n"
        );

        let deps = preprocess(&cache, "test.c", &["-M"]);
        assert!(deps.tu.raw_preproc_text.is_empty() && deps.tu.preproc_tokens.is_none());
        assert_eq!(deps.depfile_bytes, c.depfile_bytes);
        let e = preprocess(&cache, "test.c", &["-E"]);
        assert_eq!(e.tu.raw_preproc_text.as_bytes(), expected);
        assert!(e.tu.preproc_tokens.is_none());
        let mut asm = preprocess(&cache, "start.S", &["-c"]);
        assert_eq!(asm.tu.raw_preproc_text, ".text\n.globl main\n");
        assert!(asm.tu.preproc_tokens.is_none());
        let mut text = preprocess(&cache, "text.i", &["-c"]);
        assert!(
            WaveInput::prepare(&mut asm.tu, &asm.clock)
                .unwrap()
                .as_bytes()
                .is_empty()
        );
        assert_eq!(
            WaveInput::prepare(&mut text.tu, &text.clock)
                .unwrap()
                .as_bytes(),
            b"int raw;\n"
        );
    }

    fn compile_test_job(mut ready: PreprocessedDaemonJob, state: &DaemonState) -> TuCompileResult {
        if let Some(hit) = memo_lookup(&mut ready, state) {
            return ready.job.result(Ok(hit), ready.depfile_bytes, ready.clock);
        }
        let input = match WaveInput::prepare(&mut ready.tu, &ready.clock) {
            Ok(input) => input,
            Err(e) => return ready.job.result(Err(e), ready.depfile_bytes, ready.clock),
        };
        let wave = gpucc_vk::cpu_parse_frontend_wave(&[input.as_bytes()]).unwrap();
        let lane = input.lane(&wave, 0).unwrap();
        let lane = lane.uses_cir(&ready.tu).then_some(lane);
        compile_daemon_job(ready, lane, &gpucc_algebra::SequentialBackend, state)
    }

    #[test]
    fn every_c_dialect_uses_cir_for_objects_and_syntax_checks() {
        let cache = Arc::new(HeaderCache::new());
        let state = DaemonState::default();
        let dialects = [
            "c89",
            "gnu89",
            "iso9899:199409",
            "c99",
            "gnu99",
            "c11",
            "gnu11",
            "c17",
            "gnu17",
            "c23",
            "gnu23",
        ];
        for (i, dialect) in dialects.iter().enumerate() {
            let stem = format!("input{i}.c");
            cache.insert_virtual_file(
                format!("/client/{stem}"),
                br#"extern int dyn(int) __asm__("dyn_abi");
                int dyn(int n) {
                    int k=n, buf[k++]; buf[0]=42;
                    if (k!=n+1) goto fail;
                    __asm__ __volatile__("" : "+r"(buf[0]) :: "memory");
                    return sizeof buf==4*n ? buf[0] : 2;
                    fail: return 1;
                }"#,
            );
            for mode in ["-c", "-fsyntax-only"] {
                let job = preprocess(&cache, &stem, &[mode, &format!("-std={dialect}")]);
                let result = compile_test_job(job, &state);
                assert_eq!(
                    result.exit_code, 0,
                    "{dialect} {mode}: {}",
                    result.diagnostics
                );
                if mode == "-c" {
                    assert!(result.output_bytes.windows(8).any(|w| w == b"dyn_abi\0"));
                } else {
                    assert!(result.output_bytes.is_empty());
                }
            }
        }
        assert_eq!(
            state.cir_tus.load(Ordering::Relaxed),
            (2 * dialects.len()) as u64
        );
        assert_eq!(state.memo_hits.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn stage_three_skips_compilation_and_returns_fresh_structured_timings() {
        let cache = Arc::new(HeaderCache::new());
        cache.insert_virtual_file("/client/probe.c", b"int probe(void) { return 42; }\n");
        let state = DaemonState::default();
        let mut hit_times = Vec::new();
        for attempt in 0..11 {
            let mut ready = preprocess(&cache, "probe.c", &["-c", "-ftime-report"]);
            ready.job.timings_record = true;
            let t0 = Instant::now();
            let mut reply = compile_test_job(ready, &state);
            let wall = t0.elapsed();
            assert_eq!(reply.exit_code, 0, "{}", reply.diagnostics);
            let (t, images) = PhaseTimings::take_record(&mut reply.diagnostics).unwrap();
            assert!(reply.diagnostics.is_empty());
            assert_eq!(images, 0);
            assert_eq!(t.memo_hit, attempt > 0);
            assert!(t.preproc_us > 0 && t.expanded_tokens > 0);
            if t.memo_hit {
                hit_times.push(wall);
                assert_eq!(
                    t.token_norm_us + t.frontend_mir_us + t.inline_asm_us + t.codegen_elf_us,
                    0
                );
            } else {
                assert!(t.frontend_mir_us > 0 && t.codegen_elf_us > 0);
            }
        }
        hit_times.sort_unstable();
        let median = hit_times[hit_times.len() / 2];
        eprintln!("resident -c median warm Stage 3 including reply construction: {median:?}");
        assert!(median < Duration::from_micros(100), "{median:?}");
    }

    #[test]
    fn compiler_diagnostics_refer_to_input_tokens_instead_of_normalized_bytes() {
        let cache = Arc::new(HeaderCache::new());
        for (source, mode, broken, expected) in [
            (
                "main.c",
                "-c",
                "int f(void) { return missing; }",
                "77:22: undefined identifier",
            ),
            (
                "main.cpp",
                "-fsyntax-only",
                "__extension__ int n =     ;",
                "77:27: expected",
            ),
            ("main.c", "-fsyntax-only", "int next( ;", "77:9:"),
            (
                "main.c",
                "-c",
                "int bad(){ goto absent; }",
                "77:17: undefined label",
            ),
            (
                "main.c",
                "-fsyntax-only",
                "void f(int n){goto x; int a[n]; x:;}",
                "77:15: f: goto x enters",
            ),
            (
                "main.c",
                "-c",
                "#pragma pack(push, 1)",
                "77:1: unsupported `#pragma pack",
            ),
            ("kernel.cu", "-ptx", "__global__ void k() { ] }", "77:23:"),
        ] {
            cache.insert_virtual_file(format!("/client/{source}"), b"#include \"bad.h\"\n");
            let header = format!("#line 77 \"virtual.h\"\n{broken}\n");
            cache.insert_virtual_file("/client/bad.h", header.as_bytes());
            let job = preprocess(&cache, source, &[mode]);
            let result = compile_test_job(job, &DaemonState::default());
            assert_ne!(result.exit_code, 0);
            assert!(
                result
                    .diagnostics
                    .contains(&format!("virtual.h:{expected}")),
                "{}",
                result.diagnostics
            );
        }
    }

    struct PanicInjectorReset;
    impl Drop for PanicInjectorReset {
        fn drop(&mut self) {
            *TEST_PANIC_INJECTOR.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    #[test]
    fn rayon_panic_in_single_client_never_aborts_sibling_wave_clients_or_daemon() {
        let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "gpucc-daemon-panic-iso-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test dir");

        for idx in 1..=4 {
            fs::write(
                dir.join(format!("client_{idx}.c")),
                format!("int fn_{idx}(void) {{ return {}; }}\n", idx * 11),
            )
            .expect("write client TU");
        }

        let sock = dir.join("panic_iso.sock");
        let daemon = start_resident_daemon(&DaemonCliOptions {
            socket_path: Some(sock.clone()),
            window_ms: Some(30),
            max_batch: Some(16),
        })
        .expect("start resident daemon");

        // Test BOTH Stage 1 (preprocess) and Stage 3 (codegen) per-client `rayon` panics on client #3!
        for stage in [1u8, 3u8] {
            let _reset = PanicInjectorReset;
            *TEST_PANIC_INJECTOR.lock().unwrap_or_else(|e| e.into_inner()) =
                Some((stage, "client_3.c".to_string()));

            let barrier = Arc::new(Barrier::new(4));
            let mut responses = Vec::new();
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for idx in 1..=4 {
                    let bar = Arc::clone(&barrier);
                    let sock_p = sock.clone();
                    let cwd_s = dir.to_string_lossy().into_owned();
                    handles.push(s.spawn(move || {
                        let src = format!("client_{idx}.c");
                        let out = format!("client_{idx}.o");
                        let mut env = DriverEnv::default();
                        env.nix_cc_wrapper_active = true;
                        env.args_preexpanded = true;
                        let mut argv = vec!["gcc".to_string()];
                        argv.extend(env.encode_to_synthetic_args());
                        argv.extend([
                            "--freestanding".to_string(),
                            "-c".to_string(),
                            src.clone(),
                            "-o".to_string(),
                            out.clone(),
                        ]);
                        let inv = parse_driver_argv_with_env_and_cwd(
                            &[
                                "gcc".to_string(),
                                "--freestanding".to_string(),
                                "-c".to_string(),
                                src.clone(),
                                "-o".to_string(),
                                out.clone(),
                            ],
                            &env,
                            Some(Path::new(&cwd_s)),
                        )
                        .unwrap()
                        .unwrap();
                        let (target_arch, digest) = compute_invocation_wave_digest(&inv);
                        let req = CompileRequest {
                            cwd: cwd_s,
                            source_path: src,
                            output_path: out,
                            target_arch,
                            codegen_abi_flags_digest: digest,
                            tu_closure_digest: ContentDigest128::ZERO,
                            argv,
                        };
                        bar.wait();
                        (idx, CoalescerClient::compile(&sock_p, &req).expect("RPC reply"))
                    }));
                }
                for h in handles {
                    responses.push(h.join().expect("client thread join"));
                }
            });

            for (idx, resp) in &responses {
                if *idx == 3 {
                    assert_eq!(resp.exit_code, 1, "stage {stage}: client #3 must get exit_code 1");
                    assert!(
                        resp.diagnostics.contains("internal compiler panic"),
                        "stage {stage}: expected panic diagnostic, got {:?}",
                        resp.diagnostics
                    );
                    assert!(resp.output_bytes.is_empty());
                } else {
                    assert_eq!(
                        resp.exit_code, 0,
                        "stage {stage}: innocent sibling client #{idx} failed: {}",
                        resp.diagnostics
                    );
                    assert!(
                        resp.output_bytes.starts_with(b"\x7fELF"),
                        "stage {stage}: sibling client #{idx} must receive valid ELF64 .o"
                    );
                }
            }
        }

        // Clear panic injector and verify client #3 succeeds cleanly in a subsequent wave on the same daemon!
        *TEST_PANIC_INJECTOR.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let mut env = DriverEnv::default();
        env.nix_cc_wrapper_active = true;
        env.args_preexpanded = true;
        let mut argv = vec!["gcc".to_string()];
        argv.extend(env.encode_to_synthetic_args());
        argv.extend([
            "--freestanding".to_string(),
            "-c".to_string(),
            "client_3.c".to_string(),
            "-o".to_string(),
            "client_3.o".to_string(),
        ]);
        let follow_up = CoalescerClient::compile(
            &sock,
            &CompileRequest {
                cwd: dir.to_string_lossy().into_owned(),
                source_path: "client_3.c".to_string(),
                output_path: "client_3.o".to_string(),
                target_arch: CliTargetArch::host_default().canonical_name().to_string(),
                codegen_abi_flags_digest: ContentDigest128::ZERO,
                tu_closure_digest: ContentDigest128::ZERO,
                argv,
            },
        )
        .expect("post-panic wave RPC");
        assert_eq!(follow_up.exit_code, 0, "{}", follow_up.diagnostics);
        assert!(follow_up.output_bytes.starts_with(b"\x7fELF"));

        daemon.shutdown();
        let _ = fs::remove_dir_all(&dir);
    }
}

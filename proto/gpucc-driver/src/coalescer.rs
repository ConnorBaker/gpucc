//! 3 ms Adaptive Micro-Batch Coalescing Daemon (`UnixListener` / `UnixStream`).
//!
//! Transparently coalesces concurrent single-TU compiler invocations spawned by unmodified
//! `ninja -j32` / `make -j64` builds into unified GPU/SIMD compilation waves:
//! 1. Collects all client requests arriving over `UnixListener` within a configurable micro-batch
//!    window (`window_ms = 3`, up to `max_batch = 64`), opening `window_opened_at` strictly when
//!    the first parsed [`CompileRequest`] enters the queue (never on raw `accept()`), and resetting
//!    `window_opened_at = None` whenever the queue drains so slow/stalled sockets cannot spin the
//!    batcher or shatter subsequent coalescing windows.
//! 2. Hardens RPC framing against OOM and DoS:
//!    - Separate [`MAX_REQUEST_FRAME_BYTES`] (`8 MiB`) vs [`MAX_RESPONSE_FRAME_BYTES`] (`256 MiB`);
//!    - Incremental `stream.take(len).read_to_end(&mut buf)` starting from `<= 64 KiB` capacity
//!      (never pre-allocating `vec![0u8; len]` on untrusted 12-byte frame headers!);
//!    - Enforces `argc <= MAX_ARGS` (`262,144`) before allocating `argv`;
//!    - Bounds concurrent reader threads (`max_concurrent_readers = 256`) via an RAII drop guard,
//!      applies read/write socket timeouts (`io_timeout_ms = 2_000`), and prunes finished
//!      `JoinHandle`s on every accept.
//! 3. Partitions drained requests by `(target_arch, codegen_abi_flags_digest)` so mixed-ISA TUs
//!    (e.g. PyTorch `-mavx512f` kernels vs baseline SSE4.2 TUs) never cross-pollute the same wave.
//! 4. Invokes [`BatchCompileFn`] **once per ABI-compatible wave** and writes responses to client
//!    sockets concurrently via `std::thread::scope` so a paused client on a multi-MiB `.o`
//!    (`> SO_SNDBUF`) never blocks sibling clients or stalls subsequent waves!

use std::io::{self, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rustc_hash::FxHashMap;

use crate::cli::MAX_ARGS;
use crate::vfs_hash::{Blake3Hasher128, ContentDigest128};

const RPC_MAGIC: [u8; 4] = *b"GPCD";
const RPC_VERSION: u32 = 1;
const INITIAL_READ_CAP_BYTES: usize = 64 * 1024;

/// Maximum client -> daemon request frame payload (`8 MiB`).
pub const MAX_REQUEST_FRAME_BYTES: usize = 8 * 1024 * 1024;
/// Maximum daemon -> client response frame payload (`256 MiB`, accommodating large `.o` outputs).
pub const MAX_RESPONSE_FRAME_BYTES: usize = 256 * 1024 * 1024;

/// Compute a deterministic 128-bit ABI/codegen wave key digest from target and ordered flags.
pub fn compute_abi_flags_digest(target_arch: &str, abi_flags: &[String]) -> ContentDigest128 {
    let mut h = Blake3Hasher128::new();
    h.update_len_prefixed(b"gpucc.coalescer.abi.v1");
    h.update_len_prefixed(target_arch.as_bytes());
    h.update_u64(abi_flags.len() as u64);
    for flag in abi_flags {
        h.update_len_prefixed(flag.as_bytes());
    }
    h.finalize()
}

/// Partitioning key ensuring only ABI/ISA-compatible TUs share a compilation wave.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AbiWaveKey {
    pub target_arch: String,
    pub codegen_abi_flags_digest: ContentDigest128,
}

/// Per-TU compilation request sent by [`CoalescerClient`] to [`CoalescerServer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileRequest {
    pub cwd: String,
    pub source_path: String,
    pub output_path: String,
    pub target_arch: String,
    pub codegen_abi_flags_digest: ContentDigest128,
    pub tu_closure_digest: ContentDigest128,
    pub argv: Vec<String>,
}

/// Per-TU compilation output produced by [`BatchCompileFn`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuCompileResult {
    pub exit_code: i32,
    pub diagnostics: String,
    pub output_bytes: Vec<u8>,
    pub depfile_bytes: Option<Vec<u8>>,
}

/// Wire reply returned over [`UnixStream`] to each individual [`CoalescerClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileResponse {
    pub exit_code: i32,
    pub diagnostics: String,
    pub output_bytes: Vec<u8>,
    pub depfile_bytes: Option<Vec<u8>>,
    pub wave_id: u64,
    pub wave_size: u32,
}

/// Pluggable wave compiler callback invoked **once per coalesced ABI-compatible wave**.
pub type BatchCompileFn =
    dyn Fn(&AbiWaveKey, &[CompileRequest]) -> Vec<TuCompileResult> + Send + Sync + 'static;

/// Server configuration for the adaptive micro-batch coalescer.
#[derive(Debug, Clone)]
pub struct CoalescerConfig {
    pub socket_path: PathBuf,
    /// Micro-batch collection window in milliseconds (default: `3` ms).
    pub window_ms: u64,
    /// Maximum requests drained into a single window before immediate flush (default: `64`).
    pub max_batch: usize,
    /// Per-socket read and write timeout in milliseconds (`0` disables OS socket timeout; default: `2_000` ms).
    pub io_timeout_ms: u64,
    /// Maximum concurrent socket reader threads allowed in flight (default: `256`).
    pub max_concurrent_readers: usize,
}

impl CoalescerConfig {
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
            window_ms: 3,
            max_batch: 64,
            io_timeout_ms: 2_000,
            max_concurrent_readers: 256,
        }
    }
}

/// Telemetry snapshot of a dispatched compilation wave.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveRecord {
    pub wave_id: u64,
    pub abi_key: AbiWaveKey,
    pub tu_sources: Vec<String>,
}

/// Aggregate coalescer telemetry for inspection and verification tests.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CoalescerMetrics {
    pub total_requests: u64,
    pub total_waves: u64,
    pub waves: Vec<WaveRecord>,
}

struct EnqueuedRequest {
    req: CompileRequest,
    stream: UnixStream,
}

struct QueueState {
    items: Vec<EnqueuedRequest>,
    /// Set ONLY when the first parsed `EnqueuedRequest` enters `items`; reset to `None` whenever
    /// `items` becomes empty after a drain!
    window_opened_at: Option<Instant>,
    accept_done: bool,
}

struct SharedState {
    queue: Mutex<QueueState>,
    cv: Condvar,
    reader_slots: Mutex<usize>,
    reader_cv: Condvar,
    shutdown_flag: AtomicBool,
    next_wave_id: AtomicU64,
    metrics: Mutex<CoalescerMetrics>,
}

/// RAII guard guaranteeing `reader_slots` is always decremented even on thread-spawn failure or panic.
struct ActiveReaderGuard {
    shared: Arc<SharedState>,
}

impl ActiveReaderGuard {
    fn acquire(shared: &Arc<SharedState>, max_readers: usize) -> Option<Self> {
        let mut count = shared
            .reader_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while *count >= max_readers && !shared.shutdown_flag.load(Ordering::SeqCst) {
            count = shared
                .reader_cv
                .wait(count)
                .unwrap_or_else(|e| e.into_inner());
        }
        if shared.shutdown_flag.load(Ordering::SeqCst) {
            return None;
        }
        *count += 1;
        Some(Self {
            shared: Arc::clone(shared),
        })
    }
}

impl Drop for ActiveReaderGuard {
    fn drop(&mut self) {
        let mut count = self
            .shared
            .reader_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        let now_zero = *count == 0;
        drop(count);
        self.shared.reader_cv.notify_one();
        if now_zero {
            self.shared.cv.notify_all();
        }
    }
}

fn prune_finished_handles(handles: &mut Vec<JoinHandle<()>>) {
    // Reap finished thread OS handles via `.join()` and retain only still-running ones.
    let mut idx = 0;
    while idx < handles.len() {
        if handles[idx].is_finished() {
            let done = handles.swap_remove(idx);
            let _ = done.join();
        } else {
            idx += 1;
        }
    }
}

/// Handle to a running background [`CoalescerServer`]. Shuts down cleanly on [`Self::shutdown`] or `Drop`.
pub struct CoalescerServerHandle {
    socket_path: PathBuf,
    shared: Arc<SharedState>,
    accept_thread: Option<JoinHandle<()>>,
    batch_thread: Option<JoinHandle<()>>,
}

impl CoalescerServerHandle {
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn metrics(&self) -> CoalescerMetrics {
        self.shared
            .metrics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Gracefully stop accepting new connections, drain all in-flight requests, join worker
    /// threads, and unlink the Unix domain socket.
    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        if !self.shared.shutdown_flag.swap(true, Ordering::SeqCst) {
            let _ = UnixStream::connect(&self.socket_path);
            self.shared.reader_cv.notify_all();
            self.shared.cv.notify_all();
        }
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        self.shared.cv.notify_all();
        if let Some(h) = self.batch_thread.take() {
            let _ = h.join();
        }
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

impl Drop for CoalescerServerHandle {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

pub struct CoalescerServer;

impl CoalescerServer {
    /// Bind `config.socket_path` synchronously and spawn the adaptive micro-batch coalescing server.
    pub fn start<F>(config: CoalescerConfig, compile_fn: F) -> io::Result<CoalescerServerHandle>
    where
        F: Fn(&AbiWaveKey, &[CompileRequest]) -> Vec<TuCompileResult> + Send + Sync + 'static,
    {
        if config.socket_path.exists() {
            let _ = std::fs::remove_file(&config.socket_path);
        }
        if let Some(parent) = config.socket_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let listener = UnixListener::bind(&config.socket_path)?;
        let max_batch = config.max_batch.max(1);
        let max_readers = config.max_concurrent_readers.max(1);
        let window_dur = Duration::from_millis(config.window_ms);
        let io_timeout =
            (config.io_timeout_ms > 0).then(|| Duration::from_millis(config.io_timeout_ms));
        let compile_fn: Arc<BatchCompileFn> = Arc::new(compile_fn);

        let shared = Arc::new(SharedState {
            queue: Mutex::new(QueueState {
                items: Vec::with_capacity(max_batch),
                window_opened_at: None,
                accept_done: false,
            }),
            cv: Condvar::new(),
            reader_slots: Mutex::new(0),
            reader_cv: Condvar::new(),
            shutdown_flag: AtomicBool::new(false),
            next_wave_id: AtomicU64::new(1),
            metrics: Mutex::new(CoalescerMetrics::default()),
        });

        // 1. Acceptor thread: applies read/write socket timeouts, prunes completed reader handles,
        //    and acquires a bounded `ActiveReaderGuard` before spawning each reader thread.
        let shared_acc = Arc::clone(&shared);
        let accept_thread = thread::spawn(move || {
            let mut reader_handles: Vec<JoinHandle<()>> = Vec::new();
            loop {
                prune_finished_handles(&mut reader_handles);
                match listener.accept() {
                    Ok((stream, _addr)) => {
                        if shared_acc.shutdown_flag.load(Ordering::SeqCst) {
                            break;
                        }
                        let _ = stream.set_read_timeout(io_timeout);
                        let _ = stream.set_write_timeout(io_timeout);

                        let Some(guard) = ActiveReaderGuard::acquire(&shared_acc, max_readers)
                        else {
                            break;
                        };
                        let shared_rd = Arc::clone(&shared_acc);
                        if let Ok(handle) = thread::Builder::new().spawn(move || {
                            let _guard = guard;
                            read_and_enqueue_client(stream, &shared_rd);
                        }) {
                            reader_handles.push(handle);
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }

            for h in reader_handles {
                let _ = h.join();
            }
            let mut q = shared_acc.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.accept_done = true;
            shared_acc.cv.notify_all();
        });

        // 2. Micro-batcher & ABI wave dispatcher thread.
        let shared_bat = Arc::clone(&shared);
        let batch_thread = thread::spawn(move || {
            run_batcher_loop(&shared_bat, window_dur, max_batch, &compile_fn);
        });

        Ok(CoalescerServerHandle {
            socket_path: config.socket_path,
            shared,
            accept_thread: Some(accept_thread),
            batch_thread: Some(batch_thread),
        })
    }
}

fn read_and_enqueue_client(mut stream: UnixStream, shared: &SharedState) {
    if let Ok(req) = read_request_frame(&mut stream) {
        let mut q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.window_opened_at.get_or_insert_with(Instant::now);
        q.items.push(EnqueuedRequest { req, stream });
        drop(q);
        shared.cv.notify_all();
    }
}

fn run_batcher_loop(
    shared: &SharedState,
    window_dur: Duration,
    max_batch: usize,
    compile_fn: &Arc<BatchCompileFn>,
) {
    let mut reply_handles: Vec<JoinHandle<()>> = Vec::new();

    loop {
        prune_finished_handles(&mut reply_handles);

        let drained: Vec<EnqueuedRequest> = {
            let mut q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            while q.items.is_empty() && !q.accept_done {
                q = shared.cv.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            if q.items.is_empty() && q.accept_done {
                break;
            }

            let opened = *q.window_opened_at.get_or_insert_with(Instant::now);
            let deadline = opened + window_dur;

            // Collect concurrent parsed requests until `window_ms` elapses or `max_batch` is reached.
            while q.items.len() < max_batch && !q.accept_done {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let rem = deadline.saturating_duration_since(now);
                let (next_q, _) = shared
                    .cv
                    .wait_timeout(q, rem)
                    .unwrap_or_else(|e| e.into_inner());
                q = next_q;
            }

            let take_n = q.items.len().min(max_batch);
            let batch: Vec<EnqueuedRequest> = q.items.drain(..take_n).collect();
            // Always reset `window_opened_at = None` when `q.items` drains empty!
            q.window_opened_at = if q.items.is_empty() {
                None
            } else {
                Some(Instant::now())
            };
            batch
        };

        dispatch_partitioned_waves(shared, drained, compile_fn, &mut reply_handles);
    }

    for h in reply_handles {
        let _ = h.join();
    }
}

fn dispatch_partitioned_waves(
    shared: &SharedState,
    drained: Vec<EnqueuedRequest>,
    compile_fn: &Arc<BatchCompileFn>,
    reply_handles: &mut Vec<JoinHandle<()>>,
) {
    // Deterministically group by `(target_arch, codegen_abi_flags_digest)` in arrival order.
    let mut group_order: Vec<AbiWaveKey> = Vec::new();
    let mut groups: FxHashMap<AbiWaveKey, Vec<EnqueuedRequest>> = FxHashMap::default();

    for item in drained {
        let key = AbiWaveKey {
            target_arch: item.req.target_arch.clone(),
            codegen_abi_flags_digest: item.req.codegen_abi_flags_digest,
        };
        if !groups.contains_key(&key) {
            group_order.push(key.clone());
        }
        groups.entry(key).or_default().push(item);
    }

    for key in group_order {
        let Some(items) = groups.remove(&key) else {
            continue;
        };
        let wave_id = shared.next_wave_id.fetch_add(1, Ordering::SeqCst);
        let wave_size = items.len() as u32;

        let reqs: Vec<CompileRequest> = items.iter().map(|it| it.req.clone()).collect();
        let tu_sources: Vec<String> = reqs.iter().map(|r| r.source_path.clone()).collect();

        {
            let mut m = shared.metrics.lock().unwrap_or_else(|e| e.into_inner());
            m.total_requests += reqs.len() as u64;
            m.total_waves += 1;
            m.waves.push(WaveRecord {
                wave_id,
                abi_key: key.clone(),
                tu_sources,
            });
        }

        let results = match panic::catch_unwind(AssertUnwindSafe(|| compile_fn(&key, &reqs))) {
            Ok(res) => res,
            Err(payload) => {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unknown panic payload".to_string()
                };
                let diag = format!("internal coalescer wave panic: {msg}\n");
                (0..reqs.len())
                    .map(|_| TuCompileResult {
                        exit_code: 1,
                        diagnostics: diag.clone(),
                        output_bytes: Vec::new(),
                        depfile_bytes: None,
                    })
                    .collect()
            }
        };

        // Fan out per-client socket writes concurrently inside `std::thread::scope` (spawned on a
        // tracked wave-reply worker so 1 paused client on a multi-MiB `.o` > `SO_SNDBUF` NEVER
        // blocks sibling clients `#2..#N` in this wave OR stalls `batch_thread` from starting the
        // next wave!).
        let write_wave_fn = move || {
            let total_results = results.len();
            thread::scope(|s| {
                for (idx, mut item) in items.into_iter().enumerate() {
                    let res_opt = results.get(idx);
                    s.spawn(move || {
                        let _ = write_wave_item_reply(
                            &mut item.stream,
                            res_opt,
                            total_results,
                            wave_id,
                            wave_size,
                        );
                        let _ = item.stream.flush();
                    });
                }
            });
        };

        if let Ok(h) = thread::Builder::new().spawn(write_wave_fn) {
            reply_handles.push(h);
        }
    }
}

fn write_wave_item_reply(
    stream: &mut UnixStream,
    res_opt: Option<&TuCompileResult>,
    total_results: usize,
    wave_id: u64,
    wave_size: u32,
) -> io::Result<()> {
    if let Some(res) = res_opt {
        write_response_ref_frame(
            stream,
            res.exit_code,
            &res.diagnostics,
            &res.output_bytes,
            res.depfile_bytes.as_deref(),
            wave_id,
            wave_size,
        )
    } else {
        let diag = format!(
            "internal coalescer error: BatchCompileFn returned {total_results} results for {wave_size} TUs"
        );
        write_response_ref_frame(stream, 1, &diag, &[], None, wave_id, wave_size)
    }
}

/// Thin synchronous Unix domain socket client corresponding to each `cc -c` / `nvcc -c` process.
pub struct CoalescerClient;

impl CoalescerClient {
    pub fn compile(socket_path: &Path, req: &CompileRequest) -> io::Result<CompileResponse> {
        let mut stream = UnixStream::connect(socket_path)?;
        write_request_frame(&mut stream, req)?;
        stream.flush()?;
        read_response_frame(&mut stream)
    }
}

// ============================================================
// Zero-`unsafe` Hardened Binary Wire Framing
// ============================================================
fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_i32(buf: &mut Vec<u8>, v: i32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_bytes(buf: &mut Vec<u8>, b: &[u8]) {
    put_u32(buf, b.len() as u32);
    buf.extend_from_slice(b);
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    put_bytes(buf, s.as_bytes());
}

struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "wire frame overflow"))?;
        if end > self.buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated wire payload",
            ));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn get_u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn get_u32(&mut self) -> io::Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn get_i32(&mut self) -> io::Result<i32> {
        let s = self.take(4)?;
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn get_u64(&mut self) -> io::Result<u64> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn get_digest128(&mut self) -> io::Result<ContentDigest128> {
        let s = self.take(16)?;
        let mut arr = [0u8; 16];
        arr.copy_from_slice(s);
        Ok(ContentDigest128(arr))
    }

    fn get_bytes(&mut self) -> io::Result<Vec<u8>> {
        let len = self.get_u32()? as usize;
        Ok(self.take(len)?.to_vec())
    }

    fn get_str(&mut self) -> io::Result<String> {
        let raw = self.get_bytes()?;
        String::from_utf8(raw)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
    }
}

fn write_envelope(
    stream: &mut UnixStream,
    payload: &[u8],
    max_frame_bytes: usize,
) -> io::Result<()> {
    if payload.len() > max_frame_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "GPCD RPC outbound frame exceeds size limit",
        ));
    }
    let len_u32 = u32::try_from(payload.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "GPCD frame > u32::MAX"))?;
    let mut header = [0u8; 12];
    header[0..4].copy_from_slice(&RPC_MAGIC);
    header[4..8].copy_from_slice(&RPC_VERSION.to_le_bytes());
    header[8..12].copy_from_slice(&len_u32.to_le_bytes());
    stream.write_all(&header)?;
    stream.write_all(payload)?;
    Ok(())
}

fn read_envelope(stream: &mut UnixStream, max_frame_bytes: usize) -> io::Result<Vec<u8>> {
    let mut header = [0u8; 12];
    stream.read_exact(&mut header)?;
    if header[0..4] != RPC_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid GPCD magic",
        ));
    }
    let ver = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    if ver != RPC_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported GPCD RPC version",
        ));
    }
    let len = u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as usize;
    if len > max_frame_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("GPCD RPC frame length {len} exceeds limit {max_frame_bytes}"),
        ));
    }
    // Never pre-allocate `vec![0u8; len]` upfront on untrusted length headers!
    let mut buf = Vec::with_capacity(len.min(INITIAL_READ_CAP_BYTES));
    stream.take(len as u64).read_to_end(&mut buf)?;
    if buf.len() != len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "truncated GPCD RPC frame: expected {len} bytes, got {}",
                buf.len()
            ),
        ));
    }
    Ok(buf)
}

fn write_request_frame(stream: &mut UnixStream, req: &CompileRequest) -> io::Result<()> {
    if req.argv.len() > MAX_ARGS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "CompileRequest argv exceeds MAX_ARGS",
        ));
    }
    let mut p = Vec::with_capacity(256);
    put_str(&mut p, &req.cwd);
    put_str(&mut p, &req.source_path);
    put_str(&mut p, &req.output_path);
    put_str(&mut p, &req.target_arch);
    p.extend_from_slice(&req.codegen_abi_flags_digest.0);
    p.extend_from_slice(&req.tu_closure_digest.0);
    put_u32(&mut p, req.argv.len() as u32);
    for a in &req.argv {
        put_str(&mut p, a);
    }
    write_envelope(stream, &p, MAX_REQUEST_FRAME_BYTES)
}

fn read_request_frame(stream: &mut UnixStream) -> io::Result<CompileRequest> {
    let raw = read_envelope(stream, MAX_REQUEST_FRAME_BYTES)?;
    let mut r = WireReader::new(&raw);
    let cwd = r.get_str()?;
    let source_path = r.get_str()?;
    let output_path = r.get_str()?;
    let target_arch = r.get_str()?;
    let codegen_abi_flags_digest = r.get_digest128()?;
    let tu_closure_digest = r.get_digest128()?;
    let argc = r.get_u32()? as usize;
    if argc > MAX_ARGS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("GPCD request argc {argc} exceeds MAX_ARGS ({MAX_ARGS})"),
        ));
    }
    let mut argv = Vec::with_capacity(argc.min(1024));
    for _ in 0..argc {
        argv.push(r.get_str()?);
    }
    Ok(CompileRequest {
        cwd,
        source_path,
        output_path,
        target_arch,
        codegen_abi_flags_digest,
        tu_closure_digest,
        argv,
    })
}

fn write_response_ref_frame(
    stream: &mut UnixStream,
    exit_code: i32,
    diagnostics: &str,
    output_bytes: &[u8],
    depfile_bytes: Option<&[u8]>,
    wave_id: u64,
    wave_size: u32,
) -> io::Result<()> {
    let mut p = Vec::with_capacity(128 + output_bytes.len());
    put_i32(&mut p, exit_code);
    put_str(&mut p, diagnostics);
    put_bytes(&mut p, output_bytes);
    match depfile_bytes {
        Some(dep) => {
            p.push(1);
            put_bytes(&mut p, dep);
        }
        None => p.push(0),
    }
    put_u64(&mut p, wave_id);
    put_u32(&mut p, wave_size);
    write_envelope(stream, &p, MAX_RESPONSE_FRAME_BYTES)
}

fn read_response_frame(stream: &mut UnixStream) -> io::Result<CompileResponse> {
    let raw = read_envelope(stream, MAX_RESPONSE_FRAME_BYTES)?;
    let mut r = WireReader::new(&raw);
    let exit_code = r.get_i32()?;
    let diagnostics = r.get_str()?;
    let output_bytes = r.get_bytes()?;
    let has_dep = r.get_u8()?;
    let depfile_bytes = if has_dep != 0 {
        Some(r.get_bytes()?)
    } else {
        None
    };
    let wave_id = r.get_u64()?;
    let wave_size = r.get_u32()?;
    Ok(CompileResponse {
        exit_code,
        diagnostics,
        output_bytes,
        depfile_bytes,
        wave_id,
        wave_size,
    })
}

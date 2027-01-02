//! [`HybridBackend`]: `ComputeBackend` over one shared Vulkan 1.4 engine with UMA or staged
//! `UnifiedBuffer` transfers for canonical `gpucc-algebra` `#[repr(C)]` monoids, deterministic
//! multi-threaded CPU fallback, fused single-submit multi-TU frontend wave execution,
//! and [`select_backend`].

use crate::codec::{KernelDispatch, SumTally, affine_slice_in_domain, bicyclic_slice_in_domain};
use crate::stats::{BackendStats, BackendStatsSnapshot, MonoidClass, Route};
use gpucc_algebra::{
    AffineAlign, BicyclicDyck, ComputeBackend, CopyMonoid, EulerMonoid, LexEndo16, Monoid,
    ParallelCpuBackend, PolyHashEndo64, ProductBicyclic,
};
use gpucc_vk::device::{DeviceKind, PhysicalDeviceProbe};
use gpucc_vk::engine::FusedFrontendOptions;
use gpucc_vk::wave_batch::{
    AdaptiveWaveEngine, DEFAULT_GPU_MIN_GRAIN, DEFAULT_MAX_POOLED_BUFFERS,
    FusedMultiTuFrontendWave, WaveBackend, WaveDevicePreference, WaveEngineConfig,
};
use gpucc_vk::{
    GpuMonoid, MemoryTransport, MemoryTransportPolicy, UnifiedBuffer, VulkanComputeEngine,
};
#[cfg(test)]
use rayon::prelude::*;
use std::any::Any;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

/// Smallest `UnifiedBuffer` the pool allocates, in elements.
const MIN_POOLED_ELEMS: usize = 16_384;

/// Legacy adapter setting, retained for source compatibility. Native scans do not repack.
pub const DEFAULT_CODEC_PAR_GRAIN: usize = 131_072;

// ============================================================================
// Configuration
// ============================================================================

/// Minimum scan length, in elements, at which each monoid's scans go to the GPU.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GrainTable {
    pub lex_endo16: usize,
    pub affine_align: usize,
    pub bicyclic: usize,
    pub product_bicyclic: usize,
    pub poly_hash: usize,
    pub euler: usize,
}

impl GrainTable {
    /// GB10 resident-scan crossover (release, median of seven warm runs;
    /// `cargo test --release -p gpucc-hal --test parse_frontend calibrate -- --ignored --nocapture`).
    /// The Vec-returning ComputeBackend compatibility API additionally pays for
    /// upload and readback. Explicit resident calls always dispatch on Vulkan.
    pub const MEASURED_UMA_GB10: Self = Self {
        lex_endo16: DEFAULT_GPU_MIN_GRAIN,
        affine_align: 131_072,
        bicyclic: 262_144,
        product_bicyclic: 65_536,
        poly_hash: 65_536,
        euler: 131_072,
    };

    pub const MEASURED_GB10: Self = Self::MEASURED_UMA_GB10;

    /// Initial discrete-device estimate for Vec-returning scans: allow twice
    /// the UMA grain for the additional one-shot PCIe upload and readback.
    pub const MEASURED_DISCRETE_STAGED: Self = Self {
        lex_endo16: 32_768,
        affine_align: 262_144,
        bicyclic: 524_288,
        product_bicyclic: 131_072,
        poly_hash: 131_072,
        euler: 262_144,
    };

    /// Software ICDs (Mesa lavapipe): CPU is faster at every measured length.
    pub const MEASURED_SOFTWARE_ICD: Self = Self::NEVER;

    /// Route every non-empty scan of a mapped monoid to the GPU (`grain = 0`).
    pub const ALL_ZERO: Self = Self::uniform(0);

    /// Never use the GPU.
    pub const NEVER: Self = Self::uniform(usize::MAX);

    /// The same grain for every monoid.
    pub const fn uniform(grain: usize) -> Self {
        Self {
            lex_endo16: grain,
            affine_align: grain,
            bicyclic: grain,
            product_bicyclic: grain,
            poly_hash: grain,
            euler: grain,
        }
    }

    /// Original UMA table for callers without a resolved transport.
    pub const fn measured_for(kind: DeviceKind) -> Self {
        Self::measured_for_transport(kind, MemoryTransport::ZeroCopyUma)
    }

    pub const fn measured_for_transport(kind: DeviceKind, transport: MemoryTransport) -> Self {
        match (kind, transport) {
            (DeviceKind::Cpu, _) => Self::MEASURED_SOFTWARE_ICD,
            (_, MemoryTransport::ZeroCopyUma) => Self::MEASURED_UMA_GB10,
            (_, MemoryTransport::StagedDeviceLocal) => Self::MEASURED_DISCRETE_STAGED,
        }
    }

    /// Grain for `class`, or `None` if the class has no GPU kernel.
    pub const fn for_class(&self, class: MonoidClass) -> Option<usize> {
        match class {
            MonoidClass::LexEndo16 => Some(self.lex_endo16),
            MonoidClass::AffineAlign => Some(self.affine_align),
            MonoidClass::Bicyclic => Some(self.bicyclic),
            MonoidClass::ProductBicyclic => Some(self.product_bicyclic),
            MonoidClass::PolyHashEndo64 => Some(self.poly_hash),
            MonoidClass::EulerMonoid => Some(self.euler),
            _ => None,
        }
    }
}

/// How a backend gets its [`GrainTable`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum GrainPolicy {
    /// [`GrainTable::measured_for_transport`] for the selected device and transport.
    #[default]
    MeasuredForDevice,
    /// Exactly this table, whatever the device.
    Fixed(GrainTable),
}

impl GrainPolicy {
    /// Route every non-empty scan of a mapped monoid (and every non-empty fused wave) to Vulkan.
    #[inline]
    pub const fn all_zero() -> Self {
        Self::Fixed(GrainTable::ALL_ZERO)
    }
}

#[derive(Clone, Debug)]
pub struct HalConfig {
    pub device: WaveDevicePreference,
    /// `Auto` honors `GPUCC_VK_TRANSPORT`; explicit policies override it.
    pub transport: MemoryTransportPolicy,
    /// Opt-in device capability filter. Discrete PCIe GPUs are eligible by default.
    pub require_coherent_unified_memory: bool,
    pub grain: GrainPolicy,
    pub cpu: ParallelCpuBackend,
    /// Legacy codec setting; native scans bypass per-element conversion.
    pub codec_par_grain: usize,
    pub max_pooled_buffers: usize,
}

impl Default for HalConfig {
    fn default() -> Self {
        Self {
            device: WaveDevicePreference::Auto,
            transport: MemoryTransportPolicy::Auto,
            require_coherent_unified_memory: false,
            grain: GrainPolicy::default(),
            cpu: ParallelCpuBackend::default(),
            codec_par_grain: DEFAULT_CODEC_PAR_GRAIN,
            max_pooled_buffers: DEFAULT_MAX_POOLED_BUFFERS,
        }
    }
}

impl HalConfig {
    pub fn for_device(device: WaveDevicePreference) -> Self {
        Self {
            device,
            ..Self::default()
        }
    }

    pub fn with_uniform_grain(mut self, grain: usize) -> Self {
        self.grain = GrainPolicy::Fixed(GrainTable::uniform(grain));
        self
    }
}

// ============================================================================
// UnifiedBuffer pools
// ============================================================================

type Pool<W> = Mutex<Vec<UnifiedBuffer<W>>>;

#[derive(Default)]
struct Pools {
    lex: Pool<LexEndo16>,
    affine: Pool<AffineAlign>,
    dyck: Pool<BicyclicDyck>,
    poly: Pool<PolyHashEndo64>,
    product: Pool<ProductBicyclic>,
    euler: Pool<EulerMonoid>,
}

trait PooledWire: GpuMonoid {
    fn pool(pools: &Pools) -> &Pool<Self>;
}

impl PooledWire for ProductBicyclic {
    fn pool(pools: &Pools) -> &Pool<Self> {
        &pools.product
    }
}
impl PooledWire for EulerMonoid {
    fn pool(pools: &Pools) -> &Pool<Self> {
        &pools.euler
    }
}
impl PooledWire for LexEndo16 {
    fn pool(pools: &Pools) -> &Pool<Self> {
        &pools.lex
    }
}
impl PooledWire for AffineAlign {
    fn pool(pools: &Pools) -> &Pool<Self> {
        &pools.affine
    }
}
impl PooledWire for BicyclicDyck {
    fn pool(pools: &Pools) -> &Pool<Self> {
        &pools.dyck
    }
}
impl PooledWire for PolyHashEndo64 {
    fn pool(pools: &Pools) -> &Pool<Self> {
        &pools.poly
    }
}

fn lock_ignoring_poison<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct Lease<'a, W: PooledWire> {
    buffer: Option<UnifiedBuffer<W>>,
    pools: &'a Pools,
    max_pooled: usize,
}

impl<W: PooledWire> Lease<'_, W> {
    fn buffer_mut(&mut self) -> &mut UnifiedBuffer<W> {
        self.buffer.as_mut().expect("lease holds its buffer until drop")
    }

    fn buffer(&self) -> &UnifiedBuffer<W> {
        self.buffer.as_ref().expect("lease holds its buffer until drop")
    }
}

impl<W: PooledWire> Drop for Lease<'_, W> {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        let mut free = lock_ignoring_poison(W::pool(self.pools));
        free.push(buffer);
        while free.len() > self.max_pooled {
            let smallest = free
                .iter()
                .enumerate()
                .min_by_key(|(_, b)| b.len())
                .map_or(0, |(i, _)| i);
            free.swap_remove(smallest);
        }
    }
}

// ============================================================================
// Parallel slab fill (`rayon`)
// ============================================================================

#[cfg(test)]
fn par_fill<T, A, F>(out: &mut [T], threads: usize, fill: &F) -> Option<Vec<A>>
where
    T: Send,
    A: Default + Send,
    F: Fn(usize, &mut A) -> Option<T> + Sync,
{
    let fill_chunk = |(start, chunk): (usize, &mut [T])| -> Option<A> {
        let mut acc = A::default();
        for (offset, slot) in chunk.iter_mut().enumerate() {
            *slot = fill(start + offset, &mut acc)?;
        }
        Some(acc)
    };
    let threads = threads.min(out.len()).max(1);
    if threads == 1 {
        return fill_chunk((0, out)).map(|acc| vec![acc]);
    }
    let chunk_len = out.len().div_ceil(threads);
    out.par_chunks_mut(chunk_len)
        .enumerate()
        .map(|(chunk_idx, chunk)| fill_chunk((chunk_idx * chunk_len, chunk)))
        .collect()
}

/// u32 associativity bound for each independent lane of a native product scan.
fn product_slice_in_domain(items: &[ProductBicyclic]) -> bool {
    let mut sums = [SumTally::default(); 3];
    for item in items {
        for (tally, d) in sums.iter_mut().zip(item.0) {
            tally.add(d.closes.into(), d.opens.into());
        }
    }
    sums.iter()
        .all(|s| s.first <= u32::MAX as u64 && s.second <= u32::MAX as u64)
}

// ============================================================================
// Typed dispatch (`std::any::TypeId`)
// ============================================================================

impl KernelDispatch {
    fn grain(self, table: &GrainTable) -> usize {
        match self {
            Self::LexEndo16 => table.lex_endo16,
            Self::AffineAlign => table.affine_align,
            Self::Bicyclic => table.bicyclic,
            Self::ProductBicyclic => table.product_bicyclic,
            Self::PolyHashEndo64 => table.poly_hash,
            Self::Euler => table.euler,
        }
    }
}

fn cast_owned<A: 'static, B: 'static>(value: A) -> B {
    let boxed: Box<dyn Any> = Box::new(value);
    *boxed
        .downcast::<B>()
        .unwrap_or_else(|_| unreachable!("typed dispatch established A == B"))
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Shape {
    Inclusive,
    ExclusiveWithTotal,
}

struct Scanned<K> {
    out: Vec<K>,
    total: Option<K>,
}

#[cfg(test)]
fn collect_shape<K, F>(n: usize, shape: Shape, threads: usize, prefix_at: &F) -> Option<Scanned<K>>
where
    K: Monoid,
    F: Fn(usize) -> Option<K> + Sync,
{
    if threads <= 1 {
        let mut out = Vec::with_capacity(n);
        return match shape {
            Shape::Inclusive => {
                for i in 0..n {
                    out.push(prefix_at(i)?);
                }
                Some(Scanned { out, total: None })
            }
            Shape::ExclusiveWithTotal => {
                out.push(K::identity());
                for i in 0..n - 1 {
                    out.push(prefix_at(i)?);
                }
                let total = prefix_at(n - 1)?;
                Some(Scanned {
                    out,
                    total: Some(total),
                })
            }
        };
    }
    let mut out = vec![K::identity(); n];
    let fill = |i: usize, _: &mut ()| prefix_at(i);
    match shape {
        Shape::Inclusive => {
            par_fill(&mut out, threads, &fill)?;
            Some(Scanned { out, total: None })
        }
        Shape::ExclusiveWithTotal => {
            par_fill(&mut out[1..], threads, &fill)?;
            let total = prefix_at(n - 1)?;
            Some(Scanned {
                out,
                total: Some(total),
            })
        }
    }
}

// ============================================================================
// The backend
// ============================================================================

struct Inner {
    config: HalConfig,
    grain: GrainTable,
    wave: Option<Arc<AdaptiveWaveEngine>>,
    cpu_wave: AdaptiveWaveEngine,
    cpu_reason: Option<String>,
    pools: Pools,
    stats: BackendStats,
}

/// `ComputeBackend` over one shared Vulkan 1.4 engine with a CPU fallback.
#[derive(Clone)]
pub struct HybridBackend {
    inner: Arc<Inner>,
}

pub type VulkanBackend = HybridBackend;

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync + Clone>() {}
    assert_send_sync::<HybridBackend>();
};

impl HybridBackend {
    pub fn new(config: HalConfig) -> Self {
        if config.device == WaveDevicePreference::ForceCpu {
            return Self::cpu_only_because(config, "WaveDevicePreference::ForceCpu".to_string());
        }
        // One discovery path for direct waves and HAL scans, including policy
        // resolution and per-device fallback when a requested tier is absent.
        let wave = AdaptiveWaveEngine::new(WaveEngineConfig {
            device: config.device.clone(),
            transport: config.transport,
            require_coherent_unified_memory: config.require_coherent_unified_memory,
            cpu_threads: config.cpu.num_threads,
            max_pooled_buffers: config.max_pooled_buffers,
            ..WaveEngineConfig::default()
        });
        if let Some(reason) = wave.vulkan_unavailable_reason() {
            return Self::cpu_only_because(config, reason.to_string());
        }
        Self::assemble(config, Some(Arc::new(wave)), None)
    }

    pub fn cpu_only(cpu: ParallelCpuBackend) -> Self {
        let config = HalConfig {
            device: WaveDevicePreference::ForceCpu,
            cpu,
            ..HalConfig::default()
        };
        Self::cpu_only_because(config, "HybridBackend::cpu_only".to_string())
    }

    pub fn with_wave_engine(engine: Arc<AdaptiveWaveEngine>, config: HalConfig) -> Self {
        let reason = engine.vulkan_engine().is_none().then(|| {
            engine
                .vulkan_unavailable_reason()
                .unwrap_or("wave engine has no Vulkan device")
                .to_string()
        });
        Self::assemble(config, Some(engine), reason)
    }

    fn cpu_only_because(config: HalConfig, reason: String) -> Self {
        Self::assemble(config, None, Some(reason))
    }

    fn assemble(
        config: HalConfig,
        wave: Option<Arc<AdaptiveWaveEngine>>,
        cpu_reason: Option<String>,
    ) -> Self {
        let vulkan = wave.as_ref().and_then(|engine| engine.vulkan_engine());
        let grain = match (config.grain, vulkan) {
            (GrainPolicy::Fixed(table), _) => table,
            (GrainPolicy::MeasuredForDevice, Some(engine)) => {
                GrainTable::measured_for_transport(engine.probe.device_kind, engine.transport())
            }
            (GrainPolicy::MeasuredForDevice, None) => GrainTable::NEVER,
        };
        let cpu_wave = AdaptiveWaveEngine::new(WaveEngineConfig {
            device: WaveDevicePreference::ForceCpu,
            cpu_threads: config.cpu.num_threads,
            max_pooled_buffers: config.max_pooled_buffers,
            ..WaveEngineConfig::default()
        });
        Self {
            inner: Arc::new(Inner {
                config,
                grain,
                wave,
                cpu_wave,
                cpu_reason,
                pools: Pools::default(),
                stats: BackendStats::default(),
            }),
        }
    }

    pub fn config(&self) -> &HalConfig {
        &self.inner.config
    }

    pub fn grain(&self) -> &GrainTable {
        &self.inner.grain
    }

    pub fn cpu(&self) -> &ParallelCpuBackend {
        &self.inner.config.cpu
    }

    pub fn is_vulkan(&self) -> bool {
        self.vulkan_engine().is_some()
    }

    pub fn vulkan_device(&self) -> Option<&PhysicalDeviceProbe> {
        self.vulkan_engine().map(|engine| &engine.probe)
    }

    pub fn memory_transport(&self) -> Option<MemoryTransport> {
        self.vulkan_engine().map(VulkanComputeEngine::transport)
    }

    pub fn wave_engine(&self) -> Option<&Arc<AdaptiveWaveEngine>> {
        self.inner.wave.as_ref()
    }

    pub fn cpu_reason(&self) -> Option<&str> {
        self.inner.cpu_reason.as_deref()
    }

    pub fn vulkan_engine(&self) -> Option<&VulkanComputeEngine> {
        self.inner.wave.as_ref()?.vulkan_engine()
    }

    pub fn describe(&self) -> String {
        let cpu = self.cpu();
        match self.vulkan_device() {
            Some(probe) => format!(
                "Vulkan {} '{}' ({}, {:?}, coherent cached unified {:.2} GiB) + CPU x{} (grain {})",
                probe.api_version_string(),
                probe.device_name,
                probe.device_kind.label(),
                self.memory_transport().unwrap(),
                (probe.max_coherent_cached_unified_heap_bytes as f64) / (1u64 << 30) as f64,
                cpu.num_threads,
                cpu.min_grain,
            ),
            None => format!(
                "CPU x{} (grain {}); no Vulkan: {}",
                cpu.num_threads,
                cpu.min_grain,
                self.cpu_reason().unwrap_or("no reason recorded"),
            ),
        }
    }

    pub fn stats(&self) -> BackendStatsSnapshot {
        self.inner.stats.snapshot()
    }

    pub fn reset_stats(&self) {
        self.inner.stats.reset();
    }

    // ------------------------------------------------------------------
    // Typed zero-copy & adapter scan dispatch
    // ------------------------------------------------------------------

    pub fn planned_route<M: Monoid>(&self, len: usize) -> Route {
        match self.plan::<M>(len) {
            Ok(_) => Route::Gpu,
            Err(route) => route,
        }
    }

    fn plan<M: 'static>(&self, len: usize) -> Result<(KernelDispatch, &VulkanComputeEngine), Route> {
        let known = KernelDispatch::of::<M>().ok_or(Route::CpuNoKernel)?;
        let engine = self.vulkan_engine().ok_or(Route::CpuNoDevice)?;
        if len == 0 || len < known.grain(&self.inner.grain) {
            return Err(Route::CpuBelowGrain);
        }
        Ok((known, engine))
    }

    pub fn inclusive_scan_static<M: Monoid>(&self, items: &[M]) -> Vec<M> {
        match self.scan_static(items, Shape::Inclusive) {
            Some(scanned) => scanned.out,
            None => self.cpu().inclusive_scan(items),
        }
    }

    pub fn exclusive_scan_with_total_static<M: Monoid>(&self, items: &[M]) -> (Vec<M>, M) {
        match self.scan_static(items, Shape::ExclusiveWithTotal) {
            Some(Scanned {
                out,
                total: Some(total),
            }) => (out, total),
            _ => self.cpu().exclusive_scan_with_total(items),
        }
    }

    pub fn exclusive_scan_static<M: Monoid>(&self, items: &[M]) -> Vec<M> {
        self.exclusive_scan_with_total_static(items).0
    }

    fn scan_static<M: Monoid>(&self, items: &[M], shape: Shape) -> Option<Scanned<M>> {
        let class = MonoidClass::of::<M>();
        let outcome = self
            .plan::<M>(items.len())
            .and_then(|(known, engine)| match known {
                KernelDispatch::LexEndo16 => {
                    let src = M::as_lex_endo16_slice(items).expect("M == LexEndo16");
                    self.scan_direct_pod::<M, LexEndo16>(engine, src, shape, |_| true)
                }
                KernelDispatch::AffineAlign => {
                    let src = M::as_affine_align_slice(items).expect("M == AffineAlign");
                    self.scan_direct_pod::<M, AffineAlign>(
                        engine,
                        src,
                        shape,
                        affine_slice_in_domain,
                    )
                }
                KernelDispatch::Bicyclic => {
                    let src = M::as_bicyclic_dyck_slice(items).expect("M == BicyclicDyck");
                    self.scan_direct_pod::<M, BicyclicDyck>(
                        engine,
                        src,
                        shape,
                        bicyclic_slice_in_domain,
                    )
                }
                KernelDispatch::PolyHashEndo64 => {
                    let src = M::as_poly_hash_slice(items).expect("M == PolyHashEndo64");
                    self.scan_direct_pod::<M, PolyHashEndo64>(engine, src, shape, |_| true)
                }
                KernelDispatch::Euler => {
                    let src = M::as_euler_monoid_slice(items).expect("M == EulerMonoid");
                    self.scan_direct_pod::<M, EulerMonoid>(engine, src, shape, |_| true)
                }
                KernelDispatch::ProductBicyclic => {
                    let src = M::as_product_bicyclic_slice(items).expect("M == ProductBicyclic");
                    self.scan_direct_pod::<M, ProductBicyclic>(
                        engine,
                        src,
                        shape,
                        product_slice_in_domain,
                    )
                }
            });
        match outcome {
            Ok(scanned) => {
                self.inner.stats.record(class, Route::Gpu, items.len());
                Some(scanned)
            }
            Err(route) => {
                self.inner.stats.record(class, route, items.len());
                None
            }
        }
    }

    /// GPU-first: no grain, no silent retry on a failed Vulkan submission.
    /// Inputs are uploaded once; use `gpu_parse_frontend_wave_zero_copy` to
    /// avoid the host memcpy. Use `ParseWave::tu` for TU-local views and
    /// `ParseBuffer::unified` to pass the resident columns to other kernels.
    /// The template classifier is syntactic; it cannot resolve C++ lookup.
    pub fn gpu_parse_frontend_wave(&self, tus: &[&[u8]]) -> Result<gpucc_vk::ParseWave, String> {
        let result = if let Some(engine) = self.vulkan_engine() {
            engine.gpu_parse_frontend_wave(tus)
        } else {
            gpucc_vk::cpu_parse_frontend_wave(tus)
        };
        self.track_parse(result)
    }

    pub fn gpu_parse_frontend(&self, src: &[u8]) -> Result<gpucc_vk::ParseWave, String> {
        self.gpu_parse_frontend_wave(&[src])
    }

    /// Start from coherent source mappings, with no host memcpy.
    pub fn gpu_parse_frontend_wave_zero_copy(
        &self,
        tus: &[&UnifiedBuffer<u8>],
    ) -> Result<gpucc_vk::ParseWave, String> {
        let result = if let Some(engine) = self.vulkan_engine() {
            engine.gpu_parse_frontend_wave_zero_copy(tus)
        } else {
            gpucc_vk::cpu_parse_frontend_wave(&tus.iter().map(|t| t.as_slice()).collect::<Vec<_>>())
        };
        self.track_parse(result)
    }

    pub fn gpu_parse_frontend_zero_copy(
        &self,
        src: &UnifiedBuffer<u8>,
    ) -> Result<gpucc_vk::ParseWave, String> {
        self.gpu_parse_frontend_wave_zero_copy(&[src])
    }

    /// Solve a multi-function MIR wave without any host inter-pass traffic.
    /// Invalid input and device errors propagate; budget exhaustion is
    /// reported by `wave.report.converged`, not retried on a different backend.
    pub fn gpu_mir_dataflow_wave(
        &self,
        input: &gpucc_vk::MirWaveInput<'_>,
    ) -> Result<gpucc_vk::MirDataflowWave, String> {
        let Some(engine) = self.vulkan_engine() else {
            return gpucc_vk::cpu_mir_dataflow_wave(input);
        };
        if SelectionEnv::from_process_env().forbids_vulkan().is_some() {
            return gpucc_vk::cpu_mir_dataflow_wave(input);
        }
        let result = engine.gpu_mir_dataflow_wave(input);
        match &result {
            Ok(wave) => self
                .inner
                .stats
                .record_dispatches(wave.report.gpu_dispatches),
            Err(e) => self.inner.stats.record_gpu_error(e.clone()),
        }
        result
    }

    /// Resolve symbols, lay out and scatter sections and patch RELAs in one
    /// submission. Structural input errors and failed GPU requests propagate;
    /// never silently redo a failed link on the CPU. Missing optional device
    /// features take the same reference route as a GPU-less sandbox.
    pub fn gpu_link_elf64_wave(
        &self,
        input: &gpucc_vk::LinkInput<'_>,
    ) -> Result<gpucc_vk::LinkWave, String> {
        let Some(engine) = self.vulkan_engine().filter(|e| e.supports_elf64_link()) else {
            return gpucc_vk::cpu_link_elf64_wave(input);
        };
        if SelectionEnv::from_process_env().forbids_vulkan().is_some() {
            return gpucc_vk::cpu_link_elf64_wave(input);
        }
        let result = engine.gpu_link_elf64_wave(input);
        match &result {
            Ok(wave) => self
                .inner
                .stats
                .record_dispatches(wave.report.gpu_dispatches),
            Err(e) => self.inner.stats.record_gpu_error(e.clone()),
        }
        result
    }

    fn track_parse(
        &self,
        result: Result<gpucc_vk::ParseWave, String>,
    ) -> Result<gpucc_vk::ParseWave, String> {
        match &result {
            Ok(wave) => self
                .inner
                .stats
                .record_dispatches(wave.report.gpu_dispatches),
            Err(e) if self.is_vulkan() => self.inner.stats.record_gpu_error(e.clone()),
            _ => {}
        }
        result
    }

    /// Out-of-place resident scan. Only `output[..input.len()]` is written;
    /// on UMA both base addresses go directly into the scan dispatch.
    /// The input domain is the same as for `scan_unified_in_place`.
    pub fn scan_unified<M: GpuMonoid>(
        &self,
        input: &UnifiedBuffer<M>,
        output: &mut UnifiedBuffer<M>,
        exclusive: bool,
    ) -> Result<WaveBackend, String> {
        if output.len() < input.len() {
            return Err("resident scan output is too small".into());
        }
        if let Some(e) = self.vulkan_engine() {
            if exclusive {
                e.scan_exclusive_zero_copy(input, output)?;
            } else {
                e.scan_inclusive_zero_copy(input, output)?;
            }
            if !input.is_empty() {
                self.inner.stats.record(MonoidClass::of::<M>(), Route::Gpu, input.len());
            }
            Ok(WaveBackend::Vulkan)
        } else {
            output[..input.len()].copy_from_slice(input);
            self.scan_unified_in_place(output, input.len(), exclusive)
        }
    }

    /// Direct native-layout scan of exactly `buf[..len]`. Resident buffers
    /// bypass the Vec adapter, codec, grain and upload/readback pools. As in
    /// gpucc-vk, callers supply valid alignment and nonoverflowing Dyck inputs.
    pub fn scan_unified_in_place<M: GpuMonoid>(
        &self,
        buf: &mut UnifiedBuffer<M>,
        len: usize,
        exclusive: bool,
    ) -> Result<WaveBackend, String> {
        if len > buf.len() {
            return Err("scan exceeds the resident buffer".into());
        }
        let class = MonoidClass::of::<M>();
        if let Some(e) = self.vulkan_engine() {
            if exclusive {
                e.scan_exclusive_in_place_zero_copy(buf, len)?;
            } else {
                e.scan_inclusive_in_place_zero_copy(buf, len)?;
            }
            if len > 0 {
                self.inner.stats.record(class, Route::Gpu, len);
            }
            Ok(WaveBackend::Vulkan)
        } else {
            let data = &mut buf[..len];
            if exclusive && len > 0 {
                data.copy_within(..len - 1, 1);
                data[0] = M::IDENTITY;
            }
            gpucc_vk::wave_batch::cpu_par_inclusive_scan_in_place(data, self.cpu().num_threads);
            self.inner.stats.record(class, Route::CpuNoDevice, len);
            Ok(WaveBackend::Cpu)
        }
    }

    pub fn fused_wave_gpu_min_grain(&self) -> usize {
        self.inner.grain.lex_endo16
    }

    pub fn fused_frontend_multi_tu_wave(
        &self,
        tus: &[&[u8]],
    ) -> Result<FusedMultiTuFrontendWave, String> {
        self.fused_frontend_multi_tu_wave_with_options(tus, FusedFrontendOptions::FULL)
    }

    pub fn fused_frontend_multi_tu_wave_with_options(
        &self,
        tus: &[&[u8]],
        options: FusedFrontendOptions,
    ) -> Result<FusedMultiTuFrontendWave, String> {
        let min_grain = self.fused_wave_gpu_min_grain();
        let wave = match self.wave_engine() {
            Some(engine) if self.is_vulkan() => {
                let w = engine
                    .fused_frontend_multi_tu_wave_with_grain_and_options(tus, min_grain, options)?;
                if w.report.backend == WaveBackend::Cpu
                    && w.report.flat_elements > 0
                    && w.report.flat_elements >= min_grain
                    && u32::try_from(w.report.flat_elements).is_ok()
                    && let Some(err) = engine.stats().last_vulkan_error
                {
                    self.inner.stats.record_gpu_error(err);
                }
                w
            }
            _ => self
                .inner
                .cpu_wave
                .fused_frontend_multi_tu_wave_with_options(tus, options)?,
        };
        self.inner.stats.record_fused_wave(
            wave.report.backend == WaveBackend::Vulkan,
            !options.compute_hash_index,
            wave.report.total_source_bytes,
            wave.report.unified_buffer_allocations,
            wave.report.unified_buffer_reuses,
        );
        Ok(wave)
    }

    pub fn fused_lex_dyck_multi_tu_wave(
        &self,
        tus: &[&[u8]],
    ) -> Result<FusedMultiTuFrontendWave, String> {
        self.fused_frontend_multi_tu_wave_with_options(tus, FusedFrontendOptions::LEX_DYCK)
    }

    fn gpu_failed(&self, error: String) -> Route {
        self.inner.stats.record_gpu_error(error);
        Route::CpuGpuError
    }

    fn lease<W: PooledWire>(
        &self,
        engine: &VulkanComputeEngine,
        needed: usize,
    ) -> Result<Lease<'_, W>, Route> {
        let pooled = {
            let mut free = lock_ignoring_poison(W::pool(&self.inner.pools));
            let best = free
                .iter()
                .enumerate()
                .filter(|(_, b)| b.len() >= needed)
                .min_by_key(|(_, b)| b.len())
                .map(|(i, _)| i);
            best.map(|i| free.swap_remove(i))
        };
        let reused = pooled.is_some();
        let buffer = match pooled {
            Some(buffer) => buffer,
            None => {
                let wanted = needed.max(MIN_POOLED_ELEMS);
                let len = wanted.checked_next_power_of_two().unwrap_or(wanted);
                engine
                    .alloc_unified_buffer::<W>(len)
                    .map_err(|e| self.gpu_failed(e))?
            }
        };
        self.inner.stats.record_buffer(reused);
        Ok(Lease {
            buffer: Some(buffer),
            pools: &self.inner.pools,
            max_pooled: self.inner.config.max_pooled_buffers,
        })
    }

    /// Direct `memcpy` zero-repacking path for shared `#[repr(C)]` `gpucc-algebra` POD monoids
    /// including native 24-byte products and wrapping 8-byte Euler values.
    fn scan_direct_pod<M, W>(
        &self,
        engine: &VulkanComputeEngine,
        src: &[W],
        shape: Shape,
        in_domain: impl FnOnce(&[W]) -> bool,
    ) -> Result<Scanned<M>, Route>
    where
        M: Monoid,
        W: PooledWire,
    {
        let n = src.len();
        if u32::try_from(n).is_err() || !in_domain(src) {
            return Err(Route::CpuOutsideDomain);
        }
        let mut lease = self.lease::<W>(engine, n)?;

        let encode_started = Instant::now();
        lease.buffer_mut().as_mut_slice()[..n].copy_from_slice(src);
        let encode_time = encode_started.elapsed();

        let scan_time = engine
            .scan_inclusive_in_place_zero_copy(lease.buffer_mut(), n)
            .map_err(|e| self.gpu_failed(e))?;

        let decode_started = Instant::now();
        let scanned = &lease.buffer().as_slice()[..n];
        let result = match shape {
            Shape::Inclusive => Scanned {
                out: cast_owned::<Vec<W>, Vec<M>>(scanned.to_vec()),
                total: None,
            },
            Shape::ExclusiveWithTotal => {
                let mut out = Vec::with_capacity(n);
                out.push(<W as CopyMonoid>::IDENTITY);
                out.extend_from_slice(&scanned[..n - 1]);
                let total = scanned[n - 1];
                Scanned {
                    out: cast_owned::<Vec<W>, Vec<M>>(out),
                    total: Some(cast_owned::<W, M>(total)),
                }
            }
        };
        self.inner
            .stats
            .record_gpu_times(encode_time, scan_time, decode_started.elapsed());
        Ok(result)
    }

}

impl core::fmt::Debug for HybridBackend {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HybridBackend")
            .field("backend", &self.describe())
            .field("grain", &self.inner.grain)
            .finish()
    }
}

impl ComputeBackend for HybridBackend {
    fn exclusive_scan_with_total<M: Monoid>(&self, items: &[M]) -> (Vec<M>, M) {
        self.exclusive_scan_with_total_static(items)
    }

    fn inclusive_scan<M: Monoid>(&self, items: &[M]) -> Vec<M> {
        self.inclusive_scan_static(items)
    }

    fn reduce<M: Monoid>(&self, items: &[M]) -> M {
        self.inner
            .stats
            .record(MonoidClass::of::<M>(), Route::CpuReduce, items.len());
        self.cpu().reduce(items)
    }

    fn parallel_map<T, F>(&self, len: usize, f: F) -> Vec<T>
    where
        T: Send,
        F: Fn(usize) -> T + Sync,
    {
        self.inner.stats.record_parallel_map(len);
        self.cpu().parallel_map(len, f)
    }

    fn parallel_compile_items<T, R, F>(&self, items: &[T], f: F) -> Vec<R>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &T) -> R + Sync,
    {
        self.inner.stats.record_compile_batch(items.len());
        self.cpu().parallel_compile_items(items, f)
    }
}

// ============================================================================
// Backend selection
// ============================================================================

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SelectionEnv {
    pub pure_sandbox: bool,
    pub force_cpu: bool,
    pub transport: MemoryTransportPolicy,
}

impl SelectionEnv {
    pub const PURE_SANDBOX_VAR: &'static str = "GPUCC_PURE_SANDBOX";
    pub const FORCE_CPU_VAR: &'static str = "GPUCC_FORCE_CPU";
    pub const TRANSPORT_VAR: &'static str = MemoryTransportPolicy::ENV_VAR;

    pub fn from_process_env() -> Self {
        let force_cpu = std::env::var_os(Self::FORCE_CPU_VAR).is_some_and(|value| {
            let value = value.to_string_lossy().trim().to_ascii_lowercase();
            !matches!(value.as_str(), "" | "0" | "false" | "no" | "off")
        });
        Self {
            pure_sandbox: std::env::var_os(Self::PURE_SANDBOX_VAR).is_some(),
            force_cpu,
            // Defer reporting an invalid value to fallible device discovery:
            // CPU-only and explicit transport overrides need not parse it.
            transport: MemoryTransportPolicy::from_env().unwrap_or_default(),
        }
    }

    pub fn forbids_vulkan(&self) -> Option<&'static str> {
        if self.pure_sandbox {
            Some(Self::PURE_SANDBOX_VAR)
        } else if self.force_cpu {
            Some(Self::FORCE_CPU_VAR)
        } else {
            None
        }
    }
}

pub fn select_backend() -> HybridBackend {
    static SHARED: OnceLock<HybridBackend> = OnceLock::new();
    SHARED
        .get_or_init(|| select_backend_with(HalConfig::default(), SelectionEnv::from_process_env()))
        .clone()
}

pub fn select_backend_with(mut config: HalConfig, env: SelectionEnv) -> HybridBackend {
    if let Some(var) = env.forbids_vulkan() {
        return HybridBackend::cpu_only_because(config, format!("{var} is set"));
    }
    if config.transport == MemoryTransportPolicy::Auto {
        config.transport = env.transport;
    }
    HybridBackend::new(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpucc_algebra::{DyckMonoid, MinAnsvKey, SequentialBackend};

    #[test]
    fn par_fill_matches_sequential_fill_for_every_thread_count() {
        for len in [0usize, 1, 2, 7, 64, 1000] {
            let expect: Vec<u64> = (0..len as u64).map(|i| i * i).collect();
            for threads in [1usize, 2, 3, 8, 64] {
                let mut out = vec![0u64; len];
                let sums: Vec<u64> = par_fill(&mut out, threads, &|i, acc: &mut u64| {
                    *acc += i as u64;
                    Some((i * i) as u64)
                })
                .unwrap();
                assert_eq!(out, expect);
                assert_eq!(sums.iter().sum::<u64>(), (0..len as u64).sum::<u64>());
            }
        }
    }

    #[test]
    fn par_fill_reports_refusal_from_any_chunk() {
        for threads in [1usize, 4] {
            let mut out = vec![0u32; 100];
            let refused: Option<Vec<()>> =
                par_fill(&mut out, threads, &|i, _| (i != 77).then_some(i as u32));
            assert!(refused.is_none());
        }
    }

    #[test]
    fn collect_shape_builds_inclusive_and_exclusive_results() {
        let prefix = |i: usize| {
            Some(BicyclicDyck {
                closes: 0,
                opens: i as u32 + 1,
            })
        };
        let inclusive = collect_shape(4, Shape::Inclusive, 2, &prefix).unwrap();
        assert_eq!(
            inclusive.out.iter().map(|b| b.opens).collect::<Vec<_>>(),
            [1, 2, 3, 4]
        );
        assert!(inclusive.total.is_none());
        let exclusive = collect_shape(4, Shape::ExclusiveWithTotal, 2, &prefix).unwrap();
        assert_eq!(
            exclusive.out.iter().map(|b| b.opens).collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        assert_eq!(exclusive.total.unwrap().opens, 4);
        let single = collect_shape(1, Shape::ExclusiveWithTotal, 1, &prefix).unwrap();
        assert_eq!((single.out[0].opens, single.total.unwrap().opens), (0, 1));
    }

    #[test]
    fn typed_dispatch_knows_all_shared_zero_copy_and_adapter_types() {
        assert_eq!(
            KernelDispatch::of::<LexEndo16>(),
            Some(KernelDispatch::LexEndo16)
        );
        assert_eq!(
            KernelDispatch::of::<AffineAlign>(),
            Some(KernelDispatch::AffineAlign)
        );
        assert_eq!(
            KernelDispatch::of::<BicyclicDyck>(),
            Some(KernelDispatch::Bicyclic)
        );
        assert_eq!(
            KernelDispatch::of::<ProductBicyclic>(),
            Some(KernelDispatch::ProductBicyclic)
        );
        assert_eq!(
            KernelDispatch::of::<PolyHashEndo64>(),
            Some(KernelDispatch::PolyHashEndo64)
        );
        assert_eq!(
            KernelDispatch::of::<EulerMonoid>(),
            Some(KernelDispatch::Euler)
        );
        assert_eq!(KernelDispatch::of::<DyckMonoid>(), None);
        assert_eq!(KernelDispatch::of::<MinAnsvKey>(), None);
        assert_eq!(
            KernelDispatch::of::<gpucc_algebra::Opposite<BicyclicDyck>>(),
            None
        );
    }

    #[test]
    fn cpu_only_backend_runs_typed_and_trait_paths_on_the_cpu() {
        let backend = HybridBackend::cpu_only(ParallelCpuBackend::with_threads(2));
        assert!(!backend.is_vulkan());
        assert!(backend.wave_engine().is_none());
        assert_eq!(backend.cpu_reason(), Some("HybridBackend::cpu_only"));
        let items: Vec<BicyclicDyck> = (0..5000u32)
            .map(|i| BicyclicDyck {
                closes: i % 2,
                opens: (i + 1) % 2,
            })
            .collect();
        let expect = SequentialBackend.exclusive_scan_with_total(&items);
        assert_eq!(backend.exclusive_scan_with_total_static(&items), expect);
        assert_eq!(backend.exclusive_scan_with_total(&items), expect);
        assert_eq!(
            backend.planned_route::<BicyclicDyck>(usize::MAX),
            Route::CpuNoDevice
        );
        assert_eq!(
            backend.planned_route::<LexEndo16>(usize::MAX),
            Route::CpuNoDevice
        );
        assert_eq!(backend.planned_route::<BicyclicDyck>(1), Route::CpuNoDevice);
        assert_eq!(
            backend.planned_route::<DyckMonoid>(usize::MAX),
            Route::CpuNoKernel
        );
        assert_eq!(
            backend.planned_route::<MinAnsvKey>(usize::MAX),
            Route::CpuNoKernel
        );
        let stats = backend.stats();
        assert_eq!(stats.gpu_scans(), 0);
        assert_eq!(stats.class(MonoidClass::Bicyclic).total_calls(), 2);

        let lex_items: Vec<LexEndo16> = b"int x = /* c */ 1;"
            .iter()
            .map(|&b| LexEndo16::from_source_byte(b))
            .collect();
        assert_eq!(
            ComputeBackend::inclusive_scan(&backend, &lex_items),
            SequentialBackend.inclusive_scan(&lex_items)
        );
    }

    #[test]
    fn selection_env_switches_keep_the_backend_off_vulkan() {
        for env in [
            SelectionEnv {
                pure_sandbox: true,
                force_cpu: false,
                ..SelectionEnv::default()
            },
            SelectionEnv {
                pure_sandbox: false,
                force_cpu: true,
                ..SelectionEnv::default()
            },
            SelectionEnv {
                pure_sandbox: true,
                force_cpu: true,
                ..SelectionEnv::default()
            },
        ] {
            let backend = select_backend_with(HalConfig::default(), env);
            assert!(!backend.is_vulkan());
            let reason = backend.cpu_reason().unwrap();
            assert!(reason.contains("GPUCC_"), "{reason}");
        }
        assert_eq!(SelectionEnv::default().forbids_vulkan(), None);
    }
}

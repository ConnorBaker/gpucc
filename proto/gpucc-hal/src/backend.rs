//! [`HybridBackend`]: `ComputeBackend` over one shared Vulkan 1.4 engine with zero-copy
//! `UnifiedBuffer` transfers for canonical `gpucc-algebra` `#[repr(C)]` monoids, deterministic
//! multi-threaded CPU fallback, fused single-submit zero-copy multi-TU frontend wave execution,
//! and [`select_backend`].

use crate::codec::{
    KernelDispatch, KernelMonoid, ProductLayout, SumTally, affine_slice_in_domain,
    bicyclic_slice_in_domain,
};
use crate::stats::{BackendStats, BackendStatsSnapshot, MonoidClass, Route};
use gpucc_algebra::{
    AffineAlign, BicyclicDyck, ComputeBackend, CopyMonoid, DfaEndo as AlgebraDfaEndo, EulerMonoid,
    LexEndo16, Monoid, ParallelCpuBackend, PolyHashEndo64, ProductBicyclic,
};
use gpucc_ir::lexer::DfaEndo;
use gpucc_vk::device::{DeviceKind, PhysicalDeviceProbe, VulkanInstance};
use gpucc_vk::engine::FusedFrontendOptions;
use gpucc_vk::wave_batch::{
    AdaptiveWaveEngine, DEFAULT_GPU_MIN_GRAIN, DEFAULT_MAX_POOLED_BUFFERS,
    FusedMultiTuFrontendWave, WaveBackend, WaveDevicePreference, WaveEngineConfig,
    rank_wave_devices,
};
use gpucc_vk::{GpuMonoid, UnifiedBuffer, VulkanComputeEngine};
use rayon::prelude::*;
use std::any::Any;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

/// Smallest `UnifiedBuffer` the pool allocates, in elements.
const MIN_POOLED_ELEMS: usize = 16_384;

/// Default elements per CPU thread while encoding into and decoding out of the slab.
pub const DEFAULT_CODEC_PAR_GRAIN: usize = 131_072;

// ============================================================================
// Configuration
// ============================================================================

/// Minimum scan length, in elements, at which each monoid's scans go to the GPU.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GrainTable {
    pub lex_endo16: usize,
    pub dfa_endo: usize,
    pub affine_align: usize,
    pub bicyclic: usize,
    pub product_bicyclic: usize,
    pub poly_hash: usize,
    pub euler: usize,
}

impl GrainTable {
    /// Crossover lengths measured on the NVIDIA GB10 (20 CPU cores, Vulkan 1.4.351).
    pub const MEASURED_GB10: Self = Self {
        lex_endo16: DEFAULT_GPU_MIN_GRAIN,
        dfa_endo: 131_072,
        affine_align: usize::MAX,
        bicyclic: usize::MAX,
        product_bicyclic: usize::MAX,
        poly_hash: 65_536,
        euler: usize::MAX,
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
            dfa_endo: grain,
            affine_align: grain,
            bicyclic: grain,
            product_bicyclic: grain,
            poly_hash: grain,
            euler: grain,
        }
    }

    pub const fn measured_for(kind: DeviceKind) -> Self {
        match kind {
            DeviceKind::Cpu => Self::MEASURED_SOFTWARE_ICD,
            _ => Self::MEASURED_GB10,
        }
    }

    /// Grain for `class`, or `None` if the class has no GPU kernel.
    pub const fn for_class(&self, class: MonoidClass) -> Option<usize> {
        match class {
            MonoidClass::LexEndo16 => Some(self.lex_endo16),
            MonoidClass::DfaEndo => Some(self.dfa_endo),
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
    /// [`GrainTable::measured_for`] the kind of the selected device.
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
    pub require_coherent_unified_memory: bool,
    pub grain: GrainPolicy,
    pub cpu: ParallelCpuBackend,
    pub codec_par_grain: usize,
    pub max_pooled_buffers: usize,
}

impl Default for HalConfig {
    fn default() -> Self {
        Self {
            device: WaveDevicePreference::Auto,
            require_coherent_unified_memory: true,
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
}

trait PooledWire: GpuMonoid {
    fn pool(pools: &Pools) -> &Pool<Self>;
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

type LaneTallies = [SumTally; ProductLayout::LANES];

/// De-interleave `ProductBicyclic` (`[BicyclicDyck; 3]`) directly into three contiguous
/// `BicyclicDyck` lanes in one pass, with zero struct conversion.
fn fill_product_lanes(
    items: &[ProductBicyclic],
    slab: &mut [BicyclicDyck],
    layout: &ProductLayout,
    threads: usize,
) -> LaneTallies {
    let n = layout.len();
    let (lane0, rest) = slab.split_at_mut(layout.boundary_index(0));
    let (lane1, rest) = rest[1..].split_at_mut(n);
    let lane2 = &mut rest[1..];
    assert!(lane0.len() == n && lane1.len() == n && lane2.len() == n && items.len() == n);

    type Lane<'a> = &'a mut [BicyclicDyck];
    let fill_chunk = |(src, ((l0, l1), l2)): (&[ProductBicyclic], ((Lane<'_>, Lane<'_>), Lane<'_>))| {
        let mut tallies = LaneTallies::default();
        for (((item, s0), s1), s2) in src.iter().zip(l0).zip(l1).zip(l2) {
            let [b0, b1, b2] = item.0;
            tallies[0].add(u64::from(b0.closes), u64::from(b0.opens));
            tallies[1].add(u64::from(b1.closes), u64::from(b1.opens));
            tallies[2].add(u64::from(b2.closes), u64::from(b2.opens));
            *s0 = b0;
            *s1 = b1;
            *s2 = b2;
        }
        tallies
    };

    let threads = threads.min(n).max(1);
    let per_chunk: Vec<LaneTallies> = if threads == 1 {
        vec![fill_chunk((items, ((lane0, lane1), lane2)))]
    } else {
        let chunk_len = n.div_ceil(threads);
        (
            items.par_chunks(chunk_len),
            (
                (lane0.par_chunks_mut(chunk_len), lane1.par_chunks_mut(chunk_len)),
                lane2.par_chunks_mut(chunk_len),
            ),
        )
            .into_par_iter()
            .map(fill_chunk)
            .collect()
    };
    let mut merged = LaneTallies::default();
    for tallies in per_chunk {
        for (total, tally) in merged.iter_mut().zip(tallies) {
            *total = SumTally::merged(*total, tally);
        }
    }
    merged
}

// ============================================================================
// Typed dispatch (`std::any::TypeId`)
// ============================================================================

impl KernelDispatch {
    fn grain(self, table: &GrainTable) -> usize {
        match self {
            Self::LexEndo16 | Self::AlgebraDfaEndo => table.lex_endo16,
            Self::DfaEndo => table.dfa_endo,
            Self::AffineAlign => table.affine_align,
            Self::Bicyclic => table.bicyclic,
            Self::ProductBicyclic => table.product_bicyclic,
            Self::PolyHashEndo64 => table.poly_hash,
            Self::Euler => table.euler,
        }
    }
}

#[inline(always)]
fn view_as<M: 'static, K: 'static>(item: &M) -> &K {
    (item as &dyn Any)
        .downcast_ref::<K>()
        .expect("typed dispatch established M == K")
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
// Device discovery
// ============================================================================

fn matches_preference(probe: &PhysicalDeviceProbe, preference: &WaveDevicePreference) -> bool {
    match preference {
        WaveDevicePreference::Auto => true,
        WaveDevicePreference::ForceCpu => false,
        WaveDevicePreference::Kind(kind) => probe.device_kind == *kind,
        WaveDevicePreference::NameContains(text) => probe
            .device_name
            .to_ascii_lowercase()
            .contains(&text.to_ascii_lowercase()),
    }
}

fn discover_engine(config: &HalConfig) -> Result<VulkanComputeEngine, String> {
    let instance = VulkanInstance::new()?;
    let probes = instance.probe_devices()?;
    let mut rejected = Vec::new();
    for i in rank_wave_devices(&probes) {
        let probe = &probes[i];
        if !matches_preference(probe, &config.device) {
            continue;
        }
        if config.require_coherent_unified_memory && !probe.has_coherent_cached_unified_memory() {
            rejected.push(format!(
                "{}: no coherent cached unified memory heap",
                probe.device_name
            ));
            continue;
        }
        match VulkanComputeEngine::new(&instance, probe) {
            Ok(engine) => return Ok(engine),
            Err(e) => rejected.push(format!("{}: {e}", probe.device_name)),
        }
    }
    let seen: Vec<String> = probes
        .iter()
        .map(|p| format!("{} (Vulkan {})", p.device_name, p.api_version_string()))
        .collect();
    Err(format!(
        "no usable Vulkan 1.4 BDA device for {:?}; enumerated: [{}]; rejected: [{}]",
        config.device,
        seen.join(", "),
        rejected.join("; ")
    ))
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
        match discover_engine(&config) {
            Ok(engine) => {
                let wave_config = WaveEngineConfig {
                    device: config.device.clone(),
                    cpu_threads: config.cpu.num_threads,
                    max_pooled_buffers: config.max_pooled_buffers,
                    ..WaveEngineConfig::default()
                };
                let wave = AdaptiveWaveEngine::with_vulkan_engine(engine, wave_config);
                Self::assemble(config, Some(Arc::new(wave)), None)
            }
            Err(reason) => Self::cpu_only_because(config, reason),
        }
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
        let device_kind = wave
            .as_ref()
            .and_then(|engine| engine.vulkan_device())
            .map(|probe| probe.device_kind);
        let grain = match (config.grain, device_kind) {
            (GrainPolicy::Fixed(table), _) => table,
            (GrainPolicy::MeasuredForDevice, Some(kind)) => GrainTable::measured_for(kind),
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

    pub fn wave_engine(&self) -> Option<&Arc<AdaptiveWaveEngine>> {
        self.inner.wave.as_ref()
    }

    pub fn cpu_reason(&self) -> Option<&str> {
        self.inner.cpu_reason.as_deref()
    }

    fn vulkan_engine(&self) -> Option<&VulkanComputeEngine> {
        self.inner.wave.as_ref()?.vulkan_engine()
    }

    pub fn describe(&self) -> String {
        let cpu = self.cpu();
        match self.vulkan_device() {
            Some(probe) => format!(
                "Vulkan {} '{}' ({}, coherent cached unified {:.2} GiB) + CPU x{} (grain {})",
                probe.api_version_string(),
                probe.device_name,
                probe.device_kind.label(),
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
        let outcome = self.plan::<M>(items.len()).and_then(|(known, engine)| match known {
            KernelDispatch::LexEndo16 => {
                let src = M::as_lex_endo16_slice(items).expect("M == LexEndo16");
                self.scan_direct_pod::<M, LexEndo16>(engine, src, shape, |_| true)
            }
            KernelDispatch::AlgebraDfaEndo => {
                let src = M::as_dfa_endo_slice(items).expect("M == gpucc_algebra::DfaEndo");
                self.scan_algebra_dfa(engine, src, shape).map(cast_owned)
            }
            KernelDispatch::DfaEndo => self
                .scan_elementwise::<M, DfaEndo>(engine, items, shape)
                .map(cast_owned),
            KernelDispatch::AffineAlign => {
                let src = M::as_affine_align_slice(items).expect("M == AffineAlign");
                self.scan_direct_pod::<M, AffineAlign>(engine, src, shape, affine_slice_in_domain)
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
            KernelDispatch::Euler => self
                .scan_elementwise::<M, EulerMonoid>(engine, items, shape)
                .map(cast_owned),
            KernelDispatch::ProductBicyclic => {
                let src = M::as_product_bicyclic_slice(items).expect("M == ProductBicyclic");
                self.scan_product(engine, src, shape).map(cast_owned)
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

    pub fn fused_wave_gpu_min_grain(&self) -> usize {
        match self.inner.config.grain {
            GrainPolicy::Fixed(table) => table.dfa_endo.min(table.lex_endo16),
            GrainPolicy::MeasuredForDevice => match self.vulkan_device().map(|p| p.device_kind) {
                Some(DeviceKind::Cpu) | None => usize::MAX,
                Some(_) => DEFAULT_GPU_MIN_GRAIN,
            },
        }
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

    fn codec_threads(&self, elements: usize) -> usize {
        let config = &self.inner.config;
        (elements / config.codec_par_grain.max(1)).clamp(1, config.cpu.num_threads.max(1))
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
    /// (`LexEndo16`, `AffineAlign`, `BicyclicDyck` / `Bicyclic`, `PolyHashEndo64`).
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

    /// `#[repr(transparent)]` `gpucc_algebra::DfaEndo(LexEndo16)` wrapper scan.
    fn scan_algebra_dfa(
        &self,
        engine: &VulkanComputeEngine,
        src: &[AlgebraDfaEndo],
        shape: Shape,
    ) -> Result<Scanned<AlgebraDfaEndo>, Route> {
        let n = src.len();
        if u32::try_from(n).is_err() {
            return Err(Route::CpuOutsideDomain);
        }
        let mut lease = self.lease::<LexEndo16>(engine, n)?;

        let encode_started = Instant::now();
        for (slot, item) in lease.buffer_mut().as_mut_slice()[..n].iter_mut().zip(src) {
            *slot = item.0;
        }
        let encode_time = encode_started.elapsed();

        let scan_time = engine
            .scan_inclusive_in_place_zero_copy(lease.buffer_mut(), n)
            .map_err(|e| self.gpu_failed(e))?;

        let decode_started = Instant::now();
        let scanned = &lease.buffer().as_slice()[..n];
        let result = collect_shape(n, shape, 1, &|i| Some(AlgebraDfaEndo(scanned[i])))
            .ok_or(Route::CpuOutsideDomain)?;
        self.inner
            .stats
            .record_gpu_times(encode_time, scan_time, decode_started.elapsed());
        Ok(result)
    }

    /// Thin adapter scan for IR monoids with distinct wire layouts (`lexer::DfaEndo` `[u8; 16]`, `EulerMonoid`).
    fn scan_elementwise<M, K>(
        &self,
        engine: &VulkanComputeEngine,
        items: &[M],
        shape: Shape,
    ) -> Result<Scanned<K>, Route>
    where
        M: Sync + 'static,
        K: KernelMonoid,
        K::Wire: PooledWire,
    {
        let n = items.len();
        if u32::try_from(n).is_err() {
            return Err(Route::CpuOutsideDomain);
        }
        let threads = self.codec_threads(n);
        let mut lease = self.lease::<K::Wire>(engine, n)?;

        let encode_started = Instant::now();
        let tallies = par_fill(
            &mut lease.buffer_mut().as_mut_slice()[..n],
            threads,
            &|i, tally: &mut K::Tally| view_as::<M, K>(&items[i]).encode(tally),
        )
        .ok_or(Route::CpuOutsideDomain)?;
        let tally = tallies
            .into_iter()
            .fold(K::Tally::default(), K::merge_tally);
        if !K::tally_in_domain(&tally) {
            return Err(Route::CpuOutsideDomain);
        }
        let encode_time = encode_started.elapsed();

        let scan_time = engine
            .scan_inclusive_in_place_zero_copy(lease.buffer_mut(), n)
            .map_err(|e| self.gpu_failed(e))?;

        let decode_started = Instant::now();
        let scanned = &lease.buffer().as_slice()[..n];
        let result = collect_shape(n, shape, threads, &|i| K::decode(scanned[i]))
            .ok_or(Route::CpuOutsideDomain)?;
        self.inner
            .stats
            .record_gpu_times(encode_time, scan_time, decode_started.elapsed());
        Ok(result)
    }

    /// `ProductBicyclic`: three `BicyclicDyck` lanes in one slab, one scan (see `ProductLayout`).
    fn scan_product(
        &self,
        engine: &VulkanComputeEngine,
        items: &[ProductBicyclic],
        shape: Shape,
    ) -> Result<Scanned<ProductBicyclic>, Route> {
        let n = items.len();
        let layout = ProductLayout::new(n).ok_or(Route::CpuOutsideDomain)?;
        let wire_len = layout.wire_len();
        if u32::try_from(wire_len).is_err() {
            return Err(Route::CpuOutsideDomain);
        }
        let threads = self.codec_threads(n);
        let mut lease = self.lease::<BicyclicDyck>(engine, wire_len)?;

        let encode_started = Instant::now();
        let slab = &mut lease.buffer_mut().as_mut_slice()[..wire_len];
        let lane_tallies = fill_product_lanes(items, slab, &layout, threads);
        if !ProductLayout::in_domain(&lane_tallies) {
            return Err(Route::CpuOutsideDomain);
        }
        for (lane, lane_tally) in lane_tallies.iter().enumerate().take(ProductLayout::LANES - 1) {
            slab[layout.boundary_index(lane)] = ProductLayout::boundary(lane_tally);
        }
        let encode_time = encode_started.elapsed();

        let scan_time = engine
            .scan_inclusive_in_place_zero_copy(lease.buffer_mut(), wire_len)
            .map_err(|e| self.gpu_failed(e))?;

        let decode_started = Instant::now();
        let scanned = &lease.buffer().as_slice()[..wire_len];
        let bases = layout.bases(scanned).ok_or(Route::CpuOutsideDomain)?;
        let result = collect_shape(n, shape, threads, &|i| layout.decode_at(scanned, &bases, i))
            .ok_or(Route::CpuOutsideDomain)?;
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
}

impl SelectionEnv {
    pub const PURE_SANDBOX_VAR: &'static str = "GPUCC_PURE_SANDBOX";
    pub const FORCE_CPU_VAR: &'static str = "GPUCC_FORCE_CPU";

    pub fn from_process_env() -> Self {
        let force_cpu = std::env::var_os(Self::FORCE_CPU_VAR).is_some_and(|value| {
            let value = value.to_string_lossy().trim().to_ascii_lowercase();
            !matches!(value.as_str(), "" | "0" | "false" | "no" | "off")
        });
        Self {
            pure_sandbox: std::env::var_os(Self::PURE_SANDBOX_VAR).is_some(),
            force_cpu,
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

pub fn select_backend_with(config: HalConfig, env: SelectionEnv) -> HybridBackend {
    match env.forbids_vulkan() {
        Some(var) => HybridBackend::cpu_only_because(config, format!("{var} is set")),
        None => HybridBackend::new(config),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpucc_algebra::SequentialBackend;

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
            KernelDispatch::of::<AlgebraDfaEndo>(),
            Some(KernelDispatch::AlgebraDfaEndo)
        );
        assert_eq!(
            KernelDispatch::of::<DfaEndo>(),
            Some(KernelDispatch::DfaEndo)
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
        assert_eq!(KernelDispatch::of::<gpucc_ir::dyck::DyckMonoid>(), None);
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
            backend.planned_route::<gpucc_ir::dyck::DyckMonoid>(usize::MAX),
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
            },
            SelectionEnv {
                pure_sandbox: false,
                force_cpu: true,
            },
            SelectionEnv {
                pure_sandbox: true,
                force_cpu: true,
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

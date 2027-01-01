//! [`HybridBackend`]: gpucc-ir's `ComputeBackend` over one shared Vulkan 1.4 engine with a
//! deterministic multi-threaded CPU fallback, fused single-submit zero-copy multi-TU frontend
//! wave execution, and [`select_backend`].
//!
//! Because `gpucc_ir::algebra::Monoid` carries `'static`, both the `ComputeBackend` trait methods
//! (`inclusive_scan`, `exclusive_scan`, `exclusive_scan_with_total`) and the explicit `*_static`
//! methods dispatch directly on `std::any::TypeId::of::<M>()` (see [`KernelDispatch`]), encode the
//! elements into a pooled `UnifiedBuffer`, run one in-place inclusive scan on the GPU, and decode
//! the result. Every scan that does not run on the GPU runs on `ParallelCpuBackend`, so the result
//! is bit-identical on every route.

use crate::codec::{KernelDispatch, KernelMonoid, ProductLayout, SumTally};
use crate::stats::{BackendStats, BackendStatsSnapshot, MonoidClass, Route};
use gpucc_ir::algebra::{ComputeBackend, Monoid as IrMonoid, ParallelCpuBackend};
use gpucc_ir::dyck::{Bicyclic, ProductBicyclic};
use gpucc_ir::layout_euler::{AffineAlign as IrAffineAlign, EulerMonoid};
use gpucc_ir::lexer::DfaEndo;
use gpucc_vk::device::{DeviceKind, PhysicalDeviceProbe, VulkanInstance};
use gpucc_vk::engine::FusedFrontendOptions;
use gpucc_vk::wave_batch::{
    AdaptiveWaveEngine, DEFAULT_GPU_MIN_GRAIN, DEFAULT_MAX_POOLED_BUFFERS,
    FusedMultiTuFrontendWave, WaveBackend, WaveDevicePreference, WaveEngineConfig,
    rank_wave_devices,
};
use gpucc_vk::{
    AffineAlign as VkAffineAlign, BicyclicDyck, GpuMonoid, LexEndo16, PolyHashEndo64,
    UnifiedBuffer, VulkanComputeEngine,
};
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

/// Minimum scan length, in gpucc-ir elements, at which each monoid's scans go to the GPU.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GrainTable {
    pub dfa_endo: usize,
    pub affine_align: usize,
    pub bicyclic: usize,
    pub product_bicyclic: usize,
    pub euler: usize,
}

impl GrainTable {
    /// Crossover lengths measured on the NVIDIA GB10 (20 CPU cores, Vulkan 1.4.351) with
    /// `cargo run --release -p gpucc-hal --example crossover`.
    ///
    /// A monoid gets a finite grain only where the end-to-end Vulkan path (encode + one scan +
    /// decode) beat **both** `SequentialBackend` and `ParallelCpuBackend::default()`:
    ///
    /// - `DfaEndo`: ahead of both at 131 072 and 262 144 elements (by 10 to 30 %). From 524 288
    ///   up it stays 2 to 4 times ahead of `SequentialBackend` but only ties
    ///   `ParallelCpuBackend` (within about 10 % either way, run to run).
    /// - `AffineAlign`, `Bicyclic`, `ProductBicyclic`, `EulerMonoid`: no length up to `2^24`
    ///   where Vulkan beat both. Their `combine` is a few adds, so a single CPU pass costs
    ///   about as much as the encode or decode pass alone. (Vulkan does beat
    ///   `ParallelCpuBackend::default()` in a window of roughly 8 192..1 048 576 elements, but
    ///   `SequentialBackend` beats both there.)
    ///
    /// See the crate README for the tables.
    pub const MEASURED_GB10: Self = Self {
        dfa_endo: 131_072,
        affine_align: usize::MAX,
        bicyclic: usize::MAX,
        product_bicyclic: usize::MAX,
        euler: usize::MAX,
    };

    /// Software ICDs (Mesa lavapipe): the Vulkan path was slower than the faster CPU backend
    /// at every measured length for every monoid (2.3 to 225 times), so nothing is routed to
    /// it by default.
    pub const MEASURED_SOFTWARE_ICD: Self = Self::NEVER;

    /// Route every non-empty scan of a mapped monoid to the GPU (`grain = 0`).
    pub const ALL_ZERO: Self = Self::uniform(0);

    /// Never use the GPU.
    pub const NEVER: Self = Self::uniform(usize::MAX);

    /// The same grain for every monoid.
    pub const fn uniform(grain: usize) -> Self {
        Self {
            dfa_endo: grain,
            affine_align: grain,
            bicyclic: grain,
            product_bicyclic: grain,
            euler: grain,
        }
    }

    /// The measured table for a device of this kind: [`Self::MEASURED_SOFTWARE_ICD`] for
    /// `DeviceKind::Cpu`, [`Self::MEASURED_GB10`] for everything else.
    pub const fn measured_for(kind: DeviceKind) -> Self {
        match kind {
            DeviceKind::Cpu => Self::MEASURED_SOFTWARE_ICD,
            _ => Self::MEASURED_GB10,
        }
    }

    /// Grain for `class`, or `None` if the class has no GPU kernel.
    pub const fn for_class(&self, class: MonoidClass) -> Option<usize> {
        match class {
            MonoidClass::DfaEndo => Some(self.dfa_endo),
            MonoidClass::AffineAlign => Some(self.affine_align),
            MonoidClass::Bicyclic => Some(self.bicyclic),
            MonoidClass::ProductBicyclic => Some(self.product_bicyclic),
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
    /// Which Vulkan device to look for; `ForceCpu` never loads the Vulkan loader.
    pub device: WaveDevicePreference,
    /// Only accept devices with a `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`
    /// heap (GB10, other unified-memory GPUs, lavapipe), so `UnifiedBuffer` scans are zero-copy.
    pub require_coherent_unified_memory: bool,
    /// Per-monoid GPU crossover lengths.
    pub grain: GrainPolicy,
    /// The CPU backend used for everything that does not run on the GPU.
    pub cpu: ParallelCpuBackend,
    /// Elements per CPU thread while encoding into and decoding out of the slab.
    pub codec_par_grain: usize,
    /// Idle `UnifiedBuffer`s kept per kernel; the smallest is dropped beyond this.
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
    /// Default configuration restricted to `device`.
    pub fn for_device(device: WaveDevicePreference) -> Self {
        Self {
            device,
            ..Self::default()
        }
    }

    /// Same configuration with one grain for every monoid.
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
    affine: Pool<VkAffineAlign>,
    dyck: Pool<BicyclicDyck>,
    poly: Pool<PolyHashEndo64>,
}

/// Ties each wire monoid to its free list.
trait PooledWire: GpuMonoid {
    fn pool(pools: &Pools) -> &Pool<Self>;
}

impl PooledWire for LexEndo16 {
    fn pool(pools: &Pools) -> &Pool<Self> {
        &pools.lex
    }
}
impl PooledWire for VkAffineAlign {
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

/// A pooled buffer on loan for one scan; goes back to its free list on drop.
///
/// A `UnifiedBuffer` keeps its `VkDevice` alive on its own, so the pool has no ordering
/// constraint against the engine.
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
// Parallel slab fill
// ============================================================================

/// Write `out[i] = fill(i, &mut acc)` for every `i`, on up to `threads` threads over contiguous
/// chunks. Returns each chunk's accumulator in order, or `None` as soon as any `fill` refuses.
fn par_fill<T, A, F>(out: &mut [T], threads: usize, fill: &F) -> Option<Vec<A>>
where
    T: Send,
    A: Default + Send,
    F: Fn(usize, &mut A) -> Option<T> + Sync,
{
    let fill_chunk = |start: usize, chunk: &mut [T]| -> Option<A> {
        let mut acc = A::default();
        for (offset, slot) in chunk.iter_mut().enumerate() {
            *slot = fill(start + offset, &mut acc)?;
        }
        Some(acc)
    };
    let threads = threads.min(out.len()).max(1);
    if threads == 1 {
        return fill_chunk(0, out).map(|acc| vec![acc]);
    }
    let chunk_len = out.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let handles: Vec<_> = out
            .chunks_mut(chunk_len)
            .enumerate()
            .map(|(chunk_idx, chunk)| {
                let fill_chunk = &fill_chunk;
                scope.spawn(move || fill_chunk(chunk_idx * chunk_len, chunk))
            })
            .collect();
        let results: Vec<Option<A>> = handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
            })
            .collect();
        results.into_iter().collect()
    })
}

type LaneTallies = [SumTally; ProductLayout::LANES];

/// Encode every `ProductBicyclic` item into its three lane slots in one pass over `items`, on up
/// to `threads` threads. The two drain slots between the lanes are left for the caller.
fn fill_product_lanes<M: Sync + 'static>(
    items: &[M],
    slab: &mut [BicyclicDyck],
    layout: &ProductLayout,
    threads: usize,
) -> Option<LaneTallies> {
    let n = layout.len();
    // slab = lane 0 | drain | lane 1 | drain | lane 2, exactly as `ProductLayout` lays it out.
    let (lane0, rest) = slab.split_at_mut(layout.boundary_index(0));
    let (lane1, rest) = rest[1..].split_at_mut(n);
    let lane2 = &mut rest[1..];
    assert!(lane0.len() == n && lane1.len() == n && lane2.len() == n && items.len() == n);

    type Lane<'a> = &'a mut [BicyclicDyck];
    let fill_chunk = |src: &[M], l0: Lane<'_>, l1: Lane<'_>, l2: Lane<'_>| -> Option<LaneTallies> {
        let mut tallies = LaneTallies::default();
        for (((item, s0), s1), s2) in src.iter().zip(l0).zip(l1).zip(l2) {
            let lanes = &view_as::<M, ProductBicyclic>(item).0;
            *s0 = lanes[0].encode(&mut tallies[0])?;
            *s1 = lanes[1].encode(&mut tallies[1])?;
            *s2 = lanes[2].encode(&mut tallies[2])?;
        }
        Some(tallies)
    };

    let threads = threads.min(n).max(1);
    let per_chunk: Vec<Option<LaneTallies>> = if threads == 1 {
        vec![fill_chunk(items, lane0, lane1, lane2)]
    } else {
        let chunk_len = n.div_ceil(threads);
        std::thread::scope(|scope| {
            let handles: Vec<_> = items
                .chunks(chunk_len)
                .zip(lane0.chunks_mut(chunk_len))
                .zip(lane1.chunks_mut(chunk_len))
                .zip(lane2.chunks_mut(chunk_len))
                .map(|(((src, l0), l1), l2)| {
                    let fill_chunk = &fill_chunk;
                    scope.spawn(move || fill_chunk(src, l0, l1, l2))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
                })
                .collect()
        })
    };
    let mut merged = LaneTallies::default();
    for tallies in per_chunk {
        for (total, tally) in merged.iter_mut().zip(tallies?) {
            *total = Bicyclic::merge_tally(*total, tally);
        }
    }
    Some(merged)
}

// ============================================================================
// Typed dispatch (`std::any::TypeId`)
// ============================================================================

impl KernelDispatch {
    fn grain(self, table: &GrainTable) -> usize {
        match self {
            Self::DfaEndo => table.dfa_endo,
            Self::AffineAlign => table.affine_align,
            Self::Bicyclic => table.bicyclic,
            Self::ProductBicyclic => table.product_bicyclic,
            Self::Euler => table.euler,
        }
    }
}

/// View `&M` as `&K` after `KernelDispatch::of::<M>()` established `M == K`.
#[inline(always)]
fn view_as<M: 'static, K: 'static>(item: &M) -> &K {
    (item as &dyn Any)
        .downcast_ref::<K>()
        .expect("typed dispatch established M == K")
}

/// Move a value of type `A` out as type `B` after typed dispatch established `A == B`.
fn cast_owned<A: 'static, B: 'static>(value: A) -> B {
    let boxed: Box<dyn Any> = Box::new(value);
    *boxed
        .downcast::<B>()
        .unwrap_or_else(|_| unreachable!("typed dispatch established A == B"))
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Shape {
    /// `out[i] = items[0] ⊗ ... ⊗ items[i]`.
    Inclusive,
    /// `out[i] = items[0] ⊗ ... ⊗ items[i - 1]`, plus the total.
    ExclusiveWithTotal,
}

struct Scanned<K> {
    out: Vec<K>,
    /// `Some` for [`Shape::ExclusiveWithTotal`].
    total: Option<K>,
}

/// Build the requested result from `prefix_at(i)`, the inclusive prefix through element `i`.
fn collect_shape<K, F>(n: usize, shape: Shape, threads: usize, prefix_at: &F) -> Option<Scanned<K>>
where
    K: IrMonoid,
    F: Fn(usize) -> Option<K> + Sync,
{
    if threads <= 1 {
        // One pass, no pre-initialisation of the output.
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

/// Best-ranked Vulkan 1.4 BDA device matching `config`, or why there is none.
fn discover_engine(config: &HalConfig) -> Result<VulkanComputeEngine, String> {
    let instance = VulkanInstance::new()?;
    let probes = instance.probe_devices()?;
    let mut rejected = Vec::new();
    // `rank_wave_devices` already drops devices without Vulkan 1.4 BDA compute support.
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
    /// `config.grain` resolved against the selected device.
    grain: GrainTable,
    wave: Option<Arc<AdaptiveWaveEngine>>,
    /// Dedicated CPU-only wave engine used when `wave` is absent or when `grain` disables GPU waves.
    cpu_wave: AdaptiveWaveEngine,
    cpu_reason: Option<String>,
    pools: Pools,
    stats: BackendStats,
}

/// gpucc-ir `ComputeBackend` over one shared Vulkan 1.4 engine with a CPU fallback.
///
/// Cloning is an `Arc` clone: every clone shares the same Vulkan instance, device, pipelines,
/// `UnifiedBuffer` pools and counters.
#[derive(Clone)]
pub struct HybridBackend {
    inner: Arc<Inner>,
}

/// The same type under the name the Vulkan-first call sites use.
pub type VulkanBackend = HybridBackend;

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync + Clone>() {}
    assert_send_sync::<HybridBackend>();
};

impl HybridBackend {
    /// Discover a device per `config.device` and build the backend. Never fails: without a usable
    /// device every operation runs on `config.cpu` and [`Self::cpu_reason`] says why.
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

    /// A backend that never loads Vulkan and runs everything on `cpu`.
    pub fn cpu_only(cpu: ParallelCpuBackend) -> Self {
        let config = HalConfig {
            device: WaveDevicePreference::ForceCpu,
            cpu,
            ..HalConfig::default()
        };
        Self::cpu_only_because(config, "HybridBackend::cpu_only".to_string())
    }

    /// Share a wave engine the caller already built (its Vulkan device may be absent);
    /// `config.device` is ignored.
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

    /// The per-monoid GPU crossover lengths in effect (`config().grain` resolved for the device).
    pub fn grain(&self) -> &GrainTable {
        &self.inner.grain
    }

    /// The CPU backend every non-GPU operation runs on.
    pub fn cpu(&self) -> &ParallelCpuBackend {
        &self.inner.config.cpu
    }

    /// True iff scans can reach a Vulkan device.
    pub fn is_vulkan(&self) -> bool {
        self.vulkan_engine().is_some()
    }

    /// The selected Vulkan device, if any.
    pub fn vulkan_device(&self) -> Option<&PhysicalDeviceProbe> {
        self.vulkan_engine().map(|engine| &engine.probe)
    }

    /// The shared wave engine (same Vulkan instance and device as this backend's scans), for
    /// gpucc-vk's multi-TU wave operations.
    pub fn wave_engine(&self) -> Option<&Arc<AdaptiveWaveEngine>> {
        self.inner.wave.as_ref()
    }

    /// Why the backend has no Vulkan device (`None` when it has one).
    pub fn cpu_reason(&self) -> Option<&str> {
        self.inner.cpu_reason.as_deref()
    }

    fn vulkan_engine(&self) -> Option<&VulkanComputeEngine> {
        self.inner.wave.as_ref()?.vulkan_engine()
    }

    /// One-line description of where scans run.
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
    // Typed path
    // ------------------------------------------------------------------

    /// Where a scan of `len` elements of `M` would run, before the exact-domain checks.
    pub fn planned_route<M: IrMonoid>(&self, len: usize) -> Route {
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

    /// Inclusive prefix scan with `TypeId` GPU dispatch: `out[i] = items[0] ⊗ ... ⊗ items[i]`.
    ///
    /// Equals `SequentialBackend::inclusive_scan` wherever that does not overflow.
    pub fn inclusive_scan_static<M: IrMonoid>(&self, items: &[M]) -> Vec<M> {
        match self.scan_static(items, Shape::Inclusive) {
            Some(scanned) => scanned.out,
            None => self.cpu().inclusive_scan(items),
        }
    }

    /// Exclusive prefix scan plus total with `TypeId` GPU dispatch.
    ///
    /// Equals `SequentialBackend::exclusive_scan_with_total` wherever that does not overflow.
    pub fn exclusive_scan_with_total_static<M: IrMonoid>(
        &self,
        items: &[M],
    ) -> (Vec<M>, M) {
        match self.scan_static(items, Shape::ExclusiveWithTotal) {
            Some(Scanned {
                out,
                total: Some(total),
            }) => (out, total),
            _ => self.cpu().exclusive_scan_with_total(items),
        }
    }

    /// Exclusive prefix scan with `TypeId` GPU dispatch.
    pub fn exclusive_scan_static<M: IrMonoid>(&self, items: &[M]) -> Vec<M> {
        self.exclusive_scan_with_total_static(items).0
    }

    /// Run on the GPU if possible and record the route either way. `None` means "use the CPU".
    fn scan_static<M: IrMonoid>(&self, items: &[M], shape: Shape) -> Option<Scanned<M>> {
        let class = MonoidClass::of::<M>();
        let outcome = self.plan::<M>(items.len()).and_then(|(known, engine)| match known {
            KernelDispatch::DfaEndo => self
                .scan_elementwise::<M, DfaEndo>(engine, items, shape)
                .map(cast_owned),
            KernelDispatch::AffineAlign => self
                .scan_elementwise::<M, IrAffineAlign>(engine, items, shape)
                .map(cast_owned),
            KernelDispatch::Bicyclic => self
                .scan_elementwise::<M, Bicyclic>(engine, items, shape)
                .map(cast_owned),
            KernelDispatch::Euler => self
                .scan_elementwise::<M, EulerMonoid>(engine, items, shape)
                .map(cast_owned),
            KernelDispatch::ProductBicyclic => {
                self.scan_product(engine, items, shape).map(cast_owned)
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

    /// Effective minimum flat byte count for routing a fused multi-TU frontend wave to Vulkan.
    pub fn fused_wave_gpu_min_grain(&self) -> usize {
        match self.inner.config.grain {
            GrainPolicy::Fixed(table) => table.dfa_endo,
            GrainPolicy::MeasuredForDevice => match self.vulkan_device().map(|p| p.device_kind) {
                Some(DeviceKind::Cpu) | None => usize::MAX,
                Some(_) => DEFAULT_GPU_MIN_GRAIN,
            },
        }
    }

    /// Execute the **fused single-submit zero-copy multi-TU frontend pipeline** across `tus`
    /// ([`FusedFrontendOptions::FULL`]):
    ///
    /// - Uploads raw source bytes **once** at `1 byte/char` into a pooled `UnifiedBuffer<u8>`,
    /// - Runs Pass 1 (`LexEndo16` C++20 lexical states with `tu_boundary_reset()`), fuses Pass 1 ->
    ///   Pass 2 directly on the GPU (`state == lex_state::CODE` filtered `BicyclicDyck` summaries
    ///   for `{}`, `()`, `[]`), and scans `PolyHashEndo64` span-hash prefixes — all inside **1
    ///   single `vkQueueSubmit`**!
    /// - Automatically falls back to the deterministic multi-threaded CPU pipeline when `ForceCpu`
    ///   is active, Vulkan is unavailable, or the wave is below the active grain threshold.
    pub fn fused_frontend_multi_tu_wave(
        &self,
        tus: &[&[u8]],
    ) -> Result<FusedMultiTuFrontendWave, String> {
        self.fused_frontend_multi_tu_wave_with_options(tus, FusedFrontendOptions::FULL)
    }

    /// Execute the fused single-submit zero-copy multi-TU frontend pipeline across `tus` with
    /// explicit [`FusedFrontendOptions`] (`FULL` or `LEX_DYCK` fast mode).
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

    /// Fast mode (`7.7–12.8 GB/s`) of [`Self::fused_frontend_multi_tu_wave`]: computes C++20
    /// lexical states and code-only `{}`, `()`, `[]` Dyck summaries ([`FusedFrontendOptions::LEX_DYCK`])
    /// without materialising the `16 B`/byte `PolyHashEndo64` prefix table.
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

    /// Borrow a pooled `UnifiedBuffer` of at least `needed` elements, allocating if none fits.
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

    /// One element of `K` per wire element: encode, one in-place inclusive scan, decode.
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
    fn scan_product<M: Sync + 'static>(
        &self,
        engine: &VulkanComputeEngine,
        items: &[M],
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
        let lane_tallies =
            fill_product_lanes(items, slab, &layout, threads).ok_or(Route::CpuOutsideDomain)?;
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

/// `ComputeBackend` dispatches directly on `TypeId::of::<M>()` now that `Monoid: 'static`.
impl ComputeBackend for HybridBackend {
    fn exclusive_scan_with_total<M: IrMonoid>(&self, items: &[M]) -> (Vec<M>, M) {
        self.exclusive_scan_with_total_static(items)
    }

    fn inclusive_scan<M: IrMonoid>(&self, items: &[M]) -> Vec<M> {
        self.inclusive_scan_static(items)
    }

    fn reduce<M: IrMonoid>(&self, items: &[M]) -> M {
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

/// The two environment switches that keep [`select_backend`] off Vulkan.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SelectionEnv {
    /// `GPUCC_PURE_SANDBOX` is set (to anything, as everywhere else in gpucc).
    pub pure_sandbox: bool,
    /// `GPUCC_FORCE_CPU` is set to something other than empty, `0`, `false`, `no` or `off`.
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

    /// The variable that forbids Vulkan, if any.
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

/// The process-wide backend: Vulkan when a Vulkan 1.4 BDA device with coherent cached unified
/// memory is present and neither `GPUCC_PURE_SANDBOX` nor `GPUCC_FORCE_CPU` is set, else CPU.
///
/// Selection happens once; every call returns a clone sharing the same engine and instance.
pub fn select_backend() -> HybridBackend {
    static SHARED: OnceLock<HybridBackend> = OnceLock::new();
    SHARED
        .get_or_init(|| select_backend_with(HalConfig::default(), SelectionEnv::from_process_env()))
        .clone()
}

/// [`select_backend`] with an explicit configuration and environment; builds a fresh backend.
///
/// When `env` forbids Vulkan the Vulkan loader is never opened.
pub fn select_backend_with(config: HalConfig, env: SelectionEnv) -> HybridBackend {
    match env.forbids_vulkan() {
        Some(var) => HybridBackend::cpu_only_because(config, format!("{var} is set")),
        None => HybridBackend::new(config),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpucc_ir::algebra::SequentialBackend;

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
        let prefix = |i: usize| Some(Bicyclic { closes: 0, opens: i as u32 + 1 });
        let inclusive = collect_shape(4, Shape::Inclusive, 2, &prefix).unwrap();
        assert_eq!(inclusive.out.iter().map(|b| b.opens).collect::<Vec<_>>(), [1, 2, 3, 4]);
        assert!(inclusive.total.is_none());
        let exclusive = collect_shape(4, Shape::ExclusiveWithTotal, 2, &prefix).unwrap();
        assert_eq!(exclusive.out.iter().map(|b| b.opens).collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert_eq!(exclusive.total.unwrap().opens, 4);
        let single = collect_shape(1, Shape::ExclusiveWithTotal, 1, &prefix).unwrap();
        assert_eq!((single.out[0].opens, single.total.unwrap().opens), (0, 1));
    }

    #[test]
    fn typed_dispatch_knows_exactly_the_codec_types() {
        assert_eq!(KernelDispatch::of::<DfaEndo>(), Some(KernelDispatch::DfaEndo));
        assert_eq!(KernelDispatch::of::<IrAffineAlign>(), Some(KernelDispatch::AffineAlign));
        assert_eq!(KernelDispatch::of::<Bicyclic>(), Some(KernelDispatch::Bicyclic));
        assert_eq!(
            KernelDispatch::of::<ProductBicyclic>(),
            Some(KernelDispatch::ProductBicyclic)
        );
        assert_eq!(KernelDispatch::of::<EulerMonoid>(), Some(KernelDispatch::Euler));
        assert_eq!(KernelDispatch::of::<gpucc_ir::dyck::DyckMonoid>(), None);
        assert_eq!(KernelDispatch::of::<gpucc_ir::algebra::Opposite<Bicyclic>>(), None);
        // The wire types themselves are gpucc-vk monoids, not gpucc-ir ones.
        assert_eq!(KernelDispatch::of::<LexEndo16>(), None);
    }

    #[test]
    fn cpu_only_backend_runs_typed_and_trait_paths_on_the_cpu() {
        let backend = HybridBackend::cpu_only(ParallelCpuBackend::with_threads(2));
        assert!(!backend.is_vulkan());
        assert!(backend.wave_engine().is_none());
        assert_eq!(backend.cpu_reason(), Some("HybridBackend::cpu_only"));
        let items: Vec<Bicyclic> = (0..5000u32)
            .map(|i| Bicyclic { closes: i % 2, opens: (i + 1) % 2 })
            .collect();
        let expect = SequentialBackend.exclusive_scan_with_total(&items);
        assert_eq!(backend.exclusive_scan_with_total_static(&items), expect);
        assert_eq!(backend.exclusive_scan_with_total(&items), expect);
        assert_eq!(backend.planned_route::<Bicyclic>(usize::MAX), Route::CpuNoDevice);
        assert_eq!(backend.planned_route::<Bicyclic>(1), Route::CpuNoDevice);
        assert_eq!(
            backend.planned_route::<gpucc_ir::dyck::DyckMonoid>(usize::MAX),
            Route::CpuNoKernel
        );
        let stats = backend.stats();
        assert_eq!(stats.gpu_scans(), 0);
        assert_eq!(stats.class(MonoidClass::Bicyclic).total_calls(), 2);
    }

    #[test]
    fn selection_env_switches_keep_the_backend_off_vulkan() {
        for env in [
            SelectionEnv { pure_sandbox: true, force_cpu: false },
            SelectionEnv { pure_sandbox: false, force_cpu: true },
            SelectionEnv { pure_sandbox: true, force_cpu: true },
        ] {
            let backend = select_backend_with(HalConfig::default(), env);
            assert!(!backend.is_vulkan());
            let reason = backend.cpu_reason().unwrap();
            assert!(reason.contains("GPUCC_"), "{reason}");
        }
        assert_eq!(SelectionEnv::default().forbids_vulkan(), None);
    }
}

#![forbid(unsafe_code)]
//! Wave-3 Track C: multi-TU wave batch processor & adaptive CPU / Vulkan 1.4 compute adapter.
//!
//! A *wave* is a batch of `K` translation units (or structs, or ELF segments) that a resident
//! coalescer wants processed together. [`AdaptiveWaveEngine`] flattens the whole wave into one
//! contiguous slab, runs **exactly one** unsegmented in-place inclusive prefix scan over it (one
//! `VulkanComputeEngine::scan_inclusive_in_place_zero_copy` submission, or one multi-threaded CPU
//! scan), and slices the per-unit answers back out of the scanned slab. The flatten and extraction
//! code is shared between both backends and the scan itself is bit-exact between them, so every
//! result is bit-identical whether it came from the GPU, a software ICD or the CPU fallback.
//!
//! # How one unsegmented scan becomes an exact segmented scan
//!
//! Each monoid gets a boundary element that makes everything after it independent of everything
//! before it:
//!
//! | Monoid | Boundary element | Why it isolates |
//! |---|---|---|
//! | [`LexEndo16`] | [`LexEndo16::tu_boundary_reset`] `= LexEndo16(0)` | The constant endomorphism onto `CODE (0)`: `prev ⊗ reset = reset` for every `prev`, so the next TU always starts in `CODE`, even if the previous one ended inside a comment or string. |
//! | [`AffineAlign`] | [`AffineAlign::group_boundary_rebase`] `= (0, 2^31, 0)` | Rounds the running offset up to a multiple of `2^31`, which every representable alignment divides. `align_up(T + y, a) = T + align_up(y, a)` (mod `2^64`) whenever `a` divides `T`, so the group lays out exactly as it would from offset 0, shifted by `T`. |
//! | [`BicyclicDyck`] | [`BicyclicDyck::tu_boundary_drain`] `= (len(tu), 0)` | Closes at least as many delimiters as the TU could have opened, leaving `opens = 0`. After that, `closes` grows by exactly the next TU's own unmatched closes, so a prefix difference recovers them. |
//! | [`PolyHashEndo64`] | none needed | The odd-base rolling hash is invertible, so `PolyHashEndo64::slice_range` already recovers any span from two prefixes in `O(1)`. |
//!
//! # Reuse across waves
//!
//! The engine owns one `VulkanComputeEngine` for its whole life and keeps scanned-over
//! `UnifiedBuffer`s (and host vectors for the CPU path) in a per-monoid pool, so back-to-back
//! waves neither re-create the Vulkan instance/device/pipelines nor re-allocate device memory
//! once the pool has grown to the wave size.
//!
//! # Known cost
//!
//! [`AdaptiveWaveEngine::lex_multi_tu_wave`] reuses `lex_cpp20_source_states_with` for the C++20
//! splice / raw-string / ud-suffix handling instead of duplicating it, which means that CPU
//! prepass runs twice per TU (once to produce the endomorphisms, once to map scanned states back
//! to physical bytes). Removing the second run needs a split prepare/finish API in `monoid.rs`.

use crate::device::{DeviceKind, PhysicalDeviceProbe, VulkanInstance};
use crate::engine::{BdaPod, FusedFrontendOptions, GpuMonoid, UnifiedBuffer, VulkanComputeEngine};
use crate::monoid::{
    AffineAlign, BicyclicDyck, LexEndo16, Monoid, PolyHashEndo64, cpu_lex_cpp20_source_states,
    extract_cpp20_raw_string_spans, lex_cpp20_source_states_with, lex_state,
};
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Default `gpu_min_grain`: waves with fewer flat elements than this run on the CPU.
pub const DEFAULT_GPU_MIN_GRAIN: usize = 16_384;
/// Default `cpu_par_min_grain`: minimum flat elements per CPU worker thread.
pub const DEFAULT_CPU_PAR_MIN_GRAIN: usize = 65_536;
/// Default number of idle buffers kept per monoid and backing kind.
pub const DEFAULT_MAX_POOLED_BUFFERS: usize = 4;

const MAX_AUTO_CPU_THREADS: usize = 64;
/// Source bytes one thread uploads in the time it takes to spawn and join a scoped thread
/// (~20 us on Grace at ~6 GB/s); see `AdaptiveWaveEngine::fused_upload_threads`.
const FUSED_UPLOAD_SPAWN_BREAK_EVEN_BYTES: usize = 128 * 1024;
const MIN_UNIFIED_POOL_ELEMS: usize = 16_384;
const MIN_HOST_POOL_ELEMS: usize = 1_024;
/// The lexical prepass costs far more per byte than a plain flatten, so it parallelises sooner.
const LEX_PREPASS_GRAIN_DIVISOR: usize = 16;

// ============================================================================
// Boundary elements
// ============================================================================

impl LexEndo16 {
    /// State-resetting TU boundary sentinel: the constant endomorphism `f(s) = CODE (0)` for all
    /// 16 states, which is the all-zero nibble table `LexEndo16(0)`.
    ///
    /// `prev.combine(reset) == reset` for every `prev`, so an unsegmented scan over
    /// `tu_0 ++ [reset] ++ tu_1 ++ ...` restarts each TU in `CODE` regardless of how the previous
    /// TU ended.
    #[inline(always)]
    pub const fn tu_boundary_reset() -> Self {
        Self(0)
    }

    /// True iff `self` followed by the TU boundary sentinel maps every state to `CODE`.
    /// This holds for every bit pattern of `self`; it exists so callers can check the law.
    #[inline]
    pub fn is_reset_by_tu_boundary(self) -> bool {
        let after = self.combine(Self::tu_boundary_reset());
        after == Self::tu_boundary_reset() && (0u8..16).all(|s| after.eval(s) == lex_state::CODE)
    }
}

const _: () = {
    let reset = LexEndo16::tu_boundary_reset();
    assert!(reset.0 == LexEndo16::constant(lex_state::CODE).0);
    let mut s = 0u8;
    while s < 16 {
        assert!(reset.eval(s) == lex_state::CODE);
        s += 1;
    }
};

impl AffineAlign {
    /// Alignment of [`AffineAlign::group_boundary_rebase`]: the largest power of two an
    /// `AffineAlign` can carry, so every element's alignment divides it.
    pub const GROUP_BOUNDARY_ALIGN: u32 = 1 << 31;

    /// Group boundary element `(pre_pad 0, align 2^31, size 0)`: rounds the running offset up to a
    /// multiple of `2^31`. The group that follows then lays out exactly as it would from offset 0,
    /// shifted by that multiple (mod `2^64`).
    #[inline(always)]
    pub const fn group_boundary_rebase() -> Self {
        Self::new(0, Self::GROUP_BOUNDARY_ALIGN, 0)
    }
}

impl BicyclicDyck {
    /// TU boundary element `(closes = preceding_tu_len, opens = 0)`. A TU of `preceding_tu_len`
    /// bytes leaves at most that many unmatched opens, so composing this after it always leaves
    /// `opens == 0` for the next TU.
    #[inline(always)]
    pub const fn tu_boundary_drain(preceding_tu_len: u32) -> Self {
        Self::new(preceding_tu_len, 0)
    }
}

// ============================================================================
// Configuration, backend & statistics
// ============================================================================

/// Which compute device [`AdaptiveWaveEngine::new`] should look for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum WaveDevicePreference {
    /// Best Vulkan 1.4 BDA device by [`rank_wave_devices`], else the CPU.
    #[default]
    Auto,
    /// Never touch Vulkan; always use the multi-threaded CPU scans.
    ForceCpu,
    /// Best-ranked Vulkan 1.4 BDA device of this kind (`DeviceKind::Cpu` selects `lavapipe`).
    Kind(DeviceKind),
    /// Best-ranked Vulkan 1.4 BDA device whose name contains this text (ASCII case-insensitive).
    NameContains(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveEngineConfig {
    pub device: WaveDevicePreference,
    /// Waves with fewer flat elements than this run on the CPU even when Vulkan is available.
    pub gpu_min_grain: usize,
    /// CPU worker threads; `0` means `std::thread::available_parallelism()` (capped at 64).
    pub cpu_threads: usize,
    /// Minimum flat elements per CPU worker thread; smaller waves stay on the calling thread.
    pub cpu_par_min_grain: usize,
    /// Idle buffers kept per monoid and backing kind; the smallest is dropped beyond this.
    pub max_pooled_buffers: usize,
}

impl Default for WaveEngineConfig {
    fn default() -> Self {
        Self {
            device: WaveDevicePreference::Auto,
            gpu_min_grain: DEFAULT_GPU_MIN_GRAIN,
            cpu_threads: 0,
            cpu_par_min_grain: DEFAULT_CPU_PAR_MIN_GRAIN,
            max_pooled_buffers: DEFAULT_MAX_POOLED_BUFFERS,
        }
    }
}

/// Where a wave's prefix scan actually ran.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WaveBackend {
    /// One zero-copy in-place Vulkan 1.4 scan submission over a pooled `UnifiedBuffer`.
    Vulkan,
    /// Deterministic multi-threaded CPU scan over a pooled host vector.
    Cpu,
}

/// What one wave cost.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WaveReport {
    pub backend: WaveBackend,
    /// Flat elements scanned, boundary elements included.
    pub flat_elements: usize,
    /// Vulkan scan submissions used for the whole wave: `1` on [`WaveBackend::Vulkan`], else `0`.
    pub scan_dispatches: u32,
    /// Submit-to-fence time on Vulkan, wall time of the scan on the CPU.
    pub scan_time: Duration,
}

/// Cumulative counters since the engine was created.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WaveEngineStats {
    pub waves: u64,
    /// Waves scanned on Vulkan. Each used exactly one scan submission.
    pub vulkan_waves: u64,
    pub cpu_waves: u64,
    /// Waves that were routed to Vulkan, hit a Vulkan error and were redone on the CPU.
    pub vulkan_fallbacks: u64,
    pub last_vulkan_error: Option<String>,
    pub elements_scanned: u64,
    /// `UnifiedBuffer`s allocated because no pooled one was large enough.
    pub unified_buffer_allocations: u64,
    /// Waves served from an already pooled `UnifiedBuffer`.
    pub unified_buffer_reuses: u64,
    pub vulkan_scan_time: Duration,
    pub cpu_scan_time: Duration,
}

// ============================================================================
// Pooled slabs
// ============================================================================

fn lock_ignoring_poison<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn pooled_len(needed: usize, floor: usize) -> usize {
    let wanted = needed.max(floor);
    wanted.checked_next_power_of_two().unwrap_or(wanted)
}

enum Backing<T: BdaPod> {
    Unified(UnifiedBuffer<T>),
    Host(Vec<T>),
}

/// Free lists of full-length buffers. A buffer serves any wave no longer than itself.
struct SlabPool<T: BdaPod> {
    unified: Mutex<Vec<UnifiedBuffer<T>>>,
    host: Mutex<Vec<Vec<T>>>,
    max_pooled: usize,
}

impl<T: BdaPod> SlabPool<T> {
    fn new(max_pooled: usize) -> Arc<Self> {
        Arc::new(Self {
            unified: Mutex::new(Vec::new()),
            host: Mutex::new(Vec::new()),
            max_pooled,
        })
    }

    /// Remove and return the smallest buffer with at least `needed` elements.
    fn take_best_fit<B>(free: &mut Vec<B>, needed: usize, len_of: impl Fn(&B) -> usize) -> Option<B> {
        let best = free
            .iter()
            .enumerate()
            .filter(|(_, b)| len_of(b) >= needed)
            .min_by_key(|(_, b)| len_of(b))
            .map(|(i, _)| i)?;
        Some(free.swap_remove(best))
    }

    fn put_back<B>(free: &mut Vec<B>, buf: B, max_pooled: usize, len_of: impl Fn(&B) -> usize) {
        free.push(buf);
        while free.len() > max_pooled {
            let smallest = free
                .iter()
                .enumerate()
                .min_by_key(|(_, b)| len_of(b))
                .map(|(i, _)| i)
                .unwrap_or(0);
            free.swap_remove(smallest);
        }
    }

    /// Returns the buffer and whether it came from the pool.
    fn acquire_unified(
        &self,
        engine: &VulkanComputeEngine,
        needed: usize,
    ) -> Result<(UnifiedBuffer<T>, bool), String> {
        let pooled =
            Self::take_best_fit(&mut lock_ignoring_poison(&self.unified), needed, |b| b.len());
        match pooled {
            Some(buf) => Ok((buf, true)),
            None => {
                let len = pooled_len(needed, MIN_UNIFIED_POOL_ELEMS);
                Ok((engine.alloc_unified_buffer::<T>(len)?, false))
            }
        }
    }

    fn acquire_host(&self, needed: usize) -> Vec<T> {
        let pooled = Self::take_best_fit(&mut lock_ignoring_poison(&self.host), needed, Vec::len);
        pooled.unwrap_or_else(|| vec![T::SAFE_INIT; pooled_len(needed, MIN_HOST_POOL_ELEMS)])
    }

    fn release(&self, backing: Backing<T>) {
        match backing {
            Backing::Unified(buf) => Self::put_back(
                &mut lock_ignoring_poison(&self.unified),
                buf,
                self.max_pooled,
                |b| b.len(),
            ),
            Backing::Host(buf) => Self::put_back(
                &mut lock_ignoring_poison(&self.host),
                buf,
                self.max_pooled,
                Vec::len,
            ),
        }
    }
}

/// The first `len` elements of a pooled buffer. Returns the buffer to its pool on drop.
///
/// A pooled `UnifiedBuffer` keeps its `VkDevice` alive on its own, so a slab may outlive the
/// [`AdaptiveWaveEngine`] it came from.
struct WaveSlab<T: BdaPod> {
    backing: Option<Backing<T>>,
    len: usize,
    pool: Arc<SlabPool<T>>,
}

impl<T: BdaPod> WaveSlab<T> {
    fn as_slice(&self) -> &[T] {
        match self.backing.as_ref() {
            Some(Backing::Unified(buf)) => &buf.as_slice()[..self.len],
            Some(Backing::Host(buf)) => &buf[..self.len],
            None => &[],
        }
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        match self.backing.as_mut() {
            Some(Backing::Unified(buf)) => &mut buf.as_mut_slice()[..self.len],
            Some(Backing::Host(buf)) => &mut buf[..self.len],
            None => &mut [],
        }
    }

    fn unified_ref(&self) -> Result<&UnifiedBuffer<T>, String> {
        match self.backing.as_ref() {
            Some(Backing::Unified(buf)) => Ok(buf),
            _ => Err("wave slab lost its UnifiedBuffer".to_string()),
        }
    }

    fn unified_mut(&mut self) -> Result<&mut UnifiedBuffer<T>, String> {
        match self.backing.as_mut() {
            Some(Backing::Unified(buf)) => Ok(buf),
            _ => Err("wave slab lost its UnifiedBuffer".to_string()),
        }
    }

    fn is_unified(&self) -> bool {
        matches!(self.backing, Some(Backing::Unified(_)))
    }

    fn is_zero_copy_coherent_cached(&self) -> bool {
        match self.backing.as_ref() {
            Some(Backing::Unified(buf)) => buf.is_zero_copy_coherent_cached(),
            _ => false,
        }
    }
}

impl<T: BdaPod> Drop for WaveSlab<T> {
    fn drop(&mut self) {
        if let Some(backing) = self.backing.take() {
            self.pool.release(backing);
        }
    }
}

/// Ties each wave monoid to its pool inside the engine.
trait WaveMonoid: GpuMonoid {
    fn pool(engine: &AdaptiveWaveEngine) -> &Arc<SlabPool<Self>>;
}

impl WaveMonoid for LexEndo16 {
    fn pool(engine: &AdaptiveWaveEngine) -> &Arc<SlabPool<Self>> {
        &engine.lex_pool
    }
}
impl WaveMonoid for AffineAlign {
    fn pool(engine: &AdaptiveWaveEngine) -> &Arc<SlabPool<Self>> {
        &engine.layout_pool
    }
}
impl WaveMonoid for BicyclicDyck {
    fn pool(engine: &AdaptiveWaveEngine) -> &Arc<SlabPool<Self>> {
        &engine.dyck_pool
    }
}
impl WaveMonoid for PolyHashEndo64 {
    fn pool(engine: &AdaptiveWaveEngine) -> &Arc<SlabPool<Self>> {
        &engine.hash_pool
    }
}

// ============================================================================
// Deterministic multi-threaded CPU helpers
// ============================================================================

fn join_propagating_panic<T>(handle: std::thread::ScopedJoinHandle<'_, T>) -> T {
    handle
        .join()
        .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
}

/// Split `weights` into at most `parts` contiguous, non-empty index ranges of similar total weight.
fn partition_segments(weights: &[usize], parts: usize) -> Vec<Range<usize>> {
    if weights.is_empty() {
        return Vec::new();
    }
    let total: usize = weights.iter().sum();
    if parts <= 1 || weights.len() == 1 || total == 0 {
        return vec![0..weights.len()];
    }
    let target = total.div_ceil(parts);
    let mut ranges = Vec::with_capacity(parts);
    let mut start = 0usize;
    let mut acc = 0usize;
    for (i, &w) in weights.iter().enumerate() {
        acc += w;
        if acc >= target && ranges.len() + 1 < parts {
            ranges.push(start..(i + 1));
            start = i + 1;
            acc = 0;
        }
    }
    if start < weights.len() {
        ranges.push(start..weights.len());
    }
    ranges
}

fn fill_segment_range<T, R, F>(
    range: Range<usize>,
    mut region: &mut [T],
    seg_lens: &[usize],
    fill: &F,
) -> Vec<R>
where
    F: Fn(usize, &mut [T]) -> R,
{
    let mut out = Vec::with_capacity(range.len());
    for i in range {
        let (seg, tail) = std::mem::take(&mut region).split_at_mut(seg_lens[i]);
        region = tail;
        out.push(fill(i, seg));
    }
    out
}

/// Cut `flat` into consecutive segments of `seg_lens` elements and call `fill(i, segment_i)` for
/// each, on up to `threads` threads. Results come back in segment order.
fn par_fill_segments<T, R, F>(flat: &mut [T], seg_lens: &[usize], threads: usize, fill: &F) -> Vec<R>
where
    T: Send,
    R: Send,
    F: Fn(usize, &mut [T]) -> R + Sync,
{
    assert_eq!(
        seg_lens.iter().sum::<usize>(),
        flat.len(),
        "segment lengths must tile the flat slab"
    );
    let ranges = partition_segments(seg_lens, threads);
    if ranges.len() <= 1 {
        return fill_segment_range(0..seg_lens.len(), flat, seg_lens, fill);
    }
    // The calling thread fills the last range itself: one spawn fewer, and it is busy instead of
    // parked while the workers run.
    std::thread::scope(|scope| {
        let mut rest = flat;
        let mut handles = Vec::with_capacity(ranges.len() - 1);
        let mut own: Option<(Range<usize>, &mut [T])> = None;
        let last = ranges.len() - 1;
        for (r, range) in ranges.into_iter().enumerate() {
            let take: usize = seg_lens[range.clone()].iter().sum();
            let (region, tail) = std::mem::take(&mut rest).split_at_mut(take);
            rest = tail;
            if r == last {
                own = Some((range, region));
            } else {
                handles
                    .push(scope.spawn(move || fill_segment_range(range, region, seg_lens, fill)));
            }
        }
        let own_out = own.map(|(range, region)| fill_segment_range(range, region, seg_lens, fill));
        handles
            .into_iter()
            .flat_map(join_propagating_panic)
            .chain(own_out.into_iter().flatten())
            .collect()
    })
}

/// Call `map(i)` for every segment index on up to `threads` threads, balanced by `weights`.
/// Results come back in index order.
fn par_map_segments<R, F>(weights: &[usize], threads: usize, map: &F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    let ranges = partition_segments(weights, threads);
    if ranges.len() <= 1 {
        return (0..weights.len()).map(map).collect();
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = ranges
            .into_iter()
            .map(|range| scope.spawn(move || range.map(map).collect::<Vec<R>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(join_propagating_panic)
            .collect()
    })
}

fn seq_inclusive_scan_in_place<M: Monoid>(data: &mut [M]) {
    let mut acc = M::IDENTITY;
    for x in data {
        acc = acc.combine(*x);
        *x = acc;
    }
}

/// In-place inclusive prefix scan on up to `threads` threads:
/// `data[i] = data[0] ⊗ ... ⊗ data[i]`.
///
/// Two passes over fixed chunks: scan each chunk locally, fold the chunk totals left to right,
/// then left-multiply every later chunk by its carry-in. For an associative `combine` the result
/// equals the sequential `cpu_inclusive_scan` bit for bit, whatever `threads` is.
pub fn cpu_par_inclusive_scan_in_place<M: Monoid>(data: &mut [M], threads: usize) {
    let n = data.len();
    let chunks = threads.min(n / 2);
    if chunks <= 1 {
        seq_inclusive_scan_in_place(data);
        return;
    }
    let chunk_len = n.div_ceil(chunks);

    let totals: Vec<M> = std::thread::scope(|scope| {
        let handles: Vec<_> = data
            .chunks_mut(chunk_len)
            .map(|chunk| {
                scope.spawn(move || {
                    seq_inclusive_scan_in_place(chunk);
                    chunk.last().copied().unwrap_or(M::IDENTITY)
                })
            })
            .collect();
        handles.into_iter().map(join_propagating_panic).collect()
    });

    let mut carries = Vec::with_capacity(totals.len());
    let mut acc = M::IDENTITY;
    for total in totals {
        carries.push(acc);
        acc = acc.combine(total);
    }

    std::thread::scope(|scope| {
        for (chunk, carry) in data.chunks_mut(chunk_len).zip(carries).skip(1) {
            scope.spawn(move || {
                for x in chunk {
                    *x = carry.combine(*x);
                }
            });
        }
    });
}

// ============================================================================
// Device discovery
// ============================================================================

fn device_tier(probe: &PhysicalDeviceProbe) -> u8 {
    let kind = probe.device_kind;
    if kind.is_gpu() && probe.has_coherent_cached_unified_memory() {
        0
    } else if kind == DeviceKind::DiscreteGpu {
        1
    } else if kind.is_gpu() {
        2
    } else if kind == DeviceKind::Cpu {
        3
    } else {
        4
    }
}

/// Rank the usable devices in `probes`, best first, as indices into `probes`.
///
/// Devices that fail `supports_gpucc_bda_compute()` are left out. Order: GPUs with coherent cached
/// unified memory (e.g. NVIDIA GB10), then discrete GPUs, then other GPUs, then software ICDs
/// (Mesa `lavapipe`), then anything else; ties go to the larger coherent cached unified heap, then
/// the larger device-local heap, then enumeration order.
pub fn rank_wave_devices(probes: &[PhysicalDeviceProbe]) -> Vec<usize> {
    let mut ranked: Vec<usize> = (0..probes.len())
        .filter(|&i| probes[i].supports_gpucc_bda_compute())
        .collect();
    ranked.sort_by_key(|&i| {
        let p = &probes[i];
        (
            device_tier(p),
            std::cmp::Reverse(p.max_coherent_cached_unified_heap_bytes),
            std::cmp::Reverse(p.total_device_local_bytes),
            i,
        )
    });
    ranked
}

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

fn discover_vulkan_engine(preference: &WaveDevicePreference) -> Result<VulkanComputeEngine, String> {
    if *preference == WaveDevicePreference::ForceCpu {
        return Err("WaveDevicePreference::ForceCpu".to_string());
    }
    let instance = VulkanInstance::new()?;
    let probes = instance.probe_devices()?;
    let candidates: Vec<usize> = rank_wave_devices(&probes)
        .into_iter()
        .filter(|&i| matches_preference(&probes[i], preference))
        .collect();
    if candidates.is_empty() {
        let seen: Vec<String> = probes
            .iter()
            .map(|p| format!("{} (Vulkan {})", p.device_name, p.api_version_string()))
            .collect();
        return Err(format!(
            "no Vulkan 1.4 BDA compute device matches {preference:?}; enumerated: [{}]",
            seen.join(", ")
        ));
    }
    let mut failures = Vec::new();
    for i in candidates {
        match VulkanComputeEngine::new(&instance, &probes[i]) {
            Ok(engine) => return Ok(engine),
            Err(e) => failures.push(format!("{}: {e}", probes[i].device_name)),
        }
    }
    Err(format!(
        "every matching Vulkan 1.4 device failed to initialise: {}",
        failures.join("; ")
    ))
}

// ============================================================================
// Wave results
// ============================================================================

/// Per-TU C++20 lexical states from one flattened scan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiTuLexWave {
    tu_states: Vec<Vec<u8>>,
    pub report: WaveReport,
}

impl MultiTuLexWave {
    #[inline]
    pub fn tu_count(&self) -> usize {
        self.tu_states.len()
    }

    /// One `lex_state` per physical byte of TU `tu_idx`, identical to
    /// `cpu_lex_cpp20_source_states` run on that TU alone.
    #[inline]
    pub fn tu_states(&self, tu_idx: usize) -> Option<&[u8]> {
        self.tu_states.get(tu_idx).map(Vec::as_slice)
    }

    /// Lexical state after the last byte of TU `tu_idx` (`CODE` for an empty TU).
    #[inline]
    pub fn tu_end_state(&self, tu_idx: usize) -> Option<u8> {
        self.tu_states
            .get(tu_idx)
            .map(|states| states.last().copied().unwrap_or(lex_state::CODE))
    }

    /// All per-TU state vectors, in TU order.
    #[inline]
    pub fn all_tu_states(&self) -> &[Vec<u8>] {
        &self.tu_states
    }

    #[inline]
    pub fn into_tu_states(self) -> Vec<Vec<u8>> {
        self.tu_states
    }
}

/// Field offsets of one struct (or section offsets of one ELF segment).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GroupLayout {
    /// `offsets[i]` is where element `i`'s `post_size` bytes begin, relative to the group start.
    pub offsets: Vec<u64>,
    /// Offset one past the last element, before any tail padding (`0` for an empty group).
    pub end_offset: u64,
}

/// Delimiter balance of one TU, relative to that TU alone.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TuDyckSummary {
    /// Closing delimiters with no earlier opener in this TU.
    pub unmatched_closes: u32,
    /// Opening delimiters still open at the end of this TU.
    pub unmatched_opens: u32,
    /// Deepest count of simultaneously open delimiters reached inside this TU.
    pub max_depth: u32,
    /// `unmatched_closes == 0 && unmatched_opens == 0`.
    pub is_balanced: bool,
}

/// Code-only (comment-, string-, char-, and C++20 raw-string-filtered) delimiter balance
/// and max nesting depth of one TU across all three C/C++ delimiter families.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TuCodeDyckSummaries {
    /// `{` and `}` in `lex_state::CODE`.
    pub braces: TuDyckSummary,
    /// `(` and `)` in `lex_state::CODE`.
    pub parens: TuDyckSummary,
    /// `[` and `]` in `lex_state::CODE`.
    pub brackets: TuDyckSummary,
}

impl TuCodeDyckSummaries {
    #[inline]
    pub const fn as_array(&self) -> [TuDyckSummary; 3] {
        [self.braces, self.parens, self.brackets]
    }

    #[inline]
    pub const fn is_all_balanced(&self) -> bool {
        self.braces.is_balanced && self.parens.is_balanced && self.brackets.is_balanced
    }
}

/// Execution & zero-copy telemetry for one fused multi-pass frontend wave.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FusedWaveReport {
    pub backend: WaveBackend,
    pub total_source_bytes: usize,
    pub flat_elements: usize,
    pub raw_string_spans: usize,
    /// Vulkan `vkQueueSubmit` calls issued for the whole multi-pass wave (`1` on Vulkan, `0` on CPU).
    pub queue_submits: u32,
    /// Fresh `UnifiedBuffer` allocations required (`0` once the engine's pools are warm).
    pub unified_buffer_allocations: u32,
    /// Pooled `UnifiedBuffer`s reused without allocation.
    pub unified_buffer_reuses: u32,
    /// Submit-to-fence GPU execution time on Vulkan, or parallel compute time on CPU.
    pub compute_time: Duration,
    /// Total end-to-end wall time including source upload and summary extraction.
    pub wall_time: Duration,
}

/// Zero-copy output of [`AdaptiveWaveEngine::fused_frontend_multi_tu_wave`]:
///
/// 1. Pass-1 C++20 lexical states for every physical byte of every TU (resident directly in a
///    pooled `UnifiedBuffer<u8>` on Vulkan — zero host expansion or per-TU `Vec<u8>` copies!).
/// 2. Pass-2 **code-only** (`state == lex_state::CODE`) `BicyclicDyck` delimiter summaries for
///    `{}` (`braces`), `()` (`parens`), and `[]` (`brackets`), fused directly from Pass-1 states
///    on the GPU with zero CPU round-trip.
/// 3. `O(1)` substring hash index ([`MultiTuHashIndex`], backed by a pooled
///    `UnifiedBuffer<PolyHashEndo64>`).
pub struct FusedMultiTuFrontendWave {
    states: WaveSlab<u8>,
    tu_starts: Vec<usize>,
    tu_lens: Vec<usize>,
    dyck: Vec<TuCodeDyckSummaries>,
    pub hashes: MultiTuHashIndex,
    pub report: FusedWaveReport,
}

impl FusedMultiTuFrontendWave {
    #[inline]
    pub fn tu_count(&self) -> usize {
        self.tu_lens.len()
    }

    #[inline]
    pub fn tu_len(&self, tu_idx: usize) -> Option<usize> {
        self.tu_lens.get(tu_idx).copied()
    }

    /// Zero-copy `&[u8]` slice of Pass-1 C++20 lexical states for TU `tu_idx`, identical to
    /// `cpu_lex_cpp20_source_states` run on that TU alone.
    #[inline]
    pub fn tu_states(&self, tu_idx: usize) -> Option<&[u8]> {
        let len = *self.tu_lens.get(tu_idx)?;
        let start = self.tu_starts[tu_idx];
        Some(&self.states.as_slice()[start..start + len])
    }

    /// Lexical state after the last byte of TU `tu_idx` (`CODE` for an empty TU).
    #[inline]
    pub fn tu_end_state(&self, tu_idx: usize) -> Option<u8> {
        self.tu_states(tu_idx)
            .map(|s| s.last().copied().unwrap_or(lex_state::CODE))
    }

    /// Materialize owned per-TU state vectors if an owned `Vec<Vec<u8>>` is desired.
    pub fn to_all_tu_states(&self) -> Vec<Vec<u8>> {
        (0..self.tu_count())
            .map(|i| self.tu_states(i).unwrap_or(&[]).to_vec())
            .collect()
    }

    /// Code-only (`state == CODE`) delimiter summaries (`{}`, `()`, `[]`) for TU `tu_idx`.
    #[inline]
    pub fn tu_dyck(&self, tu_idx: usize) -> Option<&TuCodeDyckSummaries> {
        self.dyck.get(tu_idx)
    }

    #[inline]
    pub fn all_tu_dyck(&self) -> &[TuCodeDyckSummaries] {
        &self.dyck
    }

    /// `O(1)` 64-bit polynomial hash of bytes `byte_start..byte_end` of TU `tu_idx`.
    #[inline]
    pub fn hash_tu_span(&self, tu_idx: usize, byte_start: usize, byte_end: usize) -> Option<u64> {
        self.hashes.hash_tu_span(tu_idx, byte_start, byte_end)
    }

    /// `O(1)` 64-bit polynomial hash of the entire TU `tu_idx`.
    #[inline]
    pub fn hash_tu(&self, tu_idx: usize) -> Option<u64> {
        self.hashes.hash_tu(tu_idx)
    }

    #[inline]
    pub fn hash_index(&self) -> &MultiTuHashIndex {
        &self.hashes
    }

    /// False for a wave run with [`FusedFrontendOptions::LEX_DYCK`]: no `PolyHashEndo64` prefix
    /// table was materialised and every `hash_*` query returns `None`.
    #[inline]
    pub fn has_hash_index(&self) -> bool {
        self.hashes.has_prefixes()
    }

    /// True when the lexical states slab and (if materialised) the hash index live in Vulkan
    /// `UnifiedBuffer`s.
    #[inline]
    pub fn is_unified_buffer_backed(&self) -> bool {
        self.states.is_unified()
            && (!self.has_hash_index() || self.hashes.is_unified_buffer_backed())
    }

    /// True when those `UnifiedBuffer`s reside in `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`.
    #[inline]
    pub fn is_zero_copy_coherent_cached(&self) -> bool {
        self.states.is_zero_copy_coherent_cached()
            && (!self.has_hash_index() || self.hashes.is_zero_copy_coherent_cached())
    }
}

impl core::fmt::Debug for FusedMultiTuFrontendWave {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FusedMultiTuFrontendWave")
            .field("tu_count", &self.tu_count())
            .field("unified_buffer_backed", &self.is_unified_buffer_backed())
            .field("report", &self.report)
            .finish()
    }
}

/// Compute code-only (`state == lex_state::CODE`) `TuCodeDyckSummaries` for a single TU on CPU.
pub fn cpu_code_only_dyck_summaries(tu: &[u8], states: &[u8]) -> TuCodeDyckSummaries {
    debug_assert_eq!(tu.len(), states.len());
    let mut acc = [BicyclicDyck::IDENTITY; 3];
    let mut max_d = [0u32; 3];
    for (&b, &st) in tu.iter().zip(states) {
        if st == lex_state::CODE {
            match b {
                b'{' => acc[0] = acc[0].combine(BicyclicDyck::OPEN),
                b'}' => acc[0] = acc[0].combine(BicyclicDyck::CLOSE),
                b'(' => acc[1] = acc[1].combine(BicyclicDyck::OPEN),
                b')' => acc[1] = acc[1].combine(BicyclicDyck::CLOSE),
                b'[' => acc[2] = acc[2].combine(BicyclicDyck::OPEN),
                b']' => acc[2] = acc[2].combine(BicyclicDyck::CLOSE),
                _ => {}
            }
        }
        max_d[0] = max_d[0].max(acc[0].opens);
        max_d[1] = max_d[1].max(acc[1].opens);
        max_d[2] = max_d[2].max(acc[2].opens);
    }
    let build = |lane: usize| TuDyckSummary {
        unmatched_closes: acc[lane].closes,
        unmatched_opens: acc[lane].opens,
        max_depth: max_d[lane],
        is_balanced: acc[lane].is_balanced(),
    };
    TuCodeDyckSummaries {
        braces: build(0),
        parens: build(1),
        brackets: build(2),
    }
}

/// `O(1)` substring hashes over every TU of a wave, backed by the scanned prefix slab itself.
///
/// On the Vulkan path the prefixes stay in the pooled `UnifiedBuffer` the GPU wrote them into; the
/// buffer goes back to the engine's pool when the index is dropped.
pub struct MultiTuHashIndex {
    /// `prefixes[j]` composes flat bytes `0..j`; `prefixes[0]` is the identity.
    prefixes: WaveSlab<PolyHashEndo64>,
    /// `tu_offsets[i]..tu_offsets[i + 1]` are TU `i`'s bytes in the flat concatenation.
    tu_offsets: Vec<usize>,
    pub report: WaveReport,
}

impl MultiTuHashIndex {
    #[inline]
    pub fn tu_count(&self) -> usize {
        self.tu_offsets.len() - 1
    }

    #[inline]
    pub fn tu_len(&self, tu_idx: usize) -> Option<usize> {
        let start = *self.tu_offsets.get(tu_idx)?;
        let end = *self.tu_offsets.get(tu_idx + 1)?;
        Some(end - start)
    }

    /// The `(BASE^len, hash)` monoid element of bytes `byte_start..byte_end` of TU `tu_idx`, in
    /// `O(1)`. `None` if the TU index or the span is out of range.
    #[inline]
    pub fn tu_span_monoid(
        &self,
        tu_idx: usize,
        byte_start: usize,
        byte_end: usize,
    ) -> Option<PolyHashEndo64> {
        let tu_len = self.tu_len(tu_idx)?;
        if byte_start > byte_end || byte_end > tu_len {
            return None;
        }
        let base = self.tu_offsets[tu_idx];
        PolyHashEndo64::slice_range(self.prefixes.as_slice(), base + byte_start, base + byte_end)
    }

    /// 64-bit polynomial hash of bytes `byte_start..byte_end` of TU `tu_idx`, in `O(1)`.
    ///
    /// The value depends only on the bytes of the span, so equal spans hash equally wherever they
    /// sit and in whichever TU. `None` if the TU index or the span is out of range.
    #[inline]
    pub fn hash_tu_span(&self, tu_idx: usize, byte_start: usize, byte_end: usize) -> Option<u64> {
        self.tu_span_monoid(tu_idx, byte_start, byte_end)
            .map(|m| m.hash)
    }

    /// Hash of the whole of TU `tu_idx`.
    #[inline]
    pub fn hash_tu(&self, tu_idx: usize) -> Option<u64> {
        self.hash_tu_span(tu_idx, 0, self.tu_len(tu_idx)?)
    }

    /// The `total_bytes + 1` flat prefixes, exactly as the scan left them (empty when the wave
    /// ran without a hash index).
    #[inline]
    pub fn prefixes(&self) -> &[PolyHashEndo64] {
        self.prefixes.as_slice()
    }

    /// False when the producing wave skipped the prefix table
    /// ([`FusedFrontendOptions::LEX_DYCK`]); every span query then returns `None`.
    #[inline]
    pub fn has_prefixes(&self) -> bool {
        self.prefixes.backing.is_some()
    }

    /// True when the prefixes live in a Vulkan `UnifiedBuffer` rather than a host vector.
    #[inline]
    pub fn is_unified_buffer_backed(&self) -> bool {
        self.prefixes.is_unified()
    }

    /// True when that `UnifiedBuffer` is `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`.
    #[inline]
    pub fn is_zero_copy_coherent_cached(&self) -> bool {
        self.prefixes.is_zero_copy_coherent_cached()
    }
}

impl core::fmt::Debug for MultiTuHashIndex {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MultiTuHashIndex")
            .field("tu_count", &self.tu_count())
            .field("total_bytes", &self.tu_offsets.last().copied().unwrap_or(0))
            .field("unified_buffer_backed", &self.is_unified_buffer_backed())
            .field("report", &self.report)
            .finish()
    }
}

// ============================================================================
// The engine
// ============================================================================

struct ScannedWave<M: GpuMonoid, C> {
    slab: WaveSlab<M>,
    fill_output: C,
    report: WaveReport,
}

/// Start index of each segment in the flat slab, plus the total as the last entry.
fn segment_starts(seg_lens: &[usize]) -> Result<Vec<usize>, String> {
    let mut starts = Vec::with_capacity(seg_lens.len() + 1);
    let mut acc = 0usize;
    starts.push(0);
    for &len in seg_lens {
        acc = acc
            .checked_add(len)
            .ok_or_else(|| "wave element count overflows usize".to_string())?;
        starts.push(acc);
    }
    Ok(starts)
}

/// Segment `i` is unit `i` followed by one boundary element, except after the last unit.
fn separated_segment_lens(unit_lens: impl ExactSizeIterator<Item = usize>) -> Vec<usize> {
    let count = unit_lens.len();
    unit_lens
        .enumerate()
        .map(|(i, len)| len + usize::from(i + 1 < count))
        .collect()
}

enum LexPrepass {
    /// The core resolved the TU without asking for a scan (empty, or nothing but line splices).
    Resolved(Vec<u8>),
    /// The TU's endomorphisms occupy the first `spliced_len` slots of its segment.
    Scanned { spliced_len: usize },
    Failed(String),
}

fn lex_fill_tu(tu: &[u8], segment: &mut [LexEndo16]) -> LexPrepass {
    let (body, sentinel) = segment.split_at_mut(tu.len());
    if let Some(slot) = sentinel.first_mut() {
        *slot = LexEndo16::tu_boundary_reset();
    }
    let mut spliced_len = None;
    let mut overflow = None;
    // The error return only stops the core before it scans; the endomorphisms are already copied.
    let outcome = lex_cpp20_source_states_with(tu, |endos| {
        if endos.len() > body.len() {
            overflow = Some(endos.len());
        } else {
            body[..endos.len()].copy_from_slice(endos);
            spliced_len = Some(endos.len());
        }
        Err(String::new())
    });
    match (outcome, spliced_len) {
        (Err(_), Some(len)) => {
            body[len..].fill(LexEndo16::IDENTITY);
            LexPrepass::Scanned { spliced_len: len }
        }
        (Ok(states), None) => {
            body.fill(LexEndo16::IDENTITY);
            LexPrepass::Resolved(states)
        }
        (outcome, _) => {
            body.fill(LexEndo16::IDENTITY);
            LexPrepass::Failed(match (outcome, overflow) {
                (_, Some(len)) => format!(
                    "lexical prepass produced {len} endomorphisms for a {}-byte TU",
                    tu.len()
                ),
                (Err(e), None) => e,
                (Ok(_), None) => "lexical prepass ignored the scan result".to_string(),
            })
        }
    }
}

fn lex_finish_tu(tu: &[u8], scanned: &[LexEndo16], prepass: &LexPrepass) -> Result<Vec<u8>, String> {
    match prepass {
        LexPrepass::Resolved(states) => Ok(states.clone()),
        LexPrepass::Failed(e) => Err(e.clone()),
        LexPrepass::Scanned { spliced_len } => lex_cpp20_source_states_with(tu, |endos| {
            if endos.len() != *spliced_len {
                return Err(format!(
                    "lexical prepass is not deterministic: {} then {} endomorphisms",
                    spliced_len,
                    endos.len()
                ));
            }
            Ok(scanned[..*spliced_len].to_vec())
        }),
    }
}

/// Adaptive multi-TU wave dispatcher: one flattened prefix scan per wave, on the best available
/// Vulkan 1.4 device or on the CPU, with bit-identical results either way.
pub struct AdaptiveWaveEngine {
    config: WaveEngineConfig,
    cpu_threads: usize,
    vulkan: Option<VulkanComputeEngine>,
    vulkan_unavailable_reason: Option<String>,
    byte_pool: Arc<SlabPool<u8>>,
    u32_pool: Arc<SlabPool<u32>>,
    lex_pool: Arc<SlabPool<LexEndo16>>,
    layout_pool: Arc<SlabPool<AffineAlign>>,
    dyck_pool: Arc<SlabPool<BicyclicDyck>>,
    hash_pool: Arc<SlabPool<PolyHashEndo64>>,
    stats: Mutex<WaveEngineStats>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AdaptiveWaveEngine>();
    assert_send_sync::<MultiTuHashIndex>();
    assert_send_sync::<FusedMultiTuFrontendWave>();
};

impl AdaptiveWaveEngine {
    /// Discover a device per `config.device` and build the engine. Never fails: if Vulkan 1.4 is
    /// unavailable or no device matches, every wave runs on the CPU and
    /// [`Self::vulkan_unavailable_reason`] says why.
    pub fn new(config: WaveEngineConfig) -> Self {
        match discover_vulkan_engine(&config.device) {
            Ok(engine) => Self::assemble(config, Some(engine), None),
            Err(reason) => Self::assemble(config, None, Some(reason)),
        }
    }

    /// [`Self::new`] with the default configuration.
    pub fn auto() -> Self {
        Self::new(WaveEngineConfig::default())
    }

    /// Wrap a `VulkanComputeEngine` the caller already built; `config.device` is ignored.
    pub fn with_vulkan_engine(engine: VulkanComputeEngine, config: WaveEngineConfig) -> Self {
        Self::assemble(config, Some(engine), None)
    }

    fn assemble(
        config: WaveEngineConfig,
        vulkan: Option<VulkanComputeEngine>,
        vulkan_unavailable_reason: Option<String>,
    ) -> Self {
        let cpu_threads = if config.cpu_threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(MAX_AUTO_CPU_THREADS)
        } else {
            config.cpu_threads
        };
        let max_pooled = config.max_pooled_buffers.max(4);
        Self {
            cpu_threads,
            vulkan,
            vulkan_unavailable_reason,
            byte_pool: SlabPool::new(max_pooled),
            u32_pool: SlabPool::new(max_pooled),
            lex_pool: SlabPool::new(config.max_pooled_buffers),
            layout_pool: SlabPool::new(config.max_pooled_buffers),
            dyck_pool: SlabPool::new(config.max_pooled_buffers),
            hash_pool: SlabPool::new(config.max_pooled_buffers),
            stats: Mutex::new(WaveEngineStats::default()),
            config,
        }
    }

    #[inline]
    pub fn config(&self) -> &WaveEngineConfig {
        &self.config
    }

    /// CPU worker threads the engine will use at most.
    #[inline]
    pub fn cpu_threads(&self) -> usize {
        self.cpu_threads
    }

    /// The selected Vulkan device, if any.
    #[inline]
    pub fn vulkan_device(&self) -> Option<&PhysicalDeviceProbe> {
        self.vulkan.as_ref().map(|engine| &engine.probe)
    }

    #[inline]
    pub fn vulkan_engine(&self) -> Option<&VulkanComputeEngine> {
        self.vulkan.as_ref()
    }

    /// Why the engine has no Vulkan device (`None` when it has one).
    #[inline]
    pub fn vulkan_unavailable_reason(&self) -> Option<&str> {
        self.vulkan_unavailable_reason.as_deref()
    }

    #[inline]
    fn backend_for_with_grain(&self, total_elements: usize, gpu_min_grain: usize) -> WaveBackend {
        let fits_gpu = total_elements > 0
            && total_elements >= gpu_min_grain
            && u32::try_from(total_elements).is_ok();
        if self.vulkan.is_some() && fits_gpu {
            WaveBackend::Vulkan
        } else {
            WaveBackend::Cpu
        }
    }

    /// Where a wave of `total_elements` flat elements will be scanned.
    #[inline]
    pub fn backend_for(&self, total_elements: usize) -> WaveBackend {
        self.backend_for_with_grain(total_elements, self.config.gpu_min_grain)
    }

    pub fn stats(&self) -> WaveEngineStats {
        lock_ignoring_poison(&self.stats).clone()
    }

    /// One-line description of the selected backend.
    pub fn describe(&self) -> String {
        match self.vulkan_device() {
            Some(probe) => format!(
                "Vulkan {} '{}' ({}, coherent cached unified {:.2} GiB), gpu_min_grain={}, cpu_threads={}",
                probe.api_version_string(),
                probe.device_name,
                probe.device_kind.label(),
                (probe.max_coherent_cached_unified_heap_bytes as f64) / (1u64 << 30) as f64,
                self.config.gpu_min_grain,
                self.cpu_threads,
            ),
            None => format!(
                "CPU only ({}), cpu_threads={}",
                self.vulkan_unavailable_reason
                    .as_deref()
                    .unwrap_or("no Vulkan engine"),
                self.cpu_threads,
            ),
        }
    }

    fn threads_for(&self, elements: usize, grain: usize) -> usize {
        (elements / grain.max(1)).clamp(1, self.cpu_threads.max(1))
    }

    fn fill_threads(&self, elements: usize) -> usize {
        self.threads_for(elements, self.config.cpu_par_min_grain)
    }

    /// Threads for the fused wave's source upload (`memcpy` + SWAR raw-string prefilter, several
    /// GB/s per thread). A scoped thread costs roughly what one thread uploads in
    /// `FUSED_UPLOAD_SPAWN_BREAK_EVEN_BYTES`, so with `t` threads the wall time behaves like
    /// `t + n / t` break-even units and is smallest at `t = sqrt(n)`; never more than
    /// [`Self::fill_threads`] would use.
    fn fused_upload_threads(&self, n_flat: usize) -> usize {
        (n_flat / FUSED_UPLOAD_SPAWN_BREAK_EVEN_BYTES)
            .isqrt()
            .clamp(1, self.fill_threads(n_flat))
    }

    fn vulkan_scan<M, C, F>(
        &self,
        engine: &VulkanComputeEngine,
        n: usize,
        fill: &F,
    ) -> Result<ScannedWave<M, C>, String>
    where
        M: WaveMonoid,
        F: Fn(&mut [M]) -> C,
    {
        let pool = M::pool(self);
        let (buffer, reused) = pool.acquire_unified(engine, n)?;
        {
            let mut stats = lock_ignoring_poison(&self.stats);
            if reused {
                stats.unified_buffer_reuses += 1;
            } else {
                stats.unified_buffer_allocations += 1;
            }
        }
        let mut slab = WaveSlab {
            backing: Some(Backing::Unified(buffer)),
            len: n,
            pool: Arc::clone(pool),
        };
        let fill_output = fill(slab.as_mut_slice());
        let scan_time = match slab.backing.as_mut() {
            Some(Backing::Unified(buffer)) => {
                engine.scan_inclusive_in_place_zero_copy(buffer, n)?
            }
            _ => return Err("wave slab lost its UnifiedBuffer".to_string()),
        };
        Ok(ScannedWave {
            slab,
            fill_output,
            report: WaveReport {
                backend: WaveBackend::Vulkan,
                flat_elements: n,
                scan_dispatches: 1,
                scan_time,
            },
        })
    }

    /// Acquire an `n`-element slab, let `fill` write every slot, and run one in-place inclusive
    /// scan over it. `fill` must be infallible and repeatable: after a Vulkan error the wave is
    /// refilled into a host slab and scanned on the CPU.
    fn scan_wave<M, C, F>(&self, n: usize, fill: F) -> Result<ScannedWave<M, C>, String>
    where
        M: WaveMonoid,
        F: Fn(&mut [M]) -> C,
    {
        if let (WaveBackend::Vulkan, Some(engine)) = (self.backend_for(n), self.vulkan.as_ref()) {
            match self.vulkan_scan(engine, n, &fill) {
                Ok(wave) => {
                    let mut stats = lock_ignoring_poison(&self.stats);
                    stats.waves += 1;
                    stats.vulkan_waves += 1;
                    stats.elements_scanned += n as u64;
                    stats.vulkan_scan_time += wave.report.scan_time;
                    return Ok(wave);
                }
                Err(e) => {
                    let mut stats = lock_ignoring_poison(&self.stats);
                    stats.vulkan_fallbacks += 1;
                    stats.last_vulkan_error = Some(e);
                }
            }
        }

        let pool = M::pool(self);
        let mut slab = WaveSlab {
            backing: Some(Backing::Host(pool.acquire_host(n))),
            len: n,
            pool: Arc::clone(pool),
        };
        let fill_output = fill(slab.as_mut_slice());
        let started = Instant::now();
        cpu_par_inclusive_scan_in_place(slab.as_mut_slice(), self.fill_threads(n));
        let scan_time = started.elapsed();

        let mut stats = lock_ignoring_poison(&self.stats);
        stats.waves += 1;
        stats.cpu_waves += 1;
        stats.elements_scanned += n as u64;
        stats.cpu_scan_time += scan_time;
        Ok(ScannedWave {
            slab,
            fill_output,
            report: WaveReport {
                backend: WaveBackend::Cpu,
                flat_elements: n,
                scan_dispatches: 0,
                scan_time,
            },
        })
    }

    // ------------------------------------------------------------------
    // Multi-TU segmented C++20 lexical scan
    // ------------------------------------------------------------------

    /// Lex `K` translation units with one flattened `LexEndo16` scan.
    ///
    /// Flat layout: `endos(tu_0) ++ [reset] ++ endos(tu_1) ++ [reset] ++ ... ++ endos(tu_{K-1})`,
    /// where `endos(tu)` are the C++20 phase-2-spliced, raw-string-patched endomorphisms of the TU
    /// (padded with identities up to the TU's byte length) and `reset` is
    /// [`LexEndo16::tu_boundary_reset`]. Each TU's states equal `cpu_lex_cpp20_source_states` run
    /// on that TU alone, whatever lexical state its neighbours end in.
    pub fn lex_multi_tu_wave(&self, tus: &[&[u8]]) -> Result<MultiTuLexWave, String> {
        let seg_lens = separated_segment_lens(tus.iter().map(|tu| tu.len()));
        let starts = segment_starts(&seg_lens)?;
        let n = starts[tus.len()];
        let lex_grain = (self.config.cpu_par_min_grain / LEX_PREPASS_GRAIN_DIVISOR).max(1);
        let threads = self.threads_for(n, lex_grain);

        let wave = self.scan_wave::<LexEndo16, _, _>(n, |flat| {
            par_fill_segments(flat, &seg_lens, threads, &|i, segment: &mut [LexEndo16]| {
                lex_fill_tu(tus[i], segment)
            })
        })?;

        let scanned = wave.slab.as_slice();
        let prepasses = &wave.fill_output;
        let tu_states = par_map_segments(&seg_lens, threads, &|i| {
            let body = &scanned[starts[i]..starts[i] + tus[i].len()];
            lex_finish_tu(tus[i], body, &prepasses[i])
        })
        .into_iter()
        .enumerate()
        .map(|(i, states)| states.map_err(|e| format!("TU #{i}: {e}")))
        .collect::<Result<Vec<_>, String>>()?;

        Ok(MultiTuLexWave {
            tu_states,
            report: wave.report,
        })
    }

    // ------------------------------------------------------------------
    // Multi-group segmented struct / section layout scan
    // ------------------------------------------------------------------

    /// Field byte offsets of every struct (or section offsets of every ELF segment) in `groups`
    /// from one flattened `AffineAlign` scan.
    ///
    /// `result[g][i]` is where element `i` of group `g` begins when the group is laid out from
    /// offset 0: for `AffineAlign::field` elements this is
    /// `AffineAlign::offset_after_prefix(cpu_exclusive_scan(groups[g]).0[i], align_i)`.
    pub fn layout_multi_group_wave(
        &self,
        groups: &[&[AffineAlign]],
    ) -> Result<Vec<Vec<u64>>, String> {
        Ok(self
            .layout_multi_group_wave_detailed(groups)?
            .into_iter()
            .map(|layout| layout.offsets)
            .collect())
    }

    /// [`Self::layout_multi_group_wave`] plus each group's end offset.
    ///
    /// Flat layout: `groups[0] ++ [rebase] ++ groups[1] ++ [rebase] ++ ...` with `rebase` being
    /// [`AffineAlign::group_boundary_rebase`]. All arithmetic is exact modulo `2^64`.
    pub fn layout_multi_group_wave_detailed(
        &self,
        groups: &[&[AffineAlign]],
    ) -> Result<Vec<GroupLayout>, String> {
        let seg_lens = separated_segment_lens(groups.iter().map(|group| group.len()));
        let starts = segment_starts(&seg_lens)?;
        let n = starts[groups.len()];
        let threads = self.fill_threads(n);

        let wave = self.scan_wave::<AffineAlign, _, _>(n, |flat| {
            par_fill_segments(flat, &seg_lens, threads, &|i, segment: &mut [AffineAlign]| {
                let (body, boundary) = segment.split_at_mut(groups[i].len());
                body.copy_from_slice(groups[i]);
                if let Some(slot) = boundary.first_mut() {
                    *slot = AffineAlign::group_boundary_rebase();
                }
            });
        })?;

        let scanned = wave.slab.as_slice();
        let boundary_mask = u64::from(AffineAlign::GROUP_BOUNDARY_ALIGN) - 1;
        par_map_segments(&seg_lens, threads, &|g| {
            let group = groups[g];
            let start = starts[g];
            // Running offset at the start of the group: the scanned boundary element before it.
            let base = if g == 0 {
                0
            } else {
                scanned[start - 1].apply(0)
            };
            if (base & boundary_mask) != 0 {
                return Err(format!(
                    "group #{g} starts at flat offset {base:#x}, not a multiple of 2^31"
                ));
            }
            let body = &scanned[start..start + group.len()];
            // The scanned element is the offset one past the field; step back over its size.
            let offsets = body
                .iter()
                .zip(group)
                .map(|(prefix, elem)| {
                    prefix
                        .apply(0)
                        .wrapping_sub(elem.post_size())
                        .wrapping_sub(base)
                })
                .collect();
            let end_offset = body
                .last()
                .map_or(0, |prefix| prefix.apply(0).wrapping_sub(base));
            Ok(GroupLayout {
                offsets,
                end_offset,
            })
        })
        .into_iter()
        .collect()
    }

    // ------------------------------------------------------------------
    // Multi-TU delimiter balance & depth wave
    // ------------------------------------------------------------------

    /// Delimiter balance and nesting depth of every TU from one flattened `BicyclicDyck` scan,
    /// treating each `open_b` byte as an opener and each `close_b` byte as a closer.
    ///
    /// Flat layout: `tu_0 ++ [drain(len_0)] ++ tu_1 ++ [drain(len_1)] ++ ...` with `drain` being
    /// [`BicyclicDyck::tu_boundary_drain`]. Each TU's `unmatched_closes` is then the difference of
    /// two prefix `closes` counters and its `unmatched_opens` is the prefix `opens` at its end.
    ///
    /// Errors if `open_b == close_b`, or if the wave could leave `BicyclicDyck`'s `u32`
    /// associativity domain (roughly: more than 2 GiB of source in one wave).
    pub fn dyck_multi_tu_wave(
        &self,
        tus: &[&[u8]],
        open_b: u8,
        close_b: u8,
    ) -> Result<Vec<TuDyckSummary>, String> {
        if open_b == close_b {
            return Err(format!(
                "dyck_multi_tu_wave: open and close delimiter are both {open_b:#04x}"
            ));
        }
        // Worst case every byte is a closer, and every boundary adds its TU's length in closes.
        let mut closes_bound = 0u64;
        for (i, tu) in tus.iter().enumerate() {
            let weight = if i + 1 < tus.len() { 2 } else { 1 };
            closes_bound = closes_bound.saturating_add((tu.len() as u64).saturating_mul(weight));
        }
        if closes_bound > u64::from(u32::MAX) {
            return Err(format!(
                "dyck_multi_tu_wave: wave could accumulate {closes_bound} closes, beyond the u32 \
                 associativity domain of BicyclicDyck; split the wave"
            ));
        }

        let seg_lens = separated_segment_lens(tus.iter().map(|tu| tu.len()));
        let starts = segment_starts(&seg_lens)?;
        let n = starts[tus.len()];
        let threads = self.fill_threads(n);

        let wave = self.scan_wave::<BicyclicDyck, _, _>(n, |flat| {
            par_fill_segments(flat, &seg_lens, threads, &|i, segment: &mut [BicyclicDyck]| {
                let tu = tus[i];
                let (body, boundary) = segment.split_at_mut(tu.len());
                for (slot, &b) in body.iter_mut().zip(tu) {
                    *slot = if b == open_b {
                        BicyclicDyck::OPEN
                    } else if b == close_b {
                        BicyclicDyck::CLOSE
                    } else {
                        BicyclicDyck::NEUTRAL
                    };
                }
                if let Some(slot) = boundary.first_mut() {
                    // Fits: the bound above keeps every TU length within u32.
                    *slot = BicyclicDyck::tu_boundary_drain(tu.len() as u32);
                }
            });
        })?;

        let scanned = wave.slab.as_slice();
        par_map_segments(&seg_lens, threads, &|i| {
            let start = starts[i];
            let base = if i == 0 {
                BicyclicDyck::IDENTITY
            } else {
                scanned[start - 1]
            };
            if base.opens != 0 {
                return Err(format!(
                    "TU #{i} starts with {} delimiters still open after the boundary drain",
                    base.opens
                ));
            }
            let body = &scanned[start..start + tus[i].len()];
            let end = body.last().copied().unwrap_or(base);
            let unmatched_closes = end.closes.wrapping_sub(base.closes);
            let unmatched_opens = end.opens;
            Ok(TuDyckSummary {
                unmatched_closes,
                unmatched_opens,
                max_depth: body.iter().map(|prefix| prefix.opens).max().unwrap_or(0),
                is_balanced: unmatched_closes == 0 && unmatched_opens == 0,
            })
        })
        .into_iter()
        .collect()
    }

    // ------------------------------------------------------------------
    // Multi-TU rolling substring hash wave
    // ------------------------------------------------------------------

    /// One `PolyHashEndo64` prefix scan over all TUs concatenated, returned as an index answering
    /// [`MultiTuHashIndex::hash_tu_span`] in `O(1)`.
    ///
    /// Flat layout: `[identity] ++ tu_0 ++ tu_1 ++ ...` (one element per byte, no boundaries), so
    /// the scanned slab is directly the `total_bytes + 1` prefix table `slice_range` expects.
    pub fn hash_multi_tu_wave(&self, tus: &[&[u8]]) -> Result<MultiTuHashIndex, String> {
        // Segment 0 also carries the leading identity; every other segment is exactly its TU.
        let seg_lens: Vec<usize> = tus
            .iter()
            .enumerate()
            .map(|(i, tu)| tu.len() + usize::from(i == 0))
            .collect();
        let starts = segment_starts(&seg_lens)?;
        let n = if tus.is_empty() { 1 } else { starts[tus.len()] };
        let threads = self.fill_threads(n);

        let wave = self.scan_wave::<PolyHashEndo64, _, _>(n, |flat| {
            if tus.is_empty() {
                flat[0] = PolyHashEndo64::IDENTITY;
                return;
            }
            par_fill_segments(flat, &seg_lens, threads, &|i, segment: &mut [PolyHashEndo64]| {
                let body = if i == 0 {
                    let (identity, body) = segment.split_at_mut(1);
                    identity[0] = PolyHashEndo64::IDENTITY;
                    body
                } else {
                    segment
                };
                for (slot, &b) in body.iter_mut().zip(tus[i]) {
                    *slot = PolyHashEndo64::from_byte(b);
                }
            });
        })?;

        // Byte offsets of each TU in the concatenation: drop the identity slot from the starts.
        let mut tu_offsets = Vec::with_capacity(tus.len() + 1);
        tu_offsets.push(0);
        tu_offsets.extend(starts.iter().skip(1).map(|&start| start - 1));

        Ok(MultiTuHashIndex {
            prefixes: wave.slab,
            tu_offsets,
            report: wave.report,
        })
    }

    // ------------------------------------------------------------------
    // Fused single-submit zero-copy multi-TU frontend pipeline
    // ------------------------------------------------------------------

    /// Maximum total source bytes in a single fused 3-lane `BicyclicDyck` wave (`~512 MiB`):
    /// guarantees `closes <= 8 * total_bytes <= u32::MAX` across all 3 lanes plus TU and lane drains.
    pub const MAX_FUSED_WAVE_SOURCE_BYTES: usize = (u32::MAX as usize) / 8;

    fn acquire_unified_slab<T: BdaPod>(
        pool: &Arc<SlabPool<T>>,
        engine: &VulkanComputeEngine,
        alloc_len: usize,
        logical_len: usize,
        allocs: &mut u32,
        reuses: &mut u32,
    ) -> Result<WaveSlab<T>, String> {
        let (buf, reused) = pool.acquire_unified(engine, alloc_len)?;
        if reused {
            *reuses += 1;
        } else {
            *allocs += 1;
        }
        Ok(WaveSlab {
            backing: Some(Backing::Unified(buf)),
            len: logical_len,
            pool: Arc::clone(pool),
        })
    }

    fn vulkan_fused_frontend(
        &self,
        engine: &VulkanComputeEngine,
        tus: &[&[u8]],
        seg_lens: &[usize],
        starts: &[usize],
        tu_offsets: &[usize],
        total_bytes: usize,
        options: FusedFrontendOptions,
    ) -> Result<FusedMultiTuFrontendWave, String> {
        let wall_t0 = Instant::now();
        let n_flat = starts[tus.len()];
        let padded_bytes = n_flat.next_multiple_of(4).max(4);
        let mut allocs = 0u32;
        let mut reuses = 0u32;

        let mut raw_slab = Self::acquire_unified_slab(
            &self.byte_pool,
            engine,
            padded_bytes,
            padded_bytes,
            &mut allocs,
            &mut reuses,
        )?;
        let mut states_slab = Self::acquire_unified_slab(
            &self.byte_pool,
            engine,
            padded_bytes,
            n_flat,
            &mut allocs,
            &mut reuses,
        )?;

        // Copy raw source bytes ONCE at 1 byte/char into `raw_slab` and extract any sparse C++20
        // raw-string intervals (`0` allocations on normal TUs!).
        let threads = self.fused_upload_threads(n_flat);
        let per_tu_raw_spans: Vec<Vec<(u32, u32)>> = {
            let raw_body = &mut raw_slab.as_mut_slice()[..n_flat];
            par_fill_segments(raw_body, seg_lens, threads, &|i, seg: &mut [u8]| {
                let tu = tus[i];
                let (body, sentinel) = seg.split_at_mut(tu.len());
                body.copy_from_slice(tu);
                if let Some(slot) = sentinel.first_mut() {
                    *slot = 0;
                }
                extract_cpp20_raw_string_spans(tu)
            })
        };
        if padded_bytes > n_flat {
            raw_slab.as_mut_slice()[n_flat..padded_bytes].fill(0);
        }

        let raw_span_count: usize = per_tu_raw_spans.iter().map(Vec::len).sum();
        let meta_len = tus
            .len()
            .checked_add(2)
            .and_then(|v| v.checked_add(raw_span_count.checked_mul(2)?))
            .filter(|&v| u32::try_from(v).is_ok())
            .ok_or_else(|| "fused meta_len exceeds u32::MAX".to_string())?;
        let mut meta_slab = Self::acquire_unified_slab(
            &self.u32_pool,
            engine,
            meta_len,
            meta_len,
            &mut allocs,
            &mut reuses,
        )?;
        {
            let meta = meta_slab.as_mut_slice();
            for (dst, &st) in meta[..=tus.len()].iter_mut().zip(starts) {
                *dst = st as u32;
            }
            meta[tus.len() + 1] = raw_span_count as u32;
            let mut cursor = tus.len() + 2;
            for (i, spans) in per_tu_raw_spans.iter().enumerate() {
                let base = starts[i] as u32;
                for &(r_open, r_close) in spans {
                    meta[cursor] = base + r_open;
                    meta[cursor + 1] = base + r_close;
                    cursor += 2;
                }
            }
        }

        let sum_words = tus.len() * 12;
        let sum_alloc = sum_words.max(4);
        let mut sum_slab = Self::acquire_unified_slab(
            &self.u32_pool,
            engine,
            sum_alloc,
            sum_words,
            &mut allocs,
            &mut reuses,
        )?;

        let hash_len = if options.compute_hash_index {
            total_bytes + 1
        } else {
            0
        };
        let mut hash_slab = if options.compute_hash_index {
            Self::acquire_unified_slab(
                &self.hash_pool,
                engine,
                hash_len,
                hash_len,
                &mut allocs,
                &mut reuses,
            )?
        } else {
            self.absent_hash_slab()
        };

        let hash_out = match hash_slab.backing.as_mut() {
            Some(Backing::Unified(hash_buf)) => Some(hash_buf),
            _ => None,
        };
        let gpu_time = engine.submit_fused_multi_tu_frontend_zero_copy_with_options(
            raw_slab.unified_ref()?,
            meta_slab.unified_ref()?,
            states_slab.unified_mut()?,
            sum_slab.unified_mut()?,
            hash_out,
            n_flat as u32,
            tus.len() as u32,
            total_bytes as u32,
            options,
        );

        // Record buffer allocations/reuses regardless of whether execution succeeded.
        {
            let mut stats = lock_ignoring_poison(&self.stats);
            stats.unified_buffer_allocations += u64::from(allocs);
            stats.unified_buffer_reuses += u64::from(reuses);
        }
        let gpu_time = gpu_time?;

        let sum_slice = sum_slab.as_slice();
        let mut dyck = Vec::with_capacity(tus.len());
        for i in 0..tus.len() {
            let decode_lane = |lane: usize| -> Result<TuDyckSummary, String> {
                let off = (i * 3 + lane) * 4;
                let unmatched_closes = sum_slice[off];
                let unmatched_opens = sum_slice[off + 1];
                let max_depth = sum_slice[off + 2];
                let base_opens = sum_slice[off + 3];
                if base_opens != 0 {
                    return Err(format!(
                        "TU #{i} lane {lane} entered with {base_opens} undrained opens"
                    ));
                }
                Ok(TuDyckSummary {
                    unmatched_closes,
                    unmatched_opens,
                    max_depth,
                    is_balanced: unmatched_closes == 0 && unmatched_opens == 0,
                })
            };
            dyck.push(TuCodeDyckSummaries {
                braces: decode_lane(0)?,
                parens: decode_lane(1)?,
                brackets: decode_lane(2)?,
            });
        }

        // Return temporary input/summary UnifiedBuffers to their pools immediately; `states_slab`
        // and `hash_slab` remain zero-copy resident inside `FusedMultiTuFrontendWave`.
        drop((raw_slab, meta_slab, sum_slab));

        let wall_time = wall_t0.elapsed();
        let hashes = MultiTuHashIndex {
            prefixes: hash_slab,
            tu_offsets: tu_offsets.to_vec(),
            report: WaveReport {
                backend: WaveBackend::Vulkan,
                flat_elements: hash_len,
                scan_dispatches: u32::from(options.compute_hash_index),
                scan_time: gpu_time,
            },
        };

        Ok(FusedMultiTuFrontendWave {
            states: states_slab,
            tu_starts: starts[..tus.len()].to_vec(),
            tu_lens: tus.iter().map(|tu| tu.len()).collect(),
            dyck,
            hashes,
            report: FusedWaveReport {
                backend: WaveBackend::Vulkan,
                total_source_bytes: total_bytes,
                flat_elements: n_flat,
                raw_string_spans: raw_span_count,
                queue_submits: 1,
                unified_buffer_allocations: allocs,
                unified_buffer_reuses: reuses,
                compute_time: gpu_time,
                wall_time,
            },
        })
    }

    /// Execute the **fused single-submit zero-copy multi-TU frontend pipeline** across `tus`:
    ///
    /// - Uploads raw source bytes **once** at `1 byte/char` into a pooled `UnifiedBuffer<u8>`,
    /// - Runs Pass 1 (`LexEndo16` C++20 lexical states with `tu_boundary_reset()`), fuses Pass 1 ->
    ///   Pass 2 **directly on the GPU** (`state == lex_state::CODE` filtered `BicyclicDyck`
    ///   summaries for `{}`, `()`, `[]`), and scans `PolyHashEndo64` span-hash prefixes — all inside
    ///   **one single `VkCommandBuffer` submission (`1` `vkQueueSubmit` + `1` fence wait total)**!
    ///   The kernels are register-coarsened and tile-summarised (`crate::spirv_fused_tile`): no
    ///   per-byte monoid element is ever stored in DRAM, only one summary per 256-thread tile.
    /// - Use [`Self::fused_lex_dyck_multi_tu_wave`] when the per-byte hash table is not needed: it
    ///   is the single largest cost of this wave (`16 B` written per source byte).
    /// - Automatically falls back to an exact, deterministic multi-threaded CPU pipeline when
    ///   `ForceCpu` is selected, Vulkan is unavailable, or `flat_elements < gpu_min_grain`.
    pub fn fused_frontend_multi_tu_wave(
        &self,
        tus: &[&[u8]],
    ) -> Result<FusedMultiTuFrontendWave, String> {
        self.fused_frontend_multi_tu_wave_with_grain(tus, self.config.gpu_min_grain)
    }

    /// [`Self::fused_frontend_multi_tu_wave`] with an explicit per-call `gpu_min_grain` override.
    pub fn fused_frontend_multi_tu_wave_with_grain(
        &self,
        tus: &[&[u8]],
        gpu_min_grain: usize,
    ) -> Result<FusedMultiTuFrontendWave, String> {
        self.fused_frontend_multi_tu_wave_with_grain_and_options(
            tus,
            gpu_min_grain,
            FusedFrontendOptions::FULL,
        )
    }

    /// [`Self::fused_frontend_multi_tu_wave`] with explicit [`FusedFrontendOptions`].
    pub fn fused_frontend_multi_tu_wave_with_options(
        &self,
        tus: &[&[u8]],
        options: FusedFrontendOptions,
    ) -> Result<FusedMultiTuFrontendWave, String> {
        self.fused_frontend_multi_tu_wave_with_grain_and_options(
            tus,
            self.config.gpu_min_grain,
            options,
        )
    }

    /// Fast mode of [`Self::fused_frontend_multi_tu_wave`]: lexical states and code-only Dyck
    /// summaries only ([`FusedFrontendOptions::LEX_DYCK`]). The per-byte `PolyHashEndo64` prefix
    /// table (`16 B` per source byte) is never computed or written, on any backend; the returned
    /// wave reports [`FusedMultiTuFrontendWave::has_hash_index`] `== false`.
    pub fn fused_lex_dyck_multi_tu_wave(
        &self,
        tus: &[&[u8]],
    ) -> Result<FusedMultiTuFrontendWave, String> {
        self.fused_frontend_multi_tu_wave_with_options(tus, FusedFrontendOptions::LEX_DYCK)
    }

    /// A hash slab that holds no prefixes and gives nothing back to the pool when dropped.
    fn absent_hash_slab(&self) -> WaveSlab<PolyHashEndo64> {
        WaveSlab {
            backing: None,
            len: 0,
            pool: Arc::clone(&self.hash_pool),
        }
    }

    /// [`Self::fused_frontend_multi_tu_wave`] with an explicit per-call `gpu_min_grain` override
    /// and explicit [`FusedFrontendOptions`].
    pub fn fused_frontend_multi_tu_wave_with_grain_and_options(
        &self,
        tus: &[&[u8]],
        gpu_min_grain: usize,
        options: FusedFrontendOptions,
    ) -> Result<FusedMultiTuFrontendWave, String> {
        let total_bytes: usize = tus
            .iter()
            .try_fold(0usize, |acc, tu| acc.checked_add(tu.len()))
            .ok_or_else(|| "fused_frontend_multi_tu_wave: total byte count overflow".to_string())?;
        let sum_words_fits_u32 = tus
            .len()
            .checked_mul(12)
            .and_then(|w| u32::try_from(w).ok())
            .is_some();
        if total_bytes > Self::MAX_FUSED_WAVE_SOURCE_BYTES || !sum_words_fits_u32 {
            return Err(format!(
                "fused_frontend_multi_tu_wave: wave ({total_bytes} B across {} TUs) exceeds the \
                 3-lane BicyclicDyck u32 associativity domain; split the wave",
                tus.len()
            ));
        }

        let seg_lens = separated_segment_lens(tus.iter().map(|tu| tu.len()));
        let starts = segment_starts(&seg_lens)?;
        let n_flat = starts[tus.len()];
        if n_flat > 0 {
            let fits_dyck_u32 = n_flat
                .checked_mul(3)
                .and_then(|v| v.checked_add(2))
                .and_then(|v| u32::try_from(v).ok())
                .is_some();
            if !fits_dyck_u32 {
                return Err(format!(
                    "fused_frontend_multi_tu_wave: 3-lane slab for n_flat={n_flat} exceeds \
                     BicyclicDyck u32 associativity domain; split the wave"
                ));
            }
        }

        let mut tu_offsets = Vec::with_capacity(tus.len() + 1);
        let mut off_acc = 0usize;
        tu_offsets.push(0);
        for tu in tus {
            off_acc += tu.len();
            tu_offsets.push(off_acc);
        }

        if let (WaveBackend::Vulkan, Some(engine)) = (
            self.backend_for_with_grain(n_flat, gpu_min_grain),
            self.vulkan.as_ref(),
        ) {
            match self.vulkan_fused_frontend(
                engine,
                tus,
                &seg_lens,
                &starts,
                &tu_offsets,
                total_bytes,
                options,
            ) {
                Ok(wave) => {
                    let mut stats = lock_ignoring_poison(&self.stats);
                    stats.waves += 1;
                    stats.vulkan_waves += 1;
                    stats.elements_scanned += n_flat as u64;
                    stats.vulkan_scan_time += wave.report.compute_time;
                    return Ok(wave);
                }
                Err(e) => {
                    let mut stats = lock_ignoring_poison(&self.stats);
                    stats.vulkan_fallbacks += 1;
                    stats.last_vulkan_error = Some(e);
                }
            }
        }

        // Deterministic multi-threaded CPU fallback producing bit-identical outputs.
        let wall_t0 = Instant::now();
        let compute_t0 = Instant::now();
        let mut states_slab = WaveSlab {
            backing: Some(Backing::Host(self.byte_pool.acquire_host(n_flat))),
            len: n_flat,
            pool: Arc::clone(&self.byte_pool),
        };
        let lex_grain = (self.config.cpu_par_min_grain / LEX_PREPASS_GRAIN_DIVISOR).max(1);
        let lex_threads = self.threads_for(n_flat, lex_grain);

        let per_tu: Vec<(TuCodeDyckSummaries, usize)> = if tus.is_empty() {
            Vec::new()
        } else {
            par_fill_segments(
                states_slab.as_mut_slice(),
                &seg_lens,
                lex_threads,
                &|i, seg: &mut [u8]| {
                    let tu = tus[i];
                    let (body, sentinel) = seg.split_at_mut(tu.len());
                    let st = cpu_lex_cpp20_source_states(tu);
                    body.copy_from_slice(&st);
                    if let Some(slot) = sentinel.first_mut() {
                        *slot = lex_state::CODE;
                    }
                    let dyck = cpu_code_only_dyck_summaries(tu, body);
                    let raw_spans = extract_cpp20_raw_string_spans(tu).len();
                    (dyck, raw_spans)
                },
            )
        };

        let mut dyck = Vec::with_capacity(per_tu.len());
        let mut raw_span_count = 0usize;
        for (d, sp) in per_tu {
            dyck.push(d);
            raw_span_count += sp;
        }

        let hash_len = if options.compute_hash_index {
            total_bytes + 1
        } else {
            0
        };
        let hash_threads = self.fill_threads(hash_len);
        let mut hash_slab = if options.compute_hash_index {
            WaveSlab {
                backing: Some(Backing::Host(self.hash_pool.acquire_host(hash_len))),
                len: hash_len,
                pool: Arc::clone(&self.hash_pool),
            }
        } else {
            self.absent_hash_slab()
        };
        if !options.compute_hash_index {
            // Fast mode: no prefix table.
        } else if tus.is_empty() {
            hash_slab.as_mut_slice()[0] = PolyHashEndo64::IDENTITY;
        } else {
            let hash_seg_lens: Vec<usize> = tus
                .iter()
                .enumerate()
                .map(|(i, tu)| tu.len() + usize::from(i == 0))
                .collect();
            par_fill_segments(
                hash_slab.as_mut_slice(),
                &hash_seg_lens,
                hash_threads,
                &|i, segment: &mut [PolyHashEndo64]| {
                    let body = if i == 0 {
                        let (id_slot, rest) = segment.split_at_mut(1);
                        id_slot[0] = PolyHashEndo64::IDENTITY;
                        rest
                    } else {
                        segment
                    };
                    for (slot, &b) in body.iter_mut().zip(tus[i]) {
                        *slot = PolyHashEndo64::from_byte(b);
                    }
                },
            );
            cpu_par_inclusive_scan_in_place(hash_slab.as_mut_slice(), hash_threads);
        }

        let compute_time = compute_t0.elapsed();
        let wall_time = wall_t0.elapsed();
        {
            let mut stats = lock_ignoring_poison(&self.stats);
            stats.waves += 1;
            stats.cpu_waves += 1;
            stats.elements_scanned += n_flat as u64;
            stats.cpu_scan_time += compute_time;
        }

        let hashes = MultiTuHashIndex {
            prefixes: hash_slab,
            tu_offsets,
            report: WaveReport {
                backend: WaveBackend::Cpu,
                flat_elements: hash_len,
                scan_dispatches: 0,
                scan_time: compute_time,
            },
        };

        Ok(FusedMultiTuFrontendWave {
            states: states_slab,
            tu_starts: starts[..tus.len()].to_vec(),
            tu_lens: tus.iter().map(|tu| tu.len()).collect(),
            dyck,
            hashes,
            report: FusedWaveReport {
                backend: WaveBackend::Cpu,
                total_source_bytes: total_bytes,
                flat_elements: n_flat,
                raw_string_spans: raw_span_count,
                queue_submits: 0,
                unified_buffer_allocations: 0,
                unified_buffer_reuses: 0,
                compute_time,
                wall_time,
            },
        })
    }
}

impl core::fmt::Debug for AdaptiveWaveEngine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AdaptiveWaveEngine")
            .field("backend", &self.describe())
            .field("config", &self.config)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_segments_covers_every_segment_in_order() {
        for parts in 1..9usize {
            for weights in [
                vec![],
                vec![0],
                vec![5],
                vec![0, 0, 0],
                vec![1, 1, 1, 1, 1, 1, 1],
                vec![100, 1, 1, 1, 100, 0, 3],
                vec![0, 0, 9, 0, 0],
            ] {
                let ranges = partition_segments(&weights, parts);
                assert!(ranges.len() <= parts.max(1));
                let mut next = 0usize;
                for range in &ranges {
                    assert_eq!(range.start, next);
                    assert!(range.end > range.start);
                    next = range.end;
                }
                assert_eq!(next, weights.len());
            }
        }
    }

    #[test]
    fn par_fill_segments_hands_out_each_segment_exactly_once() {
        let seg_lens = [3usize, 0, 5, 1, 0, 7, 2];
        let total: usize = seg_lens.iter().sum();
        for threads in 1..6usize {
            let mut flat = vec![usize::MAX; total];
            let seen = par_fill_segments(&mut flat, &seg_lens, threads, &|i, seg: &mut [usize]| {
                seg.fill(i);
                (i, seg.len())
            });
            let expected: Vec<(usize, usize)> = seg_lens.iter().copied().enumerate().collect();
            assert_eq!(seen, expected);
            let mut want = Vec::new();
            for (i, &len) in seg_lens.iter().enumerate() {
                want.extend(std::iter::repeat_n(i, len));
            }
            assert_eq!(flat, want);
        }
    }

    #[test]
    fn pool_serves_best_fit_and_drops_the_smallest_beyond_the_cap() {
        let pool = SlabPool::<PolyHashEndo64>::new(2);
        let small = pool.acquire_host(10);
        let big = pool.acquire_host(5_000);
        assert_eq!(small.len(), MIN_HOST_POOL_ELEMS);
        assert_eq!(big.len(), 8_192);
        pool.release(Backing::Host(small));
        pool.release(Backing::Host(big));
        // Best fit: the small request must not take the big buffer.
        assert_eq!(pool.acquire_host(10).len(), MIN_HOST_POOL_ELEMS);
        assert_eq!(pool.acquire_host(2_000).len(), 8_192);
        for needed in [10usize, 5_000, 40_000] {
            let buf = pool.acquire_host(needed);
            pool.release(Backing::Host(buf));
        }
        let kept: Vec<usize> = lock_ignoring_poison(&pool.host).iter().map(Vec::len).collect();
        assert_eq!(kept.len(), 2);
        assert!(!kept.contains(&MIN_HOST_POOL_ELEMS));
    }
}

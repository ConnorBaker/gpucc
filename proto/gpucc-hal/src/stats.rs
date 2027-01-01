//! Lock-free routing counters: which monoid was scanned how often, how large, and where it ran.

use crate::codec::Kernel;
use gpucc_algebra::{
    AffineAlign, BicyclicDyck, DyckMonoid, EulerMonoid, LexEndo16, LivenessTransfer, MinAnsvKey,
    Opposite, PolyHashEndo64, ProductBicyclic,
};
use std::any::TypeId;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The monoid types compiler passes hand to a `ComputeBackend`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MonoidClass {
    /// Pass 1's packed `gpucc_algebra::LexEndo16`.
    LexEndo16,
    /// Zero-copy `gpucc_algebra::AffineAlign`, Pass 4 struct/section layout.
    AffineAlign,
    /// Zero-copy `gpucc_algebra::BicyclicDyck`.
    Bicyclic,
    /// `gpucc_algebra::ProductBicyclic`, Pass 2 per-family delimiter depths.
    ProductBicyclic,
    /// Zero-copy `gpucc_algebra::PolyHashEndo64`, 64-bit polynomial rolling hash.
    PolyHashEndo64,
    /// `gpucc_algebra::EulerMonoid`, Pass 4 Euler-tour depth and subtree size.
    EulerMonoid,
    /// `gpucc_algebra::DyckMonoid`, Pass 2 tagged delimiter validation. No GPU kernel.
    DyckMonoid,
    /// `gpucc_algebra::LivenessTransfer`, Pass 5 block summaries. No GPU kernel.
    LivenessTransfer,
    /// `Opposite<LivenessTransfer>`, Pass 5 backward suffix scans. No GPU kernel.
    OppositeLivenessTransfer,
    /// `gpucc_algebra::MinAnsvKey`. No GPU kernel.
    MinAnsvKey,
    /// Any `FlaggedMonoid<M>` (segmented scans). No GPU kernel.
    Flagged,
    /// Any other `Opposite<M>`. No GPU kernel.
    Opposite,
    /// Anything else. No GPU kernel.
    Other,
}

impl MonoidClass {
    pub const COUNT: usize = 13;
    pub const ALL: [Self; Self::COUNT] = [
        Self::LexEndo16,
        Self::AffineAlign,
        Self::Bicyclic,
        Self::ProductBicyclic,
        Self::PolyHashEndo64,
        Self::EulerMonoid,
        Self::DyckMonoid,
        Self::LivenessTransfer,
        Self::OppositeLivenessTransfer,
        Self::MinAnsvKey,
        Self::Flagged,
        Self::Opposite,
        Self::Other,
    ];

    /// Classify canonical monoids by `TypeId`. Only statistics use the name fallback for
    /// frontend-local types and generic wrappers; kernel dispatch always requires an exact type.
    pub fn of<M: 'static>() -> Self {
        let id = TypeId::of::<M>();
        if id == TypeId::of::<LexEndo16>() {
            Self::LexEndo16
        } else if id == TypeId::of::<AffineAlign>() {
            Self::AffineAlign
        } else if id == TypeId::of::<BicyclicDyck>() {
            Self::Bicyclic
        } else if id == TypeId::of::<ProductBicyclic>() {
            Self::ProductBicyclic
        } else if id == TypeId::of::<PolyHashEndo64>() {
            Self::PolyHashEndo64
        } else if id == TypeId::of::<EulerMonoid>() {
            Self::EulerMonoid
        } else if id == TypeId::of::<DyckMonoid>() {
            Self::DyckMonoid
        } else if id == TypeId::of::<LivenessTransfer>() {
            Self::LivenessTransfer
        } else if id == TypeId::of::<Opposite<LivenessTransfer>>() {
            Self::OppositeLivenessTransfer
        } else if id == TypeId::of::<MinAnsvKey>() {
            Self::MinAnsvKey
        } else {
            Self::from_type_name(std::any::type_name::<M>())
        }
    }

    pub fn from_type_name(name: &str) -> Self {
        match name {
            "gpucc_algebra::lex::LexEndo16"
            | "gpucc_algebra::LexEndo16"
            | "gpucc_vk::monoid::LexEndo16" => Self::LexEndo16,
            "gpucc_algebra::layout::AffineAlign"
            | "gpucc_algebra::AffineAlign"
            | "gpucc_ir::layout_euler::AffineAlign" => Self::AffineAlign,
            "gpucc_algebra::dyck::BicyclicDyck"
            | "gpucc_algebra::BicyclicDyck"
            | "gpucc_ir::dyck::Bicyclic" => Self::Bicyclic,
            "gpucc_algebra::dyck::ProductBicyclic"
            | "gpucc_algebra::ProductBicyclic"
            | "gpucc_ir::dyck::ProductBicyclic" => Self::ProductBicyclic,
            "gpucc_algebra::hash::PolyHashEndo64"
            | "gpucc_algebra::PolyHashEndo64"
            | "gpucc_vk::monoid::PolyHashEndo64" => Self::PolyHashEndo64,
            "gpucc_algebra::layout::EulerMonoid"
            | "gpucc_algebra::EulerMonoid"
            | "gpucc_ir::layout_euler::EulerMonoid" => Self::EulerMonoid,
            "gpucc_algebra::dyck::DyckMonoid"
            | "gpucc_algebra::DyckMonoid"
            | "gpucc_fe::dyck::DyckMonoid"
            | "gpucc_ir::dyck::DyckMonoid" => Self::DyckMonoid,
            "gpucc_algebra::liveness::LivenessTransfer"
            | "gpucc_algebra::LivenessTransfer"
            | "gpucc_ir::liveness::LivenessTransfer" => Self::LivenessTransfer,
            "gpucc_algebra::ansv::MinAnsvKey"
            | "gpucc_algebra::MinAnsvKey"
            | "gpucc_fe::expr_ansv::MinAnsvKey"
            | "gpucc_ir::expr_ansv::MinAnsvKey" => Self::MinAnsvKey,
            "gpucc_ir::algebra::Opposite<gpucc_ir::liveness::LivenessTransfer>"
            | "gpucc_algebra::Opposite<gpucc_algebra::liveness::LivenessTransfer>" => {
                Self::OppositeLivenessTransfer
            }
            other
                if other.starts_with("gpucc_ir::algebra::FlaggedMonoid<")
                    || other.starts_with("gpucc_algebra::FlaggedMonoid<") =>
            {
                Self::Flagged
            }
            other
                if other.starts_with("gpucc_ir::algebra::Opposite<")
                    || other.starts_with("gpucc_algebra::Opposite<") =>
            {
                Self::Opposite
            }
            _ => Self::Other,
        }
    }

    /// The gpucc-vk kernel this monoid's scans can run on, if any.
    pub const fn kernel(self) -> Option<Kernel> {
        match self {
            Self::LexEndo16 => Some(Kernel::LexEndo16),
            Self::AffineAlign => Some(Kernel::AffineAlign),
            Self::Bicyclic | Self::ProductBicyclic => Some(Kernel::BicyclicDyck),
            Self::PolyHashEndo64 | Self::EulerMonoid => Some(Kernel::PolyHashEndo64),
            Self::DyckMonoid
            | Self::LivenessTransfer
            | Self::OppositeLivenessTransfer
            | Self::MinAnsvKey
            | Self::Flagged
            | Self::Opposite
            | Self::Other => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::LexEndo16 => "algebra::LexEndo16",
            Self::AffineAlign => "layout_euler::AffineAlign",
            Self::Bicyclic => "dyck::Bicyclic",
            Self::ProductBicyclic => "dyck::ProductBicyclic",
            Self::PolyHashEndo64 => "algebra::PolyHashEndo64",
            Self::EulerMonoid => "layout_euler::EulerMonoid",
            Self::DyckMonoid => "dyck::DyckMonoid",
            Self::LivenessTransfer => "liveness::LivenessTransfer",
            Self::OppositeLivenessTransfer => "Opposite<LivenessTransfer>",
            Self::MinAnsvKey => "expr_ansv::MinAnsvKey",
            Self::Flagged => "FlaggedMonoid<_>",
            Self::Opposite => "Opposite<_>",
            Self::Other => "(other)",
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

/// Where one scan or reduction ran, and why.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Route {
    Gpu,
    CpuBelowGrain,
    CpuNoKernel,
    CpuOpaqueType,
    CpuNoDevice,
    CpuOutsideDomain,
    CpuGpuError,
    CpuReduce,
}

impl Route {
    pub const COUNT: usize = 8;
    pub const ALL: [Self; Self::COUNT] = [
        Self::Gpu,
        Self::CpuBelowGrain,
        Self::CpuNoKernel,
        Self::CpuOpaqueType,
        Self::CpuNoDevice,
        Self::CpuOutsideDomain,
        Self::CpuGpuError,
        Self::CpuReduce,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Gpu => "gpu",
            Self::CpuBelowGrain => "cpu:below-grain",
            Self::CpuNoKernel => "cpu:no-kernel",
            Self::CpuOpaqueType => "cpu:opaque-type",
            Self::CpuNoDevice => "cpu:no-device",
            Self::CpuOutsideDomain => "cpu:outside-domain",
            Self::CpuGpuError => "cpu:gpu-error",
            Self::CpuReduce => "cpu:reduce",
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

#[derive(Default)]
struct ClassCounters {
    calls: [AtomicU64; Route::COUNT],
    elements: [AtomicU64; Route::COUNT],
    max_len: AtomicU64,
}

/// Live counters shared by every clone of a `HybridBackend`.
#[derive(Default)]
pub struct BackendStats {
    classes: [ClassCounters; MonoidClass::COUNT],
    parallel_map_calls: AtomicU64,
    parallel_map_elements: AtomicU64,
    compile_batches: AtomicU64,
    compile_items: AtomicU64,
    unified_buffer_allocations: AtomicU64,
    unified_buffer_reuses: AtomicU64,
    fused_waves: AtomicU64,
    fused_gpu_waves: AtomicU64,
    fused_lex_dyck_waves: AtomicU64,
    fused_source_bytes: AtomicU64,
    gpu_encode_nanos: AtomicU64,
    gpu_scan_nanos: AtomicU64,
    gpu_decode_nanos: AtomicU64,
    last_gpu_error: Mutex<Option<String>>,
}

fn nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

impl BackendStats {
    pub(crate) fn record(&self, class: MonoidClass, route: Route, elements: usize) {
        let counters = &self.classes[class.index()];
        counters.calls[route.index()].fetch_add(1, Ordering::Relaxed);
        counters.elements[route.index()].fetch_add(elements as u64, Ordering::Relaxed);
        counters.max_len.fetch_max(elements as u64, Ordering::Relaxed);
    }

    pub(crate) fn record_parallel_map(&self, elements: usize) {
        self.parallel_map_calls.fetch_add(1, Ordering::Relaxed);
        self.parallel_map_elements
            .fetch_add(elements as u64, Ordering::Relaxed);
    }

    pub(crate) fn record_compile_batch(&self, items: usize) {
        self.compile_batches.fetch_add(1, Ordering::Relaxed);
        self.compile_items.fetch_add(items as u64, Ordering::Relaxed);
    }

    pub(crate) fn record_buffer(&self, reused: bool) {
        let counter = if reused {
            &self.unified_buffer_reuses
        } else {
            &self.unified_buffer_allocations
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_fused_wave(
        &self,
        on_gpu: bool,
        lex_dyck_only: bool,
        source_bytes: usize,
        allocs: u32,
        reuses: u32,
    ) {
        self.fused_waves.fetch_add(1, Ordering::Relaxed);
        if on_gpu {
            self.fused_gpu_waves.fetch_add(1, Ordering::Relaxed);
        }
        if lex_dyck_only {
            self.fused_lex_dyck_waves.fetch_add(1, Ordering::Relaxed);
        }
        self.fused_source_bytes
            .fetch_add(source_bytes as u64, Ordering::Relaxed);
        if allocs > 0 {
            self.unified_buffer_allocations
                .fetch_add(u64::from(allocs), Ordering::Relaxed);
        }
        if reuses > 0 {
            self.unified_buffer_reuses
                .fetch_add(u64::from(reuses), Ordering::Relaxed);
        }
    }

    pub(crate) fn record_gpu_times(&self, encode: Duration, scan: Duration, decode: Duration) {
        self.gpu_encode_nanos.fetch_add(nanos(encode), Ordering::Relaxed);
        self.gpu_scan_nanos.fetch_add(nanos(scan), Ordering::Relaxed);
        self.gpu_decode_nanos.fetch_add(nanos(decode), Ordering::Relaxed);
    }

    pub(crate) fn record_gpu_error(&self, error: String) {
        *self
            .last_gpu_error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(error);
    }

    pub(crate) fn reset(&self) {
        for class in &self.classes {
            for counter in class.calls.iter().chain(&class.elements) {
                counter.store(0, Ordering::Relaxed);
            }
            class.max_len.store(0, Ordering::Relaxed);
        }
        for counter in [
            &self.parallel_map_calls,
            &self.parallel_map_elements,
            &self.compile_batches,
            &self.compile_items,
            &self.unified_buffer_allocations,
            &self.unified_buffer_reuses,
            &self.fused_waves,
            &self.fused_gpu_waves,
            &self.fused_lex_dyck_waves,
            &self.fused_source_bytes,
            &self.gpu_encode_nanos,
            &self.gpu_scan_nanos,
            &self.gpu_decode_nanos,
        ] {
            counter.store(0, Ordering::Relaxed);
        }
        *self
            .last_gpu_error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    }

    pub fn snapshot(&self) -> BackendStatsSnapshot {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        let mut classes = [ClassStats::default(); MonoidClass::COUNT];
        for (out, counters) in classes.iter_mut().zip(&self.classes) {
            for route in Route::ALL {
                out.calls[route.index()] = load(&counters.calls[route.index()]);
                out.elements[route.index()] = load(&counters.elements[route.index()]);
            }
            out.max_len = load(&counters.max_len);
        }
        BackendStatsSnapshot {
            classes,
            parallel_map_calls: load(&self.parallel_map_calls),
            parallel_map_elements: load(&self.parallel_map_elements),
            compile_batches: load(&self.compile_batches),
            compile_items: load(&self.compile_items),
            unified_buffer_allocations: load(&self.unified_buffer_allocations),
            unified_buffer_reuses: load(&self.unified_buffer_reuses),
            fused_waves: load(&self.fused_waves),
            fused_gpu_waves: load(&self.fused_gpu_waves),
            fused_lex_dyck_waves: load(&self.fused_lex_dyck_waves),
            fused_source_bytes: load(&self.fused_source_bytes),
            gpu_encode_time: Duration::from_nanos(load(&self.gpu_encode_nanos)),
            gpu_scan_time: Duration::from_nanos(load(&self.gpu_scan_nanos)),
            gpu_decode_time: Duration::from_nanos(load(&self.gpu_decode_nanos)),
            last_gpu_error: self
                .last_gpu_error
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone(),
        }
    }
}

/// Counters of one monoid class.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ClassStats {
    calls: [u64; Route::COUNT],
    elements: [u64; Route::COUNT],
    pub max_len: u64,
}

impl ClassStats {
    pub fn calls(&self, route: Route) -> u64 {
        self.calls[route.index()]
    }

    pub fn elements(&self, route: Route) -> u64 {
        self.elements[route.index()]
    }

    pub fn total_calls(&self) -> u64 {
        self.calls.iter().sum()
    }

    pub fn total_elements(&self) -> u64 {
        self.elements.iter().sum()
    }
}

/// A point-in-time copy of [`BackendStats`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BackendStatsSnapshot {
    classes: [ClassStats; MonoidClass::COUNT],
    pub parallel_map_calls: u64,
    pub parallel_map_elements: u64,
    pub compile_batches: u64,
    pub compile_items: u64,
    pub unified_buffer_allocations: u64,
    pub unified_buffer_reuses: u64,
    pub fused_waves: u64,
    pub fused_gpu_waves: u64,
    pub fused_lex_dyck_waves: u64,
    pub fused_source_bytes: u64,
    pub gpu_encode_time: Duration,
    pub gpu_scan_time: Duration,
    pub gpu_decode_time: Duration,
    pub last_gpu_error: Option<String>,
}

impl BackendStatsSnapshot {
    pub fn class(&self, class: MonoidClass) -> &ClassStats {
        &self.classes[class.index()]
    }

    pub fn calls(&self, route: Route) -> u64 {
        self.classes.iter().map(|class| class.calls(route)).sum()
    }

    pub fn elements(&self, route: Route) -> u64 {
        self.classes.iter().map(|class| class.elements(route)).sum()
    }

    pub fn gpu_scans(&self) -> u64 {
        self.calls(Route::Gpu)
    }

    pub fn gpu_elements(&self) -> u64 {
        self.elements(Route::Gpu)
    }

    pub fn cpu_no_kernel_scans(&self) -> u64 {
        self.calls(Route::CpuNoKernel)
    }

    pub fn cpu_opaque_type_scans(&self) -> u64 {
        self.calls(Route::CpuOpaqueType)
    }

    pub fn cpu_calls(&self) -> u64 {
        Route::ALL
            .iter()
            .filter(|&&route| route != Route::Gpu)
            .map(|&route| self.calls(route))
            .sum()
    }

    pub fn total_calls(&self) -> u64 {
        self.classes.iter().map(ClassStats::total_calls).sum()
    }
}

impl core::fmt::Display for BackendStatsSnapshot {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(
            f,
            "{:<28} {:<14} {:<19} {:>9} {:>12} {:>10}",
            "monoid", "kernel", "route", "calls", "elements", "max len"
        )?;
        for class in MonoidClass::ALL {
            let stats = self.class(class);
            for route in Route::ALL {
                if stats.calls(route) == 0 {
                    continue;
                }
                writeln!(
                    f,
                    "{:<28} {:<14} {:<19} {:>9} {:>12} {:>10}",
                    class.label(),
                    class.kernel().map_or("-", Kernel::label),
                    route.label(),
                    stats.calls(route),
                    stats.elements(route),
                    stats.max_len,
                )?;
            }
        }
        writeln!(
            f,
            "scans+reductions: {} on Vulkan ({} elements), {} on CPU; parallel_map: {} calls / {} \
             elements; compile batches: {} ({} items)",
            self.gpu_scans(),
            self.gpu_elements(),
            self.cpu_calls(),
            self.parallel_map_calls,
            self.parallel_map_elements,
            self.compile_batches,
            self.compile_items,
        )?;
        write!(
            f,
            "UnifiedBuffer allocations={} reuses={}; GPU path time: encode {:.3} ms, scan {:.3} \
             ms, decode {:.3} ms",
            self.unified_buffer_allocations,
            self.unified_buffer_reuses,
            self.gpu_encode_time.as_secs_f64() * 1e3,
            self.gpu_scan_time.as_secs_f64() * 1e3,
            self.gpu_decode_time.as_secs_f64() * 1e3,
        )?;
        if let Some(error) = &self.last_gpu_error {
            write!(f, "\nlast Vulkan error: {error}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_and_route_indices_match_their_tables() {
        for (i, class) in MonoidClass::ALL.iter().enumerate() {
            assert_eq!(class.index(), i);
        }
        for (i, route) in Route::ALL.iter().enumerate() {
            assert_eq!(route.index(), i);
        }
    }

    #[test]
    fn cpu_only_frontend_monoids_share_their_statistics_classes() {
        assert_eq!(MonoidClass::of::<DyckMonoid>(), MonoidClass::DyckMonoid);
        assert_eq!(MonoidClass::of::<MinAnsvKey>(), MonoidClass::MinAnsvKey);
        for name in [
            std::any::type_name::<DyckMonoid>(),
            "gpucc_fe::dyck::DyckMonoid",
            "gpucc_ir::dyck::DyckMonoid",
        ] {
            assert_eq!(MonoidClass::from_type_name(name), MonoidClass::DyckMonoid);
        }
        for name in [
            std::any::type_name::<MinAnsvKey>(),
            "gpucc_fe::expr_ansv::MinAnsvKey",
            "gpucc_ir::expr_ansv::MinAnsvKey",
        ] {
            assert_eq!(MonoidClass::from_type_name(name), MonoidClass::MinAnsvKey);
        }
    }

    #[test]
    fn record_snapshot_and_reset() {
        let stats = BackendStats::default();
        stats.record(MonoidClass::LexEndo16, Route::Gpu, 100);
        stats.record(MonoidClass::LexEndo16, Route::Gpu, 40);
        stats.record(MonoidClass::DyckMonoid, Route::CpuNoKernel, 7);
        stats.record_buffer(false);
        stats.record_buffer(true);
        stats.record_gpu_error("boom".to_string());
        let snap = stats.snapshot();
        assert_eq!(snap.gpu_scans(), 2);
        assert_eq!(snap.gpu_elements(), 140);
        assert_eq!(snap.class(MonoidClass::LexEndo16).max_len, 100);
        assert_eq!(snap.cpu_no_kernel_scans(), 1);
        assert_eq!(snap.cpu_calls(), 1);
        assert_eq!(snap.total_calls(), 3);
        assert_eq!(
            (snap.unified_buffer_allocations, snap.unified_buffer_reuses),
            (1, 1)
        );
        assert_eq!(snap.last_gpu_error.as_deref(), Some("boom"));
        let text = snap.to_string();
        assert!(
            text.contains("algebra::LexEndo16") && text.contains("cpu:no-kernel"),
            "{text}"
        );
        stats.reset();
        assert_eq!(stats.snapshot(), BackendStatsSnapshot::default());
    }
}

#![forbid(unsafe_code)]
//! `gpucc-hal`: hybrid CPU / Vulkan 1.4 compute backend for gpucc-ir's algebraic passes
//! and zero-copy unified-memory multi-TU frontend fusion.
//!
//! [`HybridBackend`] implements `gpucc_ir::algebra::ComputeBackend` with direct `TypeId` GPU
//! dispatch on top of one shared `gpucc_vk::wave_batch::AdaptiveWaveEngine` (one Vulkan instance,
//! device and pipeline set, zero-copy `UnifiedBuffer` slabs) with
//! `gpucc_ir::algebra::ParallelCpuBackend` as the deterministic fallback, and exposes the
//! single-submit zero-copy multi-TU frontend pipeline via
//! [`HybridBackend::fused_frontend_multi_tu_wave`]. [`select_backend`] picks Vulkan or CPU for the
//! process.
//!
//! - [`codec`]: exact converters between gpucc-ir's monoids and gpucc-vk's kernel monoids.
//! - [`backend`]: the backend, its configuration, fused multi-TU wave execution and selection logic.
//! - [`stats`]: per-monoid routing counters ([`BackendStats`]).

pub mod backend;
pub mod codec;
pub mod stats;

pub use backend::{
    DEFAULT_CODEC_PAR_GRAIN, GrainPolicy, GrainTable, HalConfig, HybridBackend, SelectionEnv,
    VulkanBackend, select_backend, select_backend_with,
};
pub use codec::{Kernel, KernelDispatch, KernelMonoid, ProductLayout, SumTally};
pub use stats::{BackendStats, BackendStatsSnapshot, ClassStats, MonoidClass, Route};

/// Device selection and fused multi-TU wave vocabulary, re-exported from gpucc-vk.
pub use gpucc_vk::device::DeviceKind;
pub use gpucc_vk::engine::FusedFrontendOptions;
pub use gpucc_vk::wave_batch::{
    FusedMultiTuFrontendWave, FusedWaveReport, MultiTuHashIndex, TuCodeDyckSummaries,
    TuDyckSummary, WaveBackend, WaveDevicePreference,
};

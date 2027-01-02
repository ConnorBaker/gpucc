#![forbid(unsafe_code)]
//! `gpucc-hal`: hybrid CPU / Vulkan 1.4 compute backend for algebraic compiler passes
//! and single-submit multi-TU frontend fusion on UMA and discrete GPUs.
//!
//! [`HybridBackend`] implements [`gpucc_algebra::ComputeBackend`] with direct `TypeId` GPU
//! dispatch on top of one shared `gpucc_vk::wave_batch::AdaptiveWaveEngine` (one Vulkan instance,
//! device and pipeline set, cached `UnifiedBuffer` slabs) with
//! [`gpucc_algebra::ParallelCpuBackend`] as the deterministic fallback, and exposes the
//! single-submit multi-TU frontend pipeline via
//! [`HybridBackend::fused_frontend_multi_tu_wave`]. [`select_backend`] picks Vulkan or CPU for the
//! process. For resident source, [`HybridBackend::gpu_parse_frontend_wave_zero_copy`]
//! submits tokenization, delimiter matching and ANSV construction in one wave.
//! [`HybridBackend::gpu_parse_frontend_wave`] accepts ordinary byte slices and
//! performs one bulk upload. Both return the same dense [`ParseWave`] columns.
//! [`HybridBackend::gpu_link_elf64_wave`] accepts flat [`LinkInput`] columns and
//! returns resolved symbols, section layout, image bytes and diagnostics.
//! [`HybridBackend::gpu_mir_dataflow_wave`] solves MIR known bits and liveness
//! and returns folded instructions and dead flags in the same submission.
//!
//! - [`codec`]: dispatch and embeddings from gpucc-algebra monoids into gpucc-vk kernels.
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

pub use gpucc_vk::{
    GpuExprNode, GpuMinAnsvKey, GpuToken, MemoryTransport, MemoryTransportPolicy, ParseBuffer,
    ParseReport, ParseTu, ParseWave, UnifiedBuffer, token_kind,
};

/// Flat ELF64 RELA wave descriptors, output columns and reference backend.
pub use gpucc_vk::{
    EM_AARCH64, EM_X86_64, LINK_NONE, LinkDiagnostic, LinkError, LinkInput, LinkRank, LinkReloc,
    LinkReport, LinkRow, LinkSection, LinkSymbol, LinkWave, ResolvedSymbol, SectionLayout,
    WaveBuffer, cpu_link_elf64_wave,
};

/// Flat 64-vreg MIR dataflow ABI, output columns and CPU reference.
pub use gpucc_vk::{
    MIR_ENTRY, MIR_NONE, MirDataflowWave, MirKnownBits, MirLive64, MirWaveBlock, MirWaveInput,
    MirWaveInst, MirWaveReport, cpu_mir_dataflow_wave,
};

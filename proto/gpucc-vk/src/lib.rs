//! `gpucc-vk` — Zero-Dependency Vulkan 1.4 Core Compute HAL + Direct Binary SPIR-V 1.6 Emitter.
//!
//! Requires Vulkan 1.4 (`maintenance5` inline shader modules + `synchronization2` `vkCmdPipelineBarrier2`
//! + `PhysicalStorageBuffer64` + `PushConstant`) and accelerates all four core algebraic compiler/linker
//! monoids (`LexEndo16`, `AffineAlign`, `BicyclicDyck`, `PolyHashEndo64`) over zero-copy `UnifiedBuffer<T>`.

pub mod device;
pub mod engine;
pub mod ffi;
pub mod monoid;
pub mod spirv_emit;
pub mod spirv_fused_tile;
pub mod wave_batch;

pub use engine::{
    BdaBuffer, BdaPod, BufferMemoryRole, FUSED_TILE_WORDS_PER_THREAD,
    FUSED_TILE_WORDS_PER_THREAD_WITH_HASH, FusedFrontendOptions, GpuMonoid, ScanMonoid,
    UnifiedBuffer, VulkanComputeEngine,
};
pub use monoid::{AffineAlign, BicyclicDyck, LexEndo16, Monoid, PolyHashEndo64};
pub use wave_batch::{
    FusedMultiTuFrontendWave, FusedWaveReport, MultiTuHashIndex, TuCodeDyckSummaries,
    TuDyckSummary, WaveBackend,
};

//! `gpucc-vk` — Vulkan 1.4 Core Compute HAL (`ash`) + Direct Binary SPIR-V 1.6 Emitter.
//!
//! Requires Vulkan 1.4 (`maintenance5` inline shader modules + `synchronization2` `vkCmdPipelineBarrier2`
//! + `PhysicalStorageBuffer64` + `PushConstant`) and accelerates core algebraic compiler/linker
//! monoids (`LexEndo16`, `AffineAlign`, `BicyclicDyck`, `ProductBicyclic`, `EulerMonoid`, `PolyHashEndo64`) plus the register-coarsened
//! tile-summary multi-TU fused frontend and resident token/delimiter/ANSV pipeline.

pub mod device;
pub mod engine;
pub mod monoid;
mod parse_reference;
pub use parse_reference::cpu_parse_frontend_wave;
pub mod spirv_emit;
pub mod spirv_fused_tile;
pub mod spirv_parse;
pub mod wave_batch;

pub use ash::vk;
pub use device::VK_API_VERSION_1_4;
pub use engine::{
    BdaBuffer, BdaPod, BufferMemoryRole, FUSED_TILE_WORDS_PER_THREAD,
    FUSED_TILE_WORDS_PER_THREAD_WITH_HASH, FusedFrontendOptions, GpuMonoid, MemoryTransport,
    MemoryTransportPolicy, ScanMonoid, TransportStats, UnifiedBuffer, VulkanComputeEngine,
};
pub use monoid::{
    AffineAlign, Bicyclic, BicyclicDyck, CondDirectiveOp, CondLevelState, CondMaskMonoid,
    CopyMonoid, EulerMonoid, LexEndo16, LivenessGenKill, Monoid, PolyHashEndo64, ProductBicyclic,
};
pub use wave_batch::{
    FusedMultiTuFrontendWave, FusedWaveReport, MultiTuHashIndex, TuCodeDyckSummaries,
    TuDyckSummary, WaveBackend,
};

pub use engine::parse::{ParseBuffer, ParseReport, ParseTu, ParseWave};
pub use gpucc_algebra::frontend::MinAnsvKey;
pub use gpucc_algebra::{GpuExprNode, GpuMinAnsvKey, GpuToken, token_kind};

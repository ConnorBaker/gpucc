//! `gpucc-vk` — Portable Vulkan 1.4 Compute HAL + Direct Binary SPIR-V 1.6 Emitter Prototype.
//!
//! Validates RFC-0001 §2.2–2.3 and §3.1/§3.4 on live Vulkan 1.4 ICDs (NVIDIA GB10 Blackwell GPU
//! and Mesa `lavapipe` CPU Vulkan) with zero external crate dependencies (`std` + runtime `dlopen`).

pub mod device;
pub mod engine;
pub mod ffi;
pub mod monoid;
pub mod spirv_emit;

pub use engine::{
    BdaBuffer, BdaPod, BufferMemoryRole, ScanMonoid, UnifiedBuffer, VulkanComputeEngine,
};

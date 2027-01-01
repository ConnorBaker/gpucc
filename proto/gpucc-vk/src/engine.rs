//! Zero-Descriptor Vulkan 1.4 `PhysicalStorageBuffer64` Compute Execution Engine
//! & Explicit Zero-Copy Unified Memory API (`UnifiedBuffer<T>`).
//!
//! Vulkan 1.4 Core Architecture & Soundness Invariants:
//!   - Strict `VK_API_VERSION_1_4` minimum with `maintenance5` inline `VkShaderModuleCreateInfo`
//!     (zero `VkShaderModule` handle lifecycle) and `synchronization2` (`vkCmdPipelineBarrier2`).
//!   - Generic `GpuMonoid: Monoid + BdaPod` trait dispatch unifying all 4 algebraic monoids
//!     (`LexEndo16`, `AffineAlign`, `BicyclicDyck`, `PolyHashEndo64`) across staged and zero-copy scans.
//!   - `DeviceCore` owns `VkDevice` + `Arc<VulkanInstance>` so `VkDevice` always outlives every
//!     `BdaBuffer` / `UnifiedBuffer<T>` and `VkInstance`/`libvulkan.so.1` always outlives `VkDevice`.
//!   - `UnifiedBuffer<T>` owns an invariant-initialized (`T::SAFE_INIT`), cache-coherent `HOST_CACHED`
//!     unified allocation enabling safe `Deref<Target = [T]>` / `DerefMut` CPU access and zero-`memcpy` GPU prefix scans.

use crate::device::{PhysicalDeviceProbe, VulkanInstance};
use crate::ffi::*;
use crate::monoid::{
    AffineAlign, BicyclicDyck, LexEndo16, Monoid, PolyHashEndo64, lex_cpp20_source_states_with,
};
use crate::spirv_emit::{
    MonoidKind, PushConstantsBda, ScanKernelStage, WORKGROUP_SIZE, emit_monoid_kernel_spirv,
};
use crate::spirv_fused_tile::{
    FUSED_TILE_SIDE_WORDS, FUSED_TU_SIDE_ELEMS, FusedTileConfig, FusedTilePushConstants,
    FusedTileStage, emit_fused_tile_spirv,
};
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::{self, NonNull};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MIN_ARENA_SLAB_BYTES: usize = 256 * 1024;
const SPINE_SUBALLOC_ALIGN: usize = 256;

/// Raw `u32` source words each thread of the fused tile kernels processes in registers for a
/// [`FusedFrontendOptions::LEX_DYCK`] wave (`K = 4 * words` bytes/thread, `256 * K` bytes per
/// workgroup tile). Measured on NVIDIA GB10: `K = 8` beats both `K = 4` and `K = 16`.
pub const FUSED_TILE_WORDS_PER_THREAD: u32 = 2;

/// Words per thread for a [`FusedFrontendOptions::FULL`] wave. That wave is bound by the
/// `16 B`-per-source-byte `PolyHashEndo64` table it writes, and `K = 4` (one 64-byte run of
/// prefixes per thread) measured ~20% faster on NVIDIA GB10 than `K = 8` or `K = 16`.
pub const FUSED_TILE_WORDS_PER_THREAD_WITH_HASH: u32 = 1;

/// Selects which outputs the fused multi-TU frontend wave materialises.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FusedFrontendOptions {
    /// Materialise the per-byte `PolyHashEndo64` prefix table (`16 B` per source byte). Disabling it
    /// leaves only the lexical states and the code-only Dyck summaries.
    pub compute_hash_index: bool,
}

impl FusedFrontendOptions {
    /// Lexical states + Dyck summaries + `PolyHashEndo64` prefix table.
    pub const FULL: Self = Self {
        compute_hash_index: true,
    };
    /// Lexical states + Dyck summaries only.
    pub const LEX_DYCK: Self = Self {
        compute_hash_index: false,
    };

    /// Kernel geometry the engine runs this mode with.
    #[inline]
    pub const fn tile_config(self) -> FusedTileConfig {
        FusedTileConfig::new(
            if self.compute_hash_index {
                FUSED_TILE_WORDS_PER_THREAD_WITH_HASH
            } else {
                FUSED_TILE_WORDS_PER_THREAD
            },
            self.compute_hash_index,
        )
    }
}

impl Default for FusedFrontendOptions {
    #[inline]
    fn default() -> Self {
        Self::FULL
    }
}

/// Marker, safe-initialization, and domain-validation trait for plain-old-data types transferable
/// across host-mapped `BdaBuffer`s and `UnifiedBuffer<T>`s.
///
/// # Safety
/// Implementors must be `#[repr(C)]` / primitive POD types with no pointers, references, padding UB
/// hazards, or rustc validity niches (any initialized byte pattern of size `size_of::<Self>()` must
/// be bit-valid for `Self`; semantic domain invariants such as `AffineAlign`'s power-of-two alignment
/// are preserved by `SAFE_INIT` and checked by `validate_invariants`).
pub unsafe trait BdaPod: Copy + Send + Sync + 'static {
    /// Canonical invariant-preserving initial value written across freshly allocated `UnifiedBuffer<Self>`s.
    const SAFE_INIT: Self;

    /// Validate any type-level domain invariants on elements read back from raw `BdaBuffer` bytes.
    #[inline(always)]
    fn validate_invariants(&self) -> bool {
        true
    }
}

unsafe impl BdaPod for u8 {
    const SAFE_INIT: Self = 0;
}
unsafe impl BdaPod for u32 {
    const SAFE_INIT: Self = 0;
}
unsafe impl BdaPod for u64 {
    const SAFE_INIT: Self = 0;
}
unsafe impl BdaPod for LexEndo16 {
    const SAFE_INIT: Self = Self::IDENTITY;
}
unsafe impl BdaPod for AffineAlign {
    const SAFE_INIT: Self = Self::IDENTITY;

    #[inline(always)]
    fn validate_invariants(&self) -> bool {
        self.align().is_power_of_two() && self.pre_pad() < self.align()
    }
}
unsafe impl BdaPod for BicyclicDyck {
    const SAFE_INIT: Self = Self::IDENTITY;
}
unsafe impl BdaPod for PolyHashEndo64 {
    const SAFE_INIT: Self = Self::IDENTITY;
}

/// Trait binding an algebraic `Monoid + BdaPod` element type to its Vulkan 1.4 SPIR-V 1.6 pipeline family.
pub trait GpuMonoid: Monoid + BdaPod {
    const KIND: MonoidKind;
}

pub use GpuMonoid as ScanMonoid;

impl GpuMonoid for LexEndo16 {
    const KIND: MonoidKind = MonoidKind::LexEndo16;
}
impl GpuMonoid for AffineAlign {
    const KIND: MonoidKind = MonoidKind::AffineAlign;
}
impl GpuMonoid for BicyclicDyck {
    const KIND: MonoidKind = MonoidKind::BicyclicDyck;
}
impl GpuMonoid for PolyHashEndo64 {
    const KIND: MonoidKind = MonoidKind::PolyHashEndo64;
}

/// Memory tiering intent for `BdaBuffer` allocation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BufferMemoryRole {
    /// Host->GPU upload buffer: `HOST_VISIBLE | HOST_COHERENT` (prefers unified/ReBAR `DEVICE_LOCAL`).
    HostUpload,
    /// GPU->Host readback & Zero-Copy `UnifiedBuffer<T>` role: strictly prefers
    /// `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` first, then `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`.
    HostReadback,
    /// Pure GPU-internal scratch/spine buffer: `DEVICE_LOCAL` unmapped (`vkMapMemory` skipped).
    DeviceScratch,
}

// ============================================================================
// Reference-Counted RAII Handle Hierarchy (Zero VkShaderModule Handles!)
// ============================================================================

pub(crate) struct DeviceCore {
    pub(crate) device: VkDevice,
    pub(crate) fns: DeviceFns,
    pub(crate) mem_props: VkPhysicalDeviceMemoryProperties,
    // Declared last so `VkDevice` is destroyed in `DeviceCore::drop` BEFORE `VulkanInstance` drops!
    pub(crate) _instance: Arc<VulkanInstance>,
}

impl Drop for DeviceCore {
    fn drop(&mut self) {
        if self.device != VK_NULL_HANDLE {
            unsafe {
                (self.fns.destroy_device)(self.device, ptr::null());
            }
        }
    }
}

macro_rules! define_owned_vk_handle {
    ($name:ident, $handle_ty:ty, $destroy_fn:ident) => {
        struct $name {
            core: Arc<DeviceCore>,
            handle: $handle_ty,
        }
        impl Drop for $name {
            fn drop(&mut self) {
                if self.handle != VK_NULL_HANDLE {
                    unsafe {
                        (self.core.fns.$destroy_fn)(self.core.device, self.handle, ptr::null());
                    }
                }
            }
        }
    };
}

define_owned_vk_handle!(OwnedPipelineLayout, VkPipelineLayout, destroy_pipeline_layout);
define_owned_vk_handle!(OwnedPipeline, VkPipeline, destroy_pipeline);
define_owned_vk_handle!(OwnedCommandPool, VkCommandPool, destroy_command_pool);
define_owned_vk_handle!(OwnedFence, VkFence, destroy_fence);

struct MonoidPipelines {
    stages: [OwnedPipeline; 3],
}

impl MonoidPipelines {
    #[inline]
    fn handle(&self, stage: ScanKernelStage) -> VkPipeline {
        self.stages[stage as usize].handle
    }
}

/// 64-bit `VkBuffer` backed by `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT` and lifetime-anchored to `Arc<DeviceCore>`.
pub struct BdaBuffer {
    pub(crate) core: Arc<DeviceCore>,
    pub buffer: VkBuffer,
    pub memory: VkDeviceMemory,
    pub dev_addr: VkDeviceAddress,
    mapped: *mut u8,
    pub byte_len: usize,
    pub alloc_bytes: usize,
    pub is_unified_device_local: bool,
    pub is_host_cached: bool,
}

unsafe impl Send for BdaBuffer {}
unsafe impl Sync for BdaBuffer {}

impl BdaBuffer {
    #[inline]
    pub fn is_mapped(&self) -> bool {
        !self.mapped.is_null()
    }

    pub fn write_slice<T: BdaPod>(&mut self, src: &[T]) -> Result<(), String> {
        if self.mapped.is_null() {
            return Err("Cannot write_slice into an unmapped DEVICE_LOCAL scratch BdaBuffer".into());
        }
        let copy_bytes = src
            .len()
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| "write_slice byte length overflow".to_string())?;
        if copy_bytes > self.alloc_bytes {
            return Err(format!(
                "write_slice({copy_bytes} B) exceeds BdaBuffer capacity ({} B)",
                self.alloc_bytes
            ));
        }
        if copy_bytes > 0 {
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), self.mapped, copy_bytes);
            }
        }
        Ok(())
    }

    pub fn read_vec<T: BdaPod>(&self, len: usize) -> Result<Vec<T>, String> {
        if self.mapped.is_null() {
            return Err("Cannot read_vec from an unmapped DEVICE_LOCAL scratch BdaBuffer".into());
        }
        let copy_bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| "read_vec byte length overflow".to_string())?;
        if copy_bytes > self.alloc_bytes {
            return Err(format!(
                "read_vec({copy_bytes} B) exceeds BdaBuffer capacity ({} B)",
                self.alloc_bytes
            ));
        }
        let mut out = Vec::<T>::with_capacity(len);
        if copy_bytes > 0 {
            unsafe {
                ptr::copy_nonoverlapping(self.mapped.cast::<T>(), out.as_mut_ptr(), len);
                out.set_len(len);
            }
            if !out.iter().all(T::validate_invariants) {
                return Err(
                    "BdaBuffer::read_vec encountered element violating BdaPod type invariant"
                        .into(),
                );
            }
        }
        Ok(out)
    }
}

impl Drop for BdaBuffer {
    fn drop(&mut self) {
        unsafe {
            if !self.mapped.is_null() && self.memory != VK_NULL_HANDLE {
                (self.core.fns.unmap_memory)(self.core.device, self.memory);
            }
            if self.buffer != VK_NULL_HANDLE {
                (self.core.fns.destroy_buffer)(self.core.device, self.buffer, ptr::null());
            }
            if self.memory != VK_NULL_HANDLE {
                (self.core.fns.free_memory)(self.core.device, self.memory, ptr::null());
            }
        }
    }
}

// ============================================================================
// Safe Zero-Copy Typed `UnifiedBuffer<T>`
// ============================================================================

/// Typed, host-mapped, cache-coherent `PhysicalStorageBuffer64` slice enabling zero-`memcpy`
/// CPU/GPU execution across all `GpuMonoid` types on unified-memory architectures.
pub struct UnifiedBuffer<T: BdaPod> {
    pub(crate) inner: BdaBuffer,
    len: usize,
    cap: usize,
    _marker: PhantomData<T>,
}

impl<T: BdaPod> UnifiedBuffer<T> {
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }
    #[inline]
    pub fn dev_addr(&self) -> VkDeviceAddress {
        self.inner.dev_addr
    }
    #[inline]
    pub fn is_unified_device_local(&self) -> bool {
        self.inner.is_unified_device_local
    }
    #[inline]
    pub fn is_host_cached(&self) -> bool {
        self.inner.is_host_cached
    }
    #[inline]
    pub fn is_zero_copy_coherent_cached(&self) -> bool {
        self.inner.is_unified_device_local && self.inner.is_host_cached
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.inner.mapped.cast::<T>(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            return unsafe { std::slice::from_raw_parts_mut(NonNull::<T>::dangling().as_ptr(), 0) };
        }
        unsafe { std::slice::from_raw_parts_mut(self.inner.mapped.cast::<T>(), self.len) }
    }
}

impl<T: BdaPod> AsRef<[T]> for UnifiedBuffer<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: BdaPod> AsMut<[T]> for UnifiedBuffer<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: BdaPod> Deref for UnifiedBuffer<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: BdaPod> DerefMut for UnifiedBuffer<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

#[derive(Copy, Clone, Debug)]
struct SpineLevelAddrs {
    sums_addr: VkDeviceAddress,
    exc_addr: VkDeviceAddress,
    g: u32,
}

struct ExecutionContext {
    queue: VkQueue,
    _cmd_pool: OwnedCommandPool,
    cmd_buf: VkCommandBuffer,
    fence: OwnedFence,
    upload_arena: Option<BdaBuffer>,
    readback_arena: Option<BdaBuffer>,
    spine_arena: Option<BdaBuffer>,
    fused_arena: Option<BdaBuffer>,
}

/// The three fused tile pipelines of one [`FusedFrontendOptions`] mode.
struct FusedTilePipelines {
    cfg: FusedTileConfig,
    reduce: OwnedPipeline,
    propagate: OwnedPipeline,
    finalize: OwnedPipeline,
}

/// Compute 2D workgroup dispatch dimensions `(groups_x, groups_y)` respecting `maxComputeWorkGroupCount`.
pub fn compute_dispatch_grid_2d(
    total_groups: u32,
    max_wg_count: [u32; 3],
) -> Result<(u32, u32), String> {
    if total_groups == 0 {
        return Ok((0, 0));
    }
    let max_x = max_wg_count[0].max(1);
    let max_y = max_wg_count[1].max(1);
    if total_groups <= max_x {
        return Ok((total_groups, 1));
    }
    let groups_y = total_groups.div_ceil(max_x);
    if groups_y > max_y {
        return Err(format!(
            "Requested {total_groups} workgroups exceeds 2D device grid limit ({max_x} x {max_y})"
        ));
    }
    let groups_x = if max_x.checked_mul(groups_y).is_some() {
        max_x
    } else {
        total_groups.div_ceil(groups_y)
    };
    if groups_x.checked_mul(groups_y).is_none() {
        return Err(format!(
            "2D workgroup grid ({groups_x} x {groups_y}) exceeds u32 flat_wgid domain"
        ));
    }
    Ok((groups_x, groups_y))
}

pub struct VulkanComputeEngine {
    pub probe: PhysicalDeviceProbe,
    exec: Mutex<ExecutionContext>,
    pipelines: [MonoidPipelines; 4],
    pipeline_layout: OwnedPipelineLayout,
    /// Indexed by `FusedFrontendOptions::compute_hash_index as usize`.
    fused_tile: [FusedTilePipelines; 2],
    fused_pipeline_layout: OwnedPipelineLayout,
    core: Arc<DeviceCore>,
}

impl VulkanComputeEngine {
    pub fn new(inst: &Arc<VulkanInstance>, probe: &PhysicalDeviceProbe) -> Result<Self, String> {
        if probe.api_version < VK_API_VERSION_1_4 {
            return Err(format!(
                "Device '{}' supports Vulkan {}, but gpucc-vk requires Vulkan >= 1.4",
                probe.device_name,
                probe.api_version_string()
            ));
        }
        let qf_idx = probe.compute_queue_family.ok_or_else(|| {
            format!(
                "Device '{}' exposes no VK_QUEUE_COMPUTE_BIT queue family",
                probe.device_name
            )
        })?;
        for (ok, feat_name) in [
            (probe.shader_int64, "shaderInt64"),
            (probe.buffer_device_address, "bufferDeviceAddress"),
            (probe.synchronization2, "synchronization2"),
            (probe.maintenance4, "maintenance4"),
            (probe.maintenance5, "maintenance5"),
        ] {
            if !ok {
                return Err(format!(
                    "Device '{}' missing required Vulkan 1.4 feature `{feat_name}`",
                    probe.device_name
                ));
            }
        }
        let min_pc = std::mem::size_of::<PushConstantsBda>()
            .max(std::mem::size_of::<FusedTilePushConstants>()) as u32;
        if probe.max_push_constants_size < min_pc {
            return Err(format!(
                "Device '{}' maxPushConstantsSize ({}) < {}",
                probe.device_name,
                probe.max_push_constants_size,
                min_pc
            ));
        }

        let core = unsafe {
            let mut mem_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
            (inst.fns.get_physical_device_memory_properties)(probe.handle, &mut mem_props);

            let priority: f32 = 1.0;
            let q_info = VkDeviceQueueCreateInfo {
                sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                queueFamilyIndex: qf_idx,
                queueCount: 1,
                pQueuePriorities: &priority,
            };

            let mut vk14_enable = VkPhysicalDeviceVulkan14Features {
                maintenance5: VK_TRUE,
                ..VkPhysicalDeviceVulkan14Features::default()
            };
            let mut vk13_enable = VkPhysicalDeviceVulkan13Features {
                pNext: (&mut vk14_enable as *mut VkPhysicalDeviceVulkan14Features).cast(),
                synchronization2: VK_TRUE,
                maintenance4: VK_TRUE,
                ..VkPhysicalDeviceVulkan13Features::default()
            };
            let mut vk12_enable = VkPhysicalDeviceVulkan12Features {
                pNext: (&mut vk13_enable as *mut VkPhysicalDeviceVulkan13Features).cast(),
                bufferDeviceAddress: VK_TRUE,
                ..VkPhysicalDeviceVulkan12Features::default()
            };
            let mut feats2 = VkPhysicalDeviceFeatures2 {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                pNext: (&mut vk12_enable as *mut VkPhysicalDeviceVulkan12Features).cast(),
                features: VkPhysicalDeviceFeatures {
                    shaderInt64: VK_TRUE,
                    ..VkPhysicalDeviceFeatures::default()
                },
            };

            let dev_create = VkDeviceCreateInfo {
                sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                pNext: (&mut feats2 as *mut VkPhysicalDeviceFeatures2).cast(),
                flags: 0,
                queueCreateInfoCount: 1,
                pQueueCreateInfos: &q_info,
                enabledLayerCount: 0,
                ppEnabledLayerNames: ptr::null(),
                enabledExtensionCount: 0,
                ppEnabledExtensionNames: ptr::null(),
                pEnabledFeatures: ptr::null(),
            };

            let mut device: VkDevice = VK_NULL_HANDLE;
            let rc = (inst.fns.create_device)(probe.handle, &dev_create, ptr::null(), &mut device);
            if rc != VK_SUCCESS || device == VK_NULL_HANDLE {
                return Err(format!(
                    "vkCreateDevice on '{}' failed: VkResult={rc}",
                    probe.device_name
                ));
            }

            let fns = match DeviceFns::load(&inst.fns, device) {
                Ok(f) => f,
                Err(e) => {
                    if let Ok(destroy_dev) = inst
                        .loader
                        .load_instance_fn::<PFN_vkDestroyDevice>(inst.instance, c"vkDestroyDevice")
                    {
                        destroy_dev(device, ptr::null());
                    }
                    return Err(e);
                }
            };

            Arc::new(DeviceCore {
                device,
                fns,
                mem_props,
                _instance: Arc::clone(inst),
            })
        };

        unsafe {
            let mut queue: VkQueue = VK_NULL_HANDLE;
            (core.fns.get_device_queue)(core.device, qf_idx, 0, &mut queue);

            let pc_range = VkPushConstantRange {
                stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
                offset: 0,
                size: std::mem::size_of::<PushConstantsBda>() as u32,
            };
            let pl_info = VkPipelineLayoutCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                setLayoutCount: 0,
                pSetLayouts: ptr::null(),
                pushConstantRangeCount: 1,
                pPushConstantRanges: &pc_range,
            };
            let mut raw_layout: VkPipelineLayout = VK_NULL_HANDLE;
            let rc = (core.fns.create_pipeline_layout)(
                core.device,
                &pl_info,
                ptr::null(),
                &mut raw_layout,
            );
            if rc != VK_SUCCESS || raw_layout == VK_NULL_HANDLE {
                return Err(format!("vkCreatePipelineLayout failed: {rc}"));
            }
            let pipeline_layout = OwnedPipelineLayout {
                core: Arc::clone(&core),
                handle: raw_layout,
            };

            let pipelines = [
                Self::compile_monoid_pipelines(&core, pipeline_layout.handle, MonoidKind::LexEndo16)?,
                Self::compile_monoid_pipelines(&core, pipeline_layout.handle, MonoidKind::AffineAlign)?,
                Self::compile_monoid_pipelines(&core, pipeline_layout.handle, MonoidKind::BicyclicDyck)?,
                Self::compile_monoid_pipelines(&core, pipeline_layout.handle, MonoidKind::PolyHashEndo64)?,
            ];

            let fused_pc_range = VkPushConstantRange {
                stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
                offset: 0,
                size: std::mem::size_of::<FusedTilePushConstants>() as u32,
            };
            let fused_pl_info = VkPipelineLayoutCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                setLayoutCount: 0,
                pSetLayouts: ptr::null(),
                pushConstantRangeCount: 1,
                pPushConstantRanges: &fused_pc_range,
            };
            let mut raw_fused_layout: VkPipelineLayout = VK_NULL_HANDLE;
            let rc = (core.fns.create_pipeline_layout)(
                core.device,
                &fused_pl_info,
                ptr::null(),
                &mut raw_fused_layout,
            );
            if rc != VK_SUCCESS || raw_fused_layout == VK_NULL_HANDLE {
                return Err(format!("vkCreatePipelineLayout(fused) failed: {rc}"));
            }
            let fused_pipeline_layout = OwnedPipelineLayout {
                core: Arc::clone(&core),
                handle: raw_fused_layout,
            };

            let fused_tile = [
                Self::compile_fused_tile_pipelines(
                    &core,
                    fused_pipeline_layout.handle,
                    FusedFrontendOptions::LEX_DYCK.tile_config(),
                )?,
                Self::compile_fused_tile_pipelines(
                    &core,
                    fused_pipeline_layout.handle,
                    FusedFrontendOptions::FULL.tile_config(),
                )?,
            ];

            let pool_info = VkCommandPoolCreateInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                pNext: ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queueFamilyIndex: qf_idx,
            };
            let mut raw_pool: VkCommandPool = VK_NULL_HANDLE;
            let rc =
                (core.fns.create_command_pool)(core.device, &pool_info, ptr::null(), &mut raw_pool);
            if rc != VK_SUCCESS || raw_pool == VK_NULL_HANDLE {
                return Err(format!("vkCreateCommandPool failed: {rc}"));
            }
            let cmd_pool = OwnedCommandPool {
                core: Arc::clone(&core),
                handle: raw_pool,
            };

            let cb_alloc = VkCommandBufferAllocateInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                pNext: ptr::null(),
                commandPool: cmd_pool.handle,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                commandBufferCount: 1,
            };
            let mut cmd_buf: VkCommandBuffer = VK_NULL_HANDLE;
            let rc = (core.fns.allocate_command_buffers)(core.device, &cb_alloc, &mut cmd_buf);
            if rc != VK_SUCCESS || cmd_buf == VK_NULL_HANDLE {
                return Err(format!("vkAllocateCommandBuffers failed: {rc}"));
            }

            let fence_info = VkFenceCreateInfo {
                sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
            };
            let mut raw_fence: VkFence = VK_NULL_HANDLE;
            let rc = (core.fns.create_fence)(core.device, &fence_info, ptr::null(), &mut raw_fence);
            if rc != VK_SUCCESS || raw_fence == VK_NULL_HANDLE {
                return Err(format!("vkCreateFence failed: {rc}"));
            }

            Ok(Self {
                probe: probe.clone(),
                exec: Mutex::new(ExecutionContext {
                    queue,
                    _cmd_pool: cmd_pool,
                    cmd_buf,
                    fence: OwnedFence {
                        core: Arc::clone(&core),
                        handle: raw_fence,
                    },
                    upload_arena: None,
                    readback_arena: None,
                    spine_arena: None,
                    fused_arena: None,
                }),
                pipelines,
                pipeline_layout,
                fused_tile,
                fused_pipeline_layout,
                core,
            })
        }
    }

    /// Compile a compute pipeline via Vulkan 1.4 `maintenance5` inline `VkShaderModuleCreateInfo`
    /// (`stage.module = VK_NULL_HANDLE` — zero `VkShaderModule` handle creation or cleanup!).
    unsafe fn compile_spirv_words_pipeline(
        core: &Arc<DeviceCore>,
        layout: VkPipelineLayout,
        words: &[u32],
        label: &str,
    ) -> Result<OwnedPipeline, String> {
        let sm_info = VkShaderModuleCreateInfo {
            sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            codeSize: words.len() * 4,
            pCode: words.as_ptr(),
        };
        let cp_info = VkComputePipelineCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                pNext: (&sm_info as *const VkShaderModuleCreateInfo).cast(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: VK_NULL_HANDLE,
                pName: c"main".as_ptr(),
                pSpecializationInfo: ptr::null(),
            },
            layout,
            basePipelineHandle: VK_NULL_HANDLE,
            basePipelineIndex: -1,
        };
        let mut raw_pipe: VkPipeline = VK_NULL_HANDLE;
        let rc = unsafe {
            (core.fns.create_compute_pipelines)(
                core.device,
                VK_NULL_HANDLE,
                1,
                &cp_info,
                ptr::null(),
                &mut raw_pipe,
            )
        };
        if rc != VK_SUCCESS || raw_pipe == VK_NULL_HANDLE {
            return Err(format!("vkCreateComputePipelines({label}) failed: {rc}"));
        }
        Ok(OwnedPipeline {
            core: Arc::clone(core),
            handle: raw_pipe,
        })
    }

    unsafe fn compile_fused_tile_pipelines(
        core: &Arc<DeviceCore>,
        layout: VkPipelineLayout,
        cfg: FusedTileConfig,
    ) -> Result<FusedTilePipelines, String> {
        let compile = |stage: FusedTileStage| -> Result<OwnedPipeline, String> {
            let words = emit_fused_tile_spirv(stage, cfg);
            let label = format!("FusedTile::{stage:?}({cfg:?})");
            unsafe { Self::compile_spirv_words_pipeline(core, layout, &words, &label) }
        };
        Ok(FusedTilePipelines {
            cfg,
            reduce: compile(FusedTileStage::TileReduce)?,
            propagate: compile(FusedTileStage::TilePropagate)?,
            finalize: compile(FusedTileStage::Finalize)?,
        })
    }

    unsafe fn compile_stage_pipeline(
        core: &Arc<DeviceCore>,
        layout: VkPipelineLayout,
        kind: MonoidKind,
        stage: ScanKernelStage,
    ) -> Result<OwnedPipeline, String> {
        let words = emit_monoid_kernel_spirv(kind, stage);
        let label = format!("{kind:?}, {stage:?}");
        unsafe { Self::compile_spirv_words_pipeline(core, layout, &words, &label) }
    }

    unsafe fn compile_monoid_pipelines(
        core: &Arc<DeviceCore>,
        layout: VkPipelineLayout,
        kind: MonoidKind,
    ) -> Result<MonoidPipelines, String> {
        unsafe {
            Ok(MonoidPipelines {
                stages: [
                    Self::compile_stage_pipeline(core, layout, kind, ScanKernelStage::ScanBlock)?,
                    Self::compile_stage_pipeline(core, layout, kind, ScanKernelStage::ExtractSpine)?,
                    Self::compile_stage_pipeline(core, layout, kind, ScanKernelStage::PropagateSpine)?,
                ],
            })
        }
    }

    fn ranked_memory_candidates(
        core: &DeviceCore,
        type_bits: u32,
        role: BufferMemoryRole,
    ) -> Vec<(u32, bool, bool, bool)> {
        let count = core.mem_props.memoryTypeCount as usize;
        let dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        let hv_hc = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

        let tiers: &[u32] = match role {
            BufferMemoryRole::HostReadback => {
                &[dl | hv_hc | cached, hv_hc | cached, dl | hv_hc, hv_hc]
            }
            BufferMemoryRole::HostUpload => {
                &[dl | hv_hc | cached, dl | hv_hc, hv_hc | cached, hv_hc]
            }
            BufferMemoryRole::DeviceScratch => &[dl, hv_hc | cached, hv_hc, 0],
        };

        let should_map = !matches!(role, BufferMemoryRole::DeviceScratch);
        let mut out = Vec::new();
        for &req in tiers {
            for i in 0..count {
                let idx = i as u32;
                if (type_bits & (1u32 << i)) == 0 {
                    continue;
                }
                let flags = core.mem_props.memoryTypes[i].propertyFlags;
                if (flags & req) == req && !out.iter().any(|&(seen, _, _, _)| seen == idx) {
                    let is_unified = (flags & (dl | hv_hc)) == (dl | hv_hc);
                    let is_cached = (flags & cached) != 0;
                    out.push((idx, is_unified, is_cached, should_map));
                }
            }
        }
        out
    }

    pub fn alloc_bda_buffer(&self, byte_len: usize) -> Result<BdaBuffer, String> {
        Self::alloc_bda_buffer_on_core(
            &self.core,
            byte_len,
            MIN_ARENA_SLAB_BYTES,
            BufferMemoryRole::HostReadback,
        )
    }

    pub fn alloc_bda_buffer_with_role(
        &self,
        byte_len: usize,
        role: BufferMemoryRole,
    ) -> Result<BdaBuffer, String> {
        Self::alloc_bda_buffer_on_core(&self.core, byte_len, MIN_ARENA_SLAB_BYTES, role)
    }

    /// Allocate an invariant-initialized (`T::SAFE_INIT`), cache-coherent `UnifiedBuffer<T>` of `len` elements.
    pub fn alloc_unified_buffer<T: BdaPod>(&self, len: usize) -> Result<UnifiedBuffer<T>, String> {
        let elem_size = std::mem::size_of::<T>();
        assert!(
            elem_size > 0 && std::mem::align_of::<T>() <= 256,
            "UnifiedBuffer<T> requires non-ZST BdaPod type with align <= 256"
        );
        let byte_len = len
            .checked_mul(elem_size)
            .ok_or_else(|| "alloc_unified_buffer byte length overflow".to_string())?;

        let inner = Self::alloc_bda_buffer_on_core(
            &self.core,
            byte_len,
            MIN_ARENA_SLAB_BYTES,
            BufferMemoryRole::HostReadback,
        )?;
        if !(inner.mapped as usize).is_multiple_of(std::mem::align_of::<T>()) {
            return Err(format!(
                "vkMapMemory pointer {:p} is not aligned to {}",
                inner.mapped,
                std::mem::align_of::<T>()
            ));
        }
        if len > 0 {
            unsafe {
                let slots = std::slice::from_raw_parts_mut(
                    inner.mapped.cast::<std::mem::MaybeUninit<T>>(),
                    len,
                );
                slots.fill(std::mem::MaybeUninit::new(T::SAFE_INIT));
            }
        }
        Ok(UnifiedBuffer {
            cap: inner.alloc_bytes / elem_size,
            inner,
            len,
            _marker: PhantomData,
        })
    }

    fn alloc_bda_buffer_on_core(
        core: &Arc<DeviceCore>,
        byte_len: usize,
        min_floor: usize,
        role: BufferMemoryRole,
    ) -> Result<BdaBuffer, String> {
        let alloc_bytes = byte_len.max(min_floor).next_multiple_of(256);
        unsafe {
            let buf_info = VkBufferCreateInfo {
                sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                size: alloc_bytes as u64,
                usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                    | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                sharingMode: VK_SHARING_MODE_EXCLUSIVE,
                queueFamilyIndexCount: 0,
                pQueueFamilyIndices: ptr::null(),
            };
            let mut buffer: VkBuffer = VK_NULL_HANDLE;
            let rc = (core.fns.create_buffer)(core.device, &buf_info, ptr::null(), &mut buffer);
            if rc != VK_SUCCESS || buffer == VK_NULL_HANDLE {
                return Err(format!("vkCreateBuffer({alloc_bytes}) failed: {rc}"));
            }

            let mut mem_req: VkMemoryRequirements = std::mem::zeroed();
            (core.fns.get_buffer_memory_requirements)(core.device, buffer, &mut mem_req);

            let candidates = Self::ranked_memory_candidates(core, mem_req.memoryTypeBits, role);
            if candidates.is_empty() {
                (core.fns.destroy_buffer)(core.device, buffer, ptr::null());
                return Err(format!(
                    "No compatible memory type for role {role:?} (mask=0x{:08x})",
                    mem_req.memoryTypeBits
                ));
            }

            let alloc_flags = VkMemoryAllocateFlagsInfo {
                sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
                pNext: ptr::null(),
                flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
                deviceMask: 0,
            };

            let mut chosen = None;
            let mut last_rc = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            for (mem_type_idx, is_unified, is_cached, should_map) in candidates {
                let alloc_info = VkMemoryAllocateInfo {
                    sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    pNext: (&alloc_flags as *const VkMemoryAllocateFlagsInfo).cast(),
                    allocationSize: mem_req.size.max(alloc_bytes as u64),
                    memoryTypeIndex: mem_type_idx,
                };
                let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
                let rc =
                    (core.fns.allocate_memory)(core.device, &alloc_info, ptr::null(), &mut memory);
                if rc == VK_SUCCESS && memory != VK_NULL_HANDLE {
                    chosen = Some((memory, is_unified, is_cached, should_map));
                    break;
                }
                last_rc = rc;
            }

            let Some((memory, is_unified, is_cached, should_map)) = chosen else {
                (core.fns.destroy_buffer)(core.device, buffer, ptr::null());
                return Err(format!(
                    "vkAllocateMemory({alloc_bytes} B, {role:?}) exhausted all tiers (last VkResult={last_rc})"
                ));
            };

            let rc = (core.fns.bind_buffer_memory)(core.device, buffer, memory, 0);
            if rc != VK_SUCCESS {
                (core.fns.destroy_buffer)(core.device, buffer, ptr::null());
                (core.fns.free_memory)(core.device, memory, ptr::null());
                return Err(format!("vkBindBufferMemory failed: {rc}"));
            }

            let mapped = if should_map {
                let mut mapped_void: *mut c_void = ptr::null_mut();
                let rc = (core.fns.map_memory)(
                    core.device,
                    memory,
                    0,
                    VK_WHOLE_SIZE,
                    0,
                    &mut mapped_void,
                );
                if rc != VK_SUCCESS || mapped_void.is_null() {
                    (core.fns.destroy_buffer)(core.device, buffer, ptr::null());
                    (core.fns.free_memory)(core.device, memory, ptr::null());
                    return Err(format!("vkMapMemory failed: {rc}"));
                }
                let ptr_u8 = mapped_void.cast::<u8>();
                ptr::write_bytes(ptr_u8, 0, alloc_bytes);
                ptr_u8
            } else {
                ptr::null_mut()
            };

            let addr_info = VkBufferDeviceAddressInfo {
                sType: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                pNext: ptr::null(),
                buffer,
            };
            let dev_addr = (core.fns.get_buffer_device_address)(core.device, &addr_info);
            if dev_addr == 0 || (dev_addr & 0xF) != 0 {
                if !mapped.is_null() {
                    (core.fns.unmap_memory)(core.device, memory);
                }
                (core.fns.destroy_buffer)(core.device, buffer, ptr::null());
                (core.fns.free_memory)(core.device, memory, ptr::null());
                return Err(format!(
                    "Invalid or unaligned VkDeviceAddress returned: 0x{dev_addr:016x}"
                ));
            }

            Ok(BdaBuffer {
                core: Arc::clone(core),
                buffer,
                memory,
                dev_addr,
                mapped,
                byte_len,
                alloc_bytes,
                is_unified_device_local: is_unified,
                is_host_cached: is_cached,
            })
        }
    }

    fn ensure_arena_capacity<'a>(
        core: &Arc<DeviceCore>,
        slot: &'a mut Option<BdaBuffer>,
        required_bytes: usize,
        role: BufferMemoryRole,
    ) -> Result<&'a mut BdaBuffer, String> {
        if slot.as_ref().is_none_or(|b| b.alloc_bytes < required_bytes) {
            let target = required_bytes
                .max(MIN_ARENA_SLAB_BYTES)
                .checked_next_power_of_two()
                .unwrap_or(required_bytes.max(MIN_ARENA_SLAB_BYTES));
            *slot = None;
            *slot = Some(Self::alloc_bda_buffer_on_core(
                core,
                target,
                MIN_ARENA_SLAB_BYTES,
                role,
            )?);
        }
        Ok(slot.as_mut().unwrap())
    }

    fn plan_spine_suballocations(
        mut n: u32,
        elem_size: usize,
    ) -> Result<(usize, Vec<(usize, usize, u32)>), String> {
        let mut cursor = 0usize;
        let mut levels = Vec::new();
        while n > WORKGROUP_SIZE {
            let g = n.div_ceil(WORKGROUP_SIZE);
            let level_bytes = (g as usize)
                .checked_mul(elem_size)
                .ok_or_else(|| "spine byte size overflow".to_string())?
                .next_multiple_of(SPINE_SUBALLOC_ALIGN);
            let sums_off = cursor;
            cursor = cursor
                .checked_add(level_bytes)
                .ok_or_else(|| "spine slab offset overflow".to_string())?;
            let exc_off = cursor;
            cursor = cursor
                .checked_add(level_bytes)
                .ok_or_else(|| "spine slab offset overflow".to_string())?;
            levels.push((sums_off, exc_off, g));
            n = g;
        }
        Ok((cursor, levels))
    }

    /// Unified Vulkan 1.4 Core `synchronization2` global memory barrier (`vkCmdPipelineBarrier2`).
    #[inline]
    unsafe fn emit_memory_barrier2(
        &self,
        cmd_buf: VkCommandBuffer,
        src_stage: VkPipelineStageFlags2,
        src_access: VkAccessFlags2,
        dst_stage: VkPipelineStageFlags2,
        dst_access: VkAccessFlags2,
    ) {
        let mb = VkMemoryBarrier2 {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            pNext: ptr::null(),
            srcStageMask: src_stage,
            srcAccessMask: src_access,
            dstStageMask: dst_stage,
            dstAccessMask: dst_access,
        };
        let dep = VkDependencyInfo {
            sType: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            pNext: ptr::null(),
            dependencyFlags: 0,
            memoryBarrierCount: 1,
            pMemoryBarriers: &mb,
            bufferMemoryBarrierCount: 0,
            pBufferMemoryBarriers: ptr::null(),
            imageMemoryBarrierCount: 0,
            pImageMemoryBarriers: ptr::null(),
        };
        unsafe {
            (self.core.fns.cmd_pipeline_barrier2)(cmd_buf, &dep);
        }
    }

    #[inline]
    unsafe fn emit_compute_barrier(&self, cmd_buf: VkCommandBuffer) {
        unsafe {
            self.emit_memory_barrier2(
                cmd_buf,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_READ_BIT
                    | VK_ACCESS_2_SHADER_WRITE_BIT
                    | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
                    | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            );
        }
    }

    unsafe fn emit_dispatch_fused_tile_2d(
        &self,
        cmd_buf: VkCommandBuffer,
        pipeline: VkPipeline,
        mut pc: FusedTilePushConstants,
        total_groups: u32,
    ) -> Result<(), String> {
        let (groups_x, groups_y) =
            compute_dispatch_grid_2d(total_groups, self.probe.max_compute_work_group_count)?;
        pc.stride_x = groups_x;
        unsafe {
            (self.core.fns.cmd_bind_pipeline)(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            (self.core.fns.cmd_push_constants)(
                cmd_buf,
                self.fused_pipeline_layout.handle,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<FusedTilePushConstants>() as u32,
                (&pc as *const FusedTilePushConstants).cast(),
            );
            (self.core.fns.cmd_dispatch)(cmd_buf, groups_x, groups_y, 1);
        }
        Ok(())
    }

    unsafe fn emit_dispatch_push_2d(
        &self,
        cmd_buf: VkCommandBuffer,
        pipeline: VkPipeline,
        in_ptr: u64,
        out_ptr: u64,
        n: u32,
        aux: u32,
        total_groups: u32,
    ) -> Result<(), String> {
        let (groups_x, groups_y) =
            compute_dispatch_grid_2d(total_groups, self.probe.max_compute_work_group_count)?;
        let pc = PushConstantsBda {
            in_ptr,
            out_ptr,
            n,
            aux,
            stride_x: groups_x,
            _pad: 0,
        };
        unsafe {
            (self.core.fns.cmd_bind_pipeline)(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            (self.core.fns.cmd_push_constants)(
                cmd_buf,
                self.pipeline_layout.handle,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<PushConstantsBda>() as u32,
                (&pc as *const PushConstantsBda).cast(),
            );
            (self.core.fns.cmd_dispatch)(cmd_buf, groups_x, groups_y, 1);
        }
        Ok(())
    }

    unsafe fn record_recursive_scan(
        &self,
        cmd_buf: VkCommandBuffer,
        pipes: &MonoidPipelines,
        in_addr: u64,
        out_addr: u64,
        n: u32,
        exclusive: bool,
        spines: &[SpineLevelAddrs],
    ) -> Result<(), String> {
        let mode_flag = u32::from(exclusive);
        if n <= WORKGROUP_SIZE {
            unsafe {
                self.emit_dispatch_push_2d(
                    cmd_buf,
                    pipes.handle(ScanKernelStage::ScanBlock),
                    in_addr,
                    out_addr,
                    n,
                    mode_flag,
                    1,
                )?;
            }
            return Ok(());
        }

        let sp = spines[0];
        debug_assert_eq!(sp.g, n.div_ceil(WORKGROUP_SIZE));

        unsafe {
            self.emit_dispatch_push_2d(
                cmd_buf,
                pipes.handle(ScanKernelStage::ScanBlock),
                in_addr,
                out_addr,
                n,
                0,
                sp.g,
            )?;
            self.emit_compute_barrier(cmd_buf);

            self.emit_dispatch_push_2d(
                cmd_buf,
                pipes.handle(ScanKernelStage::ExtractSpine),
                out_addr,
                sp.sums_addr,
                n,
                sp.g,
                sp.g.div_ceil(WORKGROUP_SIZE),
            )?;
            self.emit_compute_barrier(cmd_buf);

            self.record_recursive_scan(
                cmd_buf,
                pipes,
                sp.sums_addr,
                sp.exc_addr,
                sp.g,
                true,
                &spines[1..],
            )?;
            self.emit_compute_barrier(cmd_buf);

            self.emit_dispatch_push_2d(
                cmd_buf,
                pipes.handle(ScanKernelStage::PropagateSpine),
                sp.exc_addr,
                out_addr,
                n,
                mode_flag,
                sp.g,
            )?;
        }
        Ok(())
    }

    fn submit_raw_bda_scan_locked(
        &self,
        exec: &mut ExecutionContext,
        kind: MonoidKind,
        elem_size: usize,
        in_addr: VkDeviceAddress,
        out_addr: VkDeviceAddress,
        n: u32,
        exclusive: bool,
        repeats: usize,
    ) -> Result<Duration, String> {
        let (spine_total_bytes, spine_offsets) = Self::plan_spine_suballocations(n, elem_size)?;
        let mut spine_levels = Vec::with_capacity(spine_offsets.len());
        if spine_total_bytes > 0 {
            let base_addr = Self::ensure_arena_capacity(
                &self.core,
                &mut exec.spine_arena,
                spine_total_bytes,
                BufferMemoryRole::DeviceScratch,
            )?
            .dev_addr;
            for (sums_off, exc_off, g) in spine_offsets {
                spine_levels.push(SpineLevelAddrs {
                    sums_addr: base_addr + (sums_off as u64),
                    exc_addr: base_addr + (exc_off as u64),
                    g,
                });
            }
        }

        let pipes = &self.pipelines[kind as usize];
        let cmd_buf = exec.cmd_buf;
        let queue = exec.queue;
        let fence_handle = exec.fence.handle;
        let mut best_elapsed = Duration::MAX;

        unsafe {
            for _ in 0..repeats.max(1) {
                let rc = (self.core.fns.reset_command_buffer)(cmd_buf, 0);
                if rc != VK_SUCCESS {
                    return Err(format!("vkResetCommandBuffer failed: {rc}"));
                }
                let begin_info = VkCommandBufferBeginInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    pNext: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    pInheritanceInfo: ptr::null(),
                };
                let rc = (self.core.fns.begin_command_buffer)(cmd_buf, &begin_info);
                if rc != VK_SUCCESS {
                    return Err(format!("vkBeginCommandBuffer failed: {rc}"));
                }

                self.emit_memory_barrier2(
                    cmd_buf,
                    VK_PIPELINE_STAGE_2_HOST_BIT,
                    VK_ACCESS_2_HOST_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                );

                self.record_recursive_scan(
                    cmd_buf,
                    pipes,
                    in_addr,
                    out_addr,
                    n,
                    exclusive,
                    &spine_levels,
                )?;

                self.emit_memory_barrier2(
                    cmd_buf,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_HOST_BIT,
                    VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT,
                );

                let rc = (self.core.fns.end_command_buffer)(cmd_buf);
                if rc != VK_SUCCESS {
                    return Err(format!("vkEndCommandBuffer failed: {rc}"));
                }
                let rc = (self.core.fns.reset_fences)(self.core.device, 1, &fence_handle);
                if rc != VK_SUCCESS {
                    return Err(format!("vkResetFences failed: {rc}"));
                }

                let submit = VkSubmitInfo {
                    sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    pNext: ptr::null(),
                    waitSemaphoreCount: 0,
                    pWaitSemaphores: ptr::null(),
                    pWaitDstStageMask: ptr::null(),
                    commandBufferCount: 1,
                    pCommandBuffers: &cmd_buf,
                    signalSemaphoreCount: 0,
                    pSignalSemaphores: ptr::null(),
                };

                let t0 = Instant::now();
                let rc = (self.core.fns.queue_submit)(queue, 1, &submit, fence_handle);
                if rc != VK_SUCCESS {
                    return Err(format!("vkQueueSubmit failed: {rc}"));
                }
                let rc = (self.core.fns.wait_for_fences)(
                    self.core.device,
                    1,
                    &fence_handle,
                    VK_TRUE,
                    u64::MAX,
                );
                let elapsed = t0.elapsed();
                if rc != VK_SUCCESS {
                    return Err(format!("vkWaitForFences failed: {rc}"));
                }
                best_elapsed = best_elapsed.min(elapsed);
            }
        }
        Ok(best_elapsed)
    }

    fn execute_zero_copy_pair<M: GpuMonoid>(
        &self,
        input: &UnifiedBuffer<M>,
        output: &mut UnifiedBuffer<M>,
        exclusive: bool,
        repeats: usize,
    ) -> Result<Duration, String> {
        if !Arc::ptr_eq(&input.inner.core, &self.core)
            || !Arc::ptr_eq(&output.inner.core, &self.core)
        {
            return Err(
                "UnifiedBuffer belongs to a different VkDevice / VulkanComputeEngine".to_string(),
            );
        }
        if output.len() < input.len() {
            return Err(format!(
                "Output UnifiedBuffer length ({}) < input length ({})",
                output.len(),
                input.len()
            ));
        }
        if input.is_empty() {
            return Ok(Duration::ZERO);
        }
        let n = u32::try_from(input.len())
            .map_err(|_| format!("Input length {} exceeds u32::MAX", input.len()))?;

        let mut exec = self
            .exec
            .lock()
            .map_err(|_| "ExecutionContext mutex poisoned".to_string())?;

        self.submit_raw_bda_scan_locked(
            &mut exec,
            M::KIND,
            std::mem::size_of::<M>(),
            input.dev_addr(),
            output.dev_addr(),
            n,
            exclusive,
            repeats,
        )
    }

    fn execute_zero_copy_in_place<M: GpuMonoid>(
        &self,
        buf: &mut UnifiedBuffer<M>,
        len: usize,
        exclusive: bool,
    ) -> Result<Duration, String> {
        if !Arc::ptr_eq(&buf.inner.core, &self.core) {
            return Err(
                "UnifiedBuffer belongs to a different VkDevice / VulkanComputeEngine".to_string(),
            );
        }
        if len > buf.len() {
            return Err(format!(
                "In-place scan length ({len}) exceeds UnifiedBuffer length ({})",
                buf.len()
            ));
        }
        if len == 0 {
            return Ok(Duration::ZERO);
        }
        let n = u32::try_from(len)
            .map_err(|_| format!("In-place scan length {len} exceeds u32::MAX"))?;

        let mut exec = self
            .exec
            .lock()
            .map_err(|_| "ExecutionContext mutex poisoned".to_string())?;

        let addr = buf.dev_addr();
        self.submit_raw_bda_scan_locked(
            &mut exec,
            M::KIND,
            std::mem::size_of::<M>(),
            addr,
            addr,
            n,
            exclusive,
            1,
        )
    }

    /// Zero-copy out-of-place inclusive prefix scan directly over `UnifiedBuffer<M>` (0 host `memcpy`s).
    pub fn scan_inclusive_zero_copy<M: GpuMonoid>(
        &self,
        input: &UnifiedBuffer<M>,
        output: &mut UnifiedBuffer<M>,
    ) -> Result<Duration, String> {
        self.execute_zero_copy_pair(input, output, false, 1)
    }

    /// Zero-copy out-of-place exclusive prefix scan directly over `UnifiedBuffer<M>` (0 host `memcpy`s).
    pub fn scan_exclusive_zero_copy<M: GpuMonoid>(
        &self,
        input: &UnifiedBuffer<M>,
        output: &mut UnifiedBuffer<M>,
    ) -> Result<Duration, String> {
        self.execute_zero_copy_pair(input, output, true, 1)
    }

    /// Multi-iteration benchmark helper for out-of-place zero-copy `UnifiedBuffer<M>` scans.
    pub fn bench_zero_copy<M: GpuMonoid>(
        &self,
        input: &UnifiedBuffer<M>,
        output: &mut UnifiedBuffer<M>,
        exclusive: bool,
        repeats: usize,
    ) -> Result<Duration, String> {
        self.execute_zero_copy_pair(input, output, exclusive, repeats)
    }

    /// Zero-copy **in-place** inclusive prefix scan mutating `buf[..len]` directly in unified memory.
    pub fn scan_inclusive_in_place_zero_copy<M: GpuMonoid>(
        &self,
        buf: &mut UnifiedBuffer<M>,
        len: usize,
    ) -> Result<Duration, String> {
        self.execute_zero_copy_in_place(buf, len, false)
    }

    /// Zero-copy **in-place** exclusive prefix scan mutating `buf[..len]` directly in unified memory.
    pub fn scan_exclusive_in_place_zero_copy<M: GpuMonoid>(
        &self,
        buf: &mut UnifiedBuffer<M>,
        len: usize,
    ) -> Result<Duration, String> {
        self.execute_zero_copy_in_place(buf, len, true)
    }

    /// Generic staged prefix scan `&[M] -> Vec<M>` across any `GpuMonoid`.
    pub fn scan_staged<M: GpuMonoid>(
        &self,
        input: &[M],
        exclusive: bool,
        repeats: usize,
    ) -> Result<(Vec<M>, Duration), String> {
        if input.is_empty() {
            return Ok((Vec::new(), Duration::ZERO));
        }
        let n = u32::try_from(input.len())
            .map_err(|_| format!("Input length {} exceeds u32::MAX", input.len()))?;
        let elem_size = std::mem::size_of::<M>();
        let byte_len = input
            .len()
            .checked_mul(elem_size)
            .ok_or_else(|| "scan byte length overflow".to_string())?;

        let mut exec = self
            .exec
            .lock()
            .map_err(|_| "ExecutionContext mutex poisoned".to_string())?;

        let in_addr = {
            let up = Self::ensure_arena_capacity(
                &self.core,
                &mut exec.upload_arena,
                byte_len,
                BufferMemoryRole::HostUpload,
            )?;
            up.write_slice(input)?;
            up.dev_addr
        };
        let out_addr = Self::ensure_arena_capacity(
            &self.core,
            &mut exec.readback_arena,
            byte_len,
            BufferMemoryRole::HostReadback,
        )?
        .dev_addr;

        let best_elapsed = self.submit_raw_bda_scan_locked(
            &mut exec,
            M::KIND,
            elem_size,
            in_addr,
            out_addr,
            n,
            exclusive,
            repeats,
        )?;

        let out = exec
            .readback_arena
            .as_ref()
            .unwrap()
            .read_vec::<M>(input.len())?;
        Ok((out, best_elapsed))
    }

    #[inline]
    pub fn scan_lex_endo16(
        &self,
        input: &[LexEndo16],
        exclusive: bool,
        repeats: usize,
    ) -> Result<(Vec<LexEndo16>, Duration), String> {
        self.scan_staged(input, exclusive, repeats)
    }

    #[inline]
    pub fn scan_affine_align(
        &self,
        input: &[AffineAlign],
        exclusive: bool,
        repeats: usize,
    ) -> Result<(Vec<AffineAlign>, Duration), String> {
        self.scan_staged(input, exclusive, repeats)
    }

    #[inline]
    pub fn scan_bicyclic_dyck(
        &self,
        input: &[BicyclicDyck],
        exclusive: bool,
        repeats: usize,
    ) -> Result<(Vec<BicyclicDyck>, Duration), String> {
        self.scan_staged(input, exclusive, repeats)
    }

    #[inline]
    pub fn scan_poly_hash_endo64(
        &self,
        input: &[PolyHashEndo64],
        exclusive: bool,
        repeats: usize,
    ) -> Result<(Vec<PolyHashEndo64>, Duration), String> {
        self.scan_staged(input, exclusive, repeats)
    }

    /// Execute full ISO C++20 Phase-2 splice + `LexEndo16` Vulkan 1.4 scan + sparse raw-string & `ud-suffix` pass.
    pub fn lex_cpp20_source_states(&self, raw_source: &[u8]) -> Result<Vec<u8>, String> {
        lex_cpp20_source_states_with(raw_source, |endos| {
            let (scanned, _) = self.scan_staged(endos, false, 1)?;
            Ok(scanned)
        })
    }

    /// Maximum total source bytes in a single fused 3-lane `BicyclicDyck` wave (`~512 MiB`):
    /// guarantees `closes <= 8 * total_bytes <= u32::MAX` across all 3 lanes plus TU and lane drains.
    pub const MAX_FUSED_FRONTEND_SOURCE_BYTES: u32 = u32::MAX / 8;

    /// Source bytes one 256-thread workgroup of the fused tile kernels covers in `options` mode.
    #[inline]
    pub fn fused_tile_bytes(&self, options: FusedFrontendOptions) -> u32 {
        self.fused_tile[usize::from(options.compute_hash_index)]
            .cfg
            .tile_bytes()
    }

    /// Execute the entire zero-copy multi-TU frontend pipeline inside **one single `VkCommandBuffer`
    /// submission (`1` `vkQueueSubmit` + `1` `vkWaitForFences`)**, producing lexical states,
    /// code-only Dyck summaries and the `PolyHashEndo64` prefix table.
    ///
    /// No per-byte monoid element ever reaches DRAM; see
    /// [`Self::submit_fused_multi_tu_frontend_zero_copy_with_options`] for the passes.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_fused_multi_tu_frontend_zero_copy(
        &self,
        raw_buf: &UnifiedBuffer<u8>,
        meta_buf: &UnifiedBuffer<u32>,
        states_out: &mut UnifiedBuffer<u8>,
        summaries_out: &mut UnifiedBuffer<u32>,
        hash_out: &mut UnifiedBuffer<PolyHashEndo64>,
        n_flat: u32,
        tu_count: u32,
        total_bytes: u32,
    ) -> Result<Duration, String> {
        self.submit_fused_multi_tu_frontend_zero_copy_with_options(
            raw_buf,
            meta_buf,
            states_out,
            summaries_out,
            Some(hash_out),
            n_flat,
            tu_count,
            total_bytes,
            FusedFrontendOptions::FULL,
        )
    }

    /// [`Self::submit_fused_multi_tu_frontend_zero_copy`] with explicit [`FusedFrontendOptions`].
    ///
    /// `hash_out` must be `Some` exactly when `options.compute_hash_index` is set. The submission
    /// records, with `K` bytes per thread and `256 * K` bytes per tile
    /// ([`FusedFrontendOptions::tile_config`]):
    ///
    /// 1. `FusedTileStage::TileReduce`: each thread maps `K` raw bytes (+ `meta_buf` TU offsets and
    ///    sparse raw-string spans) to `LexEndo16` generators in registers and composes them; the
    ///    workgroup scans its 256 thread elements in shared memory and writes **one** `LexEndo16`
    ///    (and one `PolyHashEndo64`) per tile plus each thread's in-tile exclusive prefix.
    /// 2. Exclusive scans of the `LexEndo16` (and `PolyHashEndo64`) tile spines.
    /// 3. `FusedTileStage::TilePropagate`: recomputes the generators, evaluates the exact lexical
    ///    state of every byte in registers, writes `states_out` once, writes every `hash_out`
    ///    prefix once, and reduces code-only 3-lane `BicyclicDyck` tile summaries + depth maxima.
    /// 4. Exclusive scan of the 3-lane `BicyclicDyck` tile spine.
    /// 5. `FusedTileStage::Finalize`: per-tile depth maxima (one `OpAtomicUMax` per tile and lane)
    ///    and per-TU `(unmatched_closes, unmatched_opens, base_opens)` into `summaries_out`
    ///    (zeroed automatically).
    #[allow(clippy::too_many_arguments)]
    pub fn submit_fused_multi_tu_frontend_zero_copy_with_options(
        &self,
        raw_buf: &UnifiedBuffer<u8>,
        meta_buf: &UnifiedBuffer<u32>,
        states_out: &mut UnifiedBuffer<u8>,
        summaries_out: &mut UnifiedBuffer<u32>,
        mut hash_out: Option<&mut UnifiedBuffer<PolyHashEndo64>>,
        n_flat: u32,
        tu_count: u32,
        total_bytes: u32,
        options: FusedFrontendOptions,
    ) -> Result<Duration, String> {
        let with_hash = options.compute_hash_index;
        if with_hash != hash_out.is_some() {
            return Err(format!(
                "submit_fused_multi_tu_frontend_zero_copy: compute_hash_index={with_hash} but \
                 hash_out is {}",
                if hash_out.is_some() { "Some" } else { "None" }
            ));
        }
        for same_dev in [
            Arc::ptr_eq(&raw_buf.inner.core, &self.core),
            Arc::ptr_eq(&meta_buf.inner.core, &self.core),
            Arc::ptr_eq(&states_out.inner.core, &self.core),
            Arc::ptr_eq(&summaries_out.inner.core, &self.core),
            hash_out
                .as_ref()
                .is_none_or(|h| Arc::ptr_eq(&h.inner.core, &self.core)),
        ] {
            if !same_dev {
                return Err(
                    "UnifiedBuffer belongs to a different VkDevice / VulkanComputeEngine"
                        .to_string(),
                );
            }
        }

        if total_bytes > Self::MAX_FUSED_FRONTEND_SOURCE_BYTES {
            return Err(format!(
                "submit_fused_multi_tu_frontend_zero_copy: total_bytes ({total_bytes}) exceeds \
                 3-lane BicyclicDyck u32 associativity domain ({})",
                Self::MAX_FUSED_FRONTEND_SOURCE_BYTES
            ));
        }

        let n_flat_usize = n_flat as usize;
        let tu_count_usize = tu_count as usize;
        let sum_words_u32 = tu_count
            .checked_mul(12)
            .ok_or_else(|| "tu_count * 12 exceeds u32::MAX".to_string())?;
        let sum_words_needed = sum_words_u32 as usize;
        let hash_len = total_bytes
            .checked_add(1)
            .ok_or_else(|| "total_bytes + 1 exceeds u32::MAX".to_string())?;
        if summaries_out.len() < sum_words_needed {
            return Err(format!(
                "summaries_out UnifiedBuffer length ({}) < required ({sum_words_needed})",
                summaries_out.len()
            ));
        }
        if let Some(hash_out) = hash_out.as_ref()
            && hash_out.len() < (hash_len as usize)
        {
            return Err(format!(
                "hash_out UnifiedBuffer length ({}) < required ({hash_len})",
                hash_out.len()
            ));
        }

        if n_flat == 0 {
            if total_bytes != 0 || tu_count > 1 {
                return Err(format!(
                    "submit_fused_multi_tu_frontend_zero_copy: n_flat == 0 requires total_bytes == 0 \
                     and tu_count <= 1 (got total_bytes={total_bytes}, tu_count={tu_count})"
                ));
            }
            summaries_out.as_mut_slice()[..sum_words_needed].fill(0);
            if let Some(hash_out) = hash_out.as_mut() {
                hash_out.as_mut_slice()[0] = PolyHashEndo64::IDENTITY;
            }
            return Ok(Duration::ZERO);
        }

        if tu_count == 0 {
            return Err(
                "submit_fused_multi_tu_frontend_zero_copy: n_flat > 0 with tu_count == 0".into(),
            );
        }
        let expected_n_flat = total_bytes
            .checked_add(tu_count - 1)
            .ok_or_else(|| "total_bytes + (tu_count - 1) exceeds u32::MAX".to_string())?;
        if n_flat != expected_n_flat {
            return Err(format!(
                "submit_fused_multi_tu_frontend_zero_copy: n_flat ({n_flat}) != total_bytes ({total_bytes}) \
                 + tu_count ({tu_count}) - 1 ({expected_n_flat})"
            ));
        }
        if raw_buf.len() < n_flat_usize || states_out.len() < n_flat_usize {
            return Err(format!(
                "raw_buf ({}) / states_out ({}) shorter than n_flat ({n_flat_usize})",
                raw_buf.len(),
                states_out.len()
            ));
        }
        let min_meta = tu_count_usize
            .checked_add(2)
            .ok_or_else(|| "meta_buf length overflow".to_string())?;
        if meta_buf.len() < min_meta {
            return Err(format!(
                "meta_buf length ({}) < tu_count + 2 ({min_meta})",
                meta_buf.len()
            ));
        }
        let meta_slice = meta_buf.as_slice();
        if meta_slice[0] != 0 || meta_slice[tu_count_usize] != n_flat {
            return Err(format!(
                "meta_buf endpoints ([0]={}, [{tu_count_usize}]={}) must equal (0, {n_flat})",
                meta_slice[0], meta_slice[tu_count_usize]
            ));
        }
        for i in 0..tu_count_usize {
            let cur = meta_slice[i];
            let next = meta_slice[i + 1];
            let ok = if i + 1 < tu_count_usize {
                cur < next
            } else {
                cur <= next
            };
            if !ok {
                return Err(format!(
                    "meta_buf segment starts invalid at TU #{i}: start={cur}, next={next}"
                ));
            }
        }
        let num_raw_spans = meta_slice[tu_count_usize + 1] as usize;
        let full_meta = min_meta
            .checked_add(
                num_raw_spans
                    .checked_mul(2)
                    .ok_or_else(|| "meta_buf raw-span count overflow".to_string())?,
            )
            .ok_or_else(|| "meta_buf raw-span length overflow".to_string())?;
        if u32::try_from(full_meta).is_err() {
            return Err(format!("meta_buf required length ({full_meta}) exceeds u32::MAX"));
        }
        if meta_buf.len() < full_meta {
            return Err(format!(
                "meta_buf length ({}) < required with raw spans ({full_meta})",
                meta_buf.len()
            ));
        }
        let mut prev_close: Option<u32> = None;
        for s in 0..num_raw_spans {
            let r_open = meta_slice[min_meta + 2 * s];
            let r_close = meta_slice[min_meta + 2 * s + 1];
            if r_open >= r_close || r_close >= n_flat || prev_close.is_some_and(|p| p >= r_open) {
                return Err(format!(
                    "meta_buf raw_span #{s} ({r_open}, {r_close}) out of order or >= n_flat ({n_flat})"
                ));
            }
            prev_close = Some(r_close);
        }

        // Always zero `summaries_out[..sum_words_needed]` prior to the `HOST_WRITE -> COMPUTE`
        // barrier so the `OpAtomicUMax` depth maxima and empty-TU slots never observe stale data
        // from a reused pooled `UnifiedBuffer<u32>`. Prefix slot 0 of the hash table is the
        // identity; the kernels write slots `1..=total_bytes`.
        summaries_out.as_mut_slice()[..sum_words_needed].fill(0);
        if let Some(hash_out) = hash_out.as_mut() {
            hash_out.as_mut_slice()[0] = PolyHashEndo64::IDENTITY;
        }

        // Tile geometry and the one `DeviceScratch` arena holding every tile / TU side slab.
        let pipes = &self.fused_tile[usize::from(with_hash)];
        let n_tiles = n_flat.div_ceil(pipes.cfg.tile_bytes());
        let n_tiles_usize = n_tiles as usize;
        let n_threads = n_tiles_usize
            .checked_mul(WORKGROUP_SIZE as usize)
            .ok_or_else(|| "fused tile thread count overflow".to_string())?;
        let dyck_len = n_tiles
            .checked_mul(3)
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| "3 * n_tiles + 2 exceeds u32::MAX".to_string())?;

        let lex_size = std::mem::size_of::<LexEndo16>();
        let dyck_size = std::mem::size_of::<BicyclicDyck>();
        let hash_size = std::mem::size_of::<PolyHashEndo64>();
        let mut scratch_bytes = 0usize;
        let mut reserve = |elems: usize, elem_size: usize| -> Result<u64, String> {
            let off = scratch_bytes;
            let bytes = elems
                .checked_mul(elem_size)
                .map(|b| b.next_multiple_of(SPINE_SUBALLOC_ALIGN))
                .ok_or_else(|| "fused scratch byte overflow".to_string())?;
            scratch_bytes = scratch_bytes
                .checked_add(bytes)
                .ok_or_else(|| "fused scratch offset overflow".to_string())?;
            Ok(off as u64)
        };
        let lex_spine_off = reserve(n_tiles_usize, lex_size)?;
        let lex_pref_off = reserve(n_threads, lex_size)?;
        let hash_spine_off = reserve(if with_hash { n_tiles_usize } else { 0 }, hash_size)?;
        let hash_pref_off = reserve(if with_hash { n_threads } else { 0 }, hash_size)?;
        let dyck_spine_off = reserve(dyck_len as usize, dyck_size)?;
        let tile_side_off = reserve(
            n_tiles_usize,
            (FUSED_TILE_SIDE_WORDS as usize) * std::mem::size_of::<u32>(),
        )?;
        let tu_side_off = reserve(tu_count_usize, (FUSED_TU_SIDE_ELEMS as usize) * dyck_size)?;

        let (lex_sp_bytes, lex_sp_offs) = Self::plan_spine_suballocations(n_tiles, lex_size)?;
        let (hash_sp_bytes, hash_sp_offs) = if with_hash {
            Self::plan_spine_suballocations(n_tiles, hash_size)?
        } else {
            (0, Vec::new())
        };
        let (dyck_sp_bytes, dyck_sp_offs) = Self::plan_spine_suballocations(dyck_len, dyck_size)?;
        let max_sp_bytes = lex_sp_bytes.max(dyck_sp_bytes).max(hash_sp_bytes);

        let mut exec = self
            .exec
            .lock()
            .map_err(|_| "ExecutionContext mutex poisoned".to_string())?;

        let scratch_addr = Self::ensure_arena_capacity(
            &self.core,
            &mut exec.fused_arena,
            scratch_bytes,
            BufferMemoryRole::DeviceScratch,
        )?
        .dev_addr;
        let spine_base = if max_sp_bytes > 0 {
            Self::ensure_arena_capacity(
                &self.core,
                &mut exec.spine_arena,
                max_sp_bytes,
                BufferMemoryRole::DeviceScratch,
            )?
            .dev_addr
        } else {
            0
        };
        let to_levels = |offs: Vec<(usize, usize, u32)>| -> Vec<SpineLevelAddrs> {
            offs.into_iter()
                .map(|(sums_off, exc_off, g)| SpineLevelAddrs {
                    sums_addr: spine_base + (sums_off as u64),
                    exc_addr: spine_base + (exc_off as u64),
                    g,
                })
                .collect()
        };
        let lex_spines = to_levels(lex_sp_offs);
        let hash_spines = to_levels(hash_sp_offs);
        let dyck_spines = to_levels(dyck_sp_offs);

        let cmd_buf = exec.cmd_buf;
        let queue = exec.queue;
        let fence_handle = exec.fence.handle;

        let lex_spine_addr = scratch_addr + lex_spine_off;
        let hash_spine_addr = scratch_addr + hash_spine_off;
        let dyck_spine_addr = scratch_addr + dyck_spine_off;
        let pc = FusedTilePushConstants {
            raw_ptr: raw_buf.dev_addr(),
            meta_ptr: meta_buf.dev_addr(),
            states_ptr: states_out.dev_addr(),
            hash_out_ptr: hash_out.as_ref().map_or(0, |h| h.dev_addr()),
            summaries_ptr: summaries_out.dev_addr(),
            lex_spine_ptr: lex_spine_addr,
            lex_pref_ptr: scratch_addr + lex_pref_off,
            hash_spine_ptr: hash_spine_addr,
            hash_pref_ptr: scratch_addr + hash_pref_off,
            dyck_spine_ptr: dyck_spine_addr,
            tile_side_ptr: scratch_addr + tile_side_off,
            tu_side_ptr: scratch_addr + tu_side_off,
            n_flat,
            tu_count,
            total_bytes,
            n_tiles,
            stride_x: 0,
            _pad: 0,
        };
        unsafe {
            let rc = (self.core.fns.reset_command_buffer)(cmd_buf, 0);
            if rc != VK_SUCCESS {
                return Err(format!("vkResetCommandBuffer failed: {rc}"));
            }
            let begin_info = VkCommandBufferBeginInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                pNext: ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                pInheritanceInfo: ptr::null(),
            };
            let rc = (self.core.fns.begin_command_buffer)(cmd_buf, &begin_info);
            if rc != VK_SUCCESS {
                return Err(format!("vkBeginCommandBuffer failed: {rc}"));
            }

            // Host writes (`raw_buf`, `meta_buf`, zeroed `summaries_out`, `hash_out[0]`) -> Compute.
            self.emit_memory_barrier2(
                cmd_buf,
                VK_PIPELINE_STAGE_2_HOST_BIT,
                VK_ACCESS_2_HOST_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_READ_BIT
                    | VK_ACCESS_2_SHADER_WRITE_BIT
                    | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
                    | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            );

            // Pass A: one `LexEndo16` (+ `PolyHashEndo64`) per tile, in-tile thread prefixes.
            self.emit_dispatch_fused_tile_2d(
                cmd_buf,
                pipes.reduce.handle,
                pc,
                n_tiles,
            )?;
            self.emit_compute_barrier(cmd_buf);

            // Exclusive scans of the tiny tile spines.
            self.record_recursive_scan(
                cmd_buf,
                &self.pipelines[MonoidKind::LexEndo16 as usize],
                lex_spine_addr,
                lex_spine_addr,
                n_tiles,
                true,
                &lex_spines,
            )?;
            self.emit_compute_barrier(cmd_buf);
            if with_hash {
                self.record_recursive_scan(
                    cmd_buf,
                    &self.pipelines[MonoidKind::PolyHashEndo64 as usize],
                    hash_spine_addr,
                    hash_spine_addr,
                    n_tiles,
                    true,
                    &hash_spines,
                )?;
                self.emit_compute_barrier(cmd_buf);
            }

            // Pass B: exact states, hash prefixes, code-only Dyck tile summaries + depth maxima.
            self.emit_dispatch_fused_tile_2d(
                cmd_buf,
                pipes.propagate.handle,
                pc,
                n_tiles,
            )?;
            self.emit_compute_barrier(cmd_buf);

            // Exclusive scan of the 3-lane `BicyclicDyck` tile spine.
            self.record_recursive_scan(
                cmd_buf,
                &self.pipelines[MonoidKind::BicyclicDyck as usize],
                dyck_spine_addr,
                dyck_spine_addr,
                dyck_len,
                true,
                &dyck_spines,
            )?;
            self.emit_compute_barrier(cmd_buf);

            // Per-tile depth maxima + per-TU totals into `summaries_out`.
            self.emit_dispatch_fused_tile_2d(
                cmd_buf,
                pipes.finalize.handle,
                pc,
                n_tiles.max(tu_count).div_ceil(WORKGROUP_SIZE),
            )?;

            // Compute Shader writes (`states_out`, `summaries_out`, `hash_out`) -> Host reads.
            self.emit_memory_barrier2(
                cmd_buf,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_HOST_BIT,
                VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT,
            );

            let rc = (self.core.fns.end_command_buffer)(cmd_buf);
            if rc != VK_SUCCESS {
                return Err(format!("vkEndCommandBuffer failed: {rc}"));
            }
            let rc = (self.core.fns.reset_fences)(self.core.device, 1, &fence_handle);
            if rc != VK_SUCCESS {
                return Err(format!("vkResetFences failed: {rc}"));
            }

            let submit = VkSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: ptr::null(),
                waitSemaphoreCount: 0,
                pWaitSemaphores: ptr::null(),
                pWaitDstStageMask: ptr::null(),
                commandBufferCount: 1,
                pCommandBuffers: &cmd_buf,
                signalSemaphoreCount: 0,
                pSignalSemaphores: ptr::null(),
            };

            let t0 = Instant::now();
            let rc = (self.core.fns.queue_submit)(queue, 1, &submit, fence_handle);
            if rc != VK_SUCCESS {
                return Err(format!("vkQueueSubmit failed: {rc}"));
            }
            let rc = (self.core.fns.wait_for_fences)(
                self.core.device,
                1,
                &fence_handle,
                VK_TRUE,
                u64::MAX,
            );
            let elapsed = t0.elapsed();
            if rc != VK_SUCCESS {
                return Err(format!("vkWaitForFences failed: {rc}"));
            }
            Ok(elapsed)
        }
    }
}

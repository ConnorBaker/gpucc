//! Zero-Descriptor Vulkan 1.4 `PhysicalStorageBuffer64` Compute Execution Engine
//! & Explicit Zero-Copy Unified Memory API (`UnifiedBuffer<T>`).
//!
//! Soundness & Performance Invariants:
//!   - `DeviceCore` owns `VkDevice` + `Arc<VulkanInstance>` so `VkDevice` always outlives every
//!     `BdaBuffer` / `UnifiedBuffer<T>` and `VkInstance`/`libvulkan.so.1` always outlives `VkDevice`.
//!   - All mutable submission state (`VkQueue`, `VkCommandPool`, `VkCommandBuffer`, `VkFence`, and
//!     reusable cached 256 KiB+ upload/readback/spine arenas) is synchronized by `Mutex<ExecutionContext>`.
//!   - `UnifiedBuffer<T>` owns a zero-initialized, cache-coherent `HOST_CACHED` unified allocation
//!     (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` on Grace-Blackwell GB10 / `lavapipe`,
//!     falling back cleanly to `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` on discrete PCIe GPUs),
//!     enabling 100% safe `Deref<Target = [T]>` / `DerefMut` CPU access and zero-`memcpy` GPU scans.

use crate::device::{PhysicalDeviceProbe, VulkanInstance};
use crate::ffi::*;
use crate::monoid::{AffineAlign, LexEndo16, Monoid, lex_cpp20_source_states_with};
use crate::spirv_emit::{
    MonoidKind, PushConstantsBda, ScanKernelStage, WORKGROUP_SIZE, emit_monoid_kernel_spirv,
};
use std::ffi::{CString, c_void};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::{self, NonNull};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Minimum arena slab size (`256 KiB`) to eliminate small-dedicated-allocation driver overhead/warnings.
const MIN_ARENA_SLAB_BYTES: usize = 256 * 1024;
/// Sub-allocation byte alignment inside the `DEVICE_LOCAL` spine slab.
const SPINE_SUBALLOC_ALIGN: usize = 256;

/// Marker trait for plain-old-data types safely transferable across host-mapped `BdaBuffer`s
/// and valid under all-zero byte initialization (`UnifiedBuffer<T>`).
///
/// # Safety
/// Implementors must be `#[repr(C)]` / primitive POD types where all-zero bit patterns are valid
/// initialized values with no pointers, references, or padding UB hazards.
pub unsafe trait BdaPod: Copy + Send + Sync + 'static {}

unsafe impl BdaPod for u8 {}
unsafe impl BdaPod for u32 {}
unsafe impl BdaPod for u64 {}
unsafe impl BdaPod for LexEndo16 {}
unsafe impl BdaPod for AffineAlign {}

/// Sealed trait binding a `Monoid + BdaPod` element type to its hardware SPIR-V `MonoidKind` pipeline family.
pub trait ScanMonoid: Monoid + BdaPod {
    const KIND: MonoidKind;
}

impl ScanMonoid for LexEndo16 {
    const KIND: MonoidKind = MonoidKind::LexEndo16;
}

impl ScanMonoid for AffineAlign {
    const KIND: MonoidKind = MonoidKind::AffineAlign;
}

/// Memory tiering intent for `BdaBuffer` allocation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BufferMemoryRole {
    /// Host->GPU upload buffer: `HOST_VISIBLE | HOST_COHERENT` (prefers unified/ReBAR `DEVICE_LOCAL`).
    HostUpload,
    /// GPU->Host readback & Zero-Copy `UnifiedBuffer<T>` role: strictly prefers
    /// `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` first, then
    /// `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` second (never uncached PCIe BAR1 WC unless no cached heap exists).
    HostReadback,
    /// Pure GPU-internal scratch/spine buffer: `DEVICE_LOCAL` unmapped (`vkMapMemory` skipped).
    DeviceScratch,
}

// ============================================================================
// Reference-Counted RAII Handle Hierarchy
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

struct OwnedShaderModule {
    core: Arc<DeviceCore>,
    handle: VkShaderModule,
}

impl Drop for OwnedShaderModule {
    fn drop(&mut self) {
        if self.handle != VK_NULL_HANDLE {
            unsafe {
                (self.core.fns.destroy_shader_module)(self.core.device, self.handle, ptr::null());
            }
        }
    }
}

struct OwnedPipelineLayout {
    core: Arc<DeviceCore>,
    handle: VkPipelineLayout,
}

impl Drop for OwnedPipelineLayout {
    fn drop(&mut self) {
        if self.handle != VK_NULL_HANDLE {
            unsafe {
                (self.core.fns.destroy_pipeline_layout)(
                    self.core.device,
                    self.handle,
                    ptr::null(),
                );
            }
        }
    }
}

struct OwnedPipeline {
    core: Arc<DeviceCore>,
    handle: VkPipeline,
}

impl Drop for OwnedPipeline {
    fn drop(&mut self) {
        if self.handle != VK_NULL_HANDLE {
            unsafe {
                (self.core.fns.destroy_pipeline)(self.core.device, self.handle, ptr::null());
            }
        }
    }
}

struct OwnedCommandPool {
    core: Arc<DeviceCore>,
    handle: VkCommandPool,
}

impl Drop for OwnedCommandPool {
    fn drop(&mut self) {
        if self.handle != VK_NULL_HANDLE {
            unsafe {
                (self.core.fns.destroy_command_pool)(self.core.device, self.handle, ptr::null());
            }
        }
    }
}

struct OwnedFence {
    core: Arc<DeviceCore>,
    handle: VkFence,
}

impl Drop for OwnedFence {
    fn drop(&mut self) {
        if self.handle != VK_NULL_HANDLE {
            unsafe {
                (self.core.fns.destroy_fence)(self.core.device, self.handle, ptr::null());
            }
        }
    }
}

struct MonoidPipelines {
    scan_block: OwnedPipeline,
    extract_spine: OwnedPipeline,
    propagate_spine: OwnedPipeline,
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

    /// Safely copy `src` into a host-mapped `BdaBuffer`.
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

    /// Safely read `len` typed `BdaPod` elements from a host-mapped `BdaBuffer`.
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
/// CPU/GPU execution on unified-memory architectures (Grace-Blackwell GB10, Apple Silicon, AMD APUs, `lavapipe`).
///
/// Aliasing Soundness:
///   - `UnifiedBuffer<T>` uniquely owns its backing `BdaBuffer`, which is zero-initialized on creation.
///   - CPU code mutates elements directly in place via `as_mut_slice()` / `DerefMut` (`&mut [T]`).
///   - GPU dispatches (`scan_inclusive_zero_copy`, `scan_exclusive_in_place_zero_copy`, etc.) borrow
///     `&UnifiedBuffer<T>` / `&mut UnifiedBuffer<T>` synchronously across `vkQueueSubmit` + `vkWaitForFences`,
///     so Rust's borrow checker statically prevents concurrent CPU mutation while GPU shaders execute!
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

    /// True when backed by `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` unified/BAR memory.
    #[inline]
    pub fn is_unified_device_local(&self) -> bool {
        self.inner.is_unified_device_local
    }

    /// True when backed by `HOST_CACHED` CPU-cacheable memory.
    #[inline]
    pub fn is_host_cached(&self) -> bool {
        self.inner.is_host_cached
    }

    /// True when backed by full `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` zero-copy memory.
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

/// Sub-allocated `(spine_sums_addr, spine_exc_addr, num_tiles_g)` level descriptor.
#[derive(Copy, Clone, Debug)]
struct SpineLevelAddrs {
    sums_addr: VkDeviceAddress,
    exc_addr: VkDeviceAddress,
    g: u32,
}

/// Synchronized per-device command submission & reusable arena context.
struct ExecutionContext {
    queue: VkQueue,
    _cmd_pool: OwnedCommandPool,
    cmd_buf: VkCommandBuffer,
    fence: OwnedFence,
    upload_arena: Option<BdaBuffer>,
    readback_arena: Option<BdaBuffer>,
    spine_arena: Option<BdaBuffer>,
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
    let stride_x = max_x;
    let groups_y = total_groups.div_ceil(stride_x);
    if groups_y > max_y {
        return Err(format!(
            "Requested {total_groups} workgroups exceeds 2D device grid limit ({max_x} x {max_y})"
        ));
    }
    Ok((stride_x, groups_y))
}

pub struct VulkanComputeEngine {
    pub probe: PhysicalDeviceProbe,
    exec: Mutex<ExecutionContext>,
    lex_pipes: MonoidPipelines,
    affine_pipes: MonoidPipelines,
    pipeline_layout: OwnedPipelineLayout,
    core: Arc<DeviceCore>,
}

impl VulkanComputeEngine {
    pub fn new(inst: &Arc<VulkanInstance>, probe: &PhysicalDeviceProbe) -> Result<Self, String> {
        if probe.api_version < VK_API_VERSION_1_3 {
            return Err(format!(
                "Device '{}' supports Vulkan {}, but SPIR-V 1.6 requires Vulkan >= 1.3",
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
        if !probe.shader_int64 {
            return Err(format!(
                "Device '{}' does not support shaderInt64",
                probe.device_name
            ));
        }
        if !probe.buffer_device_address {
            return Err(format!(
                "Device '{}' does not support bufferDeviceAddress",
                probe.device_name
            ));
        }
        if probe.max_push_constants_size < (std::mem::size_of::<PushConstantsBda>() as u32) {
            return Err(format!(
                "Device '{}' maxPushConstantsSize ({}) < {}",
                probe.device_name,
                probe.max_push_constants_size,
                std::mem::size_of::<PushConstantsBda>()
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

            let mut vk12_enable = VkPhysicalDeviceVulkan12Features::default();
            vk12_enable.bufferDeviceAddress = VK_TRUE;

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
            let rc =
                (inst.fns.create_device)(probe.handle, &dev_create, ptr::null(), &mut device);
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
                        .load_instance_fn::<PFN_vkDestroyDevice>(inst.instance, "vkDestroyDevice")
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

            let lex_pipes = Self::compile_monoid_pipelines(
                &core,
                pipeline_layout.handle,
                MonoidKind::LexEndo16,
            )?;
            let affine_pipes = Self::compile_monoid_pipelines(
                &core,
                pipeline_layout.handle,
                MonoidKind::AffineAlign,
            )?;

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
            let rc =
                (core.fns.create_fence)(core.device, &fence_info, ptr::null(), &mut raw_fence);
            if rc != VK_SUCCESS || raw_fence == VK_NULL_HANDLE {
                return Err(format!("vkCreateFence failed: {rc}"));
            }
            let fence = OwnedFence {
                core: Arc::clone(&core),
                handle: raw_fence,
            };

            let exec = ExecutionContext {
                queue,
                _cmd_pool: cmd_pool,
                cmd_buf,
                fence,
                upload_arena: None,
                readback_arena: None,
                spine_arena: None,
            };

            Ok(Self {
                probe: probe.clone(),
                exec: Mutex::new(exec),
                lex_pipes,
                affine_pipes,
                pipeline_layout,
                core,
            })
        }
    }

    unsafe fn compile_stage_pipeline(
        core: &Arc<DeviceCore>,
        layout: VkPipelineLayout,
        kind: MonoidKind,
        stage: ScanKernelStage,
    ) -> Result<OwnedPipeline, String> {
        let words = emit_monoid_kernel_spirv(kind, stage);
        let sm_info = VkShaderModuleCreateInfo {
            sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            codeSize: words.len() * 4,
            pCode: words.as_ptr(),
        };
        let mut raw_mod: VkShaderModule = VK_NULL_HANDLE;
        let rc = unsafe {
            (core.fns.create_shader_module)(core.device, &sm_info, ptr::null(), &mut raw_mod)
        };
        if rc != VK_SUCCESS || raw_mod == VK_NULL_HANDLE {
            return Err(format!(
                "vkCreateShaderModule({kind:?}, {stage:?}) failed: {rc}"
            ));
        }
        let shader_mod = OwnedShaderModule {
            core: Arc::clone(core),
            handle: raw_mod,
        };

        let entry = CString::new("main").unwrap();
        let cp_info = VkComputePipelineCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader_mod.handle,
                pName: entry.as_ptr(),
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
        drop(shader_mod);
        if rc != VK_SUCCESS || raw_pipe == VK_NULL_HANDLE {
            return Err(format!(
                "vkCreateComputePipelines({kind:?}, {stage:?}) failed: {rc}"
            ));
        }
        Ok(OwnedPipeline {
            core: Arc::clone(core),
            handle: raw_pipe,
        })
    }

    unsafe fn compile_monoid_pipelines(
        core: &Arc<DeviceCore>,
        layout: VkPipelineLayout,
        kind: MonoidKind,
    ) -> Result<MonoidPipelines, String> {
        unsafe {
            Ok(MonoidPipelines {
                scan_block: Self::compile_stage_pipeline(
                    core,
                    layout,
                    kind,
                    ScanKernelStage::ScanBlock,
                )?,
                extract_spine: Self::compile_stage_pipeline(
                    core,
                    layout,
                    kind,
                    ScanKernelStage::ExtractSpine,
                )?,
                propagate_spine: Self::compile_stage_pipeline(
                    core,
                    layout,
                    kind,
                    ScanKernelStage::PropagateSpine,
                )?,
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
            BufferMemoryRole::HostReadback => &[
                dl | hv_hc | cached,
                hv_hc | cached,
                dl | hv_hc,
                hv_hc,
            ],
            BufferMemoryRole::HostUpload => &[
                dl | hv_hc | cached,
                dl | hv_hc,
                hv_hc | cached,
                hv_hc,
            ],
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

    /// Allocate a zero-initialized, cache-coherent `UnifiedBuffer<T>` of `len` elements.
    ///
    /// Selects `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` on unified-memory
    /// hardware (Grace-Blackwell GB10, Apple Silicon, AMD APUs, `lavapipe`) and falls back cleanly
    /// to `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` on discrete PCIe GPUs.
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
        if (inner.mapped as usize) % std::mem::align_of::<T>() != 0 {
            return Err(format!(
                "vkMapMemory pointer {:p} is not aligned to {}",
                inner.mapped,
                std::mem::align_of::<T>()
            ));
        }
        if byte_len > 0 {
            unsafe {
                ptr::write_bytes(inner.mapped, 0, byte_len);
            }
        }
        let cap = inner.alloc_bytes / elem_size;
        Ok(UnifiedBuffer {
            inner,
            len,
            cap,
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
            let rc =
                (core.fns.create_buffer)(core.device, &buf_info, ptr::null(), &mut buffer);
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
                let rc = (core.fns.allocate_memory)(
                    core.device,
                    &alloc_info,
                    ptr::null(),
                    &mut memory,
                );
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
                mapped_void.cast::<u8>()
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
        let needs_grow = match slot {
            Some(buf) => buf.alloc_bytes < required_bytes,
            None => true,
        };
        if needs_grow {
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

    unsafe fn emit_compute_barrier(&self, cmd_buf: VkCommandBuffer) {
        let mb = VkMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        unsafe {
            (self.core.fns.cmd_pipeline_barrier)(
                cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &mb,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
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
        let mode_flag = if exclusive { 1u32 } else { 0u32 };
        if n <= WORKGROUP_SIZE {
            unsafe {
                self.emit_dispatch_push_2d(
                    cmd_buf,
                    pipes.scan_block.handle,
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
            // Pass 1: Intra-workgroup inclusive prefix scan across all `sp.g` tiles
            self.emit_dispatch_push_2d(
                cmd_buf,
                pipes.scan_block.handle,
                in_addr,
                out_addr,
                n,
                0,
                sp.g,
            )?;
            self.emit_compute_barrier(cmd_buf);

            // Pass 2: Extract each tile's last valid inclusive sum into `sp.sums_addr[0..sp.g]`
            self.emit_dispatch_push_2d(
                cmd_buf,
                pipes.extract_spine.handle,
                out_addr,
                sp.sums_addr,
                n,
                sp.g,
                sp.g.div_ceil(WORKGROUP_SIZE),
            )?;
            self.emit_compute_barrier(cmd_buf);

            // Pass 3: Recursive exclusive prefix scan over `sp.sums_addr` -> `sp.exc_addr`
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

            // Pass 4: Left-multiply `sp.exc_addr[flat_wgid]` onto every tile element
            self.emit_dispatch_push_2d(
                cmd_buf,
                pipes.propagate_spine.handle,
                sp.exc_addr,
                out_addr,
                n,
                mode_flag,
                sp.g,
            )?;
        }
        Ok(())
    }

    /// Submit a recorded scan over existing `VkDeviceAddress` endpoints `[in_addr, out_addr]` with zero host `memcpy`.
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
            let sp_slab = Self::ensure_arena_capacity(
                &self.core,
                &mut exec.spine_arena,
                spine_total_bytes,
                BufferMemoryRole::DeviceScratch,
            )?;
            let base_addr = sp_slab.dev_addr;
            for (sums_off, exc_off, g) in spine_offsets {
                spine_levels.push(SpineLevelAddrs {
                    sums_addr: base_addr + (sums_off as u64),
                    exc_addr: base_addr + (exc_off as u64),
                    g,
                });
            }
        }

        let pipes = match kind {
            MonoidKind::LexEndo16 => &self.lex_pipes,
            MonoidKind::AffineAlign => &self.affine_pipes,
        };

        let cmd_buf = exec.cmd_buf;
        let queue = exec.queue;
        let fence_handle = exec.fence.handle;
        let iters = repeats.max(1);
        let mut best_elapsed = Duration::MAX;

        unsafe {
            for _ in 0..iters {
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

                let host_to_dev = VkMemoryBarrier {
                    sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    pNext: ptr::null(),
                    srcAccessMask: VK_ACCESS_HOST_WRITE_BIT,
                    dstAccessMask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                };
                (self.core.fns.cmd_pipeline_barrier)(
                    cmd_buf,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    &host_to_dev,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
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

                // Make shader writes visible to both subsequent CPU reads AND future CPU re-writes
                let dev_to_host = VkMemoryBarrier {
                    sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    pNext: ptr::null(),
                    srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
                    dstAccessMask: VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT,
                };
                (self.core.fns.cmd_pipeline_barrier)(
                    cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0,
                    1,
                    &dev_to_host,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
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
                if elapsed < best_elapsed {
                    best_elapsed = elapsed;
                }
            }
        }

        Ok(best_elapsed)
    }

    fn execute_zero_copy_pair<M: ScanMonoid>(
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
        if input.len() > (u32::MAX as usize) {
            return Err(format!("Input length {} exceeds u32::MAX", input.len()));
        }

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
            input.len() as u32,
            exclusive,
            repeats,
        )
    }

    fn execute_zero_copy_in_place<M: ScanMonoid>(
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
        if len > (u32::MAX as usize) {
            return Err(format!("In-place scan length {len} exceeds u32::MAX"));
        }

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
            len as u32,
            exclusive,
            1,
        )
    }

    /// Zero-copy out-of-place inclusive prefix scan directly over `UnifiedBuffer<M>` (0 host `memcpy`s).
    pub fn scan_inclusive_zero_copy<M: ScanMonoid>(
        &self,
        input: &UnifiedBuffer<M>,
        output: &mut UnifiedBuffer<M>,
    ) -> Result<Duration, String> {
        self.execute_zero_copy_pair(input, output, false, 1)
    }

    /// Zero-copy out-of-place exclusive prefix scan directly over `UnifiedBuffer<M>` (0 host `memcpy`s).
    pub fn scan_exclusive_zero_copy<M: ScanMonoid>(
        &self,
        input: &UnifiedBuffer<M>,
        output: &mut UnifiedBuffer<M>,
    ) -> Result<Duration, String> {
        self.execute_zero_copy_pair(input, output, true, 1)
    }

    /// Multi-iteration benchmark helper for out-of-place zero-copy `UnifiedBuffer<M>` scans.
    pub fn bench_zero_copy<M: ScanMonoid>(
        &self,
        input: &UnifiedBuffer<M>,
        output: &mut UnifiedBuffer<M>,
        exclusive: bool,
        repeats: usize,
    ) -> Result<Duration, String> {
        self.execute_zero_copy_pair(input, output, exclusive, repeats)
    }

    /// Zero-copy **in-place** inclusive prefix scan mutating `buf[..len]` directly in unified memory.
    pub fn scan_inclusive_in_place_zero_copy<M: ScanMonoid>(
        &self,
        buf: &mut UnifiedBuffer<M>,
        len: usize,
    ) -> Result<Duration, String> {
        self.execute_zero_copy_in_place(buf, len, false)
    }

    /// Zero-copy **in-place** exclusive prefix scan mutating `buf[..len]` directly in unified memory.
    pub fn scan_exclusive_in_place_zero_copy<M: ScanMonoid>(
        &self,
        buf: &mut UnifiedBuffer<M>,
        len: usize,
    ) -> Result<Duration, String> {
        self.execute_zero_copy_in_place(buf, len, true)
    }

    fn execute_typed_scan<T: BdaPod>(
        &self,
        kind: MonoidKind,
        input: &[T],
        exclusive: bool,
        repeats: usize,
    ) -> Result<(Vec<T>, Duration), String> {
        if input.is_empty() {
            return Ok((Vec::new(), Duration::ZERO));
        }
        if input.len() > (u32::MAX as usize) {
            return Err(format!("Input length {} exceeds u32::MAX", input.len()));
        }
        let n = input.len() as u32;
        let elem_size = std::mem::size_of::<T>();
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

        let out_addr = {
            let rb = Self::ensure_arena_capacity(
                &self.core,
                &mut exec.readback_arena,
                byte_len,
                BufferMemoryRole::HostReadback,
            )?;
            rb.dev_addr
        };

        let best_elapsed = self.submit_raw_bda_scan_locked(
            &mut exec,
            kind,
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
            .read_vec::<T>(input.len())?;
        Ok((out, best_elapsed))
    }

    /// Execute Kernel 1 (`LexEndo16` 16-state lexical DFA composition prefix scan) via staged `&[LexEndo16] -> Vec<LexEndo16>`.
    pub fn scan_lex_endo16(
        &self,
        input: &[LexEndo16],
        exclusive: bool,
        repeats: usize,
    ) -> Result<(Vec<LexEndo16>, Duration), String> {
        self.execute_typed_scan(MonoidKind::LexEndo16, input, exclusive, repeats)
    }

    /// Execute full ISO C++20 Phase-2 splice + `LexEndo16` Vulkan scan + sparse raw-string & `ud-suffix` pass.
    pub fn lex_cpp20_source_states(&self, raw_source: &[u8]) -> Result<Vec<u8>, String> {
        lex_cpp20_source_states_with(raw_source, |endos| {
            let (scanned, _) = self.scan_lex_endo16(endos, false, 1)?;
            Ok(scanned)
        })
    }

    /// Execute Kernel 2 (`AffineAlign` 3-tuple struct/section layout prefix scan) via staged `&[AffineAlign] -> Vec<AffineAlign>`.
    pub fn scan_affine_align(
        &self,
        input: &[AffineAlign],
        exclusive: bool,
        repeats: usize,
    ) -> Result<(Vec<AffineAlign>, Duration), String> {
        self.execute_typed_scan(MonoidKind::AffineAlign, input, exclusive, repeats)
    }
}

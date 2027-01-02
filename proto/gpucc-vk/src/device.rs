//! Vulkan 1.4 Physical Device Enumeration & Feature Matrix Probe (`gpucc-vk probe`).
//!
//! Enforces `VK_API_VERSION_1_4` as the strict minimum for both the Vulkan loader/instance and
//! physical devices (`PhysicalStorageBuffer64` + `synchronization2` + `maintenance4` + `maintenance5`),
//! backed by `ash`'s runtime `dlopen` loader (`ash::Entry::load`).

use crate::spirv_emit::PushConstantsBda;
use crate::spirv_fused_tile::FusedTilePushConstants;
use ash::vk;
use std::ffi::c_void;
use std::sync::Arc;

/// Keep the UMA capability probe in sync with the allocator. Storage buffers
/// are neither protected nor transient, and we do not enable deviceCoherentMemory.
pub(crate) fn usable_buffer_memory(flags: vk::MemoryPropertyFlags) -> bool {
    use vk::MemoryPropertyFlags as F;
    !flags.intersects(F::PROTECTED | F::LAZILY_ALLOCATED | F::DEVICE_COHERENT_AMD)
}

/// Strict Vulkan 1.4 minimum API version required by `gpucc-vk`.
pub const VK_API_VERSION_1_4: u32 = vk::make_api_version(0, 1, 4, 0);

/// Minimum `maxPushConstantsSize` required across general monoid scans (`32 B`) and
/// register-coarsened tile-summary fused frontend waves (`120 B`).
pub const MIN_REQUIRED_PUSH_CONSTANTS_BYTES: u32 = {
    let a = std::mem::size_of::<PushConstantsBda>();
    let b = std::mem::size_of::<FusedTilePushConstants>();
    (if a > b { a } else { b }) as u32
};

/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES = 55` (`vulkan_core.h` 1.4.363.0).
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES: vk::StructureType =
    vk::StructureType::from_raw(55);

/// `VkPhysicalDeviceVulkan14Features` (`vulkan_core.h` 1.4.363.0).
///
/// `ash 0.38` was generated from `vk.xml 1.3.281`; defining the core Vulkan 1.4 feature struct
/// directly lets `VK_API_VERSION_1_4` devices query and enable `maintenance5` without any KHR
/// extension string and with zero `VK_LAYER_KHRONOS_validation` warnings.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct PhysicalDeviceVulkan14Features {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub global_priority_query: vk::Bool32,
    pub shader_subgroup_rotate: vk::Bool32,
    pub shader_subgroup_rotate_clustered: vk::Bool32,
    pub shader_float_controls2: vk::Bool32,
    pub shader_expect_assume: vk::Bool32,
    pub rectangular_lines: vk::Bool32,
    pub bresenham_lines: vk::Bool32,
    pub smooth_lines: vk::Bool32,
    pub stippled_rectangular_lines: vk::Bool32,
    pub stippled_bresenham_lines: vk::Bool32,
    pub stippled_smooth_lines: vk::Bool32,
    pub vertex_attribute_instance_rate_divisor: vk::Bool32,
    pub vertex_attribute_instance_rate_zero_divisor: vk::Bool32,
    pub index_type_uint8: vk::Bool32,
    pub dynamic_rendering_local_read: vk::Bool32,
    pub maintenance5: vk::Bool32,
    pub maintenance6: vk::Bool32,
    pub pipeline_protected_access: vk::Bool32,
    pub pipeline_robustness: vk::Bool32,
    pub host_image_copy: vk::Bool32,
    pub push_descriptor: vk::Bool32,
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<PhysicalDeviceVulkan14Features>() == 104);
    assert!(align_of::<PhysicalDeviceVulkan14Features>() == 8);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, s_type) == 0);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, p_next) == 8);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, global_priority_query) == 16);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, shader_subgroup_rotate) == 20);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, shader_subgroup_rotate_clustered) == 24);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, shader_float_controls2) == 28);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, shader_expect_assume) == 32);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, rectangular_lines) == 36);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, bresenham_lines) == 40);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, smooth_lines) == 44);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, stippled_rectangular_lines) == 48);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, stippled_bresenham_lines) == 52);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, stippled_smooth_lines) == 56);
    assert!(
        offset_of!(
            PhysicalDeviceVulkan14Features,
            vertex_attribute_instance_rate_divisor
        ) == 60
    );
    assert!(
        offset_of!(
            PhysicalDeviceVulkan14Features,
            vertex_attribute_instance_rate_zero_divisor
        ) == 64
    );
    assert!(offset_of!(PhysicalDeviceVulkan14Features, index_type_uint8) == 68);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, dynamic_rendering_local_read) == 72);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, maintenance5) == 76);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, maintenance6) == 80);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, pipeline_protected_access) == 84);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, pipeline_robustness) == 88);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, host_image_copy) == 92);
    assert!(offset_of!(PhysicalDeviceVulkan14Features, push_descriptor) == 96);
};

impl Default for PhysicalDeviceVulkan14Features {
    fn default() -> Self {
        let mut s: Self = unsafe { std::mem::zeroed() };
        s.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES;
        s
    }
}

unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceVulkan14Features {}
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceVulkan14Features {}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    DiscreteGpu,
    IntegratedGpu,
    VirtualGpu,
    Cpu,
    Other(u32),
}

impl DeviceKind {
    pub fn from_vk(ty: vk::PhysicalDeviceType) -> Self {
        match ty {
            vk::PhysicalDeviceType::DISCRETE_GPU => Self::DiscreteGpu,
            vk::PhysicalDeviceType::INTEGRATED_GPU => Self::IntegratedGpu,
            vk::PhysicalDeviceType::VIRTUAL_GPU => Self::VirtualGpu,
            vk::PhysicalDeviceType::CPU => Self::Cpu,
            other => Self::Other(other.as_raw() as u32),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::DiscreteGpu => "Discrete GPU",
            Self::IntegratedGpu => "Integrated GPU",
            Self::VirtualGpu => "Virtual GPU",
            Self::Cpu => "CPU (Software ICD)",
            Self::Other(_) => "Other",
        }
    }

    pub fn is_gpu(self) -> bool {
        matches!(
            self,
            Self::DiscreteGpu | Self::IntegratedGpu | Self::VirtualGpu
        )
    }
}

#[derive(Clone, Debug)]
pub struct PhysicalDeviceProbe {
    pub index: usize,
    pub handle: vk::PhysicalDevice,
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: u32,
    pub driver_version: u32,
    pub device_kind: DeviceKind,
    // Compute & PushConstant limits
    pub max_push_constants_size: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_work_group_size: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_count: [u32; 3],
    // Subgroup properties
    pub subgroup_size: u32,
    pub subgroup_supported_stages: u32,
    pub subgroup_supported_operations: u32,
    // Core & Vulkan 1.2 / 1.3 / 1.4 features
    pub shader_int64: bool,
    pub shader_int16: bool,
    pub shader_int8: bool,
    pub buffer_device_address: bool,
    pub vulkan_memory_model: bool,
    pub vulkan_memory_model_device_scope: bool,
    pub shader_buffer_int64_atomics: bool,
    pub shader_shared_int64_atomics: bool,
    pub storage_push_constant8: bool,
    pub storage_buffer_8bit_access: bool,
    pub scalar_block_layout: bool,
    pub timeline_semaphore: bool,
    pub synchronization2: bool,
    pub maintenance4: bool,
    pub maintenance5: bool,
    // Queue & Unified Memory topology
    pub compute_queue_family: Option<u32>,
    pub has_unified_device_local_host_visible: bool,
    pub has_coherent_cached_unified_memory: bool,
    pub max_unified_heap_bytes: u64,
    pub max_coherent_cached_unified_heap_bytes: u64,
    pub total_device_local_bytes: u64,
}

impl PhysicalDeviceProbe {
    pub fn api_version_string(&self) -> String {
        format!(
            "{}.{}.{}",
            vk::api_version_major(self.api_version),
            vk::api_version_minor(self.api_version),
            vk::api_version_patch(self.api_version)
        )
    }

    pub fn subgroup_ops_list(&self) -> Vec<&'static str> {
        let ops = self.subgroup_supported_operations;
        let table = [
            (vk::SubgroupFeatureFlags::BASIC.as_raw(), "BASIC"),
            (vk::SubgroupFeatureFlags::VOTE.as_raw(), "VOTE"),
            (vk::SubgroupFeatureFlags::ARITHMETIC.as_raw(), "ARITHMETIC"),
            (vk::SubgroupFeatureFlags::BALLOT.as_raw(), "BALLOT"),
            (vk::SubgroupFeatureFlags::SHUFFLE.as_raw(), "SHUFFLE"),
            (vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE.as_raw(), "SHUFFLE_REL"),
            (vk::SubgroupFeatureFlags::CLUSTERED.as_raw(), "CLUSTERED"),
            (vk::SubgroupFeatureFlags::QUAD.as_raw(), "QUAD"),
            (0x0000_0100, "PARTITIONED_NV"),
            (0x0000_0200, "ROTATE"),
            (0x0000_0400, "ROTATE_CLUSTERED"),
        ];
        table
            .iter()
            .filter_map(|&(bit, name)| ((ops & bit) != 0).then_some(name))
            .collect()
    }

    /// SPIR-V 1.6 `PhysicalStorageBuffer64` + `PushConstant` + `maintenance5` + `synchronization2`
    /// compute requires Vulkan 1.4+ and at least [`MIN_REQUIRED_PUSH_CONSTANTS_BYTES`] (`120 B`).
    pub fn supports_gpucc_bda_compute(&self) -> bool {
        self.api_version >= VK_API_VERSION_1_4
            && self.compute_queue_family.is_some()
            && self.shader_int64
            && self.buffer_device_address
            && self.synchronization2
            && self.maintenance4
            && self.maintenance5
            && self.max_push_constants_size >= MIN_REQUIRED_PUSH_CONSTANTS_BYTES
    }

    /// True when the device exposes a cache-coherent unified memory heap
    /// (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`) enabling zero-copy CPU/GPU slices
    /// without PCIe Write-Combining readback penalties (e.g., Grace-Blackwell GB10, Apple Silicon, AMD APUs, `lavapipe`).
    #[inline]
    pub fn has_coherent_cached_unified_memory(&self) -> bool {
        self.has_coherent_cached_unified_memory
    }
}

fn load_vulkan_entry() -> Result<(ash::Entry, String), String> {
    if let Some(env_lib) = std::env::var_os("VULKAN_LIB") {
        let is_blank = env_lib
            .to_str()
            .is_some_and(|s| s.trim().is_empty())
            || env_lib.is_empty();
        if !is_blank {
            return match env_lib.to_str() {
                Some(utf8) => {
                    let trimmed = utf8.trim();
                    match unsafe { ash::Entry::load_from(trimmed) } {
                        Ok(entry) => Ok((entry, trimmed.to_string())),
                        Err(e) => Err(format!("Failed to load VULKAN_LIB `{trimmed}`: {e}")),
                    }
                }
                None => match unsafe { ash::Entry::load_from(&env_lib) } {
                    Ok(entry) => Ok((entry, env_lib.to_string_lossy().into_owned())),
                    Err(e) => Err(format!(
                        "Failed to load VULKAN_LIB `{}`: {e}",
                        env_lib.to_string_lossy()
                    )),
                },
            };
        }
    }

    let mut errors = Vec::new();
    match unsafe { ash::Entry::load() } {
        Ok(entry) => return Ok((entry, "libvulkan.so.1".to_string())),
        Err(e) => errors.push(format!("libvulkan.so.1: {e}")),
    }

    // Fallback paths when linked against a Nix store glibc whose `dlopen("libvulkan.so.1")`
    // ignores `/etc/ld.so.cache` under an empty `LD_LIBRARY_PATH`.
    for cand in [
        "/run/opengl-driver/lib/libvulkan.so.1",
        "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
        "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
    ] {
        match unsafe { ash::Entry::load_from(cand) } {
            Ok(entry) => return Ok((entry, cand.to_string())),
            Err(e) => errors.push(format!("{cand}: {e}")),
        }
    }
    Err(format!(
        "Failed to load libvulkan.so.1:\n  {}",
        errors.join("\n  ")
    ))
}

/// Reference-counted Vulkan 1.4 instance & `ash::Entry` handle.
///
/// Drop order invariant: `instance.destroy_instance(None)` executes in `Drop` BEFORE `entry`
/// drops (closing `libvulkan.so.1`).
pub struct VulkanInstance {
    pub instance_api_version: u32,
    pub loaded_path: String,
    pub instance: ash::Instance,
    pub entry: ash::Entry,
}

impl VulkanInstance {
    pub fn new() -> Result<Arc<Self>, String> {
        let (entry, loaded_path) = load_vulkan_entry()?;
        let instance_api = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|e| format!("vkEnumerateInstanceVersion failed: {e}"))?
            .ok_or_else(|| {
                "Vulkan loader missing vkEnumerateInstanceVersion (Vulkan 1.4 required)"
                    .to_string()
            })?;
        if instance_api < VK_API_VERSION_1_4 {
            return Err(format!(
                "Vulkan loader supports Instance API {}.{}.{}, but gpucc-vk requires Vulkan >= 1.4",
                vk::api_version_major(instance_api),
                vk::api_version_minor(instance_api),
                vk::api_version_patch(instance_api),
            ));
        }

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"gpucc-vk")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"gpucc-v2-hal")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(VK_API_VERSION_1_4);
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);

        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| format!("vkCreateInstance failed: {e}"))?;

        Ok(Arc::new(Self {
            instance_api_version: instance_api,
            loaded_path,
            instance,
            entry,
        }))
    }

    pub fn probe_devices(&self) -> Result<Vec<PhysicalDeviceProbe>, String> {
        let handles = unsafe { self.instance.enumerate_physical_devices() }
            .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e}"))?;
        Ok(handles
            .into_iter()
            .enumerate()
            .map(|(index, pdev)| self.probe_single_device(index, pdev))
            .collect())
    }

    fn probe_single_device(&self, index: usize, pdev: vk::PhysicalDevice) -> PhysicalDeviceProbe {
        unsafe {
            let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
            let mut props2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
            self.instance
                .get_physical_device_properties2(pdev, &mut props2);

            let mut vk14_feats = PhysicalDeviceVulkan14Features::default();
            let mut vk13_feats = vk::PhysicalDeviceVulkan13Features::default();
            let mut vk12_feats = vk::PhysicalDeviceVulkan12Features::default();
            let mut feats2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut vk14_feats)
                .push_next(&mut vk13_feats)
                .push_next(&mut vk12_feats);
            self.instance
                .get_physical_device_features2(pdev, &mut feats2);

            let qfs = self
                .instance
                .get_physical_device_queue_family_properties(pdev);
            let compute_queue_family = qfs
                .iter()
                .enumerate()
                .find(|(_, q)| {
                    q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                })
                .map(|(i, _)| i as u32);

            let mem_props = self.instance.get_physical_device_memory_properties(pdev);

            let mut total_device_local_bytes = 0u64;
            for h in 0..(mem_props.memory_heap_count as usize) {
                if mem_props.memory_heaps[h]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                {
                    total_device_local_bytes =
                        total_device_local_bytes.saturating_add(mem_props.memory_heaps[h].size);
                }
            }

            let unified_mask = vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT;
            let cached_unified_mask = unified_mask | vk::MemoryPropertyFlags::HOST_CACHED;
            let mut has_unified = false;
            let mut has_cached_unified = false;
            let mut max_unified_heap_bytes = 0u64;
            let mut max_cached_unified_heap_bytes = 0u64;
            for t in 0..(mem_props.memory_type_count as usize) {
                let mt = mem_props.memory_types[t];
                if !usable_buffer_memory(mt.property_flags) {
                    continue;
                }
                let heap_idx = mt.heap_index as usize;
                let heap_size = if heap_idx < (mem_props.memory_heap_count as usize) {
                    mem_props.memory_heaps[heap_idx].size
                } else {
                    0
                };
                if mt.property_flags.contains(unified_mask) {
                    has_unified = true;
                    max_unified_heap_bytes = max_unified_heap_bytes.max(heap_size);
                }
                if mt.property_flags.contains(cached_unified_mask) {
                    has_cached_unified = true;
                    max_cached_unified_heap_bytes = max_cached_unified_heap_bytes.max(heap_size);
                }
            }

            let p = &props2.properties;
            let device_name = p
                .device_name_as_c_str()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();

            PhysicalDeviceProbe {
                index,
                handle: pdev,
                device_name,
                vendor_id: p.vendor_id,
                device_id: p.device_id,
                api_version: p.api_version,
                driver_version: p.driver_version,
                device_kind: DeviceKind::from_vk(p.device_type),
                max_push_constants_size: p.limits.max_push_constants_size,
                max_compute_shared_memory_size: p.limits.max_compute_shared_memory_size,
                max_compute_work_group_size: p.limits.max_compute_work_group_size,
                max_compute_work_group_invocations: p.limits.max_compute_work_group_invocations,
                max_compute_work_group_count: p.limits.max_compute_work_group_count,
                subgroup_size: subgroup_props.subgroup_size,
                subgroup_supported_stages: subgroup_props.supported_stages.as_raw(),
                subgroup_supported_operations: subgroup_props.supported_operations.as_raw(),
                shader_int64: feats2.features.shader_int64 == vk::TRUE,
                shader_int16: feats2.features.shader_int16 == vk::TRUE,
                shader_int8: vk12_feats.shader_int8 == vk::TRUE,
                buffer_device_address: vk12_feats.buffer_device_address == vk::TRUE,
                vulkan_memory_model: vk12_feats.vulkan_memory_model == vk::TRUE,
                vulkan_memory_model_device_scope: vk12_feats.vulkan_memory_model_device_scope
                    == vk::TRUE,
                shader_buffer_int64_atomics: vk12_feats.shader_buffer_int64_atomics == vk::TRUE,
                shader_shared_int64_atomics: vk12_feats.shader_shared_int64_atomics == vk::TRUE,
                storage_push_constant8: vk12_feats.storage_push_constant8 == vk::TRUE,
                storage_buffer_8bit_access: vk12_feats.storage_buffer8_bit_access == vk::TRUE,
                scalar_block_layout: vk12_feats.scalar_block_layout == vk::TRUE,
                timeline_semaphore: vk12_feats.timeline_semaphore == vk::TRUE,
                synchronization2: vk13_feats.synchronization2 == vk::TRUE,
                maintenance4: vk13_feats.maintenance4 == vk::TRUE,
                maintenance5: vk14_feats.maintenance5 == vk::TRUE,
                compute_queue_family,
                has_unified_device_local_host_visible: has_unified,
                has_coherent_cached_unified_memory: has_cached_unified,
                max_unified_heap_bytes,
                max_coherent_cached_unified_heap_bytes: max_cached_unified_heap_bytes,
                total_device_local_bytes,
            }
        }
    }
}

impl Drop for VulkanInstance {
    fn drop(&mut self) {
        unsafe {
            self.instance.destroy_instance(None);
        }
    }
}

/// Format a CLI summary table of all probed Vulkan 1.4 ICDs.
pub fn format_probe_report(inst: &VulkanInstance, devices: &[PhysicalDeviceProbe]) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Vulkan Loader: {} (Instance API {}.{}.{})\n",
        inst.loaded_path,
        vk::api_version_major(inst.instance_api_version),
        vk::api_version_minor(inst.instance_api_version),
        vk::api_version_patch(inst.instance_api_version),
    ));
    out.push_str(&format!("Detected Physical Devices: {}\n\n", devices.len()));

    for d in devices {
        out.push_str(&format!(
            "[Device #{}] {} (vendor=0x{:04x}, device=0x{:04x})\n",
            d.index, d.device_name, d.vendor_id, d.device_id
        ));
        out.push_str(&format!(
            "  Type & API            : {} | Vulkan {}\n",
            d.device_kind.label(),
            d.api_version_string()
        ));
        out.push_str(&format!(
            "  Compute Limits        : maxPushConstants={} B | maxSharedMem={} B ({:.1} KiB) | maxWorkGroupSize={:?} (maxInvocations={})\n",
            d.max_push_constants_size,
            d.max_compute_shared_memory_size,
            (d.max_compute_shared_memory_size as f64) / 1024.0,
            d.max_compute_work_group_size,
            d.max_compute_work_group_invocations,
        ));
        out.push_str(&format!(
            "  Subgroup Properties   : subgroupSize={} | ops=[{}]\n",
            d.subgroup_size,
            d.subgroup_ops_list().join(", ")
        ));
        out.push_str(&format!(
            "  Vulkan 1.4 Core Feats : bufferDeviceAddress={} | sync2={} | maint4={} | maint5={} | vulkanMemoryModel={}\n",
            d.buffer_device_address,
            d.synchronization2,
            d.maintenance4,
            d.maintenance5,
            d.vulkan_memory_model,
        ));
        out.push_str(&format!(
            "  64-Bit Capabilities   : shaderInt64={} | shaderBufferInt64Atomics={} | shaderSharedInt64Atomics={} | timelineSemaphore={}\n",
            d.shader_int64,
            d.shader_buffer_int64_atomics,
            d.shader_shared_int64_atomics,
            d.timeline_semaphore,
        ));
        out.push_str(&format!(
            "  Memory & Queue        : computeQueueFamily={:?} | deviceLocal={:.2} GiB | unifiedZeroCopyCached={} ({:.2} GiB)\n\n",
            d.compute_queue_family,
            (d.total_device_local_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            d.has_coherent_cached_unified_memory(),
            (d.max_coherent_cached_unified_heap_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        ));
    }
    out
}

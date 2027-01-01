//! Vulkan 1.4 Physical Device Enumeration & Feature Matrix Probe (`gpucc-vk probe`).
//!
//! Enforces `VK_API_VERSION_1_4` as the strict minimum for both the Vulkan loader/instance and
//! physical devices (`PhysicalStorageBuffer64` + `synchronization2` + `maintenance4` + `maintenance5`).

use crate::ffi::*;
use crate::spirv_emit::{FusedPushConstantsBda, PushConstantsBda};
use std::ffi::CStr;
use std::ptr;
use std::sync::Arc;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    DiscreteGpu,
    IntegratedGpu,
    VirtualGpu,
    Cpu,
    Other(u32),
}

impl DeviceKind {
    pub fn from_vk(raw: u32) -> Self {
        match raw {
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => Self::DiscreteGpu,
            VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => Self::IntegratedGpu,
            VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => Self::VirtualGpu,
            VK_PHYSICAL_DEVICE_TYPE_CPU => Self::Cpu,
            other => Self::Other(other),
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
    pub handle: VkPhysicalDevice,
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
            vk_api_version_major(self.api_version),
            vk_api_version_minor(self.api_version),
            vk_api_version_patch(self.api_version)
        )
    }

    pub fn subgroup_ops_list(&self) -> Vec<&'static str> {
        let ops = self.subgroup_supported_operations;
        let table = [
            (VK_SUBGROUP_FEATURE_BASIC_BIT, "BASIC"),
            (VK_SUBGROUP_FEATURE_VOTE_BIT, "VOTE"),
            (VK_SUBGROUP_FEATURE_ARITHMETIC_BIT, "ARITHMETIC"),
            (VK_SUBGROUP_FEATURE_BALLOT_BIT, "BALLOT"),
            (VK_SUBGROUP_FEATURE_SHUFFLE_BIT, "SHUFFLE"),
            (VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT, "SHUFFLE_REL"),
            (VK_SUBGROUP_FEATURE_CLUSTERED_BIT, "CLUSTERED"),
            (VK_SUBGROUP_FEATURE_QUAD_BIT, "QUAD"),
            (VK_SUBGROUP_FEATURE_PARTITIONED_BIT_NV, "PARTITIONED_NV"),
            (VK_SUBGROUP_FEATURE_ROTATE_BIT, "ROTATE"),
            (VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT, "ROTATE_CLUSTERED"),
        ];
        table
            .iter()
            .filter_map(|&(bit, name)| if (ops & bit) != 0 { Some(name) } else { None })
            .collect()
    }

    /// SPIR-V 1.6 `PhysicalStorageBuffer64` + `PushConstant` + `maintenance5` + `synchronization2`
    /// compute requires Vulkan 1.4+.
    pub fn supports_gpucc_bda_compute(&self) -> bool {
        let min_pc = std::mem::size_of::<PushConstantsBda>()
            .max(std::mem::size_of::<FusedPushConstantsBda>()) as u32;
        self.api_version >= VK_API_VERSION_1_4
            && self.compute_queue_family.is_some()
            && self.shader_int64
            && self.buffer_device_address
            && self.synchronization2
            && self.maintenance4
            && self.maintenance5
            && self.max_push_constants_size >= min_pc
    }

    /// True when the device exposes a cache-coherent unified memory heap
    /// (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`) enabling zero-copy CPU/GPU slices
    /// without PCIe Write-Combining readback penalties (e.g., Grace-Blackwell GB10, Apple Silicon, AMD APUs, `lavapipe`).
    #[inline]
    pub fn has_coherent_cached_unified_memory(&self) -> bool {
        self.has_coherent_cached_unified_memory
    }
}

/// Reference-counted Vulkan 1.4 instance & loader handle.
/// Drop order invariant: `instance` is destroyed in `Drop` BEFORE `loader` drops (`dlclose`).
pub struct VulkanInstance {
    pub instance_api_version: u32,
    pub instance: VkInstance,
    pub fns: InstanceFns,
    pub loader: VulkanLoader,
}

impl VulkanInstance {
    pub fn new() -> Result<Arc<Self>, String> {
        let loader = VulkanLoader::load()?;
        let enum_ver = loader
            .enumerate_instance_version
            .ok_or_else(|| "Vulkan loader missing vkEnumerateInstanceVersion (Vulkan 1.4 required)".to_string())?;
        let mut instance_api = 0u32;
        let rc = unsafe { enum_ver(&mut instance_api) };
        if rc != VK_SUCCESS {
            return Err(format!("vkEnumerateInstanceVersion failed with VkResult = {rc}"));
        }
        if instance_api < VK_API_VERSION_1_4 {
            return Err(format!(
                "Vulkan loader supports Instance API {}.{}.{}, but gpucc-vk requires Vulkan >= 1.4",
                vk_api_version_major(instance_api),
                vk_api_version_minor(instance_api),
                vk_api_version_patch(instance_api),
            ));
        }

        let app_info = VkApplicationInfo {
            sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: ptr::null(),
            pApplicationName: c"gpucc-vk".as_ptr(),
            applicationVersion: vk_make_api_version(0, 0, 1, 0),
            pEngineName: c"gpucc-v2-hal".as_ptr(),
            engineVersion: vk_make_api_version(0, 0, 1, 0),
            apiVersion: VK_API_VERSION_1_4,
        };
        let create_info = VkInstanceCreateInfo {
            sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            pApplicationInfo: &app_info,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: ptr::null(),
        };

        let mut instance: VkInstance = VK_NULL_HANDLE;
        let rc = unsafe { (loader.create_instance)(&create_info, ptr::null(), &mut instance) };
        if rc != VK_SUCCESS || instance == VK_NULL_HANDLE {
            return Err(format!("vkCreateInstance failed with VkResult = {rc}"));
        }

        let fns = match unsafe { InstanceFns::load(&loader, instance) } {
            Ok(f) => f,
            Err(e) => {
                if let Ok(destroy) = unsafe {
                    loader.load_instance_fn::<PFN_vkDestroyInstance>(instance, c"vkDestroyInstance")
                } {
                    unsafe { destroy(instance, ptr::null()) };
                }
                return Err(e);
            }
        };

        Ok(Arc::new(Self {
            instance_api_version: instance_api,
            instance,
            fns,
            loader,
        }))
    }

    pub fn probe_devices(&self) -> Result<Vec<PhysicalDeviceProbe>, String> {
        let mut count = 0u32;
        let rc = unsafe {
            (self.fns.enumerate_physical_devices)(self.instance, &mut count, ptr::null_mut())
        };
        if rc != VK_SUCCESS {
            return Err(format!("vkEnumeratePhysicalDevices(count) failed: {rc}"));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut handles = vec![VK_NULL_HANDLE; count as usize];
        let rc = unsafe {
            (self.fns.enumerate_physical_devices)(self.instance, &mut count, handles.as_mut_ptr())
        };
        if rc != VK_SUCCESS {
            return Err(format!("vkEnumeratePhysicalDevices(list) failed: {rc}"));
        }
        handles.truncate(count as usize);

        Ok(handles
            .iter()
            .enumerate()
            .map(|(index, &pdev)| self.probe_single_device(index, pdev))
            .collect())
    }

    fn probe_single_device(&self, index: usize, pdev: VkPhysicalDevice) -> PhysicalDeviceProbe {
        unsafe {
            let mut subgroup_props: VkPhysicalDeviceSubgroupProperties = std::mem::zeroed();
            subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

            let mut props2: VkPhysicalDeviceProperties2 = std::mem::zeroed();
            props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            props2.pNext = (&mut subgroup_props as *mut VkPhysicalDeviceSubgroupProperties).cast();
            (self.fns.get_physical_device_properties2)(pdev, &mut props2);

            let mut vk14_feats = VkPhysicalDeviceVulkan14Features::default();
            let mut vk13_feats = VkPhysicalDeviceVulkan13Features {
                pNext: (&mut vk14_feats as *mut VkPhysicalDeviceVulkan14Features).cast(),
                ..VkPhysicalDeviceVulkan13Features::default()
            };
            let mut vk12_feats = VkPhysicalDeviceVulkan12Features {
                pNext: (&mut vk13_feats as *mut VkPhysicalDeviceVulkan13Features).cast(),
                ..VkPhysicalDeviceVulkan12Features::default()
            };
            let mut feats2: VkPhysicalDeviceFeatures2 = std::mem::zeroed();
            feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            feats2.pNext = (&mut vk12_feats as *mut VkPhysicalDeviceVulkan12Features).cast();
            (self.fns.get_physical_device_features2)(pdev, &mut feats2);

            let mut qf_count = 0u32;
            (self.fns.get_physical_device_queue_family_properties)(
                pdev,
                &mut qf_count,
                ptr::null_mut(),
            );
            let mut qfs = vec![std::mem::zeroed::<VkQueueFamilyProperties>(); qf_count as usize];
            if qf_count > 0 {
                (self.fns.get_physical_device_queue_family_properties)(
                    pdev,
                    &mut qf_count,
                    qfs.as_mut_ptr(),
                );
            }
            let compute_queue_family = qfs
                .iter()
                .enumerate()
                .find(|(_, q)| q.queueCount > 0 && (q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0)
                .map(|(i, _)| i as u32);

            let mut mem_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
            (self.fns.get_physical_device_memory_properties)(pdev, &mut mem_props);

            let mut total_device_local_bytes = 0u64;
            for h in 0..(mem_props.memoryHeapCount as usize) {
                if (mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 {
                    total_device_local_bytes =
                        total_device_local_bytes.saturating_add(mem_props.memoryHeaps[h].size);
                }
            }

            let unified_mask = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            let cached_unified_mask = unified_mask | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            let mut has_unified = false;
            let mut has_cached_unified = false;
            let mut max_unified_heap_bytes = 0u64;
            let mut max_cached_unified_heap_bytes = 0u64;
            for t in 0..(mem_props.memoryTypeCount as usize) {
                let mt = mem_props.memoryTypes[t];
                let heap_idx = mt.heapIndex as usize;
                let heap_size = if heap_idx < (mem_props.memoryHeapCount as usize) {
                    mem_props.memoryHeaps[heap_idx].size
                } else {
                    0
                };
                if (mt.propertyFlags & unified_mask) == unified_mask {
                    has_unified = true;
                    max_unified_heap_bytes = max_unified_heap_bytes.max(heap_size);
                }
                if (mt.propertyFlags & cached_unified_mask) == cached_unified_mask {
                    has_cached_unified = true;
                    max_cached_unified_heap_bytes = max_cached_unified_heap_bytes.max(heap_size);
                }
            }

            let p = &props2.properties;
            let device_name = CStr::from_ptr(p.deviceName.as_ptr())
                .to_string_lossy()
                .into_owned();

            PhysicalDeviceProbe {
                index,
                handle: pdev,
                device_name,
                vendor_id: p.vendorID,
                device_id: p.deviceID,
                api_version: p.apiVersion,
                driver_version: p.driverVersion,
                device_kind: DeviceKind::from_vk(p.deviceType),
                max_push_constants_size: p.limits.maxPushConstantsSize,
                max_compute_shared_memory_size: p.limits.maxComputeSharedMemorySize,
                max_compute_work_group_size: p.limits.maxComputeWorkGroupSize,
                max_compute_work_group_invocations: p.limits.maxComputeWorkGroupInvocations,
                max_compute_work_group_count: p.limits.maxComputeWorkGroupCount,
                subgroup_size: subgroup_props.subgroupSize,
                subgroup_supported_stages: subgroup_props.supportedStages,
                subgroup_supported_operations: subgroup_props.supportedOperations,
                shader_int64: feats2.features.shaderInt64 == VK_TRUE,
                shader_int16: feats2.features.shaderInt16 == VK_TRUE,
                shader_int8: vk12_feats.shaderInt8 == VK_TRUE,
                buffer_device_address: vk12_feats.bufferDeviceAddress == VK_TRUE,
                vulkan_memory_model: vk12_feats.vulkanMemoryModel == VK_TRUE,
                vulkan_memory_model_device_scope: vk12_feats.vulkanMemoryModelDeviceScope
                    == VK_TRUE,
                shader_buffer_int64_atomics: vk12_feats.shaderBufferInt64Atomics == VK_TRUE,
                shader_shared_int64_atomics: vk12_feats.shaderSharedInt64Atomics == VK_TRUE,
                storage_push_constant8: vk12_feats.storagePushConstant8 == VK_TRUE,
                storage_buffer_8bit_access: vk12_feats.storageBuffer8BitAccess == VK_TRUE,
                scalar_block_layout: vk12_feats.scalarBlockLayout == VK_TRUE,
                timeline_semaphore: vk12_feats.timelineSemaphore == VK_TRUE,
                synchronization2: vk13_feats.synchronization2 == VK_TRUE,
                maintenance4: vk13_feats.maintenance4 == VK_TRUE,
                maintenance5: vk14_feats.maintenance5 == VK_TRUE,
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
        if self.instance != VK_NULL_HANDLE {
            unsafe {
                (self.fns.destroy_instance)(self.instance, ptr::null());
            }
        }
    }
}

/// Format a CLI summary table of all probed Vulkan 1.4 ICDs.
pub fn format_probe_report(inst: &VulkanInstance, devices: &[PhysicalDeviceProbe]) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Vulkan Loader: {} (Instance API {}.{}.{})\n",
        inst.loader.loaded_path,
        vk_api_version_major(inst.instance_api_version),
        vk_api_version_minor(inst.instance_api_version),
        vk_api_version_patch(inst.instance_api_version),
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

//! Minimal zero-dependency `dlopen`/`dlsym` FFI bindings for Vulkan 1.4 Core Compute.
//! All `#[repr(C)]` struct layouts and enum values match `vulkan_core.h` (1.4.363.0) on 64-bit targets.
//!
//! Vulkan 1.4 simplifications:
//!   - Strict `VK_API_VERSION_1_4` floor (no 1.2 / 1.3 fallback paths).
//!   - Core `maintenance5` inline `VkShaderModuleCreateInfo` in `VkPipelineShaderStageCreateInfo::pNext`
//!     (`vkCreateShaderModule` / `vkDestroyShaderModule` completely eliminated).
//!   - Core `synchronization2` (`vkCmdPipelineBarrier2` + `VkDependencyInfo` + `VkMemoryBarrier2`,
//!     eliminating legacy `vkCmdPipelineBarrier` and 32-bit stage/access masks).

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{CStr, CString, c_char, c_int, c_void};

const _: () = assert!(
    std::mem::size_of::<usize>() == 8,
    "gpucc-vk PhysicalStorageBuffer64 requires a 64-bit host target"
);

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 2;

// Basic Vulkan scalar & 64-bit dispatchable/non-dispatchable handle types
pub type VkFlags = u32;
pub type VkFlags64 = u64;
pub type VkBool32 = u32;
pub type VkDeviceSize = u64;
pub type VkDeviceAddress = u64;
pub type VkSampleCountFlags = VkFlags;
pub type VkPipelineStageFlags2 = VkFlags64;
pub type VkAccessFlags2 = VkFlags64;

pub type VkInstance = u64;
pub type VkPhysicalDevice = u64;
pub type VkDevice = u64;
pub type VkQueue = u64;
pub type VkCommandBuffer = u64;
pub type VkBuffer = u64;
pub type VkDeviceMemory = u64;
pub type VkShaderModule = u64;
pub type VkPipelineLayout = u64;
pub type VkDescriptorSetLayout = u64;
pub type VkPipeline = u64;
pub type VkPipelineCache = u64;
pub type VkCommandPool = u64;
pub type VkSemaphore = u64;
pub type VkFence = u64;

pub const VK_NULL_HANDLE: u64 = 0;
pub const VK_FALSE: VkBool32 = 0;
pub const VK_TRUE: VkBool32 = 1;
pub const VK_SUCCESS: i32 = 0;
pub const VK_ERROR_OUT_OF_HOST_MEMORY: i32 = -1;
pub const VK_ERROR_OUT_OF_DEVICE_MEMORY: i32 = -2;
pub const VK_WHOLE_SIZE: VkDeviceSize = !0u64;

pub const VK_MAX_PHYSICAL_DEVICE_NAME_SIZE: usize = 256;
pub const VK_UUID_SIZE: usize = 16;
pub const VK_MAX_MEMORY_TYPES: usize = 32;
pub const VK_MAX_MEMORY_HEAPS: usize = 16;

#[inline]
pub const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}

pub const VK_API_VERSION_1_4: u32 = vk_make_api_version(0, 1, 4, 0);

#[inline]
pub const fn vk_api_version_major(v: u32) -> u32 {
    (v >> 22) & 0x7F
}
#[inline]
pub const fn vk_api_version_minor(v: u32) -> u32 {
    (v >> 12) & 0x3FF
}
#[inline]
pub const fn vk_api_version_patch(v: u32) -> u32 {
    v & 0xFFF
}

// VkStructureType constants (Vulkan 1.4 core)
pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: u32 = 51;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: u32 = 53;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES: u32 = 55;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1_000_059_001;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1_000_060_000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1_000_094_000;
pub const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: u32 = 1_000_244_001;
pub const VK_STRUCTURE_TYPE_MEMORY_BARRIER_2: u32 = 1_000_314_000;
pub const VK_STRUCTURE_TYPE_DEPENDENCY_INFO: u32 = 1_000_314_003;

// VkPhysicalDeviceType
pub const VK_PHYSICAL_DEVICE_TYPE_OTHER: u32 = 0;
pub const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
pub const VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: u32 = 3;
pub const VK_PHYSICAL_DEVICE_TYPE_CPU: u32 = 4;

// VkSubgroupFeatureFlagBits
pub const VK_SUBGROUP_FEATURE_BASIC_BIT: u32 = 0x0000_0001;
pub const VK_SUBGROUP_FEATURE_VOTE_BIT: u32 = 0x0000_0002;
pub const VK_SUBGROUP_FEATURE_ARITHMETIC_BIT: u32 = 0x0000_0004;
pub const VK_SUBGROUP_FEATURE_BALLOT_BIT: u32 = 0x0000_0008;
pub const VK_SUBGROUP_FEATURE_SHUFFLE_BIT: u32 = 0x0000_0010;
pub const VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT: u32 = 0x0000_0020;
pub const VK_SUBGROUP_FEATURE_CLUSTERED_BIT: u32 = 0x0000_0040;
pub const VK_SUBGROUP_FEATURE_QUAD_BIT: u32 = 0x0000_0080;
pub const VK_SUBGROUP_FEATURE_PARTITIONED_BIT_NV: u32 = 0x0000_0100;
pub const VK_SUBGROUP_FEATURE_ROTATE_BIT: u32 = 0x0000_0200;
pub const VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT: u32 = 0x0000_0400;

// Queue / Memory / Buffer / Command flags
pub const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;
pub const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: u32 = 0x0000_0008;
pub const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;

pub const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x0000_0001;
pub const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x0000_0002;
pub const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x0000_0020;
pub const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: u32 = 0x0002_0000;

pub const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
pub const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: u32 = 0x0000_0002;
pub const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0000_0020;
pub const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x0000_0002;
pub const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x0000_0001;

// Vulkan 1.4 Core synchronization2 64-bit stage & access flags
pub const VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT: VkPipelineStageFlags2 = 0x0000_0800;
pub const VK_PIPELINE_STAGE_2_HOST_BIT: VkPipelineStageFlags2 = 0x0000_4000;
pub const VK_ACCESS_2_SHADER_READ_BIT: VkAccessFlags2 = 0x0000_0020;
pub const VK_ACCESS_2_SHADER_WRITE_BIT: VkAccessFlags2 = 0x0000_0040;
pub const VK_ACCESS_2_HOST_READ_BIT: VkAccessFlags2 = 0x0000_2000;
pub const VK_ACCESS_2_HOST_WRITE_BIT: VkAccessFlags2 = 0x0000_4000;
pub const VK_ACCESS_2_SHADER_STORAGE_READ_BIT: VkAccessFlags2 = 0x0000_0002_0000_0000;
pub const VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT: VkAccessFlags2 = 0x0000_0004_0000_0000;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkApplicationInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub pApplicationName: *const c_char,
    pub applicationVersion: u32,
    pub pEngineName: *const c_char,
    pub engineVersion: u32,
    pub apiVersion: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkInstanceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub pApplicationInfo: *const VkApplicationInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkPhysicalDeviceLimits {
    pub maxImageDimension1D: u32,
    pub maxImageDimension2D: u32,
    pub maxImageDimension3D: u32,
    pub maxImageDimensionCube: u32,
    pub maxImageArrayLayers: u32,
    pub maxTexelBufferElements: u32,
    pub maxUniformBufferRange: u32,
    pub maxStorageBufferRange: u32,
    pub maxPushConstantsSize: u32,
    pub maxMemoryAllocationCount: u32,
    pub maxSamplerAllocationCount: u32,
    pub bufferImageGranularity: VkDeviceSize,
    pub sparseAddressSpaceSize: VkDeviceSize,
    pub maxBoundDescriptorSets: u32,
    pub maxPerStageDescriptorSamplers: u32,
    pub maxPerStageDescriptorUniformBuffers: u32,
    pub maxPerStageDescriptorStorageBuffers: u32,
    pub maxPerStageDescriptorSampledImages: u32,
    pub maxPerStageDescriptorStorageImages: u32,
    pub maxPerStageDescriptorInputAttachments: u32,
    pub maxPerStageResources: u32,
    pub maxDescriptorSetSamplers: u32,
    pub maxDescriptorSetUniformBuffers: u32,
    pub maxDescriptorSetUniformBuffersDynamic: u32,
    pub maxDescriptorSetStorageBuffers: u32,
    pub maxDescriptorSetStorageBuffersDynamic: u32,
    pub maxDescriptorSetSampledImages: u32,
    pub maxDescriptorSetStorageImages: u32,
    pub maxDescriptorSetInputAttachments: u32,
    pub maxVertexInputAttributes: u32,
    pub maxVertexInputBindings: u32,
    pub maxVertexInputAttributeOffset: u32,
    pub maxVertexInputBindingStride: u32,
    pub maxVertexOutputComponents: u32,
    pub maxTessellationGenerationLevel: u32,
    pub maxTessellationPatchSize: u32,
    pub maxTessellationControlPerVertexInputComponents: u32,
    pub maxTessellationControlPerVertexOutputComponents: u32,
    pub maxTessellationControlPerPatchOutputComponents: u32,
    pub maxTessellationControlTotalOutputComponents: u32,
    pub maxTessellationEvaluationInputComponents: u32,
    pub maxTessellationEvaluationOutputComponents: u32,
    pub maxGeometryShaderInvocations: u32,
    pub maxGeometryInputComponents: u32,
    pub maxGeometryOutputComponents: u32,
    pub maxGeometryOutputVertices: u32,
    pub maxGeometryTotalOutputComponents: u32,
    pub maxFragmentInputComponents: u32,
    pub maxFragmentOutputAttachments: u32,
    pub maxFragmentDualSrcAttachments: u32,
    pub maxFragmentCombinedOutputResources: u32,
    pub maxComputeSharedMemorySize: u32,
    pub maxComputeWorkGroupCount: [u32; 3],
    pub maxComputeWorkGroupInvocations: u32,
    pub maxComputeWorkGroupSize: [u32; 3],
    pub subPixelPrecisionBits: u32,
    pub subTexelPrecisionBits: u32,
    pub mipmapPrecisionBits: u32,
    pub maxDrawIndexedIndexValue: u32,
    pub maxDrawIndirectCount: u32,
    pub maxSamplerLodBias: f32,
    pub maxSamplerAnisotropy: f32,
    pub maxViewports: u32,
    pub maxViewportDimensions: [u32; 2],
    pub viewportBoundsRange: [f32; 2],
    pub viewportSubPixelBits: u32,
    pub minMemoryMapAlignment: usize,
    pub minTexelBufferOffsetAlignment: VkDeviceSize,
    pub minUniformBufferOffsetAlignment: VkDeviceSize,
    pub minStorageBufferOffsetAlignment: VkDeviceSize,
    pub minTexelOffset: i32,
    pub maxTexelOffset: u32,
    pub minTexelGatherOffset: i32,
    pub maxTexelGatherOffset: u32,
    pub minInterpolationOffset: f32,
    pub maxInterpolationOffset: f32,
    pub subPixelInterpolationOffsetBits: u32,
    pub maxFramebufferWidth: u32,
    pub maxFramebufferHeight: u32,
    pub maxFramebufferLayers: u32,
    pub framebufferColorSampleCounts: VkSampleCountFlags,
    pub framebufferDepthSampleCounts: VkSampleCountFlags,
    pub framebufferStencilSampleCounts: VkSampleCountFlags,
    pub framebufferNoAttachmentsSampleCounts: VkSampleCountFlags,
    pub maxColorAttachments: u32,
    pub sampledImageColorSampleCounts: VkSampleCountFlags,
    pub sampledImageIntegerSampleCounts: VkSampleCountFlags,
    pub sampledImageDepthSampleCounts: VkSampleCountFlags,
    pub sampledImageStencilSampleCounts: VkSampleCountFlags,
    pub storageImageSampleCounts: VkSampleCountFlags,
    pub maxSampleMaskWords: u32,
    pub timestampComputeAndGraphics: VkBool32,
    pub timestampPeriod: f32,
    pub maxClipDistances: u32,
    pub maxCullDistances: u32,
    pub maxCombinedClipAndCullDistances: u32,
    pub discreteQueuePriorities: u32,
    pub pointSizeRange: [f32; 2],
    pub lineWidthRange: [f32; 2],
    pub pointSizeGranularity: f32,
    pub lineWidthGranularity: f32,
    pub strictLines: VkBool32,
    pub standardSampleLocations: VkBool32,
    pub optimalBufferCopyOffsetAlignment: VkDeviceSize,
    pub optimalBufferCopyRowPitchAlignment: VkDeviceSize,
    pub nonCoherentAtomSize: VkDeviceSize,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkPhysicalDeviceSparseProperties {
    pub residencyStandard2DBlockShape: VkBool32,
    pub residencyStandard2DMultisampleBlockShape: VkBool32,
    pub residencyStandard3DBlockShape: VkBool32,
    pub residencyAlignedMipSize: VkBool32,
    pub residencyNonResidentStrict: VkBool32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkPhysicalDeviceProperties {
    pub apiVersion: u32,
    pub driverVersion: u32,
    pub vendorID: u32,
    pub deviceID: u32,
    pub deviceType: u32,
    pub deviceName: [c_char; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE],
    pub pipelineCacheUUID: [u8; VK_UUID_SIZE],
    pub limits: VkPhysicalDeviceLimits,
    pub sparseProperties: VkPhysicalDeviceSparseProperties,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkPhysicalDeviceProperties2 {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub properties: VkPhysicalDeviceProperties,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkPhysicalDeviceSubgroupProperties {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub subgroupSize: u32,
    pub supportedStages: VkFlags,
    pub supportedOperations: VkFlags,
    pub quadOperationsInAllStages: VkBool32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct VkPhysicalDeviceFeatures {
    pub robustBufferAccess: VkBool32,
    pub fullDrawIndexUint32: VkBool32,
    pub imageCubeArray: VkBool32,
    pub independentBlend: VkBool32,
    pub geometryShader: VkBool32,
    pub tessellationShader: VkBool32,
    pub sampleRateShading: VkBool32,
    pub dualSrcBlend: VkBool32,
    pub logicOp: VkBool32,
    pub multiDrawIndirect: VkBool32,
    pub drawIndirectFirstInstance: VkBool32,
    pub depthClamp: VkBool32,
    pub depthBiasClamp: VkBool32,
    pub fillModeNonSolid: VkBool32,
    pub depthBounds: VkBool32,
    pub wideLines: VkBool32,
    pub largePoints: VkBool32,
    pub alphaToOne: VkBool32,
    pub multiViewport: VkBool32,
    pub samplerAnisotropy: VkBool32,
    pub textureCompressionETC2: VkBool32,
    pub textureCompressionASTC_LDR: VkBool32,
    pub textureCompressionBC: VkBool32,
    pub occlusionQueryPrecise: VkBool32,
    pub pipelineStatisticsQuery: VkBool32,
    pub vertexPipelineStoresAndAtomics: VkBool32,
    pub fragmentStoresAndAtomics: VkBool32,
    pub shaderTessellationAndGeometryPointSize: VkBool32,
    pub shaderImageGatherExtended: VkBool32,
    pub shaderStorageImageExtendedFormats: VkBool32,
    pub shaderStorageImageMultisample: VkBool32,
    pub shaderStorageImageReadWithoutFormat: VkBool32,
    pub shaderStorageImageWriteWithoutFormat: VkBool32,
    pub shaderUniformBufferArrayDynamicIndexing: VkBool32,
    pub shaderSampledImageArrayDynamicIndexing: VkBool32,
    pub shaderStorageBufferArrayDynamicIndexing: VkBool32,
    pub shaderStorageImageArrayDynamicIndexing: VkBool32,
    pub shaderClipDistance: VkBool32,
    pub shaderCullDistance: VkBool32,
    pub shaderFloat64: VkBool32,
    pub shaderInt64: VkBool32,
    pub shaderInt16: VkBool32,
    pub shaderResourceResidency: VkBool32,
    pub shaderResourceMinLod: VkBool32,
    pub sparseBinding: VkBool32,
    pub sparseResidencyBuffer: VkBool32,
    pub sparseResidencyImage2D: VkBool32,
    pub sparseResidencyImage3D: VkBool32,
    pub sparseResidency2Samples: VkBool32,
    pub sparseResidency4Samples: VkBool32,
    pub sparseResidency8Samples: VkBool32,
    pub sparseResidency16Samples: VkBool32,
    pub sparseResidencyAliased: VkBool32,
    pub variableMultisampleRate: VkBool32,
    pub inheritedQueries: VkBool32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkPhysicalDeviceFeatures2 {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub features: VkPhysicalDeviceFeatures,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkPhysicalDeviceVulkan12Features {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub samplerMirrorClampToEdge: VkBool32,
    pub drawIndirectCount: VkBool32,
    pub storageBuffer8BitAccess: VkBool32,
    pub uniformAndStorageBuffer8BitAccess: VkBool32,
    pub storagePushConstant8: VkBool32,
    pub shaderBufferInt64Atomics: VkBool32,
    pub shaderSharedInt64Atomics: VkBool32,
    pub shaderFloat16: VkBool32,
    pub shaderInt8: VkBool32,
    pub descriptorIndexing: VkBool32,
    pub shaderInputAttachmentArrayDynamicIndexing: VkBool32,
    pub shaderUniformTexelBufferArrayDynamicIndexing: VkBool32,
    pub shaderStorageTexelBufferArrayDynamicIndexing: VkBool32,
    pub shaderUniformBufferArrayNonUniformIndexing: VkBool32,
    pub shaderSampledImageArrayNonUniformIndexing: VkBool32,
    pub shaderStorageBufferArrayNonUniformIndexing: VkBool32,
    pub shaderStorageImageArrayNonUniformIndexing: VkBool32,
    pub shaderInputAttachmentArrayNonUniformIndexing: VkBool32,
    pub shaderUniformTexelBufferArrayNonUniformIndexing: VkBool32,
    pub shaderStorageTexelBufferArrayNonUniformIndexing: VkBool32,
    pub descriptorBindingUniformBufferUpdateAfterBind: VkBool32,
    pub descriptorBindingSampledImageUpdateAfterBind: VkBool32,
    pub descriptorBindingStorageImageUpdateAfterBind: VkBool32,
    pub descriptorBindingStorageBufferUpdateAfterBind: VkBool32,
    pub descriptorBindingUniformTexelBufferUpdateAfterBind: VkBool32,
    pub descriptorBindingStorageTexelBufferUpdateAfterBind: VkBool32,
    pub descriptorBindingUpdateUnusedWhilePending: VkBool32,
    pub descriptorBindingPartiallyBound: VkBool32,
    pub descriptorBindingVariableDescriptorCount: VkBool32,
    pub runtimeDescriptorArray: VkBool32,
    pub samplerFilterMinmax: VkBool32,
    pub scalarBlockLayout: VkBool32,
    pub imagelessFramebuffer: VkBool32,
    pub uniformBufferStandardLayout: VkBool32,
    pub shaderSubgroupExtendedTypes: VkBool32,
    pub separateDepthStencilLayouts: VkBool32,
    pub hostQueryReset: VkBool32,
    pub timelineSemaphore: VkBool32,
    pub bufferDeviceAddress: VkBool32,
    pub bufferDeviceAddressCaptureReplay: VkBool32,
    pub bufferDeviceAddressMultiDevice: VkBool32,
    pub vulkanMemoryModel: VkBool32,
    pub vulkanMemoryModelDeviceScope: VkBool32,
    pub vulkanMemoryModelAvailabilityVisibilityChains: VkBool32,
    pub shaderOutputViewportIndex: VkBool32,
    pub shaderOutputLayer: VkBool32,
    pub subgroupBroadcastDynamicId: VkBool32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkPhysicalDeviceVulkan13Features {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub robustImageAccess: VkBool32,
    pub inlineUniformBlock: VkBool32,
    pub descriptorBindingInlineUniformBlockUpdateAfterBind: VkBool32,
    pub pipelineCreationCacheControl: VkBool32,
    pub privateData: VkBool32,
    pub shaderDemoteToHelperInvocation: VkBool32,
    pub shaderTerminateInvocation: VkBool32,
    pub subgroupSizeControl: VkBool32,
    pub computeFullSubgroups: VkBool32,
    pub synchronization2: VkBool32,
    pub textureCompressionASTC_HDR: VkBool32,
    pub shaderZeroInitializeWorkgroupMemory: VkBool32,
    pub dynamicRendering: VkBool32,
    pub shaderIntegerDotProduct: VkBool32,
    pub maintenance4: VkBool32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkPhysicalDeviceVulkan14Features {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub globalPriorityQuery: VkBool32,
    pub shaderSubgroupRotate: VkBool32,
    pub shaderSubgroupRotateClustered: VkBool32,
    pub shaderFloatControls2: VkBool32,
    pub shaderExpectAssume: VkBool32,
    pub rectangularLines: VkBool32,
    pub bresenhamLines: VkBool32,
    pub smoothLines: VkBool32,
    pub stippledRectangularLines: VkBool32,
    pub stippledBresenhamLines: VkBool32,
    pub stippledSmoothLines: VkBool32,
    pub vertexAttributeInstanceRateDivisor: VkBool32,
    pub vertexAttributeInstanceRateZeroDivisor: VkBool32,
    pub indexTypeUint8: VkBool32,
    pub dynamicRenderingLocalRead: VkBool32,
    pub maintenance5: VkBool32,
    pub maintenance6: VkBool32,
    pub pipelineProtectedAccess: VkBool32,
    pub pipelineRobustness: VkBool32,
    pub hostImageCopy: VkBool32,
    pub pushDescriptor: VkBool32,
}

macro_rules! impl_vk_stype_default {
    ($ty:ty, $stype:expr, $expected_size:expr) => {
        const _: () = assert!(std::mem::size_of::<$ty>() == $expected_size);
        impl Default for $ty {
            fn default() -> Self {
                let mut s: Self = unsafe { std::mem::zeroed() };
                s.sType = $stype;
                s
            }
        }
    };
}

impl_vk_stype_default!(
    VkPhysicalDeviceVulkan12Features,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    208
);
impl_vk_stype_default!(
    VkPhysicalDeviceVulkan13Features,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    80
);
impl_vk_stype_default!(
    VkPhysicalDeviceVulkan14Features,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
    104
);

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkQueueFamilyProperties {
    pub queueFlags: VkFlags,
    pub queueCount: u32,
    pub timestampValidBits: u32,
    pub minImageTransferGranularity: VkExtent3D,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkDeviceQueueCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub queueFamilyIndex: u32,
    pub queueCount: u32,
    pub pQueuePriorities: *const f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkDeviceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub queueCreateInfoCount: u32,
    pub pQueueCreateInfos: *const VkDeviceQueueCreateInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
    pub pEnabledFeatures: *const VkPhysicalDeviceFeatures,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkMemoryType {
    pub propertyFlags: VkFlags,
    pub heapIndex: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkMemoryHeap {
    pub size: VkDeviceSize,
    pub flags: VkFlags,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkPhysicalDeviceMemoryProperties {
    pub memoryTypeCount: u32,
    pub memoryTypes: [VkMemoryType; VK_MAX_MEMORY_TYPES],
    pub memoryHeapCount: u32,
    pub memoryHeaps: [VkMemoryHeap; VK_MAX_MEMORY_HEAPS],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkBufferCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub size: VkDeviceSize,
    pub usage: VkFlags,
    pub sharingMode: u32,
    pub queueFamilyIndexCount: u32,
    pub pQueueFamilyIndices: *const u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkMemoryRequirements {
    pub size: VkDeviceSize,
    pub alignment: VkDeviceSize,
    pub memoryTypeBits: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkMemoryAllocateFlagsInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub deviceMask: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkMemoryAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub allocationSize: VkDeviceSize,
    pub memoryTypeIndex: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkBufferDeviceAddressInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub buffer: VkBuffer,
}

/// Inline shader payload chained directly into `VkPipelineShaderStageCreateInfo::pNext` (Vulkan 1.4 `maintenance5`).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkShaderModuleCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub codeSize: usize,
    pub pCode: *const u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkPushConstantRange {
    pub stageFlags: VkFlags,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkPipelineLayoutCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub setLayoutCount: u32,
    pub pSetLayouts: *const VkDescriptorSetLayout,
    pub pushConstantRangeCount: u32,
    pub pPushConstantRanges: *const VkPushConstantRange,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkPipelineShaderStageCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub stage: u32,
    pub module: VkShaderModule,
    pub pName: *const c_char,
    pub pSpecializationInfo: *const c_void,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkComputePipelineCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub stage: VkPipelineShaderStageCreateInfo,
    pub layout: VkPipelineLayout,
    pub basePipelineHandle: VkPipeline,
    pub basePipelineIndex: i32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkCommandPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub queueFamilyIndex: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkCommandBufferAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub commandPool: VkCommandPool,
    pub level: u32,
    pub commandBufferCount: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkCommandBufferBeginInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub pInheritanceInfo: *const c_void,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkMemoryBarrier2 {
    pub sType: u32,
    pub pNext: *const c_void,
    pub srcStageMask: VkPipelineStageFlags2,
    pub srcAccessMask: VkAccessFlags2,
    pub dstStageMask: VkPipelineStageFlags2,
    pub dstAccessMask: VkAccessFlags2,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkDependencyInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub dependencyFlags: VkFlags,
    pub memoryBarrierCount: u32,
    pub pMemoryBarriers: *const VkMemoryBarrier2,
    pub bufferMemoryBarrierCount: u32,
    pub pBufferMemoryBarriers: *const c_void,
    pub imageMemoryBarrierCount: u32,
    pub pImageMemoryBarriers: *const c_void,
}

const _: () = assert!(std::mem::size_of::<VkMemoryBarrier2>() == 48);
const _: () = assert!(std::mem::size_of::<VkDependencyInfo>() == 64);

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkSubmitInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub waitSemaphoreCount: u32,
    pub pWaitSemaphores: *const VkSemaphore,
    pub pWaitDstStageMask: *const VkFlags,
    pub commandBufferCount: u32,
    pub pCommandBuffers: *const VkCommandBuffer,
    pub signalSemaphoreCount: u32,
    pub pSignalSemaphores: *const VkSemaphore,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VkFenceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
}

// Global, instance, & device function pointer typedefs
pub type PFN_vkVoidFunction = Option<unsafe extern "C" fn()>;
pub type PFN_vkGetInstanceProcAddr =
    unsafe extern "C" fn(VkInstance, *const c_char) -> PFN_vkVoidFunction;
pub type PFN_vkGetDeviceProcAddr =
    unsafe extern "C" fn(VkDevice, *const c_char) -> PFN_vkVoidFunction;
pub type PFN_vkEnumerateInstanceVersion = unsafe extern "C" fn(*mut u32) -> i32;
pub type PFN_vkCreateInstance =
    unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> i32;
pub type PFN_vkDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);
pub type PFN_vkEnumeratePhysicalDevices =
    unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> i32;
pub type PFN_vkGetPhysicalDeviceProperties2 =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2);
pub type PFN_vkGetPhysicalDeviceFeatures2 =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2);
pub type PFN_vkGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
pub type PFN_vkGetPhysicalDeviceMemoryProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
pub type PFN_vkCreateDevice = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut VkDevice,
) -> i32;
pub type PFN_vkDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
pub type PFN_vkGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);
pub type PFN_vkCreateBuffer =
    unsafe extern "C" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> i32;
pub type PFN_vkDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
pub type PFN_vkGetBufferMemoryRequirements =
    unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
pub type PFN_vkAllocateMemory = unsafe extern "C" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut VkDeviceMemory,
) -> i32;
pub type PFN_vkFreeMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
pub type PFN_vkBindBufferMemory =
    unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> i32;
pub type PFN_vkMapMemory = unsafe extern "C" fn(
    VkDevice,
    VkDeviceMemory,
    VkDeviceSize,
    VkDeviceSize,
    VkFlags,
    *mut *mut c_void,
) -> i32;
pub type PFN_vkUnmapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory);
pub type PFN_vkGetBufferDeviceAddress =
    unsafe extern "C" fn(VkDevice, *const VkBufferDeviceAddressInfo) -> VkDeviceAddress;
pub type PFN_vkCreatePipelineLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> i32;
pub type PFN_vkDestroyPipelineLayout =
    unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void);
pub type PFN_vkCreateComputePipelines = unsafe extern "C" fn(
    VkDevice,
    VkPipelineCache,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> i32;
pub type PFN_vkDestroyPipeline = unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void);
pub type PFN_vkCreateCommandPool = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> i32;
pub type PFN_vkDestroyCommandPool = unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void);
pub type PFN_vkAllocateCommandBuffers =
    unsafe extern "C" fn(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> i32;
pub type PFN_vkResetCommandBuffer = unsafe extern "C" fn(VkCommandBuffer, VkFlags) -> i32;
pub type PFN_vkBeginCommandBuffer =
    unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> i32;
pub type PFN_vkEndCommandBuffer = unsafe extern "C" fn(VkCommandBuffer) -> i32;
pub type PFN_vkCmdBindPipeline = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline);
pub type PFN_vkCmdPushConstants =
    unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
pub type PFN_vkCmdDispatch = unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32);
pub type PFN_vkCmdPipelineBarrier2 =
    unsafe extern "C" fn(VkCommandBuffer, *const VkDependencyInfo);
pub type PFN_vkCreateFence =
    unsafe extern "C" fn(VkDevice, *const VkFenceCreateInfo, *const c_void, *mut VkFence) -> i32;
pub type PFN_vkDestroyFence = unsafe extern "C" fn(VkDevice, VkFence, *const c_void);
pub type PFN_vkResetFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> i32;
pub type PFN_vkWaitForFences =
    unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> i32;
pub type PFN_vkQueueSubmit =
    unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> i32;

/// Dynamically loaded `libvulkan.so.1` handle and global entry points.
pub struct VulkanLoader {
    handle: *mut c_void,
    pub loaded_path: String,
    pub get_instance_proc_addr: PFN_vkGetInstanceProcAddr,
    pub enumerate_instance_version: Option<PFN_vkEnumerateInstanceVersion>,
    pub create_instance: PFN_vkCreateInstance,
}

unsafe impl Send for VulkanLoader {}
unsafe impl Sync for VulkanLoader {}

impl VulkanLoader {
    pub fn load() -> Result<Self, String> {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(env_lib) = std::env::var("VULKAN_LIB")
            && !env_lib.trim().is_empty()
        {
            candidates.push(env_lib);
        }
        candidates.extend([
            "libvulkan.so.1".to_string(),
            "/usr/lib/aarch64-linux-gnu/libvulkan.so.1".to_string(),
            "/usr/lib/x86_64-linux-gnu/libvulkan.so.1".to_string(),
        ]);

        let mut errors = Vec::new();
        for cand in candidates {
            let Ok(c_cand) = CString::new(cand.as_str()) else {
                continue;
            };
            unsafe {
                let _ = dlerror();
                let handle = dlopen(c_cand.as_ptr(), RTLD_NOW);
                if handle.is_null() {
                    let err_ptr = dlerror();
                    let msg = if err_ptr.is_null() {
                        "unknown dlopen error".to_string()
                    } else {
                        CStr::from_ptr(err_ptr).to_string_lossy().into_owned()
                    };
                    errors.push(format!("{cand}: {msg}"));
                    continue;
                }

                let raw_gipa = dlsym(handle, c"vkGetInstanceProcAddr".as_ptr());
                if raw_gipa.is_null() {
                    dlclose(handle);
                    errors.push(format!("{cand}: missing vkGetInstanceProcAddr"));
                    continue;
                }
                let get_instance_proc_addr: PFN_vkGetInstanceProcAddr =
                    std::mem::transmute(raw_gipa);

                let enumerate_instance_version =
                    get_instance_proc_addr(VK_NULL_HANDLE, c"vkEnumerateInstanceVersion".as_ptr())
                        .map(|f| {
                            std::mem::transmute::<
                                unsafe extern "C" fn(),
                                PFN_vkEnumerateInstanceVersion,
                            >(f)
                        });

                let Some(ci_fn) =
                    get_instance_proc_addr(VK_NULL_HANDLE, c"vkCreateInstance".as_ptr())
                else {
                    dlclose(handle);
                    errors.push(format!("{cand}: missing vkCreateInstance"));
                    continue;
                };
                let create_instance: PFN_vkCreateInstance = std::mem::transmute(ci_fn);

                return Ok(Self {
                    handle,
                    loaded_path: cand,
                    get_instance_proc_addr,
                    enumerate_instance_version,
                    create_instance,
                });
            }
        }
        Err(format!(
            "Failed to load libvulkan.so.1:\n  {}",
            errors.join("\n  ")
        ))
    }

    pub unsafe fn load_instance_fn<T>(&self, instance: VkInstance, name: &CStr) -> Result<T, String> {
        let fp = unsafe { (self.get_instance_proc_addr)(instance, name.as_ptr()) };
        match fp {
            Some(f) => Ok(unsafe { std::mem::transmute_copy(&f) }),
            None => Err(format!(
                "Missing Vulkan instance symbol: {}",
                name.to_string_lossy()
            )),
        }
    }
}

impl Drop for VulkanLoader {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

/// Instance-level dispatch table.
pub struct InstanceFns {
    pub destroy_instance: PFN_vkDestroyInstance,
    pub enumerate_physical_devices: PFN_vkEnumeratePhysicalDevices,
    pub get_physical_device_properties2: PFN_vkGetPhysicalDeviceProperties2,
    pub get_physical_device_features2: PFN_vkGetPhysicalDeviceFeatures2,
    pub get_physical_device_queue_family_properties: PFN_vkGetPhysicalDeviceQueueFamilyProperties,
    pub get_physical_device_memory_properties: PFN_vkGetPhysicalDeviceMemoryProperties,
    pub create_device: PFN_vkCreateDevice,
    pub get_device_proc_addr: PFN_vkGetDeviceProcAddr,
}

impl InstanceFns {
    pub unsafe fn load(loader: &VulkanLoader, instance: VkInstance) -> Result<Self, String> {
        unsafe {
            Ok(Self {
                destroy_instance: loader.load_instance_fn(instance, c"vkDestroyInstance")?,
                enumerate_physical_devices: loader
                    .load_instance_fn(instance, c"vkEnumeratePhysicalDevices")?,
                get_physical_device_properties2: loader
                    .load_instance_fn(instance, c"vkGetPhysicalDeviceProperties2")?,
                get_physical_device_features2: loader
                    .load_instance_fn(instance, c"vkGetPhysicalDeviceFeatures2")?,
                get_physical_device_queue_family_properties: loader
                    .load_instance_fn(instance, c"vkGetPhysicalDeviceQueueFamilyProperties")?,
                get_physical_device_memory_properties: loader
                    .load_instance_fn(instance, c"vkGetPhysicalDeviceMemoryProperties")?,
                create_device: loader.load_instance_fn(instance, c"vkCreateDevice")?,
                get_device_proc_addr: loader.load_instance_fn(instance, c"vkGetDeviceProcAddr")?,
            })
        }
    }
}

/// Device-level dispatch table (Vulkan 1.4 core: zero `VkShaderModule` lifecycle, unified `vkCmdPipelineBarrier2`).
pub struct DeviceFns {
    pub destroy_device: PFN_vkDestroyDevice,
    pub get_device_queue: PFN_vkGetDeviceQueue,
    pub create_buffer: PFN_vkCreateBuffer,
    pub destroy_buffer: PFN_vkDestroyBuffer,
    pub get_buffer_memory_requirements: PFN_vkGetBufferMemoryRequirements,
    pub allocate_memory: PFN_vkAllocateMemory,
    pub free_memory: PFN_vkFreeMemory,
    pub bind_buffer_memory: PFN_vkBindBufferMemory,
    pub map_memory: PFN_vkMapMemory,
    pub unmap_memory: PFN_vkUnmapMemory,
    pub get_buffer_device_address: PFN_vkGetBufferDeviceAddress,
    pub create_pipeline_layout: PFN_vkCreatePipelineLayout,
    pub destroy_pipeline_layout: PFN_vkDestroyPipelineLayout,
    pub create_compute_pipelines: PFN_vkCreateComputePipelines,
    pub destroy_pipeline: PFN_vkDestroyPipeline,
    pub create_command_pool: PFN_vkCreateCommandPool,
    pub destroy_command_pool: PFN_vkDestroyCommandPool,
    pub allocate_command_buffers: PFN_vkAllocateCommandBuffers,
    pub reset_command_buffer: PFN_vkResetCommandBuffer,
    pub begin_command_buffer: PFN_vkBeginCommandBuffer,
    pub end_command_buffer: PFN_vkEndCommandBuffer,
    pub cmd_bind_pipeline: PFN_vkCmdBindPipeline,
    pub cmd_push_constants: PFN_vkCmdPushConstants,
    pub cmd_dispatch: PFN_vkCmdDispatch,
    pub cmd_pipeline_barrier2: PFN_vkCmdPipelineBarrier2,
    pub create_fence: PFN_vkCreateFence,
    pub destroy_fence: PFN_vkDestroyFence,
    pub reset_fences: PFN_vkResetFences,
    pub wait_for_fences: PFN_vkWaitForFences,
    pub queue_submit: PFN_vkQueueSubmit,
}

impl DeviceFns {
    pub unsafe fn load(inst_fns: &InstanceFns, device: VkDevice) -> Result<Self, String> {
        let load_fn = |name: &CStr| -> Result<unsafe extern "C" fn(), String> {
            let fp = unsafe { (inst_fns.get_device_proc_addr)(device, name.as_ptr()) };
            fp.ok_or_else(|| {
                format!(
                    "Missing Vulkan 1.4 device symbol: {}",
                    name.to_string_lossy()
                )
            })
        };
        macro_rules! dev_fn {
            ($name:expr) => {
                unsafe { std::mem::transmute(load_fn($name)?) }
            };
        }
        Ok(Self {
            destroy_device: dev_fn!(c"vkDestroyDevice"),
            get_device_queue: dev_fn!(c"vkGetDeviceQueue"),
            create_buffer: dev_fn!(c"vkCreateBuffer"),
            destroy_buffer: dev_fn!(c"vkDestroyBuffer"),
            get_buffer_memory_requirements: dev_fn!(c"vkGetBufferMemoryRequirements"),
            allocate_memory: dev_fn!(c"vkAllocateMemory"),
            free_memory: dev_fn!(c"vkFreeMemory"),
            bind_buffer_memory: dev_fn!(c"vkBindBufferMemory"),
            map_memory: dev_fn!(c"vkMapMemory"),
            unmap_memory: dev_fn!(c"vkUnmapMemory"),
            get_buffer_device_address: dev_fn!(c"vkGetBufferDeviceAddress"),
            create_pipeline_layout: dev_fn!(c"vkCreatePipelineLayout"),
            destroy_pipeline_layout: dev_fn!(c"vkDestroyPipelineLayout"),
            create_compute_pipelines: dev_fn!(c"vkCreateComputePipelines"),
            destroy_pipeline: dev_fn!(c"vkDestroyPipeline"),
            create_command_pool: dev_fn!(c"vkCreateCommandPool"),
            destroy_command_pool: dev_fn!(c"vkDestroyCommandPool"),
            allocate_command_buffers: dev_fn!(c"vkAllocateCommandBuffers"),
            reset_command_buffer: dev_fn!(c"vkResetCommandBuffer"),
            begin_command_buffer: dev_fn!(c"vkBeginCommandBuffer"),
            end_command_buffer: dev_fn!(c"vkEndCommandBuffer"),
            cmd_bind_pipeline: dev_fn!(c"vkCmdBindPipeline"),
            cmd_push_constants: dev_fn!(c"vkCmdPushConstants"),
            cmd_dispatch: dev_fn!(c"vkCmdDispatch"),
            cmd_pipeline_barrier2: dev_fn!(c"vkCmdPipelineBarrier2"),
            create_fence: dev_fn!(c"vkCreateFence"),
            destroy_fence: dev_fn!(c"vkDestroyFence"),
            reset_fences: dev_fn!(c"vkResetFences"),
            wait_for_fences: dev_fn!(c"vkWaitForFences"),
            queue_submit: dev_fn!(c"vkQueueSubmit"),
        })
    }
}
